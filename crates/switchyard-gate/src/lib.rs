// SPDX-License-Identifier: Apache-2.0

//! Authenticates API keys, enforces plan quotas, and meters usage in front of the
//! Switchyard router.
//!
//! Every request except `/health` needs an active key. A trusted forwarder key (Open WebUI)
//! acts for the user named in `X-OpenWebUI-User-Email` (or bills its own key when that
//! user has no portal account). Inference requests are checked
//! against the user's quotas and carry a [`UsageSink`] that records their tokens once
//! the response ends. Caller credentials are removed before the router sees the request.

pub mod access;
pub mod keys;
pub mod quota;

use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{ConnectInfo, Request, State};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use http::{HeaderMap, HeaderValue, StatusCode, header};
use redis::aio::ConnectionManager;
use serde_json::json;
use switchyard_server::{UsageReport, UsageSink};

use crate::access::AccessRules;
use crate::keys::{Identity, KeyStore};
use crate::quota::UsageEvent;

const FORWARDED_EMAIL: &str = "x-openwebui-user-email";
const FORWARDED_CHAT: &str = "x-openwebui-chat-id";
/// Claude Code's routing hint, sent when `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1`.
const REQUEST_CLASS: &str = "x-claude-code-request-class";
/// Rough bytes per token, used only to estimate the prompt of a stream that ended early.
const BYTES_PER_TOKEN: u64 = 4;

pub struct Gate {
    pub keys: KeyStore,
    pub valkey: ConnectionManager,
    /// Per-route access rules; empty means every route is open to every active key.
    pub access: AccessRules,
}

/// Largest request body the gate buffers to read the requested model when routes are
/// restricted. Larger bodies are refused rather than passed through unchecked.
const REQUEST_BODY_LIMIT: usize = 64 << 20;

/// Whether a request path names its model in a JSON body (`model`), so access rules apply.
fn names_model_in_body(path: &str) -> bool {
    ["/v1/messages", "/v1/chat/completions", "/v1/responses"]
        .iter()
        .any(|prefix| path == *prefix || path.starts_with(&format!("{prefix}/")))
}

/// The `model` field of a JSON request body, if it has one.
fn requested_model(body: &[u8]) -> Option<String> {
    let value: serde_json::Value = serde_json::from_slice(body).ok()?;
    value.get("model")?.as_str().map(str::to_string)
}

/// Wraps `router` so every request passes through the gate.
pub fn layer(router: Router, gate: Arc<Gate>) -> Router {
    router.layer(middleware::from_fn_with_state(gate, check))
}

#[derive(Clone, Copy, PartialEq)]
enum Access {
    Open,
    User,
    Metered,
    Admin,
}

fn access(path: &str) -> Access {
    match path {
        "/health" => Access::Open,
        "/v1/messages" | "/v1/chat/completions" | "/v1/responses" => Access::Metered,
        "/metrics"
        | "/v1/stats"
        | "/v1/stats/reset"
        | "/v1/upstreams"
        | "/v1/decision"
        | "/v1/routing/session-stats" => Access::Admin,
        _ => Access::User,
    }
}

async fn check(State(gate): State<Arc<Gate>>, mut request: Request, next: Next) -> Response {
    let path = request.uri().path().to_string();
    let access = access(&path);
    if access == Access::Open || (access == Access::Admin && local_read_only(&request)) {
        return next.run(request).await;
    }
    let anthropic = path.starts_with("/v1/messages");
    let refuse = |status, kind, message: &str| error(status, kind, message, anthropic);

    let Some(key) = caller_key(request.headers()) else {
        return refuse(StatusCode::UNAUTHORIZED, Kind::Auth, "missing API key");
    };
    let identity = match gate.keys.by_key(&key).await {
        Ok(Some(identity)) => identity,
        Ok(None) => return refuse(StatusCode::UNAUTHORIZED, Kind::Auth, "invalid API key"),
        Err(e) => {
            tracing::error!(error = %e, "gate key lookup failed");
            return refuse(
                StatusCode::SERVICE_UNAVAILABLE,
                Kind::Unavailable,
                "authentication unavailable",
            );
        }
    };
    // The caller's own key, before a forwarder (Open WebUI) is swapped for its user.
    let forwarder = identity.trusted_forwarder;
    let (identity, via) = match forwarded_email(request.headers(), &identity) {
        None => (identity, "key"),
        Some(email) => match gate.keys.by_email(&email).await {
            Ok(Some(user)) => (user, "openwebui"),
            // A forwarder's user with no portal account (for example an old local login)
            // is billed to the forwarder's own key rather than refused.
            Ok(None) => {
                tracing::info!("forwarded user has no portal account; billing the forwarder key");
                (identity, "key")
            }
            Err(e) => {
                tracing::error!(error = %e, "gate user lookup failed");
                return refuse(
                    StatusCode::SERVICE_UNAVAILABLE,
                    Kind::Unavailable,
                    "authentication unavailable",
                );
            }
        },
    };
    if !identity.active {
        return refuse(StatusCode::FORBIDDEN, Kind::Permission, "account disabled");
    }
    if identity.role == "pending" {
        return refuse(
            StatusCode::FORBIDDEN,
            Kind::Permission,
            "account pending approval",
        );
    }
    if access == Access::Admin && identity.role != "admin" {
        return refuse(
            StatusCode::FORBIDDEN,
            Kind::Permission,
            "admin access required",
        );
    }

    // Restricted routes: read the requested model and refuse callers the rules don't name,
    // before any quota is spent or the request reaches the route's upstream. The check uses
    // the forwarded user for Open WebUI, not the forwarder's own key.
    if !gate.access.is_empty() && names_model_in_body(&path) {
        let (parts, body) = request.into_parts();
        let Ok(bytes) = axum::body::to_bytes(body, REQUEST_BODY_LIMIT).await else {
            return refuse(
                StatusCode::PAYLOAD_TOO_LARGE,
                Kind::Permission,
                "request body too large",
            );
        };
        if let Some(model) = requested_model(&bytes)
            && !gate.access.allows(&identity, &model)
        {
            tracing::info!(
                model,
                user = identity.user_id,
                "gate refused a restricted route"
            );
            return refuse(
                StatusCode::FORBIDDEN,
                Kind::Permission,
                "this model is restricted",
            );
        }
        request = Request::from_parts(parts, Body::from(bytes));
    }

    if access == Access::Metered {
        let now = quota::now();
        let mut valkey = gate.valkey.clone();
        match quota::admit(&mut valkey, &identity.user_id, &identity.limits, now).await {
            Ok(Ok(())) => {}
            Ok(Err(refusal)) => {
                let mut response = refuse(
                    StatusCode::TOO_MANY_REQUESTS,
                    Kind::RateLimit,
                    refusal.describe(),
                );
                response.headers_mut().insert(
                    header::RETRY_AFTER,
                    HeaderValue::from(refusal.retry_after(now)),
                );
                return response;
            }
            Err(e) => {
                tracing::error!(error = %e, "gate quota check failed");
                return refuse(
                    StatusCode::SERVICE_UNAVAILABLE,
                    Kind::Unavailable,
                    "metering unavailable",
                );
            }
        }
        let sink = usage_sink(&gate, &identity, via, request.headers());
        request.extensions_mut().insert(sink);
    }

    let models = path == "/v1/models";
    if models {
        // Callers only see the chat models they can use right now: no search, embeddings
        // or rerank backends, and nothing whose upstream is down.
        *request.uri_mut() = http::Uri::from_static("/v1/models?available=true");
    }
    strip_caller_headers(request.headers_mut());
    let response = next.run(request).await;
    if models {
        // A trusted forwarder (Open WebUI) sees restricted routes too: it caches one model
        // list for all its users and hides models per user itself, and every call it makes
        // is still checked against the forwarded user above.
        let visible = |model: &str| forwarder || gate.access.allows(&identity, model);
        return present_model_list(response, visible).await;
    }
    response
}

/// Roles that serve machines, not people: bots (Teams) and the safeguards judge. Their
/// routes still answer when called by id; they are only left out of `/v1/models`.
const UNLISTED_ROLES: [&str; 2] = ["bot", "judge"];

/// Largest `/v1/models` body the gate will rewrite; anything bigger passes through as is.
const MODELS_BODY_LIMIT: usize = 1 << 20;

/// Shapes a successful JSON model list for people's clients (see [`shape_model_list`]).
/// Any other response, or one that does not parse, is passed through unchanged.
async fn present_model_list(response: Response, visible: impl Fn(&str) -> bool) -> Response {
    if response.status() != StatusCode::OK {
        return response;
    }
    let (mut parts, body) = response.into_parts();
    let Ok(bytes) = axum::body::to_bytes(body, MODELS_BODY_LIMIT).await else {
        tracing::warn!("gate could not read the /v1/models body; returning it empty");
        return refuse_body(parts);
    };
    let Some(filtered) = shape_model_list(&bytes, visible) else {
        return Response::from_parts(parts, Body::from(bytes));
    };
    parts.headers.remove(header::CONTENT_LENGTH);
    Response::from_parts(parts, Body::from(filtered))
}

fn refuse_body(mut parts: http::response::Parts) -> Response {
    parts.status = StatusCode::BAD_GATEWAY;
    parts.headers.remove(header::CONTENT_LENGTH);
    Response::from_parts(parts, Body::empty())
}

/// The model list without unlisted roles or models `visible` rejects for this caller, with
/// each model's `display_name` also sent as `name` (the field OpenAI-style clients such as
/// Open WebUI show; they ignore `display_name`) unless the model already has a `name`.
/// `None` when `bytes` is not a model list.
fn shape_model_list(bytes: &[u8], visible: impl Fn(&str) -> bool) -> Option<Vec<u8>> {
    let mut list: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    let data = list.get_mut("data")?.as_array_mut()?;
    data.retain(|model| {
        let unlisted_role = model
            .get("role")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|role| UNLISTED_ROLES.contains(&role));
        let hidden = model
            .get("id")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|id| !visible(id));
        !unlisted_role && !hidden
    });
    for model in data.iter_mut() {
        let Some(model) = model.as_object_mut() else {
            continue;
        };
        if model.contains_key("name") {
            continue;
        }
        if let Some(display) = model
            .get("display_name")
            .and_then(serde_json::Value::as_str)
        {
            let display = display.to_string();
            model.insert("name".to_string(), serde_json::Value::String(display));
        }
    }
    // The server filled these from every route, so they would name the models removed above.
    let ids: Vec<serde_json::Value> = data.iter().filter_map(|m| m.get("id").cloned()).collect();
    let list_object = list.as_object_mut()?;
    let default_hidden = list_object
        .get("default_model")
        .is_some_and(|default| !ids.contains(default));
    for (key, value) in [
        ("first_id", ids.first().cloned()),
        ("last_id", ids.last().cloned()),
        (
            "default_model",
            default_hidden.then(|| ids.first().cloned()).flatten(),
        ),
        ("model_pool", Some(serde_json::Value::Array(ids.clone()))),
    ] {
        let replace = key != "default_model" || default_hidden;
        if replace && let Some(slot) = list_object.get_mut(key) {
            *slot = value.unwrap_or(serde_json::Value::Null);
        }
    }
    serde_json::to_vec(&list).ok()
}

/// Monitoring endpoints a dashboard in the same container (pulsar-gui) may read without a key.
const LOCAL_READ_ONLY: [&str; 4] = [
    "/metrics",
    "/v1/stats",
    "/v1/upstreams",
    "/v1/routing/session-stats",
];

/// A GET of a read-only monitoring endpoint from this host. Requests without a known peer
/// address are treated as remote.
fn local_read_only(request: &Request) -> bool {
    request.method() == http::Method::GET
        && LOCAL_READ_ONLY.contains(&request.uri().path())
        && request
            .extensions()
            .get::<ConnectInfo<SocketAddr>>()
            .is_some_and(|ConnectInfo(peer)| peer.ip().is_loopback())
}

fn caller_key(headers: &HeaderMap) -> Option<String> {
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));
    let x_api_key = headers.get("x-api-key").and_then(|v| v.to_str().ok());
    bearer
        .or(x_api_key)
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .map(str::to_string)
}

/// The forwarded user, only honoured for a trusted forwarder key.
fn forwarded_email(headers: &HeaderMap, identity: &Identity) -> Option<String> {
    if !identity.trusted_forwarder {
        return None;
    }
    headers
        .get(FORWARDED_EMAIL)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|e| !e.is_empty())
        .map(str::to_string)
}

fn strip_caller_headers(headers: &mut HeaderMap) {
    headers.remove(header::AUTHORIZATION);
    headers.remove("x-api-key");
    let forwarded: Vec<_> = headers
        .keys()
        .filter(|name| name.as_str().starts_with("x-openwebui-"))
        .cloned()
        .collect();
    for name in forwarded {
        headers.remove(name);
    }
}

fn usage_sink(
    gate: &Arc<Gate>,
    identity: &Identity,
    via: &'static str,
    headers: &HeaderMap,
) -> UsageSink {
    let gate = Arc::clone(gate);
    let user_id = identity.user_id.clone();
    // A forwarded request is billed to the user, not to the forwarder's key.
    let api_key_id = if via == "key" {
        identity.key_id.clone()
    } else {
        None
    };
    let chat_id = headers
        .get(FORWARDED_CHAT)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let request_class = request_class(headers);
    let body_bytes = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);
    let weights = identity.weights.clone();
    UsageSink::new(move |report| {
        let mut event = usage_event(
            &report,
            &user_id,
            api_key_id.clone(),
            via,
            chat_id.clone(),
            body_bytes,
        );
        event.billable_tokens = event.billable(&weights);
        event.request_class = request_class.clone();
        let mut valkey = gate.valkey.clone();
        tokio::spawn(async move {
            if let Err(e) = quota::record(&mut valkey, &event).await {
                // Lost here means unbilled; the log line keeps it recoverable by hand.
                tracing::error!(error = %e, ?event, "gate failed to record usage");
            }
        });
    })
}

/// The request class header, kept only when it is a short lowercase word. The client
/// sets it, so anything else is dropped rather than written to the usage stream.
fn request_class(headers: &HeaderMap) -> Option<String> {
    let value = headers.get(REQUEST_CLASS)?.to_str().ok()?;
    let word = !value.is_empty()
        && value.len() <= 32
        && value
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b == b'_' || b == b'-');
    word.then(|| value.to_string())
}

/// Turns a usage report into a billable event. A stream that stopped early usually has
/// no provider usage, so its prompt is estimated from the request size and its output
/// from the deltas already sent.
fn usage_event(
    report: &UsageReport,
    user_id: &str,
    api_key_id: Option<String>,
    via: &'static str,
    chat_id: Option<String>,
    body_bytes: u64,
) -> UsageEvent {
    let usage = report.usage.clone().unwrap_or_default();
    let client = report.client.as_ref();
    let estimated =
        !report.complete && (usage.input_tokens.is_none() || usage.output_tokens.is_none());
    let input_tokens = usage.input_tokens.unwrap_or(if estimated {
        body_bytes / BYTES_PER_TOKEN
    } else {
        0
    });
    let output_tokens = if report.complete {
        usage.output_tokens.unwrap_or(0)
    } else {
        usage.output_tokens.unwrap_or(0).max(report.output_deltas)
    };
    UsageEvent {
        ts: quota::now(),
        user_id: user_id.to_string(),
        api_key_id,
        via,
        model: report.model.clone(),
        input_tokens,
        output_tokens,
        cached_tokens: usage.cached_input_tokens().unwrap_or(0),
        cache_creation_tokens: usage.cache_creation_input_tokens().unwrap_or(0),
        reasoning_tokens: usage.reasoning_tokens.unwrap_or(0),
        // Set by the caller, which knows the account's weights.
        billable_tokens: 0,
        latency_ms: report.latency.as_millis() as u64,
        complete: report.complete,
        estimated,
        chat_id,
        // Set by the caller, which read the request headers.
        request_class: None,
        client_version: client.and_then(|c| c.version.clone()),
        client_entrypoint: client.and_then(|c| c.entrypoint.clone()),
        client_workload: client.and_then(|c| c.workload.clone()),
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Auth,
    Permission,
    RateLimit,
    Unavailable,
}

/// An error in the caller's wire format, so Claude Code and OpenAI clients show the message.
fn error(status: StatusCode, kind: Kind, message: &str, anthropic: bool) -> Response {
    let body = if anthropic {
        let kind = match kind {
            Kind::Auth => "authentication_error",
            Kind::Permission => "permission_error",
            Kind::RateLimit => "rate_limit_error",
            Kind::Unavailable => "api_error",
        };
        json!({"type": "error", "error": {"type": kind, "message": message}})
    } else {
        let (kind, code) = match kind {
            Kind::Auth => ("invalid_request_error", "invalid_api_key"),
            Kind::Permission => ("invalid_request_error", "permission_denied"),
            Kind::RateLimit => ("rate_limit_error", "rate_limit_exceeded"),
            Kind::Unavailable => ("server_error", "service_unavailable"),
        };
        json!({"error": {"message": message, "type": kind, "code": code}})
    };
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        Body::from(body.to_string()),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use switchyard_protocol::Usage;

    use super::*;

    fn identity(trusted_forwarder: bool) -> Identity {
        Identity {
            key_id: Some("k".to_string()),
            user_id: "u".to_string(),
            role: "user".to_string(),
            active: true,
            trusted_forwarder,
            limits: Default::default(),
            weights: Default::default(),
        }
    }

    fn headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
        let mut headers = HeaderMap::new();
        for (name, value) in pairs {
            headers.insert(*name, HeaderValue::from_str(value).unwrap());
        }
        headers
    }

    fn report(complete: bool, usage: Option<Usage>, output_deltas: u64) -> UsageReport {
        UsageReport {
            model: "m".to_string(),
            usage,
            output_deltas,
            latency: Duration::from_millis(5),
            complete,
            client: None,
        }
    }

    #[test]
    fn model_list_leaves_out_bot_and_judge_roles() {
        let list = json!({"object": "list", "data": [
            {"id": "qwen", "role": "main"},
            {"id": "gemma", "role": "small"},
            {"id": "safeguards-judge", "role": "judge"},
            {"id": "ferret", "role": "bot"},
            {"id": "no-role"},
        ]});
        let out = shape_model_list(&serde_json::to_vec(&list).unwrap(), |_| true).unwrap();
        let out: serde_json::Value = serde_json::from_slice(&out).unwrap();
        let ids: Vec<&str> = out["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, ["qwen", "gemma", "no-role"]);
        assert_eq!(out["object"], "list");
    }

    #[test]
    fn model_list_filter_ignores_other_bodies() {
        assert!(shape_model_list(b"not json", |_| true).is_none());
        assert!(shape_model_list(br#"{"error": "x"}"#, |_| true).is_none());
    }

    #[test]
    fn model_list_sends_display_name_as_name() {
        let list = json!({"object": "list", "data": [
            {"id": "qwen", "role": "main", "display_name": "Qwen 3.8 Flash-Next"},
            {"id": "named", "display_name": "Pretty", "name": "Already named"},
            {"id": "plain"},
        ]});
        let out = shape_model_list(&serde_json::to_vec(&list).unwrap(), |_| true).unwrap();
        let out: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(out["data"][0]["name"], "Qwen 3.8 Flash-Next");
        assert_eq!(out["data"][0]["display_name"], "Qwen 3.8 Flash-Next");
        assert_eq!(out["data"][1]["name"], "Already named");
        assert!(out["data"][2].get("name").is_none());
    }

    #[tokio::test]
    async fn unlisting_passes_non_ok_responses_through() {
        let response = Response::builder()
            .status(StatusCode::SERVICE_UNAVAILABLE)
            .body(Body::from("down"))
            .unwrap();
        let out = present_model_list(response, |_| true).await;
        assert_eq!(out.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = axum::body::to_bytes(out.into_body(), 1024).await.unwrap();
        assert_eq!(&body[..], b"down");
    }

    #[test]
    fn model_list_hides_routes_the_caller_may_not_use() {
        let list = json!({"object": "list", "data": [
            {"id": "qwen", "role": "main"},
            {"id": "deepseek", "role": "personal"},
        ]});
        let bytes = serde_json::to_vec(&list).unwrap();
        let out = shape_model_list(&bytes, |id| id != "deepseek").unwrap();
        let out: serde_json::Value = serde_json::from_slice(&out).unwrap();
        let ids: Vec<&str> = out["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, ["qwen"]);
    }

    #[test]
    fn model_list_summary_fields_name_only_listed_models() {
        let list = json!({"object": "list", "data": [
            {"id": "deepseek", "role": "personal"},
            {"id": "ferret", "role": "bot"},
            {"id": "gemma", "role": "small"},
            {"id": "qwen", "role": "main"},
            {"id": "safeguards-judge", "role": "judge"},
        ],
        "models": [], "has_more": false,
        "first_id": "deepseek", "last_id": "safeguards-judge",
        "default_model": "deepseek",
        "model_pool": ["deepseek", "ferret", "gemma", "qwen", "safeguards-judge"]});
        let bytes = serde_json::to_vec(&list).unwrap();
        let out = shape_model_list(&bytes, |id| id != "deepseek").unwrap();
        let out: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(out["first_id"], "gemma");
        assert_eq!(out["last_id"], "qwen");
        assert_eq!(out["default_model"], "gemma");
        assert_eq!(out["model_pool"], json!(["gemma", "qwen"]));

        // A default the caller can see is kept.
        let list = json!({"data": [{"id": "gemma"}, {"id": "qwen"}], "default_model": "qwen"});
        let out = shape_model_list(&serde_json::to_vec(&list).unwrap(), |_| true).unwrap();
        let out: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(out["default_model"], "qwen");
        assert!(out.get("model_pool").is_none(), "absent fields stay absent");
    }

    #[test]
    fn model_carrying_paths_are_recognised() {
        assert!(names_model_in_body("/v1/messages"));
        assert!(names_model_in_body("/v1/messages/count_tokens"));
        assert!(names_model_in_body("/v1/chat/completions"));
        assert!(names_model_in_body("/v1/responses"));
        assert!(!names_model_in_body("/v1/models"));
        assert!(!names_model_in_body("/v1/messagesX"));
        assert!(!names_model_in_body("/v1/embeddings"));
    }

    #[test]
    fn requested_model_reads_the_body() {
        assert_eq!(
            requested_model(br#"{"model": "deepseek", "messages": []}"#).as_deref(),
            Some("deepseek")
        );
        assert_eq!(requested_model(br#"{"messages": []}"#), None);
        assert_eq!(requested_model(b"not json"), None);
    }

    #[test]
    fn paths_map_to_access_levels() {
        assert!(access("/health") == Access::Open);
        assert!(access("/v1/messages") == Access::Metered);
        assert!(access("/v1/stats/reset") == Access::Admin);
        assert!(access("/v1/models") == Access::User);
        assert!(access("/anything/else") == Access::User);
    }

    fn request_from(method: &str, path: &str, peer: Option<&str>) -> Request {
        let mut request = Request::builder()
            .method(method)
            .uri(path)
            .body(Body::empty())
            .unwrap();
        if let Some(peer) = peer {
            request
                .extensions_mut()
                .insert(ConnectInfo(peer.parse::<SocketAddr>().unwrap()));
        }
        request
    }

    #[test]
    fn only_local_gets_of_monitoring_endpoints_skip_the_key() {
        assert!(local_read_only(&request_from(
            "GET",
            "/metrics",
            Some("127.0.0.1:5000")
        )));
        assert!(local_read_only(&request_from(
            "GET",
            "/v1/stats",
            Some("[::1]:5000")
        )));
        assert!(!local_read_only(&request_from(
            "GET",
            "/metrics",
            Some("10.20.10.254:5000")
        )));
        assert!(!local_read_only(&request_from(
            "POST",
            "/v1/stats/reset",
            Some("127.0.0.1:5000")
        )));
        assert!(!local_read_only(&request_from(
            "GET",
            "/v1/decision",
            Some("127.0.0.1:5000")
        )));
        assert!(!local_read_only(&request_from("GET", "/metrics", None)));
    }

    #[test]
    fn caller_key_reads_bearer_or_x_api_key() {
        let key = |pairs| caller_key(&headers(pairs));
        assert_eq!(
            key(&[("authorization", "Bearer sk_a")]).as_deref(),
            Some("sk_a")
        );
        assert_eq!(key(&[("x-api-key", "sk_b")]).as_deref(), Some("sk_b"));
        assert_eq!(key(&[("authorization", "Bearer ")]), None);
        assert_eq!(key(&[("authorization", "Basic abc")]), None);
    }

    #[test]
    fn forwarded_user_is_honoured_only_for_trusted_forwarders() {
        let h = headers(&[(FORWARDED_EMAIL, "a@example.com")]);
        assert_eq!(
            forwarded_email(&h, &identity(true)).as_deref(),
            Some("a@example.com")
        );
        assert_eq!(forwarded_email(&h, &identity(false)), None);
    }

    #[test]
    fn caller_credentials_and_forwarded_headers_are_removed() {
        let mut h = headers(&[
            ("authorization", "Bearer sk"),
            ("x-api-key", "sk"),
            (FORWARDED_EMAIL, "a@example.com"),
            ("x-openwebui-user-name", "A"),
            ("anthropic-version", "2023-06-01"),
        ]);
        strip_caller_headers(&mut h);
        assert_eq!(h.len(), 1);
        assert!(h.contains_key("anthropic-version"));
    }

    #[test]
    fn complete_response_uses_provider_usage() {
        let usage = Usage {
            input_tokens: Some(100),
            output_tokens: Some(20),
            ..Usage::default()
        };
        let event = usage_event(&report(true, Some(usage), 7), "u", None, "key", None, 4000);
        assert_eq!(
            (event.input_tokens, event.output_tokens, event.estimated),
            (100, 20, false)
        );
    }

    #[test]
    fn request_class_keeps_only_short_lowercase_words() {
        let class = |value: &str| request_class(&headers(&[(REQUEST_CLASS, value)]));
        assert_eq!(class("auxiliary").as_deref(), Some("auxiliary"));
        assert_eq!(class("main").as_deref(), Some("main"));
        assert_eq!(class("Main"), None);
        assert_eq!(class("main; drop"), None);
        assert_eq!(class(&"a".repeat(33)), None);
        assert_eq!(request_class(&HeaderMap::new()), None);
    }

    #[test]
    fn usage_event_carries_the_client_attribution() {
        let mut with_client = report(true, None, 0);
        with_client.client = Some(switchyard_server::ClientAttribution {
            version: Some("2.1.289".to_string()),
            entrypoint: Some("cli".to_string()),
            workload: None,
        });
        let event = usage_event(&with_client, "u", None, "key", None, 0);
        assert_eq!(event.client_version.as_deref(), Some("2.1.289"));
        assert_eq!(event.client_entrypoint.as_deref(), Some("cli"));
        assert_eq!(event.client_workload, None);
        let plain = usage_event(&report(true, None, 0), "u", None, "key", None, 0);
        assert_eq!(plain.client_version, None);
    }

    #[test]
    fn stream_stopped_early_is_estimated() {
        let event = usage_event(&report(false, None, 7), "u", None, "key", None, 4000);
        assert_eq!(
            (event.input_tokens, event.output_tokens, event.estimated),
            (1000, 7, true)
        );
        assert!(!event.complete);
    }

    #[test]
    fn errors_use_the_caller_wire_format() {
        let anthropic = error(StatusCode::UNAUTHORIZED, Kind::Auth, "no", true);
        let openai = error(
            StatusCode::TOO_MANY_REQUESTS,
            Kind::RateLimit,
            "slow",
            false,
        );
        assert_eq!(anthropic.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(openai.status(), StatusCode::TOO_MANY_REQUESTS);
    }
}
