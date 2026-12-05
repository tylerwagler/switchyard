// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transparent relay for non-chat backends: `/v1/embeddings`, `/v1/rerank` and
//! `/v1/parse` proxy to the configured `[embeddings.*]`, `[rerank.*]` and
//! `[parse.*]` backends. An optional `/{name}` path segment selects a named
//! backend. Without it the request goes to the only configured backend of that
//! kind. With several configured, the request's `model` picks the backend whose
//! `model` (or name) it equals. Bodies pass through as-is — these are
//! OpenAI/Cohere-shaped non-chat calls, not chat translation.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::{Extension, Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use opentelemetry::{KeyValue, global};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{ActiveDeployment, ServerState};

const EMBEDDINGS_PATH: &str = "/embeddings";
const RERANK_PATH: &str = "/rerank";
const PARSE_PATH: &str = "/parse";

pub(crate) async fn embeddings_default(
    State(state): State<ServerState>,
    Extension(deployment): Extension<ActiveDeployment>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    relay_kind(
        &state,
        &deployment.runner,
        "embeddings",
        EMBEDDINGS_PATH,
        None,
        &headers,
        body,
    )
    .await
}

pub(crate) async fn embeddings_named(
    State(state): State<ServerState>,
    Extension(deployment): Extension<ActiveDeployment>,
    Path(name): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    relay_kind(
        &state,
        &deployment.runner,
        "embeddings",
        EMBEDDINGS_PATH,
        Some(&name),
        &headers,
        body,
    )
    .await
}

pub(crate) async fn rerank_default(
    State(state): State<ServerState>,
    Extension(deployment): Extension<ActiveDeployment>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    relay_kind(
        &state,
        &deployment.runner,
        "rerank",
        RERANK_PATH,
        None,
        &headers,
        body,
    )
    .await
}

pub(crate) async fn rerank_named(
    State(state): State<ServerState>,
    Extension(deployment): Extension<ActiveDeployment>,
    Path(name): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    relay_kind(
        &state,
        &deployment.runner,
        "rerank",
        RERANK_PATH,
        Some(&name),
        &headers,
        body,
    )
    .await
}

pub(crate) async fn parse_default(
    State(state): State<ServerState>,
    Extension(deployment): Extension<ActiveDeployment>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    relay_kind(
        &state,
        &deployment.runner,
        "parse",
        PARSE_PATH,
        None,
        &headers,
        body,
    )
    .await
}

pub(crate) async fn parse_named(
    State(state): State<ServerState>,
    Extension(deployment): Extension<ActiveDeployment>,
    Path(name): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    relay_kind(
        &state,
        &deployment.runner,
        "parse",
        PARSE_PATH,
        Some(&name),
        &headers,
        body,
    )
    .await
}

/// The `model` field of a request body, if it has one.
#[derive(Deserialize)]
struct RequestModel {
    model: Option<String>,
}

/// Picks the named backend; without a name, the only one, or with several the
/// one whose `model` (or name) equals the request's `model`. The error is the
/// status and message for the caller.
fn pick<'a, T>(
    kind: &str,
    backends: &'a BTreeMap<String, T>,
    model_of: impl Fn(&T) -> &str,
    name: Option<&str>,
    body: &[u8],
) -> Result<(&'a str, &'a T), (StatusCode, String)> {
    if let Some(name) = name {
        return backends
            .get_key_value(name)
            .map(|(name, config)| (name.as_str(), config))
            .ok_or_else(|| {
                (
                    StatusCode::NOT_FOUND,
                    format!("no {kind} backend named {name} is configured"),
                )
            });
    }
    let mut iter = backends.iter();
    match (iter.next(), iter.next()) {
        (None, _) => Err((
            StatusCode::NOT_FOUND,
            format!("no {kind} backend is configured"),
        )),
        (Some((name, config)), None) => Ok((name.as_str(), config)),
        (Some(_), Some(_)) => {
            let requested = serde_json::from_slice::<RequestModel>(body)
                .ok()
                .and_then(|request| request.model);
            if let Some(model) = requested.as_deref()
                && let Some((name, config)) = backends
                    .iter()
                    .find(|(name, config)| model_of(config) == model || name.as_str() == model)
            {
                return Ok((name.as_str(), config));
            }
            let choices: Vec<String> = backends
                .iter()
                .map(|(name, config)| format!("{name} (model {})", model_of(config)))
                .collect();
            Err((
                StatusCode::BAD_REQUEST,
                format!(
                    "several {kind} backends are configured; set \"model\" to one of their models or use POST /v1/{kind}/{{name}}: {}",
                    choices.join(", ")
                ),
            ))
        }
    }
}

async fn relay_kind(
    state: &ServerState,
    runner: &switchyard_runner::Runner,
    kind: &str,
    path: &str,
    name: Option<&str>,
    headers: &HeaderMap,
    body: Bytes,
) -> Response {
    let (selected_name, base_url, api_key_env, timeout) = match kind {
        "embeddings" => match pick(kind, runner.embeddings(), |c| c.model.as_str(), name, &body) {
            Ok((name, config)) => (
                name,
                config.base_url.as_str(),
                config.api_key_env.as_deref(),
                config.timeout(),
            ),
            Err((status, message)) => return json_error(status, message),
        },
        "rerank" => match pick(kind, runner.rerank(), |c| c.model.as_str(), name, &body) {
            Ok((name, config)) => (
                name,
                config.base_url.as_str(),
                config.api_key_env.as_deref(),
                config.timeout(),
            ),
            Err((status, message)) => return json_error(status, message),
        },
        "parse" => match pick(kind, runner.parse(), |c| c.model.as_str(), name, &body) {
            Ok((name, config)) => (
                name,
                config.base_url.as_str(),
                config.api_key_env.as_deref(),
                config.timeout(),
            ),
            Err((status, message)) => return json_error(status, message),
        },
        _ => unreachable!("relay kind is fixed at the call site"),
    };

    let started = Instant::now();
    match relay_request(
        state.http_client(),
        base_url,
        path,
        api_key_env,
        timeout,
        headers,
        body,
    )
    .await
    {
        Ok((status, content_type, bytes)) => {
            record(kind, selected_name, "ok", started);
            let mut builder = Response::builder().status(status);
            if let Some(content_type) = content_type {
                builder = builder.header("content-type", content_type);
            }
            builder
                .body(Body::from(bytes))
                .unwrap_or_else(|_| internal_error())
        }
        Err(error) => {
            tracing::warn!(kind, %error, "aux relay failed");
            record(kind, selected_name, "error", started);
            json_error(
                StatusCode::BAD_GATEWAY,
                format!("{kind} relay to {selected_name} failed: {error}"),
            )
        }
    }
}

async fn relay_request(
    client: &reqwest::Client,
    base_url: &str,
    path: &str,
    api_key_env: Option<&str>,
    timeout: Duration,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<(StatusCode, Option<String>, Bytes), String> {
    let url = format!("{}{}", base_url.trim_end_matches('/'), path);
    let mut request = client.post(&url).timeout(timeout).body(body);
    if let Some(content_type) = headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
    {
        request = request.header("content-type", content_type);
    }
    if let Some(key_env) = api_key_env
        && let Ok(token) = std::env::var(key_env)
        && !token.trim().is_empty()
    {
        request = request.header("authorization", format!("Bearer {token}"));
    }
    let response = request.send().await.map_err(|error| error.to_string())?;
    let status = response.status();
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);
    let bytes = response.bytes().await.map_err(|error| error.to_string())?;
    Ok((status, content_type, bytes))
}

/// Capability entries appended to `/v1/models` so the listing is truthful about
/// non-chat backends as well as chat routes.
pub(crate) fn capability_entries(runner: &switchyard_runner::Runner) -> Vec<Value> {
    let mut entries = Vec::new();
    for (name, config) in runner.embeddings() {
        entries.push(json!({
            "id": name,
            "object": "model",
            "type": "model",
            "kind": "embeddings",
            "served_by": config.base_url,
            "model": config.model,
            "created": 0,
            "owned_by": "switchyard",
            "display_name": name,
            "capabilities": { "streaming": false, "tool_calling": false, "context_window": null },
        }));
    }
    for (name, config) in runner.rerank() {
        entries.push(json!({
            "id": name,
            "object": "model",
            "type": "model",
            "kind": "rerank",
            "served_by": config.base_url,
            "model": config.model,
            "created": 0,
            "owned_by": "switchyard",
            "display_name": name,
            "capabilities": { "streaming": false, "tool_calling": false, "context_window": null },
        }));
    }
    for (name, config) in runner.parse() {
        entries.push(json!({
            "id": name,
            "object": "model",
            "type": "model",
            "kind": "parse",
            "served_by": config.base_url,
            "model": config.model,
            "created": 0,
            "owned_by": "switchyard",
            "display_name": name,
            "capabilities": { "streaming": false, "tool_calling": false, "context_window": null },
        }));
    }
    for (name, config) in runner.search() {
        entries.push(json!({
            "id": name,
            "object": "model",
            "type": "model",
            "kind": "search",
            "served_by": config.base_url,
            "created": 0,
            "owned_by": "switchyard",
            "display_name": name,
            "capabilities": { "streaming": false, "tool_calling": false, "context_window": null },
        }));
    }
    entries
}

fn json_error(status: StatusCode, message: String) -> Response {
    (
        status,
        Json(json!({ "error": { "message": message, "type": "auxiliary_error" } })),
    )
        .into_response()
}

fn internal_error() -> Response {
    json_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "failed to build auxiliary response".to_string(),
    )
}

fn record(kind: &str, name: &str, outcome: &str, started: Instant) {
    let meter = global::meter("switchyard");
    meter.u64_counter("switchyard.aux_requests").build().add(
        1,
        &[
            KeyValue::new("kind", kind.to_string()),
            KeyValue::new("name", name.to_string()),
            KeyValue::new("outcome", outcome.to_string()),
        ],
    );
    meter
        .f64_histogram("switchyard.aux_duration_seconds")
        .build()
        .record(
            started.elapsed().as_secs_f64(),
            &[KeyValue::new("kind", kind.to_string())],
        );
}
