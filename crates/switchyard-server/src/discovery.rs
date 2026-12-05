// SPDX-License-Identifier: Apache-2.0

//! Reads the model each discovered target's endpoint serves, and keeps the routes in step.
//!
//! The runner turns what the endpoints serve into routes (see
//! `switchyard_runner::discovery_plan`). This module reads the endpoints when the server
//! starts and then on a timer, and installs a new route table when a served model
//! changes. An endpoint that does not answer keeps the model it last served, so its
//! route stays and its requests fail over or fail as for any unreachable target.

use std::path::Path;
use std::time::Duration;

use futures_util::future::join_all;
use serde_json::Value;
use switchyard_runner::{Discovered, DiscoveredModel, DiscoveryEndpoint, DiscoveryPlan};

use crate::ServerState;

const READ_TIMEOUT: Duration = Duration::from_secs(3);

/// The first model in an OpenAI-style model list. A model server lists the model it has
/// loaded; one that lists several is published under its first.
fn served_model(list: &Value) -> Option<DiscoveredModel> {
    let model = list.get("data")?.as_array()?.first()?;
    Some(DiscoveredModel {
        id: model
            .get("id")?
            .as_str()
            .filter(|id| !id.is_empty())?
            .to_string(),
        name: model
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .map(str::to_string),
        context_length: model
            .get("context_length")
            .and_then(Value::as_u64)
            .and_then(|context| u32::try_from(context).ok()),
    })
}

async fn read_endpoint(
    http: &reqwest::Client,
    endpoint: &DiscoveryEndpoint,
) -> Option<DiscoveredModel> {
    let mut request = http.get(&endpoint.models_url).timeout(READ_TIMEOUT);
    if let Some(key) = endpoint
        .api_key_env
        .as_deref()
        .and_then(|variable| std::env::var(variable).ok())
    {
        request = request.bearer_auth(key);
    }
    let list = async {
        request
            .send()
            .await?
            .error_for_status()?
            .json::<Value>()
            .await
    }
    .await;
    match list {
        Ok(list) => {
            let model = served_model(&list);
            if model.is_none() {
                tracing::warn!(target = %endpoint.target, "model list names no model");
            }
            model
        }
        Err(error) => {
            tracing::debug!(target = %endpoint.target, %error, "model list not read");
            None
        }
    }
}

/// Reads every endpoint of `plan` at once. `last` supplies the model of an endpoint that
/// does not answer; a target the plan no longer names is dropped.
pub(crate) async fn read(
    http: &reqwest::Client,
    plan: &DiscoveryPlan,
    last: &Discovered,
) -> Discovered {
    let read = join_all(
        plan.endpoints
            .iter()
            .map(|endpoint| read_endpoint(http, endpoint)),
    )
    .await;
    plan.endpoints
        .iter()
        .zip(read)
        .filter_map(|(endpoint, model)| {
            let model = model.or_else(|| last.get(&endpoint.target).cloned())?;
            Some((endpoint.target.clone(), model))
        })
        .collect()
}

/// Reads the endpoints from code that may or may not be running on a runtime.
pub(crate) fn read_blocking(plan: &DiscoveryPlan, last: &Discovered) -> Discovered {
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .ok()?;
                Some(runtime.block_on(async { read(&reqwest::Client::new(), plan, last).await }))
            })
            .join()
            .ok()
            .flatten()
    })
    .unwrap_or_else(|| last.clone())
}

pub(crate) fn load_state(path: &Path) -> Discovered {
    let Ok(bytes) = std::fs::read(path) else {
        return Discovered::new();
    };
    serde_json::from_slice(&bytes).unwrap_or_else(|error| {
        tracing::warn!(path = %path.display(), %error, "ignoring unreadable discovery state");
        Discovered::new()
    })
}

pub(crate) fn save_state(path: &Path, discovered: &Discovered) {
    let written = serde_json::to_vec_pretty(discovered)
        .map_err(std::io::Error::other)
        .and_then(|bytes| {
            // Renamed into place, so a reader never sees a partly written file.
            let partial = path.with_extension("tmp");
            std::fs::write(&partial, bytes)?;
            std::fs::rename(&partial, path)
        });
    if let Err(error) = written {
        tracing::warn!(path = %path.display(), %error, "discovery state not saved");
    }
}

/// The background reader, stopped when dropped.
pub(crate) struct Task(tokio::task::JoinHandle<()>);

impl Task {
    pub(crate) fn spawn(state: ServerState) -> Self {
        Self(tokio::spawn(run(state)))
    }
}

impl Drop for Task {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Re-reads the endpoints until the server stops. The config file is read again each
/// time, so a reload that adds or removes a discovered target takes effect here too.
async fn run(state: ServerState) {
    let mut wait = Duration::from_secs(30);
    loop {
        tokio::time::sleep(wait).await;
        match state.refresh_discovered().await {
            Ok(Some(interval)) => wait = interval,
            // Discovery can be turned on by a reload, so keep looking.
            Ok(None) => {}
            Err(error) => {
                tracing::error!(%error, "discovered routes not updated; keeping the current routes");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_served_model_is_the_first_listed() {
        let list = serde_json::json!({"data": [
            {"id": "model-a", "name": "Model A", "context_length": 4096},
            {"id": "model-b"},
        ]});
        assert_eq!(
            served_model(&list),
            Some(DiscoveredModel {
                id: "model-a".to_string(),
                name: Some("Model A".to_string()),
                context_length: Some(4096),
            })
        );
        assert_eq!(served_model(&serde_json::json!({"data": []})), None);
        assert_eq!(
            served_model(&serde_json::json!({"data": [{"id": ""}]})),
            None
        );
    }

    #[test]
    fn state_round_trips_and_a_missing_file_is_empty() {
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("seen.json");
        assert!(load_state(&path).is_empty());
        let discovered = Discovered::from([(
            "box".to_string(),
            DiscoveredModel {
                id: "model-a".to_string(),
                name: None,
                context_length: Some(8),
            },
        )]);
        save_state(&path, &discovered);
        assert_eq!(load_state(&path), discovered);
    }
}
