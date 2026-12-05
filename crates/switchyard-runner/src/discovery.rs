// SPDX-License-Identifier: Apache-2.0

//! Routes whose model comes from the endpoint that serves it.
//!
//! A target marked `discover = true` takes its model ID from its endpoint's model list
//! instead of from the config. A `[discovered_routes.<name>]` entry publishes such a
//! target under the ID it serves. Entries whose targets serve the same ID become one
//! route that keeps each session on one of them.
//!
//! The host reads the endpoints ([`discovery_plan`]) and passes what they serve to
//! [`Runner::from_toml_discovered`](crate::Runner::from_toml_discovered). This module
//! rewrites the config into the fixed form the rest of the runner reads, so a config
//! that uses none of this is read exactly as before.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use toml::{Table, Value};

use crate::RunnerError;

const DEFAULT_INTERVAL_SECS: u64 = 30;

/// The model one endpoint serves, as its model list reports it.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct DiscoveredModel {
    /// The served model ID, which becomes the route ID.
    pub id: String,
    /// The model's display name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The context window in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u32>,
}

/// What each discovered target serves, by target name.
pub type Discovered = BTreeMap<String, DiscoveredModel>;

/// One endpoint to read a model list from.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiscoveryEndpoint {
    /// The target whose model ID the endpoint supplies.
    pub target: String,
    /// The endpoint's model list URL.
    pub models_url: String,
    /// The environment variable holding the endpoint's API key, if it needs one.
    pub api_key_env: Option<String>,
}

/// The endpoints a config asks the host to read, and how often.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiscoveryPlan {
    /// The endpoints to read.
    pub endpoints: Vec<DiscoveryEndpoint>,
    /// The time between reads.
    pub interval: Duration,
    /// Where the host keeps what it last read, so an endpoint that is down when the
    /// server starts keeps the model it last served.
    pub state_file: Option<PathBuf>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    interval_secs: Option<u64>,
    state_file: Option<PathBuf>,
}

fn invalid(message: impl Into<String>) -> RunnerError {
    RunnerError::configuration(message.into())
}

fn parse(source: &str) -> Result<Table, RunnerError> {
    toml::from_str(source).map_err(|error| {
        RunnerError::configuration_source(format!("failed to parse TOML: {error}"), error)
    })
}

fn discover_targets(config: &Table) -> Result<BTreeSet<String>, RunnerError> {
    let mut names = BTreeSet::new();
    let Some(targets) = config.get("targets").and_then(Value::as_table) else {
        return Ok(names);
    };
    for (name, target) in targets {
        match target.get("discover") {
            None | Some(Value::Boolean(false)) => {}
            Some(Value::Boolean(true)) => {
                names.insert(name.clone());
            }
            Some(_) => {
                return Err(invalid(format!(
                    "target {name}: discover must be a boolean"
                )));
            }
        }
    }
    Ok(names)
}

fn uses_discovery(config: &Table) -> bool {
    config.contains_key("discovery")
        || config.contains_key("discovered_routes")
        || config
            .get("targets")
            .and_then(Value::as_table)
            .is_some_and(|targets| {
                targets
                    .values()
                    .any(|target| target.get("discover").is_some())
            })
}

/// The model list URL of an OpenAI- or Anthropic-style base URL.
fn models_url(base_url: &str) -> String {
    let base = base_url.trim_end_matches('/');
    if base.ends_with("/v1") {
        format!("{base}/models")
    } else {
        format!("{base}/v1/models")
    }
}

/// Returns the endpoints the config asks the host to read, or `None` when it marks no
/// target `discover = true`.
pub fn discovery_plan(source: &str) -> Result<Option<DiscoveryPlan>, RunnerError> {
    let config = parse(source)?;
    let targets = discover_targets(&config)?;
    if targets.is_empty() {
        return Ok(None);
    }
    let settings: Settings = match config.get("discovery") {
        Some(value) => value
            .clone()
            .try_into()
            .map_err(|error| invalid(format!("invalid [discovery]: {error}")))?,
        None => Settings::default(),
    };
    let interval = settings.interval_secs.unwrap_or(DEFAULT_INTERVAL_SECS);
    if interval == 0 {
        return Err(invalid(
            "[discovery] interval_secs must be greater than zero",
        ));
    }
    let mut endpoints = Vec::new();
    for target in targets {
        let client_name = config["targets"][&target]
            .get("llm_client")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid(format!("target {target} has no llm_client")))?;
        let client = config
            .get("llm_clients")
            .and_then(|clients| clients.get(client_name))
            .ok_or_else(|| {
                invalid(format!(
                    "target {target} references unknown llm client {client_name}"
                ))
            })?;
        let base_url = client
            .get("base_url")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid(format!("llm client {client_name} has no base_url")))?;
        endpoints.push(DiscoveryEndpoint {
            target,
            models_url: models_url(base_url),
            api_key_env: client
                .get("api_key_env")
                .and_then(Value::as_str)
                .map(str::to_string),
        });
    }
    Ok(Some(DiscoveryPlan {
        endpoints,
        interval: Duration::from_secs(interval),
        state_file: settings.state_file,
    }))
}

/// Rewrites a config that uses discovery into the fixed form, with `discovered` as the
/// model each target serves. A config that uses none of it is returned unchanged.
///
/// A discovered target not in `discovered` keeps its configured `id`, or its own name
/// when it has none, and its `[discovered_routes]` entries publish nothing.
pub(crate) fn resolve<'a>(
    source: &'a str,
    discovered: &Discovered,
) -> Result<Cow<'a, str>, RunnerError> {
    let Ok(mut config) = toml::from_str::<Table>(source) else {
        // The deployment parser reports the error with its position in the source.
        return Ok(Cow::Borrowed(source));
    };
    if !uses_discovery(&config) {
        return Ok(Cow::Borrowed(source));
    }
    let discover = discover_targets(&config)?;
    config.remove("discovery");
    if let Some(targets) = config.get_mut("targets").and_then(Value::as_table_mut) {
        for (name, target) in targets.iter_mut() {
            let Some(target) = target.as_table_mut() else {
                continue;
            };
            target.remove("discover");
            if !discover.contains(name) {
                continue;
            }
            if let Some(model) = discovered.get(name) {
                target.insert("id".to_string(), Value::String(model.id.clone()));
            } else if !target.contains_key("id") {
                target.insert("id".to_string(), Value::String(name.clone()));
            }
        }
    }

    let entries = match config.remove("discovered_routes") {
        Some(Value::Table(entries)) => entries,
        Some(_) => return Err(invalid("discovered_routes must be a table")),
        None => Table::new(),
    };
    let mut routes = match config.remove("routes") {
        Some(Value::Table(routes)) => routes,
        Some(_) => return Err(invalid("routes must be a table")),
        None => Table::new(),
    };
    let mut taken_ids: BTreeSet<String> = routes
        .values()
        .filter_map(|route| route.get("id").and_then(Value::as_str))
        .map(str::to_string)
        .collect();
    let mut taken_roles: BTreeSet<String> = routes
        .values()
        .filter_map(|route| route.get("role").and_then(Value::as_str))
        .map(str::to_string)
        .collect();

    // Entries are read in name order. The first entry that serves an ID names the route
    // and supplies its settings; later entries with the same ID add their targets to it.
    let mut pools: Vec<(String, Table, Vec<String>)> = Vec::new();
    let mut route_of_entry = BTreeMap::new();
    for (name, entry) in entries {
        let Value::Table(mut entry) = entry else {
            return Err(invalid(format!("discovered_routes.{name} must be a table")));
        };
        if routes.contains_key(&name) {
            return Err(invalid(format!(
                "routes.{name} and discovered_routes.{name} share a name"
            )));
        }
        for fixed in ["id", "type", "targets"] {
            if entry.contains_key(fixed) {
                return Err(invalid(format!(
                    "discovered_routes.{name}: {fixed} is set by discovery"
                )));
            }
        }
        let target = match entry.remove("target") {
            Some(Value::String(target)) => target,
            _ => return Err(invalid(format!("discovered_routes.{name} needs a target"))),
        };
        if !discover.contains(&target) {
            return Err(invalid(format!(
                "discovered_routes.{name}: target {target} is not marked discover = true"
            )));
        }
        let Some(model) = discovered.get(&target) else {
            continue;
        };
        if let Some((route, _, targets)) = pools
            .iter_mut()
            .find(|(_, settings, _)| settings["id"].as_str() == Some(model.id.as_str()))
        {
            if !targets.contains(&target) {
                targets.push(target);
            }
            route_of_entry.insert(name, route.clone());
            continue;
        }
        if !taken_ids.insert(model.id.clone()) {
            // A fixed route already owns this ID and keeps it.
            continue;
        }
        let display_name = model.name.as_deref().unwrap_or(&model.id);
        entry.insert("id".to_string(), Value::String(model.id.clone()));
        if !entry.contains_key("display_name") {
            entry.insert(
                "display_name".to_string(),
                Value::String(display_name.to_string()),
            );
        }
        if !entry.contains_key("context_window")
            && let Some(context) = model.context_length
        {
            entry.insert("context_window".to_string(), Value::Integer(context.into()));
        }
        if let Some(Value::String(description)) = entry.get_mut("description") {
            *description = description
                .replace("{name}", display_name)
                .replace("{id}", &model.id);
        }
        // A role names one route: the first to claim it keeps it.
        if let Some(role) = entry.get("role").and_then(Value::as_str)
            && !taken_roles.insert(role.to_string())
        {
            entry.remove("role");
        }
        route_of_entry.insert(name.clone(), name.clone());
        pools.push((name, entry, vec![target]));
    }
    for (name, mut settings, mut targets) in pools {
        if targets.len() == 1 {
            settings.insert("type".to_string(), Value::String("passthrough".to_string()));
            settings.insert("target".to_string(), Value::String(targets.remove(0)));
        } else {
            settings.insert("type".to_string(), Value::String("sticky".to_string()));
            settings.insert(
                "targets".to_string(),
                Value::Array(targets.into_iter().map(Value::String).collect()),
            );
        }
        routes.insert(name, Value::Table(settings));
    }
    // A default route that names an entry follows it to the route it joined, and is
    // unset while that entry publishes nothing.
    if let Some(Value::String(default_route)) = config.get("default_route")
        && !routes.contains_key(default_route)
    {
        match route_of_entry.get(default_route) {
            Some(route) => {
                config.insert("default_route".to_string(), Value::String(route.clone()));
            }
            None => {
                config.remove("default_route");
            }
        }
    }
    config.insert("routes".to_string(), Value::Table(routes));
    toml::to_string(&config)
        .map(Cow::Owned)
        .map_err(|error| invalid(format!("failed to write the resolved config: {error}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = r#"
schema_version = 1
default_route = "big"

[discovery]
interval_secs = 10
state_file = "/tmp/seen.json"

[llm_clients.a]
format = "anthropic_messages"
base_url = "http://a.test:8000"

[llm_clients.b]
format = "openai_chat"
base_url = "http://b.test:8000/v1/"
api_key_env = "B_KEY"

[targets.a]
llm_client = "a"
discover = true

[targets.b]
llm_client = "b"
discover = true

[targets.fixed]
llm_client = "b"
id = "fixed-model"

[discovered_routes.big]
target = "a"
role = "main"
description = "{name} ({id}) on box A"
strip_attribution = true

[discovered_routes.second]
target = "b"
role = "main"

[routes.bot]
id = "bot"
type = "passthrough"
target = "b"
"#;

    fn model(id: &str, name: Option<&str>, context: Option<u32>) -> DiscoveredModel {
        DiscoveredModel {
            id: id.to_string(),
            name: name.map(str::to_string),
            context_length: context,
        }
    }

    fn resolved(discovered: &Discovered) -> Table {
        toml::from_str(&resolve(CONFIG, discovered).expect("resolves")).expect("valid TOML")
    }

    #[test]
    fn a_config_without_discovery_is_returned_unchanged() {
        let source = "schema_version = 1\n[targets.t]\nid = \"m\"\nllm_client = \"c\"\n";
        assert!(matches!(
            resolve(source, &Discovered::new()),
            Ok(Cow::Borrowed(_))
        ));
        assert_eq!(discovery_plan(source).expect("plan"), None);
    }

    #[test]
    fn the_plan_lists_each_discovered_target_with_its_model_list_url() {
        let plan = discovery_plan(CONFIG).expect("plan").expect("discovery");
        assert_eq!(plan.interval, Duration::from_secs(10));
        assert_eq!(plan.state_file, Some(PathBuf::from("/tmp/seen.json")));
        assert_eq!(
            plan.endpoints,
            [
                DiscoveryEndpoint {
                    target: "a".to_string(),
                    models_url: "http://a.test:8000/v1/models".to_string(),
                    api_key_env: None,
                },
                DiscoveryEndpoint {
                    target: "b".to_string(),
                    models_url: "http://b.test:8000/v1/models".to_string(),
                    api_key_env: Some("B_KEY".to_string()),
                },
            ]
        );
    }

    #[test]
    fn each_served_model_becomes_a_route_named_by_its_id() {
        let discovered = Discovered::from([
            ("a".to_string(), model("big-1", Some("Big One"), Some(1000))),
            ("b".to_string(), model("small-1", None, None)),
        ]);
        let config = resolved(&discovered);
        assert!(!config.contains_key("discovery"));
        assert!(!config.contains_key("discovered_routes"));
        assert_eq!(config["targets"]["a"]["id"].as_str(), Some("big-1"));
        assert!(config["targets"]["a"].get("discover").is_none());
        assert_eq!(
            config["targets"]["fixed"]["id"].as_str(),
            Some("fixed-model")
        );

        let big = &config["routes"]["big"];
        assert_eq!(big["id"].as_str(), Some("big-1"));
        assert_eq!(big["type"].as_str(), Some("passthrough"));
        assert_eq!(big["target"].as_str(), Some("a"));
        assert_eq!(big["display_name"].as_str(), Some("Big One"));
        assert_eq!(big["context_window"].as_integer(), Some(1000));
        assert_eq!(
            big["description"].as_str(),
            Some("Big One (big-1) on box A")
        );
        assert_eq!(big["role"].as_str(), Some("main"));

        // The role went to the first entry that claimed it.
        let second = &config["routes"]["second"];
        assert_eq!(second["id"].as_str(), Some("small-1"));
        assert_eq!(second["display_name"].as_str(), Some("small-1"));
        assert!(second.get("role").is_none());
        assert_eq!(config["routes"]["bot"]["id"].as_str(), Some("bot"));
    }

    #[test]
    fn targets_serving_the_same_model_share_one_sticky_route() {
        let discovered = Discovered::from([
            ("a".to_string(), model("big-1", None, None)),
            ("b".to_string(), model("big-1", None, None)),
        ]);
        let config = resolved(&discovered);
        let routes = config["routes"].as_table().expect("routes");
        assert_eq!(routes.len(), 2, "{routes:?}");
        assert_eq!(routes["big"]["type"].as_str(), Some("sticky"));
        let targets: Vec<_> = routes["big"]["targets"]
            .as_array()
            .expect("targets")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert_eq!(targets, ["a", "b"]);
    }

    #[test]
    fn an_unseen_target_publishes_nothing_and_the_default_route_follows() {
        let only_b = Discovered::from([("b".to_string(), model("big-1", None, None))]);
        let config = resolved(&only_b);
        assert!(config["routes"].get("big").is_none());
        assert_eq!(config["routes"]["second"]["role"].as_str(), Some("main"));
        assert!(config.get("default_route").is_none());
        // Fixed routes can still call the unseen target.
        assert_eq!(config["targets"]["a"]["id"].as_str(), Some("a"));

        let pooled = Discovered::from([
            ("a".to_string(), model("big-1", None, None)),
            ("b".to_string(), model("big-1", None, None)),
        ]);
        let mut source = CONFIG.replace("default_route = \"big\"", "default_route = \"second\"");
        source = resolve(&source, &pooled).expect("resolves").into_owned();
        let config: Table = toml::from_str(&source).expect("valid TOML");
        assert_eq!(config["default_route"].as_str(), Some("big"));
    }

    #[test]
    fn a_fixed_route_keeps_an_id_that_an_endpoint_also_serves() {
        let discovered = Discovered::from([("a".to_string(), model("bot", None, None))]);
        let config = resolved(&discovered);
        assert!(config["routes"].get("big").is_none());
        assert_eq!(config["routes"]["bot"]["target"].as_str(), Some("b"));
    }

    #[test]
    fn an_entry_must_name_a_discovered_target() {
        let source = CONFIG.replace("target = \"b\"\nrole", "target = \"fixed\"\nrole");
        let error = resolve(&source, &Discovered::new()).expect_err("rejected");
        assert!(error.to_string().contains("not marked discover"), "{error}");
    }
}
