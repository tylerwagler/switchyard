// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Named route table and server-facing route metadata.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use libsy::RoutingOutcome;
use serde_json::Value;
use switchyard_costs::Pricing;
use switchyard_llm_client::TranslatingLlmClient;
use switchyard_protocol::{ModelId, WireFormat};

use crate::config;
use crate::{
    CacheConfig, EmbeddingsConfig, ModelCapabilities, ParseConfig, RerankConfig, ResolvedWebSearch,
    Route, RunnerError, SafeguardsJudge, SearchConfig,
};

/// Immutable named route table.
#[derive(Clone)]
pub struct Runner {
    routes: Vec<(ModelId, Route)>,
    /// Route serving models that match no route id. Without it an unrecognized
    /// model is a hard 404, so every id a client might send has to be
    /// enumerated up front.
    default_route: Option<ModelId>,
    fallback_base_url: Option<String>,
    web_search: Option<ResolvedWebSearch>,
    safeguards: Option<SafeguardsJudge>,
    embeddings: BTreeMap<String, EmbeddingsConfig>,
    rerank: BTreeMap<String, RerankConfig>,
    parse: BTreeMap<String, ParseConfig>,
    search: BTreeMap<String, SearchConfig>,
    cache: BTreeMap<String, CacheConfig>,
    /// Configured llm client name -> base URL, for liveness probing. Every
    /// other surface is retrospective: this is what answers "is that box
    /// reachable right now", which is the question an outage actually raises.
    upstreams: BTreeMap<String, String>,
    provider_api_keys: Vec<String>,
    model_properties_probes: BTreeMap<ModelId, ModelPropertiesProbe>,
}

/// Borrowed model metadata returned while listing routes.
pub struct ModelInfo<'a> {
    pub id: &'a ModelId,
    pub algorithm: &'a str,
    pub capabilities: ModelCapabilities,
    /// Configured display name; the listing falls back to the id.
    pub display_name: Option<&'a str>,
    /// Configured one-line description.
    pub description: Option<&'a str>,
    /// Configured role, such as `main` or `small`, for clients that pick models by role.
    pub role: Option<&'a str>,
    /// Base URLs of the upstreams serving this route, deduplicated.
    pub base_urls: Vec<&'a str>,
}

/// Fully resolved routing decision.
pub struct DecisionDescription {
    pub selected: DecisionTarget,
    pub fallbacks: Vec<DecisionTarget>,
    /// Metadata the algorithm attached to the routing outcome, if any.
    pub metadata: Option<libsy::OutcomeMetadata>,
}

/// Non-secret configured target details returned by the decision endpoint.
#[derive(Clone)]
pub struct DecisionTarget {
    pub target: String,
    pub model: ModelId,
    pub format: WireFormat,
    pub base_url: String,
    pub extra_body: BTreeMap<String, Value>,
    /// Effort the target forces, so a caller that dispatches the call itself can apply it.
    pub reasoning_effort: Option<String>,
}

#[derive(Clone)]
pub(crate) struct ModelPropertiesProbe {
    pub(crate) model: ModelId,
    pub(crate) format: WireFormat,
    pub(crate) client: Arc<TranslatingLlmClient>,
}

impl Runner {
    /// Loads and validates a version-1 deployment TOML file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, RunnerError> {
        config::load_runner(path, &crate::Discovered::new())
    }

    /// Loads a deployment file whose discovered targets serve the models in `discovered`.
    pub fn load_discovered(
        path: impl AsRef<Path>,
        discovered: &crate::Discovered,
    ) -> Result<Self, RunnerError> {
        config::load_runner(path, discovered)
    }

    /// Loads and validates a version-1 deployment TOML document.
    ///
    /// Use [`Self::load`] when the deployment is stored in a file.
    pub fn from_toml(source: &str) -> Result<Self, RunnerError> {
        config::runner_from_toml(source)
    }

    /// Loads a deployment whose discovered targets serve the models in `discovered`.
    pub fn from_toml_discovered(
        source: &str,
        discovered: &crate::Discovered,
    ) -> Result<Self, RunnerError> {
        config::runner_from_toml_discovered(source, discovered)
    }

    /// Builds a runner from named routes in caller-provided order.
    /// Pre-condition: There must be at least one route.
    pub fn new(routes: Vec<(ModelId, Route)>) -> Self {
        Self {
            routes,
            default_route: None,
            fallback_base_url: None,
            web_search: None,
            safeguards: None,
            embeddings: BTreeMap::new(),
            rerank: BTreeMap::new(),
            parse: BTreeMap::new(),
            search: BTreeMap::new(),
            cache: BTreeMap::new(),
            upstreams: BTreeMap::new(),
            provider_api_keys: Vec::new(),
            model_properties_probes: BTreeMap::new(),
        }
    }

    pub(crate) fn with_default_route(mut self, default_route: Option<ModelId>) -> Self {
        self.default_route = default_route;
        self
    }

    /// Registers deployment-owned API keys for serving-surface output redaction.
    /// TOML loading registers these automatically; programmatic hosts must supply them.
    pub fn with_provider_api_keys(mut self, keys: Vec<String>) -> Self {
        self.provider_api_keys = keys;
        self
    }

    /// Returns deployment-owned secrets for serving-surface output redactors.
    pub fn provider_api_keys(&self) -> &[String] {
        &self.provider_api_keys
    }

    pub(crate) fn with_fallback_url(mut self, fallback_base_url: Option<String>) -> Self {
        self.fallback_base_url = fallback_base_url;
        self
    }

    pub(crate) fn with_web_search(mut self, web_search: Option<ResolvedWebSearch>) -> Self {
        self.web_search = web_search;
        self
    }

    pub(crate) fn with_safeguards(mut self, safeguards: Option<SafeguardsJudge>) -> Self {
        self.safeguards = safeguards;
        self
    }

    pub(crate) fn with_embeddings(
        mut self,
        embeddings: BTreeMap<String, EmbeddingsConfig>,
    ) -> Self {
        self.embeddings = embeddings;
        self
    }

    pub(crate) fn with_rerank(mut self, rerank: BTreeMap<String, RerankConfig>) -> Self {
        self.rerank = rerank;
        self
    }

    pub(crate) fn with_parse(mut self, parse: BTreeMap<String, ParseConfig>) -> Self {
        self.parse = parse;
        self
    }

    pub(crate) fn with_search(mut self, search: BTreeMap<String, SearchConfig>) -> Self {
        self.search = search;
        self
    }

    pub(crate) fn with_cache(mut self, cache: BTreeMap<String, CacheConfig>) -> Self {
        self.cache = cache;
        self
    }

    pub(crate) fn with_upstreams(mut self, upstreams: BTreeMap<String, String>) -> Self {
        self.upstreams = upstreams;
        self
    }

    /// Configured llm clients as (name, base URL), for liveness probing.
    pub fn upstreams(&self) -> &BTreeMap<String, String> {
        &self.upstreams
    }

    pub(crate) fn with_model_properties_probes(
        mut self,
        probes: BTreeMap<ModelId, ModelPropertiesProbe>,
    ) -> Self {
        self.model_properties_probes = probes;
        self
    }

    /// Returns the resolved hosted web-search settings, if enabled.
    pub fn web_search(&self) -> Option<&ResolvedWebSearch> {
        self.web_search.as_ref()
    }

    /// The judge for Claude Code's server-side auto mode check, if configured.
    pub fn safeguards(&self) -> Option<&SafeguardsJudge> {
        self.safeguards.as_ref()
    }

    /// Named embeddings backends (`[embeddings.*]`).
    pub fn embeddings(&self) -> &BTreeMap<String, EmbeddingsConfig> {
        &self.embeddings
    }

    /// Named rerank backends (`[rerank.*]`).
    pub fn rerank(&self) -> &BTreeMap<String, RerankConfig> {
        &self.rerank
    }

    /// Named document-parse backends (`[parse.*]`).
    pub fn parse(&self) -> &BTreeMap<String, ParseConfig> {
        &self.parse
    }

    /// Named search endpoints (`[search.*]`).
    pub fn search(&self) -> &BTreeMap<String, SearchConfig> {
        &self.search
    }

    /// Named cache backends (`[cache.*]`).
    pub fn cache(&self) -> &BTreeMap<String, CacheConfig> {
        &self.cache
    }

    /// Returns the route registered for a model, falling back to the
    /// configured default route when the id matches none.
    ///
    /// Every caller resolves through here -- the server and the Relay plugin
    /// alike -- so the default applies uniformly.
    pub fn route(&self, model: &str) -> Option<&Route> {
        self.exact_route(model).or_else(|| {
            self.default_route
                .as_ref()
                .and_then(|id| self.exact_route(id.as_str()))
        })
    }

    /// Route registered under exactly this id, ignoring the default.
    /// `/v1/models` advertises the configured ids only: a default route must
    /// not make the gateway claim it serves every id in existence.
    pub fn exact_route(&self, model: &str) -> Option<&Route> {
        self.routes
            .iter()
            .find(|(id, _)| id.as_str() == model)
            .map(|(_, route)| route)
    }

    /// The configured default route id, if any.
    pub fn default_route(&self) -> Option<&ModelId> {
        self.default_route.as_ref()
    }

    /// Shares the deployment's rate table with its routing algorithms.
    pub fn set_pricing(&mut self, pricing: Arc<Pricing>) {
        for (_, route) in &mut self.routes {
            route.set_pricing(Arc::clone(&pricing));
        }
    }

    /// Iterates over configured routes in caller-provided order.
    pub fn models(&self) -> impl Iterator<Item = ModelInfo<'_>> {
        self.routes.iter().map(|(id, route)| ModelInfo {
            id,
            algorithm: route.algorithm_name(),
            capabilities: route.capabilities().clone(),
            display_name: route.display_name(),
            description: route.description(),
            role: route.role(),
            base_urls: {
                let mut urls: Vec<&str> = route.base_urls().collect();
                urls.sort_unstable();
                urls.dedup();
                urls
            },
        })
    }

    /// Reads one route's configured local backend properties without exposing its credentials.
    pub async fn model_properties(&self, model: &str, timeout: Duration) -> Option<Value> {
        let probe = self.model_properties_probes.get(model)?;
        probe
            .client
            .get_model_properties(&probe.model, probe.format, timeout)
            .await
            .ok()
    }

    /// Returns the validated API root used for unmatched HTTP requests.
    pub fn fallback_base_url(&self) -> Option<&str> {
        self.fallback_base_url.as_deref()
    }

    /// Resolves an outcome to configured target names and non-secret client settings.
    pub fn describe_decision(
        &self,
        model: &ModelId,
        outcome: &RoutingOutcome,
    ) -> Option<DecisionDescription> {
        let route = self.route(model.as_str())?;
        let resolve = |selected: &ModelId| {
            let mut target = route.decision_target(selected)?;
            let mut url = reqwest::Url::parse(&target.base_url).ok()?;
            let query: Vec<_> = url
                .query_pairs()
                .filter(|(name, _)| !matches!(name.as_ref(), "key" | "api_key"))
                .map(|(name, value)| (name.into_owned(), value.into_owned()))
                .collect();
            if query.len() != url.query_pairs().count() {
                url.set_query(None);
                if !query.is_empty() {
                    url.query_pairs_mut().extend_pairs(query);
                }
                // Only the returned metadata changes; inference still needs its credentials.
                target.base_url = url.into();
            }
            Some(target)
        };
        let mut model_ids = outcome.selected_model_ids.iter();
        Some(DecisionDescription {
            selected: resolve(model_ids.next()?)?,
            fallbacks: model_ids.map(resolve).collect::<Option<Vec<_>>>()?,
            metadata: outcome.metadata.clone(),
        })
    }
}
