// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request-scoped observations emitted while serving an algorithm run.

use std::sync::Arc;
use std::time::Duration;

use switchyard_protocol::{ModelId, RoutingFallbackReason, Usage};

use crate::OutcomeMetadata;

/// A model call outcome observed by the client or finalized by the host.
/// For a live stream, the client can report a successful dispatch before the stream ends.
#[derive(Clone, Debug)]
pub struct ModelCallObservation {
    /// Model selected for the completed call.
    pub selected_model: ModelId,
    /// Configured upstream that served (or failed) this call.
    ///
    /// `selected_model` names *what* was asked for; this names *which box*
    /// answered. They differ whenever one model id is served by more than one
    /// upstream, which is exactly the redundant-pair case attribution is for.
    pub upstream: Option<String>,
    /// Whether the call succeeded at the observation point.
    pub is_success: bool,
    /// Elapsed time through the observation point.
    pub duration: Duration,
    /// Time to the first decoded event, for streamed responses only.
    ///
    /// Separated from `duration` deliberately: a prefill that missed the prefix
    /// cache shows up as a large TTFB at an otherwise normal streaming rate,
    /// and one blended number hides exactly that. `None` for buffered
    /// responses, where the whole body arrives at once and there is no first
    /// token to be early or late.
    pub ttfb: Option<Duration>,
    /// Normalized usage available at the observation point.
    pub usage: Option<Usage>,
}

/// Events emitted inline while the client serves a routing request.
#[derive(Clone, Debug)]
pub enum RunObservation {
    /// Metadata attached to the completed routing outcome.
    Outcome(OutcomeMetadata),
    /// A completed model call requested by the algorithm for routing work.
    LlmCall(ModelCallObservation),
    /// A completed decision call requested by the algorithm for routing work.
    DecisionCall(ModelCallObservation),
    /// An answer attempt made from the routing outcome. A streaming attempt is
    /// reported when the client returns the stream. Terminal usage arrives in the stream.
    AnswerCall(ModelCallObservation),
    /// Routing time recorded by the `switchyard.routing_overhead_ms` metric.
    RoutingOverhead(Duration),
    /// A candidate failed and the next one was tried. Emitted per fallback
    /// hop, so a request that walks two dead candidates emits two.
    RoutingFallback(RoutingFallbackReason),
}

/// Request-scoped callback for algorithm-run observations.
///
/// The runner invokes this callback inline while resolving observations. Several
/// runs may invoke the same observer concurrently, so implementations must be
/// thread-safe, fast, and non-blocking.
pub type RunObserver = Arc<dyn Fn(RunObservation) + Send + Sync>;
