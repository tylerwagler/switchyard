// SPDX-License-Identifier: Apache-2.0

//! Session-sticky routing over interchangeable targets, as a stateless [`FallThrough`]
//! composition.
//!
//! A pool of targets that serve the same model answers best when a conversation stays on
//! one of them: a model server reuses a prompt prefix only where it has seen it.
//! [`SessionHashClassifier`] ranks the targets by a hash of the session and each target's
//! name (rendezvous hashing) and selects the first. The choice needs no stored state, so a
//! rebuilt route or a restarted server keeps every session where it was, and removing a
//! target moves only that target's sessions. [`FallThrough`] lists the other targets as
//! fallbacks in their configured order.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use async_trait::async_trait;
use rand::RngExt as _;
use switchyard_protocol::{Category, ModelId, Request, Response};

use crate::algorithms::fall_through::FallThrough;
use crate::algorithms::util::affinity::retention_key;
use crate::core::algorithm::{Algorithm, Driver, RoutingIdentity};
use crate::core::classifier::{Classification, Classifier, Score};
use crate::core::state::State;
use crate::{LibsyError, Result};

/// Selects the same target for every request of a session.
///
/// A request with no session ID is keyed by its first user message. A request with
/// neither is sent to a random target.
#[derive(Default)]
pub struct SessionHashClassifier;

/// The target that `session` hashes highest with.
fn rendezvous<'a>(session: &str, targets: &'a [ModelId]) -> Option<&'a ModelId> {
    targets.iter().max_by_key(|target| {
        // `DefaultHasher::new` uses fixed keys, so the order is the same in every process.
        let mut hasher = DefaultHasher::new();
        session.hash(&mut hasher);
        target.as_str().hash(&mut hasher);
        hasher.finish()
    })
}

#[async_trait]
impl Classifier for SessionHashClassifier {
    async fn score(
        &self,
        _state: &mut State,
        request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<Response>)> {
        let targets = driver.models_for(&Category::Any);
        // A session's sub-agents stay with it: they share its prompt prefix.
        let session = match retention_key(request, true) {
            Some(RoutingIdentity::Session(session) | RoutingIdentity::Subagent { session, .. }) => {
                Some(session)
            }
            None => None,
        };
        let target = match session {
            Some(session) => rendezvous(&session, targets),
            None => targets.get(rand::rng().random_range(..targets.len().max(1))),
        }
        .ok_or(LibsyError::NoTargets)?
        .clone();
        Ok((
            Classification::Scores(vec![Score {
                confidence: 1.0,
                target,
                category: Some(Category::Any),
                target_locked: false,
            }]),
            None,
        ))
    }
}

/// Session-sticky router: a session's target first, the other targets as fallbacks.
pub struct Sticky {
    inner: FallThrough,
}

impl Sticky {
    /// Creates a sticky router. The targets are passed at runtime.
    pub fn new() -> Self {
        Self {
            inner: FallThrough::new()
                .with_name("sticky")
                .with_classifier(Arc::new(SessionHashClassifier)),
        }
    }
}

impl Default for Sticky {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Algorithm for Sticky {
    fn name(&self) -> &str {
        "sticky"
    }

    async fn route(
        self: Arc<Self>,
        driver: Driver,
        request: Request,
    ) -> Result<crate::RoutingOutcome> {
        self.inner.execute(driver, request).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    use switchyard_protocol::{Metadata, text_request};

    use crate::core::algorithm::RuntimeModels;
    use crate::core::testing::category_models;

    fn request(session: Option<&str>, text: &str) -> Request {
        Request {
            llm_request: text_request(Some("pool".to_string()), text),
            raw_request: None,
            metadata: session.map(|session| Metadata {
                session_id: Some(session.to_string()),
                ..Metadata::default()
            }),
        }
    }

    async fn candidates(targets: &[&str], request: Request) -> Result<Vec<ModelId>> {
        let algorithm: Arc<dyn Algorithm> = Arc::new(Sticky::new());
        let models = RuntimeModels::from(category_models(Category::Any, targets));
        // The router makes no model calls of its own, so nothing is served here.
        let outcome = crate::drive(algorithm, request, Arc::new(models), |_| async {
            Err(LibsyError::NoTargets)
        })
        .await?;
        Ok(outcome.selected_model_ids)
    }

    #[tokio::test]
    async fn a_session_keeps_its_target_and_lists_the_others_as_fallbacks() -> Result<()> {
        let pool = ["box-a", "box-b", "box-c"];
        let first = candidates(&pool, request(Some("s-1"), "hi")).await?;
        assert_eq!(first.len(), 3, "{first:?}");
        for turn in ["again", "and again"] {
            assert_eq!(candidates(&pool, request(Some("s-1"), turn)).await?, first);
        }
        Ok(())
    }

    #[tokio::test]
    async fn sessions_spread_over_the_pool() -> Result<()> {
        let pool = ["box-a", "box-b"];
        let mut chosen = HashSet::new();
        for session in 0..32 {
            let session = format!("session-{session}");
            chosen.insert(candidates(&pool, request(Some(&session), "hi")).await?[0].clone());
        }
        assert_eq!(chosen.len(), 2);
        Ok(())
    }

    #[tokio::test]
    async fn removing_a_target_moves_only_its_sessions() -> Result<()> {
        for session in 0..32 {
            let session = format!("session-{session}");
            let before =
                candidates(&["box-a", "box-b", "box-c"], request(Some(&session), "hi")).await?;
            let after = candidates(&["box-a", "box-b"], request(Some(&session), "hi")).await?;
            if before[0].as_str() != "box-c" {
                assert_eq!(after[0], before[0], "{session}");
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_request_without_a_session_is_keyed_by_its_first_user_message() -> Result<()> {
        let pool = ["box-a", "box-b", "box-c"];
        let first = candidates(&pool, request(None, "the same task")).await?;
        assert_eq!(
            candidates(&pool, request(None, "the same task")).await?,
            first
        );
        Ok(())
    }
}
