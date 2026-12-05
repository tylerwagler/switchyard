// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compatibility wrapper for loading shared runner configuration.

use std::path::Path;
use std::sync::Arc;

use switchyard_runner::Runner;

use crate::{ServerError, ServerResult, ServerState, discovery};

/// Loads a TOML deployment file and constructs the complete server state.
pub fn load_server_state(path: impl AsRef<Path>) -> ServerResult<ServerState> {
    let path = path.as_ref();
    // An unreadable or invalid file is reported by the runner's own load below.
    let plan = std::fs::read_to_string(path)
        .ok()
        .and_then(|source| switchyard_runner::discovery_plan(&source).ok().flatten());
    let discovered = match &plan {
        Some(plan) => {
            let last = plan
                .state_file
                .as_deref()
                .map(discovery::load_state)
                .unwrap_or_default();
            let discovered = discovery::read_blocking(plan, &last);
            if let Some(state_file) = &plan.state_file
                && discovered != last
            {
                discovery::save_state(state_file, &discovered);
            }
            for endpoint in &plan.endpoints {
                match discovered.get(&endpoint.target) {
                    Some(model) => {
                        tracing::info!(target = %endpoint.target, model = %model.id, "discovered target");
                    }
                    None => {
                        tracing::warn!(target = %endpoint.target, "discovered target not seen yet; its route is unpublished");
                    }
                }
            }
            discovered
        }
        None => switchyard_runner::Discovered::new(),
    };
    let runner = Runner::load_discovered(path, &discovered).map_err(ServerError::from)?;
    let mut state = ServerState::from_runner(runner)?;
    state.config_path = Some(path.to_path_buf());
    state.discovered = Arc::new(parking_lot::Mutex::new(discovered));
    Ok(state)
}
