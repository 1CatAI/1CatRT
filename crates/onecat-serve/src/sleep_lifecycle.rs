// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.2 — Client-disconnect-safe `/v1/sleep` and `/v1/wake` transition lifecycle helpers.

use std::sync::Arc;

use crate::ServeState;
use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::json;

use crate::openai_types::openai_error;
use crate::ops_middleware::OpsState;

struct SleepTransitionGuard(Arc<OpsState>);

impl Drop for SleepTransitionGuard {
    fn drop(&mut self) {
        self.0.set_sleep_in_progress(false);
    }
}

/// Runs a blocking sleep/wake transition while keeping `SleepTransitionGuard` and `ops.set_sleeping`
/// inside the `spawn_blocking` task so an HTTP client disconnect mid-transition never desynchronizes
/// `OpsState::sleeping` from engine state.
pub(crate) async fn run_sleep_transition<T, E, F, S>(
    ops: Arc<OpsState>,
    is_sleeping_now: S,
    transition_fn: F,
) -> Result<Result<T, E>, tokio::task::JoinError>
where
    T: Send + 'static,
    E: Send + 'static,
    F: FnOnce() -> Result<(T, bool), E> + Send + 'static,
    S: FnOnce() -> bool + Send + 'static,
{
    ops.set_sleep_in_progress(true);
    let guard = SleepTransitionGuard(Arc::clone(&ops));
    tokio::task::spawn_blocking(move || {
        let _guard = guard;
        match transition_fn() {
            Ok((report, sleeping)) => {
                ops.set_sleeping(sleeping);
                Ok(report)
            }
            Err(err) => {
                ops.set_sleeping(is_sleeping_now());
                Err(err)
            }
        }
    })
    .await
}

pub(crate) fn map_lifecycle_error(err: &str, default_type: &'static str, action: &str) -> Response {
    if err.contains("lora_in_use:") {
        openai_error(StatusCode::CONFLICT, "lora_in_use", err)
    } else if err.contains("pp_size == 1") || err.contains("only supported") {
        openai_error(StatusCode::NOT_IMPLEMENTED, "not_implemented", err)
    } else if err.contains("unavailable") {
        openai_error(StatusCode::SERVICE_UNAVAILABLE, "engine_unavailable", err)
    } else {
        openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            default_type,
            format!("failed to {action}: {err}"),
        )
    }
}

pub(super) async fn sleep_handler(State(state): State<ServeState>) -> Response {
    if !state.engine.is_alive() {
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine_unavailable",
            "Inference engine is unavailable",
        );
    }
    let engine = Arc::clone(&state.engine);
    let engine_chk = Arc::clone(&state.engine);
    let res = run_sleep_transition(
        Arc::clone(&state.ops),
        move || engine_chk.is_sleeping(),
        move || {
            engine.sleep().map(|report| {
                let sleeping = report.sleeping;
                (report, sleeping)
            })
        },
    )
    .await;
    match res {
        Ok(Ok(report)) => (StatusCode::OK, Json(report)).into_response(),
        Ok(Err(e)) => map_lifecycle_error(&e.to_string(), "sleep_error", "enter sleep mode"),
        Err(e) => {
            state.ops.set_sleeping(state.engine.is_sleeping());
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "sleep_error",
                format!("sleep task failed: {e}"),
            )
        }
    }
}

pub(super) async fn wake_handler(State(state): State<ServeState>) -> Response {
    if !state.engine.is_alive() {
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine_unavailable",
            "Inference engine is unavailable",
        );
    }
    let engine = Arc::clone(&state.engine);
    let engine_chk = Arc::clone(&state.engine);
    let res = run_sleep_transition(
        Arc::clone(&state.ops),
        move || engine_chk.is_sleeping(),
        move || {
            engine.wake().map(|report| {
                let sleeping = report.sleeping;
                (report, sleeping)
            })
        },
    )
    .await;
    match res {
        Ok(Ok(report)) => (StatusCode::OK, Json(report)).into_response(),
        Ok(Err(e)) => map_lifecycle_error(&e.to_string(), "wake_error", "wake from sleep mode"),
        Err(e) => {
            state.ops.set_sleeping(state.engine.is_sleeping());
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "wake_error",
                format!("wake task failed: {e}"),
            )
        }
    }
}

pub(super) async fn sleep_status_handler(State(state): State<ServeState>) -> Response {
    let sleeping = state.engine.is_sleeping();
    state.ops.set_sleeping(sleeping);
    (StatusCode::OK, Json(json!({ "sleeping": sleeping }))).into_response()
}
