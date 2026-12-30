// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use axum::Json;
use axum::extract::State;
use onecat_engine::EngineStats;
use serde_json::{Value, json};

use crate::ServeState;
use crate::ops_middleware::{OpsState, health_status};

const ENGINE: &str = "1CatRT";
const VERSION: &str = env!("CARGO_PKG_VERSION");

pub(crate) async fn version() -> Json<Value> {
    Json(json!({ "version": VERSION }))
}

pub(crate) async fn props(State(state): State<ServeState>) -> Json<Value> {
    let plan = state.engine.plan();
    Json(json!({
        "engine": ENGINE,
        "engine_version": VERSION,
        "build_info": VERSION,
        "model_alias": state.served_name,
        "default_generation_settings": { "n_ctx": plan.max_context },
        "total_slots": plan.max_concurrency,
        "modalities": { "vision": state.engine.has_vision_tower() },
        "quant": plan.quant_scheme.as_str(),
        "kv": plan.kv_codec.as_str(),
        "prefill": plan.prefill_chunk,
        "prefix_cache": plan.enable_prefix_cache,
        "spec": plan.accel.spec.active,
    }))
}

// Use the same normalized key for startup hashing and request-time disclosure.
pub(crate) fn build_info_enabled(ops: &OpsState) -> bool {
    ops.config
        .api_key
        .as_deref()
        .is_some_and(|key| !key.trim().is_empty())
}

pub(crate) async fn telemetry(State(state): State<ServeState>) -> Json<Value> {
    let mut body = snapshot(&state.served_name, &state.engine.stats(), &state.ops);
    if build_info_enabled(&state.ops) {
        add_build_info(&mut body, state.engine.fingerprints());
    }
    Json(body)
}

fn add_build_info(body: &mut Value, files: &onecat_engine::fingerprints::Fingerprints) {
    for (name, value) in [
        (
            "engine_build",
            option_env!("ONECAT_SOURCE_COMMIT").filter(|s| !s.is_empty()),
        ),
        ("engine_binary_sha256", files.binary.as_deref()),
        ("engine_backend_sha256", files.backend.as_deref()),
    ] {
        if let Some(value) = value {
            body[name] = json!(value);
        }
    }
}

// Select individual fields so Studio paths and request data stay out of the snapshot.
fn snapshot(model: &str, st: &EngineStats, ops: &OpsState) -> Value {
    let (_, status) = health_status(ops);
    json!({
        "engine": ENGINE,
        "engine_version": VERSION,
        "model": model,
        "status": status,
        "sleeping": ops.is_sleeping(),
        "inflight": ops.inflight(),
        "running_reqs": st.running_reqs,
        "waiting_reqs": st.waiting_reqs,
        "prompt_tokens_total": st.total_prompt_tokens,
        "decode_tokens_total": st.total_completion_tokens,
        "http_prompt_tokens_total": ops.metrics.served_prompt_tokens(),
        "http_completion_tokens_total": ops.metrics.served_completion_tokens(),
        "last_prefill_tps": st.last_prefill_tps,
        "last_decode_tps": st.last_decode_tps,
        "kv_blocks_free": st.kv_blocks_free,
        "kv_blocks_total": st.kv_blocks_total,
        "kv_util": st.kv_util,
        "prefix_cache_hit_tokens": st.prefix_cache_hit_tokens,
        "prefix_cache_total_prompt_tokens": st.prefix_cache_total_prompt_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::ServeMetrics;
    use std::sync::Arc;

    #[test]
    fn build_info_requires_a_nonblank_key() {
        for (key, enabled) in [
            (None, false),
            (Some(""), false),
            (Some(" \t "), false),
            (Some("fixture"), true),
        ] {
            let config = crate::ServeOpsConfig {
                api_key: key.map(str::to_owned),
                ..Default::default()
            };
            let ops = OpsState::new(config, Arc::new(ServeMetrics::new()));
            assert_eq!(build_info_enabled(&ops), enabled);
        }
    }

    #[test]
    fn unavailable_digests_are_absent() {
        let mut body = json!({"model":"fixture"});
        add_build_info(&mut body, &Default::default());
        assert_eq!(body["model"], "fixture");
        assert!(body.get("engine_binary_sha256").is_none());
        assert!(body.get("engine_backend_sha256").is_none());
        if let Some(commit) = body.get("engine_build") {
            let commit = commit.as_str().unwrap();
            assert_eq!(commit.len(), 40);
            assert!(
                commit
                    .bytes()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
            );
        }
    }

    #[test]
    fn snapshot_distinguishes_a_sleeping_engine_from_an_unavailable_one() {
        let ops = OpsState::new(Default::default(), Arc::new(ServeMetrics::new()));
        ops.set_sleeping(true);
        let stats = EngineStats::default();
        let body = snapshot("test-model", &stats, &ops);
        assert_eq!(body["status"], "ok");
        assert_eq!(body["sleeping"], true);
        ops.set_engine_unavailable(true);
        assert_eq!(
            snapshot("test-model", &stats, &ops)["status"],
            "unavailable"
        );
    }

    #[test]
    fn snapshot_separates_engine_work_from_http_usage() {
        let ops = OpsState::new(Default::default(), Arc::new(ServeMetrics::new()));
        ops.metrics.record_tokens(128, 8);
        let stats = EngineStats {
            total_prompt_tokens: 32,
            total_completion_tokens: 7,
            prefix_cache_hit_tokens: 96,
            prefix_cache_total_prompt_tokens: 128,
            ..Default::default()
        };
        let body = snapshot("test-model", &stats, &ops);
        assert_eq!(body["prompt_tokens_total"], 32);
        assert_eq!(body["decode_tokens_total"], 7);
        assert_eq!(body["http_prompt_tokens_total"], 128);
        assert_eq!(body["http_completion_tokens_total"], 8);
        assert_eq!(body["prefix_cache_hit_tokens"], 96);
    }
}
