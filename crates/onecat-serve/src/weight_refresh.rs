// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Opt-in authenticated controls for a bounded, administrator-configured local weight refresh.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use anyhow::{Result, ensure};
use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use onecat_engine::engine::PreparedRefresh;
use serde::Deserialize;
use serde_json::json;
use tokio::sync::Mutex;

use crate::{ServeState, openai_types::openai_error, run_sleep_transition};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    max_file_bytes: u64,
    packs: Vec<PackEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PackEntry {
    alias: String,
    path: PathBuf,
    sha256: Vec<String>,
}

struct LocalPack {
    path: PathBuf,
    digests: Vec<[u8; 32]>,
}

struct Pending {
    alias: String,
    based_on: u64,
    receipt: PreparedRefresh,
}

pub(super) struct RefreshControl {
    packs: BTreeMap<String, LocalPack>,
    budget: u64,
    pending: Arc<Mutex<Option<Pending>>>,
}

fn valid_alias(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
}

fn decode_sha256(s: &str) -> Result<[u8; 32]> {
    ensure!(
        s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid SHA-256 digest"
    );
    let mut out = [0; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16)?;
    }
    Ok(out)
}

impl RefreshControl {
    pub(super) fn load(path: &Path, tp: usize) -> Result<Self> {
        let manifest: Manifest = serde_json::from_slice(&std::fs::read(path)?)?;
        ensure!(
            manifest.max_file_bytes > 0 && !manifest.packs.is_empty(),
            "weight refresh manifest requires a nonzero byte budget and packs"
        );
        let mut packs = BTreeMap::new();
        for entry in manifest.packs {
            ensure!(valid_alias(&entry.alias), "invalid pack alias");
            ensure!(entry.path.is_absolute(), "pack path must be absolute");
            let path = entry.path.canonicalize()?;
            ensure!(path.is_dir(), "pack path must be a directory");
            ensure!(
                entry.sha256.len() == tp,
                "manifest requires exactly one SHA-256 per TP rank"
            );
            let digests = entry
                .sha256
                .iter()
                .map(|s| decode_sha256(s))
                .collect::<Result<Vec<_>>>()?;
            ensure!(
                !packs.values().any(|p: &LocalPack| p.path == path),
                "multiple aliases for the same pack"
            );
            ensure!(
                packs
                    .insert(entry.alias, LocalPack { path, digests })
                    .is_none(),
                "duplicate pack alias"
            );
        }
        Ok(Self {
            packs,
            budget: manifest.max_file_bytes,
            pending: Arc::new(Mutex::new(None)),
        })
    }

    fn alias_for(&self, path: &Path) -> Option<&str> {
        self.packs
            .iter()
            .find(|(_, pack)| pack.path == path)
            .map(|(alias, _)| alias.as_str())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct AliasRequest {
    alias: String,
}

fn disabled() -> Response {
    openai_error(
        StatusCode::FORBIDDEN,
        "weight_refresh_disabled",
        "No local weight refresh manifest is configured",
    )
}

fn busy() -> Response {
    openai_error(
        StatusCode::CONFLICT,
        "weight_refresh_busy",
        "A weight refresh operation is already running",
    )
}

fn failed(error: impl std::fmt::Display) -> Response {
    tracing::warn!(%error, "weight refresh operation failed");
    openai_error(
        StatusCode::CONFLICT,
        "weight_refresh_failed",
        "Weight refresh failed; check server logs and generation status",
    )
}

pub(super) async fn status(State(state): State<ServeState>) -> Response {
    let Some(control) = state.weight_refresh.as_ref() else {
        return disabled();
    };
    let current = state.engine.weight_generation();
    let pending = control.pending.try_lock();
    let (phase, prepared) = match pending.as_ref() {
        Ok(p) => {
            if let Some(p) = p.as_ref() {
                ("prepared", Some(p.alias.as_str()))
            } else {
                ("idle", None)
            }
        }
        Err(_) => ("busy", None),
    };
    Json(json!({
        "phase": phase,
        "generation": current.as_ref().map(|g| g.generation),
        "active_alias": current.as_ref().and_then(|g| control.alias_for(&g.pack)),
        "prepared_alias": prepared,
        "sleeping": state.engine.is_sleeping(),
        "aliases": control.packs.keys().collect::<Vec<_>>(),
    }))
    .into_response()
}

pub(super) async fn prepare(
    State(state): State<ServeState>,
    Json(req): Json<AliasRequest>,
) -> Response {
    let Some(control) = state.weight_refresh.clone() else {
        return disabled();
    };
    if !control.packs.contains_key(&req.alias) {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "unknown_pack_alias",
            "Unknown configured pack alias",
        );
    }
    let Ok(mut pending) = control.pending.clone().try_lock_owned() else {
        return busy();
    };
    let engine = Arc::clone(&state.engine);
    let result = tokio::task::spawn_blocking(move || -> Result<_> {
        let current = engine.weight_generation().ok_or_else(|| anyhow::anyhow!("no active generation"))?;
        let pack = &control.packs[&req.alias];
        let receipt = engine.prepare_weight_refresh(&pack.path, control.budget, &pack.digests)?;
        ensure!(engine.weight_generation().as_ref() == Some(&current), "active generation changed");
        let bytes = receipt.verified_file_bytes;
        *pending = Some(Pending { alias: req.alias.clone(), based_on: current.generation, receipt });
        Ok(json!({"prepared_alias":req.alias,"based_on_generation":current.generation,"verified_file_bytes":bytes}))
    }).await;
    match result {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(e)) => failed(e),
        Err(e) => failed(e),
    }
}

pub(super) async fn activate(
    State(state): State<ServeState>,
    Json(req): Json<AliasRequest>,
) -> Response {
    let Some(control) = state.weight_refresh.clone() else {
        return disabled();
    };
    let Ok(mut pending) = control.pending.clone().try_lock_owned() else {
        return busy();
    };
    if pending.as_ref().is_none_or(|p| p.alias != req.alias) {
        return openai_error(
            StatusCode::CONFLICT,
            "pack_not_prepared",
            "Prepare this configured alias first",
        );
    }
    let engine = Arc::clone(&state.engine);
    let engine_check = Arc::clone(&engine);
    let timeout = Duration::from_secs(state.ops.config.drain_timeout_secs);
    let result = run_sleep_transition(Arc::clone(&state.ops),
        move || engine_check.is_sleeping(),
        move || -> Result<_> {
            let prepared = pending.take().ok_or_else(|| anyhow::anyhow!("no prepared generation"))?;
            let old = engine.weight_generation().ok_or_else(|| anyhow::anyhow!("no active generation"))?;
            ensure!(old.generation == prepared.based_on, "prepared generation is stale");
            let elapsed = engine.activate_prepared_refresh(&prepared.receipt, prepared.based_on, timeout)?;
            let new = engine.weight_generation().ok_or_else(|| anyhow::anyhow!("no committed generation"))?;
            Ok((json!({"active_alias":prepared.alias, "generation":new.generation, "activation_seconds":elapsed.as_secs_f64()}), engine.is_sleeping()))
        }).await;
    match result {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(e)) => failed(e),
        Err(e) => {
            state.ops.set_sleeping(state.engine.is_sleeping());
            failed(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn alias_and_digest_validation() {
        assert!(valid_alias("cyber-v2_0"));
        for bad in ["", "../model", "/tmp/pack", "https://model", "a b", "中文"] {
            assert!(!valid_alias(bad));
        }
        assert_eq!(decode_sha256(&"Ab".repeat(32)).unwrap(), [0xab; 32]);
        assert!(decode_sha256(&"x".repeat(64)).is_err());
        assert!(decode_sha256("abc").is_err());
        assert!(serde_json::from_str::<AliasRequest>(r#"{"alias":"a","path":"/tmp"}"#).is_err());
    }
}
