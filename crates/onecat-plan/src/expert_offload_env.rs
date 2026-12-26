// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Routed-expert host offload settings (GGUF packs), carried from the CLI's
// `--expert-offload-fraction` / `--expert-offload-profile` to the planner's VRAM budget and the
// rank weight loader through two environment variables, like `ONECAT_DSPARK_DIR`.

use std::path::PathBuf;

use anyhow::{Result, bail};

use crate::accel::OnecwPackProbe;

/// Share of each layer's routed experts kept in device-mapped pinned host memory (`0..=1`).
pub const EXPERT_OFFLOAD_FRACTION_ENV: &str = "ONECAT_EXPERT_OFFLOAD_FRACTION";
/// JSON routing profile choosing which experts stay on the GPU (most routed first).
pub const EXPERT_OFFLOAD_PROFILE_ENV: &str = "ONECAT_EXPERT_OFFLOAD_PROFILE";

/// Minimum KV cache (GiB per rank) the expert slot cache leaves free when it sizes its spare
/// device slots from post-load VRAM, or `off` to read offloaded experts in place only.
pub const EXPERT_CACHE_MIN_KV_ENV: &str = "ONECAT_EXPERT_CACHE_MIN_KV_GIB";
/// KV kept free by default (GiB per rank).
pub const DEFAULT_EXPERT_CACHE_MIN_KV_GIB: f32 = 1.5;

/// The expert slot cache's setting: `None` = off, else the KV bytes per rank it leaves free.
pub fn parse_expert_cache_min_kv(value: Option<&str>) -> Result<Option<u64>> {
    let gib = match value.map(str::trim).filter(|s| !s.is_empty()) {
        None => DEFAULT_EXPERT_CACHE_MIN_KV_GIB,
        Some(s) if s.eq_ignore_ascii_case("off") => return Ok(None),
        Some(s) => match s.parse::<f32>() {
            Ok(g) if g.is_finite() && (0.0..=1024.0).contains(&g) => g,
            _ => bail!("{EXPERT_CACHE_MIN_KV_ENV}='{s}' is not 'off' or a size in GiB"),
        },
    };
    Ok(Some((f64::from(gib) * (1u64 << 30) as f64) as u64))
}

/// Reads `ONECAT_EXPERT_CACHE_MIN_KV_GIB` (unset: the default).
pub fn expert_cache_min_kv_from_env() -> Result<Option<u64>> {
    parse_expert_cache_min_kv(std::env::var(EXPERT_CACHE_MIN_KV_ENV).ok().as_deref())
}

/// The offload a process was started with (`fraction == 0.0`: none).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExpertOffloadSettings {
    pub fraction: f32,
    pub profile: Option<PathBuf>,
}

impl ExpertOffloadSettings {
    /// Parses the two variables' values; an unset or empty fraction is no offload.
    pub fn parse(fraction: Option<&str>, profile: Option<PathBuf>) -> Result<Self> {
        let fraction = match fraction.map(str::trim).filter(|s| !s.is_empty()) {
            None => 0.0,
            Some(s) => {
                let Ok(f) = s.parse::<f32>() else {
                    bail!("{EXPERT_OFFLOAD_FRACTION_ENV}='{s}' is not a number");
                };
                f
            }
        };
        if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
            bail!("expert offload fraction must be in 0..=1 (got {fraction})");
        }
        Ok(Self {
            fraction,
            profile: profile.filter(|p| !p.as_os_str().is_empty()),
        })
    }

    /// Reads `ONECAT_EXPERT_OFFLOAD_FRACTION` / `ONECAT_EXPERT_OFFLOAD_PROFILE`.
    pub fn from_env() -> Result<Self> {
        let fraction = std::env::var(EXPERT_OFFLOAD_FRACTION_ENV).ok();
        let profile = std::env::var_os(EXPERT_OFFLOAD_PROFILE_ENV).map(PathBuf::from);
        Self::parse(fraction.as_deref(), profile)
    }

    pub fn enabled(&self) -> bool {
        self.fraction > 0.0
    }
}

impl OnecwPackProbe {
    /// Device bytes saved when `fraction` of each layer's GGUF experts live in host memory: the
    /// cold share of every expert tensor, less the one layer's worth a prefill stages on the GPU.
    pub(crate) fn offloaded_expert_bytes(&self, fraction: f32) -> u64 {
        let e = self.gguf_num_experts as u64;
        if e == 0 || !fraction.is_finite() || fraction <= 0.0 {
            return 0;
        }
        let cold = ((f64::from(fraction.min(1.0)) * e as f64).round() as u64).min(e);
        let host = self.gguf_expert_bytes / e * cold;
        let layers = (self.gguf_expert_tensors / 2).max(1) as u64;
        host - host / layers
    }

    /// Rank-0 arena bytes that reach the GPU: routed experts offloaded to host memory
    /// (`ONECAT_EXPERT_OFFLOAD_FRACTION`) never do.
    pub(crate) fn resident_arena_bytes(&self) -> u64 {
        let fraction = ExpertOffloadSettings::from_env().map_or(0.0, |o| o.fraction);
        self.arena_bytes
            .saturating_sub(self.offloaded_expert_bytes(fraction))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_expert_cache_min_kv() {
        let gib = 1u64 << 30;
        assert_eq!(parse_expert_cache_min_kv(None).unwrap(), Some(gib * 3 / 2));
        assert_eq!(
            parse_expert_cache_min_kv(Some(" 2 ")).unwrap(),
            Some(2 * gib)
        );
        assert_eq!(parse_expert_cache_min_kv(Some("0")).unwrap(), Some(0));
        assert_eq!(parse_expert_cache_min_kv(Some("OFF")).unwrap(), None);
        for bad in ["x", "-1", "NaN", "inf"] {
            assert!(parse_expert_cache_min_kv(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn parses_fraction_and_profile() {
        let off = ExpertOffloadSettings::parse(None, None).unwrap();
        assert!(!off.enabled());
        let on = ExpertOffloadSettings::parse(Some(" 0.32 "), Some("p.json".into())).unwrap();
        assert_eq!(on.fraction, 0.32);
        assert_eq!(on.profile, Some(PathBuf::from("p.json")));
        assert!(ExpertOffloadSettings::parse(Some(""), Some("".into())).unwrap() == off);
        for bad in ["x", "-0.1", "1.5", "NaN", "inf"] {
            assert!(
                ExpertOffloadSettings::parse(Some(bad), None).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn gguf_expert_offload_sheds_the_cold_share_of_expert_bytes() {
        let p = OnecwPackProbe {
            arena_bytes: 1 << 40,
            gguf_expert_bytes: 80 * 384 * 1_000_000,
            gguf_num_experts: 384,
            gguf_expert_tensors: 80,
            ..OnecwPackProbe::default()
        };
        assert_eq!(p.offloaded_expert_bytes(0.0), 0);
        // 40 layers: one layer's cold experts stay on the GPU as the prefill staging buffer.
        assert_eq!(p.offloaded_expert_bytes(0.25), 78 * 96 * 1_000_000);
        assert_eq!(p.offloaded_expert_bytes(0.32), 78 * 123 * 1_000_000);
        assert_eq!(p.offloaded_expert_bytes(0.40), 78 * 154 * 1_000_000);
        assert_eq!(p.offloaded_expert_bytes(f32::NAN), 0);
        assert_eq!(OnecwPackProbe::default().offloaded_expert_bytes(0.5), 0);
    }
}
