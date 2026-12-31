// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Standalone Dispatch Execution Receipt & Fallback Audit Core.
//
// Activated only when `ONECAT_DISPATCH_AUDIT=1` (cached on first check via `OnceLock`).
// Classifies hot kernel dispatches into:
//   - FastPath: intended native Tensor Core / fused fast kernel
//   - EligibleNotPreferred: intentional non-fast path (e.g. tiny edge shape or unsupported backend)
//   - UnexpectedFallback: silent scalar/generic fallback fired where a fast path was expected
//
// Note: Model-specific eligibility predicates intentionally live alongside their respective
// dispatch sites / feature PRs rather than in this standalone core module so predicates never
// drift from the compiled CUDA backend contracts.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchClass {
    FastPath,
    EligibleNotPreferred,
    UnexpectedFallback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum AuditSite {
    Qwen4QsaPrefillUnion = 0,
    Qwen4QsaPrefillFallback = 1,
    Qwen4QsaDecodeUnionHmma = 2,
    Qwen4QsaDecodeFallback = 3,
    Qwen4Dflash2CtxKvFused = 4,
    Qwen4Dflash2CtxKvUnfused = 5,
    Qwen4Dflash2SpecPagedGqa = 6,
    Qwen4Dflash2GenericPaged = 7,
    Inkling2MoeQpn2Hmma = 8,
    Inkling2MoeScalarFallback = 9,
    Mistral5DcpMqaQ16Hmma = 10,
    Mistral5DcpMqaFallback = 11,
    Qwen4GdnVerify3In1 = 12,
    Qwen4GdnGenericStep = 13,
    Qwen4LmHeadQpnCertify = 14,
    Qwen4LmHeadFallback = 15,
    Inkling2RelAttnHmma = 16,
    Inkling2RelAttnGeneric = 17,
    Mistral5LatentMoeM8DualA = 18,
    Mistral5LatentMoeM8DownGate = 19,
    Mistral5LatentMoeUnfused = 20,
    Mistral5LatentMoeRouteSumArFused = 21,
    Mistral5LatentMoeRouteSumArUnfused = 22,
}

const NUM_SITES: usize = 23;

static SITE_NAMES: [&str; NUM_SITES] = [
    "qwen4.qsa_prefill.union_hmma",
    "qwen4.qsa_prefill.generic_fallback",
    "qwen4.qsa_decode.union_hmma",
    "qwen4.qsa_decode.generic_fallback",
    "qwen4.dflash2.ctx_kv_fused_2launch",
    "qwen4.dflash2.ctx_kv_unfused_5layer",
    "qwen4.dflash2.spec_paged_gqa_fp16",
    "qwen4.dflash2.generic_paged_fallback",
    "inkling2.moe.qpn2_softcap_hmma",
    "inkling2.moe.softcap_scalar_fallback",
    "mistral5.dcp_mqa.q16_hmma",
    "mistral5.dcp_mqa.generic_fallback",
    "qwen4.gdn.verify_3in1_fused",
    "qwen4.gdn.generic_step",
    "qwen4.lm_head.qpn_certify_hmma",
    "qwen4.lm_head.generic_fallback",
    "inkling2.rel_attn.gqa_hmma_eligible",
    "inkling2.rel_attn.generic_path",
    "mistral5.latent_moe.m8_dual_a_fused",
    "mistral5.latent_moe.m8_down_gate_fused",
    "mistral5.latent_moe.unfused_proj",
    "mistral5.latent_moe.route_sum_ar_fused",
    "mistral5.latent_moe.route_sum_ar_unfused",
];

// Independent relaxed counters: suitable for low-overhead diagnostic telemetry.
// Summaries and `unexpected_fallback_total()` read each slot independently and are
// approximate snapshots under concurrent updates rather than a cross-site atomic view.
static COUNTS: [AtomicU64; NUM_SITES] = [const { AtomicU64::new(0) }; NUM_SITES];
static UNEXPECTED_COUNTS: [AtomicU64; NUM_SITES] = [const { AtomicU64::new(0) }; NUM_SITES];
static TOTAL_RECORDED: AtomicU64 = AtomicU64::new(0);

#[inline]
fn parse_env_flag(val: Option<&str>) -> bool {
    val.map(|v| {
        let trimmed = v.trim();
        trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
    })
    .unwrap_or(false)
}

/// Returns whether `ONECAT_DISPATCH_AUDIT` was enabled on first check.
/// The value is cached in a `OnceLock` for process lifetime; subsequent env mutations are ignored.
#[inline]
pub fn is_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_env_flag(std::env::var("ONECAT_DISPATCH_AUDIT").ok().as_deref()))
}

/// Record a kernel dispatch decision when `ONECAT_DISPATCH_AUDIT=1` (checks cached `OnceLock`).
#[inline]
pub fn record(site: AuditSite, class: DispatchClass, detail: &'static str) {
    if !is_enabled() {
        return;
    }
    record_slow(site, class, detail, 0, 0, 0);
}

/// Record a kernel dispatch decision with shape metadata `(m, k, n)` when `ONECAT_DISPATCH_AUDIT=1`.
#[inline]
pub fn record_shape(
    site: AuditSite,
    class: DispatchClass,
    detail: &'static str,
    m: i32,
    k: i32,
    n: i32,
) {
    if !is_enabled() {
        return;
    }
    record_slow(site, class, detail, m, k, n);
}

#[cold]
fn record_slow(
    site: AuditSite,
    class: DispatchClass,
    detail: &'static str,
    m: i32,
    k: i32,
    n: i32,
) {
    let idx = site as usize;
    let c = COUNTS[idx].fetch_add(1, Ordering::Relaxed) + 1;
    if class == DispatchClass::UnexpectedFallback {
        let u = UNEXPECTED_COUNTS[idx].fetch_add(1, Ordering::Relaxed) + 1;
        if u == 1 || (u & 0xFF) == 0 {
            tracing::warn!(
                target: "onecat_dispatch_audit",
                site = SITE_NAMES[idx],
                class = "unexpected_fallback",
                count = u,
                m,
                k,
                n,
                detail,
                "UNEXPECTED scalar/generic fallback dispatched"
            );
        }
    } else if c == 1 {
        tracing::info!(
            target: "onecat_dispatch_audit",
            site = SITE_NAMES[idx],
            class = match class {
                DispatchClass::FastPath => "fast_path",
                DispatchClass::EligibleNotPreferred => "eligible_not_preferred",
                DispatchClass::UnexpectedFallback => "unexpected_fallback",
            },
            m,
            k,
            n,
            detail,
            "first dispatch receipt recorded"
        );
    }
    let total = TOTAL_RECORDED.fetch_add(1, Ordering::Relaxed) + 1;
    if total.is_multiple_of(512) {
        log_summary();
    }
}

/// Emit an approximate snapshot summary across all registered sites.
pub fn log_summary() {
    let mut entries = Vec::with_capacity(NUM_SITES);
    let mut unexpected_total: u64 = 0;
    for i in 0..NUM_SITES {
        let c = COUNTS[i].load(Ordering::Relaxed);
        let u = UNEXPECTED_COUNTS[i].load(Ordering::Relaxed);
        unexpected_total += u;
        if c > 0 || u > 0 {
            entries.push(format!("{}:{}(unexp={})", SITE_NAMES[i], c, u));
        }
    }
    tracing::info!(
        target: "onecat_dispatch_audit",
        unexpected_total,
        receipts = %entries.join(", "),
        "dispatch_audit_summary"
    );
}

/// Return an approximate sum of unexpected fallback counts across all sites.
pub fn unexpected_fallback_total() -> u64 {
    UNEXPECTED_COUNTS
        .iter()
        .map(|a| a.load(Ordering::Relaxed))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_flag_parsing() {
        assert!(parse_env_flag(Some("1")));
        assert!(parse_env_flag(Some(" 1 ")));
        assert!(parse_env_flag(Some("true")));
        assert!(parse_env_flag(Some("TRUE")));
        assert!(parse_env_flag(Some(" True ")));
        assert!(!parse_env_flag(None));
        assert!(!parse_env_flag(Some("")));
        assert!(!parse_env_flag(Some("0")));
        assert!(!parse_env_flag(Some("false")));
        assert!(!parse_env_flag(Some("yes")));
        assert!(!parse_env_flag(Some("2")));
    }

    #[test]
    fn record_slow_updates_site_and_unexpected_counters() {
        let fast_idx = AuditSite::Qwen4QsaPrefillUnion as usize;
        let fb_idx = AuditSite::Qwen4QsaPrefillFallback as usize;
        let fast_before = COUNTS[fast_idx].load(Ordering::Relaxed);
        let fb_before = COUNTS[fb_idx].load(Ordering::Relaxed);
        let unexp_before = UNEXPECTED_COUNTS[fb_idx].load(Ordering::Relaxed);
        let total_before = TOTAL_RECORDED.load(Ordering::Relaxed);
        let global_unexp_before = unexpected_fallback_total();

        record_slow(
            AuditSite::Qwen4QsaPrefillUnion,
            DispatchClass::FastPath,
            "unit_fast",
            64,
            256,
            256,
        );
        record_slow(
            AuditSite::Qwen4QsaPrefillFallback,
            DispatchClass::EligibleNotPreferred,
            "unit_elig",
            16,
            256,
            256,
        );
        record_slow(
            AuditSite::Qwen4QsaPrefillFallback,
            DispatchClass::UnexpectedFallback,
            "unit_unexp",
            64,
            256,
            256,
        );

        assert_eq!(COUNTS[fast_idx].load(Ordering::Relaxed), fast_before + 1);
        assert_eq!(COUNTS[fb_idx].load(Ordering::Relaxed), fb_before + 2);
        assert_eq!(
            UNEXPECTED_COUNTS[fb_idx].load(Ordering::Relaxed),
            unexp_before + 1
        );
        assert_eq!(TOTAL_RECORDED.load(Ordering::Relaxed), total_before + 3);
        assert!(unexpected_fallback_total() > global_unexp_before);
        log_summary();
    }

    #[test]
    fn audit_site_table_coverage_and_gdn_verify_boundaries() {
        assert_eq!(SITE_NAMES.len(), NUM_SITES);
        for name in SITE_NAMES {
            assert!(!name.is_empty());
        }
        assert_eq!(AuditSite::Qwen4QsaPrefillUnion as usize, 0);
        assert_eq!(
            AuditSite::Mistral5LatentMoeRouteSumArUnfused as usize,
            NUM_SITES - 1
        );

        // Existing upstream `main` helper sanity check.
        assert!(crate::blocks::verify_replay_dims_eligible(
            30, 128, 128, 4, 16, 16, 8
        ));
        assert!(!crate::blocks::verify_replay_dims_eligible(
            0, 128, 128, 4, 16, 16, 8
        ));
        assert!(!crate::blocks::verify_replay_dims_eligible(
            30, 64, 128, 4, 16, 16, 8
        ));
    }
}
