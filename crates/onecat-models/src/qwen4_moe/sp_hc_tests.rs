// SPDX-License-Identifier: Apache-2.0
// Unit tests for Qwen4-MoE TP2/TP4 SP-HC eligibility and layer tap helpers.

use super::super::shared::qwen4_allow_m8_decode_proj;
use super::{sp_hc_dims_eligible, sp_hc_min_rows, tp4_sp_hc_dims_eligible, tp4_sp_hc_min_rows};

#[test]
fn sp_hc_min_rows_matches_minimum_across_all_ranks_for_tp2_and_tp4() {
    for tp_size in [2usize, 4usize] {
        for num_tokens in 0..=512usize {
            let sp_lt = num_tokens.div_ceil(tp_size);
            let min_across_ranks = (0..tp_size)
                .map(|rank| num_tokens.saturating_sub(rank * sp_lt).min(sp_lt))
                .min()
                .unwrap_or(0);
            assert_eq!(
                sp_hc_min_rows(num_tokens, tp_size),
                min_across_ranks,
                "tp_size={tp_size} num_tokens={num_tokens}"
            );
        }
    }
    assert_eq!(sp_hc_min_rows(128, 0), 0);
    // TP=4 regression guard for tokens where ranks 0..2 had >=32 while rank 3 had <32.
    for deadlocking_tokens in [129usize, 130, 133] {
        assert!(tp4_sp_hc_min_rows(deadlocking_tokens) < 32);
    }
    assert_eq!(tp4_sp_hc_min_rows(128), 32);
    assert_eq!(tp4_sp_hc_min_rows(131), 32);
    assert_eq!(tp4_sp_hc_min_rows(132), 33);
    assert_eq!(tp4_sp_hc_min_rows(134), 32);

    // TP=2 exact floor(num_tokens / 2) for rank 1 (no deadlocking odd-token holes >= 128).
    assert_eq!(sp_hc_min_rows(127, 2), 63);
    assert_eq!(sp_hc_min_rows(128, 2), 64);
    assert_eq!(sp_hc_min_rows(129, 2), 64);
    assert_eq!(sp_hc_min_rows(130, 2), 65);
}

#[test]
fn tp4_sp_hc_dims_unlocks_qwen4_mtp4_and_flash_next_48l() {
    let ok = |h: i32, lora: i32, mtp: bool, nt: i32, max_t: usize| {
        let hb = max_t * (h as usize) * 2;
        tp4_sp_hc_dims_eligible(h, 4, lora, 4 * h, mtp, nt, max_t, (hb, 4 * hb, 4 * hb))
    };
    assert!(ok(2048, 256, true, 4096, 4096)); // Qwen4-35B MTP4
    assert!(ok(2560, 320, true, 4096, 4096)); // Flash-Next 48L MTP5
    assert!(!ok(2560, 320, true, 4095, 4095)); // non-mul4 padding overflow
    assert!(!ok(2560, 320, true, 129, 4096)); // rank-3 <32 guard
    assert!(!ok(2560, 320, true, 16384, 16384)); // >16 MiB AG cap
    assert!(!ok(2564, 320, false, 512, 4096)); // H % 8 != 0
    // Insufficient `d_hyper` rejects HC-MTP gather while non-MTP remains allowed.
    let small_h = (4096 * 2560 * 2, 1024 * 10240 * 2, 4096 * 10240 * 2);
    let chk = |m: bool| tp4_sp_hc_dims_eligible(2560, 4, 320, 10240, m, 4096, 4096, small_h);
    assert!(!chk(true) && chk(false));
}

#[test]
fn sp_hc_dims_rejects_tp2_pcie_and_unsupported_tp_sizes() {
    let ok = |tp: usize, h: i32, lora: i32, mtp: bool, nt: i32, max_t: usize| {
        let hb = max_t * (h as usize) * 2;
        sp_hc_dims_eligible(tp, h, 4, lora, 4 * h, mtp, nt, max_t, (hb, 4 * hb, 4 * hb))
    };
    // TP=2 stays off SP-HC: on PCIe Gen3 x16 (10.6 GB/s), 78 extra 8 MiB AllGathers/chunk
    // cost more (~60 ms) than halving HBM2 mHC saves (~30 ms). Only TP=4 NVLink enables SP-HC.
    for non_tp4 in [0usize, 1, 2, 3, 8] {
        assert!(!ok(non_tp4, 2048, 256, false, 128, 4096));
        assert!(!ok(non_tp4, 2048, 256, false, 4096, 4096));
    }
}

#[test]
fn m8_decode_proj_only_activates_for_decode_and_verify_never_prefill_blocks() {
    for q in [1, 2, 4, 5, 6, 8] {
        assert!(qwen4_allow_m8_decode_proj(true, q));
        assert!(!qwen4_allow_m8_decode_proj(false, q));
    }
    // Cached 16/32-token prefix prefill chunks must stay in FP16 to match M=48/64/4096.
    for q in [9, 16, 32, 48, 64, 4096] {
        assert!(!qwen4_allow_m8_decode_proj(true, q));
        assert!(!qwen4_allow_m8_decode_proj(false, q));
    }
}
