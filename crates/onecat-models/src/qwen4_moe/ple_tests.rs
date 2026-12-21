// SPDX-License-Identifier: Apache-2.0
// Unit tests for the Qwen4 PLE n-gram table decode.

use super::*;

#[test]
fn cold_parallel_ple_decode_matches_serial_and_direct_bit_for_bit() {
    let (num_rows, row_dim, eos, n) = (512usize, 128usize, 151_645i64, 2071usize);
    let bytes: Vec<u8> = (0..512 * 128).map(|i| (i % 251) as u8).collect();
    let name = format!("onecat_ple_par_{}.bin", std::process::id());
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, &bytes).unwrap();
    let mmap = MmapReadOnly::open_random(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let table = PleTable {
        mmap,
        num_rows,
        row_dim,
        eos_token_id: eos,
        multipliers: [1_000_003, 1_000_033, 1_000_037],
        head_offsets: std::array::from_fn(|h| (h as i64) * 32),
        head_vocab_sizes: [32i64; 16],
        fp8_lut: build_ple_fp8_to_fp16_lut(0.5),
    };
    let (emb_dim, qsl) = (16 * row_dim, [0usize, 36, 548, n]);
    let (mut row_offs, mut direct) = (vec![0usize; n * 16], vec![0u16; n * emb_dim]);
    for win in qsl.windows(2) {
        let mut ctx = [eos, eos];
        for tok in win[0]..win[1] {
            let is_eos = tok.is_multiple_of(101);
            let cur = if is_eos { eos } else { tok as i64 + 7 };
            let out = &mut row_offs[tok * 16..(tok + 1) * 16];
            table.compute_token_row_offs(cur, ctx[1], ctx[0], out);
            let dst = &mut direct[tok * emb_dim..(tok + 1) * emb_dim];
            table.fill_token_embedding_into(dst, cur, ctx[1], ctx[0]);
            ctx = [ctx[1], cur];
        }
    }
    let (mut serial, mut par) = (vec![0u16; n * emb_dim], vec![0u16; n * emb_dim]);
    let raw = table.mmap.as_slice();
    decode_ple_rows_serial(raw, &row_offs, row_dim, &table.fp8_lut, &mut serial);
    decode_ple_rows_parallel(raw, &row_offs, row_dim, &table.fp8_lut, &mut par, n);
    assert!(par.iter().any(|&v| v != 0));
    assert_eq!(par, serial);
    assert_eq!(par, direct);
}

#[test]
fn immediate_split_verify_ple_decode_matches_direct_across_wide_k_and_padding() {
    let (num_rows, row_dim, eos) = (512usize, 128usize, 151_645i64);
    let bytes: Vec<u8> = (0..num_rows * row_dim)
        .map(|i| ((i * 7 + 3) % 251) as u8)
        .collect();
    let name = format!("onecat_ple_sv_{}.bin", std::process::id());
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, &bytes).unwrap();
    let mmap = MmapReadOnly::open_random(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let table = PleTable {
        mmap,
        num_rows,
        row_dim,
        eos_token_id: eos,
        multipliers: [1_000_003, 1_000_033, 1_000_037],
        head_offsets: std::array::from_fn(|h| (h as i64) * 32),
        head_vocab_sizes: [32i64; 16],
        fp8_lut: build_ple_fp8_to_fp16_lut(0.5),
    };
    let emb_dim = 16 * row_dim;

    for (actual_b, eff_b, k) in [(1usize, 1usize, 15usize), (1, 2, 11), (2, 4, 7)] {
        let k1 = k + 1;
        let total = eff_b * k1;
        let anchors: Vec<i32> = (0..actual_b).map(|s| 100 + s as i32).collect();
        let drafts: Vec<i32> = (0..actual_b * k).map(|i| 200 + i as i32).collect();
        let mut state_slots: Vec<i32> = (0..actual_b).map(|s| s as i32).collect();
        let dummy_slot = (eff_b * k1 + actual_b) as i32;
        state_slots.resize(eff_b, dummy_slot);
        let mut out_slots = vec![dummy_slot; total];
        for s in 0..actual_b {
            for j in 0..k1 {
                out_slots[s * k1 + j] = (actual_b + s * k1 + j) as i32;
            }
        }
        let num_ctx = (dummy_slot as usize) + 1;
        let init_ctxs = |n: usize| -> Vec<[AtomicI64; 2]> {
            (0..n)
                .map(|i| {
                    [
                        AtomicI64::new(if i == 0 { eos } else { i as i64 + 10 }),
                        AtomicI64::new(i as i64 + 20),
                    ]
                })
                .collect()
        };
        let ctx_ref = init_ctxs(num_ctx);
        let ctx_fast = init_ctxs(num_ctx);

        // Reference per-token fill
        let mut expected = vec![0u16; total * emb_dim];
        for (s, &slot) in state_slots.iter().enumerate().take(eff_b) {
            let mut ctx = [
                ctx_ref[slot as usize][0].load(std::sync::atomic::Ordering::Acquire),
                ctx_ref[slot as usize][1].load(std::sync::atomic::Ordering::Acquire),
            ];
            for j in 0..k1 {
                let tok = s * k1 + j;
                let cur = if s >= actual_b {
                    0i64
                } else if j == 0 {
                    anchors[s] as i64
                } else {
                    drafts[s * k + (j - 1)] as i64
                };
                table.fill_token_embedding_into(
                    &mut expected[tok * emb_dim..(tok + 1) * emb_dim],
                    cur,
                    ctx[1],
                    ctx[0],
                );
                ctx = [ctx[1], cur];
                let out_s = out_slots[tok] as usize;
                ctx_ref[out_s][0].store(ctx[0], std::sync::atomic::Ordering::Release);
                ctx_ref[out_s][1].store(ctx[1], std::sync::atomic::Ordering::Release);
            }
        }

        // Two-pass immediate fill (same logic as `fill_split_verify_immediate_buf`)
        let mut row_offs = vec![0usize; total * 16];
        for (s, &slot) in state_slots.iter().enumerate().take(eff_b) {
            let mut ctx = [
                ctx_fast[slot as usize][0].load(std::sync::atomic::Ordering::Acquire),
                ctx_fast[slot as usize][1].load(std::sync::atomic::Ordering::Acquire),
            ];
            for j in 0..k1 {
                let tok = s * k1 + j;
                let cur = if s >= actual_b {
                    0i64
                } else if j == 0 {
                    anchors[s] as i64
                } else {
                    drafts[s * k + (j - 1)] as i64
                };
                table.compute_token_row_offs(
                    cur,
                    ctx[1],
                    ctx[0],
                    &mut row_offs[tok * 16..(tok + 1) * 16],
                );
                ctx = [ctx[1], cur];
                let out_s = out_slots[tok] as usize;
                ctx_fast[out_s][0].store(ctx[0], std::sync::atomic::Ordering::Release);
                ctx_fast[out_s][1].store(ctx[1], std::sync::atomic::Ordering::Release);
            }
        }
        let mut actual = vec![0u16; total * emb_dim];
        decode_ple_rows_serial(
            table.mmap.as_slice(),
            &row_offs,
            row_dim,
            &table.fp8_lut,
            &mut actual,
        );
        assert_eq!(
            actual, expected,
            "mismatch for actual_b={actual_b} eff_b={eff_b} k={k}"
        );
        for slot in 0..num_ctx {
            assert_eq!(
                [
                    ctx_fast[slot][0].load(std::sync::atomic::Ordering::Acquire),
                    ctx_fast[slot][1].load(std::sync::atomic::Ordering::Acquire),
                ],
                [
                    ctx_ref[slot][0].load(std::sync::atomic::Ordering::Acquire),
                    ctx_ref[slot][1].load(std::sync::atomic::Ordering::Acquire),
                ]
            );
        }
    }
}
