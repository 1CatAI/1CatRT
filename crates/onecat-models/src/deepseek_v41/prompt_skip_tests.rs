// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Which rows of a prompt pass go on past layer 20, and where they end up.

use onecat_plan::ModelFamily;

use super::super::types::{DSV41_CAND_SOURCE_LAYER, DSV41_SLIDING_WINDOW};
use super::KeptRows;
use crate::StepInput;

/// A pass over `(first position, tokens, first position that needs every layer)` of each prompt.
fn pass(prompts: &[(i32, i32, i32)]) -> StepInput {
    let mut query_start_loc = vec![0];
    let mut positions = Vec::new();
    for &(first, tokens, _) in prompts {
        positions.extend(first..first + tokens);
        query_start_loc.push(positions.len() as i32);
    }
    let num_seqs = prompts.len() as i32;
    let num_tokens = positions.len() as i32;
    StepInput {
        token_ids: vec![1; positions.len()],
        slot_mapping: Vec::new(),
        block_table: Vec::new(),
        max_blocks_per_seq: 0,
        seq_lens: prompts.iter().map(|&(first, n, _)| first + n).collect(),
        state_slots: (0..num_seqs).collect(),
        reset_state_slots: Vec::new(),
        logit_token_indices: query_start_loc[1..].iter().map(|&end| end - 1).collect(),
        num_seqs,
        num_tokens,
        max_q_len: prompts.iter().map(|p| p.1).max().unwrap_or(0),
        max_kv_len: prompts.iter().map(|p| p.0 + p.1).max().unwrap_or(0),
        is_pure_decode: false,
        mtp_shifted_tokens: Vec::new(),
        mtp_seq_slots: Vec::new(),
        mtp_produces_output: Vec::new(),
        engram_prefix_seeds: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: None,
        rope_pos_deltas: Vec::new(),
        lora_adapter_ids: Vec::new(),
        full_depth_from: prompts.iter().map(|p| p.2).collect(),
        positions,
        query_start_loc,
    }
}

fn plan(prompts: &[(i32, i32, i32)]) -> Option<KeptRows> {
    KeptRows::plan(&pass(prompts), &[])
}

/// Layer 39 reads the 127 tokens before the last window from layer 38, and so on down to layer 20.
#[test]
fn the_tail_reaches_back_through_the_window_of_every_layer_after_20() {
    let window = DSV41_SLIDING_WINDOW as usize;
    let layers_after = 39 - DSV41_CAND_SOURCE_LAYER;
    assert_eq!(
        ModelFamily::DeepseekV41.full_depth_prompt_tail(),
        layers_after * (window - 1) + window
    );
}

#[test]
fn a_pass_that_needs_every_layer_keeps_all_its_rows() {
    let mut every_layer = pass(&[(0, 4096, 0)]);
    every_layer.full_depth_from.clear();
    assert!(KeptRows::plan(&every_layer, &[]).is_none());
    assert!(plan(&[(4096, 4096, 4096)]).is_none());
    assert!(plan(&[(4096, 4096, 100)]).is_none());
}

#[test]
fn a_few_rows_are_not_worth_moving_the_others() {
    assert!(plan(&[(0, 4096, 127)]).is_none());
    assert_eq!(plan(&[(0, 4096, 128)]).unwrap().num_tokens, 4096 - 128);
}

#[test]
fn the_end_of_a_prompt_moves_to_the_front() {
    let kept = plan(&[(4096, 4096, 7459)]).unwrap();
    assert_eq!((kept.num_tokens, kept.max_q_len), (733, 733));
    assert_eq!(kept.positions(), (7459..8192).collect::<Vec<i32>>());
    assert_eq!(kept.token_to_seq(), vec![0; 733]);
    assert_eq!(kept.query_start_loc(), [0, 733]);
    assert_eq!(kept.logit_rows, [732]);
}

#[test]
fn each_prompt_of_a_pass_keeps_its_own_rows() {
    let kept = plan(&[(50, 300, 50), (0, 1000, 700), (0, 1000, 1000), (9, 200, 0)]).unwrap();
    assert_eq!((kept.num_tokens, kept.max_q_len), (800, 300));
    let positions: Vec<i32> = (50..350).chain(700..1000).chain(9..209).collect();
    assert_eq!(kept.positions(), positions);
    let sequences = [vec![0; 300], vec![1; 300], vec![3; 200]].concat();
    assert_eq!(kept.token_to_seq(), sequences);
    assert_eq!(kept.query_start_loc(), [0, 300, 600, 600, 800]);
    // The third prompt has no row left and reads no logits: any row will do.
    assert_eq!(kept.logit_rows, [299, 599, 0, 799]);
}

#[test]
fn a_pass_can_end_at_layer_20_for_all_its_rows() {
    let kept = plan(&[(0, 4096, 4096)]).unwrap();
    assert_eq!((kept.num_tokens, kept.max_q_len), (0, 0));
    assert_eq!(kept.query_start_loc(), [0, 0]);
    assert!(kept.logit_rows.is_empty());
    assert_eq!(kept.moves().count(), 0);
}

#[test]
fn moving_rows_never_overwrites_one_that_is_still_needed() {
    for prompts in [
        vec![(4096, 4096, 7459)],
        vec![(0, 4096, 128)],
        vec![(0, 4096, 2048)],
        vec![(50, 300, 50), (0, 1000, 700), (0, 1000, 1000), (9, 200, 0)],
        vec![(0, 130, 129), (0, 500, 0), (0, 3000, 1300), (0, 129, 128)],
    ] {
        let input = pass(&prompts);
        let kept = KeptRows::plan(&input, &[]).unwrap();
        let mut rows = input.positions.clone();
        for (from, to, n) in kept.moves() {
            assert!(to + n <= from, "{from} to {to}, {n} rows overlap");
            rows.copy_within(from..from + n, to);
        }
        assert_eq!(rows[..kept.num_tokens as usize], *kept.positions());
        assert!(kept.moves().count() <= input.positions.len() / 128 + prompts.len());
    }
}

#[test]
fn picture_tokens_are_still_known_after_the_move() {
    let input = pass(&[(0, 1000, 600), (0, 500, 0)]);
    let runs = [
        (0, 550, false),
        (550, 100, true),
        (650, 400, false),
        (1050, 450, true),
    ];
    let kept = KeptRows::plan(&input, &runs).unwrap();
    let moved = [
        (0, 50, true),
        (50, 350, false),
        (400, 50, false),
        (450, 450, true),
    ];
    assert_eq!(kept.image_runs, moved);
}
