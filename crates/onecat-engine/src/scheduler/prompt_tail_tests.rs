// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Which prompt tokens the scheduler sends through every layer of DeepSeek V4.1.

use std::collections::HashMap;

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use onecat_plan::{ModelFamily, PrefillLanePlan};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::super::prefix::DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS;
use super::super::{ContinuousScheduler, ScheduledStep, ScheduledWork};
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};

const TAIL: usize = ModelFamily::DeepseekV41.full_depth_prompt_tail();
const CHUNK: usize = 4096;
const ACTIVE: usize = 16;

fn tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn sched(family: ModelFamily) -> ContinuousScheduler {
    ContinuousScheduler::new(
        PagedKvPool::new(16_384, 16, true),
        ACTIVE,
        8,
        CHUNK,
        262_144,
        true,
        0,
        0,
        vec![63],
    )
    .with_model_family(family)
}

fn with_saved_states(s: ContinuousScheduler) -> ContinuousScheduler {
    s.with_hybrid_prefix_cache(ACTIVE as i32, 64)
        .with_sparse_checkpoint_policy(
            SparseCheckpointPolicy::sparse_default()
                .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
        )
}

fn prompt(len: usize, seed: i32) -> Vec<i32> {
    (0..len as i32)
        .map(|i| (i * 31 + i / 59 * 7 + seed) % 59 + 1)
        .collect()
}

fn enqueue(
    s: &mut ContinuousScheduler,
    id: u64,
    prompt: Vec<i32>,
) -> mpsc::UnboundedReceiver<TokenOutput> {
    let (tx, rx) = mpsc::unbounded_channel();
    s.enqueue(GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: prompt,
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature: 0.0,
            max_tokens: 2,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    });
    rx
}

/// What the passes did to each prompt.
#[derive(Default)]
struct Passes {
    /// First prompt token a pass computed; a restored state holds what is before it.
    first: HashMap<u64, usize>,
    /// Per prompt token, whether it ran through every layer.
    full: HashMap<u64, Vec<bool>>,
    /// Where the state of the upper layers was read: a saved state, or the end of the prompt.
    read_at: Vec<(u64, usize)>,
    saved: Vec<(u64, usize)>,
    from: Vec<Vec<i32>>,
}

impl Passes {
    fn next(&mut self, s: &mut ContinuousScheduler) -> bool {
        let Some(ScheduledWork::Standard(step)) = s.schedule_next() else {
            return false;
        };
        self.record(&step);
        let sampled = vec![7i32; step.seqs.len()];
        s.commit_step(&step, &sampled, &tokenizer());
        true
    }

    fn record(&mut self, step: &ScheduledStep) {
        if step.input.is_pure_decode {
            assert!(step.input.full_depth_from.is_empty());
            return;
        }
        self.from.push(step.input.full_depth_from.clone());
        for (i, seq) in step.seqs.iter().enumerate() {
            let rows =
                step.input.query_start_loc[i] as usize..step.input.query_start_loc[i + 1] as usize;
            let from = step.input.full_depth_from.get(i).copied().unwrap_or(0);
            let positions = &step.input.positions[rows];
            self.first
                .entry(seq.seq_id)
                .or_insert(positions[0] as usize);
            let full = self.full.entry(seq.seq_id).or_default();
            full.resize(positions[0] as usize, false);
            full.extend(positions.iter().map(|&p| p >= from));
            if seq.produces_output {
                self.read_at.push((seq.seq_id, full.len()));
            }
        }
        for &(id, at, ..) in &step.pending_gdn_saves {
            self.saved.push((id, at));
            self.read_at.push((id, at));
        }
    }

    /// Everything a result reads of the upper layers must have been computed there.
    fn assert_complete(&self) {
        for &(id, at) in &self.read_at {
            let needed = at.saturating_sub(TAIL).max(self.first[&id])..at;
            let missing = needed.clone().find(|&p| !self.full[&id][p]);
            assert_eq!(missing, None, "request {id} read {needed:?} at {at}");
        }
    }

    /// Nothing else must have been computed there.
    fn assert_minimal(&self) {
        for (id, full) in &self.full {
            for (p, &full) in full.iter().enumerate().skip(self.first[id]) {
                let read = |&(by, at): &(u64, usize)| by == *id && p < at && at <= p + TAIL;
                assert_eq!(
                    full,
                    self.read_at.iter().any(read),
                    "request {id}, token {p}"
                );
            }
        }
    }

    fn cut(&self, id: u64) -> usize {
        self.full[&id][self.first[&id]..]
            .iter()
            .filter(|&&full| !full)
            .count()
    }
}

#[test]
fn only_the_end_of_a_long_prompt_runs_through_every_layer() {
    let mut s = sched(ModelFamily::DeepseekV41);
    let _rx = enqueue(&mut s, 1, prompt(10_000, 3));
    let mut p = Passes::default();
    while p.next(&mut s) {}
    // 0..4096 only fills the KV cache, 4096..8192 holds the first token needed, 8192.. is all needed.
    let first_needed = (10_000 - TAIL) as i32;
    assert_eq!(p.from, vec![vec![4096], vec![first_needed], vec![]]);
    p.assert_complete();
    assert_eq!(p.cut(1), 10_000 - TAIL);
}

#[test]
fn a_prompt_no_longer_than_the_tail_is_never_cut() {
    let mut s = sched(ModelFamily::DeepseekV41);
    let _rx = enqueue(&mut s, 1, prompt(TAIL, 3));
    let mut p = Passes::default();
    while p.next(&mut s) {}
    assert!(p.from.iter().all(Vec::is_empty), "{:?}", p.from);
}

#[test]
fn prompts_that_share_a_pass_are_cut_each_at_its_own_token() {
    let mut s = sched(ModelFamily::DeepseekV41);
    let _a = enqueue(&mut s, 1, prompt(900, 3));
    let _b = enqueue(&mut s, 2, prompt(TAIL + 600, 8));
    let mut p = Passes::default();
    while p.next(&mut s) {}
    assert_eq!(p.from[0], vec![0, 600]);
    p.assert_complete();
}

#[test]
fn a_saved_state_keeps_the_tokens_it_reads() {
    let mut s = with_saved_states(sched(ModelFamily::DeepseekV41));
    let _rx = enqueue(&mut s, 1, prompt(40_000, 3));
    let mut p = Passes::default();
    while p.next(&mut s) {}
    p.assert_complete();
    p.assert_minimal();
    assert!(p.saved.len() > 2, "{:?}", p.saved);
    assert!(p.cut(1) > 10_000, "only {} tokens cut", p.cut(1));

    // The next turn starts from the last saved state and is cut like any other prompt.
    let _rx = enqueue(&mut s, 2, [prompt(40_000, 3), prompt(6_000, 9)].concat());
    while p.next(&mut s) {}
    p.assert_complete();
    p.assert_minimal();
    assert!(p.first[&2] > 39_000, "{}", p.first[&2]);
    assert!(p.cut(2) > 2_000, "only {} tokens cut", p.cut(2));
}

#[test]
fn a_state_asked_for_after_its_tokens_were_cut_is_not_saved() {
    let mut s = with_saved_states(sched(ModelFamily::DeepseekV41));
    let long = prompt(40_000, 3);
    let _a = enqueue(&mut s, 1, long.clone());
    let mut p = Passes::default();
    assert!(p.next(&mut s));
    let done = p.full[&1].len();
    assert_eq!(p.cut(1), done, "the first pass only fills the KV cache");

    // The second prompt leaves the first one 512 tokens further on: a state there would need the
    // upper layers of tokens that are already done.
    let fork = done + 512;
    let _b = enqueue(&mut s, 2, [&long[..fork], &prompt(3_000, 9)[..]].concat());
    while p.next(&mut s) {}
    p.assert_complete();
    assert!(!p.saved.contains(&(1, fork)), "{:?}", p.saved);
}

#[test]
fn no_token_is_cut_while_prompts_can_move_to_the_prefill_lane() {
    let lane = PrefillLanePlan::resolve(80, 7, 0, 8 << 30, 4, true, 8, true);
    let mut s = sched(ModelFamily::DeepseekV41).with_prefill_lane(lane);
    assert!(s.prefill_lane_enabled());
    let _rx = enqueue(&mut s, 1, prompt(10_000, 3));
    let mut p = Passes::default();
    while p.next(&mut s) {}
    assert_eq!(p.full[&1].len(), 10_000);
    assert!(p.from.iter().all(Vec::is_empty), "{:?}", p.from);
}

#[test]
fn other_models_run_every_token_through_every_layer() {
    for family in [
        ModelFamily::Qwen4Moe,
        ModelFamily::Mistral5,
        ModelFamily::MuseGlimmer,
        ModelFamily::Inkling2,
    ] {
        let mut s = sched(family);
        let _rx = enqueue(&mut s, 1, prompt(10_000, 3));
        let mut p = Passes::default();
        while p.next(&mut s) {}
        assert!(p.from.iter().all(Vec::is_empty), "{family:?}: {:?}", p.from);
    }
}
