// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use onecat_kv::PagedKvPool;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};
use crate::scheduler::{ContinuousScheduler, ScheduledStep, ScheduledWork};

const BLOCK: usize = 16;
const CHUNK: usize = 2048;

fn tokenizer() -> Tokenizer {
    let json = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"t0":0},"unk_token":"t0"}}"#;
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

struct Client {
    cancel: CancellationToken,
    rx: mpsc::UnboundedReceiver<TokenOutput>,
}

/// `shared` tokens that every prompt of the same `text` begins with, then `own` of its own.
fn send(sched: &mut ContinuousScheduler, id: u64, text: i32, shared: usize, own: usize) -> Client {
    let start = (0..shared as i32).map(|i| (i * 7 + text) % 50);
    let rest = (0..own as i32).map(|i| (i * 3 + 11 * id as i32) % 50);
    let (tx, rx) = mpsc::unbounded_channel();
    let cancel = CancellationToken::new();
    sched.enqueue(GenerateRequest {
        lora_adapter: None,
        id,
        // The token behind the shared part differs in any case.
        prompt_tokens: start.chain([id as i32]).chain(rest).collect(),
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            max_tokens: 64,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: cancel.clone(),
        tx,
    });
    Client { cancel, rx }
}

fn scheduler(with_states: bool) -> ContinuousScheduler {
    let kv = PagedKvPool::new(4096, BLOCK, true);
    let sched = ContinuousScheduler::new(kv, 16, 8, CHUNK, 8192, true, 0, 0, vec![63]);
    if with_states {
        sched.with_hybrid_prefix_cache(17, 8)
    } else {
        sched
    }
}

fn step(sched: &mut ContinuousScheduler) -> ScheduledStep {
    let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
        panic!("expected a pass");
    };
    step
}

/// Runs passes until every prompt is read; the tokens that were read.
fn read_all(sched: &mut ContinuousScheduler) -> usize {
    let (tok, mut read) = (tokenizer(), 0);
    for _ in 0..100 {
        if sched.waiting_count() == 0 && !sched.running.iter().any(|s| s.is_prefilling()) {
            return read;
        }
        let s = step(sched);
        sched.commit_step(&s, &vec![1; s.seqs.len()], &tok);
        if !s.input.is_pure_decode {
            read += s.input.num_tokens as usize;
        }
    }
    panic!("the prompts are never through");
}

fn cached(client: &mut Client) -> usize {
    client.rx.try_recv().unwrap().cached_tokens
}

#[test]
fn one_prompt_reads_the_start_that_four_share() {
    for with_states in [true, false] {
        let mut sched = scheduler(with_states);
        let (shared, own) = (5000, 100);
        let mut clients: Vec<Client> = (1..=4)
            .map(|id| send(&mut sched, id, 0, shared, own))
            .collect();
        let first = step(&mut sched);
        assert_eq!(first.seqs.len(), 1, "the others wait, states {with_states}");
        sched.commit_step(&first, &[1], &tokenizer());
        let read = first.input.num_tokens as usize + read_all(&mut sched);
        let at = shared / BLOCK * BLOCK;
        let whole = shared + 1 + own;
        assert_eq!(read, whole + 3 * (whole - at), "states {with_states}");
        assert_eq!(cached(&mut clients[0]), 0);
        for client in &mut clients[1..] {
            assert_eq!(cached(client), at, "states {with_states}");
        }
    }
}

#[test]
fn a_prompt_that_comes_while_the_start_is_read_waits_for_the_rest_of_it() {
    let mut sched = scheduler(true);
    let _first = send(&mut sched, 1, 0, 5000, 100);
    let pass = step(&mut sched);
    sched.commit_step(&pass, &[1], &tokenizer());
    let mut second = send(&mut sched, 2, 0, 5000, 100);
    let pass = step(&mut sched);
    assert_eq!(pass.seqs.len(), 1);
    sched.commit_step(&pass, &[1], &tokenizer());
    read_all(&mut sched);
    assert_eq!(cached(&mut second), 5000 / BLOCK * BLOCK);
}

#[test]
fn nobody_waits_for_a_short_start_or_for_another_text() {
    let mut sched = scheduler(true);
    let _clients = [
        send(&mut sched, 1, 0, 900, 50),
        send(&mut sched, 2, 0, 900, 50),
    ];
    assert_eq!(step(&mut sched).seqs.len(), 2);

    let mut sched = scheduler(true);
    let _clients = [
        send(&mut sched, 1, 0, 5000, 100),
        send(&mut sched, 2, 0, 5000, 100),
        send(&mut sched, 3, 9, 700, 10),
    ];
    let pass = step(&mut sched);
    sched.commit_step(&pass, &vec![1; pass.seqs.len()], &tokenizer());
    assert_eq!(sched.waiting_count(), 1, "only the one with the same start");
    assert!(sched.waits_for_shared_start(2));
}

#[test]
fn a_cached_start_is_used_at_once() {
    let mut sched = scheduler(true);
    let _first = send(&mut sched, 1, 0, 5000, 100);
    read_all(&mut sched);
    // The second one leaves a state where the two part, the next ones find it.
    let _second = send(&mut sched, 2, 0, 5000, 100);
    read_all(&mut sched);
    let mut more = [
        send(&mut sched, 3, 0, 5000, 100),
        send(&mut sched, 4, 0, 5000, 100),
    ];
    let at = 5000 / BLOCK * BLOCK;
    assert_eq!(read_all(&mut sched), 2 * (5101 - at));
    for client in &mut more {
        assert_eq!(cached(client), at);
    }
}

#[test]
fn another_one_reads_on_when_the_reader_is_cancelled() {
    let mut sched = scheduler(true);
    let mut clients: Vec<Client> = (1..=3)
        .map(|id| send(&mut sched, id, 0, 5000, 100))
        .collect();
    let pass = step(&mut sched);
    assert_eq!(pass.seqs.len(), 1);
    sched.commit_step(&pass, &[1], &tokenizer());
    let reader = pass.seqs[0].seq_id as usize - 1;
    clients[reader].cancel.cancel();
    let pass = step(&mut sched);
    assert_eq!(pass.seqs.len(), 1, "one of the two takes over");
    sched.commit_step(&pass, &[1], &tokenizer());
    read_all(&mut sched);
    let mut found: Vec<usize> = (0..3)
        .filter(|&i| i != reader)
        .map(|i| cached(&mut clients[i]))
        .collect();
    found.sort_unstable();
    assert_eq!(found[1], 5000 / BLOCK * BLOCK);
    assert_eq!(sched.waiting_count(), 0);
}

#[test]
fn an_adapter_has_a_start_of_its_own() {
    let mut sched = scheduler(true);
    let _plain = send(&mut sched, 1, 0, 5000, 100);
    let _other = send(&mut sched, 2, 0, 5000, 100);
    sched.waiting[1].req.lora_adapter = Some(crate::engine::LoraAdapter::for_test(0, 7));
    let pass = step(&mut sched);
    sched.commit_step(&pass, &vec![1; pass.seqs.len()], &tokenizer());
    assert_eq!(sched.waiting_count(), 0);
}
