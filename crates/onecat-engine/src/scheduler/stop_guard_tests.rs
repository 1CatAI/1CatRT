// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Unit tests for reasoning-guarded stop strings.

use super::*;

fn emit_seq(tok: &Tokenizer, ids: &[i32], stop_strings: Vec<String>) -> (String, String, bool) {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut detok = SeqDetokState::new(4, 0, stop_strings, tx);
    let mut streamed = String::new();
    let mut stopped = false;
    for (idx, &token_id) in ids.iter().enumerate() {
        let item = DeferredToken {
            seq_id: 1,
            token_id,
            is_eos: false,
            finish_reason: None,
            completion_tokens: idx + 1,
            logprob_info: None,
        };
        stopped = emit_deferred_token(&mut detok, &item, tok);
        let out = rx.try_recv().unwrap();
        streamed.push_str(&out.text_delta);
        if stopped {
            break;
        }
    }
    (streamed, detok.decoded_text, stopped)
}

fn muse_glimmer_tokenizer() -> Tokenizer {
    let json = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 20, "content": "<|start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 21, "content": "<|message|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 22, "content": "<|eom|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": {"type": "Fuse"},
        "model": {
            "type": "WordLevel",
            "vocab": {
                "assistant": 0,
                " to=self": 1,
                " to=user": 2,
                "Reasoning # step": 3,
                "Answer": 4,
                " done#": 5,
                "plain # text": 6,
                "<|start|>": 20,
                "<|message|>": 21,
                "<|eom|>": 22
            },
            "unk_token": "assistant"
        }
    }"#;
    let t = Tokenizer::from_bytes(json.as_bytes()).unwrap();
    assert_eq!(t.id_to_token(20).as_deref(), Some("<|start|>"));
    assert_eq!(t.id_to_token(21).as_deref(), Some("<|message|>"));
    assert_eq!(t.id_to_token(22).as_deref(), Some("<|eom|>"));
    t
}

const MUSE_STREAM: &[i32] = &[20, 0, 1, 21, 3, 22, 20, 0, 2, 21, 4, 5];

const MUSE_STOP_GUARD: Option<ReasoningStopGuard> = Some(ReasoningStopGuard {
    start: "to=self<|message|>",
    ends: &["<|eom|>", "<|eot|>"],
});

#[test]
fn stop_string_in_muse_reasoning_does_not_terminate_or_empty_content() {
    let tok = muse_glimmer_tokenizer();
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut detok = SeqDetokState::new(4, 0, vec!["#".to_string()], tx)
        .with_reasoning_stop_guard(MUSE_STOP_GUARD);
    let mut streamed = String::new();
    for (idx, &token_id) in MUSE_STREAM.iter().enumerate() {
        let item = DeferredToken {
            seq_id: 1,
            token_id,
            is_eos: false,
            finish_reason: None,
            completion_tokens: idx + 1,
            logprob_info: None,
        };
        let stopped = emit_deferred_token(&mut detok, &item, &tok);
        let out = rx.try_recv().unwrap();
        streamed.push_str(&out.text_delta);
        if idx < 5 {
            assert!(
                out.finish_reason.is_none() && !stopped,
                "stop fired inside reasoning at token {idx}: {:?}",
                out.finish_reason
            );
        }
    }
    assert!(streamed.contains("Reasoning # step"));
    assert!(streamed.ends_with("Answer done"));
}

#[test]
fn stop_string_in_muse_content_truncates_and_finishes() {
    let tok = muse_glimmer_tokenizer();
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut detok = SeqDetokState::new(4, 0, vec!["#".to_string()], tx)
        .with_reasoning_stop_guard(MUSE_STOP_GUARD);
    let mut events = Vec::new();
    for (idx, &token_id) in MUSE_STREAM.iter().enumerate() {
        let item = DeferredToken {
            seq_id: 1,
            token_id,
            is_eos: false,
            finish_reason: None,
            completion_tokens: idx + 1,
            logprob_info: None,
        };
        let stopped = emit_deferred_token(&mut detok, &item, &tok);
        events.push(rx.try_recv().unwrap());
        if stopped {
            break;
        }
    }
    let last = events.last().unwrap();
    assert_eq!(last.finish_reason, Some(FinishReason::Stop));
    assert_eq!(last.matched_stop.as_deref(), Some("#"));
    let text: String = events.iter().map(|e| e.text_delta.as_str()).collect();
    assert!(text.contains("Reasoning # step"));
    assert!(text.ends_with("Answer done"), "got {text:?}");
    assert!(!text.ends_with('#'));
}

#[test]
fn stop_string_without_reasoning_channel_still_works() {
    let tok = muse_glimmer_tokenizer();
    let (streamed, decoded, stopped) = emit_seq(&tok, &[6, 4], vec!["#".to_string()]);
    assert!(stopped);
    assert_eq!(streamed, "plain ");
    assert_eq!(decoded, "plain ");
}
