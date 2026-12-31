// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Zero-VRAM CPU N-gram/Suffix lookup drafter: drafts from a repeated suffix
//! of the prompt+generated history, ahead of the neural drafter (DFlash-2 / MTP).

pub(super) const NGRAM_MAX_N: usize = 5;
pub(super) const NGRAM_MIN_N: usize = 3;
pub(super) const NGRAM_WINDOW_CAP: usize = 65_536;

/// Looks up the last `n` tokens (`NGRAM_MAX_N..=NGRAM_MIN_N`, longest first) in the
/// history before the current suffix and returns the `k` tokens that followed the
/// most recent earlier occurrence. Returns `None` when no occurrence exists.
pub(super) fn lookup_suffix_draft(
    prompt_tokens: &[i32],
    generated_tokens: &[i32],
    k: usize,
) -> Option<Vec<i32>> {
    let total_len = prompt_tokens.len() + generated_tokens.len();
    if k == 0 || total_len < NGRAM_MIN_N + 1 {
        return None;
    }
    let token_at = |idx: usize| -> i32 {
        if idx < prompt_tokens.len() {
            prompt_tokens[idx]
        } else {
            generated_tokens[idx - prompt_tokens.len()]
        }
    };
    let win_start = total_len.saturating_sub(NGRAM_WINDOW_CAP);
    for n in (NGRAM_MIN_N..=NGRAM_MAX_N).rev() {
        if total_len <= n {
            continue;
        }
        let needle_start = total_len - n;
        let last_cand = needle_start - 1;
        if win_start > last_cand {
            continue;
        }
        let mut p = last_cand;
        loop {
            if token_at(p + n - 1) == token_at(total_len - 1)
                && token_at(p) == token_at(needle_start)
                && (1..n - 1).all(|i| token_at(p + i) == token_at(needle_start + i))
            {
                let mut out = Vec::with_capacity(k);
                for j in 0..k {
                    let pos = p + n + j;
                    if pos < total_len {
                        out.push(token_at(pos));
                    } else {
                        out.push(out[pos - total_len]);
                    }
                }
                return Some(out);
            }
            if p == win_start {
                break;
            }
            p -= 1;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verbatim_prompt_copy() {
        let prompt = [10, 20, 30, 40, 99, 10, 20, 30, 40];
        assert_eq!(lookup_suffix_draft(&prompt, &[], 1), Some(vec![99]));
        assert_eq!(lookup_suffix_draft(&prompt, &[], 2), Some(vec![99, 10]));
    }

    #[test]
    fn most_recent_match_wins() {
        let prompt = [1, 2, 3, 111, 1, 2, 3, 222, 1, 2, 3];
        assert_eq!(lookup_suffix_draft(&prompt, &[], 1), Some(vec![222]));
        assert_eq!(lookup_suffix_draft(&prompt, &[], 2), Some(vec![222, 1]));
    }

    #[test]
    fn cyclic_self_repetition() {
        let prompt = [9];
        let generated = [1, 2, 3, 1, 2, 3, 1, 2, 3];
        assert_eq!(
            lookup_suffix_draft(&prompt, &generated, 2),
            Some(vec![1, 2])
        );
    }

    #[test]
    fn miss_returns_none() {
        let prompt = [1, 2, 3, 4, 5];
        let generated = [6, 7, 8];
        assert_eq!(lookup_suffix_draft(&prompt, &generated, 2), None);
        assert_eq!(lookup_suffix_draft(&prompt, &generated, 0), None);
    }

    #[test]
    fn match_spanning_prompt_generated_boundary() {
        let prompt = [1, 2, 3, 4, 99, 1, 2, 3];
        let generated = [4];
        assert_eq!(lookup_suffix_draft(&prompt, &generated, 1), Some(vec![99]));
    }

    #[test]
    fn window_cap_excludes_older_match() {
        let mut prompt = vec![1, 2, 3, 4, 99];
        prompt.resize(5 + NGRAM_WINDOW_CAP, 0);
        prompt.extend_from_slice(&[1, 2, 3]);
        assert!(prompt.len() > NGRAM_WINDOW_CAP);
        assert_eq!(lookup_suffix_draft(&prompt, &[], 1), None);
    }
}
