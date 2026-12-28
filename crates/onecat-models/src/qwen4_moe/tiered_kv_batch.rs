// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::Qwen4ExecView;

/// All ranks must split the same queries, even when a larger local pool could
/// serve the entire pass. The shared limit counts virtual blocks, not DCP pages.
pub(super) fn prefill_read_slots(
    local: usize,
    common_blocks: usize,
    dcp: usize,
    writes: usize,
) -> usize {
    local.min(common_blocks / dcp).saturating_sub(writes)
}

/// How many queries of a prompt pass one sparse attention call may take so that every page they read
/// has one of the `avail_read` hot slots; `None` when the whole pass fits in one call.
///
/// A sequence never reads more pages than it has blocks, however many queries read them. Only
/// `queries * topk` would cut a pass over a short conversation into dozens of calls. `kv_blocks` is the
/// longest sequence's; its blocks are counted as if one DCP rank held them all.
pub(super) fn prefill_sub_queries(
    avail_read: usize,
    topk: usize,
    num_seqs: usize,
    num_tokens: usize,
    kv_blocks: usize,
) -> Option<usize> {
    let raw_sub = (avail_read / topk.max(1)).max(1);
    if num_tokens <= raw_sub || num_seqs * kv_blocks <= avail_read {
        return None;
    }
    if kv_blocks <= avail_read {
        return Some(num_tokens);
    }
    Some(if raw_sub >= 64 {
        ((raw_sub / 64) * 64).min(256)
    } else if raw_sub >= 16 {
        (raw_sub / 16) * 16
    } else {
        raw_sub
    })
}

pub(in crate::qwen4_moe) struct ReadPlan {
    pub(super) uniform: bool,
    pub(super) group: usize,
    pub(super) queries: usize,
}

fn plan(
    available: usize,
    topk: usize,
    seqs: usize,
    tokens: usize,
    max_q: usize,
    blocks: usize,
) -> anyhow::Result<Option<ReadPlan>> {
    if seqs == 0 || tokens == 0 {
        return Ok(None);
    }
    anyhow::ensure!(
        available >= topk.min(blocks),
        "insufficient hot slots for a single QSA query"
    );
    let Some(width) = prefill_sub_queries(available, topk, seqs, tokens, blocks) else {
        return Ok(None);
    };
    // Only uniform batches can reuse the prefix of the device row maps. For
    // ragged prefill we have host offsets and use a single sequence at a time.
    let uniform = max_q * seqs == tokens;
    let group = if uniform {
        (available / blocks.min(max_q * topk).max(1)).clamp(1, seqs)
    } else {
        1
    };
    Ok(Some(ReadPlan {
        uniform,
        group,
        queries: if group > 1 { group * max_q } else { width },
    }))
}

impl Qwen4ExecView<'_> {
    pub(in crate::qwen4_moe) fn tiered_read_plan(
        &self,
        dims: (i32, i32, i32, i32, i32),
    ) -> anyhow::Result<Option<ReadPlan>> {
        let (seqs, tokens, max_q, max_kv, _) = dims;
        if seqs <= 0 || tokens <= 0 {
            return Ok(None);
        }
        let sh = self.shared;
        let (Some(tkv), Some(lane)) = (sh.tiered_kv.as_ref(), self.tiered_scratch) else {
            return Ok(None);
        };
        let blk = sh.kv_arena.block_size.max(1) as usize;
        // Include both partial end pages. Allocation can put every write on
        // one DCP rank, even when the block table is balanced on average.
        let writes = (tokens as usize / blk + 2 * seqs as usize).min(tokens as usize);
        let avail = prefill_read_slots(
            tkv.partition_hot_capacity(lane.lane_id()),
            tkv.prefill_block_limit(),
            sh.kv_arena.dcp_size.max(1),
            writes,
        );
        plan(
            avail,
            sh.qsa_topk_num_pages.max(1) as usize,
            seqs as usize,
            tokens as usize,
            max_q as usize,
            (max_kv.max(1) as usize).div_ceil(blk),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_groups_bound_even_disjoint_reads_on_one_rank() {
        let slots = 4647 - 74;
        let plan = plan(slots, 129, 32, 160, 5, 8448).unwrap().unwrap();
        assert!(plan.uniform);
        assert_eq!(plan.group, 7);
        assert_eq!(plan.queries, 35);
        assert!(plan.queries * 129 <= slots);
        assert_eq!(32 % plan.group, 4);
    }

    #[test]
    fn use_sequence_bound_and_keep_ragged_offsets() {
        assert!(plan(4096, 129, 32, 160, 5, 128).unwrap().is_none());
        let ragged = plan(4096, 129, 24, 87, 5, 512).unwrap().unwrap();
        assert!(!ragged.uniform);
        assert_eq!(ragged.group, 1);
        let narrow = plan(260, 129, 8, 40, 5, 1024).unwrap().unwrap();
        assert_eq!((narrow.group, narrow.queries), (1, 2));
    }

    #[test]
    fn never_schedule_an_unresolvable_query() {
        assert!(plan(128, 129, 1, 1, 1, 512).is_err());
        assert!(plan(128, 129, 1, 1, 1, 128).unwrap().is_none());
        assert!(plan(0, 129, 0, 0, 0, 512).unwrap().is_none());
    }

    #[test]
    fn peers_share_the_split_despite_different_local_budgets() {
        for local in [4647, 5400] {
            let available = prefill_read_slots(local, 9294, 2, 74);
            assert_eq!(
                plan(available, 129, 32, 160, 5, 8448)
                    .unwrap()
                    .unwrap()
                    .group,
                7
            );
        }
    }
}
