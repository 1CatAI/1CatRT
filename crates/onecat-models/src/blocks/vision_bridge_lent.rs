// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Encoder buffers in memory that the KV pool uses between pictures.
//!
//! A step whose new pictures all fit works there, and its rows lie there until it has scattered them.
//! Every other step has the workspace of its own: one with nothing to encode, during which the pool
//! keeps the memory, and one with a picture that is larger than a batch, new or read before.

use anyhow::Result;
use onecat_ops::DeviceBuffer;
use onecat_plan::VisionBufferBytes;
use onecat_vision::{MAX_VIT_SUBBATCH_MERGED_TOKENS, VisionTower, VisionWorkspace, region_len};

use super::{VisionBridge, resolve_cache_key};
use crate::VisionStepInput;

/// GPU memory that recorded graphs leave free beside lent buffers, for a workspace of its own.
const KEPT_BESIDE_LENT_BYTES: usize = 256 << 20;

/// For steps of up to `tokens` tokens of up to `sequences` sequences.
fn buffers(tower: &VisionTower, tokens: usize, sequences: usize) -> VisionBufferBytes {
    // A picture may begin before a sequence's part of the step and end behind it, and has a
    // position for each of its rows.
    let positions = tokens + 2 * sequences * MAX_VIT_SUBBATCH_MERGED_TOKENS;
    tower.region_bytes(tokens, positions)
}

/// Whether a step works in lent memory: its pictures by rows, and which of them are new. One that was
/// read before counts too, because the step stages a position for each of its rows (`buffers`).
fn fits(pictures: &[(usize, bool)]) -> bool {
    let batch = |&(rows, _): &(usize, bool)| rows <= MAX_VIT_SUBBATCH_MERGED_TOKENS;
    pictures.iter().any(|&(_, new)| new) && pictures.iter().all(batch)
}

impl VisionBridge {
    /// What `encode_in` needs for such steps, 0 without an encoder that can.
    pub fn scratch_bytes(&self, tokens: usize, sequences: usize) -> usize {
        self.tower
            .as_ref()
            .map_or(0, |t| region_len(&buffers(t, tokens, sequences)))
    }

    /// Encodes in `region`, if there is one, from now on in the steps that `takes_lent` names.
    pub fn encode_in(
        &mut self,
        region: Option<DeviceBuffer>,
        tokens: usize,
        sequences: usize,
    ) -> Result<()> {
        if let (Some(region), Some(tower)) = (region, &self.tower) {
            let bytes = buffers(tower, tokens, sequences);
            self.lent = Some(VisionWorkspace::in_region(region, &bytes)?);
        }
        Ok(())
    }

    /// Whether these pictures are encoded in lent memory. Its owner has to stop using it before they
    /// are staged.
    pub fn takes_lent(&self, is_pure_decode: bool, inputs: &[VisionStepInput]) -> bool {
        let (Some(vt), Some(_), false) = (&self.tower, &self.lent, is_pure_decode) else {
            return false;
        };
        let hidden = self.expected_text_hidden as usize;
        let picture = |vi: &VisionStepInput| {
            // As `prepare_prefill_with_cache` decides it: embeddings of another length are no hit.
            let rows = vi.step_token_positions.len();
            let cached = self.embed_cache.peek(resolve_cache_key(vi, vt.config()));
            let new = vi.precomputed_embeds_fp16.is_none()
                && cached.is_none_or(|c| c.len() != rows.saturating_mul(hidden));
            (rows, new)
        };
        fits(&inputs.iter().map(picture).collect::<Vec<_>>())
    }

    /// Encoder memory that is taken already. Lent memory is all that a batch needs, but for what
    /// `KEPT_BESIDE_LENT_BYTES` is there for.
    pub fn workspace_retained_bytes(&self) -> usize {
        let own = self
            .workspace
            .as_ref()
            .map_or(0, VisionWorkspace::retained_bytes);
        if self.lent.is_some() {
            onecat_plan::VISION_WORKSPACE_HEADROOM_BYTES - KEPT_BESIDE_LENT_BYTES + own
        } else {
            own
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_borrows_memory_for_new_pictures_that_fit_with_all_the_others() {
        const BATCH: usize = MAX_VIT_SUBBATCH_MERGED_TOKENS;
        assert!(fits(&[(BATCH, true)]));
        assert!(fits(&[(300, false), (BATCH, true), (300, true)]));
        // Nothing to encode: the pool keeps its slots.
        assert!(!fits(&[]) && !fits(&[(300, false)]));
        // Larger than a batch, whether it is new or was read before.
        assert!(!fits(&[(BATCH + 1, true), (300, true)]));
        assert!(!fits(&[(BATCH + 1, false), (300, true)]));
    }
}
