// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! A workspace in memory that somebody else uses between pictures.

use std::sync::Arc;

use anyhow::Result;
use onecat_ops::{DeviceBuffer, DeviceView};
use onecat_plan::{VISION_BATCH_MERGED_TOKENS, VisionBufferBytes};

use crate::tower::VisionTower;
use crate::workspace::VisionWorkspace;

const ALIGN: usize = 256;

impl VisionTower {
    /// Every buffer for steps that scatter up to `step_rows` rows and name up to `positions` of them,
    /// with batches of up to `VISION_BATCH_MERGED_TOKENS`. The rows of the step always hold a batch, so
    /// the encoder writes into them and has no output buffer.
    pub fn region_bytes(&self, step_rows: usize, positions: usize) -> VisionBufferBytes {
        let merge = self.config().merge_size;
        let tokens = VISION_BATCH_MERGED_TOKENS;
        let mut bytes = self.encode_buffer_bytes(tokens * merge * merge, tokens);
        let rows = step_rows * self.config().text_hidden_size * 2;
        bytes.step_embeds = std::mem::take(&mut bytes.vision_embeds).max(rows);
        bytes.vision_positions = positions * 4;
        bytes
    }
}

/// Bytes of a region that holds these buffers one behind the other.
pub fn region_len(bytes: &VisionBufferBytes) -> usize {
    bytes.map(|b| b.next_multiple_of(ALIGN)).total()
}

impl VisionWorkspace {
    /// The buffers one behind the other in `region`. Whoever lends it must not use it from the moment
    /// a step's pictures are staged until that step has scattered them.
    pub fn in_region(region: DeviceBuffer, bytes: &VisionBufferBytes) -> Result<Self> {
        let whole = DeviceView::of(Arc::new(region));
        let empty = whole.sub(0, 0)?;
        let mut views = bytes.map(|_| empty.clone());
        let mut at = 0;
        for (view, &len) in views.fields_mut().into_iter().zip(bytes.fields()) {
            *view = whole.sub(at, len)?;
            at += len.next_multiple_of(ALIGN);
        }
        Ok(Self::from_views(views))
    }
}

#[cfg(test)]
mod tests {
    use onecat_plan::{VisionDequantBytes, VisionWorkspaceDims};

    use super::*;

    #[test]
    fn the_encoder_of_flash_next_fits_in_the_reserve_that_its_region_replaces() {
        let dims = VisionWorkspaceDims {
            hidden_size: 1152,
            intermediate_size: 4304,
            head_dim: 72,
            patch_dim: 1536,
            merge_size: 2,
            projector_hidden_size: 4608,
            text_hidden_size: 2560,
            rows_per_chunk: usize::MAX,
            has_pos_embed: true,
            split_slack_rows: 256,
            ..Default::default()
        };
        let bytes = dims.buffer_bytes(16_384, 4_096, 4_096, VisionDequantBytes::default());
        let len = region_len(&bytes);
        assert!(len - bytes.total() < bytes.fields().len() * ALIGN);
        assert!(
            len < onecat_plan::VISION_WORKSPACE_HEADROOM_BYTES,
            "{} MiB",
            len >> 20
        );
    }
}
