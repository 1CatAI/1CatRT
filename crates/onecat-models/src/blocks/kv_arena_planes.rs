// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The K and V planes of a layer, whole or in pieces that can be lent.

use anyhow::Result;
use onecat_ops::{OnecatStream, Session};

use super::KvLayerStorage;
use crate::blocks::lent_slots::zeroed_in_pieces;

impl KvLayerStorage {
    /// Allocates zero-initialized asymmetric K/V planes (e.g. `K8V4`) for one layer.
    pub fn alloc_planes(sess: &Session, planes: [usize; 4], stream: OnecatStream) -> Result<Self> {
        Self::alloc_planes_cut(sess, planes, &[], stream)
    }

    /// `alloc_planes` with K and V in pieces that begin at `cuts`.
    pub(super) fn alloc_planes_cut(
        sess: &Session,
        [k_data, v_data, k_scale, v_scale]: [usize; 4],
        cuts: &[usize],
        stream: OnecatStream,
    ) -> Result<Self> {
        let k_cache = zeroed_in_pieces(sess, k_data, cuts, stream)?;
        let v_cache = zeroed_in_pieces(sess, v_data, cuts, stream)?;
        let k_scales = (k_scale > 0)
            .then(|| sess.alloc_zeroed(k_scale, stream))
            .transpose()?;
        let v_scales = (v_scale > 0)
            .then(|| sess.alloc_zeroed(v_scale, stream))
            .transpose()?;
        Ok(Self {
            k_cache,
            v_cache,
            k_scales,
            v_scales,
        })
    }
}
