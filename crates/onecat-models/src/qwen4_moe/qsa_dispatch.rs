// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Shared QSA union-prefill / sparse-decode eligibility predicates and fallback wrappers.

use anyhow::Result;
use onecat_ops::attention as ops_attn;
use onecat_ops::{DevicePtr, OnecatKvCodec, OnecatQsaSparseAttnDesc, OnecatStream, Session};

#[inline]
pub(super) const fn qsa_kv_supports_union_prefill(c: OnecatKvCodec) -> bool {
    matches!(
        c,
        OnecatKvCodec::ONECAT_KV_FP16
            | OnecatKvCodec::ONECAT_KV_INT8_PER_TOKEN_HEAD
            | OnecatKvCodec::ONECAT_KV_FP8_E4M3
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) const fn qsa_union_sparse_decode_ok(
    allow_global_bss: bool,
    num_seqs: i32,
    num_tokens: i32,
    max_q_len: i32,
    head_dim: i32,
    block_size: i32,
    kv_codec: OnecatKvCodec,
    local_q_heads: i32,
    local_kv_heads: i32,
    topk_num_pages: i32,
) -> bool {
    allow_global_bss
        && num_seqs > 0
        && num_seqs <= 64
        && num_tokens > 0
        && max_q_len >= 1
        && max_q_len <= 8
        && head_dim == 256
        && block_size == 16
        && qsa_kv_supports_union_prefill(kv_codec)
        && local_kv_heads > 0
        && (local_q_heads % (local_kv_heads * 4)) == 0
        && topk_num_pages > 0
        && topk_num_pages <= 192
}

#[inline]
pub(super) fn should_fallback_qsa(kv_is_unscaled: bool, err: &anyhow::Error) -> bool {
    !kv_is_unscaled && crate::blocks::is_unsupported(err)
}

pub(super) fn run_qsa_union_or_fallback(
    sess: &Session,
    desc: &OnecatQsaSparseAttnDesc,
    gate_ptr: DevicePtr,
    kv_is_unscaled: bool,
    stream: OnecatStream,
) -> Result<bool> {
    match ops_attn::qsa_sparse_prefill_union_d256_fp16(sess, desc, gate_ptr, stream) {
        Ok(()) => Ok(true),
        Err(e) if should_fallback_qsa(kv_is_unscaled, &e) => {
            ops_attn::qsa_sparse_attention(sess, desc, stream)?;
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

pub(super) fn run_qsa_sparse_decode_or_fallback(
    sess: &Session,
    desc: &OnecatQsaSparseAttnDesc,
    gate_ptr: DevicePtr,
    kv_is_unscaled: bool,
    stream: OnecatStream,
) -> Result<bool> {
    match ops_attn::qsa_sparse_decode_gated(sess, desc, gate_ptr, 0, stream) {
        Ok(()) => Ok(true),
        Err(e) if should_fallback_qsa(kv_is_unscaled, &e) => {
            ops_attn::qsa_sparse_attention(sess, desc, stream)?;
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onecat_ops::{OnecatError, OnecatStatus};

    fn abi_err(status: OnecatStatus) -> anyhow::Error {
        anyhow::Error::new(OnecatError::Abi {
            status,
            detail: format!("mock {status:?}"),
        })
    }

    #[test]
    fn qsa_union_sparse_decode_enforces_bss_and_batch_guards() {
        use OnecatKvCodec::*;
        for codec in [
            ONECAT_KV_FP16,
            ONECAT_KV_INT8_PER_TOKEN_HEAD,
            ONECAT_KV_FP8_E4M3,
        ] {
            assert!(qsa_union_sparse_decode_ok(
                true, 1, 8, 8, 256, 16, codec, 8, 1, 192
            ));
            assert!(qsa_union_sparse_decode_ok(
                true, 64, 64, 1, 256, 16, codec, 8, 1, 64
            ));
            assert!(!qsa_union_sparse_decode_ok(
                false, 1, 8, 8, 256, 16, codec, 8, 1, 64
            ));
            assert!(!qsa_union_sparse_decode_ok(
                true, 65, 65, 1, 256, 16, codec, 8, 1, 64
            ));
            assert!(!qsa_union_sparse_decode_ok(
                true, 1, 8, 8, 256, 16, codec, 8, 1, 193
            ));
        }
        assert!(!qsa_union_sparse_decode_ok(
            true,
            1,
            8,
            8,
            256,
            16,
            ONECAT_KV_TQ4_NC,
            8,
            1,
            64
        ));
        assert!(!qsa_union_sparse_decode_ok(
            true,
            1,
            8,
            8,
            256,
            16,
            ONECAT_KV_K8V4,
            8,
            1,
            64
        ));
    }

    #[test]
    fn qsa_fallback_only_catches_unsupported_on_scaled_kv() {
        let unsupported = abi_err(OnecatStatus::ONECAT_ERR_UNSUPPORTED);
        assert!(should_fallback_qsa(false, &unsupported));
        assert!(!should_fallback_qsa(true, &unsupported));
        for fatal in [
            OnecatStatus::ONECAT_ERR_OOM,
            OnecatStatus::ONECAT_ERR_INVALID_ARG,
            OnecatStatus::ONECAT_ERR_CUDA,
        ] {
            let err = abi_err(fatal);
            assert!(!should_fallback_qsa(false, &err));
            assert!(!should_fallback_qsa(true, &err));
        }
    }
}
