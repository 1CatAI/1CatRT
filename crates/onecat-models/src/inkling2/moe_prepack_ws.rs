// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Transient workspace allocation helper for Inkling-2 QPN2_VEC4 MoE prepack.

use anyhow::Result;
use onecat_ops::{OnecatError, OnecatStatus};

#[inline]
fn is_oom_error(err: &anyhow::Error) -> bool {
    matches!(
        err.downcast_ref::<OnecatError>(),
        Some(OnecatError::Abi {
            status: OnecatStatus::ONECAT_ERR_OOM,
            ..
        })
    )
}

/// Allocates transient prepack workspace before any weight is modified.
/// Returns `Ok(None)` only on `ONECAT_ERR_OOM` (clean RAW fallback); propagates all other errors.
pub(super) fn alloc_prepack_workspace_with<T>(
    need_ws: usize,
    alloc: impl FnOnce(usize) -> Result<T>,
) -> Result<Option<T>> {
    match alloc(need_ws) {
        Ok(buf) => Ok(Some(buf)),
        Err(e) if is_oom_error(&e) => {
            tracing::warn!(
                need_ws_mib = need_ws / (1024 * 1024),
                error = %e,
                "Inkling2 QPN2_VEC4 prepack skipped: transient buffer OOM; staying on RAW NVFP4"
            );
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn abi_err(status: OnecatStatus) -> anyhow::Error {
        anyhow::Error::new(OnecatError::Abi {
            status,
            detail: format!("mock {status:?}"),
        })
    }

    #[test]
    fn prepack_workspace_falls_back_only_on_oom() {
        let ok = alloc_prepack_workspace_with(128, |_| Ok(42usize)).unwrap();
        assert_eq!(ok, Some(42));

        let oom: Result<Option<usize>> =
            alloc_prepack_workspace_with(128, |_| Err(abi_err(OnecatStatus::ONECAT_ERR_OOM)));
        assert_eq!(oom.unwrap(), None);

        for fatal in [
            OnecatStatus::ONECAT_ERR_CUDA,
            OnecatStatus::ONECAT_ERR_INVALID_ARG,
        ] {
            let res: Result<Option<usize>> =
                alloc_prepack_workspace_with(128, |_| Err(abi_err(fatal)));
            assert!(res.is_err(), "non-OOM {fatal:?} must propagate");
        }
    }
}
