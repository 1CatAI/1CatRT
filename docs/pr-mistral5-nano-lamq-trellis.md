# PR: Mistral-5-Nano LookAtMyQuant 32GB row-trellis support on SM70 TP4

Suggested PR title:

```text
feat(mistral5): support LookAtMyQuant 32GB trellis experts and MTP3 on SM70 TP4
```

## Purpose

- Add native SM70 support for the quantized checkpoint
  `shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB`
  (LookAtMyQuant 2..3-bit row-trellis routed experts with FP8 E4M3 block32 spine).
- 1CatRT-ready converted artifact (public, uploaded 2026-12-29, latest commit
  `403be76eb159`):
  https://www.modelscope.cn/models/AlihooWayne/Mistral-5-Nano-LookAtMyQuant-32GB-fp8spine-mtp
  — FP8 E4M3 block32/FP16 spine, `codebooks.bin`, `trellis_meta.json`, and the
  `mtp_rtr2` bundle (`mtp_dense.safetensors`, `experts_mtp.bin`).
- Preserve the existing official MXFP4/NVFP4 Mistral 5 path as the default when
  LAMQ metadata is absent. This PR does not retrain or modify model weights.
- Include MTP support for LookAtMyQuant's bundled `mtp_rtr2` trellis experts and
  the SM70 TP4 runtime kernels required to run the checkpoint on V100.
- Related upstream work (already on `main`, not duplicated by this PR):
  Mistral 5 Nano MXFP4 bring-up (`#1934`, `#1942`, `#1943`, `#1953`) and its
  follow-up fixes. This PR is the LAMQ-compatible delta only.
- Duplicate-PR check: not run in this workspace. Submitter must run
  `gh pr list --repo 1CatAI/1CatRT --state open --search "mistral5 trellis"` and
  check for an existing LAMQ PR before opening.
- AI assistance disclosure: this PR description was drafted with AI assistance.
  A human submitter must review every changed line, run the verification below,
  and complete the sign-off/license checkboxes before submission.

### Scope and diff

- PR branch: `pr/mistral5-lamq-trellis` on `alihoowayne/1CatRT`, rebased onto
  `upstream/main` at `52387981e00a6bc56c6c2be0b5b3ed14a910f4b5`.
- Delta: 17 functional Nano/LAMQ commits plus PR/documentation commits on top;
  25 files, approximately `+4.1k / -205` (see `git diff --stat upstream/main...HEAD`).
- Commit hashes in the inventory below are the original `feat` source commits
  before cherry-pick/rebase; use `git log upstream/main..HEAD` for the current
  PR branch hashes.
- Excluded from PR scope (local tooling only):
  `5c814b8d7f` (local sync/tooling restore) and `5d597358a3` (local agent skills).

## Architecture & Scope

- Affected V2 layers:
  - `L2` SM70 kernels (`csrc/sm70/kernels/moe/moe_trellis_latent.cu`,
    `moe_mxfp4_latent.cu`)
  - `L2.5` C ABI/sys-ops (`csrc/core`, `onecat-sys`, `onecat-ops`)
  - `L3` plan/weights/vision/models (`onecat-weights`, `onecat-models`)
  - `docs-ci` (`docs/design/trellis-mtp-future-optimizations.md`)
- Existing family path: extends the existing `mistral5` LatentMoE path and
  `OnecatMoeMxfp4LatentDesc`; no new model runner or engine-level model branch.
- Weight format: `trellis_meta.json`, `codebooks.bin`, `experts_layer_XX.bin`
  (and `experts_mtp.bin` for `mtp_rtr2`) alongside the FP8-converted spine.
  Supported trellis rates: `rtr2`, `rtr2p25`, `rtr2p5`, `rtr2p75`, `rtr3`
  (SG bits 64/72/80/88/96; 12-bit state indices into a 4096-entry codebook).
- Rotation: TP4 decomposes the 4096-wide Hadamard rotation into local `H_1024`
  and cross-rank `H_4` mixing. `K=768` uses the Paley-12 decomposition.
- Prefill uses a BM32xBN32 HMMA884 tiled kernel with SG word reuse; decode uses
  paired-column GEMV with `kCols` dispatch by active group count; `M <= 6`
  decode and MTP verify use the 1-warp fused router.
- No silent fallback: existing MXFP4/NVFP4 paths remain unchanged; malformed or
  unsupported trellis metadata is rejected rather than reinterpreted as FP16.

| Path / capability | Format / precision | Conditions (shape, TP/PP, KV codec, graph) | Expected selection / fallback | Evidence (static / unit / ctest / V100 measured) | Unverified scope |
| --- | --- | --- | --- | --- | --- |
| LAMQ routed experts | 2/2.25/2.5/2.75/3-bit row trellis; FP8 E4M3 block32 spine | TP4, H=768, E=512, top-10, SM70 V100; FP16 KV | Selected when `trellis_meta.json` and `*.codes` are present; otherwise existing MXFP4/NVFP4 | Packer unit tests; `test_moe_trellis`; recorded TP4 benchmarks | TP1/TP2/TP8, non-SM70 GPUs, other shapes |
| LAMQ MTP experts | `mtp_rtr2` trellis experts (1-layer MTP3) | TP4, MTP3 draft/verify | Selected when `trellis_meta.json` has `mtp` | Packer test; recorded greedy consistency/MTP speed logs | Other MTP rates, TP1/TP2/TP8, long-context quality A/B |
| Existing Mistral 5 quant paths | MXFP4 / NVFP4 / FP8 | Existing recipes | Unchanged fallback when no LAMQ metadata | Existing tests + full workspace tests | Regression across every quantization topology not re-run |
| Vision / chat / serving | Pixtral vision; Tekken v15 | Inherited from upstream Mistral 5 | Existing path | Not changed by this PR; full CTest/serving still subject to below | LAMQ + vision combined evaluation not measured in this pass |

## Verification & Test Results

### Commands run on 2026-12-29 (idle GPUs, default 300 W power limit)

The first full CTest run showed 8 failures because an active 95B `onecat serve`
process occupied ~14.9 GiB per V100 (7 OOM-related failures). After stopping the
service, 68/69 passed; `test_prefill_d128` still missed two performance-ratio
assertions because the GPUs were power-capped. After removing the power limit
(the GPUs reported 300 W current/default/max), `test_prefill_d128` passed and a
fresh full CTest passed 69/69. Run this suite only on idle GPUs at the default
power limit.

- [x] `bash tools/v2/check_v2_hygiene.sh --check-source .` — PASS (all source
  checks passed; 458 C ABI symbols parity clean).
- [x] `shellcheck -s bash --severity=error tools/v2/*.sh` — PASS.
- [x] `cargo fmt --manifest-path crates/Cargo.toml --all -- --check` — PASS.
- [ ] `cargo clippy --manifest-path crates/Cargo.toml --workspace --locked --all-targets -- -D warnings` — not run.
- [x] `cargo test --manifest-path crates/Cargo.toml --workspace --locked` — PASS:
  1,525 passed, 0 failed across 23 test suites.
- [x] `ctest --test-dir build/feat/cpp --output-on-failure` — **69/69 passed**
  on idle GPUs at the default 300 W power limit.
  - `test_moe_trellis` PASS (5 rates single rank, TP4 end-to-end, TP4 I=1024
    vs CPU FP64, long prompt, fused/defer, tiled, large-route smoke).
  - `test_abi_layout` PASS.
  - `test_prefill_d128` PASS. This test measures performance ratios and is
    sensitive to GPU occupancy and power caps; run it on idle GPUs at 300 W.
- [x] `onecat audit-ptx build/feat/cpp/lib1cat_sm70.so --strict` — PASS:
  `kernels=3067 sms=['70'] fails=0 (max_lmem=0B, max_regs=128)` with existing
  allowlisted high-register kernels.
- [x] `onecat doctor --json` — `healthy: true`, ABI 20401, 4 ×
  Tesla V100-SXM2-16GB, SM70, 1530 MHz SM / 877 MHz memory.
- [x] `git diff --check upstream/main...feat` — PASS after trimming trailing
  blank lines in `csrc/sm70/kernels/moe/moe_trellis_latent.cu`.
- [ ] Full `check_v2_hygiene.sh --all --strict-fmt . build/cpp`, ELF `DT_NEEDED`
  check, and human license/sign-off checkboxes — not completed.

### Benchmark / Quality Evidence (historical local logs, not re-run in this pass)

- Baseline commit SHA vs PR commit SHA: no upstream LAMQ baseline exists;
  Track A/B before -> after is **not yet measured**. The values below are local
  `feat` reference logs and must not be presented as upstream A/B evidence.
- Hardware: 4 × Tesla V100-SXM2-16GB (SM70, NVLink), TP4.
- Recorded 1,024-token benchmark (`feat_step5_*` logs, 2026-12-29):
  - prefill 5,249.8 tok/s (4,096: 6,122.1; 16,384: 6,161.0);
  - decode without MTP 131.3 tok/s (TPOT 7.62 ms);
  - MTP3: 342.4 tok/s, 11.50 ms/round, average 3.94 delivered tokens/round.
- Recorded Pelican 512K MTP sample (`pelican_20261229_step5_mtp`):
  decode 195.3 tok/s, prefill 1,049.9 tok/s, TTFT 0.088 s.
- Recorded non-trellis regression (Muse-Glimmer 1.5 30B, 1,024-token):
  `main` vs `feat`: prefill 5,427.5 / 5,434.2 tok/s, TPOT 7.08 / 7.08 ms,
  decode 141.3 / 141.3 tok/s, greedy output identical.
- Full 30B, 95B, and multi-agent benchmark reruns must be performed on the
  rebased PR head before merge.

## Commit Inventory (Nano/LAMQ source delta, 17 functional commits)

> The PR branch has these commits cherry-picked and rebased onto current
> `upstream/main`; the hashes below identify the original `feat` source commits.
> Run `git log --oneline upstream/main..HEAD` on the PR branch for current SHAs.

| Commit | Work |
| --- | --- |
| `1ede17f2c6` | Keep FP8 E4M3 block32 spine resident in `.1cw` |
| `af43ceecce` | Add LookAtMyQuant 32GB trellis experts on SM70 TP4 |
| `f5598465d4` | Tidy direct includes flagged by include-cleaner |
| `1cc211ce44` | Fix expert-route chunk-total broadcast for `E > 32` |
| `edc4144dce` | Add `bench_moe_trellis`, long-prompt/fused/defer tests, gate `d_trellis_inter` |
| `cb476e2bc0` | Precompute bit-offset table and hoist row scale in matmul |
| `b8b3029569` | Warp-cooperative GEMV matmul with slot chunking |
| `8fa401d5ae` | Fix multi-block count-zeroing race in classic route |
| `2e6c398656` | Per-token input rotation, in-place inter, fast `cnt=1`, L1 Hadamard tables, 256-thread rotations |
| `be5960d6cb` | BM32xBN32 tiled prefill kernel with double-buffered shared tiles |
| `11fb286990` | Support MTP trellis experts from LookAtMyQuant `mtp_rtr2` |
| `918b9b98d1` | Decompose TP4 rotation into local `H_I` and cross-rank `H_tp` mix |
| `9cc50caa84` | BM32xBN32 HMMA884 prefill kernel with SG word reuse |
| `5e57f34cd6` | Paired-column decode GEMV with `kCols` dispatch by group count |
| `18b7668694` | Small fused router for `M <= 6` decode and MTP verify |
| `2583d2fdbe` | Pair-map Hadamard butterflies, early-exit empty groups, trim HMMA word loads |
| `b1fbc0e3ea` | Document remaining low-risk and deferred high-risk optimization directions |

### Already-upstream Nano work (context, not in this PR diff)

The original official MXFP4 Mistral 5 Nano SM70 engine and its follow-up fixes
already exist on `upstream/main`, including `#1934` bring-up, `#1942`
correctness/serving fixes, `#1943` Chunkwise WY HMMA884 GDP/MTP improvements,
`#1953` Pixtral vision/Leviathan sampling/fused wide-residual prefill, and later
Mistral 5-specific fixes such as `#1986`, `#1998`, `#2144`, `#2146`, `#2166`,
`#2168`, `#2170`, `#2175`, `#2251`, `#2256`, `#2275`, `#2276`, `#2277`, `#2337`.
Those are not duplicated by this PR.

## Unverified Scope & Follow-up Gaps

- Re-run CTest/Rust tests/hygiene/PTX audit on the rebased PR branch with idle
  GPUs at default 300 W, and update verification numbers above. The recorded
  69/69 CTest result was captured on the pre-rebase `feat` tree.
- TP1/TP2/TP8 trellis execution, non-SM70 GPUs, and other sequence/topology
  combinations were not validated in this pass.
- No quantitative quality comparison between LAMQ 32GB and official MXFP4
  checkpoint was produced; only greedy consistency and local benchmarks exist.
- Converted model artifact is published externally at
  https://www.modelscope.cn/models/AlihooWayne/Mistral-5-Nano-LookAtMyQuant-32GB-fp8spine-mtp
  (public, ModelScope commit `403be76eb159`); weights are not vendored in this
  PR. Preserve the original `LICENSE.md`, attribution, and derivative notices.
- Human review, `git commit -s` sign-off, MITNC-1.0 licensing checkbox, and
  duplicate-PR search remain for the submitter.
