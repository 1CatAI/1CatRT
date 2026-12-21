<!-- SPDX-License-Identifier: LicenseRef-MITNC-1.0 -->
<!-- Copyright (c) 2026 1CatAI and contributors -->

# Experimental RTX 3090 build for Qwen3.8-27B-FP8

This opt-in build reuses the dense hybrid runner, FP8 block weights, QPN8 decode,
FP16 prefill and the existing C ABI. It compiles AOT for SM86 only. The default
build still produces the Volta library. Keep the two build and pack directories
separate. The SM86 session selects cuBLAS default math to avoid narrowing large
FP32 inputs to FP16 in SGEMM.

Tested on **one or two 48 GiB RTX 3090 cards** with text input, PP1, FP16 KV,
CUDA graphs, concurrency 1 and MTP off. The TP1 weight pack alone exceeds
24 GiB. Two standard 24 GiB cards have not been tested. FP8 describes the
checkpoint and weight layout. Arithmetic uses the existing emulated path.

TP2 needs two distinct SM86 devices with mutual peer access and native peer
atomics. The tested pair has an NVLink bridge. The planner rejects an incomplete
peer mesh even with strict planning off. The dense runner reuses fused P2P
AllReduce and RMSNorm. Greedy top-1 uses local argmax and AllGather.
PCIe-only pairs, larger TP groups, vision, other models and other KV codecs
are outside this experiment.

## Build from the repository root

Use Linux, Rust from the repository toolchain, CMake, Ninja and a CUDA toolkit
with SM86 support. The test used CUDA 13.5. Set `MODEL` to the local Hugging Face
checkpoint directory. Choose `TP=1` for one GPU or `TP=2` for an NVLink pair.
Use a fresh writable pack directory for each TP size.

```bash
cmake -S csrc/sm70 -B build/sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DONECAT_EXPERIMENTAL_SM86=ON
cmake --build build/sm86 -j 16
export ONECAT_SM86_LIB_DIR="$PWD/build/sm86"
export LD_LIBRARY_PATH="$ONECAT_SM86_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo build --manifest-path crates/Cargo.toml --workspace --release --locked \
  --features onecat-sys/experimental-sm86 --target-dir build/rust-sm86
BIN="$PWD/build/rust-sm86/release/onecat"

TP=2
case "$TP" in
  1) devices=0 ;;
  2) devices=0,1 ;;
  *) exit 1 ;;
esac
export CUDA_VISIBLE_DEVICES="$devices" ONECAT_VISION=0 CUDA_DISABLE_PTX_JIT=1
"$BIN" doctor --json
: "${MODEL:?Set MODEL to the Qwen3.8-27B-FP8 directory}"
PACK="$PWD/build/pack-sm86-tp$TP"
"$BIN" pack --model "$MODEL" --tp "$TP" --out "$PACK"
args=(--model "$MODEL" --pack-dir "$PACK" --tp "$TP" --devices "$devices"
      --kv-codec fp16
      --max-context 66560 --max-concurrency 1 --prefill-chunk 2048
      --mtp-steps 0 --gpu-memory-util 0.90)
"$BIN" plan "${args[@]}" --json
"$BIN" bench "${args[@]}" --concurrency 1 --prefill-lens 1024,4096,16384 \
  --decode-steps 128 --prefix-mode cold --no-spec-dynamic
"$BIN" serve "${args[@]}" --host 127.0.0.1 --port 18586 \
  --served-name qwen38-fp8 --default-greedy
```

In a second terminal with the same `BIN` and `TP`, run the HTTP smoke suite.
The hardware check in this suite targets V100. Check the SM86 library, selected
device and clocks with `doctor` separately.

```bash
"$BIN" verify --base-url http://127.0.0.1:18586 --model qwen38-fp8 \
  --tp "$TP" --skip-hw-check --json-out verify.json
```

## Limitations

Keep this configuration experimental. Cross-shape prefix numerics and a fused
MoE test need follow-up on Ampere. The existing strict audit requires SM70
cubins and applies Volta resource limits. Run it on the default SM70 artifact.
An SM86-specific resource audit and V100 hardware performance comparison are
still needed before release.

## Optional 1catmarlin 0.3.0 experiment

This SM86 build links `lib1cat_sm86_marlin.so`. It runs the upstream FP8
Marlin kernel for 1 to 16 rows. Larger calls expand Marlin weights in balanced
N slices and use the existing FP16 cuBLASLt NN path with FP32 accumulation.
The kernel uses FP16 activations and FP16 block scales after exponent
compensation. The checkpoint stays E4M3. Compare floating-point results using
the limits in `test_fp8_marlin` and paired task scores.

Provide a local copy of the
[pinned SGLang source](https://github.com/sgl-project/sglang/tree/87c7111d60cd96885c2df5a4f0b6f7ceefd45c95)
at `SGLANG_SRC`. CMake verifies all five input headers. Only CUDA headers and
templates are compiled into the library. The source checkout is only needed
at build time. See NOTICE and LICENSES/Apache-2.0.txt.

```bash
: "${SGLANG_SRC:?Set SGLANG_SRC to the pinned SGLang checkout}"
cmake -S csrc/sm70 -B build/marlin -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DONECAT_EXPERIMENTAL_SM86=ON -DONECAT_MARLIN_SOURCE="$SGLANG_SRC"
cmake --build build/marlin -j 16 --target 1cat_sm70 test_fp8_marlin \
  test_abi_layout test_runtime_comm test_comm_allgather_stress \
  test_sm86_prefill test_sm86_decode test_attn_ssm_spec
export ONECAT_SM86_LIB_DIR="$PWD/build/marlin"
export LD_LIBRARY_PATH="$ONECAT_SM86_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ctest --test-dir build/marlin --output-on-failure \
  -R 'test_(fp8_marlin|sm86_prefill|sm86_decode|attn_ssm_spec|abi_layout|runtime_comm|comm_allgather_stress)$'
cargo build --manifest-path crates/Cargo.toml --workspace --release --locked \
  --features onecat-models/sm86-marlin --target-dir build/rust-marlin
BIN="$PWD/build/rust-marlin/release/onecat"
```

Use the TP2 commands above starting at `TP=2`. The experimental bundle also
includes `bin/1catmarlin` as an alias for `bin/onecat`. For that bundle, set
`BIN="$PWD/bin/1catmarlin"` and prepend `$PWD/lib` to `LD_LIBRARY_PATH` from
the extracted directory. Confirm the active library with `"$BIN" doctor --json`.

Only the dense runner opts in. Eligible local shards have 128 by 128 blocks,
N and K divisible by 128, both at most 65536 and N*K within signed 32-bit
indexing. The loader repacks codes once using its existing scratch space,
preserves FP32 scales, and keeps a separate in-memory layout tag. Other shapes
retain the existing QPN8 or raw weight handling. The disk pack is unchanged.
The SM86 Marlin target adds the following paths.

* Causal, single-sequence FP16 KV with 16-token pages, 256-wide heads,
  and 64 to 65536 queries uses a warp per eight queries. It streams 32 keys
  per step with double-buffered asynchronous loads, online softmax and FP32
  output accumulation. The schedule follows [FlashAttention-2](https://arxiv.org/abs/2307.08691).
  Sliding windows, other codecs and small tails retain the existing dispatch.
* Single-token, single-sequence causal decode with 12 query heads, 2 KV
  heads, D256 and 16-token FP16 pages uses 82 splits per KV head. Four
  warps share a page and each warp accumulates 64 channels in FP32.
  The kernel uses the live sequence length on graph replay and reuses
  the gated FP16 split-K combine. Sliding windows, other shapes, unaligned
  inputs and insufficient workspace retain the previous dispatch.
  Run `build/marlin/test_sm86_decode` for shuffled-page graph replay
  against FP64 and add `--bench` for repeated graph timings in microseconds.
* The [Gated DeltaNet](https://arxiv.org/abs/2412.06464) recurrence reuses
  the WY preparation and normalization. Each warp owns a 128 by 8 FP32 state
  tile. The original scale boundaries, 64-token chunk length and FP16
  intermediate rounding points are preserved. Tensor Core reduction order
  can change, so always compare outputs against a reference.
* Compatible groups of two to four FP8 projections share the same input.
  At M >= 256 one kernel expands groups of three or four into a common matrix, then
  one FP32-accumulation GEMM computes the outputs. The scratch requirement
  is `2 * sum(N) * (K + M)` bytes. At M <= 16 the group shares a metadata
  launch and retains the original split-K reduction for each matrix.
  Two-way prefill uses individual GEMMs. With 2048 rows the joint QKV
  and Z projection measured 2.90 ms versus 2.65 ms for two GEMMs on one
  TP2 rank. The four-way Q, gate, K, V projection measured 2.29 ms versus
  2.46 ms including expansion and splitting. These are profiler averages.
  Intermediate sizes, insufficient workspace and incompatible shapes use
  individual paths. No extra persistent buffers or new pack formats are needed.

The SM86 variant was exercised on two NVLink 48 GiB 3090s with concurrency 1,
FP16 KV and MTP disabled. Default speculation, other GPUs, and other model
families have no qualification from these results.
