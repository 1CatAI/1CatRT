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
