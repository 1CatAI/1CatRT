# Hy4.1-flash on 4× / 8× Tesla V100-SXM2-32GB (1CatRT SM70)

End-to-end V100 quantization, serving, and verification recipe for **`tencent/Hy4.1-flash`** (`155.5B` total parameters excluding Engram tables, `~12B` active per token) on **`1CatRT v2.1.0+`** (pure Rust 2024 + SM70 CUDA, zero Python / zero `libtorch`).

## Architecture Overview (`Hy4.1-flash` vs `Hy4-flash`)

- **Backbone**: 42 layers (`layer 0` dense SwiGLU MLP, layers `1–41` 512-expert routed LatentMoE with `top-16` routing, `routed_expert_hidden_size=1536`, `moe_intermediate_size=1536`, plus one shared expert), 4-stream implicit Hyper-Connections (`iHC`, `hc_mult=4`), hybrid `1:3` Sparse/SWA absorbed MLA (`kv_lora_rank=512`, `qk_rope_head_dim=64`, `kv_dim=576`, ratio-4 Gated Compressed Indexer on 12 sparse layers), and 4× FP8 Engram tables at layers `1, 11, 21, 31` (`165M` rows × 16 heads × 96 dim each, `~64 GB` total in pinned/mmap host memory).
- **DFly2.1 Built-in Speculative Drafter**: 5-layer parallel-block MLA drafter (`dfly_block_size=8`, `dfly_logit_correction_num_slots=7`, `dfly_sample_from_anchor=true`, `dfly_mtp_fusion="fuse012"`, low-rank rank-128 `logit_correction` with per-slot `slot_scale[7]`, `dfly_target_kv_layers=[25, 29, 33, 37, 41]`). Reads the backbone's paged MLA KV caches directly with zero extra KV cache VRAM.
- **Chat Template & Parsers (`:opensource` tags)**: Uses `<think:opensource>` / `</think:opensource>` for reasoning and `<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V</arg_value:opensource></tool_call:opensource></tool_calls:opensource>` for XML tool calls. Accepts `reasoning_effort` in `["no_think", "high"]` (mapped automatically from `enable_thinking: false -> "no_think"`).

## 1. Quantization Recipe (`Hy4.1-flash-W4A16-AWQ`)

Built from pinned upstream BF16 (`tencent/Hy4.1-flash` @ `e08355106a4203e212bc512c809912a28d2509ff`, `411 GiB` / 132 shards):

1. **Routed Experts (`41` MoE layers, `512` experts/layer)**: Sequential layer-by-layer W4A16-AWQ `g32` damped GPTQ (`damp=1e-5`, natural order, 16-step diagonal-Hessian clipping search) calibrated over `581,183` tokens (`1,244` mixed calibration sequences). Across all `62,976` quantized expert matrices, only `6` Cholesky escalations occurred (all on layer 40).
2. **Engram Tables (`4` tables, layers `1, 11, 21, 31`)**: Re-encoded with Tencent's exact FP8 round trip and verified against Gate G1 (`worst_block_normed_rel_err <= 5.63e-15` across `5,156,864` sampled rows per table).
3. **Unquantized / Preserved Components**: Attention (MLA + compressed indexer), dense layer 0, iHC streams, routers, embeddings, LM head, full `vit.*` vision tower, and all 5 DFly2.1 layers + `mtp_fusion` + `logit_correction` + `confidence_head` remain at source BF16 precision.
4. **Optional W8 Shared-Expert Sidecar**: `hy4-v100-shared-w8.safetensors` (`616.7 MB`, `w8b-gptq-g32-int8-sym`, `max_dequant_rel_err <= 7e-05`, Gate G2 OK) is automatically detected, verified against the checkpoint content SHA-256, and packed into symmetric `w8a16` (`u8b128`, `group_size=32`) `.1cw` shared-expert tensors by `onecat pack`, then repacked on GPU to SM70 `AWQ_QPN` at load time and executed through fused `onecat_gemm_wna16` (`fuse_silu_mul=true` on `gate_up_proj`, saving ~136 MB/GPU VRAM and ~2× shared-expert decode bandwidth). Checkpoints without the sidecar seamlessly keep FP16 shared experts.
5. **Total Checkpoint Size**: `157 GB` on disk (including all 4× 16 GB Engram FP8 tables), verified with `SHA256SUMS`.

## 2. 1CatRT SM70 Implementation Highlights

- **Zero-Spill SM70 CUDA Kernels (`max_lmem = 0B`, `regs <= 128`)**:
  - `onecat_ihc_{init,pre,post}_fp16` & `onecat_channel_gate_add_fp16` (4-stream iHC + DFly2.1 `fuse012`)
  - `onecat_ngram_{fp8_dequant_norm,multihead_gate_add}_fp16` (4× FP8 Engram tables + bit-exact NumPy PCG64 hash multipliers)
  - `onecat_mla_interleaved_rope_join_{fp16,i8,fp8_ds}` & `onecat_attn_mla_latent_{fp16,i8,fp8_ds}` (absorbed 576-dim latent paged MLA with selectable sparse KV codecs — `fp16` 1152 B/tok, `fp8_ds_mla` / `fp8` 656 B/tok [512B FP8 E4M3FN in 4×128 groups + 16B 4×FP32 scales + 128B full-FP16 RoPE tail], and `int8` 580 B/tok — bounded per-sequence FP16 SWA ring for the 30 SWA layers, and causal private scratch KV for DFly2.1)
  - `onecat_compressed_indexer_{pool,topk}_fp16` (ratio-4 gated compressed sparse indexer)
  - `onecat_gemm_fp16_strided_batched` (head-batched MLA `w_uk` / `w_uv` absorption)
- **All-Fixed-First, Size-KV-Last VRAM Allocation**: Allocates fixed buffers (RoPE, Engram, SWA rings, indexer tails, LM head, scratch, DFly2.1) before querying live free VRAM for the sparse MLA KV pool — unlocking up to **`265,312` resident `fp8_ds_mla` KV tokens on 4× V100 (TP4)** and **`1,457,264` (`1.46M`, > full 1M native context) on 8× V100 (TP8)**.
- **Fast Load-Time 3D MoE GPU `AWQ_QPN` Repacking**: All `164` WNA16 tensors (`82` 3D MoE + `82` W8 shared-expert tensors when the sidecar is present) repack on GPU from `ROW_MAJOR` to SM70 HMMA884 `AWQ_QPN` in `~0.9s–1.4s` at boot.

## 3. Build, Pack & Serve

### Build `1CatRT` (SM70)

```bash
cmake -S csrc/sm70 -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/cpp -j
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat
```

### Pack Checkpoint to `.1cw` (`--tp 4` or `--tp 8`)

Engram FP8 tables are hard-linked (zero extra disk copy; `~108 GB` per pack):

```bash
export LD_LIBRARY_PATH="$PWD/build/cpp:/usr/local/cuda-12.8/lib64"
export ONECAT_SM70_LIB_DIR="$PWD/build/cpp"

# 4x V100 (TP4)
./crates/target/release/onecat pack \
  --model ./Hy4.1-flash-W4A16-AWQ \
  --out ./Hy4.1-flash-W4A16-AWQ-tp4 --tp 4

# 8x V100 (TP8, full 1M-context resident KV)
./crates/target/release/onecat pack \
  --model ./Hy4.1-flash-W4A16-AWQ \
  --out ./Hy4.1-flash-W4A16-AWQ-tp8 --tp 8
```

### Serve with DFly2.1 (`k=7`) + `fp8_ds_mla` KV + CUDA Graphs

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="$PWD/build/cpp:/usr/local/cuda-12.8/lib64"
export ONECAT_SM70_LIB_DIR="$PWD/build/cpp"

# 4x V100 (TP4, up to 265K resident fp8_ds_mla KV tokens at util 0.96)
CUDA_VISIBLE_DEVICES=0,1,2,3 ./crates/target/release/onecat serve \
  --model ./Hy4.1-flash-W4A16-AWQ-tp4 \
  --served-name hy4.1-flash \
  --devices 0,1,2,3 --tp 4 \
  --host 0.0.0.0 --port 8000 \
  --max-concurrency 4 \
  --kv-codec fp8_ds_mla \
  --gpu-memory-util 0.96 \
  --mtp-steps 7

# 8x V100 (TP8, full 1,048,576 native context with 1.22M–1.46M resident fp8_ds_mla KV tokens)
./crates/target/release/onecat serve \
  --model ./Hy4.1-flash-W4A16-AWQ-tp8 \
  --served-name hy4.1-flash \
  --devices 0,1,2,3,4,5,6,7 --tp 8 \
  --host 0.0.0.0 --port 8000 \
  --max-context 1048576 \
  --max-concurrency 8 \
  --kv-codec fp8_ds_mla \
  --gpu-memory-util 0.92 \
  --mtp-steps 7
```

> **Dual-quad 8× V100 note**: When running two TP4 instances concurrently on an 8-GPU node, isolate each instance with `CUDA_VISIBLE_DEVICES=0,1,2,3` and `CUDA_VISIBLE_DEVICES=4,5,6,7` (passing `--devices 0,1,2,3` to each) so neither process creates an idle CUDA primary context on the other quad.

## 4. Verification & Benchmarks

Measured on **4× and 8× Tesla V100-SXM2-32GB** (NVLink quad / DGX-1 dual-island NVLink, unthrottled `1530 MHz` SM / `1026 MHz` HBM2, `0` uncorrected ECC errors) with `1CatRT v2.1.0+`, W8 shared-expert sidecar, `fp8_ds_mla` MLA KV (FP16 KV for REF16 L1 parity), and DFly2.1 `k=7`.

### L1 Exactness & Capability vs True BF16 (`tencent/Hy4.1-flash`)

| Check | Result |
| --- | --- |
| Offline FP32 KL (40 REF16 cases / 2,560 decode positions) | `0.04606` nats mean (`p95 = 0.12648`), **`95.70%`** top-1 agreement |
| Served `1CatRT` `AWQ_QPN` KL (40 REF16 cases / 2,560 positions, FP16 KV) | **`0.03480`** nats mean (`p95 = 0.11987`), **`95.82%`** top-1 agreement |
| Served `1CatRT` `fp8_ds_mla` + W8 shared sidecar KL (640 pos) | **`0.02668`** nats mean |
| Engram Gate G1 round trip (all 4 tables, 5.16M rows/table) | `worst_block_normed_rel_err <= 5.63e-15` (PASS) |
| Reasoning `:opensource` (`high` / `no_think`, sync & SSE stream) | PASS (`0` tag leaks, 100% stream parity) |
| Tool calling (`auto`, `required`, named function) | PASS (all 3 modes valid structured `tool_calls`) |
| Prefix-cache determinism (3,161-tok prompt, Engram active) | PASS (bit-identical cold vs warm output) |
| GPQA Diamond 198q (`high`, 16k cap / `no_think`, DFly2.1 `k=7`) | **`165/198` (`83.33%`)** / **`104/198` (`52.53%`)**, `0` errors |
| Capability & confabulation (GSM8K / factual / coherence / judged confab) | `5/5` / `5/5` / `0/10` failures / `0/8` judged confab, `0` degen |

### L2 Throughput — TP4 (4× V100) vs TP8 (8× V100) (`onecat bench`, `fp8_ds_mla`, DFly2.1 `k=7`, `--gpu-memory-util 0.96`)

Measured on `Hy4.1-Flash-Uncensored v5` (identical architecture, weight layout, and W8 shared-expert sidecar to `Hy4.1-flash-W4A16-AWQ`):

| Concurrency | Prompt Len | TP4 TTFT (ms) | TP4 Prefill (tok/s) | TP4 Decode (tok/s) | TP8 TTFT (ms) | TP8 Prefill (tok/s) | TP8 Decode (tok/s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C1 | `1,024` | `331.0` | `3,093.6` | `242.6` (`25.8 ms/rd` p50, AL `6.35`) | **`276.9`** | **`3,698.8`** | **`327.6`** (`22.0 ms/rd` p50, AL `7.29`) |
| C1 | `4,096` | `1,557.3` | `2,630.1` | `236.9` (`28.6 ms/rd` p50, AL `7.29`) | **`1,241.4`** | **`3,299.5`** | **`260.1`** (`25.0 ms/rd` p50, AL `7.73`) |
| C1 | `8,192` | `3,257.9` | `2,514.5` | `248.8` (`29.8 ms/rd` p50, AL `7.97`) | **`2,605.7`** | **`3,143.9`** | **`273.7`** (`26.0 ms/rd` p50, AL `7.97`) |
| C1 | `16,384` | `6,943.4` | `2,359.7` | `219.4` (`32.1 ms/rd` p50, AL `7.73`) | **`5,619.7`** | **`2,915.5`** | **`248.8`** (`27.9 ms/rd` p50, AL `7.73`) |
| C1 | `32,768` | `15,402.1` | `2,127.5` | `193.4` (`36.5 ms/rd` p50, AL `7.73`) | **`12,748.1`** | **`2,570.4`** | **`213.4`** (`32.1 ms/rd` p50, AL `7.73`) |
| C4 | `4×1,024` | `1,254.8` | `3,264.4` | `415.9` (`451.7` steady, `53.4 ms/rd`) | **`944.3`** | **`4,337.4`** | **`374.2`** (**`511.7`** steady, `42.8 ms/rd`) |
| C4 | `4×4,096` | `6,822.5` | `2,401.5` | `140.9` (`493.0` steady, `63.4 ms/rd`) | **`5,451.5`** | **`3,005.4`** | **`204.6`** (**`617.5`** steady, `51.6 ms/rd`) |
| C8 | `8×1,024` | `2,736.5` | `2,993.6` | `263.9` (`489.1` steady, `82.1 ms/rd`) | **`1,852.3`** | **`4,422.6`** | **`456.5`** (**`750.0`** steady, `61.9 ms/rd`) |

- **SM70 V100 Optimizations**: Token- and head-tiled WMMA (`16×16×16` FP16×FP16→FP32) latent-576 MLA prefill (`fp16` & `fp8_ds_mla`, `num_tokens >= 128`, `0B` spill), 64-stripe parallel compressed-indexer pool + 64-group/CTA scorer + exact 4-pass 8-bit radix Top-K select, 512-thread SMEM-cached `ihc_pre` + multi-CTA `uint4` `ihc_post`, grouped HMMA MoE verify (`M >= 6`) with deterministic slot-reduce epilogue (zero FP32 `atomicAdd` jitter for `M <= 64`), DFly2.1 Draft + 42-layer Verify CUDA Graph capture/replay, 1-hop NVLink `p2p_ll_top1x` logit-correction argmax, lossless QPN4/QPN8 LM-head certification, and 4-thread parallel Engram host staging.
- **Resident KV Capacity (`fp8_ds_mla`, `--gpu-memory-util 0.96`)**: TP4 **`111,952`–`181,120` tokens** (`max_conc=4`–`8`, warm boot `30.2s`), TP8 **`1,151,792` tokens** (`max_conc=16`, full `1M` native context + `96` prefix state slots, warm boot `30.7s`). Note: on TP4, pass `--max-concurrency 4` (or `8`) so `effective_max_context` stays at `71K–105K` instead of clamping to `25K` at default `max_concurrency=16`.

### L2 Baseline Reference — `Hy4.1-flash-W4A16-AWQ` TP4 FP16 KV (`1,024`-tok prompt, `--gpu-memory-util 0.96`)

| Mode | Concurrency | Decode tok/s | Steady Decode tok/s | Avg Accept Len (`k=7`) | Steady Draft Accept |
| --- | --- | --- | --- | --- | --- |
| Plain (`--mtp-steps 0`) | C1 | `60.2` | `60.2` | — | — |
| Plain (`--mtp-steps 0`) | C4 | `170.2` | `170.3` | — | — |
| Plain (`--mtp-steps 0`) | C8 | `157.1` | `239.1` | — | — |
| DFly2.1 Track B (dynamic) | C1 | **`182.3`** | **`182.5`** | **`6.07`** | **`72.45%`** |
| DFly2.1 Track B (dynamic) | C4 | **`391.5`** | **`441.8`** | **`5.79`** | **`67.95%`** |
| DFly2.1 Track B (dynamic) | C8 | `260.1` | **`517.7`** | **`5.67`** | **`66.68%`** |

## License

`tencent/Hy4.1-flash` weights and derivatives are subject to the **Tencent Hy License**. `1CatRT` is licensed under `MITNC-1.0`.
