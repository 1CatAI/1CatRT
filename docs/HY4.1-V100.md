# Hy4.1-flash on 4× Tesla V100-SXM2-32GB (1CatRT SM70)

End-to-end V100 quantization, serving, and verification recipe for **`tencent/Hy4.1-flash`** (`155.5B` total parameters excluding Engram tables, `~12B` active per token) on **`1CatRT`** (pure Rust 2024 + SM70 CUDA, zero Python / zero `libtorch`).

## Architecture Overview (`Hy4.1-flash` vs `Hy4-flash`)

- **Backbone**: 42 layers (`layer 0` dense SwiGLU MLP, layers `1–41` 512-expert routed LatentMoE with `top-16` routing, `routed_expert_hidden_size=1536`, `moe_intermediate_size=1536`, plus one shared expert), 4-stream implicit Hyper-Connections (`iHC`, `hc_mult=4`), hybrid `1:3` Sparse/SWA absorbed MLA (`kv_lora_rank=512`, `qk_rope_head_dim=64`, `kv_dim=576`, ratio-4 Gated Compressed Indexer on 12 sparse layers), and 4× FP8 Engram tables at layers `1, 11, 21, 31` (`165M` rows × 16 heads × 96 dim each, `~64 GB` total in pinned/mmap host memory).
- **DFly2.1 Built-in Speculative Drafter**: 5-layer parallel-block MLA drafter (`dfly_block_size=8`, `dfly_logit_correction_num_slots=7`, `dfly_sample_from_anchor=true`, `dfly_mtp_fusion="fuse012"`, low-rank rank-128 `logit_correction` with per-slot `slot_scale[7]`, `dfly_target_kv_layers=[25, 29, 33, 37, 41]`). Reads the backbone's paged MLA KV caches directly with zero extra KV cache VRAM.
- **Chat Template & Parsers (`:opensource` tags)**: Uses `<think:opensource>` / `</think:opensource>` for reasoning and `<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V</arg_value:opensource></tool_call:opensource></tool_calls:opensource>` for XML tool calls. Accepts `reasoning_effort` in `["no_think", "high"]` (mapped automatically from `enable_thinking: false -> "no_think"`).

## 1. Quantization Recipe (`Hy4.1-flash-W4A16-AWQ`)

Built from pinned upstream BF16 (`tencent/Hy4.1-flash` @ `e08355106a4203e212bc512c809912a28d2509ff`, `411 GiB` / 132 shards):

1. **Routed Experts (`41` MoE layers, `512` experts/layer)**: Sequential layer-by-layer W4A16-AWQ `g32` damped GPTQ (`damp=1e-5`, natural order, 16-step diagonal-Hessian clipping search) calibrated over `581,183` tokens (`1,244` mixed calibration sequences). Across all `62,976` quantized expert matrices, only `6` Cholesky escalations occurred (all on layer 40).
2. **Engram Tables (`4` tables, layers `1, 11, 21, 31`)**: Re-encoded with Tencent's exact FP8 round trip and verified against Gate G1 (`worst_block_normed_rel_err <= 5.63e-15` across `5,156,864` sampled rows per table).
3. **Unquantized / Preserved Components**: Attention (MLA + compressed indexer), dense layer 0, iHC streams, routers, embeddings, LM head, full `vit.*` vision tower, and all 5 DFly2.1 layers + `mtp_fusion` + `logit_correction` + `confidence_head` remain at source BF16 precision.
4. **Optional W8 Shared-Expert Sidecar**: `hy4-v100-shared-w8.safetensors` (`616.7 MB`, `w8b-gptq-g32-int8-sym`, `max_dequant_rel_err = 6.46e-05`) is automatically detected, verified against the checkpoint content SHA-256, and packed into symmetric `w8a16` (`u8b128`, `group_size=32`) `.1cw` shared-expert tensors by `onecat pack`, then repacked on GPU to SM70 `AWQ_QPN` at load time and executed through fused `onecat_gemm_wna16` (`fuse_silu_mul=true` on `gate_up_proj`, saving ~136 MB/GPU VRAM and ~2× shared-expert decode bandwidth). Checkpoints without the sidecar seamlessly keep FP16 shared experts.
5. **Total Checkpoint Size**: `157 GB` on disk (including all 4× 16 GB Engram FP8 tables), verified with `SHA256SUMS`.

## 2. 1CatRT SM70 Implementation Highlights

- **Zero-Spill SM70 CUDA Kernels (`max_lmem = 0B`, `regs <= 128`)**:
  - `onecat_ihc_{init,pre,post}_fp16` & `onecat_channel_gate_add_fp16` (4-stream iHC + DFly2.1 `fuse012`)
  - `onecat_ngram_{fp8_dequant_norm,multihead_gate_add}_fp16` (4× FP8 Engram tables + bit-exact NumPy PCG64 hash multipliers)
  - `onecat_mla_interleaved_rope_join_{fp16,i8,fp8_ds}` & `onecat_attn_mla_latent_{fp16,i8,fp8_ds}` (absorbed 576-dim latent paged MLA with selectable sparse KV codecs — `fp16` 1152 B/tok, `fp8_ds_mla` / `fp8` 656 B/tok [512B FP8 E4M3FN in 4×128 groups + 16B 4×FP32 scales + 128B full-FP16 RoPE tail], and `int8` 580 B/tok — bounded per-sequence FP16 SWA ring for the 30 SWA layers, and causal private scratch KV for DFly2.1)
  - `onecat_compressed_indexer_{pool,topk}_fp16` (ratio-4 gated compressed sparse indexer)
  - `onecat_gemm_fp16_strided_batched` (head-batched MLA `w_uk` / `w_uv` absorption)
- **Fast Load-Time 3D MoE GPU `AWQ_QPN` Repacking**: All `82` 3D MoE tensors (`41` layers × `{w13, w2}`) repack on GPU from `ROW_MAJOR` to SM70 HMMA884 `AWQ_QPN` layout in `~0.8s` at boot.
- **Native `:opensource` Reasoning, XML Tool Parser & Lark Grammar**: Full sync + 1-byte streaming parity for `<think:opensource>` and `<tool_calls:opensource>`, plus grammar-constrained `tool_choice` (`auto`, `required`, named function) and JSON schema output.

## 3. Quick Start (4× Tesla V100-SXM2-32GB)

### Build `1CatRT` (SM70)

```bash
cmake -S csrc -B build/cpp -DONECAT_ARCH=sm70
cmake --build build/cpp -j
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat
```

### Pack Checkpoint to `.1cw` (TP=4)

Engram FP8 tables are hard-linked (zero extra disk copy):

```bash
export LD_LIBRARY_PATH="$PWD/build/cpp:/usr/local/cuda-12.8/lib64"
export ONECAT_SM70_LIB_DIR="$PWD/build/cpp"

./crates/target/release/onecat pack \
  --model ./Hy4.1-flash-W4A16-AWQ \
  --out ./Hy4.1-flash-W4A16-AWQ-tp4 \
  --tp 4
```

### Serve with DFly2.1 (`k=7`) + CUDA Graphs

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3
export LD_LIBRARY_PATH="$PWD/build/cpp:/usr/local/cuda-12.8/lib64"
export ONECAT_SM70_LIB_DIR="$PWD/build/cpp"

./crates/target/release/onecat serve \
  --model ./Hy4.1-flash-W4A16-AWQ-tp4 \
  --served-model-name hy4.1-flash \
  --devices 0,1,2,3 --tp 4 \
  --host 0.0.0.0 --port 8000 \
  --max-concurrency 8 \
  --kv-codec fp8_ds_mla \
  --gpu-memory-util 0.96 \
  --mtp-steps 7
```

> **Dual-quad 8× V100 note**: When running two TP4 instances concurrently on an 8-GPU node, isolate each instance with `CUDA_VISIBLE_DEVICES=0,1,2,3` and `CUDA_VISIBLE_DEVICES=4,5,6,7` (passing `--devices 0,1,2,3` to each) so neither process creates an idle CUDA primary context on the other quad.

## 4. Verification & Benchmarks

Measured on **4× Tesla V100-SXM2-32GB** (NVLink full mesh, unthrottled `1530 MHz` SM / `1026 MHz` HBM2, `0` uncorrected ECC errors), `TP=4`, `fp16` MLA KV (`54,544` resident KV tokens at `--gpu-memory-util 0.96`, `~36s` cold boot including `0.8s` GPU `AWQ_QPN` repack and `0.4s` CUDA Graph capture).

### L1 Exactness & Capability vs True BF16 (`tencent/Hy4.1-flash`)

| Check | Result |
| --- | --- |
| Offline FP32 KL (40 REF16 cases / 2,560 decode positions) | `0.04606` nats mean (`p95 = 0.12648`), **`95.70%`** top-1 agreement |
| Served `1CatRT` `AWQ_QPN` KL (40 REF16 cases / 2,560 positions) | **`0.03480`** nats mean (`p95 = 0.11987`), **`95.82%`** top-1 agreement |
| Engram Gate G1 round trip (all 4 tables, 5.16M rows/table) | `worst_block_normed_rel_err <= 5.63e-15` (PASS) |
| Reasoning `:opensource` (`high` / `no_think`, sync & SSE stream) | PASS (`0` tag leaks, 100% stream parity) |
| Tool calling (`auto`, `required`, named function) | PASS (all 3 modes valid structured `tool_calls`) |
| Prefix-cache determinism (3,161-tok prompt, 3,152 cached, Engram active) | PASS (bit-identical cold vs warm output) |
| GPQA Diamond 198q (`high`, 16k cap / `no_think`, DFly2.1 `k=7`) | **`165/198` (`83.33%`)** / **`104/198` (`52.53%`)**, `0` errors |
| Capability & confabulation (GSM8K / factual / coherence / judged confab) | `5/5` / `5/5` / `0/10` failures / `0/8` judged confab, `0` degen |

### L2 Throughput (`onecat bench`, `1,024`-tok prompt, `--gpu-memory-util 0.96`)

| Mode | Concurrency | Decode tok/s | Steady Decode tok/s | Avg Accept Len (`k=7`) | Steady Draft Accept |
| --- | --- | --- | --- | --- | --- |
| Plain (`--mtp-steps 0`) | C1 | `60.2` | `60.2` | — | — |
| Plain (`--mtp-steps 0`) | C4 | `170.2` | `170.3` | — | — |
| Plain (`--mtp-steps 0`) | C8 | `157.1` | `239.1` | — | — |
| Plain (`--mtp-steps 0`) | C16 | `152.7` | `279.8` | — | — |
| DFly2.1 Track A (`--no-spec-dynamic`) | C1 | `171.0` | `171.4` | `5.67` | `66.98%` |
| DFly2.1 Track B (dynamic) | C1 | **`182.3`** | **`182.5`** | **`6.07`** | **`72.45%`** |
| DFly2.1 Track A (`--no-spec-dynamic`) | C2 | **`232.8`** | **`233.8`** | **`6.30`** | **`75.19%`** |
| DFly2.1 Track B (dynamic) | C2 | `210.0` | `217.0` | `5.73` | `68.47%` |
| DFly2.1 Track B (dynamic) | C4 | **`391.5`** | **`441.8`** | **`5.79`** | **`67.95%`** |
| DFly2.1 Track A (`--no-spec-dynamic`) | C4 | `297.4` | `392.4` | `5.00` | `59.56%` |
| DFly2.1 Track B (dynamic) | C8 | `260.1` | **`517.7`** | **`5.67`** | **`66.68%`** |
| DFly2.1 Track A (`--no-spec-dynamic`) | C8 | `267.4` | `490.5` | `5.38` | `62.55%` |

### Prefill Throughput (Plain C1, cold prompt)

| Prompt Length | TTFT (ms) | Prefill tok/s | Decode tok/s |
| --- | --- | --- | --- |
| `1,024` | `541.8` | `1,889.9` | `60.2` |
| `4,096` | `2,627.8` | `1,558.7` | `58.4` |
| `16,384` | `11,722.0` | `1,397.7` | `57.4` |
| `32,768` | `25,775.1` | `1,271.3` | `56.6` |

## License

`tencent/Hy4.1-flash` weights and derivatives are subject to the **Tencent Hy License**. `1CatRT` is licensed under `MITNC-1.0`.
