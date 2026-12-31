// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Pure-SM70 MiniCPM-o 5.5 Vision Transformer (`vpm` 27L SigLIP + `vit_merger` + `resampler`).

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGemmFp16Desc, OnecatStream,
    OnecatVisionLayerNormDesc, OnecatVisionSdpaDesc, OnecatVisionSpatialMergeDesc, Session,
};
use onecat_weights::WeightArena;

use crate::minicpmo_preprocess::{
    MINICPMO_SCALE_RESOLUTION, MINICPMO_SIZE_DIVISOR, nearest_pos_embed_ids,
    pack_minicpmo_patches_f16, plan_minicpmo_resize,
};
use crate::pixtral_vit::resize_rgb_bicubic;
use crate::preprocess::RgbImage;
use crate::tower_types::{VisionLayerNormWeights, VisionLinear};

type VitMergerOutput = (DeviceBuffer, Vec<(usize, usize)>, DeviceBuffer);

/// Returns `true` when `arena` contains MiniCPM-o 5.5 `vpm.*` + `resampler.*` weights.
pub fn has_minicpmo_vision_weights(arena: &WeightArena) -> bool {
    arena.has("vpm.embeddings.patch_embedding.weight")
        && arena.has("resampler.mlp.0.linear_2.weight")
}

pub(crate) struct AttentionWeights {
    pub(crate) q_proj: VisionLinear,
    pub(crate) k_proj: VisionLinear,
    pub(crate) v_proj: VisionLinear,
    pub(crate) out_proj: VisionLinear,
}

/// Both global and 2x2 window attention consume the same scratch space.
struct AttentionWorkspace<'a> {
    sess: &'a Session,
    stream: OnecatStream,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    output: DeviceBuffer,
    heads: i32,
    head_dim: i32,
}

impl AttentionWorkspace<'_> {
    fn project(
        &self,
        weights: &AttentionWeights,
        normalized: &DeviceBuffer,
        residual: &DeviceBuffer,
        cu: &DeviceBuffer,
        sequences: usize,
        tokens: usize,
    ) -> Result<()> {
        let n = tokens as i32;
        for (linear, dst) in [
            (&weights.q_proj, &self.q),
            (&weights.k_proj, &self.k),
            (&weights.v_proj, &self.v),
        ] {
            run_linear(
                self.sess,
                linear,
                DevicePtr::from_buf(normalized),
                DeviceMutPtr::from_buf(dst),
                n,
                0.0,
                self.stream,
            )?;
        }
        ops_vision::varlen_sdpa(
            &OnecatVisionSdpaDesc {
                q: self.q.as_ptr(),
                k: self.k.as_ptr(),
                v: self.v.as_ptr(),
                cu_seqlens: cu.as_ptr().cast(),
                output: self.output.as_mut_ptr(),
                total_tokens: n,
                num_images: sequences as i32,
                num_heads: self.heads,
                head_dim: self.head_dim,
                softmax_scale: 1.0 / (self.head_dim as f32).sqrt(),
            },
            self.stream,
        )?;
        run_linear(
            self.sess,
            &weights.out_proj,
            DevicePtr::from_buf(&self.output),
            DeviceMutPtr::from_buf(normalized),
            n,
            0.0,
            self.stream,
        )?;
        ops_hc::add_fp16(
            DevicePtr::from_buf(residual),
            DevicePtr::from_buf(normalized),
            DeviceMutPtr::from_buf(residual),
            i64::from(n) * i64::from(weights.out_proj.out_features),
            self.stream,
        )
    }
}

struct PatchGrid<'a> {
    hw: &'a [(usize, usize)],
    cu: &'a DeviceBuffer,
    patches: usize,
}

pub(crate) struct BlockWeights {
    pub(crate) ln1: VisionLayerNormWeights,
    pub(crate) attention: AttentionWeights,
    pub(crate) ln2: VisionLayerNormWeights,
    pub(crate) fc1: VisionLinear,
    pub(crate) fc2: VisionLinear,
}

pub(crate) struct VitMergerWeights {
    pub(crate) ln1: VisionLayerNormWeights,
    pub(crate) attention: AttentionWeights,
    pub(crate) pre_norm: VisionLayerNormWeights,
    pub(crate) linear_1: VisionLinear,
    pub(crate) linear_2: VisionLinear,
}

pub(crate) struct ResamplerWeights {
    pub(crate) pre_norm: VisionLayerNormWeights,
    pub(crate) linear_1: VisionLinear,
    pub(crate) linear_2: VisionLinear,
}

/// Pure-SM70 MiniCPM-o 5.5 Vision Tower (`vpm` + `vit_merger` + `resampler`).
pub struct MiniCpmOVisionTower {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub num_patches_per_side: usize,
    pub insert_layer_id: usize,
    pub text_hidden_size: usize,
    pub layer_norm_eps: f32,
    pub(crate) patch_embed: VisionLinear,
    pub(crate) pos_table: DevicePtr,
    pub(crate) blocks: Vec<BlockWeights>,
    pub(crate) vit_merger: VitMergerWeights,
    pub(crate) post_ln: VisionLayerNormWeights,
    pub(crate) resampler: ResamplerWeights,
}

impl MiniCpmOVisionTower {
    /// Auto-loads MiniCPM-o 5.5 `vpm.*` + `resampler.*` weights from `arena` when present.
    pub fn from_arena(arena: &WeightArena) -> Result<Option<Self>> {
        crate::minicpmo_vit_load::load_minicpmo_vision_tower(arena)
    }

    /// Encodes a batch of RGB images/slices on SM70 into `[total_merged_tokens, text_hidden_size]` FP16.
    pub fn encode_images(
        &self,
        sess: &Session,
        images: &[&RgbImage],
        stream: OnecatStream,
    ) -> Result<(DeviceBuffer, usize)> {
        if images.is_empty() {
            return Ok((sess.alloc_buffer(0)?, 0));
        }
        let div = MINICPMO_SIZE_DIVISOR;
        let mut grid_hw: Vec<(usize, usize)> = Vec::with_capacity(images.len());
        let mut patches_f16: Vec<u16> = Vec::new();
        let mut cu_seqlens: Vec<i32> = Vec::with_capacity(images.len() + 1);
        cu_seqlens.push(0);

        for img in images {
            let owned;
            let src: &RgbImage = if img.width.is_multiple_of(div) && img.height.is_multiple_of(div)
            {
                img
            } else {
                let (tw, th) = plan_minicpmo_resize(
                    img.width,
                    img.height,
                    MINICPMO_SCALE_RESOLUTION,
                    div,
                    true,
                );
                owned = resize_rgb_bicubic(img, th, tw)?;
                &owned
            };
            let (gh, gw) = (src.height / self.patch_size, src.width / self.patch_size);
            grid_hw.push((gh, gw));
            patches_f16.extend_from_slice(&pack_minicpmo_patches_f16(src, self.patch_size)?);
            let n_p = (gh * gw) as i32;
            cu_seqlens.push(cu_seqlens.last().copied().unwrap_or(0) + n_p);
        }

        let n_init = *cu_seqlens.last().unwrap_or(&0) as usize;
        if n_init == 0 {
            return Ok((sess.alloc_buffer(0)?, 0));
        }
        let (h, inter) = (self.hidden_size, self.intermediate_size);

        // Keep every temporary buffer alive until `stream_sync` before function return.
        let mut keep_alive: Vec<DeviceBuffer> = Vec::new();
        let d_patches = upload_slice(sess, &patches_f16, stream)?;
        let mut d_hidden = sess.alloc_buffer(n_init * h * 2)?;
        let d_norm = sess.alloc_buffer(n_init * h * 2)?;
        let scratch = || sess.alloc_buffer(n_init * h * 2);
        let attn = AttentionWorkspace {
            sess,
            stream,
            q: scratch()?,
            k: scratch()?,
            v: scratch()?,
            output: scratch()?,
            heads: self.num_heads as i32,
            head_dim: self.head_dim as i32,
        };
        let d_ffn = sess.alloc_buffer(n_init * inter * 2)?;
        let mut cur_cu_buf = upload_slice(sess, &cu_seqlens, stream)?;

        // 1. Patch embedding + nearest-neighbor 70x70 position embedding.
        run_linear(
            sess,
            &self.patch_embed,
            DevicePtr::from_buf(&d_patches),
            DeviceMutPtr::from_buf(&d_hidden),
            n_init as i32,
            0.0,
            stream,
        )?;
        let pos_ids = nearest_pos_embed_ids(&grid_hw, self.num_patches_per_side);
        let d_pos_ids = upload_slice(sess, &pos_ids, stream)?;
        ops_vision::mgv_pixel_shuffle(
            self.pos_table,
            DevicePtr::from_buf(&d_pos_ids),
            DeviceMutPtr::from_buf(&d_norm),
            n_init as i32,
            h as i32,
            1,
            stream,
        )?;
        ops_hc::add_fp16(
            DevicePtr::from_buf(&d_hidden),
            DevicePtr::from_buf(&d_norm),
            DeviceMutPtr::from_buf(&d_hidden),
            (n_init * h) as i64,
            stream,
        )?;
        keep_alive.push(d_patches);
        keep_alive.push(d_pos_ids);

        // 2. 27 SigLIP encoder blocks with `vit_merger` after layer 6 (`insert_layer_id`).
        let mut cur_n = n_init;
        let mut cur_grid_hw = grid_hw;

        for (layer_idx, blk) in self.blocks.iter().enumerate() {
            let n = cur_n as i32;
            run_ln(
                DevicePtr::from_buf(&d_hidden),
                &blk.ln1,
                DeviceMutPtr::from_buf(&d_norm),
                n,
                h as i32,
                self.layer_norm_eps,
                stream,
            )?;
            attn.project(
                &blk.attention,
                &d_norm,
                &d_hidden,
                &cur_cu_buf,
                cur_grid_hw.len(),
                cur_n,
            )?;
            run_ln(
                DevicePtr::from_buf(&d_hidden),
                &blk.ln2,
                DeviceMutPtr::from_buf(&d_norm),
                n,
                h as i32,
                self.layer_norm_eps,
                stream,
            )?;
            run_linear(
                sess,
                &blk.fc1,
                DevicePtr::from_buf(&d_norm),
                DeviceMutPtr::from_buf(&d_ffn),
                n,
                0.0,
                stream,
            )?;
            ops_vision::gelu_fp16(
                DevicePtr::from_buf(&d_ffn),
                DeviceMutPtr::from_buf(&d_ffn),
                (cur_n * inter) as i64,
                stream,
            )?;
            run_linear(
                sess,
                &blk.fc2,
                DevicePtr::from_buf(&d_ffn),
                DeviceMutPtr::from_buf(&d_norm),
                n,
                0.0,
                stream,
            )?;
            ops_hc::add_fp16(
                DevicePtr::from_buf(&d_hidden),
                DevicePtr::from_buf(&d_norm),
                DeviceMutPtr::from_buf(&d_hidden),
                (cur_n * h) as i64,
                stream,
            )?;

            if layer_idx == self.insert_layer_id {
                let grid = PatchGrid {
                    hw: &cur_grid_hw,
                    cu: &cur_cu_buf,
                    patches: cur_n,
                };
                let (merged_h_buf, next_grid, next_cu) =
                    self.run_vit_merger(&attn, &d_hidden, &d_norm, &grid, &mut keep_alive)?;
                keep_alive.push(d_hidden);
                keep_alive.push(cur_cu_buf);
                d_hidden = merged_h_buf;
                cur_n /= 4;
                cur_grid_hw = next_grid;
                cur_cu_buf = next_cu;
            }
        }

        // 3. Post LayerNorm + Resampler 2x2 merge -> pre_norm -> linear_1 -> erf GELU -> linear_2.
        run_ln(
            DevicePtr::from_buf(&d_hidden),
            &self.post_ln,
            DeviceMutPtr::from_buf(&d_hidden),
            cur_n as i32,
            h as i32,
            self.layer_norm_eps,
            stream,
        )?;
        let n_out = cur_n / 4;
        let flat_dim = 4 * h;
        let d_merged = sess.alloc_buffer(n_out * flat_dim * 2)?;
        let grid = PatchGrid {
            hw: &cur_grid_hw,
            cu: &cur_cu_buf,
            patches: cur_n,
        };
        let d_hw = grid.upload_hw(sess, stream)?;
        grid.merge(&d_hidden, &d_merged, &d_hw, h, stream)?;
        keep_alive.push(d_hw);
        let d_rm_norm = sess.alloc_buffer(n_out * flat_dim * 2)?;
        run_ln(
            DevicePtr::from_buf(&d_merged),
            &self.resampler.pre_norm,
            DeviceMutPtr::from_buf(&d_rm_norm),
            n_out as i32,
            flat_dim as i32,
            self.layer_norm_eps,
            stream,
        )?;
        let r_mid = self.resampler.linear_1.out_features as usize;
        let d_rm_mid = sess.alloc_buffer(n_out * r_mid * 2)?;
        run_linear(
            sess,
            &self.resampler.linear_1,
            DevicePtr::from_buf(&d_rm_norm),
            DeviceMutPtr::from_buf(&d_rm_mid),
            n_out as i32,
            0.0,
            stream,
        )?;
        ops_vision::mgv_gelu_erf_fp16(
            DevicePtr::from_buf(&d_rm_mid),
            DeviceMutPtr::from_buf(&d_rm_mid),
            (n_out * r_mid) as i64,
            stream,
        )?;
        let d_out = sess.alloc_buffer(n_out * self.text_hidden_size * 2)?;
        run_linear(
            sess,
            &self.resampler.linear_2,
            DevicePtr::from_buf(&d_rm_mid),
            DeviceMutPtr::from_buf(&d_out),
            n_out as i32,
            0.0,
            stream,
        )?;

        // Sync before dropping temporary scratch buffers so async kernels never touch freed memory.
        ops_mem::stream_sync(stream)?;
        drop(keep_alive);
        Ok((d_out, n_out))
    }

    fn run_vit_merger(
        &self,
        attn: &AttentionWorkspace<'_>,
        d_hidden: &DeviceBuffer,
        d_norm: &DeviceBuffer,
        grid: &PatchGrid<'_>,
        keep_alive: &mut Vec<DeviceBuffer>,
    ) -> Result<VitMergerOutput> {
        let (sess, stream) = (attn.sess, attn.stream);
        let wm = &self.vit_merger;
        let n_in = grid.patches;
        let h = self.hidden_size;
        let n_win = n_in / 4;
        run_ln(
            DevicePtr::from_buf(d_hidden),
            &wm.ln1,
            DeviceMutPtr::from_buf(d_norm),
            n_in as i32,
            h as i32,
            self.layer_norm_eps,
            stream,
        )?;

        let d_win_norm = sess.alloc_buffer(n_in * h * 2)?;
        let d_win_res = sess.alloc_buffer(n_in * h * 2)?;
        let d_hw = grid.upload_hw(sess, stream)?;
        grid.merge(d_norm, &d_win_norm, &d_hw, h, stream)?;
        grid.merge(d_hidden, &d_win_res, &d_hw, h, stream)?;
        keep_alive.push(d_hw);
        let win_cu: Vec<i32> = (0..=n_win).map(|w| (w * 4) as i32).collect();
        let d_win_cu = upload_slice(sess, &win_cu, stream)?;
        attn.project(
            &wm.attention,
            &d_win_norm,
            &d_win_res,
            &d_win_cu,
            n_win,
            n_in,
        )?;

        // Sum 4 corners of each 2x2 window using a single race-free index upload.
        let mut all_corner_idxs = Vec::with_capacity(4 * n_win);
        for corner in 0..4usize {
            for w in 0..n_win {
                all_corner_idxs.push((w * 4 + corner) as i32);
            }
        }
        let d_corner_idxs = upload_slice(sess, &all_corner_idxs, stream)?;
        let d_out = sess.alloc_buffer(n_win * h * 2)?;
        let d_tmp = sess.alloc_buffer(n_win * h * 2)?;
        for corner in 0..4usize {
            let idx_ptr = DevicePtr::from_buf_offset(&d_corner_idxs, corner * n_win * 4);
            if corner == 0 {
                ops_vision::mgv_pixel_shuffle(
                    DevicePtr::from_buf(&d_win_res),
                    idx_ptr,
                    DeviceMutPtr::from_buf(&d_out),
                    n_win as i32,
                    h as i32,
                    1,
                    stream,
                )?;
            } else {
                ops_vision::mgv_pixel_shuffle(
                    DevicePtr::from_buf(&d_win_res),
                    idx_ptr,
                    DeviceMutPtr::from_buf(&d_tmp),
                    n_win as i32,
                    h as i32,
                    1,
                    stream,
                )?;
                ops_hc::add_fp16(
                    DevicePtr::from_buf(&d_out),
                    DevicePtr::from_buf(&d_tmp),
                    DeviceMutPtr::from_buf(&d_out),
                    (n_win * h) as i64,
                    stream,
                )?;
            }
        }

        // pre_norm -> linear_1 -> gelu_pytorch_tanh -> linear_2 + 0.25 * sum(4 corners).
        let flat_dim = 4 * h;
        let wm_inter = wm.linear_1.out_features as usize;
        let d_flat_norm = sess.alloc_buffer(n_win * flat_dim * 2)?;
        run_ln(
            DevicePtr::from_buf(&d_win_res),
            &wm.pre_norm,
            DeviceMutPtr::from_buf(&d_flat_norm),
            n_win as i32,
            flat_dim as i32,
            self.layer_norm_eps,
            stream,
        )?;
        let d_wm_mid = sess.alloc_buffer(n_win * wm_inter * 2)?;
        run_linear(
            sess,
            &wm.linear_1,
            DevicePtr::from_buf(&d_flat_norm),
            DeviceMutPtr::from_buf(&d_wm_mid),
            n_win as i32,
            0.0,
            stream,
        )?;
        ops_vision::gelu_fp16(
            DevicePtr::from_buf(&d_wm_mid),
            DeviceMutPtr::from_buf(&d_wm_mid),
            (n_win * wm_inter) as i64,
            stream,
        )?;
        run_linear(
            sess,
            &wm.linear_2,
            DevicePtr::from_buf(&d_wm_mid),
            DeviceMutPtr::from_buf(&d_out),
            n_win as i32,
            0.25,
            stream,
        )?;

        let next_grid: Vec<(usize, usize)> = grid.hw.iter().map(|&(r, c)| (r / 2, c / 2)).collect();
        let mut next_cu = Vec::with_capacity(next_grid.len() + 1);
        next_cu.push(0i32);
        for &(r, c) in &next_grid {
            let n = (r * c) as i32;
            next_cu.push(next_cu.last().copied().unwrap_or(0) + n);
        }
        let d_next_cu = upload_slice(sess, &next_cu, stream)?;
        keep_alive.extend([
            d_win_norm,
            d_win_res,
            d_win_cu,
            d_corner_idxs,
            d_tmp,
            d_flat_norm,
            d_wm_mid,
        ]);
        Ok((d_out, next_grid, d_next_cu))
    }
}

fn upload_slice<T: Copy>(sess: &Session, data: &[T], stream: OnecatStream) -> Result<DeviceBuffer> {
    let buf = sess.alloc_buffer(std::mem::size_of_val(data))?;
    buf.copy_from_host_slice(data, stream)?;
    Ok(buf)
}

impl PatchGrid<'_> {
    fn upload_hw(&self, sess: &Session, stream: OnecatStream) -> Result<DeviceBuffer> {
        let flat: Vec<i32> = self
            .hw
            .iter()
            .flat_map(|&(h, w)| [h as i32, w as i32])
            .collect();
        upload_slice(sess, &flat, stream)
    }

    fn merge(
        &self,
        input: &DeviceBuffer,
        output: &DeviceBuffer,
        hw: &DeviceBuffer,
        hidden_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_vision::spatial_merge_fp16(
            &OnecatVisionSpatialMergeDesc {
                input: input.as_ptr(),
                output: output.as_mut_ptr(),
                grid_hw: hw.as_ptr().cast(),
                cu_seqlens: self.cu.as_ptr().cast(),
                num_images: self.hw.len() as i32,
                num_patches: self.patches as i32,
                hidden_size: hidden_size as i32,
                merge_size: 2,
            },
            stream,
        )
    }
}

fn run_ln(
    input: DevicePtr,
    ln: &VisionLayerNormWeights,
    output: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    eps: f32,
    stream: OnecatStream,
) -> Result<()> {
    ops_vision::layernorm_fp16(
        &OnecatVisionLayerNormDesc {
            input: input.as_ptr(),
            residual_in: std::ptr::null(),
            gamma: ln.gamma.as_ptr(),
            beta: DevicePtr::from_opt(ln.beta).as_ptr(),
            output: output.as_mut_ptr(),
            residual_out: std::ptr::null_mut(),
            num_tokens,
            hidden_size,
            eps,
        },
        stream,
    )
}

fn run_linear(
    sess: &Session,
    lin: &VisionLinear,
    input: DevicePtr,
    output: DeviceMutPtr,
    m: i32,
    beta: f32,
    stream: OnecatStream,
) -> Result<()> {
    ops_linear::gemm_fp16(
        sess,
        &OnecatGemmFp16Desc {
            a: input.as_ptr(),
            b: lin.weight.as_ptr(),
            bias: DevicePtr::from_opt(lin.bias).as_ptr(),
            c: output.as_mut_ptr(),
            m,
            n: lin.out_features,
            k: lin.in_features,
            alpha: 1.0,
            beta,
            out_fp32: false,
            accumulate_fp32: true,
        },
        stream,
    )
}
