// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — MiniCPM-o 5.5 Vision preprocessing, nearest pos-embed indexing & CHW patch packing (0 unsafe).

use anyhow::{Result, bail};
use onecat_weights::f32_to_f16;

use crate::pixtral_vit::resize_rgb_bicubic;
use crate::preprocess::RgbImage;

/// Canonical MiniCPM-o 5.5 multimodal special token IDs (`tokenizer.json`).
pub const MINICPMO_IMAGE_START_TOKEN_ID: i32 = 248_078; // <image>
pub const MINICPMO_IMAGE_END_TOKEN_ID: i32 = 248_079; // </image>
pub const MINICPMO_IMAGE_TOKEN_ID: i32 = 248_077; // <unk> (image placeholder)

pub const MINICPMO_PATCH_SIZE: usize = 14;
pub const MINICPMO_DOWNSAMPLE_FACTOR: usize = 4; // 2x2 vit_merger * 2x2 resampler = 16x area
pub const MINICPMO_SIZE_DIVISOR: usize = MINICPMO_PATCH_SIZE * MINICPMO_DOWNSAMPLE_FACTOR; // 56
pub const MINICPMO_SCALE_RESOLUTION: usize = 448;
pub const MINICPMO_INSERT_LAYER_ID: usize = 6;
pub const MINICPMO_LAYER_NORM_EPS: f32 = 1e-6;

/// Rounds `length` to the nearest non-zero multiple of `divisor` (`MiniCPMVImageProcessor.ensure_divide`).
#[inline]
pub fn ensure_divide(length: f64, divisor: usize) -> usize {
    let d = divisor.max(1) as f64;
    ((length / d).round().max(1.0) as usize) * divisor.max(1)
}

/// Computes `(best_width, best_height)` divisible by `size_divisor` (56 for 16x downsample),
/// matching `MiniCPMVImageProcessor.find_best_resize`.
pub fn plan_minicpmo_resize(
    orig_width: usize,
    orig_height: usize,
    scale_resolution: usize,
    size_divisor: usize,
    allow_upscale: bool,
) -> (usize, usize) {
    let mut w = orig_width.max(1) as f64;
    let mut h = orig_height.max(1) as f64;
    let sr = scale_resolution.max(size_divisor) as f64;
    if (w * h > sr * sr) || allow_upscale {
        let r = w / h;
        let nh = (sr / r.sqrt()).floor().max(1.0);
        let nw = (nh * r).floor().max(1.0);
        w = nw;
        h = nh;
    }
    (
        ensure_divide(w, size_divisor),
        ensure_divide(h, size_divisor),
    )
}

/// Resizes an image to exact MiniCPM-o 5.5 thumbnail dimensions (divisible by 56) using bicubic
/// interpolation and returns `(resized_img, [1, merged_h, merged_w], merged_tokens)`.
pub fn prepare_minicpmo_image(
    img: &RgbImage,
    scale_resolution: usize,
) -> Result<(RgbImage, [i32; 3], usize)> {
    anyhow::ensure!(
        img.width > 0
            && img.height > 0
            && img.width.max(img.height) <= img.width.min(img.height).saturating_mul(64),
        "unsupported MiniCPM-o image dimensions"
    );
    let (tw, th) = plan_minicpmo_resize(
        img.width,
        img.height,
        scale_resolution,
        MINICPMO_SIZE_DIVISOR,
        true,
    );
    let out = if img.width == tw && img.height == th {
        img.clone()
    } else {
        resize_rgb_bicubic(img, th, tw)?
    };
    let merged_h = th / MINICPMO_SIZE_DIVISOR;
    let merged_w = tw / MINICPMO_SIZE_DIVISOR;
    Ok((
        out,
        [1, merged_h as i32, merged_w as i32],
        merged_h * merged_w,
    ))
}

/// Computes exact `transformers.vision_utils.get_vision_nearest_position_ids` (`bucketize(..., right=True)`).
pub fn nearest_pos_embed_ids(grid_hw: &[(usize, usize)], num_patches_per_side: usize) -> Vec<i32> {
    let side = num_patches_per_side.max(1);
    let inv = 1.0f32 / (side as f32);
    let mut boundaries = Vec::with_capacity(side.saturating_sub(1));
    for k in 1..side {
        let b = (k as f32) * inv;
        if b < 1.0f32 {
            boundaries.push(b);
        }
    }
    let total: usize = grid_hw.iter().map(|&(h, w)| h * w).sum();
    let mut out = Vec::with_capacity(total);
    for &(gh, gw) in grid_hw {
        let bh: Vec<i32> = (0..gh)
            .map(|r| {
                let c = (r as f32) / (gh as f32);
                boundaries.partition_point(|&b| b <= c).min(side - 1) as i32
            })
            .collect();
        let bw: Vec<i32> = (0..gw)
            .map(|col| {
                let c = (col as f32) / (gw as f32);
                boundaries.partition_point(|&b| b <= c).min(side - 1) as i32
            })
            .collect();
        for &br in &bh {
            for &bc in &bw {
                out.push(br * (side as i32) + bc);
            }
        }
    }
    out
}

/// Packs an RGB image (`height % patch_size == 0, width % patch_size == 0`) into CHW-ordered FP16
/// patches `[gh * gw, 3 * p * p]` matching `Conv2d(3, hidden, kernel=p, stride=p)` with mean/std=0.5.
pub fn pack_minicpmo_patches_f16(img: &RgbImage, patch_size: usize) -> Result<Vec<u16>> {
    if !img.height.is_multiple_of(patch_size) || !img.width.is_multiple_of(patch_size) {
        bail!(
            "MiniCPM-o image {}x{} not divisible by patch_size={patch_size}",
            img.width,
            img.height
        );
    }
    let gh = img.height / patch_size;
    let gw = img.width / patch_size;
    let pp = patch_size * patch_size;
    let mut out = Vec::with_capacity(gh * gw * 3 * pp);
    const INV_HALF_255: f32 = 2.0 / 255.0;
    for pr in 0..gh {
        let y0 = pr * patch_size;
        for pc in 0..gw {
            let x0 = pc * patch_size;
            for ch in 0..3usize {
                for dy in 0..patch_size {
                    let row_off = (y0 + dy) * img.width;
                    for dx in 0..patch_size {
                        let px = img.data[(row_off + x0 + dx) * 3 + ch] as f32;
                        out.push(f32_to_f16(px * INV_HALF_255 - 1.0));
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_and_pos_embed_match_minicpmo55_contract() {
        assert_eq!(plan_minicpmo_resize(448, 448, 448, 56, true), (448, 448));
        assert_eq!(plan_minicpmo_resize(1920, 1080, 448, 56, true), (616, 336));
        let (tw, th) = plan_minicpmo_resize(640, 480, 448, 56, true);
        assert_eq!(tw % 56, 0);
        assert_eq!(th % 56, 0);

        let ids = nearest_pos_embed_ids(&[(32, 32)], 70);
        assert_eq!(ids.len(), 1024);
        assert_eq!(ids[0], 0);
        assert!(ids.iter().all(|&i| (0..4900).contains(&i)));
        assert_eq!(ids[1023], 67 * 70 + 67);
    }

    #[test]
    fn patch_pack_chw_normalization_bounds() {
        let img = RgbImage {
            width: 14,
            height: 14,
            data: vec![255u8; 14 * 14 * 3],
        };
        let p = pack_minicpmo_patches_f16(&img, 14).unwrap();
        assert_eq!(p.len(), 588);
        assert_eq!(p[0], f32_to_f16(1.0));
        assert_eq!(p[587], f32_to_f16(1.0));
    }
}
