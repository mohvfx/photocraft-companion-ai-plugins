use crate::AiEngine;
use core_contracts::{CompanionError, Result};
use image::RgbaImage;
use std::path::Path;
use tracing::info;

impl AiEngine {
    pub fn execute_noise_reduction(
        &self,
        model_path: &Path,
        img: &RgbaImage,
        config: &core_contracts::AiPipelineConfig,
    ) -> Result<RgbaImage> {
        self.enforce_execution_provider_preference(model_path, config);
        info!("noise_reduction: start model={}", model_path.display());

        let (w, h) = (img.width() as usize, img.height() as usize);
        if w == 0 || h == 0 {
            return Err(CompanionError::AiEngine("Empty image".to_string()));
        }

        // SCUNet stacks 4 downsampling stages (factor 16) plus Swin window attention
        // with window size 8, so every spatial dimension must be divisible by 64.
        // Pad symmetrically on all four sides (reflection) so the original is centered
        // and every border has real image context, run inference, then crop the center
        // back to the exact original size. Symmetric padding avoids the untreated
        // top/left border that bottom/right-only padding produced.
        let pad_w = w.div_ceil(64) * 64;
        let pad_h = h.div_ceil(64) * 64;
        let left = (pad_w - w) / 2;
        let top = (pad_h - h) / 2;

        let reflect = |i: isize, n: usize| -> usize {
            if n == 1 {
                return 0;
            }
            let period = 2 * (n as isize - 1);
            let mut m = i % period;
            if m < 0 {
                m += period;
            }
            if m >= n as isize {
                m = period - m;
            }
            m as usize
        };

        let mut input = vec![0.0f32; 3 * pad_w * pad_h];
        for y in 0..pad_h {
            let sy = reflect(y as isize - top as isize, h);
            for x in 0..pad_w {
                let sx = reflect(x as isize - left as isize, w);
                let p = img.get_pixel(sx as u32, sy as u32);
                let idx = y * pad_w + x;
                input[idx] = p[0] as f32 / 255.0;
                input[pad_w * pad_h + idx] = p[1] as f32 / 255.0;
                input[2 * pad_w * pad_h + idx] = p[2] as f32 / 255.0;
            }
        }

        info!("noise_reduction: padded {}x{} -> {}x{} (offset {},{})", w, h, pad_w, pad_h, left, top);
        let slice = self.run_single_inference_vector(model_path, input, [1, 3, pad_h, pad_w])?;
        info!("noise_reduction: inference done len={}", slice.len());
        if slice.len() != 3 * pad_w * pad_h {
            return Err(CompanionError::AiEngine(format!(
                "Unexpected SCUNet output size: expected {}, got {}",
                3 * pad_w * pad_h,
                slice.len()
            )));
        }

        let strength = config
            .noise_reduction_strength
            .unwrap_or(100)
            .clamp(0, 100) as f32
            / 100.0;

        let mut out = RgbaImage::new(img.width(), img.height());
        for y in 0..h {
            for x in 0..w {
                let idx = (y + top) * pad_w + (x + left);
                let den_r = (slice[idx].clamp(0.0, 1.0) * 255.0).round() as u8;
                let den_g = (slice[pad_w * pad_h + idx].clamp(0.0, 1.0) * 255.0).round() as u8;
                let den_b = (slice[2 * pad_w * pad_h + idx].clamp(0.0, 1.0) * 255.0).round() as u8;
                let orig = img.get_pixel(x as u32, y as u32);
                // Blend denoised with original according to the configured strength.
                // strength=0 keeps the original, strength=100 is full denoise.
                let r = (orig[0] as f32 * (1.0 - strength) + den_r as f32 * strength).round() as u8;
                let g = (orig[1] as f32 * (1.0 - strength) + den_g as f32 * strength).round() as u8;
                let b = (orig[2] as f32 * (1.0 - strength) + den_b as f32 * strength).round() as u8;
                let a = orig[3];
                out.put_pixel(x as u32, y as u32, image::Rgba([r, g, b, a]));
            }
        }
        Ok(out)
    }
}