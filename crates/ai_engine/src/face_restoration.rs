use crate::AiEngine;
use core_contracts::{CompanionError, Result};
use image::{GrayImage, Rgba, RgbaImage};
use ort::{inputs, value::Tensor};
use std::collections::HashMap;
use std::path::Path;
use tracing::{info, warn};

const YUNET_TEMPLATE: [(f32, f32); 5] = [
    (192.98138, 239.94708),
    (318.90277, 240.1936),
    (256.63416, 314.01935),
    (201.26459, 371.41043),
    (313.08905, 371.15118),
];

#[derive(Debug, Clone)]
pub(crate) struct FaceDetection {
    pub bbox: [f32; 4],
    pub landmarks: [(f32, f32); 5],
    pub score: f32,
}

pub(crate) fn select_faces(faces: Vec<FaceDetection>, all_faces: bool) -> Vec<FaceDetection> {
    if all_faces || faces.is_empty() {
        return faces;
    }
    let mut faces = faces;
    faces.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    faces.truncate(1);
    faces
}

impl AiEngine {
    pub fn execute_face_restoration(
        &self,
        detector_path: &Path,
        restorer_path: &Path,
        img: &RgbaImage,
        selection_mask: Option<&GrayImage>,
        config: &core_contracts::AiPipelineConfig,
    ) -> Result<RgbaImage> {
        self.enforce_execution_provider_preference(restorer_path, config);
        info!("face_restore: start");

        let score_threshold = 0.6f32;
        let nms_threshold = 0.3f32;
        let top_k = 5000usize;
        let detected = self.detect_faces_yunet(detector_path, img, score_threshold, nms_threshold, top_k)?;
        info!("face_restore: detected {} faces", detected.len());
        let faces = select_faces(detected, config.face_all_faces.unwrap_or(true));

        let intensity = config
            .face_intensity
            .unwrap_or(100)
            .clamp(0, 100) as f32
            / 100.0;
        if intensity <= 0.0 || faces.is_empty() {
            return Ok(img.clone());
        }

        let selection_only = config.face_selection_only.unwrap_or(false);
        let mut result = img.clone();

        for (i, face) in faces.iter().enumerate() {
            info!("face_restore: processing face {}", i);
            if selection_only {
                if let Some(mask) = selection_mask {
                    let cx = (face.bbox[0] + face.bbox[2] * 0.5).round() as i32;
                    let cy = (face.bbox[1] + face.bbox[3] * 0.5).round() as i32;
                    if cx < 0
                        || cy < 0
                        || cx as u32 >= mask.width()
                        || cy as u32 >= mask.height()
                        || mask.get_pixel(cx as u32, cy as u32)[0] == 0
                    {
                        continue;
                    }
                }
            }

            let Some(affine) = solve_affine(&face.landmarks, &YUNET_TEMPLATE) else {
                continue;
            };
            let Some(inverse) = invert_affine(&affine) else {
                continue;
            };

            let aligned = warp_rgba(img, &inverse, 512, 512);
            info!("face_restore: running gfpgan");
            let mut restored = self.run_gfpgan(restorer_path, &aligned, config)?;
            info!("face_restore: gfpgan returned");
            info!("face_restore: gfpgan done");
            match_restored_color(&aligned, &mut restored);
            paste_restored_face(&mut result, &restored, &affine, intensity);
            info!("face_restore: pasted");
        }

        Ok(result)
    }

    pub(crate) fn detect_faces_yunet(
        &self,
        detector_path: &Path,
        img: &RgbaImage,
        score_threshold: f32,
        nms_threshold: f32,
        top_k: usize,
    ) -> Result<Vec<FaceDetection>> {
        let (src_w, src_h) = (img.width() as usize, img.height() as usize);
        let pad_w = ((src_w.max(1) - 1) / 32 + 1) * 32;
        let pad_h = ((src_h.max(1) - 1) / 32 + 1) * 32;

        let mut input = vec![0.0f32; 3 * pad_w * pad_h];
        for y in 0..src_h {
            for x in 0..src_w {
                let p = img.get_pixel(x as u32, y as u32);
                let idx = y * pad_w + x;
                input[idx] = p[0] as f32;
                input[pad_w * pad_h + idx] = p[1] as f32;
                input[2 * pad_w * pad_h + idx] = p[2] as f32;
            }
        }

        let is_cpu = self
            .cpu_fallback_models
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&detector_path.to_path_buf());

        let run_session = |force_cpu: bool| -> Result<Vec<(String, Vec<f32>)>> {
            let session_arc = self.get_or_create_session(detector_path, force_cpu)?;
            let mut session = session_arc.lock().unwrap_or_else(|e| e.into_inner());
            let output_names: Vec<String> =
                session.outputs().iter().map(|o| o.name().to_string()).collect();
            let tensor = Tensor::from_array(([1usize, 3, pad_h, pad_w], input.clone()))
                .map_err(|e| CompanionError::AiEngine(format!("YuNet input tensor: {e}")))?;
            let outputs = session
                .run(inputs![tensor])
                .map_err(|e| CompanionError::AiEngine(format!("YuNet inference: {e}")))?;
            let mut named = Vec::with_capacity(output_names.len());
            for (i, name) in output_names.iter().enumerate() {
                let (_shape, slice) = outputs[i]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| CompanionError::AiEngine(format!("YuNet output {name}: {e}")))?;
                named.push((name.clone(), slice.to_vec()));
            }
            Ok(named)
        };

        let named = if !is_cpu {
            match run_session(false) {
                Ok(v) => v,
                Err(e) => {
                    warn!("YuNet DirectML failed ({e}), falling back to CPU");
                    self.cpu_fallback_models
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .push(detector_path.to_path_buf());
                    self.invalidate_session(detector_path, false);
                    run_session(true)?
                }
            }
        } else {
            run_session(true)?
        };

        let by_name: HashMap<String, Vec<f32>> = named.into_iter().collect();
        let mut candidates = Vec::new();

        for stride in [8usize, 16, 32] {
            let key_cls = format!("cls_{stride}");
            let key_obj = format!("obj_{stride}");
            let key_bbox = format!("bbox_{stride}");
            let key_kps = format!("kps_{stride}");
            let (Some(cls), Some(obj), Some(bbox), Some(kps)) = (
                by_name.get(&key_cls),
                by_name.get(&key_obj),
                by_name.get(&key_bbox),
                by_name.get(&key_kps),
            ) else {
                continue;
            };

            let grid_w = pad_w / stride;
            let grid_h = pad_h / stride;
            let anchors = grid_w * grid_h;
            if cls.len() < anchors || obj.len() < anchors || bbox.len() < anchors * 4 || kps.len() < anchors * 10 {
                continue;
            }

            for idx in 0..anchors {
                let cval = cls[idx].clamp(0.0, 1.0);
                let oval = obj[idx].clamp(0.0, 1.0);
                let score = (cval * oval).sqrt();
                if score < score_threshold {
                    continue;
                }
                let r = idx / grid_w;
                let c = idx % grid_w;
                let cx = (c as f32 + bbox[idx * 4]) * stride as f32;
                let cy = (r as f32 + bbox[idx * 4 + 1]) * stride as f32;
                let w = (bbox[idx * 4 + 2]).exp() * stride as f32;
                let h = (bbox[idx * 4 + 3]).exp() * stride as f32;
                let mut landmarks = [(0.0f32, 0.0f32); 5];
                for n in 0..5 {
                    landmarks[n].0 = (kps[idx * 10 + 2 * n] + c as f32) * stride as f32;
                    landmarks[n].1 = (kps[idx * 10 + 2 * n + 1] + r as f32) * stride as f32;
                }
                candidates.push(FaceDetection {
                    bbox: [cx - w * 0.5, cy - h * 0.5, w, h],
                    landmarks,
                    score,
                });
            }
        }

        // Greedy NMS
        candidates.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        let mut kept = Vec::new();
        for cand in candidates {
            if kept.len() >= top_k {
                break;
            }
            if kept.iter().all(|k: &FaceDetection| iou(&cand.bbox, &k.bbox) < nms_threshold) {
                kept.push(cand);
            }
        }

        Ok(kept)
    }

    fn run_gfpgan(
        &self,
        restorer_path: &Path,
        aligned: &RgbaImage,
        config: &core_contracts::AiPipelineConfig,
    ) -> Result<RgbaImage> {
        info!("run_gfpgan: building input");
        let mut input = vec![0.0f32; 3 * 512 * 512];
        for y in 0..512usize {
            for x in 0..512usize {
                let p = aligned.get_pixel(x as u32, y as u32);
                let idx = y * 512 + x;
                input[idx] = p[0] as f32 / 255.0 * 2.0 - 1.0;
                input[512 * 512 + idx] = p[1] as f32 / 255.0 * 2.0 - 1.0;
                input[2 * 512 * 512 + idx] = p[2] as f32 / 255.0 * 2.0 - 1.0;
            }
        }

        info!("run_gfpgan: calling inference");
        let slice = self.run_single_inference_vector(restorer_path, input, [1, 3, 512, 512])?;
        info!("run_gfpgan: inference done, len={}", slice.len());
        let mut out = RgbaImage::new(512, 512);
        for y in 0..512usize {
            for x in 0..512usize {
                let idx = y * 512 + x;
                let r = ((slice[idx].clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0).round() as u8;
                let g = ((slice[512 * 512 + idx].clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0).round() as u8;
                let b = ((slice[2 * 512 * 512 + idx].clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0).round() as u8;
                out.put_pixel(x as u32, y as u32, Rgba([r, g, b, 255]));
            }
        }
        let _ = config;
        Ok(out)
    }
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ax2 = a[0] + a[2];
    let ay2 = a[1] + a[3];
    let bx2 = b[0] + b[2];
    let by2 = b[1] + b[3];
    let inter_w = ax2.min(bx2) - a[0].max(b[0]);
    let inter_h = ay2.min(by2) - a[1].max(b[1]);
    if inter_w <= 0.0 || inter_h <= 0.0 {
        return 0.0;
    }
    let inter = inter_w * inter_h;
    let union = a[2] * a[3] + b[2] * b[3] - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

fn solve_affine(src: &[(f32, f32); 5], dst: &[(f32, f32); 5]) -> Option<[[f32; 3]; 2]> {
    // Normal equations for [a b tx; c d ty].
    let mut ata = [[0.0f32; 3]; 3];
    let mut atx = [0.0f32; 3];
    let mut aty = [0.0f32; 3];
    for i in 0..5 {
        let row = [src[i].0, src[i].1, 1.0f32];
        for r in 0..3 {
            for c in 0..3 {
                ata[r][c] += row[r] * row[c];
            }
        }
        atx[0] += row[0] * dst[i].0;
        atx[1] += row[1] * dst[i].0;
        atx[2] += row[2] * dst[i].0;
        aty[0] += row[0] * dst[i].1;
        aty[1] += row[1] * dst[i].1;
        aty[2] += row[2] * dst[i].1;
    }

    let x = solve_3x3(ata, atx)?;
    let y = solve_3x3(ata, aty)?;
    Some([[x[0], x[1], x[2]], [y[0], y[1], y[2]]])
}

fn solve_3x3(a: [[f32; 3]; 3], b: [f32; 3]) -> Option<[f32; 3]> {
    let mut a = a;
    let mut b = b;
    for col in 0..3 {
        // Partial pivot
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for r in col + 1..3 {
            if a[r][col].abs() > best {
                best = a[r][col].abs();
                pivot = r;
            }
        }
        if best < 1e-9 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let pv = a[col][col];
        for r in col + 1..3 {
            let factor = a[r][col] / pv;
            for c in col..3 {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = [0.0f32; 3];
    for i in (0..3).rev() {
        let mut sum = b[i];
        for c in i + 1..3 {
            sum -= a[i][c] * x[c];
        }
        x[i] = sum / a[i][i];
    }
    Some(x)
}

fn invert_affine(m: &[[f32; 3]; 2]) -> Option<[[f32; 3]; 2]> {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    if det.abs() < 1e-9 {
        return None;
    }
    let inv_det = 1.0 / det;
    Some([
        [
            m[1][1] * inv_det,
            -m[0][1] * inv_det,
            (m[0][1] * m[1][2] - m[1][1] * m[0][2]) * inv_det,
        ],
        [
            -m[1][0] * inv_det,
            m[0][0] * inv_det,
            (m[1][0] * m[0][2] - m[0][0] * m[1][2]) * inv_det,
        ],
    ])
}

fn warp_rgba(src: &RgbaImage, matrix_dst_to_src: &[[f32; 3]; 2], out_w: u32, out_h: u32) -> RgbaImage {
    let mut out = RgbaImage::new(out_w, out_h);
    let src_w = src.width() as i32;
    let src_h = src.height() as i32;
    for v in 0..out_h {
        for u in 0..out_w {
            let x = matrix_dst_to_src[0][0] * u as f32
                + matrix_dst_to_src[0][1] * v as f32
                + matrix_dst_to_src[0][2];
            let y = matrix_dst_to_src[1][0] * u as f32
                + matrix_dst_to_src[1][1] * v as f32
                + matrix_dst_to_src[1][2];
            if x < 0.0 || y < 0.0 || x >= (src_w - 1) as f32 || y >= (src_h - 1) as f32 {
                out.put_pixel(u, v, Rgba([0, 0, 0, 0]));
                continue;
            }
            let x0 = x.floor() as u32;
            let y0 = y.floor() as u32;
            let x1 = (x0 + 1).min(src.width() - 1);
            let y1 = (y0 + 1).min(src.height() - 1);
            let fx = x - x0 as f32;
            let fy = y - y0 as f32;
            let mut acc = [0.0f32; 4];
            for (px, py, weight) in [
                (x0, y0, (1.0 - fx) * (1.0 - fy)),
                (x1, y0, fx * (1.0 - fy)),
                (x0, y1, (1.0 - fx) * fy),
                (x1, y1, fx * fy),
            ] {
                let p = src.get_pixel(px, py);
                for c in 0..4 {
                    acc[c] += p[c] as f32 * weight;
                }
            }
            out.put_pixel(
                u,
                v,
                Rgba([
                    acc[0].round() as u8,
                    acc[1].round() as u8,
                    acc[2].round() as u8,
                    acc[3].round() as u8,
                ]),
            );
        }
    }
    out
}

fn match_restored_color(source: &RgbaImage, restored: &mut RgbaImage) {
    let mut count = 0.0f32;
    let mut src_sum = [0.0f32; 3];
    let mut dst_sum = [0.0f32; 3];
    for v in 0..512u32 {
        for u in 0..512u32 {
            let mask_x = (u as f32 - 256.0) / 105.0;
            let mask_y = (v as f32 - 292.0) / 136.0;
            let radius = (mask_x * mask_x + mask_y * mask_y).sqrt();
            if radius > 1.1 {
                continue;
            }
            let weight = (1.0 - (radius - 1.0).clamp(0.0, 0.1) / 0.1).max(0.0);
            if weight <= 0.0 {
                continue;
            }
            let sp = source.get_pixel(u, v);
            let dp = restored.get_pixel(u, v);
            for c in 0..3 {
                src_sum[c] += sp[c] as f32 * weight;
                dst_sum[c] += dp[c] as f32 * weight;
            }
            count += weight;
        }
    }
    if count < 1.0 {
        return;
    }

    let mut gains = [1.0f32; 3];
    let mut offsets = [0.0f32; 3];
    for c in 0..3 {
        let src_mean = src_sum[c] / count;
        let dst_mean = dst_sum[c] / count;
        if dst_mean > 1.0 {
            gains[c] = (src_mean / dst_mean).clamp(0.85, 1.15);
        }
        offsets[c] = src_mean - gains[c] * dst_mean;
    }

    for v in 0..512u32 {
        for u in 0..512u32 {
            let p = restored.get_pixel(u, v);
            let nr = (p[0] as f32 * gains[0] + offsets[0]).clamp(0.0, 255.0) as u8;
            let ng = (p[1] as f32 * gains[1] + offsets[1]).clamp(0.0, 255.0) as u8;
            let nb = (p[2] as f32 * gains[2] + offsets[2]).clamp(0.0, 255.0) as u8;
            restored.put_pixel(u, v, image::Rgba([nr, ng, nb, p[3]]));
        }
    }
}

fn paste_restored_face(
    result: &mut RgbaImage,
    restored: &RgbaImage,
    affine_src_to_dst: &[[f32; 3]; 2],
    intensity: f32,
) {
    let w = result.width();
    let h = result.height();
    for sy in 0..h {
        for sx in 0..w {
            let dx = affine_src_to_dst[0][0] * sx as f32
                + affine_src_to_dst[0][1] * sy as f32
                + affine_src_to_dst[0][2];
            let dy = affine_src_to_dst[1][0] * sx as f32
                + affine_src_to_dst[1][1] * sy as f32
                + affine_src_to_dst[1][2];
            if dx < 0.0 || dy < 0.0 || dx > 511.0 || dy > 511.0 {
                continue;
            }

            // Bilinear sample of the restored aligned face.
            let x0 = dx.floor() as u32;
            let y0 = dy.floor() as u32;
            let x1 = (x0 + 1).min(511);
            let y1 = (y0 + 1).min(511);
            let fx = dx - x0 as f32;
            let fy = dy - y0 as f32;
            let mut acc = [0.0f32; 3];
            for (px, py, weight) in [
                (x0, y0, (1.0 - fx) * (1.0 - fy)),
                (x1, y0, fx * (1.0 - fy)),
                (x0, y1, (1.0 - fx) * fy),
                (x1, y1, fx * fy),
            ] {
                let p = restored.get_pixel(px, py);
                for c in 0..3 {
                    acc[c] += p[c] as f32 * weight;
                }
            }

            // Landmark-derived face oval: eyes/mouth define the restored region while
            // hair, ears and most background stay close to zero.
            // Cover the whole aligned face crop instead of only the facial oval.
            // This avoids a visible seam between restored and original pixels.
            let mask = 1.0;
            let blend = (intensity * mask).clamp(0.0, 1.0);
            let op = result.get_pixel(sx, sy);
            let nr = (op[0] as f32 * (1.0 - blend) + acc[0] * blend).round() as u8;
            let ng = (op[1] as f32 * (1.0 - blend) + acc[1] * blend).round() as u8;
            let nb = (op[2] as f32 * (1.0 - blend) + acc[2] * blend).round() as u8;
            result.put_pixel(sx, sy, Rgba([nr, ng, nb, op[3]]));
        }
    }
}



