//! Packed RGB textures with software mip chains, hot-path bilinear/anisotropic
//! samplers, and a small 24/32-bpp BMP loader.

use crate::draw::F32x4;

#[derive(Clone, Debug, Default)]
pub struct PackedTextureLevel {
    pub w: i32,
    pub h: i32,
    pub rgb: Vec<u32>, // canonical 0x00RRGGBB
    /// Same texels with column 0 repeated at the end of each row (stride w + 1), so
    /// the fixed-point sampler reads a wrapped pair with one unaligned 64-bit load.
    pub rgb_wrap: Vec<u32>,
}

impl PackedTextureLevel {
    fn new(w: i32, h: i32, rgb: Vec<u32>) -> Self {
        let rgb_wrap = rgb.chunks_exact(w as usize).flat_map(|row| row.iter().chain(&row[..1])).copied().collect();
        Self { w, h, rgb, rgb_wrap }
    }
}

#[derive(Clone, Debug, Default)]
pub struct PackedTexture {
    pub levels: Vec<PackedTextureLevel>,
}

fn is_power_of_two(v: i32) -> bool {
    v > 0 && (v & (v - 1)) == 0
}

fn previous_power_of_two(v: i32) -> i32 {
    if v <= 1 {
        return 1;
    }
    let mut p: i32 = 1;
    while (p << 1) > 0 && (p << 1) <= v {
        p <<= 1;
    }
    p
}

/// Load a 24/32-bpp uncompressed BMP into canonical 0x00RRGGBB pixels.
/// Returns (width, height, pixels) on success.
pub fn load_bmp(path: &str) -> Option<(i32, i32, Vec<u32>)> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 54 || bytes[0] != b'B' || bytes[1] != b'M' {
        return None;
    }
    let rd16 = |o: usize| -> u16 { bytes[o] as u16 | ((bytes[o + 1] as u16) << 8) };
    let rd32 = |o: usize| -> u32 {
        bytes[o] as u32
            | ((bytes[o + 1] as u32) << 8)
            | ((bytes[o + 2] as u32) << 16)
            | ((bytes[o + 3] as u32) << 24)
    };
    let data_off = rd32(10) as usize;
    if rd32(14) < 40 {
        return None;
    }
    let width = rd32(18) as i32;
    let h_signed = rd32(22) as i32;
    let planes = rd16(26);
    let bpp = rd16(28);
    let compr = rd32(30);
    if width <= 0 || h_signed == 0 || planes != 1 || (bpp != 24 && bpp != 32) || compr != 0 {
        return None;
    }
    let height = h_signed.abs();
    let top_down = h_signed < 0;
    let src_stride = (((width * bpp as i32 + 31) / 32) * 4) as usize;
    let bytes_pp = (bpp / 8) as usize;

    let mut out = vec![0u32; (width * height) as usize];
    for sy in 0..height {
        let row_off = data_off + sy as usize * src_stride;
        if row_off + src_stride > bytes.len() {
            return None;
        }
        let dy = if top_down { sy } else { height - 1 - sy };
        for x in 0..width {
            let s = row_off + x as usize * bytes_pp;
            let r = bytes[s + 2] as u32; // BMP is BGR
            let g = bytes[s + 1] as u32;
            let b = bytes[s] as u32;
            out[(dy * width + x) as usize] = (r << 16) | (g << 8) | b;
        }
    }
    Some((width, height, out))
}

/// Build a mipmapped PackedTexture from canonical 0x00RRGGBB source pixels.
pub fn make_packed_texture(src_w: i32, src_h: i32, source_rgb: Vec<u32>) -> PackedTexture {
    let mut levels: Vec<PackedTextureLevel> = Vec::new();

    // Resample base to nearest (previous) power-of-two dims.
    let base_w = if is_power_of_two(src_w) { src_w } else { previous_power_of_two(src_w) };
    let base_h = if is_power_of_two(src_h) { src_h } else { previous_power_of_two(src_h) };
    let base_rgb = if base_w == src_w && base_h == src_h {
        source_rgb
    } else {
        let mut b = vec![0u32; (base_w * base_h) as usize];
        for by in 0..base_h {
            let sy = (src_h - 1)
                .min(((by as f32 + 0.5) * src_h as f32 / base_h as f32) as i32);
            for bx in 0..base_w {
                let sx = (src_w - 1)
                    .min(((bx as f32 + 0.5) * src_w as f32 / base_w as f32) as i32);
                b[(by * base_w + bx) as usize] = source_rgb[(sy * src_w + sx) as usize];
            }
        }
        b
    };
    levels.push(PackedTextureLevel::new(base_w, base_h, base_rgb));

    loop {
        let (pw, ph) = {
            let prev = levels.last().unwrap();
            (prev.w, prev.h)
        };
        if pw <= 1 && ph <= 1 {
            break;
        }
        let nw = (pw >> 1).max(1);
        let nh = (ph >> 1).max(1);
        let mut next = vec![0u32; (nw * nh) as usize];
        {
            let prev = levels.last().unwrap();
            for ny in 0..nh {
                for nx in 0..nw {
                    let mut r = 0u32;
                    let mut g = 0u32;
                    let mut b = 0u32;
                    let mut count = 0u32;
                    for oy in 0..2 {
                        let sy = (prev.h - 1).min(ny * 2 + oy);
                        for ox in 0..2 {
                            let sx = (prev.w - 1).min(nx * 2 + ox);
                            let c = prev.rgb[(sy * prev.w + sx) as usize];
                            r += (c >> 16) & 0xff;
                            g += (c >> 8) & 0xff;
                            b += c & 0xff;
                            count += 1;
                        }
                    }
                    next[(ny * nw + nx) as usize] = ((r / count) << 16) | ((g / count) << 8) | (b / count);
                }
            }
        }
        levels.push(PackedTextureLevel::new(nw, nh, next));
    }

    PackedTexture { levels }
}

/// Load a BMP file directly into a mipmapped PackedTexture.
pub fn load_packed_texture(path: &str) -> Option<PackedTexture> {
    let (w, h, rgb) = load_bmp(path)?;
    Some(make_packed_texture(w, h, rgb))
}

/// One bilinear tap as an *unrounded* pixel (lanes b, g, r, 0). Shared by the
/// point and anisotropic samplers so the aniso path accumulates taps in a register
/// instead of round-tripping each tap through an integer pack.
#[inline(always)]
unsafe fn sample_texture_bilinear_rgb(level: &PackedTextureLevel, u: f32, v: f32) -> F32x4 {
    unsafe {
        let xy = F32x4::from_array([u, v, 0.0, 0.0]) * F32x4::from_array([level.w as f32, level.h as f32, 0.0, 0.0]) - F32x4::splat(0.5);
        let base = xy.floor();
        let [x0, y0, ..] = base.to_ints();
        let [tx, ty, ..] = (xy - base).to_array();
        let (xm, ym) = (level.w - 1, level.h - 1);
        // SAFETY: `rgb.len() == w * h`, both powers of two, so the masked row is in
        // `0..h`, the masked column in `0..w` and the index always in range.
        let texel = |x: i32, y: i32| F32x4::from_packed(*level.rgb.get_unchecked(((y & ym) * level.w + (x & xm)) as usize));
        let weight = |w: f32| F32x4::splat(w);
        let acc = texel(x0, y0) * weight((1.0 - tx) * (1.0 - ty));
        let acc = texel(x0 + 1, y0).mul_add(weight(tx * (1.0 - ty)), acc);
        let acc = texel(x0, y0 + 1).mul_add(weight((1.0 - tx) * ty), acc);
        texel(x0 + 1, y0 + 1).mul_add(weight(tx * ty), acc)
    }
}

/// Bilinear (`taps` <= 1) or anisotropic sample, rounded to 0x00RRGGBB.
#[inline]
pub fn sample_texture_anisotropic(level: &PackedTextureLevel, u: f32, v: f32, axis_u: f32, axis_v: f32, taps: i32) -> u32 {
    // SAFETY: SIMD is baseline on every target, and filtered texels stay in 0..=255.
    unsafe {
        let half = F32x4::splat(0.5);
        if taps <= 1 {
            return (sample_texture_bilinear_rgb(level, u, v) + half).to_packed();
        }
        let inv = 1.0 / taps as f32;
        let mut acc = F32x4::splat(0.0);
        for i in 0..taps {
            let t = (i as f32 + 0.5) * inv - 0.5;
            acc = acc + sample_texture_bilinear_rgb(level, u + axis_u * t, v + axis_v * t);
        }
        (acc * F32x4::splat(inv) + half).to_packed()
    }
}
