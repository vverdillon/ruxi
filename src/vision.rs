//! Image input: decoding, resizing as the reference processor does, and the vision tower on the GPU.
use crate::{args, cuda::*, engine::Engine, gguf::{self, Gguf, Mapped}};
use anyhow::{Context, Result, ensure};
use std::{hash::{DefaultHasher, Hash, Hasher}, sync::{Arc, OnceLock}};

const P: usize = 16;
const W: usize = 1152;
const HEADS: usize = 16;
const FF: usize = 4304;
/// 46x46 merged tokens, the cap llama.cpp uses for this family.
const MAX_PIXELS: f64 = 46.0 * 46.0 * 1024.0;
const MIN_PIXELS: f64 = 8.0 * 1024.0;

pub struct Image { pub w: usize, pub h: usize, pub hash: u64, rgb: Vec<u8>, pub emb: OnceLock<Arc<Vec<f32>>> }
impl Image {
    pub fn tokens(&self) -> usize { self.w * self.h / 1024 }
    pub fn grid(&self) -> (usize, usize) { (self.w / 32, self.h / 32) }
    pub fn decode(bytes: &[u8]) -> Result<Image> {
        let mut r = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?;
        let mut lim = image::Limits::default();
        lim.max_alloc = Some(512 << 20);
        r.limits(lim);
        let im = r.decode().context("cannot decode the image")?;
        // transparent pixels show white
        let im = if im.color().has_alpha() {
            let mut a = im.to_rgba8();
            for p in a.pixels_mut() { let k = p[3] as u32; for c in 0..3 { p[c] = ((p[c] as u32 * k + 255 * (255 - k)) / 255) as u8 } }
            image::DynamicImage::ImageRgba8(a).to_rgb8()
        } else { im.to_rgb8() };
        let (w0, h0) = (im.width() as f64, im.height() as f64);
        let r = |v: f64| (v / 32.0).round_ties_even() * 32.0;
        let (mut w, mut h) = (r(w0), r(h0));
        if w * h > MAX_PIXELS { let b = (w0 * h0 / MAX_PIXELS).sqrt(); w = (w0 / b / 32.0).floor() * 32.0; h = (h0 / b / 32.0).floor() * 32.0 }
        else if w * h < MIN_PIXELS { let b = (MIN_PIXELS / (w0 * h0)).sqrt(); w = (w0 * b / 32.0).ceil() * 32.0; h = (h0 * b / 32.0).ceil() * 32.0 }
        let (w, h) = (w.max(32.0) as usize, h.max(32.0) as usize);
        ensure!(w * h <= 4 * MAX_PIXELS as usize, "image aspect ratio is too extreme");
        let rgb = image::imageops::resize(&im, w as u32, h as u32, image::imageops::FilterType::CatmullRom).into_raw();
        let mut s = DefaultHasher::new();
        (w, h, &rgb).hash(&mut s);
        Ok(Image { w, h, hash: s.finish(), rgb, emb: OnceLock::new() })
    }
}

/// The matrices stay in the mapped file: each is converted to f16 and uploaded while an image is encoded.
pub struct Tower { mats: Vec<(Mapped, u32)>, f32s: Vec<Vec<f32>>, embd: [Vec<f32>; 2], bias: Vec<f32>, pos: Vec<f32> }
const MATS: [(&str, usize, usize); 4] = [("attn_qkv", W, 3 * W), ("attn_out", W, W), ("ffn_up", W, FF), ("ffn_down", FF, W)];

fn to_half(x: f32) -> u16 {
    use std::arch::x86_64::*;
    #[target_feature(enable = "f16c")]
    unsafe fn f(x: f32) -> u16 { _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(x), 0), 0) as u16 }
    unsafe { f(x) }
}
impl Tower {
    pub fn load(g: &Gguf) -> Result<Tower> {
        ensure!(g.s("clip.projector_type")? == "qwen3vl_merger", "unexpected vision projector");
        let mat = |n: &str| -> Result<_> {
            let t = g.t(n)?;
            ensure!(matches!(t.ty, gguf::F16 | gguf::Q8_0), "unexpected type {} for {n}", t.ty);
            Ok((t.map(false)?, t.ty))
        };
        let (mut mats, mut f32s) = (vec![], vec![]);
        for l in 0..27 {
            for (n, ..) in MATS { mats.push(mat(&format!("v.blk.{l}.{n}.weight"))?) }
            for n in ["ln1.weight", "ln1.bias", "attn_qkv.bias", "attn_out.bias", "ln2.weight", "ln2.bias", "ffn_up.bias", "ffn_down.bias"] { f32s.push(g.t(&format!("v.blk.{l}.{n}"))?.read_f32()?) }
        }
        for n in ["mm.0.weight", "mm.2.weight"] { mats.push(mat(n)?) }
        for n in ["v.post_ln.weight", "v.post_ln.bias", "mm.0.bias", "mm.2.bias"] { f32s.push(g.t(n)?.read_f32()?) }
        Ok(Tower { mats, f32s, embd: [g.t("v.patch_embd.weight")?.read_f32()?, g.t("v.patch_embd.weight.1")?.read_f32()?], bias: g.t("v.patch_embd.bias")?.read_f32()?, pos: g.t("v.position_embd.weight")?.read_f32()? })
    }
    fn half(&self, i: usize, out: &mut [u16]) -> usize {
        let (b, ty) = &self.mats[i];
        if *ty == gguf::F16 {
            for (o, c) in out.iter_mut().zip(b.chunks_exact(2)) { *o = u16::from_le_bytes([c[0], c[1]]) }
            return b.len() / 2;
        }
        let n = b.len() / 34 * 32;
        let work = std::sync::Mutex::new(out[..n].chunks_mut(32 * 4096).zip(b.chunks(34 * 4096)));
        std::thread::scope(|s| for _ in 0..8 { s.spawn(|| loop {
            let Some((o, b)) = work.lock().unwrap().next() else { return };
            for (o, c) in o.chunks_exact_mut(32).zip(b.chunks_exact(34)) { let d = crate::engine::half([c[0], c[1]]); for (o, x) in o.iter_mut().zip(&c[2..]) { *o = to_half(*x as i8 as f32 * d) } }
        }); });
        n
    }
    /// Patch projection plus the bilinear position embedding, in merge order (2x2 patches together).
    fn patches(&self, im: &Image) -> (Vec<f32>, Vec<i32>) {
        let (pw, ph) = (im.w / P, im.h / P);
        let w: Vec<f32> = self.embd[0].iter().zip(&self.embd[1]).map(|(a, b)| a + b).collect();
        let mut order = vec![];
        for y in (0..ph).step_by(2) { for x in (0..pw).step_by(2) { for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] { order.push((y + dy, x + dx)) } } }
        let mut out = vec![0f32; order.len() * W];
        let work = std::sync::Mutex::new(out.chunks_mut(W * 64).zip(order.chunks(64)));
        std::thread::scope(|s| for _ in 0..12 { s.spawn(|| loop {
            let Some((o, ps)) = work.lock().unwrap().next() else { return };
            for (o, &(y, x)) in o.chunks_exact_mut(W).zip(ps) {
                let mut px = [0f32; 3 * P * P];
                for c in 0..3 { for j in 0..P { for i in 0..P { px[(c * P + j) * P + i] = im.rgb[((y * P + j) * im.w + x * P + i) * 3 + c] as f32 / 127.5 - 1.0 } } }
                let at = |p: usize, n: usize| { let f = if n > 1 { p as f32 * 47.0 / (n - 1) as f32 } else { 0.0 }; let i = (f as usize).min(47); (i, (i + 1).min(47), f - i as f32) };
                let ((y0, y1, fy), (x0, x1, fx)) = (at(y, ph), at(x, pw));
                for (k, o) in o.iter_mut().enumerate() {
                    let e = |y: usize, x: usize| self.pos[(y * 48 + x) * W + k];
                    let p = (e(y0, x0) * (1.0 - fx) + e(y0, x1) * fx) * (1.0 - fy) + (e(y1, x0) * (1.0 - fx) + e(y1, x1) * fx) * fy;
                    *o = px.iter().zip(&w[k * 768..]).map(|(a, b)| a * b).sum::<f32>() + self.bias[k] + p;
                }
            }
        }); });
        (out, order.iter().flat_map(|&(y, x)| [y as i32, x as i32]).collect())
    }
    pub fn encode(&self, e: &mut Engine, im: &Image) -> Arc<Vec<f32>> {
        im.emb.get_or_init(|| Arc::new(self.run(e, im))).clone()
    }
    fn run(&self, e: &mut Engine, im: &Image) -> Vec<f32> {
        let (x0, pos) = self.patches(im);
        let n = pos.len() / 2;
        let chunk = 1024.min(n); // queries per attention step
        e.sync();
        e.gpu.sync(e.gpu.copy);
        let layer: usize = MATS.iter().map(|m| m.1 * m.2 * 2).sum();
        let sizes = [2 * layer, 64 << 10, n * W * 4, n * FF * 4, n * FF * 2, 3 * n * W * 2, n * W * 4, chunk * n * 4, chunk * n * 2, chunk * 72 * 4, n * 8, 4608 * 4608 * 2 + 4608 * 2048 * 2];
        let sizes = sizes.map(|s: usize| s.next_multiple_of(4096));
        let mut p = e.borrow_arena(sizes.iter().sum());
        let [ws, vs, x, big, h16, qkv16, att, lg, pr, ho, ps, mm] = sizes.map(|s| { let r = p; p += s as u64; r });
        let g = &e.gpu;
        g.upload(g.main, x, &x0);
        g.upload(g.main, ps, &pos);
        let vecs = |list: &[Vec<f32>]| -> Vec<Ptr> { let mut o = vs; list.iter().map(|v| { let r = o; g.upload(g.main, r, v); o += (v.len() as u64 * 4).next_multiple_of(256); r }).collect() };
        // two staging buffers: one is filled while the GPU still reads the other
        let mut stage = [vec![0u16; 4608 * 6656], vec![0u16; layer / 2]];
        let ev = [g.event(), g.event()];
        for l in 0..27 {
            let (st, mut o) = (&mut stage[l % 2], 0);
            if l > 1 { g.spin(ev[l % 2]) }
            let w: Vec<Ptr> = (0..4).map(|i| { let r = ws + (l % 2 * layer + o * 2) as u64; o += self.half(l * 4 + i, &mut st[o..]); r }).collect();
            g.upload(g.main, w[0], &st[..o]);
            g.record(ev[l % 2], g.main);
            let v = vecs(&self.f32s[l * 8..l * 8 + 8]);
            g.run("v_ln", (n, 1), 256, args![x, v[0], v[1], h16, W]);
            g.gemm(w[0], h16, big, 3 * W, n, W, W, 3 * W, 1.0);
            let (q, k, val) = (qkv16, qkv16 + (n * W * 2) as u64, qkv16 + (2 * n * W * 2) as u64);
            g.run("v_qkv", (n, 2), 576, args![big, v[2], ps, q, k, val]);
            for h in 0..HEADS {
                let at = |p: Ptr, r: usize| p + ((h * n + r) * 72 * 2) as u64;
                for i in (0..n).step_by(chunk) {
                    let c = chunk.min(n - i);
                    g.gemm(at(k, 0), at(q, i), lg, n, c, 72, 72, n, 1.0);
                    g.run("v_softmax", (c, 1), 256, args![lg, pr, n]);
                    g.gemm_ex(false, at(val, 0), 72, pr, n, ho, 72, 72, c, n, 1.0);
                    g.run("v_merge", (c, 1), 72, args![ho, att, n, h, i, c]);
                }
            }
            g.run("to_f16", ((n * W).div_ceil(256).min(65536), 1), 256, &[Arg::P(att), Arg::P(h16), Arg::L((n * W) as u64)]);
            g.gemm(w[1], h16, att, W, n, W, W, W, 1.0);
            g.run("v_add", (n, 1), 256, args![x, att, v[3], W, n]);
            g.run("v_ln", (n, 1), 256, args![x, v[4], v[5], h16, W]);
            g.gemm(w[2], h16, big, FF, n, W, W, FF, 1.0);
            g.run("v_gelu", (n, 1), 256, args![big, v[6], h16, FF, 0]);
            g.gemm(w[3], h16, att, W, n, FF, FF, W, 1.0);
            g.run("v_add", (n, 1), 256, args![x, att, v[7], W, n]);
        }
        let v = vecs(&self.f32s[27 * 8..]);
        let mm2 = mm + 4608 * 4608 * 2;
        g.sync(g.main);
        let k = self.half(27 * 4, &mut stage[0]);
        self.half(27 * 4 + 1, &mut stage[0][k..]);
        g.upload(g.main, mm, &stage[0]);
        let m = n / 4;
        g.run("v_ln", (n, 1), 256, args![x, v[0], v[1], h16, W]);
        g.gemm(mm, h16, big, 4608, m, 4608, 4608, 4608, 1.0);
        g.run("v_gelu", (m, 1), 256, args![big, v[2], h16, 4608, 1]);
        g.gemm(mm2, h16, big, 2048, m, 4608, 4608, 2048, 1.0);
        g.run("v_bias", (m, 1), 256, args![big, v[3], 2048]);
        let mut out = vec![0f32; m * 2048];
        g.download(g.main, &mut out, big);
        g.sync(g.main);
        out
    }
}
