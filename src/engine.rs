//! Model execution. See AGENTS.md for the overall design.
//!
//! VRAM: weights outside the experts are permanent; the rest is the arena, an array of expert-sized slots.
//! Prompt scratch borrows slots from the bottom, KV chunks take them from the top, experts live in between.
use crate::{args, cpu::{self, EXPERT, MAT, Moe, Pool}, cuda::*, gguf::{self, Gguf, Mapped}};
use anyhow::{Context, Result, ensure};
use std::{collections::VecDeque, path::Path, sync::Arc, time::Instant};

pub const VOCAB: usize = 248_320;
const D: usize = 2048;
const HC: usize = 4 * D;
const LAYERS: usize = 40;
const KV_LAYERS: usize = 11; // 10 trunk layers, then the MTP layer
const CHUNK: usize = 1024; // cells per KV chunk
const CHUNK_SLOTS: usize = 7;
/// Largest batch that can be rolled back, and that runs in the permanent scratch.
pub const SMALL: usize = 8;
/// Above this many rows cuBLAS on dequantised weights beats the direct kernels.
const GEMM_MIN: usize = 48;
const GROUP: usize = 16; // experts per cuBLAS group
/// Up to this many tokens, an expert of a prompt batch runs on its quantised weights: dequantising costs more.
const FEW: usize = 8;
/// Expert uploads that may be in flight between two rounds.
pub const MAX_SWAP: usize = 128;
/// The draft head only covers the first (most frequent) token ids and the special ones: 60% less to read and to store.
/// Other tokens are never drafted, the full model still produces them.
const DRAFT_IDS: usize = 98_304;
const DRAFT_TAIL: usize = 248_032;
const STAGES: usize = 6; // upload groups in flight
const EOS_PLE: u64 = 248_044;
pub const IMAGE_TOKEN: u32 = 248_056;
const F: u64 = 4;

#[derive(Clone, Copy, PartialEq)]
enum Kind { Q8, Q4, Bf, F32 }
/// A weight matrix of nout rows. Quantised data and scales are split so that both are aligned.
#[derive(Clone, Copy)]
struct Mat { d: Ptr, s: Ptr, kind: Kind, nin: usize, nout: usize }
struct Hc { norm: Ptr, down: Mat, up: Mat }
struct Ffn { hc: Hc, route: Mat, gu: Mat, down: Mat }
struct Gdn { qkvz: Mat, conv: Ptr, ba: Mat, dt: Ptr, a: Ptr, norm: Ptr, out: Mat, state: Ptr, hist: [Ptr; 2], k: [Ptr; 2], v: [Ptr; 2], bas: [Ptr; 2] }
struct Qsa { qkv: Mat, qn: Ptr, kn: Ptr, out: Mat, idx: Mat, iqn: Ptr, ikn: Ptr, pool: Ptr, ring: Ptr, pos_ring: Ptr, kv: usize }
enum Mixer { Gdn(Gdn), Qsa(Qsa) }
struct Layer { hc: Hc, mix: Mixer, ffn: Ffn }
struct Ple { kv: Mat, nk: Ptr, nq: Ptr, nc: Ptr, conv: Ptr, hist: [Ptr; 2] }
struct Mtp { layer: Layer, eh: Mat, en: Ptr, hn: Ptr, head: Hc, out: Mat, experts: Ptr, res: Ptr }

/// Device scratch for batches of up to `t` tokens.
#[derive(Clone, Copy, Default)]
struct Scratch { t: usize, res: Ptr, xn: Ptr, gate: Ptr, mid: Ptr, mixed: Ptr, proj: Ptr, proj2: Ptr, ba: Ptr, core: Ptr, out: Ptr, out2: Ptr, route: Ptr, gu: Ptr, h: Ptr, idx: Ptr, idxq: Ptr, sel: Ptr, pos: Ptr, emb: Ptr, rows: Ptr, pairs: Ptr, x16: Ptr, w16: Ptr, lg: Ptr, lg_cap: usize, stage: Ptr, end: Ptr }
impl Scratch {
    fn new(base: Ptr, t: usize) -> Scratch {
        let mut p = base;
        let mut a = |n: usize| { let r = p; p += (n as u64 * F).next_multiple_of(256); r };
        let big = t > SMALL;
        let mut s = Scratch { t, res: a(t * HC), xn: a(t * HC), gate: a(t * HC), mid: a(t * 260), mixed: a(t * D), proj: a(t * 12288), proj2: a(t * HC), ba: a(t * 64), core: a(t * 4096), out: a(t * D), out2: a(t * D), route: a(t * 257), gu: a(t * 1024), h: a(t * 512), idx: a(t * 640), idxq: a(t * 512), sel: a(t * 512), pos: a(t * 3), emb: a(t * D), rows: a(t * 32 + 4096), ..Default::default() };
        if !big { s.pairs = a(t * 8 * D) }
        if big { s.x16 = a(t.max(GEMM_MIN) * HC / 2); s.w16 = a(GROUP * 3 * (1 << 20) / 2); s.stage = a(0); a(STAGES * GROUP * EXPERT / 4); }
        // the QSA score and logit buffers reuse xn and gate in large batches
        if t >= 64 { s.lg = s.xn; s.lg_cap = t * 2 * HC } else { s.lg_cap = 8 * 32_816; s.lg = a(s.lg_cap) }
        s.end = p;
        s
    }
}

/// Copy of everything that cannot be rebuilt by truncating the KV cache.
pub struct Checkpoint { pub cells: usize, pos: i32, data: Pinned<u8> }
/// A conversation moved to host memory.
struct Parked { keys: Vec<u64>, kv: Vec<Pinned<u8>>, pools: Pinned<u8>, points: Vec<Checkpoint>, bytes: usize }

#[derive(Default, Clone, Copy, Debug)]
pub struct Stats { pub hit: u64, pub cpu: u64, pub up: u64, pub t_cpu: f64, pub t_wait: f64, pub t_ple: f64 }

/// One token to run. `key` identifies it for prefix matching: the token id, or an image hash with bit 63 set.
#[derive(Clone)]
pub struct Tok { pub key: u64, pub pos: [i32; 3], pub emb: Option<(Arc<Vec<f32>>, usize)> }
impl Tok { fn id(&self) -> u32 { if self.key >> 63 == 1 { IMAGE_TOKEN } else { self.key as u32 } } }
#[derive(PartialEq, Clone, Copy)]
pub enum Want { None, Last, All }

pub struct Config { pub ctx: usize, pub threads: usize, pub batch: usize, pub reserve: usize, pub swap: usize, pub park: usize, pub min_free: usize }

pub struct Engine {
    pub gpu: Gpu, pool: Pool, moe: Moe, pub cfg: Config, pub stats: Stats,
    layers: Vec<Layer>, ple: Ple, head: Hc, out: Mat, mtp: Mtp,
    experts: *mut u8, embd: Mapped, ple_map: Mapped, ple_mul: Vec<u64>, ple_off: Vec<u64>, ple_mod: Vec<u64>,
    small: Scratch, big: Scratch, logits: Ptr, hprev: Ptr,
    // arena
    arena: Ptr, slots: Vec<Option<u16>>, slot_of: Vec<u32>, borrowed: usize, kv_chunks: usize, kv_tab: Ptr,
    cpu_cost: f64, score: Vec<f32>, gain: f32, missed: Vec<u16>, inflight: VecDeque<(u16, u32, Event)>, sent: Vec<Event>,
    // sequence
    pub keys: Vec<u64>, pub next_pos: i32, tog: usize, rep: usize, last_t: usize,
    pub points: Vec<Checkpoint>, parked: VecDeque<Parked>,
    // host side of the transfers
    h_emb: Pinned<f32>, h_x: Pinned<f32>, h_route: Pinned<f32>, h_out: Pinned<f32>, h_pos: Pinned<i32>, h_rows: Pinned<u32>, h_tab: Pinned<u64>, pub h_logits: Pinned<f32>, h_draft: Pinned<f32>,
    ev: Event, up: Vec<Event>, used: Vec<Event>,
    /// Fills new KV chunks with NaN, so that reading a cell nobody wrote shows. Set by `verify`.
    pub poison: bool,
}
// Owned by one thread; pool workers only touch host tables and disjoint output rows.
unsafe impl Send for Engine {}
unsafe impl Sync for Engine {}
const NONE: u32 = u32::MAX;

struct Loader<'a> { gpu: &'a Gpu, cur: Ptr, left: usize }
impl Loader<'_> {
    fn alloc(&mut self, n: usize) -> Ptr {
        let n = n.next_multiple_of(256);
        if n > self.left { self.left = n.max(32 << 20); self.cur = self.gpu.alloc(self.left) }
        let p = self.cur;
        self.cur += n as u64;
        self.left -= n;
        p
    }
    fn zeros(&mut self, floats: usize) -> Ptr { let p = self.alloc(floats * 4); self.gpu.zero(p, floats * 4); p }
    fn put<T>(&mut self, v: &[T]) -> Ptr { let p = self.alloc(size_of_val(v)); self.gpu.upload(self.gpu.main, p, v); self.gpu.sync(self.gpu.main); p }
    fn vec(&mut self, g: &Gguf, n: &str) -> Result<Ptr> { let v = g.t(n)?.read_f32()?; Ok(self.put(&v)) }
    /// Stacks the rows of tensors that read the same input.
    fn mat(&mut self, g: &Gguf, names: &[String]) -> Result<Mat> {
        let (mut d, mut s, mut kind, mut nin, mut nout) = (vec![], vec![], Kind::F32, 0, 0);
        for n in names {
            let t = g.t(n)?;
            nin = t.dims[0];
            nout += t.dims.get(1).copied().unwrap_or(1);
            let b = t.read()?;
            kind = split(t.ty, &b, &mut d, &mut s).with_context(|| n.clone())?;
        }
        Ok(Mat { d: self.put(&d), s: if s.is_empty() { 0 } else { self.put(&s) }, kind, nin, nout })
    }
    fn hc(&mut self, g: &Gguf, norm: String, down: String, up: String) -> Result<Hc> { Ok(Hc { norm: self.vec(g, &norm)?, down: self.mat(g, &[down])?, up: self.mat(g, &[up])? }) }
}
fn split(ty: u32, b: &[u8], d: &mut Vec<u8>, s: &mut Vec<u8>) -> Result<Kind> {
    let block = match ty { gguf::Q8_0 => 34, gguf::Q4_0 => 18, _ => 0 };
    for c in if block > 0 { b.chunks_exact(block) } else { [].chunks_exact(1) } { s.extend_from_slice(&c[..2]); d.extend_from_slice(&c[2..]) }
    if block == 0 { d.extend_from_slice(b) }
    Ok(match ty { gguf::Q8_0 => Kind::Q8, gguf::Q4_0 => Kind::Q4, gguf::BF16 => Kind::Bf, gguf::F32 => Kind::F32, t => anyhow::bail!("unsupported weight type {t}") })
}
fn names(l: usize, n: &[&str]) -> Vec<String> { n.iter().map(|n| format!("blk.{l}.{n}.weight")).collect() }

fn load_layer(ld: &mut Loader, g: &Gguf, l: usize, kv: Option<usize>, ctx: usize) -> Result<Layer> {
    let one = |n: &str| format!("blk.{l}.{n}.weight");
    let mix = if let Some(kv) = kv {
        Mixer::Qsa(Qsa { qkv: ld.mat(g, &names(l, &["attn_q", "attn_k", "attn_v"]))?, qn: ld.vec(g, &one("attn_q_norm"))?, kn: ld.vec(g, &one("attn_k_norm"))?, out: ld.mat(g, &[one("attn_output")])?, idx: ld.mat(g, &names(l, &["indexer.q_proj", "indexer.k_proj"]))?, iqn: ld.vec(g, &one("indexer.q_norm"))?, ikn: ld.vec(g, &one("indexer.k_norm"))?, pool: ld.alloc(ctx / 4 * 256), ring: ld.zeros(64 * 128), pos_ring: ld.zeros(64 * 3), kv })
    } else {
        let two = |ld: &mut Loader, n: usize| [ld.zeros(n), ld.zeros(n)];
        Mixer::Gdn(Gdn { qkvz: ld.mat(g, &[one("attn_qkv_gate")])?, conv: ld.vec(g, &one("ssm_conv1d"))?, ba: ld.mat(g, &[one("ssm_beta_alpha")])?, dt: ld.vec(g, &format!("blk.{l}.ssm_dt.bias"))?, a: ld.vec(g, &format!("blk.{l}.ssm_a"))?, norm: ld.vec(g, &one("ssm_norm"))?, out: ld.mat(g, &[one("ssm_out")])?, state: ld.zeros(32 * 128 * 128), hist: two(ld, (3 + SMALL) * HC), k: two(ld, SMALL * D), v: two(ld, SMALL * 4096), bas: two(ld, SMALL * 64) })
    };
    Ok(Layer {
        hc: ld.hc(g, one("hc_attn_norm"), one("hc_attn_down_inject"), one("hc_attn_up"))?,
        mix,
        ffn: Ffn { hc: ld.hc(g, one("hc_ffn_norm"), one("hc_ffn_down_inject"), one("hc_ffn_up"))?, route: ld.mat(g, &names(l, &["ffn_gate_inp", "ffn_gate_inp_shexp"]))?, gu: ld.mat(g, &names(l, &["ffn_gate_shexp", "ffn_up_shexp"]))?, down: ld.mat(g, &[one("ffn_down_shexp")])? },
    })
}

/// Reads all experts with direct I/O into huge pages, laid out [layer][expert][gate, up, down].
fn load_experts(g: &Gguf, gpu: &Gpu) -> Result<*mut u8> {
    use std::sync::atomic::{AtomicUsize, Ordering::*};
    let n = LAYERS * 256 * EXPERT;
    let base = unsafe { libc::mmap(std::ptr::null_mut(), n + (2 << 20), 3, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
    ensure!(base != libc::MAP_FAILED, "cannot reserve {} GB for the experts", n >> 30);
    let base = (base as usize).next_multiple_of(2 << 20);
    unsafe { libc::madvise(base as _, n, libc::MADV_HUGEPAGE) };
    let mut parts = vec![];
    for l in 0..LAYERS { for (m, k) in ["gate", "up", "down"].iter().enumerate() {
        let t = g.t(&format!("blk.{l}.ffn_{k}_exps.weight"))?;
        ensure!(t.ty == gguf::Q4_K && t.bytes() == 256 * MAT, "experts must be Q4_K");
        for e in (0..256).step_by(16) { parts.push((t.clone(), t.off + (e * MAT) as u64, base + (l * 256 + e) * EXPERT + m * MAT)) }
    } }
    let (next, ready) = (AtomicUsize::new(0), AtomicUsize::new(0));
    gpu.bind();
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..12).map(|_| s.spawn(|| -> Result<()> {
            use std::os::{fd::AsRawFd, unix::fs::{FileExt, OpenOptionsExt}};
            let len = 16 * MAT;
            let mut raw = vec![0u8; len + 3 * 4096];
            let al = raw.as_ptr().align_offset(4096);
            let buf = &mut raw[al..al + len + 2 * 4096];
            let mut open: std::collections::HashMap<i32, Option<std::fs::File>> = Default::default();
            loop {
                let i = next.fetch_add(1, Relaxed);
                let Some((t, off, dst)) = parts.get(i) else { return Ok(()) };
                while ready.load(Acquire) <= i / 48 { std::thread::sleep(std::time::Duration::from_millis(1)) }
                let fd = t.file.as_raw_fd();
                // direct I/O keeps the page cache free for the n-gram table
                let f = open.entry(fd).or_insert_with(|| std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(format!("/proc/self/fd/{fd}")).ok());
                let (start, skip) = (off / 4096 * 4096, (off % 4096) as usize);
                let mut got = 0;
                if let Some(f) = f { while got < skip + len { match f.read_at(&mut buf[got..], start + got as u64) { Ok(n) if n > 0 => got += n, _ => break } } }
                if got < skip + len { t.file.read_exact_at(&mut buf[skip..skip + len], *off)? }
                for e in 0..16 { unsafe { std::ptr::copy_nonoverlapping(buf[skip + e * MAT..].as_ptr(), (*dst + e * EXPERT) as *mut u8, MAT) } }
            }
        })).collect();
        // Pinning may migrate pages, and for one 17 GB block Linux would need as much memory again: go layer by layer,
        // before the data is there. Every expert lies within one registration, as DMA requires.
        let (layer, mut pinned, t0) = (256 * EXPERT, true, Instant::now());
        for l in 0..LAYERS {
            let p = (base + l * layer) as *mut u8;
            unsafe { libc::madvise(p as _, layer, libc::MADV_POPULATE_WRITE) };
            pinned = pinned && gpu.register(p, layer);
            ready.store(l + 1, Release);
        }
        if std::env::var("RUXI_PROF").is_ok() { eprintln!("memory ready after {:.1} s", t0.elapsed().as_secs_f32()) }
        if !pinned { eprintln!("warning: the experts could not be pinned, uploads will be slower") }
        for h in hs { h.join().unwrap()? }
        anyhow::Ok(())
    })?;
    Ok(base as *mut u8)
}

impl Engine {
    pub fn new(g: &Gguf, mtp: &Gguf, cfg: Config) -> Result<Engine> {
        let t0 = Instant::now();
        ensure!(g.s("general.architecture")? == "qwen4exp" && g.u("qwen4exp.block_count")? == 40 && g.u("qwen4exp.embedding_length")? == D as u64, "this engine only runs Qwen4-35B-A3B");
        ensure!(is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512bw"), "the CPU needs AVX512-VNNI");
        // if memory still runs out later, the kernel should pick this process and not the desktop
        let _ = std::fs::write("/proc/self/oom_score_adj", "900");
        let (have, need) = (mem_available(), LAYERS * 256 * EXPERT + (1 << 30) + cfg.min_free);
        ensure!(have >= need, "not enough free RAM: {} MiB available, {} MiB needed, {} of which stay free for the system (--min-free)", have >> 20, need >> 20, cfg.min_free >> 20);
        let gpu = Gpu::new()?;
        let ctx = cfg.ctx;
        let experts = std::thread::scope(|s| -> Result<_> {
            let h = s.spawn(|| load_experts(g, &gpu).map(|p| p as usize));
            let mut ld = Loader { gpu: &gpu, cur: 0, left: 0 };
            let layers = (0..LAYERS).map(|l| load_layer(&mut ld, g, l, (l % 4 == 3).then_some(l / 4), ctx)).collect::<Result<Vec<_>>>()?;
            let two = |ld: &mut Loader| [ld.zeros((9 + SMALL) * HC), ld.zeros((9 + SMALL) * HC)];
            let ple = Ple { kv: ld.mat(g, &names(1, &["ple_key", "ple_value"]))?, nk: ld.vec(g, "blk.1.ple_norm_key.weight")?, nq: ld.vec(g, "blk.1.ple_norm_query.weight")?, nc: ld.vec(g, "blk.1.ple_norm_conv.weight")?, conv: { let b = g.t("blk.1.ple_conv1d.weight")?.read()?; ld.put(&b) }, hist: two(&mut ld) };
            let o = |n: &str| format!("output_hc_{n}.weight");
            let head = ld.hc(g, o("norm"), o("down"), o("up"))?;
            let out = ld.mat(g, &["output.weight".into()])?;
            // the draft layer lives entirely in VRAM
            let n = |n: &str| format!("blk.40.nextn.{n}.weight");
            let mlayer = load_layer(&mut ld, mtp, 40, Some(10), ctx)?;
            let mexp = ld.alloc(256 * EXPERT);
            for (m, k) in ["gate", "up", "down"].iter().enumerate() {
                let t = mtp.t(&format!("blk.40.ffn_{k}_exps.weight"))?;
                ensure!(t.ty == gguf::Q4_0, "the MTP experts must be Q4_0");
                let b = t.read()?;
                let mut all = Vec::with_capacity(b.len());
                for e in b.chunks_exact(MAT) { let (mut d, mut s) = (vec![], vec![]); split(t.ty, e, &mut d, &mut s)?; all.push([d, s].concat()) }
                for (e, v) in all.iter().enumerate() { gpu.upload(gpu.main, mexp + (e * EXPERT + m * MAT) as u64, v) }
                gpu.sync(gpu.main);
            }
            let t = mtp.t("output.weight")?;
            ensure!(t.ty == gguf::Q4_0 && t.dims[..2] == [D, VOCAB], "unexpected draft head");
            let (b, row) = (t.read()?, D / 32 * 18);
            let (mut d, mut s) = (vec![], vec![]);
            split(t.ty, &b[..DRAFT_IDS * row], &mut d, &mut s)?;
            split(t.ty, &b[DRAFT_TAIL * row..], &mut d, &mut s)?;
            let draft_out = Mat { d: ld.put(&d), s: ld.put(&s), kind: Kind::Q4, nin: D, nout: DRAFT_IDS + VOCAB - DRAFT_TAIL };
            let mtp = Mtp { layer: mlayer, eh: ld.mat(mtp, &[n("eh_proj")])?, en: ld.vec(mtp, &n("enorm"))?, hn: ld.vec(mtp, &n("hnorm"))?, head: ld.hc(mtp, n("hc_head_norm"), n("hc_head_down"), n("hc_head_up"))?, out: draft_out, experts: mexp, res: ld.alloc(SMALL * HC * 4) };
            let small = Scratch::new(0, SMALL).end as usize;
            let small = Scratch::new(ld.alloc(small), SMALL);
            let (logits, hprev, kv_tab) = (ld.alloc(SMALL * VOCAB * 4), ld.zeros(HC), ld.zeros(2 * (ctx / CHUNK + 1)));
            Ok((h.join().unwrap()? as *mut u8, layers, ple, head, out, mtp, small, logits, hprev, kv_tab))
        })?;
        let (experts, layers, ple, head, out, mtp, small, logits, hprev, kv_tab) = experts;
        let t1 = t0.elapsed();

        // cuBLAS loads its kernels lazily: do it before measuring what is left
        // (at most 4 MB of zeros in, 2.1 MB out: all within the 7.9 MB of `logits`)
        gpu.zero(logits, 4 << 20);
        for (m, k) in [(1024, 2048), (2048, 512), (8192, 256), (260, 8192)] { for n in [1, 7, 64] { gpu.gemm(logits, logits, logits + (5 << 20), m, n.min(k), k.min(1024), k.min(1024), m, 1.0) } }
        gpu.sync(gpu.main);
        let n = gpu.mem_free().saturating_sub(cfg.reserve) / EXPERT;
        let bmax = Scratch::new(0, cfg.batch).end as usize;
        ensure!(n > bmax.div_ceil(EXPERT) + (ctx / CHUNK + 1) * CHUNK_SLOTS + 64, "not enough free VRAM: {} MiB left for the expert cache", n * EXPERT >> 20);
        let arena = gpu.alloc(n * EXPERT);

        let t = g.t("per_layer_token_embd.weight")?;
        ensure!(t.ty == gguf::IQ4_NL && t.dims[0] == 128, "unexpected n-gram table");
        let ple_map = t.map(true)?;
        // page cache only, so it can be dropped: spares a disk read the first time a common token appears
        let embd = g.t("token_embd.weight")?.map(true)?;
        unsafe { libc::madvise((embd.as_ptr() as usize / 4096 * 4096) as _, DRAFT_IDS * D / 32 * 34, libc::MADV_WILLNEED) };
        let ev = gpu.event();
        let b = cfg.batch;
        let mut e = Engine {
            pool: Pool::new(cfg.threads), moe: Moe::default(), stats: Stats::default(), layers, ple, head, out, mtp, experts,
            embd, ple_map, ple_mul: g.us("qwen4exp.ple.layer_multipliers")?, ple_off: g.us("qwen4exp.ple.head_offsets")?, ple_mod: g.us("qwen4exp.ple.head_vocab_sizes")?,
            small, big: Scratch::default(), logits, hprev, arena, slots: vec![None; n], slot_of: vec![NONE; LAYERS * 256], borrowed: 0, kv_chunks: 0, kv_tab,
            cpu_cost: 1.0, score: vec![0.0; LAYERS * 256], gain: 1.0, missed: vec![], inflight: VecDeque::new(), sent: (0..MAX_SWAP).map(|_| gpu.event()).collect(),
            keys: vec![], next_pos: 0, tog: 0, rep: 0, last_t: 0, points: vec![], parked: VecDeque::new(),
            h_emb: gpu.pinned(b * D * 2), h_x: gpu.pinned(b * D), h_route: gpu.pinned(b * 257), h_out: gpu.pinned(b * D), h_pos: gpu.pinned(b * 3), h_rows: gpu.pinned(b * 32 + 8192), h_tab: gpu.pinned(ctx / CHUNK + 1), h_logits: gpu.pinned(SMALL * VOCAB), h_draft: { let mut p = gpu.pinned(VOCAB); p.fill(f32::NEG_INFINITY); p },
            poison: false, ev, up: (0..STAGES).map(|_| gpu.event()).collect(), used: (0..STAGES).map(|_| gpu.event()).collect(), gpu, cfg,
        };
        e.fill_cache();
        eprintln!("loaded in {:.1} s ({:.1} s of reads), {n} expert slots in VRAM ({:.0}% of the model's experts)", t0.elapsed().as_secs_f32(), t1.as_secs_f32(), n as f32 / 102.4);
        Ok(e)
    }

    /// Small host buffer to the device, on the main stream. `s` must be pinned.
    fn send<T>(&self, d: Ptr, s: &[T]) {
        let n = size_of_val(s) / 4;
        if n > SMALL * D { self.gpu.upload(self.gpu.main, d, s) } else { self.gpu.run("pull", (n.div_ceil(256), 1), 256, args![s.as_ptr() as Ptr, d, n]) }
    }

    // ------------------------------------------------------------ matrix products
    /// y[t][..nout] = mul * W x[t], SiLU on the first `ns` outputs.
    #[allow(clippy::too_many_arguments)]
    fn mm(&self, s: &Scratch, w: &Mat, x: Ptr, ldx: usize, y: Ptr, ldy: usize, t: usize, mul: f32, ns: usize) {
        if t <= GEMM_MIN {
            let k = match w.kind { Kind::Q8 => ["mm_q8_1", "mm_q8_2", "mm_q8_3", "mm_q8_4"], Kind::Q4 => ["mm_q4_1", "mm_q4_2", "mm_q4_3", "mm_q4_4"], Kind::Bf => ["mm_bf_1", "mm_bf_2", "mm_bf_3", "mm_bf_4"], Kind::F32 => ["mm_f32_1", "mm_f32_2", "mm_f32_3", "mm_f32_4"] };
            let wide = match w.kind { Kind::Q8 => ["wide_q8_1", "wide_q8_2", "wide_q8_3", "wide_q8_4"], Kind::F32 => ["wide_f32_1", "wide_f32_2", "wide_f32_3", "wide_f32_4"], _ => ["wide_bf_1", "wide_bf_2", "wide_bf_3", "wide_bf_4"] };
            let is_wide = w.nout <= 260 && w.kind != Kind::Q4;
            let mut i = 0;
            while i < t {
                let g = (t - i).min(4);
                if is_wide {
                    self.gpu.run(wide[g - 1], (w.nout, 1), 256, args![w.d, w.s, x + (i * ldx) as u64 * F, y + (i * ldy) as u64 * F, w.nin, ldx, ldy, mul, ns]);
                    i += g;
                    continue;
                }
                self.gpu.run(k[g - 1], (w.nout.div_ceil(8), 1), 256, args![w.d, w.s, x + (i * ldx) as u64 * F, y + (i * ldy) as u64 * F, w.nin, w.nout, ldx, ldy, mul, ns]);
                i += g;
            }
            return;
        }
        let n = w.nin * w.nout;
        self.gpu.run(match w.kind { Kind::Q8 => "dq_q8", Kind::Q4 => "dq_q4", Kind::Bf => "dq_bf", Kind::F32 => "dq_f32" }, (n.div_ceil(256).min(65536), 1), 256, &[Arg::P(w.d), Arg::P(w.s), Arg::P(s.w16), Arg::L(n as u64)]);
        let cap = s.t * HC / ldx;
        for i in (0..t).step_by(cap) {
            let r = cap.min(t - i);
            self.gpu.run("to_f16", ((r * ldx).div_ceil(256).min(65536), 1), 256, &[Arg::P(x + (i * ldx) as u64 * F), Arg::P(s.x16), Arg::L((r * ldx) as u64)]);
            self.gpu.gemm(s.w16, s.x16, y + (i * ldy) as u64 * F, w.nout, r, w.nin, ldx, ldy, mul);
        }
        if ns > 0 { self.gpu.run("silu_rows", (t, 1), 256, args![y, ldy, ns, t]) }
    }
    /// Hyper-connection mixer: xn -> mixed. The scatter weights stay in `mid` from column 256 on.
    fn hc_mix(&self, s: &Scratch, h: &Hc, xn: Ptr, t: usize) {
        self.mm(s, &h.down, xn, HC, s.mid, 260, t, 0.25, 256);
        self.mm(s, &h.up, s.mid, 260, s.gate, HC, t, 1.0, 0);
        self.gpu.run("hc_mix", (t, 4), 256, args![xn, s.gate, s.mixed]);
    }

    // ------------------------------------------------------------ token mixers
    fn gdn(&self, s: &Scratch, g: &Gdn, t: usize, keep: bool) {
        let (old, new, r) = (self.tog, 1 - self.tog, self.rep);
        let small = t <= SMALL;
        let (k, v, ba) = if small { (g.k[new], g.v[new], g.bas[new]) } else { (s.proj2 + (t * D) as u64 * F, s.proj2 + (t * 4096) as u64 * F, s.ba) };
        let hist = g.hist[old] + (r * HC) as u64 * F;
        if t > 0 {
            self.mm(s, &g.qkvz, s.mixed, D, s.proj, 12288, t, 1.0, 0);
            self.mm(s, &g.ba, s.mixed, D, ba, 64, t, 1.0, 0);
            self.gpu.run("gdn_conv", (t * 32, 1), 256, args![hist, s.proj, g.conv, s.proj2, k, v]);
        }
        self.gpu.run("gdn_state", (512, 1), 256, args![g.state, g.k[old], g.v[old], g.bas[old], r, s.proj2, k, v, ba, t, keep as i32, g.dt, g.a, s.core]);
        self.gpu.run("hist_keep", (if keep { 3 + t } else { 3 }, 8), 256, args![hist, s.proj, 12288, 3, if keep { 0 } else { t }, g.hist[new]]);
        if t > 0 {
            self.gpu.run("gdn_out", (t * 16, 1), 256, args![s.core, g.norm, s.proj]);
            self.mm(s, &g.out, s.core, 4096, s.out, D, t, 1.0, 0);
        }
    }
    /// Sparse attention of cells c0.. ; the output covers the tokens from `from` on, written at row 0.
    fn qsa(&self, s: &Scratch, q: &Qsa, t: usize, c0: usize, from: usize) {
        let g = &self.gpu;
        self.mm(s, &q.qkv, s.mixed, D, s.proj, 9216, t, 1.0, 0);
        self.mm(s, &q.idx, s.mixed, D, s.idx, 640, t, 1.0, 0);
        g.run("qsa_qkv", (t * 20, 1), 256, args![s.proj, q.qn, q.kn, s.pos, self.kv_tab, q.kv, c0, s.proj2, (from >= t) as i32]);
        g.run("idx_pool", ((c0 + t) / 4 - c0 / 4, 1), 128, args![s.idx, q.ring, q.ikn, s.pos, q.pos_ring, c0, c0 / 4, q.pool]);
        g.run("idx_ring", (t.min(64), 1), 128, args![s.idx, q.ring, s.pos, q.pos_ring, c0, t]);
        if from >= t { return }
        g.run("idx_q", (t, 1), 512, args![s.idx, q.iqn, s.pos, s.idxq]);
        let pools = (c0 + t) / 4;
        let stride = pools.next_multiple_of(64);
        let step = if pools > 512 { (s.lg_cap / stride).min(t) } else { t };
        let at = |p: Ptr, i: usize, n: usize| p + (i * n) as u64 * F;
        for i in (from..t).step_by(step) {
            let n = step.min(t - i);
            if pools > 512 { g.run("idx_score", (pools.div_ceil(256), n), 256, args![at(s.idxq, i, 512), q.pool, c0 + i, stride, s.lg]) }
            g.run("idx_select", (n, 1), 256, args![s.lg, c0 + i, stride, at(s.sel, i, 512)]);
        }
        let step = s.lg_cap / (16 * 2051);
        for i in (from..t).step_by(step) {
            let n = step.min(t - i);
            g.run("qsa_logits", (18, n), 256, args![at(s.proj2, i, 4096), at(s.sel, i, 512), self.kv_tab, q.kv, c0 + i, s.lg]);
            g.run("qsa_out", (16, n), 256, args![s.lg, at(s.sel, i, 512), self.kv_tab, q.kv, c0 + i, at(s.proj, i, 9216), at(s.core, i - from, 4096)]);
        }
        self.mm(s, &q.out, s.core, 4096, s.out, D, t - from, 1.0, 0);
    }

    // ------------------------------------------------------------ experts
    fn slot_ptr(&self, s: usize) -> Ptr { self.arena + (s * EXPERT) as u64 }
    fn host(&self, id: usize) -> *const u8 { unsafe { self.experts.add(id * EXPERT) } }
    /// Mixture of experts of `mixed` into `out`. Returns true when `h_out` holds a part computed by the CPU.
    fn ffn(&mut self, s: &Scratch, l: usize, t: usize) -> bool {
        let draft = l == LAYERS;
        let f = if draft { &self.mtp.layer.ffn } else { &self.layers[l].ffn };
        let g = &self.gpu;
        self.mm(s, &f.route, s.mixed, D, s.route, 257, t, 1.0, 0);
        let (nr, nx) = (t * 257, if draft { 0 } else { t * D });
        if t <= SMALL { g.run("push_route", (nr.div_ceil(256) + nx / 256, 1), 256, args![s.route, s.mixed, self.h_route.as_ptr() as Ptr, self.h_x.as_ptr() as Ptr, nr, nx]) }
        else {
            g.download(g.main, &mut self.h_route[..nr], s.route);
            g.download(g.main, &mut self.h_x[..nx], s.mixed);
        }
        g.record(self.ev, g.main);
        self.mm(s, &f.gu, s.mixed, D, s.gu, 1024, t, 1.0, 0);
        g.run("shexp_glu", (t, 1), 256, args![s.gu, s.route, s.h]);
        self.mm(s, &f.down, s.h, 512, s.out, D, t, 1.0, 0);
        let t0 = Instant::now();
        g.spin(self.ev);
        self.stats.t_wait += t0.elapsed().as_secs_f64();

        // the 8 best experts of each token, weights renormalised over them
        let mut top = vec![[(0u8, 0f32); 8]; t];
        let route = &self.h_route;
        let pick = |i: usize, o: &mut [(u8, f32); 8]| {
            let r = &route[i * 257..i * 257 + 256];
            *o = [(0, f32::NEG_INFINITY); 8];
            for (e, &v) in r.iter().enumerate() {
                if v > o[7].1 { let mut k = 7; while k > 0 && o[k - 1].1 < v { o[k] = o[k - 1]; k -= 1 } o[k] = (e as u8, v) }
            }
            let m = o[0].1;
            let sum: f32 = o.iter_mut().map(|x| { x.1 = (x.1 - m).exp(); x.1 }).sum();
            for x in o { x.1 /= sum }
        };
        if t <= 32 { for (i, o) in top.iter_mut().enumerate() { pick(i, o) } }
        else {
            let p = top.as_mut_ptr() as usize;
            self.pool.run(t.div_ceil(32), &|c| for i in c * 32..(c * 32 + 32).min(t) { pick(i, unsafe { &mut *(p as *mut [(u8, f32); 8]).add(i) }) });
        }
        self.moe.clear();
        self.land();
        if t <= SMALL { self.moe_small(s, l, &top) } else { self.moe_large(s, l, &top) }
    }
    fn moe_small(&mut self, s: &Scratch, l: usize, top: &[[(u8, f32); 8]]) -> bool {
        let (g, t, draft) = (&self.gpu, top.len(), l == LAYERS);
        // h_rows can be reused: the wait on the routing above means the GPU has consumed the previous upload
        let mut hit: Vec<(u8, u32, f32)> = Vec::with_capacity(8 * t);
        let mut miss: Vec<(u8, u32, f32)> = vec![];
        for (i, row) in top.iter().enumerate() {
            for &(e, p) in row {
                let id = l * 256 + e as usize;
                if !draft { self.score[id] += self.gain }
                if draft || self.slot_of[id] != NONE { hit.push((e, i as u32, p)) } else { miss.push((e, i as u32, p)) }
            }
        }
        let n = hit.len();
        if n > 0 {
            hit.sort_by_key(|h| h.0);
            // [64 shares of 16 bytes][64 pairs of 8 bytes]
            let (mut jobs, mut last) = (0, usize::MAX);
            for (k, &(e, tok, p)) in hit.iter().enumerate() {
                if last != e as usize || self.h_rows[jobs * 4 - 1] == 4 {
                    let w = if draft { self.mtp.experts + (e as usize * EXPERT) as u64 } else { self.arena + (self.slot_of[l * 256 + e as usize] as usize * EXPERT) as u64 };
                    self.h_rows[jobs * 4..jobs * 4 + 4].copy_from_slice(&[w as u32, (w >> 32) as u32, k as u32, 0]);
                    jobs += 1;
                    last = e as usize;
                }
                self.h_rows[jobs * 4 - 1] += 1;
                self.h_rows[256 + 2 * k] = tok;
                self.h_rows[257 + 2 * k] = p.to_bits();
            }
            let d = s.rows;
            self.send(d, &self.h_rows[..256 + 2 * n]);
            g.run(if draft { "share_gu_0" } else { "share_gu_k" }, (64, jobs), 256, args![d, d + 1024, s.mixed, s.xn]);
            g.run(if draft { "share_down_0" } else { "share_down_k" }, (256, jobs), 256, args![d, s.xn, s.pairs]);
            g.run("share_sum", (8, t), 256, args![d + 1024, n, s.pairs, s.out]);
        }
        if draft { return false }
        self.stats.hit += n as u64;
        if miss.is_empty() { return false }
        miss.sort_by_key(|m| m.0);
        for (e, i, p) in miss {
            let id = l * 256 + e as usize;
            if self.missed.last() != Some(&(id as u16)) || self.moe.jobs.is_empty() {
                self.missed.push(id as u16);
                self.moe.jobs.push(cpu::Job { w: unsafe { self.experts.add(id * EXPERT) }, first: self.moe.toks.len(), n: 0 });
            }
            self.moe.jobs.last_mut().unwrap().n += 1;
            self.moe.toks.push((i, p));
        }
        self.run_cpu(t);
        true
    }
    fn run_cpu(&mut self, t: usize) {
        let t0 = Instant::now();
        self.stats.cpu += self.moe.jobs.len() as u64;
        self.moe.run(&self.pool, &self.h_x, &mut self.h_out, t);
        self.stats.t_cpu += t0.elapsed().as_secs_f64();
    }
    /// Prompt batches: cached experts run on the GPU, the others on the CPU or on the GPU after an upload,
    /// whichever keeps both sides busy for the same time.
    fn moe_large(&mut self, s: &Scratch, l: usize, top: &[[(u8, f32); 8]]) -> bool {
        let t = top.len();
        let mut lists: Vec<Vec<(u32, f32)>> = vec![vec![]; 256];
        for (i, r) in top.iter().enumerate() { for &(e, p) in r { lists[e as usize].push((i as u32, p)) } }
        let (mut hits, mut miss) = (vec![], vec![]);
        for (e, v) in lists.iter().enumerate() {
            if v.is_empty() { continue }
            let id = l * 256 + e;
            self.score[id] += self.gain * (v.len() as f32).sqrt();
            if self.slot_of[id] == NONE { miss.push(e) } else { hits.push(e) }
        }
        miss.sort_by_key(|&e| lists[e].len());
        let k = self.cpu_cost;
        let cost = |e: usize| k * (40e-6 + 2.2e-6 * lists[e].len() as f64);
        let (mut n_cpu, mut t_cpu) = (0, 0.0);
        while n_cpu < miss.len() && t_cpu + cost(miss[n_cpu]) <= (miss.len() - n_cpu - 1) as f64 * 135e-6 + 1e-4 { t_cpu += cost(miss[n_cpu]); n_cpu += 1 }
        let ups = miss.split_off(n_cpu);
        self.stats.hit += hits.len() as u64;
        self.stats.up += ups.len() as u64;
        for &e in &miss {
            self.moe.jobs.push(cpu::Job { w: self.host(l * 256 + e), first: self.moe.toks.len(), n: lists[e].len() });
            self.moe.toks.extend(&lists[e]);
        }
        // GPU groups: up to GROUP experts and as many rows as the buffers hold
        let g = &self.gpu;
        let cap = s.t * 4;
        let mut row = 0usize; // rows of this layer already placed in h_rows
        let mut stage = 0;
        let (few, hits): (Vec<usize>, Vec<usize>) = hits.into_iter().partition(|&e| lists[e].len() <= FEW);
        for part in few.chunks((cap / FEW).max(1)) {
            let (base, mut n) = (row, 0);
            for &e in part { for &(tok, p) in &lists[e] {
                let w = self.arena + (self.slot_of[l * 256 + e] as usize * EXPERT) as u64;
                self.h_rows[base + 4 * n..base + 4 * n + 4].copy_from_slice(&[w as u32, (w >> 32) as u32, tok, p.to_bits()]);
                n += 1;
            } }
            row = base + 4 * n;
            g.upload(g.main, s.rows, &self.h_rows[base..row]);
            g.run("moe_gu_k", (64, n), 256, args![s.rows, s.mixed, s.xn]);
            g.run("moe_row_k", (256, n), 256, args![s.rows, s.xn, s.gate]);
            g.run("moe_scatter_j", (n, 1), 256, args![s.gate, s.rows, s.out]);
        }
        for (list, up) in [(&hits, false), (&ups, true)] {
            let mut i = 0;
            while i < list.len() {
                let (mut j, mut n) = (i, 0);
                while j < list.len() && j - i < GROUP && n + lists[list[j]].len() <= cap { n += lists[list[j]].len(); j += 1 }
                let group = &list[i..j];
                i = j;
                // layout in h_rows and s.rows: tokens, weights, sources
                let need = 2 * n + 2 * GROUP;
                let base = row.next_multiple_of(2);
                row = base + need;
                assert!(row <= self.h_rows.len());
                let mut k = base;
                for &e in group { for &(tok, p) in &lists[e] { self.h_rows[k] = tok; self.h_rows[k + n] = p.to_bits(); k += 1 } }
                let st = stage % STAGES;
                if up { g.wait_on(g.copy, self.used[st]); stage += 1 }
                for (q, &e) in group.iter().enumerate() {
                    let id = l * 256 + e;
                    let src = if up {
                        let d = s.stage + ((st * GROUP + q) * EXPERT) as u64;
                        g.upload(g.copy, d, unsafe { std::slice::from_raw_parts(self.experts.add(id * EXPERT), EXPERT) });
                        d
                    } else { self.arena + (self.slot_of[id] as usize * EXPERT) as u64 };
                    self.h_rows[base + 2 * n + 2 * q] = src as u32;
                    self.h_rows[base + 2 * n + 2 * q + 1] = (src >> 32) as u32;
                }
                if up { g.record(self.up[st], g.copy); g.wait_on(g.main, self.up[st]) }
                let d = s.rows;
                g.upload(g.main, d, &self.h_rows[base..base + need]);
                let (tok, p, src) = (d, d + n as u64 * F, d + 2 * n as u64 * F);
                g.run("moe_dq", (12288, group.len()), 256, args![src, s.w16]);
                if up { g.record(self.used[st], g.main) }
                g.run("moe_gather", (n, 1), 256, args![s.mixed, tok, s.x16]);
                let mut r = 0;
                for (q, &e) in group.iter().enumerate() {
                    let c = lists[e].len();
                    g.gemm(s.w16 + (q * 3 << 21) as u64, s.x16 + (r * D * 2) as u64, s.xn + (r * 1024) as u64 * F, 1024, c, D, D, 1024, 1.0);
                    r += c;
                }
                g.run("moe_glu", (n, 1), 256, args![s.xn, s.proj]);
                r = 0;
                for (q, &e) in group.iter().enumerate() {
                    let c = lists[e].len();
                    g.gemm(s.w16 + (q * 3 + 2 << 21) as u64, s.proj + (r * 512 * 2) as u64, s.gate + (r * D) as u64 * F, D, c, 512, 512, D, 1.0);
                    r += c;
                }
                g.run("moe_scatter", (n, 1), 256, args![s.gate, tok, p, s.out]);
            }
        }
        if miss.is_empty() { return false }
        g.record(self.ev, g.main);
        self.run_cpu(t);
        // whoever finishes last should get less work next time
        if !ups.is_empty() { self.cpu_cost = (self.cpu_cost * if self.gpu.done(self.ev) { 1.04 } else { 0.97 }).clamp(0.2, 5.0) }
        true
    }
}

pub fn half(b: [u8; 2]) -> f32 {
    let h = u16::from_le_bytes(b) as u32;
    let (s, e, m) = (h >> 15 << 31, h >> 10 & 31, h & 1023);
    if e == 0 { let v = m as f32 / 16_777_216.0; return if s != 0 { -v } else { v } }
    f32::from_bits(s | (if e == 31 { 255 } else { e + 112 }) << 23 | m << 13)
}
/// Memory the system could give out without swapping.
pub fn mem_available() -> usize {
    let s = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    s.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.trim().strip_suffix(" kB")?.trim().parse::<usize>().ok()).unwrap_or(0) << 10
}
#[path = "forward.rs"]
mod forward;
