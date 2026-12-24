//! CPU side of the mixture of experts: a spinning thread pool and AVX512-VNNI kernels that read
//! ggml Q4_K superblocks as stored in the file, so the same bytes can be sent to the GPU cache.
use std::{arch::x86_64::*, sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*}, sync::Arc, thread::Thread, time::Instant};

pub const MAT: usize = 589_824; // one 2048x512 Q4_K matrix
pub const EXPERT: usize = 3 * MAT; // gate, up, down

type Task = *const (dyn Fn(usize) + Sync);
struct Shared { epoch: AtomicU32, left: AtomicUsize, next: AtomicUsize, count: AtomicUsize, task: std::cell::UnsafeCell<Option<Task>>, asleep: Vec<AtomicBool> }
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}
pub struct Pool { sh: Arc<Shared>, threads: Vec<Thread> }

pub fn pin(cpus: &[usize]) {
    unsafe {
        let mut s: libc::cpu_set_t = std::mem::zeroed();
        for &c in cpus { libc::CPU_SET(c, &mut s) }
        libc::sched_setaffinity(0, size_of_val(&s), &s);
    }
}

impl Pool {
    /// `n` threads including the caller, alternating between the two CCDs. Each may use both SMT siblings of its core.
    pub fn new(n: usize) -> Pool {
        let sh = Arc::new(Shared { epoch: 0.into(), left: 0.into(), next: 0.into(), count: 0.into(), task: None.into(), asleep: (1..n).map(|_| false.into()).collect() });
        let threads = (1..n).map(|i| {
            let sh = sh.clone();
            std::thread::Builder::new().name(format!("moe{i}")).spawn(move || {
                let core = (i % 2) * 8 + i / 2;
                pin(&[core % 16, core % 16 + 16]);
                let mut seen = 0;
                loop {
                    let (mut spins, mut since) = (0u32, Instant::now());
                    while sh.epoch.load(Acquire) == seen {
                        std::hint::spin_loop();
                        spins += 1;
                        if spins % 4096 == 0 && since.elapsed().as_millis() > 3 {
                            sh.asleep[i - 1].store(true, SeqCst);
                            while sh.epoch.load(SeqCst) == seen { std::thread::park() }
                            sh.asleep[i - 1].store(false, SeqCst);
                            since = Instant::now();
                        }
                    }
                    seen = seen.wrapping_add(1);
                    sh.work();
                    sh.left.fetch_sub(1, Release);
                }
            }).unwrap().thread().clone()
        }).collect();
        Pool { sh, threads }
    }
    /// Runs f(0..count) over the pool and returns when all calls are done.
    pub fn run(&self, count: usize, f: &(dyn Fn(usize) + Sync)) {
        if count == 0 { return }
        let s = &self.sh;
        // the borrow ends before this function returns: every worker decrements `left` first
        unsafe { *s.task.get() = Some(std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), Task>(f)) };
        s.count.store(count, Relaxed);
        s.next.store(0, Relaxed);
        s.left.store(self.threads.len(), Relaxed);
        s.epoch.fetch_add(1, SeqCst);
        for (t, a) in self.threads.iter().zip(&s.asleep) { if a.load(SeqCst) { t.unpark() } }
        s.work();
        while s.left.load(Acquire) != 0 { std::hint::spin_loop() }
    }
}
impl Shared {
    fn work(&self) {
        let f = unsafe { &*(*self.task.get()).unwrap() };
        let n = self.count.load(Relaxed);
        loop { let i = self.next.fetch_add(1, Relaxed); if i >= n { return } f(i) }
    }
}

/// Vectors quantised to i8 per block of 256, with the sums the Q4_K minimums need.
#[derive(Default)]
pub struct Quant { n: usize, q: Vec<__m512i>, scale: Vec<f32>, sums: Vec<i16> }
impl Quant {
    pub fn resize(&mut self, rows: usize, n: usize) {
        self.n = n;
        if self.q.len() < rows * n / 64 { self.q.resize(rows * n / 64, unsafe { _mm512_setzero_si512() }) }
        if self.scale.len() < rows * n / 256 { self.scale.resize(rows * n / 256, 0.0); self.sums.resize(rows * n / 32, 0) }
    }
    /// Safe to call from several threads on distinct rows.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn set(&self, row: usize, x: *const f32) { unsafe {
        for b in 0..self.n / 256 {
            let x = x.add(b * 256);
            let mut m = _mm512_setzero_ps();
            for i in 0..16 { m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_loadu_ps(x.add(i * 16)))) }
            let m = _mm512_reduce_max_ps(m);
            let k = row * self.n / 256 + b;
            *(self.scale.as_ptr() as *mut f32).add(k) = m / 127.0;
            let inv = _mm512_set1_ps(if m > 0.0 { 127.0 / m } else { 0.0 });
            let q = (self.q.as_ptr() as *mut i8).add(k * 256);
            for i in 0..16 { _mm_storeu_si128(q.add(i * 16) as _, _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x.add(i * 16)), inv)))) }
            for i in 0..8 {
                let v = _mm256_loadu_si256(q.add(i * 32) as _);
                let s = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_set1_epi8(1), v);
                let s = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
                let s = _mm_hadd_epi32(s, s);
                *(self.sums.as_ptr() as *mut i16).add(k * 8 + i) = (_mm_cvtsi128_si32(s) + _mm_extract_epi32(s, 1)) as i16;
            }
        }
    } }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma")]
unsafe fn dot<const G: usize>(w: *const u8, x: &Quant, rows: [usize; G]) -> [f32; G] { unsafe {
    let nsb = x.n / 256;
    let mut acc = [_mm512_setzero_ps(); G];
    let mut mac = [_mm_setzero_ps(); G];
    let low = _mm512_set1_epi8(15);
    for sb in 0..nsb {
        let p = w.add(sb * 144);
        _mm_prefetch(p.add(1152) as _, _MM_HINT_T0);
        _mm_prefetch(p.add(1216) as _, _MM_HINT_T0);
        let u = std::ptr::read_unaligned(p as *const [u32; 4]);
        let ds = _mm_cvtph_ps(_mm_cvtsi32_si128(u[0] as i32));
        let (d, dm) = (_mm_cvtss_f32(ds), _mm_cvtss_f32(_mm_movehdup_ps(ds)));
        let sc = _mm_set_epi32(0, 0, ((u[3] & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4)) as i32, (u[1] & 0x3f3f3f3f) as i32);
        let mn = _mm_set_epi32(0, 0, (((u[3] >> 4) & 0x0f0f0f0f) | (((u[2] >> 6) & 0x03030303) << 4)) as i32, (u[2] & 0x3f3f3f3f) as i32);
        let mn = _mm_cvtepu8_epi16(mn);
        let sc = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(sc, sc)); // s0 s0 s1 s1 ... : pairs, spread below
        let q: [__m512i; 4] = std::array::from_fn(|j| {
            let v = _mm256_loadu_si256(p.add(16 + j * 32) as _);
            _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(v), _mm256_srli_epi16(v, 4), 1), low)
        });
        let s: [__m512i; 4] = std::array::from_fn(|j| {
            let j = 4 * j as i32;
            _mm512_permutexvar_epi32(_mm512_set_epi32(j + 2, j + 2, j + 2, j + 2, j + 2, j + 2, j + 2, j + 2, j, j, j, j, j, j, j, j), sc)
        });
        for g in 0..G {
            let k = rows[g] * nsb + sb;
            let xq = x.q.as_ptr().add(k * 4);
            let mut a = _mm512_setzero_si512();
            for j in 0..4 { a = _mm512_add_epi32(a, _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), q[j], *xq.add(j)), s[j])) }
            let f = *x.scale.as_ptr().add(k);
            acc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a), _mm512_set1_ps(d * f), acc[g]);
            let m = _mm_madd_epi16(mn, _mm_loadu_si128(x.sums.as_ptr().add(k * 8) as _));
            mac[g] = _mm_fmadd_ps(_mm_cvtepi32_ps(m), _mm_set1_ps(dm * f), mac[g]);
        }
    }
    std::array::from_fn(|g| {
        let m = _mm_hadd_ps(mac[g], mac[g]);
        _mm512_reduce_add_ps(acc[g]) - _mm_cvtss_f32(_mm_hadd_ps(m, m))
    })
} }
unsafe fn dots(w: *const u8, x: &Quant, r0: usize, out: &mut [f32]) { unsafe {
    let (n, mut i) = (out.len(), 0);
    while i + 4 <= n { out[i..i + 4].copy_from_slice(&dot::<4>(w, x, std::array::from_fn(|g| r0 + i + g))); i += 4 }
    match n - i {
        3 => out[i..].copy_from_slice(&dot::<3>(w, x, std::array::from_fn(|g| r0 + i + g))),
        2 => out[i..].copy_from_slice(&dot::<2>(w, x, std::array::from_fn(|g| r0 + i + g))),
        1 => out[i..].copy_from_slice(&dot::<1>(w, x, [r0 + i])),
        _ => {}
    }
} }

/// One expert and the rows of `Moe::toks` it applies to.
pub struct Job { pub w: *const u8, pub first: usize, pub n: usize }
unsafe impl Sync for Job {}
unsafe impl Send for Job {}
#[derive(Clone, Copy)]
struct Raw(*mut f32);
unsafe impl Sync for Raw {}
unsafe impl Send for Raw {}
impl Raw { unsafe fn at(self, i: usize) -> *mut f32 { unsafe { self.0.add(i) } } }

#[derive(Default)]
pub struct Moe { pub jobs: Vec<Job>, pub toks: Vec<(u32, f32)>, xq: Quant, h: Vec<f32>, hq: Quant, left: Vec<AtomicU32> }
impl Moe {
    pub fn clear(&mut self) { self.jobs.clear(); self.toks.clear() }
    /// out[tok] += p * expert(x[tok]) for every job. x and out have 2048 columns; the first `nt` rows of out are cleared.
    pub fn run(&mut self, pool: &Pool, x: &[f32], out: &mut [f32], nt: usize) {
        let (jobs, toks) = (&self.jobs, &self.toks);
        self.xq.resize(toks.len(), 2048);
        self.hq.resize(toks.len(), 512);
        if self.h.len() < toks.len() * 512 { self.h.resize(toks.len() * 512, 0.0) }
        self.left.clear();
        self.left.extend(jobs.iter().map(|_| AtomicU32::new(8)));
        assert!(x.len() >= nt * 2048 && out.len() >= nt * 2048);
        let (h, o, xq, hq, left) = (Raw(self.h.as_mut_ptr()), Raw(out.as_mut_ptr()), &self.xq, &self.hq, &self.left);
        // rows are laid out per job, so a job reads one contiguous run of quantised inputs
        if toks.len() <= 32 { for (i, t) in toks.iter().enumerate() { unsafe { xq.set(i, x[t.0 as usize * 2048..].as_ptr()) } } }
        else { pool.run(toks.len().div_ceil(16), &|c| for i in c * 16..(c * 16 + 16).min(toks.len()) { unsafe { xq.set(i, x[toks[i].0 as usize * 2048..].as_ptr()) } }) }
        pool.run(jobs.len() * 8, &|i| unsafe {
            let (j, c) = (&jobs[i / 8], i % 8);
            let (mut g, mut u) = ([0f32; 64], [0f32; 64]);
            for lo in (0..j.n).step_by(64) {
                let n = (j.n - lo).min(64);
                for r in c * 64..c * 64 + 64 {
                    dots(j.w.add(r * 1152), xq, j.first + lo, &mut g[..n]);
                    dots(j.w.add(MAT + r * 1152), xq, j.first + lo, &mut u[..n]);
                    for t in 0..n { *h.at((j.first + lo + t) * 512 + r) = g[t] / (1.0 + (-g[t]).exp()) * u[t] }
                }
            }
            if left[i / 8].fetch_sub(1, AcqRel) == 1 { for t in j.first..j.first + j.n { hq.set(t, h.at(t * 512)) } }
        });
        pool.run(32, &|c| unsafe {
            for t in 0..nt { std::ptr::write_bytes(o.at(t * 2048 + c * 64), 0, 64) }
            let mut y = [0f32; 64];
            for j in jobs { for lo in (0..j.n).step_by(64) {
                let n = (j.n - lo).min(64);
                for r in c * 64..c * 64 + 64 {
                    dots(j.w.add(2 * MAT + r * 288), hq, j.first + lo, &mut y[..n]);
                    for (t, y) in y[..n].iter().enumerate() { let (tok, p) = toks[j.first + lo + t]; *o.at(tok as usize * 2048 + r) += p * y }
                }
            } }
        });
    }
}

/// Reference dequantiser.
#[cfg(test)]
fn dequant_q4k(b: &[u8]) -> Vec<f32> {
    let f16 = |a: u8, b: u8| unsafe { _mm_cvtss_f32(half(u16::from_le_bytes([a, b]))) };
    #[target_feature(enable = "f16c")]
    unsafe fn half(v: u16) -> __m128 { _mm_cvtph_ps(_mm_cvtsi32_si128(v as i32)) }
    b.chunks_exact(144).flat_map(|s| {
        let (d, dm, k) = (f16(s[0], s[1]), f16(s[2], s[3]), &s[4..16]);
        (0..256).map(move |i| {
            let b = i / 32;
            let (sc, mn) = if b < 4 { (k[b] & 63, k[4 + b] & 63) } else { ((k[4 + b] & 15) | (k[b - 4] >> 6 << 4), (k[4 + b] >> 4) | (k[b] >> 6 << 4)) };
            let q = s[16 + i / 64 * 32 + i % 32] >> (if i % 64 >= 32 { 4 } else { 0 }) & 15;
            d * sc as f32 * q as f32 - dm * mn as f32
        }).collect::<Vec<_>>()
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn moe_matches_reference() {
        let mut s = 1u64;
        let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        let mut w: Vec<u8> = (0..EXPERT).map(|_| rnd() as u8).collect();
        for b in w.chunks_exact_mut(144) { b[..4].copy_from_slice(&[0x10, 0x10, 0x00, 0x18]) }
        let x: Vec<f32> = (0..7 * 2048).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
        let pool = Pool::new(4);
        let mut m = Moe::default();
        for (first, n) in [(0, 7), (7, 2)] { m.jobs.push(Job { w: w.as_ptr(), first, n }) }
        for t in 0..7 { m.toks.push((t, 0.5)) }
        m.toks.extend([(1, 0.25), (4, 1.0)]);
        let mut out = vec![9.0; 7 * 2048];
        m.run(&pool, &x, &mut out, 7);
        let f = dequant_q4k(&w);
        // the i8 inputs alone cost about 2% on random data, mostly through the long tail of h
        for t in 0..7 {
            let p = 0.5 + match t { 1 => 0.25, 4 => 1.0, _ => 0.0 };
            let mv = |m: &[f32], x: &[f32]| -> Vec<f32> { m.chunks_exact(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum()).collect() };
            let xt = &x[t * 2048..][..2048];
            let (g, u) = (mv(&f[..1 << 20], xt), mv(&f[1 << 20..2 << 20], xt));
            let h: Vec<f32> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            let y = mv(&f[2 << 20..], &h);
            let (e, n) = y.iter().zip(&out[t * 2048..]).fold((0.0, 0.0), |a, (y, o)| (a.0 + (y * p - o).powi(2), a.1 + (y * p).powi(2)));
            assert!((e / n).sqrt() < 0.04, "token {t}: relative error {}", (e / n).sqrt());
        }
    }
}
