//! Sampling, and the speculative generation loop.
use crate::engine::{Engine, SMALL, Tok, VOCAB, Want};
use anyhow::{Result, ensure};
use std::{collections::HashMap, time::Instant};

#[derive(Clone, Debug)]
pub struct Sampling { pub temp: f32, pub top_k: usize, pub top_p: f32, pub min_p: f32, pub freq: f32, pub pres: f32, pub repeat: f32, pub seed: Option<u64>, pub bias: Vec<(u32, f32)> }
/// The model card's defaults.
impl Default for Sampling { fn default() -> Self { Sampling { temp: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0, freq: 0.0, pres: 0.0, repeat: 1.0, seed: None, bias: vec![] } } }

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: Option<u64>) -> Rng { Rng(seed.unwrap_or_else(|| std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos() as u64).wrapping_mul(0x9e3779b97f4a7c15) | 1) }
    fn f(&mut self) -> f32 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0.wrapping_mul(0x2545f4914f6cdd1d) >> 40) as f32 / (1u64 << 24) as f32 }
}

/// The k largest logits, best first.
pub fn top(l: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut v: Vec<(u32, f32)> = Vec::with_capacity(2 * k + 64);
    let mut cut = f32::NEG_INFINITY;
    for (b, c) in l.chunks(64).enumerate() {
        if c.iter().fold(f32::NEG_INFINITY, |a, &x| if x > a { x } else { a }) <= cut { continue }
        for (i, &x) in c.iter().enumerate() { if x > cut { v.push(((b * 64 + i) as u32, x)) } }
        if v.len() >= 2 * k { v.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1)); v.truncate(k); cut = v[k - 1].1 }
    }
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(k);
    v
}
impl Sampling {
    /// The distribution to draw from, best first. Empty if the logits are NaN.
    fn dist(&self, l: &mut [f32], seen: &HashMap<u32, u32>) -> Vec<(u32, f32)> {
        for &(t, b) in &self.bias { if let Some(x) = l.get_mut(t as usize) { *x += b } }
        if self.freq != 0.0 || self.pres != 0.0 || self.repeat != 1.0 {
            for (&t, &n) in seen { let x = &mut l[t as usize]; *x -= self.freq * n as f32 + self.pres; *x = if *x > 0.0 { *x / self.repeat } else { *x * self.repeat } }
        }
        if self.temp <= 0.0 { return top(l, 1).iter().map(|x| (x.0, 1.0)).collect() }
        let mut v = top(l, if self.top_k == 0 { 1000 } else { self.top_k.min(1000) });
        if v.is_empty() { return v }
        let m = v[0].1;
        for x in &mut v { x.1 = ((x.1 - m) / self.temp).exp() }
        let norm = |v: &mut Vec<(u32, f32)>| { let s: f32 = v.iter().map(|x| x.1).sum(); for x in v { x.1 /= s } };
        norm(&mut v);
        let (mut acc, mut n) = (0.0, 0);
        while n < v.len() && (n == 0 || (acc < self.top_p && v[n].1 >= self.min_p * v[0].1)) { acc += v[n].1; n += 1 }
        v.truncate(n);
        norm(&mut v);
        v
    }
}
fn draw(d: &[(u32, f32)], r: &mut Rng) -> u32 { let mut u = r.f() * d.iter().map(|x| x.1).sum::<f32>(); for &(t, p) in d { u -= p; if u < 0.0 { return t } } d[0].0 }

#[derive(Default, Clone, Copy, Debug)]
pub struct Report { pub cached: usize, pub prompt: usize, pub prompt_s: f64, pub new: usize, pub new_s: f64, pub drafted: usize, pub accepted: usize, pub rounds: usize }
#[derive(Clone, Copy)]
pub struct Draft { pub max: usize, pub min_p: f32 }

/// Runs the prompt and generates until `emit` returns false or `max_new` tokens. `emit` also sees the end token.
#[allow(clippy::too_many_arguments)]
pub fn generate(e: &mut Engine, toks: &[Tok], marks: &[usize], sp: &Sampling, dr: Draft, max_new: usize, stop: &dyn Fn() -> bool, emit: &mut dyn FnMut(u32) -> bool) -> Result<Report> {
    let mut rep = Report::default();
    let t0 = Instant::now();
    let have = e.reuse(toks);
    rep.cached = have;
    rep.prompt = toks.len() - have;
    if !e.prompt(&toks[have..], marks, stop)? { return Ok(rep) }
    rep.prompt_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let (mut rng, mut seen) = (Rng::new(sp.seed), HashMap::new());
    let p = sp.dist(&mut e.h_logits[..VOCAB], &seen);
    ensure!(!p.is_empty(), "the model returned NaN");
    let mut x = draw(&p, &mut rng);
    let mut kept: Vec<Tok> = vec![];
    let room = e.cfg.ctx - e.keys.len();
    let max_new = max_new.min(room.saturating_sub(SMALL));
    while max_new > 0 {
        rep.new += 1;
        *seen.entry(x).or_insert(0) += 1;
        if !emit(x) || rep.new >= max_new || stop() { break }
        let tok = |e: &Engine, i: usize, id: u32| Tok { key: id as u64, pos: [e.next_pos + i as i32; 3], emb: None };
        // the draft layer proposes tokens, the full model checks them in one batch
        let mut qs: Vec<Vec<(u32, f32)>> = vec![];
        let next = tok(e, 0, x);
        let want = dr.max.min(max_new - rep.new);
        let mut sure = 1.0; // chance that everything drafted so far is accepted
        let d = e.draft(&kept, next.clone(), want, &mut |l| {
            // greedy requests still need a confidence: judge it at temperature 1
            let conf = if sp.temp <= 0.0 { Sampling::default().dist(l, &HashMap::new()).first().map_or(0.0, |x| x.1) } else { 1.0 };
            let q = sp.dist(l, &seen);
            if q.is_empty() { return None }
            sure *= conf * q[0].1;
            if sure < dr.min_p { return None }
            let t = draw(&q, &mut rng);
            qs.push(q);
            Some(t)
        });
        if want == 0 && !kept.is_empty() { e.set_residual(kept.len() - 1) }
        let mut batch = vec![next];
        for (i, &id) in d.iter().enumerate() { let t = tok(e, i + 1, id); batch.push(t) }
        let base = e.next_pos;
        e.forward(&batch, true, Want::All)?;
        e.sync();
        rep.rounds += 1;
        rep.drafted += d.len();
        let mut ok = 0;
        let mut go = true;
        loop {
            let p = sp.dist(&mut e.h_logits[ok * VOCAB..(ok + 1) * VOCAB], &seen);
            ensure!(!p.is_empty(), "the model returned NaN");
            if ok == d.len() { x = draw(&p, &mut rng); break }
            let of = |v: &[(u32, f32)], t| v.iter().find(|y| y.0 == t).map_or(0.0, |y| y.1);
            let (id, q) = (d[ok], &qs[ok]);
            if rng.f() * of(q, id) >= of(&p, id) {
                // rejected: draw from what the draft under-weighted, which keeps the output distribution exact
                let r: Vec<_> = p.iter().map(|&(t, v)| (t, (v - of(q, t)).max(0.0))).collect();
                x = draw(if r.iter().any(|y| y.1 > 0.0) { &r } else { &p }, &mut rng);
                break;
            }
            ok += 1;
            rep.accepted += 1;
            rep.new += 1;
            *seen.entry(id).or_insert(0) += 1;
            if !emit(id) || rep.new >= max_new { go = false; break }
        }
        // on a stop, the token that caused it is not part of the sequence
        let n = if go { ok + 1 } else { ok };
        batch.truncate(n);
        e.next_pos = base + n as i32;
        e.commit(n);
        kept = batch;
        if !go { break }
    }
    e.finish(&kept);
    rep.new_s = t1.elapsed().as_secs_f64();
    Ok(rep)
}
