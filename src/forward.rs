//! Sequence-level operations of the engine: running batches, rollback, checkpoints, cache maintenance.
use super::*;

/// Growth of a new use's weight per round: an expert's past uses lose half their value in 13 rounds.
const DECAY: f32 = 1.053;

impl Engine {
    // ------------------------------------------------------------ arena
    fn assign(&mut self, slot: usize, id: Option<u16>) {
        if let Some(o) = self.slots[slot] { self.slot_of[o as usize] = NONE }
        self.slots[slot] = id;
        if let Some(i) = id {
            self.slot_of[i as usize] = slot as u32;
            let src = unsafe { std::slice::from_raw_parts(self.experts.add(i as usize * EXPERT), EXPERT) };
            self.gpu.upload(self.gpu.copy, self.slot_ptr(slot), src);
        }
    }
    /// The slots experts may use.
    fn live(&self) -> std::ops::Range<usize> { self.borrowed..self.slots.len() - self.kv_chunks * CHUNK_SLOTS }
    /// Makes later kernels wait for the uploads issued so far.
    fn fence(&self) { let e = self.up[0]; self.gpu.record(e, self.gpu.copy); self.gpu.wait_on(self.gpu.main, e) }
    /// Loads the best absent experts into the empty slots.
    pub(super) fn fill_cache(&mut self) {
        self.settle();
        let free: Vec<usize> = self.live().filter(|&s| self.slots[s].is_none()).collect();
        if free.is_empty() { return }
        let mut c: Vec<u16> = (0..self.slot_of.len() as u16).filter(|&i| self.slot_of[i as usize] == NONE).collect();
        // before any statistics, spread the slots evenly over the layers
        c.sort_by(|&a, &b| self.score[b as usize].total_cmp(&self.score[a as usize]).then((a % 256, a).cmp(&(b % 256, b))));
        for (s, id) in free.into_iter().zip(c) { self.assign(s, Some(id)) }
        self.fence();
    }
    /// Exchanges experts the CPU just had to run for less used ones. Routing is strongly correlated from one round to the
    /// next, so scores decay fast. The uploads run in the background: an expert counts as cached once it has arrived.
    fn promote(&mut self) {
        self.gain *= DECAY; // same as decaying every score
        if self.gain > 1e12 { for s in &mut self.score { *s /= self.gain } self.gain = 1.0 }
        let mut m = std::mem::take(&mut self.missed);
        self.land();
        let room = self.cfg.swap.min(MAX_SWAP).saturating_sub(self.inflight.len());
        if m.is_empty() || room == 0 { return }
        m.sort_unstable();
        m.dedup();
        m.retain(|&i| self.slot_of[i as usize] == NONE && !self.inflight.iter().any(|x| x.0 == i));
        m.sort_by(|&a, &b| self.score[b as usize].total_cmp(&self.score[a as usize]));
        m.truncate(room);
        // experts in flight are the best of the previous round: their slots are not candidates
        let mut busy = vec![false; self.slots.len()];
        for x in &self.inflight { busy[x.1 as usize] = true }
        let sc = |s: usize| self.slots[s].map_or(-1.0, |i| self.score[i as usize]);
        let mut worst: Vec<(f32, usize)> = self.live().filter(|&s| !busy[s]).map(|s| (sc(s), s)).collect();
        let k = m.len().min(worst.len());
        if k == 0 { return }
        worst.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
        worst.truncate(k);
        worst.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (id, (v, slot)) in m.into_iter().zip(worst) {
            if self.score[id as usize] <= v { break }
            // the GPU is done with the last batch, and the draft layer does not read the arena's experts
            self.assign(slot, Some(id));
            self.slot_of[id as usize] = NONE;
            let e = self.sent.pop().unwrap();
            self.gpu.record(e, self.gpu.copy);
            self.inflight.push_back((id, slot as u32, e));
        }
    }
    /// Puts the uploads that have finished into service.
    pub(super) fn land(&mut self) {
        while let Some(&(id, slot, e)) = self.inflight.front() {
            if !self.gpu.done(e) { return }
            self.slot_of[id as usize] = slot;
            self.sent.push(e);
            self.inflight.pop_front();
        }
    }
    /// Waits for all of them. Needed before slots change hands for another reason.
    fn settle(&mut self) { if !self.inflight.is_empty() { self.gpu.sync(self.gpu.copy); self.land() } }
    pub fn save_scores(&self, p: &Path) {
        let b: Vec<u8> = self.score.iter().flat_map(|s| (s / self.gain).to_le_bytes()).collect();
        let tmp = p.with_extension("tmp");
        if std::fs::write(&tmp, b).and_then(|_| std::fs::rename(&tmp, p)).is_err() { eprintln!("warning: cannot write {}", p.display()) }
    }
    pub fn load_scores(&mut self, p: &Path) {
        let Ok(b) = std::fs::read(p) else { return };
        if b.len() != self.score.len() * 4 { return }
        for (s, c) in self.score.iter_mut().zip(b.chunks_exact(4)) { *s = f32::from_le_bytes(c.try_into().unwrap()).clamp(0.0, 1e6) }
        self.settle();
        for s in self.live() { if let Some(o) = self.slots[s].take() { self.slot_of[o as usize] = NONE } }
        self.gpu.sync(self.gpu.copy);
        self.fill_cache();
    }
    /// Gives the first slots to scratch of `bytes`. The GPU must be idle.
    pub fn borrow_arena(&mut self, bytes: usize) -> Ptr {
        self.settle();
        let n = bytes.div_ceil(EXPERT);
        assert!(n <= self.slots.len() - self.kv_chunks * CHUNK_SLOTS, "arena exhausted");
        for s in self.borrowed..n { self.assign(s, None) }
        self.borrowed = self.borrowed.max(n);
        self.arena
    }
    pub fn return_arena(&mut self) {
        if self.borrowed == 0 { return }
        self.gpu.sync(self.gpu.main);
        self.gpu.sync(self.gpu.copy);
        self.borrowed = 0;
        self.big = Scratch::default();
        self.fill_cache();
    }
    fn grow_kv(&mut self, cells: usize) {
        if self.kv_chunks * CHUNK >= cells { return }
        self.settle();
        while self.kv_chunks * CHUNK < cells {
            let top = self.slots.len() - self.kv_chunks * CHUNK_SLOTS;
            assert!(top - CHUNK_SLOTS >= self.borrowed, "no VRAM left for the KV cache");
            for s in top - CHUNK_SLOTS..top { self.assign(s, None) }
            self.h_tab[self.kv_chunks] = self.slot_ptr(top - CHUNK_SLOTS);
            if self.poison { self.gpu.fill(self.slot_ptr(top - CHUNK_SLOTS), 0xff, CHUNK_SLOTS * EXPERT) }
            self.kv_chunks += 1;
        }
        self.gpu.upload(self.gpu.main, self.kv_tab, &self.h_tab[..self.kv_chunks]);
    }
    fn shrink_kv(&mut self, cells: usize) { self.kv_chunks = self.kv_chunks.min(cells.div_ceil(CHUNK)) }

    // ------------------------------------------------------------ inputs
    fn embed(&self, toks: &[Tok], out: *mut f32) {
        let out = out as usize; // rows are written by one thread each
        let one = |i: usize| {
            let o = unsafe { std::slice::from_raw_parts_mut((out as *mut f32).add(i * D), D) };
            if let Some((v, r)) = &toks[i].emb { o.copy_from_slice(&v[r * D..(r + 1) * D]); return }
            let id = toks[i].id() as usize;
            for (b, o) in self.embd[id * D / 32 * 34..(id + 1) * D / 32 * 34].chunks_exact(34).zip(o.chunks_exact_mut(32)) {
                let d = half([b[0], b[1]]);
                for (x, o) in b[2..].iter().zip(o) { *o = *x as i8 as f32 * d }
            }
        };
        if toks.len() < 64 { (0..toks.len()).for_each(one) } else { self.pool.run(toks.len(), &one) }
    }
    /// Rows of the n-gram table for token i of `ids`; the two tokens before it are `ids[i-1]`, `ids[i-2]`.
    fn ple_rows(&self, ids: &dyn Fn(isize) -> Option<u32>, i: isize) -> [u64; 16] {
        let mut c = [ids(i).unwrap() as u64, EOS_PLE, EOS_PLE];
        for s in 1..3 { match ids(i - s as isize) { Some(t) if t as u64 != EOS_PLE => c[s] = t as u64, _ => break } }
        let m = &self.ple_mul;
        let two = c[0].wrapping_mul(m[0]) ^ c[1].wrapping_mul(m[1]);
        let three = two ^ c[2].wrapping_mul(m[2]);
        std::array::from_fn(|h| (if h < 8 { two } else { three }) % self.ple_mod[h] + self.ple_off[h])
    }
    /// Starts reading the table pages the tokens need, without waiting.
    pub fn prefetch(&self, toks: &[Tok]) {
        let back = self.keys.len() as isize;
        let id = |i: isize| if i >= 0 { Some(toks[i as usize].id()) } else if back + i >= 0 { Some(key_id(self.keys[(back + i) as usize])) } else { None };
        let go = |i: usize| for r in self.ple_rows(&id, i as isize) {
            let a = self.ple_map.as_ptr() as usize + r as usize * 72;
            unsafe { libc::madvise((a / 4096 * 4096) as _, a % 4096 + 72, libc::MADV_WILLNEED) };
        };
        if toks.len() <= SMALL { (0..toks.len()).for_each(go) } else { self.pool.run(toks.len(), &go) }
    }
    fn ple_embed(&self, toks: &[Tok], out: *mut f32) {
        let (out, map) = (out as usize, self.ple_map.as_ptr() as usize);
        const T: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
        let back = self.keys.len() as isize;
        let id = |i: isize| if i >= 0 { Some(toks[i as usize].id()) } else if back + i >= 0 { Some(key_id(self.keys[(back + i) as usize])) } else { None };
        let one = |i: usize| for (h, r) in self.ple_rows(&id, i as isize).into_iter().enumerate() {
            let b = unsafe { std::slice::from_raw_parts((map as *const u8).add(r as usize * 72), 72) };
            let o = unsafe { std::slice::from_raw_parts_mut((out as *mut f32).add(i * D + h * 128), 128) };
            for (b, o) in b.chunks_exact(18).zip(o.chunks_exact_mut(32)) {
                let d = half([b[0], b[1]]);
                for k in 0..16 { o[k] = T[(b[2 + k] & 15) as usize] as f32 * d; o[k + 16] = T[(b[2 + k] >> 4) as usize] as f32 * d }
            }
        };
        self.pool.run(toks.len(), &one);
    }

    // ------------------------------------------------------------ forward pass
    /// Runs `toks` after the current sequence. With `keep` (at most SMALL tokens) the batch stays revocable until the
    /// next call: `commit(n)` keeps its first n tokens. Otherwise everything is committed.
    /// Logits go to `h_logits`, row 0 for `Last`, one row per token for `All`.
    pub fn forward(&mut self, toks: &[Tok], keep: bool, want: Want) -> Result<()> {
        let (t, c0) = (toks.len(), self.keys.len());
        ensure!(t > 0 && t <= self.cfg.batch && c0 + t <= self.cfg.ctx, "the context is full");
        assert!(!keep || t <= SMALL);
        self.sync(); // the host buffers below may still be read by the previous batch
        if t > SMALL && self.big.t < t {
            self.gpu.sync(self.gpu.main);
            self.gpu.sync(self.gpu.copy);
            let n = Scratch::new(0, t).end as usize;
            let p = self.borrow_arena(n);
            self.big = Scratch::new(p, t);
        }
        self.grow_kv(c0 + t);
        let s = if t > SMALL { self.big } else { self.small };
        self.embed(toks, self.h_emb.as_ptr() as *mut f32);
        for (i, x) in toks.iter().enumerate() { self.h_pos[i * 3..i * 3 + 3].copy_from_slice(&x.pos) }
        self.prefetch(toks);
        self.send(s.emb, &self.h_emb[..t * D]);
        self.send(s.pos, &self.h_pos[..t * 3]);
        let g = &self.gpu;
        g.run("hc_init", (t, 1), 256, args![s.emb, s.res]);
        let inj = s.mid + 256 * F;
        let (mut add, mut cpu) = (0u64, false);
        for l in 0..LAYERS {
            if l == 1 {
                let t0 = Instant::now();
                let p = unsafe { (self.h_emb.as_ptr() as *mut f32).add(self.cfg.batch * D) };
                self.ple_embed(toks, p);
                self.stats.t_ple += t0.elapsed().as_secs_f64();
                self.combine(&s, t, add, cpu, inj, 0);
                add = 0;
                let (g, p) = (&self.gpu, &self.ple);
                self.send(s.emb, &self.h_emb[self.cfg.batch * D..][..t * D]);
                self.mm(&s, &p.kv, s.emb, D, s.proj, 10240, t, 1.0, 0);
                let old = p.hist[self.tog] + (self.rep * HC) as u64 * F;
                g.run("ple_gate", (t * 4, 1), 256, args![s.proj, s.res, p.nk, p.nq, p.nc, s.proj2, s.gate]);
                g.run("ple_conv", (t, 1), 256, args![old, s.gate, s.proj2, p.conv, s.res]);
                g.run("hist_keep", (if keep { 9 + t } else { 9 }, 8), 256, args![old, s.gate, HC, 9, if keep { 0 } else { t }, p.hist[1 - self.tog]]);
            }
            self.combine(&s, t, add, cpu, inj, self.layers[l].hc.norm);
            let y = &self.layers[l];
            self.hc_mix(&s, &y.hc, s.xn, t);
            match &y.mix { Mixer::Gdn(x) => self.gdn(&s, x, t, keep), Mixer::Qsa(x) => self.qsa(&s, x, t, c0, 0) }
            self.combine(&s, t, s.out, false, inj, y.ffn.hc.norm);
            self.hc_mix(&s, &y.ffn.hc, s.xn, t);
            cpu = self.ffn(&s, l, t);
            add = s.out;
        }
        self.combine(&s, t, add, cpu, inj, self.head.norm);
        let g = &self.gpu;
        if want != Want::None {
            let (i, n) = if want == Want::Last { (t - 1, 1) } else { (0, t) };
            assert!(n <= SMALL);
            self.hc_mix(&s, &self.head, s.xn + (i * HC) as u64 * F, n);
            self.mm(&s, &self.out, s.mixed, D, self.logits, VOCAB, n, 1.0, 0);
            g.download(g.main, &mut self.h_logits[..n * VOCAB], self.logits);
        }
        self.tog = 1 - self.tog;
        self.rep = 0;
        self.last_t = if keep { t } else { 0 };
        self.keys.extend(toks.iter().map(|x| x.key));
        self.next_pos = toks[t - 1].pos.iter().max().unwrap() + 1;
        Ok(())
    }
    /// Adds the block output to the residual, then normalises it for the next mixer (gamma = 0: not needed).
    fn combine(&self, s: &Scratch, t: usize, add: Ptr, cpu: bool, inj: Ptr, gamma: Ptr) {
        let g = &self.gpu;
        let host = if cpu { self.send(s.out2, &self.h_out[..t * D]); s.out2 } else { 0 };
        g.run("hc_norm", (t * 4, 1), 256, args![s.res, add, host, inj, 260, gamma, s.xn, (gamma != 0) as i32]);
    }
    /// Draft layer on tokens that start at cell c0. `hs` holds the trunk residuals: token i is paired with the residual
    /// of token i-1, the first one with `h0`. With `logits`, predicts what follows the last token into row 0.
    fn draft_layer(&mut self, s: &Scratch, t: usize, c0: usize, h0: Ptr, hs: Ptr, logits: bool) {
        let (g, m) = (&self.gpu, &self.mtp);
        let Mixer::Qsa(q) = &m.layer.mix else { unreachable!() };
        g.run("mtp_in", (t, 1), 256, args![s.emb, h0, hs, m.en, m.hn, s.xn]); // fills xn and gate
        let res = if t <= SMALL { m.res } else { s.proj };
        self.mm(s, &m.eh, s.xn, 2 * D, res, D, 4 * t, 1.0, 0);
        g.run("hc_norm", (t * 4, 1), 256, args![res, 0u64, 0u64, 0u64, 260, m.layer.hc.norm, s.xn, 1]);
        self.hc_mix(s, &m.layer.hc, s.xn, t);
        self.qsa(s, q, t, c0, if logits { t - 1 } else { t });
        if !logits { return }
        let (row, inj) = ((t - 1) as u64 * F, s.mid + 256 * F);
        let res = res + row * HC as u64;
        g.run("hc_norm", (4, 1), 256, args![res, s.out, 0u64, inj + row * 260, 260, m.layer.ffn.hc.norm, s.xn, 1]);
        self.hc_mix(s, &m.layer.ffn.hc, s.xn, 1);
        self.ffn(s, LAYERS, 1);
        let (g, m) = (&self.gpu, &self.mtp);
        g.run("hc_norm", (4, 1), 256, args![res, s.out, 0u64, inj, 260, m.head.norm, s.xn, 1]);
        self.hc_mix(s, &m.head, s.xn, 1);
        self.mm(s, &m.out, s.mixed, D, self.logits, VOCAB, 1, 1.0, 0);
        g.download(g.main, &mut self.h_draft[..DRAFT_IDS], self.logits);
        g.download(g.main, &mut self.h_draft[DRAFT_TAIL..], self.logits + DRAFT_IDS as u64 * F);
        g.sync(g.main);
    }
    /// After a prompt batch: fills the draft layer's cache and keeps the last residual.
    fn draft_catch_up(&mut self, t: usize) {
        let s = if t > SMALL { self.big } else { self.small };
        let c0 = self.keys.len() - t;
        let g = &self.gpu;
        g.upload(g.main, s.emb, &self.h_emb[..t * D]);
        self.draft_layer(&s, t, c0, self.hprev, s.res, false);
        self.gpu.copy(self.hprev, s.res + ((t - 1) * HC) as u64 * F, HC * 4);
    }
    /// Drafts up to `max` tokens that follow `next` (sampled, not run yet). `kept` are the tokens accepted by the last
    /// verification, whose residuals are still in the small scratch. `pick` turns logits into a token, or stops.
    pub fn draft(&mut self, kept: &[Tok], next: Tok, max: usize, pick: &mut dyn FnMut(&mut [f32]) -> Option<u32>) -> Vec<u32> {
        let s = self.small;
        let mut out = vec![];
        let n = self.keys.len();
        if n + max + 1 >= self.cfg.ctx || max == 0 { return out }
        self.grow_kv(n + max + 1);
        // the cells of the accepted tokens are rewritten from their true residuals, then `next` follows
        let mut toks = kept.to_vec();
        toks.push(next.clone());
        let mut ahead = vec![next.clone()];
        self.prefetch(&ahead);
        let mut c0 = n - kept.len();
        let mut pos = next.pos[0];
        let mut first = true;
        while out.len() < max {
            let t = toks.len();
            self.embed(&toks, self.h_emb.as_ptr() as *mut f32);
            for (i, x) in toks.iter().enumerate() { self.h_pos[i * 3..i * 3 + 3].copy_from_slice(&x.pos) }
            self.send(s.emb, &self.h_emb[..t * D]);
            self.send(s.pos, &self.h_pos[..t * 3]);
            if first {
                self.draft_layer(&s, t, c0, self.hprev, s.res, true);
                // residual of the last accepted token: the start of the next round
                if !kept.is_empty() { self.gpu.copy(self.hprev, s.res + ((kept.len() - 1) * HC) as u64 * F, HC * 4) }
                self.gpu.copy(self.mtp.res, self.mtp.res + ((t - 1) * HC) as u64 * F, HC * 4);
            } else {
                // the residual of the previous draft step sits in mtp.res row 0; move it out of the way first
                self.gpu.copy(s.res, self.mtp.res, HC * 4);
                self.draft_layer(&s, 1, c0, s.res, s.res, true);
            }
            first = false;
            let Some(id) = pick(&mut self.h_draft[..]) else { break };
            out.push(id);
            c0 += t;
            pos += 1;
            toks = vec![Tok { key: id as u64, pos: [pos; 3], emb: None }];
            // the verification needs its n-gram rows soon: start reading them from disk
            ahead.push(toks[0].clone());
            self.prefetch(&ahead);
        }
        out
    }
    /// End of an answer: brings the draft layer up to date with the tokens of the last round, as `draft` would have done.
    /// Without this its last cells hold whatever was in memory, and a later turn that attends to them drafts nonsense.
    pub fn finish(&mut self, kept: &[Tok]) {
        if kept.is_empty() { return }
        self.sync();
        let (s, t) = (self.small, kept.len());
        self.embed(kept, self.h_emb.as_ptr() as *mut f32);
        for (i, x) in kept.iter().enumerate() { self.h_pos[i * 3..i * 3 + 3].copy_from_slice(&x.pos) }
        self.send(s.emb, &self.h_emb[..t * D]);
        self.send(s.pos, &self.h_pos[..t * 3]);
        self.draft_layer(&s, t, self.keys.len() - t, self.hprev, s.res, false);
        self.set_residual(t - 1);
        self.sync();
    }
    /// Keeps the first n tokens of the last revocable batch.
    pub fn commit(&mut self, n: usize) {
        assert!(n <= self.last_t);
        self.keys.truncate(self.keys.len() - self.last_t + n);
        self.rep = n;
        self.last_t = 0;
        self.promote();
    }
    /// Stores the residual of row i of the last small batch as the draft layer's starting point.
    pub fn set_residual(&mut self, i: usize) { self.gpu.copy(self.hprev, self.small.res + (i * HC) as u64 * F, HC * 4) }
    pub fn sync(&self) { self.gpu.sync(self.gpu.main) }

    /// Runs prompt tokens in large batches. `stop` is polled between batches. Logits of the last token on success.
    pub fn prompt(&mut self, toks: &[Tok], marks: &[usize], stop: &dyn Fn() -> bool) -> Result<bool> {
        self.settle();
        self.prefetch(toks);
        let base = self.keys.len();
        let mut i = 0;
        while i < toks.len() {
            if stop() { self.return_arena(); return Ok(false) }
            // checkpoints fall on batch ends
            let lim = marks.iter().map(|m| m.saturating_sub(base)).filter(|&m| m > i).min().unwrap_or(toks.len());
            let n = (toks.len() - i).min(self.cfg.batch).min(lim - i);
            let last = i + n == toks.len();
            self.forward(&toks[i..i + n], false, if last { Want::Last } else { Want::None })?;
            self.draft_catch_up(n);
            i += n;
            self.gain *= 1.05;
            if marks.contains(&(base + i)) { self.checkpoint() }
        }
        self.sync();
        self.missed.clear();
        self.return_arena();
        Ok(true)
    }

    // ------------------------------------------------------------ checkpoints
    /// Applies pending tokens so that the recurrent state matches `keys`.
    fn flush(&mut self) {
        if self.rep == 0 { return }
        let s = self.small;
        for y in &self.layers { if let Mixer::Gdn(x) = &y.mix { self.gdn(&s, x, 0, true) } }
        let old = self.ple.hist[self.tog] + (self.rep * HC) as u64 * F;
        self.gpu.run("hist_keep", (9, 8), 256, args![old, old, HC, 9, 0, self.ple.hist[1 - self.tog]]);
        self.tog = 1 - self.tog;
        self.rep = 0;
    }
    /// The buffers of a checkpoint. The first `ring` parts are only valid with the KV cells they were saved with.
    fn state_parts(&self) -> Vec<(Ptr, usize)> {
        let mut v = vec![(self.hprev, HC * 4), (self.ple.hist[self.tog], 9 * HC * 4)];
        for y in self.layers.iter().chain([&self.mtp.layer]) {
            match &y.mix {
                Mixer::Gdn(g) => v.extend([(g.state, 32 * 128 * 128 * 4), (g.hist[self.tog], 3 * HC * 4)]),
                Mixer::Qsa(q) => v.extend([(q.ring, 64 * 128 * 4), (q.pos_ring, 64 * 12)]),
            }
        }
        v
    }
    pub fn checkpoint(&mut self) {
        let cells = self.keys.len();
        if cells == 0 || self.points.iter().any(|p| p.cells == cells) { return }
        self.flush();
        let parts = self.state_parts();
        let n = parts.iter().map(|p| p.1).sum();
        // keep the first (system prompt) and the most recent ones; the buffer of the dropped one is reused
        let mut data = if self.points.len() >= 4 { self.points.remove(1).data } else { self.gpu.pinned(n) };
        let mut o = 0;
        for (p, n) in parts { self.gpu.download(self.gpu.main, &mut data[o..o + n], p); o += n }
        self.sync();
        self.points.push(Checkpoint { cells, pos: self.next_pos, data });
        self.points.sort_by_key(|p| p.cells);
    }
    /// Cuts the sequence to at most `n` cells, at the closest state that can be restored. Returns the new length.
    pub fn rewind(&mut self, n: usize) -> usize {
        self.sync();
        if self.keys.len() <= n { return self.keys.len() }
        self.points.retain(|p| p.cells <= n);
        self.last_t = 0;
        self.rep = 0;
        let Some(i) = self.points.len().checked_sub(1) else {
            for (p, n) in self.state_parts() { self.gpu.zero(p, n) }
            self.keys.clear();
            self.next_pos = 0;
            self.shrink_kv(0);
            return 0;
        };
        self.restore(i);
        let c = self.points[i].cells;
        self.keys.truncate(c);
        self.shrink_kv(c);
        c
    }
    fn restore(&mut self, i: usize) {
        let mut o = 0;
        for (p, n) in self.state_parts() { self.gpu.upload(self.gpu.main, p, &self.points[i].data[o..o + n]); o += n }
        self.sync();
        self.next_pos = self.points[i].pos;
        self.rep = 0;
    }
    /// Reuses as much as possible of the live or a parked sequence for `toks`; returns the number of cells kept.
    pub fn reuse(&mut self, toks: &[Tok]) -> usize {
        self.sync();
        let lcp = |k: &[u64]| k.iter().zip(toks).take_while(|(a, b)| **a == b.key).count();
        // the last token must run again to give logits
        let max = toks.len().saturating_sub(1);
        let usable = |k: &[u64], pts: &[Checkpoint], live: bool| { let n = lcp(k).min(max); if live && n == k.len() { n } else { pts.iter().map(|p| p.cells).filter(|&c| c <= n).max().unwrap_or(0) } };
        let here = usable(&self.keys, &self.points, true);
        let best = self.parked.iter().enumerate().map(|(i, p)| (usable(&p.keys, &p.points, false), i)).max();
        if let Some((n, i)) = best && n > here + 256 {
            let p = self.parked.remove(i).unwrap();
            self.park();
            self.unpark(p);
        } else if self.keys.len() > here + 1024 && here < self.keys.len() / 2 { self.park() }
        let n = usable(&self.keys, &self.points, true);
        self.rewind(n)
    }
    /// Moves the live sequence to host memory, up to its last checkpoint.
    fn park(&mut self) {
        let Some(cells) = self.points.last().map(|p| p.cells) else { return };
        let g = &self.gpu;
        let ptrs = self.pool_ptrs();
        let per = cells / 4 * 256;
        let bytes = cells.div_ceil(CHUNK) * CHUNK_SLOTS * EXPERT + per * KV_LAYERS + self.points.iter().map(|p| p.data.len()).sum::<usize>();
        // pinned memory cannot be swapped: never take what the system needs
        if bytes > self.cfg.park || mem_available() < bytes + self.cfg.min_free { return }
        while self.parked.iter().map(|p| p.bytes).sum::<usize>() + bytes > self.cfg.park { self.parked.pop_front(); }
        let mut kv = vec![];
        for c in 0..cells.div_ceil(CHUNK) { let mut b = g.pinned(CHUNK_SLOTS * EXPERT); g.download(g.main, &mut b, self.h_tab[c]); kv.push(b) }
        let mut pools = g.pinned(per * KV_LAYERS);
        for (i, p) in ptrs.into_iter().enumerate() { g.download(g.main, &mut pools[i * per..(i + 1) * per], p) }
        g.sync(g.main);
        self.keys.truncate(cells);
        self.parked.push_back(Parked { keys: std::mem::take(&mut self.keys), kv, pools, points: std::mem::take(&mut self.points), bytes });
        self.next_pos = 0;
        self.rep = 0;
        self.last_t = 0;
        self.shrink_kv(0);
        for (p, n) in self.state_parts() { self.gpu.zero(p, n) }
    }
    fn unpark(&mut self, p: Parked) {
        self.shrink_kv(0);
        self.grow_kv(p.keys.len());
        let g = &self.gpu;
        for (c, b) in p.kv.iter().enumerate() { g.upload(g.main, self.h_tab[c], b) }
        let per = p.pools.len() / KV_LAYERS;
        for (i, d) in self.pool_ptrs().into_iter().enumerate() { g.upload(g.main, d, &p.pools[i * per..(i + 1) * per]) }
        g.sync(g.main);
        self.keys = p.keys;
        self.points = p.points;
        self.restore(self.points.len() - 1);
    }
    fn pool_ptrs(&self) -> Vec<Ptr> { self.layers.iter().chain([&self.mtp.layer]).filter_map(|y| if let Mixer::Qsa(q) = &y.mix { Some(q.pool) } else { None }).collect() }
}
fn key_id(k: u64) -> u32 { if k >> 63 == 1 { IMAGE_TOKEN } else { k as u32 } }
