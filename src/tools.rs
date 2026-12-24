//! Offline commands: `bench` and `verify`.
use crate::{Model, Opts, chat, engine::{Engine, Tok, VOCAB, Want}, sample::{self, Draft, Sampling}, vision::Image};
use anyhow::{Result, ensure};
use serde_json::Value;
use std::sync::Arc;

/// Gives every token its cache key and M-RoPE position; image cells take a grid of positions.
pub fn place(p: &chat::Prompt, emb: &mut dyn FnMut(&Arc<Image>) -> Result<Arc<Vec<f32>>>) -> Result<Vec<Tok>> {
    let (mut out, mut pos, mut im) = (Vec::with_capacity(p.tokens.len()), 0, p.images.iter().peekable());
    while out.len() < p.tokens.len() {
        if let Some((_, i)) = im.next_if(|x| x.0 == out.len()) {
            let (w, h) = i.grid();
            let e = emb(i)?;
            for k in 0..w * h { out.push(Tok { key: 1 << 63 | i.hash.wrapping_add(k as u64) >> 1, pos: [pos, pos + (k / w) as i32, pos + (k % w) as i32], emb: Some((e.clone(), k)) }) }
            pos += w.max(h) as i32;
        } else { out.push(Tok { key: p.tokens[out.len()] as u64, pos: [pos; 3], emb: None }); pos += 1 }
    }
    Ok(out)
}
fn plain(m: &Model, s: &str) -> Vec<Tok> {
    let mut t = vec![];
    m.tk.encode_special(s, &mut t);
    t.iter().enumerate().map(|(i, &t)| Tok { key: t as u64, pos: [i as i32; 3], emb: None }).collect()
}

fn report(e: &Engine) {
    let Some(p) = &e.gpu.prof else { return };
    let mut v: Vec<_> = p.borrow().iter().map(|(k, v)| (k.clone(), *v)).collect();
    v.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    for (k, (n, t)) in v.iter().take(40) { println!("{k:28} {n:7} calls {:8.1} ms {:7.1} us each", t * 1e3, t * 1e6 / *n as f64) }
}
pub fn bench(o: Opts) -> Result<()> {
    let m = Model::open(&o.model)?;
    let (dr, scores, sweep) = (o.draft, o.scores.clone(), o.sweep.clone());
    let (mut e, _) = m.engine(o)?;
    if !sweep.is_empty() {
        let texts = ["Write a Rust function that parses a CSV line with quotes, with tests. Be complete.", "Explique en détail le fonctionnement d'un cache processeur, en français."];
        let run = |e: &mut Engine, dr: Draft, n: usize| -> Result<(f64, usize, usize, usize)> {
            let mut a = (0.0, 0, 0, 0);
            for (i, t) in texts.iter().enumerate() {
                let p = chat::render(&serde_json::json!({"messages": [{"role": "user", "content": t}]}), &m.tk, &m.ids, &Default::default(), &mut |_| unreachable!())?;
                e.rewind(0);
                let r = sample::generate(e, &place(&p, &mut |_| unreachable!())?, &[], &Sampling { seed: Some(7 + i as u64), ..Default::default() }, dr, n, &|| false, &mut |t| t != m.ids.im_end)?;
                a = (a.0 + r.new_s, a.1 + r.new, a.2 + r.rounds, a.3 + r.accepted);
            }
            Ok(a)
        };
        run(&mut e, dr, 200)?; // warms the expert cache up
        for c in sweep.split(',') {
            let v: Vec<f32> = c.split(':').map(|x| x.parse()).collect::<Result<_, _>>()?;
            ensure!(v.len() == 3, "a setting is draft:draft-min:swap");
            e.cfg.swap = v[2] as usize;
            e.stats = Default::default();
            let (s, n, r, a) = run(&mut e, Draft { max: v[0] as usize, min_p: v[1] }, 250)?;
            let st = e.stats;
            println!("{c:12} {:5.1} tok/s | {:.1} ms/round, {:.2} accepted/round | cpu {:.1} ms, wait {:.1} ms, ple {:.1} ms | hit rate {:.0}%", n as f64 / s, s * 1e3 / r as f64, a as f64 / r as f64, st.t_cpu * 1e3 / r as f64, st.t_wait * 1e3 / r as f64, st.t_ple * 1e3 / r as f64, 100.0 * st.hit as f64 / (st.hit + st.cpu) as f64);
        }
        return Ok(());
    }
    if std::env::var("RUXI_ONLY").is_ok_and(|x| x == "fixed") {
        // the same 1200 tokens whatever the settings: compares builds without sampling noise
        let text = plain(&m, &include_str!("engine.rs")[..12000]);
        for _ in 0..3 {
            e.rewind(0);
            e.prompt(&text[..1000], &[], &|| false)?;
            e.stats = Default::default();
            if let Some(p) = &e.gpu.prof { p.borrow_mut().clear() }
            let (mut i, t0) = (1000, std::time::Instant::now());
            while i + 3 <= text.len().min(2200) { e.forward(&text[i..i + 3], true, Want::All)?; e.sync(); e.commit(3); i += 3 }
            let (n, s) = (((i - 1000) / 3) as f64, e.stats);
            println!("fixed: {:.2} ms per batch of 3 | cpu {:.2}, wait {:.2}, ple {:.2}", t0.elapsed().as_secs_f64() * 1e3 / n, s.t_cpu * 1e3 / n, s.t_wait * 1e3 / n, s.t_ple * 1e3 / n);
        }
        report(&e);
        return Ok(());
    }
    let src = include_str!("../kernels/kernels.cu").repeat(2);
    for (name, text, n) in [
        ("code", "Write a Rust function that parses a CSV line with quotes, with tests. Be complete.".to_string(), 400),
        ("french", "Explique en détail le fonctionnement d'un cache processeur, en français.".to_string(), 400),
        ("long", format!("Summarise what this file does:\n{}", src.chars().take(30000).collect::<String>()), 200),
    ] {
        if std::env::var("RUXI_ONLY").is_ok_and(|x| x != name) { continue }
        let req = serde_json::json!({"messages": [{"role": "user", "content": text}]});
        let p = chat::render(&req, &m.tk, &m.ids, &Default::default(), &mut |_| unreachable!())?;
        let toks = place(&p, &mut |_| unreachable!())?;
        for temp in [0.0, 1.0] {
            e.rewind(0);
            e.stats = Default::default();
            let r = sample::generate(&mut e, &toks, &[], &Sampling { temp, seed: Some(1), ..Default::default() }, dr, n, &|| false, &mut |t| t != m.ids.im_end)?;
            let s = e.stats;
            println!("{name:7} T={temp} prompt {:5} tok {:6.0} tok/s | {:3} tok {:5.1} tok/s | {:.2} tok/round, accept {:.0}% | per round: cpu {:.1} ms, gpu wait {:.1} ms, ple {:.2} ms | experts gpu {} cpu {} up {}", r.prompt, r.prompt as f64 / r.prompt_s, r.new, r.new as f64 / r.new_s, r.new as f64 / r.rounds.max(1) as f64, 100.0 * r.accepted as f64 / r.drafted.max(1) as f64, s.t_cpu * 1e3 / r.rounds as f64, s.t_wait * 1e3 / r.rounds as f64, s.t_ple * 1e3 / r.rounds as f64, s.hit, s.cpu, s.up);
        }
    }
    report(&e);
    e.save_scores(&scores);
    Ok(())
}

fn compare(l: &[f32], want: &Value) -> (f32, bool) {
    let m = l.iter().copied().fold(f32::MIN, f32::max);
    let z = l.iter().map(|x| ((x - m) as f64).exp()).sum::<f64>().ln() as f32 + m;
    let list = want["top_logprobs"].as_array().unwrap();
    // mean absolute logprob error over the reference's 5 best tokens
    let d = list.iter().take(5).map(|t| (l[t["id"].as_u64().unwrap() as usize] - z - t["logprob"].as_f64().unwrap() as f32).abs()).sum::<f32>() / list.len().min(5) as f32;
    (d, sample::top(l, 1)[0].0 as u64 == list[0]["id"].as_u64().unwrap())
}
/// Teacher-forces the reference continuation and compares log-probabilities.
fn follow(e: &mut Engine, what: &str, probs: &[Value], first: bool, step: usize) -> Result<f32> {
    let (mut d, mut same, mut worst) = (0.0, 0, 0f32);
    let trace = std::env::var("RUXI_TRACE").is_ok();
    let mut score = |l: &[f32], w: &Value| { let (x, s) = compare(l, w); d += x; if trace { eprint!("{x:.2} ") } worst = worst.max(x); same += s as usize };
    if first { score(&e.h_logits[..VOCAB], &probs[0]) }
    let mut i = 0;
    while i + 1 < probs.len() {
        let n = step.min(probs.len() - 1 - i);
        let mut b: Vec<Tok> = (0..n).map(|k| Tok { key: probs[i + k]["id"].as_u64().unwrap(), pos: [e.next_pos + k as i32; 3], emb: None }).collect();
        let (base, len) = (e.next_pos, e.keys.len());
        if step > 1 {
            // wrong tokens behind the right ones exercise the rollback
            b.push(Tok { key: 1000, pos: [base + n as i32; 3], emb: None });
            b.push(Tok { key: 2000, pos: [base + n as i32 + 1; 3], emb: None });
        }
        e.forward(&b, true, Want::All)?;
        e.sync();
        for k in 0..n { score(&e.h_logits[k * VOCAB..(k + 1) * VOCAB], &probs[i + k + 1]) }

        e.commit(n);
        e.next_pos = base + n as i32;
        ensure!(e.keys.len() == len + n);
        i += n;
    }
    let n = probs.len() - !first as usize;
    println!("{what}: mean logprob error {:.4}, worst {worst:.4}, same best token {same}/{n}", d / n as f32);
    Ok(d / n as f32)
}

pub fn verify(o: Opts) -> Result<()> {
    let m = Model::open(&o.model)?;
    let dir = o.dir.clone().unwrap();
    let load = |n: &str| -> Result<Value> { Ok(serde_json::from_slice(&std::fs::read(dir.join(n))?)?) };
    for (i, c) in load("tok.json")?.as_array().unwrap().iter().enumerate() {
        let mut t = vec![];
        m.tk.encode_special(c["text"].as_str().unwrap(), &mut t);
        let w: Vec<u32> = c["tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        if let Some(k) = (0..t.len().max(w.len())).find(|&k| t.get(k) != w.get(k)) { anyhow::bail!("tokenizer case {i} differs at token {k}: {:?} / {:?}", t.get(k).map(|&x| String::from_utf8_lossy(m.tk.bytes(x))), w.get(k).map(|&x| String::from_utf8_lossy(m.tk.bytes(x)))) }
    }
    for (i, c) in load("tmpl.json")?.as_array().unwrap().iter().enumerate() {
        let p = chat::render(&c["req"], &m.tk, &m.ids, &Default::default(), &mut |_| unreachable!())?;
        let s = String::from_utf8(p.tokens.iter().flat_map(|&t| m.tk.bytes(t).to_vec()).collect())?;
        ensure!(s == c["prompt"].as_str().unwrap(), "template case {i} differs:\n{s}");
    }
    println!("tokenizer and template: identical");
    let (mut e, tower) = m.engine(o)?;
    e.poison = true;
    let never = || false;
    let mut worst = 0f32;
    for (i, c) in load("gen.json")?.as_array().unwrap().iter().enumerate() {
        let toks = plain(&m, c["text"].as_str().unwrap());
        let probs = c["probs"].as_array().unwrap();
        for step in [1, 3] {
            e.rewind(0);
            e.prompt(&toks, &[], &never)?;
            worst = worst.max(follow(&mut e, &format!("text {i} ({} tokens), {step} per batch", toks.len()), probs, true, step)?);
        }
        // same text cut at odd places, with a checkpoint restored in the middle
        let k = toks.len() / 2 + 1;
        e.rewind(0);
        if k > 2 { e.prompt(&toks[..k], &[k], &never)?; e.prompt(&toks[k..], &[], &never)?; e.rewind(k); e.prompt(&toks[k..], &[], &never)?; }
        else { for t in &toks { e.prompt(std::slice::from_ref(t), &[], &never)?; } }
        worst = worst.max(follow(&mut e, &format!("text {i}, split prompt"), probs, true, 2)?);
    }
    if let (Some(v), Ok(j), Ok(f)) = (tower, load("img.json"), std::fs::read(dir.join("img.jpeg"))) {
        let im = Arc::new(Image::decode(&f)?);
        let req = serde_json::json!({"reasoning_effort": "off", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "Describe the image in detail."}]}]});
        let p = chat::render(&req, &m.tk, &m.ids, &Default::default(), &mut |_| Ok(im.clone()))?;
        ensure!(p.tokens.len() as u64 == j["usage"]["prompt_tokens"].as_u64().unwrap(), "image prompt has {} tokens", p.tokens.len());
        let t = std::time::Instant::now();
        let toks = place(&p, &mut |i| Ok(v.encode(&mut e, i)))?;
        println!("image of {} tokens encoded in {:.0} ms", im.tokens(), t.elapsed().as_secs_f64() * 1e3);
        // one pass varies between 0.48 and 0.61, so judge the mean
        let mut sum = 0.0;
        for _ in 0..3 {
            e.rewind(0);
            e.prompt(&toks, &[], &never)?;
            sum += follow(&mut e, "image", j["choices"][0]["logprobs"]["content"].as_array().unwrap(), true, 1)?;
        }
        worst = worst.max(sum / 3.0);
    }
    // greedy speculative decoding must give the same text as plain greedy decoding
    let toks = plain(&m, "<|im_start|>user\nCount from 1 to 30 in words.<|im_end|>\n<|im_start|>assistant\n<think></think>");
    let mut texts = vec![];
    for max in [0, 3] {
        e.rewind(0);
        let mut t = vec![];
        let r = sample::generate(&mut e, &toks, &[], &Sampling { temp: 0.0, ..Default::default() }, Draft { max, min_p: 0.0 }, 80, &never, &mut |x| { t.push(x); x != m.ids.im_end })?;
        println!("greedy, {max} drafts: accepted {}/{}", r.accepted, r.drafted);
        texts.push(String::from_utf8_lossy(&t.iter().flat_map(|&t| m.tk.bytes(t).to_vec()).collect::<Vec<_>>()).into_owned());
    }
    println!("{}", texts[1]);
    // a conversation continued in place: drafting must stay useful turn after turn
    e.rewind(0);
    let mut conv = plain(&m, "<|im_start|>user\nCount from 1 to 12 in words.<|im_end|>\n<|im_start|>assistant\n<think></think>");
    let (mut low, mut rates) = (1f32, vec![]);
    for turn in 0..10 {
        // different lengths make answers end at every position of a round
        let mut t = vec![];
        let r = sample::generate(&mut e, &conv, &[], &Sampling { temp: 0.0, ..Default::default() }, Draft { max: 3, min_p: 0.0 }, 30 + turn, &never, &mut |x| { t.push(x); x != m.ids.im_end })?;
        if t.last() == Some(&m.ids.im_end) { t.pop(); }
        let text = String::from_utf8_lossy(&t.iter().flat_map(|&t| m.tk.bytes(t).to_vec()).collect::<Vec<_>>()).into_owned();
        let pos = conv.last().unwrap().pos[0] + 1;
        conv.extend(t.iter().enumerate().map(|(i, &t)| Tok { key: t as u64, pos: [pos + i as i32; 3], emb: None }));
        let mut next = plain(&m, "<|im_end|>\n<|im_start|>user\nAgain, the same list.<|im_end|>\n<|im_start|>assistant\n<think></think>");
        let pos = pos + t.len() as i32;
        for (i, x) in next.iter_mut().enumerate() { x.pos = [pos + i as i32; 3] }
        conv.extend(next);
        ensure!(!text.is_empty() && (turn == 0 || r.cached > 0), "turn {turn}: nothing generated or nothing reused");
        let a = r.accepted as f32 / r.drafted.max(1) as f32;
        rates.push(format!("{:.0}%", a * 100.0));
        low = low.min(a);
    }
    println!("drafts accepted over 10 turns: {}", rates.join(" "));
    ensure!(low > 0.4, "drafting breaks down in long conversations");
    ensure!(texts[0] == texts[1], "speculative decoding changed the text:\n{}", texts[0]);
    // llama.cpp differs from itself by 0.18 to 0.37 on these texts when only its KV type and batch size change
    ensure!(worst < 0.6, "logits are too far from the reference");
    println!("all checks passed");
    Ok(())
}
