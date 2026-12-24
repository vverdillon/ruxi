//! ruxi: an inference server for Qwen4-35B-A3B Q4_K_M, built for one machine (see AGENTS.md).
mod chat;
mod cpu;
mod cuda;
mod engine;
mod gguf;
mod sample;
mod server;
mod tokenizer;
mod tools;
mod vision;

use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

const HELP: &str = "Usage: ruxi [serve|bench|verify DIR] [options]
  serve              OpenAI-compatible server (default)
  bench              prompt and generation speed
  verify DIR         compare with reference outputs of llama.cpp (see tools/reference.py)
Options:
  --model DIR        directory of the GGUF files (default: the Hugging Face cache)
  --host H --port P  listen address (127.0.0.1:9931)
  --ctx N            context size, up to 256k (131072); VRAM is only taken as the context fills
  --threads N        CPU threads for the experts (12)
  --batch N          prompt batch, up to 4096 (4096)
  --draft N          tokens drafted per round, 0 to 6 (3)
  --draft-min P      stop drafting when a draft is less likely to be accepted (0.45)
  --swap N           experts exchanged in the VRAM cache after each round, up to 128 (48)
  --sweep LIST       bench only: compare draft:draft-min:swap settings, such as 2:0.4:4,3:0.3:8
  --reserve MIB      VRAM left to other programs (160)
  --park MIB         RAM for conversations set aside (512)
  --min-free MIB     RAM that must stay available to the system (2048)";

pub struct Opts { pub cmd: String, pub dir: Option<PathBuf>, pub model: PathBuf, pub host: String, pub port: u16, pub draft: sample::Draft, pub cfg: engine::Config, pub scores: PathBuf, pub sweep: String }

fn find_model() -> Result<PathBuf> {
    let hub = std::env::var("HF_HOME").map(|h| Path::new(&h).join("hub")).unwrap_or(Path::new(&std::env::var("HOME")?).join(".cache/huggingface/hub"));
    let snaps = hub.join("models--ggml-org--Qwen4-35B-A3B-GGUF/snapshots");
    for d in std::fs::read_dir(&snaps).with_context(|| format!("no model in {}, use --model", snaps.display()))? {
        let d = d?.path();
        if d.join(FILES[2]).exists() && d.join(MTP).exists() { return Ok(d) }
    }
    bail!("no snapshot in {} has both the Q4_K_M files and {MTP}", snaps.display())
}
const FILES: [&str; 3] = ["Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf", "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf"];
const MTP: &str = "mtp-Qwen4-35B-A3B-Q4_0.gguf";
const MMPROJ: &str = "mmproj-Qwen4-35B-A3B-Q8_0.gguf";

pub struct Model { pub tk: tokenizer::Tokenizer, pub ids: chat::Ids, main: gguf::Gguf }
impl Model {
    fn open(dir: &Path) -> Result<Model> {
        let mut main = gguf::Gguf::default();
        for f in FILES { main.add(&dir.join(f))? }
        let tk = tokenizer::Tokenizer::new(&main)?;
        Ok(Model { ids: chat::Ids::new(&tk), tk, main })
    }
    fn engine(&self, o: Opts) -> Result<(engine::Engine, Option<vision::Tower>)> {
        let mut m = gguf::Gguf::default();
        m.add(&o.model.join(MTP))?;
        let mut e = engine::Engine::new(&self.main, &m, o.cfg)?;
        e.load_scores(&o.scores);
        let v = o.model.join(MMPROJ);
        let tower = if v.exists() { let mut g = gguf::Gguf::default(); g.add(&v)?; Some(vision::Tower::load(&g)?) } else { eprintln!("no {MMPROJ}: image input is off"); None };
        Ok((e, tower))
    }
}

fn parse() -> Result<Opts> {
    let home = std::env::var("HOME")?;
    let mut o = Opts { cmd: "serve".into(), dir: None, model: PathBuf::new(), host: "127.0.0.1".into(), port: 9931, draft: sample::Draft { max: 3, min_p: 0.45 }, cfg: engine::Config { ctx: 131_072, threads: 12, batch: 4096, reserve: 160 << 20, swap: 48, park: 512 << 20, min_free: 2048 << 20 }, scores: Path::new(&home).join(".cache/ruxi/experts.bin"), sweep: String::new() };
    let mut a = std::env::args().skip(1);
    while let Some(k) = a.next() {
        let mut v = || a.next().with_context(|| format!("{k} needs a value"));
        match k.as_str() {
            "serve" | "bench" => o.cmd = k,
            "verify" => { o.dir = Some(v()?.into()); o.cmd = k }
            "--model" => o.model = v()?.into(),
            "--host" => o.host = v()?,
            "--port" => o.port = v()?.parse()?,
            "--ctx" => { let s = v()?.to_lowercase(); o.cfg.ctx = match s.strip_suffix('k') { Some(n) => n.parse::<usize>()? * 1024, None => s.parse()? } }
            "--threads" => o.cfg.threads = v()?.parse()?,
            "--batch" => o.cfg.batch = v()?.parse()?,
            "--draft" => o.draft.max = v()?.parse()?,
            "--draft-min" => o.draft.min_p = v()?.parse()?,
            "--swap" => o.cfg.swap = v()?.parse()?,
            "--reserve" => o.cfg.reserve = v()?.parse::<usize>()? << 20,
            "--park" => o.cfg.park = v()?.parse::<usize>()? << 20,
            "--min-free" => o.cfg.min_free = v()?.parse::<usize>()? << 20,
            "--sweep" => o.sweep = v()?,
            "-h" | "--help" => { println!("{HELP}"); std::process::exit(0) }
            _ => bail!("unknown option {k}\n{HELP}"),
        }
    }
    let c = &o.cfg;
    if !(4096..=262_144).contains(&c.ctx) || !(64..=4096).contains(&c.batch) || !(2..=16).contains(&c.threads) || o.draft.max > engine::SMALL - 2 { bail!("option out of range\n{HELP}") }
    o.cfg.ctx = o.cfg.ctx.next_multiple_of(1024);
    if o.model.as_os_str().is_empty() { o.model = find_model()? }
    std::fs::create_dir_all(o.scores.parent().unwrap())?;
    Ok(o)
}

fn main() {
    let r = parse().and_then(|o| match o.cmd.as_str() {
        "bench" => tools::bench(o),
        "verify" => tools::verify(o),
        _ => server::serve(o),
    });
    if let Err(e) = r { eprintln!("ruxi: {e:#}"); std::process::exit(1) }
}
