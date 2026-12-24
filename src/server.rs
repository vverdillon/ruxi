//! OpenAI-compatible HTTP API. One engine thread serves requests in order.
use crate::{Model, Opts, chat::{self, Delta, Parser}, engine::Engine, sample::{self, Report, Sampling}, tools::place, vision::{Image, Tower}};
use anyhow::{Context, Result, bail};
use axum::{Json, Router, extract::{DefaultBodyLimit, State}, http::StatusCode, response::{IntoResponse, Response, sse::{Event, KeepAlive, Sse}}, routing::{get, post}};
use base64::Engine as _;
use serde_json::{Value, json};
use std::{collections::VecDeque, sync::{Arc, Mutex, mpsc}, time::Instant};
use tokio::sync::mpsc as tmpsc;

const NAME: &str = "qwen4";
enum Ev { Delta(Delta, Option<chat::Call>), Done(&'static str, Report), Fail(String) }
struct Work { prompt: chat::Prompt, req: Value, raw: bool, sp: Sampling, max: usize, stops: Vec<String>, tx: tmpsc::UnboundedSender<Ev> }
struct App { m: Model, tx: mpsc::Sender<Work>, mem: Mutex<chat::Memory>, images: Mutex<VecDeque<(u64, Arc<Image>)>>, ctx: usize, vision: bool }

fn number(v: &Value, k: &str, d: f32) -> f32 { v[k].as_f64().map_or(d, |x| x as f32) }
fn sampling(v: &Value) -> Sampling {
    let d = Sampling::default();
    Sampling {
        temp: number(v, "temperature", d.temp).max(0.0), top_k: v["top_k"].as_u64().map_or(d.top_k, |x| x as usize), top_p: number(v, "top_p", d.top_p), min_p: number(v, "min_p", d.min_p),
        freq: number(v, "frequency_penalty", 0.0), pres: number(v, "presence_penalty", 0.0), repeat: number(v, "repeat_penalty", 1.0).max(0.01), seed: v["seed"].as_u64(),
        bias: v["logit_bias"].as_object().into_iter().flatten().filter_map(|(k, b)| Some((k.parse().ok()?, b.as_f64()? as f32))).collect(),
    }
}
fn error(code: StatusCode, msg: String) -> Response { (code, Json(json!({"error": {"message": msg, "type": "invalid_request_error", "code": code.as_u16()}}))).into_response() }

/// Images come inline as data URLs. Remote URLs are refused: the server never fetches on behalf of a client.
fn image(app: &App, url: &str) -> Result<Arc<Image>> {
    if !app.vision { bail!("image input is off: the mmproj file is missing") }
    let Some((_, b64)) = url.strip_prefix("data:").and_then(|u| u.split_once(";base64,")) else { bail!("images must be sent as data:...;base64 URLs") };
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut h = DefaultHasher::new();
    b64.hash(&mut h);
    let h = h.finish();
    if let Some(x) = app.images.lock().unwrap().iter().find(|x| x.0 == h) { return Ok(x.1.clone()) }
    let im = Arc::new(Image::decode(&base64::engine::general_purpose::STANDARD.decode(b64.trim()).context("invalid base64")?)?);
    let mut q = app.images.lock().unwrap();
    q.push_back((h, im.clone()));
    if q.len() > 16 { q.pop_front(); }
    Ok(im)
}

fn run(app: &App, e: &mut Engine, tower: &Option<Tower>, w: &Work, dr: sample::Draft) -> Result<(&'static str, Report)> {
    let toks = place(&w.prompt, &mut |i| Ok(tower.as_ref().context("no vision tower")?.encode(e, i)))?;
    let ids = &app.m.ids;
    let mut p = Parser::new(w.prompt.thinking, &w.req);
    let (mut out, mut held, mut toks_out) = (vec![], String::new(), vec![]);
    let mut finish = "length";
    // end of the system prompt: shared by all the sessions of a client
    let sys = w.prompt.tokens.iter().enumerate().filter(|t| *t.1 == ids.im_start).nth(if w.req["messages"][0]["role"] == "system" { 2 } else { 1 }).map_or(0, |t| t.0);
    let keep = w.stops.iter().map(|s| s.len()).max().unwrap_or(0);
    let r = sample::generate(e, &toks, &[sys, toks.len()], &w.sp, dr, w.max, &|| w.tx.is_closed(), &mut |t| {
        if t == ids.im_end || t == ids.eos { finish = "stop"; return false }
        toks_out.push(t);
        if w.raw { p.push_raw(t, &app.m.tk, &mut out) } else { p.push(t, &app.m.tk, ids, &mut out) }
        for d in out.drain(..) {
            let d = match d {
                Delta::Content(s) if keep > 0 => {
                    held.push_str(&s);
                    if let Some(i) = w.stops.iter().filter_map(|s| held.find(s.as_str())).min() { held.truncate(i); finish = "stop"; return false }
                    // hold back what could be the start of a stop string
                    let mut n = held.len().saturating_sub(keep - 1);
                    while !held.is_char_boundary(n) { n -= 1 }
                    if n == 0 { continue }
                    Delta::Content(held.drain(..n).collect())
                }
                d => d,
            };
            let call = if let Delta::Call(i) = d { Some(p.answer.calls[i].clone()) } else { None };
            if w.tx.send(Ev::Delta(d, call)).is_err() { return false }
        }
        true
    })?;
    p.finish(&mut out);
    if !held.is_empty() { let _ = w.tx.send(Ev::Delta(Delta::Content(held), None)); }
    for d in out { let call = if let Delta::Call(i) = d { Some(p.answer.calls[i].clone()) } else { None }; let _ = w.tx.send(Ev::Delta(d, call)); }
    if !w.raw && finish == "stop" && keep == 0 { app.mem.lock().unwrap().put(&p.answer, if w.prompt.thinking { toks_out } else { [vec![w.prompt.tokens[w.prompt.tokens.len() - 1]], toks_out].concat() }) }
    if !p.answer.calls.is_empty() { finish = "tool_calls" }
    Ok((finish, r))
}

pub fn serve(o: Opts) -> Result<()> {
    let m = Model::open(&o.model)?;
    let (addr, ctx, dr, scores) = (format!("{}:{}", o.host, o.port), o.cfg.ctx, o.draft, o.scores.clone());
    // fail on a busy port before spending seconds on the model
    let sock = std::net::TcpListener::bind(&addr).with_context(|| format!("cannot listen on {addr}"))?;
    sock.set_nonblocking(true)?;
    let vision = o.model.join(crate::MMPROJ).exists();
    let (tx, rx) = mpsc::channel::<Work>();
    let app = Arc::new(App { m, tx, mem: Default::default(), images: Default::default(), ctx, vision });
    let (mut e, tower) = app.m.engine(o)?;
    let a = app.clone();
    std::thread::Builder::new().name("engine".into()).spawn(move || {
        e.gpu.bind();
        let mut saved = Instant::now();
        while let Ok(w) = rx.recv() {
            if w.tx.is_closed() { continue }
            match run(&a, &mut e, &tower, &w, dr) {
                Ok((f, r)) => {
                    eprintln!("prompt {} tok ({} cached) {:.0} tok/s, answer {} tok {:.1} tok/s, drafts {}/{}, {f}", r.prompt + r.cached, r.cached, r.prompt as f64 / r.prompt_s.max(1e-9), r.new, r.new as f64 / r.new_s.max(1e-9), r.accepted, r.drafted);
                    let _ = w.tx.send(Ev::Done(f, r));
                }
                Err(x) => { eprintln!("request failed: {x:#}"); let _ = w.tx.send(Ev::Fail(format!("{x:#}"))); }
            }
            if saved.elapsed().as_secs() > 60 { e.save_scores(&scores); saved = Instant::now() }
        }
    })?;
    let models = |State(a): State<Arc<App>>| async move { Json(json!({"object": "list", "data": [{"id": NAME, "object": "model", "owned_by": "ruxi", "created": 0, "context_length": a.ctx, "max_model_len": a.ctx}]})) };
    let r = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(|s: State<Arc<App>>, b: Json<Value>| handle(s, b, false)))
        .route("/v1/completions", post(|s: State<Arc<App>>, b: Json<Value>| handle(s, b, true)))
        .layer(DefaultBodyLimit::max(128 << 20))
        .with_state(app);
    tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?.block_on(async move {
        let l = tokio::net::TcpListener::from_std(sock)?;
        eprintln!("listening on http://{addr}/v1 (model \"{NAME}\", context {ctx})");
        axum::serve(l, r).with_graceful_shutdown(async { let _ = tokio::signal::ctrl_c().await; std::process::exit(0) }).await?;
        Ok(())
    })
}

async fn handle(State(app): State<Arc<App>>, Json(req): Json<Value>, raw: bool) -> Response {
    let (a, r) = (app.clone(), req.clone());
    // decoding images and tokenising long prompts would stall the event loop
    let prompt = tokio::task::spawn_blocking(move || -> Result<chat::Prompt> {
        if raw {
            let s = r["prompt"].as_str().context("prompt must be a string")?;
            let mut p = chat::Prompt::default();
            a.m.tk.encode_special(s, &mut p.tokens);
            if p.tokens.is_empty() { bail!("the prompt is empty") }
            return Ok(p);
        }
        let mem = a.mem.lock().unwrap();
        chat::render(&r, &a.m.tk, &a.m.ids, &mem, &mut |u| image(&a, u))
    }).await;
    let prompt = match prompt { Ok(Ok(p)) => p, Ok(Err(e)) => return error(StatusCode::BAD_REQUEST, format!("{e:#}")), Err(_) => return error(StatusCode::INTERNAL_SERVER_ERROR, "internal error".into()) };
    if prompt.tokens.len() + 64 > app.ctx {
        // the wording clients look for to compact a conversation
        return error(StatusCode::BAD_REQUEST, format!("This model's maximum context length is {} tokens. However, your messages resulted in {} tokens. (context_length_exceeded)", app.ctx, prompt.tokens.len()));
    }
    let max = req["max_completion_tokens"].as_u64().or(req["max_tokens"].as_u64()).map_or(usize::MAX, |x| x as usize);
    let stops = match &req["stop"] { Value::String(s) => vec![s.clone()], Value::Array(a) => a.iter().filter_map(|s| s.as_str().map(String::from)).collect(), _ => vec![] };
    let (tx, mut rx) = tmpsc::unbounded_channel();
    let w = Work { prompt, sp: sampling(&req), raw, max, stops: stops.into_iter().filter(|s| !s.is_empty()).collect(), req: req.clone(), tx };
    if app.tx.send(w).is_err() { return error(StatusCode::INTERNAL_SERVER_ERROR, "the engine stopped".into()) }

    let now = std::time::UNIX_EPOCH.elapsed().unwrap();
    let id = format!("{}-{:x}", if raw { "cmpl" } else { "chatcmpl" }, now.as_nanos());
    let object = if raw { "text_completion" } else if req["stream"] == true { "chat.completion.chunk" } else { "chat.completion" };
    let base = json!({"id": id, "object": object, "created": now.as_secs(), "model": req["model"].as_str().unwrap_or(NAME)});
    let usage = |r: &Report| json!({"prompt_tokens": r.prompt + r.cached, "completion_tokens": r.new, "total_tokens": r.prompt + r.cached + r.new, "prompt_tokens_details": {"cached_tokens": r.cached}});
    let timings = |r: &Report| json!({"cache_n": r.cached, "prompt_n": r.prompt, "prompt_ms": r.prompt_s * 1e3, "prompt_per_second": r.prompt as f64 / r.prompt_s.max(1e-9), "predicted_n": r.new, "predicted_ms": r.new_s * 1e3, "predicted_per_second": r.new as f64 / r.new_s.max(1e-9), "draft_n": r.drafted, "draft_n_accepted": r.accepted});
    let call_json = |i: usize, c: &chat::Call| json!({"index": i, "id": c.id, "type": "function", "function": {"name": c.name, "arguments": Value::Object(c.args.clone()).to_string()}});
    let with = move |k: &str, v: Value| { let mut b = base.clone(); b[k] = v; b };

    if req["stream"] == true {
        let include = req["stream_options"]["include_usage"] == true;
        let s = futures_util::stream::unfold((rx, 0u8), move |(mut rx, st)| {
            let with = with.clone();
            async move {
                let chunk = |d: Value, f: Value| with("choices", json!([if raw { json!({"index": 0, "text": d["content"].as_str().unwrap_or(""), "finish_reason": f}) } else { json!({"index": 0, "delta": d, "finish_reason": f}) }]));
                let mut ev = vec![];
                if st == 0 && !raw { ev.push(chunk(json!({"role": "assistant", "content": ""}), Value::Null).to_string()) }
                if st == 2 { return None }
                let mut next = 1;
                match rx.recv().await {
                    Some(Ev::Delta(Delta::Content(t), _)) => ev.push(chunk(json!({"content": t}), Value::Null).to_string()),
                    Some(Ev::Delta(Delta::Reasoning(t), _)) => ev.push(chunk(json!({"reasoning_content": t}), Value::Null).to_string()),
                    Some(Ev::Delta(Delta::Call(i), c)) => ev.push(chunk(json!({"tool_calls": [call_json(i, &c.unwrap())]}), Value::Null).to_string()),
                    Some(Ev::Done(f, r)) => {
                        let mut last = chunk(json!({}), json!(f));
                        last["timings"] = timings(&r);
                        ev.push(last.to_string());
                        if include { let mut u = with("choices", json!([])); u["usage"] = usage(&r); ev.push(u.to_string()) }
                        ev.push("[DONE]".into());
                        next = 2;
                    }
                    Some(Ev::Fail(m)) => { ev.push(json!({"error": {"message": m, "type": "server_error"}}).to_string()); next = 2 }
                    None => { ev.push(json!({"error": {"message": "the engine stopped", "type": "server_error"}}).to_string()); next = 2 }
                }
                Some((futures_util::stream::iter(ev.into_iter().map(|d| Ok::<_, std::convert::Infallible>(Event::default().data(d)))), (rx, next)))
            }
        });
        return Sse::new(futures_util::StreamExt::flatten(s)).keep_alive(KeepAlive::default()).into_response();
    }
    let (mut text, mut think, mut calls) = (String::new(), String::new(), vec![]);
    while let Some(ev) = rx.recv().await {
        match ev {
            Ev::Delta(Delta::Content(t), _) => text.push_str(&t),
            Ev::Delta(Delta::Reasoning(t), _) => think.push_str(&t),
            Ev::Delta(Delta::Call(i), c) => calls.push(call_json(i, &c.unwrap())),
            Ev::Fail(m) => return error(StatusCode::INTERNAL_SERVER_ERROR, m),
            Ev::Done(f, r) => {
                let mut msg = json!({"role": "assistant", "content": text});
                if !think.is_empty() { msg["reasoning_content"] = think.into() }
                if !calls.is_empty() { msg["tool_calls"] = calls.into() }
                let mut b = with("choices", json!([if raw { json!({"index": 0, "text": msg["content"], "finish_reason": f}) } else { json!({"index": 0, "message": msg, "finish_reason": f}) }]));
                b["usage"] = usage(&r);
                b["timings"] = timings(&r);
                return Json(b).into_response();
            }
        }
    }
    error(StatusCode::INTERNAL_SERVER_ERROR, "the engine stopped".into())
}
