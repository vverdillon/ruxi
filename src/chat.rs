//! Qwen4 chat format: OpenAI messages to tokens, and generated tokens back to reasoning, content and tool calls.
use crate::{tokenizer::Tokenizer, vision::Image};
use anyhow::{Result, bail, ensure};
use serde_json::{Map, Value, json};
use std::{collections::HashMap, fmt::Write, sync::Arc};

/// Special tokens the format uses.
pub struct Ids { pub im_start: u32, pub im_end: u32, pub eos: u32, think: u32, end_think: u32, call: u32, end_call: u32, vision: u32, end_vision: u32, pub image: u32 }
impl Ids {
    pub fn new(t: &Tokenizer) -> Ids {
        let s = |x| t.special(x);
        Ids { im_start: s("<|im_start|>"), im_end: s("<|im_end|>"), eos: s("<|endoftext|>"), think: s("<think>"), end_think: s("</think>"), call: s("<tool_call>"), end_call: s("</tool_call>"), vision: s("<|vision_start|>"), end_vision: s("<|vision_end|>"), image: s("<|image_pad|>") }
    }
}

#[derive(Default, Clone)]
pub struct Prompt { pub tokens: Vec<u32>, pub images: Vec<(usize, Arc<Image>)>, pub thinking: bool }

/// Python's json.dumps(ensure_ascii=False) layout, which the model was trained on.
fn py_json(v: &Value, o: &mut String) {
    match v {
        Value::Array(a) => { o.push('['); for (i, x) in a.iter().enumerate() { if i > 0 { o.push_str(", ") } py_json(x, o) } o.push(']') }
        Value::Object(m) => { o.push('{'); for (i, (k, x)) in m.iter().enumerate() { if i > 0 { o.push_str(", ") } let _ = write!(o, "{}: ", Value::from(k.as_str())); py_json(x, o) } o.push('}') }
        _ => { let _ = write!(o, "{v}"); }
    }
}
fn dump(v: &Value) -> String { let mut s = String::new(); py_json(v, &mut s); s }

enum P { T(String), S(u32), I(Arc<Image>) }
#[derive(Default)]
struct Out(Vec<P>);
impl Out {
    fn t(&mut self, s: &str) { if let Some(P::T(x)) = self.0.last_mut() { x.push_str(s) } else { self.0.push(P::T(s.into())) } }
    fn s(&mut self, id: u32) { self.0.push(P::S(id)) }
}

/// The exact tokens of earlier answers, so that a client that sends one back hits the prompt cache
/// even when its text would tokenise differently or lost its reasoning.
#[derive(Default)]
pub struct Memory { map: HashMap<String, Vec<u32>>, order: std::collections::VecDeque<String> }
impl Memory {
    pub fn put(&mut self, a: &Answer, tokens: Vec<u32>) {
        for k in [a.key(true), a.key(false)] {
            if k.len() < 24 { continue } // too short to identify an answer
            if self.map.insert(k.clone(), tokens.clone()).is_none() { self.order.push_back(k) }
            if self.order.len() > 512 { self.map.remove(&self.order.pop_front().unwrap()); }
        }
    }
}

#[derive(Default, Clone, Debug)]
pub struct Call { pub id: String, pub name: String, pub args: Map<String, Value> }
#[derive(Default, Clone, Debug)]
pub struct Answer { pub reasoning: String, pub content: String, pub calls: Vec<Call> }
impl Answer {
    fn key(&self, full: bool) -> String {
        let mut s = if full { format!("R{}\0", self.reasoning.trim()) } else { "N\0".into() };
        s.push_str(self.content.trim());
        for c in &self.calls { let _ = write!(s, "\0{}\0{}", c.name, Value::Object(c.args.clone())); }
        s
    }
}

fn text_of(v: Option<&Value>, out: &mut Out, ids: &Ids, images: &mut dyn FnMut(&str) -> Result<Arc<Image>>) -> Result<()> {
    match v {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => out.t(s),
        Some(Value::Array(a)) => for p in a {
            if let Some(s) = p.as_str() { out.t(s); continue }
            match p["type"].as_str() {
                Some("text" | "input_text" | "output_text") => out.t(p["text"].as_str().unwrap_or("")),
                Some("image_url" | "image" | "input_image") => {
                    let u = &p["image_url"];
                    let Some(url) = u.as_str().or(u["url"].as_str()).or(p["image"].as_str()) else { bail!("image part without a url") };
                    let im = images(url)?;
                    out.s(ids.vision); out.0.push(P::I(im)); out.s(ids.end_vision);
                }
                t => bail!("unsupported content part type {t:?}, use text or image_url"),
            }
        },
        Some(v) => out.t(&dump(v)),
    }
    Ok(())
}

/// Applies the chat template to an OpenAI request body.
pub fn render(req: &Value, tk: &Tokenizer, ids: &Ids, mem: &Memory, images: &mut dyn FnMut(&str) -> Result<Arc<Image>>) -> Result<Prompt> {
    let kw = &req["chat_template_kwargs"];
    let effort = req["reasoning_effort"].as_str().or(kw["reasoning_effort"].as_str()).or(req["reasoning"]["effort"].as_str());
    let effort = match (kw["enable_thinking"].as_bool().or(req["enable_thinking"].as_bool()), effort) {
        (Some(false), _) | (_, Some("off" | "none")) => "off",
        (_, Some("minimal" | "low")) => "low",
        (_, Some("xhigh" | "max")) => "xhigh",
        _ => "high",
    };
    let mut o = Out::default();
    o.s(ids.im_start);
    o.t(&format!("system\nReasoning effort is set to {effort}."));
    let no_tools = req["tool_choice"].as_str() == Some("none");
    if let Some(tools) = req["tools"].as_array().filter(|t| !t.is_empty() && !no_tools) {
        o.t("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in tools {
            ensure!(t.is_object(), "a tool must be an object");
            let v = if t["type"] == "function" && !t["function"].is_null() { t.clone() } else if !t["function"].is_null() { json!({"type": "function", "function": t["function"]}) } else { json!({"type": "function", "function": t}) };
            o.t(&dump(&v)); o.t("\n");
        }
        o.t("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        o.s(ids.call); o.t("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"); o.s(ids.end_call);
    }
    o.s(ids.im_end); o.t("\n");

    let Some(msgs) = req["messages"].as_array().filter(|m| !m.is_empty()) else { bail!("messages must be a non-empty array") };
    // tool results follow the order of the calls they answer, when every id resolves and they are text
    let mut msgs: Vec<&Value> = msgs.iter().collect();
    let (mut i, mut calls) = (0, vec![]);
    while i < msgs.len() {
        if msgs[i]["role"] != "tool" {
            if msgs[i]["role"] == "assistant" { calls = msgs[i]["tool_calls"].as_array().map(|a| a.iter().map(|c| c["id"].clone()).collect()).unwrap_or_default() }
            i += 1;
            continue;
        }
        let end = (i..msgs.len()).find(|&j| msgs[j]["role"] != "tool").unwrap_or(msgs.len());
        let pos = |m: &Value| calls.iter().position(|c| !c.is_null() && *c == m["tool_call_id"]);
        let texty = |m: &Value| m["content"].as_array().is_none_or(|a| a.iter().all(|p| p.is_string() || p["type"] == "text"));
        if msgs[i..end].iter().all(|m| pos(m).is_some() && texty(m)) { msgs[i..end].sort_by_key(|m| pos(m)) }
        i = end;
    }
    let mut splice: Vec<(usize, &Vec<u32>)> = vec![];
    for m in msgs {
        match m["role"].as_str() {
            Some(r @ ("system" | "developer" | "user")) => {
                o.s(ids.im_start);
                o.t(if r == "user" { "user\n" } else { "system\n" });
                text_of(m.get("content"), &mut o, ids, images)?;
                o.s(ids.im_end); o.t("\n");
            }
            Some("tool") => {
                o.s(ids.im_start); o.t("tool\n");
                text_of(m.get("content"), &mut o, ids, images)?;
                o.t("\n"); o.s(ids.im_end); o.t("\n");
            }
            Some("assistant") => {
                let mut a = Answer::default();
                let flat = |v: Option<&Value>| -> Result<String> {
                    let mut t = Out::default();
                    text_of(v, &mut t, ids, &mut |_| bail!("images are not supported in assistant messages"))?;
                    Ok(t.0.into_iter().map(|p| if let P::T(s) = p { s } else { String::new() }).collect::<String>().trim().into())
                };
                a.reasoning = flat(m.get("reasoning_content").or(m.get("reasoning")))?;
                a.content = flat(m.get("content"))?;
                for c in m["tool_calls"].as_array().into_iter().flatten() {
                    let f = if c["function"].is_object() { &c["function"] } else { c };
                    let args = match &f["arguments"] {
                        Value::Object(m) => m.clone(),
                        Value::String(s) if s.trim().is_empty() => Map::new(),
                        Value::Null => Map::new(),
                        // cut or malformed arguments must not make the whole conversation unusable
                        Value::String(s) => match serde_json::from_str(s) { Ok(Value::Object(m)) => m, _ => Map::from_iter([("arguments".to_string(), json!(s))]) },
                        _ => bail!("tool call arguments must be a JSON object"),
                    };
                    a.calls.push(Call { id: String::new(), name: f["name"].as_str().unwrap_or("").into(), args });
                }
                o.s(ids.im_start); o.t("assistant\n"); o.s(ids.think);
                if let Some(t) = mem.map.get(&a.key(!a.reasoning.is_empty())) {
                    splice.push((o.0.len(), t));
                    o.s(ids.im_end);
                } else {
                    if !a.reasoning.is_empty() { o.t(&a.reasoning) }
                    o.s(ids.end_think);
                    if !a.content.is_empty() { o.t(&a.content) }
                    for c in &a.calls {
                        o.s(ids.call); o.t(&format!("\n<function={}>\n", c.name));
                        for (k, v) in &c.args { o.t(&format!("<parameter={k}>\n")); o.t(&v.as_str().map_or_else(|| dump(v), str::to_string)); o.t("\n</parameter>\n") }
                        o.t("</function>\n"); o.s(ids.end_call);
                    }
                    o.s(ids.im_end);
                }
                o.t("\n");
            }
            r => bail!("unexpected message role {r:?}"),
        }
    }
    o.s(ids.im_start); o.t("assistant\n"); o.s(ids.think);
    if effort == "off" { o.s(ids.end_think) }

    let mut p = Prompt { thinking: effort != "off", ..Default::default() };
    let mut sp = splice.into_iter().peekable();
    for (i, x) in o.0.into_iter().enumerate() {
        if let Some((_, t)) = sp.next_if(|s| s.0 == i) { p.tokens.extend(t) }
        match x {
            P::T(s) => tk.encode(&s, &mut p.tokens),
            P::S(id) => p.tokens.push(id),
            P::I(im) => { p.images.push((p.tokens.len(), im.clone())); p.tokens.extend(std::iter::repeat_n(ids.image, im.tokens())) }
        }
    }
    Ok(p)
}

#[derive(Debug, PartialEq)]
pub enum Delta { Reasoning(String), Content(String), Call(usize) }
#[derive(PartialEq, Clone, Copy)]
enum St { Think, Text, Call }
/// Incremental parser of the generated tokens.
pub struct Parser { st: St, buf: Vec<u8>, call: String, tools: HashMap<String, Value>, pub answer: Answer, lead: bool }

/// Splits off the longest valid UTF-8 prefix; bytes that can never complete become U+FFFD.
pub fn take_utf8(b: &mut Vec<u8>) -> String {
    let mut s = String::new();
    loop {
        match std::str::from_utf8(b) {
            Ok(t) => { s.push_str(t); b.clear(); return s }
            Err(e) => {
                let n = e.valid_up_to();
                s.push_str(std::str::from_utf8(&b[..n]).unwrap());
                let Some(bad) = e.error_len() else { b.drain(..n); return s };
                s.push('\u{fffd}');
                b.drain(..n + bad);
            }
        }
    }
}

impl Parser {
    pub fn new(thinking: bool, req: &Value) -> Parser {
        let tools = req["tools"].as_array().into_iter().flatten().filter_map(|t| { let f = if t["function"].is_object() { &t["function"] } else { t }; Some((f["name"].as_str()?.to_string(), f["parameters"]["properties"].clone())) }).collect();
        Parser { st: if thinking { St::Think } else { St::Text }, buf: vec![], call: String::new(), tools, answer: Answer::default(), lead: true }
    }
    pub fn push(&mut self, id: u32, tk: &Tokenizer, ids: &Ids, out: &mut Vec<Delta>) {
        let next = match self.st {
            St::Think if id == ids.end_think => Some(St::Text),
            St::Text if id == ids.call => Some(St::Call),
            St::Text if id == ids.think => Some(St::Think),
            St::Call if id == ids.end_call => Some(St::Text),
            _ => None,
        };
        let Some(next) = next else {
            if !tk.is_control(id) { self.buf.extend_from_slice(tk.bytes(id)); self.flush(out) }
            return;
        };
        self.flush(out);
        self.buf.clear();
        if self.st == St::Call { self.end_call(out) }
        self.st = next;
        self.lead = true;
    }
    /// Text completions: no structure, every token is content.
    pub fn push_raw(&mut self, id: u32, tk: &Tokenizer, out: &mut Vec<Delta>) {
        self.buf.extend_from_slice(tk.bytes(id));
        let s = take_utf8(&mut self.buf);
        if !s.is_empty() { out.push(Delta::Content(s)) }
    }
    fn flush(&mut self, out: &mut Vec<Delta>) {
        let mut s = take_utf8(&mut self.buf);
        if self.st == St::Call { self.call.push_str(&s); return }
        if self.lead { s = s.trim_start().to_string(); if s.is_empty() { return } self.lead = false }
        if s.is_empty() { return }
        if self.st == St::Think { self.answer.reasoning.push_str(&s); out.push(Delta::Reasoning(s)) } else { self.answer.content.push_str(&s); out.push(Delta::Content(s)) }
    }
    /// Call at the end of generation: a call cut by the token limit is still reported when it has a name.
    pub fn finish(&mut self, out: &mut Vec<Delta>) { if self.st == St::Call { self.end_call(out); self.st = St::Text } }
    fn end_call(&mut self, out: &mut Vec<Delta>) {
        let text = std::mem::take(&mut self.call);
        let Some(p) = text.find("<function=") else { return };
        let Some((name, mut rest)) = text[p + 10..].split_once('>') else { return };
        let name = name.trim().to_string();
        let props = self.tools.get(&name).cloned().unwrap_or(Value::Null);
        let mut args = Map::new();
        while let Some(p) = rest.find("<parameter=") {
            let Some((k, r)) = rest[p + 11..].split_once('>') else { break };
            // a value may itself contain the closing tag: it ends where a new parameter or the function end follows
            let mut end = None;
            for (i, _) in r.match_indices("</parameter>") {
                let a = r[i + 12..].trim_start();
                if a.is_empty() || a.starts_with("<parameter=") || a.starts_with("</function>") { end = Some(i); break }
            }
            let (v, tail) = match end { Some(i) => (&r[..i], &r[i + 12..]), None => (r, "") };
            let v = v.strip_prefix('\n').unwrap_or(v);
            let v = v.strip_suffix('\n').unwrap_or(v);
            args.insert(k.trim().into(), typed(v, &props[k.trim()]));
            rest = tail;
        }
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64;
        let id = format!("call_{:x}{:x}", t, N.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
        self.answer.calls.push(Call { id, name, args });
        out.push(Delta::Call(self.answer.calls.len() - 1));
    }
}
/// Parameters arrive as raw text; the schema tells whether they are strings.
fn typed(v: &str, schema: &Value) -> Value {
    let is = |t: &str| schema["type"] == t || schema["type"].as_array().is_some_and(|a| a.iter().any(|x| x == t));
    if is("string") || (schema["type"].is_null() && schema["enum"].is_array()) { return v.into() }
    match serde_json::from_str(v.trim()) {
        Ok(x) => x,
        Err(_) => match v.trim() { "True" => true.into(), "False" => false.into(), "None" => Value::Null, _ => v.into() },
    }
}
