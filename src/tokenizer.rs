//! Byte-level BPE of Qwen4 with a hand-written pre-tokenizer (no regex engine).
use crate::gguf::{Gguf, Val};
use anyhow::{Context, Result};
use std::collections::HashMap;
use unicode_general_category::{GeneralCategory as C, get_general_category};

pub struct Tokenizer { bytes: Vec<Vec<u8>>, ids: HashMap<Vec<u8>, u32>, merges: HashMap<(u32, u32), (u32, u32)>, byte_id: [u32; 256], special: Vec<(String, u32)>, control: Vec<bool> }

#[derive(PartialEq, Clone, Copy)]
enum K { L, M, N, Space, Nl, Other }
fn kind(c: char) -> K {
    if c == '\r' || c == '\n' { return K::Nl }
    if c.is_ascii() { return if c.is_ascii_alphabetic() { K::L } else if c.is_ascii_digit() { K::N } else if c.is_whitespace() { K::Space } else { K::Other } }
    if c.is_whitespace() { return K::Space }
    match get_general_category(c) {
        C::UppercaseLetter | C::LowercaseLetter | C::TitlecaseLetter | C::ModifierLetter | C::OtherLetter => K::L,
        C::NonspacingMark | C::SpacingMark | C::EnclosingMark => K::M,
        C::DecimalNumber | C::LetterNumber | C::OtherNumber => K::N,
        _ => K::Other,
    }
}

/// Length in chars of the first piece of `s` (chars with their kinds):
/// (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} | ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
fn piece(s: &[(usize, char, K)]) -> usize {
    let k = |i: usize| s.get(i).map(|x| x.2);
    let lm = |i| matches!(k(i), Some(K::L | K::M));
    if s[0].1 == '\'' {
        let lo = |i: usize| s.get(i).map(|x| if x.1 == 'ſ' { 's' } else { x.1.to_ascii_lowercase() });
        match (lo(1), lo(2)) {
            (Some('s' | 't' | 'm' | 'd'), _) => return 2,
            (Some('r' | 'v'), Some('e')) | (Some('l'), Some('l')) => return 3,
            _ => {}
        }
    }
    let run = |mut i: usize, f: &dyn Fn(K) -> bool| { while k(i).is_some_and(f) { i += 1 } i };
    let start = if lm(0) { Some(0) } else if !matches!(s[0].2, K::Nl | K::N) && lm(1) { Some(1) } else { None };
    if let Some(i) = start { return run(i, &|x| matches!(x, K::L | K::M)) }
    if s[0].2 == K::N { return 1 }
    let i = (s[0].1 == ' ') as usize;
    if k(i) == Some(K::Other) { let j = run(i, &|x| x == K::Other); return run(j, &|x| x == K::Nl) }
    let end = run(0, &|x| matches!(x, K::Space | K::Nl));
    if let Some(p) = (0..end).rev().find(|&i| s[i].2 == K::Nl) { return p + 1 }
    if end == s.len() || end == 1 { end } else { end - 1 }
}

impl Tokenizer {
    pub fn new(g: &Gguf) -> Result<Tokenizer> {
        // GPT-2 byte alphabet
        let mut dec = HashMap::new();
        let mut n = 0;
        for b in 0..256u32 {
            let keep = matches!(b, 33..=126 | 161..=172 | 174..=255);
            dec.insert(char::from_u32(if keep { b } else { n += 1; 255 + n }).unwrap(), b as u8);
        }
        let types = g.us("tokenizer.ggml.token_type")?;
        let (mut bytes, mut ids, mut special, mut control) = (vec![], HashMap::new(), vec![], vec![]);
        for (i, v) in g.arr("tokenizer.ggml.tokens")?.iter().enumerate() {
            let Val::S(s) = v else { continue };
            let sp = types[i] != 1;
            let b: Vec<u8> = if sp { s.as_bytes().to_vec() } else { s.chars().map(|c| dec.get(&c).copied().unwrap_or(b'?')).collect() };
            if sp { special.push((s.clone(), i as u32)) } else { ids.insert(b.clone(), i as u32); }
            control.push(types[i] == 3);
            bytes.push(b);
        }
        special.sort_by_key(|x| std::cmp::Reverse(x.0.len()));
        let mut merges = HashMap::new();
        for (r, v) in g.arr("tokenizer.ggml.merges")?.iter().enumerate() {
            let Val::S(s) = v else { continue };
            let (a, b) = s.split_once(' ').context("bad merge")?;
            let f = |x: &str| x.chars().map(|c| dec[&c]).collect::<Vec<u8>>();
            let (a, b) = (f(a), f(b));
            let ab = [a.as_slice(), &b].concat();
            if let (Some(&x), Some(&y), Some(&z)) = (ids.get(&a), ids.get(&b), ids.get(&ab)) { merges.entry((x, y)).or_insert((r as u32, z)); }
        }
        let mut byte_id = [0; 256];
        for b in 0..256 { byte_id[b] = *ids.get(&vec![b as u8]).context("byte token missing")? }
        Ok(Tokenizer { bytes, ids, merges, byte_id, special, control })
    }
    pub fn bytes(&self, id: u32) -> &[u8] { self.bytes.get(id as usize).map_or(&[], |v| v) }
    pub fn is_control(&self, id: u32) -> bool { self.control.get(id as usize).copied().unwrap_or(false) }
    pub fn special(&self, s: &str) -> u32 { self.special.iter().find(|x| x.0 == s).unwrap_or_else(|| panic!("no special token {s}")).1 }

    /// Plain text: special tokens written in it stay text.
    pub fn encode(&self, text: &str, out: &mut Vec<u32>) {
        let ch: Vec<(usize, char, K)> = text.char_indices().map(|(i, c)| (i, c, kind(c))).collect();
        let mut i = 0;
        while i < ch.len() {
            let n = piece(&ch[i..]);
            let end = ch.get(i + n).map_or(text.len(), |c| c.0);
            self.bpe(&text.as_bytes()[ch[i].0..end], out);
            i += n;
        }
    }
    /// Also recognises special tokens.
    pub fn encode_special(&self, mut text: &str, out: &mut Vec<u32>) {
        while !text.is_empty() {
            match self.special.iter().filter_map(|(s, id)| text.find(s.as_str()).map(|p| (p, std::cmp::Reverse(s.len()), *id))).min() {
                Some((p, n, id)) => { self.encode(&text[..p], out); out.push(id); text = &text[p + n.0..] }
                None => return self.encode(text, out),
            }
        }
    }
    fn bpe(&self, w: &[u8], out: &mut Vec<u32>) {
        if let Some(&id) = self.ids.get(w) { return out.push(id) }
        let base = out.len();
        out.extend(w.iter().map(|&b| self.byte_id[b as usize]));
        loop {
            let best = (base..out.len() - 1).filter_map(|i| self.merges.get(&(out[i], out[i + 1])).map(|&(r, id)| (r, i, id))).min();
            let Some((_, i, id)) = best else { return };
            out[i] = id;
            out.remove(i + 1);
        }
    }
}
