//! GGUF reader: metadata plus the location of every tensor. Data is read on demand.
use anyhow::{Context, Result, bail, ensure};
use std::{collections::HashMap, fs::File, io::{BufReader, Read, Seek}, os::unix::fs::FileExt, path::Path, sync::Arc};

#[derive(Debug, Clone)]
pub enum Val { U(u64), F(f64), S(String), A(Vec<Val>) }

#[derive(Clone)]
pub struct Tensor { pub file: Arc<File>, pub off: u64, pub dims: Vec<usize>, pub ty: u32 }
pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q4_0: u32 = 2;
pub const Q8_0: u32 = 8;
pub const Q4_K: u32 = 12;
pub const IQ4_NL: u32 = 20;
pub const BF16: u32 = 30;

/// Tensor data mapped from its file: the kernel can drop the pages when memory runs short.
pub struct Mapped { p: *const u8, n: usize }
unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}
impl std::ops::Deref for Mapped { type Target = [u8]; fn deref(&self) -> &[u8] { unsafe { std::slice::from_raw_parts(self.p, self.n) } } }

impl Tensor {
    /// The mapping lives as long as the process. `random` turns read-ahead off.
    pub fn map(&self, random: bool) -> Result<Mapped> {
        use std::os::fd::AsRawFd;
        let start = self.off / 4096 * 4096;
        let skip = (self.off - start) as usize;
        let n = skip + self.bytes();
        ensure!(start + n as u64 <= self.file.metadata()?.len(), "truncated GGUF file");
        let p = unsafe { libc::mmap(std::ptr::null_mut(), n, libc::PROT_READ, libc::MAP_SHARED, self.file.as_raw_fd(), start as i64) };
        ensure!(p != libc::MAP_FAILED, "cannot map a tensor");
        if random { unsafe { libc::madvise(p, n, libc::MADV_RANDOM) }; }
        Ok(Mapped { p: unsafe { (p as *const u8).add(skip) }, n: self.bytes() })
    }
    pub fn elems(&self) -> usize { self.dims.iter().product() }
    pub fn bytes(&self) -> usize {
        let n = self.elems();
        match self.ty { F32 => n * 4, F16 | BF16 => n * 2, Q4_0 | IQ4_NL => n / 32 * 18, Q8_0 => n / 32 * 34, Q4_K => n / 256 * 144, t => panic!("unsupported tensor type {t}") }
    }
    pub fn read(&self) -> Result<Vec<u8>> { let mut v = vec![0; self.bytes()]; self.file.read_exact_at(&mut v, self.off)?; Ok(v) }
    pub fn read_f32(&self) -> Result<Vec<f32>> {
        let b = self.read()?;
        Ok(match self.ty {
            F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            BF16 => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            t => bail!("read_f32 on type {t}"),
        })
    }
}

#[derive(Default)]
pub struct Gguf { pub meta: HashMap<String, Val>, pub tensors: HashMap<String, Tensor> }

struct R(BufReader<File>);
impl R {
    fn n<const N: usize>(&mut self) -> Result<[u8; N]> { let mut b = [0; N]; self.0.read_exact(&mut b)?; Ok(b) }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.n()?)) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.n()?)) }
    fn s(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        ensure!(n < 1 << 28, "corrupt GGUF string");
        let mut b = vec![0; n];
        self.0.read_exact(&mut b)?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
    fn val(&mut self, t: u32) -> Result<Val> {
        Ok(match t {
            0 | 7 => Val::U(self.n::<1>()?[0] as u64),
            1 => Val::U(self.n::<1>()?[0] as i8 as u64),
            2 => Val::U(u16::from_le_bytes(self.n()?) as u64),
            3 => Val::U(i16::from_le_bytes(self.n()?) as u64),
            4 => Val::U(self.u32()? as u64),
            5 => Val::U(self.u32()? as i32 as u64),
            6 => Val::F(f32::from_le_bytes(self.n()?) as f64),
            8 => Val::S(self.s()?),
            9 => { let (t, n) = (self.u32()?, self.u64()?); Val::A((0..n).map(|_| self.val(t)).collect::<Result<_>>()?) }
            10 | 11 => Val::U(self.u64()?),
            12 => Val::F(f64::from_le_bytes(self.n()?)),
            _ => bail!("unknown GGUF value type {t}"),
        })
    }
}

impl Gguf {
    /// Adds the content of one file; call it once per split.
    pub fn add(&mut self, path: &Path) -> Result<()> {
        let file = Arc::new(File::open(path).with_context(|| format!("cannot open {}", path.display()))?);
        let mut r = R(BufReader::new(file.try_clone()?));
        ensure!(&r.n::<4>()? == b"GGUF", "{} is not a GGUF file", path.display());
        r.u32()?;
        let (nt, nk) = (r.u64()?, r.u64()?);
        for _ in 0..nk { let (k, t) = (r.s()?, r.u32()?); let v = r.val(t)?; self.meta.insert(k, v); }
        let mut list = vec![];
        for _ in 0..nt {
            let name = r.s()?;
            let nd = r.u32()?;
            let dims = (0..nd).map(|_| Ok(r.u64()? as usize)).collect::<Result<_>>()?;
            list.push((name, dims, r.u32()?, r.u64()?));
        }
        let base = r.0.stream_position()?.next_multiple_of(32);
        for (name, dims, ty, off) in list { self.tensors.insert(name, Tensor { file: file.clone(), off: base + off, dims, ty }); }
        Ok(())
    }
    pub fn t(&self, name: &str) -> Result<&Tensor> { self.tensors.get(name).with_context(|| format!("tensor {name} is missing")) }
    pub fn u(&self, k: &str) -> Result<u64> { match self.meta.get(k) { Some(Val::U(v)) => Ok(*v), _ => bail!("key {k} is missing") } }
    pub fn s(&self, k: &str) -> Result<&str> { match self.meta.get(k) { Some(Val::S(v)) => Ok(v), _ => bail!("key {k} is missing") } }
    pub fn arr(&self, k: &str) -> Result<&[Val]> { match self.meta.get(k) { Some(Val::A(v)) => Ok(v), _ => bail!("key {k} is missing") } }
    pub fn us(&self, k: &str) -> Result<Vec<u64>> { self.arr(k)?.iter().map(|v| match v { Val::U(x) => Ok(*x), _ => bail!("{k} is not an integer array") }).collect() }
}
