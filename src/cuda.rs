//! Thin layer over the CUDA driver API and cuBLAS: raw FFI, error checks, typed launches.
use anyhow::{Result, bail};
use std::{cell::RefCell, collections::HashMap, ffi::{CStr, CString, c_char, c_void}, ptr::null_mut};

pub type Ptr = u64;
type H = *mut c_void;

#[link(name = "cuda")]
unsafe extern "C" {
    fn cuInit(f: u32) -> i32;
    fn cuDeviceGet(d: *mut i32, i: i32) -> i32;
    fn cuDevicePrimaryCtxSetFlags_v2(d: i32, f: u32) -> i32;
    fn cuDevicePrimaryCtxRetain(c: *mut H, d: i32) -> i32;
    fn cuCtxSetCurrent(c: H) -> i32;
    fn cuModuleLoadData(m: *mut H, p: *const u8) -> i32;
    fn cuModuleGetFunction(f: *mut H, m: H, n: *const c_char) -> i32;
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> i32;
    fn cuMemAlloc_v2(p: *mut Ptr, n: usize) -> i32;
    fn cuMemHostAlloc(p: *mut H, n: usize, f: u32) -> i32;
    fn cuMemFreeHost(p: *mut c_void) -> i32;
    fn cuMemHostRegister_v2(p: H, n: usize, f: u32) -> i32;
    fn cuMemcpyHtoDAsync_v2(d: Ptr, s: *const c_void, n: usize, st: H) -> i32;
    fn cuMemcpyDtoHAsync_v2(d: *mut c_void, s: Ptr, n: usize, st: H) -> i32;
    fn cuMemcpyDtoDAsync_v2(d: Ptr, s: Ptr, n: usize, st: H) -> i32;
    fn cuMemsetD8Async(d: Ptr, v: u8, n: usize, st: H) -> i32;
    fn cuStreamCreate(s: *mut H, f: u32) -> i32;
    fn cuStreamSynchronize(s: H) -> i32;
    fn cuStreamWaitEvent(s: H, e: H, f: u32) -> i32;
    fn cuEventCreate(e: *mut H, f: u32) -> i32;
    fn cuEventRecord(e: H, s: H) -> i32;
    fn cuEventQuery(e: H) -> i32;
    fn cuLaunchKernel(f: H, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, shm: u32, st: H, p: *mut *mut c_void, extra: *mut *mut c_void) -> i32;
    fn cuGetErrorString(e: i32, s: *mut *const c_char) -> i32;
}
#[link(name = "cublas")]
unsafe extern "C" {
    fn cublasCreate_v2(h: *mut H) -> i32;
    fn cublasSetStream_v2(h: H, s: H) -> i32;
    fn cublasGemmEx(h: H, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: *const f32, a: Ptr, at: i32, lda: i32, b: Ptr, bt: i32, ldb: i32, beta: *const f32, c: Ptr, ct: i32, ldc: i32, compute: i32, algo: i32) -> i32;
}

#[track_caller]
fn ck(e: i32) {
    if e != 0 {
        let mut s = std::ptr::null();
        unsafe { cuGetErrorString(e, &mut s) };
        let m = if s.is_null() { "?".into() } else { unsafe { CStr::from_ptr(s) }.to_string_lossy() };
        panic!("CUDA error {e}: {m}"); // the device state is unknown after an error, so there is no recovery
    }
}

#[derive(Clone, Copy)]
pub struct Stream(H);
#[derive(Clone, Copy)]
pub struct Event(H);

/// Kernel argument, always passed by address.
pub enum Arg { P(Ptr), I(i32), L(u64), F(f32) }
impl From<Ptr> for Arg { fn from(v: Ptr) -> Self { Arg::P(v) } }
impl From<i32> for Arg { fn from(v: i32) -> Self { Arg::I(v) } }
impl From<usize> for Arg { fn from(v: usize) -> Self { Arg::I(v as i32) } }
impl From<f32> for Arg { fn from(v: f32) -> Self { Arg::F(v) } }
#[macro_export]
macro_rules! args { ($($e:expr),* $(,)?) => { &[$($crate::cuda::Arg::from($e)),*] } }

// The driver API is thread-safe; the function table is only used by the engine thread.
unsafe impl Sync for Gpu {}
pub struct Gpu { ctx: H, module: H, blas: H, pub main: Stream, pub copy: Stream, funcs: RefCell<HashMap<&'static str, H>>, pub prof: Option<RefCell<HashMap<String, (u32, f64)>>> }

/// Page-locked host memory.
pub struct Pinned<T> { p: *mut T, n: usize }
unsafe impl<T> Send for Pinned<T> {}
unsafe impl<T> Sync for Pinned<T> {}
/// Page-locked memory cannot be swapped, so a leak here starves the whole system. Callers sync before dropping a buffer in use.
impl<T> Drop for Pinned<T> { fn drop(&mut self) { let e = unsafe { cuMemFreeHost(self.p as _) }; if e != 0 { eprintln!("warning: could not free pinned memory (CUDA error {e})") } } }
impl<T> std::ops::Deref for Pinned<T> { type Target = [T]; fn deref(&self) -> &[T] { unsafe { std::slice::from_raw_parts(self.p, self.n) } } }
impl<T> std::ops::DerefMut for Pinned<T> { fn deref_mut(&mut self) -> &mut [T] { unsafe { std::slice::from_raw_parts_mut(self.p, self.n) } } }

impl Gpu {
    pub fn new() -> Result<Gpu> {
        unsafe {
            if cuInit(0) != 0 { bail!("no usable NVIDIA driver") }
            let mut d = 0;
            ck(cuDeviceGet(&mut d, 0));
            let (mut ctx, mut module, mut blas) = (null_mut(), null_mut(), null_mut());
            cuDevicePrimaryCtxSetFlags_v2(d, 1); // spin when waiting: every layer syncs once
            ck(cuDevicePrimaryCtxRetain(&mut ctx, d));
            ck(cuCtxSetCurrent(ctx));
            ck(cuModuleLoadData(&mut module, include_bytes!(concat!(env!("OUT_DIR"), "/kernels.cubin")).as_ptr()));
            let (mut a, mut b) = (null_mut(), null_mut());
            ck(cuStreamCreate(&mut a, 1));
            ck(cuStreamCreate(&mut b, 1));
            ck(cublasCreate_v2(&mut blas));
            ck(cublasSetStream_v2(blas, a));
            Ok(Gpu { ctx, module, blas, main: Stream(a), copy: Stream(b), funcs: Default::default(), prof: std::env::var("RUXI_PROF").is_ok().then(Default::default) })
        }
    }
    /// Must run on each thread that uses the GPU.
    pub fn bind(&self) { ck(unsafe { cuCtxSetCurrent(self.ctx) }) }
    pub fn mem_free(&self) -> usize { let (mut f, mut t) = (0, 0); ck(unsafe { cuMemGetInfo_v2(&mut f, &mut t) }); f }
    pub fn alloc(&self, n: usize) -> Ptr { let mut p = 0; ck(unsafe { cuMemAlloc_v2(&mut p, n.max(1)) }); p }
    pub fn pinned<T: Copy>(&self, n: usize) -> Pinned<T> {
        let mut p = null_mut();
        ck(unsafe { cuMemHostAlloc(&mut p, (n * size_of::<T>()).max(1), 0) });
        unsafe { std::ptr::write_bytes(p as *mut u8, 0, n * size_of::<T>()) };
        Pinned { p: p as *mut T, n }
    }
    /// Pins existing memory for DMA. False when the system refuses: copies then go through the driver's bounce buffer.
    pub fn register(&self, p: *mut u8, n: usize) -> bool { unsafe { cuMemHostRegister_v2(p as _, n, 0) == 0 } }
    pub fn zero(&self, p: Ptr, n: usize) { self.fill(p, 0, n) }
    pub fn fill(&self, p: Ptr, byte: u8, n: usize) { ck(unsafe { cuMemsetD8Async(p, byte, n, self.main.0) }) }
    /// The source must stay alive and unchanged until the stream has run the copy.
    pub fn upload<T>(&self, st: Stream, d: Ptr, s: &[T]) { if !s.is_empty() { ck(unsafe { cuMemcpyHtoDAsync_v2(d, s.as_ptr() as _, size_of_val(s), st.0) }) } }
    pub fn download<T>(&self, st: Stream, d: &mut [T], s: Ptr) { if !d.is_empty() { ck(unsafe { cuMemcpyDtoHAsync_v2(d.as_mut_ptr() as _, s, size_of_val(d), st.0) }) } }
    pub fn copy(&self, d: Ptr, s: Ptr, n: usize) { ck(unsafe { cuMemcpyDtoDAsync_v2(d, s, n, self.main.0) }) }
    pub fn sync(&self, s: Stream) { ck(unsafe { cuStreamSynchronize(s.0) }) }
    pub fn event(&self) -> Event { let mut e = null_mut(); ck(unsafe { cuEventCreate(&mut e, 2) }); Event(e) }
    pub fn record(&self, e: Event, s: Stream) { ck(unsafe { cuEventRecord(e.0, s.0) }) }
    pub fn wait_on(&self, s: Stream, e: Event) { ck(unsafe { cuStreamWaitEvent(s.0, e.0, 0) }) }
    pub fn done(&self, e: Event) -> bool { match unsafe { cuEventQuery(e.0) } { 600 => false, r => { ck(r); true } } }
    pub fn spin(&self, e: Event) { while !self.done(e) { std::hint::spin_loop() } }

    fn func(&self, name: &'static str) -> H {
        *self.funcs.borrow_mut().entry(name).or_insert_with(|| {
            let (mut f, n) = (null_mut(), CString::new(name).unwrap());
            let e = unsafe { cuModuleGetFunction(&mut f, self.module, n.as_ptr()) };
            assert!(e == 0, "kernel {name} is missing");
            f
        })
    }
    pub fn run(&self, name: &'static str, grid: (usize, usize), block: u32, args: &[Arg]) {
        if grid.0 == 0 || grid.1 == 0 { return }
        let mut p = [null_mut(); 20];
        for (i, a) in args.iter().enumerate() {
            p[i] = match a { Arg::P(v) | Arg::L(v) => v as *const _ as _, Arg::I(v) => v as *const _ as _, Arg::F(v) => v as *const _ as _ };
        }
        let t0 = self.prof.as_ref().map(|_| { self.sync(self.main); std::time::Instant::now() });
        let e = unsafe { cuLaunchKernel(self.func(name), grid.0 as u32, grid.1 as u32, 1, block, 1, 1, 0, self.main.0, p.as_mut_ptr(), null_mut()) };
        if e != 0 { eprintln!("launch of {name} failed, grid {grid:?}"); }
        ck(e);
        if let Some(t0) = t0 {
            let dims: Vec<String> = if name.starts_with("mm_") { args[4..6].iter().map(|a| if let Arg::I(v) = a { v.to_string() } else { String::new() }).collect() } else { vec![] };
            self.log(format!("{name} {}", dims.join("x")), t0);
        }
    }
    /// Profiling waits for every kernel: it slows everything down and includes about 5 us of launch time per call.
    fn log(&self, name: String, t0: std::time::Instant) {
        let e = unsafe { cuStreamSynchronize(self.main.0) };
        assert!(e == 0, "CUDA error {e} in {name}");
        let mut p = self.prof.as_ref().unwrap().borrow_mut();
        let e = p.entry(name).or_default();
        e.0 += 1;
        e.1 += t0.elapsed().as_secs_f64();
    }
    /// y[n][m] = alpha * x[n][k] . w[m][k]^T with f16 inputs; the result is f32.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(&self, w: Ptr, x: Ptr, y: Ptr, m: usize, n: usize, k: usize, ldx: usize, ldy: usize, alpha: f32) {
        self.gemm_ex(true, w, k, x, ldx, y, ldy, m, n, k, alpha)
    }
    /// Column-major C(m,n) = alpha * op(A) * B(k,n).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_ex(&self, ta: bool, a: Ptr, lda: usize, b: Ptr, ldb: usize, c: Ptr, ldc: usize, m: usize, n: usize, k: usize, alpha: f32) {
        let t0 = self.prof.as_ref().map(|_| { self.sync(self.main); std::time::Instant::now() });
        let e = unsafe { cublasGemmEx(self.blas, ta as i32, 0, m as i32, n as i32, k as i32, &alpha, a, 2, lda as i32, b, 2, ldb as i32, &0.0, c, 0, ldc as i32, 77, -1) };
        assert!(e == 0, "cublasGemmEx failed with status {e}");
        if let Some(t0) = t0 { self.log(format!("gemm {k}x{m}"), t0) }
    }
}
