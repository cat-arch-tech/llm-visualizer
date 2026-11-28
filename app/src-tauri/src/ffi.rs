// SPDX-License-Identifier: AGPL-3.0-or-later

//! Strict C17/C23 FFI bindings to `include/modelviz.h` (`libmodelviz`).

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;

#[repr(C)]
pub struct MvContext {
    _private: [u8; 0],
}

#[repr(C)]
pub struct MvModel {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MvStatusCode {
    Ok = 0,
    InvalidArgument = 1,
    IoError = 2,
    OutOfRange = 3,
    UnsupportedFormat = 4,
    CorruptHeader = 5,
    JsonError = 6,
    HttpError = 7,
    NotFound = 8,
    OutOfMemory = 9,
    InternalError = 10,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub enum MvFileBackend {
    Auto = 0,
    Mmap = 1,
    Stdio = 2,
}

#[repr(C)]
pub struct MvOpenOptions {
    pub struct_size: u32,
    pub file_backend: MvFileBackend,
    pub format_hint: *const c_char,
    pub hf_token: *const c_char,
    pub hf_endpoint: *const c_char,
    pub max_inline_array_elements: u32,
    pub retain_full_arrays: bool,
}

#[repr(C)]
pub struct MvMemoryRequest {
    pub struct_size: u32,
    pub context_length: u64,
    pub batch_size: u64,
    pub kv_cache_dtype: *const c_char,
    pub state_dtype: *const c_char,
}

extern "C" {
    pub fn mv_open_options_init(out_options: *mut MvOpenOptions);
    pub fn mv_memory_request_init(out_req: *mut MvMemoryRequest);
    pub fn mv_context_create(out_ctx: *mut *mut MvContext) -> MvStatusCode;
    pub fn mv_context_destroy(ctx: *mut MvContext);
    pub fn mv_context_last_error_message(ctx: *const MvContext) -> *const c_char;

    pub fn mv_open_path(
        ctx: *mut MvContext,
        utf8_path: *const c_char,
        options: *const MvOpenOptions,
        out_model: *mut *mut MvModel,
    ) -> MvStatusCode;

    pub fn mv_open_hf_repo(
        ctx: *mut MvContext,
        utf8_repo_or_url: *const c_char,
        options: *const MvOpenOptions,
        out_model: *mut *mut MvModel,
    ) -> MvStatusCode;

    pub fn mv_open_fd(
        ctx: *mut MvContext,
        fd: c_int,
        source_label: *const c_char,
        options: *const MvOpenOptions,
        out_model: *mut *mut MvModel,
    ) -> MvStatusCode;

    pub fn mv_open_buffer(
        ctx: *mut MvContext,
        data: *const c_void,
        size: usize,
        source_label: *const c_char,
        options: *const MvOpenOptions,
        out_model: *mut *mut MvModel,
    ) -> MvStatusCode;

    pub fn mv_model_destroy(model: *mut MvModel);

    pub fn mv_model_to_json(
        model: *const MvModel,
        pretty: bool,
        out_utf8_json: *mut *mut c_char,
        out_length: *mut usize,
    ) -> MvStatusCode;

    pub fn mv_model_reconstruct_graph_json(
        model: *const MvModel,
        rules_dir_utf8: *const c_char,
        pretty: bool,
        out_utf8_json: *mut *mut c_char,
        out_length: *mut usize,
    ) -> MvStatusCode;

    pub fn mv_model_estimate_memory_json(
        model: *const MvModel,
        rules_dir_utf8: *const c_char,
        request: *const MvMemoryRequest,
        pretty: bool,
        out_utf8_json: *mut *mut c_char,
        out_length: *mut usize,
    ) -> MvStatusCode;

    pub fn mv_string_free(s: *mut c_char);
}

pub struct SafeContext {
    ptr: *mut MvContext,
}

unsafe impl Send for SafeContext {}

impl SafeContext {
    pub fn new() -> Result<Self, String> {
        let mut ptr: *mut MvContext = ptr::null_mut();
        let st = unsafe { mv_context_create(&mut ptr) };
        if st != MvStatusCode::Ok || ptr.is_null() {
            return Err(format!("mv_context_create failed: {:?}", st));
        }
        Ok(Self { ptr })
    }

    pub fn last_error(&self) -> String {
        unsafe {
            let p = mv_context_last_error_message(self.ptr);
            if p.is_null() {
                "Unknown error".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    pub fn as_mut_ptr(&mut self) -> *mut MvContext {
        self.ptr
    }
}

impl Drop for SafeContext {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { mv_context_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct SafeModel {
    ptr: *mut MvModel,
}

unsafe impl Send for SafeModel {}

impl SafeModel {
    pub fn open_local(ctx: &mut SafeContext, utf8_path: &str) -> Result<Self, String> {
        let c_path = CString::new(utf8_path).map_err(|_| "Path contains interior NUL")?;
        let mut opts = std::mem::MaybeUninit::<MvOpenOptions>::uninit();
        let mut model: *mut MvModel = ptr::null_mut();
        let st = unsafe {
            mv_open_options_init(opts.as_mut_ptr());
            let opts = opts.assume_init();
            mv_open_path(ctx.as_mut_ptr(), c_path.as_ptr(), &opts, &mut model)
        };
        if st != MvStatusCode::Ok || model.is_null() {
            return Err(ctx.last_error());
        }
        Ok(Self { ptr: model })
    }

    pub fn open_hf(
        ctx: &mut SafeContext,
        repo_or_url: &str,
        hf_token: Option<&str>,
    ) -> Result<Self, String> {
        let c_repo = CString::new(repo_or_url).map_err(|_| "Repo URL contains interior NUL")?;
        let c_token = match hf_token {
            Some(t) if !t.is_empty() => {
                Some(CString::new(t).map_err(|_| "HF token contains interior NUL")?)
            }
            _ => None,
        };
        let mut opts = std::mem::MaybeUninit::<MvOpenOptions>::uninit();
        let mut model: *mut MvModel = ptr::null_mut();
        let st = unsafe {
            mv_open_options_init(opts.as_mut_ptr());
            let mut opts = opts.assume_init();
            if let Some(ref tok) = c_token {
                opts.hf_token = tok.as_ptr();
            }
            mv_open_hf_repo(ctx.as_mut_ptr(), c_repo.as_ptr(), &opts, &mut model)
        };
        if st != MvStatusCode::Ok || model.is_null() {
            return Err(ctx.last_error());
        }
        Ok(Self { ptr: model })
    }

    pub fn to_json(&self) -> Result<String, String> {
        let mut out_ptr: *mut c_char = ptr::null_mut();
        let mut out_len: usize = 0;
        let st = unsafe { mv_model_to_json(self.ptr, false, &mut out_ptr, &mut out_len) };
        if st != MvStatusCode::Ok || out_ptr.is_null() {
            return Err(format!("mv_model_to_json failed: {:?}", st));
        }
        let s = unsafe {
            let bytes = std::slice::from_raw_parts(out_ptr as *const u8, out_len);
            let res = String::from_utf8_lossy(bytes).into_owned();
            mv_string_free(out_ptr);
            res
        };
        Ok(s)
    }

    pub fn reconstruct_graph_json(&self, rules_dir: &str) -> Result<String, String> {
        let c_dir = CString::new(rules_dir).map_err(|_| "Rules dir contains interior NUL")?;
        let mut out_ptr: *mut c_char = ptr::null_mut();
        let mut out_len: usize = 0;
        let st = unsafe {
            mv_model_reconstruct_graph_json(
                self.ptr,
                c_dir.as_ptr(),
                false,
                &mut out_ptr,
                &mut out_len,
            )
        };
        if st != MvStatusCode::Ok || out_ptr.is_null() {
            return Err(format!("mv_model_reconstruct_graph_json failed: {:?}", st));
        }
        let s = unsafe {
            let bytes = std::slice::from_raw_parts(out_ptr as *const u8, out_len);
            let res = String::from_utf8_lossy(bytes).into_owned();
            mv_string_free(out_ptr);
            res
        };
        Ok(s)
    }

    pub fn estimate_memory_json(
        &self,
        rules_dir: &str,
        context_length: u64,
        batch_size: u64,
        kv_cache_dtype: &str,
        state_dtype: &str,
    ) -> Result<String, String> {
        let c_dir = CString::new(rules_dir).map_err(|_| "Rules dir contains interior NUL")?;
        let c_kv = CString::new(kv_cache_dtype).map_err(|_| "Invalid kv_cache_dtype")?;
        let c_st = CString::new(state_dtype).map_err(|_| "Invalid state_dtype")?;
        let mut req = std::mem::MaybeUninit::<MvMemoryRequest>::uninit();
        let mut out_ptr: *mut c_char = ptr::null_mut();
        let mut out_len: usize = 0;
        let st = unsafe {
            mv_memory_request_init(req.as_mut_ptr());
            let mut req = req.assume_init();
            req.context_length = context_length;
            req.batch_size = batch_size;
            req.kv_cache_dtype = c_kv.as_ptr();
            req.state_dtype = c_st.as_ptr();
            mv_model_estimate_memory_json(
                self.ptr,
                c_dir.as_ptr(),
                &req,
                false,
                &mut out_ptr,
                &mut out_len,
            )
        };
        if st != MvStatusCode::Ok || out_ptr.is_null() {
            return Err(format!("mv_model_estimate_memory_json failed: {:?}", st));
        }
        let s = unsafe {
            let bytes = std::slice::from_raw_parts(out_ptr as *const u8, out_len);
            let res = String::from_utf8_lossy(bytes).into_owned();
            mv_string_free(out_ptr);
            res
        };
        Ok(s)
    }
}

impl Drop for SafeModel {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { mv_model_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}
