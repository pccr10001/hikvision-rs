//! Global Media Foundation & shared D3D11 runtime singleton.

use std::cell::Cell;
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Foundation::{RPC_E_CHANGED_MODE, S_FALSE, S_OK};
use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_10_0, D3D_FEATURE_LEVEL_10_1,
    D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1,
};
use windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Multithread, ID3D11Resource,
    ID3D11Texture2D, D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
    D3D11_CREATE_DEVICE_VIDEO_SUPPORT, D3D11_MAPPED_SUBRESOURCE, D3D11_MAP_READ, D3D11_SDK_VERSION,
    D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8X8_UNORM, DXGI_FORMAT_NV12,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
};
use windows::Win32::Media::MediaFoundation::{
    IMFDXGIDeviceManager, MFCreateDXGIDeviceManager, MFStartup, MFSTARTUP_NOSOCKET, MF_VERSION,
};
use windows::Win32::System::Com::{CoInitializeEx, COINIT_MULTITHREADED};

use crate::MftError;

thread_local! {
    static THREAD_COM_INITIALIZED: Cell<bool> = const { Cell::new(false) };
}

/// Ensures COM is initialized on the calling thread (`COINIT_MULTITHREADED`,
/// tolerating `RPC_E_CHANGED_MODE` if the caller already initialized STA).
pub(crate) fn ensure_com_initialized() -> Result<(), MftError> {
    THREAD_COM_INITIALIZED.with(|flag| {
        if flag.get() {
            return Ok(());
        }
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        if hr == S_OK || hr == S_FALSE || hr == RPC_E_CHANGED_MODE {
            flag.set(true);
            Ok(())
        } else {
            Err(MftError::Windows(format!(
                "CoInitializeEx failed: 0x{:08X}",
                hr.0 as u32
            )))
        }
    })
}

/// Reusable per-decoder D3D11 staging texture cache.
pub(crate) struct StagingTexture {
    pub texture: ID3D11Texture2D,
    pub device_raw: usize,
    pub width: u32,
    pub height: u32,
    pub format: DXGI_FORMAT,
}

/// Metadata for a CPU-mapped copy of a D3D11 texture read back into a byte buffer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReadbackSurface {
    pub width: u32,
    pub height: u32,
    pub format: DXGI_FORMAT,
    pub row_pitch: u32,
}

struct SharedD3D11 {
    device: ID3D11Device,
    context: Mutex<ID3D11DeviceContext>,
    dxgi_manager: IMFDXGIDeviceManager,
}

/// Process-wide Media Foundation & shared D3D11 video runtime.
///
/// Shares a single multithread-protected `ID3D11Device`, immediate `ID3D11DeviceContext`,
/// and `IMFDXGIDeviceManager` across all `MftDecoder` instances so concurrent 16-channel
/// playback uses minimal GPU memory and never races on the immediate context.
pub struct MftRuntime {
    d3d11: Option<SharedD3D11>,
}

// SAFETY:
// - `ID3D11Device` and `ID3D11DeviceContext` are `Send + Sync` (and immediate-context
//   operations are additionally serialized through `Mutex<ID3D11DeviceContext>` with
//   `ID3D11Multithread::SetMultithreadProtected(true)` enabled).
// - `IMFDXGIDeviceManager` is Microsoft's free-threaded cross-thread DXGI device manager
//   specifically designed to be shared across Media Foundation threads.
unsafe impl Send for MftRuntime {}
unsafe impl Sync for MftRuntime {}

static GLOBAL_RUNTIME: OnceLock<Result<Arc<MftRuntime>, String>> = OnceLock::new();

impl MftRuntime {
    /// Initializes (once per process) and returns the global `MftRuntime`.
    pub fn global() -> Result<Arc<MftRuntime>, MftError> {
        ensure_com_initialized()?;
        let res = GLOBAL_RUNTIME.get_or_init(|| Self::init_once().map(Arc::new));
        match res {
            Ok(rt) => Ok(Arc::clone(rt)),
            Err(msg) => Err(MftError::Windows(msg.clone())),
        }
    }

    fn init_once() -> Result<Self, String> {
        ensure_com_initialized().map_err(|e| e.to_string())?;

        unsafe {
            MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET)
                .map_err(|e| format!("MFStartup failed: {e}"))?;
        }

        let d3d11 = Self::try_create_d3d11().ok();
        Ok(Self { d3d11 })
    }

    fn try_create_d3d11() -> Result<SharedD3D11, String> {
        let flags = D3D11_CREATE_DEVICE_VIDEO_SUPPORT | D3D11_CREATE_DEVICE_BGRA_SUPPORT;
        let levels_11_1 = [
            D3D_FEATURE_LEVEL_11_1,
            D3D_FEATURE_LEVEL_11_0,
            D3D_FEATURE_LEVEL_10_1,
            D3D_FEATURE_LEVEL_10_0,
        ];
        let levels_11_0 = [
            D3D_FEATURE_LEVEL_11_0,
            D3D_FEATURE_LEVEL_10_1,
            D3D_FEATURE_LEVEL_10_0,
        ];

        let mut device: Option<ID3D11Device> = None;
        let mut context: Option<ID3D11DeviceContext> = None;

        let create_res = unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                None,
                flags,
                Some(&levels_11_1),
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )
            .or_else(|_| {
                device = None;
                context = None;
                D3D11CreateDevice(
                    None,
                    D3D_DRIVER_TYPE_HARDWARE,
                    None,
                    flags,
                    Some(&levels_11_0),
                    D3D11_SDK_VERSION,
                    Some(&mut device),
                    None,
                    Some(&mut context),
                )
            })
        };

        create_res.map_err(|e| format!("D3D11CreateDevice failed: {e}"))?;

        let device = device.ok_or_else(|| "D3D11CreateDevice returned null device".to_string())?;
        let context =
            context.ok_or_else(|| "D3D11CreateDevice returned null immediate context".to_string())?;

        // Enable D3D11/D3D10 multithread protection (ID3D11Multithread shares the exact IID
        // of ID3D10Multithread: 9B7E4E00-342C-4106-A19F-4F2704F689F0).
        if let Ok(mt) = device.cast::<ID3D11Multithread>() {
            unsafe {
                let _ = mt.SetMultithreadProtected(true);
            }
        } else if let Ok(mt) = context.cast::<ID3D11Multithread>() {
            unsafe {
                let _ = mt.SetMultithreadProtected(true);
            }
        }

        let mut reset_token: u32 = 0;
        let mut dxgi_manager: Option<IMFDXGIDeviceManager> = None;
        unsafe {
            MFCreateDXGIDeviceManager(&mut reset_token, &mut dxgi_manager)
                .map_err(|e| format!("MFCreateDXGIDeviceManager failed: {e}"))?;
        }
        let dxgi_manager = dxgi_manager
            .ok_or_else(|| "MFCreateDXGIDeviceManager returned null manager".to_string())?;

        unsafe {
            dxgi_manager
                .ResetDevice(&device, reset_token)
                .map_err(|e| format!("IMFDXGIDeviceManager::ResetDevice failed: {e}"))?;
        }

        Ok(SharedD3D11 {
            device,
            context: Mutex::new(context),
            dxgi_manager,
        })
    }

    /// Returns `true` if a shared hardware D3D11 device and DXGI device manager are active.
    pub fn has_d3d11(&self) -> bool {
        self.d3d11.is_some()
    }

    /// Returns the shared `IMFDXGIDeviceManager`, if D3D11 acceleration is available.
    pub(crate) fn dxgi_manager(&self) -> Option<&IMFDXGIDeviceManager> {
        self.d3d11.as_ref().map(|d| &d.dxgi_manager)
    }

    /// Safely copies a GPU `ID3D11Texture2D` subresource to a reusable staging texture,
    /// maps it, copies its raw plane bytes into `out_buf`, and unmaps it while holding
    /// the immediate-context mutex.
    ///
    /// Keeping CPU color conversion outside the mutex allows up to 16 parallel decoder
    /// threads to convert frames concurrently without blocking D3D11 readbacks.
    pub(crate) fn readback_texture(
        &self,
        src_texture: &ID3D11Texture2D,
        subresource: u32,
        staging_slot: &mut Option<StagingTexture>,
        out_buf: &mut Vec<u8>,
    ) -> Result<ReadbackSurface, MftError> {
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe {
            src_texture.GetDesc(&mut desc);
        }

        let src_device = unsafe {
            src_texture
                .GetDevice()
                .map_err(|e| MftError::Windows(format!("ID3D11Texture2D::GetDevice failed: {e}")))?
        };
        let src_dev_raw = src_device.as_raw() as usize;

        if let Some(shared) = &self.d3d11 {
            if shared.device.as_raw() as usize == src_dev_raw {
                let ctx_guard = shared.context.lock().map_err(|_| {
                    MftError::Windows("D3D11 immediate context mutex poisoned".into())
                })?;
                return copy_map_and_read(
                    &shared.device,
                    &ctx_guard,
                    src_texture,
                    subresource,
                    &desc,
                    staging_slot,
                    out_buf,
                );
            }
        }

        // Fallback if an MFT created a surface on a private D3D11 device.
        let private_ctx = unsafe {
            src_device.GetImmediateContext().map_err(|e| {
                MftError::Windows(format!("ID3D11Device::GetImmediateContext failed: {e}"))
            })?
        };
        copy_map_and_read(
            &src_device,
            &private_ctx,
            src_texture,
            subresource,
            &desc,
            staging_slot,
            out_buf,
        )
    }
}

struct UnmapGuard<'a> {
    ctx: &'a ID3D11DeviceContext,
    resource: &'a ID3D11Resource,
}

impl Drop for UnmapGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            self.ctx.Unmap(self.resource, 0);
        }
    }
}

fn copy_map_and_read(
    device: &ID3D11Device,
    ctx: &ID3D11DeviceContext,
    src_texture: &ID3D11Texture2D,
    subresource: u32,
    desc: &D3D11_TEXTURE2D_DESC,
    staging_slot: &mut Option<StagingTexture>,
    out_buf: &mut Vec<u8>,
) -> Result<ReadbackSurface, MftError> {
    let device_raw = device.as_raw() as usize;

    let needs_new = match staging_slot {
        Some(st) => {
            st.device_raw != device_raw
                || st.width != desc.Width
                || st.height != desc.Height
                || st.format != desc.Format
        }
        None => true,
    };

    if needs_new {
        let staging_desc = D3D11_TEXTURE2D_DESC {
            Width: desc.Width,
            Height: desc.Height,
            MipLevels: 1,
            ArraySize: 1,
            Format: desc.Format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
        };
        let mut tex_opt: Option<ID3D11Texture2D> = None;
        unsafe {
            device
                .CreateTexture2D(&staging_desc, None, Some(&mut tex_opt))
                .map_err(|e| {
                    MftError::Windows(format!("CreateTexture2D (staging) failed: {e}"))
                })?;
        }
        let texture = tex_opt
            .ok_or_else(|| MftError::Windows("CreateTexture2D returned null staging texture".into()))?;
        *staging_slot = Some(StagingTexture {
            texture,
            device_raw,
            width: desc.Width,
            height: desc.Height,
            format: desc.Format,
        });
    }

    let staging_tex = &staging_slot.as_ref().unwrap().texture;
    let dst_res: ID3D11Resource = staging_tex
        .cast()
        .map_err(|e| MftError::Windows(format!("staging cast to ID3D11Resource failed: {e}")))?;
    let src_res: ID3D11Resource = src_texture
        .cast()
        .map_err(|e| MftError::Windows(format!("source cast to ID3D11Resource failed: {e}")))?;

    unsafe {
        ctx.CopySubresourceRegion(&dst_res, 0, 0, 0, 0, &src_res, subresource, None);
    }

    let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
    unsafe {
        ctx.Map(&dst_res, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
            .map_err(|e| MftError::Windows(format!("ID3D11DeviceContext::Map failed: {e}")))?;
    }
    let _unmap = UnmapGuard {
        ctx,
        resource: &dst_res,
    };

    if mapped.pData.is_null() {
        return Err(MftError::Windows("Map returned null pData".into()));
    }

    let row_pitch = mapped.RowPitch as usize;
    let total_rows: usize = match desc.Format {
        DXGI_FORMAT_NV12 => desc.Height as usize + (desc.Height as usize).div_ceil(2),
        DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8X8_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM => desc.Height as usize,
        other => {
            return Err(MftError::Windows(format!(
                "unsupported D3D11 decoded texture format: {:?}",
                other
            )));
        }
    };

    let total_bytes = row_pitch
        .checked_mul(total_rows)
        .ok_or_else(|| MftError::Windows("mapped surface size overflow".into()))?;
    out_buf.clear();
    out_buf.reserve(total_bytes);
    unsafe {
        std::ptr::copy_nonoverlapping(mapped.pData as *const u8, out_buf.as_mut_ptr(), total_bytes);
        out_buf.set_len(total_bytes);
    }

    Ok(ReadbackSurface {
        width: desc.Width,
        height: desc.Height,
        format: desc.Format,
        row_pitch: mapped.RowPitch,
    })
}
