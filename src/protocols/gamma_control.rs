use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt as _;

use smithay::output::Output;
use smithay::reexports::wayland_protocols_wlr;
use smithay::reexports::wayland_server::backend::ClientId;
use smithay::reexports::wayland_server::{
    Client, DataInit, Dispatch, DisplayHandle, GlobalDispatch, New, Resource,
};
use smithay::wayland::{Dispatch2, GlobalDispatch2};
use wayland_protocols_wlr::gamma_control::v1::server::{
    zwlr_gamma_control_manager_v1, zwlr_gamma_control_v1,
};
use zwlr_gamma_control_manager_v1::ZwlrGammaControlManagerV1;
use zwlr_gamma_control_v1::ZwlrGammaControlV1;

use crate::protocols::EmptyData;

const VERSION: u32 = 1;

pub struct GammaControlManagerState {
    // Active gamma controls only. Failed ones are removed.
    gamma_controls: HashMap<Output, ZwlrGammaControlV1>,
}

pub struct GammaControlManagerGlobalData {
    filter: Box<dyn for<'c> Fn(&'c Client) -> bool + Send + Sync>,
}

pub trait GammaControlHandler {
    fn gamma_control_manager_state(&mut self) -> &mut GammaControlManagerState;
    fn get_gamma_size(&mut self, output: &Output) -> Option<u32>;
    fn set_gamma(&mut self, output: &Output, ramp: Option<Vec<u16>>) -> Option<()>;
}

pub struct GammaControlState {
    gamma_size: u32,
}

impl GammaControlManagerState {
    pub fn new<D, F>(display: &DisplayHandle, filter: F) -> Self
    where
        D: GlobalDispatch<ZwlrGammaControlManagerV1, GammaControlManagerGlobalData>,
        D: GammaControlHandler,
        D: 'static,
        F: for<'c> Fn(&'c Client) -> bool + Send + Sync + 'static,
    {
        let global_data = GammaControlManagerGlobalData {
            filter: Box::new(filter),
        };
        display.create_global::<D, ZwlrGammaControlManagerV1, _>(VERSION, global_data);

        Self {
            gamma_controls: HashMap::new(),
        }
    }

    pub fn output_removed(&mut self, output: &Output) {
        if let Some(gamma_control) = self.gamma_controls.remove(output) {
            gamma_control.failed();
        }
    }
}

impl<D> GlobalDispatch2<ZwlrGammaControlManagerV1, D> for GammaControlManagerGlobalData
where
    D: Dispatch<ZwlrGammaControlManagerV1, EmptyData>,
    D: GammaControlHandler,
    D: 'static,
{
    fn bind(
        &self,
        _state: &mut D,
        _handle: &DisplayHandle,
        _client: &Client,
        manager: New<ZwlrGammaControlManagerV1>,
        data_init: &mut DataInit<'_, D>,
    ) {
        data_init.init(manager, EmptyData);
    }

    fn can_view(&self, client: &Client) -> bool {
        (self.filter)(client)
    }
}

impl<D> Dispatch2<ZwlrGammaControlManagerV1, D> for EmptyData
where
    D: Dispatch<ZwlrGammaControlV1, GammaControlState>,
    D: GammaControlHandler,
    D: 'static,
{
    fn request(
        &self,
        state: &mut D,
        _client: &Client,
        _resource: &ZwlrGammaControlManagerV1,
        request: <ZwlrGammaControlManagerV1 as Resource>::Request,
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            zwlr_gamma_control_manager_v1::Request::GetGammaControl { id, output } => {
                if let Some(output) = Output::from_resource(&output) {
                    // We borrow state in the middle.
                    #[allow(clippy::map_entry)]
                    if !state
                        .gamma_control_manager_state()
                        .gamma_controls
                        .contains_key(&output)
                    {
                        if let Some(gamma_size) = state.get_gamma_size(&output) {
                            let zwlr_gamma_control =
                                data_init.init(id, GammaControlState { gamma_size });
                            zwlr_gamma_control.gamma_size(gamma_size);
                            state
                                .gamma_control_manager_state()
                                .gamma_controls
                                .insert(output, zwlr_gamma_control);
                            return;
                        }
                    }
                }

                data_init
                    .init(id, GammaControlState { gamma_size: 0 })
                    .failed();
            }
            zwlr_gamma_control_manager_v1::Request::Destroy => (),
            _ => unreachable!(),
        }
    }
}

impl<D> Dispatch2<ZwlrGammaControlV1, D> for GammaControlState
where
    D: GammaControlHandler,
    D: 'static,
{
    fn request(
        &self,
        state: &mut D,
        _client: &Client,
        resource: &ZwlrGammaControlV1,
        request: <ZwlrGammaControlV1 as Resource>::Request,
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            zwlr_gamma_control_v1::Request::SetGamma { fd } => {
                let gamma_controls = &mut state.gamma_control_manager_state().gamma_controls;
                let Some((output, _)) = gamma_controls.iter().find(|(_, x)| *x == resource) else {
                    return;
                };
                let output = output.clone();

                trace!("setting gamma for output {}", output.name());

                let Some(num_entries) = (self.gamma_size as usize).checked_mul(3) else {
                    warn!("gamma size overflow: {}", self.gamma_size);
                    resource.post_error(
                        zwlr_gamma_control_v1::Error::InvalidGamma,
                        "gamma size overflow",
                    );
                    gamma_controls.remove(&output);
                    let _ = state.set_gamma(&output, None);
                    return;
                };
                let Some(expected_bytes) = num_entries.checked_mul(std::mem::size_of::<u16>())
                else {
                    warn!("gamma byte size overflow: {}", self.gamma_size);
                    resource.post_error(
                        zwlr_gamma_control_v1::Error::InvalidGamma,
                        "gamma byte size overflow",
                    );
                    gamma_controls.remove(&output);
                    let _ = state.set_gamma(&output, None);
                    return;
                };

                let file = File::from(fd);

                // Validate fd before reading so a client-supplied pipe/FIFO/socket cannot block
                // the compositor main thread, and verify exact file length per protocol spec.
                let meta = match file.metadata() {
                    Ok(meta) => meta,
                    Err(err) => {
                        warn!("failed to stat gamma fd: {err:?}");
                        resource.post_error(
                            zwlr_gamma_control_v1::Error::InvalidGamma,
                            "failed to stat gamma fd",
                        );
                        gamma_controls.remove(&output);
                        let _ = state.set_gamma(&output, None);
                        return;
                    }
                };
                if !meta.file_type().is_file() {
                    warn!("gamma fd is not a regular file");
                    resource.post_error(
                        zwlr_gamma_control_v1::Error::InvalidGamma,
                        "gamma fd must be a regular file",
                    );
                    gamma_controls.remove(&output);
                    let _ = state.set_gamma(&output, None);
                    return;
                }
                if meta.len() != expected_bytes as u64 {
                    warn!(
                        "gamma fd size mismatch: got {}, expected {}",
                        meta.len(),
                        expected_bytes
                    );
                    resource.post_error(
                        zwlr_gamma_control_v1::Error::InvalidGamma,
                        "gamma table size does not match gamma_size * 3 * 2",
                    );
                    gamma_controls.remove(&output);
                    let _ = state.set_gamma(&output, None);
                    return;
                }

                // Start with a u16 slice so it's aligned correctly.
                let mut gamma = vec![0u16; num_entries];
                let buf = bytemuck::cast_slice_mut(&mut gamma);
                {
                    let _span = tracy_client::span!("read gamma from fd");

                    // Use pread at offset 0 so clients that didn't rewind the fd still work.
                    if let Err(err) = file.read_exact_at(buf, 0) {
                        warn!("failed to read gamma data: {err:?}");
                        resource.post_error(
                            zwlr_gamma_control_v1::Error::InvalidGamma,
                            "failed to read gamma table from fd",
                        );
                        gamma_controls.remove(&output);
                        let _ = state.set_gamma(&output, None);
                        return;
                    }
                }

                if state.set_gamma(&output, Some(gamma)).is_none() {
                    resource.failed();
                    let gamma_controls = &mut state.gamma_control_manager_state().gamma_controls;
                    gamma_controls.remove(&output);
                    let _ = state.set_gamma(&output, None);
                }
            }
            zwlr_gamma_control_v1::Request::Destroy => (),
            _ => unreachable!(),
        }
    }

    fn destroyed(&self, state: &mut D, _client: ClientId, resource: &ZwlrGammaControlV1) {
        let gamma_controls = &mut state.gamma_control_manager_state().gamma_controls;
        let Some((output, _)) = gamma_controls.iter().find(|(_, x)| *x == resource) else {
            return;
        };
        let output = output.clone();
        gamma_controls.remove(&output);

        let _ = state.set_gamma(&output, None);
    }
}
