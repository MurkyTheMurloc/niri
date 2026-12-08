use std::cell::RefCell;
use std::env;
use std::fs::File;
use std::io::Read;
use std::rc::Rc;

use anyhow::{anyhow, Context};
use rustc_hash::FxHashMap;
use smithay::backend::allocator::Fourcc;
use smithay::backend::renderer::element::memory::MemoryRenderBuffer;
use smithay::input::pointer::{CursorIcon, CursorImageStatus, CursorImageSurfaceData};
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::{IsAlive, Logical, Physical, Point, Transform};
use smithay::wayland::compositor::with_states;
use xcursor::parser::parse_xcursor;
use xcursor::CursorTheme;

/// Some default looking `left_ptr` icon.
static FALLBACK_CURSOR_DATA: &[u8] = include_bytes!("../resources/cursor.rgba");

type XCursorCache = FxHashMap<(CursorIcon, i32), Option<Rc<XCursor>>>;

pub struct CursorManager {
    theme: CursorTheme,
    size: u8,
    current_cursor: CursorImageStatus,
    named_cursor_cache: RefCell<XCursorCache>,
}

impl CursorManager {
    pub fn new(theme: &str, size: u8) -> Self {
        Self::ensure_env(theme, size);

        let theme = CursorTheme::load(theme);

        Self {
            theme,
            size,
            current_cursor: CursorImageStatus::default_named(),
            named_cursor_cache: Default::default(),
        }
    }

    /// Reload the cursor theme.
    pub fn reload(&mut self, theme: &str, size: u8) {
        // Do not call `std::env::set_var` here: mutating the process environment while
        // background threads are running is UB in POSIX.
        self.theme = CursorTheme::load(theme);
        self.size = size;
        self.named_cursor_cache.get_mut().clear();
    }

    /// Evict cached cursor scales that are no longer used by any connected output.
    pub fn retain_scales(&mut self, active_scales: &[i32]) {
        self.named_cursor_cache
            .get_mut()
            .retain(|(_, scale), _| active_scales.contains(scale));
    }

    /// Checks if the cursor WlSurface is alive, and if not, cleans it up.
    pub fn check_cursor_image_surface_alive(&mut self) {
        if let CursorImageStatus::Surface(surface) = &self.current_cursor {
            if !surface.alive() {
                self.current_cursor = CursorImageStatus::default_named();
            }
        }
    }

    /// Get the current rendering cursor.
    pub fn get_render_cursor(&self, scale: i32) -> RenderCursor {
        match self.current_cursor.clone() {
            CursorImageStatus::Hidden => RenderCursor::Hidden,
            CursorImageStatus::Surface(surface) => {
                let hotspot = with_states(&surface, |states| {
                    states
                        .data_map
                        .get::<CursorImageSurfaceData>()
                        .unwrap()
                        .lock()
                        .unwrap()
                        .hotspot
                });

                RenderCursor::Surface { hotspot, surface }
            }
            CursorImageStatus::Named(icon) => self.get_render_cursor_named(icon, scale),
        }
    }

    fn get_render_cursor_named(&self, icon: CursorIcon, scale: i32) -> RenderCursor {
        let cursor = self
            .get_cursor_with_name(icon, scale)
            .unwrap_or_else(|| self.get_default_cursor(scale));
        RenderCursor::Named { scale, cursor }
    }

    pub fn is_current_cursor_animated(&self, scale: i32) -> bool {
        match &self.current_cursor {
            CursorImageStatus::Hidden => false,
            CursorImageStatus::Surface(_) => false,
            CursorImageStatus::Named(icon) => self
                .get_cursor_with_name(*icon, scale)
                .unwrap_or_else(|| self.get_default_cursor(scale))
                .is_animated_cursor(),
        }
    }

    /// Get named cursor for the given `icon` and `scale`.
    pub fn get_cursor_with_name(&self, icon: CursorIcon, scale: i32) -> Option<Rc<XCursor>> {
        self.named_cursor_cache
            .borrow_mut()
            .entry((icon, scale))
            .or_insert_with_key(|(icon, scale)| {
                let size = self.size as i32 * *scale;
                let mut cursor = Self::load_xcursor(&self.theme, icon.name(), *scale, size);

                // Check alternative names to account for non-compliant themes.
                if cursor.is_err() {
                    for name in icon.alt_names() {
                        cursor = Self::load_xcursor(&self.theme, name, *scale, size);
                        if cursor.is_ok() {
                            break;
                        }
                    }
                }

                if let Err(err) = &cursor {
                    warn!("error loading xcursor {}@{size}: {err:?}", icon.name());
                }

                // The default cursor must always have a fallback.
                if *icon == CursorIcon::Default && cursor.is_err() {
                    cursor = Ok(Self::fallback_cursor(*scale));
                }

                cursor.ok().map(Rc::new)
            })
            .clone()
    }

    /// Get default cursor.
    pub fn get_default_cursor(&self, scale: i32) -> Rc<XCursor> {
        // The default cursor always has a fallback.
        self.get_cursor_with_name(CursorIcon::Default, scale)
            .unwrap()
    }

    /// Currently used cursor_image as a cursor provider.
    pub fn cursor_image(&self) -> &CursorImageStatus {
        &self.current_cursor
    }

    /// Set new cursor image provider.
    pub fn set_cursor_image(&mut self, cursor: CursorImageStatus) {
        self.current_cursor = cursor;
    }

    /// Load the cursor with the given `name` from the file system picking the closest
    /// one to the given `size`.
    fn load_xcursor(
        theme: &CursorTheme,
        name: &str,
        scale: i32,
        size: i32,
    ) -> anyhow::Result<XCursor> {
        let _span = tracy_client::span!("load_xcursor");

        let path = theme
            .load_icon(name)
            .ok_or_else(|| anyhow!("no default icon"))?;

        let mut file = File::open(path).context("error opening cursor icon file")?;
        let mut buf = vec![];
        file.read_to_end(&mut buf)
            .context("error reading cursor icon file")?;

        let images = parse_xcursor(&buf).context("error parsing cursor icon file")?;

        let (width, height) = images
            .iter()
            .min_by_key(|image| (size - image.size as i32).abs())
            .map(|image| (image.width, image.height))
            .context("empty cursor icon file")?;

        let mut frames = Vec::new();
        let mut animation_duration = 0u32;
        for image in images {
            if image.width != width || image.height != height {
                continue;
            }
            animation_duration = animation_duration.saturating_add(image.delay);
            // Build MemoryRenderBuffer immediately and drop `pixels_rgba` / `pixels_argb`
            // so we keep only a single copy of the cursor pixel data in RAM.
            let buffer = MemoryRenderBuffer::from_slice(
                &image.pixels_rgba,
                Fourcc::Argb8888,
                (image.width as i32, image.height as i32),
                scale,
                Transform::Normal,
                None,
            );
            frames.push(XCursorFrame {
                width: image.width,
                height: image.height,
                hotspot: (image.xhot as i32, image.yhot as i32).into(),
                delay: image.delay,
                buffer,
            });
        }

        Ok(XCursor {
            frames,
            animation_duration,
        })
    }

    /// Set the common XCURSOR env variables.
    fn ensure_env(theme: &str, size: u8) {
        env::set_var("XCURSOR_THEME", theme);
        env::set_var("XCURSOR_SIZE", size.to_string());
    }

    fn fallback_cursor(scale: i32) -> XCursor {
        let buffer = MemoryRenderBuffer::from_slice(
            FALLBACK_CURSOR_DATA,
            Fourcc::Argb8888,
            (64, 64),
            scale,
            Transform::Normal,
            None,
        );
        XCursor {
            frames: vec![XCursorFrame {
                width: 64,
                height: 64,
                hotspot: (1, 1).into(),
                delay: 0,
                buffer,
            }],
            animation_duration: 0,
        }
    }
}

/// The cursor prepared for renderer.
pub enum RenderCursor {
    Hidden,
    Surface {
        hotspot: Point<i32, Logical>,
        surface: WlSurface,
    },
    Named {
        scale: i32,
        cursor: Rc<XCursor>,
    },
}

// The XCursorBuffer implementation is inspired by `wayland-rs`, thus provided under MIT license.

/// A single frame of a loaded named XCursor, storing its render buffer directly.
pub struct XCursorFrame {
    pub width: u32,
    pub height: u32,
    pub hotspot: Point<i32, Physical>,
    pub delay: u32,
    pub buffer: MemoryRenderBuffer,
}

/// The state of the `NamedCursor`.
pub struct XCursor {
    /// The frames for the underlying named cursor.
    frames: Vec<XCursorFrame>,
    /// The total duration of the animation.
    animation_duration: u32,
}

impl XCursor {
    /// Given a time, calculate which frame to show.
    ///
    /// Time will wrap, so if for instance the cursor has an animation lasting 100ms,
    /// then calling this function with 5ms and 105ms as input gives the same output.
    pub fn frame(&self, mut millis: u32) -> &XCursorFrame {
        if self.animation_duration == 0 {
            return &self.frames[0];
        }

        millis %= self.animation_duration;

        let mut res = 0;
        for (i, frame) in self.frames.iter().enumerate() {
            if millis < frame.delay {
                res = i;
                break;
            }
            millis -= frame.delay;
        }

        &self.frames[res]
    }

    /// Get the frames for the given `XCursor`.
    pub fn frames(&self) -> &[XCursorFrame] {
        &self.frames
    }

    /// Check whether the cursor is animated.
    pub fn is_animated_cursor(&self) -> bool {
        self.frames.len() > 1
    }
}
