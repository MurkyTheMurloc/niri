use std::iter::zip;

use niri_config::{CornerRadius, Gradient, GradientRelativeTo};
use smithay::backend::renderer::element::Kind;
use smithay::utils::{Logical, Point, Rectangle, Size};

use crate::niri_render_elements;
use crate::render_helpers::border::BorderRenderElement;
use crate::render_helpers::renderer::NiriRenderer;
use crate::render_helpers::solid_color::{SolidColorBuffer, SolidColorRenderElement};

type BorderSolidData = (
    [SolidColorBuffer; 8],
    [Point<f64, Logical>; 8],
    [Size<f64, Logical>; 8],
);

#[derive(Debug, Default)]
enum SolidBuffers {
    #[default]
    Empty,
    Single {
        buf: SolidColorBuffer,
        loc: Point<f64, Logical>,
        size: Size<f64, Logical>,
    },
    Border(Box<BorderSolidData>),
}

#[derive(Debug, PartialEq)]
struct FocusRingParams {
    win_size: Size<f64, Logical>,
    is_active: bool,
    is_border: bool,
    is_urgent: bool,
    view_rect: Option<Rectangle<f64, Logical>>,
    radius: CornerRadius,
    scale: f64,
    alpha: f32,
}

#[derive(Debug)]
pub struct FocusRing {
    solids: SolidBuffers,
    // Lazily allocated: 0 elements when off or solid-color, 1 when focus ring,
    // 4 when solid-color rounded border (corners only), 8 when gradient border.
    borders: Vec<BorderRenderElement>,
    full_size: Size<f64, Logical>,
    alpha: f32,
    is_border: bool,
    use_border_shader: bool,
    use_gradient: bool,
    config: niri_config::FocusRing,
    thicken_corners: bool,
    last_params: Option<FocusRingParams>,
}

niri_render_elements! {
    FocusRingRenderElement => {
        SolidColor = SolidColorRenderElement,
        Gradient = BorderRenderElement,
    }
}

impl FocusRing {
    pub fn new(config: niri_config::FocusRing) -> Self {
        Self {
            solids: SolidBuffers::Empty,
            borders: Vec::new(),
            full_size: Default::default(),
            alpha: 1.,
            is_border: false,
            use_border_shader: false,
            use_gradient: false,
            config,
            thicken_corners: true,
            last_params: None,
        }
    }

    pub fn update_config(&mut self, config: niri_config::FocusRing) {
        if self.config == config {
            return;
        }
        self.config = config;
        self.last_params = None;
        if self.config.off {
            self.borders.clear();
            self.solids = SolidBuffers::Empty;
        }
    }

    pub fn update_shaders(&mut self) {
        for elem in &mut self.borders {
            elem.damage_all();
        }
    }

    pub fn update_render_elements(
        &mut self,
        win_size: Size<f64, Logical>,
        is_active: bool,
        is_border: bool,
        is_urgent: bool,
        view_rect: Rectangle<f64, Logical>,
        radius: CornerRadius,
        scale: f64,
        alpha: f32,
    ) {
        if self.config.off {
            if !self.borders.is_empty() {
                self.borders.clear();
            }
            if !matches!(self.solids, SolidBuffers::Empty) {
                self.solids = SolidBuffers::Empty;
            }
            self.last_params = None;
            return;
        }

        let gradient_opt = if is_urgent {
            self.config.urgent_gradient
        } else if is_active {
            self.config.active_gradient
        } else {
            self.config.inactive_gradient
        };

        let needs_view_rect = gradient_opt
            .is_some_and(|g| g.relative_to == GradientRelativeTo::WorkspaceView);
        let params = FocusRingParams {
            win_size,
            is_active,
            is_border,
            is_urgent,
            view_rect: needs_view_rect.then_some(view_rect),
            radius,
            scale,
            alpha,
        };
        if self.last_params.as_ref() == Some(&params) {
            return;
        }
        self.last_params = Some(params);

        let width = self.config.width;
        self.full_size = win_size + Size::from((width, width)).upscale(2.);
        self.is_border = is_border;
        self.alpha = alpha;

        if is_border && width == 0. {
            if !self.borders.is_empty() {
                self.borders.clear();
            }
            self.solids = SolidBuffers::Empty;
            return;
        }

        let color = if is_urgent {
            self.config.urgent_color
        } else if is_active {
            self.config.active_color
        } else {
            self.config.inactive_color
        };

        let radius = radius.fit_to(self.full_size.w as f32, self.full_size.h as f32);

        self.use_gradient = gradient_opt.is_some();
        self.use_border_shader = radius != CornerRadius::default() || self.use_gradient;

        // Set the defaults for solid color + rounded corners.
        let gradient = gradient_opt.unwrap_or_else(|| Gradient::from(color));

        let full_rect = Rectangle::new(Point::from((-width, -width)), self.full_size);
        let gradient_area = match gradient.relative_to {
            GradientRelativeTo::Window => full_rect,
            GradientRelativeTo::WorkspaceView => view_rect,
        };

        let rounded_corner_border_width = if is_border {
            // HACK: increase the border width used for the inner rounded corners a tiny bit to
            // reduce background bleed.
            let extra = if self.thicken_corners { 0.5 } else { 0. };
            width as f32 + extra
        } else {
            0.
        };

        let ceil = |logical: f64| (logical * scale).ceil() / scale;

        // All of this stuff should end up aligned to physical pixels because:
        // * Window size and border width are rounded to physical pixels before being passed to this
        //   function.
        // * We will ceil the corner radii below.
        // * We do not divide anything, only add, subtract and multiply by integers.
        // * At rendering time, tile positions are rounded to physical pixels.

        if is_border {
            let top_left = f64::max(width, ceil(f64::from(radius.top_left)));
            let top_right = f64::min(
                self.full_size.w - top_left,
                f64::max(width, ceil(f64::from(radius.top_right))),
            );
            let bottom_left = f64::min(
                self.full_size.h - top_left,
                f64::max(width, ceil(f64::from(radius.bottom_left))),
            );
            let bottom_right = f64::min(
                self.full_size.h - top_right,
                f64::min(
                    self.full_size.w - bottom_left,
                    f64::max(width, ceil(f64::from(radius.bottom_right))),
                ),
            );

            if !matches!(self.solids, SolidBuffers::Border(_)) {
                self.solids = SolidBuffers::Border(Box::default());
            }
            let SolidBuffers::Border(border_data) = &mut self.solids else {
                unreachable!()
            };
            let (buffers, locations, sizes) = &mut **border_data;

            // Top edge.
            sizes[0] = Size::from((win_size.w + width * 2. - top_left - top_right, width));
            locations[0] = Point::from((-width + top_left, -width));

            // Bottom edge.
            sizes[1] =
                Size::from((win_size.w + width * 2. - bottom_left - bottom_right, width));
            locations[1] = Point::from((-width + bottom_left, win_size.h));

            // Left edge.
            sizes[2] = Size::from((width, win_size.h + width * 2. - top_left - bottom_left));
            locations[2] = Point::from((-width, -width + top_left));

            // Right edge.
            sizes[3] = Size::from((width, win_size.h + width * 2. - top_right - bottom_right));
            locations[3] = Point::from((win_size.w, -width + top_right));

            // Top-left corner.
            sizes[4] = Size::from((top_left, top_left));
            locations[4] = Point::from((-width, -width));

            // Top-right corner.
            sizes[5] = Size::from((top_right, top_right));
            locations[5] = Point::from((win_size.w + width - top_right, -width));

            // Bottom-right corner.
            sizes[6] = Size::from((bottom_right, bottom_right));
            locations[6] = Point::from((
                win_size.w + width - bottom_right,
                win_size.h + width - bottom_right,
            ));

            // Bottom-left corner.
            sizes[7] = Size::from((bottom_left, bottom_left));
            locations[7] = Point::from((-width, win_size.h + width - bottom_left));

            for (buf, size) in zip(buffers.iter_mut(), *sizes) {
                buf.set_color(color);
                buf.resize(size);
            }

            if self.use_border_shader {
                // When using a solid color (no gradient) with rounded corners, straight edges 0..4
                // are pure solid rectangles and only the 4 corners (4..8) need the SDF shader.
                let (border_count, piece_offset) = if self.use_gradient { (8, 0) } else { (4, 4) };
                self.borders
                    .resize_with(border_count, BorderRenderElement::empty);
                for (border, (loc, size)) in zip(
                    &mut self.borders,
                    zip(&locations[piece_offset..], &sizes[piece_offset..]),
                ) {
                    border.update(
                        *size,
                        Rectangle::new(gradient_area.loc - *loc, gradient_area.size),
                        gradient.in_,
                        gradient.from,
                        gradient.to,
                        ((gradient.angle as f32) - 90.).to_radians(),
                        Rectangle::new(full_rect.loc - *loc, full_rect.size),
                        rounded_corner_border_width,
                        radius,
                        scale as f32,
                        alpha,
                    );
                }
            } else if !self.borders.is_empty() {
                self.borders.clear();
            }
        } else {
            if !matches!(self.solids, SolidBuffers::Single { .. }) {
                self.solids = SolidBuffers::Single {
                    buf: SolidColorBuffer::default(),
                    loc: Default::default(),
                    size: Default::default(),
                };
            }
            let SolidBuffers::Single { buf, loc, size } = &mut self.solids else {
                unreachable!()
            };
            *size = self.full_size;
            buf.set_color(color);
            buf.resize(*size);
            *loc = Point::from((-width, -width));

            if self.use_border_shader {
                self.borders.resize_with(1, BorderRenderElement::empty);
                self.borders[0].update(
                    *size,
                    Rectangle::new(gradient_area.loc - *loc, gradient_area.size),
                    gradient.in_,
                    gradient.from,
                    gradient.to,
                    ((gradient.angle as f32) - 90.).to_radians(),
                    Rectangle::new(full_rect.loc - *loc, full_rect.size),
                    rounded_corner_border_width,
                    radius,
                    scale as f32,
                    alpha,
                );
            } else if !self.borders.is_empty() {
                self.borders.clear();
            }
        }
    }

    pub fn render(
        &self,
        renderer: &mut impl NiriRenderer,
        location: Point<f64, Logical>,
        push: &mut dyn FnMut(FocusRingRenderElement),
    ) {
        if self.config.off {
            return;
        }

        // If drawing as a border with width = 0, then there's nothing to draw.
        if self.is_border && self.config.width == 0. {
            return;
        }

        let use_shader = self.use_border_shader && BorderRenderElement::has_shader(renderer);

        match &self.solids {
            SolidBuffers::Empty => (),
            SolidBuffers::Border(border_data) => {
                let (buffers, locations, _) = &**border_data;
                if use_shader {
                    if self.use_gradient {
                        for (border, loc) in zip(&self.borders, *locations) {
                            push(border.clone().with_location(location + loc).into());
                        }
                    } else {
                        // Straight edges 0..4 as fast solid rects; corners 4..8 via SDF shader.
                        for (buf, loc) in zip(&buffers[..4], &locations[..4]) {
                            push(
                                SolidColorRenderElement::from_buffer(
                                    buf,
                                    location + *loc,
                                    self.alpha,
                                    Kind::Unspecified,
                                )
                                .into(),
                            );
                        }
                        for (border, loc) in zip(&self.borders, &locations[4..]) {
                            push(border.clone().with_location(location + *loc).into());
                        }
                    }
                } else {
                    for (buf, loc) in zip(buffers, *locations) {
                        push(
                            SolidColorRenderElement::from_buffer(
                                buf,
                                location + loc,
                                self.alpha,
                                Kind::Unspecified,
                            )
                            .into(),
                        );
                    }
                }
            }
            SolidBuffers::Single { buf, loc, .. } => {
                if use_shader {
                    if let Some(border) = self.borders.first() {
                        push(border.clone().with_location(location + *loc).into());
                    }
                } else {
                    push(
                        SolidColorRenderElement::from_buffer(
                            buf,
                            location + *loc,
                            self.alpha,
                            Kind::Unspecified,
                        )
                        .into(),
                    );
                }
            }
        }
    }

    pub fn width(&self) -> f64 {
        self.config.width
    }

    pub fn is_off(&self) -> bool {
        self.config.off
    }

    pub fn set_thicken_corners(&mut self, value: bool) {
        if self.thicken_corners != value {
            self.thicken_corners = value;
            self.last_params = None;
        }
    }

    pub fn config(&self) -> &niri_config::FocusRing {
        &self.config
    }
}
