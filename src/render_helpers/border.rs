use std::rc::Rc;

use glam::{Mat3, Vec2};
use niri_config::{
    Color, CornerRadius, GradientColorSpace, GradientInterpolation, HueInterpolation,
};
use smithay::backend::renderer::element::{Element, Id, Kind, RenderElement, UnderlyingStorage};
use smithay::backend::renderer::gles::{GlesError, GlesFrame, GlesRenderer, Uniform};
use smithay::backend::renderer::utils::{CommitCounter, DamageSet, OpaqueRegions};
use smithay::gpu_span_location;
use smithay::utils::user_data::UserDataMap;
use smithay::utils::{Buffer, Logical, Physical, Point, Rectangle, Scale, Size, Transform};

use super::renderer::NiriRenderer;
use super::shader_element::ShaderRenderElement;
use super::shaders::{mat3_uniform, ProgramType, Shaders};
use crate::backend::tty::{TtyFrame, TtyRenderer, TtyRendererError};
use crate::render_helpers::renderer::AsGlesFrame as _;

/// Renders a wide variety of borders and border parts.
///
/// This includes:
/// * sub- or super-rect of an angled linear gradient like CSS linear-gradient(angle, a, b).
/// * corner rounding.
/// * as a background rectangle and as parts of a border line.
#[derive(Debug, Clone)]
pub struct BorderRenderElement {
    inner: ShaderRenderElement,
    // Boxed behind Option<Rc<...>> so cloning into per-frame RenderElement Vecs is 8 B + refcount
    // instead of copying ~152 B of dirty-check metadata per element.
    params: Option<Rc<Parameters>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Parameters {
    size: Size<f64, Logical>,
    gradient_area: Rectangle<f64, Logical>,
    gradient_format: GradientInterpolation,
    color_from: Color,
    color_to: Color,
    angle: f32,
    geometry: Rectangle<f64, Logical>,
    border_width: f32,
    corner_radius: CornerRadius,
    // Should only be used for visual improvements, i.e. corner radius anti-aliasing.
    scale: f32,
    alpha: f32,
}

impl BorderRenderElement {
    pub fn new(
        size: Size<f64, Logical>,
        gradient_area: Rectangle<f64, Logical>,
        gradient_format: GradientInterpolation,
        color_from: Color,
        color_to: Color,
        angle: f32,
        geometry: Rectangle<f64, Logical>,
        border_width: f32,
        corner_radius: CornerRadius,
        scale: f32,
        alpha: f32,
    ) -> Self {
        let inner = ShaderRenderElement::empty(ProgramType::Border, Kind::Unspecified);
        let params = Parameters {
            size,
            gradient_area,
            gradient_format,
            color_from,
            color_to,
            angle,
            geometry,
            border_width,
            corner_radius,
            scale,
            alpha,
        };
        let mut rv = Self {
            inner,
            // One-shot element created by `new()` never calls `update()`, so skip allocating params.
            params: None,
        };
        rv.update_inner(&params);
        rv
    }

    pub fn empty() -> Self {
        let inner = ShaderRenderElement::empty(ProgramType::Border, Kind::Unspecified);
        Self {
            inner,
            params: None,
        }
    }

    pub fn damage_all(&mut self) {
        self.inner.damage_all();
    }

    pub fn update(
        &mut self,
        size: Size<f64, Logical>,
        gradient_area: Rectangle<f64, Logical>,
        gradient_format: GradientInterpolation,
        color_from: Color,
        color_to: Color,
        angle: f32,
        geometry: Rectangle<f64, Logical>,
        border_width: f32,
        corner_radius: CornerRadius,
        scale: f32,
        alpha: f32,
    ) {
        let params = Parameters {
            size,
            gradient_area,
            gradient_format,
            color_from,
            color_to,
            angle,
            geometry,
            border_width,
            corner_radius,
            scale,
            alpha,
        };
        if self.params.as_deref() == Some(&params) {
            return;
        }

        if let Some(rc) = self.params.as_mut().and_then(Rc::get_mut) {
            *rc = params;
        } else {
            self.params = Some(Rc::new(params));
        }
        self.update_inner(&params);
    }

    fn update_inner(&mut self, params: &Parameters) {
        let Parameters {
            size,
            gradient_area,
            gradient_format,
            color_from,
            color_to,
            angle,
            geometry,
            border_width,
            corner_radius,
            scale,
            alpha,
        } = *params;

        let grad_offset = geometry.loc - gradient_area.loc;
        let grad_offset = Vec2::new(grad_offset.x as f32, grad_offset.y as f32);

        let grad_dir = Vec2::from_angle(angle);

        let (w, h) = (gradient_area.size.w as f32, gradient_area.size.h as f32);

        let mut grad_area_diag = Vec2::new(w, h);
        if (grad_dir.x < 0. && 0. <= grad_dir.y) || (0. <= grad_dir.x && grad_dir.y < 0.) {
            grad_area_diag.x = -w;
        }

        let mut grad_vec = grad_area_diag.project_onto(grad_dir);
        if grad_dir.y < 0. {
            grad_vec = -grad_vec;
        }

        let mut eff_offset = grad_offset;
        if (grad_vec.x < 0. && 0. <= grad_vec.y) || (0. <= grad_vec.x && grad_vec.y < 0.) {
            eff_offset.x -= w;
        }
        let grad_len_sq = grad_vec.length_squared();
        let (grad_vec_inv, grad_bias) = if grad_len_sq > 0. {
            let inv = grad_vec / grad_len_sq;
            let bias = eff_offset.dot(inv) + if grad_vec.y < 0. { 1. } else { 0. };
            (inv, bias)
        } else {
            (Vec2::ZERO, 0.)
        };

        let area_size = Vec2::new(size.w as f32, size.h as f32);

        let geo_loc = Vec2::new(geometry.loc.x as f32, geometry.loc.y as f32);
        let geo_size = Vec2::new(geometry.size.w as f32, geometry.size.h as f32);

        let input_to_geo =
            Mat3::from_scale(area_size) * Mat3::from_translation(-geo_loc / area_size);

        let c_from = color_from.to_array_unpremul();
        let c_to = color_to.to_array_unpremul();
        let (colorspace, color_from_u, color_to_u) =
            precompute_gradient_endpoints(gradient_format, c_from, c_to);

        // Compute opaque regions when rendering a filled opaque rectangle (e.g., focus ring
        // background) so the damage tracker can cull occluded wallpaper/backdrop behind it.
        let opaque_regions: Option<Rc<[Rectangle<f64, Logical>]>> = if border_width == 0.
            && alpha >= 1.
            && c_from[3] >= 1.
            && c_to[3] >= 1.
            && size.w > 0.
            && size.h > 0.
        {
            let full = Rectangle::from_size(size);
            if corner_radius == CornerRadius::default() {
                Some(Rc::from([full]))
            } else {
                let tl = f64::from(corner_radius.top_left);
                let tr = f64::from(corner_radius.top_right);
                let br = f64::from(corner_radius.bottom_right);
                let bl = f64::from(corner_radius.bottom_left);
                let corners = [
                    Rectangle::new(geometry.loc, Size::from((tl, tl))),
                    Rectangle::new(
                        Point::from((geometry.loc.x + geometry.size.w - tr, geometry.loc.y)),
                        Size::from((tr, tr)),
                    ),
                    Rectangle::new(
                        Point::from((
                            geometry.loc.x + geometry.size.w - br,
                            geometry.loc.y + geometry.size.h - br,
                        )),
                        Size::from((br, br)),
                    ),
                    Rectangle::new(
                        Point::from((geometry.loc.x, geometry.loc.y + geometry.size.h - bl)),
                        Size::from((bl, bl)),
                    ),
                ];
                let opaque = full.subtract_rects(corners);
                (!opaque.is_empty()).then(|| Rc::from(opaque))
            }
        } else {
            None
        };

        self.inner.update(
            size,
            opaque_regions,
            scale,
            alpha,
            Rc::new([
                Uniform::new("colorspace", colorspace),
                Uniform::new("color_from", color_from_u),
                Uniform::new("color_to", color_to_u),
                Uniform::new("grad_vec_inv", grad_vec_inv.to_array()),
                Uniform::new("grad_bias", grad_bias),
                mat3_uniform("input_to_geo", input_to_geo),
                Uniform::new("geo_size", geo_size.to_array()),
                Uniform::new("outer_radius", <[f32; 4]>::from(corner_radius)),
                Uniform::new("border_width", border_width),
            ]),
            None,
        );
    }

    pub fn with_location(mut self, location: Point<f64, Logical>) -> Self {
        self.inner = self.inner.with_location(location);
        self
    }

    pub fn has_shader(renderer: &mut impl NiriRenderer) -> bool {
        Shaders::get(renderer)
            .program(ProgramType::Border)
            .is_some()
    }
}

impl Default for BorderRenderElement {
    fn default() -> Self {
        Self::empty()
    }
}

impl Element for BorderRenderElement {
    fn id(&self) -> &Id {
        self.inner.id()
    }

    fn current_commit(&self) -> CommitCounter {
        self.inner.current_commit()
    }

    fn geometry(&self, scale: Scale<f64>) -> Rectangle<i32, Physical> {
        self.inner.geometry(scale)
    }

    fn transform(&self) -> Transform {
        self.inner.transform()
    }

    fn src(&self) -> Rectangle<f64, Buffer> {
        self.inner.src()
    }

    fn damage_since(
        &self,
        scale: Scale<f64>,
        commit: Option<CommitCounter>,
    ) -> DamageSet<i32, Physical> {
        self.inner.damage_since(scale, commit)
    }

    fn opaque_regions(&self, scale: Scale<f64>) -> OpaqueRegions<i32, Physical> {
        self.inner.opaque_regions(scale)
    }

    fn alpha(&self) -> f32 {
        self.inner.alpha()
    }

    fn kind(&self) -> Kind {
        self.inner.kind()
    }
}

impl RenderElement<GlesRenderer> for BorderRenderElement {
    fn draw(
        &self,
        frame: &mut GlesFrame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
        cache: Option<&UserDataMap>,
    ) -> Result<(), GlesError> {
        let _span = tracy_client::span!("BorderRenderElement::draw");
        frame.with_gpu_span(gpu_span_location!("BorderRenderElement::draw"), |frame| {
            RenderElement::<GlesRenderer>::draw(
                &self.inner,
                frame,
                src,
                dst,
                damage,
                opaque_regions,
                cache,
            )
        })
    }

    fn underlying_storage(&self, renderer: &mut GlesRenderer) -> Option<UnderlyingStorage<'_>> {
        self.inner.underlying_storage(renderer)
    }
}

impl<'render> RenderElement<TtyRenderer<'render>> for BorderRenderElement {
    fn draw(
        &self,
        frame: &mut TtyFrame<'_, '_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
        cache: Option<&UserDataMap>,
    ) -> Result<(), TtyRendererError<'render>> {
        let frame = frame.as_gles_frame();
        RenderElement::<GlesRenderer>::draw(self, frame, src, dst, damage, opaque_regions, cache)?;
        Ok(())
    }

    fn underlying_storage(
        &self,
        renderer: &mut TtyRenderer<'render>,
    ) -> Option<UnderlyingStorage<'_>> {
        self.inner.underlying_storage(renderer)
    }
}

fn srgb_to_linear_channel(c: f32) -> f32 {
    c.max(0.).powf(2.2)
}

fn srgb_to_linear(rgb: [f32; 3]) -> [f32; 3] {
    [
        srgb_to_linear_channel(rgb[0]),
        srgb_to_linear_channel(rgb[1]),
        srgb_to_linear_channel(rgb[2]),
    ]
}

fn linear_to_oklab(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = [f64::from(rgb[0]), f64::from(rgb[1]), f64::from(rgb[2])];
    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();
    [
        (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s) as f32,
        (1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s) as f32,
        (0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s) as f32,
    ]
}

fn lab_to_lch(lab: [f32; 3]) -> [f32; 3] {
    let c = lab[1].hypot(lab[2]);
    let mut h = lab[2].atan2(lab[1]).to_degrees();
    if h <= 0. {
        h += 360.;
    }
    [lab[0], c, h]
}

fn premul_rect(c: [f32; 4]) -> [f32; 4] {
    [c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]]
}

fn precompute_gradient_endpoints(
    format: GradientInterpolation,
    c1: [f32; 4],
    c2: [f32; 4],
) -> (f32, [f32; 4], [f32; 4]) {
    match format.color_space {
        GradientColorSpace::Srgb => (0., premul_rect(c1), premul_rect(c2)),
        GradientColorSpace::SrgbLinear => {
            let l1 = srgb_to_linear([c1[0], c1[1], c1[2]]);
            let l2 = srgb_to_linear([c2[0], c2[1], c2[2]]);
            (
                1.,
                premul_rect([l1[0], l1[1], l1[2], c1[3]]),
                premul_rect([l2[0], l2[1], l2[2], c2[3]]),
            )
        }
        GradientColorSpace::Oklab => {
            let lab1 = linear_to_oklab(srgb_to_linear([c1[0], c1[1], c1[2]]));
            let lab2 = linear_to_oklab(srgb_to_linear([c2[0], c2[1], c2[2]]));
            (
                2.,
                premul_rect([lab1[0], lab1[1], lab1[2], c1[3]]),
                premul_rect([lab2[0], lab2[1], lab2[2], c2[3]]),
            )
        }
        GradientColorSpace::Oklch => {
            let lch1 = lab_to_lch(linear_to_oklab(srgb_to_linear([c1[0], c1[1], c1[2]])));
            let lch2 = lab_to_lch(linear_to_oklab(srgb_to_linear([c2[0], c2[1], c2[2]])));
            let h1 = lch1[2];
            let h2 = lch2[2];
            let diff = h2 - h1;
            let h_delta = match format.hue_interpolation {
                HueInterpolation::Shorter => {
                    if diff > 180. {
                        diff - 360.
                    } else if diff < -180. {
                        diff + 360.
                    } else {
                        diff
                    }
                }
                HueInterpolation::Longer => {
                    if (0. ..=180.).contains(&diff) {
                        diff - 360.
                    } else if (-180. ..0.).contains(&diff) {
                        diff + 360.
                    } else {
                        diff
                    }
                }
                HueInterpolation::Increasing => {
                    if h1 > h2 {
                        diff + 360.
                    } else {
                        diff
                    }
                }
                HueInterpolation::Decreasing => {
                    if h1 <= h2 {
                        diff - 360.
                    } else {
                        diff
                    }
                }
            };
            (
                3.,
                [lch1[0] * c1[3], lch1[1] * c1[3], h1.to_radians(), c1[3]],
                [
                    lch2[0] * c2[3],
                    lch2[1] * c2[3],
                    (h1 + h_delta).to_radians(),
                    c2[3],
                ],
            )
        }
    }
}
