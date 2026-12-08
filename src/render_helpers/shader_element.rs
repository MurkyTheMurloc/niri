use std::cell::RefCell;
use std::ffi::CString;
use std::rc::Rc;

use glam::{Mat3, Vec2};
use smithay::backend::renderer::element::{Element, Id, Kind, RenderElement, UnderlyingStorage};
use smithay::backend::renderer::gles::{
    ffi, link_program, Capability, GlesError, GlesFrame, GlesRenderer, GlesTexture, Uniform,
    UniformDesc, UniformName, UniformType,
};
use smithay::backend::renderer::utils::{CommitCounter, OpaqueRegions};
use smithay::backend::renderer::DebugFlags;
use smithay::utils::user_data::UserDataMap;
use smithay::utils::{Buffer, Logical, Physical, Point, Rectangle, Scale, Size};

use super::renderer::AsGlesFrame;
use super::resources::Resources;
use super::shaders::{ProgramType, Shaders};
use crate::backend::tty::{TtyFrame, TtyRenderer, TtyRendererError};

/// Renders a shader with optional texture input, on the primary GPU.
#[derive(Debug, Clone)]
pub struct ShaderRenderElement {
    program: ProgramType,
    id: Id,
    commit_counter: CommitCounter,
    area: Rectangle<f64, Logical>,
    opaque_regions: Option<Rc<[Rectangle<f64, Logical>]>>,
    // Should only be used for visual improvements, i.e. corner radius anti-aliasing.
    scale: f32,
    alpha: f32,
    additional_uniforms: Rc<[Uniform<'static>]>,
    textures: Option<Rc<[(&'static str, GlesTexture)]>>,
    kind: Kind,
}

#[derive(Debug, Clone)]
pub struct ShaderProgram(Rc<ShaderProgramInner>);

#[derive(Debug)]
struct DebugShaderProgram {
    internal: ShaderProgramInternal,
    uniform_tint: ffi::types::GLint,
}

#[derive(Debug)]
struct ShaderProgramInner {
    normal: ShaderProgramInternal,
    // Lazily compiled only if `DebugFlags::TINT` is toggled on, halving startup GLSL
    // compilations and GPU shader memory in normal sessions.
    debug: RefCell<Option<Option<DebugShaderProgram>>>,
    debug_src: Box<str>,
    uniform_specs: Box<[(Box<str>, UniformType)]>,
    texture_names: Box<[Box<str>]>,
}

#[derive(Debug)]
struct ShaderProgramInternal {
    program: ffi::types::GLuint,
    uniform_tex_matrix: ffi::types::GLint,
    uniform_matrix: ffi::types::GLint,
    uniform_size: ffi::types::GLint,
    uniform_scale: ffi::types::GLint,
    uniform_alpha: ffi::types::GLint,
    attrib_vert: ffi::types::GLint,
    attrib_vert_position: ffi::types::GLint,
    // Flat slices (~6-10 entries): faster linear scan and much smaller than SipHash HashMaps.
    additional_uniforms: Box<[(Box<str>, UniformDesc)]>,
    texture_uniforms: Box<[(Box<str>, ffi::types::GLint)]>,
}

impl ShaderProgramInternal {
    #[inline]
    fn get_uniform(&self, name: &str) -> Option<&UniformDesc> {
        self.additional_uniforms
            .iter()
            .find(|(k, _)| k.as_ref() == name)
            .map(|(_, v)| v)
    }

    #[inline]
    fn get_texture_uniform(&self, name: &str) -> Option<ffi::types::GLint> {
        self.texture_uniforms
            .iter()
            .find(|(k, _)| k.as_ref() == name)
            .map(|(_, v)| *v)
    }
}

impl PartialEq for ShaderProgram {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

unsafe fn build_program_internal(
    gl: &ffi::Gles2,
    program: ffi::types::GLuint,
    uniform_specs: &[(Box<str>, UniformType)],
    texture_names: &[Box<str>],
) -> ShaderProgramInternal {
    let vert = c"vert";
    let vert_position = c"vert_position";
    let matrix = c"matrix";
    let tex_matrix = c"tex_matrix";
    let size = c"niri_size";
    let scale = c"niri_scale";
    let alpha = c"niri_alpha";

    ShaderProgramInternal {
        program,
        uniform_matrix: gl.GetUniformLocation(program, matrix.as_ptr()),
        uniform_tex_matrix: gl.GetUniformLocation(program, tex_matrix.as_ptr()),
        uniform_size: gl.GetUniformLocation(program, size.as_ptr()),
        uniform_scale: gl.GetUniformLocation(program, scale.as_ptr()),
        uniform_alpha: gl.GetUniformLocation(program, alpha.as_ptr()),
        attrib_vert: gl.GetAttribLocation(program, vert.as_ptr()),
        attrib_vert_position: gl.GetAttribLocation(program, vert_position.as_ptr()),
        additional_uniforms: uniform_specs
            .iter()
            .map(|(uname, utype)| {
                let name = CString::new(uname.as_bytes()).expect("Interior null in name");
                let location = gl.GetUniformLocation(program, name.as_ptr());
                (
                    uname.clone(),
                    UniformDesc {
                        location,
                        type_: *utype,
                    },
                )
            })
            .collect(),
        texture_uniforms: texture_names
            .iter()
            .map(|tname| {
                let name = CString::new(tname.as_bytes()).expect("Interior null in name");
                let location = gl.GetUniformLocation(program, name.as_ptr());
                (tname.clone(), location)
            })
            .collect(),
    }
}

unsafe fn compile_program(
    gl: &ffi::Gles2,
    src: &str,
    additional_uniforms: &[UniformName<'_>],
    texture_uniforms: &[&str],
) -> Result<ShaderProgram, GlesError> {
    let shader = format!("#version 100\n{src}");
    let program = unsafe { link_program(gl, include_str!("shaders/texture.vert"), &shader)? };

    let uniform_specs: Box<[(Box<str>, UniformType)]> = additional_uniforms
        .iter()
        .map(|u| (u.name.as_ref().into(), u.type_))
        .collect();
    let texture_names: Box<[Box<str>]> = texture_uniforms.iter().map(|&n| n.into()).collect();

    let normal = build_program_internal(gl, program, &uniform_specs, &texture_names);

    Ok(ShaderProgram(Rc::new(ShaderProgramInner {
        normal,
        debug: RefCell::new(None),
        debug_src: src.into(),
        uniform_specs,
        texture_names,
    })))
}

impl ShaderProgram {
    pub fn compile(
        renderer: &mut GlesRenderer,
        src: &str,
        additional_uniforms: &[UniformName<'_>],
        texture_uniforms: &[&str],
    ) -> Result<Self, GlesError> {
        renderer.with_context(move |gl| unsafe {
            compile_program(gl, src, additional_uniforms, texture_uniforms)
        })?
    }

    pub fn destroy(self, renderer: &mut GlesRenderer) -> Result<(), GlesError> {
        renderer.with_context(move |gl| unsafe {
            gl.DeleteProgram(self.0.normal.program);
            if let Some(Some(debug)) = self.0.debug.borrow().as_ref() {
                gl.DeleteProgram(debug.internal.program);
            }
        })
    }
}

impl ShaderRenderElement {
    pub fn new(
        program: ProgramType,
        size: Size<f64, Logical>,
        opaque_regions: Option<Rc<[Rectangle<f64, Logical>]>>,
        // Should only be used for visual improvements, i.e. corner radius anti-aliasing.
        scale: f32,
        alpha: f32,
        additional_uniforms: Rc<[Uniform<'static>]>,
        textures: Option<Rc<[(&'static str, GlesTexture)]>>,
        kind: Kind,
    ) -> Self {
        Self {
            program,
            id: Id::new(),
            commit_counter: CommitCounter::default(),
            area: Rectangle::from_size(size),
            opaque_regions,
            scale,
            alpha,
            additional_uniforms,
            textures,
            kind,
        }
    }

    pub fn empty(program: ProgramType, kind: Kind) -> Self {
        Self {
            program,
            id: Id::new(),
            commit_counter: CommitCounter::default(),
            area: Rectangle::default(),
            opaque_regions: None,
            scale: 1.,
            alpha: 1.,
            additional_uniforms: Rc::new([]),
            textures: None,
            kind,
        }
    }

    pub fn damage_all(&mut self) {
        self.commit_counter.increment();
    }

    pub fn update(
        &mut self,
        size: Size<f64, Logical>,
        opaque_regions: Option<Rc<[Rectangle<f64, Logical>]>>,
        scale: f32,
        alpha: f32,
        uniforms: Rc<[Uniform<'static>]>,
        textures: Option<Rc<[(&'static str, GlesTexture)]>>,
    ) {
        self.area.size = size;
        self.opaque_regions = opaque_regions;
        self.scale = scale;
        self.alpha = alpha;
        self.additional_uniforms = uniforms;
        self.textures = textures;

        self.commit_counter.increment();
    }

    pub fn with_location(mut self, location: Point<f64, Logical>) -> Self {
        self.area.loc = location;
        self
    }

    pub fn with_alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }
}

impl Element for ShaderRenderElement {
    fn id(&self) -> &Id {
        &self.id
    }

    fn current_commit(&self) -> CommitCounter {
        self.commit_counter
    }

    fn src(&self) -> Rectangle<f64, Buffer> {
        Rectangle::from_size(Size::from((1., 1.)))
    }

    fn geometry(&self, scale: Scale<f64>) -> Rectangle<i32, Physical> {
        self.area.to_physical_precise_round(scale)
    }

    fn opaque_regions(&self, scale: Scale<f64>) -> OpaqueRegions<i32, Physical> {
        let Some(regions) = &self.opaque_regions else {
            return OpaqueRegions::default();
        };
        regions
            .iter()
            .map(|region| region.to_physical_precise_down(scale))
            .collect()
    }

    fn alpha(&self) -> f32 {
        self.alpha
    }

    fn kind(&self) -> Kind {
        self.kind
    }
}

impl RenderElement<GlesRenderer> for ShaderRenderElement {
    fn draw(
        &self,
        frame: &mut GlesFrame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dest: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        _opaque_regions: &[Rectangle<i32, Physical>],
        _cache: Option<&UserDataMap>,
    ) -> Result<(), GlesError> {
        let _span = tracy_client::span!("ShaderRenderElement::draw");

        let frame = frame.as_gles_frame();

        let Some(shader) = Shaders::get_from_frame(frame).program(self.program) else {
            return Ok(());
        };

        let Some(resources) = Resources::get(frame) else {
            return Ok(());
        };
        let mut resources = resources.borrow_mut();

        let supports_instancing = frame.capabilities().contains(&Capability::Instancing);

        // prepare the vertices
        resources.vertices.clear();
        if supports_instancing {
            resources.vertices.extend(damage.iter().flat_map(|rect| {
                let dest_size = dest.size;

                let rect_constrained_loc = rect
                    .loc
                    .constrain(Rectangle::from_extremities((0, 0), dest_size.to_point()));
                let rect_clamped_size = rect.size.clamp(
                    (0, 0),
                    (dest_size.to_point() - rect_constrained_loc).to_size(),
                );

                let rect = Rectangle::new(rect_constrained_loc, rect_clamped_size);
                [
                    rect.loc.x as f32,
                    rect.loc.y as f32,
                    rect.size.w as f32,
                    rect.size.h as f32,
                ]
            }));
        } else {
            resources.vertices.extend(damage.iter().flat_map(|rect| {
                let dest_size = dest.size;

                let rect_constrained_loc = rect
                    .loc
                    .constrain(Rectangle::from_extremities((0, 0), dest_size.to_point()));
                let rect_clamped_size = rect.size.clamp(
                    (0, 0),
                    (dest_size.to_point() - rect_constrained_loc).to_size(),
                );

                let rect = Rectangle::new(rect_constrained_loc, rect_clamped_size);
                // Add the 4 f32s per damage rectangle for each of the 6 vertices.
                (0..6).flat_map(move |_| {
                    [
                        rect.loc.x as f32,
                        rect.loc.y as f32,
                        rect.size.w as f32,
                        rect.size.h as f32,
                    ]
                })
            }));
        }

        if resources.vertices.is_empty() {
            return Ok(());
        }

        // dest position and scale
        let mut matrix = Mat3::from_translation(Vec2::new(dest.loc.x as f32, dest.loc.y as f32));

        let scale = src.size.to_f64() / dest.size.to_f64();
        let tex_matrix = Mat3::from_scale(Vec2::new(scale.x as f32, scale.y as f32));
        let tex_matrix =
            Mat3::from_translation(Vec2::new(src.loc.x as f32, src.loc.y as f32)) * tex_matrix;

        //apply output transformation
        matrix = Mat3::from_cols_array(frame.projection()) * matrix;

        let has_debug = !frame.debug_flags().is_empty();
        let has_tint = frame.debug_flags().contains(DebugFlags::TINT);

        // render
        let span_loc = smithay::gpu_span_location!("draw shader");
        frame.with_profiled_context(span_loc, move |gl| -> Result<(), GlesError> {
            // Lazily compile the debug shader variant only if DebugFlags::TINT is ever enabled.
            let debug_guard = if has_debug {
                let mut debug_slot = shader.0.debug.borrow_mut();
                if debug_slot.is_none() {
                    let debug_src = format!("#version 100\n#define DEBUG_FLAGS\n{}", shader.0.debug_src);
                    let compiled = unsafe {
                        match link_program(gl, include_str!("shaders/texture.vert"), &debug_src) {
                            Ok(debug_program) => {
                                let internal = build_program_internal(
                                    gl,
                                    debug_program,
                                    &shader.0.uniform_specs,
                                    &shader.0.texture_names,
                                );
                                let uniform_tint =
                                    gl.GetUniformLocation(debug_program, c"niri_tint".as_ptr());
                                Some(DebugShaderProgram {
                                    internal,
                                    uniform_tint,
                                })
                            }
                            Err(err) => {
                                warn!("error compiling debug shader variant: {err:?}");
                                None
                            }
                        }
                    };
                    *debug_slot = Some(compiled);
                }
                drop(debug_slot);
                Some(shader.0.debug.borrow())
            } else {
                None
            };

            let (program, debug_tint_loc) = match debug_guard
                .as_ref()
                .and_then(|g| g.as_ref())
                .and_then(|opt| opt.as_ref())
            {
                Some(debug) => (&debug.internal, Some(debug.uniform_tint)),
                None => (&shader.0.normal, None),
            };

            let textures = self.textures.as_deref().unwrap_or(&[]);

            unsafe {
                for (i, (_, texture)) in textures.iter().enumerate() {
                    gl.ActiveTexture(ffi::TEXTURE0 + i as u32);
                    gl.BindTexture(ffi::TEXTURE_2D, texture.tex_id());
                    gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_MIN_FILTER, ffi::LINEAR as i32);
                    gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_MAG_FILTER, ffi::LINEAR as i32);
                    gl.TexParameteri(
                        ffi::TEXTURE_2D,
                        ffi::TEXTURE_WRAP_S,
                        ffi::CLAMP_TO_BORDER as i32,
                    );
                    gl.TexParameteri(
                        ffi::TEXTURE_2D,
                        ffi::TEXTURE_WRAP_T,
                        ffi::CLAMP_TO_BORDER as i32,
                    );
                }

                gl.UseProgram(program.program);

                for (i, (name, _)) in textures.iter().enumerate() {
                    let loc = program
                        .get_texture_uniform(name)
                        .ok_or_else(|| GlesError::UnknownUniform((*name).to_owned()))?;
                    gl.Uniform1i(loc, i as i32);
                }

                gl.UniformMatrix3fv(
                    program.uniform_matrix,
                    1,
                    ffi::FALSE,
                    matrix.as_ref().as_ptr(),
                );
                gl.UniformMatrix3fv(
                    program.uniform_tex_matrix,
                    1,
                    ffi::FALSE,
                    tex_matrix.as_ref().as_ptr(),
                );
                gl.Uniform2f(program.uniform_size, dest.size.w as f32, dest.size.h as f32);
                gl.Uniform1f(program.uniform_scale, self.scale);
                gl.Uniform1f(program.uniform_alpha, self.alpha);

                if let Some(uniform_tint) = debug_tint_loc {
                    let tint = if has_tint { 1.0f32 } else { 0.0f32 };
                    gl.Uniform1f(uniform_tint, tint);
                }

                for uniform in &*self.additional_uniforms {
                    let desc = program.get_uniform(&uniform.name).ok_or_else(|| {
                        GlesError::UnknownUniform(uniform.name.clone().into_owned())
                    })?;
                    uniform.value.set(gl, desc)?;
                }

                gl.EnableVertexAttribArray(program.attrib_vert as u32);
                gl.BindBuffer(ffi::ARRAY_BUFFER, resources.vbos[0]);
                gl.VertexAttribPointer(
                    program.attrib_vert as u32,
                    2,
                    ffi::FLOAT,
                    ffi::FALSE,
                    0,
                    std::ptr::null(),
                );

                // vert_position
                gl.EnableVertexAttribArray(program.attrib_vert_position as u32);
                gl.BindBuffer(ffi::ARRAY_BUFFER, resources.vbos[1]);
                gl.BufferData(
                    ffi::ARRAY_BUFFER,
                    (std::mem::size_of::<ffi::types::GLfloat>() * resources.vertices.len())
                        as isize,
                    resources.vertices.as_ptr() as *const _,
                    ffi::STREAM_DRAW,
                );

                gl.VertexAttribPointer(
                    program.attrib_vert_position as u32,
                    4,
                    ffi::FLOAT,
                    ffi::FALSE,
                    0,
                    std::ptr::null(),
                );

                let damage_len = damage.len() as i32;
                if supports_instancing {
                    gl.VertexAttribDivisor(program.attrib_vert as u32, 0);
                    gl.VertexAttribDivisor(program.attrib_vert_position as u32, 1);
                    gl.DrawArraysInstanced(ffi::TRIANGLE_STRIP, 0, 4, damage_len);
                    gl.VertexAttribDivisor(program.attrib_vert_position as u32, 0);
                } else {
                    // When we have more than 10 rectangles, draw them in batches of 10.
                    for i in 0..(damage_len - 1) / 10 {
                        gl.DrawArrays(ffi::TRIANGLES, 0, 10 * 6);

                        // Set damage pointer to the next 10 rectangles.
                        let offset = (i + 1) as usize
                            * 10
                            * 6
                            * 4
                            * std::mem::size_of::<ffi::types::GLfloat>();
                        gl.VertexAttribPointer(
                            program.attrib_vert_position as u32,
                            4,
                            ffi::FLOAT,
                            ffi::FALSE,
                            0,
                            offset as *const _,
                        );
                    }

                    // Draw the up to 10 remaining rectangles.
                    let count = ((damage_len - 1) % 10 + 1) * 6;
                    gl.DrawArrays(ffi::TRIANGLES, 0, count);
                }

                gl.BindBuffer(ffi::ARRAY_BUFFER, 0);
                if !textures.is_empty() {
                    gl.BindTexture(ffi::TEXTURE_2D, 0);
                    gl.ActiveTexture(ffi::TEXTURE0);
                    gl.BindTexture(ffi::TEXTURE_2D, 0);
                }
                gl.DisableVertexAttribArray(program.attrib_vert as u32);
                gl.DisableVertexAttribArray(program.attrib_vert_position as u32);
            }

            Ok(())
        })??;

        Ok(())
    }

    fn underlying_storage(&self, _renderer: &mut GlesRenderer) -> Option<UnderlyingStorage<'_>> {
        // If scanout for things other than Wayland buffers is implemented, this will need to take
        // the target GPU into account.
        None
    }
}

impl<'render> RenderElement<TtyRenderer<'render>> for ShaderRenderElement {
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
        _renderer: &mut TtyRenderer<'render>,
    ) -> Option<UnderlyingStorage<'_>> {
        // If scanout for things other than Wayland buffers is implemented, this will need to take
        // the target GPU into account.
        None
    }
}
