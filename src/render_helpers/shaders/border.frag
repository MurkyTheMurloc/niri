precision highp float;

#if defined(DEBUG_FLAGS)
uniform float niri_tint;
#endif

uniform float niri_alpha;
uniform float niri_scale;

uniform vec2 niri_size;
varying vec2 niri_v_coords;

uniform float colorspace;
// Pre-converted and premultiplied on CPU in the target interpolation space:
// - srgb (0): premultiplied sRGB RGBA
// - srgb-linear (1): premultiplied linear RGB + alpha
// - oklab (2): premultiplied Oklab (L, a, b) + alpha
// - oklch (3): premultiplied L, C, unpremultiplied hue in radians (color_to.z = h_from + h_delta), alpha
uniform vec4 color_from;
uniform vec4 color_to;
// Precomputed gradient projection: frac = clamp(dot(coords, grad_vec_inv) + grad_bias, 0.0, 1.0)
uniform vec2 grad_vec_inv;
uniform float grad_bias;

uniform mat3 input_to_geo;
uniform vec2 geo_size;
uniform vec4 outer_radius;
uniform float border_width;

vec4 premul_rect(vec4 color) {
    color.rgb *= color.a;
    return color;
}

vec4 unpremul_rect(vec4 color) {
    if (color.a == 0.0)
        return color;

    color.rgb /= color.a;
    return color;
}

vec4 unpremul_lch(vec4 color) {
    if (color.a == 0.0)
        return color;

    color.xy /= color.a;
    return color;
}

vec3 linear_to_srgb(vec3 color) {
    return pow(max(color, vec3(0.0)), vec3(1.0 / 2.2));
}

vec3 lch_to_lab(vec3 color) {
    return vec3(
        color.x,
        color.y * cos(color.z),
        color.y * sin(color.z)
    );
}

vec3 oklab_to_linear(vec3 color) {
    const mat3 oklab_to_lms = mat3(
        vec3(1.0, 0.3963377774, 0.2158037573),
        vec3(1.0, -0.1055613458, -0.0638541728),
        vec3(1.0, -0.0894841775, -1.2914855480)
    );
    const mat3 lms_to_rgb = mat3(
        vec3(4.0767416621, -3.3077115913, 0.2309699292),
        vec3(-1.2684380046, 2.6097574011, -0.3413193965),
        vec3(-0.0041960863, -0.7034186147, 1.7076147010)
    );
    vec3 lms = color * oklab_to_lms;
    // Avoid pow(negative, 3.0) which is undefined behavior in GLSL ES 1.00.
    lms = lms * lms * lms;
    return lms * lms_to_rgb;
}

vec4 color_mix(vec4 color1, vec4 color2, float color_ratio) {
    // srgb (already premultiplied on CPU)
    if (colorspace == 0.0) {
        return mix(color1, color2, color_ratio);
    }

    vec4 color_out;
    // srgb-linear
    if (colorspace == 1.0) {
        color_out = unpremul_rect(mix(color1, color2, color_ratio));
    // oklab
    } else if (colorspace == 2.0) {
        color_out = unpremul_rect(mix(color1, color2, color_ratio));
        color_out.rgb = oklab_to_linear(color_out.xyz);
    // oklch (hue_from and hue_from + hue_delta already in radians on CPU)
    } else {
        color_out = unpremul_lch(mix(color1, color2, color_ratio));
        color_out.rgb = clamp(oklab_to_linear(lch_to_lab(color_out.xyz)), 0.0, 1.0);
    }

    return premul_rect(vec4(linear_to_srgb(color_out.rgb), color_out.a));
}

vec4 gradient_color(vec2 coords) {
    float frac = clamp(dot(coords, grad_vec_inv) + grad_bias, 0.0, 1.0);
    return color_mix(color_from, color_to, frac);
}

float niri_rounding_alpha(vec2 coords, vec2 size, vec4 corner_radius);

void main() {
    vec3 coords_geo = input_to_geo * vec3(niri_v_coords, 1.0);
    float shape_alpha = niri_rounding_alpha(coords_geo.xy, geo_size, outer_radius);

    if (border_width > 0.0 && shape_alpha > 0.0) {
        vec2 inner_coords = coords_geo.xy - vec2(border_width);
        vec2 inner_geo_size = geo_size - vec2(border_width * 2.0);
        if (0.0 <= inner_coords.x && inner_coords.x <= inner_geo_size.x
                && 0.0 <= inner_coords.y && inner_coords.y <= inner_geo_size.y)
        {
            vec4 inner_radius = max(outer_radius - vec4(border_width), 0.0);
            shape_alpha *= (1.0 - niri_rounding_alpha(inner_coords, inner_geo_size, inner_radius));
        }
    }

    vec4 color = vec4(0.0);
    if (shape_alpha > 0.0) {
        color = gradient_color(coords_geo.xy) * (shape_alpha * niri_alpha);
    }

#if defined(DEBUG_FLAGS)
    if (niri_tint == 1.0)
        color = vec4(0.0, 0.2, 0.0, 0.2) + color * 0.8;
#endif

    gl_FragColor = color;
}
