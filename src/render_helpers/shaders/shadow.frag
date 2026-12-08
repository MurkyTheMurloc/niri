precision highp float;

#if defined(DEBUG_FLAGS)
uniform float niri_tint;
#endif

uniform float niri_alpha;
uniform float niri_scale;

uniform vec2 niri_size;
varying vec2 niri_v_coords;

uniform vec4 shadow_color;
uniform float sigma;

uniform mat3 input_to_geo;
uniform vec2 geo_size;
uniform vec4 corner_radius;

uniform mat3 window_input_to_geo;
uniform vec2 window_geo_size;
uniform vec4 window_corner_radius;

// Based on: https://madebyevan.com/shaders/fast-rounded-rectangle-shadows/
//
// License: CC0 (http://creativecommons.org/publicdomain/zero/1.0/)

// This approximates the error function, needed for the gaussian integral
vec2 erf(vec2 x) {
  vec2 s = sign(x), a = abs(x);
  x = 1.0 + (0.278393 + (0.230389 + 0.078108 * (a * a)) * a) * a;
  x *= x;
  return s - s / (x * x);
}

// Return the mask for the shadow of a box from lower to upper
float roundedBoxShadow(vec2 lower, vec2 upper, vec2 point, float sigma, float corner) {
  // Center everything to make the math easier
  vec2 center = (lower + upper) * 0.5;
  vec2 halfSize = (upper - lower) * 0.5;
  point -= center;

  // The signal is only non-zero in a limited range, so don't waste samples
  float low = point.y - halfSize.y;
  float high = point.y + halfSize.y;
  float start = clamp(-3.0 * sigma, low, high);
  float end = clamp(3.0 * sigma, low, high);

  // Hoist loop-invariant terms out of the 4-iteration sampling loop.
  float step = (end - start) * 0.25;
  float inv_sigma = 1.0 / sigma;
  float inv_2sigma2 = -0.5 * inv_sigma * inv_sigma;
  float inv_sqrt2_sigma = 0.7071067811865475 * inv_sigma;
  float corner_sq = corner * corner;
  vec2 inner_half = halfSize - vec2(corner);

  float y = start + step * 0.5;
  float value = 0.0;
  for (int i = 0; i < 4; i++) {
    float delta = min(inner_half.y - abs(point.y - y), 0.0);
    float curved = inner_half.x + sqrt(max(0.0, corner_sq - delta * delta));
    vec2 integral = 0.5 + 0.5 * erf((point.x + vec2(-curved, curved)) * inv_sqrt2_sigma);
    value += (integral.y - integral.x) * exp(y * y * inv_2sigma2);
    y += step;
  }

  // Factor out 1 / sqrt(2 * pi) * inv_sigma * step once after the loop.
  return value * (0.3989422804014327 * inv_sigma * step);
}

float niri_rounding_alpha(vec2 coords, vec2 size, vec4 corner_radius);

void main() {
    float cutout = 1.0;
    // Cut out the inside of the window geometry first so covered interior pixels skip the
    // expensive 4-tap gaussian/erf shadow evaluation altogether.
    if (window_geo_size != vec2(0.0, 0.0)) {
        vec3 coords_window_geo = window_input_to_geo * vec3(niri_v_coords, 1.0);
        if (0.0 <= coords_window_geo.x && coords_window_geo.x <= window_geo_size.x
                && 0.0 <= coords_window_geo.y && coords_window_geo.y <= window_geo_size.y) {
            cutout = 1.0 - niri_rounding_alpha(coords_window_geo.xy, window_geo_size, window_corner_radius);
        }
    }

    vec4 color = vec4(0.0);
    if (cutout > 0.0) {
        vec3 coords_geo = input_to_geo * vec3(niri_v_coords, 1.0);
        float shadow_value;
        if (sigma < 0.1) {
            // With low enough sigma just draw a rounded rectangle.
            shadow_value = niri_rounding_alpha(coords_geo.xy, geo_size, corner_radius);
        } else {
            shadow_value = roundedBoxShadow(
                vec2(0.0, 0.0),
                geo_size,
                coords_geo.xy,
                sigma,
                // FIXME: figure out how to blur with different corner radii.
                //
                // GTK seems to call blurring separately for the rect and for the 4 corners:
                // https://gitlab.gnome.org/GNOME/gtk/-/blob/gtk-4-16/gsk/gpu/shaders/gskgpuboxshadow.glsl
                corner_radius.x
            );
        }
        color = shadow_color * (shadow_value * cutout * niri_alpha);
    }

#if defined(DEBUG_FLAGS)
    if (niri_tint == 1.0)
        color = vec4(0.0, 0.2, 0.0, 0.2) + color * 0.8;
#endif

    gl_FragColor = color;
}
