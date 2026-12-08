#version 100

precision highp float;

varying vec2 v_coords;

uniform sampler2D tex;
// Pre-multiplied (half_pixel * offset) on CPU.
uniform vec2 half_pixel;

void main() {
    vec2 o = half_pixel;
    vec2 o2 = o * 2.0;

    // Four edge centers
    vec4 edges = texture2D(tex, v_coords + vec2(-o2.x, 0.0));
    edges += texture2D(tex, v_coords + vec2( o2.x, 0.0));
    edges += texture2D(tex, v_coords + vec2(0.0, -o2.y));
    edges += texture2D(tex, v_coords + vec2(0.0,  o2.y));

    // Four diagonal corners (weight 2 each)
    vec4 diag = texture2D(tex, v_coords + vec2(-o.x,  o.y));
    diag += texture2D(tex, v_coords + vec2( o.x,  o.y));
    diag += texture2D(tex, v_coords + vec2(-o.x, -o.y));
    diag += texture2D(tex, v_coords + vec2( o.x, -o.y));

    gl_FragColor = (edges + diag * 2.0) * (1.0 / 12.0);
}
