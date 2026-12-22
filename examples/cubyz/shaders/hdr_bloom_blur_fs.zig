//! examples/cubyz/shaders/hdr_bloom_blur_fs.zig - 9-tap separable Gaussian blur on rgba16_float.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const vec2 = zm.vec2;
const vec4 = zm.vec4;
const shader_io = @import("hdr_bloom_blur_fs_io.zig");
const shader_externs = @import("hdr_bloom_blur_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const uv: Vec2 = io_in.v_uv;
    const dx: f32 = io_in.u.dir[0];
    const dy: f32 = io_in.u.dir[1];

    const c0: Vec = io_in.src(uv);
    const p1: Vec = io_in.src(vec2(uv[0] + dx * 1.0, uv[1] + dy * 1.0));
    const n1: Vec = io_in.src(vec2(uv[0] - dx * 1.0, uv[1] - dy * 1.0));
    const p2: Vec = io_in.src(vec2(uv[0] + dx * 2.0, uv[1] + dy * 2.0));
    const n2: Vec = io_in.src(vec2(uv[0] - dx * 2.0, uv[1] - dy * 2.0));
    const p3: Vec = io_in.src(vec2(uv[0] + dx * 3.0, uv[1] + dy * 3.0));
    const n3: Vec = io_in.src(vec2(uv[0] - dx * 3.0, uv[1] - dy * 3.0));
    const p4: Vec = io_in.src(vec2(uv[0] + dx * 4.0, uv[1] + dy * 4.0));
    const n4: Vec = io_in.src(vec2(uv[0] - dx * 4.0, uv[1] - dy * 4.0));

    const w0: f32 = 0.2270270;
    const w1: f32 = 0.1945946;
    const w2: f32 = 0.1216216;
    const w3: f32 = 0.0540541;
    const w4: f32 = 0.0162162;

    const r: f32 = c0[0] * w0 + (p1[0] + n1[0]) * w1 + (p2[0] + n2[0]) * w2 +
        (p3[0] + n3[0]) * w3 + (p4[0] + n4[0]) * w4;
    const g: f32 = c0[1] * w0 + (p1[1] + n1[1]) * w1 + (p2[1] + n2[1]) * w2 +
        (p3[1] + n3[1]) * w3 + (p4[1] + n4[1]) * w4;
    const b: f32 = c0[2] * w0 + (p1[2] + n1[2]) * w1 + (p2[2] + n2[2]) * w2 +
        (p3[2] + n3[2]) * w3 + (p4[2] + n4[2]) * w4;

    out.out_color = vec4(r, g, b, 1.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
