//! examples/cubyz/shaders/hdr_bloom_bright_fs.zig - soft-knee HDR bright-pass extraction shader.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const vec4 = zm.vec4;
const shader_io = @import("hdr_bloom_bright_fs_io.zig");
const shader_externs = @import("hdr_bloom_bright_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const uv: Vec2 = io_in.v_uv;
    const col: Vec = io_in.src(uv);

    const lum: f32 = col[0] * 0.2126 + col[1] * 0.7152 + col[2] * 0.0722;
    const thresh: f32 = io_in.u.params[0];
    const knee: f32 = @max(io_in.u.params[1], 0.001);

    const soft_raw: f32 = clamp(lum - thresh + knee, 0.0, 2.0 * knee);
    const soft: f32 = (soft_raw * soft_raw) / (4.0 * knee);
    const contrib: f32 = @max(soft, lum - thresh) / @max(lum, 1.0e-4);

    out.out_color = vec4(
        @max(col[0] * contrib, 0.0),
        @max(col[1] * contrib, 0.0),
        @max(col[2] * contrib, 0.0),
        1.0,
    );
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
