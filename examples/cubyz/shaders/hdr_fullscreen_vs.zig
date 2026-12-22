//! examples/cubyz/shaders/hdr_fullscreen_vs.zig - zero-VBO oversized triangle VS for HDR post passes.

const zm = @import("zm");
const vec2 = zm.vec2;
const vec4 = zm.vec4;
const shader_io = @import("hdr_fullscreen_vs_io.zig");
const shader_externs = @import("hdr_fullscreen_vs_externs");

pub const Io = shader_externs.IoT(void);
pub const Out = shader_externs.Out;

comptime {
    _ = shader_io;
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;
    const vi: u32 = io_in.vertex_index();
    const cx: f32 = if (vi == 1) 3.0 else -1.0;
    const cy: f32 = if (vi == 2) 3.0 else -1.0;

    out.position = vec4(cx, cy, 0.0, 1.0);
    // NDC (-1..1, y-up) -> render-target UV (0..1, y-down).
    out.v_uv = vec2((cx + 1.0) * 0.5, 1.0 - (cy + 1.0) * 0.5);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
