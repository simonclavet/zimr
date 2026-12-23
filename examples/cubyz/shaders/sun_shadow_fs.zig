//! examples/cubyz/shaders/sun_shadow_fs.zig - writes linear light-space depth into rgba16_float.

const zm = @import("zm");
const vec4 = zm.vec4;
const shader_io = @import("sun_shadow_fs_io.zig");
const shader_externs = @import("sun_shadow_fs_externs");

pub const Io = shader_externs.IoT(void);
pub const Out = shader_externs.Out;

comptime {
    _ = shader_io;
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;
    const d: f32 = io_in.light_depth[0];
    out.out_color = vec4(d, d, d, 1.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
