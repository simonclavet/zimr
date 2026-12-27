//! A shader that imports a file of zimr's own by its name, beside one of this project's by its path (`configureShaded`
//! in build.zig): a gradient as deep as a level of the light's points is wide.

const zm = @import("zm");
const vec4 = zm.vec4;
const _f32 = zm._f32;
const light_points = @import("light_points");
const shader_externs = @import("lit_fs_externs");
const tint = @import("tint.zig");

pub const Io = shader_externs.IoT(void);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;
    const column: f32 = @floor(io_in.frag_tex_coord[0] * _f32(light_points.level_width));
    const light: f32 = column / _f32(light_points.level_width);
    out.out_color = vec4(light, light, tint.most_blue * light, 1.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
