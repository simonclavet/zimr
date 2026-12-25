//! examples/cubyz/shaders/chunk_bounced_fs.zig - the land's fragment shader (`land_shader.zig`) with the light that
//! bounces: the same as `chunk_opaque_fs.zig`, and it reads the points of `src/gpu/forest_light_points.zig`.

const land_shader = @import("land_shader.zig");
const shader_io = @import("chunk_bounced_fs_io.zig");
const shader_externs = @import("chunk_bounced_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub const shaderMain = land_shader.LandShader(Io, Out, true).shaderMain;

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
