//! examples/cubyz/shaders/chunk_opaque_fs.zig - opaque voxel chunk fragment shader (pure Zig): the land's
//! (`land_shader.zig`), without the light that bounces.

const land_shader = @import("land_shader.zig");
const shader_io = @import("chunk_opaque_fs_io.zig");
const shader_externs = @import("chunk_opaque_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub const shaderMain = land_shader.LandShader(Io, Out, false).shaderMain;

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
