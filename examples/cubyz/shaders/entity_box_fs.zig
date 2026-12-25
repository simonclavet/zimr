//! examples/cubyz/shaders/entity_box_fs.zig - the fragment shader (pure Zig) of the things that are no part of the
//! land, and of what the hand holds: `entity_shader.zig`, without the light that bounces.

const entity_shader = @import("entity_shader.zig");
const shader_io = @import("entity_box_fs_io.zig");
const shader_externs = @import("entity_box_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub const shaderMain = entity_shader.EntityShader(Io, Out, false).shaderMain;

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
