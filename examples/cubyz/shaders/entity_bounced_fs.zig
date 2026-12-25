//! examples/cubyz/shaders/entity_bounced_fs.zig - the fragment shader of the things that are no part of the land
//! (`entity_shader.zig`) with the light that bounces: the same as `entity_box_fs.zig`, and it reads the points of
//! `src/gpu/forest_light_points.zig`.

const entity_shader = @import("entity_shader.zig");
const shader_io = @import("entity_bounced_fs_io.zig");
const shader_externs = @import("entity_bounced_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub const shaderMain = entity_shader.EntityShader(Io, Out, true).shaderMain;

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
