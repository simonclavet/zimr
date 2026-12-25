//! examples/cubyz/shaders/thing_shadow_fs.zig - draws the things that are no part of the land into the map of their
//! shadows (`thing_shadow.zig`). The vertex shader before it is the boxes' own (`entity_box_vs.zig`), with the light's
//! camera in place of the eye.

const zm = @import("zm");
const mulMatPoint = zm.mulMatPoint;
const vec3 = zm.vec3;
const Vec = zm.Vec;
const shader_io = @import("thing_shadow_fs_io.zig");
const shader_externs = @import("thing_shadow_fs_externs");
const thing_shadow = @import("thing_shadow.zig");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;
    const at: Vec = io_in.world_pos;
    out.out_color = thing_shadow.packDepth(mulMatPoint(io_in.u.light_vp, vec3(at[0], at[1], at[2]))[2]);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
