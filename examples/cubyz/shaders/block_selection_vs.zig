//! examples/cubyz/shaders/block_selection_vs.zig - zero-VBO 36-vertex highlight box generator.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const mulMatPoint = zm.mulMatPoint;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const shader_io = @import("block_selection_vs_io.zig");
const shader_externs = @import("block_selection_vs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const vi: u32 = io_in.vertex_index();
    const dir: u32 = vi / 6;
    const tri_vert: u32 = vi - dir * 6;

    var corner_id: u32 = 0;
    if (tri_vert == 0 or tri_vert == 3) {
        corner_id = 0;
    } else if (tri_vert == 1) {
        corner_id = 1;
    } else if (tri_vert == 2 or tri_vert == 4) {
        corner_id = 2;
    } else {
        corner_id = 3;
    }

    const cu: f32 = if (corner_id == 1 or corner_id == 2) 1.0 else 0.0;
    const cv: f32 = if (corner_id == 2 or corner_id == 3) 1.0 else 0.0;

    var ox: f32 = 0.0;
    var oy: f32 = 0.0;
    var oz: f32 = 0.0;
    if (dir == 0) {
        ox = cu;
        oy = cv;
        oz = 1.0;
    } else if (dir == 1) {
        ox = cu;
        oy = 1.0 - cv;
        oz = 0.0;
    } else if (dir == 2) {
        ox = 1.0;
        oy = cu;
        oz = cv;
    } else if (dir == 3) {
        ox = 0.0;
        oy = 1.0 - cu;
        oz = cv;
    } else if (dir == 4) {
        ox = 1.0 - cu;
        oy = 1.0;
        oz = cv;
    } else {
        ox = cu;
        oy = 0.0;
        oz = cv;
    }

    const low: Vec = io_in.u.box_low;
    const size: Vec = io_in.u.box_size;
    const world_pos: Vec3 = vec3(low[0] + ox * size[0], low[1] + oy * size[1], low[2] + oz * size[2]);

    out.position = mulMatPoint(io_in.u.view_proj, world_pos);
    out.uv = vec2(cu, cv);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
