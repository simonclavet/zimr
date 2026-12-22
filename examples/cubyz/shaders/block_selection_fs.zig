//! examples/cubyz/shaders/block_selection_fs.zig - crisp edge-frame highlight for targeted voxels.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const vec4 = zm.vec4;
const shader_io = @import("block_selection_fs_io.zig");
const shader_externs = @import("block_selection_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const uv: Vec2 = io_in.uv;
    const edge_u: f32 = @min(uv[0], 1.0 - uv[0]);
    const edge_v: f32 = @min(uv[1], 1.0 - uv[1]);
    const edge_dist: f32 = @min(edge_u, edge_v);

    const thickness: f32 = io_in.u.params[0];
    const fill_alpha: f32 = io_in.u.params[1];
    const col: Vec = io_in.u.border_color;

    if (edge_dist <= thickness) {
        out.out_color = col;
    } else {
        out.out_color = vec4(col[0], col[1], col[2], fill_alpha);
    }
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
