//! examples/cubyz/shaders/hiker_mask_fs.zig - writes a constant channel flag into `hiker_mask_rt`.
//!
//! Drawn twice in one pass into `hiker_mask_rt` (sharing `hdr_scene_rt.depth_view` read-only):
//!   1. `.always` with `(0, 1, 0, 1)` marks the whole union silhouette in `G` (zero seams at limb joints
//!      and continuous across foreground trees so no fake contour appears along a tree trunk);
//!   2. `.less_equal_no_write` with `(1, 1, 0, 1)` marks terrain-visible fragments in `R` while keeping `G = 1`.

const shader_io = @import("hiker_mask_fs_io.zig");
const shader_externs = @import("hiker_mask_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;
    out.out_color = io_in.u.mask_color;
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
