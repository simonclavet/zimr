//! examples/cubyz/shaders/hiker_mask_fs_io.zig - constant-channel silhouette mask FS schema.

const zm = @import("zm");
const Vec = zm.Vec;

pub const Inputs = struct {};

pub const Outputs = struct {
    out_color: Vec,
};

pub const Ubo = struct {
    /// Constant mask value written into `hiker_mask_rt`: `(0, 1, 0, 1)` for full body, `(1, 1, 0, 1)` for visible.
    mask_color: Vec,
};
