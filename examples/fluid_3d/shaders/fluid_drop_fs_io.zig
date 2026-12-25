//! fluid_drop_fs_io - fragment shader interface for 3D fluid droplets.
const zm = @import("zm");
const Vec = zm.Vec;
const common = @import("fluid_drop_common_io.zig");

pub const Inputs = common.Interp;

pub const Outputs = struct {
    final_color: Vec,
};
