//! life_light_fs_io - what `life_light_fs` is given, and what it makes.
const zm = @import("zm");
const Vec = zm.Vec;
const common = @import("life_light_common_io.zig");

pub const Inputs = common.Interp;

pub const Outputs = struct {
    final_color: Vec,
};
