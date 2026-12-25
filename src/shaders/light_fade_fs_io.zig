//! light_fade_fs_io - what `light_fade_fs` is given, and what it makes.
const zm = @import("zm");
const Vec = zm.Vec;
const common = @import("compute_image_common_io.zig");

pub const ubo_group: u32 = 0;

pub const Inputs = common.Interp;

pub const Ubo = struct {
    /// What is laid over the light: black, and as opaque as the light is to fade.
    sheet: Vec,
};

pub const Outputs = struct {
    final_color: Vec,
};
