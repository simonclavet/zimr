//! light_spread_fs_io - what `light_spread_fs` is given, and what it makes.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const shader = @import("shader_interface");
const common = @import("compute_image_common_io.zig");

pub const ubo_group: u32 = 0;

pub const Inputs = common.Interp;

pub const Ubo = struct {
    /// One pixel of the smaller picture, in shares of its width and its height.
    pixel: Vec2,
    /// A shader's numbers fill whole rows of four.
    padding: Vec2 = .{ 0, 0 },
};

pub const Samplers = struct {
    smaller: shader.Sampler2D(.albedo, .{ .pinned = .{ .group = 0, .binding = 1 } }),
};

pub const Outputs = struct {
    final_color: Vec,
};
