//! light_show_fs_io - what `light_show_fs` is given, and what it makes.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const shader = @import("shader_interface");
const common = @import("compute_image_common_io.zig");

pub const ubo_group: u32 = 0;

pub const Inputs = common.Interp;

pub const Ubo = struct {
    /// What the light is multiplied by, and what the spread light is.
    light_share: f32,
    spread_share: f32,
    /// The window's width and height, in pixels.
    window: Vec2,
};

pub const Samplers = struct {
    light: shader.Sampler2D(.albedo, .{ .pinned = .{ .group = 0, .binding = 1 } }),
    /// The same light, spread out: the sum of several pictures of it, each more blurred than the last.
    spread: shader.Sampler2D(.emission, .{ .pinned = .{ .group = 0, .binding = 3 } }),
};

pub const Outputs = struct {
    final_color: Vec,
};
