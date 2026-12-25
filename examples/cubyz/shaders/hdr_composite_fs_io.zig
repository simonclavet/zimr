//! examples/cubyz/shaders/hdr_composite_fs_io.zig - HDR bloom combine, underwater caustics,
//! the glow of a campfire at the picture's rim, and tone-map FS schema.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const shader = @import("shader_interface");

pub const Inputs = struct {
    v_uv: Vec2,
};

pub const Outputs = struct {
    out_color: Vec,
};

pub const Samplers = struct {
    scene: shader.Sampler2D(.albedo, .{}),
    bloom: shader.Sampler2D(.albedo, .{}),
};

pub const Ubo = struct {
    /// x = bloom_intensity (0 when disabled), y = eye_in_water (0 or 1), z = time_sec, w = exposure.
    params: Vec,
    /// x = how much a fire close by glows at the picture's rim (0..1); y, z, w = unused.
    fire_glow: Vec,
};
