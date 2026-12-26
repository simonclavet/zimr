//! examples/cubyz/shaders/hdr_composite_fs_io.zig - HDR bloom, volumetric god rays, tree-occluded
//! sun/moon lens flares, underwater caustics, campfire rim warmth, and filmic tone-map FS schema.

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
    god_rays: shader.Sampler2D(.albedo, .{}),
};

pub const Ubo = struct {
    /// x = bloom_intensity (0 when disabled), y = eye_in_water (0 or 1), z = time_sec, w = exposure.
    params: Vec,
    /// x = campfire rim warmth (0..1), y = sunset_amount (0..1), z = god_ray_strength (0..1), w = is_moon (0 or 1).
    fire_glow: Vec,
    /// x = light_u, y = light_v (projected screen UV), z = flare_intensity (0..1), w = viewport aspect (w/h).
    flare_params: Vec,
    /// rgb = lens flare tint (amber/gold for sun, silver-blue for moon), w = unused.
    flare_color: Vec,
    /// x = 1 / god_ray_width, y = 1 / god_ray_height, z = 1 / scene_width, w = 1 / scene_height.
    texel_sizes: Vec,
    /// x = film stock id (0..6), y = film strength (0..2), z = day_brightness (0.24..1.0), w = optics_ok (0 or 1).
    film_params: Vec,
    /// x = swapchain width in px, y = swapchain height in px, zw = unused.
    screen_dims: Vec,
};
