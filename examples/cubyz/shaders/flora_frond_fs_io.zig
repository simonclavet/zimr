//! examples/cubyz/shaders/flora_frond_fs_io.zig - 3D meadow grass, wildflowers & canopy fronds FS schema.
//!
//! Zero fragment `discard` and zero atlas fetch: samples ONLY `sun_shadow` (4-tap PCF at uniform top of
//! `shaderMain`), applies biome `growth_tone`, Wave 1 outdoor GI + sunlit translucency + valley mist,
//! Wave 2 rain wetness + snow frost, and writes positive linear distance into `hdr_scene_rt.a`.

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const shader = @import("shader_interface");

pub const Inputs = struct {
    albedo_ao: Vec,
    world_pos_sky: Vec,
    normal_tip: Vec,
};

pub const Outputs = struct {
    out_color: Vec,
};

/// Group 1: shared directional sun/moon shadow map so tree trunks cast crisp moving shadows on waving grass.
pub const Samplers = struct {
    sun_shadow: shader.Sampler2D(.albedo, .{}),
};

/// Group 2, binding 0: outdoor sunlight/moonlight, shadows, valley mist, 8 campfires, wetness & snow frost.
pub const Ubo = struct {
    sun_dir: Vec,
    sun_color: Vec,
    sky_ambient: Vec,
    fog_color: Vec,
    camera_pos: Vec,
    params: Vec,
    fire_pos_rad: [8]Vec,
    fire_col_int: [8]Vec,
    sun_shadow_params: Vec,
    sun_light_vp: Mat,
    /// xy = origin_in_turn (for `growth_tone`), z = rain wetness [0, 1], w = snow frost [0, 1].
    origin_weather: Vec,
};
