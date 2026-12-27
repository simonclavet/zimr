//! examples/cubyz/shaders/trunk_cyl_fs.zig - smooth-shaded cylindrical bark fragment shader.
//!
//! Samples the real procedural bark texture from `block_atlas`, shades with smooth cylindrical wrap
//! lighting + 4-tap PCF `sun_shadow` (biased slightly outward along the smooth cylinder normal so the
//! enclosed cube trunk never self-shadows), Wave 1 analytic outdoor GI + 8 campfires + lake-anchored
//! valley mist, Wave 2 rain wetness sheen + snow frost, and writes linear distance to `hdr_scene_rt.a`.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const lerp = zm.lerp;
const mulMatPoint = zm.mulMatPoint;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const daylight = @import("daylight.zig");
const distance_fog = @import("distance_fog.zig");
const shadow_map = @import("shadow_map.zig");
const shader_io = @import("trunk_cyl_fs_io.zig");
const shader_externs = @import("trunk_cyl_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

/// What a flag's band gives of its own light, to be seen by moonlight: as much as its tails (`entity_shader.zig`).
const band_glow: f32 = 0.22 * 2.20;

fn lightOfFire(
    pos_rad: Vec,
    col_int: Vec,
    world_pos: Vec3,
    normal: Vec3,
) Vec3 {
    const rad: f32 = pos_rad[3];
    if (rad <= 0.01) {
        return vec3(0.0, 0.0, 0.0);
    }
    const dx: f32 = pos_rad[0] - world_pos[0];
    const dy: f32 = pos_rad[1] - world_pos[1];
    const dz: f32 = pos_rad[2] - world_pos[2];
    const d2: f32 = dx * dx + dy * dy + dz * dz;
    const rad2: f32 = rad * rad;
    if (d2 >= rad2) {
        return vec3(0.0, 0.0, 0.0);
    }
    const d: f32 = sqrt(d2);
    const inv_d: f32 = 1.0 / @max(d, 0.12);
    const ndl: f32 = 0.25 + 0.75 * clamp01((dx * normal[0] + dy * normal[1] + dz * normal[2]) * inv_d);
    const u: f32 = clamp01(1.0 - d / rad);
    const att: f32 = u * u / (1.0 + 0.18 * d2);
    const gain: f32 = att * ndl * col_int[3];
    return vec3(col_int[0] * gain, col_int[1] * gain, col_int[2] * gain);
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const uv_l_ao: Vec = io_in.uv_layer_ao;
    const wp_sky: Vec = io_in.world_pos_sky;
    const nh: Vec = io_in.normal_height;

    const world_pos: Vec3 = vec3(wp_sky[0], wp_sky[1], wp_sky[2]);
    const n_len: f32 = @max(sqrt(nh[0] * nh[0] + nh[1] * nh[1] + nh[2] * nh[2]), 1.0e-5);
    const normal: Vec3 = vec3(nh[0] / n_len, nh[1] / n_len, nh[2] / n_len);
    const sky_light: f32 = clamp01(wp_sky[3]);
    const root_ao: f32 = clamp01(uv_l_ao[3]);

    // Unconditional texture samples at top of shaderMain before any branch (WebGPU uniform).
    const bark_col: Vec = io_in.block_atlas(vec2(uv_l_ao[0], uv_l_ao[1]), @max(uv_l_ao[2], 0.0));

    // Push shadow sample 0.15 m outward along smooth cylinder normal so enclosed voxel trunk never self-shadows.
    const sun_sample_pos: Vec3 = vec3(
        world_pos[0] + normal[0] * 0.15,
        world_pos[1] + normal[1] * 0.15,
        world_pos[2] + normal[2] * 0.10,
    );
    const map_place: shadow_map.MapPlace = shadow_map.placeOf(mulMatPoint(io_in.u.sun_light_vp, sun_sample_pos));
    const su: f32 = map_place.u;
    const sv: f32 = map_place.v;
    const half_t: f32 = io_in.u.sun_shadow_params[1] * 0.5;
    const sd00: f32 = io_in.sun_shadow(vec2(clamp01(su - half_t), clamp01(sv - half_t)))[0];
    const sd10: f32 = io_in.sun_shadow(vec2(clamp01(su + half_t), clamp01(sv - half_t)))[0];
    const sd01: f32 = io_in.sun_shadow(vec2(clamp01(su - half_t), clamp01(sv + half_t)))[0];
    const sd11: f32 = io_in.sun_shadow(vec2(clamp01(su + half_t), clamp01(sv + half_t)))[0];

    const sun_dir: Vec3 = vec3(io_in.u.sun_dir[0], io_in.u.sun_dir[1], io_in.u.sun_dir[2]);
    const moon_active: bool = io_in.u.sun_shadow_params[3] > 0.5;
    const shadow_light_dir: Vec3 = if (moon_active)
        vec3(-sun_dir[0], -sun_dir[1], -sun_dir[2])
    else
        sun_dir;

    const ndotl_sun: f32 = clamp01(normal[0] * sun_dir[0] + normal[1] * sun_dir[1] + normal[2] * sun_dir[2]);
    const ndotl_shadow: f32 = clamp01(
        normal[0] * shadow_light_dir[0] + normal[1] * shadow_light_dir[1] + normal[2] * shadow_light_dir[2],
    );

    var sun_vis: f32 = 1.0;
    if (io_in.u.sun_shadow_params[0] > 0.5) {
        const bias: f32 = io_in.u.sun_shadow_params[2] + 0.0028 * (1.0 - ndotl_shadow);
        sun_vis = shadow_map.lightThrough(map_place, vec4(sd00, sd10, sd01, sd11), bias);
    }

    const day_bright: f32 = io_in.u.params[2];
    const sun_on: f32 = if (moon_active) 0.0 else 1.0;
    const sun_term: f32 = ndotl_sun * sky_light * day_bright * daylight.sun * (if (moon_active) 1.0 else sun_vis);
    const moon_vis: f32 = if (moon_active) sun_vis else 0.0;
    const moon_term: f32 = ndotl_shadow * sky_light * (1.0 - day_bright) * daylight.moon * moon_vis;
    const amb_term: f32 = (daylight.without_sky + daylight.whole_sky * sky_light) * day_bright;

    // Smooth cylindrical outdoor GI: cool sky hemisphere vs. warm forest-floor bounce + subtle opposite-sun rim.
    const hemi_up: f32 = clamp01(normal[2] * 0.5 + 0.55);
    const ground_bounce_scale: f32 = (0.18 + 0.32 * day_bright) * (0.35 + 0.65 * sky_light);
    const bounce_r: f32 = io_in.u.sun_color[0] * 0.52 * ground_bounce_scale;
    const bounce_g: f32 = io_in.u.sun_color[1] * 0.56 * ground_bounce_scale;
    const bounce_b: f32 = io_in.u.sun_color[2] * 0.36 * ground_bounce_scale;
    const amb_r: f32 = lerp(bounce_r, io_in.u.sky_ambient[0], hemi_up) * amb_term;
    const amb_g: f32 = lerp(bounce_g, io_in.u.sky_ambient[1], hemi_up) * amb_term;
    const amb_b: f32 = lerp(bounce_b, io_in.u.sky_ambient[2], hemi_up) * amb_term;
    const back_sun: f32 = clamp01(-ndotl_sun) * sky_light * day_bright * 0.08 * sun_on;

    const root_ao_lin: f32 = root_ao * root_ao;
    var lit_r: f32 = (amb_r +
        io_in.u.sun_color[0] * (sun_term + back_sun) +
        daylight.moon_color[0] * moon_term) * root_ao_lin;
    var lit_g: f32 = (amb_g +
        io_in.u.sun_color[1] * (sun_term + back_sun) +
        daylight.moon_color[1] * moon_term) * root_ao_lin;
    var lit_b: f32 = (amb_b +
        io_in.u.sun_color[2] * (sun_term + back_sun) +
        daylight.moon_color[2] * moon_term) * root_ao_lin;

    // 8 clustered dynamic campfires & torches (unrolled via inline for to stay Adreno-fast).
    inline for (0..8) |fire_index| {
        const f_l: Vec3 = lightOfFire(
            io_in.u.fire_pos_rad[fire_index],
            io_in.u.fire_col_int[fire_index],
            world_pos,
            normal,
        );
        lit_r += f_l[0];
        lit_g += f_l[1];
        lit_b += f_l[2];
    }

    // Weather surface coupling: dark glistening wet bark in rain, light frost on root flare in snow.
    const wetness: f32 = io_in.u.origin_weather[2];
    const snow_frost: f32 = io_in.u.origin_weather[3];
    const outdoor_mask: f32 = clamp01((sky_light - 0.25) * 2.2);

    // A trail flag's band brings its own color where a trunk has its bark, and glows as its tails do.
    // Chosen only here, after every texture is read: WebGPU reads none behind a choice.
    const is_band: bool = uv_l_ao[2] < -0.5;
    const tex_col: Vec = if (is_band) vec4(uv_l_ao[0], uv_l_ao[1], -1.0 - uv_l_ao[2], 1.0) else bark_col;
    const own_glow: f32 = if (is_band) band_glow else 0.0;
    var surf_r: f32 = tex_col[0];
    var surf_g: f32 = tex_col[1];
    var surf_b: f32 = tex_col[2];

    const wet_mask: f32 = wetness * outdoor_mask;
    if (wet_mask > 0.005) {
        const darken: f32 = 1.0 - 0.44 * wet_mask;
        surf_r *= darken;
        surf_g *= darken;
        surf_b *= darken;
    }

    // Frost settles subtly on sloped root buttresses and windward bark crevices in winter snow.
    const frost_mask: f32 = snow_frost * outdoor_mask * clamp01(normal[2] * 2.2 + 0.12);
    if (frost_mask > 0.005) {
        const wx: f32 = world_pos[0] + io_in.u.origin_weather[0];
        const wy: f32 = world_pos[1] + io_in.u.origin_weather[1];
        const grain: f32 = 0.72 + 0.28 * sinRad(wx * 3.1 + wy * 2.7 + world_pos[2] * 4.0) * cosRad(wx * 2.3 - wy * 3.9);
        const f_mix: f32 = clamp01(frost_mask * grain * 0.72);
        surf_r = lerp(surf_r, 0.74, f_mix);
        surf_g = lerp(surf_g, 0.82, f_mix);
        surf_b = lerp(surf_b, 0.94, f_mix);
    }

    const eye_ray: Vec3 = vec3(
        world_pos[0] - io_in.u.camera_pos[0],
        world_pos[1] - io_in.u.camera_pos[1],
        world_pos[2] - io_in.u.camera_pos[2],
    );
    const dist: f32 = sqrt(eye_ray[0] * eye_ray[0] + eye_ray[1] * eye_ray[1] + eye_ray[2] * eye_ray[2]);
    const inv_dist: f32 = 1.0 / @max(dist, 1.0e-5);
    const from_eye: Vec3 = vec3(eye_ray[0] * inv_dist, eye_ray[1] * inv_dist, eye_ray[2] * inv_dist);

    var color_r: f32 = surf_r * (lit_r + own_glow);
    var color_g: f32 = surf_g * (lit_g + own_glow);
    var color_b: f32 = surf_b * (lit_b + own_glow);

    // Subtle grazing wet-bark Fresnel sheen during alpine rainstorms.
    if (wet_mask > 0.005) {
        const eye_dot_n: f32 = from_eye[0] * normal[0] + from_eye[1] * normal[1] + from_eye[2] * normal[2];
        const fres1: f32 = 1.0 - clamp01(-eye_dot_n);
        const sheen: f32 = fres1 * fres1 * fres1 * wet_mask * (0.14 + 0.18 * day_bright) * root_ao_lin;
        color_r += io_in.u.fog_color[0] * sheen;
        color_g += io_in.u.fog_color[1] * sheen;
        color_b += io_in.u.fog_color[2] * sheen;
    }

    // Combined far horizon fog + closed-form dynamic lake-anchored valley mist.
    const mist_base_z: f32 = io_in.u.sky_ambient[3];
    const fog_factor: f32 = distance_fog.combinedFog(
        dist,
        io_in.u.params[0],
        io_in.u.params[1],
        io_in.u.camera_pos[2] - mist_base_z,
        world_pos[2] - mist_base_z,
        io_in.u.sun_color[3],
        io_in.u.camera_pos[3],
        (io_in.u.camera_pos[0] + world_pos[0]) * 0.5 + io_in.u.origin_weather[0],
        (io_in.u.camera_pos[1] + world_pos[1]) * 0.5 + io_in.u.origin_weather[1],
        io_in.u.params[3],
    );
    const glow: Vec3 = distance_fog.hazeGlow(from_eye, io_in.u.sun_dir, io_in.u.fog_color[3]);
    color_r = lerp(color_r, io_in.u.fog_color[0] + glow[0], fog_factor);
    color_g = lerp(color_g, io_in.u.fog_color[1] + glow[1], fog_factor);
    color_b = lerp(color_b, io_in.u.fog_color[2] + glow[2], fog_factor);

    // Positive linear distance in `.a` so quarter-res bilateral god rays trace crisp curved trunk silhouettes.
    out.out_color = vec4(@max(color_r, 0.0), @max(color_g, 0.0), @max(color_b, 0.0), clamp(dist, 0.05, 1024.0));
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
