//! examples/cubyz/shaders/flora_frond_fs.zig - 3D meadow grass, wildflowers & canopy boughs fragment shader.
//!
//! Zero `discard` (full hardware Early-Z on mobile/WebGPU!) and zero texture atlas fetches:
//!   - Applies biome `growth_tone` on grass and leaves (preserving vivid flower/berry colors).
//!   - Receives 4-tap PCF directional sun/moon shadows, Wave 1 outdoor GI + vivid golden-hour backlit
//!     foliage translucency (`SSS`), 8 dynamic campfires, lake-anchored valley mist, Wave 2 rain wetness
//!     darkening & wet glint, and alpine snow frost on tips.
//!   - Writes exact positive linear distance into `hdr_scene_rt.a` for razor-sharp bilateral god rays.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const lerp = zm.lerp;
const mulMatPoint = zm.mulMatPoint;
const sqrt = zm.sqrt;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const daylight = @import("daylight.zig");
const distance_fog = @import("distance_fog.zig");
const growth_tone = @import("growth_tone.zig");
const shadow_map = @import("shadow_map.zig");
const shader_io = @import("flora_frond_fs_io.zig");
const shader_externs = @import("flora_frond_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

fn lightOfFire(
    pos_rad: Vec,
    col_int: Vec,
    world_pos: Vec3,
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
    const u: f32 = clamp01(1.0 - d / rad);
    const att: f32 = u * u / (1.0 + 0.18 * d2);
    const gain: f32 = att * 0.85 * col_int[3];
    return vec3(col_int[0] * gain, col_int[1] * gain, col_int[2] * gain);
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const alb_ao: Vec = io_in.albedo_ao;
    const wp_sky: Vec = io_in.world_pos_sky;
    const nt: Vec = io_in.normal_tip;

    const world_pos: Vec3 = vec3(wp_sky[0], wp_sky[1], wp_sky[2]);
    const n_len: f32 = @max(sqrt(nt[0] * nt[0] + nt[1] * nt[1] + nt[2] * nt[2]), 1.0e-5);
    const normal: Vec3 = vec3(nt[0] / n_len, nt[1] / n_len, nt[2] / n_len);
    const sky_light: f32 = clamp01(wp_sky[3]);
    const tip_t: f32 = clamp01(nt[3]);

    // Unconditional 4-tap PCF sun/moon shadow reads at top of shaderMain before any branch.
    const sun_sample_pos: Vec3 = vec3(
        world_pos[0] + normal[0] * 0.08,
        world_pos[1] + normal[1] * 0.08,
        world_pos[2] + 0.12,
    );
    const map_place: shadow_map.MapPlace = shadow_map.placeOf(mulMatPoint(io_in.u.sun_light_vp, sun_sample_pos));
    const su: f32 = map_place.u;
    const sv: f32 = map_place.v;
    const half_t: f32 = io_in.u.sun_shadow_params[1] * 0.5;
    const sd00: f32 = io_in.sun_shadow(vec2(clamp01(su - half_t), clamp01(sv - half_t)))[0];
    const sd10: f32 = io_in.sun_shadow(vec2(clamp01(su + half_t), clamp01(sv - half_t)))[0];
    const sd01: f32 = io_in.sun_shadow(vec2(clamp01(su - half_t), clamp01(sv + half_t)))[0];
    const sd11: f32 = io_in.sun_shadow(vec2(clamp01(su + half_t), clamp01(sv + half_t)))[0];

    const is_blossom: bool = alb_ao[3] < 0.0;
    const ao: f32 = clamp(@abs(alb_ao[3]), 0.35, 1.15);

    var surf_r: f32 = alb_ao[0];
    var surf_g: f32 = alb_ao[1];
    var surf_b: f32 = alb_ao[2];
    if (!is_blossom) {
        const place: Vec2 = vec2(
            world_pos[0] + io_in.u.origin_weather[0],
            world_pos[1] + io_in.u.origin_weather[1],
        );
        const tone: Vec3 = growth_tone.toneAt(place);
        surf_r *= tone[0];
        surf_g *= tone[1];
        surf_b *= tone[2];
    }

    const sun_dir: Vec3 = vec3(io_in.u.sun_dir[0], io_in.u.sun_dir[1], io_in.u.sun_dir[2]);
    const moon_active: bool = io_in.u.sun_shadow_params[3] > 0.5;
    const shadow_light_dir: Vec3 = if (moon_active)
        vec3(-sun_dir[0], -sun_dir[1], -sun_dir[2])
    else
        sun_dir;

    // Two-sided soft foliage wrap lighting: keeps shaded canopy faces grounded while letting thin tips breathe.
    const raw_ndl: f32 = normal[0] * sun_dir[0] + normal[1] * sun_dir[1] + normal[2] * sun_dir[2];
    const ndotl_sun: f32 = clamp01(raw_ndl * 0.80 + 0.20);
    const ndotl_shadow: f32 = clamp01(
        (normal[0] * shadow_light_dir[0] + normal[1] * shadow_light_dir[1] + normal[2] * shadow_light_dir[2]) * 0.80 +
            0.20,
    );

    var sun_vis: f32 = 1.0;
    if (io_in.u.sun_shadow_params[0] > 0.5) {
        const bias: f32 = io_in.u.sun_shadow_params[2] + 0.0028;
        sun_vis = shadow_map.lightThrough(map_place, vec4(sd00, sd10, sd01, sd11), bias);
    }

    const day_bright: f32 = io_in.u.params[2];
    const sun_term: f32 = ndotl_sun * sky_light * day_bright * daylight.sun * (if (moon_active) 1.0 else sun_vis);
    const moon_vis: f32 = if (moon_active) sun_vis else 0.0;
    const moon_term: f32 = ndotl_shadow * sky_light * (1.0 - day_bright) * daylight.moon * moon_vis;
    const amb_term: f32 = (daylight.without_sky + daylight.whole_sky * sky_light) * day_bright;

    const hemi_up: f32 = clamp01(normal[2] * 0.5 + 0.5);
    const ground_bounce_scale: f32 = (0.18 + 0.32 * day_bright) * (0.35 + 0.65 * sky_light);
    const bounce_r: f32 = io_in.u.sun_color[0] * 0.54 * ground_bounce_scale;
    const bounce_g: f32 = io_in.u.sun_color[1] * 0.58 * ground_bounce_scale;
    const bounce_b: f32 = io_in.u.sun_color[2] * 0.38 * ground_bounce_scale;
    const amb_r: f32 = lerp(bounce_r, io_in.u.sky_ambient[0], hemi_up) * amb_term;
    const amb_g: f32 = lerp(bounce_g, io_in.u.sky_ambient[1], hemi_up) * amb_term;
    const amb_b: f32 = lerp(bounce_b, io_in.u.sky_ambient[2], hemi_up) * amb_term;

    const ao_lin: f32 = ao * ao;
    var lit_r: f32 = (amb_r + io_in.u.sun_color[0] * sun_term + daylight.moon_color[0] * moon_term) * ao_lin;
    var lit_g: f32 = (amb_g + io_in.u.sun_color[1] * sun_term + daylight.moon_color[1] * moon_term) * ao_lin;
    var lit_b: f32 = (amb_b + io_in.u.sun_color[2] * sun_term + daylight.moon_color[2] * moon_term) * ao_lin;

    // Warm campfire illumination on nearby swaying grass & pine boughs.
    inline for (0..8) |fire_index| {
        const f_l: Vec3 = lightOfFire(
            io_in.u.fire_pos_rad[fire_index],
            io_in.u.fire_col_int[fire_index],
            world_pos,
        );
        lit_r += f_l[0] * ao_lin;
        lit_g += f_l[1] * ao_lin;
        lit_b += f_l[2] * ao_lin;
    }

    const eye_ray: Vec3 = vec3(
        world_pos[0] - io_in.u.camera_pos[0],
        world_pos[1] - io_in.u.camera_pos[1],
        world_pos[2] - io_in.u.camera_pos[2],
    );
    const dist: f32 = sqrt(eye_ray[0] * eye_ray[0] + eye_ray[1] * eye_ray[1] + eye_ray[2] * eye_ray[2]);
    const inv_dist: f32 = 1.0 / @max(dist, 1.0e-5);
    const from_eye: Vec3 = vec3(eye_ray[0] * inv_dist, eye_ray[1] * inv_dist, eye_ray[2] * inv_dist);

    // Vivid golden-hour subsurface backlit translucency glowing through thin grass blades & conifer tips!
    if (!moon_active) {
        const view_sun: f32 = clamp01(from_eye[0] * sun_dir[0] + from_eye[1] * sun_dir[1] + from_eye[2] * sun_dir[2]);
        const vs2: f32 = view_sun * view_sun;
        const vs4: f32 = vs2 * vs2;
        const sss: f32 = vs4 * (0.35 + 0.65 * sun_vis) * sky_light * day_bright * (0.45 + 0.55 * tip_t) * 0.92;
        lit_r += io_in.u.sun_color[0] * sss * 1.18;
        lit_g += io_in.u.sun_color[1] * sss * 1.14;
        lit_b += io_in.u.sun_color[2] * sss * 0.34;
    }

    // Weather coupling: wet darkened glistening leaves in rain, frosted snow tips in winter snow!
    const wetness: f32 = io_in.u.origin_weather[2];
    const snow_frost: f32 = io_in.u.origin_weather[3];
    const outdoor_mask: f32 = clamp01((sky_light - 0.25) * 2.4);
    const wet_mask: f32 = wetness * outdoor_mask;
    if (wet_mask > 0.005) {
        const darken: f32 = 1.0 - 0.40 * wet_mask;
        surf_r *= darken;
        surf_g *= darken;
        surf_b *= darken;
    }
    const frost_mask: f32 = snow_frost * outdoor_mask * (0.28 + 0.72 * tip_t);
    if (frost_mask > 0.005) {
        const f_mix: f32 = clamp01(frost_mask * 0.78);
        surf_r = lerp(surf_r, 0.74, f_mix);
        surf_g = lerp(surf_g, 0.82, f_mix);
        surf_b = lerp(surf_b, 0.94, f_mix);
    }

    var color_r: f32 = surf_r * lit_r;
    var color_g: f32 = surf_g * lit_g;
    var color_b: f32 = surf_b * lit_b;

    if (wet_mask > 0.005) {
        const sky_sheen: f32 = wet_mask * (0.08 + 0.14 * day_bright) * tip_t;
        color_r += io_in.u.fog_color[0] * sky_sheen;
        color_g += io_in.u.fog_color[1] * sky_sheen;
        color_b += io_in.u.fog_color[2] * sky_sheen;
    }

    // Combined far view-distance fog + closed-form dynamic lake-anchored valley mist.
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

    // Positive linear distance in `.a` so quarter-res bilateral god rays trace crisp grass & pine needle tips.
    out.out_color = vec4(@max(color_r, 0.0), @max(color_g, 0.0), @max(color_b, 0.0), clamp(dist, 0.05, 1024.0));
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
