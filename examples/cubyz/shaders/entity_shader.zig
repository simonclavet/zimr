//! examples/cubyz/shaders/entity_shader.zig - how the things are colored and lit that are no part of the land, one
//! pixel at a time (pure Zig): animals and hikers, firewood, falling trees, flames, and what the hand holds. All of
//! them are boxes.
//!
//! Two shaders are made of it: `entity_box_fs.zig`, and `entity_bounced_fs.zig` for the light that bounces
//! (`bounced_light.zig` here, `../bounced_light.zig` for what feeds it). Which of them it is, is known when it is
//! built: the one without that light asks nothing for it. It only sets three values that nobody reads, `map_light`,
//! `map_share` and `fire`. (An empty record in their place would leave an empty `struct` in the WGSL, and a browser
//! refuses that.)
//!
//! Applies directional sun/sky shading in the shadows of the land, 8-light dynamic flickering campfire
//! lighting, and unclamped HDR emissive radiance (`tint_emissive[3]`) so flames, glowing embers, match
//! flares, and sparks bloom warmly in the `.rgba16_float` HDR pipeline.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const lerp = zm.lerp;
const mulMatPoint = zm.mulMatPoint;
const sqrt = zm.sqrt;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const bounced_light = @import("bounced_light.zig");
const daylight = @import("daylight.zig");
const distance_fog = @import("distance_fog.zig");
const shadow_map = @import("shadow_map.zig");
const thing_shadow = @import("thing_shadow.zig");

/// The light that a fire, a match or a torch gives to a point of a box that looks along `normal`. `place` is where it
/// burns and, in w, how far it reaches; `color` is its color and, in w, its strength. Both are 0 where none burns.
fn lightOfFire(place: Vec, color: Vec, world_pos: Vec, normal: Vec3) Vec3 {
    var light: Vec3 = vec3(0.0, 0.0, 0.0);
    const reach_m: f32 = place[3];
    if (reach_m > 0.05 and color[3] > 0.001) {
        const lx: f32 = place[0] - world_pos[0];
        const ly: f32 = place[1] - world_pos[1];
        const lz: f32 = place[2] - world_pos[2];
        const d2: f32 = lx * lx + ly * ly + lz * lz;
        const reach_sq: f32 = reach_m * reach_m;
        if (d2 < reach_sq) {
            const inv_d: f32 = 1.0 / @max(sqrt(d2), 0.14);
            const ndl: f32 = clamp01((normal[0] * lx + normal[1] * ly + normal[2] * lz) * inv_d);
            const wrap: f32 = 0.28 + 0.72 * ndl;
            const win: f32 = clamp01(1.0 - d2 / reach_sq);
            const atten: f32 = (win * win) / (1.0 + 0.24 * d2);
            const strength: f32 = color[3] * atten * wrap;
            light = vec3(color[0] * strength, color[1] * strength, color[2] * strength);
        }
    }
    return light;
}

/// `Io` and `Out` are the shader's own (`entity_box_fs_io.zig`, `entity_bounced_fs_io.zig`).
pub fn EntityShader(
    comptime Io: type,
    comptime Out: type,
    comptime has_bounced_light: bool,
) type {
    return struct {
        const BouncedLight = bounced_light.Reading(Io);

        pub fn shaderMain(io_in: Io) Out {
            var out: Out = undefined;

            const uv_l: Vec = io_in.uv_layer;
            const wp: Vec = io_in.world_pos;
            const n_raw: Vec = io_in.normal;
            const tint: Vec = io_in.tint_emissive;

            // Sample texture array unconditionally at uniform top-level control flow (clamped layer >= 0).
            const safe_layer: f32 = @max(uv_l[2], 0.0);
            const tex_col: Vec = io_in.block_atlas(vec2(uv_l[0], uv_l[1]), safe_layer);

            var albedo: Vec3 = vec3(tint[0], tint[1], tint[2]);
            if (uv_l[2] >= 0.0) {
                albedo = vec3(tex_col[0] * tint[0], tex_col[1] * tint[1], tex_col[2] * tint[2]);
            }

            const n_len: f32 = @max(sqrt(n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2]), 1.0e-5);
            const normal: Vec3 = vec3(n_raw[0] / n_len, n_raw[1] / n_len, n_raw[2] / n_len);
            const sun_dir: Vec3 = vec3(io_in.u.sun_dir[0], io_in.u.sun_dir[1], io_in.u.sun_dir[2]);

            const toward_sun: f32 = normal[0] * sun_dir[0] + normal[1] * sun_dir[1] + normal[2] * sun_dir[2];
            const is_moon_up: bool = io_in.u.sun_shadow_params[3] > 0.5;
            const facing_light: f32 = clamp01(if (is_moon_up) -toward_sun else toward_sun);
            const day_bright: f32 = io_in.u.params[2];
            const hemi: f32 = 0.56 + 0.44 * clamp01(normal[2] * 0.5 + 0.5);

            // The shadows of the land. The map is read at one given level, so the reads may stand in a branch.
            var light_through: f32 = io_in.u.daylight[1];
            // The same without the map's fading out, and how much the map counts there: where it ends, the points of
            // light know how much of the sun comes through.
            var map_light: f32 = 1.0;
            var map_share: f32 = 0.0;
            if (io_in.u.sun_shadow_params[0] > 0.5) {
                const place: shadow_map.MapPlace = shadow_map.placeOf(mulMatPoint(io_in.u.sun_light_vp, vec3(
                    wp[0] + normal[0] * 0.08,
                    wp[1] + normal[1] * 0.08,
                    wp[2] + normal[2] * 0.08,
                )));
                const half_t: f32 = io_in.u.sun_shadow_params[1] * 0.5;
                const left: f32 = clamp01(place.u - half_t);
                const right: f32 = clamp01(place.u + half_t);
                const upper: f32 = clamp01(place.v - half_t);
                const lower: f32 = clamp01(place.v + half_t);
                const depths: Vec = vec4(
                    io_in.sun_shadowLevel(vec2(left, upper), 0.0)[0],
                    io_in.sun_shadowLevel(vec2(right, upper), 0.0)[0],
                    io_in.sun_shadowLevel(vec2(left, lower), 0.0)[0],
                    io_in.sun_shadowLevel(vec2(right, lower), 0.0)[0],
                );
                const bias: f32 = io_in.u.sun_shadow_params[2] + 0.0032 * (1.0 - facing_light);
                light_through = shadow_map.lightThrough(place, depths, bias);
                if (has_bounced_light) {
                    const in_the_map: shadow_map.MapPlace = .{
                        .u = place.u,
                        .v = place.v,
                        .depth = place.depth,
                        .strength = 1.0,
                    };
                    // One thing throws its shadow on another: the crown of a tree that falls on its trunk.
                    const past_things: f32 =
                        BouncedLight.lightPastThings(io_in, place, thing_shadow.biasOf(facing_light));
                    light_through *= past_things;
                    map_light = shadow_map.lightThrough(in_the_map, depths, bias) * past_things;
                    map_share = place.strength;
                }
            }

            // Sun, moon, sky hemisphere, and sunlit ground bounce matching `land_shader.zig`.
            const sky_light: f32 = io_in.u.daylight[0];
            const sky: f32 = (daylight.without_sky + daylight.whole_sky * sky_light) * day_bright;
            const sun: f32 =
                if (is_moon_up) 0.0 else facing_light * sky_light * day_bright * daylight.sun * light_through;
            const moon: f32 =
                if (is_moon_up) facing_light * sky_light * (1.0 - day_bright) * daylight.moon * light_through else 0.0;
            const moon_color: Vec3 = daylight.moon_color;
            const hemi_up: f32 = clamp01(normal[2] * 0.5 + 0.5);
            const bounce_scale: f32 = (0.18 + 0.32 * day_bright) * (0.35 + 0.65 * sky_light);
            const amb_r: f32 = lerp(io_in.u.sun_color[0] * 0.54 * bounce_scale, io_in.u.sky_ambient[0], hemi_up) * sky;
            const amb_g: f32 = lerp(io_in.u.sun_color[1] * 0.58 * bounce_scale, io_in.u.sky_ambient[1], hemi_up) * sky;
            const amb_b: f32 = lerp(io_in.u.sun_color[2] * 0.38 * bounce_scale, io_in.u.sky_ambient[2], hemi_up) * sky;
            const back_sun: f32 = if (is_moon_up) 0.0 else clamp01(-toward_sun) * sky_light * day_bright * 0.08;
            var lit_r: f32 =
                (amb_r + io_in.u.sun_color[0] * (sun + back_sun) + moon_color[0] * moon) * hemi;
            var lit_g: f32 =
                (amb_g + io_in.u.sun_color[1] * (sun + back_sun) + moon_color[1] * moon) * hemi;
            var lit_b: f32 =
                (amb_b + io_in.u.sun_color[2] * (sun + back_sun) + moon_color[2] * moon) * hemi;

            // 8-light dynamic flickering campfire lighting on all 3D firewood, food, cairns, flags, and hikers.
            // Each by a number known when the shader is built, as on the land (`land_shader.zig`).
            var fire: Vec3 = vec3(0.0, 0.0, 0.0);
            inline for (0..8) |fire_index| {
                const light: Vec3 = lightOfFire(
                    io_in.u.fire_pos_rad[fire_index],
                    io_in.u.fire_col_int[fire_index],
                    wp,
                    normal,
                );
                lit_r += light[0];
                lit_g += light[1];
                lit_b += light[2];
                if (has_bounced_light) {
                    fire += light;
                }
            }

            if (has_bounced_light) {
                const lit: Vec3 = BouncedLight.litThing(io_in, .{
                    .at = vec3(wp[0], wp[1], wp[2]),
                    .normal = normal,
                    .facing = facing_light,
                    .map_share = map_share,
                    .map_light = map_light,
                    .corner_shade = 1.0,
                    .fire = fire,
                    .torch = vec3(0.0, 0.0, 0.0),
                    .without = vec3(lit_r, lit_g, lit_b),
                });
                lit_r = lit[0];
                lit_g = lit[1];
                lit_b = lit[2];
            }

            // Add linear HDR emissive radiance (flames, glowing ember crusts, sparks, match flare, moonlit flags).
            const emissive: f32 = @max(tint[3], 0.0) * 2.20;
            var col_r: f32 = albedo[0] * (lit_r + emissive);
            var col_g: f32 = albedo[1] * (lit_g + emissive);
            var col_b: f32 = albedo[2] * (lit_b + emissive);

            var entity_dist_m: f32 = 0.25;
            if (io_in.u.params[3] > 0.5) {
                const dx: f32 = wp[0] - io_in.u.camera_pos[0];
                const dy: f32 = wp[1] - io_in.u.camera_pos[1];
                const dz: f32 = wp[2] - io_in.u.camera_pos[2];
                const dist: f32 = sqrt(dx * dx + dy * dy + dz * dz);
                entity_dist_m = clamp(dist, 0.05, 1024.0);
                const inv_dist: f32 = 1.0 / @max(dist, 1.0e-5);
                const from_eye: Vec3 = vec3(dx * inv_dist, dy * inv_dist, dz * inv_dist);
                const mist_base_z: f32 = io_in.u.sky_ambient[3];
                const fog_factor: f32 = distance_fog.combinedFog(
                    dist,
                    io_in.u.params[0],
                    io_in.u.params[1],
                    io_in.u.camera_pos[2] - mist_base_z,
                    wp[2] - mist_base_z,
                    io_in.u.sun_color[3],
                    io_in.u.camera_pos[3],
                    (io_in.u.camera_pos[0] + wp[0]) * 0.5,
                    (io_in.u.camera_pos[1] + wp[1]) * 0.5,
                    io_in.u.daylight[2],
                );
                const glow: Vec3 = distance_fog.hazeGlow(from_eye, io_in.u.sun_dir, io_in.u.fog_color[3]);
                // Keep bright HDR flames cutting gently through light mist while still receding at long range.
                const emissive_fog: f32 = fog_factor * (1.0 / (1.0 + emissive * 0.16));
                col_r = lerp(col_r, io_in.u.fog_color[0] + glow[0], emissive_fog);
                col_g = lerp(col_g, io_in.u.fog_color[1] + glow[1], emissive_fog);
                col_b = lerp(col_b, io_in.u.fog_color[2] + glow[2], emissive_fog);
            }

            // Solid entities (`BlendMode.none`) encode positive linear distance in `hdr_scene_rt.a` for 3D god rays;
            // translucent smoke/steam (`wp[3] > 0`, `BlendMode.alpha`) keeps its true opacity.
            const out_alpha: f32 = if (wp[3] <= 1.0e-4) entity_dist_m else 1.0 - clamp01(wp[3]);
            out.out_color = vec4(
                clamp(col_r, 0.0, 32.0),
                clamp(col_g, 0.0, 32.0),
                clamp(col_b, 0.0, 32.0),
                out_alpha,
            );
            return out;
        }
    };
}
