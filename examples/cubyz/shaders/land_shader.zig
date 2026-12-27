//! examples/cubyz/shaders/land_shader.zig - how the land is colored and lit, one pixel at a time (pure Zig).
//!
//! Two shaders are made of it: `chunk_opaque_fs.zig`, and `chunk_bounced_fs.zig` for the light that bounces
//! (`bounced_light.zig` here, `../bounced_light.zig` for what feeds it). Which of them it is, is known when it is
//! built, so that the one without that light has no trace of it.
//!
//! Combines:
//!   - the blocks' 16x16 pictures, a `Sampler2DArray`, and a green that changes from place to place
//!     (`growth_tone.zig`),
//!   - Texel-snapped 1024x1024 directional sun/moon shadow map (4-tap top-level uniform PCF),
//!   - 8-light clustered flickering campfire/match dynamic lighting with grazing bark wrap,
//!   - the shadows of the nearest fire, walked cell by cell through a picture of the blocks around it, so that
//!     trunks, boulders and cliffs cast shadows that dance with the flame (`fire_shadow.zig`),
//!   - 4-corner smooth voxel AO, sky/torch RGB light, and distance fog, complete where the view ends.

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
const cosRad = zm.cosRad;
const sinRad = zm.sinRad;
const bounced_light = @import("bounced_light.zig");
const crisp_texels = @import("crisp_texels.zig");
const daylight = @import("daylight.zig");
const distance_fog = @import("distance_fog.zig");
const fire_shadow = @import("fire_shadow.zig");
const growth_tone = @import("growth_tone.zig");
const shadow_map = @import("shadow_map.zig");
const water_fx = @import("water_fx.zig");

/// The light that a fire, a match or a torch gives to a point of the land that looks along `normal`. `place` is where
/// it burns and, in w, how far it reaches; `color` is its color and, in w, its strength. Both are 0 where none burns.
/// `let_through` is the part of it that no shadow takes away.
fn lightOfFire(
    place: Vec,
    color: Vec,
    world_pos: Vec3,
    normal: Vec3,
    let_through: f32,
) Vec3 {
    var light: Vec3 = vec3(0.0, 0.0, 0.0);
    const reach_m: f32 = place[3];
    if (reach_m > 0.05 and color[3] > 0.001) {
        const lx: f32 = place[0] - world_pos[0];
        const ly: f32 = place[1] - world_pos[1];
        const lz: f32 = place[2] - world_pos[2];
        const d2: f32 = lx * lx + ly * ly + lz * lz;
        const reach_sq: f32 = reach_m * reach_m;
        if (d2 < reach_sq) {
            const inv_d: f32 = 1.0 / @max(sqrt(d2), 0.15);
            const ndl: f32 = clamp01((normal[0] * lx + normal[1] * ly + normal[2] * lz) * inv_d);
            // Soft grazing wrap lets pine bark and hearth stones catch warm orange fire rims.
            const wrap: f32 = 0.22 + 0.78 * ndl;
            const win: f32 = clamp01(1.0 - d2 / reach_sq);
            const atten: f32 = (win * win) / (1.0 + 0.26 * d2);
            const strength: f32 = color[3] * atten * wrap * let_through;
            light = vec3(color[0] * strength, color[1] * strength, color[2] * strength);
        }
    }
    return light;
}

/// `Io` and `Out` are the shader's own (`chunk_opaque_fs_io.zig`, `chunk_bounced_fs_io.zig`).
pub fn LandShader(
    comptime Io: type,
    comptime Out: type,
    comptime has_bounced_light: bool,
) type {
    return struct {
        const BouncedLight = bounced_light.Reading(Io);

        pub fn shaderMain(io_in: Io) Out {
            var out: Out = undefined;

            const uv_lt: Vec = io_in.uv_layer_tint;
            const wp_ao: Vec = io_in.world_pos_ao;
            const n_sky: Vec = io_in.normal_sky;
            const bl_anim: Vec = io_in.block_light_anim;

            const world_pos: Vec3 = vec3(wp_ao[0], wp_ao[1], wp_ao[2]);
            const normal: Vec3 = vec3(n_sky[0], n_sky[1], n_sky[2]);

            // ------------------------------------------------------------------------
            // The samples that choose their level by themselves, taken unconditionally at top-level uniform
            // control flow (1 block atlas + 4 sun/moon PCF shadow taps).
            // ------------------------------------------------------------------------
            // From the eye to this point, in metres.
            const eye_ray: Vec3 = vec3(
                world_pos[0] - io_in.u.camera_pos[0],
                world_pos[1] - io_in.u.camera_pos[1],
                world_pos[2] - io_in.u.camera_pos[2],
            );
            const along_face: Vec2 = crisp_texels.texelsPerPixel(normal, eye_ray, io_in.u.view_axis);
            // The flags of `FaceAppearance.anim_flags` (`meshing.zig`) are whole numbers, but a GPU may bring them here
            // a little off: 2 is a torch, 4 a picture turned by a quarter, whose two axes change places. No `if` may
            // stand before a sample that chooses its level by itself, so this is worked out: 1 where the picture is
            // turned, else 0.
            const turned: f32 = clamp01(bl_anim[3] - 3.0);
            const texels_per_pixel: Vec2 = vec2(
                lerp(along_face[0], along_face[1], turned),
                lerp(along_face[1], along_face[0], turned),
            );
            const uv: Vec2 = crisp_texels.crispUv(vec2(uv_lt[0], uv_lt[1]), texels_per_pixel);
            const tex_col: Vec = io_in.block_atlas(uv, uv_lt[2]);

            // Project fragment slightly along outward normal to suppress shadow acne on voxel faces.
            const sun_sample_pos: Vec3 = vec3(
                world_pos[0] + normal[0] * 0.08,
                world_pos[1] + normal[1] * 0.08,
                world_pos[2] + normal[2] * 0.08,
            );
            const map_place: shadow_map.MapPlace =
                shadow_map.placeOf(mulMatPoint(io_in.u.sun_light_vp, sun_sample_pos));
            const su: f32 = map_place.u;
            const sv: f32 = map_place.v;
            const texel: f32 = io_in.u.sun_shadow_params[1];
            const half_t: f32 = texel * 0.5;

            const sd00: f32 = io_in.sun_shadow(vec2(clamp01(su - half_t), clamp01(sv - half_t)))[0];
            const sd10: f32 = io_in.sun_shadow(vec2(clamp01(su + half_t), clamp01(sv - half_t)))[0];
            const sd01: f32 = io_in.sun_shadow(vec2(clamp01(su - half_t), clamp01(sv + half_t)))[0];
            const sd11: f32 = io_in.sun_shadow(vec2(clamp01(su + half_t), clamp01(sv + half_t)))[0];

            // ------------------------------------------------------------------------
            // The picture's color, and the tone that what grows has at this place. No water comes here.
            // ------------------------------------------------------------------------
            var albedo: Vec3 = vec3(tex_col[0], tex_col[1], tex_col[2]);
            const grows: bool = uv_lt[3] > 0.5;
            if (grows) {
                const place: Vec2 = vec2(
                    world_pos[0] + io_in.u.origin_in_turn[0],
                    world_pos[1] + io_in.u.origin_in_turn[1],
                );
                const tone: Vec3 = growth_tone.toneAt(place);
                albedo = vec3(albedo[0] * tone[0], albedo[1] * tone[1], albedo[2] * tone[2]);
            }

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

            // The mean of four texels of the sun's or the moon's shadow map.
            var sun_vis: f32 = 1.0;
            if (io_in.u.sun_shadow_params[0] > 0.5) {
                const bias: f32 = io_in.u.sun_shadow_params[2] + 0.0032 * (1.0 - ndotl_shadow);
                sun_vis = shadow_map.lightThrough(map_place, vec4(sd00, sd10, sd01, sd11), bias);
            }
            // The shadows of what moves lie on the land too, where the sun gets to it at all.
            const past_things: f32 =
                if (has_bounced_light and sun_vis > 0.0) BouncedLight.lightPastThings(io_in, map_place, 0.0) else 1.0;
            if (has_bounced_light) {
                sun_vis *= past_things;
            }

            // Crisp linear voxel face contrast so edges pop cleanly in sun and shadow.
            var face_shade: f32 = 0.72;
            if (normal[2] > 0.5) {
                face_shade = 1.00;
            } else if (normal[2] < -0.5) {
                face_shade = 0.36;
            } else if (@abs(normal[0]) > 0.5) {
                face_shade = 0.80;
            } else {
                face_shade = 0.64;
            }

            const sky_light: f32 = clamp01(n_sky[3]);
            const ao_raw: f32 = clamp01(wp_ao[3]);
            const ao: f32 = ao_raw * ao_raw;
            const day_bright: f32 = io_in.u.params[2];

            const sun_term: f32 =
                ndotl_sun * sky_light * day_bright * daylight.sun * (if (moon_active) 1.0 else sun_vis);
            const moon_vis: f32 = if (moon_active) sun_vis else 0.0;
            const moon_term: f32 = ndotl_shadow * sky_light * (1.0 - day_bright) * daylight.moon * moon_vis;
            const amb_term: f32 = (daylight.without_sky + daylight.whole_sky * sky_light) * day_bright;

            // Always-on zero-pass linear outdoor GI: cool upper sky hemisphere vs. warm sunlit ground bounce
            // plus subtle opposite-sun rim fill so cliff overhangs, pine boughs, and shadowed faces stay alive.
            const hemi_up: f32 = clamp01(normal[2] * 0.5 + 0.5);
            const ground_bounce_scale: f32 = (0.18 + 0.32 * day_bright) * (0.35 + 0.65 * sky_light);
            const bounce_r: f32 = io_in.u.sun_color[0] * 0.54 * ground_bounce_scale;
            const bounce_g: f32 = io_in.u.sun_color[1] * 0.58 * ground_bounce_scale;
            const bounce_b: f32 = io_in.u.sun_color[2] * 0.38 * ground_bounce_scale;
            const amb_r: f32 = lerp(bounce_r, io_in.u.sky_ambient[0], hemi_up) * amb_term;
            const amb_g: f32 = lerp(bounce_g, io_in.u.sky_ambient[1], hemi_up) * amb_term;
            const amb_b: f32 = lerp(bounce_b, io_in.u.sky_ambient[2], hemi_up) * amb_term;
            const sun_on: f32 = if (moon_active) 0.0 else 1.0;
            const back_sun: f32 = clamp01(-ndotl_sun) * sky_light * day_bright * 0.08 * sun_on;

            // Warm linear torch/block RGB light from chunk lightmap (squared falloff in linear radiance).
            const bl_r: f32 = bl_anim[0] * bl_anim[0] * 2.20;
            const bl_g: f32 = bl_anim[1] * bl_anim[1] * 1.65;
            const bl_b: f32 = bl_anim[2] * bl_anim[2] * 0.95;

            var lit_r: f32 = (amb_r +
                io_in.u.sun_color[0] * (sun_term + back_sun) +
                daylight.moon_color[0] * moon_term) * face_shade;
            var lit_g: f32 = (amb_g +
                io_in.u.sun_color[1] * (sun_term + back_sun) +
                daylight.moon_color[1] * moon_term) * face_shade;
            var lit_b: f32 = (amb_b +
                io_in.u.sun_color[2] * (sun_term + back_sun) +
                daylight.moon_color[2] * moon_term) * face_shade;

            lit_r = @max(lit_r, bl_r) * ao;
            lit_g = @max(lit_g, bl_g) * ao;
            lit_b = @max(lit_b, bl_b) * ao;

            // ------------------------------------------------------------------------
            // Campfires, a match, a torch in the hand: up to 8 flickering lights, and the shadows of the first.
            // ------------------------------------------------------------------------
            // Nothing is read while no fire burns or beyond its reach. The reads give their level, so they may stand in
            // a loop.
            const box_corner: Vec = io_in.u.shadow_meta;
            const fire0: Vec = io_in.u.fire_pos_rad[0];
            const to_fire0: Vec3 = vec3(fire0[0] - world_pos[0], fire0[1] - world_pos[1], fire0[2] - world_pos[2]);
            const fire0_m: f32 =
                sqrt(to_fire0[0] * to_fire0[0] + to_fire0[1] * to_fire0[1] + to_fire0[2] * to_fire0[2]);
            var fire0_shadow: f32 = 1.0;
            if (box_corner[3] > 0.5 and fire0_m < fire0[3]) {
                // The way begins just before the face, in the open.
                var walk: fire_shadow.Walk = fire_shadow.begin(
                    vec3(
                        world_pos[0] + normal[0] * 0.02 - box_corner[0],
                        world_pos[1] + normal[1] * 0.02 - box_corner[1],
                        world_pos[2] + normal[2] * 0.02 - box_corner[2],
                    ),
                    vec3(fire0[0] - box_corner[0], fire0[1] - box_corner[1], fire0[2] - box_corner[2]),
                );
                var solid_m: f32 = 0.0;
                var walked: u32 = 0;
                while (walked < fire_shadow.most_cells and walk.goes_out_at < 1.0 and solid_m < 0.75) : (walked += 1) {
                    walk = fire_shadow.next(walk);
                    const taken: f32 = io_in.fire_occLevel(fire_shadow.pictureUv(walk.cell), 0.0)[0];
                    solid_m += taken * fire_shadow.partInside(walk) * fire0_m;
                }
                fire0_shadow = fire_shadow.lightLeft(solid_m);
            }

            var fire_r: f32 = 0.0;
            var fire_g: f32 = 0.0;
            var fire_b: f32 = 0.0;
            // Each by a number known when the shader is built. A loop that picked them out of the settings by a number
            // that changes took 58 ms more in every frame on a phone's GPU (an Adreno 7xx, Dec 24).
            inline for (0..8) |fire_index| {
                const light: Vec3 = lightOfFire(
                    io_in.u.fire_pos_rad[fire_index],
                    io_in.u.fire_col_int[fire_index],
                    world_pos,
                    normal,
                    if (fire_index == 0) fire0_shadow else 1.0,
                );
                fire_r += light[0];
                fire_g += light[1];
                fire_b += light[2];
            }
            const fire_ao: f32 = 0.30 + 0.70 * ao;
            lit_r += fire_r * fire_ao;
            lit_g += fire_g * fire_ao;
            lit_b += fire_b * fire_ao;

            if (has_bounced_light) {
                // The mean of the shadow map's four texels alone, without its fading out: where the map ends, the
                // points know how much of the sun comes through.
                const in_the_map: shadow_map.MapPlace = .{
                    .u = su,
                    .v = sv,
                    .depth = map_place.depth,
                    .strength = 1.0,
                };
                const has_map: bool = io_in.u.sun_shadow_params[0] > 0.5;
                const near_bias: f32 = io_in.u.sun_shadow_params[2] + 0.0032 * (1.0 - ndotl_shadow);
                const past_land: f32 = shadow_map.lightThrough(in_the_map, vec4(sd00, sd10, sd01, sd11), near_bias);
                const lit: Vec3 = BouncedLight.litLand(io_in, .{
                    .at = world_pos,
                    .normal = normal,
                    .facing = ndotl_shadow,
                    .map_share = if (has_map) map_place.strength else 0.0,
                    .map_light = past_land * past_things,
                    .corner_shade = ao,
                    .fire = vec3(fire_r * fire_ao, fire_g * fire_ao, fire_b * fire_ao),
                    .torch = vec3(bl_r * ao, bl_g * ao, bl_b * ao),
                    .without = vec3(lit_r, lit_g, lit_b),
                });
                lit_r = lit[0];
                lit_g = lit[1];
                lit_b = lit[2];
            }

            // Decode fragment flags stripped of `wind_sway_flag` (`1=underwater_caustic, 2=torch, 4=turned`).
            const flag_bits: u32 = @trunc(clamp(bl_anim[3] + 0.5, 0.0, 7.0));
            const is_underwater_bed: bool = (flag_bits & 1) != 0;
            const is_torch: bool = (flag_bits & 2) != 0;

            // Shimmering underwater sunlight caustics dancing on submerged pebbles, golden sand, and sunken logs.
            if (is_underwater_bed and !moon_active) {
                const caustic: f32 = water_fx.sunCaustics(
                    world_pos,
                    normal,
                    sun_dir,
                    day_bright,
                    io_in.u.params[3],
                ) * (0.25 + 0.75 * sun_vis) * sky_light;
                lit_r += io_in.u.sun_color[0] * caustic * 0.65;
                lit_g += io_in.u.sun_color[1] * caustic * 0.92;
                lit_b += io_in.u.sun_color[2] * caustic * 0.88;
            }

            // Emissive torches emit true linear HDR radiance into rgba16_float so they bloom & halate warmly.
            if (is_torch) {
                lit_r = @max(lit_r, 5.50);
                lit_g = @max(lit_g, 2.65);
                lit_b = @max(lit_b, 0.55);
            }

            const dist: f32 = sqrt(eye_ray[0] * eye_ray[0] + eye_ray[1] * eye_ray[1] + eye_ray[2] * eye_ray[2]);
            const inv_dist: f32 = 1.0 / @max(dist, 1.0e-5);
            const from_eye: Vec3 = vec3(eye_ray[0] * inv_dist, eye_ray[1] * inv_dist, eye_ray[2] * inv_dist);

            // View-dependent sunlit translucency on leaves, grass, ferns, and reeds (`grows` blocks).
            if (grows and !moon_active) {
                const view_sun: f32 = clamp01(
                    from_eye[0] * sun_dir[0] + from_eye[1] * sun_dir[1] + from_eye[2] * sun_dir[2],
                );
                const vs2: f32 = view_sun * view_sun;
                const vs4: f32 = vs2 * vs2;
                const sss: f32 = vs4 * (0.34 + 0.66 * sun_vis) * sky_light * day_bright * 0.68;
                lit_r += io_in.u.sun_color[0] * sss * 1.14;
                lit_g += io_in.u.sun_color[1] * sss * 1.12;
                lit_b += io_in.u.sun_color[2] * sss * 0.36;
            }

            // Weather & water surface coupling: gated by `sky_light` so cabin interiors, caves, and dry overhangs
            // stay dry while rain, lake shorelines, and waterfall spray zones darken and glisten physically.
            const wetness: f32 = io_in.u.origin_in_turn[2];
            const snow_frost: f32 = io_in.u.origin_in_turn[3];
            const outdoor_mask: f32 = clamp01((sky_light - 0.30) * 2.4);
            const up_mask: f32 = clamp01((normal[2] - 0.25) * 1.6);

            const shore_dz: f32 = world_pos[2] - io_in.u.water_wet_shore[0];
            const shore_above: f32 = clamp01((0.68 - shore_dz) * 1.45);
            const shore_below: f32 = clamp01((shore_dz + 0.90) * 1.65);
            const shore_wet: f32 = shore_above * shore_below * io_in.u.water_wet_shore[1] * outdoor_mask * 0.84;

            var fall_wet: f32 = 0.0;
            const spray_rad: f32 = io_in.u.waterfall_wet_spray[3];
            if (spray_rad > 0.5) {
                const fdx: f32 = world_pos[0] - io_in.u.waterfall_wet_spray[0];
                const fdy: f32 = world_pos[1] - io_in.u.waterfall_wet_spray[1];
                const fdz: f32 = (world_pos[2] - io_in.u.waterfall_wet_spray[2]) * 0.62;
                const fdist: f32 = sqrt(fdx * fdx + fdy * fdy + fdz * fdz);
                fall_wet = clamp01((spray_rad - fdist) / @max(spray_rad * 0.65, 1.0)) * outdoor_mask * 0.92;
            }

            var surf_r: f32 = albedo[0];
            var surf_g: f32 = albedo[1];
            var surf_b: f32 = albedo[2];

            // Rain, shoreline, and waterfall spray wetness: porous granite/sand/bark darkens deeply in linear light.
            const rain_wet: f32 = wetness * outdoor_mask * (0.45 + 0.55 * up_mask);
            const wet_mask: f32 = @max(rain_wet, @max(shore_wet, fall_wet));
            if (wet_mask > 0.005) {
                const darken: f32 = 1.0 - 0.44 * wet_mask;
                surf_r *= darken;
                surf_g *= darken;
                surf_b *= darken;
            }

            // Alpine snowfall: crisp patchy frost/snow dusting with fine alpine crystal grain on upward faces.
            const frost_base: f32 = snow_frost * outdoor_mask * clamp01((normal[2] - 0.34) * 2.4);
            if (frost_base > 0.005) {
                const wx: f32 = world_pos[0] + io_in.u.origin_in_turn[0];
                const wy: f32 = world_pos[1] + io_in.u.origin_in_turn[1];
                const drift: f32 = 0.72 + 0.28 * sinRad(wx * 0.48 + wy * 0.31) * cosRad(wx * 0.29 - wy * 0.53);
                const grain: f32 = 0.90 + 0.10 * sinRad(wx * 5.3 + wy * 3.7) * cosRad(wx * 4.1 - wy * 6.2);
                const frost_mix: f32 = clamp01(frost_base * drift * grain * 0.84);
                surf_r = lerp(surf_r, 0.74, frost_mix);
                surf_g = lerp(surf_g, 0.82, frost_mix);
                surf_b = lerp(surf_b, 0.94, frost_mix);
            }

            var color_r: f32 = surf_r * lit_r;
            var color_g: f32 = surf_g * lit_g;
            var color_b: f32 = surf_b * lit_b;

            // Glossy wet specular + sky Fresnel sheen on rain-slick tops, wet shores, and dripping waterfall granite.
            const sheen_face: f32 = @max(up_mask, @max(fall_wet * 0.85, shore_wet * 0.42));
            if (wet_mask > 0.005 and sheen_face > 0.05) {
                const eye_dot_n: f32 = from_eye[0] * normal[0] + from_eye[1] * normal[1] + from_eye[2] * normal[2];
                const ndotv: f32 = clamp01(-eye_dot_n);
                const fres1: f32 = 1.0 - ndotv;
                const fres3: f32 = fres1 * fres1 * fres1;
                const sky_sheen: f32 = fres3 * wet_mask * sheen_face * (0.14 + 0.22 * day_bright) * ao;
                color_r += io_in.u.fog_color[0] * sky_sheen;
                color_g += io_in.u.fog_color[1] * sky_sheen;
                color_b += io_in.u.fog_color[2] * sky_sheen;

                // Wet Blinn-Phong glint from active sun/moon (zero `pow`: 5 squarings -> exponent 32).
                const hx: f32 = shadow_light_dir[0] - from_eye[0];
                const hy: f32 = shadow_light_dir[1] - from_eye[1];
                const hz: f32 = shadow_light_dir[2] - from_eye[2];
                const h_inv: f32 = 1.0 / @max(sqrt(hx * hx + hy * hy + hz * hz), 1.0e-5);
                const ndoth: f32 = clamp01((hx * normal[0] + hy * normal[1] + hz * normal[2]) * h_inv);
                const sp2: f32 = ndoth * ndoth;
                const sp4: f32 = sp2 * sp2;
                const sp8: f32 = sp4 * sp4;
                const sp16: f32 = sp8 * sp8;
                const sp32: f32 = sp16 * sp16;
                const wet_spec: f32 = sp32 * wet_mask * sheen_face * sun_vis * (0.45 + 0.55 * day_bright) * ao;
                const l_r: f32 = if (moon_active) daylight.moon_color[0] else io_in.u.sun_color[0];
                const l_g: f32 = if (moon_active) daylight.moon_color[1] else io_in.u.sun_color[1];
                const l_b: f32 = if (moon_active) daylight.moon_color[2] else io_in.u.sun_color[2];
                color_r += l_r * wet_spec;
                color_g += l_g * wet_spec;
                color_b += l_b * wet_spec;
            }

            // Combined far view-distance fog + closed-form dynamic height-layered valley mist.
            const mist_base_z: f32 = io_in.u.sky_ambient[3];
            const fog_factor: f32 = distance_fog.combinedFog(
                dist,
                io_in.u.params[0],
                io_in.u.params[1],
                io_in.u.camera_pos[2] - mist_base_z,
                world_pos[2] - mist_base_z,
                io_in.u.sun_color[3],
                io_in.u.camera_pos[3],
                (io_in.u.camera_pos[0] + world_pos[0]) * 0.5 + io_in.u.origin_in_turn[0],
                (io_in.u.camera_pos[1] + world_pos[1]) * 0.5 + io_in.u.origin_in_turn[1],
                io_in.u.params[3],
            );
            const glow: Vec3 = distance_fog.hazeGlow(from_eye, io_in.u.sun_dir, io_in.u.fog_color[3]);

            color_r = lerp(color_r, io_in.u.fog_color[0] + glow[0], fog_factor);
            color_g = lerp(color_g, io_in.u.fog_color[1] + glow[1], fog_factor);
            color_b = lerp(color_b, io_in.u.fog_color[2] + glow[2], fog_factor);

            // Write positive linear distance (`0.05..1024 m`) so 3D volumetric god rays stop cleanly at terrain
            // and never trigger the negative-alpha sky transmittance channel.
            out.out_color = vec4(@max(color_r, 0.0), @max(color_g, 0.0), @max(color_b, 0.0), clamp(dist, 0.05, 1024.0));
            return out;
        }
    };
}
