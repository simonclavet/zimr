//! examples/cubyz/shaders/chunk_opaque_fs.zig - opaque voxel chunk fragment shader (pure Zig).
//!
//! Combines:
//!   - 28-layer 16x16 procedural block `Sampler2DArray` with biome tinting,
//!   - Texel-snapped 1024x1024 directional sun/moon shadow map (4-tap top-level uniform PCF),
//!   - 8-light clustered flickering campfire/match dynamic lighting with grazing bark wrap,
//!   - the shadows of the nearest fire, walked block by block through a picture of the blocks around it, so that
//!     trunks, boulders and cliffs cast shadows that dance with the flame (`fire_shadow.zig`),
//!   - 4-corner smooth voxel AO, sky/torch RGB light, and distance fog, complete where the view ends.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp01 = zm.clamp01;
const lerp = zm.lerp;
const mulMatPoint = zm.mulMatPoint;
const sqrt = zm.sqrt;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const crisp_texels = @import("crisp_texels.zig");
const distance_fog = @import("distance_fog.zig");
const fire_shadow = @import("fire_shadow.zig");
const shader_io = @import("chunk_opaque_fs_io.zig");
const shader_externs = @import("chunk_opaque_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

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
    const texels_per_pixel: Vec2 = crisp_texels.texelsPerPixel(normal, eye_ray, io_in.u.view_axis);
    const uv: Vec2 = crisp_texels.crispUv(vec2(uv_lt[0], uv_lt[1]), texels_per_pixel);
    const tex_col: Vec = io_in.block_atlas(uv, uv_lt[2]);

    // Project fragment slightly along outward normal to suppress shadow acne on voxel faces.
    const sun_sample_pos: Vec3 = vec3(
        world_pos[0] + normal[0] * 0.08,
        world_pos[1] + normal[1] * 0.08,
        world_pos[2] + normal[2] * 0.08,
    );
    const sun_clip: Vec = mulMatPoint(io_in.u.sun_light_vp, sun_sample_pos);
    const su: f32 = sun_clip[0] * 0.5 + 0.5;
    const sv: f32 = 1.0 - (sun_clip[1] * 0.5 + 0.5);
    const sz: f32 = sun_clip[2];
    const texel: f32 = io_in.u.sun_shadow_params[1];
    const half_t: f32 = texel * 0.5;

    const sd00: f32 = io_in.sun_shadow(vec2(clamp01(su - half_t), clamp01(sv - half_t)))[0];
    const sd10: f32 = io_in.sun_shadow(vec2(clamp01(su + half_t), clamp01(sv - half_t)))[0];
    const sd01: f32 = io_in.sun_shadow(vec2(clamp01(su - half_t), clamp01(sv + half_t)))[0];
    const sd11: f32 = io_in.sun_shadow(vec2(clamp01(su + half_t), clamp01(sv + half_t)))[0];

    // ------------------------------------------------------------------------
    // Albedo & biome tinting
    // ------------------------------------------------------------------------
    var albedo: Vec3 = vec3(tex_col[0], tex_col[1], tex_col[2]);
    const tint_kind: f32 = uv_lt[3];
    if (tint_kind > 0.5 and tint_kind < 1.5) {
        albedo = vec3(albedo[0] * 0.56, albedo[1] * 0.88, albedo[2] * 0.40);
    } else if (tint_kind >= 1.5 and tint_kind < 2.5) {
        albedo = vec3(albedo[0] * 0.42, albedo[1] * 0.78, albedo[2] * 0.34);
    } else if (tint_kind >= 2.5) {
        albedo = vec3(albedo[0] * 0.24, albedo[1] * 0.58, albedo[2] * 0.92);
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

    // 4-tap PCF sun/moon shadow visibility. The shadow map covers a box around the eye, and a shadow that stopped at
    // the box's sides would end in straight lines on the ground. So it stays in a rounded body that touches the six
    // sides, and fades out over the last 15 %. Along the light the body is blunt, by the fourth power of the depth,
    // so that the shadows far below someone who flies stay whole.
    var sun_vis: f32 = 1.0;
    const depth_from_middle: f32 = sz * 2.0 - 1.0;
    const depth_squared: f32 = depth_from_middle * depth_from_middle;
    const box_radius: f32 = sqrt(
        sun_clip[0] * sun_clip[0] + sun_clip[1] * sun_clip[1] + depth_squared * depth_squared,
    );
    if (io_in.u.sun_shadow_params[0] > 0.5 and box_radius < 1.0) {
        const bias: f32 = io_in.u.sun_shadow_params[2] + 0.0032 * (1.0 - ndotl_shadow);
        const cur_z: f32 = sz - bias;
        const p0: f32 = if (cur_z > sd00) 0.0 else 1.0;
        const p1: f32 = if (cur_z > sd10) 0.0 else 1.0;
        const p2: f32 = if (cur_z > sd01) 0.0 else 1.0;
        const p3: f32 = if (cur_z > sd11) 0.0 else 1.0;
        const pcf: f32 = (p0 + p1 + p2 + p3) * 0.25;
        const shadow_strength: f32 = clamp01((1.0 - box_radius) / 0.15);
        sun_vis = lerp(1.0, pcf, shadow_strength);
    }

    // Classic readable voxel face contrast so edges pop even in shadow.
    var face_shade: f32 = 0.84;
    if (normal[2] > 0.5) {
        face_shade = 1.00;
    } else if (normal[2] < -0.5) {
        face_shade = 0.54;
    } else if (@abs(normal[0]) > 0.5) {
        face_shade = 0.88;
    } else {
        face_shade = 0.76;
    }

    const sky_light: f32 = clamp01(n_sky[3]);
    const ao: f32 = clamp01(wp_ao[3]);
    const day_bright: f32 = io_in.u.params[2];

    const sun_term: f32 = ndotl_sun * sky_light * day_bright * 0.76 * (if (moon_active) 1.0 else sun_vis);
    const moon_vis: f32 = if (moon_active) sun_vis else 0.0;
    const moon_term: f32 = ndotl_shadow * sky_light * (1.0 - day_bright) * 0.26 * moon_vis;
    const amb_term: f32 = (0.26 + 0.48 * sky_light) * day_bright;

    // Warm torch/block RGB light from chunk lightmap.
    const bl_r: f32 = bl_anim[0] * 1.15;
    const bl_g: f32 = bl_anim[1] * 1.05;
    const bl_b: f32 = bl_anim[2] * 0.95;

    var lit_r: f32 = (io_in.u.sky_ambient[0] * amb_term +
        io_in.u.sun_color[0] * sun_term +
        0.52 * moon_term) * face_shade;
    var lit_g: f32 = (io_in.u.sky_ambient[1] * amb_term +
        io_in.u.sun_color[1] * sun_term +
        0.66 * moon_term) * face_shade;
    var lit_b: f32 = (io_in.u.sky_ambient[2] * amb_term +
        io_in.u.sun_color[2] * sun_term +
        0.92 * moon_term) * face_shade;

    lit_r = @max(lit_r, bl_r) * ao;
    lit_g = @max(lit_g, bl_g) * ao;
    lit_b = @max(lit_b, bl_b) * ao;

    // ------------------------------------------------------------------------
    // Campfires, a match, a torch in the hand: up to 8 flickering lights, and the shadows of the first.
    // ------------------------------------------------------------------------
    // Nothing is read while no fire burns or beyond its reach. The reads give their level, so they may stand in a loop.
    const box_corner: Vec = io_in.u.shadow_meta;
    const fire0: Vec = io_in.u.fire_pos_rad[0];
    const to_fire0: Vec3 = vec3(fire0[0] - world_pos[0], fire0[1] - world_pos[1], fire0[2] - world_pos[2]);
    const fire0_m: f32 = sqrt(to_fire0[0] * to_fire0[0] + to_fire0[1] * to_fire0[1] + to_fire0[2] * to_fire0[2]);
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
        while (walked < fire_shadow.most_blocks and walk.goes_out_at < 1.0 and solid_m < 0.75) : (walked += 1) {
            walk = fire_shadow.next(walk);
            const taken: f32 = io_in.fire_occLevel(fire_shadow.pictureUv(walk.block), 0.0)[0];
            solid_m += taken * fire_shadow.partInside(walk) * fire0_m;
        }
        fire0_shadow = fire_shadow.lightLeft(solid_m);
    }

    var fire_r: f32 = 0.0;
    var fire_g: f32 = 0.0;
    var fire_b: f32 = 0.0;
    var li: u32 = 0;
    while (li < 8) : (li += 1) {
        const pr: Vec = io_in.u.fire_pos_rad[li];
        const ci: Vec = io_in.u.fire_col_int[li];
        const rad: f32 = pr[3];
        if (rad > 0.05 and ci[3] > 0.001) {
            const lx: f32 = pr[0] - world_pos[0];
            const ly: f32 = pr[1] - world_pos[1];
            const lz: f32 = pr[2] - world_pos[2];
            const d2: f32 = lx * lx + ly * ly + lz * lz;
            const rad_sq: f32 = rad * rad;
            if (d2 < rad_sq) {
                const dist_l: f32 = @max(sqrt(d2), 0.15);
                const inv_d: f32 = 1.0 / dist_l;
                const ndl: f32 = clamp01((normal[0] * lx + normal[1] * ly + normal[2] * lz) * inv_d);
                // Soft grazing wrap lets pine bark and hearth stones catch warm orange fire rims.
                const wrap: f32 = 0.22 + 0.78 * ndl;
                const win: f32 = clamp01(1.0 - d2 / rad_sq);
                const atten: f32 = (win * win) / (1.0 + 0.26 * d2);
                const sh: f32 = if (li == 0) fire0_shadow else 1.0;
                const contrib: f32 = ci[3] * atten * wrap * sh;
                fire_r += ci[0] * contrib;
                fire_g += ci[1] * contrib;
                fire_b += ci[2] * contrib;
            }
        }
    }
    const fire_ao: f32 = 0.45 + 0.55 * ao;
    lit_r += fire_r * fire_ao;
    lit_g += fire_g * fire_ao;
    lit_b += fire_b * fire_ao;

    // Emissive torches emit true HDR radiance into rgba16_float so they bloom warmly.
    if (bl_anim[3] > 1.5) {
        lit_r = @max(lit_r, 2.35);
        lit_g = @max(lit_g, 1.72);
        lit_b = @max(lit_b, 0.72);
    }

    var color_r: f32 = albedo[0] * lit_r;
    var color_g: f32 = albedo[1] * lit_g;
    var color_b: f32 = albedo[2] * lit_b;

    // Distance fog toward the sky dome's horizon color. At `fog_end` it hides everything, as nothing is drawn beyond.
    const dist: f32 = sqrt(eye_ray[0] * eye_ray[0] + eye_ray[1] * eye_ray[1] + eye_ray[2] * eye_ray[2]);
    const inv_dist: f32 = 1.0 / @max(dist, 1.0e-5);
    const from_eye: Vec3 = vec3(eye_ray[0] * inv_dist, eye_ray[1] * inv_dist, eye_ray[2] * inv_dist);
    const fog_factor: f32 = distance_fog.fogAmount(dist, io_in.u.params[0], io_in.u.params[1]);
    const glow: Vec3 = distance_fog.hazeGlow(from_eye, io_in.u.sun_dir, io_in.u.fog_color[3]);

    color_r = lerp(color_r, io_in.u.fog_color[0] + glow[0], fog_factor);
    color_g = lerp(color_g, io_in.u.fog_color[1] + glow[1], fog_factor);
    color_b = lerp(color_b, io_in.u.fog_color[2] + glow[2], fog_factor);

    out.out_color = vec4(@max(color_r, 0.0), @max(color_g, 0.0), @max(color_b, 0.0), 1.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
