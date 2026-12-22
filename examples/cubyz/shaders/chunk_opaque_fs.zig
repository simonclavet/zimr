//! examples/cubyz/shaders/chunk_opaque_fs.zig - opaque voxel chunk fragment shader (pure Zig).
//!
//! Samples the 20-layer 16x16 procedural block `Sampler2DArray`, applies biome grass/foliage
//! tinting, directional sun + directional face-normal shading + sky/torch RGB light + 4-corner
//! smooth voxel AO, and blends smooth exponential distance fog matching the sky horizon.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp01 = zm.clamp01;
const exp = zm.exp;
const lerp = zm.lerp;
const sqrt = zm.sqrt;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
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

    // Sample block texture array unconditionally at uniform top-level control flow.
    const uv: Vec2 = vec2(uv_lt[0], uv_lt[1]);
    const tex_col: Vec = io_in.block_atlas(uv, uv_lt[2]);

    // Apply biome grass/foliage/water tint channel packed in `uv_lt[3]`.
    var albedo: Vec3 = vec3(tex_col[0], tex_col[1], tex_col[2]);
    const tint_kind: f32 = uv_lt[3];
    if (tint_kind > 0.5 and tint_kind < 1.5) {
        // Meadow grass green tint.
        albedo = vec3(albedo[0] * 0.56, albedo[1] * 0.88, albedo[2] * 0.40);
    } else if (tint_kind >= 1.5 and tint_kind < 2.5) {
        // Lush oak canopy tint.
        albedo = vec3(albedo[0] * 0.42, albedo[1] * 0.78, albedo[2] * 0.34);
    } else if (tint_kind >= 2.5) {
        // Clear alpine water tint.
        albedo = vec3(albedo[0] * 0.24, albedo[1] * 0.58, albedo[2] * 0.92);
    }

    const normal: Vec3 = vec3(n_sky[0], n_sky[1], n_sky[2]);
    const sun_dir: Vec3 = vec3(io_in.u.sun_dir[0], io_in.u.sun_dir[1], io_in.u.sun_dir[2]);
    const ndotl: f32 = clamp01(normal[0] * sun_dir[0] + normal[1] * sun_dir[1] + normal[2] * sun_dir[2]);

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

    const sun_term: f32 = ndotl * sky_light * day_bright * 0.72;
    const amb_term: f32 = (0.28 + 0.50 * sky_light) * day_bright;

    // Warm torch/block RGB light (scaled slightly so torches feel cozy inside caves/twilight).
    const bl_r: f32 = bl_anim[0] * 1.15;
    const bl_g: f32 = bl_anim[1] * 1.05;
    const bl_b: f32 = bl_anim[2] * 0.95;

    var lit_r: f32 = (io_in.u.sky_ambient[0] * amb_term + io_in.u.sun_color[0] * sun_term) * face_shade;
    var lit_g: f32 = (io_in.u.sky_ambient[1] * amb_term + io_in.u.sun_color[1] * sun_term) * face_shade;
    var lit_b: f32 = (io_in.u.sky_ambient[2] * amb_term + io_in.u.sun_color[2] * sun_term) * face_shade;

    // Combine sky+sun lighting with warm local torch light, then modulate by corner AO.
    lit_r = @max(lit_r, bl_r) * ao;
    lit_g = @max(lit_g, bl_g) * ao;
    lit_b = @max(lit_b, bl_b) * ao;

    // Emissive torches emit true HDR radiance into rgba16_float so they bloom warmly.
    if (bl_anim[3] > 1.5) {
        lit_r = @max(lit_r, 2.35);
        lit_g = @max(lit_g, 1.72);
        lit_b = @max(lit_b, 0.72);
    }

    var color_r: f32 = albedo[0] * lit_r;
    var color_g: f32 = albedo[1] * lit_g;
    var color_b: f32 = albedo[2] * lit_b;

    // Smooth exponential distance fog toward the sky dome horizon color.
    const dx: f32 = wp_ao[0] - io_in.u.camera_pos[0];
    const dy: f32 = wp_ao[1] - io_in.u.camera_pos[1];
    const dz: f32 = wp_ao[2] - io_in.u.camera_pos[2];
    const dist: f32 = sqrt(dx * dx + dy * dy + dz * dz);
    const fog_start: f32 = io_in.u.params[0];
    const fog_end: f32 = @max(io_in.u.params[1], fog_start + 1.0);
    const fog_t: f32 = clamp01((dist - fog_start) / (fog_end - fog_start));
    const fog_factor: f32 = 1.0 - exp(-fog_t * fog_t * 2.8);

    color_r = lerp(color_r, io_in.u.fog_color[0], fog_factor);
    color_g = lerp(color_g, io_in.u.fog_color[1], fog_factor);
    color_b = lerp(color_b, io_in.u.fog_color[2], fog_factor);

    out.out_color = vec4(@max(color_r, 0.0), @max(color_g, 0.0), @max(color_b, 0.0), 1.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
