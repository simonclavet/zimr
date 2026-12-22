//! examples/cubyz/shaders/entity_box_fs.zig - textured/colored 3D entity, item drop, and held-item FS.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const clamp01 = zm.clamp01;
const exp = zm.exp;
const lerp = zm.lerp;
const sqrt = zm.sqrt;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const shader_io = @import("entity_box_fs_io.zig");
const shader_externs = @import("entity_box_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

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

    const ndotl: f32 = clamp01(normal[0] * sun_dir[0] + normal[1] * sun_dir[1] + normal[2] * sun_dir[2]);
    const day_bright: f32 = io_in.u.params[2];
    const hemi: f32 = 0.68 + 0.32 * clamp01(normal[2] * 0.5 + 0.5);

    const lit_r: f32 = (io_in.u.sky_ambient[0] * 0.72 + io_in.u.sun_color[0] * ndotl * 0.78) * day_bright * hemi;
    const lit_g: f32 = (io_in.u.sky_ambient[1] * 0.72 + io_in.u.sun_color[1] * ndotl * 0.78) * day_bright * hemi;
    const lit_b: f32 = (io_in.u.sky_ambient[2] * 0.72 + io_in.u.sun_color[2] * ndotl * 0.78) * day_bright * hemi;

    var col_r: f32 = albedo[0] * lit_r;
    var col_g: f32 = albedo[1] * lit_g;
    var col_b: f32 = albedo[2] * lit_b;

    if (io_in.u.params[3] > 0.5) {
        const dx: f32 = wp[0] - io_in.u.camera_pos[0];
        const dy: f32 = wp[1] - io_in.u.camera_pos[1];
        const dz: f32 = wp[2] - io_in.u.camera_pos[2];
        const dist: f32 = sqrt(dx * dx + dy * dy + dz * dz);
        const fog_start: f32 = io_in.u.params[0];
        const fog_end: f32 = @max(io_in.u.params[1], fog_start + 1.0);
        const fog_t: f32 = clamp01((dist - fog_start) / (fog_end - fog_start));
        const fog_factor: f32 = 1.0 - exp(-fog_t * fog_t * 2.8);
        col_r = lerp(col_r, io_in.u.fog_color[0], fog_factor);
        col_g = lerp(col_g, io_in.u.fog_color[1], fog_factor);
        col_b = lerp(col_b, io_in.u.fog_color[2], fog_factor);
    }

    out.out_color = vec4(clamp01(col_r), clamp01(col_g), clamp01(col_b), 1.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
