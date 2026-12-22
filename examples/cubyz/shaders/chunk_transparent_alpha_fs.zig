//! examples/cubyz/shaders/chunk_transparent_alpha_fs.zig - single-source alpha water & glass fallback.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp01 = zm.clamp01;
const exp = zm.exp;
const lerp = zm.lerp;
const pow = zm.pow;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const shader_io = @import("chunk_transparent_alpha_fs_io.zig");
const shader_externs = @import("chunk_transparent_alpha_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const uv_lt: Vec = io_in.uv_layer_tint;
    const wp_ao: Vec = io_in.world_pos_ao;
    const n_sky: Vec = io_in.normal_sky;
    const time_sec: f32 = io_in.u.params[3];
    const is_water: bool = uv_lt[3] >= 2.5;
    const water_mask: f32 = clamp01(uv_lt[3] - 2.0);
    const wave_u: f32 = sinRad(wp_ao[0] * 1.4 + time_sec * 2.1) * 0.04 * water_mask;
    const wave_v: f32 = sinRad(wp_ao[1] * 1.6 - time_sec * 1.8) * 0.04 * water_mask;
    const sample_uv: Vec2 = vec2(uv_lt[0] + wave_u, uv_lt[1] + wave_v);

    const tex_col: Vec = io_in.block_atlas(sample_uv, uv_lt[2]);

    const cam_dx: f32 = io_in.u.camera_pos[0] - wp_ao[0];
    const cam_dy: f32 = io_in.u.camera_pos[1] - wp_ao[1];
    const cam_dz: f32 = io_in.u.camera_pos[2] - wp_ao[2];
    const dist: f32 = sqrt(cam_dx * cam_dx + cam_dy * cam_dy + cam_dz * cam_dz);
    const inv_dist: f32 = 1.0 / @max(dist, 1.0e-5);
    const view_dir: Vec3 = vec3(cam_dx * inv_dist, cam_dy * inv_dist, cam_dz * inv_dist);
    const normal: Vec3 = vec3(n_sky[0], n_sky[1], n_sky[2]);
    const sun_dir: Vec3 = vec3(io_in.u.sun_dir[0], io_in.u.sun_dir[1], io_in.u.sun_dir[2]);

    const ndotv: f32 = clamp01(@abs(normal[0] * view_dir[0] + normal[1] * view_dir[1] + normal[2] * view_dir[2]));
    const fresnel: f32 = 0.08 + 0.72 * pow(1.0 - ndotv, 4.0);
    const hx_raw: f32 = sun_dir[0] + view_dir[0];
    const hy_raw: f32 = sun_dir[1] + view_dir[1];
    const hz_raw: f32 = sun_dir[2] + view_dir[2];
    const h_inv: f32 = 1.0 / @max(sqrt(hx_raw * hx_raw + hy_raw * hy_raw + hz_raw * hz_raw), 1.0e-5);
    const ndoth: f32 = clamp01(@abs(normal[0] * hx_raw + normal[1] * hy_raw + normal[2] * hz_raw) * h_inv);
    const spec: f32 = pow(ndoth, 80.0) * io_in.u.params[2] * 0.85;

    const sky_light: f32 = clamp01(n_sky[3]);
    const day_bright: f32 = io_in.u.params[2];
    const fog_start: f32 = io_in.u.params[0];
    const fog_end: f32 = @max(io_in.u.params[1], fog_start + 1.0);
    const fog_t: f32 = clamp01((dist - fog_start) / (fog_end - fog_start));
    const fog_factor: f32 = 1.0 - exp(-fog_t * fog_t * 2.8);

    var r: f32 = 0.0;
    var g: f32 = 0.0;
    var b: f32 = 0.0;
    var alpha: f32 = 0.55;

    if (is_water) {
        const lit: f32 = (0.35 + 0.65 * sky_light) * day_bright * (0.85 + 0.15 * tex_col[0]);
        r = lerp(0.10 * lit, io_in.u.fog_color[0], fresnel) + io_in.u.sun_color[0] * spec;
        g = lerp(0.42 * lit, io_in.u.fog_color[1], fresnel) + io_in.u.sun_color[1] * spec;
        b = lerp(0.68 * lit, io_in.u.fog_color[2], fresnel) + io_in.u.sun_color[2] * spec;
        alpha = clamp01(0.58 + fresnel * 0.34);
    } else {
        const lit: f32 = (0.45 + 0.55 * sky_light) * day_bright;
        r = tex_col[0] * lit + io_in.u.sun_color[0] * spec * 0.4;
        g = tex_col[1] * lit + io_in.u.sun_color[1] * spec * 0.4;
        b = tex_col[2] * lit + io_in.u.sun_color[2] * spec * 0.4;
        alpha = clamp01(tex_col[3]);
    }

    r = lerp(r, io_in.u.fog_color[0], fog_factor);
    g = lerp(g, io_in.u.fog_color[1], fog_factor);
    b = lerp(b, io_in.u.fog_color[2], fog_factor);
    alpha = lerp(alpha, 1.0, fog_factor);

    out.out_color = vec4(clamp01(r), clamp01(g), clamp01(b), clamp01(alpha));
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
