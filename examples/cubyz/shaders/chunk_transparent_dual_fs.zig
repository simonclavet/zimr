//! examples/cubyz/shaders/chunk_transparent_dual_fs.zig - dual-source Beer-Lambert water & glass FS.
//!
//! Computes animated water ripples, Schlick Fresnel sky reflection, crisp solar specular glints,
//! and multiplicative Beer-Lambert background transmittance (`blend_src_1`) in one pass.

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
const shader_io = @import("chunk_transparent_dual_fs_io.zig");
const shader_externs = @import("chunk_transparent_dual_fs_externs");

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

    // Branchless animated UV wave ripple for water surfaces (zero offset for glass panes).
    const wave_u: f32 = sinRad(wp_ao[0] * 1.4 + time_sec * 2.1) * 0.04 * water_mask;
    const wave_v: f32 = sinRad(wp_ao[1] * 1.6 - time_sec * 1.8) * 0.04 * water_mask;
    const sample_uv: Vec2 = vec2(uv_lt[0] + wave_u, uv_lt[1] + wave_v);

    // Sample unconditionally at uniform top-level control flow.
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
    const fresnel: f32 = 0.06 + 0.78 * pow(1.0 - ndotv, 4.0);

    // Half-vector specular sun glint on rippling water and glass.
    const hx_raw: f32 = sun_dir[0] + view_dir[0];
    const hy_raw: f32 = sun_dir[1] + view_dir[1];
    const hz_raw: f32 = sun_dir[2] + view_dir[2];
    const h_inv: f32 = 1.0 / @max(sqrt(hx_raw * hx_raw + hy_raw * hy_raw + hz_raw * hz_raw), 1.0e-5);
    const ndoth: f32 = clamp01(@abs(normal[0] * hx_raw + normal[1] * hy_raw + normal[2] * hz_raw) * h_inv);
    const spec_pow: f32 = if (is_water) 96.0 else 64.0;
    const spec: f32 = pow(ndoth, spec_pow) * io_in.u.params[2] * 0.85;

    const sky_light: f32 = clamp01(n_sky[3]);
    const day_bright: f32 = io_in.u.params[2];
    const fog_start: f32 = io_in.u.params[0];
    const fog_end: f32 = @max(io_in.u.params[1], fog_start + 1.0);
    const fog_t: f32 = clamp01((dist - fog_start) / (fog_end - fog_start));
    const fog_factor: f32 = 1.0 - exp(-fog_t * fog_t * 2.8);

    // Additive scattered light (`src0`) and Beer-Lambert background transmittance (`src1`).
    var add_r: f32 = 0.0;
    var add_g: f32 = 0.0;
    var add_b: f32 = 0.0;
    var trans_r: f32 = 0.70;
    var trans_g: f32 = 0.86;
    var trans_b: f32 = 0.92;

    if (is_water) {
        const ripple_hi: f32 = 0.85 + 0.15 * tex_col[0];
        const refl_r: f32 = io_in.u.fog_color[0] * fresnel * 0.92 + io_in.u.sun_color[0] * spec;
        const refl_g: f32 = io_in.u.fog_color[1] * fresnel * 0.95 + io_in.u.sun_color[1] * spec;
        const refl_b: f32 = io_in.u.fog_color[2] * fresnel * 1.00 + io_in.u.sun_color[2] * spec;

        const scatter: f32 = (0.18 + 0.42 * sky_light) * day_bright * ripple_hi;
        add_r = 0.04 * scatter + refl_r;
        add_g = 0.24 * scatter + refl_g;
        add_b = 0.44 * scatter + refl_b;

        // Water absorbs red strongly while transmitting teal/blue (classic Beer-Lambert).
        const one_minus_f: f32 = clamp01(1.0 - fresnel * 0.85);
        trans_r = 0.34 * one_minus_f;
        trans_g = 0.64 * one_minus_f;
        trans_b = 0.78 * one_minus_f;
    } else {
        // Tinted glass: sharp bright frame/glint pixels are nearly opaque; pane interior filters light.
        const is_edge: f32 = clamp01((tex_col[3] - 0.55) * 2.5);
        const glass_lit: f32 = (0.45 + 0.55 * sky_light) * day_bright;
        add_r = tex_col[0] * glass_lit * (0.28 + 0.65 * is_edge) + io_in.u.sun_color[0] * spec * 0.5;
        add_g = tex_col[1] * glass_lit * (0.30 + 0.65 * is_edge) + io_in.u.sun_color[1] * spec * 0.5;
        add_b = tex_col[2] * glass_lit * (0.34 + 0.62 * is_edge) + io_in.u.sun_color[2] * spec * 0.5;

        const pane_pass: f32 = 1.0 - is_edge * 0.88;
        trans_r = 0.68 * pane_pass;
        trans_g = 0.84 * pane_pass;
        trans_b = 0.90 * pane_pass;
    }

    // Distance fog pushes `src0` toward fog_color and `src1` toward 0 (opaque horizon haze).
    add_r = lerp(add_r, io_in.u.fog_color[0], fog_factor);
    add_g = lerp(add_g, io_in.u.fog_color[1], fog_factor);
    add_b = lerp(add_b, io_in.u.fog_color[2], fog_factor);
    trans_r = lerp(trans_r, 0.0, fog_factor);
    trans_g = lerp(trans_g, 0.0, fog_factor);
    trans_b = lerp(trans_b, 0.0, fog_factor);

    out.out_color = vec4(@max(add_r, 0.0), @max(add_g, 0.0), @max(add_b, 0.0), 1.0);
    out.blend_src_1 = vec4(clamp01(trans_r), clamp01(trans_g), clamp01(trans_b), 1.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
