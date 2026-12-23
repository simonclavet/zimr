//! examples/cubyz/shaders/chunk_transparent_dual_fs.zig - dual-source Beer-Lambert water & glass FS.
//!
//! Computes animated water ripples, Schlick Fresnel sky reflection, crisp solar specular glints,
//! warm flickering campfire water reflections, and multiplicative Beer-Lambert transmittance.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp01 = zm.clamp01;
const lerp = zm.lerp;
const pow = zm.pow;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const crisp_texels = @import("crisp_texels.zig");
const distance_fog = @import("distance_fog.zig");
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
    const normal: Vec3 = vec3(n_sky[0], n_sky[1], n_sky[2]);
    // From the eye to this point, in metres.
    const eye_ray: Vec3 = vec3(
        wp_ao[0] - io_in.u.camera_pos[0],
        wp_ao[1] - io_in.u.camera_pos[1],
        wp_ao[2] - io_in.u.camera_pos[2],
    );
    const texels_per_pixel: Vec2 = crisp_texels.texelsPerPixel(normal, eye_ray, io_in.u.view_axis);
    const sample_uv: Vec2 = crisp_texels.crispUv(
        vec2(uv_lt[0] + wave_u, uv_lt[1] + wave_v),
        texels_per_pixel,
    );

    // Sample unconditionally at uniform top-level control flow.
    const tex_col: Vec = io_in.block_atlas(sample_uv, uv_lt[2]);

    const dist: f32 = sqrt(eye_ray[0] * eye_ray[0] + eye_ray[1] * eye_ray[1] + eye_ray[2] * eye_ray[2]);
    const inv_dist: f32 = 1.0 / @max(dist, 1.0e-5);
    const view_dir: Vec3 = vec3(-eye_ray[0] * inv_dist, -eye_ray[1] * inv_dist, -eye_ray[2] * inv_dist);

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

    // Dynamic shimmering campfire reflections dancing across mountain creek ripples at night!
    var fire_refl_r: f32 = 0.0;
    var fire_refl_g: f32 = 0.0;
    var fire_refl_b: f32 = 0.0;
    const rip_nx: f32 = normal[0] + wave_u * 2.4;
    const rip_ny: f32 = normal[1] + wave_v * 2.4;
    const rip_nz: f32 = normal[2];
    const rip_inv: f32 = 1.0 / @max(sqrt(rip_nx * rip_nx + rip_ny * rip_ny + rip_nz * rip_nz), 1.0e-5);
    const rn: Vec3 = vec3(rip_nx * rip_inv, rip_ny * rip_inv, rip_nz * rip_inv);
    var li: u32 = 0;
    while (li < 8) : (li += 1) {
        const pr: Vec = io_in.u.fire_pos_rad[li];
        const ci: Vec = io_in.u.fire_col_int[li];
        const rad: f32 = pr[3];
        if (rad > 0.05 and ci[3] > 0.001) {
            const lx: f32 = pr[0] - wp_ao[0];
            const ly: f32 = pr[1] - wp_ao[1];
            const lz: f32 = pr[2] - wp_ao[2];
            const d2: f32 = lx * lx + ly * ly + lz * lz;
            const r2: f32 = rad * rad;
            if (d2 < r2) {
                const l_inv: f32 = 1.0 / @max(sqrt(d2), 0.15);
                const ldx: f32 = lx * l_inv;
                const ldy: f32 = ly * l_inv;
                const ldz: f32 = lz * l_inv;
                const fhx: f32 = ldx + view_dir[0];
                const fhy: f32 = ldy + view_dir[1];
                const fhz: f32 = ldz + view_dir[2];
                const fh_inv: f32 = 1.0 / @max(sqrt(fhx * fhx + fhy * fhy + fhz * fhz), 1.0e-5);
                const f_ndh: f32 = clamp01(@abs(rn[0] * fhx + rn[1] * fhy + rn[2] * fhz) * fh_inv);
                const win: f32 = clamp01(1.0 - d2 / r2);
                const atten: f32 = (win * win) / (1.0 + 0.22 * d2);
                const f_spec: f32 = pow(f_ndh, 36.0) * 1.45 + 0.14;
                const c: f32 = ci[3] * atten * f_spec;
                fire_refl_r += ci[0] * c;
                fire_refl_g += ci[1] * c;
                fire_refl_b += ci[2] * c;
            }
        }
    }

    const sky_light: f32 = clamp01(n_sky[3]);
    const day_bright: f32 = io_in.u.params[2];
    const from_eye: Vec3 = vec3(-view_dir[0], -view_dir[1], -view_dir[2]);
    const fog_factor: f32 = distance_fog.fogAmount(dist, io_in.u.params[0], io_in.u.params[1]);
    const glow: Vec3 = distance_fog.hazeGlow(from_eye, io_in.u.sun_dir, io_in.u.fog_color[3]);

    // Additive scattered light (`src0`) and Beer-Lambert background transmittance (`src1`).
    var add_r: f32 = 0.0;
    var add_g: f32 = 0.0;
    var add_b: f32 = 0.0;
    var trans_r: f32 = 0.70;
    var trans_g: f32 = 0.86;
    var trans_b: f32 = 0.92;

    if (is_water) {
        const ripple_hi: f32 = 0.85 + 0.15 * tex_col[0];
        const refl_r: f32 = io_in.u.fog_color[0] * fresnel * 0.92 + io_in.u.sun_color[0] * spec + fire_refl_r;
        const refl_g: f32 = io_in.u.fog_color[1] * fresnel * 0.95 + io_in.u.sun_color[1] * spec + fire_refl_g;
        const refl_b: f32 = io_in.u.fog_color[2] * fresnel * 1.00 + io_in.u.sun_color[2] * spec + fire_refl_b;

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
        const edge_w: f32 = 0.28 + 0.65 * is_edge;
        const edge_b: f32 = 0.34 + 0.62 * is_edge;
        add_r = tex_col[0] * glass_lit * edge_w + io_in.u.sun_color[0] * spec * 0.5 + fire_refl_r * 0.4;
        add_g = tex_col[1] * glass_lit * (0.30 + 0.65 * is_edge) + io_in.u.sun_color[1] * spec * 0.5 +
            fire_refl_g * 0.4;
        add_b = tex_col[2] * glass_lit * edge_b + io_in.u.sun_color[2] * spec * 0.5 + fire_refl_b * 0.4;

        const pane_pass: f32 = 1.0 - is_edge * 0.88;
        trans_r = 0.68 * pane_pass;
        trans_g = 0.84 * pane_pass;
        trans_b = 0.90 * pane_pass;
    }

    // Distance fog pushes `src0` toward fog_color and `src1` toward 0 (opaque horizon haze).
    add_r = lerp(add_r, io_in.u.fog_color[0] + glow[0], fog_factor);
    add_g = lerp(add_g, io_in.u.fog_color[1] + glow[1], fog_factor);
    add_b = lerp(add_b, io_in.u.fog_color[2] + glow[2], fog_factor);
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
