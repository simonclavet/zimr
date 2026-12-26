//! examples/cubyz/shaders/chunk_transparent_alpha_fs.zig - single-source alpha water & glass fallback.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp = zm.clamp;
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
const shader_io = @import("chunk_transparent_alpha_fs_io.zig");
const shader_externs = @import("chunk_transparent_alpha_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

/// What a point of the water mirrors of a fire, a match or a torch. `place` is where it burns and, in w, how far it
/// reaches; `color` is its color and, in w, its strength. Both are 0 where none burns. `view_dir` is the way from the
/// point to the eye.
fn glintOfFire(
    place: Vec,
    color: Vec,
    world_pos: Vec,
    normal: Vec3,
    view_dir: Vec3,
) Vec3 {
    var glint: Vec3 = vec3(0.0, 0.0, 0.0);
    const reach_m: f32 = place[3];
    if (reach_m > 0.05 and color[3] > 0.001) {
        const lx: f32 = place[0] - world_pos[0];
        const ly: f32 = place[1] - world_pos[1];
        const lz: f32 = place[2] - world_pos[2];
        const d2: f32 = lx * lx + ly * ly + lz * lz;
        const reach_sq: f32 = reach_m * reach_m;
        if (d2 < reach_sq) {
            const inv_d: f32 = 1.0 / @max(sqrt(d2), 0.15);
            const fhx: f32 = lx * inv_d + view_dir[0];
            const fhy: f32 = ly * inv_d + view_dir[1];
            const fhz: f32 = lz * inv_d + view_dir[2];
            const fh_inv: f32 = 1.0 / @max(sqrt(fhx * fhx + fhy * fhy + fhz * fhz), 1.0e-5);
            const f_ndh: f32 = clamp01(@abs(normal[0] * fhx + normal[1] * fhy + normal[2] * fhz) * fh_inv);
            const win: f32 = clamp01(1.0 - d2 / reach_sq);
            const atten: f32 = (win * win) / (1.0 + 0.22 * d2);
            const strength: f32 = color[3] * atten * (pow(f_ndh, 32.0) * 1.35 + 0.14);
            glint = vec3(color[0] * strength, color[1] * strength, color[2] * strength);
        }
    }
    return glint;
}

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

    const tex_col: Vec = io_in.block_atlas(sample_uv, uv_lt[2]);

    const dist: f32 = sqrt(eye_ray[0] * eye_ray[0] + eye_ray[1] * eye_ray[1] + eye_ray[2] * eye_ray[2]);
    const inv_dist: f32 = 1.0 / @max(dist, 1.0e-5);
    const view_dir: Vec3 = vec3(-eye_ray[0] * inv_dist, -eye_ray[1] * inv_dist, -eye_ray[2] * inv_dist);
    const sun_dir: Vec3 = vec3(io_in.u.sun_dir[0], io_in.u.sun_dir[1], io_in.u.sun_dir[2]);

    const ndotv: f32 = clamp01(@abs(normal[0] * view_dir[0] + normal[1] * view_dir[1] + normal[2] * view_dir[2]));
    const fresnel: f32 = 0.08 + 0.72 * pow(1.0 - ndotv, 4.0);
    const rip_nx: f32 = normal[0] + wave_u * 2.4;
    const rip_ny: f32 = normal[1] + wave_v * 2.4;
    const rip_nz: f32 = normal[2];
    const rip_inv: f32 = 1.0 / @max(sqrt(rip_nx * rip_nx + rip_ny * rip_ny + rip_nz * rip_nz), 1.0e-5);
    const rn: Vec3 = vec3(rip_nx * rip_inv, rip_ny * rip_inv, rip_nz * rip_inv);

    const hx_raw: f32 = sun_dir[0] + view_dir[0];
    const hy_raw: f32 = sun_dir[1] + view_dir[1];
    const hz_raw: f32 = sun_dir[2] + view_dir[2];
    const h_inv: f32 = 1.0 / @max(sqrt(hx_raw * hx_raw + hy_raw * hy_raw + hz_raw * hz_raw), 1.0e-5);
    const ndoth: f32 = clamp01(@abs(rn[0] * hx_raw + rn[1] * hy_raw + rn[2] * hz_raw) * h_inv);
    const sun_up_water: f32 = clamp01((sun_dir[2] + 0.06) * 5.0);
    const spec: f32 = (pow(ndoth, 80.0) * 1.15 + pow(ndoth, 18.0) * 0.16) * sun_up_water;

    const mhx_raw: f32 = -sun_dir[0] + view_dir[0];
    const mhy_raw: f32 = -sun_dir[1] + view_dir[1];
    const mhz_raw: f32 = -sun_dir[2] + view_dir[2];
    const mh_inv: f32 = 1.0 / @max(sqrt(mhx_raw * mhx_raw + mhy_raw * mhy_raw + mhz_raw * mhz_raw), 1.0e-5);
    const m_ndoth: f32 = clamp01(@abs(rn[0] * mhx_raw + rn[1] * mhy_raw + rn[2] * mhz_raw) * mh_inv);
    const moon_up_water: f32 = clamp01((-sun_dir[2] + 0.04) * 5.0) * clamp01(io_in.u.sun_dir[3] * 3.2);
    const moon_spec: f32 = (pow(m_ndoth, 64.0) * 1.25 + pow(m_ndoth, 14.0) * 0.14) * moon_up_water;

    var fire_refl_r: f32 = 0.0;
    var fire_refl_g: f32 = 0.0;
    var fire_refl_b: f32 = 0.0;
    // Each by a number known when the shader is built, as on the land (`chunk_opaque_fs.zig`).
    inline for (0..8) |fire_index| {
        const glint: Vec3 = glintOfFire(
            io_in.u.fire_pos_rad[fire_index],
            io_in.u.fire_col_int[fire_index],
            wp_ao,
            rn,
            view_dir,
        );
        fire_refl_r += glint[0];
        fire_refl_g += glint[1];
        fire_refl_b += glint[2];
    }

    const sky_light: f32 = clamp01(n_sky[3]);
    const day_bright: f32 = io_in.u.params[2];
    const from_eye: Vec3 = vec3(-view_dir[0], -view_dir[1], -view_dir[2]);
    const mist_base_z: f32 = io_in.u.sky_ambient[3];
    const fog_factor: f32 = distance_fog.combinedFog(
        dist,
        io_in.u.params[0],
        io_in.u.params[1],
        io_in.u.camera_pos[2] - mist_base_z,
        wp_ao[2] - mist_base_z,
        io_in.u.sun_color[3],
        io_in.u.camera_pos[3],
        (io_in.u.camera_pos[0] + wp_ao[0]) * 0.5,
        (io_in.u.camera_pos[1] + wp_ao[1]) * 0.5,
        time_sec,
    );
    const glow: Vec3 = distance_fog.hazeGlow(from_eye, io_in.u.sun_dir, io_in.u.fog_color[3]);

    var r: f32 = 0.0;
    var g: f32 = 0.0;
    var b: f32 = 0.0;
    var alpha: f32 = 0.55;

    if (is_water) {
        const lit: f32 = (0.35 + 0.65 * sky_light) * day_bright * (0.85 + 0.15 * tex_col[0]);
        r = lerp(0.10 * lit, io_in.u.fog_color[0], fresnel) + io_in.u.sun_color[0] * spec +
            moon_spec * 0.72 + fire_refl_r;
        g = lerp(0.42 * lit, io_in.u.fog_color[1], fresnel) + io_in.u.sun_color[1] * spec +
            moon_spec * 0.84 + fire_refl_g;
        b = lerp(0.68 * lit, io_in.u.fog_color[2], fresnel) + io_in.u.sun_color[2] * spec +
            moon_spec * 1.12 + fire_refl_b;
        alpha = clamp01(0.58 + fresnel * 0.34);
    } else {
        const lit: f32 = (0.45 + 0.55 * sky_light) * day_bright;
        r = tex_col[0] * lit + io_in.u.sun_color[0] * spec * 0.4 + moon_spec * 0.3 + fire_refl_r * 0.4;
        g = tex_col[1] * lit + io_in.u.sun_color[1] * spec * 0.4 + moon_spec * 0.35 + fire_refl_g * 0.4;
        b = tex_col[2] * lit + io_in.u.sun_color[2] * spec * 0.4 + moon_spec * 0.45 + fire_refl_b * 0.4;
        alpha = clamp01(tex_col[3]);
    }

    r = lerp(r, io_in.u.fog_color[0] + glow[0], fog_factor);
    g = lerp(g, io_in.u.fog_color[1] + glow[1], fog_factor);
    b = lerp(b, io_in.u.fog_color[2] + glow[2], fog_factor);
    alpha = lerp(alpha, 1.0, fog_factor);

    out.out_color = vec4(clamp(r, 0.0, 8.0), clamp(g, 0.0, 8.0), clamp(b, 0.0, 8.0), clamp01(alpha));
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
