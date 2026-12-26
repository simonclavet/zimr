//! examples/cubyz/shaders/chunk_transparent_dual_fs.zig - dual-source Beer-Lambert water & glass FS.
//!
//! Computes animated water ripples, Schlick Fresnel sky reflection, crisp solar specular glints,
//! warm flickering campfire water reflections, and multiplicative Beer-Lambert transmittance.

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
const shader_io = @import("chunk_transparent_dual_fs_io.zig");
const shader_externs = @import("chunk_transparent_dual_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

/// What a point of the water mirrors of a fire, a match or a torch. `place` is where it burns and, in w, how far it
/// reaches; `color` is its color and, in w, its strength. Both are 0 where none burns. `ripple` is the way the water
/// looks there, and `view_dir` the way from there to the eye.
fn glintOfFire(
    place: Vec,
    color: Vec,
    world_pos: Vec,
    ripple: Vec3,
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
            const f_ndh: f32 = clamp01(@abs(ripple[0] * fhx + ripple[1] * fhy + ripple[2] * fhz) * fh_inv);
            const win: f32 = clamp01(1.0 - d2 / reach_sq);
            const atten: f32 = (win * win) / (1.0 + 0.22 * d2);
            const strength: f32 = color[3] * atten * (pow(f_ndh, 36.0) * 1.45 + 0.14);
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

    // Half-vector specular sun + silver moonlight glitter road on rippling alpine water and glass.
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
    const spec_pow: f32 = if (is_water) 96.0 else 64.0;
    const sun_up_water: f32 = clamp01((sun_dir[2] + 0.06) * 5.0);
    const spec: f32 = (pow(ndoth, spec_pow) * 1.15 + pow(ndoth, 18.0) * 0.16) * sun_up_water;

    const mhx_raw: f32 = -sun_dir[0] + view_dir[0];
    const mhy_raw: f32 = -sun_dir[1] + view_dir[1];
    const mhz_raw: f32 = -sun_dir[2] + view_dir[2];
    const mh_inv: f32 = 1.0 / @max(sqrt(mhx_raw * mhx_raw + mhy_raw * mhy_raw + mhz_raw * mhz_raw), 1.0e-5);
    const m_ndoth: f32 = clamp01(@abs(rn[0] * mhx_raw + rn[1] * mhy_raw + rn[2] * mhz_raw) * mh_inv);
    const moon_up_water: f32 = clamp01((-sun_dir[2] + 0.04) * 5.0) * clamp01(io_in.u.sun_dir[3] * 3.2);
    const moon_spec: f32 = (pow(m_ndoth, 72.0) * 1.25 + pow(m_ndoth, 14.0) * 0.14) * moon_up_water;

    // Dynamic shimmering campfire reflections dancing across mountain creek ripples at night!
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

    // Additive scattered light (`src0`) and Beer-Lambert background transmittance (`src1`).
    var add_r: f32 = 0.0;
    var add_g: f32 = 0.0;
    var add_b: f32 = 0.0;
    var trans_r: f32 = 0.70;
    var trans_g: f32 = 0.86;
    var trans_b: f32 = 0.92;

    if (is_water) {
        const ripple_hi: f32 = 0.85 + 0.15 * tex_col[0];
        const refl_r: f32 = io_in.u.fog_color[0] * fresnel * 0.92 + io_in.u.sun_color[0] * spec +
            moon_spec * 0.72 + fire_refl_r;
        const refl_g: f32 = io_in.u.fog_color[1] * fresnel * 0.95 + io_in.u.sun_color[1] * spec +
            moon_spec * 0.84 + fire_refl_g;
        const refl_b: f32 = io_in.u.fog_color[2] * fresnel * 1.00 + io_in.u.sun_color[2] * spec +
            moon_spec * 1.12 + fire_refl_b;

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
        add_r = tex_col[0] * glass_lit * edge_w + io_in.u.sun_color[0] * spec * 0.5 +
            moon_spec * 0.3 + fire_refl_r * 0.4;
        add_g = tex_col[1] * glass_lit * (0.30 + 0.65 * is_edge) + io_in.u.sun_color[1] * spec * 0.5 +
            moon_spec * 0.35 + fire_refl_g * 0.4;
        add_b = tex_col[2] * glass_lit * edge_b + io_in.u.sun_color[2] * spec * 0.5 +
            moon_spec * 0.45 + fire_refl_b * 0.4;

        const pane_pass: f32 = 1.0 - is_edge * 0.88;
        trans_r = 0.68 * pane_pass;
        trans_g = 0.84 * pane_pass;
        trans_b = 0.90 * pane_pass;
    }

    // Distance fog and valley mist push `src0` toward fog_color and `src1` toward 0 (opaque horizon haze).
    add_r = lerp(add_r, io_in.u.fog_color[0] + glow[0], fog_factor);
    add_g = lerp(add_g, io_in.u.fog_color[1] + glow[1], fog_factor);
    add_b = lerp(add_b, io_in.u.fog_color[2] + glow[2], fog_factor);
    trans_r = lerp(trans_r, 0.0, fog_factor);
    trans_g = lerp(trans_g, 0.0, fog_factor);
    trans_b = lerp(trans_b, 0.0, fog_factor);

    // Write positive linear surface distance into `hdr_scene_rt.a` (`src0.a + 0 * dst.a`) so 3D god rays stop cleanly
    // at the lake surface and never trigger the negative-alpha sky transmittance mask.
    out.out_color = vec4(@max(add_r, 0.0), @max(add_g, 0.0), @max(add_b, 0.0), clamp(dist, 0.05, 1024.0));
    out.blend_src_1 = vec4(clamp01(trans_r), clamp01(trans_g), clamp01(trans_b), 0.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
