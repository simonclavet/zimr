//! examples/cubyz/shaders/chunk_transparent_dual_fs.zig - dual-source Beer-Lambert water & glass FS.
//!
//! Computes zero-copy 2D toroidal SWE lake ripples + wind capillary micro-ripples, true Beer-Lambert
//! depth absorption, lacy procedural shoreline & wake foam, Schlick Fresnel sky reflection, crisp solar
//! + lunar specular glints, and warm flickering campfire water reflections in a single pass.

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
const water_fx = @import("water_fx.zig");
const water_shade = @import("water_surface_shading.zig");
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
    const sunset_amt: f32 = io_in.u.water_state[1];
    const wetness: f32 = io_in.u.water_state[2];
    const overcast: f32 = io_in.u.water_state[3];

    // Branchless animated UV wave ripple for water surfaces (zero offset for glass panes).
    const wave_u: f32 = sinRad(wp_ao[0] * 1.4 + time_sec * 2.1) * 0.035 * water_mask;
    const wave_v: f32 = sinRad(wp_ao[1] * 1.6 - time_sec * 1.8) * 0.035 * water_mask;
    const world_pos: Vec3 = vec3(wp_ao[0], wp_ao[1], wp_ao[2]);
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

    // Sample texture unconditionally in strictly uniform top-level control flow (before any branch or `and`).
    const tex_col: Vec = io_in.block_atlas(sample_uv, uv_lt[2]);

    const dist: f32 = sqrt(eye_ray[0] * eye_ray[0] + eye_ray[1] * eye_ray[1] + eye_ray[2] * eye_ray[2]);
    const inv_dist: f32 = 1.0 / @max(dist, 1.0e-5);
    const view_dir: Vec3 = vec3(-eye_ray[0] * inv_dist, -eye_ray[1] * inv_dist, -eye_ray[2] * inv_dist);

    // Sample the local 128x128 toroidal 2D shallow-water SSBO branchlessly (storage buffers are uniformity-exempt).
    const w_grid: Vec = io_in.u.water_grid;
    const w_env: Vec = io_in.u.water_env;
    const w_weather: Vec = io_in.u.water_weather;
    const horiz_mask: f32 = water_mask * clamp01((@abs(normal[2]) - 0.5) * 4.0);
    const rel_x: f32 = (wp_ao[0] - w_grid[0]) * 4.0 - 0.5;
    const rel_y: f32 = (wp_ao[1] - w_grid[1]) * 4.0 - 0.5;
    const swe_w: f32 = water_shade.sweWindowWeight(rel_x, rel_y, wp_ao[2], w_env[0], w_env[1]) * horiz_mask;

    const cx: f32 = clamp(rel_x, 0.0, 126.999);
    const cy: f32 = clamp(rel_y, 0.0, 126.999);
    const x0_f: f32 = @floor(cx);
    const y0_f: f32 = @floor(cy);
    const tx: f32 = cx - x0_f;
    const ty: f32 = cy - y0_f;
    const x0: u32 = @trunc(x0_f);
    const y0: u32 = @trunc(y0_f);
    const wrap_x: u32 = @trunc(@max(w_grid[2], 0.0));
    const wrap_y: u32 = @trunc(@max(w_grid[3], 0.0));
    const bx0: u32 = (x0 + wrap_x) & 127;
    const bx1: u32 = (x0 + 1 + wrap_x) & 127;
    const by0: u32 = (y0 + wrap_y) & 127;
    const by1: u32 = (y0 + 1 + wrap_y) & 127;

    const s00: Vec = io_in.water_surface((by0 << 7) | bx0);
    const s10: Vec = io_in.water_surface((by0 << 7) | bx1);
    const s01: Vec = io_in.water_surface((by1 << 7) | bx0);
    const s11: Vec = io_in.water_surface((by1 << 7) | bx1);
    const swe_sample: Vec = lerp(lerp(s00, s10, tx), lerp(s01, s11, tx), ty);
    const swe_dh_dx: f32 = swe_sample[0];
    const swe_dh_dy: f32 = swe_sample[1];
    const swe_depth: f32 = swe_sample[2];
    const swe_foam: f32 = swe_sample[3];

    const is_horiz_water: bool = is_water and @abs(normal[2]) > 0.5;
    const sun_dir: Vec3 = vec3(io_in.u.sun_dir[0], io_in.u.sun_dir[1], io_in.u.sun_dir[2]);

    // Fuse wind-coupled ripple normals (seamless to horizon) with real-time 2D SWE wading, boat, cove,
    // and GPU raindrop crater slopes inside the 32x32 m active lake bubble.
    const far_rain_wet: f32 = wetness * (1.0 - swe_w * 0.85);
    const base_rn: Vec3 = if (is_water)
        water_fx.rippleNormal(world_pos, normal, time_sec, far_rain_wet)
    else
        normal;

    var rip_nx: f32 = base_rn[0];
    var rip_ny: f32 = base_rn[1];
    const rip_nz: f32 = base_rn[2];
    if (is_horiz_water and swe_w > 0.001) {
        const slope_sign: f32 = if (normal[2] >= 0.0) 1.0 else -1.0;
        rip_nx = base_rn[0] - swe_dh_dx * 1.65 * swe_w * slope_sign;
        rip_ny = base_rn[1] - swe_dh_dy * 1.65 * swe_w * slope_sign;
    }
    const rip_inv: f32 = 1.0 / @max(sqrt(rip_nx * rip_nx + rip_ny * rip_ny + rip_nz * rip_nz), 1.0e-5);
    const rn: Vec3 = vec3(rip_nx * rip_inv, rip_ny * rip_inv, rip_nz * rip_inv);

    const ndotv: f32 = clamp01(@abs(rn[0] * view_dir[0] + rn[1] * view_dir[1] + rn[2] * view_dir[2]));
    const fresnel: f32 = 0.05 + 0.90 * pow(1.0 - ndotv, 4.2);

    // Half-vector specular sun + silver moonlight glitter road on rippling alpine water and glass.
    const hx_raw: f32 = sun_dir[0] + view_dir[0];
    const hy_raw: f32 = sun_dir[1] + view_dir[1];
    const hz_raw: f32 = sun_dir[2] + view_dir[2];
    const h_inv: f32 = 1.0 / @max(sqrt(hx_raw * hx_raw + hy_raw * hy_raw + hz_raw * hz_raw), 1.0e-5);
    const ndoth: f32 = clamp01(@abs(rn[0] * hx_raw + rn[1] * hy_raw + rn[2] * hz_raw) * h_inv);
    const spec_pow: f32 = if (is_water) 120.0 else 64.0;
    const sun_up_water: f32 = clamp01((sun_dir[2] + 0.06) * 5.0) * (1.0 - 0.55 * overcast);
    const spec: f32 = (pow(ndoth, spec_pow) * 3.60 + pow(ndoth, 20.0) * 0.26) * sun_up_water;

    const mhx_raw: f32 = -sun_dir[0] + view_dir[0];
    const mhy_raw: f32 = -sun_dir[1] + view_dir[1];
    const mhz_raw: f32 = -sun_dir[2] + view_dir[2];
    const mh_inv: f32 = 1.0 / @max(sqrt(mhx_raw * mhx_raw + mhy_raw * mhy_raw + mhz_raw * mhz_raw), 1.0e-5);
    const m_ndoth: f32 = clamp01(@abs(rn[0] * mhx_raw + rn[1] * mhy_raw + rn[2] * mhz_raw) * mh_inv);
    const moon_up_water: f32 = clamp01((-sun_dir[2] + 0.04) * 5.0) * clamp01(io_in.u.sun_dir[3] * 10.0);
    const moon_spec: f32 = (pow(m_ndoth, 80.0) * 2.20 + pow(m_ndoth, 16.0) * 0.12) * moon_up_water;

    // Dynamic shimmering campfire reflections dancing across mountain lake ripples at night!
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
        // Combine distant shoreline proximity (`wp_ao[3]`) with live voxel column `swe_depth` inside 32x32 m.
        const shore_prox: f32 = if (normal[2] > 0.5) clamp01((1.0 - wp_ao[3]) / 0.58) else 0.0;
        const far_depth: f32 = lerp(@as(f32, 3.6), @as(f32, 0.32), shore_prox);
        const eff_depth: f32 = lerp(far_depth, @max(swe_depth, 0.02), swe_w);
        const beer: Vec3 = water_shade.beerLambertTransmittance(eff_depth);
        const vol_col: Vec3 = water_shade.waterVolumeScatter(eff_depth, sky_light, day_bright, tex_col[0]);

        // Live SWE ripples bend full linear sky, sunset alpenglow, cumulus clouds, pine ridges & Aurora!
        const mirror: Vec3 = water_fx.skyMirrorReflection(
            view_dir,
            rn,
            io_in.u.sun_dir,
            vec3(io_in.u.fog_color[0], io_in.u.fog_color[1], io_in.u.fog_color[2]),
            vec3(io_in.u.sky_ambient[0], io_in.u.sky_ambient[1], io_in.u.sky_ambient[2]),
            day_bright,
            sunset_amt,
            overcast,
            time_sec,
        );

        // Combine distant shoreline foam collar with dynamic SWE wading/boat/cove cellular lacy foam.
        const swe_lace: f32 = if (is_horiz_water)
            water_shade.evaluateLakeFoam(
                wp_ao[0],
                wp_ao[1],
                time_sec,
                w_env[2],
                w_env[3],
                w_weather[0],
                eff_depth,
                swe_foam,
                swe_w,
            )
        else
            0.0;
        const shore_far: f32 = water_fx.shoreFoam(world_pos, shore_prox, time_sec) * (1.0 - swe_w * 0.55);
        const foam: f32 = clamp01(@max(swe_lace, shore_far) + @min(swe_lace, shore_far) * 0.25);

        const edge_refl_mask: f32 = lerp(@as(f32, 1.0), clamp01(eff_depth * 5.0), swe_w) * (1.0 - foam * 0.72);
        const refl_f: f32 = fresnel * edge_refl_mask;

        const refl_r: f32 = mirror[0] * refl_f +
            (io_in.u.sun_color[0] * spec + moon_spec * 0.36 + fire_refl_r) * (1.0 - foam * 0.65);
        const refl_g: f32 = mirror[1] * refl_f +
            (io_in.u.sun_color[1] * spec + moon_spec * 0.56 + fire_refl_g) * (1.0 - foam * 0.65);
        const refl_b: f32 = mirror[2] * refl_f +
            (io_in.u.sun_color[2] * spec + moon_spec * 1.05 + fire_refl_b) * (1.0 - foam * 0.65);

        add_r = vol_col[0] + refl_r;
        add_g = vol_col[1] + refl_g;
        add_b = vol_col[2] + refl_b;

        // True depth-based linear Beer-Lambert transmittance so shallows gleam with pebbles & caustics!
        const one_minus_f: f32 = clamp01(1.0 - refl_f * 0.80);
        trans_r = beer[0] * one_minus_f;
        trans_g = beer[1] * one_minus_f;
        trans_b = beer[2] * one_minus_f;

        if (foam > 0.005) {
            const foam_lit: f32 = (0.30 + 0.70 * sky_light) * (0.14 + 0.86 * day_bright);
            const fm_r: f32 = (io_in.u.sky_ambient[0] * 0.52 + io_in.u.sun_color[0] * 0.56 + 0.015) * foam_lit +
                fire_refl_r * 0.28;
            const fm_g: f32 = (io_in.u.sky_ambient[1] * 0.54 + io_in.u.sun_color[1] * 0.56 + 0.018) * foam_lit +
                fire_refl_g * 0.28;
            const fm_b: f32 = (io_in.u.sky_ambient[2] * 0.58 + io_in.u.sun_color[2] * 0.54 + 0.025) * foam_lit +
                fire_refl_b * 0.28;
            add_r = lerp(add_r, fm_r, foam);
            add_g = lerp(add_g, fm_g, foam);
            add_b = lerp(add_b, fm_b, foam);
            trans_r *= 1.0 - foam * 0.84;
            trans_g *= 1.0 - foam * 0.84;
            trans_b *= 1.0 - foam * 0.84;
        }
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
