//! examples/cubyz/shaders/stream_smooth_comp_fs.zig - Desktop Rich SSFR linear-HDR glossy liquid composite FS.
//!
//! Reconstructs smooth world-space liquid normals from narrow-range filtered eye-depth using minimum-jump
//! one-sided finite differences (eliminating dark cliff silhouette halos), then shades full linear Rec.709
//! `water_fx.skyMirrorReflection` (clouds, sunset alpenglow, pine ridges, Aurora), sharp solar/lunar glints,
//! physical Beer-Lambert optical thickness absorption, lacy cellular whitewater foam, campfire warmth,
//! and OFT valley mist/distance fog -- composited premultiplied directly into `hdr_scene_rt` before HDR Bloom!

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const exp = zm.exp;
const lerp = zm.lerp;
const pow = zm.pow;
const smoothStep = zm.smoothStep;
const sqrt = zm.sqrt;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const distance_fog = @import("distance_fog.zig");
const water_fx = @import("water_fx.zig");
const water_shade = @import("water_surface_shading.zig");
const shader_io = @import("stream_smooth_comp_fs_io.zig");
const shader_externs = @import("stream_smooth_comp_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

fn viewPosFromUvDepth(uv: Vec2, eye_z: f32, tan_hfov: f32, aspect: f32) Vec3 {
    const ndc_x: f32 = uv[0] * 2.0 - 1.0;
    const ndc_y: f32 = 1.0 - uv[1] * 2.0;
    return vec3(ndc_x * aspect * tan_hfov * eye_z, ndc_y * tan_hfov * eye_z, eye_z);
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const uv: Vec2 = io_in.v_uv;
    const du: f32 = io_in.u.proj_texel[0];
    const dv: f32 = io_in.u.proj_texel[1];
    const tan_hfov: f32 = io_in.u.proj_texel[2];
    const aspect: f32 = io_in.u.proj_texel[3];

    // Sample depth cross + accumulated thickness unconditionally in uniform top-level control flow.
    const c_d: Vec = io_in.smooth_depth(uv);
    const px_d: Vec = io_in.smooth_depth(vec2(uv[0] + du, uv[1]));
    const nx_d: Vec = io_in.smooth_depth(vec2(uv[0] - du, uv[1]));
    const py_d: Vec = io_in.smooth_depth(vec2(uv[0], uv[1] - dv));
    const ny_d: Vec = io_in.smooth_depth(vec2(uv[0], uv[1] + dv));
    const thick_s: Vec = io_in.fluid_thick(uv);

    if (c_d[3] < 0.5 or io_in.u.eye_alpha[3] <= 0.01) {
        out.out_color = vec4(0.0, 0.0, 0.0, 0.0);
        return out;
    }

    const eye_z: f32 = @max(c_d[0], 0.05);
    const p_c: Vec3 = viewPosFromUvDepth(uv, eye_z, tan_hfov, aspect);

    // Minimum-jump one-sided finite differences keep waterfall cliff silhouettes razor-clean.
    const has_px: bool = px_d[3] > 0.5;
    const has_nx: bool = nx_d[3] > 0.5;
    const has_py: bool = py_d[3] > 0.5;
    const has_ny: bool = ny_d[3] > 0.5;

    var dpdx: Vec3 = vec3(2.0 * du * aspect * tan_hfov * eye_z, 0.0, 0.0);
    if (has_px and has_nx) {
        const dz_p: f32 = @abs(px_d[0] - eye_z);
        const dz_n: f32 = @abs(eye_z - nx_d[0]);
        if (dz_p <= dz_n) {
            const p_r: Vec3 = viewPosFromUvDepth(vec2(uv[0] + du, uv[1]), px_d[0], tan_hfov, aspect);
            dpdx = vec3(p_r[0] - p_c[0], p_r[1] - p_c[1], p_r[2] - p_c[2]);
        } else {
            const p_l: Vec3 = viewPosFromUvDepth(vec2(uv[0] - du, uv[1]), nx_d[0], tan_hfov, aspect);
            dpdx = vec3(p_c[0] - p_l[0], p_c[1] - p_l[1], p_c[2] - p_l[2]);
        }
    } else if (has_px) {
        const p_r: Vec3 = viewPosFromUvDepth(vec2(uv[0] + du, uv[1]), px_d[0], tan_hfov, aspect);
        dpdx = vec3(p_r[0] - p_c[0], p_r[1] - p_c[1], p_r[2] - p_c[2]);
    } else if (has_nx) {
        const p_l: Vec3 = viewPosFromUvDepth(vec2(uv[0] - du, uv[1]), nx_d[0], tan_hfov, aspect);
        dpdx = vec3(p_c[0] - p_l[0], p_c[1] - p_l[1], p_c[2] - p_l[2]);
    }

    var dpdy: Vec3 = vec3(0.0, 2.0 * dv * tan_hfov * eye_z, 0.0);
    if (has_py and has_ny) {
        const dz_u: f32 = @abs(py_d[0] - eye_z);
        const dz_b: f32 = @abs(eye_z - ny_d[0]);
        if (dz_u <= dz_b) {
            const p_u: Vec3 = viewPosFromUvDepth(vec2(uv[0], uv[1] - dv), py_d[0], tan_hfov, aspect);
            dpdy = vec3(p_u[0] - p_c[0], p_u[1] - p_c[1], p_u[2] - p_c[2]);
        } else {
            const p_b: Vec3 = viewPosFromUvDepth(vec2(uv[0], uv[1] + dv), ny_d[0], tan_hfov, aspect);
            dpdy = vec3(p_c[0] - p_b[0], p_c[1] - p_b[1], p_c[2] - p_b[2]);
        }
    } else if (has_py) {
        const p_u: Vec3 = viewPosFromUvDepth(vec2(uv[0], uv[1] - dv), py_d[0], tan_hfov, aspect);
        dpdy = vec3(p_u[0] - p_c[0], p_u[1] - p_c[1], p_u[2] - p_c[2]);
    } else if (has_ny) {
        const p_b: Vec3 = viewPosFromUvDepth(vec2(uv[0], uv[1] + dv), ny_d[0], tan_hfov, aspect);
        dpdy = vec3(p_c[0] - p_b[0], p_c[1] - p_b[1], p_c[2] - p_b[2]);
    }

    // Clamp sharp droplet-boundary Z jumps before cross product so overlapping spheres form one glossy sheet
    // with zero dark crescent creases while keeping crisp liquid ripples for sky reflections & solar glints.
    const max_dz_x: f32 = @max(@abs(dpdx[0]) * 1.45, 0.002);
    const max_dz_y: f32 = @max(@abs(dpdy[1]) * 1.45, 0.002);
    dpdx[2] = clamp(dpdx[2], -max_dz_x, max_dz_x);
    dpdy[2] = clamp(dpdy[2], -max_dz_y, max_dz_y);

    // View-space outward surface normal (`cross(dpdy, dpdx)` points `-Z` toward camera).
    const nv_x: f32 = dpdy[1] * dpdx[2] - dpdy[2] * dpdx[1];
    const nv_y: f32 = dpdy[2] * dpdx[0] - dpdy[0] * dpdx[2];
    const nv_z: f32 = dpdy[0] * dpdx[1] - dpdy[1] * dpdx[0];
    const nv_inv: f32 = 1.0 / @max(sqrt(nv_x * nv_x + nv_y * nv_y + nv_z * nv_z), 1.0e-6);
    var n_vx: f32 = nv_x * nv_inv;
    var n_vy: f32 = nv_y * nv_inv;
    var n_vz: f32 = nv_z * nv_inv;
    if (n_vz > 0.0) {
        n_vx = -n_vx;
        n_vy = -n_vy;
        n_vz = -n_vz;
    }

    const cam_r: Vec = io_in.u.cam_right_time;
    const cam_u: Vec = io_in.u.cam_up_sunset;
    const cam_f: Vec = io_in.u.cam_fwd_overcast;
    const time_sec: f32 = cam_r[3];
    const sunset_amt: f32 = cam_u[3];
    const overcast: f32 = cam_f[3];

    // Reconstruct floating-origin-local world position and world-space smooth surface normal.
    const world_pos: Vec3 = vec3(
        io_in.u.eye_alpha[0] + cam_r[0] * p_c[0] + cam_u[0] * p_c[1] + cam_f[0] * p_c[2],
        io_in.u.eye_alpha[1] + cam_r[1] * p_c[0] + cam_u[1] * p_c[1] + cam_f[1] * p_c[2],
        io_in.u.eye_alpha[2] + cam_r[2] * p_c[0] + cam_u[2] * p_c[1] + cam_f[2] * p_c[2],
    );
    const nw_raw_x: f32 = cam_r[0] * n_vx + cam_u[0] * n_vy + cam_f[0] * n_vz;
    const nw_raw_y: f32 = cam_r[1] * n_vx + cam_u[1] * n_vy + cam_f[1] * n_vz;
    const nw_raw_z: f32 = cam_r[2] * n_vx + cam_u[2] * n_vy + cam_f[2] * n_vz;
    const nw_inv: f32 = 1.0 / @max(sqrt(nw_raw_x * nw_raw_x + nw_raw_y * nw_raw_y + nw_raw_z * nw_raw_z), 1.0e-5);
    const nw: Vec3 = vec3(nw_raw_x * nw_inv, nw_raw_y * nw_inv, nw_raw_z * nw_inv);

    const eye_ray: Vec3 = vec3(
        world_pos[0] - io_in.u.eye_alpha[0],
        world_pos[1] - io_in.u.eye_alpha[1],
        world_pos[2] - io_in.u.eye_alpha[2],
    );
    const dist: f32 = sqrt(eye_ray[0] * eye_ray[0] + eye_ray[1] * eye_ray[1] + eye_ray[2] * eye_ray[2]);
    const inv_dist: f32 = 1.0 / @max(dist, 1.0e-4);
    const from_eye: Vec3 = vec3(eye_ray[0] * inv_dist, eye_ray[1] * inv_dist, eye_ray[2] * inv_dist);
    const view_dir: Vec3 = vec3(-from_eye[0], -from_eye[1], -from_eye[2]);

    // Optical thickness + weight-normalized lacy cellular whitewater so glassy alpine water shines through!
    const thick_m: f32 = clamp(thick_s[0] * 0.55, 0.08, 3.6);
    const avg_foam: f32 = clamp01(thick_s[1] / @max(thick_s[3], 0.45));
    const foam_raw: f32 = clamp01(c_d[1] * 0.48 + avg_foam * 0.36);
    const lace_web: f32 = water_shade.lacyFoamWeb(
        world_pos[0] * 1.45 + world_pos[2] * 0.85,
        world_pos[1] * 1.45 - time_sec * 2.8,
        time_sec * 0.65,
        0.0,
        1.0,
    );
    const foam_thresh: f32 = 0.94 - foam_raw * 0.62;
    const lace_hit: f32 = smoothStep(foam_thresh - 0.16, foam_thresh + 0.18, lace_web);
    const foam: f32 = clamp01(
        lace_hit * smoothStep(0.14, 0.48, foam_raw) * 0.68 + smoothStep(0.74, 0.98, foam_raw) * 0.24,
    );

    // Physical Beer-Lambert volumetric scatter & transmission driven by accumulated optical thickness.
    const day_bright: f32 = io_in.u.sun_dir_day[3];
    const beer: Vec3 = water_shade.beerLambertTransmittance(thick_m * 0.95);
    const deep_w: f32 = 1.0 - exp(-thick_m * 0.92);
    const shallow_t: f32 = clamp01(1.0 - thick_m * 0.42);
    const sun_dir: Vec3 = vec3(io_in.u.sun_dir_day[0], io_in.u.sun_dir_day[1], io_in.u.sun_dir_day[2]);
    const ndotl: f32 = clamp01(0.55 * (nw[0] * sun_dir[0] + nw[1] * sun_dir[1] + nw[2] * sun_dir[2]) + 0.45);
    const sss: f32 = (1.0 - foam * 0.65) * clamp01(1.0 - thick_m * 0.28) * day_bright * 0.42;

    const lit_base: f32 = (0.28 + 0.62 * ndotl) * (0.15 + 0.85 * day_bright);
    const vol_r: f32 = (lerp(@as(f32, 0.005), @as(f32, 0.028), shallow_t) * lit_base + 0.006 * sss) * deep_w;
    const vol_g: f32 = (lerp(@as(f32, 0.068), @as(f32, 0.255), shallow_t) * lit_base + 0.088 * sss) * deep_w;
    const vol_b: f32 = (lerp(@as(f32, 0.185), @as(f32, 0.315), shallow_t) * lit_base + 0.125 * sss) * deep_w;

    // Full linear Rec.709 Fresnel sky, sunset alpenglow, clouds & Aurora mirror reflection on smooth sheet!
    const ndotv: f32 = clamp01(@abs(nw[0] * view_dir[0] + nw[1] * view_dir[1] + nw[2] * view_dir[2]));
    const fresnel: f32 = (0.10 + 0.84 * pow(1.0 - ndotv, 3.2)) * (1.0 - foam * 0.65);
    const mirror: Vec3 = water_fx.skyMirrorReflection(
        view_dir,
        nw,
        io_in.u.sun_dir_day,
        vec3(io_in.u.fog_color_glow[0], io_in.u.fog_color_glow[1], io_in.u.fog_color_glow[2]),
        vec3(io_in.u.sky_moon[0], io_in.u.sky_moon[1], io_in.u.sky_moon[2]),
        day_bright,
        sunset_amt,
        overcast,
        time_sec,
    );

    // Sharp glossy solar/lunar specular glints over the smoothed liquid curtain.
    const hx: f32 = sun_dir[0] + view_dir[0];
    const hy: f32 = sun_dir[1] + view_dir[1];
    const hz: f32 = sun_dir[2] + view_dir[2];
    const h_inv: f32 = 1.0 / @max(sqrt(hx * hx + hy * hy + hz * hz), 1.0e-5);
    const ndoth: f32 = clamp01(@abs(nw[0] * hx + nw[1] * hy + nw[2] * hz) * h_inv);
    const spec_pow: f32 = 112.0;
    const spec: f32 = (pow(ndoth, spec_pow) * 3.60 + pow(ndoth, 20.0) * 0.24) *
        io_in.u.sun_color_spec[3] * (1.0 - 0.55 * overcast) * (1.0 - foam * 0.60);

    // Linear Rec.709 whitewater foam lighting matched to `chunk_transparent_dual_fs.zig`.
    const foam_lit: f32 = (0.48 + 0.52 * ndotl) * (0.14 + 0.86 * day_bright);
    const fm_r: f32 = (io_in.u.sky_moon[0] * 0.50 + io_in.u.sun_color_spec[0] * 0.52 + 0.014) * foam_lit;
    const fm_g: f32 = (io_in.u.sky_moon[1] * 0.52 + io_in.u.sun_color_spec[1] * 0.52 + 0.017) * foam_lit;
    const fm_b: f32 = (io_in.u.sky_moon[2] * 0.56 + io_in.u.sun_color_spec[2] * 0.50 + 0.024) * foam_lit;

    const fire_warm: f32 = clamp(thick_s[2], 0.0, 2.5);
    var col_r: f32 = lerp(vol_r + mirror[0] * fresnel, fm_r, foam) +
        io_in.u.sun_color_spec[0] * spec + fire_warm * 1.15;
    var col_g: f32 = lerp(vol_g + mirror[1] * fresnel, fm_g, foam) +
        io_in.u.sun_color_spec[1] * spec + fire_warm * 0.52;
    var col_b: f32 = lerp(vol_b + mirror[2] * fresnel, fm_b, foam) +
        io_in.u.sun_color_spec[2] * spec + fire_warm * 0.14;

    // Blend seamlessly into OFT shared valley mist and distance fog.
    const hit_rel_z: f32 = world_pos[2] - io_in.u.mist_info[1];
    const fog_amt: f32 = distance_fog.combinedFog(
        dist,
        io_in.u.fog_params[0],
        io_in.u.fog_params[1],
        io_in.u.mist_info[0],
        hit_rel_z,
        io_in.u.fog_params[2],
        io_in.u.fog_params[3],
        world_pos[0] + io_in.u.mist_info[2],
        world_pos[1] + io_in.u.mist_info[3],
        time_sec,
    );
    const glow: Vec3 = distance_fog.hazeGlow(from_eye, io_in.u.sun_dir_day, io_in.u.fog_color_glow[3]);
    col_r = clamp(lerp(col_r, io_in.u.fog_color_glow[0] + glow[0], fog_amt), 0.0, 12.0);
    col_g = clamp(lerp(col_g, io_in.u.fog_color_glow[1] + glow[1], fog_amt), 0.0, 12.0);
    col_b = clamp(lerp(col_b, io_in.u.fog_color_glow[2] + glow[2], fog_amt), 0.0, 12.0);

    // Physical glassy opacity from Beer-Lambert absorption + Fresnel reflection + lacy foam, feathered smoothly.
    const avg_trans: f32 = (beer[0] * 0.30 + beer[1] * 0.45 + beer[2] * 0.25) * clamp01(1.0 - fresnel * 0.72);
    const edge_feather: f32 = smoothStep(0.10, 0.78, thick_s[3]);
    const base_cover: f32 = clamp01(lerp(clamp01(1.0 - avg_trans * 0.85), 0.90, foam));
    const cover: f32 = clamp01(base_cover * edge_feather * io_in.u.eye_alpha[3]);

    out.out_color = vec4(col_r * cover, col_g * cover, col_b * cover, cover);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
