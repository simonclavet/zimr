//! examples/cubyz/shaders/menu_background_fs.zig - procedural voxel horizon panorama shader.
//!
//! Renders an orbiting stepped-voxel mountain range, layered clouds, atmospheric horizon fog,
//! sun glow, and twilight stars purely in Zig -> SPIR-V / WGSL so Cubyz's title screen and
//! menus have a rich live backdrop on both native Vulkan and WebGPU with zero external files.

const zm = @import("zm");
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp01 = zm.clamp01;
const floor = zm.floor;
const fract = zm.fract;
const lerp = zm.lerp;
const pow = zm.pow;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const shader_io = @import("menu_background_fs_io.zig");
const shader_externs = @import("menu_background_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

fn smoothstep(edge0: f32, edge1: f32, x: f32) f32 {
    const t: f32 = clamp01((x - edge0) / (edge1 - edge0));
    return t * t * (3.0 - 2.0 * t);
}

fn hash21(p_in: Vec2) f32 {
    const p: Vec2 = vec2(fract(p_in[0] * 123.34), fract(p_in[1] * 456.21));
    const d: f32 = p[0] * (p[0] + 45.32) + p[1] * (p[1] + 45.32);
    return fract((p[0] + d) * (p[1] + d));
}

fn valueNoise1D(x: f32) f32 {
    const i: f32 = floor(x);
    const f: f32 = fract(x);
    const u: f32 = f * f * (3.0 - 2.0 * f);
    const a: f32 = hash21(vec2(i, 1.37));
    const b: f32 = hash21(vec2(i + 1.0, 1.37));
    return lerp(a, b, u);
}

fn voxelRidgeHeight(x: f32, freq: f32, steps: f32, seed_offset: f32) f32 {
    const sx: f32 = x * freq + seed_offset;
    const h0: f32 = valueNoise1D(sx);
    const h1: f32 = valueNoise1D(sx * 2.13 + 7.1) * 0.5;
    const h2: f32 = valueNoise1D(sx * 4.41 + 19.3) * 0.25;
    const combined: f32 = (h0 + h1 + h2) / 1.75;
    // Quantize vertically into discrete voxel terraces for a crisp blocky silhouette.
    return floor(combined * steps) / steps;
}

fn mixVec3(a: Vec3, b: Vec3, t: f32) Vec3 {
    return vec3(lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t));
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const uv: Vec2 = io_in.frag_tex_coord;
    const aspect: f32 = io_in.u.resolution[0] / @max(io_in.u.resolution[1], 1.0);
    const time: f32 = io_in.u.time_sec;

    // `trivial_vs` emits uv.y = 0 at the bottom horizon and uv.y = 1 at the top zenith.
    const sy: f32 = clamp01(uv[1] - io_in.u.parallax_y * 0.03);
    const sx: f32 = (uv[0] - 0.5) * aspect + io_in.u.parallax_x * 0.04;

    // Day/dusk sky palette driven by `day_phase`.
    const sun_angle: f32 = io_in.u.day_phase * 6.2831853 + time * 0.012;
    const sun_height: f32 = @sin(sun_angle);
    const day_factor: f32 = smoothstep(-0.22, 0.35, sun_height);
    const dusk_factor: f32 = smoothstep(-0.35, 0.05, sun_height) * (1.0 - smoothstep(0.05, 0.45, sun_height));

    const night_zenith: Vec3 = vec3(0.03, 0.05, 0.11);
    const night_horizon: Vec3 = vec3(0.08, 0.11, 0.19);
    const day_zenith: Vec3 = vec3(0.16, 0.36, 0.66);
    const day_horizon: Vec3 = vec3(0.56, 0.74, 0.88);
    const dusk_horizon: Vec3 = vec3(0.92, 0.46, 0.25);

    const zenith_col: Vec3 = mixVec3(night_zenith, day_zenith, day_factor);
    const base_horizon: Vec3 = mixVec3(night_horizon, day_horizon, day_factor);
    const horizon_col: Vec3 = mixVec3(base_horizon, dusk_horizon, dusk_factor * 0.72);

    const sky_t: f32 = pow(clamp01(sy), 0.65);
    var color: Vec3 = mixVec3(horizon_col, zenith_col, sky_t);

    // Subtle sun disc + atmospheric halo.
    const sun_pos: Vec2 = vec2(@cos(sun_angle) * 0.55, 0.46 + sun_height * 0.36);
    const dx_sun: f32 = sx - sun_pos[0];
    const dy_sun: f32 = sy - sun_pos[1];
    const sun_dist: f32 = @sqrt(dx_sun * dx_sun + dy_sun * dy_sun);
    const sun_glow: f32 = pow(clamp01(1.0 - sun_dist * 1.45), 4.0) * (0.32 + 0.45 * dusk_factor);
    const sun_disc: f32 = 1.0 - smoothstep(0.045, 0.062, sun_dist);
    const sun_tint: Vec3 = mixVec3(vec3(1.0, 0.68, 0.38), vec3(1.0, 0.96, 0.84), day_factor);
    color = color + sun_tint * vec3(sun_glow + sun_disc * 0.85, sun_glow + sun_disc * 0.85, sun_glow + sun_disc * 0.85);

    // Twinkling pixel stars when night approaches.
    const night_amount: f32 = 1.0 - day_factor;
    if (night_amount > 0.05 and sy > 0.35) {
        const star_cell: Vec2 = vec2(floor((sx + time * 0.004) * 58.0), floor(sy * 58.0));
        const star_rnd: f32 = hash21(star_cell);
        if (star_rnd > 0.986) {
            const twinkle: f32 = 0.55 + 0.45 * @sin(time * 2.8 + star_rnd * 90.0);
            const star_lum: f32 = twinkle * night_amount * smoothstep(0.35, 0.62, sy);
            color = color + vec3(star_lum, star_lum * 0.96, star_lum * 1.08);
        }
    }

    // Layered blocky voxel clouds drifting across upper sky.
    const cloud_y: f32 = sy - 0.68;
    if (cloud_y > -0.14 and cloud_y < 0.22) {
        const cloud_u: f32 = floor((sx + time * 0.018) * 14.0);
        const cloud_v: f32 = floor(sy * 28.0);
        const cloud_n: f32 = hash21(vec2(cloud_u * 0.5, cloud_v));
        const band_mask: f32 = smoothstep(-0.14, -0.02, cloud_y) * (1.0 - smoothstep(0.08, 0.22, cloud_y));
        if (cloud_n > 0.64 and band_mask > 0.2) {
            const cloud_col: Vec3 = mixVec3(vec3(0.24, 0.28, 0.38), vec3(0.95, 0.95, 0.97), day_factor);
            const cloud_lit: Vec3 = mixVec3(cloud_col, vec3(0.98, 0.72, 0.54), dusk_factor * 0.55);
            color = mixVec3(color, cloud_lit, 0.46 * band_mask);
        }
    }

    // Three parallax stepped-voxel mountain layers (distant peaks, mid forest ridge, foreground cliffs).
    const far_x: f32 = floor((sx + time * 0.010) * 26.0) / 26.0;
    const far_h: f32 = 0.24 + voxelRidgeHeight(far_x, 2.2, 16.0, 1.7) * 0.34;
    if (sy < far_h) {
        const far_base: Vec3 = mixVec3(vec3(0.08, 0.11, 0.18), vec3(0.30, 0.42, 0.56), day_factor);
        const snow_cap: f32 = smoothstep(0.47, 0.52, sy);
        const snow_col: Vec3 = mixVec3(vec3(0.32, 0.38, 0.48), vec3(0.88, 0.92, 0.96), day_factor);
        const peak_col: Vec3 = mixVec3(far_base, snow_col, snow_cap * 0.8);
        color = mixVec3(peak_col, horizon_col, 0.35);
    }

    const mid_x: f32 = floor((sx + time * 0.022) * 34.0) / 34.0;
    const mid_h: f32 = 0.14 + voxelRidgeHeight(mid_x, 3.1, 14.0, 11.4) * 0.28;
    if (sy < mid_h) {
        const is_grass_top: bool = (mid_h - sy) < 0.022;
        const grass_col: Vec3 = mixVec3(vec3(0.08, 0.16, 0.11), vec3(0.24, 0.48, 0.26), day_factor);
        const rock_col: Vec3 = mixVec3(vec3(0.09, 0.10, 0.13), vec3(0.26, 0.30, 0.35), day_factor);
        const mid_col: Vec3 = if (is_grass_top) grass_col else rock_col;
        color = mixVec3(mid_col, horizon_col, 0.18);
    }

    const near_x: f32 = floor((sx + time * 0.040) * 42.0) / 42.0;
    const near_h: f32 = 0.06 + voxelRidgeHeight(near_x, 4.3, 12.0, 29.2) * 0.20;
    if (sy < near_h) {
        const depth_below: f32 = near_h - sy;
        const grass_top: Vec3 = mixVec3(vec3(0.06, 0.14, 0.08), vec3(0.22, 0.46, 0.20), day_factor);
        const dirt_col: Vec3 = mixVec3(vec3(0.09, 0.07, 0.06), vec3(0.32, 0.23, 0.16), day_factor);
        const stone_col: Vec3 = mixVec3(vec3(0.07, 0.08, 0.10), vec3(0.22, 0.24, 0.27), day_factor);
        const block_shade: f32 = 0.88 + 0.12 * hash21(vec2(near_x * 42.0, floor(sy * 42.0)));
        const raw_near: Vec3 = if (depth_below < 0.018)
            grass_top
        else if (depth_below < 0.055)
            dirt_col
        else
            stone_col;
        color = raw_near * vec3(block_shade, block_shade, block_shade);
    }

    // Subtle vignette + modal backdrop dim so UI panels always read effortlessly.
    const vx: f32 = uv[0] - 0.5;
    const vy: f32 = uv[1] - 0.5;
    const vig: f32 = 1.0 - clamp01((vx * vx + vy * vy) * 0.68);
    const keep_light: f32 = (1.0 - clamp01(io_in.u.dim_amount)) * (0.78 + 0.22 * vig);
    color = color * vec3(keep_light, keep_light, keep_light);

    out.out_color = vec4(clamp01(color[0]), clamp01(color[1]), clamp01(color[2]), 1.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
