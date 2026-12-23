//! examples/cubyz/shaders/sky_dome_fs.zig - atmospheric 3D sky, sun, silver moon, Milky Way, stars, and clouds.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp01 = zm.clamp01;
const exp = zm.exp;
const floor = zm.floor;
const fract = zm.fract;
const lerp = zm.lerp;
const pow = zm.pow;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const distance_fog = @import("distance_fog.zig");
const shader_io = @import("sky_dome_fs_io.zig");
const shader_externs = @import("sky_dome_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

fn hash21(p_in: Vec2) f32 {
    const p: Vec2 = vec2(fract(p_in[0] * 127.1), fract(p_in[1] * 311.7));
    const d: f32 = p[0] * (p[0] + 19.19) + p[1] * (p[1] + 19.19);
    return fract((p[0] + d) * (p[1] + d));
}

/// Smooth 2D value noise for the alpine Milky Way galactic dust lanes.
fn valueNoise2D(p: Vec2) f32 {
    const i: Vec2 = vec2(floor(p[0]), floor(p[1]));
    const f: Vec2 = vec2(p[0] - i[0], p[1] - i[1]);
    const ux: f32 = f[0] * f[0] * (3.0 - 2.0 * f[0]);
    const uy: f32 = f[1] * f[1] * (3.0 - 2.0 * f[1]);
    const a: f32 = hash21(i);
    const b: f32 = hash21(vec2(i[0] + 1.0, i[1]));
    const c: f32 = hash21(vec2(i[0], i[1] + 1.0));
    const d: f32 = hash21(vec2(i[0] + 1.0, i[1] + 1.0));
    return lerp(lerp(a, b, ux), lerp(c, d, ux), uy);
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const raw: Vec = io_in.ray_dir;
    const inv_len: f32 = 1.0 / @max(sqrt(raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]), 1.0e-5);
    const dir: Vec3 = vec3(raw[0] * inv_len, raw[1] * inv_len, raw[2] * inv_len);
    const sun_dir: Vec3 = vec3(io_in.u.sun_dir[0], io_in.u.sun_dir[1], io_in.u.sun_dir[2]);
    const moon_dir: Vec3 = vec3(-sun_dir[0], -sun_dir[1], -sun_dir[2]);

    const elev: f32 = dir[2];
    const time_sec: f32 = io_in.u.params[0];
    const day_bright: f32 = io_in.u.params[1];
    const sunset_amt: f32 = io_in.u.params[2];
    const night_amt: f32 = clamp01(1.0 - day_bright * 1.55);

    var col_r: f32 = io_in.u.horizon_color[0];
    var col_g: f32 = io_in.u.horizon_color[1];
    var col_b: f32 = io_in.u.horizon_color[2];

    // How much of what is seen here is the sky, or the fog that ends in it, and not ground: 1 above the horizon.
    var haze: f32 = 1.0;
    // How much of the glow of sun and moon it takes: the fog under water has none.
    var glow_share: f32 = 1.0;
    if (elev >= 0.0) {
        const up_t: f32 = pow(clamp01(elev), 0.55);
        col_r = lerp(io_in.u.horizon_color[0], io_in.u.zenith_color[0], up_t);
        col_g = lerp(io_in.u.horizon_color[1], io_in.u.zenith_color[1], up_t);
        col_b = lerp(io_in.u.horizon_color[2], io_in.u.zenith_color[2], up_t);
    } else {
        // Below the horizon the sky stands for ground that is not loaded, such as the bed of the far sea. It lies at
        // sea level and in the same fog as the rest: where the view ends, the loaded ground ends in this very color.
        const ground_distance_m: f32 = io_in.u.fog_range[2] / @max(-elev, 1.0e-4);
        haze = distance_fog.fogAmount(ground_distance_m, io_in.u.fog_range[0], io_in.u.fog_range[1]);
        glow_share = 1.0 - io_in.u.fog_range[3];
        const down_t: f32 = clamp01(-elev * 2.5) * (1.0 - haze);
        col_r = lerp(io_in.u.horizon_color[0], io_in.u.ground_color[0], down_t);
        col_g = lerp(io_in.u.horizon_color[1], io_in.u.ground_color[1], down_t);
        col_b = lerp(io_in.u.horizon_color[2], io_in.u.ground_color[2], down_t);
    }

    // Glowing HDR solar disc, and the light that sun and moon spread in the haze around them.
    const sun_cos: f32 = clamp01(dir[0] * sun_dir[0] + dir[1] * sun_dir[1] + dir[2] * sun_dir[2]);
    const halo: Vec3 = distance_fog.hazeGlow(dir, io_in.u.sun_dir, io_in.u.params[3]);
    const disc: f32 = pow(sun_cos, 420.0) * 2.4 * haze;
    col_r += halo[0] * glow_share + disc * 1.00;
    col_g += halo[1] * glow_share + disc * 0.94;
    col_b += halo[2] * glow_share + disc * 0.72;

    // Luminous silver alpine moon opposite the sun at night!
    if (night_amt > 0.02) {
        const moon_cos: f32 = clamp01(dir[0] * moon_dir[0] + dir[1] * moon_dir[1] + dir[2] * moon_dir[2]);
        const moon_disc: f32 = clamp01((moon_cos - 0.9982) * 1800.0) * night_amt * haze;
        const crater_n: f32 = valueNoise2D(vec2(dir[0] * 48.0, dir[1] * 48.0 + dir[2] * 32.0));
        const moon_surf: f32 = 0.84 + 0.16 * crater_n;
        col_r += moon_disc * 1.48 * moon_surf;
        col_g += moon_disc * 1.56 * moon_surf;
        col_b += moon_disc * 1.72 * moon_surf;

        // Alpine Milky Way galactic band arching obliquely overhead with dark cosmic dust lanes!
        if (elev > 0.04) {
            const horizon_fade: f32 = clamp01((elev - 0.04) * 3.8);
            const gal_lat: f32 = dir[0] * 0.44 - dir[1] * 0.58 + dir[2] * 0.685;
            const band_core: f32 = exp(-gal_lat * gal_lat * 18.0);
            const band_wide: f32 = exp(-gal_lat * gal_lat * 4.8);
            const gal_uv: Vec2 = vec2(dir[0] * 6.5 + dir[2] * 2.4, dir[1] * 6.5 - dir[2] * 1.8);
            const dust_lo: f32 = valueNoise2D(gal_uv);
            const dust_hi: f32 = valueNoise2D(vec2(gal_uv[0] * 2.4 + 3.1, gal_uv[1] * 2.4 - 1.7));
            const rift: f32 = clamp01(1.0 - exp(-gal_lat * gal_lat * 140.0) * (0.45 + 0.55 * dust_hi));
            const mw: f32 = (band_core * (0.45 + 0.55 * dust_lo) + band_wide * 0.22 * dust_hi) *
                rift * night_amt * horizon_fade * 0.24;
            col_r += mw * 0.72;
            col_g += mw * 0.80;
            col_b += mw * 1.18;

            // Two-tier alpine starfield (bright navigational constellations + dense faint Milky Way stars).
            const su1: f32 = floor(dir[0] * 135.0 + dir[2] * 41.0);
            const sv1: f32 = floor(dir[1] * 135.0 - dir[2] * 31.0);
            const sh1: f32 = hash21(vec2(su1, sv1));
            if (sh1 > 0.984) {
                const tw: f32 = 0.72 + 0.28 * sinRad(sh1 * 180.0 + time_sec * 2.1);
                const sb: f32 = night_amt * horizon_fade * tw * (0.75 + 0.65 * fract(sh1 * 97.0));
                const tint_warm: f32 = fract(sh1 * 313.0);
                col_r += sb * (0.95 + 0.28 * tint_warm);
                col_g += sb * 1.05;
                col_b += sb * (1.28 - 0.26 * tint_warm);
            }
            const su2: f32 = floor(dir[0] * 260.0 - dir[2] * 53.0);
            const sv2: f32 = floor(dir[1] * 260.0 + dir[2] * 47.0);
            const sh2: f32 = hash21(vec2(su2, sv2));
            const mw_star_thresh: f32 = 0.992 - band_core * 0.018;
            if (sh2 > mw_star_thresh) {
                const sb2: f32 = night_amt * horizon_fade * (0.35 + 0.45 * band_core);
                col_r += sb2 * 0.88;
                col_g += sb2 * 0.94;
                col_b += sb2 * 1.12;
            }
        }
    }

    // Drifting blocky procedural clouds on the upper sky plane (`elev > 0.04`).
    if (elev > 0.04) {
        const plane_t: f32 = 1.0 / elev;
        const cx: f32 = dir[0] * plane_t * 2.2 + time_sec * 0.035;
        const cy: f32 = dir[1] * plane_t * 2.2 + time_sec * 0.012;
        const cell: Vec2 = vec2(floor(cx), floor(cy));
        const c0: f32 = hash21(cell);
        const c1: f32 = hash21(vec2(floor(cx * 0.5), floor(cy * 0.5)));
        const cloud_density: f32 = c0 * 0.55 + c1 * 0.45;
        if (cloud_density > 0.62) {
            const horizon_fade: f32 = clamp01((elev - 0.04) * 5.0);
            const cloud_alpha: f32 = clamp01((cloud_density - 0.62) * 3.5) * horizon_fade * 0.68;
            const cr: f32 = 0.14 + (0.94 - 0.14) * day_bright + sunset_amt * 0.10;
            const cg: f32 = 0.18 + (0.94 - 0.18) * day_bright - sunset_amt * 0.06;
            const cb: f32 = 0.28 + (0.96 - 0.28) * day_bright - sunset_amt * 0.14;
            col_r = lerp(col_r, cr, cloud_alpha);
            col_g = lerp(col_g, cg, cloud_alpha);
            col_b = lerp(col_b, cb, cloud_alpha);
        }
    }

    out.out_color = vec4(@max(col_r, 0.0), @max(col_g, 0.0), @max(col_b, 0.0), 1.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
