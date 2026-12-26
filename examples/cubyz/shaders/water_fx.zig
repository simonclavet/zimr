//! examples/cubyz/shaders/water_fx.zig - shared alpine water ripples, mirror sky, shore foam & caustics.
//!
//! Pure, texture-free analytic math shared by `chunk_transparent_dual_fs.zig`,
//! `chunk_transparent_alpha_fs.zig`, and `land_shader.zig` (underwater caustics on submerged lakebeds):
//!   - 4-octave wind-coupled ripple normals + expanding raindrop splash rings in alpine rainstorms;
//!   - True reflected sky/sunset/cumulus/Aurora + grazing alpine shoreline ridge mirror reflections;
//!   - Smooth shoreline contact foam & animated lap ripples driven by `meshing.waterShoreCorners`;
//!   - Dual-layer shimmering underwater sun caustics on submerged pebbles, sand, and sunken logs.
//!
//! Zero texture fetches, zero extra passes, and zero divergent loops (100% WebGPU + mobile friendly).

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const exp = zm.exp;
const floor = zm.floor;
const lerp = zm.lerp;
const pow = zm.pow;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const vec2 = zm.vec2;
const vec3 = zm.vec3;

fn smoothstep(edge0: f32, edge1: f32, x: f32) f32 {
    const t: f32 = clamp01((x - edge0) / @max(edge1 - edge0, 1.0e-5));
    return t * t * (3.0 - 2.0 * t);
}

/// Fast hash returning `[0, 1)` from integer grid cell `(ix, iy)`.
fn hash2D(ix: f32, iy: f32) f32 {
    const h: f32 = sinRad(ix * 127.1 + iy * 311.7) * 43758.5453;
    return h - floor(h);
}

/// Smooth 2D value noise in `[0, 1]` used for reflected clouds and organic shoreline foam lace.
fn valueNoise2D(p: Vec2) f32 {
    const ix: f32 = floor(p[0]);
    const iy: f32 = floor(p[1]);
    const fx: f32 = p[0] - ix;
    const fy: f32 = p[1] - iy;
    const ux: f32 = fx * fx * (3.0 - 2.0 * fx);
    const uy: f32 = fy * fy * (3.0 - 2.0 * fy);

    const a: f32 = hash2D(ix, iy);
    const b: f32 = hash2D(ix + 1.0, iy);
    const c: f32 = hash2D(ix, iy + 1.0);
    const d: f32 = hash2D(ix + 1.0, iy + 1.0);
    return lerp(lerp(a, b, ux), lerp(c, d, ux), uy);
}

/// Single expanding raindrop ring layer producing `(dnx, dny)` normal tilt on horizontal lake water.
fn rainRingLayer(
    px: f32,
    py: f32,
    time_sec: f32,
    cell_scale: f32,
    salt: f32,
) Vec2 {
    const gx: f32 = px * cell_scale;
    const gy: f32 = py * cell_scale;
    const cx: f32 = floor(gx);
    const cy: f32 = floor(gy);
    const h0: f32 = hash2D(cx + salt, cy - salt * 1.3);
    const h1: f32 = hash2D(cx * 1.7 - salt, cy * 1.3 + salt);

    const life_raw: f32 = time_sec * (1.25 + 0.55 * h0) + h1 * 7.0;
    const age: f32 = life_raw - floor(life_raw);
    const center_x: f32 = 0.22 + 0.56 * h0;
    const center_y: f32 = 0.22 + 0.56 * h1;
    const dx: f32 = (gx - cx) - center_x;
    const dy: f32 = (gy - cy) - center_y;
    const r: f32 = sqrt(dx * dx + dy * dy);

    const ring_r: f32 = age * 0.44;
    const band: f32 = (r - ring_r) * 26.0;
    const env: f32 = exp(-band * band) * (1.0 - age) * smoothstep(0.0, 0.08, age);
    const slope: f32 = -band * env * 0.30;
    const inv_r: f32 = 1.0 / @max(r, 0.015);
    return vec2(dx * inv_r * slope, dy * inv_r * slope);
}

/// Multi-octave wind-coupled water ripple normal plus expanding raindrop splash rings when raining.
pub fn rippleNormal(
    world_pos: Vec3,
    base_normal: Vec3,
    time_sec: f32,
    wetness: f32,
) Vec3 {
    const px: f32 = world_pos[0];
    const py: f32 = world_pos[1];
    const chop: f32 = 1.0 + 0.90 * wetness;

    // 4 directional wave octaves (2 gentle glacial lake swells + 2 crisp crossing wind capillary ripples).
    const p1: f32 = px * 1.15 + py * 0.68 + time_sec * 1.55;
    const p2: f32 = -px * 0.82 + py * 1.42 - time_sec * 1.32;
    const p3: f32 = px * 2.85 - py * 2.10 + time_sec * 2.75;
    const p4: f32 = px * 3.60 + py * 4.25 - time_sec * 3.30;

    var dnx: f32 = (cosRad(p1) * 0.064 - cosRad(p2) * 0.048 + cosRad(p3) * 0.036 + cosRad(p4) * 0.025) * chop;
    var dny: f32 = (cosRad(p1) * 0.038 + cosRad(p2) * 0.066 - cosRad(p3) * 0.028 + cosRad(p4) * 0.028) * chop;

    // Expanding concentric raindrop rings dancing across horizontal lake water during rainstorms.
    if (wetness > 0.08 and base_normal[2] > 0.5) {
        const ring_a: Vec2 = rainRingLayer(px, py, time_sec, 1.05, 3.7);
        const ring_b: Vec2 = rainRingLayer(px + 0.47, py - 0.31, time_sec * 1.17 + 0.35, 1.48, 11.3);
        dnx += (ring_a[0] + ring_b[0]) * wetness;
        dny += (ring_a[1] + ring_b[1]) * wetness;
    }

    const nx: f32 = base_normal[0] + dnx;
    const ny: f32 = base_normal[1] + dny;
    const nz: f32 = base_normal[2];
    const inv_len: f32 = 1.0 / @max(sqrt(nx * nx + ny * ny + nz * nz), 1.0e-5);
    return vec3(nx * inv_len, ny * inv_len, nz * inv_len);
}

/// Evaluate true Schlick Fresnel reflection of sky gradient, sunset glow, drifting cumulus clouds,
/// northern Aurora at night, and dark conifer/mountain shoreline silhouette along grazing angles.
pub fn skyMirrorReflection(
    view_dir: Vec3,
    ripple_n: Vec3,
    sun_dir: Vec,
    horizon_col: Vec3,
    sky_amb: Vec3,
    day_bright: f32,
    sunset_amt: f32,
    overcast: f32,
    time_sec: f32,
) Vec3 {
    const v_dot_n: f32 = view_dir[0] * ripple_n[0] + view_dir[1] * ripple_n[1] + view_dir[2] * ripple_n[2];
    const rx: f32 = 2.0 * v_dot_n * ripple_n[0] - view_dir[0];
    const ry: f32 = 2.0 * v_dot_n * ripple_n[1] - view_dir[1];
    const rz: f32 = @max(2.0 * v_dot_n * ripple_n[2] - view_dir[2], 0.015);
    const r_inv: f32 = 1.0 / @max(sqrt(rx * rx + ry * ry + rz * rz), 1.0e-5);
    const rdir: Vec3 = vec3(rx * r_inv, ry * r_inv, rz * r_inv);
    const elev: f32 = clamp01(rdir[2]);

    // Deep linear alpine zenith sky derived smoothly from live sky ambient + storm overcast damping.
    const storm_dim: f32 = 1.0 - 0.52 * overcast;
    const zen_r: f32 = (lerp(@as(f32, 0.004), @as(f32, 0.028), day_bright) + sky_amb[0] * 0.14) * storm_dim;
    const zen_g: f32 = (lerp(@as(f32, 0.009), @as(f32, 0.165), day_bright) + sky_amb[1] * 0.18) * storm_dim;
    const zen_b: f32 = (lerp(@as(f32, 0.028), @as(f32, 0.720), day_bright) + sky_amb[2] * 0.24) * storm_dim;

    const up_t: f32 = pow(elev, 0.48);
    var col_r: f32 = lerp(horizon_col[0], zen_r, up_t);
    var col_g: f32 = lerp(horizon_col[1], zen_g, up_t);
    var col_b: f32 = lerp(horizon_col[2], zen_b, up_t);

    // Molten sunset/sunrise sky reflection band toward the solar azimuth.
    if (sunset_amt > 0.01) {
        const sh_len: f32 = @max(sqrt(sun_dir[0] * sun_dir[0] + sun_dir[1] * sun_dir[1]), 1.0e-4);
        const rh_len: f32 = @max(sqrt(rdir[0] * rdir[0] + rdir[1] * rdir[1]), 1.0e-4);
        const az_cos: f32 = (rdir[0] * sun_dir[0] + rdir[1] * sun_dir[1]) / (sh_len * rh_len);
        const toward: f32 = smoothstep(-0.20, 0.95, az_cos);
        const glow_band: f32 = exp(-elev * 5.0) * sunset_amt * toward;
        col_r += glow_band * 1.25;
        col_g += glow_band * 0.30;
        col_b += glow_band * 0.025;
    }

    // Drifting sunlit/alpenglow/storm cumulus reflection projected onto the reflected cloud plane.
    const c_inv: f32 = 1.0 / (elev + 0.16);
    const cu: f32 = rdir[0] * c_inv * 0.62 + time_sec * 0.012;
    const cv: f32 = rdir[1] * c_inv * 0.62 + time_sec * 0.006;
    const cn: f32 = valueNoise2D(vec2(cu, cv)) * 0.65 + valueNoise2D(vec2(cu * 2.1 + 3.4, cv * 2.1 - 1.7)) * 0.35;
    const cloud_thresh: f32 = lerp(@as(f32, 0.52), @as(f32, 0.34), overcast);
    const cloud_w: f32 = smoothstep(cloud_thresh, cloud_thresh + 0.24, cn) * smoothstep(0.02, 0.18, elev) * 0.78;
    if (cloud_w > 0.004) {
        const cl_r: f32 = (lerp(@as(f32, 0.020), @as(f32, 1.05), day_bright) + sunset_amt * 1.15) *
            (1.0 - 0.54 * overcast);
        const cl_g: f32 = (lerp(@as(f32, 0.032), @as(f32, 1.00), day_bright) + sunset_amt * 0.20) *
            (1.0 - 0.50 * overcast);
        const cl_b: f32 = @max(
            (lerp(@as(f32, 0.068), @as(f32, 1.02), day_bright) - sunset_amt * 0.24) * (1.0 - 0.42 * overcast),
            0.01,
        );
        col_r = lerp(col_r, cl_r, cloud_w);
        col_g = lerp(col_g, cl_g, cloud_w);
        col_b = lerp(col_b, cl_b, cloud_w);
    }

    // Shimmering emerald northern Aurora reflection mirrored on calm night lakes!
    const night_amt: f32 = smoothstep(0.45, 0.26, day_bright);
    if (night_amt > 0.01 and rdir[1] > 0.04) {
        const aur_u: f32 = rdir[0] / @max(rdir[1] + 0.35, 0.25);
        const aur_n: f32 = valueNoise2D(vec2(aur_u * 2.5 + sinRad(time_sec * 0.22) * 0.4, elev * 3.5));
        const aur_m: f32 = smoothstep(0.38, 0.76, aur_n) * smoothstep(0.04, 0.42, rdir[1]) *
            smoothstep(0.03, 0.22, elev) * night_amt * (1.0 - overcast * 0.85);
        col_r += aur_m * 0.04;
        col_g += aur_m * 0.48;
        col_b += aur_m * 0.24;
    }

    // Soft grazing alpine mountain & pine-ridge silhouette reflection band along the low horizon.
    const az_wave: f32 = 0.082 + 0.036 * sinRad(rdir[0] * 4.5 + rdir[1] * 3.1) +
        0.020 * cosRad(rdir[0] * 9.2 - rdir[1] * 7.4);
    const ridge_mask: f32 = (1.0 - smoothstep(az_wave * 0.65, az_wave * 1.25, elev)) * 0.56;
    const pine_r: f32 = lerp(@as(f32, 0.003), @as(f32, 0.018), day_bright) + sunset_amt * 0.04;
    const pine_g: f32 = lerp(@as(f32, 0.007), @as(f32, 0.055), day_bright) + sunset_amt * 0.015;
    const pine_b: f32 = lerp(@as(f32, 0.014), @as(f32, 0.028), day_bright);
    col_r = lerp(col_r, pine_r, ridge_mask);
    col_g = lerp(col_g, pine_g, ridge_mask);
    col_b = lerp(col_b, pine_b, ridge_mask);

    return vec3(@max(col_r, 0.0), @max(col_g, 0.0), @max(col_b, 0.0));
}

/// Animated shoreline contact foam & pulsing lap ripples driven by smooth `shore_prox` in `[0, 1]`.
pub fn shoreFoam(world_pos: Vec3, shore_prox: f32, time_sec: f32) f32 {
    if (shore_prox <= 0.30) {
        return 0.0;
    }
    const n1: f32 = valueNoise2D(vec2(world_pos[0] * 2.1 + time_sec * 0.22, world_pos[1] * 2.1 - time_sec * 0.16));
    const n2: f32 = valueNoise2D(vec2(world_pos[0] * 5.2 - time_sec * 0.35, world_pos[1] * 5.2 + time_sec * 0.28));
    const organic: f32 = n1 * 0.62 + n2 * 0.38;

    // Crisp lapping wave pulse rolling gently toward the shoreline bank.
    const lap_wave: f32 = 0.5 + 0.5 * sinRad(shore_prox * 18.0 - time_sec * 2.6 + organic * 3.8);
    const ripple_lace: f32 = smoothstep(0.58, 0.88, lap_wave * (0.66 + 0.56 * organic)) *
        smoothstep(0.34, 0.76, shore_prox) * 0.58;
    const contact_collar: f32 = smoothstep(0.70, 0.94, shore_prox + (organic - 0.5) * 0.20) * 0.80;
    return clamp01(contact_collar + ripple_lace);
}

/// Shimmering dual-layer sunlight caustics projected onto submerged river pebbles, sand, and sunken logs.
pub fn sunCaustics(
    world_pos: Vec3,
    normal: Vec3,
    sun_dir: Vec3,
    day_bright: f32,
    time_sec: f32,
) f32 {
    const sun_up: f32 = smoothstep(0.02, 0.22, sun_dir[2]) * day_bright;
    const up_face: f32 = smoothstep(0.05, 0.65, normal[2]);
    if (sun_up <= 0.005 or up_face <= 0.005) {
        return 0.0;
    }
    // Project along solar slant onto the lakebed so caustic webs shift naturally with sun angle.
    const inv_sz: f32 = 1.0 / @max(sun_dir[2], 0.25);
    const sx: f32 = world_pos[0] - sun_dir[0] * inv_sz * world_pos[2] * 0.35;
    const sy: f32 = world_pos[1] - sun_dir[1] * inv_sz * world_pos[2] * 0.35;

    // Two counter-drifting rotated wave interference lattices form realistic bright caustic filaments.
    const a1: f32 = sx * 2.4 + sy * 1.1 + time_sec * 1.45;
    const b1: f32 = -sx * 1.2 + sy * 2.3 - time_sec * 1.15;
    const w1: f32 = @abs(sinRad(a1) + cosRad(b1)) * 0.5;

    const a2: f32 = sx * 3.1 - sy * 2.4 - time_sec * 1.80 + 1.7;
    const b2: f32 = sx * 2.2 + sy * 3.2 + time_sec * 1.55 - 0.9;
    const w2: f32 = @abs(sinRad(a2) + cosRad(b2)) * 0.5;

    const ridge: f32 = 1.0 - @min(w1, w2);
    const filament: f32 = pow(clamp01(ridge), 3.6);
    return filament * sun_up * up_face * 1.25;
}
