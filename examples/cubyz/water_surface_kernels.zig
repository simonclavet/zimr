//! examples/cubyz/water_surface_kernels.zig - Toroidal 128x128 2D shallow-water ripple & advected foam kernels
//! for Outfirst Trails lakes, coves, bays, and coastal ocean wakes (GPU & CPU twin via `src/kompute.zig`).
//!
//! Spatial layout:
//!   - 128 x 128 toroidal grid at 0.25 m/cell = 32 x 32 m active surface bubble centered on the player.
//!   - Every world integer cell `(cx, cy)` maps to fixed buffer slot `(cx & 127, cy & 127)` so sliding the window
//!     never copies or smears active ripples: only newly entered edge strips are zeroed by `clearShifted`.
//!
//! Numerics:
//!   - 9-point isotropic Patra-Karttunen Laplacian gives circular wave propagation with minimal grid anisotropy.
//!   - Depth-modulated wave speed `c^2(depth) = min(c_max^2, g * max(depth, 0.08))` with a hard CFL clamp
//!     `c^2 * dt^2 / dx^2 <= 0.36 < 0.50` guarantees unconditional stability on both 2-substep and 1-substep tiers.
//!   - Neumann zero-flux boundary on every dry cell (`depth <= 0.001`) and grid window edge makes waves bounce
//!     crisply off shorelines, boulders, docks, and islands with zero toroidal wrap leakage.
//!   - Outer 8-cell (2.0 m) absorbing sponge rim attenuates outgoing waves before they reach the moving window edge.
//!   - Semi-Lagrangian foam advection drifts foam with wind, wave slopes, and creek-mouth jets while generating
//!     lacy whitewater at splash impulses, steep crests, and lapping shallow shorelines.
//!
//! All 8 storage buffers (`~640.5 KiB` total) fit within WebGPU's guaranteed 8-buffer per-stage floor.
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const k = @import("kompute");
const zm = @import("zm");
const Vec = zm.Vec;
const _f32 = zm._f32;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const exp = zm.exp;
const hash32 = zm.hash32;
const lerp = zm.lerp;
const sqrt = zm.sqrt;
const vec4 = zm.vec4;
const _i32 = zm._i32;

/// Grid resolution along X and Y (power of two so toroidal wrap is a single bitmask `& 127`).
pub const grid_dim: u32 = 128;
pub const grid_mask: u32 = grid_dim - 1;
pub const cell_count: u32 = grid_dim * grid_dim; // 16,384 cells

/// Cell width in world meters (`128 * 0.25 m = 32.0 m` active lake ripple bubble).
pub const cell_m: f32 = 0.25;
pub const inv_cell_m: f32 = 1.0 / cell_m;
pub const span_m: f32 = _f32(grid_dim) * cell_m;

/// Maximum simultaneous dynamic ripple/wake impulses uploaded per frame (`2 Vec`s per impulse = 512 bytes).
pub const max_impulses: u32 = 16;

/// Outer absorbing sponge border width in cells (`8 * 0.25 m = 2.0 m`).
pub const sponge_cells: u32 = 8;

/// Hard maximum wave speed in m/s (`c_max = 4.2 m/s` -> Courant `0.14` at 2 substeps, `0.28` at 1 substep).
pub const max_wave_speed_mps: f32 = 4.2;
pub const max_wave_speed_sq: f32 = max_wave_speed_mps * max_wave_speed_mps;

/// Hard Courant stability clamp (`c^2 * dt^2 / dx^2 <= 0.36 < 0.50` for 9-point 2D wave PDE).
pub const max_courant_sq: f32 = 0.36;

/// Wave height hard clamp in meters (prevents runaway energy under stacked impulse spam).
pub const max_wave_height_m: f32 = 0.32;

/// Shallow-water gravity constant (m/s^2).
pub const gravity_mps2: f32 = 9.81;

pub const config: k.Config = .{ .max = cell_count, .workgroup = 256 };

/// Eight storage buffers (`~640.5 KiB` total), read zero-copy in `chunk_transparent_{dual,alpha}_fs` via `surface`.
pub const Buffers = struct {
    /// Wave height ring slot A (meters, clamped to `[-0.32, 0.32]`).
    u_a: [cell_count]f32,
    /// Wave height ring slot B.
    u_b: [cell_count]f32,
    /// Wave height ring slot C.
    u_c: [cell_count]f32,
    /// Foam density ping-pong slot A (`[0, 1]`).
    foam_a: [cell_count]f32,
    /// Foam density ping-pong slot B (`[0, 1]`).
    foam_b: [cell_count]f32,
    /// Static submerged water column depth in meters (`0.0` = dry land/rock/pier, `> 0.0` = open water up to `12 m`).
    depth: [cell_count]f32,
    /// Packed fragment-shader output: `Vec{ dh_dx, dh_dy, depth_m, foam }` (`256 KiB`).
    surface: [cell_count]Vec,
    /// Up to 16 per-frame impulses (`2 Vec`s each):
    ///   `impulses[2*i]     = Vec{ gx, gy, radius_cells, wave_amp }`
    ///   `impulses[2*i + 1] = Vec{ foam_add, flow_vx_mps, flow_vy_mps, flags }`
    /// `flags`: `0.0` = single-substep splash/wake (substep 0 only), `1.0` = continuous surge (every substep).
    impulses: [max_impulses * 2]Vec,
};

/// Scalar-only std140-aligned uniform parameters (multiple of 16 bytes for WebGPU + Vulkan).
pub const Params = extern struct {
    /// Current integer world cell of the window's south-west corner (`world_m = origin_cell * 0.25`).
    origin_x: i32 = 0,
    origin_y: i32 = 0,
    /// Previous frame's integer world cell origin (used by `clearShifted` to zero newly entered edge strips).
    prev_origin_x: i32 = 0,
    prev_origin_y: i32 = 0,

    /// Toroidal wrap offsets `origin_x mod 128` and `origin_y mod 128`, always in `[0, 127]`.
    wrap_x: u32 = 0,
    wrap_y: u32 = 0,
    /// Active wave ring phase (`0, 1, 2`): `stepWave` reads `(phase, (phase+1)%3)` and writes `(phase+2)%3`.
    /// `advectFoam` reads the newest wave height from `(phase+1)%3`.
    wave_phase: u32 = 0,
    /// Active foam ping-pong phase (`0` reads `foam_a` writes `foam_b`; `1` reads `foam_b` writes `foam_a`).
    foam_phase: u32 = 0,

    /// Substep delta time in seconds (`1/120` for 2 substeps, `1/60` for 1 substep).
    dt_sub: f32 = 1.0 / 120.0,
    /// Whole frame delta time in seconds for foam advection and decay.
    dt_frame: f32 = 1.0 / 60.0,
    /// Interior wave damping factor per substep (`~0.008..0.016`).
    damping: f32 = 0.011,
    /// Foam exponential decay rate per second (`~0.28` -> ~3.5 s wake persistence).
    foam_decay_rate: f32 = 0.28,

    /// Horizontal wind drift vector in m/s (`wind_dir * wind_strength`).
    wind_x: f32 = 0.24,
    wind_y: f32 = 0.18,
    /// Live rain intensity `[0, 1]` driving deterministic procedural raindrop rings inside `stepWave`.
    rain_amount: f32 = 0.0,
    /// Monotonic substep counter seeding raindrop hashes.
    step_index: u32 = 0,

    /// Number of valid impulse entries in `Buffers.impulses` (`0..16`).
    impulse_count: u32 = 0,
    /// Substep index within the current frame (`0` or `1`); one-shot splashes apply only on substep 0.
    substep_index: u32 = 0,
    /// Non-zero forces `clearShifted` to zero the entire grid (initial activation or teleport).
    reset_all: u32 = 0,
    pad0: u32 = 0,
};

pub const g = k.Globals(@This());
const params = g.uniform();
const b_u_a = g.bind(.u_a);
const b_u_b = g.bind(.u_b);
const b_u_c = g.bind(.u_c);
const b_foam_a = g.bind(.foam_a);
const b_foam_b = g.bind(.foam_b);
const b_depth = g.bind(.depth);
const b_surface = g.bind(.surface);
const b_impulses = g.bind(.impulses);

pub fn toroidalIndex(wrap_x: u32, wrap_y: u32, gx: u32, gy: u32) u32 {
    const bx: u32 = (gx + wrap_x) & grid_mask;
    const by: u32 = (gy + wrap_y) & grid_mask;
    return (by << 7) | bx;
}

fn readWaveSlot(slot: u32, idx: u32) f32 {
    if (slot == 0) {
        return b_u_a[idx];
    } else if (slot == 1) {
        return b_u_b[idx];
    } else {
        return b_u_c[idx];
    }
}

fn writeWaveSlot(slot: u32, idx: u32, val: f32) void {
    if (slot == 0) {
        b_u_a[idx] = val;
    } else if (slot == 1) {
        b_u_b[idx] = val;
    } else {
        b_u_c[idx] = val;
    }
}

fn readFoamSlot(phase: u32, idx: u32) f32 {
    if ((phase & 1) == 0) {
        return b_foam_a[idx];
    } else {
        return b_foam_b[idx];
    }
}

fn writeFoamSlot(phase: u32, idx: u32, val: f32) void {
    if ((phase & 1) == 0) {
        b_foam_b[idx] = val;
    } else {
        b_foam_a[idx] = val;
    }
}

/// Neumann zero-flux wave height lookup: dry cells (`depth <= 0.001`) and out-of-window neighbors
/// reflect by mirroring `center_u` so waves bounce cleanly off rocks, shores, and piers with zero wrap bleed.
fn sampleWaveNeumann(
    slot: u32,
    wrap_x: u32,
    wrap_y: u32,
    nx: i32,
    ny: i32,
    center_u: f32,
) f32 {
    if (nx < 0 or nx >= _i32(grid_dim) or ny < 0 or ny >= _i32(grid_dim)) {
        return center_u;
    }
    const n_idx: u32 = toroidalIndex(wrap_x, wrap_y, @intCast(nx), @intCast(ny));
    if (b_depth[n_idx] <= 0.001) {
        return center_u;
    }
    return readWaveSlot(slot, n_idx);
}

/// Zero wave and foam state strictly for toroidal slots whose current world cell just entered the
/// sliding `128 x 128` window (or the entire grid when `reset_all != 0`). Existing interior cells stay untouched.
pub fn clearShifted(idx: u32) void {
    if (idx >= cell_count) {
        return;
    }
    const bx: u32 = idx & grid_mask;
    const by: u32 = idx >> 7;
    const gx: u32 = (bx + grid_dim - (params.wrap_x & grid_mask)) & grid_mask;
    const gy: u32 = (by + grid_dim - (params.wrap_y & grid_mask)) & grid_mask;

    const world_cx: i32 = params.origin_x + _i32(gx);
    const world_cy: i32 = params.origin_y + _i32(gy);
    const span_i: i32 = @intCast(grid_dim);

    const out_x: bool = world_cx < params.prev_origin_x or world_cx >= params.prev_origin_x + span_i;
    const out_y: bool = world_cy < params.prev_origin_y or world_cy >= params.prev_origin_y + span_i;
    const depth_m: f32 = b_depth[idx];

    if (params.reset_all != 0 or out_x or out_y or depth_m <= 0.001) {
        b_u_a[idx] = 0.0;
        b_u_b[idx] = 0.0;
        b_u_c[idx] = 0.0;
        b_foam_a[idx] = 0.0;
        b_foam_b[idx] = 0.0;
        b_surface[idx] = vec4(0.0, 0.0, @max(depth_m, 0.0), 0.0);
    }
}

/// Advance one unconditionally stable 2D shallow-water wave substep with 9-point isotropic Laplacian,
/// Neumann shore reflection, outer absorbing sponge rim, dynamic impulses, and procedural raindrop rings.
pub fn stepWave(idx: u32) void {
    if (idx >= cell_count) {
        return;
    }
    const prev_slot: u32 = params.wave_phase % 3;
    const curr_slot: u32 = (params.wave_phase + 1) % 3;
    const next_slot: u32 = (params.wave_phase + 2) % 3;

    const depth_m: f32 = b_depth[idx];
    if (depth_m <= 0.001) {
        writeWaveSlot(next_slot, idx, 0.0);
        return;
    }

    const wrap_x: u32 = params.wrap_x & grid_mask;
    const wrap_y: u32 = params.wrap_y & grid_mask;
    const bx: u32 = idx & grid_mask;
    const by: u32 = idx >> 7;
    const gx_u: u32 = (bx + grid_dim - wrap_x) & grid_mask;
    const gy_u: u32 = (by + grid_dim - wrap_y) & grid_mask;
    const gx_i: i32 = @intCast(gx_u);
    const gy_i: i32 = @intCast(gy_u);

    const u_prev: f32 = readWaveSlot(prev_slot, idx);
    const u_curr: f32 = readWaveSlot(curr_slot, idx);

    // 9-point isotropic Patra-Karttunen Laplacian (`(4*axial + diag - 20*center) / 6`).
    const u_w: f32 = sampleWaveNeumann(curr_slot, wrap_x, wrap_y, gx_i - 1, gy_i, u_curr);
    const u_e: f32 = sampleWaveNeumann(curr_slot, wrap_x, wrap_y, gx_i + 1, gy_i, u_curr);
    const u_s: f32 = sampleWaveNeumann(curr_slot, wrap_x, wrap_y, gx_i, gy_i - 1, u_curr);
    const u_n: f32 = sampleWaveNeumann(curr_slot, wrap_x, wrap_y, gx_i, gy_i + 1, u_curr);
    const u_sw: f32 = sampleWaveNeumann(curr_slot, wrap_x, wrap_y, gx_i - 1, gy_i - 1, u_curr);
    const u_se: f32 = sampleWaveNeumann(curr_slot, wrap_x, wrap_y, gx_i + 1, gy_i - 1, u_curr);
    const u_nw: f32 = sampleWaveNeumann(curr_slot, wrap_x, wrap_y, gx_i - 1, gy_i + 1, u_curr);
    const u_ne: f32 = sampleWaveNeumann(curr_slot, wrap_x, wrap_y, gx_i + 1, gy_i + 1, u_curr);

    const lap9: f32 = (4.0 * (u_w + u_e + u_s + u_n) + (u_sw + u_se + u_nw + u_ne) - 20.0 * u_curr) * (1.0 / 6.0);

    // Depth-modulated shallow-water wave speed `c^2 = min(c_max^2, g * depth)`, strictly CFL-clamped.
    const c_sq: f32 = @min(max_wave_speed_sq, gravity_mps2 * @max(depth_m, 0.08));
    const courant_sq: f32 = @min(c_sq * params.dt_sub * params.dt_sub * inv_cell_m * inv_cell_m, max_courant_sq);

    // Smooth outer 8-cell absorbing sponge rim so outgoing ripples exit silently with no box reflection.
    const ex: u32 = @min(gx_u, grid_mask - gx_u);
    const ey: u32 = @min(gy_u, grid_mask - gy_u);
    const edge_dist: u32 = @min(ex, ey);
    var damp: f32 = clamp(params.damping, 0.002, 0.12);
    if (edge_dist < sponge_cells) {
        const rim_t: f32 = 1.0 - _f32(edge_dist) / _f32(sponge_cells);
        damp = lerp(damp, 0.28, rim_t * rim_t);
    }

    var u_next: f32 = (2.0 - damp) * u_curr - (1.0 - damp) * u_prev + courant_sq * lap9;

    // Apply up to 16 dynamic Gaussian ripple/wake impulses (wading, thrown stones, logs, boat wakes, creek mouth).
    const gx_f: f32 = _f32(gx_u) + 0.5;
    const gy_f: f32 = _f32(gy_u) + 0.5;
    const imp_n: u32 = @min(params.impulse_count, max_impulses);
    var ii: u32 = 0;
    while (ii < imp_n) : (ii += 1) {
        const geom: Vec = b_impulses[ii * 2];
        const props: Vec = b_impulses[ii * 2 + 1];
        const is_continuous: bool = props[3] >= 0.5;
        if (params.substep_index == 0 or is_continuous) {
            const amp: f32 = geom[3];
            const rad: f32 = @max(geom[2], 0.65);
            if (@abs(amp) > 1.0e-5) {
                const dx: f32 = gx_f - geom[0];
                const dy: f32 = gy_f - geom[1];
                const r2: f32 = dx * dx + dy * dy;
                const cut: f32 = rad * 2.5;
                if (r2 < cut * cut) {
                    const falloff: f32 = exp(-r2 / (rad * rad));
                    const wet_gain: f32 = clamp01(depth_m * 3.0);
                    u_next += amp * falloff * wet_gain;
                }
            }
        }
    }

    // Procedural deterministic raindrop meniscus splashes directly on GPU (zero CPU overhead during storms).
    if (params.rain_amount > 0.02 and depth_m > 0.06 and edge_dist >= sponge_cells) {
        const world_cx: u32 = @bitCast(params.origin_x + gx_i);
        const world_cy: u32 = @bitCast(params.origin_y + gy_i);
        const seed: u32 = (world_cx *% 73856093) ^ (world_cy *% 19349663) ^ (params.step_index *% 83492791);
        const h_val: u32 = hash32(seed);
        const roll: f32 = _f32(h_val & 0xFFFF) * (1.0 / 65536.0);
        // ~8 to 14 crisp raindrop rings across the 32x32 m lake per frame at full mountain_rain.
        const prob: f32 = clamp01(params.rain_amount) * 0.00068;
        if (roll < prob) {
            const strength_roll: f32 = _f32((h_val >> 16) & 0xFF) * (1.0 / 255.0);
            u_next -= (0.054 + 0.046 * strength_roll) * clamp01(depth_m * 2.5);
        }
    }

    // Gently fade outermost ring to 0 so edge transitions remain seamless.
    if (edge_dist == 0) {
        u_next *= 0.25;
    }

    writeWaveSlot(next_slot, idx, clamp(u_next, -max_wave_height_m, max_wave_height_m));
}

/// Bilinearly sample `foam_prev` at continuous grid-relative cell coordinates `(fx, fy)` in `[0, 127]`.
fn sampleFoamBilinear(
    phase: u32,
    wrap_x: u32,
    wrap_y: u32,
    fx: f32,
    fy: f32,
) f32 {
    const cx: f32 = clamp(fx, 0.0, _f32(grid_mask) - 0.001);
    const cy: f32 = clamp(fy, 0.0, _f32(grid_mask) - 0.001);
    const x0_f: f32 = @floor(cx);
    const y0_f: f32 = @floor(cy);
    const tx: f32 = cx - x0_f;
    const ty: f32 = cy - y0_f;
    const x0: u32 = @trunc(x0_f);
    const y0: u32 = @trunc(y0_f);
    const x1: u32 = @min(x0 + 1, grid_mask);
    const y1: u32 = @min(y0 + 1, grid_mask);

    const f00: f32 = readFoamSlot(phase, toroidalIndex(wrap_x, wrap_y, x0, y0));
    const f10: f32 = readFoamSlot(phase, toroidalIndex(wrap_x, wrap_y, x1, y0));
    const f01: f32 = readFoamSlot(phase, toroidalIndex(wrap_x, wrap_y, x0, y1));
    const f11: f32 = readFoamSlot(phase, toroidalIndex(wrap_x, wrap_y, x1, y1));
    return lerp(lerp(f00, f10, tx), lerp(f01, f11, tx), ty);
}

/// Compute crisp wave gradients `(dh_dx, dh_dy)`, advect & decay foam semi-Lagrangianly, inject
/// splash/wake/shore-lap foam, and pack `surface[idx] = Vec{ dh_dx, dh_dy, depth_m, foam }`.
pub fn advectFoam(idx: u32) void {
    if (idx >= cell_count) {
        return;
    }
    const depth_m: f32 = b_depth[idx];
    if (depth_m <= 0.001) {
        writeFoamSlot(params.foam_phase, idx, 0.0);
        b_surface[idx] = vec4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    const wrap_x: u32 = params.wrap_x & grid_mask;
    const wrap_y: u32 = params.wrap_y & grid_mask;
    const bx: u32 = idx & grid_mask;
    const by: u32 = idx >> 7;
    const gx_u: u32 = (bx + grid_dim - wrap_x) & grid_mask;
    const gy_u: u32 = (by + grid_dim - wrap_y) & grid_mask;
    const gx_i: i32 = @intCast(gx_u);
    const gy_i: i32 = @intCast(gy_u);

    // Read newest wave height from `(wave_phase + 1) % 3` and compute Neumann-safe central differences.
    const curr_slot: u32 = (params.wave_phase + 1) % 3;
    const u_c: f32 = readWaveSlot(curr_slot, idx);
    const u_w: f32 = sampleWaveNeumann(curr_slot, wrap_x, wrap_y, gx_i - 1, gy_i, u_c);
    const u_e: f32 = sampleWaveNeumann(curr_slot, wrap_x, wrap_y, gx_i + 1, gy_i, u_c);
    const u_s: f32 = sampleWaveNeumann(curr_slot, wrap_x, wrap_y, gx_i, gy_i - 1, u_c);
    const u_n: f32 = sampleWaveNeumann(curr_slot, wrap_x, wrap_y, gx_i, gy_i + 1, u_c);

    const dh_dx: f32 = clamp((u_e - u_w) * (0.5 * inv_cell_m), -1.4, 1.4);
    const dh_dy: f32 = clamp((u_n - u_s) * (0.5 * inv_cell_m), -1.4, 1.4);
    const slope_mag: f32 = sqrt(dh_dx * dh_dx + dh_dy * dh_dy);

    // Build local foam drift velocity: gentle wind drag + wave slope push + impulse jet currents (e.g. creek mouth).
    var vel_x: f32 = params.wind_x * 0.28 - dh_dx * 0.35;
    var vel_y: f32 = params.wind_y * 0.28 - dh_dy * 0.35;
    var impulse_foam: f32 = 0.0;

    const gx_f: f32 = _f32(gx_u) + 0.5;
    const gy_f: f32 = _f32(gy_u) + 0.5;
    const imp_n: u32 = @min(params.impulse_count, max_impulses);
    var ii: u32 = 0;
    while (ii < imp_n) : (ii += 1) {
        const geom: Vec = b_impulses[ii * 2];
        const props: Vec = b_impulses[ii * 2 + 1];
        const foam_add: f32 = props[0];
        const jvx: f32 = props[1];
        const jvy: f32 = props[2];
        if (foam_add > 1.0e-4 or @abs(jvx) > 1.0e-4 or @abs(jvy) > 1.0e-4) {
            const rad: f32 = @max(geom[2], 0.75);
            const dx: f32 = gx_f - geom[0];
            const dy: f32 = gy_f - geom[1];
            const r2: f32 = dx * dx + dy * dy;
            const cut_flow: f32 = rad * 4.5;
            if (r2 < cut_flow * cut_flow) {
                const inv_r2: f32 = 1.0 / (rad * rad);
                const cut_foam: f32 = rad * 2.2;
                if (foam_add > 1.0e-4 and r2 < cut_foam * cut_foam) {
                    const w_foam: f32 = exp(-r2 * inv_r2 * 1.15);
                    impulse_foam += foam_add * w_foam;
                }
                const w_flow: f32 = exp(-r2 * inv_r2 * (1.0 / 6.0));
                vel_x += jvx * w_flow;
                vel_y += jvy * w_flow;
            }
        }
    }

    // Clamp drift speed so semi-Lagrangian backtrace stays smooth and local even during a lag spike.
    const dt_f: f32 = clamp(params.dt_frame, 0.0, 0.05);
    const shift_x: f32 = clamp(vel_x * dt_f * inv_cell_m, -3.5, 3.5);
    const shift_y: f32 = clamp(vel_y * dt_f * inv_cell_m, -3.5, 3.5);
    const advected: f32 = sampleFoamBilinear(
        params.foam_phase,
        wrap_x,
        wrap_y,
        _f32(gx_u) - shift_x,
        _f32(gy_u) - shift_y,
    );

    const decay: f32 = exp(-clamp(params.foam_decay_rate, 0.05, 4.0) * dt_f);

    // Only genuinely steep wave crests and energetic waves lapping the 0..26 cm shoreline generate airy foam.
    const crest_foam: f32 = clamp01((slope_mag - 0.36) * 2.2) * dt_f * 0.70;
    const shallow_band: f32 = clamp01((0.26 - depth_m) * 4.2);
    const shore_slap: f32 = shallow_band * clamp01((@abs(u_c) - 0.026) * 10.0) * dt_f * 0.75;

    // Fade foam smoothly inside the outer 4-cell window margin so it never clips abruptly at the box edge.
    const ex: u32 = @min(gx_u, grid_mask - gx_u);
    const ey: u32 = @min(gy_u, grid_mask - gy_u);
    const rim_fade: f32 = clamp01(_f32(@min(ex, ey)) * 0.25);

    const next_foam: f32 = clamp01((advected * decay + impulse_foam + crest_foam + shore_slap) * rim_fade);

    writeFoamSlot(params.foam_phase, idx, next_foam);
    b_surface[idx] = vec4(dh_dx, dh_dy, depth_m, next_foam);
}

/// All 3 compute kernels in execution order: optional `clearShifted`, 1..2x `stepWave`, then 1x `advectFoam`.
pub const kernels = [_][:0]const u8{
    "clearShifted",
    "stepWave",
    "advectFoam",
};

comptime {
    k.installKernels(@This());
}
