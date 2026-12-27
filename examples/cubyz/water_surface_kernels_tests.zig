//! examples/cubyz/water_surface_kernels_tests.zig - CPU-twin unit tests for `water_surface_kernels.zig`.
//! Verifies 9-point isotropic circular ring symmetry, Neumann dry-shore reflection, outer sponge absorption,
//! 600-substep unconditional stability (both 2-substep and 1-substep tiers), lossless toroidal window shifts,
//! and semi-Lagrangian creek-mouth foam advection & decay.
//! Kept separate from `water_surface_kernels.zig` so editing tests never recompiles SPIR-V/WGSL compute shaders.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;

const zm = @import("zm");
const Vec = zm.Vec;
const _f32 = zm._f32;
const _u32 = zm._u32;
const isFinite = zm.isFinite;
const _i32 = zm._i32;

const wsk = @import("water_surface_kernels.zig");
const g = wsk.g;

const Kernel = fn (u32) void;

fn runAll(comptime kernel: Kernel) void {
    for (0..wsk.cell_count) |i| {
        kernel(_u32(i));
    }
}

fn resetHost(depth_m: f32) void {
    @memset(&g.B.u_a, 0.0);
    @memset(&g.B.u_b, 0.0);
    @memset(&g.B.u_c, 0.0);
    @memset(&g.B.foam_a, 0.0);
    @memset(&g.B.foam_b, 0.0);
    @memset(&g.B.depth, depth_m);
    @memset(&g.B.surface, .{ 0.0, 0.0, depth_m, 0.0 });
    @memset(&g.B.impulses, .{ 0.0, 0.0, 0.0, 0.0 });
    g.P = .{};
}

fn currentWaveAt(gx: u32, gy: u32) f32 {
    const slot: u32 = (g.P.wave_phase + 1) % 3;
    const idx: u32 = wsk.toroidalIndex(g.P.wrap_x, g.P.wrap_y, gx, gy);
    return switch (slot) {
        0 => g.B.u_a[idx],
        1 => g.B.u_b[idx],
        else => g.B.u_c[idx],
    };
}

fn stepSubstep(sub_idx: u32) void {
    g.P.substep_index = sub_idx;
    runAll(wsk.stepWave);
    g.P.wave_phase = (g.P.wave_phase + 1) % 3;
    g.P.step_index +%= 1;
}

fn stepFrame(substeps: u32) void {
    var s: u32 = 0;
    while (s < substeps) : (s += 1) {
        stepSubstep(s);
    }
    runAll(wsk.advectFoam);
    g.P.foam_phase ^= 1;
}

test "single drop expands as an isotropic symmetric circular ring with outward slopes" {
    resetHost(3.0);
    g.P.dt_sub = 1.0 / 120.0;
    g.P.dt_frame = 1.0 / 60.0;
    g.P.damping = 0.008;
    g.P.impulse_count = 1;
    // Drop a crisp stone splash directly at grid center (64.5, 64.5).
    g.B.impulses[0] = .{ 64.5, 64.5, 1.4, -0.14 };
    g.B.impulses[1] = .{ 0.45, 0.0, 0.0, 0.0 };

    stepFrame(2);
    // Clear impulse after first frame and let the circular ring propagate outward.
    g.P.impulse_count = 0;
    for (0..18) |_| {
        stepFrame(2);
    }

    // 4-way axial symmetry must hold tightly around (64, 64).
    const r_axial: u32 = 8;
    const u_e: f32 = currentWaveAt(64 + r_axial, 64);
    const u_w: f32 = currentWaveAt(64 - r_axial, 64);
    const u_n: f32 = currentWaveAt(64, 64 + r_axial);
    const u_s: f32 = currentWaveAt(64, 64 - r_axial);

    try expectApproxEqAbs(u_e, u_w, 1.0e-5);
    try expectApproxEqAbs(u_e, u_n, 1.0e-5);
    try expectApproxEqAbs(u_e, u_s, 1.0e-5);

    // Measure peak amplitude along the east ray and diagonal ray (45 deg) to verify isotropic expansion.
    var peak_axial: f32 = 0.0;
    var peak_axial_r: f32 = 0.0;
    for (3..24) |dr| {
        const a: f32 = @abs(currentWaveAt(64 + _u32(dr), 64));
        if (a > peak_axial) {
            peak_axial = a;
            peak_axial_r = _f32(dr);
        }
    }
    var peak_diag: f32 = 0.0;
    var peak_diag_r: f32 = 0.0;
    for (2..18) |dd| {
        const a: f32 = @abs(currentWaveAt(64 + _u32(dd), 64 + _u32(dd)));
        if (a > peak_diag) {
            peak_diag = a;
            peak_diag_r = _f32(dd) * 1.41421356;
        }
    }

    try expect(peak_axial > 0.004);
    try expect(peak_diag > 0.004);
    // 9-point isotropic Laplacian keeps axial and diagonal wave fronts within 1.5 cells of the same radius.
    try expect(@abs(peak_axial_r - peak_diag_r) <= 1.5);

    // Packed surface buffer must contain nonzero slopes and accurate depth.
    var max_slope: f32 = 0.0;
    for (3..24) |dr| {
        const surf: Vec = g.B.surface[wsk.toroidalIndex(0, 0, 64 + _u32(dr), 64)];
        max_slope = @max(max_slope, @abs(surf[0]));
        try expectApproxEqAbs(surf[2], 3.0, 1.0e-5);
    }
    try expect(max_slope > 0.01);
}

test "Neumann dry shoreline reflects waves constructively and never leaks onto dry land" {
    // First run an open-water reference from (64.5, 64.5) and record the height at (71, 64).
    resetHost(2.5);
    g.P.dt_sub = 1.0 / 120.0;
    g.P.damping = 0.008;
    g.P.impulse_count = 1;
    g.B.impulses[0] = .{ 64.5, 64.5, 1.3, 0.14 };
    g.B.impulses[1] = .{ 0.0, 0.0, 0.0, 0.0 };
    stepFrame(2);
    g.P.impulse_count = 0;

    var open_peak_at_71: f32 = 0.0;
    for (0..26) |_| {
        stepFrame(2);
        open_peak_at_71 = @max(open_peak_at_71, @abs(currentWaveAt(71, 64)));
    }

    // Now place a solid dry cliff wall at gx >= 72 (`depth = 0.0`) and repeat identically.
    resetHost(2.5);
    for (0..wsk.grid_dim) |gy| {
        for (72..wsk.grid_dim) |gx| {
            const idx: u32 = wsk.toroidalIndex(0, 0, _u32(gx), _u32(gy));
            g.B.depth[idx] = 0.0;
            g.B.surface[idx] = .{ 0.0, 0.0, 0.0, 0.0 };
        }
    }
    g.P.dt_sub = 1.0 / 120.0;
    g.P.damping = 0.008;
    g.P.impulse_count = 1;
    g.B.impulses[0] = .{ 64.5, 64.5, 1.3, 0.14 };
    g.B.impulses[1] = .{ 0.0, 0.0, 0.0, 0.0 };
    stepFrame(2);
    g.P.impulse_count = 0;

    var wall_peak_at_71: f32 = 0.0;
    for (0..26) |_| {
        stepFrame(2);
        wall_peak_at_71 = @max(wall_peak_at_71, @abs(currentWaveAt(71, 64)));
    }

    // Constructive Neumann reflection doubles pressure/amplitude right against the cliff face (`> 1.35x` open water).
    try expect(open_peak_at_71 > 0.004);
    try expect(wall_peak_at_71 > open_peak_at_71 * 1.35);

    // Zero leakage onto dry cliff cells.
    for (0..wsk.grid_dim) |gy| {
        for (72..wsk.grid_dim) |gx| {
            const idx: u32 = wsk.toroidalIndex(0, 0, _u32(gx), _u32(gy));
            try expect(g.B.u_a[idx] == 0.0);
            try expect(g.B.u_b[idx] == 0.0);
            try expect(g.B.u_c[idx] == 0.0);
            try expect(g.B.surface[idx][0] == 0.0);
            try expect(g.B.surface[idx][1] == 0.0);
            try expect(g.B.surface[idx][2] == 0.0);
            try expect(g.B.surface[idx][3] == 0.0);
        }
    }
}

test "outer sponge rim absorbs outgoing waves cleanly" {
    resetHost(3.5);
    g.P.dt_sub = 1.0 / 120.0;
    g.P.damping = 0.006;
    g.P.impulse_count = 1;
    // Start a sharp wave close to the west sponge boundary (gx = 11).
    g.B.impulses[0] = .{ 11.5, 64.5, 1.3, 0.16 };
    g.B.impulses[1] = .{ 0.0, 0.0, 0.0, 0.0 };
    stepFrame(2);
    g.P.impulse_count = 0;

    var initial_energy: f32 = 0.0;
    for (0..24) |gx| {
        const u: f32 = currentWaveAt(_u32(gx), 64);
        initial_energy += u * u;
    }

    for (0..60) |_| {
        stepFrame(2);
    }

    var late_sponge_energy: f32 = 0.0;
    for (0..12) |gx| {
        const u: f32 = currentWaveAt(_u32(gx), 64);
        late_sponge_energy += u * u;
    }

    try expect(initial_energy > 0.01);
    // Outgoing wave energy near the sponge border must have decayed by > 98%.
    try expect(late_sponge_energy < initial_energy * 0.02);
}

test "600-substep extreme impulse spam and rain stay strictly bounded and finite on 2-sub and 1-sub tiers" {
    const dt_cases: [2]f32 = .{ 1.0 / 120.0, 1.0 / 60.0 };
    for (dt_cases) |dt_sub| {
        resetHost(1.0);
        // Mix shallow 0.08 m shoals, deep 12.0 m basins, and dry rock pillars across the grid.
        for (0..wsk.grid_dim) |gy| {
            for (0..wsk.grid_dim) |gx| {
                const idx: u32 = wsk.toroidalIndex(0, 0, _u32(gx), _u32(gy));
                if (gx < 10 or (gx == 64 and gy == 64)) {
                    g.B.depth[idx] = 0.0;
                } else if (gx < 36) {
                    g.B.depth[idx] = 0.08;
                } else {
                    g.B.depth[idx] = 12.0;
                }
            }
        }
        g.P.dt_sub = dt_sub;
        g.P.dt_frame = 1.0 / 60.0;
        g.P.rain_amount = 1.0;
        g.P.wind_x = 1.4;
        g.P.wind_y = -0.9;
        g.P.impulse_count = wsk.max_impulses;
        for (0..wsk.max_impulses) |i| {
            const x: f32 = 20.0 + _f32(i) * 5.5;
            const y: f32 = 32.0 + _f32((i * 7) % 16) * 4.0;
            g.B.impulses[i * 2] = .{ x, y, 1.6, if ((i & 1) == 0) 0.28 else -0.28 };
            g.B.impulses[i * 2 + 1] = .{ 0.8, 3.0, -2.0, 1.0 };
        }

        // Run 600 substeps (300 frames at 2-sub or 600 frames at 1-sub) under full torture input.
        const subs_per_frame: u32 = if (dt_sub < 0.01) 2 else 1;
        const frames: u32 = 600 / subs_per_frame;
        for (0..frames) |_| {
            stepFrame(subs_per_frame);
        }

        var nonzero_waves: u32 = 0;
        for (0..wsk.cell_count) |idx| {
            const ua: f32 = g.B.u_a[idx];
            const ub: f32 = g.B.u_b[idx];
            const uc: f32 = g.B.u_c[idx];
            const fa: f32 = g.B.foam_a[idx];
            const fb: f32 = g.B.foam_b[idx];
            const sf: Vec = g.B.surface[idx];

            try expect(isFinite(ua) and @abs(ua) <= wsk.max_wave_height_m + 1.0e-5);
            try expect(isFinite(ub) and @abs(ub) <= wsk.max_wave_height_m + 1.0e-5);
            try expect(isFinite(uc) and @abs(uc) <= wsk.max_wave_height_m + 1.0e-5);
            try expect(isFinite(fa) and fa >= 0.0 and fa <= 1.0);
            try expect(isFinite(fb) and fb >= 0.0 and fb <= 1.0);
            try expect(isFinite(sf[0]) and isFinite(sf[1]) and isFinite(sf[2]) and isFinite(sf[3]));
            try expect(sf[3] >= 0.0 and sf[3] <= 1.0);
            if (@abs(uc) > 1.0e-4) {
                nonzero_waves += 1;
            }
        }
        try expect(nonzero_waves > 500);
    }
}

test "toroidal window shift preserves active world-space ripple without smearing and zeros newly entered strip" {
    resetHost(3.0);
    const old_ox: i32 = -20;
    const old_oy: i32 = 34;
    const old_wx: u32 = @intCast(@mod(old_ox, _i32(wsk.grid_dim)));
    const old_wy: u32 = @intCast(@mod(old_oy, _i32(wsk.grid_dim)));
    g.P.origin_x = old_ox;
    g.P.origin_y = old_oy;
    g.P.prev_origin_x = old_ox;
    g.P.prev_origin_y = old_oy;
    g.P.wrap_x = old_wx;
    g.P.wrap_y = old_wy;
    g.P.impulse_count = 1;
    // Inject a ripple at grid-local (64.5, 64.5) => world cell (44, 98).
    g.B.impulses[0] = .{ 64.5, 64.5, 1.5, 0.15 };
    g.B.impulses[1] = .{ 0.6, 0.0, 0.0, 0.0 };
    stepFrame(2);
    g.P.impulse_count = 0;
    stepFrame(2);

    const saved_wave: f32 = currentWaveAt(64, 64);
    try expect(@abs(saved_wave) > 0.01);

    // Seed sentinel junk into the toroidal slots that will become the newly entered east strip (gx = 124..127).
    const new_ox: i32 = old_ox + 4;
    const new_wx: u32 = @intCast(@mod(new_ox, _i32(wsk.grid_dim)));
    for (124..128) |gx| {
        const slot_idx: u32 = wsk.toroidalIndex(new_wx, old_wy, _u32(gx), 64);
        g.B.u_a[slot_idx] = 0.25;
        g.B.u_b[slot_idx] = 0.25;
        g.B.u_c[slot_idx] = 0.25;
        g.B.foam_a[slot_idx] = 0.9;
        g.B.foam_b[slot_idx] = 0.9;
    }

    // Shift origin east by +4 cells and run `clearShifted`.
    g.P.prev_origin_x = old_ox;
    g.P.prev_origin_y = old_oy;
    g.P.origin_x = new_ox;
    g.P.wrap_x = new_wx;
    g.P.reset_all = 0;
    runAll(wsk.clearShifted);

    // World cell (44, 98) is now at grid-local (60, 64) and must retain its exact bit-for-bit wave height!
    try expectApproxEqAbs(currentWaveAt(60, 64), saved_wave, 1.0e-7);

    // Newly entered east strip (gx = 124..127) must be strictly zeroed.
    for (124..128) |gx| {
        const slot_idx: u32 = wsk.toroidalIndex(new_wx, old_wy, _u32(gx), 64);
        try expect(g.B.u_a[slot_idx] == 0.0);
        try expect(g.B.u_b[slot_idx] == 0.0);
        try expect(g.B.u_c[slot_idx] == 0.0);
        try expect(g.B.foam_a[slot_idx] == 0.0);
        try expect(g.B.foam_b[slot_idx] == 0.0);
    }
}

test "creek mouth jet advects foam downstream and decays smoothly once turned off" {
    resetHost(2.0);
    g.P.dt_sub = 1.0 / 120.0;
    g.P.dt_frame = 1.0 / 60.0;
    g.P.wind_x = 0.6;
    g.P.wind_y = 0.0;
    g.P.foam_decay_rate = 0.35;
    g.P.impulse_count = 1;
    // Continuous eastbound waterfall cove delta jet at gx = 40.5, gy = 64.5.
    g.B.impulses[0] = .{ 40.5, 64.5, 2.2, 0.03 };
    g.B.impulses[1] = .{ 0.32, 3.0, 0.0, 1.0 };

    for (0..40) |_| {
        stepFrame(2);
    }

    var downstream_foam: f32 = 0.0;
    var upstream_foam: f32 = 0.0;
    for (43..56) |gx| {
        downstream_foam += g.B.surface[wsk.toroidalIndex(0, 0, _u32(gx), 64)][3];
    }
    for (25..38) |gx| {
        upstream_foam += g.B.surface[wsk.toroidalIndex(0, 0, _u32(gx), 64)][3];
    }
    try expect(downstream_foam > 1.2);
    try expect(downstream_foam > upstream_foam * 2.5);

    var total_foam_before: f32 = 0.0;
    for (0..wsk.cell_count) |idx| {
        total_foam_before += g.B.surface[idx][3];
    }

    // Shut off creek mouth impulse and advance 120 frames (2 s at decay 0.35/s => exp(-0.7) ~ 0.497).
    g.P.impulse_count = 0;
    for (0..120) |_| {
        stepFrame(2);
    }
    var total_foam_after: f32 = 0.0;
    for (0..wsk.cell_count) |idx| {
        total_foam_after += g.B.surface[idx][3];
    }
    try expect(total_foam_before > 5.0);
    try expect(total_foam_after < total_foam_before * 0.60);
}
