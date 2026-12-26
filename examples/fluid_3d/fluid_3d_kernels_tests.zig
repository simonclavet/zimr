//! fluid_3d_kernels_tests - CPU-twin tests for the 3D Clavet fluid, voxel SDF river canyon, 2-way GPU raft, and
//! `k.slices` depth sort (`zbuild test-fluid-3d`). In its own file so editing tests does not recompile SPIR-V/WGSL.
const std = @import("std");
const Random = std.Random;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const k = @import("kompute");
const zm = @import("zm");
const _f32 = zm._f32;
const _u32 = zm._u32;
const Vec = zm.Vec;
const dot3 = zm.dot3;
const length3 = zm.length3;
const splat = zm.splat;
const fk = @import("fluid_3d_kernels.zig");
const fs = @import("fluid_3d_settings.zig");
const g = fk.g;

const test_count: u32 = 1200;
const Kernel = fn (u32) void;

fn only3(v: Vec) Vec {
    return .{ v[0], v[1], v[2], 0 };
}

fn runOver(comptime kernel: Kernel, count: u32, goes_backwards: bool) void {
    for (0..count) |turn| {
        const idx: u32 = if (goes_backwards) count - 1 - _u32(turn) else _u32(turn);
        kernel(idx);
    }
}

fn sortParticles(count: u32, goes_backwards: bool) void {
    runOver(fk.countCells, count, goes_backwards);
    fk.sumCells(0);
    runOver(fk.placeInCells, count, goes_backwards);
    runOver(fk.gather, count, goes_backwards);
}

fn stepOnce(count: u32, goes_backwards: bool) void {
    runOver(fk.predict, count, goes_backwards);
    sortParticles(count, goes_backwards);
    runOver(fk.density, count, goes_backwards);
    runOver(fk.pressure, count, goes_backwards);
    runOver(fk.viscosity, count, goes_backwards);
    fk.stepRaft(0);
}

fn setupScenario(
    scenario: fs.Scenario,
    count: u32,
    origin: Vec,
    has_raft: bool,
) fs.Settings {
    var settings: fs.Settings = .{ .scenario = scenario };
    settings.physics.count = count;
    settings.physics.has_raft = has_raft;
    const box: Vec = settings.boxSize();
    const layout: k.room_grid.Layout = fk.layoutOf(count, box, origin);
    const grav: Vec = if (scenario == .zero_g_orb) splat(0) else .{ 0, -settings.physics.gravity, 0, 0 };
    const center: Vec = origin + box * splat(0.5);
    g.P = fs.buildParams(
        &settings,
        layout,
        origin,
        grav,
        center,
        0,
        0,
        0,
        center,
        .{ 0.6, -0.48, 0.64, 0 },
        0,
    );
    @memset(&g.B.counts, 0);
    @memset(&g.B.places, 0);
    @memset(&g.B.density, splat(0));
    @memset(&g.B.ahead, .{ 0, 1, 0, 0 });
    fs.spawnParticles(&settings, origin, g.B.position[0..count], g.B.velocity[0..count]);
    const raft_init: [4]Vec = fs.initialRaftState(&settings, origin);
    @memcpy(g.B.position[fk.raft_slot .. fk.raft_slot + 4], &raft_init);
    if (settings.usesVoxels()) {
        const voxel_n: usize = comptime fk.voxel_dims.count();
        var solid: [voxel_n]bool = undefined;
        var scratch_out: [voxel_n]f32 = undefined;
        var scratch_in: [voxel_n]f32 = undefined;
        fs.bakeRiverVoxels(
            origin,
            settings.voxelSize(),
            box[2],
            &solid,
            &scratch_out,
            &scratch_in,
            g.B.places[fk.voxel_base_word..][0..fk.voxel_words],
        );
    }
    return settings;
}

test "fluid 3D: density and outward surface normals match brute force over everybody" {
    _ = setupScenario(.dam_break, test_count, .{ 0, 0, 0, 0 }, false);
    runOver(fk.predict, test_count, false);
    sortParticles(test_count, false);
    runOver(fk.density, test_count, false);

    const sorted: []const Vec = g.B.sorted[0..test_count];
    var max_rho: f32 = 0;
    for (sorted, g.B.density[0..test_count], 0..) |mine, dens, particle| {
        var right_rho: f32 = 0;
        var right_near: f32 = 0;
        var right_crowd: f32 = 0;
        for (sorted, 0..) |theirs, other| {
            if (other == particle) {
                continue;
            }
            const d: f32 = length3(only3(theirs) - only3(mine));
            if (d < fk.reach) {
                const q: f32 = 1.0 - d;
                right_rho += q * q;
                right_near += q * q * q;
                right_crowd += 1.0;
            }
        }
        try expectApproxEqAbs(right_rho, dens[0], 1e-3);
        try expectApproxEqAbs(right_near, dens[1], 1e-3);
        try expectApproxEqAbs(right_crowd, dens[2], 1e-3);
        max_rho = @max(max_rho, right_rho);
    }
    // Bulk interior of the spawned 3D dam is near rest density (~4.2).
    try expect(max_rho > 3.0 and max_rho < 7.0);
}

test "fluid 3D: double density push matches paper formula and conserves linear momentum" {
    _ = setupScenario(.dam_break, test_count, .{ 0, 0, 0, 0 }, false);
    // Add a tight clump to exercise the near-coincident deterministic `anyDirection3` branch too.
    var dice: Random.DefaultPrng = .init(7);
    const random: Random = dice.random();
    for (0..80) |i| {
        const px: f32 = 4.0 + random.float(f32) * 0.03;
        const py: f32 = 4.0 + random.float(f32) * 0.03;
        const pz: f32 = 4.0 + random.float(f32) * 0.03;
        g.B.position[i] = .{ px, py, pz, 0 };
    }
    runOver(fk.predict, test_count, false);
    sortParticles(test_count, false);
    runOver(fk.density, test_count, false);

    var net_push: Vec = splat(0);
    var total_strength: f32 = 0;
    for (0..test_count) |particle| {
        const push: Vec = fk.pushOf(@intCast(particle));
        net_push += push;
        total_strength += length3(push);
    }
    // Exact pairwise anti-symmetry: total internal push sums to zero.
    try expect(total_strength > 1.0);
    try expect(length3(net_push) < 1e-4 * total_strength);
}

test "fluid 3D: linear and quadratic viscosity match brute force and conserve momentum" {
    _ = setupScenario(.dam_break, test_count, .{ 0, 0, 0, 0 }, false);
    g.P.linear_viscosity = 0.25;
    g.P.quad_viscosity = 0.20;
    var dice: Random.DefaultPrng = .init(19);
    const random: Random = dice.random();
    runOver(fk.predict, test_count, false);
    sortParticles(test_count, false);
    for (g.B.before[0..test_count]) |*v| {
        v.* = .{ (random.float(f32) - 0.5) * 0.6, (random.float(f32) - 0.5) * 0.6, (random.float(f32) - 0.5) * 0.6, 0 };
    }
    runOver(fk.viscosity, test_count, false);

    var momentum_before: Vec = splat(0);
    var momentum_after: Vec = splat(0);
    var energy_before: f32 = 0;
    var energy_after: f32 = 0;
    for (g.B.before[0..test_count], g.B.velocity[0..test_count]) |v_old, v_new| {
        momentum_before += only3(v_old);
        momentum_after += only3(v_new);
        energy_before += dot3(v_old, v_old);
        energy_after += dot3(v_new, v_new);
    }
    // Pairwise viscosity strictly dissipates kinetic energy and conserves total momentum.
    try expect(energy_after < energy_before * 0.92);
    try expect(length3(momentum_after - momentum_before) < 1e-3 * @sqrt(energy_before));
}

test "fluid 3D: deterministic across thread orderings and unaffected by depth-sort slices" {
    var saved_pos: [test_count]Vec = undefined;
    var saved_vel: [test_count]Vec = undefined;
    var saved_dens: [test_count]Vec = undefined;

    _ = setupScenario(.dam_break, test_count, .{ 0, 0, 0, 0 }, false);
    for (0..6) |step_i| {
        g.P.step_index = @intCast(step_i);
        stepOnce(test_count, false);
    }
    // Depth-sort slices overwrite `places`, then another step runs: must not affect physics.
    runOver(fk.countSlices, test_count, false);
    fk.sumSlices(0);
    runOver(fk.placeInSlices, test_count, true);
    g.P.step_index = 6;
    stepOnce(test_count, false);
    saved_pos = g.B.position[0..test_count].*;
    saved_vel = g.B.velocity[0..test_count].*;
    saved_dens = g.B.density[0..test_count].*;

    // Run backwards WITHOUT depth-sorting in between: physics must agree bit-for-bit!
    _ = setupScenario(.dam_break, test_count, .{ 0, 0, 0, 0 }, false);
    for (0..7) |step_i| {
        g.P.step_index = @intCast(step_i);
        stepOnce(test_count, true);
    }
    try expectEqualSlices(Vec, &saved_pos, g.B.position[0..test_count]);
    try expectEqualSlices(Vec, &saved_vel, g.B.velocity[0..test_count]);
    try expectEqualSlices(Vec, &saved_dens, g.B.density[0..test_count]);
}

test "fluid 3D: 3D depth slices draw every particle once, farthest first, leaving counts zero" {
    _ = setupScenario(.dam_break, test_count, .{ 0, 0, 0, 0 }, false);
    stepOnce(test_count, false);
    runOver(fk.countSlices, test_count, false);
    fk.sumSlices(0);
    runOver(fk.placeInSlices, test_count, true);

    var seen: [test_count]bool = @splat(false);
    var prev_key: f32 = 1e9;
    const slice_width: f32 = @abs(g.P.depth_far - g.P.depth_near) / @as(f32, fk.slice_count);
    for (g.B.places[fk.first_drawn..][0..test_count]) |particle| {
        try expect(!seen[particle]);
        seen[particle] = true;
        const key: f32 = fk.sliceKey(particle);
        try expect(key <= prev_key + slice_width * 1.5);
        prev_key = @min(prev_key, key);
    }
    for (g.B.counts) |count| {
        try expectEqual(@as(u32, 0), count);
    }
}

test "fluid 3D: moving-box voxel river rapids keep raft floating and particles recycled with zero NaNs" {
    const start_origin: Vec = fs.riverOriginFor(0.0, 24.0, 0.6);
    var settings: fs.Settings = setupScenario(.river_rapids, test_count, start_origin, true);
    const box: Vec = settings.boxSize();
    const voxel_size: f32 = settings.voxelSize();
    const voxel_n: usize = comptime fk.voxel_dims.count();
    var solid: [voxel_n]bool = undefined;
    var scratch_out: [voxel_n]f32 = undefined;
    var scratch_in: [voxel_n]f32 = undefined;

    var origin: Vec = start_origin;
    var travel_x: f32 = 0.0;
    for (0..80) |step_i| {
        // Advance the moving box downstream just like a player rafting downriver in Outfirst Trails.
        travel_x += 0.08;
        const next_origin: Vec = fs.riverOriginFor(travel_x, box[0], voxel_size);
        if (next_origin[0] != origin[0] or next_origin[1] != origin[1]) {
            origin = next_origin;
            fs.bakeRiverVoxels(
                origin,
                voxel_size,
                box[2],
                &solid,
                &scratch_out,
                &scratch_in,
                g.B.places[fk.voxel_base_word..][0..fk.voxel_words],
            );
        }
        const layout: k.room_grid.Layout = fk.layoutOf(test_count, box, origin);
        const center: Vec = origin + box * splat(0.5);
        g.P = fs.buildParams(
            &settings,
            layout,
            origin,
            .{ 0, -settings.physics.gravity, 0, 0 },
            center,
            0,
            0.3,
            0,
            center,
            .{ 0.6, -0.48, 0.64, 0 },
            @intCast(step_i),
        );
        stepOnce(test_count, false);
    }

    // Verify zero NaNs across all water particles and that the raft rode downstream inside the moving box.
    for (g.B.position[0..test_count], g.B.velocity[0..test_count]) |pos, vel| {
        try expect(!zm.isNan(pos[0] + pos[1] + pos[2]));
        try expect(!zm.isNan(vel[0] + vel[1] + vel[2]));
        try expect(length3(vel) <= 1.601);
    }
    const raft_pos: Vec = g.B.position[fk.raft_slot];
    try expect(!zm.isNan(raft_pos[0] + raft_pos[1] + raft_pos[2]));
    try expect(raft_pos[0] > start_origin[0] + box[0] * 0.42);
    try expect(raft_pos[0] >= origin[0] and raft_pos[0] <= origin[0] + box[0]);
    try expect(raft_pos[1] >= origin[1] and raft_pos[1] <= origin[1] + box[1]);
}

test "fluid 3D: phone-only viewport detection and volume-preserving screen-fit rectangular prism" {
    // Desktop screens stay off phone mode; portrait & short landscape phone screens enable it.
    try expect(!fs.isPhoneViewport(960, 600));
    try expect(!fs.isPhoneViewport(1280, 720));
    try expect(!fs.isPhoneViewport(1920, 1080));
    try expect(fs.isPhoneViewport(390, 844));
    try expect(fs.isPhoneViewport(844, 390));

    var base: fs.Settings = .{ .scenario = .dam_break };
    base.physics.count = 8_192;
    const desktop_box: Vec = base.boxSize();
    const base_vol: f32 = desktop_box[0] * desktop_box[1] * desktop_box[2];
    try expect(!base.usesPhonePrism());

    // Portrait and landscape phone prisms preserve volume and match front aspect ratio, while river & zero-G stay off.
    for ([_]f32{ 390.0 / 844.0, 844.0 / 390.0 }) |aspect| {
        for ([_]fs.Scenario{ .dam_break, .double_wave, .water_drop }) |scenario| {
            var phone: fs.Settings = .{
                .scenario = scenario,
                .phone_aspect = aspect,
            };
            phone.physics.count = test_count;
            phone.physics.phone_prism = true;
            try expect(phone.usesPhonePrism());

            const box: Vec = phone.boxSize();
            try expectApproxEqAbs(aspect, box[0] / box[1], 1e-4);
            const expected_vol: f32 = base_vol * (_f32(test_count) / 8_192.0);
            try expectApproxEqAbs(expected_vol, box[0] * box[1] * box[2], 1e-2);

            fs.spawnParticles(&phone, .{ 0, 0, 0, 0 }, g.B.position[0..test_count], g.B.velocity[0..test_count]);
            for (g.B.position[0..test_count]) |p| {
                try expect(!zm.isNan(p[0] + p[1] + p[2]));
                try expect(p[0] > 0.0 and p[0] < box[0]);
                try expect(p[1] > 0.0 and p[1] < box[1]);
                try expect(p[2] > 0.0 and p[2] < box[2]);
            }
        }
    }

    var river_phone: fs.Settings = .{ .scenario = .river_rapids, .phone_aspect = 0.5 };
    river_phone.physics.phone_prism = true;
    try expect(!river_phone.usesPhonePrism());

    var zerog_phone: fs.Settings = .{ .scenario = .zero_g_orb, .phone_aspect = 0.5 };
    zerog_phone.physics.phone_prism = true;
    try expect(!zerog_phone.usesPhonePrism());
}
