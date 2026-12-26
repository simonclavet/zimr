//! examples/cubyz/stream_fluid_kernels_tests.zig - CPU-twin tests for `stream_fluid_kernels.zig`
//! (Z-up Clavet 3D fluid, `k.voxel_field` terrain & live damming SDF, dynamic `WaterObstacle` capsules,
//! sliding-box shift + upstream emitter recycling, and `k.slices` back-to-front depth sort).
//! Kept in its own file so editing tests never recompiles SPIR-V/WGSL compute kernels.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

const k = @import("kompute");
const zm = @import("zm");
const Vec = zm.Vec;
const _f32 = zm._f32;
const _u32 = zm._u32;
const dot3 = zm.dot3;
const isFinite = zm.isFinite;

const sfk = @import("stream_fluid_kernels.zig");
const g = sfk.g;

const test_count: u32 = 256;
const Kernel = fn (u32) void;

fn runOver(comptime kernel: Kernel, count: u32) void {
    for (0..count) |i| {
        kernel(_u32(i));
    }
}

fn resetHostBuffers() void {
    @memset(&g.B.position, .{ 0, 0, 0, 0 });
    @memset(&g.B.velocity, .{ 0, 0, 0, 0 });
    @memset(&g.B.ahead, .{ 0, 0, 0, 0 });
    @memset(&g.B.sorted, .{ 0, 0, 0, 0 });
    @memset(&g.B.before, .{ 0, 0, 0, 0 });
    @memset(&g.B.density, .{ 0, 0, 0, 0 });
    @memset(&g.B.counts, 0);
    @memset(&g.B.places, 0);
}

fn defaultTestParams(count: u32, reach_m: f32) sfk.Params {
    const grid: k.room_grid.Layout = sfk.layoutOf(count, reach_m);
    return .{
        .count = count,
        .columns = grid.columns,
        .rows = grid.rows,
        .layers = grid.layers,
        .cell_x = grid.cell_size[0],
        .cell_y = grid.cell_size[1],
        .cell_z = grid.cell_size[2],
        .reach_m = reach_m,
        .gravity_z = -0.0024,
        .flow_x = 0.0006,
        .flow_y = 0.0,
        .lake_cutoff_z = 1.5,
        .has_voxels = 1,
        .emitter_count = 1,
        .emit0_x = 4.0,
        .emit0_y = 12.0,
        .emit0_z = 11.0,
        .emit0_hw = 0.85,
        .emit0_vx = 0.05,
        .emit0_vy = 0.0,
        .emit0_vz = -0.01,
    };
}

fn stepOnce() void {
    const count: u32 = g.P.count;
    runOver(sfk.predict, count);
    runOver(sfk.countCells, count);
    sfk.sumCells(0);
    runOver(sfk.placeInCells, count);
    runOver(sfk.gather, count);
    runOver(sfk.density, count);
    runOver(sfk.pressure, count);
    runOver(sfk.viscosity, count);
    g.P.step_index +%= 1;
    g.P.shift_x = 0.0;
    g.P.shift_y = 0.0;
    g.P.shift_z = 0.0;
}

fn bakeWaterfallTestSdf(allocator: Allocator, out_places: []u32, with_dam: bool) !void {
    const total: usize = sfk.voxel_dims.count();
    const solids: []bool = try allocator.alloc(bool, total);
    defer allocator.free(solids);
    const scratch_out: []f32 = try allocator.alloc(f32, total);
    defer allocator.free(scratch_out);
    const scratch_in: []f32 = try allocator.alloc(f32, total);
    defer allocator.free(scratch_in);

    // Build a stepped waterfall shelf (`x < 7 m` at `z <= 9.5 m`) plunging down to a flat basin (`z <= 2.5 m`)
    // plus side canyon walls (`|y - 12| > 4 m`). Optionally drop a 4 m tall stone dam across `x in [11, 13]`.
    for (0..sfk.voxel_dims.layers) |lz| {
        const z_m: f32 = (_f32(lz) + 0.5) * sfk.sdf_voxel_m;
        for (0..sfk.voxel_dims.rows) |ry| {
            const y_m: f32 = (_f32(ry) + 0.5) * sfk.sdf_voxel_m;
            for (0..sfk.voxel_dims.columns) |cx| {
                const x_m: f32 = (_f32(cx) + 0.5) * sfk.sdf_voxel_m;
                const bed_z: f32 = if (x_m < 7.0) 9.5 else 2.5;
                const is_wall: bool = @abs(y_m - 12.0) > 4.0;
                const is_dam: bool = with_dam and x_m >= 11.0 and x_m <= 13.0 and z_m <= 6.2;
                const idx: usize = (lz * sfk.voxel_dims.rows + ry) * sfk.voxel_dims.columns + cx;
                solids[idx] = z_m <= bed_z or is_wall or is_dam;
            }
        }
    }
    k.voxel_field.bakeFromSolids(
        solids,
        sfk.voxel_dims,
        sfk.voxel_max_dist,
        scratch_out,
        scratch_in,
        out_places[sfk.voxel_base_word..][0..sfk.voxel_words],
    );
}

fn seedWaterfallParticles(count: u32) void {
    for (0..count) |i| {
        const fi: f32 = _f32(i);
        const row: f32 = _f32(i % 8) - 3.5;
        const col: f32 = _f32((i / 8) % 8);
        const layer: f32 = _f32(i / 64);
        g.B.position[i] = .{ 4.5 + col * 0.45, 12.0 + row * 0.28, 10.2 + layer * 0.42 + 0.01 * @mod(fi, 3.0), 0.1 };
        g.B.velocity[i] = .{ 0.09, 0.0, -0.02, 0.09 };
    }
}

test "stream_fluid: waterfall plunges over voxel SDF ledge, builds impact foam, and stays finite" {
    resetHostBuffers();
    g.P = defaultTestParams(test_count, 0.85);
    try bakeWaterfallTestSdf(testing_allocator, &g.B.places, false);
    seedWaterfallParticles(test_count);

    for (0..80) |_| {
        stepOnce();
    }

    var fell_to_basin: u32 = 0;
    var foamy_count: u32 = 0;
    for (0..test_count) |i| {
        inline for (0..4) |lane| {
            try expect(isFinite(g.B.position[i][lane]));
            try expect(isFinite(g.B.velocity[i][lane]));
        }
        // Particles should never tunnel below the basin floor (`2.5 m`) nor explode skyward above the crest!
        try expect(g.B.position[i][2] >= 1.8);
        try expect(g.B.position[i][2] <= 13.0);
        if (g.B.position[i][0] > 7.5 and g.B.position[i][2] < 6.0) {
            fell_to_basin += 1;
        }
        if (g.B.position[i][3] > 0.30) {
            foamy_count += 1;
        }
    }
    try expect(fell_to_basin > 60);
    try expect(foamy_count > 30);

    for (g.B.counts) |c| {
        try expectEqual(@as(u32, 0), c);
    }
}

test "stream_fluid: player capsule obstacle parts water and raises splash foam" {
    resetHostBuffers();
    g.P = defaultTestParams(test_count, 0.85);
    g.P.has_voxels = 0;
    g.P.gravity_z = 0.0;
    g.P.flow_x = 0.0;
    g.P.obstacle_count = 1;
    g.P.obs0_cx = 12.0;
    g.P.obs0_cy = 12.0;
    g.P.obs0_cz = 8.0;
    g.P.obs0_rad = 0.65;
    g.P.obs0_ax = 0.0;
    g.P.obs0_ay = 0.0;
    g.P.obs0_az = 1.0;
    g.P.obs0_hl = 0.9;
    g.P.obs0_vx = 0.08;

    for (0..test_count) |i| {
        const ix: f32 = _f32(i % 8) - 3.5;
        const iy: f32 = _f32((i / 8) % 8) - 3.5;
        const iz: f32 = _f32(i / 64) - 1.5;
        g.B.position[i] = .{ 12.0 + ix * 0.22, 12.0 + iy * 0.22, 8.0 + iz * 0.35, 0.0 };
        g.B.velocity[i] = .{ 0.0, 0.0, 0.0, 0.0 };
    }

    for (0..6) |_| {
        stepOnce();
    }

    var outside_core: u32 = 0;
    var splashed: u32 = 0;
    for (0..test_count) |i| {
        const dx: f32 = g.B.position[i][0] - 12.0;
        const dy: f32 = g.B.position[i][1] - 12.0;
        const rad_xy: f32 = @sqrt(dx * dx + dy * dy);
        if (rad_xy >= 0.55) {
            outside_core += 1;
        }
        if (g.B.position[i][3] > 0.15) {
            splashed += 1;
        }
    }
    try expect(outside_core > test_count - 16);
    try expect(splashed > 20);
}

test "stream_fluid: sliding box shift translates particles and recycles exited ones to emitter" {
    resetHostBuffers();
    g.P = defaultTestParams(test_count, 0.85);
    g.P.has_voxels = 0;
    g.P.gravity_z = 0.0;
    g.P.flow_x = 0.0;
    g.P.emit0_x = 18.0;
    g.P.emit0_y = 12.0;
    g.P.emit0_z = 8.0;
    g.P.emit0_hw = 0.5;
    g.P.emit0_vx = -0.05;

    for (0..test_count) |i| {
        const is_exiting: bool = i < test_count / 2;
        g.B.position[i] = .{
            if (is_exiting) 1.0 else 12.0,
            8.0 + _f32(i % 16) * 0.4,
            6.0 + _f32((i / 16) % 8) * 0.5,
            0.0,
        };
        g.B.velocity[i] = .{ 0.0, 0.0, 0.0, 0.0 };
    }

    g.P.shift_x = 2.0;
    stepOnce();

    var recycled_to_emitter: u32 = 0;
    var shifted_in_place: u32 = 0;
    for (0..test_count) |i| {
        if (g.B.position[i][0] > 16.0 and g.B.position[i][0] < 20.0) {
            recycled_to_emitter += 1;
        } else if (g.B.position[i][0] > 8.5 and g.B.position[i][0] < 11.5) {
            shifted_in_place += 1;
        }
    }
    try expectEqual(test_count / 2, recycled_to_emitter);
    try expectEqual(test_count / 2, shifted_in_place);
}

test "stream_fluid: live stone dam in voxel SDF holds water back compared to open chute" {
    var open_past_dam: u32 = 0;
    var dam_past_dam: u32 = 0;
    for ([_]bool{ false, true }) |with_dam| {
        resetHostBuffers();
        g.P = defaultTestParams(test_count, 0.85);
        try bakeWaterfallTestSdf(testing_allocator, &g.B.places, with_dam);
        for (0..test_count) |i| {
            const ix: f32 = _f32(i % 8);
            const iy: f32 = _f32((i / 8) % 8) - 3.5;
            const iz: f32 = _f32(i / 64);
            g.B.position[i] = .{ 8.2 + ix * 0.25, 12.0 + iy * 0.4, 3.2 + iz * 0.35, 0.0 };
            g.B.velocity[i] = .{ 0.24, 0.0, 0.0, 0.24 };
        }
        for (0..22) |_| {
            stepOnce();
        }
        var past: u32 = 0;
        for (0..test_count) |i| {
            if (g.B.position[i][0] > 13.0) {
                past += 1;
            }
        }
        if (with_dam) {
            dam_past_dam = past;
        } else {
            open_past_dam = past;
        }
    }
    try expect(open_past_dam > 100);
    try expect(dam_past_dam * 3 < open_past_dam);
}

test "stream_fluid: k.slices produces exact back-to-front permutation and clears counts" {
    resetHostBuffers();
    g.P = defaultTestParams(test_count, 0.85);
    g.P.look_x = 1.0;
    g.P.look_y = 0.0;
    g.P.look_z = 0.0;
    g.P.center_x = 12.0;
    g.P.center_y = 12.0;
    g.P.center_z = 8.0;
    g.P.depth_far = 14.0;
    g.P.depth_near = -14.0;

    for (0..test_count) |i| {
        g.B.position[i] = .{ 2.0 + _f32((i * 37) % test_count) * (20.0 / _f32(test_count)), 12.0, 8.0, 0.0 };
    }

    runOver(sfk.countSlices, test_count);
    sfk.sumSlices(0);
    runOver(sfk.placeInSlices, test_count);

    var seen: [test_count]bool = @splat(false);
    var prev_key: f32 = 1.0e9;
    const look: Vec = .{ 1, 0, 0, 0 };
    for (0..test_count) |rank| {
        const slot: u32 = g.B.places[sfk.first_drawn + rank];
        try expect(slot < test_count);
        try expect(!seen[slot]);
        seen[slot] = true;
        const key: f32 = dot3(g.B.position[slot] - Vec{ 12, 12, 8, 0 }, look);
        try expect(key <= prev_key + 0.05);
        prev_key = key;
    }
    for (g.B.counts[0..sfk.slice_count]) |c| {
        try expectEqual(@as(u32, 0), c);
    }
}
