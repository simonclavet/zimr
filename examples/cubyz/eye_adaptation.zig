//! How the eye gets used to the shade (`examples/cubyz/eye_adaptation.zig`): under thick crowns by day the picture
//! becomes brighter, so that the woods can be read and a sunlit clearing dazzles. `ClientApp.updateFrame` steps it, and
//! `WorldRenderer.renderWorld` multiplies the finished picture with its exposure.
//!
//! What counts is how much of the sky is open over the eye. One look a frame, in one of 16 fixed directions, walks from
//! block to block until something is in its way; the share of the open directions is what the eye gets used to. One
//! more look goes to the sun: what the hand holds shines only where the sun comes through.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");
const _f32 = zm._f32;
const _f64 = zm._f64;
const _i32 = zm._i32;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const exp = zm.exp;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const items = @import("items.zig");
const voxel = @import("voxel.zig");
const world_sim = @import("world_sim.zig");

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

const look_count: usize = 16;
/// How far a look goes. What is farther away leaves the eye in the open.
const look_m: f32 = 12.0;
/// A low sun comes through between trunks that stand farther away.
const look_to_sun_m: f32 = 40.0;
/// The hand steps into the sun, or out of it, in about this time.
const sun_settling_s: f32 = 0.12;
/// How much of the sky's light is left on the ground under a closed roof, as `meshing.ChunkLight` spreads it: it comes
/// in from the side. Where this share of the sky is open, hardly any is missing.
const light_under_roof: f32 = 0.6;
const open_enough: f32 = 0.2;
/// After this long the eye has gone two thirds of the way to the new light.
const settling_s: f32 = 1.2;
/// How much brighter the picture is where no sky is open at noon.
const most_gain: f32 = 0.9;

/// The directions are spread evenly over the sky, as the ground sees it: more of them toward the top.
fn lookDirection(which: usize) [3]f32 {
    const up: f32 = sqrt(1.0 - (_f32(which) + 0.5) / _f32(look_count));
    const across: f32 = sqrt(1.0 - up * up);
    const angle: f32 = _f32(which) * 2.399963;
    return .{ across * cosRad(angle), across * sinRad(angle), up };
}

/// Whether nothing but air and water lies on the way. Land that is not there is open.
fn isSkyOpen(
    world: *const world_sim.ServerWorld,
    eye: [3]f64,
    direction: [3]f32,
    reach_m: f32,
) bool {
    const step_count: usize = @ceil(reach_m * voxel.blocks_per_m);
    for (1..step_count + 1) |which| {
        const along_m: f32 = _f32(which) * voxel.block_m;
        const place: [3]i32 = voxel.blockAt(.{
            eye[0] + _f64(direction[0] * along_m),
            eye[1] + _f64(direction[1] * along_m),
            eye[2] + _f64(direction[2] * along_m),
        });
        const block: voxel.Block = world.getLoadedBlock(place[0], place[1], place[2]) orelse continue;
        if (!block.isAir() and !world.block_registry.blockSpec(block.typ).is_fluid) {
            return false;
        }
    }
    return true;
}

pub const EyeAdaptation = struct {
    /// Which directions met nothing the last time.
    is_open: [look_count]bool = @splat(true),
    next_look: usize = 0,
    /// The share of the sky that the eye is used to, from 0 to 1.
    open_sky: f32 = 1.0,
    /// How much of the sun reaches the eye, from 0 to 1.
    sun_share: f32 = 1.0,
    has_looked: bool = false,

    /// Looks once more from `eye`, in meters, and lets the eye get used to the light for `elapsed_s`. The first time it
    /// looks everywhere at once, and the eye is used to what it finds. `toward_sun` has length one; at night it leads
    /// into the ground.
    pub fn step(
        self: *EyeAdaptation,
        world: *const world_sim.ServerWorld,
        eye: [3]f64,
        toward_sun: [3]f32,
        elapsed_s: f32,
    ) void {
        const is_in_sun: bool = isSkyOpen(world, eye, toward_sun, look_to_sun_m);
        const sun_settled: f32 = if (self.has_looked) 1.0 - exp(-elapsed_s / sun_settling_s) else 1.0;
        self.sun_share += (_f32(@intFromBool(is_in_sun)) - self.sun_share) * sun_settled;
        const looks: usize = if (self.has_looked) 1 else look_count;
        for (0..looks) |_| {
            self.is_open[self.next_look] = isSkyOpen(world, eye, lookDirection(self.next_look), look_m);
            self.next_look = (self.next_look + 1) % look_count;
        }
        var open_count: u32 = 0;
        for (self.is_open) |is_open| {
            open_count += @intFromBool(is_open);
        }
        const share: f32 = _f32(open_count) / _f32(look_count);
        const settled: f32 = if (self.has_looked) 1.0 - exp(-elapsed_s / settling_s) else 1.0;
        self.open_sky += (share - self.open_sky) * settled;
        self.has_looked = true;
    }

    /// The light of the sky around the eye, from 0 to 1, as it lies on the land there.
    pub fn skyLight(self: *const EyeAdaptation) f32 {
        return light_under_roof + (1.0 - light_under_roof) * clamp01(self.open_sky / open_enough);
    }

    /// What the picture's light is multiplied with: 1 in the open and at night. `day_brightness` is 1 at noon.
    /// `fire_light` is 1 right beside a fire: whoever looks into flames does not get used to the shade around them.
    pub fn exposure(
        self: *const EyeAdaptation,
        day_brightness: f32,
        fire_light: f32,
    ) f32 {
        const daylight: f32 = clamp01((day_brightness - 0.22) / 0.78);
        return 1.0 + most_gain * (1.0 - self.open_sky) * daylight * (1.0 - clamp01(fire_light));
    }
};

test "the eye gets used to a roof over it, by day and at any frame rate" {
    var blocks: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = .init(testing_allocator);
    defer items_reg.deinit();
    var world: world_sim.ServerWorld = .init(testing_allocator, 7, &blocks, &items_reg);
    defer world.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(testing_allocator);
    defer vfs.deinit();

    // High in the air over one chunk, a roof of leaves 4 m above the eye covers the half where x is positive.
    const corner: [3]i32 = .{ 0, 0, 640 };
    for ([_]i32{ -32, 0 }) |x| {
        for ([_]i32{ -32, 0 }) |y| {
            for ([_]i32{ 0, 32 }) |z| {
                const place: [3]i32 = .{ corner[0] + x, corner[1] + y, corner[2] + z };
                _ = try world.getOrGenerateChunk(&vfs, .fromWorldPos(place, .lod_1));
            }
        }
    }
    const eye: [3]f64 = .{ 0.01, 0.01, (_f64(corner[2]) + 6.5) / voxel.blocks_per_m };
    for (0..64 * 32) |which| {
        const place: [3]i32 = .{ _i32(which / 64), _i32(which % 64) - 32, corner[2] + 18 };
        try world.setBlock(&vfs, place[0], place[1], place[2], .fromType(blocks.built_ins.oak_leaves));
    }

    // The sun stands over the covered half, 45 degrees high, and then over the open one.
    const over_roof: [3]f32 = .{ 0.7071, 0.0, 0.7071 };
    const over_open: [3]f32 = .{ -0.7071, 0.0, 0.7071 };
    var fast: EyeAdaptation = .{};
    fast.step(&world, .{ eye[0], eye[1], eye[2] + 100.0 }, over_roof, 0.0);
    try expectEqual(1.0, fast.open_sky);
    try expectEqual(1.0, fast.exposure(1.0, 0.0));
    try expectEqual(1.0, fast.sun_share);
    try expectEqual(1.0, fast.skyLight());
    var slow: EyeAdaptation = fast;
    // Half the sky is covered, or a little less: a flat look passes under the roof's far edge.
    for (0..240 * 8) |_| {
        fast.step(&world, eye, over_roof, 1.0 / 240.0);
    }
    for (0..20 * 8) |_| {
        slow.step(&world, eye, over_roof, 1.0 / 20.0);
    }
    try expect(fast.open_sky > 0.40 and fast.open_sky < 0.70);
    try expect(@abs(fast.open_sky - slow.open_sky) < 0.01);
    // Brighter by day, and as it was at night.
    try expect(fast.exposure(1.0, 0.0) > 1.25 and fast.exposure(1.0, 0.0) < 1.55);
    try expectEqual(1.0, fast.exposure(0.22, 0.0));
    // The nearer the fire, the less of it.
    try expectEqual(1.0, fast.exposure(1.0, 1.0));
    try expect(fast.exposure(1.0, 0.5) > 1.0 and fast.exposure(1.0, 0.5) < fast.exposure(1.0, 0.0));
    // The hand lies in the roof's shade, and shines again soon after the sun has gone around.
    try expect(fast.sun_share < 0.01 and slow.sun_share < 0.01);
    fast.step(&world, eye, over_open, 1.0 / 240.0);
    try expect(fast.sun_share < 0.1);
    for (0..240) |_| {
        fast.step(&world, eye, over_open, 1.0 / 240.0);
    }
    try expect(fast.sun_share > 0.99);
    try expectEqual(1.0, fast.skyLight());
    const under_leaves: EyeAdaptation = .{ .open_sky = 0.05 };
    try expect(under_leaves.skyLight() > light_under_roof and under_leaves.skyLight() < 0.75);

    // The first look finds at once what the eye would be used to.
    var first: EyeAdaptation = .{};
    first.step(&world, eye, over_roof, 0.0);
    try expect(@abs(first.open_sky - fast.open_sky) < 0.01);
    try expectEqual(0.0, first.sun_share);
}
