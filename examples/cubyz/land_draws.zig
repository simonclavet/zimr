//! examples/cubyz/land_draws.zig - which faces of a chunk a pass over the land draws, and when its shadows are drawn.
//!
//! In thick woods more than a million faces lie around the player. Each of them costs the GPU six vertices, even one
//! that points away and covers no pixel, and a phone feels that most. But a chunk's faces lie in the arena one
//! direction after the other (`meshing.meshChunk`), so `WorldRenderer.renderWorld` leaves out whole directions: those
//! that point away from the eye and, in the shadow map, away from the light. The picture stays the same.
//!
//! The shadow map shows land that stands still, under a sun that creeps. It is drawn again only when the eye has gone
//! on, the tips of the shadows have, or the land has changed, and then not for some frames.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");
const Vec3 = zm.Vec3;
const _i32 = zm._i32;
const distance = zm.distance;
const _f32 = zm._f32;
const cosRad = zm.cosRad;
const hypot = zm.hypot;
const normalize = zm.normalize;
const sinRad = zm.sinRad;
const backcountry = @import("backcountry.zig");
const items = @import("items.zig");
const meshing = @import("meshing.zig");
const voxel = @import("voxel.zig");
const world_sim = @import("world_sim.zig");

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;
const Random = std.Random;
const eql = std.mem.eql;

/// Where the faces of each direction end among the faces of a chunk, in the order of `voxel.Neighbor.all`.
pub const DirectionEnds = [voxel.Neighbor.all.len]u32;

/// One yes or no for each direction, in the same order.
pub const Directions = [voxel.Neighbor.all.len]bool;

/// Faces that lie one after the other.
pub const Run = struct {
    first: u32,
    count: u32,
};

/// Between two runs lies a direction that is left out, so there are never more.
pub const most_runs: usize = 3;

/// A face this close to the plane of the eye is drawn: rounding may have put it on the other side.
const margin_m: f32 = 0.05;

/// The shadow map is drawn again when the eye has gone so far from where it was drawn around, ...
const shadow_step_m: f32 = 1.5;
/// ... the tips of the shadows have gone on so far for each meter of height of what casts them (a tree of ten meters:
/// 7 cm), ...
const shadow_tip_step: f32 = 0.007;
/// ... or the land has changed, but not sooner than so many frames after the last time.
const frames_between_shadows: u32 = 6;
/// The moon has taken the sun's place: this cannot wait.
const other_light_rad: f32 = 0.1;

/// The sun and the moon go down to the horizon, but their shadows would then have no end. So the light is held at this
/// height: the `z` of the vector that points at it (`renderer.computeTexelSnappedLightVp`).
pub const lowest_light_z: f32 = 0.16;

/// Finds where each direction ends. `faces` lie as the mesher left them.
pub fn directionEnds(faces: []const meshing.FaceData) DirectionEnds {
    var ends: DirectionEnds = @splat(0);
    for (faces) |face| {
        ends[(face.word0 >> 15) & 7] += 1;
    }
    for (ends[0 .. ends.len - 1], ends[1..]) |before, *end| {
        end.* += before;
    }
    return ends;
}

/// The directions that somebody at `eye` can see in the box from `low` to `high`, all in meters.
pub fn seenFrom(eye: Vec3, low: Vec3, high: Vec3) Directions {
    return .{
        eye[2] > low[2] - margin_m,
        eye[2] < high[2] + margin_m,
        eye[0] > low[0] - margin_m,
        eye[0] < high[0] + margin_m,
        eye[1] > low[1] - margin_m,
        eye[1] < high[1] + margin_m,
    };
}

/// The directions that a light shines on. `toward_light` points at it.
pub fn litFrom(toward_light: Vec3) Directions {
    return .{
        toward_light[2] > 0.0,
        toward_light[2] < 0.0,
        toward_light[0] > 0.0,
        toward_light[0] < 0.0,
        toward_light[1] > 0.0,
        toward_light[1] < 0.0,
    };
}

/// Puts the faces of the wanted directions into as few runs as they lie in, and returns how many runs those are.
pub fn runsOf(
    ends: DirectionEnds,
    is_wanted: Directions,
    out_runs: *[most_runs]Run,
) usize {
    var count: usize = 0;
    var first: u32 = 0;
    for (ends, is_wanted) |end, wanted| {
        if (wanted and end > first) {
            const goes_on: bool = count > 0 and out_runs[count - 1].first + out_runs[count - 1].count == first;
            if (goes_on) {
                out_runs[count - 1].count += end - first;
            } else {
                out_runs[count] = .{ .first = first, .count = end - first };
                count += 1;
            }
        }
        first = end;
    }
    return count;
}

/// One of `part_count` parts of a run, which together are the run. A part of a short one can be empty.
pub fn partOf(run: Run, part: u32, part_count: u32) Run {
    const first: u32 = run.count * part / part_count;
    const end: u32 = run.count * (part + 1) / part_count;
    return .{ .first = run.first + first, .count = end - first };
}

/// What a shadow map is drawn from.
pub const ShadowView = struct {
    /// In meters from `floating_origin`.
    eye: Vec3,
    toward_light: Vec3,
    floating_origin: [3]i32,
    /// Goes up with each change of the land that is drawn.
    land_change: u64,
};

/// How far the tip of a shadow goes, for each meter of height of what casts it, when the light turns. Both vectors
/// point at the light and have a length of 1.
///
/// The same turn moves the shadows of an evening much farther than those of noon: with the sun at 15 degrees 15 times
/// as far as when it stands overhead.
fn tipStep(old_light: Vec3, new_light: Vec3) f32 {
    const old_z: f32 = @max(old_light[2], lowest_light_z);
    const new_z: f32 = @max(new_light[2], lowest_light_z);
    return hypot(new_light[0] / new_z - old_light[0] / old_z, new_light[1] / new_z - old_light[1] / old_z);
}

/// Whether the shadow map has to be drawn again. `shown` is what it was drawn from, `frames_since` frames ago.
pub fn isShadowDue(shown: ?ShadowView, wished: ShadowView, frames_since: u32) bool {
    const old: ShadowView = shown orelse return true;
    // Meters from another origin: the whole map would lie in a wrong place.
    if (!eql(i32, &old.floating_origin, &wished.floating_origin)) {
        return true;
    }
    if (distance(old.toward_light, wished.toward_light) > other_light_rad) {
        return true;
    }
    if (frames_since < frames_between_shadows) {
        return false;
    }
    return tipStep(old.toward_light, wished.toward_light) > shadow_tip_step or
        distance(old.eye, wished.eye) > shadow_step_m or old.land_change != wished.land_change;
}

test "what is left out points away, and everything else is drawn once" {
    var blocks: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer blocks.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = .init(testing_allocator, 7, &blocks, &item_reg);
    defer world.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(testing_allocator);
    defer vfs.deinit();
    var meshes: meshing.MeshStorage = try .init(testing_allocator);
    defer meshes.deinit();

    // Loose blocks high in the air: a chunk with faces in every direction.
    const pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 640 };
    _ = try world.getOrGenerateChunk(&vfs, pos);
    var random: Random.DefaultPrng = .init(3);
    for (0..400) |_| {
        const at: [3]i32 = .{
            random.random().intRangeLessThan(i32, 0, 32),
            random.random().intRangeLessThan(i32, 0, 32),
            pos.world_z + random.random().intRangeLessThan(i32, 0, 32),
        };
        try world.setBlock(&vfs, at[0], at[1], at[2], .fromType(blocks.built_ins.stone));
    }
    const mesh: *const meshing.ChunkMeshEntry = (try meshes.rebuildChunk(&world, pos)).?;
    const faces: []const meshing.FaceData = mesh.opaque_faces.items;
    const ends: DirectionEnds = directionEnds(faces);
    try expectEqual(faces.len, ends[ends.len - 1]);

    const low: Vec3 = .{ 0.0, 0.0, 0.0 };
    const high: Vec3 = @splat(32.0 * voxel.block_m);
    const eyes = [_]Vec3{
        .{ -20.0, 3.0, 40.0 }, .{ 5.0, 5.0, 5.0 }, .{ 30.0, 30.0, 30.0 }, .{ 4.0, -9.0, -2.0 }, .{ 0.0, 60.0, 5.0 },
    };
    for (eyes) |eye| {
        var is_drawn: [400 * 6]bool = @splat(false);
        var runs: [most_runs]Run = undefined;
        for (runs[0..runsOf(ends, seenFrom(eye, low, high), &runs)]) |run| {
            for (is_drawn[run.first..][0..run.count]) |*drawn| {
                try expect(!drawn.*);
                drawn.* = true;
            }
        }
        var left_out: u32 = 0;
        for (faces, is_drawn[0..faces.len]) |face, drawn| {
            const direction: voxel.Neighbor = voxel.Neighbor.all[(face.word0 >> 15) & 7];
            const normal: [3]i32 = direction.delta();
            // Where the face's plane cuts its axis, and on which side of it the eye is.
            var before_m: f32 = 0.0;
            for (0..3) |axis| {
                const corner: u32 = (face.word0 >> @intCast(axis * 5)) & 31;
                const plane: i32 = _i32(corner) + @intFromBool(normal[axis] > 0);
                const eye_at: [3]f32 = eye;
                before_m += _f32(normal[axis]) * (eye_at[axis] - _f32(plane) * voxel.block_m);
            }
            // Nothing that shows its front is missing.
            try expect(drawn or before_m <= 0.0);
            left_out += @intFromBool(!drawn);
        }
        const is_inside: bool = eye[0] == 5.0;
        try expect(if (is_inside) left_out == 0 else left_out * 8 > faces.len);
    }
}

test "the shadow map waits while nothing has changed, and a new origin or another light cannot wait" {
    const shown: ShadowView = .{
        .eye = .{ 1.0, 2.0, 3.0 },
        .toward_light = .{ 0.0, 0.6, 0.8 },
        .floating_origin = .{ 32, 0, 0 },
        .land_change = 5,
    };
    try expect(isShadowDue(null, shown, 0));
    try expect(!isShadowDue(shown, shown, 1_000_000));
    var wished: ShadowView = shown;
    wished.land_change = 6;
    try expect(!isShadowDue(shown, wished, frames_between_shadows - 1));
    try expect(isShadowDue(shown, wished, frames_between_shadows));
    wished = shown;
    wished.eye[0] += 1.4;
    try expect(!isShadowDue(shown, wished, 1000));
    wished.eye[0] += 0.2;
    try expect(isShadowDue(shown, wished, 1000));
    wished = shown;
    // The light stands 53 degrees high and goes on by a third of a degree, then only by a tenth.
    wished.toward_light = .{ 0.0, sinRad(0.6435 + 0.0052), cosRad(0.6435 + 0.0052) };
    try expect(isShadowDue(shown, wished, 60) and !isShadowDue(shown, wished, 1));
    wished.toward_light = .{ 0.0, sinRad(0.6435 + 0.0017), cosRad(0.6435 + 0.0017) };
    try expect(!isShadowDue(shown, wished, 60));
    // At 15 degrees a tenth of a degree is much.
    var at_evening: ShadowView = shown;
    at_evening.toward_light = .{ 0.0, cosRad(0.2618), sinRad(0.2618) };
    wished = at_evening;
    wished.toward_light = .{ 0.0, cosRad(0.2618 - 0.0017), sinRad(0.2618 - 0.0017) };
    try expect(isShadowDue(at_evening, wished, 60) and !isShadowDue(at_evening, wished, 1));
    wished = shown;
    wished.toward_light = .{ 0.0, -0.6, 0.8 };
    try expect(isShadowDue(shown, wished, 0));
    wished = shown;
    wished.floating_origin[0] = 0;
    try expect(isShadowDue(shown, wished, 0));
}

/// Where the shadow of a treetop falls on flat ground, from the foot of the tree.
fn shadowOfTop(tree_m: f32, toward_light: Vec3) [2]f32 {
    const way_m: f32 = tree_m / @max(toward_light[2], lowest_light_z);
    return .{ -toward_light[0] * way_m, -toward_light[1] * way_m };
}

test "no shadow jumps between sunrise and sunset, and the map still rests by day" {
    const tree_m: f32 = 10.0;
    // The clock makes 20 ticks a second (`backcountry.evaluateBackcountryClock`), the screen 60 frames.
    const frames_a_tick: usize = 3;
    var shown: ?ShadowView = null;
    var frames_since: u32 = 0;
    var longest_jump_m: f32 = 0.0;
    var frames_by_day: usize = 0;
    var drawn_by_day: usize = 0;
    for (300 * frames_a_tick..17_600 * frames_a_tick) |frame| {
        const tick: usize = frame / frames_a_tick;
        const clock: backcountry.BackcountryClock = backcountry.evaluateBackcountryClock(tick);
        const wished: ShadowView = .{
            .eye = .{ 0.0, 0.0, 0.0 },
            .toward_light = normalize(backcountry.towardSun(clock.render_day_phase)),
            .floating_origin = .{ 0, 0, 0 },
            .land_change = 0,
        };
        // The hours between the dawn and the golden one.
        const is_day: bool = tick >= 1800 and tick < 15_600;
        frames_by_day += @intFromBool(is_day);
        frames_since += 1;
        if (!isShadowDue(shown, wished, frames_since)) {
            continue;
        }
        if (shown) |old| {
            const before: [2]f32 = shadowOfTop(tree_m, old.toward_light);
            const now: [2]f32 = shadowOfTop(tree_m, wished.toward_light);
            longest_jump_m = @max(longest_jump_m, hypot(now[0] - before[0], now[1] - before[1]));
        }
        shown = wished;
        frames_since = 0;
        drawn_by_day += @intFromBool(is_day);
    }
    try expect(longest_jump_m < 0.2);
    try expect(drawn_by_day * 40 < frames_by_day);
}

test "the parts of a run are the run, each face once" {
    for ([_]u32{ 1, 3, 4, 1000, 1003 }) |face_count| {
        const run: Run = .{ .first = 70, .count = face_count };
        try expectEqual(run, partOf(run, 0, 1));
        var next: u32 = run.first;
        for (0..4) |part| {
            const piece: Run = partOf(run, @intCast(part), 4);
            try expectEqual(next, piece.first);
            try expect(piece.count <= face_count / 4 + 1);
            next += piece.count;
        }
        try expectEqual(run.first + face_count, next);
    }
}
