// src/tests/zimrphysics_contact_test.zig - the contacts of solids with flat faces, and of round ones against them:
// convex hulls, cylinders, tapered capsules, and spheres and capsules on hulls, triangles and planes.
//
// All of these go through one search, for the closest points (GJK) or for the shortest way out (EPA). Until December
// 2026 it was wrong in many poses. Contacts were missed, because it stopped at the first direction that parts the
// solids. The way out was up to metres too long, because the faces of its polytope were wound at random. Contacts were
// not a number, because it could start flat. And a drum on its side touched one length beyond its end.
//
// The poses of the first test overlap by construction (one point is inside both solids), so a contact has to be there.
// How far a solid reaches along a direction is worked out by this file's own `reach`, which shares nothing with the
// engine.
//
// The last tests are of fast bodies, which the step sweeps along their way so that they go through nothing.

const std = @import("std");
const zimrphysics = @import("../zimrphysics.zig");
const zm = @import("zm");
const _f32 = zm._f32;

const Allocator = std.mem.Allocator;
const Random = std.Random;
const Vec = zm.Vec;
const Quat = zm.Quat;
const vec = zm.vec;
const splat = zm.splat;
const dot3 = zm.dot3;
const length3 = zm.length3;
const normalize3 = zm.normalize3;
const rotate = zm.rotate;
const conjugate = zm.conjugate;
const vec_zero = zm.vec_zero;
const max = zm.max;
const pi = zm.pi;
const tau = zm.tau;
const expect = std.testing.expect;
const testing_allocator = std.testing.allocator;

const World = zimrphysics.World;
const Shape = zimrphysics.Shape;
const ShapeId = zimrphysics.ShapeId;
const Manifold = zimrphysics.Manifold;

/// What the search may be off by: it promises 0.1 mm, and the rounding of its numbers comes on top.
const millimetre: f32 = 0.001;

const Pose = struct { pos: Vec, rot: Quat };

/// How far a solid reaches along `dir` (length 1) from its centre. `sharp`: with the edges of boxes and cylinders as
/// they are drawn; the search sees them rounded by their convex radius.
fn reach(shape: *const Shape, rot: Quat, dir: Vec, sharp: bool) f32 {
    const d: Vec = rotate(conjugate(rot), dir);
    switch (shape.*) {
        .sphere => |s| return s.radius,
        .box => |b| {
            const rounding: f32 = if (sharp) 0.0 else b.convex_radius;
            return dot3(b.half_extent - splat(rounding), @abs(d)) + rounding;
        },
        .capsule => |c| return c.half_height * @abs(d[1]) + c.radius,
        .cylinder => |c| {
            const rounding: f32 = if (sharp) 0.0 else c.convex_radius;
            const level: f32 = @sqrt(d[0] * d[0] + d[2] * d[2]);
            return (c.half_height - rounding) * @abs(d[1]) + (c.radius - rounding) * level + rounding;
        },
        .tapered_capsule => |c| {
            return @max(c.half_height * d[1] + c.top_radius, -c.half_height * d[1] + c.bottom_radius);
        },
        .convex_hull => |h| {
            var farthest: f32 = -zm.floatMax(f32);
            for (h.points) |point| {
                farthest = @max(farthest, dot3(point, d));
            }
            return farthest;
        },
        else => unreachable, // not a solid of this test
    }
}

/// How far along `d` (length 1) from its middle a cylinder that stands on Y goes on.
fn insideDrum(d: Vec, radius: f32, half_height: f32) f32 {
    const level: f32 = @sqrt(d[0] * d[0] + d[2] * d[2]);
    return @min(radius / @max(level, 1.0e-6), half_height / @max(@abs(d[1]), 1.0e-6));
}

/// How far along `dir` (length 1) from its middle a solid certainly goes on.
fn insideAlong(shape: *const Shape, rot: Quat, dir: Vec) f32 {
    const d: Vec = rotate(conjugate(rot), dir);
    switch (shape.*) {
        .sphere => |s| return s.radius,
        .box => |b| {
            const walls: Vec = b.half_extent / max(@abs(d), splat(1.0e-6));
            return @min(walls[0], walls[1], walls[2]) - b.convex_radius;
        },
        .capsule => |c| return @max(c.radius, insideDrum(d, c.radius, c.half_height)),
        .cylinder => |c| return insideDrum(d, c.radius, c.half_height) - c.convex_radius,
        .tapered_capsule => |c| return 0.45 * (c.top_radius + c.bottom_radius),
        .convex_hull => |h| {
            var least: f32 = zm.floatMax(f32);
            for (h.faces) |face| {
                const share: f32 = dot3(face.normal, d);
                if (share > 1.0e-6) {
                    least = @min(least, dot3(face.normal, h.points[h.face_vertices[face.first_vertex]]) / share);
                }
            }
            return least;
        },
        else => unreachable, // not a solid of this test
    }
}

/// Directions spread evenly over the sphere.
fn spreadDirection(index: usize, count: usize) Vec {
    const height: f32 = 1.0 - 2.0 * (_f32(index) + 0.5) / _f32(count);
    const level: f32 = @sqrt(1.0 - height * height);
    const golden_angle: f32 = 2.39996323;
    const turn: f32 = golden_angle * _f32(index);
    return vec(level * @cos(turn), height, level * @sin(turn));
}

fn randomDirection(random: Random) Vec {
    return normalize3(vec(random.floatNorm(f32), random.floatNorm(f32), random.floatNorm(f32) + 1.0e-6));
}

fn randomRotation(random: Random) Quat {
    return zm.quatFromAxisAngle(randomDirection(random), tau * random.float(f32));
}

/// Keeps the manifold of every pair of bodies that touches, by the lower of the two bodies' numbers.
const Recorder = struct {
    const Record = struct { manifold: Manifold, a: zimrphysics.BodyIndex };

    found: []?Record, // a place for every number, from 0

    fn onContact(
        context: ?*anyopaque,
        _: *const World,
        a: zimrphysics.BodyIndex,
        b: zimrphysics.BodyIndex,
        _: u32,
        manifold: *const Manifold,
        _: *zimrphysics.ContactSettings,
    ) void {
        const self: *Recorder = @ptrCast(@alignCast(context.?));
        self.found[@min(a, b)] = .{ .manifold = manifold.*, .a = a };
    }
};

/// The solids that the tests put together.
const Solids = struct {
    pyramid: ShapeId,
    wedge: ShapeId,
    slab: ShapeId,
    drum: ShapeId,
    cone: ShapeId,
    box: ShapeId,
    capsule: ShapeId,
    ball: ShapeId,

    fn init(gpa: Allocator, world: *World) !Solids {
        return .{
            .pyramid = try world.shapes.addConvexHull(gpa, &.{
                vec(-0.45, 0, -0.45), vec(0.45, 0, -0.45), vec(0.45, 0, 0.45), vec(-0.45, 0, 0.45), vec(0, 0.75, 0),
            }),
            .wedge = try world.shapes.addConvexHull(gpa, &.{
                vec(-0.35, 0, 0.5), vec(-0.35, 0, -0.5), vec(-0.35, 0.55, -0.5),
                vec(0.35, 0, 0.5),  vec(0.35, 0, -0.5),  vec(0.35, 0.55, -0.5),
            }),
            .slab = try world.shapes.addConvexHull(gpa, &.{
                vec(-2, -0.5, -2), vec(2, -0.5, -2), vec(2, -0.5, 2), vec(-2, -0.5, 2),
                vec(-2, 0.5, -2),  vec(2, 0.5, -2),  vec(2, 0.5, 2),  vec(-2, 0.5, 2),
            }),
            .drum = try world.shapes.add(gpa, .{
                .cylinder = .{ .half_height = 0.375, .radius = 0.3, .convex_radius = 0.02 },
            }),
            .cone = try world.shapes.add(gpa, .{
                .tapered_capsule = .{ .half_height = 0.3, .top_radius = 0.1, .bottom_radius = 0.25 },
            }),
            .box = try world.shapes.add(gpa, .{
                .box = .{ .half_extent = vec(0.4, 0.2, 0.3), .convex_radius = 0.02 },
            }),
            .capsule = try world.shapes.add(gpa, .{ .capsule = .{ .half_height = 0.35, .radius = 0.2 } }),
            .ball = try world.shapes.add(gpa, .{ .sphere = .{ .radius = 0.3 } }),
        };
    }
};

/// Check one contact against `reach`: it has a direction, no other direction parts the two sooner, its deepest point is
/// as deep as they overlap along it, and its points are on the two solids.
fn expectRightContact(
    shape_a: *const Shape,
    a: Pose,
    shape_b: *const Shape,
    b: Pose,
    m: *const Manifold,
) !void {
    const n: Vec = m.normal;
    try expect(@abs(length3(n) - 1.0) < 1.0e-3); // false for a number that is none
    const between: Vec = b.pos - a.pos;

    const wayOut = struct {
        fn along(
            sa: *const Shape,
            ra: Quat,
            sb: *const Shape,
            rb: Quat,
            apart: Vec,
            dir: Vec,
            sharp: bool,
        ) f32 {
            return reach(sa, ra, dir, sharp) + reach(sb, rb, -dir, sharp) - dot3(apart, dir);
        }
    }.along;
    const way_out: f32 = wayOut(shape_a, a.rot, shape_b, b.rot, between, n, false);
    const sharp_way_out: f32 = wayOut(shape_a, a.rot, shape_b, b.rot, between, n, true);

    var deepest: f32 = -zm.floatMax(f32);
    for (m.points[0..m.count]) |point| {
        deepest = @max(deepest, dot3(point.point_on_a - point.point_on_b, n));
    }
    // From a hair under the rounded solids' overlap to a hair over that of the sharp ones.
    try expect(deepest > way_out - 1.5 * millimetre);
    try expect(deepest < sharp_way_out + 1.5 * millimetre);

    const spread_count: usize = 200;
    const near_count: usize = 40;
    for (0..spread_count + near_count) |index| {
        // Everywhere, and then close around the contact's own direction.
        const dir: Vec = if (index < spread_count)
            spreadDirection(index, spread_count)
        else
            normalize3(n + spreadDirection(index - spread_count, near_count) * splat(0.05));
        try expect(wayOut(shape_a, a.rot, shape_b, b.rot, between, dir, false) > way_out - millimetre);
        for (m.points[0..m.count]) |point| {
            const beyond_a: f32 = dot3(point.point_on_a - a.pos, dir) - reach(shape_a, a.rot, dir, true);
            const beyond_b: f32 = dot3(point.point_on_b - b.pos, dir) - reach(shape_b, b.rot, dir, true);
            try expect(beyond_a < 2.0 * millimetre);
            try expect(beyond_b < 2.0 * millimetre);
        }
    }
}

test "contacts of hulls, cylinders and cones: there, the shortest way out, and on the solids" {
    const gpa: Allocator = testing_allocator;
    var world: World = try .init(gpa, 4096);
    defer world.deinit(gpa);
    const solids: Solids = try .init(gpa, &world);

    const pairs = [_][2]ShapeId{
        .{ solids.pyramid, solids.pyramid }, .{ solids.pyramid, solids.wedge }, .{ solids.pyramid, solids.drum },
        .{ solids.pyramid, solids.box },     .{ solids.pyramid, solids.ball },  .{ solids.wedge, solids.capsule },
        .{ solids.wedge, solids.drum },      .{ solids.wedge, solids.cone },    .{ solids.drum, solids.drum },
        .{ solids.drum, solids.box },        .{ solids.drum, solids.ball },     .{ solids.drum, solids.capsule },
        .{ solids.cone, solids.box },        .{ solids.capsule, solids.ball },
    };
    const poses_per_pair: usize = 60;
    const count: usize = pairs.len * poses_per_pair;
    const found: []?Recorder.Record = try gpa.alloc(?Recorder.Record, world.bodies.data.len);
    defer gpa.free(found);
    @memset(found, null);
    const poses: []Pose = try gpa.alloc(Pose, 2 * count);
    defer gpa.free(poses);
    const first_bodies: []zimrphysics.BodyIndex = try gpa.alloc(zimrphysics.BodyIndex, count); // of each pair
    defer gpa.free(first_bodies);
    var recorder: Recorder = .{ .found = found };
    world.contact_listener = .{ .context = &recorder, .on_contact_added = Recorder.onContact };

    // Every pose is a pair of bodies of its own, 4 m from the next.
    var rng: Random.DefaultPrng = .init(12);
    const random: Random = rng.random();
    for (0..count) |index| {
        const shape_ids: [2]ShapeId = pairs[index / poses_per_pair];
        const shape_a: *const Shape = world.shapes.get(shape_ids[0]);
        const shape_b: *const Shape = world.shapes.get(shape_ids[1]);
        const home: Vec = vec(4.0 * _f32(index % 40) - 80.0, 0.0, 4.0 * _f32(index / 40) - 40.0);
        const a: Pose = .{ .pos = home, .rot = randomRotation(random) };
        const rot_b: Quat = randomRotation(random);
        // The middle of each solid is inside of it, so B's middle put up to as far out as the two reach towards each
        // other along one line keeps them in contact, from just touching to one in the other.
        const dir: Vec = randomDirection(random);
        const inside_a: Vec = dir * splat(insideAlong(shape_a, a.rot, dir) * (0.6 + 0.38 * random.float(f32)));
        const inside_b: Vec = -dir * splat(insideAlong(shape_b, rot_b, -dir) * (0.6 + 0.38 * random.float(f32)));
        const b: Pose = .{ .pos = home + inside_a - inside_b, .rot = rot_b };

        const first: zimrphysics.BodyHandle = try world.createBody(.{
            .shape = shape_ids[0],
            .position = a.pos,
            .rotation = a.rot,
            .motion_type = .static,
        });
        first_bodies[index] = first.index();
        _ = try world.createBody(.{ .shape = shape_ids[1], .position = b.pos, .rotation = b.rot });
        poses[2 * index] = a;
        poses[2 * index + 1] = b;
    }
    // The contacts are made before anything moves.
    try zimrphysics.step(&world, 1.0 / 60.0);

    for (0..count) |index| {
        const record: Recorder.Record = found[first_bodies[index]] orelse {
            std.log.err("pair {d}: solids that overlap have no contact", .{index / poses_per_pair});
            return error.ContactMissing;
        };
        // Which of the two is the contact's A is the engine's choice.
        const shape_ids: [2]ShapeId = pairs[index / poses_per_pair];
        const side_a: usize = if (record.a == first_bodies[index]) 0 else 1;
        const side_b: usize = 1 - side_a;
        const shape_a: *const Shape = world.shapes.get(shape_ids[side_a]);
        const shape_b: *const Shape = world.shapes.get(shape_ids[side_b]);
        const a: Pose = poses[2 * index + side_a];
        const b: Pose = poses[2 * index + side_b];
        expectRightContact(shape_a, a, shape_b, b, &record.manifold) catch |err| {
            std.log.err("pair {d}, pose {d}: a wrong contact", .{ index / poses_per_pair, index });
            return err;
        };
    }
}

test "sweeps of hulls, cylinders and cones: they stop where they meet a wide slab" {
    const gpa: Allocator = testing_allocator;
    var world: World = try .init(gpa, 16);
    defer world.deinit(gpa);
    const solids: Solids = try .init(gpa, &world);
    const top: f32 = 0.5; // of the slab, which goes 2 m each way
    _ = try world.createBody(.{ .shape = solids.slab, .position = vec_zero, .motion_type = .static });

    const movers = [_]ShapeId{
        solids.pyramid, solids.wedge, solids.drum,    solids.cone,
        solids.box,     solids.ball,  solids.capsule,
    };
    var rng: Random.DefaultPrng = .init(7);
    const random: Random = rng.random();
    for (movers) |mover| {
        const shape: *const Shape = world.shapes.get(mover);
        for (0..100) |_| {
            const rot: Quat = randomRotation(random);
            const start: Vec = vec(random.float(f32) - 0.5, 3.0, random.float(f32) - 0.5);
            const direction: Vec = normalize3(vec(random.float(f32) - 0.5, -1.0, random.float(f32) - 0.5));
            const distance: f32 = 6.0;
            const hit: zimrphysics.ShapeCastHit = (try zimrphysics.castShapeClosest(
                &world,
                gpa,
                shape,
                start,
                rot,
                direction,
                distance,
                .{},
            )) orelse return error.HitMissing;
            const lowest: f32 = start[1] + direction[1] * distance * hit.fraction -
                reach(shape, rot, vec(0, -1, 0), false);
            // It may stop anywhere within the slop that solids rest at.
            try expect(lowest > top - millimetre);
            try expect(lowest < top + world.settings.penetration_slop + millimetre);
            try expect(hit.normal[1] > 0.9999);
        }
    }
}

test "a ball that has sunk to its middle into a ground of triangles comes up" {
    const gpa: Allocator = testing_allocator;
    var world: World = try .init(gpa, 16);
    defer world.deinit(gpa);
    const ground: ShapeId = try world.shapes.addMesh(
        gpa,
        &.{ vec(-5, 0, -5), vec(-5, 0, 5), vec(5, 0, 5), vec(5, 0, -5) },
        &.{ .{ 0, 1, 2 }, .{ 0, 2, 3 } }, // counter-clockwise seen from above
    );
    const solids: Solids = try .init(gpa, &world);
    _ = try world.createBody(.{ .shape = ground, .position = vec_zero, .motion_type = .static });
    const ball: zimrphysics.BodyHandle = try world.createBody(.{ .shape = solids.ball, .position = vec(1, 0, -2) });
    for (0..120) |_| {
        try zimrphysics.step(&world, 1.0 / 60.0);
    }
    const height: f32 = world.bodies.data[ball.index()].com_pos[1];
    try expect(@abs(height - 0.3) < 0.03);
}

test "a capsule that leans on a plane or on a slab touches with its lowest point" {
    const gpa: Allocator = testing_allocator;
    for ([_]bool{ true, false }) |is_plane| {
        for (0..19) |step_index| {
            const lean: f32 = _f32(step_index) * 5.0 * pi / 180.0;
            const rot: Quat = zm.quatFromAxisAngle(vec(0, 0, 1), lean);
            var world: World = try .init(gpa, 8);
            defer world.deinit(gpa);
            const solids: Solids = try .init(gpa, &world);
            const top: f32 = if (is_plane) 0.0 else 0.5;
            const under: zimrphysics.BodyHandle = try world.createBody(.{
                .shape = if (is_plane) try world.shapes.addPlane(gpa, vec(0, 1, 0), 0.0, 50.0) else solids.slab,
                .position = vec_zero,
                .motion_type = .static,
            });
            // Its lowest point is 5 mm deep.
            const below: f32 = reach(world.shapes.get(solids.capsule), rot, vec(0, -1, 0), false);
            _ = try world.createBody(.{
                .shape = solids.capsule,
                .position = vec(0, top + below - 0.005, 0),
                .rotation = rot,
            });
            var found: [8]?Recorder.Record = @splat(null);
            var recorder: Recorder = .{ .found = &found };
            world.contact_listener = .{ .context = &recorder, .on_contact_added = Recorder.onContact };
            try zimrphysics.step(&world, 1.0 / 60.0);

            const manifold: Manifold = (found[under.index()] orelse return error.ContactMissing).manifold;
            var deepest: f32 = -zm.floatMax(f32);
            for (manifold.points[0..manifold.count]) |point| {
                deepest = @max(deepest, dot3(point.point_on_a - point.point_on_b, manifold.normal));
            }
            try expect(@abs(deepest - 0.005) < 1.5 * millimetre);
        }
    }
}

// Until December 2026 it fell through: the engine had no routine for the pair, and said nothing.
test "a solid joined from boxes lands on a plane and lies still, whichever of the two was made first" {
    const gpa: Allocator = testing_allocator;
    for ([2]bool{ true, false }) |plane_is_first| {
        var world: World = try .init(gpa, 8);
        defer world.deinit(gpa);
        const plane: ShapeId = try world.shapes.addPlane(gpa, vec(0, 1, 0), 0.0, 50.0);
        // An L of three cubes of 1 m, lying on its long side: two below, one on top of the left one.
        const cube: ShapeId = try world.shapes.add(gpa, .{
            .box = .{ .half_extent = splat(0.5), .convex_radius = 0.02 },
        });
        const corner_shape: ShapeId = try world.shapes.addCompound(gpa, &.{
            .{ .shape = cube, .local_pos = vec(0.0, 0.0, 0.0), .local_rot = zm.quat_identity },
            .{ .shape = cube, .local_pos = vec(1.0, 0.0, 0.0), .local_rot = zm.quat_identity },
            .{ .shape = cube, .local_pos = vec(0.0, 1.0, 0.0), .local_rot = zm.quat_identity },
        });
        if (plane_is_first) {
            _ = try world.createBody(.{ .shape = plane, .position = vec_zero, .motion_type = .static });
        }
        const solid: zimrphysics.BodyHandle = try world.createBody(.{
            .shape = corner_shape,
            .position = vec(0.0, 1.5, 0.0),
        });
        if (!plane_is_first) {
            _ = try world.createBody(.{ .shape = plane, .position = vec_zero, .motion_type = .static });
        }
        for (0..240) |_| {
            try zimrphysics.step(&world, 1.0 / 60.0);
        }
        const body: *const zimrphysics.Body = &world.bodies.data[solid.index()];
        // The three cubes' middles are 0, 0 and 1 m above the lower ones': the middle of the weight is a third higher.
        const lying: f32 = 0.5 + 1.0 / 3.0;
        try expect(@abs(body.com_pos[1] - lying) < world.settings.penetration_slop + millimetre);
        try expect(rotate(body.rot, vec(0, 1, 0))[1] > 0.9999);
        try expect(body.asleep);
    }
}

/// A level ground of cubes of 1 m, as a world of blocks hands them out: only their tops are free.
const BlockGround = struct {
    fn blocksIn(
        _: *anyopaque,
        min_cell: [3]i32,
        max_cell: [3]i32,
        out_boxes: []zimrphysics.VoxelColliderBox,
    ) usize {
        const has_ground: bool = min_cell[1] <= -1 and max_cell[1] >= -1;
        if (!has_ground) {
            return 0;
        }
        var count: usize = 0;
        var x: i32 = min_cell[0];
        while (x <= max_cell[0]) : (x += 1) {
            var z: i32 = min_cell[2];
            while (z <= max_cell[2] and count < out_boxes.len) : (z += 1) {
                out_boxes[count] = .{
                    .min = .{ _f32(x), -1.0, _f32(z) },
                    .max = .{ _f32(x + 1), 0.0, _f32(z + 1) },
                    .friction = 0.0,
                    .active_face_mask = zimrphysics.VoxelFaceMask.pos_y,
                };
                count += 1;
            }
        }
        return count;
    }
};

/// A level ground. Its top is at height 0, at least from -6 to 6 along X and from -2 to 2 along Z.
const Ground = struct { shape: ShapeId, position: Vec };

const ground_kinds: usize = 9;

/// A ground of every kind of shape that can lie under a body.
fn everyGround(gpa: Allocator, world: *World) ![ground_kinds]Ground {
    const slab: ShapeId = try world.shapes.add(gpa, .{
        .box = .{ .half_extent = vec(8, 0.1, 4), .convex_radius = 0.02 },
    });
    const hull: ShapeId = try world.shapes.addConvexHull(gpa, &.{
        vec(-8, -0.1, -4), vec(8, -0.1, -4), vec(8, -0.1, 4), vec(-8, -0.1, 4),
        vec(-8, 0.1, -4),  vec(8, 0.1, -4),  vec(8, 0.1, 4),  vec(-8, 0.1, 4),
    });

    // 12 by 4 squares of 1 m, each of two triangles.
    const columns: comptime_int = 13; // of corners
    const rows: comptime_int = 5;
    var corners: [columns * rows]Vec = undefined;
    for (&corners, 0..) |*corner, index| {
        corner.* = vec(_f32(index % columns) - 6.0, 0.0, _f32(index / columns) - 2.0);
    }
    const squares: comptime_int = (columns - 1) * (rows - 1);
    var triangles: [2 * squares][3]u32 = undefined;
    for (0..squares) |square| {
        const corner: u32 = @intCast(square / (columns - 1) * columns + square % (columns - 1));
        triangles[2 * square] = .{ corner, corner + columns, corner + columns + 1 }; // both seen from above
        triangles[2 * square + 1] = .{ corner, corner + columns + 1, corner + 1 };
    }
    const heights: [columns * rows]f32 = @splat(0.0);

    // Three boards side by side from -8 to 8. Their seams are at -1.7 and 1.3.
    const first_board: ShapeId = try world.shapes.add(gpa, .{
        .box = .{ .half_extent = vec(3.15, 0.1, 4), .convex_radius = 0.02 },
    });
    const second_board: ShapeId = try world.shapes.add(gpa, .{
        .box = .{ .half_extent = vec(1.5, 0.1, 4), .convex_radius = 0.02 },
    });
    const third_board: ShapeId = try world.shapes.add(gpa, .{
        .box = .{ .half_extent = vec(3.35, 0.1, 4), .convex_radius = 0.02 },
    });
    const boards: ShapeId = try world.shapes.addCompound(gpa, &.{
        .{ .shape = first_board, .local_pos = vec(-4.85, 0, 0), .local_rot = zm.quat_identity },
        .{ .shape = second_board, .local_pos = vec(-0.2, 0, 0), .local_rot = zm.quat_identity },
        .{ .shape = third_board, .local_pos = vec(4.65, 0, 0), .local_rot = zm.quat_identity },
    });
    const standing: ShapeId = try world.shapes.add(gpa, .{
        .box = .{ .half_extent = vec(0.1, 8, 4), .convex_radius = 0.02 },
    });
    const quarter_turn: Quat = zm.quatFromAxisAngle(vec(0, 0, 1), 0.5 * pi);

    return .{
        .{ .shape = slab, .position = vec(0, -0.1, 0) },
        .{ .shape = hull, .position = vec(0, -0.1, 0) },
        .{ .shape = try world.shapes.addPlane(gpa, vec(0, 1, 0), 0.0, 50.0), .position = vec_zero },
        .{ .shape = try world.shapes.addMesh(gpa, &corners, &triangles), .position = vec_zero },
        .{ .shape = try world.shapes.addHeightField(gpa, &heights, columns, rows, 1.0), .position = vec(-6, 0, -2) },
        .{ .shape = boards, .position = vec(0, -0.1, 0) },
        .{
            .shape = try world.shapes.addRotatedTranslated(gpa, standing, quarter_turn, vec(0, -0.1, 0)),
            .position = vec_zero,
        },
        .{ .shape = try world.shapes.addOffsetCom(gpa, slab, vec(0, -0.05, 0)), .position = vec(0, -0.1, 0) },
        .{
            .shape = try world.shapes.addVoxelGrid(gpa, .{
                .context = world, // unused, but there must be one
                .query_aabb_fn = BlockGround.blocksIn,
            }),
            .position = vec_zero,
        },
    };
}

/// Lay ground number `kind` into the world, without friction, and return its shape.
fn layGround(gpa: Allocator, world: *World, kind: usize) !ShapeId {
    const grounds: [ground_kinds]Ground = try everyGround(gpa, world);
    const ground: Ground = grounds[kind];
    _ = try world.createBody(.{
        .shape = ground.shape,
        .position = ground.position,
        .motion_type = .static,
        .friction = 0.0,
    });
    return ground.shape;
}

/// A brick that stands on its long side: 1 m by 0.6 by 0.2.
fn addBrick(gpa: Allocator, world: *World) !ShapeId {
    return world.shapes.add(gpa, .{ .box = .{ .half_extent = vec(0.5, 0.3, 0.1), .convex_radius = 0.02 } });
}

/// Turns such a brick over onto its broad side.
fn laidDown() Quat {
    return zm.quatFromAxisAngle(vec(1, 0, 0), 0.5 * pi);
}

/// Two bricks as one solid: a post along X, from -0.8 to 0.2, and a plate across its end, from 0.2 to 0.4, which is
/// 0.6 m by 1. Where each of its ends lies tells whether both parts are in their places, and turned as they should be.
fn joinBricks(gpa: Allocator, world: *World) !ShapeId {
    const brick: ShapeId = try addBrick(gpa, world);
    const turned_across: Quat = zm.quatFromAxisAngle(vec(0, 1, 0), 0.5 * pi);
    return world.shapes.addCompound(gpa, &.{
        .{ .shape = brick, .local_pos = vec(-0.3, 0, 0), .local_rot = laidDown() },
        .{ .shape = brick, .local_pos = vec(0.3, 0, 0), .local_rot = turned_across },
    });
}

// Until December 2026 it fell through triangles and heights.
test "a solid joined from two bricks comes to rest on every kind of ground" {
    const gpa: Allocator = testing_allocator;
    for (0..ground_kinds) |kind| {
        // Whichever of the two is there first is the contact's first body.
        for ([2]bool{ false, true }) |is_ground_first| {
            var world: World = try .init(gpa, 8);
            defer world.deinit(gpa);
            errdefer std.log.err("on ground {d}, there first: {}", .{ kind, is_ground_first });
            if (is_ground_first) {
                _ = try layGround(gpa, &world, kind);
            }
            const bricks: zimrphysics.BodyHandle = try world.createBody(.{
                .shape = try joinBricks(gpa, &world),
                .position = vec(1.2, 0.7, 0.2),
                .rotation = zm.quatFromAxisAngle(vec(0, 0, 1), -0.5 * pi), // it comes down on its plate
            });
            if (!is_ground_first) {
                _ = try layGround(gpa, &world, kind);
            }
            for (0..90) |_| {
                try zimrphysics.step(&world, 1.0 / 60.0);
            }
            const height: f32 = zimrphysics.getPosition(&world, bricks)[1];
            try expect(@abs(height - 0.4) < world.settings.penetration_slop + millimetre);
        }
    }
}

// The numbers of some of the grounds that `everyGround` makes.
const box_ground: usize = 0;
const plane_ground: usize = 2;
const triangle_ground: usize = 3;
const height_ground: usize = 4;

/// How deep in a surface a fast body may be when it was stopped there: 2.5 cm, and what the search may be off by.
const deepest_stop: f32 = 0.025 + millimetre;

// Until December 2026 a plane or a turned solid in the way of a fast body stopped the program; triangles, heights,
// joined solids and blocks let it through; and along a box or a hull that it touched it did not move at all.
test "a fast ball stops at every kind of ground, and comes back from it if it bounces" {
    const gpa: Allocator = testing_allocator;
    for (0..ground_kinds) |kind| {
        for ([2]f32{ 0.0, 1.0 }) |restitution| {
            var world: World = try .init(gpa, 8);
            defer world.deinit(gpa);
            const ground: ShapeId = try layGround(gpa, &world, kind);
            errdefer std.log.err("on a ground of the kind {s}", .{@tagName(world.shapes.get(ground).*)});
            const ball: zimrphysics.BodyHandle = try world.createBody(.{
                .shape = try world.shapes.add(gpa, .{ .sphere = .{ .radius = 0.3 } }),
                .position = vec(1.3, 10.17, -0.6),
                .motion_quality = .linear_cast,
                .restitution = restitution,
                .linear_damping = 0.0,
                .gravity_scale = 0.0,
            });
            // 4 m a step: the third would take it through.
            try world.setLinearVelocity(gpa, ball, vec(0, -240, 0));
            for (0..3) |_| {
                try zimrphysics.step(&world, 1.0 / 60.0);
            }
            const at_ground: f32 = zimrphysics.getPosition(&world, ball)[1];
            try expect(@abs(at_ground - 0.3) < deepest_stop);

            // The contact turns it in the fourth step, and it moves on in the same.
            for (0..3) |_| {
                try zimrphysics.step(&world, 1.0 / 60.0);
            }
            const later: f32 = zimrphysics.getPosition(&world, ball)[1];
            try expect(@abs(later - (at_ground + restitution * 12.0)) < 0.05);
        }
    }
}

test "a fast ball stops at triangles and heights from below, too, as slow ones do" {
    const gpa: Allocator = testing_allocator;
    for ([2]usize{ triangle_ground, height_ground }) |kind| {
        var world: World = try .init(gpa, 8);
        defer world.deinit(gpa);
        const ground: ShapeId = try layGround(gpa, &world, kind);
        errdefer std.log.err("on a ground of the kind {s}", .{@tagName(world.shapes.get(ground).*)});
        const ball: zimrphysics.BodyHandle = try world.createBody(.{
            .shape = try world.shapes.add(gpa, .{ .sphere = .{ .radius = 0.3 } }),
            .position = vec(1.3, -2.0, -0.6),
            .motion_quality = .linear_cast,
        });
        try world.setLinearVelocity(gpa, ball, vec(0, 240, 0));
        try zimrphysics.step(&world, 1.0 / 60.0);
        const height: f32 = zimrphysics.getPosition(&world, ball)[1];
        try expect(@abs(height + 0.3) < deepest_stop);
    }
}

test "a fast ball goes on along every kind of ground, on it or as deep in it as solids may rest" {
    const gpa: Allocator = testing_allocator;
    for (0..ground_kinds) |kind| {
        for ([2]bool{ false, true }) |is_sunk| {
            var world: World = try .init(gpa, 8);
            defer world.deinit(gpa);
            const ground: ShapeId = try layGround(gpa, &world, kind);
            errdefer std.log.err("on a ground of the kind {s}", .{@tagName(world.shapes.get(ground).*)});
            const depth: f32 = if (is_sunk) world.settings.penetration_slop else 0.0;
            const start: Vec = vec(-5.0, 0.3 - depth, -0.6);
            const ball: zimrphysics.BodyHandle = try world.createBody(.{
                .shape = try world.shapes.add(gpa, .{ .sphere = .{ .radius = 0.3 } }),
                .position = start,
                .motion_quality = .linear_cast,
                .friction = 0.0,
                .linear_damping = 0.0,
            });
            // 0.6 m a step, twice its radius: every step is swept. It passes the seams of the ground of three boards in
            // the middle of a step, where nothing but the sweep can meet them.
            try world.setLinearVelocity(gpa, ball, vec(36, 0, 0));
            for (0..16) |_| {
                try zimrphysics.step(&world, 1.0 / 60.0);
            }
            const way: Vec = zimrphysics.getPosition(&world, ball) - start;
            try expect(@abs(way[0] - 9.6) < 5.0 * millimetre);
            try expect(@abs(way[1]) < 2.0 * millimetre);
        }
    }
}

test "a fast ball on a ground, or deep in it, stops at the wall that stands there in one shape with it" {
    const gpa: Allocator = testing_allocator;
    for ([2]bool{ false, true }) |is_joined| {
        for ([2]f32{ 0.0, 0.05 }) |depth| {
            var world: World = try .init(gpa, 8);
            defer world.deinit(gpa);
            errdefer std.log.err("a ground joined from boxes: {}, the ball {d} m in it", .{ is_joined, depth });

            // The wall's face is at x = 6. The joined ground has another at the other end, so that the middle of its
            // weight is easy to tell: a slab of 25.6 m3 at height -0.1 and two walls of 6.4 m3 at height 2, together at
            // 0.6.
            const slab: ShapeId = try world.shapes.add(gpa, .{
                .box = .{ .half_extent = vec(8, 0.1, 4), .convex_radius = 0.02 },
            });
            const wall: ShapeId = try world.shapes.add(gpa, .{
                .box = .{ .half_extent = vec(0.1, 2, 4), .convex_radius = 0.02 },
            });
            const ground: ShapeId = if (is_joined)
                try world.shapes.addCompound(gpa, &.{
                    .{ .shape = slab, .local_pos = vec(0, -0.1, 0), .local_rot = zm.quat_identity },
                    .{ .shape = wall, .local_pos = vec(6.1, 2, 0), .local_rot = zm.quat_identity },
                    .{ .shape = wall, .local_pos = vec(-6.1, 2, 0), .local_rot = zm.quat_identity },
                })
            else
                try world.shapes.addMesh(
                    gpa,
                    &.{ vec(-8, 0, -4), vec(-8, 0, 4), vec(6, 0, 4), vec(6, 0, -4), vec(6, 4, 4), vec(6, 4, -4) },
                    &.{ .{ 0, 1, 2 }, .{ 0, 2, 3 }, .{ 3, 2, 4 }, .{ 3, 4, 5 } }, // seen from the ball's side
                );
            _ = try world.createBody(.{
                .shape = ground,
                .position = if (is_joined) vec(0, 0.6, 0) else vec_zero,
                .motion_type = .static,
            });

            const start: Vec = vec(4.7, 0.3 - depth, -0.6);
            const ball: zimrphysics.BodyHandle = try world.createBody(.{
                .shape = try world.shapes.add(gpa, .{ .sphere = .{ .radius = 0.3 } }),
                .position = start,
                .motion_quality = .linear_cast,
                .friction = 0.0,
                .linear_damping = 0.0,
            });
            // 2 m in the first step, which would take it through the wall.
            try world.setLinearVelocity(gpa, ball, vec(120, 0, 0));
            for (0..3) |_| {
                try zimrphysics.step(&world, 1.0 / 60.0);
            }
            const at: Vec = zimrphysics.getPosition(&world, ball);
            try expect(@abs(at[0] - 5.7) < deepest_stop);
            try expect(at[1] > start[1] - 2.0 * millimetre and at[1] < 0.3 + 2.0 * millimetre);
        }
    }
}

test "a fast solid of any shape stops at the ground, however it is turned" {
    const gpa: Allocator = testing_allocator;
    for ([3]usize{ box_ground, plane_ground, triangle_ground }) |kind| {
        var world: World = try .init(gpa, 256);
        defer world.deinit(gpa);
        const ground: ShapeId = try layGround(gpa, &world, kind);
        errdefer std.log.err("on a ground of the kind {s}", .{@tagName(world.shapes.get(ground).*)});
        const solids: Solids = try .init(gpa, &world);
        const movers = [_]ShapeId{
            solids.pyramid, solids.wedge, solids.drum,    solids.cone,
            solids.box,     solids.ball,  solids.capsule,
        };
        var rng: Random.DefaultPrng = .init(11);
        const random: Random = rng.random();
        var bodies: [20 * movers.len]zimrphysics.BodyHandle = undefined;
        for (&bodies, 0..) |*body, index| {
            body.* = try world.createBody(.{
                .shape = movers[index % movers.len],
                .position = vec(random.float(f32) - 0.5, 2.0, random.float(f32) - 0.5),
                .rotation = randomRotation(random),
                .motion_quality = .linear_cast,
                .category = 2, // they meet the ground, and not each other
                .mask = 1,
            });
            // 4 m down in the step, from 2 m up.
            try world.setLinearVelocity(gpa, body.*, vec(60, -240, 30));
        }
        try zimrphysics.step(&world, 1.0 / 60.0);

        for (bodies) |body| {
            const placed: *const zimrphysics.Body = &world.bodies.data[body.index()];
            const shape: *const Shape = world.shapes.get(placed.shape);
            const down: f32 = reach(shape, placed.rot, vec(0, -1, 0), false);
            const lowest: f32 = placed.com_pos[1] - down;
            // A sharp corner that comes down on the seam of two triangles is soon out of each, sideways. It goes in
            // deeper than the others until it is stuck in one of them, but its middle stays above.
            const is_sharp_on_seams: bool = kind == triangle_ground and shape.* == .convex_hull;
            const deepest: f32 = if (is_sharp_on_seams) down else deepest_stop;
            try expect(lowest > -deepest);
            try expect(lowest < millimetre);
        }
    }
}

test "a fast solid that is joined, turned or off its middle stops with its lower end on every kind of ground" {
    const gpa: Allocator = testing_allocator;
    const Faller = struct {
        shape: ShapeId,
        /// Its body is turned by a quarter about Z: this way, what lies toward -X comes first, the other way +X.
        turn: f32 = 0.5 * pi,
        /// How high its middle is when it stands on the ground.
        middle: f32,
    };
    for (0..ground_kinds) |kind| {
        for (0..4) |number| {
            var world: World = try .init(gpa, 8);
            defer world.deinit(gpa);
            errdefer std.log.err("solid {d} on ground {d}", .{ number, kind });
            _ = try layGround(gpa, &world, kind);

            const brick: ShapeId = try addBrick(gpa, &world);
            const joined: ShapeId = try joinBricks(gpa, &world);
            const fallers = [_]Faller{
                .{ .shape = joined, .middle = 0.8 }, // on its post
                .{ .shape = joined, .turn = -0.5 * pi, .middle = 0.4 }, // on its plate
                .{
                    .shape = try world.shapes.addRotatedTranslated(gpa, brick, laidDown(), vec(0.3, 0, 0)),
                    .middle = 0.5,
                },
                .{ .shape = try world.shapes.addOffsetCom(gpa, brick, vec(0.2, 0, 0)), .middle = 0.7 },
            };
            const faller: Faller = fallers[number];
            const body: zimrphysics.BodyHandle = try world.createBody(.{
                .shape = faller.shape,
                .position = vec(1.3, 6.0, -0.6),
                .rotation = zm.quatFromAxisAngle(vec(0, 0, 1), faller.turn),
                .motion_quality = .linear_cast,
                .gravity_scale = 0.0,
            });
            // 4 m a step: the second would take it through, and the third finds it at rest.
            try world.setLinearVelocity(gpa, body, vec(0, -240, 0));
            for (0..3) |step_index| {
                try zimrphysics.step(&world, 1.0 / 60.0);
                const height: f32 = zimrphysics.getPosition(&world, body)[1];
                const is_down: bool = step_index > 0;
                try expect(!is_down or @abs(height - faller.middle) < deepest_stop);
            }
        }
    }
}

test "a stirred bowl of hulls, cylinders and cones: every number stays a number" {
    const gpa: Allocator = testing_allocator;
    var world: World = try .init(gpa, 64);
    defer world.deinit(gpa);
    const solids: Solids = try .init(gpa, &world);

    // A square bowl 3 m wide, and a blade across it that gives way to nothing: it wedges the solids into each other and
    // into the corners. The search used to answer "not a number" here in less than a second.
    const wall: ShapeId = try world.shapes.add(gpa, .{
        .box = .{ .half_extent = vec(1.8, 2.0, 0.15), .convex_radius = 0.02 },
    });
    for (0..4) |side| {
        const turn: f32 = _f32(side) * 0.5 * pi;
        _ = try world.createBody(.{
            .shape = wall,
            .position = vec(1.65 * @sin(turn), 2.5, 1.65 * @cos(turn)),
            .rotation = zm.quatFromAxisAngle(vec(0, 1, 0), turn),
            .motion_type = .static,
        });
    }
    _ = try world.createBody(.{ .shape = solids.slab, .position = vec_zero, .motion_type = .static });
    const blade_shape: ShapeId = try world.shapes.add(gpa, .{
        .box = .{ .half_extent = vec(1.3, 0.25, 0.1), .convex_radius = 0.02 },
    });
    const blade: zimrphysics.BodyHandle = try world.createBody(.{
        .shape = blade_shape,
        .position = vec(0, 0.8, 0),
        .motion_type = .kinematic,
    });
    try world.setAngularVelocity(gpa, blade, vec(0, 2, 0));

    const kinds = [_]ShapeId{ solids.pyramid, solids.cone, solids.drum, solids.wedge };
    var rng: Random.DefaultPrng = .init(3);
    const random: Random = rng.random();
    var bodies: [20]zimrphysics.BodyHandle = undefined;
    for (&bodies, 0..) |*body, index| {
        const corner: Vec = vec(
            if (index % 2 == 0) -0.7 else 0.7,
            1.5 + 0.9 * _f32(index / 4),
            if (index % 4 < 2) -0.7 else 0.7,
        );
        body.* = try world.createBody(.{
            .shape = kinds[(index + index / 4) % kinds.len],
            .position = corner,
            .rotation = randomRotation(random),
        });
    }
    for (0..240) |_| {
        try zimrphysics.step(&world, 1.0 / 60.0);
        for (bodies) |body| {
            const at: Vec = zimrphysics.getPosition(&world, body);
            const velocity: Vec = world.getLinearVelocity(body.index());
            try expect(length3(at) < 1000.0); // false for a number that is none
            try expect(length3(velocity) < 1000.0);
        }
    }
}
