//! THE TOY BOX: a damaged helmet, a glass bunny and five solids in the Cornell box, as bodies of the physics engine,
//! with a hand to lift and throw them by. It knows nothing of the picture: the example gives it each toy's triangles,
//! tells it what the pointer does, and asks where the toys are.
//!
//! WHAT COLLIDES IS MADE FROM WHAT IS DRAWN. A ball is a ball and a block a block. The helmet and the bunny are cut
//! into convex pieces around their own triangles (`convex_pieces.zig`), and the ring into sectors of its own.
const std = @import("std");
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const EnumArray = std.EnumArray;
const ArenaAllocator = std.heap.ArenaAllocator;
const Random = std.Random;
const z = @import("zimr");
const zm = @import("zm");
const convex_pieces = @import("convex_pieces.zig");
const bvh = z.bvtree;
const zp = z.zimrphysics;
const Vec = zm.Vec;
const Quat = zm.Quat;
const Mat3 = zm.Mat3;
const Pose = zm.Pose;
const vec = zm.vec;
const vec4 = zm.vec4;
const splat = zm.splat;
const dot3 = zm.dot3;
const length3 = zm.length3;
const rotate = zm.rotate;
const clamp = zm.clamp;
const _f32 = zm._f32;
const _u32 = zm._u32;
const atan2Rad = zm.atan2Rad;
const inf = zm.inf;
const normalize3 = zm.normalize3;
const pi = zm.pi;
const tau = zm.tau;

/// What can be moved.
pub const Toy = enum(u32) { helmet, bunny, mirror_ball, glass_ball, gold_ring, tall_block, cube };
const all_toys: []const Toy = std.enums.values(Toy);

/// The meshes of the picture, each placed by one instance of the same number: the room is the first, the toys follow.
pub const mesh_count: u32 = 1 + all_toys.len;

pub fn meshOf(toy: Toy) u32 {
    return 1 + @backingInt(toy);
}

/// The toy an instance places, or null for the room.
pub fn toyOf(instance: u32) ?Toy {
    return if (instance == 0) null else @fromBackingInt(instance - 1);
}

/// The materials the triangles name, by their numbers. The helmet brings its own: they come after these.
pub const Paint = enum(u32) { white, red, green, lamp, tall_block, cube, clear_glass, mirror, aqua_glass, gold };
pub const first_helmet_material: u32 = std.enums.values(Paint).len;

/// The room is 2 m wide, high and deep, and open to the front, where an unseen wall keeps the toys in.
pub const room_low: Vec = vec(-1.0, 0.0, -1.0);
pub const room_high: Vec = vec(1.0, 2.0, 1.0);

/// The longest side of the helmet and of the bunny, in metres.
pub const helmet_size: f32 = 0.60;
pub const bunny_size: f32 = 0.62;
const mirror_ball_radius: f32 = 0.17;
const glass_ball_radius: f32 = 0.15;
/// The ring's radius, from its middle to the middle of the gold, and the gold's own.
const ring_radius: f32 = 0.165;
const ring_thickness: f32 = 0.052;
const tall_block_size: Vec = vec(0.32, 0.62, 0.32);
const cube_size: Vec = vec(0.32, 0.32, 0.32);

/// How a toy starts and what it is like. The densities differ little: a light body under a heavy one is what a physics
/// engine is worst at.
const Character = struct {
    /// The middle of its foot, and how far it is turned about the vertical, in radians.
    foot: Vec,
    yaw: f32 = 0.0,
    /// In kg per cubic metre.
    density: f32,
    friction: f32 = 0.5,
    bounce: f32 = 0.15,
    /// The part of its spin that it loses in a second. Without any, a ball would roll for half a minute, and the
    /// picture never clear.
    spin_damping: f32 = 0.3,
};

fn characterOf(toy: Toy) Character {
    return switch (toy) {
        .helmet => .{ .foot = vec(-0.42, 0.0, 0.16), .yaw = 0.35, .density = 400.0 },
        .bunny => .{ .foot = vec(0.42, 0.0, 0.10), .yaw = 0.55, .density = 600.0 },
        .mirror_ball => .{
            .foot = vec(-0.50, 0.62, -0.60),
            .density = 1100.0,
            .friction = 0.3,
            .bounce = 0.4,
            .spin_damping = 2.5,
        },
        .glass_ball => .{
            .foot = vec(0.02, 0.0, 0.62),
            .density = 1200.0,
            .friction = 0.3,
            .bounce = 0.4,
            .spin_damping = 2.5,
        },
        .gold_ring => .{ .foot = vec(0.56, 0.32, -0.62), .density = 1500.0, .bounce = 0.3, .spin_damping = 0.8 },
        .tall_block => .{ .foot = vec(-0.50, 0.0, -0.60), .yaw = 0.30, .density = 450.0 },
        .cube => .{ .foot = vec(0.56, 0.0, -0.62), .yaw = -0.32, .density = 500.0 },
    };
}

// ---- What is drawn ----

/// The six sides of a block that stands on y = 0, around x = z = 0, seen counterclockwise from outside.
fn buildBlock(gpa: Allocator, size: Vec, paint: Paint) Allocator.Error![]bvh.Triangle {
    var triangles: ArrayList(bvh.Triangle) = .empty;
    errdefer triangles.deinit(gpa);
    const half: Vec = size * splat(0.5);
    for (0..3) |axis| {
        for ([2]f32{ -1.0, 1.0 }) |side| {
            var outward: [4]f32 = @splat(0.0);
            outward[axis] = side;
            // `across`, `up` and `outward` are a right hand's: the corners go round counterclockwise.
            var across: [4]f32 = @splat(0.0);
            across[(axis + 1) % 3] = side;
            var up: [4]f32 = @splat(0.0);
            up[(axis + 2) % 3] = 1.0;
            var corners: [4]Vec = undefined;
            for (&corners, [4][2]f32{ .{ -1, -1 }, .{ 1, -1 }, .{ 1, 1 }, .{ -1, 1 } }) |*corner, turn| {
                const direction: Vec = @as(Vec, outward) + @as(Vec, across) * splat(turn[0]) +
                    @as(Vec, up) * splat(turn[1]);
                corner.* = direction * half + vec(0.0, half[1], 0.0);
            }
            for ([2][3]u8{ .{ 0, 1, 2 }, .{ 0, 2, 3 } }) |ids| {
                try triangles.append(gpa, .{
                    .v0 = corners[ids[0]],
                    .v1 = corners[ids[1]],
                    .v2 = corners[ids[2]],
                    .prim_id = _u32(triangles.items.len),
                    .material_id = @backingInt(paint),
                });
            }
        }
    }
    return triangles.toOwnedSlice(gpa);
}

fn buildBall(gpa: Allocator, radius: f32, paint: Paint) Allocator.Error![]bvh.Triangle {
    var triangles: ArrayList(bvh.Triangle) = .empty;
    errdefer triangles.deinit(gpa);
    try bvh.appendUvSphere(gpa, &triangles, vec(0.0, radius, 0.0), radius, 48, 24, @backingInt(paint));
    return triangles.toOwnedSlice(gpa);
}

fn buildRing(gpa: Allocator) Allocator.Error![]bvh.Triangle {
    const gold: u32 = @backingInt(Paint.gold);
    const triangles: []bvh.Triangle = try bvh.buildTorusMesh(gpa, ring_radius, ring_thickness, 48, 24, gold);
    const onto_its_foot: Vec = vec(0.0, ring_thickness, 0.0);
    for (triangles) |*triangle| {
        triangle.v0 += onto_its_foot;
        triangle.v1 += onto_its_foot;
        triangle.v2 += onto_its_foot;
    }
    return triangles;
}

/// The Cornell box's walls and lamp, without its blocks.
fn buildRoom(gpa: Allocator) Allocator.Error![]bvh.Triangle {
    const with_blocks: []bvh.Triangle = try bvh.buildCornellBoxMesh(gpa);
    defer gpa.free(with_blocks);
    var triangles: ArrayList(bvh.Triangle) = .empty;
    errdefer triangles.deinit(gpa);
    for (with_blocks) |triangle| {
        const is_room: bool = triangle.material_id <= @backingInt(Paint.lamp);
        if (is_room) {
            try triangles.append(gpa, triangle);
        }
    }
    return triangles.toOwnedSlice(gpa);
}

/// The triangles of every mesh, by its number. A toy stands on y = 0, around x = z = 0. The helmet's and the bunny's
/// are the caller's; the others are made in `arena`.
pub fn buildMeshes(
    arena: Allocator,
    helmet: []const bvh.Triangle,
    bunny: []const bvh.Triangle,
) Allocator.Error![mesh_count][]const bvh.Triangle {
    var meshes: [mesh_count][]const bvh.Triangle = undefined;
    meshes[0] = try buildRoom(arena);
    for (all_toys) |toy| {
        meshes[meshOf(toy)] = switch (toy) {
            .helmet => helmet,
            .bunny => bunny,
            .mirror_ball => try buildBall(arena, mirror_ball_radius, .mirror),
            .glass_ball => try buildBall(arena, glass_ball_radius, .clear_glass),
            .gold_ring => try buildRing(arena),
            .tall_block => try buildBlock(arena, tall_block_size, .tall_block),
            .cube => try buildBlock(arena, cube_size, .cube),
        };
    }
    return meshes;
}

// ---- What collides ----

/// The convex pieces a toy is made of at the most, and how far its surface may poke out of them, in metres.
const most_pieces: usize = 12;
const piece_tolerance: f32 = 0.004;

/// What a toy collides as.
const Model = struct {
    shape: zp.ShapeId,
    /// The middle of its weight, in the frame its triangles are given in.
    middle: Vec,
};

fn addBall(shapes: *zp.ShapeStore, gpa: Allocator, radius: f32) !Model {
    const shape: zp.ShapeId = try shapes.add(gpa, .{ .sphere = .{ .radius = radius } });
    return .{ .shape = shape, .middle = vec(0.0, radius, 0.0) };
}

fn addBlock(shapes: *zp.ShapeStore, gpa: Allocator, size: Vec) !Model {
    const half: Vec = size * splat(0.5);
    const shape: zp.ShapeId = try shapes.add(gpa, .{ .box = .{ .half_extent = half, .convex_radius = 0.004 } });
    return .{ .shape = shape, .middle = vec(0.0, half[1], 0.0) };
}

/// Convex pieces joined into one body.
fn addPieces(
    shapes: *zp.ShapeStore,
    gpa: Allocator,
    pieces: []const convex_pieces.Corners,
) !Model {
    var parts: [most_pieces]zp.CompoundChild = undefined;
    for (pieces, parts[0..pieces.len]) |*corners, *part| {
        const shape: zp.ShapeId = try shapes.addConvexHull(gpa, corners.slice());
        // The engine moves a hull's corners around the middle of its weight. How far it moved the lowest of them says
        // where that is.
        var lowest: Vec = corners.slice()[0];
        for (corners.slice()) |corner| {
            lowest = @min(lowest, corner);
        }
        const middle: Vec = lowest - shapes.get(shape).convex_hull.bounds.min;
        part.* = .{ .shape = shape, .local_pos = middle, .local_rot = zm.quat_identity };
    }
    const shape: zp.ShapeId = try shapes.addCompound(gpa, parts[0..pieces.len]);
    // It moves the pieces around the middle of the whole in the same way.
    const moved_parts: []const zp.CompoundChild = shapes.get(shape).compound.children;
    return .{ .shape = shape, .middle = parts[0].local_pos - moved_parts[0].local_pos };
}

/// A solid of any form, given by its closed surface.
fn addSolid(
    shapes: *zp.ShapeStore,
    gpa: Allocator,
    triangles: []const bvh.Triangle,
) !Model {
    const surface: []convex_pieces.Triangle = try gpa.alloc(convex_pieces.Triangle, triangles.len);
    defer gpa.free(surface);
    for (triangles, surface) |triangle, *corners| {
        corners.* = .{ triangle.v0, triangle.v1, triangle.v2 };
    }
    const pieces: []convex_pieces.Corners =
        try convex_pieces.cutIntoPieces(gpa, surface, most_pieces, piece_tolerance);
    defer gpa.free(pieces);
    return addPieces(shapes, gpa, pieces);
}

/// The ring, cut like a cake: each piece is the hull of a sector, and only its slight bend is lost.
fn addRing(
    shapes: *zp.ShapeStore,
    gpa: Allocator,
    triangles: []const bvh.Triangle,
) !Model {
    var sectors: [most_pieces]ArrayList(Vec) = @splat(.empty);
    defer for (&sectors) |*sector| {
        sector.deinit(gpa);
    };
    for (triangles) |triangle| {
        const middle: Vec = triangle.v0 + triangle.v1 + triangle.v2;
        const turn: f32 = atan2Rad(middle[2], middle[0]) / tau + 0.5; // from 0 to 1
        const sector: u32 = @min(zm.floori(u32, turn * _f32(most_pieces)), _u32(most_pieces - 1));
        try sectors[sector].appendSlice(gpa, &.{ triangle.v0, triangle.v1, triangle.v2 });
    }
    var pieces: [most_pieces]convex_pieces.Corners = undefined;
    for (&sectors, &pieces) |*sector, *piece| {
        piece.* = try convex_pieces.closeCorners(gpa, sector.items, 0.001);
    }
    return addPieces(shapes, gpa, &pieces);
}

// ---- The box ----

/// The world moves in steps of 1/240 s at the most: a wall stops what flies into it only at the next step, and at
/// 10 m/s that is 4 cm on. A picture moves it by a tenth of a second at the most; slower pictures slow it down.
const longest_step: f32 = 1.0 / 240.0;
const longest_advance: f32 = 0.1;

/// How the hand pulls: towards its goal at so many times the distance to it a second, at a speed and with an
/// acceleration of at most so much. What it holds stops spinning at so many times its spin a second.
const pull_stiffness: f32 = 14.0;
const pull_speed: f32 = 6.0;
const pull_acceleration: f32 = 100.0;
const pull_spin_damping: f32 = 8.0;
/// How near the walls the hand itself may come.
const hand_margin: Vec = vec(0.03, 0.03, 0.03);

/// A toy that moved less than this since the picture last showed it stays where it was: 0.1 mm, or that much at the end
/// of a lever of 1 m. The picture then gathers samples, and clears.
const least_move: f32 = 1.0e-4;

/// What a turning push on a body does to its spin, as the body stands now.
fn spinResponse(body: *const zp.Body, motion: *const zp.Motion) Mat3 {
    const principal_axes: Quat = zm.qmul(body.rot, motion.inertia_rotation);
    var response: Mat3 = undefined;
    for (&response.col, [3]Vec{ vec(1, 0, 0), vec(0, 1, 0), vec(0, 0, 1) }) |*column, push| {
        const along_axes: Vec = rotate(zm.conjugate(principal_axes), push);
        column.* = rotate(principal_axes, along_axes * motion.inv_inertia_diagonal);
    }
    return response;
}

/// `vector`, shortened to `longest` when it is longer.
fn atMost(vector: Vec, longest: f32) Vec {
    const own_length: f32 = length3(vector);
    return if (own_length > longest) vector * splat(longest / own_length) else vector;
}

pub const ToyBox = struct {
    const Placed = struct {
        body: zp.BodyHandle,
        /// The middle of the toy's weight, in the frame its triangles are given in.
        middle: Vec,
        /// Where it came to rest at first: the middle of its weight and its turn.
        home: Pose,
        /// Where the picture shows it.
        shown: Pose,

        /// Takes a point of its triangles to where the picture shows it.
        fn transform(placed: *const Placed) bvh.Affine3 {
            const rotation: Quat = placed.shown.rot;
            const right: Vec = rotate(rotation, vec(1.0, 0.0, 0.0));
            const up: Vec = rotate(rotation, vec(0.0, 1.0, 0.0));
            const front: Vec = rotate(rotation, vec(0.0, 0.0, 1.0));
            const shift: Vec = placed.shown.pos - rotate(rotation, placed.middle);
            return .{
                .row0 = vec4(right[0], up[0], front[0], shift[0]),
                .row1 = vec4(right[1], up[1], front[1], shift[1]),
                .row2 = vec4(right[2], up[2], front[2], shift[2]),
            };
        }
    };

    /// The toy held by the pointer.
    const Hand = struct {
        toy: Toy,
        /// The point it is held by, from the middle of its weight, in its own frame.
        grip: Vec,
        /// How far in front of the eye the hand is: it moves in a plane that faces the view.
        depth: f32,
        /// Where it wants the grip.
        goal: Vec,
    };

    gpa: Allocator,
    world: zp.World,
    toys: EnumArray(Toy, Placed),
    hand: ?Hand = null,
    /// The time the world is behind the clock.
    time_owed: f32 = 0.0,

    /// Makes the bodies from the triangles of `meshes` (`buildMeshes`) and lets them come to rest.
    pub fn init(gpa: Allocator, meshes: *const [mesh_count][]const bvh.Triangle) !ToyBox {
        var world: zp.World = try .init(gpa, 32);
        errdefer world.deinit(gpa);
        // The engine's own values suit things a few times larger.
        world.settings.penetration_slop = 0.003;
        world.settings.speculative_distance = 0.02;
        world.settings.min_velocity_for_restitution = 0.3;
        world.settings.point_velocity_sleep_threshold = 0.015;

        const walls = [_]struct { inward: Vec, distance: f32 }{
            .{ .inward = vec(0.0, 1.0, 0.0), .distance = -room_low[1] },
            .{ .inward = vec(0.0, -1.0, 0.0), .distance = room_high[1] },
            .{ .inward = vec(1.0, 0.0, 0.0), .distance = -room_low[0] },
            .{ .inward = vec(-1.0, 0.0, 0.0), .distance = room_high[0] },
            .{ .inward = vec(0.0, 0.0, 1.0), .distance = -room_low[2] },
            .{ .inward = vec(0.0, 0.0, -1.0), .distance = room_high[2] },
        };
        for (walls) |wall| {
            _ = try world.createBody(.{
                .shape = try world.shapes.addPlane(gpa, wall.inward, wall.distance, 4.0),
                .position = splat(0.0),
                .motion_type = .static,
                .restitution = 0.2,
            });
        }

        var toys: EnumArray(Toy, Placed) = undefined;
        for (all_toys) |toy| {
            const triangles: []const bvh.Triangle = meshes[meshOf(toy)];
            const model: Model = switch (toy) {
                .helmet, .bunny => try addSolid(&world.shapes, gpa, triangles),
                .mirror_ball => try addBall(&world.shapes, gpa, mirror_ball_radius),
                .glass_ball => try addBall(&world.shapes, gpa, glass_ball_radius),
                .gold_ring => try addRing(&world.shapes, gpa, triangles),
                .tall_block => try addBlock(&world.shapes, gpa, tall_block_size),
                .cube => try addBlock(&world.shapes, gpa, cube_size),
            };
            const character: Character = characterOf(toy);
            const rotation: Quat = zm.quatFromAxisAngle(vec(0.0, 1.0, 0.0), character.yaw);
            const home: Pose = .{ .pos = character.foot + rotate(rotation, model.middle), .rot = rotation };
            const body: zp.BodyHandle = try world.createBody(.{
                .shape = model.shape,
                .position = home.pos,
                .rotation = home.rot,
                .density = character.density,
                .friction = character.friction,
                .restitution = character.bounce,
                .angular_damping = character.spin_damping,
                .max_linear_speed = 10.0,
                .max_angular_speed = 30.0,
            });
            toys.set(toy, .{ .body = body, .middle = model.middle, .home = home, .shown = home });
        }

        var box: ToyBox = .{ .gpa = gpa, .world = world, .toys = toys };
        try box.settle();
        return box;
    }

    pub fn deinit(box: *ToyBox) void {
        box.world.deinit(box.gpa);
    }

    /// Lets everything come to rest, and makes that the place it goes back to.
    fn settle(box: *ToyBox) !void {
        const longest_settling: f32 = 4.0;
        for (0..zm.ceili(u32, longest_settling / longest_step)) |_| {
            if (box.isAtRest()) {
                break;
            }
            try zp.step(&box.world, longest_step);
        }
        for (all_toys) |toy| {
            const placed: *Placed = box.toys.getPtr(toy);
            placed.home = box.poseOf(toy);
            placed.shown = placed.home;
        }
    }

    pub fn isAtRest(box: *const ToyBox) bool {
        return box.hand == null and box.world.active.items.len == 0;
    }

    /// Where a toy is: the middle of its weight and its turn.
    fn poseOf(box: *const ToyBox, toy: Toy) Pose {
        const body: *const zp.Body = &box.world.bodies.data[box.toys.getPtrConst(toy).body.index()];
        return .{ .pos = body.com_pos, .rot = body.rot };
    }

    fn put(box: *ToyBox, toy: Toy, pose: Pose) !void {
        const body: zp.BodyHandle = box.toys.getPtrConst(toy).body;
        try box.world.setTransform(box.gpa, body.index(), pose.pos, pose.rot);
        try box.world.setLinearVelocity(box.gpa, body, splat(0.0));
        try box.world.setAngularVelocity(box.gpa, body, splat(0.0));
    }

    /// Puts every toy back where it was at first.
    pub fn tidy(box: *ToyBox) !void {
        box.hand = null;
        for (all_toys) |toy| {
            try box.put(toy, box.toys.getPtrConst(toy).home);
        }
    }

    // ---- The hand ----

    /// Takes `toy` by the point `grip` of its surface, seen from `eye` in the direction `forward`.
    pub fn grab(
        box: *ToyBox,
        toy: Toy,
        grip: Vec,
        eye: Vec,
        forward: Vec,
    ) void {
        const pose: Pose = box.poseOf(toy);
        box.hand = .{
            .toy = toy,
            .grip = rotate(zm.conjugate(pose.rot), grip - pose.pos),
            .depth = dot3(grip - eye, forward),
            .goal = grip,
        };
    }

    /// Moves the hand to where the pointer is: on the line from `eye` along `direction`, in the hand's own plane, and
    /// inside the room. `farther` times as far from the eye as before.
    pub fn moveHand(
        box: *ToyBox,
        eye: Vec,
        forward: Vec,
        direction: Vec,
        farther: f32,
    ) void {
        const hand: *Hand = if (box.hand) |*hand| hand else return;
        const nearest: f32 = 0.2;
        const deepest: f32 = length3(eye) + 4.0; // behind every corner of the room, from anywhere
        hand.depth = clamp(hand.depth * farther, nearest, deepest);
        const on_the_line: Vec = eye + direction * splat(hand.depth / @max(dot3(direction, forward), 0.1));
        hand.goal = clamp(on_the_line, room_low + hand_margin, room_high - hand_margin);
    }

    /// Lets go: the toy keeps its speed, and flies on if it had any.
    pub fn letGo(box: *ToyBox) void {
        box.hand = null;
    }

    /// The hand's part of a step, before the world's: changes the speed of the grip towards the goal. The world adds
    /// gravity after it, which holds the grip 3 mm under the goal.
    fn pull(box: *ToyBox, step_time: f32) !void {
        const hand: Hand = box.hand orelse return;
        const index: zp.BodyIndex = box.toys.getPtrConst(hand.toy).body.index();
        const pose: Pose = box.poseOf(hand.toy);
        const lever: Vec = rotate(pose.rot, hand.grip);
        const grip: Vec = pose.pos + lever;

        const wanted_velocity: Vec = atMost((hand.goal - grip) * splat(pull_stiffness), pull_speed);
        const velocity: Vec = box.world.getPointVelocity(index, grip);
        const velocity_change: Vec = atMost(wanted_velocity - velocity, pull_acceleration * step_time);

        // What an impulse at the grip does to the grip's own speed: it pushes the toy, and turns it about its middle.
        const motion: *zp.Motion = &box.world.motion[index];
        const lever_matrix: Mat3 = .skew(lever);
        const spin: Mat3 = spinResponse(&box.world.bodies.data[index], motion);
        const response: Mat3 = Mat3.diagonal(motion.inv_mass).add(lever_matrix.mul(spin).mul(lever_matrix).scale(-1.0));
        const impulse_for: Mat3 = response.inverse() orelse return;
        const impulse: Vec = impulse_for.mulVec(velocity_change);
        try box.world.addImpulseAtPosition(box.gpa, index, impulse, grip);
        motion.ang_vel *= splat(@exp(-pull_spin_damping * step_time));
    }

    // ---- Time ----

    /// Notes that a frame of `frame_time` seconds has passed. The world catches up when the next picture begins
    /// (`advance`): a frame may show the last picture again, or a part of the next one.
    pub fn wait(box: *ToyBox, frame_time: f32) void {
        box.time_owed = clamp(box.time_owed + frame_time, 0.0, longest_advance);
    }

    /// Moves the world by the time it is behind.
    pub fn advance(box: *ToyBox) !void {
        const time: f32 = box.time_owed;
        box.time_owed = 0.0;
        if (time == 0.0 or box.isAtRest()) {
            return;
        }
        // The twentieth taken off keeps a frame measured a hair over a sixtieth of a second in four steps.
        const step_count: u32 = @max(1, zm.ceili(u32, time / longest_step - 0.05));
        const step_time: f32 = time / _f32(step_count);
        for (0..step_count) |_| {
            try box.pull(step_time);
            try zp.step(&box.world, step_time);
        }
        try box.bringBackTheLost();
    }

    /// Puts back what is no longer in the room. A place that is not a number is not in it either: no comparison with it
    /// is true.
    fn bringBackTheLost(box: *ToyBox) !void {
        for (all_toys) |toy| {
            const place: Vec = box.poseOf(toy).pos;
            const is_in_the_room: bool = @reduce(.And, place >= room_low) and @reduce(.And, place <= room_high);
            if (is_in_the_room) {
                continue;
            }
            const is_held: bool = if (box.hand) |hand| hand.toy == toy else false;
            if (is_held) {
                box.hand = null;
            }
            try box.put(toy, box.toys.getPtrConst(toy).home);
        }
    }

    // ---- For the picture ----

    /// The instances of a new box: the room, and each toy where it is.
    pub fn makeInstances(box: *const ToyBox) [mesh_count]bvh.Instance {
        var instances: [mesh_count]bvh.Instance = undefined;
        instances[0] = bvh.Instance.init(.identity, 0, 0, 0, bvh.default_instance_mask);
        for (all_toys) |toy| {
            const mesh: u32 = meshOf(toy);
            const transform: bvh.Affine3 = box.toys.getPtrConst(toy).transform();
            instances[mesh] = bvh.Instance.init(transform, mesh, mesh, 0, bvh.default_instance_mask);
        }
        return instances;
    }

    /// Moves the instances of the toys that moved. False when none did: the picture may go on as it is.
    pub fn placeInstances(box: *ToyBox, instances: *[mesh_count]bvh.Instance) bool {
        var has_moved: bool = false;
        for (all_toys) |toy| {
            const placed: *Placed = box.toys.getPtr(toy);
            const pose: Pose = box.poseOf(toy);
            const way: f32 = length3(pose.pos - placed.shown.pos);
            const to_new: Quat = zm.qmul(pose.rot, zm.conjugate(placed.shown.rot));
            const turn: f32 = 2.0 * length3(to_new); // the angle: small, its sine is as good
            const is_still: bool = way < least_move and turn < least_move;
            if (is_still) {
                continue;
            }
            placed.shown = pose;
            instances[meshOf(toy)].setTransform(placed.transform());
            has_moved = true;
        }
        return has_moved;
    }
};

// ---- Tests ----

const testing = std.testing;

/// Meshes that stand in for the helmet and the bunny, which are megabytes to read: a wedge, and a step of two blocks.
const Stand = struct {
    arena: ArenaAllocator,
    meshes: [mesh_count][]const bvh.Triangle,

    fn init(gpa: Allocator) !Stand {
        var arena: ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const wedge: []bvh.Triangle = try buildBlock(arena.allocator(), vec(0.5, 0.4, 0.4), .white);
        for (wedge) |*triangle| {
            for ([3]*Vec{ &triangle.v0, &triangle.v1, &triangle.v2 }) |corner| {
                const is_on_top: bool = corner[1] > 0.2;
                if (is_on_top) {
                    corner[0] = -0.25; // the top's two sides fall together: a wedge
                }
            }
        }
        var step: ArrayList(bvh.Triangle) = .empty;
        try step.appendSlice(arena.allocator(), try buildBlock(arena.allocator(), vec(0.6, 0.2, 0.4), .aqua_glass));
        for (try buildBlock(arena.allocator(), vec(0.2, 0.35, 0.4), .aqua_glass)) |triangle| {
            const onto_the_end: Vec = vec(-0.2, 0.2, 0.0);
            var moved: bvh.Triangle = triangle;
            moved.v0 += onto_the_end;
            moved.v1 += onto_the_end;
            moved.v2 += onto_the_end;
            try step.append(arena.allocator(), moved);
        }
        // Before the arena is copied into the result: a copy made first would not know of what is allocated after it.
        const meshes: [mesh_count][]const bvh.Triangle = try buildMeshes(arena.allocator(), wedge, step.items);
        return .{ .arena = arena, .meshes = meshes };
    }

    fn deinit(stand: *Stand) void {
        stand.arena.deinit();
    }
};

/// How far `point` lies outside the shape a toy collides as, where its body is: 0 or less inside it.
fn distanceOutside(box: *const ToyBox, toy: Toy, point: Vec) f32 {
    const pose: Pose = box.poseOf(toy);
    const body: *const zp.Body = &box.world.bodies.data[box.toys.getPtrConst(toy).body.index()];
    const local: Vec = rotate(zm.conjugate(pose.rot), point - pose.pos);
    switch (box.world.shapes.get(body.shape).*) {
        .sphere => |ball| return length3(local) - ball.radius,
        .box => |block| {
            const beyond: Vec = @abs(local) - block.half_extent;
            return @max(beyond[0], beyond[1], beyond[2]);
        },
        .compound => |compound| {
            var nearest: f32 = inf(f32);
            for (compound.children) |child| {
                const hull: *const zp.ConvexHull = &box.world.shapes.get(child.shape).convex_hull;
                var farthest: f32 = -inf(f32);
                for (hull.faces) |face| {
                    farthest = @max(farthest, dot3(face.normal, local - child.local_pos) - face.plane_offset);
                }
                nearest = @min(nearest, farthest);
            }
            return nearest;
        },
        else => unreachable,
    }
}

/// The lowest and the highest corner of everything the picture shows of a toy.
fn drawnBounds(triangles: []const bvh.Triangle, instance: *const bvh.Instance) bvh.Bounds3 {
    var bounds: bvh.Bounds3 = .empty;
    for (triangles) |triangle| {
        for ([3]Vec{ triangle.v0, triangle.v1, triangle.v2 }) |corner| {
            bounds.extendPoint(instance.obj_to_world.transformPoint(corner));
        }
    }
    return bounds;
}

test "toy box: every toy is drawn where it collides, however it lies" {
    const gpa: Allocator = testing.allocator;
    var stand: Stand = try .init(gpa);
    defer stand.deinit();
    var box: ToyBox = try .init(gpa, &stand.meshes);
    defer box.deinit();
    var instances: [mesh_count]bvh.Instance = box.makeInstances();
    var random: Random.DefaultPrng = .init(3);
    const r: Random = random.random();
    for (all_toys) |toy| {
        const axis: Vec = normalize3(vec(r.floatNorm(f32), r.floatNorm(f32), r.floatNorm(f32)));
        const turned: Quat = zm.quatFromAxisAngle(axis, r.float(f32) * pi);
        try box.put(toy, .{ .pos = vec(0.3, 1.1, -0.2), .rot = turned });
        try testing.expect(box.placeInstances(&instances));
        var farthest_out: f32 = -inf(f32);
        var nearest_out: f32 = inf(f32);
        for (stand.meshes[meshOf(toy)]) |triangle| {
            const corner: Vec = instances[meshOf(toy)].obj_to_world.transformPoint(triangle.v0);
            const outside: f32 = distanceOutside(&box, toy, corner);
            farthest_out = @max(farthest_out, outside);
            nearest_out = @min(nearest_out, outside);
        }
        // Every corner drawn lies on the surface that collides. Inside it lie the ring's, where a sector's hull fills
        // its bend, and the step's, where its two blocks meet.
        try testing.expect(farthest_out < 1.5 * piece_tolerance);
        const is_convex: bool = toy != .gold_ring and toy != .bunny;
        try testing.expect(!is_convex or nearest_out > -1.5 * piece_tolerance);
        try testing.expect(nearest_out > -0.1);
    }
}

test "toy box: everything comes to rest inside the room, sleeps, and stands on something" {
    const gpa: Allocator = testing.allocator;
    var stand: Stand = try .init(gpa);
    defer stand.deinit();
    var box: ToyBox = try .init(gpa, &stand.meshes);
    defer box.deinit();
    try testing.expect(box.isAtRest());
    const instances: [mesh_count]bvh.Instance = box.makeInstances();
    const least: Vec = room_low - splat(0.01);
    const most: Vec = room_high + splat(0.01);
    for (all_toys) |toy| {
        const bounds: bvh.Bounds3 = drawnBounds(stand.meshes[meshOf(toy)], &instances[meshOf(toy)]);
        try testing.expect(@reduce(.And, bounds.lower >= least) and @reduce(.And, bounds.upper <= most));
    }
    // The ball lies on the tall block, the ring on the cube, as they were put.
    try testing.expectApproxEqAbs(
        tall_block_size[1] + mirror_ball_radius,
        box.toys.getPtrConst(.mirror_ball).home.pos[1],
        0.005,
    );
    try testing.expectApproxEqAbs(cube_size[1] + ring_thickness, box.toys.getPtrConst(.gold_ring).home.pos[1], 0.005);
    // At rest the picture may gather samples: nothing moves in it, whatever time passes.
    var moved: [mesh_count]bvh.Instance = instances;
    box.wait(0.05);
    try box.advance();
    try testing.expect(!box.placeInstances(&moved));
}

test "toy box: the hand lifts a toy by the point it took, and a throw flies on" {
    const gpa: Allocator = testing.allocator;
    var stand: Stand = try .init(gpa);
    defer stand.deinit();
    var box: ToyBox = try .init(gpa, &stand.meshes);
    defer box.deinit();
    const eye: Vec = vec(0.0, 1.0, 4.0);
    const forward: Vec = vec(0.0, 0.0, -1.0);
    for (all_toys) |toy| {
        try box.tidy();
        const start: Pose = box.poseOf(toy);
        const grip: Vec = start.pos + vec(0.0, 0.1, 0.05);
        box.grab(toy, grip, eye, forward);
        // Up and to the left, far from the middle of the view, at the depth it was taken.
        const goal: Vec = vec(-0.6, 1.4, grip[2]);
        for (0..120) |_| {
            box.moveHand(eye, forward, normalize3(goal - eye), 1.0);
            box.wait(1.0 / 60.0);
            try box.advance();
        }
        const lever: Vec = rotate(box.poseOf(toy).rot, box.hand.?.grip);
        const held: Vec = box.poseOf(toy).pos + lever;
        try testing.expect(length3(held - goal) < 0.01);
        // It hangs from there: the middle of its weight is under the hand, and has stopped swinging.
        const spin: Vec = box.world.getAngularVelocity(box.toys.getPtrConst(toy).body.index());
        try testing.expect(lever[1] > 0.99 * length3(lever));
        try testing.expect(length3(spin) < 1.0);

        // Moved to the right at 2.4 m/s and let go, it goes on to the right.
        for (0..15) |i| {
            const on_the_way: Vec = goal + vec(0.04 * _f32(i), 0.0, 0.0);
            box.moveHand(eye, forward, normalize3(on_the_way - eye), 1.0);
            box.wait(1.0 / 60.0);
            try box.advance();
        }
        box.letGo();
        const thrown: Vec = box.world.getLinearVelocity(box.toys.getPtrConst(toy).body.index());
        try testing.expect(thrown[0] > 1.0 and thrown[0] < 5.0);
        const place: f32 = box.poseOf(toy).pos[0];
        box.wait(1.0 / 30.0);
        try box.advance();
        try testing.expect(box.poseOf(toy).pos[0] > place + 0.02);
    }
}

test "toy box: whatever is thrown stays in the room and comes to rest again" {
    const gpa: Allocator = testing.allocator;
    var stand: Stand = try .init(gpa);
    defer stand.deinit();
    var box: ToyBox = try .init(gpa, &stand.meshes);
    defer box.deinit();
    var random: Random.DefaultPrng = .init(11);
    const r: Random = random.random();
    var shown: [mesh_count]bvh.Instance = box.makeInstances();
    for (0..240) |frame| {
        if (frame % 40 == 0) {
            for (all_toys) |toy| {
                const body: zp.BodyHandle = box.toys.getPtrConst(toy).body;
                const throw: Vec = vec(r.floatNorm(f32), r.floatNorm(f32), r.floatNorm(f32)) * splat(3.0);
                try box.world.setLinearVelocity(gpa, body, throw);
            }
        }
        box.wait(1.0 / 60.0);
        try box.advance();
        _ = box.placeInstances(&shown);
        for (all_toys) |toy| {
            const bounds: bvh.Bounds3 = drawnBounds(stand.meshes[meshOf(toy)], &shown[meshOf(toy)]);
            const beyond: Vec = @max(room_low - bounds.lower, bounds.upper - room_high);
            try testing.expect(@max(beyond[0], beyond[1], beyond[2]) < 0.04);
        }
    }
    for (0..600) |_| {
        box.wait(1.0 / 60.0);
        try box.advance();
    }
    try testing.expect(box.isAtRest());
    // Put away, everything is where it was at first.
    try box.tidy();
    for (all_toys) |toy| {
        const home: Pose = box.toys.getPtrConst(toy).home;
        try testing.expectEqual(home.pos, box.poseOf(toy).pos);
    }
}
