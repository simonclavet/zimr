//! A HOUSE LIT BY TORCHES: 36 rooms, each with six torches on its walls, and a lantern in every fourth. From any one
//! place most of its lights are behind a wall, which is what makes many lamps hard.
//!
//! It stands on the game world (`raytracer.RtWorld`), and uses it as a game would. The walls are one mesh; what there
//! is more than one of, a torch or a barrel, is a mesh placed by entities. A torch that goes out is an entity and a
//! light taken from the world. The finger finds a torch, and the camera the wall behind it, in the trees the picture is
//! traced with.
const std = @import("std");
const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const Random = std.Random;
const DefaultPrng = Random.DefaultPrng;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectApproxEqRel = std.testing.expectApproxEqRel;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;
const z = @import("zimr");
const zm = @import("zm");
const rt = @import("raytracer");
const Rectangle = z.Rectangle;
const bvh = z.bvtree;
const rk = rt.rk;
const rt_world = rt.rt_world;
const Affine3 = bvh.Affine3;
const RtWorld = rt.RtWorld;
const TraceRay = bvh.TraceRay;
const Triangle = bvh.Triangle;
const Ray = zm.Ray;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const cross = zm.cross;
const distance3 = zm.distance3;
const dot3 = zm.dot3;
const length2 = zm.length2;
const length3 = zm.length3;
const normalize3 = zm.normalize3;
const pi = zm.pi;
const sincosTurns = zm.sincosTurns;
const tanTurns = zm.tanTurns;
const splat = zm.splat;
const vec = zm.vec;
const _f32 = zm._f32;
const _u32 = zm._u32;

const rooms_each_way: u32 = 6;
pub const room_count: u32 = rooms_each_way * rooms_each_way;
const torches_a_room: u32 = 6;
pub const torch_count: u32 = room_count * torches_a_room;

/// All in metres. A room goes from the middle of a wall to the middle of the next one, and the house stands around
/// x = z = 0.
const room_size: f32 = 5.0;
const half_house: f32 = 0.5 * room_size * _f32(rooms_each_way);
pub const wall_height: f32 = 3.0;
const half_wall: f32 = 0.15;
const half_door: f32 = 0.65;
const door_height: f32 = 2.2;
/// How high the camera's target stands after a step, and how near a wall it comes.
const eye_height: f32 = 1.35;
const wall_margin: f32 = 0.45;

/// Whether an eye stands higher than the walls.
pub fn isAbove(eye: Vec) bool {
    return eye[1] > wall_height;
}

/// Where the room of a place begins and ends along x, or along z, `margin` before its walls.
fn reachOfRoom(place: f32, margin: f32) [2]f32 {
    const inner_side: f32 = half_house - half_wall;
    const room: f32 = @floor((clamp(place, -inner_side, inner_side) + half_house) / room_size);
    const first_wall: f32 = room * room_size - half_house;
    const from_wall: f32 = half_wall + margin;
    return .{ first_wall + from_wall, first_wall + room_size - from_wall };
}

/// The nearest place inside a room, at arm's length from its walls, and higher than all that stands on its floor.
pub fn insideRoom(place: Vec) Vec {
    const along_x: [2]f32 = reachOfRoom(place[0], wall_margin);
    const along_z: [2]f32 = reachOfRoom(place[2], wall_margin);
    return vec(
        clamp(place[0], along_x[0], along_x[1]),
        clamp(place[1], 1.25, 2.2),
        clamp(place[2], along_z[0], along_z[1]),
    );
}

/// What the camera shows first: a corner of a room, and doors into others on both sides of it.
pub const first_view: z.OrbitCamera = .{
    .target = vec(2.5, eye_height, -7.5),
    .yaw = 2.2,
    .pitch = 0.05,
    .distance = 2.0,
};

/// THE ANGLE THE EYE SEES, from the top of the view to its bottom. In an upright window it grows, or a wall would fill
/// all of the width.
pub fn fovyDeg(view: Rectangle) f32 {
    const wide: f32 = 62.0;
    const upright: f32 = 82.0;
    const shape_of_a_phone: f32 = 0.5;
    const uprightness: f32 = (1.0 - view.width / view.height) / (1.0 - shape_of_a_phone);
    return wide + (upright - wide) * clamp(uprightness, 0.0, 1.0);
}

/// Where the camera is on its way to, a little nearer each picture.
pub const Walk = struct {
    target: Vec,
    yaw: f32,
    pitch: f32,
    distance: f32,

    /// Above the whole house, all of it in view. The camera turns to the nearest of its four sides, and a little past.
    pub fn above(cam: z.OrbitCamera, view: Rectangle) Walk {
        const past_a_side: f32 = 0.3;
        const quarter: f32 = 0.5 * pi;
        const half_view_in_turns: f32 = fovyDeg(view) / 720.0;
        const half_height_at_a_metre: f32 = tanTurns(half_view_in_turns);
        const half_width_at_a_metre: f32 = half_height_at_a_metre * view.width / view.height;
        // Looked down on, the house is less high than wide. Its near side is some 10 m nearer than its middle.
        const for_its_height: f32 = 0.92 * half_house / half_height_at_a_metre;
        const for_its_width: f32 = 1.22 * half_house / half_width_at_a_metre;
        return .{
            .target = vec(0.0, eye_height, 0.0),
            .yaw = @round((cam.yaw - past_a_side) / quarter) * quarter + past_a_side,
            .pitch = 1.05,
            .distance = 10.0 + @max(for_its_height, for_its_width),
        };
    }

    /// Into a room, to look at it from the height of a person.
    pub fn into(cam: z.OrbitCamera, target: Vec) Walk {
        const is_from_above: bool = isAbove(cam.eye());
        return .{
            .target = target,
            .yaw = cam.yaw,
            .pitch = if (is_from_above) first_view.pitch else cam.pitch,
            .distance = if (is_from_above) first_view.distance else cam.distance,
        };
    }
};

/// The light of a torch on what faces it from a metre away, and that of a square metre of a lantern.
const torch_light: Vec = vec(1.54, 0.82, 0.34);
const lantern_light: Vec = vec(6.6, 7.8, 10.2);
const night_sky: Vec = vec(0.006, 0.010, 0.022);

/// What things are made of. A triangle names its paint by number, and every mesh is given all of them.
const Paint = enum(u32) {
    cream,
    rose,
    sage,
    slate,
    ochre,
    stone,
    timber,
    board_light,
    board,
    board_dark,
    tile_light,
    tile_dark,
    iron,
    brass,
    mirror,
    cloth_red,
    cloth_blue,
    cloth_gold,
    flame_foot,
    flame,
    flame_tip,
    lantern,

    /// The plaster of the walls: the first five.
    const plaster_count: u32 = 5;

    fn material(self: Paint) rk.Material {
        const flame: rk.Material = .{ .kind = rk.material_emissive, .glow = rk.glow_only_seen };
        return switch (self) {
            .cream => .{ .albedo = vec(0.74, 0.68, 0.57) },
            .rose => .{ .albedo = vec(0.62, 0.30, 0.24) },
            .sage => .{ .albedo = vec(0.40, 0.52, 0.36) },
            .slate => .{ .albedo = vec(0.33, 0.42, 0.55) },
            .ochre => .{ .albedo = vec(0.70, 0.50, 0.22) },
            .stone => .{ .albedo = vec(0.42, 0.41, 0.39) },
            .timber => .{ .albedo = vec(0.20, 0.12, 0.07) },
            .board_light => waxed(vec(0.44, 0.29, 0.16)),
            .board => waxed(vec(0.37, 0.23, 0.12)),
            .board_dark => waxed(vec(0.30, 0.18, 0.09)),
            .tile_light => waxed(vec(0.55, 0.52, 0.46)),
            .tile_dark => waxed(vec(0.13, 0.14, 0.16)),
            .iron => .{ .albedo = vec(0.36, 0.35, 0.34), .kind = rk.material_metal, .roughness = 0.45 },
            .brass => .{ .albedo = vec(0.90, 0.70, 0.36), .kind = rk.material_metal, .roughness = 0.18 },
            .mirror => .{ .albedo = vec(0.90, 0.92, 0.93), .kind = rk.material_metal, .roughness = 0.0 },
            .cloth_red => .{ .albedo = vec(0.46, 0.08, 0.07) },
            .cloth_blue => .{ .albedo = vec(0.08, 0.14, 0.34) },
            .cloth_gold => .{ .albedo = vec(0.66, 0.46, 0.14) },
            .flame_foot => blk: {
                var foot: rk.Material = flame;
                foot.emission = vec(2.4, 0.75, 0.12);
                break :blk foot;
            },
            .flame => blk: {
                var middle: rk.Material = flame;
                middle.emission = vec(6.5, 3.4, 0.95);
                break :blk middle;
            },
            .flame_tip => blk: {
                var tip: rk.Material = flame;
                tip.emission = vec(3.6, 1.35, 0.22);
                break :blk tip;
            },
            .lantern => .{ .kind = rk.material_emissive, .glow = rk.glow_in_table, .emission = lantern_light },
        };
    }

    fn waxed(albedo: Vec) rk.Material {
        return .{ .albedo = albedo, .kind = rk.material_principled, .roughness = 0.32 };
    }
};
const all_paints: []const Paint = std.enums.values(Paint);

// ---- What is drawn ----

/// A mesh in the making. Its triangles go round counterclockwise, seen from outside.
const Shape = struct {
    arena: Allocator,
    triangles: ArrayList(Triangle) = .empty,

    /// Four corners in a plane, seen from where `cross(along, up)` points.
    fn addQuad(
        self: *Shape,
        corner: Vec,
        along: Vec,
        up: Vec,
        paint: Paint,
    ) Allocator.Error!void {
        const across: Vec = corner + along + up;
        for ([2][3]Vec{ .{ corner, corner + along, across }, .{ corner, across, corner + up } }) |corners| {
            try self.triangles.append(self.arena, .{
                .v0 = corners[0],
                .v1 = corners[1],
                .v2 = corners[2],
                .prim_id = _u32(self.triangles.items.len),
                .material_id = @backingInt(paint),
            });
        }
    }

    /// A block whose sides may each have another paint: -x, +x, -y, +y, -z, +z.
    fn addPaintedBox(
        self: *Shape,
        low: Vec,
        high: Vec,
        paints: [6]Paint,
    ) Allocator.Error!void {
        const size: Vec = high - low;
        const x: Vec = vec(size[0], 0.0, 0.0);
        const y: Vec = vec(0.0, size[1], 0.0);
        const depth: Vec = vec(0.0, 0.0, size[2]);
        try self.addQuad(low, depth, y, paints[0]);
        try self.addQuad(low + x, y, depth, paints[1]);
        try self.addQuad(low, x, depth, paints[2]);
        try self.addQuad(low + y, depth, x, paints[3]);
        try self.addQuad(low, y, x, paints[4]);
        try self.addQuad(low + depth, x, y, paints[5]);
    }

    fn addBox(self: *Shape, low: Vec, high: Vec, paint: Paint) Allocator.Error!void {
        try self.addPaintedBox(low, high, @splat(paint));
    }

    /// A body of revolution about the vertical through `foot`. `outline` goes from its bottom to its top, each place a
    /// radius and a height, and the surface is round along it too. A place given twice is an edge.
    fn addTurned(
        self: *Shape,
        foot: Vec,
        outline: []const [2]f32,
        paint: Paint,
    ) Allocator.Error!void {
        const side_count: u32 = 20;
        for (1..outline.len) |place| {
            const low: [2]f32 = outline[place - 1];
            const high: [2]f32 = outline[place];
            const own_lean: Vec2 = leanOf(low, high);
            if (length2(own_lean) == 0.0) {
                continue;
            }
            // Shared with the next piece on each side, unless an edge lies between.
            const lean_below: Vec2 = if (place > 1) leanOf(outline[place - 2], low) else .{ 0.0, 0.0 };
            const lean_above: Vec2 = if (place + 1 < outline.len) leanOf(high, outline[place + 1]) else .{ 0.0, 0.0 };
            const low_lean: Vec2 = ofLengthOne(own_lean + lean_below);
            const high_lean: Vec2 = ofLengthOne(own_lean + lean_above);
            for (0..side_count) |side| {
                const from: f32 = _f32(side) / _f32(side_count);
                const to: f32 = _f32(side + 1) / _f32(side_count);
                var smooth: Triangle = .{
                    .v0 = foot + around(low, from),
                    .v1 = foot + around(high, from),
                    .v2 = foot + around(high, to),
                    .n0 = around(low_lean, from),
                    .n1 = around(high_lean, from),
                    .n2 = around(high_lean, to),
                    .prim_id = _u32(self.triangles.items.len),
                    .material_id = @backingInt(paint),
                };
                if (high[0] > 0.0) {
                    try self.triangles.append(self.arena, smooth);
                }
                smooth.v1 = smooth.v2;
                smooth.n1 = smooth.n2;
                smooth.v2 = foot + around(low, to);
                smooth.n2 = around(low_lean, to);
                smooth.prim_id = _u32(self.triangles.items.len);
                if (low[0] > 0.0) {
                    try self.triangles.append(self.arena, smooth);
                }
            }
        }
    }

    /// Where a piece of an outline faces, outward and upward. Nowhere when it has no length.
    fn leanOf(low: Vec2, high: Vec2) Vec2 {
        return ofLengthOne(.{ high[1] - low[1], low[0] - high[0] });
    }

    /// Nothing stays nothing.
    fn ofLengthOne(lean: Vec2) Vec2 {
        const size: f32 = length2(lean);
        return if (size > 0.0) .{ lean[0] / size, lean[1] / size } else .{ 0.0, 0.0 };
    }

    /// So far out from the axis and so high, after `turns` around it.
    fn around(outward_and_up: Vec2, turns: f32) Vec {
        const direction: zm.SinCos(f32) = sincosTurns(turns);
        return vec(outward_and_up[0] * direction.cos, outward_and_up[1], outward_and_up[0] * direction.sin);
    }
};

/// A number below `count` by lot, the same on every machine. A `usize` has 32 bits in a browser: drawn as one, it would
/// be another number there, and the phone's house would not be furnished as the desktop's is.
fn drawBelow(random: Random, count: u64) usize {
    return @intCast(random.uintLessThan(u64, count));
}

/// The middle of a wall, counted from the first: where rooms begin and end.
fn wallAt(line: usize) f32 {
    return room_size * _f32(line) - half_house;
}

/// The paint of a room's walls, never the same as a neighbour's.
fn plasterOf(column: usize, row: usize) Paint {
    return @fromBackingInt(_u32((2 * column + 3 * row) % Paint.plaster_count));
}

/// The wall between two rooms, or between one and the night: a stretch of the grid's line `line`, along x or along z.
/// Inside the house it has a doorway in its middle.
fn addWall(
    shape: *Shape,
    runs_along_x: bool,
    line: usize,
    stretch: usize,
) Allocator.Error!void {
    const Stretch = struct {
        runs_along_x: bool,
        middle: f32,

        fn at(self: @This(), along: f32, height: f32, across: f32) Vec {
            const side: f32 = self.middle + across;
            return if (self.runs_along_x) vec(along, height, side) else vec(side, height, along);
        }
    };
    const wall: Stretch = .{ .runs_along_x = runs_along_x, .middle = wallAt(line) };
    const begin: f32 = wallAt(stretch);
    const end: f32 = wallAt(stretch + 1);
    const middle: f32 = 0.5 * (begin + end);

    // Each side has the plaster of the room it is seen from.
    var paints: [6]Paint = @splat(.stone);
    const first_side: usize = if (runs_along_x) 4 else 0;
    if (line > 0) {
        paints[first_side] = if (runs_along_x) plasterOf(stretch, line - 1) else plasterOf(line - 1, stretch);
    }
    if (line < rooms_each_way) {
        paints[first_side + 1] = if (runs_along_x) plasterOf(stretch, line) else plasterOf(line, stretch);
    }

    const has_door: bool = line > 0 and line < rooms_each_way;
    const skirting: f32 = half_wall + 0.02;
    if (!has_door) {
        try shape.addPaintedBox(wall.at(begin, 0.0, -half_wall), wall.at(end, wall_height, half_wall), paints);
        try shape.addBox(wall.at(begin, 0.0, -skirting), wall.at(end, 0.14, skirting), .timber);
        return;
    }
    for ([2][2]f32{ .{ begin, middle - half_door }, .{ middle + half_door, end } }) |piece| {
        try shape.addPaintedBox(wall.at(piece[0], 0.0, -half_wall), wall.at(piece[1], wall_height, half_wall), paints);
        try shape.addBox(wall.at(piece[0], 0.0, -skirting), wall.at(piece[1], 0.14, skirting), .timber);
    }
    const above_door: Vec = wall.at(middle - half_door, door_height, -half_wall);
    try shape.addPaintedBox(above_door, wall.at(middle + half_door, wall_height, half_wall), paints);

    // The frame of the door: two posts, and a beam between them.
    const frame: f32 = half_wall + 0.035;
    const inner: f32 = half_door - 0.02;
    const outer: f32 = half_door + 0.10;
    for ([2][2]f32{ .{ middle - outer, middle - inner }, .{ middle + inner, middle + outer } }) |post| {
        try shape.addBox(wall.at(post[0], 0.0, -frame), wall.at(post[1], door_height + 0.10, frame), .timber);
    }
    const beam: Vec = wall.at(middle - inner, door_height - 0.02, -frame);
    try shape.addBox(beam, wall.at(middle + inner, door_height + 0.10, frame), .timber);
}

/// A floor of boards in one room, of tiles in the next, and a rug on the boards.
fn addFloor(
    shape: *Shape,
    column: usize,
    row: usize,
    random: Random,
) Allocator.Error!void {
    const corner: Vec = vec(wallAt(column), 0.0, wallAt(row));
    const is_tiled: bool = (column + row) % 2 == 1;
    if (is_tiled) {
        const tile_count: usize = 10;
        const tile: f32 = room_size / _f32(tile_count);
        for (0..tile_count) |along| {
            for (0..tile_count) |across| {
                const paint: Paint = if ((along + across) % 2 == 0) .tile_light else .tile_dark;
                const place: Vec = corner + vec(tile * _f32(along), 0.0, tile * _f32(across));
                try shape.addQuad(place, vec(0.0, 0.0, tile), vec(tile, 0.0, 0.0), paint);
            }
        }
        return;
    }
    const board_count: usize = 20;
    const width: f32 = room_size / _f32(board_count);
    for (0..board_count) |board| {
        const paint: Paint = ([3]Paint{ .board_light, .board, .board_dark })[drawBelow(random, 3)];
        const place: Vec = corner + vec(0.0, 0.0, width * _f32(board));
        try shape.addQuad(place, vec(0.0, 0.0, width), vec(room_size, 0.0, 0.0), paint);
    }
    const middle: Vec = corner + vec(0.5 * room_size, 0.0, 0.5 * room_size);
    const cloth: Paint = if (random.boolean()) .cloth_red else .cloth_blue;
    try shape.addBox(middle - vec(1.10, 0.0, 0.80), middle + vec(1.10, 0.010, 0.80), .cloth_gold);
    try shape.addBox(middle - vec(1.00, 0.0, 0.70), middle + vec(1.00, 0.014, 0.70), cloth);
}

/// Everything that stands still and is there once: the floors, the walls, and the posts where walls meet.
fn buildWalls(arena: Allocator, random: Random) Allocator.Error![]const Triangle {
    var shape: Shape = .{ .arena = arena };
    for (0..rooms_each_way) |row| {
        for (0..rooms_each_way) |column| {
            try addFloor(&shape, column, row, random);
        }
    }
    for (0..rooms_each_way + 1) |line| {
        for (0..rooms_each_way) |stretch| {
            try addWall(&shape, true, line, stretch);
            try addWall(&shape, false, line, stretch);
        }
        for (0..rooms_each_way + 1) |other_line| {
            const foot: Vec = vec(wallAt(line), 0.0, wallAt(other_line));
            try shape.addBox(foot - vec(0.19, 0.0, 0.19), foot + vec(0.19, wall_height, 0.19), .timber);
        }
    }
    return shape.triangles.items;
}

/// The ceilings and their beams, which come off when the house is seen from above.
fn buildRoof(arena: Allocator) Allocator.Error![]const Triangle {
    var shape: Shape = .{ .arena = arena };
    const reach: f32 = half_house + half_wall;
    const low: Vec = vec(-reach, wall_height, -reach);
    const high: Vec = vec(reach, wall_height + 0.12, reach);
    try shape.addPaintedBox(low, high, .{ .timber, .timber, .cream, .timber, .timber, .timber });
    for (0..rooms_each_way) |row| {
        for ([_]f32{ 0.85, 1.95, 3.05, 4.15 }) |place| {
            const middle: f32 = wallAt(row) + place;
            const beam_low: Vec = vec(-half_house, wall_height - 0.20, middle - 0.08);
            try shape.addBox(beam_low, vec(half_house, wall_height, middle + 0.08), .timber);
        }
    }
    return shape.triangles.items;
}

/// What hangs on a wall or stands before it is drawn as on the wall z = 0, seen from +z.
/// The torch's cup stands so far from the wall, and its flame begins at the height 0.
const torch_reach: f32 = 0.17;

fn buildTorch(arena: Allocator) Allocator.Error![]const Triangle {
    var shape: Shape = .{ .arena = arena };
    try shape.addBox(vec(-0.05, -0.32, 0.0), vec(0.05, -0.10, 0.018), .iron);
    try shape.addBox(vec(-0.014, -0.225, 0.018), vec(0.014, -0.195, torch_reach), .iron);
    const foot: Vec = vec(0.0, -0.42, torch_reach);
    const handle = [_][2]f32{ .{ 0.0, 0.0 }, .{ 0.016, 0.0 }, .{ 0.016, 0.0 }, .{ 0.028, 0.39 } };
    try shape.addTurned(foot, &handle, .board);
    const ring = [_][2]f32{ .{ 0.030, 0.19 }, .{ 0.030, 0.23 } };
    try shape.addTurned(foot, &ring, .iron);
    const cup = [_][2]f32{ .{ 0.028, 0.34 }, .{ 0.046, 0.37 }, .{ 0.050, 0.42 }, .{ 0.050, 0.42 }, .{ 0.0, 0.42 } };
    try shape.addTurned(foot, &cup, .iron);
    return shape.triangles.items;
}

/// Where the light of a flame has its middle, above the flame's foot, and how large the ball is that stands for it.
const flame_middle: Vec = vec(0.0, 0.085, 0.0);
const flame_radius: f32 = 0.04;

/// It narrows to a tip, and is brightest in its middle.
fn buildFlame(arena: Allocator) Allocator.Error![]const Triangle {
    var shape: Shape = .{ .arena = arena };
    const foot = [_][2]f32{ .{ 0.0, 0.0 }, .{ 0.026, 0.012 }, .{ 0.036, 0.040 } };
    const middle = [_][2]f32{ .{ 0.036, 0.040 }, .{ 0.036, 0.070 }, .{ 0.029, 0.110 }, .{ 0.019, 0.145 } };
    const tip = [_][2]f32{ .{ 0.019, 0.145 }, .{ 0.009, 0.180 }, .{ 0.0, 0.215 } };
    try shape.addTurned(splat(0.0), &foot, .flame_foot);
    try shape.addTurned(splat(0.0), &middle, .flame);
    try shape.addTurned(splat(0.0), &tip, .flame_tip);
    return shape.triangles.items;
}

/// Half a metre square, under an iron lid that hangs from the ceiling. It shines downward.
fn buildLantern(arena: Allocator) Allocator.Error![]const Triangle {
    var shape: Shape = .{ .arena = arena };
    try shape.addBox(vec(-0.012, 0.0, -0.012), vec(0.012, 0.50, 0.012), .iron);
    try shape.addBox(vec(-0.28, -0.05, -0.28), vec(0.28, 0.0, 0.28), .iron);
    try shape.addQuad(vec(-0.25, -0.052, -0.25), vec(0.50, 0.0, 0.0), vec(0.0, 0.0, 0.50), .lantern);
    return shape.triangles.items;
}

fn buildMirror(arena: Allocator) Allocator.Error![]const Triangle {
    var shape: Shape = .{ .arena = arena };
    try shape.addQuad(vec(-0.48, 0.72, 0.030), vec(0.96, 0.0, 0.0), vec(0.0, 1.50, 0.0), .mirror);
    for ([2][2]f32{ .{ -0.56, -0.48 }, .{ 0.48, 0.56 } }) |side| {
        try shape.addBox(vec(side[0], 0.64, 0.0), vec(side[1], 2.30, 0.055), .brass);
    }
    for ([2][2]f32{ .{ 0.64, 0.72 }, .{ 2.22, 2.30 } }) |bar| {
        try shape.addBox(vec(-0.48, bar[0], 0.0), vec(0.48, bar[1], 0.055), .brass);
    }
    return shape.triangles.items;
}

/// Four boards of books, no two of them quite alike.
fn buildShelf(arena: Allocator, random: Random) Allocator.Error![]const Triangle {
    var shape: Shape = .{ .arena = arena };
    const depth: f32 = 0.30;
    const height: f32 = 1.90;
    for ([2][2]f32{ .{ -0.70, -0.66 }, .{ 0.66, 0.70 } }) |side| {
        try shape.addBox(vec(side[0], 0.0, 0.0), vec(side[1], height, depth), .timber);
    }
    try shape.addBox(vec(-0.66, 0.0, 0.0), vec(0.66, height, 0.015), .timber);
    const covers = [_]Paint{ .cloth_red, .cloth_blue, .cloth_gold, .sage, .rose, .ochre, .stone, .board_dark };
    for ([_]f32{ 0.08, 0.53, 0.98, 1.43, height - 0.03 }, 0..) |board, level| {
        try shape.addBox(vec(-0.66, board - 0.03, 0.015), vec(0.66, board, depth), .timber);
        var from: f32 = -0.64;
        while (level < 4 and from < 0.55) {
            const width: f32 = 0.030 + 0.045 * random.float(f32);
            const top: f32 = board + 0.24 + 0.12 * random.float(f32);
            const front: f32 = 0.20 + 0.06 * random.float(f32);
            const cover: Paint = covers[drawBelow(random, covers.len)];
            const is_gap: bool = random.uintLessThan(u32, 8) == 0;
            if (!is_gap) {
                try shape.addBox(vec(from, board, 0.03), vec(from + width, top, front), cover);
            }
            from += width + 0.003;
        }
    }
    return shape.triangles.items;
}

// What stands on the floor is drawn on y = 0, around x = z = 0.

/// A little more than the barrel's own, so that the hoops lie on it. `up` goes from 0 at its foot to 1 at its top.
fn barrelRadius(up: f32) f32 {
    const from_middle: f32 = 2.0 * up - 1.0;
    return 0.333 - 0.075 * from_middle * from_middle;
}

fn buildBarrel(arena: Allocator) Allocator.Error![]const Triangle {
    var shape: Shape = .{ .arena = arena };
    const height: f32 = 0.92;
    const outline = [_][2]f32{
        .{ 0.0, 0.0 },   .{ 0.25, 0.0 },  .{ 0.25, 0.0 },  .{ 0.30, 0.20 }, .{ 0.325, 0.46 }, .{ 0.30, 0.72 },
        .{ 0.25, 0.92 }, .{ 0.25, 0.92 }, .{ 0.23, 0.92 }, .{ 0.23, 0.92 }, .{ 0.23, 0.88 },  .{ 0.23, 0.88 },
        .{ 0.0, 0.88 },
    };
    try shape.addTurned(splat(0.0), &outline, .board);
    for ([_]f32{ 0.06, 0.26, 0.60, 0.80 }) |low| {
        const high: f32 = low + 0.06;
        const hoop = [_][2]f32{ .{ barrelRadius(low / height), low }, .{ barrelRadius(high / height), high } };
        try shape.addTurned(splat(0.0), &hoop, .iron);
    }
    return shape.triangles.items;
}

fn buildCrate(arena: Allocator) Allocator.Error![]const Triangle {
    var shape: Shape = .{ .arena = arena };
    const half: f32 = 0.30;
    const bar: f32 = 0.06;
    const inset: f32 = 0.02;
    const inner_low: Vec = vec(inset - half, inset, inset - half);
    const inner_high: Vec = vec(half - inset, 2.0 * half - inset, half - inset);
    try shape.addBox(inner_low, inner_high, .board_light);
    for ([2]f32{ -half, half - bar }) |x| {
        for ([2]f32{ -half, half - bar }) |depth| {
            try shape.addBox(vec(x, 0.0, depth), vec(x + bar, 2.0 * half, depth + bar), .board_dark);
        }
    }
    for ([2]f32{ 0.0, 2.0 * half - bar }) |y| {
        for ([2]f32{ -half, half - bar }) |side| {
            try shape.addBox(vec(bar - half, y, side), vec(half - bar, y + bar, side + bar), .board_dark);
            try shape.addBox(vec(side, y, bar - half), vec(side + bar, y + bar, half - bar), .board_dark);
        }
    }
    return shape.triangles.items;
}

const table_height: f32 = 0.78;

fn buildTable(arena: Allocator) Allocator.Error![]const Triangle {
    var shape: Shape = .{ .arena = arena };
    try shape.addBox(vec(-0.70, table_height - 0.05, -0.40), vec(0.70, table_height, 0.40), .board_light);
    for ([2]f32{ -0.64, 0.57 }) |x| {
        for ([2]f32{ -0.34, 0.27 }) |depth| {
            try shape.addBox(vec(x, 0.0, depth), vec(x + 0.07, table_height - 0.05, depth + 0.07), .board_dark);
        }
    }
    return shape.triangles.items;
}

fn buildVase(arena: Allocator) Allocator.Error![]const Triangle {
    var shape: Shape = .{ .arena = arena };
    const outline = [_][2]f32{
        .{ 0.0, 0.0 },    .{ 0.055, 0.0 },  .{ 0.055, 0.0 },  .{ 0.045, 0.02 }, .{ 0.075, 0.06 }, .{ 0.100, 0.12 },
        .{ 0.095, 0.18 }, .{ 0.060, 0.24 }, .{ 0.034, 0.29 }, .{ 0.034, 0.32 }, .{ 0.058, 0.36 },
    };
    try shape.addTurned(splat(0.0), &outline, .brass);
    return shape.triangles.items;
}

// ---- The house ----

const Torch = struct {
    /// Where the foot of its flame is.
    place: Affine3,
    /// How bright it is among the others, about 1, and where it stands in its flicker, from 0 to 1.
    strength: f32,
    phase: f32,
    /// What the world has of it while it burns.
    burning: ?Burning = null,

    const Burning = struct { flame: rt_world.EntityHandle, light: rt_world.LightHandle };

    fn foot(self: *const Torch) Vec {
        return vec(self.place.row0[3], self.place.row1[3], self.place.row2[3]);
    }

    /// The ball that stands for its flame in the table of lights.
    fn lightAt(self: *const Torch, seconds: f32) rt_world.ShiningBall {
        // Two waves that never meet again: a flame is not regular, and no two are alike.
        const turns: f32 = 7.0 * self.phase;
        const slow: f32 = sincosTurns(1.7 * seconds + turns).sin;
        const quick: f32 = sincosTurns(4.3 * seconds + 3.1 * turns).sin;
        const now: f32 = self.strength * (1.0 + 0.16 * slow + 0.10 * quick);
        return .{ .centre = self.foot() + flame_middle, .radius = flame_radius, .intensity = torch_light * splat(now) };
    }
};

/// The middle of a room's floor.
fn middleOf(room: usize) Vec {
    const half_room: f32 = 0.5 * room_size;
    return vec(wallAt(room % rooms_each_way) + half_room, 0.0, wallAt(room / rooms_each_way) + half_room);
}

const Things = struct {
    torch: rt_world.MeshHandle,
    lantern: rt_world.MeshHandle,
    mirror: rt_world.MeshHandle,
    shelf: rt_world.MeshHandle,
    barrel: rt_world.MeshHandle,
    crate: rt_world.MeshHandle,
    table: rt_world.MeshHandle,
    vase: rt_world.MeshHandle,
};

/// `corner` has the signs of x and z on the way there from the room's middle.
fn furnishCorner(
    world: *RtWorld,
    things: *const Things,
    middle: Vec,
    corner: Vec,
    random: Random,
) !void {
    const Standing = struct {
        fn at(place: Vec, turns: f32) Affine3 {
            return .mul(.fromTranslation(place), .fromRotationY(2.0 * pi * turns));
        }
    };
    switch (random.uintLessThan(u32, 4)) {
        0 => {
            const place: Vec = middle + corner * splat(1.50);
            _ = try world.spawnEntity(things.table, Standing.at(place, 0.0), .{});
            const on_table: Vec = place + vec(random.float(f32) - 0.5, table_height, 0.0);
            _ = try world.spawnEntity(things.vase, Standing.at(on_table, 0.0), .{});
        },
        1 => {
            _ = try world.spawnEntity(things.barrel, Standing.at(middle + corner * splat(1.92), 0.1), .{});
            const beside: Vec = middle + corner * vec(1.20, 0.0, 1.95);
            if (random.boolean()) {
                _ = try world.spawnEntity(things.barrel, Standing.at(beside, 0.3), .{});
            }
        },
        2 => {
            const place: Vec = middle + corner * splat(1.85);
            _ = try world.spawnEntity(things.crate, Standing.at(place, 0.02 * random.float(f32)), .{});
            if (random.boolean()) {
                const turns: f32 = 0.08 * random.float(f32);
                _ = try world.spawnEntity(things.crate, Standing.at(place + vec(0.0, 0.60, 0.0), turns), .{});
            }
        },
        else => {},
    }
}

/// Each side of a room has two pieces of wall, one on either hand of its door: eight in all. Six get a torch, the other
/// two a mirror or books. In the corners stand tables, barrels and crates.
fn furnishRoom(
    world: *RtWorld,
    things: *const Things,
    room: usize,
    random: Random,
    out_torches: *[torches_a_room]Torch,
) !void {
    const middle: Vec = middleOf(room);
    const half_room: f32 = 0.5 * room_size;
    const to_wall: f32 = half_room - half_wall;
    const first_without: usize = drawBelow(random, 8);
    const second_without: usize = (first_without + 1 + drawBelow(random, 7)) % 8;
    // The corners by the signs of x and z, seen from the room's middle.
    var is_taken: [2][2]bool = @splat(@splat(false));
    var torch_number: usize = 0;
    for (0..8) |piece| {
        const turned: Affine3 = .fromRotationY(0.5 * pi * _f32(piece / 2));
        const side: f32 = if (piece % 2 == 0) -1.0 else 1.0;
        const has_torch: bool = piece != first_without and piece != second_without;
        const along: f32 = side * (if (has_torch) 1.40 + 0.35 * random.float(f32) else 1.48);
        const from_middle_of_room: Affine3 = .mul(turned, .fromTranslation(vec(along, 0.0, -to_wall)));
        const on_wall: Affine3 = .mul(.fromTranslation(middle), from_middle_of_room);
        if (has_torch) {
            const at_height: Affine3 = .mul(on_wall, .fromTranslation(vec(0.0, 1.88, 0.0)));
            _ = try world.spawnEntity(things.torch, at_height, .{});
            out_torches[torch_number] = .{
                .place = .mul(at_height, .fromTranslation(vec(0.0, 0.0, torch_reach))),
                .strength = 0.65 + 0.7 * random.float(f32),
                .phase = random.float(f32),
            };
            torch_number += 1;
        } else if (piece == first_without and room % 2 == 0) {
            _ = try world.spawnEntity(things.mirror, on_wall, .{});
        } else if (random.boolean()) {
            _ = try world.spawnEntity(things.shelf, on_wall, .{});
            const from_middle: Vec = vec(on_wall.row0[3], 0.0, on_wall.row2[3]) - middle;
            is_taken[@intFromBool(from_middle[0] > 0.0)][@intFromBool(from_middle[2] > 0.0)] = true;
        }
    }

    for (is_taken, [2]f32{ -1.0, 1.0 }) |taken_there, side_x| {
        for (taken_there, [2]f32{ -1.0, 1.0 }) |is_corner_taken, side_z| {
            if (!is_corner_taken) {
                try furnishCorner(world, things, middle, vec(side_x, 0.0, side_z), random);
            }
        }
    }

    if (room % 4 == 1) {
        _ = try world.spawnEntity(things.lantern, .fromTranslation(middle + vec(0.0, wall_height - 0.50, 0.0)), .{});
    }
}

/// What a finger on the picture points at.
pub const Pointed = union(enum) {
    torch: u32,
    /// Where the camera's target may stand to look at it from close by.
    place: Vec,
};

/// For the rays that are not the eye's.
const all_but_flames: u8 = 0xFF & ~rk.mask_seen_only;

pub const House = struct {
    world: RtWorld,
    flame_mesh: rt_world.MeshHandle,
    roof_mesh: rt_world.MeshHandle,
    /// Null while the house is open to the sky.
    roof: ?rt_world.EntityHandle = null,
    torches: [torch_count]Torch,
    /// The time its flames have flickered for.
    seconds: f32 = 0.0,
    /// A torch was lit or put out since the GPU was last told (`sendHouse` in the showcase).
    has_new_lights: bool = false,

    /// Builds it with every torch burning, and the roof on.
    pub fn init(gpa: Allocator, config: bvh.BuildConfig) !House {
        var scratch: ArenaAllocator = .init(gpa);
        defer scratch.deinit();
        const arena: Allocator = scratch.allocator();
        var generator: DefaultPrng = .init(11);
        const random: Random = generator.random();

        var house: House = .{
            .world = RtWorld.init(gpa),
            .flame_mesh = undefined,
            .roof_mesh = undefined,
            .torches = undefined,
        };
        const world: *RtWorld = &house.world;
        errdefer world.deinit();
        var materials: [all_paints.len]rt_world.MaterialHandle = undefined;
        for (all_paints, &materials) |paint, *material| {
            material.* = try world.addMaterial(paint.material(), null);
        }

        const walls: rt_world.MeshHandle = try world.addMesh(try buildWalls(arena, random), &materials, config);
        _ = try world.spawnEntity(walls, .identity, .{});
        house.roof_mesh = try world.addMesh(try buildRoof(arena), &materials, config);
        house.flame_mesh = try world.addMesh(try buildFlame(arena), &materials, config);
        const things: Things = .{
            .torch = try world.addMesh(try buildTorch(arena), &materials, config),
            .lantern = try world.addMesh(try buildLantern(arena), &materials, config),
            .mirror = try world.addMesh(try buildMirror(arena), &materials, config),
            .shelf = try world.addMesh(try buildShelf(arena, random), &materials, config),
            .barrel = try world.addMesh(try buildBarrel(arena), &materials, config),
            .crate = try world.addMesh(try buildCrate(arena), &materials, config),
            .table = try world.addMesh(try buildTable(arena), &materials, config),
            .vase = try world.addMesh(try buildVase(arena), &materials, config),
        };
        for (0..room_count) |room| {
            try furnishRoom(world, &things, room, random, house.torches[room * torches_a_room ..][0..torches_a_room]);
        }
        for (&house.torches) |*torch| {
            try house.light(torch);
        }
        _ = try house.setRoof(true);
        return house;
    }

    pub fn deinit(self: *House) void {
        self.world.deinit();
        self.* = undefined;
    }

    fn light(self: *House, torch: *Torch) !void {
        // The flame is seen, and stands in no light's way: its own ball shines from inside it.
        const flame: rt_world.EntityHandle =
            try self.world.spawnEntity(self.flame_mesh, torch.place, .{ .mask = rk.mask_seen_only });
        errdefer self.world.removeEntity(flame);
        torch.burning = .{ .flame = flame, .light = try self.world.addLight(torch.lightAt(self.seconds)) };
    }

    /// Lights a torch that is out, and puts out one that burns.
    pub fn switchTorch(self: *House, number: u32) !void {
        const torch: *Torch = &self.torches[number];
        if (torch.burning) |burning| {
            self.world.removeEntity(burning.flame);
            self.world.removeLight(burning.light);
            torch.burning = null;
        } else {
            try self.light(torch);
        }
        self.has_new_lights = true;
        try self.world.refresh();
    }

    /// The torches that burn flicker on for so long.
    pub fn flicker(self: *House, seconds: f32) !void {
        self.seconds += seconds;
        for (&self.torches) |*torch| {
            if (torch.burning) |burning| {
                self.world.setLight(burning.light, torch.lightAt(self.seconds));
            }
        }
        try self.world.refresh();
    }

    pub fn burningCount(self: *const House) u32 {
        var count: u32 = 0;
        for (&self.torches) |*torch| {
            count += @intFromBool(torch.burning != null);
        }
        return count;
    }

    /// Puts the roof on, or takes it off. True when that changed something.
    pub fn setRoof(self: *House, is_on: bool) !bool {
        if (is_on == (self.roof != null)) {
            return false;
        }
        if (self.roof) |roof| {
            self.world.removeEntity(roof);
            self.roof = null;
        } else {
            self.roof = try self.world.spawnEntity(self.roof_mesh, .identity, .{});
        }
        try self.world.refresh();
        return true;
    }

    /// Tells the kernels where the house lies in buffers made for pictures of `pixels` pixels, and what is around it.
    pub fn fillParams(self: *const House, out_params: *rk.Params, pixels: u32) void {
        self.world.fillParams(out_params, pixels);
        out_params.background_r = night_sky[0];
        out_params.background_g = night_sky[1];
        out_params.background_b = night_sky[2];
        // All of the light: no sample stands out where the lamps near a place are known.
        out_params.firefly_clamp = 0.0;
    }

    /// What a line of sight points at: a torch it passes close to, burning or not, or else the thing it meets.
    pub fn pointedAt(self: *const House, sight: Ray) ?Pointed {
        const farthest: f32 = 200.0;
        const direction: Vec = normalize3(sight.direction);
        const ray: TraceRay = .{ .origin = sight.position, .dir = direction, .t_near = 1.0e-3, .t_far = farthest };
        const hit: ?rt_world.RayHit = self.world.raycast(ray, all_but_flames);
        const seen_to: f32 = if (hit) |met| met.distance else farthest;

        // A flame is small and a finger is not: it takes the torch nearest to the line, within a hand's breadth and a
        // little of the way to it. From above that would be most of the floor, so half a metre is the most.
        var nearest: ?u32 = null;
        var nearest_miss: f32 = 1.0;
        for (&self.torches, 0..) |*torch, number| {
            const to_flame: Vec = torch.foot() + flame_middle - sight.position;
            const along: f32 = dot3(to_flame, direction);
            const is_in_sight: bool = along > 0.0 and along < seen_to + 0.4;
            const reach: f32 = @min(0.12 + 0.025 * along, 0.5);
            const miss: f32 = length3(to_flame - direction * splat(along)) / reach;
            if (is_in_sight and miss < nearest_miss) {
                nearest = _u32(number);
                nearest_miss = miss;
            }
        }
        if (nearest) |torch| {
            return .{ .torch = torch };
        }
        const met: rt_world.RayHit = hit orelse return null;
        const before_it: Vec = met.position + met.normal * splat(wall_margin);
        return .{ .place = insideRoom(vec(before_it[0], eye_height, before_it[2])) };
    }

    /// How far from `target` an eye may stand on its way to `eye`: in the same room, and nothing between them. Above
    /// the walls nothing is in its way, for there the roof comes off.
    pub fn freeDistance(self: *const House, target: Vec, eye: Vec) f32 {
        const wanted: f32 = distance3(target, eye);
        if (isAbove(eye) or wanted < 1.0e-3) {
            return wanted;
        }
        // Not quite at the wall, or a corner of the picture would look through it.
        const margin: f32 = 0.25;
        const direction: Vec = (eye - target) / splat(wanted);
        var free: f32 = wanted;
        inline for (.{ 0, 2 }) |axis| {
            const reach: [2]f32 = reachOfRoom(target[axis], margin);
            const to_wall: f32 = reach[@intFromBool(direction[axis] > 0.0)] - target[axis];
            if (@abs(direction[axis]) * free > @abs(to_wall)) {
                free = to_wall / direction[axis];
            }
        }
        const ray: TraceRay = .{ .origin = target, .dir = direction, .t_near = 1.0e-3, .t_far = free + margin };
        const met: rt_world.RayHit = self.world.raycast(ray, all_but_flames) orelse return free;
        return clamp(met.distance - margin, 0.05, free);
    }
};

// ---- Tests ----

/// Six times the volume inside a closed surface whose triangles face outward.
fn sixVolumes(triangles: []const Triangle) f32 {
    var sum: f32 = 0.0;
    for (triangles) |triangle| {
        sum += dot3(triangle.v0, cross(triangle.v1, triangle.v2));
    }
    return sum;
}

test "torchlit house: boxes and turned bodies are closed, face outward, and are smooth where they are round" {
    var scratch: ArenaAllocator = .init(testing_allocator);
    defer scratch.deinit();

    var box: Shape = .{ .arena = scratch.allocator() };
    try box.addBox(vec(1.0, 2.0, 3.0), vec(1.5, 2.25, 5.0), .stone);
    try expectApproxEqRel(6.0 * 0.5 * 0.25 * 2.0, sixVolumes(box.triangles.items), 1.0e-5);

    // A cone on a barrel, and a hole in its foot: its sides are 20 flat pieces.
    var turned: Shape = .{ .arena = scratch.allocator() };
    const outline = [_][2]f32{
        .{ 0.0, 0.1 }, .{ 0.2, 0.1 }, .{ 0.2, 0.1 }, .{ 0.2, 0.0 }, .{ 0.2, 0.0 }, .{ 0.5, 0.0 },
        .{ 0.5, 0.0 }, .{ 0.6, 0.4 }, .{ 0.5, 0.8 }, .{ 0.5, 0.8 }, .{ 0.0, 1.4 },
    };
    try turned.addTurned(vec(3.0, -1.0, 2.0), &outline, .brass);
    const disc: f32 = 0.5 * 20.0 * sincosTurns(@as(f32, 1.0 / 20.0)).sin;
    const barrel: f32 = 0.8 / 3.0 * (0.25 + 0.30 + 0.36);
    const right: f32 = disc * (barrel + 0.25 * 0.6 / 3.0 - 0.04 * 0.1);
    try expectApproxEqRel(6.0 * right, sixVolumes(turned.triangles.items), 1.0e-4);
    for (turned.triangles.items) |triangle| {
        const flat: Vec = normalize3(cross(triangle.v1 - triangle.v0, triangle.v2 - triangle.v0));
        for ([3]Vec{ triangle.n0, triangle.n1, triangle.n2 }) |normal| {
            try expectApproxEqAbs(1.0, length3(normal), 1.0e-5);
            // Half a side, 9 degrees, half of the barrel's bend, 14 degrees, and no neighbour's lean across an edge.
            try expect(dot3(flat, normal) > 0.95);
        }
    }
    // Where the barrel is widest it is smooth: its normals there are level.
    var level_count: u32 = 0;
    for (turned.triangles.items) |triangle| {
        const corners = [3]Vec{ triangle.v0, triangle.v1, triangle.v2 };
        const normals = [3]Vec{ triangle.n0, triangle.n1, triangle.n2 };
        for (corners, normals) |corner, normal| {
            if (@abs(corner[1] - -0.6) < 1.0e-5) {
                try expectApproxEqAbs(0.0, normal[1], 1.0e-5);
                level_count += 1;
            }
        }
    }
    try expectEqual(20 * 6, level_count);
}

test "torchlit house: no light leaves a room but through its doors, and no torch hangs in one or in a mirror" {
    var house: House = try .init(testing_allocator, .{});
    defer house.deinit();
    try expectEqual(torch_count, house.burningCount());
    var generator: DefaultPrng = .init(3);
    const random: Random = generator.random();

    for (0..room_count) |room| {
        // Above the doors every ray ends at a wall, the ceiling or a thing in the room.
        const middle: Vec = middleOf(room) + vec(0.0, 2.4, 0.0);
        for (0..200) |_| {
            const turns: zm.SinCos(f32) = sincosTurns(random.float(f32));
            const direction: Vec = vec(turns.cos, 0.6 * random.float(f32), turns.sin);
            const ray: TraceRay = .{ .origin = middle, .dir = direction, .t_far = 100.0 };
            const hit: rt_world.RayHit = house.world.raycast(ray, all_but_flames) orelse return error.LeftTheHouse;
            const from_middle: Vec = @abs(hit.position - middle);
            const half_room: f32 = 0.5 * room_size;
            try expect(from_middle[0] < half_room and from_middle[2] < half_room);
        }
        // Nothing stands before a torch: from the room's middle its flame is seen.
        for (house.torches[room * torches_a_room ..][0..torches_a_room]) |*torch| {
            const flame: Vec = torch.foot() + flame_middle;
            const eye: Vec = middleOf(room) + vec(0.0, flame[1], 0.0);
            const ray: TraceRay = .{ .origin = eye, .dir = flame - eye, .t_far = 1.0 };
            try expect(!house.world.occluded(ray, all_but_flames));
            const seen: rt_world.RayHit = house.world.raycast(ray, 0xFF).?;
            try expect(seen.entity.eql(torch.burning.?.flame));
            // Its light is where its flame is.
            try expect(distance3(seen.position, house.world.lightOf(torch.burning.?.light).centre) < 0.05);
        }
    }
}

/// How far a place is from the nearest face of a wall, whether the wall has a door there or not.
fn distanceToWalls(place: Vec) f32 {
    const in_rooms: Vec = place / splat(room_size);
    const from_middle_of_wall: Vec = @abs(in_rooms - @round(in_rooms)) * splat(room_size);
    return @min(from_middle_of_wall[0], from_middle_of_wall[2]) - half_wall;
}

/// How many lamps of the table give light.
fn litCount(house: *const House) usize {
    var count: usize = 0;
    for (house.world.light_table) |light| {
        count += @intFromBool(light.rows[0][2] != 0.0);
    }
    return count;
}

test "torchlit house: a touch near a torch finds it, burning or not, and one behind a wall is not found" {
    var house: House = try .init(testing_allocator, .{});
    defer house.deinit();
    const lamp_count: usize = litCount(&house);
    var pair_count: u32 = 0;
    for (0..torch_count) |number| {
        const torch: *const Torch = &house.torches[number];
        const flame: Vec = torch.foot() + flame_middle;
        const eye: Vec = middleOf(number / torches_a_room) + vec(0.0, eye_height, 0.0);
        const beside: Vec = flame + vec(0.0, -0.12, 0.0);
        for ([2]Vec{ flame, beside }) |place| {
            const pointed: Pointed = house.pointedAt(.{ .position = eye, .direction = place - eye }).?;
            try expectEqual(number, pointed.torch);
        }
        // From the middle of a room two farther on, the walls stand in the way, or another torch.
        const far_room: usize = (number / torches_a_room + 14) % room_count;
        const far_eye: Vec = middleOf(far_room) + vec(0.0, eye_height, 0.0);
        const found: Pointed = house.pointedAt(.{ .position = far_eye, .direction = flame - far_eye }).?;
        const is_found: bool = found == .torch and found.torch == number;
        try expect(!is_found);

        // Close behind another torch of the room, with both in the line of sight: the one that is meant is found.
        for (house.torches[number / torches_a_room * torches_a_room ..][0..torches_a_room]) |*other| {
            const between: Vec = flame - (other.foot() + flame_middle);
            if (length3(between) == 0.0) {
                continue;
            }
            const near: Vec = other.foot() + flame_middle - normalize3(between) * splat(0.1) + vec(0.0, 0.09, 0.0);
            if (distanceToWalls(near) > 0.02) {
                const meant: Pointed = house.pointedAt(.{ .position = near, .direction = flame - near }).?;
                try expectEqual(number, meant.torch);
                pair_count += 1;
            }
        }

        // Few places get a new list of the lamps near them: every other light keeps its row in the table.
        house.world.near_lamps.markAllSent();
        try house.switchTorch(_u32(number));
        const new_list_count: usize = house.world.near_lamps.unsent.count();
        try expect(new_list_count > 0 and new_list_count < house.world.near_lamps.placeCount() / 3);
        try expectEqual(lamp_count - 1, litCount(&house));
        const out: Pointed = house.pointedAt(.{ .position = eye, .direction = flame - eye }).?;
        try expectEqual(number, out.torch);
        const ray: TraceRay = .{ .origin = eye, .dir = flame - eye, .t_far = 1.0 };
        try expect(house.world.raycast(ray, rk.mask_seen_only) == null);
        try house.switchTorch(_u32(number));
        try expectEqual(lamp_count, litCount(&house));
    }
    try expect(pair_count > 2 * torch_count);
}

test "torchlit house: from above the torches can be touched, and most of each floor is where the camera goes" {
    var house: House = try .init(testing_allocator, .{});
    defer house.deinit();
    try expect(try house.setRoof(false));
    const steps: u32 = 12;
    for (0..room_count) |room| {
        const middle: Vec = middleOf(room);
        const eye: Vec = middle + vec(0.0, 45.0, 0.0);
        var floor_count: u32 = 0;
        for (0..steps * steps) |step| {
            const across: Vec = vec(_f32(step % steps), 0.0, _f32(step / steps)) + vec(0.5, 0.0, 0.5);
            const inside: f32 = room_size - 2.0 * half_wall;
            const place: Vec = middle + (across / splat(_f32(steps)) - vec(0.5, 0.0, 0.5)) * splat(inside);
            const pointed: Pointed = house.pointedAt(.{ .position = eye, .direction = place - eye }).?;
            floor_count += @intFromBool(pointed == .place);
        }
        try expect(floor_count > steps * steps * 4 / 5);
        for (0..torches_a_room) |torch| {
            const number: usize = room * torches_a_room + torch;
            const flame: Vec = house.torches[number].foot() + flame_middle;
            const pointed: Pointed = house.pointedAt(.{ .position = eye, .direction = flame - eye }).?;
            try expectEqual(number, pointed.torch);
        }
    }
}

test "torchlit house: the camera and what it looks at are in one room, or the camera is above all walls" {
    var house: House = try .init(testing_allocator, .{});
    defer house.deinit();
    var generator: DefaultPrng = .init(5);
    const random: Random = generator.random();
    var cut_count: u32 = 0;
    for (0..4000) |_| {
        const wide: f32 = 2.6 * half_house;
        const anywhere: Vec = vec(random.float(f32) - 0.5, 1.5 * random.float(f32), random.float(f32) - 0.5);
        const place: Vec = anywhere * vec(wide, wall_height, wide);
        const target: Vec = insideRoom(place);
        try expect(distance3(target, insideRoom(target)) < 1.0e-4);
        try expect(distanceToWalls(target) > wall_margin - 1.0e-3);
        const is_in_house: bool = @max(@abs(place[0]), @abs(place[2])) < half_house;
        const moved: Vec = @abs(target - place);
        try expect(!is_in_house or @max(moved[0], moved[2]) < half_wall + wall_margin + 1.0e-3);

        const turns: zm.SinCos(f32) = sincosTurns(random.float(f32));
        const away: Vec = normalize3(vec(turns.cos, random.float(f32) - 0.3, turns.sin));
        const wanted: f32 = 0.5 + 12.0 * random.float(f32);
        const wanted_eye: Vec = target + away * splat(wanted);
        const free: f32 = house.freeDistance(target, wanted_eye);
        if (isAbove(wanted_eye)) {
            try expect(@abs(free - wanted) < 1.0e-3);
            continue;
        }
        try expect(free > 0.0 and free <= wanted + 1.0e-3);
        const eye: Vec = target + away * splat(free);

        const is_in_the_room: bool = @floor(eye[0] / room_size) == @floor(target[0] / room_size) and
            @floor(eye[2] / room_size) == @floor(target[2] / room_size);
        try expect(is_in_the_room);
        try expect(distanceToWalls(eye) > 0.24);
        const between: TraceRay = .{ .origin = target, .dir = away, .t_near = 1.0e-3, .t_far = free };
        try expect(!house.world.occluded(between, all_but_flames));

        // Where it stands nearer than it wants to, something is right behind it.
        if (free < wanted - 1.0e-3) {
            cut_count += 1;
            const behind: TraceRay = .{ .origin = eye, .dir = away, .t_far = 0.26 };
            try expect(distanceToWalls(eye) < 0.26 or house.world.occluded(behind, all_but_flames));
        }
    }
    try expect(cut_count > 1000);
}

test "torchlit house: flames flicker smoothly, each in its own time, and one that is out stays out" {
    var house: House = try .init(testing_allocator, .{});
    defer house.deinit();
    const out_number: u32 = 40;
    try house.switchTorch(out_number);
    const frame: f32 = 1.0 / 60.0;
    var last: [torch_count]f32 = undefined;
    var least: [torch_count]f32 = @splat(1.0e9);
    var most: [torch_count]f32 = @splat(0.0);
    for (0..600) |picture| {
        try house.flicker(frame);
        try expect(house.torches[out_number].burning == null);
        for (&house.torches, 0..) |*torch, number| {
            const burning: Torch.Burning = torch.burning orelse continue;
            // Its light in the world, and not only what the torch says.
            const intensity: Vec = house.world.lightOf(burning.light).intensity;
            const strength: f32 = intensity[0] / (torch_light[0] * torch.strength);
            if (picture > 0) {
                try expect(@abs(strength - last[number]) < 0.08);
            }
            last[number] = strength;
            least[number] = @min(least[number], strength);
            most[number] = @max(most[number], strength);
        }
    }
    var in_step_count: u32 = 0;
    for (0..torch_count) |number| {
        if (number == out_number) {
            continue;
        }
        try expect(least[number] > 0.5 and least[number] < 0.95);
        try expect(most[number] < 1.5 and most[number] > 1.05);
        const next: usize = (number + 1) % torch_count;
        in_step_count += @intFromBool(next != out_number and @abs(last[number] - last[next]) < 1.0e-3);
    }
    try expect(in_step_count < 5);
}

test "torchlit house: the roof comes off and goes on again" {
    var house: House = try .init(testing_allocator, .{});
    defer house.deinit();
    const up: TraceRay = .{ .origin = vec(2.5, 1.0, 2.0), .dir = vec(0.0, 1.0, 0.0), .t_far = 50.0 };
    try expect(house.world.occluded(up, all_but_flames));
    try expect(!try house.setRoof(true));
    try expect(try house.setRoof(false));
    try expect(!house.world.occluded(up, all_but_flames));
    try expect(try house.setRoof(true));
    try expect(house.world.occluded(up, all_but_flames));
}
