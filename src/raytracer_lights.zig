//! THE TABLE OF LIGHTS the path tracer picks its lamps from (`rt_kernels.wfPickLight`), made on the processor whenever
//! a light came, went, moved or changed.
//!
//! A room with a hundred torches gives every pixel a hundred lights to ask, and it can afford one ray. So a path draws
//! a few lights at random, the strong ones more often, and the table makes a draw cheap however many there are. It has
//! a row for each light, and all rows are equally likely. A row holds one light, or two: a weak one, which fills only a
//! part of its row, and a strong one that lends the rest of what it has. One random number then finds the row and says
//! which of the two it is. This is Walker's alias method, filled as Vose does it (1991).
//!
//! How strong a light is says only how often it is looked at. What is seen is exact on average either way.

const std = @import("std");
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Random = std.Random;
const DefaultPrng = Random.DefaultPrng;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectApproxEqRel = std.testing.expectApproxEqRel;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const sortSlice = std.mem.sort;

const zm = @import("zm");
const bvtree = @import("bvtree");
const rk = @import("rt_kernels");

const Affine3 = bvtree.Affine3;
const GpuLight = rk.GpuLight;
const Triangle = bvtree.Triangle;
const Vec = zm.Vec;
const assertf = zm.assertf;
const clamp01 = zm.clamp01;
const cosTurns = zm.cosTurns;
const cross = zm.cross;
const distance3 = zm.distance3;
const dot3 = zm.dot3;
const length3 = zm.length3;
const normalize3 = zm.normalize3;
const pow = zm.pow;
const splat = zm.splat;
const vec = zm.vec;
const vec4 = zm.vec4;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _u32 = zm._u32;

/// A triangle of the scene that glows. It shines from its front alone, to where `cross(edge_1, edge_2)` points.
pub const GlowingTriangle = struct {
    corner: Vec,
    edge_1: Vec,
    edge_2: Vec,
    /// What its material gives off (`Material.emission`).
    radiance: Vec,
};

/// The cone of a spotlight: all of the light up to `inner_turns` from its axis, none from `outer_turns` on.
pub const Cone = struct {
    axis: Vec,
    inner_turns: f32,
    outer_turns: f32,
};

/// A small ball that shines, evenly all around or in a cone. No ray meets it: what stands in its place in the scene,
/// the flame of a torch, has a material that is only seen (`rt_kernels.glow_only_seen`).
pub const ShiningBall = struct {
    centre: Vec,
    /// Its shadows' edges are as soft as it is large. With 0 it is a point, and they are sharp.
    radius: f32 = 0.0,
    /// The light on a surface that faces it from one metre away.
    intensity: Vec,
    cone: ?Cone = null,
};

/// One light, as the processor knows it.
pub const Light = union(enum) {
    triangle: GlowingTriangle,
    ball: ShiningBall,
};

/// How bright a colour is (Rec. 709), as the kernels reckon it.
fn luminance(colour: Vec) f32 {
    return @max(colour[0] * 0.2126 + colour[1] * 0.7152 + colour[2] * 0.0722, 0.0);
}

/// All the light it gives off, in every direction together, over pi.
pub fn power(light: Light) f32 {
    switch (light) {
        .triangle => |lamp| return 0.5 * length3(cross(lamp.edge_1, lamp.edge_2)) * luminance(lamp.radiance),
        .ball => |ball| {
            const cone: Cone = ball.cone orelse return 4.0 * luminance(ball.intensity);
            const cos_inner: f32 = cosTurns(cone.inner_turns);
            const cos_outer: f32 = cosTurns(cone.outer_turns);
            // From the inner angle to the outer one the light falls with the square, which leaves a third of it.
            return 2.0 * ((1.0 - cos_inner) + (cos_inner - cos_outer) / 3.0) * luminance(ball.intensity);
        },
    }
}

/// The light's own three rows. The first row is the table's.
fn pack(light: Light) GpuLight {
    const nothing: Vec = splat(0.0);
    switch (light) {
        .triangle => |lamp| return .{ .rows = .{
            nothing,
            vec4(lamp.corner[0], lamp.corner[1], lamp.corner[2], lamp.edge_1[0]),
            vec4(lamp.edge_1[1], lamp.edge_1[2], lamp.edge_2[0], lamp.edge_2[1]),
            vec4(lamp.edge_2[2], lamp.radiance[0], lamp.radiance[1], lamp.radiance[2]),
        } },
        .ball => |ball| {
            var axis: Vec = nothing;
            var scale: f32 = 0.0;
            var offset: f32 = 1.0;
            if (ball.cone) |cone| {
                const cos_outer: f32 = cosTurns(cone.outer_turns);
                axis = normalize3(cone.axis);
                scale = 1.0 / @max(cosTurns(cone.inner_turns) - cos_outer, 1.0e-3);
                offset = -cos_outer * scale;
            }
            return .{ .rows = .{
                nothing,
                vec4(ball.centre[0], ball.centre[1], ball.centre[2], ball.radius),
                vec4(axis[0], axis[1], axis[2], scale),
                vec4(offset, ball.intensity[0], ball.intensity[1], ball.intensity[2]),
            } };
        },
    }
}

/// Makes the table of `lights`, as many rows as there are lights, and gives back the sum of their power
/// (`Params.light_power`). With no light in any of them it is 0, and the kernels must be told that there are none.
pub fn makeTable(
    scratch: Allocator,
    lights: []const Light,
    table: []GpuLight,
) Allocator.Error!f32 {
    assertf(lights.len == table.len, @src(), "{d} lights for a table of {d} rows", .{ lights.len, table.len });
    const count: usize = lights.len;
    // How much of its light a row still has to place, in rows: 1 is what every row holds.
    const left: []f64 = try scratch.alloc(f64, count);
    defer scratch.free(left);
    // The weak ones' numbers from the front, the strong ones' from the back.
    const waiting: []u32 = try scratch.alloc(u32, count);
    defer scratch.free(waiting);

    var sum: f64 = 0.0;
    for (lights, left) |light, *own| {
        own.* = power(light);
        sum += own.*;
    }
    const rows_per_power: f64 = if (sum > 0.0) _f64(count) / sum else 0.0;
    var weak_end: usize = 0;
    var strong_start: usize = count;
    for (lights, table, left, 0..) |light, *row, *own, number| {
        own.* *= rows_per_power;
        const chance: f32 = @floatCast(own.* / _f64(count));
        const signed_chance: f32 = if (light == .triangle) chance else -chance;
        // Alone in its row, until another shares it.
        row.* = pack(light);
        row.rows[0] = vec4(1.0, _f32(number), signed_chance, signed_chance);
        if (own.* < 1.0) {
            waiting[weak_end] = _u32(number);
            weak_end += 1;
        } else {
            strong_start -= 1;
            waiting[strong_start] = _u32(number);
        }
    }

    while (weak_end > 0 and strong_start < count) {
        weak_end -= 1;
        const weak: u32 = waiting[weak_end];
        const strong: u32 = waiting[strong_start];
        const row: *Vec = &table[weak].rows[0];
        row.* = vec4(@floatCast(left[weak]), _f32(strong), row[2], table[strong].rows[0][2]);
        left[strong] -= 1.0 - left[weak];
        if (left[strong] < 1.0) {
            strong_start += 1;
            waiting[weak_end] = strong;
            weak_end += 1;
        }
    }
    return @floatCast(sum);
}

/// The lamp that a glowing triangle of a mesh is, where `placed` puts the mesh.
pub fn lampOf(triangle: Triangle, radiance: Vec, placed: Affine3) Light {
    const edge_1: Vec = placed.transformVector(triangle.v1 - triangle.v0);
    const edge_2: Vec = placed.transformVector(triangle.v2 - triangle.v0);
    // In a mirror image the corners go around the other way, and the front would be the back.
    const is_mirrored: bool = placed.determinant3() < 0.0;
    return .{ .triangle = .{
        .corner = placed.transformPoint(triangle.v0),
        .edge_1 = if (is_mirrored) edge_2 else edge_1,
        .edge_2 = if (is_mirrored) edge_1 else edge_2,
        .radiance = radiance,
    } };
}

/// Any order will do, as long as only the same triangles have none.
fn comesBefore(_: void, a: Light, b: Light) bool {
    const sides = [_][2]Vec{
        .{ a.triangle.corner, b.triangle.corner },
        .{ a.triangle.edge_1, b.triangle.edge_1 },
        .{ a.triangle.edge_2, b.triangle.edge_2 },
        .{ a.triangle.radiance, b.triangle.radiance },
    };
    for (sides) |side| {
        inline for (0..3) |axis| {
            if (side[0][axis] != side[1][axis]) {
                return side[0][axis] < side[1][axis];
            }
        }
    }
    return false;
}

/// Drops all but one of the triangles that are the same, among those from `first` on, and puts them in order. A tree
/// of the highest quality holds a triangle in each leaf that it reaches into, and its light would count each time.
pub fn dropRepeats(lights: *ArrayList(Light), first: usize) void {
    const own: []Light = lights.items[first..];
    sortSlice(Light, own, {}, comesBefore);
    var kept_count: usize = 0;
    for (own) |light| {
        const is_repeat: bool = kept_count > 0 and !comesBefore({}, own[kept_count - 1], light);
        if (!is_repeat) {
            own[kept_count] = light;
            kept_count += 1;
        }
    }
    lights.shrinkRetainingCapacity(first + kept_count);
}

// ---- Tests ---------------------------------------------------------------------------------------------------------

fn someVec(random: Random, half: f32) Vec {
    return vec(
        half * (2.0 * random.float(f32) - 1.0),
        half * (2.0 * random.float(f32) - 1.0),
        half * (2.0 * random.float(f32) - 1.0),
    );
}

/// A light by lot: one in six is switched off, and some are a thousand times as strong as others.
fn someLight(random: Random) Light {
    const is_off: bool = random.uintLessThan(u32, 6) == 0;
    const strength: f32 = if (is_off) 0.0 else pow(1000.0, random.float(f32));
    const colour: Vec = vec(random.float(f32), random.float(f32), random.float(f32)) * splat(strength);
    if (random.boolean()) {
        return .{ .triangle = .{
            .corner = someVec(random, 9.0),
            .edge_1 = someVec(random, 1.0),
            .edge_2 = someVec(random, 1.0),
            .radiance = colour,
        } };
    }
    return .{ .ball = .{ .centre = someVec(random, 9.0), .radius = random.float(f32), .intensity = colour } };
}

test "raytracer lights: the table draws each light as often as its power says, and writes that chance down" {
    var prng: DefaultPrng = .init(0x1A47);
    const random: Random = prng.random();
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    for (0..60) |round| {
        const lights: []Light = try arena.alloc(Light, 1 + random.uintLessThan(usize, 4 + 5 * round));
        for (lights) |*light| {
            light.* = someLight(random);
        }
        const table: []GpuLight = try arena.alloc(GpuLight, lights.len);
        const sum: f32 = try makeTable(arena, lights, table);
        var right_sum: f64 = 0.0;
        for (lights) |light| {
            right_sum += power(light);
        }
        try expectApproxEqAbs(right_sum, sum, 1.0e-6 * right_sum);
        if (right_sum == 0.0) {
            continue;
        }

        // What a draw finds: any row as likely as the next, and in it the row's own light or the other one.
        const chances: []f64 = try arena.alloc(f64, lights.len);
        @memset(chances, 0.0);
        for (table, chances) |row, *own_chance| {
            const threshold: f64 = row.rows[0][0];
            const other: u32 = @trunc(row.rows[0][1]);
            try expect(threshold >= 0.0 and threshold <= 1.0);
            own_chance.* += threshold / _f64(lights.len);
            chances[other] += (1.0 - threshold) / _f64(lights.len);
        }
        for (table, lights, chances, 0..) |row, light, chance, number| {
            const other: u32 = @trunc(row.rows[0][1]);
            try expectApproxEqAbs(power(light) / right_sum, chance, 1.0e-6);
            for ([_]usize{ number, other }, [_]f32{ row.rows[0][2], row.rows[0][3] }) |drawn, signed_chance| {
                try expectApproxEqAbs(chances[drawn], @abs(signed_chance), 1.0e-6);
                try expect(signed_chance == 0.0 or (signed_chance > 0.0) == (lights[drawn] == .triangle));
            }
            // The light's own rows are where the number of the light says.
            const place: Vec = if (light == .triangle) light.triangle.corner else light.ball.centre;
            try expect(distance3(place, row.rows[1]) == 0.0);
        }
    }
}

test "raytracer lights: a light's power is what it sends in all directions together" {
    // A spotlight, counted over a hundred thousand rings around its axis, each as large as the next, with the formula
    // of `GpuLight` and the numbers the kernels are given.
    const cones = [_]?Cone{
        null,
        .{ .axis = vec(0.0, -2.0, 0.0), .inner_turns = 0.03, .outer_turns = 0.12 },
        .{ .axis = vec(1.0, 1.0, 0.0), .inner_turns = 0.1, .outer_turns = 0.3 },
    };
    for (cones) |cone| {
        const light: Light = .{ .ball = .{ .centre = splat(0.0), .intensity = splat(2.5), .cone = cone } };
        const rows: [rk.light_vec4s]Vec = pack(light).rows;
        const ring_count: u32 = 100_000;
        var sum: f64 = 0.0;
        for (0..ring_count) |ring| {
            const cosine: f32 = -1.0 + 2.0 * (_f32(ring) + 0.5) / _f32(ring_count);
            const share: f32 = clamp01(cosine * rows[2][3] + rows[3][0]);
            sum += share * share * rows[3][1];
        }
        // All directions together measure four pi, and the power is counted over pi.
        try expectApproxEqRel(4.0 * sum / _f64(ring_count), power(light), 1.0e-3);
    }

    // A triangle of 3 by 4 m with a right angle, whatever way it is turned: 6 square metres.
    const flat: Light = .{ .triangle = .{
        .corner = vec(7.0, 8.0, 9.0),
        .edge_1 = vec(0.0, 1.8, 2.4),
        .edge_2 = vec(4.0, 0.0, 0.0),
        .radiance = vec(1.0, 1.0, 1.0),
    } };
    try expectApproxEqRel(6.0, power(flat), 1.0e-6);
}

test "raytracer lights: a triangle's lamp has its corners and its front wherever the mesh stands, mirrored too" {
    var prng: DefaultPrng = .init(0x3F0);
    const random: Random = prng.random();
    var mirrored_count: u32 = 0;
    for (0..200) |_| {
        const triangle: Triangle = .{
            .v0 = someVec(random, 1.0),
            .v1 = someVec(random, 1.0),
            .v2 = someVec(random, 1.0),
            .prim_id = 0,
        };
        const side: f32 = if (random.boolean()) 1.0 else -1.0;
        const scale: Vec = vec(side * (0.3 + random.float(f32)), 0.3 + random.float(f32), 0.3 + random.float(f32));
        const placed: Affine3 = .fromTrs(someVec(random, 5.0), someVec(random, 3.0), scale);
        mirrored_count += @intFromBool(side < 0.0);
        const lamp: GlowingTriangle = lampOf(triangle, splat(1.0), placed).triangle;

        const corners = [_]Vec{ triangle.v0, triangle.v1, triangle.v2 };
        const lamp_corners = [_]Vec{ lamp.corner, lamp.corner + lamp.edge_1, lamp.corner + lamp.edge_2 };
        for (corners) |corner| {
            const there: Vec = placed.transformPoint(corner);
            var nearest: f32 = 1.0e9;
            for (lamp_corners) |lamp_corner| {
                nearest = @min(nearest, distance3(there, lamp_corner));
            }
            try expect(nearest < 1.0e-5);
        }
        // A point before the triangle in its mesh is before the lamp in the world.
        const middle: Vec = (triangle.v0 + triangle.v1 + triangle.v2) / splat(3.0);
        const before: Vec = middle + normalize3(cross(triangle.v1 - triangle.v0, triangle.v2 - triangle.v0));
        const way: Vec = placed.transformPoint(before) - placed.transformPoint(middle);
        try expect(dot3(cross(lamp.edge_1, lamp.edge_2), way) > 0.0);
    }
    try expect(mirrored_count > 50 and mirrored_count < 150);
}

test "raytracer lights: of the same triangles one stays, and what was there before is left alone" {
    var prng: DefaultPrng = .init(0x9);
    const random: Random = prng.random();
    var triangles: [4]Light = undefined;
    for (&triangles) |*triangle| {
        triangle.* = lampOf(.{
            .v0 = someVec(random, 1.0),
            .v1 = someVec(random, 1.0),
            .v2 = someVec(random, 1.0),
            .prim_id = 0,
        }, splat(1.0), .identity);
    }
    // Two that differ in their last corner alone.
    triangles[3] = triangles[2];
    triangles[3].triangle.edge_2 += vec(0.0, 0.0, 0.5);

    var lights: ArrayList(Light) = .empty;
    defer lights.deinit(testing_allocator);
    const ball: Light = .{ .ball = .{ .centre = splat(0.0), .intensity = splat(1.0) } };
    try lights.appendSlice(testing_allocator, &.{ triangles[1], ball, triangles[1] });
    for ([_]usize{ 0, 1, 0, 3, 2, 1, 0, 3 }) |which| {
        try lights.append(testing_allocator, triangles[which]);
    }
    dropRepeats(&lights, 3);

    try expectEqual(3 + triangles.len, lights.items.len);
    try expect(std.meta.eql(triangles[1], lights.items[0]) and lights.items[1] == .ball);
    for (triangles) |triangle| {
        var count: u32 = 0;
        for (lights.items[3..]) |light| {
            count += @intFromBool(std.meta.eql(triangle, light));
        }
        try expectEqual(1, count);
    }
}
