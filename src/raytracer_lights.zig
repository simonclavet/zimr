//! THE TABLE OF LIGHTS the path tracer picks its lamps from (`rt_kernels.wfPickLight`), made on the processor whenever
//! a light came, went, moved or changed.
//!
//! A room with a hundred torches gives every pixel a hundred lights to ask, and it can afford one ray. So a path draws
//! a few lights at random, the strong ones more often, and the table makes a draw cheap however many there are. It has
//! a row for each light, and all rows are equally likely. A row holds one light, or two: a weak one, which fills only a
//! part of its row, and a strong one that lends the rest of what it has. One random number then finds the row and says
//! which of the two it is. This is Walker's alias method, filled as Vose does it (1991).
//!
//! But a wall in a house of a hundred torches is lit by the one or two beside it, and draws by power alone seldom find
//! them. So the space around the lights is cut into cubes, each with a small table of its own of the lights that are
//! worth most there (`NearLamps`), and most draws go to that one.
//!
//! What a light is worth says only how often it is looked at. What is seen is exact on average either way.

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
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const cosTurns = zm.cosTurns;
const cross = zm.cross;
const distance3 = zm.distance3;
const dot3 = zm.dot3;
const inf = zm.inf;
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

/// The light's own three rows. The first row is the table's, and the last is for `NearLamps`.
fn pack(light: Light) GpuLight {
    const nothing: Vec = splat(0.0);
    switch (light) {
        .triangle => |lamp| return .{ .rows = .{
            nothing,
            vec4(lamp.corner[0], lamp.corner[1], lamp.corner[2], lamp.edge_1[0]),
            vec4(lamp.edge_1[1], lamp.edge_1[2], lamp.edge_2[0], lamp.edge_2[1]),
            vec4(lamp.edge_2[2], lamp.radiance[0], lamp.radiance[1], lamp.radiance[2]),
            nothing,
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
                nothing,
            } };
        },
    }
}

/// SHARES OUT THE ROWS OF A TABLE. `parts` says how much each row's own light has to place, counted in rows, as much in
/// all as there are rows. Afterwards it says how much of the row that light fills, and `others` whose the rest is.
/// `waiting` is scratch, as long as they are.
fn shareRows(parts: []f64, others: []u32, waiting: []u32) void {
    const count: usize = parts.len;
    // The weak ones' numbers from the front, the strong ones' from the back.
    var weak_end: usize = 0;
    var strong_start: usize = count;
    for (parts, others, 0..) |part, *other, number| {
        // Alone in its row, until another shares it.
        other.* = _u32(number);
        if (part < 1.0) {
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
        others[weak] = strong;
        parts[strong] -= 1.0 - parts[weak];
        if (parts[strong] < 1.0) {
            strong_start += 1;
            waiting[weak_end] = strong;
            weak_end += 1;
        }
    }
    // Who still waits fills its own row, but for what the rounding took.
    for (waiting[0..weak_end]) |number| {
        parts[number] = 1.0;
    }
    for (waiting[strong_start..]) |number| {
        parts[number] = 1.0;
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
    const parts: []f64 = try scratch.alloc(f64, count);
    defer scratch.free(parts);
    const others: []u32 = try scratch.alloc(u32, count);
    defer scratch.free(others);
    const waiting: []u32 = try scratch.alloc(u32, count);
    defer scratch.free(waiting);

    var sum: f64 = 0.0;
    for (lights, parts) |light, *part| {
        part.* = power(light);
        sum += part.*;
    }
    const over_sum: f64 = if (sum > 0.0) 1.0 / sum else 0.0;
    for (lights, table, parts) |light, *row, *part| {
        const chance: f32 = @floatCast(part.* * over_sum);
        row.* = pack(light);
        row.rows[0][2] = if (light == .triangle) chance else -chance;
        part.* *= over_sum * _f64(count);
    }
    shareRows(parts, others, waiting);
    for (table, parts, others) |*row, part, other| {
        row.rows[0][0] = @floatCast(part);
        row.rows[0][1] = _f32(other);
    }
    return @floatCast(sum);
}

/// Where a light is, for the lists of `NearLamps`, and its power beside it.
fn middleAndPower(light: Light) Vec {
    const middle: Vec = switch (light) {
        .triangle => |lamp| lamp.corner + (lamp.edge_1 + lamp.edge_2) * splat(1.0 / 3.0),
        .ball => |ball| ball.centre,
    };
    return vec4(middle[0], middle[1], middle[2], power(light));
}

/// THE LAMPS NEAR EACH PLACE. The space around the lights is cut into cubes, and each has a list of the lights that are
/// worth most there: their power over the square of the distance (`rk.worthOfNearness`). The kernels draw most of their
/// looks from the list of the place where they stand, each light as often as its worth says (`rk.wfPickLight`).
///
/// A list is right for the lights as they were when it was made, and the kernels reckon with what they were then. So a
/// flame may flicker and sway, and no list changes until it is twice or half as strong, or a tenth of a cube's side
/// away. Then the places get new ones where it was in the list, or gets into it.
pub const NearLamps = struct {
    /// The cubes: the lowest corner of them all, how long their sides are, and how many there are along each axis.
    /// There are none for so few lights that every look finds another one anyway.
    low: Vec = splat(0.0),
    size: f32 = 1.0,
    counts: [3]u32 = @splat(0),
    /// The lists as the kernels read them, `rk.near_vec4s` rows a place. The first holds the cut and one over the sum:
    /// the list has every light that is worth more than the cut here, and the sum is of what they are worth. Each light
    /// has a part of the way from 0 to 1 that is as long as its share of the sum, the best one's first. The next rows
    /// say where the parts end, four in a row, and the last ones whose they are.
    rows: ArrayList(Vec) = .empty,
    /// The lights as the lists have them: the middle of each, and its power (`GpuLight`'s last row).
    listed: ArrayList(Vec) = .empty,
    /// The places whose list the GPU does not have yet.
    unsent: PlaceSet = .empty,

    pub const PlaceSet = std.StaticBitSet(rk.max_near_places);

    /// As many lights as this have no lists: a path looks at each of them as it is.
    pub const most_without: usize = 16;
    /// More places than this for each light would be more work when one is carried about, and no better.
    const places_a_light: usize = 8;
    /// The cubes reach so far beyond the lights, and are not smaller than this.
    const margin: f32 = 1.5;
    const least_size: f32 = 0.25;
    /// A light that another one follows more closely than this in worth is not the last of a list. The kernels must see
    /// who is in it, and they reckon in 32 bits.
    const least_gap: f32 = 1.0e-4;
    /// How far a light may have gone from where it was listed, in sides of a cube.
    const most_drift: f32 = 0.1;

    pub fn deinit(self: *NearLamps, gpa: Allocator) void {
        self.rows.deinit(gpa);
        self.listed.deinit(gpa);
        self.* = undefined;
    }

    pub fn placeCount(self: *const NearLamps) u32 {
        return self.counts[0] * self.counts[1] * self.counts[2];
    }

    /// Tells the kernels where the places are.
    pub fn fillParams(self: *const NearLamps, params: *rk.Params) void {
        params.near_low_x, params.near_low_y, params.near_low_z = .{ self.low[0], self.low[1], self.low[2] };
        params.near_size = self.size;
        params.near_count_x, params.near_count_y, params.near_count_z = self.counts;
    }

    /// The GPU has none of the lists any more.
    pub fn markAllUnsent(self: *NearLamps) void {
        self.unsent.setRangeValue(.{ .start = 0, .end = self.placeCount() }, true);
    }

    /// The GPU has them all.
    pub fn markAllSent(self: *NearLamps) void {
        self.unsent = .empty;
    }

    /// The lists the GPU lacks, those of neighbours together.
    pub fn unsentRuns(self: *const NearLamps) Runs {
        return .{ .near = self };
    }

    /// Lists that lie side by side, from row `first_row` of them all on.
    pub const Run = struct {
        first_row: usize,
        rows: []const Vec,
    };

    pub const Runs = struct {
        near: *const NearLamps,
        place: usize = 0,

        pub fn next(self: *Runs) ?Run {
            const end: usize = self.near.placeCount();
            while (self.place < end and !self.near.unsent.isSet(self.place)) {
                self.place += 1;
            }
            const first: usize = self.place * rk.near_vec4s;
            while (self.place < end and self.near.unsent.isSet(self.place)) {
                self.place += 1;
            }
            const rows: []const Vec = self.near.rows.items[first .. self.place * rk.near_vec4s];
            return if (rows.len > 0) .{ .first_row = first, .rows = rows } else null;
        }
    };

    /// The lowest corner of a place.
    fn cornerOf(self: *const NearLamps, place: u32) Vec {
        const x: u32 = place % self.counts[0];
        const row: u32 = place / self.counts[0];
        const y: u32 = row % self.counts[1];
        const z: u32 = row / self.counts[1];
        return self.low + vec(_f32(x), _f32(y), _f32(z)) * splat(self.size);
    }

    /// Takes in the lights as they are now, and tells their `table` what the lists have of each.
    pub fn update(
        self: *NearLamps,
        gpa: Allocator,
        lights: []const Light,
        table: []GpuLight,
    ) Allocator.Error!void {
        if (lights.len <= most_without) {
            self.counts = @splat(0);
            self.listed.clearRetainingCapacity();
            self.unsent = .empty;
            return;
        }
        // Without the memory for them there are no lists, and the next time all of them are new.
        errdefer self.counts = @splat(0);
        var renewed: PlaceSet = .empty;
        if (self.fitCubes(lights)) {
            renewed.setRangeValue(.{ .start = 0, .end = self.placeCount() }, true);
            self.unsent = .empty;
        }
        try self.rows.resize(gpa, @as(usize, self.placeCount()) * rk.near_vec4s);
        // Those behind the last one are gone, and a new one was dark before.
        const count_before: usize = self.listed.items.len;
        if (lights.len < count_before) {
            for (self.listed.items[lights.len..]) |gone| {
                self.markWhereListed(gone, &renewed);
            }
        }
        try self.listed.resize(gpa, lights.len);
        if (lights.len > count_before) {
            @memset(self.listed.items[count_before..], splat(0.0));
        }

        for (lights, self.listed.items) |light, *listed| {
            const now: Vec = middleAndPower(light);
            const has_moved: bool = distance3(now, listed.*) > most_drift * self.size;
            const has_other_power: bool = now[3] > 2.0 * listed[3] or now[3] < 0.5 * listed[3];
            if (has_moved or has_other_power) {
                self.markWhereListed(listed.*, &renewed);
                self.markWhereListed(now, &renewed);
                listed.* = now;
            }
        }
        for (table, self.listed.items) |*row, listed| {
            row.rows[4] = listed;
        }

        var beside: Strongest = .{};
        var places: PlaceSet.Iterator(.{}) = renewed.iterator(.{});
        while (places.next()) |place| {
            const strongest: Strongest = self.strongestAt(_u32(place), &beside);
            self.makeList(_u32(place), &strongest);
            beside = strongest;
        }
        self.unsent.setUnion(renewed);
    }

    /// Lays the cubes around the lights that are lit, as small as there may be so many, and says whether they lie
    /// elsewhere now. They stay where they are while they still reach far enough beyond the lights, and smaller ones
    /// would do little better: a light that is carried about seldom moves them.
    fn fitCubes(self: *NearLamps, lights: []const Light) bool {
        var lowest: Vec = splat(inf(f32));
        var highest: Vec = splat(-inf(f32));
        for (lights) |light| {
            const middle: Vec = middleAndPower(light);
            const is_lit: bool = middle[3] > 0.0;
            if (is_lit) {
                lowest = @min(lowest, middle);
                highest = @max(highest, middle);
            }
        }
        assertf(distance3(lowest, highest) < inf(f32), @src(), "no light is lit, or one stands nowhere", .{});

        const most_places: f32 = _f32(@min(places_a_light * lights.len, rk.max_near_places));
        var size: f32 = least_size;
        var counts: Vec = cubesBetween(lowest, highest, size);
        while (counts[0] * counts[1] * counts[2] > most_places) {
            size *= 1.1;
            counts = cubesBetween(lowest, highest, size);
        }
        const high: Vec = self.low + vec(_f32(self.counts[0]), _f32(self.counts[1]), _f32(self.counts[2])) *
            splat(self.size);
        const room: Vec = @min(lowest - self.low, high - highest);
        const reaches_far_enough: bool = @min(room[0], room[1], room[2]) >= 0.5 * margin;
        const is_small_enough: bool = self.size < 1.3 * size;
        if (self.placeCount() > 0 and reaches_far_enough and is_small_enough) {
            return false;
        }

        // What the last cube of a row has too much is shared out to both ends.
        self.low = splat(0.5) * (lowest + highest - counts * splat(size));
        self.size = size;
        self.counts = .{ @trunc(counts[0]), @trunc(counts[1]), @trunc(counts[2]) };
        return true;
    }

    /// How many cubes along each axis hold the lights that stand between two corners, and the space around them.
    fn cubesBetween(lowest: Vec, highest: Vec, size: f32) Vec {
        return @ceil((highest - lowest + splat(2.0 * margin)) / splat(size));
    }

    /// Marks the places where a light is in the list, or would be.
    fn markWhereListed(self: *const NearLamps, light: Vec, places: *PlaceSet) void {
        const are_all_marked: bool = places.count() == self.placeCount();
        if (are_all_marked or light[3] == 0.0) {
            return;
        }
        for (0..self.placeCount()) |place| {
            const cut: f32 = self.rows.items[place * rk.near_vec4s][0];
            if (light[3] * rk.worthOfNearness(self.cornerOf(_u32(place)), self.size, light) >= cut) {
                places.set(place);
            }
        }
    }

    /// The lights that are worth most in a place, the best one first, and one more than its list holds. Where there are
    /// not so many that shine, the last ones are worth nothing.
    const Strongest = struct {
        worths: [rk.near_lamps + 1]f32 = @splat(0.0),
        numbers: [rk.near_lamps + 1]u32 = @splat(0),
    };

    /// Finds them. `beside` are those of another place, best of the next one, where they are nearly the same: no light
    /// is among the strongest here that is worth less than every one of so many.
    fn strongestAt(
        self: *const NearLamps,
        place: u32,
        beside: *const Strongest,
    ) Strongest {
        const corner: Vec = self.cornerOf(place);
        const are_so_many: bool = beside.worths[rk.near_lamps] > 0.0;
        var bar: f32 = if (are_so_many) inf(f32) else 0.0;
        for (beside.numbers) |number| {
            const light: Vec = self.listed.items[number];
            bar = @min(bar, light[3] * rk.worthOfNearness(corner, self.size, light));
        }
        var found: Strongest = .{};
        const worths: []f32 = &found.worths;
        const numbers: []u32 = &found.numbers;
        for (self.listed.items, 0..) |light, number| {
            const worth: f32 = light[3] * rk.worthOfNearness(corner, self.size, light);
            if (worth < bar or worth <= worths[rk.near_lamps]) {
                continue;
            }
            var at: usize = rk.near_lamps;
            while (at > 0 and worth > worths[at - 1]) : (at -= 1) {
                worths[at] = worths[at - 1];
                numbers[at] = numbers[at - 1];
            }
            worths[at] = worth;
            numbers[at] = _u32(number);
        }
        return found;
    }

    /// Makes the list of one place anew, from the lights that are worth most there.
    fn makeList(self: *NearLamps, place: u32, strongest: *const Strongest) void {
        const worths: []const f32 = &strongest.worths;
        const numbers: []const u32 = &strongest.numbers;
        var count: usize = rk.near_lamps;
        while (count > 0 and worths[count - 1] <= worths[count] * (1.0 + least_gap)) {
            count -= 1;
        }
        // Halfway between the last one in the list and the first one that is not. The unlit ones are not kept out.
        const next: f32 = worths[count];
        const cut: f32 = if (count == 0 or next == 0.0) next else 0.5 * (worths[count - 1] + next);

        var sum: f64 = 0.0;
        for (worths[0..count]) |worth| {
            sum += worth;
        }
        const over_sum: f64 = if (sum > 0.0) 1.0 / sum else 0.0;
        const rows: []Vec = self.rows.items[@as(usize, place) * rk.near_vec4s ..][0..rk.near_vec4s];
        rows[0] = vec4(cut, @floatCast(over_sum), 0.0, 0.0);
        const ends: []f32 = @ptrCast(rows[1..][0..rk.near_fours]);
        const owners: []f32 = @ptrCast(rows[1 + rk.near_fours ..]);
        var so_far: f64 = 0.0;
        for (ends, owners, 0..) |*end, *owner, nth| {
            so_far += worths[nth] * over_sum;
            // The last one's part goes on for ever: whatever the rounding took, no number that is drawn lies behind it.
            const has_next: bool = nth + 1 < count;
            end.* = if (has_next) @floatCast(so_far) else 2.0;
            owner.* = _f32(numbers[nth]);
        }
    }
};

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
        for (table, lights, chances) |row, light, chance| {
            const signed_chance: f32 = row.rows[0][2];
            try expectApproxEqAbs(power(light) / right_sum, chance, 1.0e-6);
            try expectApproxEqAbs(chance, @abs(signed_chance), 1.0e-6);
            try expect(signed_chance == 0.0 or (signed_chance > 0.0) == (light == .triangle));
            // The light's own rows are where the number of the light says.
            const place: Vec = if (light == .triangle) light.triangle.corner else light.ball.centre;
            try expect(distance3(place, row.rows[1]) == 0.0);
        }
    }
}

/// Some lights with their table and their lists, and what was sent of the lists.
const NearCheck = struct {
    arena: Allocator,
    lights: ArrayList(Light) = .empty,
    table: []GpuLight = &.{},
    near: NearLamps = .{},
    sent: []Vec,
    /// How many places' lists were sent the last time.
    sent_count: usize = 0,

    fn init(arena: Allocator) !NearCheck {
        const sent: []Vec = try arena.alloc(Vec, rk.max_near_places * rk.near_vec4s);
        @memset(sent, splat(-7.0));
        return .{ .arena = arena, .sent = sent };
    }

    /// Makes the table and the lists, and sends nothing yet.
    fn refresh(self: *NearCheck) !void {
        self.table = try self.arena.alloc(GpuLight, self.lights.items.len);
        _ = try makeTable(self.arena, self.lights.items, self.table);
        try self.near.update(self.arena, self.lights.items, self.table);
    }

    fn update(self: *NearCheck) !void {
        try self.refresh();
        self.sent_count = 0;
        var runs: NearLamps.Runs = self.near.unsentRuns();
        while (runs.next()) |run| {
            @memcpy(self.sent[run.first_row..][0..run.rows.len], run.rows);
            self.sent_count += run.rows.len / rk.near_vec4s;
        }
        self.near.markAllSent();
    }

    /// What the light in a table's row is worth in the cube with the corner `low`: its power over the square of the way
    /// to the nearest point of the cube, that square being larger by 0.4 of the cube's side, squared.
    fn worthIn(self: *const NearCheck, low: Vec, listed: Vec) f64 {
        var way_sq: f64 = 0.0;
        inline for (0..3) |axis| {
            const place: f64 = listed[axis];
            const nearest: f64 = clamp(place, _f64(low[axis]), _f64(low[axis]) + self.near.size);
            way_sq += (place - nearest) * (place - nearest);
        }
        return listed[3] / (way_sq + 0.4 * 0.4 * _f64(self.near.size) * self.near.size);
    }

    /// THE LIST OF A PLACE, as it was sent, has the lights that are worth most there, as many as it can hold, and draws
    /// each as often as its worth says. The kernels can tell who is in it by the cut.
    fn expectList(self: *const NearCheck, x: u32, y: u32, z: u32) !void {
        const counts: [3]u32 = self.near.counts;
        const low: Vec = self.near.low + vec(_f32(x), _f32(y), _f32(z)) * splat(self.near.size);
        const rows: []const Vec = self.sent[((z * counts[1] + y) * counts[0] + x) * rk.near_vec4s ..][0..rk.near_vec4s];
        const cut: f64 = rows[0][0];
        const over_sum: f64 = rows[0][1];
        const chances: []f64 = try self.arena.alloc(f64, self.lights.items.len);
        defer self.arena.free(chances);
        const worths: []f64 = try self.arena.alloc(f64, self.lights.items.len);
        defer self.arena.free(worths);
        @memset(chances, 0.0);
        var start: f64 = 0.0;
        for (0..32) |nth| {
            const ends: [4]f32 = rows[1 + nth / 4];
            const numbers: [4]f32 = rows[9 + nth / 4];
            const light: u32 = @trunc(numbers[nth % 4]);
            // Only what is drawn counts, and that lies between 0 and 1.
            const end: f64 = @min(ends[nth % 4], 1.0);
            try expect(end >= start);
            chances[light] += end - start;
            start = end;
        }
        try expectEqual(1.0, start);
        const last_end: f32 = rows[rk.near_fours][3];
        try expect(last_end > 1.0);

        var sum: f64 = 0.0;
        var count: usize = 0;
        for (self.table, worths) |row, *worth| {
            worth.* = self.worthIn(low, row.rows[4]);
            if (worth.* > cut) {
                sum += worth.*;
                count += 1;
            }
        }
        if (over_sum > 0.0) {
            try expectApproxEqRel(1.0, over_sum * sum, 1.0e-5);
            for (chances, worths) |chance, worth| {
                try expectApproxEqAbs(if (worth > cut) worth / sum else 0.0, chance, 1.0e-5);
            }
        } else {
            count = 0;
        }

        // It holds as many as it can, but for those that are worth the same as one that no longer fits.
        sortSlice(f64, worths, {}, std.sort.desc(f64));
        try expect(count <= 32);
        for (count..32) |number| {
            const worth: f64 = if (number < worths.len) worths[number] else 0.0;
            const next: f64 = if (number + 1 < worths.len) worths[number + 1] else 0.0;
            try expect(worth <= next * 1.0002);
        }
        // Rounding in 32 bits takes no light over the cut.
        for (worths) |worth| {
            try expect(worth == 0.0 or cut == 0.0 or count == 0 or @abs(worth / cut - 1.0) > 2.0e-5);
        }
    }

    fn expectSomeLists(self: *const NearCheck, random: Random, how_many: usize) !void {
        for (0..how_many) |_| {
            const counts: [3]u32 = self.near.counts;
            const x: u32 = random.uintLessThan(u32, counts[0]);
            const y: u32 = random.uintLessThan(u32, counts[1]);
            const z: u32 = random.uintLessThan(u32, counts[2]);
            errdefer std.log.err("the place {d} {d} {d} of {any}", .{ x, y, z, counts });
            try self.expectList(x, y, z);
        }
    }

    /// Some lists were sent, but not those of most places, and all lists are right.
    fn expectFewSent(self: *const NearCheck, random: Random) !void {
        try expect(self.sent_count > 20 and self.sent_count < self.near.placeCount() / 4);
        try self.expectSomeLists(random, 100);
    }

    /// The cubes hold every light that is lit, and some space around it, and they are small. What the lists have of a
    /// light is not far from it.
    fn expectCubes(self: *const NearCheck) !void {
        const near: *const NearLamps = &self.near;
        try expect(near.placeCount() > 0 and near.placeCount() <= rk.max_near_places);
        var lowest: Vec = splat(1.0e9);
        var highest: Vec = splat(-1.0e9);
        for (self.lights.items, self.table) |light, row| {
            const middle: Vec = switch (light) {
                .triangle => |lamp| lamp.corner + (lamp.edge_1 + lamp.edge_2) / splat(3.0),
                .ball => |ball| ball.centre,
            };
            const now: f32 = power(light);
            const listed: f32 = row.rows[4][3];
            inline for (0..3) |axis| {
                const high: f32 = near.low[axis] + _f32(near.counts[axis]) * near.size;
                const is_inside: bool = middle[axis] - 0.7499 > near.low[axis] and middle[axis] + 0.7499 < high;
                try expect(is_inside or now == 0.0);
            }
            if (now > 0.0) {
                lowest = @min(lowest, middle);
                highest = @max(highest, middle);
            }
            try expect(distance3(middle, row.rows[4]) <= 0.1001 * near.size);
            try expect((now > 0.0) == (listed > 0.0) and listed <= 2.0 * now and now <= 2.0 * listed);
        }
        // Cubes that are smaller by a third would be too many: more than eight for each light.
        const smaller: f64 = _f64(near.size) / 1.45;
        var smaller_count: f64 = 1.0;
        inline for (0..3) |axis| {
            smaller_count *= @ceil((_f64(highest[axis]) - lowest[axis] + 3.0) / smaller);
        }
        try expect(smaller < 0.25 or smaller_count > _f64(@min(8 * self.lights.items.len, 2048)));
    }
};

test "raytracer lights: every place's list has the lights worth most there, whatever comes, goes, moves or flickers" {
    var prng: DefaultPrng = .init(0x2EA4);
    const random: Random = prng.random();
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    for (0..10) |round| {
        _ = arena_state.reset(.retain_capacity);
        const arena: Allocator = arena_state.allocator();
        var check: NearCheck = try .init(arena);
        for (0..17 + 12 * round) |_| {
            try check.lights.append(arena, someLight(random));
        }
        for (0..12) |_| {
            try check.update();
            try check.expectCubes();
            try check.expectSomeLists(random, 30);

            const lights: *ArrayList(Light) = &check.lights;
            for (0..random.uintLessThan(usize, 4)) |_| {
                const light: *Light = &lights.items[random.uintLessThan(usize, lights.items.len)];
                switch (random.uintLessThan(u32, 8)) {
                    0 => light.* = someLight(random),
                    1 => try lights.append(arena, someLight(random)),
                    2 => _ = lights.orderedRemove(random.uintLessThan(usize, lights.items.len - 16)),
                    3, 4 => switch (light.*) {
                        .triangle => |*lamp| lamp.corner += someVec(random, 0.3),
                        .ball => |*ball| ball.centre += someVec(random, 0.3),
                    },
                    else => switch (light.*) {
                        .triangle => |*lamp| lamp.radiance *= splat(pow(3.0, 1.0 - 2.0 * random.float(f32))),
                        .ball => |*ball| ball.intensity *= splat(pow(3.0, 1.0 - 2.0 * random.float(f32))),
                    },
                }
            }
            if (lights.items.len < 17) {
                try lights.append(arena, someLight(random));
            }
            // A game may ask for the lists more than once before a picture: none of them is lost.
            if (random.boolean()) {
                try check.refresh();
                lights.items[random.uintLessThan(usize, lights.items.len)] = someLight(random);
            }
        }
    }
}

test "raytracer lights: a flame flickers and sways without a new list, and carried on it takes few places along" {
    var prng: DefaultPrng = .init(0x7);
    const random: Random = prng.random();
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var check: NearCheck = try .init(arena);
    // A hall of 40 by 40 m with 400 flames, all much the same.
    for (0..400) |number| {
        const place: Vec = vec(_f32(number % 20) * 2.0, 2.0 + 0.2 * random.float(f32), _f32(number / 20) * 2.0);
        const intensity: Vec = splat(0.9 + 0.2 * random.float(f32));
        try check.lights.append(arena, .{ .ball = .{ .centre = place, .intensity = intensity } });
    }
    try check.update();
    try expectEqual(check.near.placeCount(), check.sent_count);
    try check.update();
    try expectEqual(0, check.sent_count);

    const flame: *ShiningBall = &check.lights.items[210].ball;
    const steady: ShiningBall = flame.*;
    for (0..50) |_| {
        for (check.lights.items) |*light| {
            light.ball.intensity = splat(0.7 + 0.6 * random.float(f32));
        }
        flame.centre = steady.centre + someVec(random, 0.05 * check.near.size);
        try check.update();
        try expectEqual(0, check.sent_count);
    }
    try check.expectCubes();

    // Two steps on it is in other lists, and most places know nothing of it.
    flame.centre = steady.centre + vec(1.2, 0.0, 0.3);
    try check.update();
    try check.expectFewSent(random);
    // Put out, it is in none.
    flame.intensity = splat(0.0);
    try check.update();
    try check.expectFewSent(random);
    try check.update();
    try expectEqual(0, check.sent_count);
    // It burns again, and one more is lit behind all the others: as few know of either, and as few when that one goes.
    flame.* = steady;
    try check.update();
    try check.expectFewSent(random);
    const one_more: ShiningBall = .{ .centre = vec(11.0, 2.1, 27.0), .intensity = splat(1.0) };
    try check.lights.append(arena, .{ .ball = one_more });
    try check.update();
    try check.expectFewSent(random);
    _ = check.lights.pop();
    try check.update();
    try check.expectFewSent(random);

    // One is lit far away, and the cubes reach that far. When it is out they are small again.
    const far: Vec = vec(600.0, 2.0, 0.0);
    for ([_]f32{ 1.0, 0.0 }) |strength| {
        try check.lights.append(arena, .{ .ball = .{ .centre = far, .intensity = splat(strength) } });
        try check.update();
        try check.expectCubes();
        try check.expectSomeLists(random, 100);
        _ = check.lights.pop();
    }
}

test "raytracer lights: with sixteen lights there are no lists, and among many that are alike none is preferred" {
    var prng: DefaultPrng = .init(0x55);
    const random: Random = prng.random();
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var check: NearCheck = try .init(arena);
    const alike: Light = .{ .ball = .{ .centre = vec(1.0, 2.0, 3.0), .intensity = splat(1.0) } };
    try check.lights.appendNTimes(arena, alike, 16);
    try check.update();
    try expectEqual(0, check.near.placeCount());

    // Seventeen have a list with all of them, and forty have none: not one of them could be left out.
    try check.lights.append(arena, alike);
    try check.update();
    try expect(check.sent_count > 0);
    try check.expectSomeLists(random, 20);
    try expect(check.sent[0][1] > 0.0);
    try check.lights.appendNTimes(arena, alike, 23);
    try check.update();
    try check.expectSomeLists(random, 20);
    try expectEqual(0.0, check.sent[0][1]);

    // Ten strong ones among them have a list to themselves. When one of the many goes away, the others stay out.
    for (check.lights.items[0..10]) |*light| {
        light.ball.intensity = splat(3.0);
    }
    try check.update();
    try check.expectSomeLists(random, 20);
    try expect(check.sent[0][1] > 0.0);
    check.lights.items[20].ball.centre[0] += 1.0;
    try check.update();
    try check.expectSomeLists(random, 20);

    // Fewer again, and none: nothing is left to send.
    check.lights.shrinkRetainingCapacity(16);
    try check.update();
    try expectEqual(0, check.near.placeCount());
    try expectEqual(0, check.sent_count);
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
