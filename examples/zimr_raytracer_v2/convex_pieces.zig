//! A SOLID CUT INTO CONVEX PIECES, for the physics, which only knows how two convex shapes touch. Around a whole bunny
//! the smallest convex solid spans from the ears to the tail: a ball would rest on air there. A dozen pieces keep close
//! to it instead.
//!
//! The cutting is greedy. Each step cuts one piece in two with a plane across the x, y or z axis: of all pieces and
//! planes tried, the one that takes the most empty space away. The planes are tried as a tree's builder tries its
//! splits: the surface is dropped into slabs once, then swept from both sides.
//!
//! While the cuts are chosen, a piece is measured by the points of its surface that lie farthest along each of 50
//! directions. That is fast, but misses the outline of a flat foot. The pieces that come out are grown close around
//! their surface, point by point (`closeCorners`).
const std = @import("std");
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Random = std.Random;
const indexOfScalar = std.mem.indexOfScalar;
const zm = @import("zm");
const Vec = zm.Vec;
const vec = zm.vec;
const splat = zm.splat;
const cross = zm.cross;
const dot3 = zm.dot3;
const length3 = zm.length3;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _u32 = zm._u32;
const inf = zm.inf;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const normalize3 = zm.normalize3;
const pi = zm.pi;
const tau = zm.tau;

/// The most corners a piece can have.
pub const most_corners: usize = 50;

/// How many directions a piece is measured in while the cuts are chosen.
const direction_count: usize = most_corners;
const PerDirection = @Vector(direction_count, f32);

/// The directions, spread evenly enough: those to the faces, edges and corners of a cube, and 24 between them. One
/// vector for each axis, so that a point is measured along all of them at once.
const directions: [3]PerDirection = blk: {
    @setEvalBranchQuota(20_000);
    var made: [3][direction_count]f32 = undefined;
    var count: usize = 0;
    for (0..5) |ix| {
        for (0..5) |iy| {
            for (0..5) |iz| {
                const steps = [3]f32{ _f32(ix) - 2.0, _f32(iy) - 2.0, _f32(iz) - 2.0 };
                var sizes = [3]u32{ 0, 0, 0 }; // how many of the three steps are 0, 1 and 2 long
                for (steps) |step| {
                    const step_size: u32 = @trunc(@abs(step));
                    sizes[step_size] += 1;
                }
                const is_to_a_cube: bool = sizes[2] == 0 and sizes[1] > 0;
                const is_between: bool = sizes[0] == 1 and sizes[1] == 1;
                if (is_to_a_cube or is_between) {
                    const step_length: f32 = @sqrt(steps[0] * steps[0] + steps[1] * steps[1] + steps[2] * steps[2]);
                    for (0..3) |axis| {
                        made[axis][count] = steps[axis] / step_length;
                    }
                    count += 1;
                }
            }
        }
    }
    if (count != direction_count) {
        @compileError("the directions are not as many as direction_count says");
    }
    break :blk .{ made[0], made[1], made[2] };
};

/// The corners of a convex piece.
pub const Corners = struct {
    points: [most_corners]Vec = undefined,
    count: usize = 0,

    fn add(corners: *Corners, point: Vec) void {
        corners.points[corners.count] = point;
        corners.count += 1;
    }

    pub fn slice(corners: *const Corners) []const Vec {
        return corners.points[0..corners.count];
    }
};

/// For each direction, the point that lies farthest along it, of those shown so far.
const Extremes = struct {
    reach: PerDirection = @splat(-inf(f32)),
    x: PerDirection = @splat(0.0),
    y: PerDirection = @splat(0.0),
    z: PerDirection = @splat(0.0),

    fn show(extremes: *Extremes, point: Vec) void {
        const x: PerDirection = @splat(point[0]);
        const y: PerDirection = @splat(point[1]);
        const z: PerDirection = @splat(point[2]);
        extremes.merge(&.{
            .reach = directions[0] * x + directions[1] * y + directions[2] * z,
            .x = x,
            .y = y,
            .z = z,
        });
    }

    fn merge(extremes: *Extremes, other: *const Extremes) void {
        const is_farther: @Vector(direction_count, bool) = other.reach > extremes.reach;
        extremes.reach = @select(f32, is_farther, other.reach, extremes.reach);
        extremes.x = @select(f32, is_farther, other.x, extremes.x);
        extremes.y = @select(f32, is_farther, other.y, extremes.y);
        extremes.z = @select(f32, is_farther, other.z, extremes.z);
    }

    fn isEmpty(extremes: *const Extremes) bool {
        return extremes.reach[0] == -inf(f32);
    }

    /// The points, each once.
    fn corners(extremes: *const Extremes) Corners {
        var found: Corners = .{};
        if (extremes.isEmpty()) {
            return found;
        }
        const x: [direction_count]f32 = extremes.x;
        const y: [direction_count]f32 = extremes.y;
        const z: [direction_count]f32 = extremes.z;
        for (x, y, z) |point_x, point_y, point_z| {
            const point: Vec = vec(point_x, point_y, point_z);
            const is_known: bool = for (found.slice()) |known| {
                if (length3(known - point) < 1.0e-5) {
                    break true;
                }
            } else false;
            if (!is_known) {
                found.add(point);
            }
        }
        return found;
    }
};

/// A point in 64 bits. A thin face between three nearly level corners has a direction good to a few digits only in 32:
/// a corner would see one of two neighbours in one plane and not the other, and the hull would tear.
const Wide = @Vector(4, f64);

fn wide(point: Vec) Wide {
    return .{ point[0], point[1], point[2], 0.0 };
}

fn dotWide(a: Wide, b: Wide) f64 {
    return @reduce(.Add, a * b);
}

fn crossWide(a: Wide, b: Wide) Wide {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0], 0.0 };
}

/// A convex solid that grows one corner at a time: the faces a new corner sees go, and new ones join it to their rim.
const Hull = struct {
    /// A hull of n corners has 2 n - 4 faces, all triangles.
    const most_faces: usize = 2 * most_corners - 4;

    /// A face, by its corners, seen counterclockwise from outside: `normal` points outward.
    const Face = struct {
        corners: [3]u8,
        normal: Wide,
        offset: f64,

        fn heightOf(face: *const Face, point: Wide) f64 {
            return dotWide(face.normal, point) - face.offset;
        }
    };

    corners: [most_corners]Wide = undefined,
    corner_count: u8 = 0,
    /// The faces lie in the first `slot_count` slots: a face that goes leaves its slot free for a new one.
    faces: [most_faces]Face = undefined,
    is_face: [most_faces]bool = @splat(false),
    slot_count: u8 = 0,
    /// Which corners a seen face joins, in its order: a rim is where only one of its two faces is seen.
    is_edge_seen: [most_corners][most_corners]bool = @splat(@splat(false)),

    /// What a new corner changed: the slots whose face went, and those that hold a new one.
    const Change = struct {
        went: [most_faces]bool = @splat(false),
        new_slots: [most_faces]u8 = undefined,
        new_count: u8 = 0,
    };

    fn putFace(hull: *Hull, corners: [3]u8) u8 {
        const first: Wide = hull.corners[corners[0]];
        const across: Wide = crossWide(hull.corners[corners[1]] - first, hull.corners[corners[2]] - first);
        const across_length: f64 = @sqrt(dotWide(across, across));
        const normal: Wide = across / @as(Wide, @splat(@max(across_length, 1.0e-40)));
        const slot: u8 = for (0..hull.slot_count) |i| {
            if (!hull.is_face[i]) {
                break @intCast(i);
            }
        } else hull.slot_count;
        hull.slot_count = @max(hull.slot_count, slot + 1);
        hull.faces[slot] = .{ .corners = corners, .normal = normal, .offset = dotWide(normal, first) };
        hull.is_face[slot] = true;
        return slot;
    }

    /// The tetrahedron of four corners that do not lie in one plane.
    fn init(corners: [4]Wide) Hull {
        var hull: Hull = .{ .corner_count = 4 };
        hull.corners[0..4].* = corners;
        const inside: Wide = (corners[0] + corners[1] + corners[2] + corners[3]) * @as(Wide, @splat(0.25));
        for ([4][3]u8{ .{ 0, 1, 2 }, .{ 0, 1, 3 }, .{ 0, 2, 3 }, .{ 1, 2, 3 } }) |side| {
            const slot: u8 = hull.putFace(side);
            const looks_inward: bool = hull.faces[slot].heightOf(inside) > 0.0;
            if (looks_inward) {
                hull.is_face[slot] = false;
                _ = hull.putFace(.{ side[0], side[2], side[1] });
            }
        }
        return hull;
    }

    /// Adds a corner. One that no face sees lies inside: it changes nothing.
    fn add(hull: *Hull, corner: Wide) Change {
        var change: Change = .{};
        var seen: [most_faces][3]u8 = undefined;
        var seen_count: usize = 0;
        for (hull.faces[0..hull.slot_count], 0..) |*face, slot| {
            const is_seen: bool = hull.is_face[slot] and face.heightOf(corner) > 0.0;
            if (is_seen) {
                hull.is_face[slot] = false;
                change.went[slot] = true;
                seen[seen_count] = face.corners;
                seen_count += 1;
            }
        }
        if (seen_count == 0) {
            return change;
        }
        const new_corner: u8 = hull.corner_count;
        hull.corners[new_corner] = corner;
        hull.corner_count += 1;
        hull.markEdges(seen[0..seen_count], true);
        for (seen[0..seen_count]) |corners| {
            for (edgesOf(corners)) |edge| {
                const is_on_the_rim: bool = !hull.is_edge_seen[edge[1]][edge[0]];
                if (is_on_the_rim) {
                    change.new_slots[change.new_count] = hull.putFace(.{ edge[0], edge[1], new_corner });
                    change.new_count += 1;
                }
            }
        }
        hull.markEdges(seen[0..seen_count], false);
        return change;
    }

    fn markEdges(hull: *Hull, faces: []const [3]u8, is_seen: bool) void {
        for (faces) |corners| {
            for (edgesOf(corners)) |edge| {
                hull.is_edge_seen[edge[0]][edge[1]] = is_seen;
            }
        }
    }

    fn edgesOf(corners: [3]u8) [3][2]u8 {
        return .{ .{ corners[0], corners[1] }, .{ corners[1], corners[2] }, .{ corners[2], corners[0] } };
    }

    fn volume(hull: *const Hull) f32 {
        const origin: Wide = hull.corners[0];
        var total: f64 = 0.0;
        for (hull.faces[0..hull.slot_count], hull.is_face[0..hull.slot_count]) |*face, is_face| {
            if (is_face) {
                const a: Wide = hull.corners[face.corners[0]] - origin;
                const b: Wide = hull.corners[face.corners[1]] - origin;
                const c: Wide = hull.corners[face.corners[2]] - origin;
                total += dotWide(a, crossWide(b, c)) / 6.0;
            }
        }
        return _f32(total);
    }
};

/// Where a hull around `points` starts: a point, the one farthest from it, the one farthest from their line, and the
/// one farthest from the plane of the three. Null when all of them lie in one plane.
const Start = struct {
    indices: [4]usize,
    /// How far apart the first two are: the size of the whole, or nearly.
    size: f32,

    fn find(points: []const Vec) ?Start {
        if (points.len < 4) {
            return null;
        }
        const origin: Vec = points[0];
        var indices = [4]usize{ 0, 0, 0, 0 };
        var farthest: f32 = 0.0;
        for (points, 0..) |point, i| {
            const away: f32 = length3(point - origin);
            if (away > farthest) {
                farthest = away;
                indices[1] = i;
            }
        }
        const size: f32 = farthest;
        const line: Vec = points[indices[1]] - origin;
        farthest = 0.0;
        for (points, 0..) |point, i| {
            const away: f32 = length3(cross(line, point - origin));
            if (away > farthest) {
                farthest = away;
                indices[2] = i;
            }
        }
        const plane_normal: Vec = cross(line, points[indices[2]] - origin);
        farthest = 0.0;
        for (points, 0..) |point, i| {
            const away: f32 = @abs(dot3(plane_normal, point - origin));
            if (away > farthest) {
                farthest = away;
                indices[3] = i;
            }
        }
        const is_flat: bool = farthest <= 1.0e-6 * size * size * size;
        return if (is_flat) null else .{ .indices = indices, .size = size };
    }
};

/// `point`, moved by up to a ten-thousandth of `size` along each axis, always the same way for the same `index`. Of
/// points moved so, no three lie on one line and no four in one plane, where a hull's faces would have no area.
fn nudged(point: Vec, index: usize, size: f32) Wide {
    var mixed: u32 = (_u32(index) +% 1) *% 0x9E37_79B9;
    var offset: [4]f64 = @splat(0.0);
    for (offset[0..3]) |*along_axis| {
        mixed ^= mixed >> 15;
        mixed *%= 0x85EB_CA6B;
        mixed ^= mixed >> 13;
        along_axis.* = _f64(mixed & 0xFFFF) / 32768.0 - 1.0;
    }
    return wide(point) + @as(Wide, offset) * @as(Wide, @splat(1.0e-4 * _f64(size)));
}

/// The volume of the smallest convex solid around `corners`, to a thousandth: 0 when they all lie in one plane.
pub fn hullVolume(corners: []const Vec) f32 {
    const start: Start = Start.find(corners) orelse return 0.0;
    var first: [4]Wide = undefined;
    for (start.indices, &first) |index, *corner| {
        corner.* = nudged(corners[index], index, start.size);
    }
    var hull: Hull = .init(first);
    for (corners, 0..) |corner, i| {
        const is_in_already: bool = indexOfScalar(usize, &start.indices, i) != null;
        if (!is_in_already) {
            _ = hull.add(nudged(corner, i, start.size));
        }
    }
    return hull.volume();
}

/// A point outside a growing hull, with the face it lies farthest above and how far.
const Outside = struct {
    index: u32,
    slot: u8 = 0,
    height: f64 = 0.0,
    point: Wide,

    fn lookAt(outside: *Outside, hull: *const Hull, slot: usize) void {
        const height: f64 = hull.faces[slot].heightOf(outside.point);
        if (hull.is_face[slot] and height > outside.height) {
            outside.height = height;
            outside.slot = @intCast(slot);
        }
    }

    fn lookAtAll(outside: *Outside, hull: *const Hull) void {
        outside.height = 0.0;
        for (0..hull.slot_count) |slot| {
            outside.lookAt(hull, slot);
        }
    }
};

/// The corners of a convex solid close around `points`: it grows by the point that lies farthest outside, until none
/// lies more than `tolerance` above a face or it has as many corners as one can have. No corners when all the points
/// lie in one plane.
pub fn closeCorners(
    gpa: Allocator,
    points: []const Vec,
    tolerance: f32,
) Allocator.Error!Corners {
    var corners: Corners = .{};
    const start: Start = Start.find(points) orelse return corners;
    var first: [4]Wide = undefined;
    for (start.indices, &first) |index, *corner| {
        corner.* = nudged(points[index], index, start.size);
        corners.add(points[index]);
    }
    var hull: Hull = .init(first);

    var outside: ArrayList(Outside) = .empty;
    defer outside.deinit(gpa);
    for (points, 0..) |point, i| {
        var candidate: Outside = .{ .index = _u32(i), .point = nudged(point, i, start.size) };
        candidate.lookAtAll(&hull);
        if (candidate.height > 0.0) {
            try outside.append(gpa, candidate);
        }
    }
    while (corners.count < most_corners) {
        var farthest: Outside = .{ .index = 0, .height = tolerance, .point = undefined };
        for (outside.items) |candidate| {
            if (candidate.height > farthest.height) {
                farthest = candidate;
            }
        }
        const is_close_enough: bool = farthest.height <= tolerance;
        if (is_close_enough) {
            break;
        }
        corners.add(points[farthest.index]);
        const change: Hull.Change = hull.add(farthest.point);
        // What the hull holds now is done with. Behind an index from the end on, a removal moves only what was seen.
        var i: usize = outside.items.len;
        while (i > 0) {
            i -= 1;
            const candidate: *Outside = &outside.items[i];
            if (change.went[candidate.slot]) {
                candidate.lookAtAll(&hull);
            } else {
                for (change.new_slots[0..change.new_count]) |slot| {
                    candidate.lookAt(&hull, slot);
                }
            }
            if (candidate.height <= 0.0) {
                _ = outside.swapRemove(i);
            }
        }
    }
    return corners;
}

/// A triangle of the solid's surface, by its corners.
pub const Triangle = [3]Vec;

/// A plane that cuts a piece in two: what is below `place` along `axis` is on one side. What lies within `tolerance` of
/// the plane is on both.
const Cut = struct { axis: u32, place: f32, tolerance: f32 = 0.0, volume_saved: f32 = 0.0 };

/// Where the side from `a` to `b` crosses the plane at `place`: the two lie on different sides of it.
fn crossing(a: Vec, b: Vec, axis: usize, place: f32) Vec {
    const from: [4]f32 = a;
    const to: [4]f32 = b;
    var point: [4]f32 = a + (b - a) * splat(clamp01((place - from[axis]) / (to[axis] - from[axis])));
    point[axis] = place;
    return point;
}

fn cornersOf(surface: []const Triangle) Corners {
    var extremes: Extremes = .{};
    for (surface) |triangle| {
        for (triangle) |corner| {
            extremes.show(corner);
        }
    }
    return extremes.corners();
}

/// How many slabs a piece is measured in along each axis: one more than the planes tried.
const slab_count: u32 = 12;
/// What lies within this share of a slab's width of a plane counts as in the plane.
const plane_tolerance: f32 = 1.0e-3;

/// Shows each slab, `width` wide from `lowest` on along `axis`, its share of a triangle: the corners inside it, and the
/// points where the triangle crosses its two sides. A corner in a plane goes to the side the triangle is on; a triangle
/// that lies in a plane goes to neither, for its neighbours have all its corners, the surface being closed.
fn showToSlabs(
    slabs: *[slab_count]Extremes,
    triangle: Triangle,
    axis: usize,
    lowest: f32,
    width: f32,
) void {
    var in_slabs: [3]f32 = undefined; // how many slabs lie below each corner
    for (triangle, &in_slabs) |corner, *slabs_below| {
        const place: [4]f32 = corner;
        slabs_below.* = (place[axis] - lowest) / width;
    }
    const from: f32 = @min(in_slabs[0], in_slabs[1], in_slabs[2]);
    const to: f32 = @max(in_slabs[0], in_slabs[1], in_slabs[2]);
    const first: f32 = @floor(from + plane_tolerance);
    const last: f32 = @min(@ceil(to - plane_tolerance), _f32(slab_count)) - 1.0;
    const lies_in_a_plane: bool = last < first;
    if (lies_in_a_plane) {
        return;
    }
    var slab_of: [3]u32 = undefined;
    for (triangle, in_slabs, &slab_of) |corner, slabs_below, *slab| {
        slab.* = @trunc(clamp(@floor(slabs_below), first, last));
        slabs[slab.*].show(corner);
    }
    for ([3][2]u8{ .{ 0, 1 }, .{ 1, 2 }, .{ 2, 0 } }) |side| {
        const lower: u32 = @min(slab_of[side[0]], slab_of[side[1]]);
        const upper: u32 = @max(slab_of[side[0]], slab_of[side[1]]);
        for (lower..upper) |slab| {
            const place: f32 = lowest + width * _f32(slab + 1);
            const point: Vec = crossing(triangle[side[0]], triangle[side[1]], axis, place);
            slabs[slab].show(point);
            slabs[slab + 1].show(point);
        }
    }
}

/// The plane that takes the most empty space away from a piece of `volume`.
fn bestCut(surface: []const Triangle, volume: f32) ?Cut {
    var low: Vec = splat(inf(f32));
    var high: Vec = splat(-inf(f32));
    for (surface) |triangle| {
        for (triangle) |corner| {
            low = @min(low, corner);
            high = @max(high, corner);
        }
    }
    const lowest: [4]f32 = low;
    const highest: [4]f32 = high;
    var best: ?Cut = null;
    for (0..3) |axis| {
        const width: f32 = (highest[axis] - lowest[axis]) / _f32(slab_count);
        if (width <= 1.0e-6) {
            continue;
        }
        var slabs: [slab_count]Extremes = @splat(.{});
        for (surface) |triangle| {
            showToSlabs(&slabs, triangle, axis, lowest[axis], width);
        }
        // From the top down: the volume of everything above each plane.
        var volume_above: [slab_count]f32 = @splat(0.0);
        var above: Extremes = .{};
        for (1..slab_count) |steps_down| {
            const slab: usize = slab_count - steps_down;
            above.merge(&slabs[slab]);
            volume_above[slab] = hullVolume(above.corners().slice());
        }
        // From the bottom up: the same below it.
        var below: Extremes = .{};
        for (1..slab_count) |slab| {
            below.merge(&slabs[slab - 1]);
            const volume_saved: f32 = volume - hullVolume(below.corners().slice()) - volume_above[slab];
            const is_better: bool = volume_saved > (if (best) |known| known.volume_saved else 0.0);
            if (is_better) {
                best = .{
                    .axis = _u32(axis),
                    .place = lowest[axis] + width * _f32(slab),
                    .tolerance = plane_tolerance * width,
                    .volume_saved = volume_saved,
                };
            }
        }
    }
    return best;
}

/// A piece while the solid is being cut: its share of the surface, cut off where the piece ends, and of the triangles
/// looked at.
const Piece = struct {
    surface: ArrayList(Triangle) = .empty,
    sample: ArrayList(Triangle) = .empty,
    volume: f32 = 0.0,
    /// The best way to cut it, or null when no cut saves anything.
    best_cut: ?Cut = null,

    fn deinit(piece: *Piece, gpa: Allocator) void {
        piece.surface.deinit(gpa);
        piece.sample.deinit(gpa);
    }

    /// Measures the piece, once its share is complete.
    fn measure(piece: *Piece) void {
        piece.volume = hullVolume(cornersOf(piece.sample.items).slice());
        piece.best_cut = bestCut(piece.sample.items, piece.volume);
    }
};

/// Shares `surface` out between the two sides of `cut`: a triangle that crosses it is cut in two, one that lies in it
/// is left out (`showToSlabs`).
fn split(
    gpa: Allocator,
    surface: []const Triangle,
    cut: Cut,
    out_below: *ArrayList(Triangle),
    out_above: *ArrayList(Triangle),
) Allocator.Error!void {
    for (surface) |triangle| {
        var heights: [3]f32 = undefined; // of the corners, above the plane
        for (triangle, &heights) |corner, *height| {
            const place: [4]f32 = corner;
            height.* = place[cut.axis] - cut.place;
        }
        const reaches_above: bool = @max(heights[0], heights[1], heights[2]) > cut.tolerance;
        const reaches_below: bool = @min(heights[0], heights[1], heights[2]) < -cut.tolerance;
        if (!reaches_above and !reaches_below) {
            continue;
        }
        if (!reaches_above) {
            try out_below.append(gpa, triangle);
            continue;
        }
        if (!reaches_below) {
            try out_above.append(gpa, triangle);
            continue;
        }
        const is_below = [3]bool{ heights[0] < 0.0, heights[1] < 0.0, heights[2] < 0.0 };
        // One corner is alone on its side: a triangle there, and four corners, two triangles, on the other.
        const is_alone_below: bool = std.mem.countScalar(bool, &is_below, true) == 1;
        const alone: usize = for (is_below, 0..) |corner_is_below, i| {
            if (corner_is_below == is_alone_below) {
                break i;
            }
        } else unreachable;
        const apex: Vec = triangle[alone];
        const next: Vec = triangle[(alone + 1) % 3];
        const last: Vec = triangle[(alone + 2) % 3];
        const to_next: Vec = crossing(apex, next, cut.axis, cut.place);
        const to_last: Vec = crossing(apex, last, cut.axis, cut.place);
        const side_of_one: *ArrayList(Triangle) = if (is_alone_below) out_below else out_above;
        const side_of_two: *ArrayList(Triangle) = if (is_alone_below) out_above else out_below;
        try side_of_one.append(gpa, .{ apex, to_next, to_last });
        try side_of_two.append(gpa, .{ to_next, next, last });
        try side_of_two.append(gpa, .{ to_next, last, to_last });
    }
}

/// A cut that saves less than this share of the solid's own hull is not worth a piece more.
const least_saving: f32 = 0.004;

/// The cuts are chosen by looking at this many triangles at the most, evenly taken.
const most_looked_at: usize = 8192;

/// Cuts the solid of the closed surface `surface` into at most `most_pieces` convex pieces, and returns the corners of
/// each. The surface pokes out of the pieces by no more than about `tolerance`.
pub fn cutIntoPieces(
    gpa: Allocator,
    surface: []const Triangle,
    most_pieces: usize,
    tolerance: f32,
) Allocator.Error![]Corners {
    var pieces: ArrayList(Piece) = .empty;
    defer {
        for (pieces.items) |*piece| {
            piece.deinit(gpa);
        }
        pieces.deinit(gpa);
    }
    try pieces.ensureTotalCapacity(gpa, @max(most_pieces, 1));
    pieces.appendAssumeCapacity(.{});
    try pieces.items[0].surface.appendSlice(gpa, surface);
    const stride: usize = (surface.len + most_looked_at - 1) / most_looked_at;
    var next: usize = 0;
    while (next < surface.len) : (next += stride) {
        try pieces.items[0].sample.append(gpa, surface[next]);
    }
    pieces.items[0].measure();
    const least_volume_saved: f32 = least_saving * pieces.items[0].volume;

    while (pieces.items.len < most_pieces) {
        var chosen: ?*Piece = null;
        var most_saved: f32 = least_volume_saved;
        for (pieces.items) |*piece| {
            const saved: f32 = if (piece.best_cut) |cut| cut.volume_saved else 0.0;
            if (saved > most_saved) {
                most_saved = saved;
                chosen = piece;
            }
        }
        const below: *Piece = chosen orelse break;
        var whole: Piece = below.*;
        defer whole.deinit(gpa);
        const cut: Cut = whole.best_cut.?;
        below.* = .{};
        const above: *Piece = pieces.addOneAssumeCapacity();
        above.* = .{};
        try split(gpa, whole.surface.items, cut, &below.surface, &above.surface);
        try split(gpa, whole.sample.items, cut, &below.sample, &above.sample);
        below.measure();
        above.measure();
    }

    var solids: ArrayList(Corners) = .empty;
    errdefer solids.deinit(gpa);
    for (pieces.items) |piece| {
        const corners: Corners = try closeCorners(gpa, @ptrCast(piece.surface.items), tolerance);
        if (corners.count > 0) {
            try solids.append(gpa, corners);
        }
    }
    return solids.toOwnedSlice(gpa);
}

// ---- Tests ----

const testing = std.testing;

test "convex pieces: the hull's volume, known by hand" {
    var cube: [9]Vec = undefined;
    for (cube[0..8], 0..) |*corner, i| {
        corner.* = vec(_f32(i & 1), _f32((i >> 1) & 1), _f32((i >> 2) & 1)) * splat(2.0);
    }
    cube[8] = vec(1.0, 0.5, 1.2); // inside: it changes nothing
    try testing.expectApproxEqRel(8.0, hullVolume(&cube), 1.0e-3);

    const pyramid = [_]Vec{ vec(0, 0, 0), vec(3, 0, 0), vec(3, 0, 3), vec(0, 0, 3), vec(1, 2, 1) };
    try testing.expectApproxEqRel(6.0, hullVolume(&pyramid), 1.0e-3);

    const flat = [_]Vec{ vec(0, 0, 0), vec(1, 0, 0), vec(1, 0, 1), vec(0, 0, 1), vec(0.5, 0, 0.5) };
    try testing.expectEqual(0.0, hullVolume(&flat));

    // Points on a ball of radius 1: a hull stays inside it, and 50 corners come within 15 % of its volume.
    var ball: Extremes = .{};
    var random: Random.DefaultPrng = .init(7);
    for (0..20_000) |_| {
        const r: Random = random.random();
        const point: Vec = vec(r.floatNorm(f32), r.floatNorm(f32), r.floatNorm(f32));
        ball.show(normalize3(point));
    }
    const ball_volume: f32 = 4.0 / 3.0 * pi;
    const measured: f32 = hullVolume(ball.corners().slice());
    try testing.expect(measured < ball_volume and measured > 0.85 * ball_volume);
}

/// The surface of the box from `low` to `high`.
fn appendBox(gpa: Allocator, surface: *ArrayList(Triangle), low: Vec, high: Vec) !void {
    const from: [4]f32 = low;
    const to: [4]f32 = high;
    for (0..3) |axis| {
        for ([2]f32{ from[axis], to[axis] }) |side| {
            const next: usize = (axis + 1) % 3;
            const last: usize = (axis + 2) % 3;
            var around: [4]Vec = undefined;
            for (&around, 0..) |*corner, i| {
                var place: [4]f32 = low;
                place[axis] = side;
                place[next] = if (i == 1 or i == 2) to[next] else from[next];
                place[last] = if (i == 2 or i == 3) to[last] else from[last];
                corner.* = place;
            }
            try surface.append(gpa, .{ around[0], around[1], around[2] });
            try surface.append(gpa, .{ around[0], around[2], around[3] });
        }
    }
}

test "convex pieces: a solid shaped like an L becomes two boxes, a box stays whole" {
    const gpa: Allocator = testing.allocator;
    var surface: ArrayList(Triangle) = .empty;
    defer surface.deinit(gpa);
    try appendBox(gpa, &surface, vec(0, 0, 0), vec(3, 1, 1));
    const box: []Corners = try cutIntoPieces(gpa, surface.items, 8, 0.01);
    defer gpa.free(box);
    try testing.expectEqual(1, box.len);
    try testing.expectApproxEqRel(3.0, hullVolume(box[0].slice()), 1.0e-3);

    // An upright on its left end makes it an L. The hull of the whole holds a wedge of 2 more than its 5.
    try appendBox(gpa, &surface, vec(0, 1, 0), vec(1, 3, 1));
    const pieces: []Corners = try cutIntoPieces(gpa, surface.items, 8, 0.01);
    defer gpa.free(pieces);
    try testing.expectEqual(2, pieces.len);
    var total: f32 = 0.0;
    for (pieces) |*piece| {
        total += hullVolume(piece.slice());
    }
    try testing.expectApproxEqRel(5.0, total, 1.0e-3);
}

test "convex pieces: a triangle that crosses a cut is shared out, and none of its surface is lost" {
    const gpa: Allocator = testing.allocator;
    const triangles = [_]Triangle{
        .{ vec(0, 0, 0), vec(4, 0, 0), vec(0, 3, 0) }, // one corner above x = 1, then two
        .{ vec(0, 0, 0), vec(4, 0, 0), vec(4, 3, 0) },
        .{ vec(2, 0, 0), vec(4, 0, 0), vec(2, 3, 0) }, // wholly above
        .{ vec(0, 0, 0), vec(0.5, 0, 0), vec(0, 3, 0) }, // wholly below
    };
    const areas_below = [_]f32{ 2.625, 0.375, 0.0, 0.75 };
    for (triangles, areas_below) |triangle, area_below| {
        var below: ArrayList(Triangle) = .empty;
        defer below.deinit(gpa);
        var above: ArrayList(Triangle) = .empty;
        defer above.deinit(gpa);
        try split(gpa, &.{triangle}, .{ .axis = 0, .place = 1.0 }, &below, &above);
        var area: [2]Vec = .{ splat(0.0), splat(0.0) };
        for ([2][]const Triangle{ below.items, above.items }, &area) |side, *side_area| {
            for (side) |part| {
                side_area.* += cross(part[1] - part[0], part[2] - part[0]) * splat(0.5);
            }
        }
        const whole: Vec = cross(triangle[1] - triangle[0], triangle[2] - triangle[0]) * splat(0.5);
        try testing.expectApproxEqAbs(area_below, area[0][2], 1.0e-5);
        try testing.expectApproxEqAbs(whole[2] - area_below, area[1][2], 1.0e-5);
    }
}

test "convex pieces: a hull grown close around points holds them all" {
    const gpa: Allocator = testing.allocator;
    // A drum: flat ends, whose outline 50 directions cannot follow, and a round side.
    var points: ArrayList(Vec) = .empty;
    defer points.deinit(gpa);
    for (0..200) |i| {
        const angle: f32 = _f32(i) * tau / 200.0;
        for (0..20) |ring| {
            const radius: f32 = _f32(ring + 1) / 20.0;
            try points.append(gpa, vec(radius * @cos(angle), 0.0, radius * @sin(angle)));
            try points.append(gpa, vec(radius * @cos(angle), 0.5, radius * @sin(angle)));
        }
    }
    const tolerance: f32 = 0.02;
    const corners: Corners = try closeCorners(gpa, points.items, tolerance);
    try testing.expect(corners.count < most_corners);
    // Within 4 % of the drum: what is missing lies between the polygon and the circle.
    const drum: f32 = pi * 0.5;
    const volume: f32 = hullVolume(corners.slice());
    try testing.expect(volume < drum and volume > 0.96 * drum);
    // No point lies farther outside than the tolerance says: seen by growing a hull of the corners once more.
    const start: Start = Start.find(corners.slice()).?;
    var first: [4]Wide = undefined;
    for (start.indices, &first) |index, *corner| {
        corner.* = nudged(corners.points[index], index, start.size);
    }
    var hull: Hull = .init(first);
    for (corners.slice(), 0..) |corner, i| {
        if (indexOfScalar(usize, &start.indices, i) == null) {
            _ = hull.add(nudged(corner, i, start.size));
        }
    }
    for (points.items) |point| {
        for (hull.faces[0..hull.slot_count], hull.is_face[0..hull.slot_count]) |*face, is_face| {
            try testing.expect(!is_face or face.heightOf(wide(point)) < tolerance + 0.002);
        }
    }
    // Points in one plane have no hull.
    const square = [_]Vec{ vec(0, 0, 0), vec(1, 0, 0), vec(1, 0, 1), vec(0, 0, 1) };
    const flat: Corners = try closeCorners(gpa, &square, tolerance);
    try testing.expectEqual(0, flat.count);
}
