//! flat_mesh_bake - packs models of flat, plainly colored triangles for a program, as a part of its build
//! (`Project.bakeFlatMeshes`).
//!
//!     flat_mesh_bake <out.pack> <model.glb>...
//!
//! Each .glb is one mesh of the pack, under its file's name. Of all that such a file can hold, only this is taken: the
//! triangles of every part, where the part's node puts them, and the base color of their material. The normals come
//! out of the triangles. A node without a mesh, which is an empty in Blender, becomes a named place of the model.
//! `src/flat_meshes.zig` says how the pack is laid out, and reads it.
//!
//! The model is turned from glTF's y up to z up, as Blender has it: x stays, z is up.
//!
//! A model that cannot be packed stops the build, with its file and the reason: a part without a color or with a
//! picture, a part that hangs on another, one that reaches farther than 2 m, too many triangles, or a name that is too
//! long.

const std = @import("std");
const codecs = @import("codecs");
const flat_meshes = @import("flat_meshes");
const zm = @import("zm");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const Io = std.Io;
const Vec = zm.Vec;
const clamp01 = zm.clamp01;
const dot3 = zm.dot3;
const eql = std.mem.eql;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const gltf = codecs.gltf;
const length3 = zm.length3;
const order = std.mem.order;
const pow = zm.pow;
const rotate = zm.rotate;
const sortSlice = std.mem.sort;
const testing_allocator = std.testing.allocator;
const vec = zm.vec;
const writeInt = std.mem.writeInt;

/// What one model may have at most.
const Limits = struct {
    triangles: usize = 4000,
    farthest_m: f32 = 1.99,
};

const Triangle = struct { corners: [3]u16, color: [3]u8 };
/// A named place of a model, in the steps of a vertex.
const Place = struct { name: []const u8, steps: [3]i16 };

fn stepsOf(place: Vec) [3]i16 {
    var steps: [3]i16 = undefined;
    const place_m: [4]f32 = place;
    for (&steps, place_m[0..3]) |*step, along_m| {
        step.* = @round(along_m / flat_meshes.unit_m);
    }
    return steps;
}

/// One model on its way from its file into the pack.
const Model = struct {
    name: []const u8,
    vertices: ArrayList([3]i16) = .empty,
    triangles: ArrayList(Triangle) = .empty,
    places: ArrayList(Place) = .empty,

    fn addTriangle(
        self: *Model,
        gpa: Allocator,
        places: [3]Vec,
        color: [3]u8,
    ) !void {
        var corners: [3]u16 = undefined;
        for (&corners, places) |*corner, place| {
            corner.* = try self.vertexAt(gpa, place);
        }
        // What has become a line or a point in the pack's steps is nothing to see.
        if (corners[0] == corners[1] or corners[1] == corners[2] or corners[2] == corners[0]) {
            return;
        }
        try self.triangles.append(gpa, .{ .corners = corners, .color = color });
    }

    /// The number of the vertex at a place. All corners that meet there share it.
    fn vertexAt(self: *Model, gpa: Allocator, place: Vec) !u16 {
        const steps: [3]i16 = stepsOf(place);
        for (self.vertices.items, 0..) |known, index| {
            if (eql(i16, &known, &steps)) {
                return @intCast(index);
            }
        }
        try self.vertices.append(gpa, steps);
        return @intCast(self.vertices.items.len - 1);
    }
};

/// The color of a material as a screen shows it. The file keeps it as light.
fn colorOf(material: gltf.Material) ![3]u8 {
    if (material.base_color_texture != null) {
        return error.ColoredByAPicture;
    }
    var color: [3]u8 = undefined;
    const factor: [4]f32 = material.base_color_factor;
    for (&color, factor[0..3]) |*part, light_of_part| {
        const light: f32 = clamp01(light_of_part);
        const shown: f32 = if (light <= 0.0031308) 12.92 * light else 1.055 * pow(light, 1.0 / 2.4) - 0.055;
        part.* = @round(255.0 * shown);
    }
    return color;
}

fn widened(comptime Small: type, gpa: Allocator, small: []const Small) ![]const u32 {
    const wide: []u32 = try gpa.alloc(u32, small.len);
    for (wide, small) |*to, from| {
        to.* = from;
    }
    return wide;
}

/// The corners of a part's triangles, three after three.
fn cornersOf(
    gpa: Allocator,
    document: gltf.Data,
    primitive: gltf.Primitive,
    vertex_count: usize,
) ![]const u32 {
    const triangles_mode: u32 = 4;
    if (primitive.mode != triangles_mode) {
        return error.NoListOfTriangles;
    }
    const indices: u32 = primitive.indices orelse {
        const in_order: []u32 = try gpa.alloc(u32, vertex_count);
        for (in_order, 0..) |*corner, index| {
            corner.* = @intCast(index);
        }
        return in_order;
    };
    const accessor: gltf.Accessor = document.accessors[indices];
    switch (accessor.component_type) {
        .u32 => return gltf.readAccessor(u32, gpa, document, accessor),
        .u16 => return widened(u16, gpa, try gltf.readAccessor(u16, gpa, document, accessor)),
        .u8 => return widened(u8, gpa, try gltf.readAccessor(u8, gpa, document, accessor)),
        else => return error.StrangeIndices,
    }
}

/// glTF has y up, and here z is: x stays.
fn withZUp(place: Vec) Vec {
    return vec(place[0], -place[2], place[1]);
}

/// Reads one .glb.
fn readModel(
    gpa: Allocator,
    name: []const u8,
    glb: []const u8,
    limits: Limits,
) !Model {
    const document: gltf.Data = try gltf.parse(gpa, glb);
    var model: Model = .{ .name = name };
    for (document.nodes) |node| {
        if (node.children.len > 0 or node.matrix != null) {
            return error.PartHangsOnAnother;
        }
        const mesh: u32 = node.mesh orelse {
            const place: Vec = withZUp(node.translation);
            if (@reduce(.Max, @abs(place)) > limits.farthest_m) {
                return error.ReachesTooFar;
            }
            const place_name: []const u8 = node.name orelse return error.PlaceWithoutName;
            try model.places.append(gpa, .{ .name = place_name, .steps = stepsOf(place) });
            continue;
        };
        for (document.meshes[mesh].primitives) |primitive| {
            const material: u32 = primitive.material orelse return error.PartWithoutColor;
            const color: [3]u8 = try colorOf(document.materials[material]);
            const positions: gltf.Accessor =
                document.accessors[primitive.attributes.get("POSITION") orelse return error.PartWithoutPlaces];
            const numbers: []const f32 = try gltf.readAccessor(f32, gpa, document, positions);
            const corners: []const u32 = try cornersOf(gpa, document, primitive, positions.count);
            var first: usize = 0;
            while (first + 3 <= corners.len) : (first += 3) {
                var places: [3]Vec = undefined;
                for (&places, corners[first..][0..3]) |*place, corner| {
                    const in_part: Vec = vec(numbers[3 * corner], numbers[3 * corner + 1], numbers[3 * corner + 2]);
                    place.* = withZUp(rotate(node.rotation, in_part * node.scale) + node.translation);
                    const reaches_m: f32 = @reduce(.Max, @abs(place.*));
                    if (reaches_m > limits.farthest_m) {
                        return error.ReachesTooFar;
                    }
                }
                try model.addTriangle(gpa, places, color);
            }
        }
    }
    if (model.triangles.items.len == 0) {
        return error.NoTriangles;
    }
    if (model.triangles.items.len > limits.triangles) {
        return error.TooManyTriangles;
    }
    return model;
}

/// Triangles of one color come together, and otherwise stay in their order.
fn hasEarlierColor(_: void, a: Triangle, b: Triangle) bool {
    return order(u8, &a.color, &b.color) == .lt;
}

fn appendInt(
    gpa: Allocator,
    out: *ArrayList(u8),
    comptime Int: type,
    value: Int,
) !void {
    var bytes: [@sizeOf(Int)]u8 = undefined;
    writeInt(Int, &bytes, value, .little);
    try out.appendSlice(gpa, &bytes);
}

fn appendName(gpa: Allocator, out: *ArrayList(u8), name: []const u8) !void {
    if (name.len > flat_meshes.name_room) {
        return error.NameTooLong;
    }
    var padded: [flat_meshes.name_room]u8 = @splat(0);
    @memcpy(padded[0..name.len], name);
    try out.appendSlice(gpa, &padded);
}

/// The pack of all models. The caller owns the bytes; what else is made here lives as long as `arena`.
fn packModels(gpa: Allocator, arena: Allocator, models: []const Model) ![]u8 {
    var rows: ArrayList(u8) = .empty;
    var batches: ArrayList(u8) = .empty;
    var vertices: ArrayList(u8) = .empty;
    var corners: ArrayList(u8) = .empty;
    var places: ArrayList(u8) = .empty;
    var batch_count: u32 = 0;
    var vertex_count: u32 = 0;
    var triangle_count: u32 = 0;
    var place_count: u32 = 0;
    for (models) |*model| {
        const triangles: []Triangle = try arena.dupe(Triangle, model.triangles.items);
        sortSlice(Triangle, triangles, {}, hasEarlierColor);
        const first_batch: u32 = batch_count;
        var first: usize = 0;
        while (first < triangles.len) {
            var end: usize = first + 1;
            while (end < triangles.len and end - first < flat_meshes.batch_triangles) : (end += 1) {
                if (!eql(u8, &triangles[end].color, &triangles[first].color)) {
                    break;
                }
            }
            try batches.appendSlice(arena, &triangles[first].color);
            try batches.append(arena, @intCast(end - first));
            batch_count += 1;
            first = end;
        }

        try appendName(arena, &rows, model.name);
        const model_vertices: u32 = @intCast(model.vertices.items.len);
        const model_triangles: u32 = @intCast(triangles.len);
        const model_places: u32 = @intCast(model.places.items.len);
        for ([_]u32{ first_batch, batch_count - first_batch }) |number| {
            try appendInt(arena, &rows, u32, number);
        }
        for ([_]u32{ vertex_count, model_vertices, triangle_count, model_triangles }) |number| {
            try appendInt(arena, &rows, u32, number);
        }
        for ([_]u32{ place_count, model_places }) |number| {
            try appendInt(arena, &rows, u32, number);
        }
        for (model.vertices.items) |vertex| {
            for (vertex) |along| {
                try appendInt(arena, &vertices, i16, along);
            }
        }
        for (triangles) |triangle| {
            for (triangle.corners) |corner| {
                try appendInt(arena, &corners, u16, corner);
            }
        }
        for (model.places.items) |place| {
            try appendName(arena, &places, place.name);
            for (place.steps) |along| {
                try appendInt(arena, &places, i16, along);
            }
        }
        place_count += model_places;
        vertex_count += model_vertices;
        triangle_count += model_triangles;
    }

    var out: ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for ([_]u32{ @intCast(models.len), batch_count, vertex_count, triangle_count, place_count }) |number| {
        try appendInt(gpa, &out, u32, number);
    }
    for ([_][]const u8{ rows.items, batches.items, vertices.items, corners.items, places.items }) |part| {
        try out.appendSlice(gpa, part);
    }
    return out.toOwnedSlice(gpa);
}

pub fn main(init: std.process.Init) !void {
    var arena_state: ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const args: []const [:0]const u8 = try init.minimal.args.toSlice(arena);
    if (args.len < 3) {
        std.log.err("flat_mesh_bake <out.pack> <model.glb>...", .{});
        return error.NothingToBake;
    }
    const folder: Io.Dir = .cwd();
    var models: ArrayList(Model) = .empty;
    for (args[2..]) |path| {
        const glb: []u8 = try folder.readFileAlloc(init.io, path, arena, .unlimited);
        const model: Model = readModel(arena, std.fs.path.stem(path), glb, .{}) catch |err| {
            std.log.err("{s}: {s}", .{ path, @errorName(err) });
            return err;
        };
        try models.append(arena, model);
    }
    const packed_models: []u8 = try packModels(arena, arena, models.items);
    try folder.writeFile(init.io, .{ .sub_path = args[1], .data = packed_models });
}

/// A pyramid of six triangles whose foot is a square, two of them of another color. For the test.
fn pyramid(gpa: Allocator, name: []const u8, high_m: f32) !Model {
    var model: Model = .{ .name = name };
    const top: Vec = vec(0.0, 0.0, high_m);
    const foot = [4]Vec{ vec(-1.0, -1.0, 0.0), vec(1.0, -1.0, 0.0), vec(1.0, 1.0, 0.0), vec(-1.0, 1.0, 0.0) };
    for (foot, 0..) |corner, side| {
        const color: [3]u8 = if (side % 2 == 0) .{ 255, 0, 0 } else .{ 0, 0, 255 };
        try model.addTriangle(gpa, .{ corner, foot[(side + 1) % 4], top }, color);
    }
    try model.addTriangle(gpa, .{ foot[0], foot[2], foot[1] }, .{ 255, 0, 0 });
    try model.addTriangle(gpa, .{ foot[0], foot[3], foot[2] }, .{ 255, 0, 0 });
    return model;
}

test "what is packed is read again: names, colors, corners, named places, and normals that look outward" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var models = [_]Model{ try pyramid(arena, "low", 0.5), try pyramid(arena, "high", 1.5) };
    try models[0].places.append(arena, .{ .name = "grip", .steps = stepsOf(vec(0.0, 0.0, 0.1)) });
    try models[1].places.append(arena, .{ .name = "grip", .steps = stepsOf(vec(0.25, -0.5, 0.0)) });
    const bytes: []u8 = try packModels(testing_allocator, arena, &models);
    defer testing_allocator.free(bytes);

    const pack: flat_meshes.Pack = .{ .bytes = bytes };
    try expectEqual(2, pack.meshCount());
    try expectEqual(null, pack.named("lo"));
    const high: flat_meshes.FlatMesh = pack.named("high").?;
    try expectEqual(5, high.vertex_count);
    try expectEqual(6, high.triangle_count);
    try expectEqual(2, high.batch_count);
    try expectEqual(vec(0.25, -0.5, 0.0), high.placeOf("grip").?);
    try expectEqual(null, high.placeOf("edge"));
    try expectEqual([3]f32{ 0.0, 0.0, 1.0 }, high.batch(0).color);
    try expectEqual(2, high.batch(0).triangle_count);
    try expectEqual([3]f32{ 1.0, 0.0, 0.0 }, high.batch(1).color);

    const rows: []Vec = try pack.trianglesForGpu(testing_allocator);
    defer testing_allocator.free(rows);
    try expectEqual(4 * flat_meshes.batch_vertices, rows.len);
    const inside: Vec = vec(0.0, 0.0, 0.3);
    var highest_m: f32 = 0.0;
    for (0..high.batch_count) |batch| {
        const batch_rows: []const Vec =
            rows[(high.first_batch + batch) * flat_meshes.batch_vertices ..][0..flat_meshes.batch_vertices];
        for (0..flat_meshes.batch_triangles) |triangle| {
            const corners: *const [3]Vec = batch_rows[3 * triangle ..][0..3];
            const normal: Vec = vec(corners[0][3], corners[1][3], corners[2][3]);
            if (triangle >= high.batch(batch).triangle_count) {
                try expectEqual(0.0, length3(corners[1] - corners[0]));
                continue;
            }
            try expectApproxEqAbs(1.0, length3(normal), 1.0e-4);
            try expect(dot3(normal, corners[0] - inside) > 0.0);
            highest_m = @max(highest_m, corners[2][2]);
        }
    }
    try expectApproxEqAbs(1.5, highest_m, 1.0e-4);
}
