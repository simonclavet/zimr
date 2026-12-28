//! flat_meshes.zig - Small meshes of flat triangles, each in one plain color, many of them in one pack. The look of
//! folded paper or of a chipped stone: no pictures, no smooth shading, and little to load.
//!
//! `tools/flat_mesh_bake.zig` makes a pack out of .glb files while a project builds. `Project.bakeFlatMeshes` gives a
//! program that pack under a name, and this file as `flat_meshes`:
//!
//!     const flat_meshes = @import("flat_meshes");
//!     const tools: flat_meshes.Pack = .{ .bytes = @embedFile("tool_meshes") };
//!     const axe: flat_meshes.FlatMesh = comptime tools.named("axe").?;
//!
//! THE BATCH. The triangles of a mesh come in batches of at most `batch_triangles`, all of one color. A renderer that
//! draws instances of 36 vertices, as one that draws boxes does, draws a batch as one such instance: the instance says
//! where the mesh is, how it is turned and its color, and the vertex shader reads the triangles from a buffer
//! (`trianglesForGpu`). So meshes and boxes go through one pipeline and one draw.
//!
//! PLACES. A mesh can name places in it that nobody sees: where a hand closes around it, where it cuts, where a rope
//! is tied. In Blender each is an empty with that name. `placeOf` gives one in the axes of the mesh:
//!
//!     const grip: zm.Vec = comptime axe.placeOf("grip").?;
//!
//! THE PACK, little endian, without gaps:
//!
//!     5 x u32            how many meshes, batches, vertices, triangles, places there are in all
//!     each mesh          its name in 24 bytes, zeros behind it, then 8 x u32: its first batch and how many it has,
//!                        its first vertex and how many, its first triangle and how many, its first place and how many
//!     each batch         its color in 3 bytes as a screen shows it, and how many triangles it has
//!     each vertex        3 x i16, in steps of `unit_m`
//!     each triangle      3 x u16, the numbers of its corners within its mesh, counterclockwise from outside
//!     each place         its name in 24 bytes, zeros behind it, then 3 x i16 as a vertex has them
//!
//! A mesh of 500 triangles takes some 5 KB of that. Nothing here allocates but `trianglesForGpu`. The tests are in
//! `tools/flat_mesh_bake.zig`, which can make a pack to read.

const std = @import("std");
const zm = @import("zm");

const Allocator = std.mem.Allocator;
const Vec = zm.Vec;
const _f32 = zm._f32;
const cross = zm.cross;
const eql = std.mem.eql;
const normalize3 = zm.normalize3;
const readInt = std.mem.readInt;
const sliceTo = std.mem.sliceTo;
const splat = zm.splat;
const vec = zm.vec;

/// One step of a packed place, in meters. 16 bits reach 2 m to each side with it.
pub const unit_m: f32 = 1.0 / 16384.0;
/// The two halves of six quads: what one box takes.
pub const batch_triangles: usize = 12;
pub const batch_vertices: usize = 3 * batch_triangles;
pub const name_room: usize = 24;

const head_bytes: usize = 20;
const mesh_bytes: usize = name_room + 32;
const batch_bytes: usize = 4;
const vertex_bytes: usize = 6;
const triangle_bytes: usize = 6;
const place_bytes: usize = name_room + vertex_bytes;

/// Up to `batch_triangles` triangles of one color.
pub const Batch = struct {
    /// As a screen shows it (sRGB), from 0 to 1.
    color: [3]f32,
    triangle_count: usize,
};

fn vertexFrom(bytes: *const [vertex_bytes]u8) Vec {
    const x: f32 = _f32(readInt(i16, bytes[0..2], .little));
    const y: f32 = _f32(readInt(i16, bytes[2..4], .little));
    const z: f32 = _f32(readInt(i16, bytes[4..6], .little));
    return vec(x, y, z) * splat(unit_m);
}

/// One mesh of a pack. It points into the pack and owns nothing.
pub const FlatMesh = struct {
    name: []const u8,
    /// The number of its first batch among those of the whole pack, which is also its place in `trianglesForGpu`.
    first_batch: u32,
    batch_count: u32,
    vertex_count: u32,
    triangle_count: u32,
    batches: []const u8,
    vertices: []const u8,
    triangles: []const u8,
    places: []const u8,

    pub fn batch(self: FlatMesh, index: usize) Batch {
        const bytes: *const [batch_bytes]u8 = self.batches[batch_bytes * index ..][0..batch_bytes];
        return .{
            .color = .{ _f32(bytes[0]) / 255.0, _f32(bytes[1]) / 255.0, _f32(bytes[2]) / 255.0 },
            .triangle_count = bytes[3],
        };
    }

    pub fn vertex(self: FlatMesh, index: usize) Vec {
        return vertexFrom(self.vertices[vertex_bytes * index ..][0..vertex_bytes]);
    }

    /// The place that has this name in the mesh, or null where the mesh has none.
    pub fn placeOf(self: FlatMesh, name: []const u8) ?Vec {
        var at: usize = 0;
        while (at < self.places.len) : (at += place_bytes) {
            if (eql(u8, sliceTo(self.places[at..][0..name_room], 0), name)) {
                return vertexFrom(self.places[at + name_room ..][0..vertex_bytes]);
            }
        }
        return null;
    }

    /// The three corners of a triangle of this mesh.
    pub fn corners(self: FlatMesh, triangle: usize) [3]Vec {
        const bytes: *const [triangle_bytes]u8 = self.triangles[triangle_bytes * triangle ..][0..triangle_bytes];
        return .{
            self.vertex(readInt(u16, bytes[0..2], .little)),
            self.vertex(readInt(u16, bytes[2..4], .little)),
            self.vertex(readInt(u16, bytes[4..6], .little)),
        };
    }
};

fn vec4Of(place: Vec, w: f32) Vec {
    return .{ place[0], place[1], place[2], w };
}

/// The bytes of a pack, as the functions below read them.
pub const Pack = struct {
    bytes: []const u8,

    fn number(self: Pack, at: usize) u32 {
        return readInt(u32, self.bytes[at..][0..4], .little);
    }

    pub fn meshCount(self: Pack) usize {
        return self.number(0);
    }

    pub fn batchCount(self: Pack) usize {
        return self.number(4);
    }

    pub fn mesh(self: Pack, index: usize) FlatMesh {
        const batches_at: usize = head_bytes + self.meshCount() * mesh_bytes;
        const vertices_at: usize = batches_at + self.batchCount() * batch_bytes;
        const triangles_at: usize = vertices_at + self.number(8) * vertex_bytes;
        const places_at: usize = triangles_at + self.number(12) * triangle_bytes;
        const row: usize = head_bytes + index * mesh_bytes;
        const numbers: usize = row + name_room;
        const first_batch: u32 = self.number(numbers);
        const batch_count: u32 = self.number(numbers + 4);
        const first_vertex: usize = self.number(numbers + 8);
        const vertex_count: u32 = self.number(numbers + 12);
        const first_triangle: usize = self.number(numbers + 16);
        const triangle_count: u32 = self.number(numbers + 20);
        const first_place: usize = self.number(numbers + 24);
        const place_count: u32 = self.number(numbers + 28);
        return .{
            .name = sliceTo(self.bytes[row..][0..name_room], 0),
            .first_batch = first_batch,
            .batch_count = batch_count,
            .vertex_count = vertex_count,
            .triangle_count = triangle_count,
            .batches = self.bytes[batches_at + first_batch * batch_bytes ..][0 .. batch_count * batch_bytes],
            .vertices = self.bytes[vertices_at + first_vertex * vertex_bytes ..][0 .. vertex_count * vertex_bytes],
            .triangles = self.bytes[triangles_at + first_triangle * triangle_bytes ..][0 .. triangle_count *
                triangle_bytes],
            .places = self.bytes[places_at + first_place * place_bytes ..][0 .. place_count * place_bytes],
        };
    }

    pub fn named(self: Pack, name: []const u8) ?FlatMesh {
        for (0..self.meshCount()) |index| {
            const found: FlatMesh = self.mesh(index);
            if (eql(u8, found.name, name)) {
                return found;
            }
        }
        return null;
    }

    /// All triangles of the pack for a storage buffer: `batch_vertices` rows for each batch, so that a batch's number
    /// says where its rows begin. A row is a corner's place, and in w one part of the triangle's normal: x with the
    /// first corner, y with the second, z with the third. What a batch does not fill are triangles without a size,
    /// which the graphics card drops. The caller owns the rows.
    pub fn trianglesForGpu(self: Pack, gpa: Allocator) Allocator.Error![]Vec {
        const rows: []Vec = try gpa.alloc(Vec, self.batchCount() * batch_vertices);
        @memset(rows, splat(0.0));
        for (0..self.meshCount()) |mesh_index| {
            const flat_mesh: FlatMesh = self.mesh(mesh_index);
            var triangle: usize = 0;
            for (0..flat_mesh.batch_count) |batch_index| {
                const first_row: usize = (flat_mesh.first_batch + batch_index) * batch_vertices;
                for (0..flat_mesh.batch(batch_index).triangle_count) |in_batch| {
                    const places: [3]Vec = flat_mesh.corners(triangle);
                    const normal: [4]f32 = normalize3(cross(places[1] - places[0], places[2] - places[0]));
                    for (places, 0..) |place, corner| {
                        rows[first_row + 3 * in_batch + corner] = vec4Of(place, normal[corner]);
                    }
                    triangle += 1;
                }
            }
        }
        return rows;
    }
};
