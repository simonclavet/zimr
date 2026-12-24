//! A SCENE OF TWO LEVELS: a few meshes, each with a tree of its own (a BLAS), placed in the world by instances, and one
//! small tree over the instances (the TLAS). A mesh is stored once however often it is placed, and what moves costs the
//! small tree alone. The garden and the box of toys are made of it.
//!
//! Every tree is kept in both of its forms, two children a node and eight: a key switches between them.
const std = @import("std");
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const z = @import("zimr");
const zm = @import("zm");
const bvh = z.bvtree;
const Vec = zm.Vec;
const _u32 = zm._u32;
const _f32 = zm._f32;
const vec4 = zm.vec4;

/// The 32-bit words of one packed node.
pub fn nodeWords(format: bvh.NodeFormat) u32 {
    return switch (format) {
        .bvh2 => bvh.bvh2_node_words,
        .qbvh8 => bvh.qbvh8_node_words,
    };
}

/// A tree for every mesh.
fn buildTrees(
    comptime Tree: type,
    comptime buildTree: fn (Allocator, []const bvh.Triangle, bvh.BuildConfig) Allocator.Error!Tree,
    gpa: Allocator,
    meshes: []const []const bvh.Triangle,
    config: bvh.BuildConfig,
) Allocator.Error![]Tree {
    const trees: []Tree = try gpa.alloc(Tree, meshes.len);
    var built_count: usize = 0;
    errdefer {
        for (trees[0..built_count]) |*tree| {
            tree.deinit(gpa);
        }
        gpa.free(trees);
    }
    for (meshes, trees) |mesh, *tree| {
        tree.* = try buildTree(gpa, mesh, config);
        built_count += 1;
    }
    return trees;
}

fn freeTrees(comptime Tree: type, gpa: Allocator, trees: []Tree) void {
    for (trees) |*tree| {
        tree.deinit(gpa);
    }
    gpa.free(trees);
}

pub const TwoLevelScene = struct {
    blas2: []bvh.Bvh2,
    blas8: []bvh.Qbvh8,
    tlas2: bvh.TlasBvh2,
    tlas8: bvh.TlasQbvh8,
    /// Where the meshes stand. Whoever moves one calls `refit` after.
    instances: []bvh.Instance,
    refit_scratch: []bvh.Bounds3,

    /// Where each mesh's tree begins among the nodes that `pack` packed last.
    blas_roots: []u32,
    /// The TLAS's nodes and the instances as `pack`, `packTop` and `packInstances` leave them, ready for the GPU.
    top_nodes: []u32,
    packed_instances: []Vec,

    /// The triangles stored, and the triangles seen: those of a mesh, once for each of its instances.
    stored_triangles: u32,
    seen_triangles: u32,

    pub fn init(
        gpa: Allocator,
        meshes: []const []const bvh.Triangle,
        placed: []const bvh.Instance,
        config: bvh.BuildConfig,
    ) Allocator.Error!TwoLevelScene {
        const blas2: []bvh.Bvh2 = try buildTrees(bvh.Bvh2, bvh.buildBvh2, gpa, meshes, config);
        errdefer freeTrees(bvh.Bvh2, gpa, blas2);
        const blas8: []bvh.Qbvh8 = try buildTrees(bvh.Qbvh8, bvh.buildQbvh8, gpa, meshes, config);
        errdefer freeTrees(bvh.Qbvh8, gpa, blas8);
        var tlas2: bvh.TlasBvh2 = try bvh.buildTlasBvh2(gpa, blas2, placed, config);
        errdefer tlas2.deinit(gpa);
        var tlas8: bvh.TlasQbvh8 = try bvh.buildTlasQbvh8(gpa, blas8, placed, config);
        errdefer tlas8.deinit(gpa);

        const instances: []bvh.Instance = try gpa.dupe(bvh.Instance, placed);
        errdefer gpa.free(instances);
        const refit_scratch: []bvh.Bounds3 = try gpa.alloc(bvh.Bounds3, tlas8.nodes.len);
        errdefer gpa.free(refit_scratch);
        const blas_roots: []u32 = try gpa.alloc(u32, meshes.len);
        errdefer gpa.free(blas_roots);
        const most_top_words: usize = @max(
            tlas2.nodes.len * bvh.bvh2_node_words,
            tlas8.nodes.len * bvh.qbvh8_node_words,
        );
        const top_nodes: []u32 = try gpa.alloc(u32, most_top_words);
        errdefer gpa.free(top_nodes);
        const packed_instances: []Vec = try gpa.alloc(Vec, placed.len * bvh.instance_vec4s);

        var stored: usize = 0;
        for (meshes) |mesh| {
            stored += mesh.len;
        }
        var seen: usize = 0;
        for (placed) |instance| {
            seen += meshes[instance.blas_index].len;
        }
        return .{
            .blas2 = blas2,
            .blas8 = blas8,
            .tlas2 = tlas2,
            .tlas8 = tlas8,
            .instances = instances,
            .refit_scratch = refit_scratch,
            .blas_roots = blas_roots,
            .top_nodes = top_nodes,
            .packed_instances = packed_instances,
            .stored_triangles = _u32(stored),
            .seen_triangles = _u32(seen),
        };
    }

    pub fn deinit(scene: *TwoLevelScene, gpa: Allocator) void {
        freeTrees(bvh.Bvh2, gpa, scene.blas2);
        freeTrees(bvh.Qbvh8, gpa, scene.blas8);
        scene.tlas2.deinit(gpa);
        scene.tlas8.deinit(gpa);
        gpa.free(scene.instances);
        gpa.free(scene.refit_scratch);
        gpa.free(scene.blas_roots);
        gpa.free(scene.top_nodes);
        gpa.free(scene.packed_instances);
        scene.* = undefined;
    }

    /// How many nodes, triangles and instances the scene has in one of its two forms.
    pub fn layout(scene: *const TwoLevelScene, format: bvh.NodeFormat) bvh.TwoLevelGpuLayout {
        return switch (format) {
            .bvh2 => bvh.measureTwoLevelBvh2Layout(&scene.tlas2, scene.blas2),
            .qbvh8 => bvh.measureTwoLevelQbvh8Layout(&scene.tlas8, scene.blas8),
        };
    }

    /// What the panel shows of a form: every node of both levels, and the depth and cost of the TLAS.
    pub fn stats(scene: *const TwoLevelScene, format: bvh.NodeFormat) bvh.BuildStats {
        const size: bvh.TwoLevelGpuLayout = scene.layout(format);
        const top: bvh.BuildStats = switch (format) {
            .bvh2 => scene.tlas2.stats,
            .qbvh8 => scene.tlas8.stats,
        };
        return .{
            .node_count = _u32(size.total_nodes),
            .bvh_bytes = size.total_nodes * nodeWords(format) * 4 + size.instance_count * bvh.instance_vec4s * 16,
            .max_depth = top.max_depth,
            .sah_cost = top.sah_cost,
            .duplication_factor = 1.0,
        };
    }

    /// Packs the whole scene in one of its forms, into arrays as long as `layout` says, and its instances into
    /// `packed_instances`.
    pub fn pack(
        scene: *TwoLevelScene,
        format: bvh.NodeFormat,
        out_nodes: []u32,
        out_vertices: []u32,
        out_meta: []u32,
    ) void {
        switch (format) {
            .bvh2 => bvh.packTwoLevelBvh2Gpu(
                &scene.tlas2,
                scene.blas2,
                out_nodes,
                out_vertices,
                out_meta,
                scene.packed_instances,
                scene.blas_roots,
            ),
            .qbvh8 => bvh.packTwoLevelQbvh8Gpu(
                &scene.tlas8,
                scene.blas8,
                out_nodes,
                out_vertices,
                out_meta,
                scene.packed_instances,
                scene.blas_roots,
            ),
        }
    }

    /// Fits the TLAS, in both forms, to where the instances stand now.
    pub fn refit(scene: *TwoLevelScene) void {
        bvh.refitTlasBvh2(&scene.tlas2, scene.blas2, scene.instances);
        bvh.refitTlasQbvh8(&scene.tlas8, scene.blas8, scene.instances, scene.refit_scratch);
    }

    /// Packs the TLAS alone, with the instances (`packed_instances`), in the form that `pack` packed last. Its nodes
    /// are the first of the scene's.
    pub fn packTop(scene: *TwoLevelScene, format: bvh.NodeFormat) []const u32 {
        switch (format) {
            .bvh2 => {
                const nodes: []u32 = scene.top_nodes[0 .. scene.tlas2.nodes.len * bvh.bvh2_node_words];
                bvh.packTlasUpdateBvh2Gpu(&scene.tlas2, scene.blas_roots, nodes, scene.packed_instances);
                return nodes;
            },
            .qbvh8 => {
                const nodes: []u32 = scene.top_nodes[0 .. scene.tlas8.nodes.len * bvh.qbvh8_node_words];
                bvh.packTlasUpdateQbvh8Gpu(&scene.tlas8, scene.blas_roots, nodes, scene.packed_instances);
                return nodes;
            },
        }
    }

    /// Packs the instances alone, where they stand now: the GPU then fits the TLAS to them itself.
    pub fn packInstances(scene: *TwoLevelScene, format: bvh.NodeFormat) []const Vec {
        const instances: []const bvh.Instance = scene.instances;
        const roots: []const u32 = scene.blas_roots;
        switch (format) {
            .bvh2 => bvh.packTlasInstancesUpdateBvh2Gpu(&scene.tlas2, instances, roots, scene.packed_instances),
            .qbvh8 => bvh.packTlasInstancesUpdateQbvh8Gpu(&scene.tlas8, instances, roots, scene.packed_instances),
        }
        return scene.packed_instances;
    }

    /// What a ray from `origin` meets first.
    pub fn firstHit(scene: *const TwoLevelScene, origin: Vec, direction: Vec) ?bvh.Hit {
        const ray: bvh.TraceRay = .{ .origin = origin, .dir = direction };
        const every_instance: u32 = 0xFF;
        return bvh.traceTwoLevelQbvh8(
            .closest,
            .robust_pluecker,
            .none,
            &scene.tlas8,
            scene.blas8,
            ray,
            every_instance,
            null,
        );
    }
};

// ---- Tests ----

const testing = std.testing;
const vec = zm.vec;
const splat = zm.splat;

fn movedTo(place: Vec) bvh.Affine3 {
    return .{
        .row0 = vec4(1.0, 0.0, 0.0, place[0]),
        .row1 = vec4(0.0, 1.0, 0.0, place[1]),
        .row2 = vec4(0.0, 0.0, 1.0, place[2]),
    };
}

/// Three balls of one mesh in a row along x, on a plate of another.
fn buildRow(gpa: Allocator) !TwoLevelScene {
    var ball: ArrayList(bvh.Triangle) = .empty;
    defer ball.deinit(gpa);
    try bvh.appendUvSphere(gpa, &ball, splat(0.0), 0.4, 12, 8, 1);
    const plate: []bvh.Triangle = try bvh.buildGroundPlatformMesh(gpa, 4.0, 0);
    defer gpa.free(plate);
    var placed: [4]bvh.Instance = undefined;
    placed[0] = bvh.Instance.init(.identity, 0, 0, 0, bvh.default_instance_mask);
    for (placed[1..], 1..) |*instance, number| {
        const place: Vec = vec(2.0 * _f32(number) - 4.0, 1.0, 0.0);
        instance.* = bvh.Instance.init(movedTo(place), 1, _u32(number), 0, bvh.default_instance_mask);
    }
    return TwoLevelScene.init(gpa, &.{ plate, ball.items }, &placed, .{});
}

test "two levels: a mesh is stored once, and the first thing a ray meets is named" {
    const gpa: Allocator = testing.allocator;
    var scene: TwoLevelScene = try buildRow(gpa);
    defer scene.deinit(gpa);
    const ball_triangles: usize = scene.blas8[1].prims.len;
    const plate_triangles: usize = scene.blas8[0].prims.len;
    try testing.expectEqual(plate_triangles + ball_triangles, scene.stored_triangles);
    try testing.expectEqual(plate_triangles + 3 * ball_triangles, scene.seen_triangles);

    // From above, onto the second ball: it stands at x = 0, its top at 1.4.
    const down: Vec = vec(0.0, -1.0, 0.0);
    const hit: bvh.Hit = scene.firstHit(vec(0.01, 5.0, 0.02), down).?;
    try testing.expectEqual(@as(u32, 2), hit.instance_id);
    try testing.expectApproxEqAbs(@as(f32, 3.6), hit.t, 0.02);
    // Between two balls it goes on to the plate.
    try testing.expectEqual(@as(u32, 0), scene.firstHit(vec(1.0, 5.0, 0.0), down).?.instance_id);
}

test "two levels: a refit follows what moved, and packs what a new build would" {
    const gpa: Allocator = testing.allocator;
    var scene: TwoLevelScene = try buildRow(gpa);
    defer scene.deinit(gpa);
    const down: Vec = vec(0.0, -1.0, 0.0);
    scene.instances[2].setTransform(movedTo(vec(1.0, 3.0, 1.5)));
    scene.refit();
    try testing.expectEqual(@as(u32, 2), scene.firstHit(vec(1.0, 5.0, 1.5), down).?.instance_id);
    try testing.expectEqual(@as(u32, 0), scene.firstHit(vec(0.0, 5.0, 0.0), down).?.instance_id);

    // The top's nodes, packed alone, are the first of the whole scene's; and each of them holds what lies below it.
    for ([2]bvh.NodeFormat{ .bvh2, .qbvh8 }) |format| {
        const size: bvh.TwoLevelGpuLayout = scene.layout(format);
        const nodes: []u32 = try gpa.alloc(u32, size.total_nodes * nodeWords(format));
        defer gpa.free(nodes);
        const vertices: []u32 = try gpa.alloc(u32, size.total_prims * bvh.tri_vertex_words);
        defer gpa.free(vertices);
        const meta: []u32 = try gpa.alloc(u32, size.total_prims * bvh.tri_meta_words);
        defer gpa.free(meta);
        scene.pack(format, nodes, vertices, meta);
        const whole_instances: []Vec = try gpa.dupe(Vec, scene.packed_instances);
        defer gpa.free(whole_instances);
        @memset(scene.packed_instances, splat(0.0));
        const top: []const u32 = scene.packTop(format);
        try testing.expectEqualSlices(u32, nodes[0..top.len], top);
        try testing.expectEqualSlices(Vec, whole_instances, scene.packed_instances);
        @memset(scene.packed_instances, splat(0.0));
        try testing.expectEqualSlices(Vec, whole_instances, scene.packInstances(format));
    }
}
