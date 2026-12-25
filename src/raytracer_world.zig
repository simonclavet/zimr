//! THE GAME WORLD OF THE PATH TRACER: meshes, materials, textures, the entities that show them, and lights, each behind
//! a handle; and rays and spheres asked of the very trees the picture is traced with: what is hit is what is seen.
//!
//! It knows nothing of a GPU. What the GPU lacks comes out as a list of writes into the kernels' buffers
//! (`takeWrites`), and `raytracer.sendWorld` makes them. The order of the calls:
//!
//!     const wood = try world.addMaterial(.{ .albedo = brown }, null);       once, when the game loads
//!     const door = try world.addMesh(triangles, &.{wood}, .{});
//!     const torch = try world.addLight(.{ .centre = flame, .radius = 0.05, .intensity = orange });
//!
//!     const entity = try world.spawnEntity(door, transform, .{});           as often as the game likes
//!     world.setEntityTransform(entity, moved);
//!
//!     try world.refresh();                                                  once a frame, when all have moved
//!     const hit = world.raycast(ray, 0xFF);                                 after it, as often as the game likes
//!     try raytracer.sendWorld(&pipe, &world, pixels, arena, .active);       before the picture is traced
//!
//! The world keeps copies of all it is given. After `refresh` any number of threads may ask it, until it changes.
//!
//! WHAT GIVES LIGHT is of two kinds. An entity whose material is a light of the table (`rk.glow_in_table`) shines from
//! the front of its triangles, wherever it goes. A light of its own (`addLight`), a ball or a spotlight, is seen by no
//! ray: what stands in its place, the flame of a torch, is an entity whose material is only seen (`rk.glow_only_seen`),
//! and which throws no shadow (`rk.mask_seen_only`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const FailingAllocator = std.testing.FailingAllocator;
const Random = std.Random;
const DefaultPrng = Random.DefaultPrng;
const sliceAsBytes = std.mem.sliceAsBytes;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;
const testing_allocator = std.testing.allocator;

const zm = @import("zm");
const bvtree = @import("bvtree");
const raytracer_lights = @import("raytracer_lights.zig");
const rk = @import("rt_kernels");

const Affine3 = bvtree.Affine3;
const Bounds3 = bvtree.Bounds3;
const BuildConfig = bvtree.BuildConfig;
const GpuArenaLayout = rk.GpuArenaLayout;
const GpuLight = rk.GpuLight;
const Hit = bvtree.Hit;
const Instance = bvtree.Instance;
const Light = raytracer_lights.Light;
const Material = rk.Material;
const NearLamps = raytracer_lights.NearLamps;
const Qbvh8 = bvtree.Qbvh8;
const Qbvh8Node = bvtree.Qbvh8Node;
const QueryKind = bvtree.QueryKind;
const RenderBudget = rk.RenderBudget;
pub const ShiningBall = raytracer_lights.ShiningBall;
const TlasQbvh8 = bvtree.TlasQbvh8;
const TraceRay = bvtree.TraceRay;
const TraceStats = bvtree.TraceStats;
const Triangle = bvtree.Triangle;
const Vec = zm.Vec;
const assertf = zm.assertf;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const cross = zm.cross;
const distance3 = zm.distance3;
const distanceSq3 = zm.distanceSq3;
const dot3 = zm.dot3;
const inf = zm.inf;
const length3 = zm.length3;
const lengthSq3 = zm.lengthSq3;
const nan = zm.nan;
const normalize3 = zm.normalize3;
const safeNormalize3 = zm.safeNormalize3;
const splat = zm.splat;
const vec = zm.vec;
const vec4 = zm.vec4;
const _f32 = zm._f32;
const _u32 = zm._u32;

/// The most there may be of each: what the longest buffers hold.
const most_nodes: u32 = RenderBudget.largest.node_words / bvtree.qbvh8_node_words;
const most_triangles: u32 = RenderBudget.largest.triangles;
const most_entities: u32 = RenderBudget.largest.instances;
const most_rows: u32 = RenderBudget.largest.atlas_rows;
const most_lights: u32 = RenderBudget.largest.lights;

/// Each of these is said once.
var warned_walk_cut_short: bool = false;
var warned_no_place: bool = false;

/// Why something does not go into the world: there is no memory, or a buffer would be longer than any may be.
pub const Error = Allocator.Error || error{WorldTooLarge};

/// THINGS BEHIND HANDLES. A handle names one thing and nothing else: once the thing is gone its slot may serve another,
/// whose handle has another generation. A handle that outlived its thing stops the program, in a shipped game too.
fn Table(comptime thing: []const u8, comptime Value: type) type {
    return struct {
        const Self = @This();

        pub const Handle = struct {
            /// What it names. It makes the handles of two kinds two types.
            pub const Thing = Value;

            index: u32,
            generation: u32,

            pub fn eql(a: Handle, b: Handle) bool {
                return a.index == b.index and a.generation == b.generation;
            }
        };

        const Slot = struct {
            /// How many things have come and gone here.
            generation: u32 = 0,
            value: ?Value = null,
        };

        slots: ArrayList(Slot) = .empty,
        /// The slots that hold nothing. It has room for all of them, so that taking a thing away cannot fail.
        free: ArrayList(u32) = .empty,

        fn deinit(self: *Self, gpa: Allocator) void {
            self.slots.deinit(gpa);
            self.free.deinit(gpa);
        }

        /// Room for one more, so that `put` cannot fail.
        fn makeRoom(self: *Self, gpa: Allocator, most: u32) Error!void {
            if (self.free.items.len > 0) {
                return;
            }
            if (self.slots.items.len >= most) {
                return error.WorldTooLarge;
            }
            try self.slots.ensureUnusedCapacity(gpa, 1);
            try self.free.ensureTotalCapacity(gpa, self.slots.items.len + 1);
        }

        /// Puts a thing into the room made for it.
        fn put(self: *Self, value: Value) Handle {
            const index: u32 = self.free.pop() orelse _u32(self.slots.items.len);
            if (index == self.slots.items.len) {
                self.slots.appendAssumeCapacity(.{});
            }
            self.slots.items[index].value = value;
            return self.handleAt(index);
        }

        /// What a handle names, or null when that is gone.
        fn find(self: *const Self, handle: Handle) ?*Value {
            if (handle.index >= self.slots.items.len) {
                return null;
            }
            const slot: *Slot = &self.slots.items[handle.index];
            if (slot.generation != handle.generation) {
                return null;
            }
            return if (slot.value) |*value| value else null;
        }

        /// What a handle names, which must be there.
        fn at(self: *const Self, handle: Handle) *Value {
            return self.find(handle) orelse @panic("raytracer world: this " ++ thing ++ " is gone, or never was");
        }

        /// Takes a thing away and hands it back.
        fn remove(self: *Self, handle: Handle) Value {
            const value: Value = self.at(handle).*;
            const slot: *Slot = &self.slots.items[handle.index];
            slot.value = null;
            slot.generation +%= 1;
            self.free.appendAssumeCapacity(handle.index);
            return value;
        }

        /// The handle of what stands in a slot now, and the thing itself.
        fn handleAt(self: *const Self, index: u32) Handle {
            return .{ .index = index, .generation = self.slots.items[index].generation };
        }

        fn valueAt(self: *const Self, index: u32) *Value {
            return &self.slots.items[index].value.?;
        }

        /// Whether the GPU has them all: only for things that have a place in its buffers.
        fn markSent(self: *Self, is_sent: bool) void {
            for (self.slots.items) |*slot| {
                if (slot.value) |*value| {
                    value.is_sent = is_sent;
                }
            }
        }
    };
}

/// WHO HAS WHICH PLACES in a buffer that grows. What was given out stays where it is until it is given back, so that
/// what the GPU already holds never moves.
const Places = struct {
    const Run = struct { first: u32, count: u32 };

    /// How many places there are. It only grows, to twice as many at least.
    length: u32 = 0,
    /// The most there may ever be.
    most: u32,
    /// The places nobody has, in order: between any two runs lies somebody's.
    free: ArrayList(Run) = .empty,
    /// How many runs were given out and not given back.
    taken_count: u32 = 0,

    fn deinit(self: *Places, gpa: Allocator) void {
        self.free.deinit(gpa);
    }

    /// Gives out `count` places side by side, and says where they begin; for none, any place will do.
    fn take(self: *Places, gpa: Allocator, count: u32) Error!u32 {
        if (count == 0) {
            return 0;
        }
        // There is never more than one free run beside each taken one: with this room, giving back needs none.
        try self.free.ensureTotalCapacity(gpa, self.taken_count + 2);
        for (self.free.items, 0..) |*run, index| {
            if (run.count >= count) {
                const first: u32 = run.first;
                run.first += count;
                run.count -= count;
                if (run.count == 0) {
                    _ = self.free.orderedRemove(index);
                }
                self.taken_count += 1;
                return first;
            }
        }

        // No run is long enough. The buffer grows, and a free run at its end is part of what is taken.
        const last_run: ?Run = self.free.last();
        const is_end_free: bool = if (last_run) |run| run.first + run.count == self.length else false;
        const first: u32 = if (is_end_free) last_run.?.first else self.length;
        if (count > self.most - first) {
            return error.WorldTooLarge;
        }
        const needed_length: u32 = first + count;
        const new_length: u32 = clamp(2 * self.length, needed_length, self.most);
        if (is_end_free) {
            _ = self.free.pop();
        }
        if (new_length > needed_length) {
            self.free.appendAssumeCapacity(.{ .first = needed_length, .count = new_length - needed_length });
        }
        self.length = new_length;
        self.taken_count += 1;
        return first;
    }

    /// Takes back what `take` gave.
    fn giveBack(self: *Places, first: u32, count: u32) void {
        if (count == 0) {
            return;
        }
        // Where it belongs among the free runs. It becomes one with those it touches.
        var index: usize = 0;
        while (index < self.free.items.len and self.free.items[index].first < first) {
            index += 1;
        }
        const runs: []Run = self.free.items;
        const joins_before: bool = index > 0 and runs[index - 1].first + runs[index - 1].count == first;
        const joins_after: bool = index < runs.len and first + count == runs[index].first;
        if (joins_before and joins_after) {
            runs[index - 1].count += count + runs[index].count;
            _ = self.free.orderedRemove(index);
        } else if (joins_before) {
            runs[index - 1].count += count;
        } else if (joins_after) {
            runs[index].first = first;
            runs[index].count += count;
        } else {
            self.free.insertAssumeCapacity(index, .{ .first = first, .count = count });
        }
        self.taken_count -= 1;
    }
};

const TextureBlock = struct {
    /// Its first row in the atlas, and its texels, whole rows of `rk.tex_atlas_width`.
    first_row: u32,
    texels: []const u32,
    /// How many materials show it.
    user_count: u32 = 0,
    is_sent: bool = false,
};

const Textures = Table("block of textures", TextureBlock);
pub const TexturesHandle = Textures.Handle;

const MaterialSlot = struct {
    /// As it was given: its pictures' rows count from the block's first.
    material: Material,
    textures: ?TexturesHandle,
    /// How many meshes and entities show it.
    user_count: u32 = 0,
    is_sent: bool = false,
};

/// A material's index is its number for the GPU.
const Materials = Table("material", MaterialSlot);
pub const MaterialHandle = Materials.Handle;

/// Materials by their numbers.
const MaterialSet = std.bit_set.StaticBitSet(rk.max_materials);

const MeshSlot = struct {
    /// What it was given for its triangles, each of which named its material by the place in this list.
    materials: []MaterialHandle,
    /// The numbers of those that some triangle of its is made of.
    shown_materials: MaterialSet,
    first_triangle: u32,
    /// Whether its tree holds some triangles more than once.
    has_repeats: bool,
    entity_count: u32 = 0,
    is_sent: bool = false,
};

const Meshes = Table("mesh", MeshSlot);
pub const MeshHandle = Meshes.Handle;

const EntitySlot = struct {
    /// Its place in `RtWorld.instances`. It changes when another entity goes.
    place: u32,
    /// Which rays see it, as long as it is not squeezed flat.
    mask: u8,
    /// Where it stood in the last picture.
    last_transform: Affine3,
};

const Entities = Table("entity", EntitySlot);
pub const EntityHandle = Entities.Handle;

const Lights = Table("light", ShiningBall);
pub const LightHandle = Lights.Handle;

pub const SpawnOptions = struct {
    /// What all of it is made of, in place of the mesh's own materials.
    material: ?MaterialHandle = null,
    /// The rays that see it: those whose mask shares a bit with this one. The picture's own have every bit, but for its
    /// shadow rays, which lack `rt_kernels.mask_seen_only`: what has that bit alone is seen and casts no shadow.
    mask: u8 = 0xFF,
};

/// What a ray meets first.
pub const RayHit = struct {
    entity: EntityHandle,
    /// In lengths of the ray's direction.
    distance: f32,
    position: Vec,
    /// The triangle's own, of length 1, on the side the ray came from.
    normal: Vec,
    /// What the picture shows there.
    material: MaterialHandle,
    /// The triangle's `prim_id`, and how much its second and its third corner weigh at the place hit.
    prim_id: u32,
    u: f32,
    v: f32,
};

/// ONE WRITE into the kernels' buffers: `data` goes into the field it is named for, from the element `offset` on.
pub const Write = union(enum) {
    nodes: Words,
    prims: Words,
    prim_meta: Words,
    instances: Vecs,
    materials: Vecs,

    pub const Words = struct { offset: usize, data: []const u32 };
    pub const Vecs = struct { offset: usize, data: []const Vec };
};

const no_tree: Qbvh8 = .{ .nodes = &.{}, .prims = &.{}, .root_bounds = .empty, .stats = .{} };
const no_top: TlasQbvh8 = .{
    .nodes = &.{},
    .ordered_instances = &.{},
    .src_indices = &.{},
    .root_bounds = .empty,
    .stats = .{},
};

/// Whether an entity can stand there; the first time it cannot, the log says so. A physics that ran away gives numbers
/// that are none, or ever larger ones, and one box made of those would spoil the tree over all entities.
fn isPlace(transform: Affine3) bool {
    const most: Vec = splat(1.0e9);
    const is_place: bool = @reduce(.And, @abs(transform.row0) <= most) and
        @reduce(.And, @abs(transform.row1) <= most) and
        @reduce(.And, @abs(transform.row2) <= most);
    if (!is_place and !warned_no_place) {
        warned_no_place = true;
        std.log.warn("raytracer world: an entity was sent where nothing can stand, and does not go there", .{});
    }
    return is_place;
}

/// The rays that see an entity there. Squeezed flat it is not seen: nothing turns its rays back into the mesh's own
/// space (`Affine3.invert`).
fn maskThere(transform: Affine3, wanted_mask: u8) u8 {
    const is_flat: bool = @abs(transform.determinant3()) < 1.0e-24;
    return if (is_flat) 0 else wanted_mask;
}

/// A material as the GPU has it: its pictures' rows count from the atlas's first.
fn materialInAtlas(material: Material, first_row: u32) Material {
    const down: Vec = vec4(0.0, _f32(first_row), 0.0, 0.0);
    var moved: Material = material;
    moved.base_color_rect += down;
    moved.mr_rect += down;
    moved.emissive_rect += down;
    return moved;
}

/// Nodes as the GPU has them: their children count from `first_node`, and their triangles from `first_triangle`.
fn movedNodes(
    arena: Allocator,
    nodes: []const Qbvh8Node,
    first_node: u32,
    first_triangle: u32,
) Allocator.Error![]Qbvh8Node {
    const moved: []Qbvh8Node = try arena.dupe(Qbvh8Node, nodes);
    for (moved) |*node| {
        node.child_base_idx += first_node;
        node.tri_base_idx += first_triangle;
    }
    return moved;
}

/// The square of a point's distance from the stretch between two others.
fn distanceSqToSegment(point: Vec, from: Vec, to: Vec) f32 {
    const along: Vec = to - from;
    const length_sq: f32 = lengthSq3(along);
    const share: f32 = if (length_sq > 0.0) clamp01(dot3(point - from, along) / length_sq) else 0.0;
    return distanceSq3(point, from + along * splat(share));
}

/// The square of a point's distance from a triangle.
fn distanceSqToTriangle(point: Vec, corners: [3]Vec) f32 {
    const a: Vec = corners[0];
    const b: Vec = corners[1];
    const c: Vec = corners[2];
    const normal: Vec = cross(b - a, c - a);
    const normal_sq: f32 = lengthSq3(normal);
    // Each edge crossed with the normal points out of the triangle.
    const is_over_it: bool = normal_sq > 0.0 and
        dot3(cross(b - a, normal), point - a) <= 0.0 and
        dot3(cross(c - b, normal), point - b) <= 0.0 and
        dot3(cross(a - c, normal), point - c) <= 0.0;
    if (is_over_it) {
        const height_times_normal: f32 = dot3(normal, point - a);
        return height_times_normal * height_times_normal / normal_sq;
    }
    const to_ab: f32 = distanceSqToSegment(point, a, b);
    const to_bc: f32 = distanceSqToSegment(point, b, c);
    const to_ca: f32 = distanceSqToSegment(point, c, a);
    return @min(to_ab, @min(to_bc, to_ca));
}

/// The sphere of `RtWorld.sphereOverlap`.
const Reach = struct {
    center: Vec,
    radius: f32,

    fn touchesBox(self: Reach, box: Bounds3) bool {
        const nearest: Vec = clamp(self.center, box.lower, box.upper);
        return distanceSq3(self.center, nearest) <= self.radius * self.radius;
    }

    /// The box around it, as a mesh sees it that `instance` puts into the world.
    fn boxInMesh(self: Reach, instance: *const Instance) Bounds3 {
        const to_mesh: Affine3 = instance.world_to_obj;
        const middle: Vec = to_mesh.transformPoint(self.center);
        const half: Vec = vec(length3(to_mesh.row0), length3(to_mesh.row1), length3(to_mesh.row2)) * splat(self.radius);
        return .{ .lower = middle - half, .upper = middle + half };
    }

    /// Whether a triangle below a node of the mesh comes as near as the radius, measured in the world. `box` is what
    /// `boxInMesh` gave.
    fn touchesMesh(
        self: Reach,
        tree: *const Qbvh8,
        node_index: u32,
        instance: *const Instance,
        box: Bounds3,
    ) bool {
        const node: *const Qbvh8Node = &tree.nodes[node_index];
        for (0..bvtree.qbvh8_branching) |slot_index| {
            const slot: u32 = _u32(slot_index);
            const meta: u32 = node.slotMeta(slot);
            if (meta == bvtree.qbvh8_meta_empty) {
                break; // and so are the slots after it
            }
            if (Bounds3.intersect(node.slotBounds(slot), box).isEmpty()) {
                continue;
            }
            if (bvtree.isQbvh8InternalMeta(meta)) {
                const child: u32 = node.child_base_idx + bvtree.qbvh8InternalChildOffset(meta);
                if (self.touchesMesh(tree, child, instance, box)) {
                    return true;
                }
                continue;
            }
            const first: u32 = node.tri_base_idx + bvtree.qbvh8LeafPrimOffset(meta);
            for (tree.prims[first..][0..bvtree.qbvh8LeafPrimCount(meta)]) |triangle| {
                const corners: [3]Vec = .{
                    instance.obj_to_world.transformPoint(triangle.v0),
                    instance.obj_to_world.transformPoint(triangle.v1),
                    instance.obj_to_world.transformPoint(triangle.v2),
                };
                if (distanceSqToTriangle(self.center, corners) <= self.radius * self.radius) {
                    return true;
                }
            }
        }
        return false;
    }
};

/// The world, as the head of this file tells it.
pub const RtWorld = struct {
    gpa: Allocator,
    textures: Textures = .{},
    materials: Materials = .{},
    meshes: Meshes = .{},
    entities: Entities = .{},
    lights: Lights = .{},

    /// By a mesh's index: its tree, whose triangles name their materials by the GPU's numbers, and where the tree's
    /// first node lies among the GPU's (`bvtree.invalid_id` for a tree without any).
    trees: ArrayList(Qbvh8) = .empty,
    tree_roots: ArrayList(u32) = .empty,
    /// The entities as the trees know them, in no order. Each one's `instance_id` is its entity's index.
    instances: ArrayList(Instance) = .empty,
    /// How many of them the GPU's buffer has room for. It only grows.
    instance_room: u32 = 0,

    /// Who has which of the GPU's nodes, triangles and rows of the atlas.
    node_places: Places = .{ .most = most_nodes },
    triangle_places: Places = .{ .most = most_triangles },
    row_places: Places = .{ .most = most_rows },

    /// THE TOP, the small tree over all entities: the memory it is built in, again and again, and its run of the GPU's
    /// nodes, which has room for more than it needs.
    top: TlasQbvh8 = no_top,
    top_arena: ArenaAllocator,
    top_root: u32 = 0,
    top_room: u32 = 0,
    /// Whether it shows where everything stands now (`refresh`), and whether the GPU has it.
    is_top_fresh: bool = true,
    is_top_sent: bool = true,

    /// THE TABLE OF LIGHTS (`raytracer_lights.zig`): the memory it is made in, the sum of its power, and how many
    /// lights the GPU's buffer has room for, which only grows.
    light_arena: ArenaAllocator,
    light_table: []const GpuLight = &.{},
    light_power: f32 = 0.0,
    light_room: u32 = 0,
    /// The lists of the lamps near each place, when the table is long enough for them, and how many there is room for.
    near_lamps: NearLamps = .{},
    near_room: u32 = 0,
    /// Whether it has every light as it is now (`refresh`), and whether the GPU has it.
    are_lights_fresh: bool = true,
    are_lights_sent: bool = true,

    /// How much of a scene the GPU's buffers held when they were last written.
    sent_budget: RenderBudget = .{ .pixels = 1 },

    pub fn init(gpa: Allocator) RtWorld {
        return .{ .gpa = gpa, .top_arena = ArenaAllocator.init(gpa), .light_arena = ArenaAllocator.init(gpa) };
    }

    pub fn deinit(self: *RtWorld) void {
        const gpa: Allocator = self.gpa;
        for (self.textures.slots.items) |slot| {
            if (slot.value) |block| {
                gpa.free(block.texels);
            }
        }
        for (self.meshes.slots.items) |slot| {
            if (slot.value) |mesh| {
                gpa.free(mesh.materials);
            }
        }
        for (self.trees.items) |*tree| {
            tree.deinit(gpa);
        }
        self.textures.deinit(gpa);
        self.materials.deinit(gpa);
        self.meshes.deinit(gpa);
        self.entities.deinit(gpa);
        self.lights.deinit(gpa);
        self.trees.deinit(gpa);
        self.tree_roots.deinit(gpa);
        self.instances.deinit(gpa);
        self.node_places.deinit(gpa);
        self.triangle_places.deinit(gpa);
        self.row_places.deinit(gpa);
        self.top_arena.deinit();
        self.light_arena.deinit();
        self.near_lamps.deinit(gpa);
        self.* = undefined;
    }

    // ---- What there is to show -------------------------------------------------------------------------------------

    /// A block of the textures' atlas, whole rows of `rk.tex_atlas_width` texels, as a loaded file brings it.
    pub fn addTextures(
        self: *RtWorld,
        texels: []const u32,
    ) Error!TexturesHandle {
        const is_whole_rows: bool = texels.len % rk.tex_atlas_width == 0;
        assertf(is_whole_rows, @src(), "{d} texels are not whole rows of {d}", .{ texels.len, rk.tex_atlas_width });
        try self.textures.makeRoom(self.gpa, most_rows);
        const own_texels: []u32 = try self.gpa.dupe(u32, texels);
        errdefer self.gpa.free(own_texels);
        const first_row: u32 = try self.row_places.take(self.gpa, _u32(texels.len / rk.tex_atlas_width));
        return self.textures.put(.{ .first_row = first_row, .texels = own_texels });
    }

    /// No material may show it any more.
    pub fn removeTextures(self: *RtWorld, textures: TexturesHandle) void {
        const user_count: u32 = self.textures.at(textures).user_count;
        assertf(user_count == 0, @src(), "{d} materials still show this block of textures", .{user_count});
        const block: TextureBlock = self.textures.remove(textures);
        self.row_places.giveBack(block.first_row, _u32(block.texels.len / rk.tex_atlas_width));
        self.gpa.free(block.texels);
    }

    /// The material's pictures lie in `textures`, their rows counted from the block's first.
    /// Without a block it has none.
    pub fn addMaterial(
        self: *RtWorld,
        material: Material,
        textures: ?TexturesHandle,
    ) Error!MaterialHandle {
        self.assertPicturesIn(material, textures);
        try self.materials.makeRoom(self.gpa, rk.max_materials);
        if (textures) |block| {
            self.textures.at(block).user_count += 1;
        }
        return self.materials.put(.{ .material = material, .textures = textures });
    }

    /// Makes another of a material, wherever it is shown: a lamp that flickers. Its pictures stay in the same block.
    pub fn setMaterial(
        self: *RtWorld,
        handle: MaterialHandle,
        material: Material,
    ) void {
        const slot: *MaterialSlot = self.materials.at(handle);
        self.assertPicturesIn(material, slot.textures);
        if (slot.material.glow == rk.glow_in_table or material.glow == rk.glow_in_table) {
            self.are_lights_fresh = false;
        }
        slot.material = material;
        slot.is_sent = false;
    }

    /// The material as it was given.
    pub fn materialOf(self: *const RtWorld, handle: MaterialHandle) Material {
        return self.materials.at(handle).material;
    }

    /// No mesh and no entity may show it any more.
    pub fn removeMaterial(self: *RtWorld, handle: MaterialHandle) void {
        const user_count: u32 = self.materials.at(handle).user_count;
        assertf(user_count == 0, @src(), "{d} meshes and entities still show this material", .{user_count});
        const slot: MaterialSlot = self.materials.remove(handle);
        if (slot.textures) |block| {
            self.textures.at(block).user_count -= 1;
        }
    }

    /// Builds a mesh's tree, once. Each triangle's `material_id` is a place in `materials`.
    pub fn addMesh(
        self: *RtWorld,
        triangles: []const Triangle,
        materials: []const MaterialHandle,
        config: BuildConfig,
    ) Error!MeshHandle {
        for (triangles) |triangle| {
            const place: u32 = triangle.material_id;
            assertf(place < materials.len, @src(), "a triangle names material {d} of {d}", .{ place, materials.len });
        }

        // All that can fail comes first: what does not go in leaves the world as it was.
        try self.meshes.makeRoom(self.gpa, most_nodes);
        try self.trees.ensureUnusedCapacity(self.gpa, 1);
        try self.tree_roots.ensureUnusedCapacity(self.gpa, 1);
        const own_materials: []MaterialHandle = try self.gpa.dupe(MaterialHandle, materials);
        errdefer self.gpa.free(own_materials);
        var tree: Qbvh8 = try bvtree.buildQbvh8(self.gpa, triangles, config);
        errdefer tree.deinit(self.gpa);
        const triangle_count: u32 = _u32(tree.prims.len);
        const first_triangle: u32 = try self.triangle_places.take(self.gpa, triangle_count);
        errdefer self.triangle_places.giveBack(first_triangle, triangle_count);
        const first_node: u32 = try self.node_places.take(self.gpa, _u32(tree.nodes.len));

        var shown_materials: MaterialSet = .empty;
        for (tree.prims) |*triangle| {
            triangle.material_id = materials[triangle.material_id].index;
            shown_materials.set(triangle.material_id);
        }
        for (materials) |material| {
            self.materials.at(material).user_count += 1;
        }
        const mesh: MeshHandle = self.meshes.put(.{
            .materials = own_materials,
            .shown_materials = shown_materials,
            .first_triangle = first_triangle,
            .has_repeats = tree.prims.len > triangles.len,
        });
        if (mesh.index == self.trees.items.len) {
            self.trees.appendAssumeCapacity(no_tree);
            self.tree_roots.appendAssumeCapacity(bvtree.invalid_id);
        }
        self.trees.items[mesh.index] = tree;
        self.tree_roots.items[mesh.index] = if (tree.nodes.len > 0) first_node else bvtree.invalid_id;
        return mesh;
    }

    /// No entity may show it any more. Its materials stay.
    pub fn removeMesh(self: *RtWorld, mesh: MeshHandle) void {
        self.gpa.free(self.takeMeshOut(mesh));
    }

    /// A LOADED FILE IN ONE CALL (`raytracer.LoadedScene`): its textures, its materials, and its triangles as one mesh.
    /// `texels` are the rows of the atlas it used, or none.
    pub fn addModel(
        self: *RtWorld,
        triangles: []const Triangle,
        materials: []const Material,
        texels: []const u32,
        config: BuildConfig,
    ) Error!MeshHandle {
        const textures: ?TexturesHandle = if (texels.len > 0) try self.addTextures(texels) else null;
        errdefer if (textures) |block| {
            self.removeTextures(block);
        };
        const handles: []MaterialHandle = try self.gpa.alloc(MaterialHandle, materials.len);
        defer self.gpa.free(handles);
        var added_count: usize = 0;
        errdefer for (handles[0..added_count]) |handle| {
            self.removeMaterial(handle);
        };
        for (materials, handles) |material, *handle| {
            handle.* = try self.addMaterial(material, textures);
            added_count += 1;
        }
        return self.addMesh(triangles, handles, config);
    }

    /// Takes a model out with all it brought. What another mesh or an entity still shows of it stays.
    pub fn removeModel(self: *RtWorld, mesh: MeshHandle) void {
        const handles: []MaterialHandle = self.takeMeshOut(mesh);
        defer self.gpa.free(handles);
        for (handles) |handle| {
            const slot: MaterialSlot = (self.materials.find(handle) orelse continue).*;
            if (slot.user_count > 0) {
                continue;
            }
            self.removeMaterial(handle);
            const block: TexturesHandle = slot.textures orelse continue;
            if (self.textures.at(block).user_count == 0) {
                self.removeTextures(block);
            }
        }
    }

    // ---- Entities --------------------------------------------------------------------------------------------------

    /// Shows a mesh at a place in the world. A place that is none (`isPlace`) shows nothing until it gets another.
    pub fn spawnEntity(
        self: *RtWorld,
        mesh: MeshHandle,
        transform: Affine3,
        options: SpawnOptions,
    ) Error!EntityHandle {
        const start: Affine3 = if (isPlace(transform)) transform else .fromScale(vec(0.0, 0.0, 0.0));
        try self.entities.makeRoom(self.gpa, most_entities);
        try self.instances.ensureUnusedCapacity(self.gpa, 1);

        const place: u32 = _u32(self.instances.items.len);
        const slot: EntitySlot = .{ .place = place, .mask = options.mask, .last_transform = start };
        const entity: EntityHandle = self.entities.put(slot);
        self.meshes.at(mesh).entity_count += 1;
        var material_override: u32 = 0;
        if (options.material) |material| {
            self.materials.at(material).user_count += 1;
            material_override = material.index + 1;
        }
        const mask: u8 = maskThere(start, options.mask);
        const instance: Instance = .init(start, mesh.index, entity.index, material_override, mask);
        self.instances.appendAssumeCapacity(instance);
        if (self.instances.items.len > self.instance_room) {
            self.instance_room = clamp(2 * self.instance_room, 16, most_entities);
        }
        self.noteMove(&instance);
        return entity;
    }

    /// Moves, turns or stretches an entity. The place it has already costs nothing. One that is none (`isPlace`) is not
    /// taken: the entity stays where it was.
    pub fn setEntityTransform(
        self: *RtWorld,
        entity: EntityHandle,
        transform: Affine3,
    ) void {
        const slot: *const EntitySlot = self.entities.at(entity);
        const instance: *Instance = &self.instances.items[slot.place];
        if (!isPlace(transform) or std.meta.eql(instance.obj_to_world, transform)) {
            return;
        }
        instance.setTransform(transform);
        instance.mask = maskThere(transform, slot.mask);
        self.noteMove(instance);
    }

    pub fn entityTransform(self: *const RtWorld, entity: EntityHandle) Affine3 {
        return self.instances.items[self.entities.at(entity).place].obj_to_world;
    }

    /// Where the entity stood in the last picture (`takeWrites`), or where it was spawned if it was in none.
    pub fn lastEntityTransform(
        self: *const RtWorld,
        entity: EntityHandle,
    ) Affine3 {
        return self.entities.at(entity).last_transform;
    }

    pub fn contains(self: *const RtWorld, entity: EntityHandle) bool {
        return self.entities.find(entity) != null;
    }

    pub fn removeEntity(self: *RtWorld, entity: EntityHandle) void {
        const slot: EntitySlot = self.entities.remove(entity);
        const instance: Instance = self.instances.swapRemove(slot.place);
        if (slot.place < self.instances.items.len) {
            // The last one stands in its place now.
            const moved: Instance = self.instances.items[slot.place];
            self.entities.valueAt(moved.instance_id).place = slot.place;
        }
        self.noteMove(&instance);
        self.meshes.valueAt(instance.blas_index).entity_count -= 1;
        if (instance.material_override > 0) {
            self.materials.valueAt(instance.material_override - 1).user_count -= 1;
        }
    }

    // ---- Lights ----------------------------------------------------------------------------------------------------

    /// Puts a light into the world that no mesh shows: a ball that shines all around, or in a cone.
    pub fn addLight(self: *RtWorld, light: ShiningBall) Error!LightHandle {
        try self.lights.makeRoom(self.gpa, most_lights);
        self.are_lights_fresh = false;
        return self.lights.put(light);
    }

    /// Moves a light, or changes how it shines: a torch that is carried, a flame that flickers.
    pub fn setLight(self: *RtWorld, handle: LightHandle, light: ShiningBall) void {
        self.lights.at(handle).* = light;
        self.are_lights_fresh = false;
    }

    /// The light as it was given.
    pub fn lightOf(self: *const RtWorld, handle: LightHandle) ShiningBall {
        return self.lights.at(handle).*;
    }

    pub fn removeLight(self: *RtWorld, handle: LightHandle) void {
        _ = self.lights.remove(handle);
        self.are_lights_fresh = false;
    }

    // ---- Once a frame ----------------------------------------------------------------------------------------------

    /// TAKES IN WHERE EVERYTHING STANDS NOW, for the questions and for the picture. Once a frame, after the last
    /// change; where nothing has changed it does nothing. The top is built anew each time: a refit saves little, and
    /// leaves a worse tree the farther things have moved. So is the table of lights, when a light has changed.
    pub fn refresh(self: *RtWorld) Error!void {
        if (!self.are_lights_fresh) {
            try self.gatherLights();
        }
        if (self.is_top_fresh) {
            return;
        }
        // The memory of the one before serves this one, so that a world in motion asks for no more.
        self.top = no_top;
        _ = self.top_arena.reset(.retain_capacity);
        self.top = try bvtree.buildTlasQbvh8(self.top_arena.allocator(), self.trees.items, self.instances.items, .{});

        const node_count: u32 = _u32(self.top.nodes.len);
        if (node_count > self.top_room) {
            // What it had is given back first: the longer run may lie there, too.
            const new_room: u32 = @max(2 * self.top_room, node_count);
            self.node_places.giveBack(self.top_root, self.top_room);
            self.top_room = 0;
            self.top_root = try self.node_places.take(self.gpa, new_room);
            self.top_room = new_room;
        }
        self.is_top_fresh = true;
        self.is_top_sent = false;
    }

    // ---- What is there? --------------------------------------------------------------------------------------------

    /// The nearest thing a ray meets, among the entities whose mask shares a bit with `mask`: a bullet, the mouse.
    pub fn raycast(self: *const RtWorld, ray: TraceRay, mask: u8) ?RayHit {
        const hit: Hit = self.trace(.closest, ray, mask) orelse return null;
        // A small triangle's normal is too short to square: its largest number is made 1 first.
        const largest: f32 = @max(@reduce(.Max, @abs(hit.geom_normal)), 1.0e-30);
        const normal: Vec = safeNormalize3(hit.geom_normal / splat(largest), vec(0.0, 1.0, 0.0));
        const faces_away: bool = dot3(normal, ray.dir) > 0.0;
        return .{
            .entity = self.entities.handleAt(hit.instance_id),
            .distance = hit.t,
            .position = ray.origin + ray.dir * splat(hit.t),
            .normal = if (faces_away) -normal else normal,
            .material = self.materials.handleAt(hit.material_id),
            .prim_id = hit.prim_id,
            .u = hit.u,
            .v = hit.v,
        };
    }

    /// Whether anything is in a ray's way. What stands at the two ends of a line of sight is not, with
    /// `.{ .origin = from, .dir = to - from, .t_near = 0.001, .t_far = 0.999 }`.
    pub fn occluded(self: *const RtWorld, ray: TraceRay, mask: u8) bool {
        return self.trace(.occluded, ray, mask) != null;
    }

    /// EVERY ENTITY WITH A SURFACE WITHIN `radius` OF `center`, once each and in no order, added to `out_entities`:
    /// what an explosion reaches. Inside a large solid, far from its surface, there is nothing.
    pub fn sphereOverlap(
        self: *const RtWorld,
        gpa: Allocator,
        center: Vec,
        radius: f32,
        mask: u8,
        out_entities: *ArrayList(EntityHandle),
    ) Allocator.Error!void {
        self.assertFresh();
        if (self.top.nodes.len > 0) {
            try self.overlapBelow(gpa, 0, .{ .center = center, .radius = radius }, mask, out_entities);
        }
    }

    // ---- What the GPU is told --------------------------------------------------------------------------------------

    /// What the kernels' buffers must hold for the world, and for a picture of at most `pixels` pixels.
    pub fn budget(self: *const RtWorld, pixels: u32) RenderBudget {
        return .{
            .pixels = pixels,
            .node_words = self.node_places.length * bvtree.qbvh8_node_words,
            .triangles = self.triangle_places.length,
            .instances = self.instance_room,
            .lights = self.light_room,
            .near_places = self.near_room,
            .atlas_rows = self.row_places.length,
        };
    }

    /// Tells the kernels where to find the world, and where everything else lies in buffers made for `budget(pixels)`.
    pub fn fillParams(self: *const RtWorld, out_params: *rk.Params, pixels: u32) void {
        self.assertFresh();
        out_params.setLayout(.compute(self.budget(pixels)));
        out_params.node_format = @backingInt(bvtree.NodeFormat.qbvh8);
        out_params.tlas_enabled = 1;
        out_params.tlas_root = self.top_root;
        // The kernels only ask whether there are any.
        out_params.node_count = _u32(self.top.nodes.len);
        out_params.light_count = _u32(self.light_table.len);
        out_params.light_power = self.light_power;
        self.near_lamps.fillParams(out_params);
    }

    /// WHAT THE GPU LACKS for the next picture, as writes into buffers of `budget`'s lengths. One call is one picture:
    /// from here on, where everything stands now is where it stood in the last one. The list lies in `arena`, and is
    /// good until the world changes.
    pub fn takeWrites(
        self: *RtWorld,
        arena: Allocator,
    ) Allocator.Error![]const Write {
        self.assertFresh();
        // A buffer that got another length holds nothing any more (`raytracer.resizePipe`).
        const scene: RenderBudget = self.budget(1);
        const has_new_buffers: bool = scene.node_words != self.sent_budget.node_words or
            scene.triangles != self.sent_budget.triangles or
            scene.atlas_rows != self.sent_budget.atlas_rows;
        if (has_new_buffers) {
            self.markAllUnsent();
        }
        // The entities and the lights share a buffer: behind the room for the entities the table, then the lists.
        const has_new_instances: bool = scene.instances != self.sent_budget.instances or
            scene.lights != self.sent_budget.lights or
            scene.near_places != self.sent_budget.near_places;
        if (has_new_instances) {
            self.is_top_sent = false;
            self.are_lights_sent = false;
            self.near_lamps.markAllUnsent();
        }

        var writes: ArrayList(Write) = .empty;
        const atlas_begin: usize = GpuArenaLayout.compute(scene).tex_atlas_base;
        for (self.textures.slots.items) |slot| {
            const block: TextureBlock = slot.value orelse continue;
            if (!block.is_sent and block.texels.len > 0) {
                const offset: usize = atlas_begin + @as(usize, block.first_row) * rk.tex_atlas_width;
                try writes.append(arena, .{ .prim_meta = .{ .offset = offset, .data = block.texels } });
            }
        }
        for (self.materials.slots.items, 0..) |slot, index| {
            const entry: MaterialSlot = slot.value orelse continue;
            if (!entry.is_sent) {
                const first_row: u32 = if (entry.textures) |block| self.textures.at(block).first_row else 0;
                const words: [rk.material_vec4s]Vec = materialInAtlas(entry.material, first_row).pack();
                const data: []const Vec = try arena.dupe(Vec, &words);
                try writes.append(arena, .{ .materials = .{ .offset = index * rk.material_vec4s, .data = data } });
            }
        }
        for (self.meshes.slots.items, 0..) |slot, index| {
            const mesh: MeshSlot = slot.value orelse continue;
            if (!mesh.is_sent and self.trees.items[index].nodes.len > 0) {
                try self.writeMesh(arena, index, mesh.first_triangle, &writes);
            }
        }
        if (!self.is_top_sent and self.top.nodes.len > 0) {
            try self.writeTop(arena, &writes);
        }
        if (!self.are_lights_sent and self.light_table.len > 0) {
            const rows: []const Vec = @ptrCast(self.light_table);
            const offset: usize = GpuArenaLayout.compute(scene).light_base;
            try writes.append(arena, .{ .instances = .{ .offset = offset, .data = rows } });
        }
        var runs: NearLamps.Runs = self.near_lamps.unsentRuns();
        while (runs.next()) |run| {
            const offset: usize = GpuArenaLayout.compute(scene).near_base + run.first_row;
            try writes.append(arena, .{ .instances = .{ .offset = offset, .data = run.rows } });
        }

        self.textures.markSent(true);
        self.materials.markSent(true);
        self.meshes.markSent(true);
        self.is_top_sent = true;
        self.are_lights_sent = true;
        self.near_lamps.markAllSent();
        self.sent_budget = scene;
        for (self.instances.items) |instance| {
            self.entities.valueAt(instance.instance_id).last_transform = instance.obj_to_world;
        }
        return writes.items;
    }

    /// The GPU has nothing of it any more: before the first picture of a new pipe, or of one that showed another world.
    pub fn markAllUnsent(self: *RtWorld) void {
        self.textures.markSent(false);
        self.materials.markSent(false);
        self.meshes.markSent(false);
        self.is_top_sent = false;
        self.are_lights_sent = false;
        self.near_lamps.markAllUnsent();
    }

    // ---- The parts of the above ------------------------------------------------------------------------------------

    /// Stops who asks before `refresh` has taken in the last change.
    fn assertFresh(self: *const RtWorld) void {
        const is_fresh: bool = self.is_top_fresh and self.are_lights_fresh;
        assertf(is_fresh, @src(), "refresh() comes after the last change and before this", .{});
    }

    /// An entity came, went or stands elsewhere.
    fn noteMove(self: *RtWorld, instance: *const Instance) void {
        self.is_top_fresh = false;
        if (self.isLamp(instance)) {
            self.are_lights_fresh = false;
        }
    }

    /// Whether some of an entity's triangles are lights of the table, seen or not.
    fn isLamp(self: *const RtWorld, instance: *const Instance) bool {
        if (instance.material_override > 0) {
            return self.materials.valueAt(instance.material_override - 1).material.glow == rk.glow_in_table;
        }
        var numbers: MaterialSet.Iterator(.{}) = self.meshes.valueAt(instance.blas_index).shown_materials.iterator(.{});
        while (numbers.next()) |number| {
            if (self.materials.valueAt(_u32(number)).material.glow == rk.glow_in_table) {
                return true;
            }
        }
        return false;
    }

    /// Makes the table of lights: those without a mesh, then the entities that are lamps, where they stand now. A light
    /// without a mesh keeps its row as long as it is there, and leaves a dark one behind for the next: such lights come
    /// and go all the time, and the lists of the near ones hold the numbers of the rows.
    fn gatherLights(self: *RtWorld) Error!void {
        // The memory of the one before serves this one.
        self.light_table = &.{};
        _ = self.light_arena.reset(.retain_capacity);
        const arena: Allocator = self.light_arena.allocator();
        var lights: ArrayList(Light) = .empty;
        const no_light: ShiningBall = .{ .centre = splat(0.0), .intensity = splat(0.0) };
        for (self.lights.slots.items) |slot| {
            try lights.append(arena, .{ .ball = slot.value orelse no_light });
        }
        for (self.instances.items) |*instance| {
            const is_seen: bool = instance.mask != 0;
            if (!is_seen or !self.isLamp(instance)) {
                continue;
            }
            const first: usize = lights.items.len;
            for (self.trees.items[instance.blas_index].prims) |triangle| {
                const has_own: bool = instance.material_override == 0;
                const number: u32 = if (has_own) triangle.material_id else instance.material_override - 1;
                const material: Material = self.materials.valueAt(number).material;
                if (material.glow == rk.glow_in_table) {
                    const has_picture: bool = material.emissive_rect[2] > 0.0;
                    assertf(!has_picture, @src(), "a light of the table with a picture on it is not built", .{});
                    const lamp: Light = raytracer_lights.lampOf(triangle, material.emission, instance.obj_to_world);
                    try lights.append(arena, lamp);
                }
            }
            if (self.meshes.valueAt(instance.blas_index).has_repeats) {
                raytracer_lights.dropRepeats(&lights, first);
            }
        }
        const count: u32 = _u32(lights.items.len);
        if (count > most_lights) {
            return error.WorldTooLarge;
        }
        const table: []GpuLight = try arena.alloc(GpuLight, count);
        self.light_power = try raytracer_lights.makeTable(arena, lights.items, table);
        // Lamps that are all switched off are none: nothing could be drawn among them.
        const is_any_lit: bool = self.light_power > 0.0;
        try self.near_lamps.update(self.gpa, if (is_any_lit) lights.items else &.{}, table);
        self.light_table = if (is_any_lit) table else &.{};
        if (count > self.light_room) {
            self.light_room = clamp(2 * self.light_room, @max(count, 16), most_lights);
        }
        if (self.near_lamps.placeCount() > 0) {
            self.near_room = rk.max_near_places;
        }
        self.are_lights_fresh = true;
        self.are_lights_sent = false;
    }

    /// Stops a material with a picture that does not lie in its block of textures.
    fn assertPicturesIn(
        self: *const RtWorld,
        material: Material,
        textures: ?TexturesHandle,
    ) void {
        const texel_count: usize = if (textures) |block| self.textures.at(block).texels.len else 0;
        const row_count: f32 = _f32(texel_count / rk.tex_atlas_width);
        for ([_]Vec{ material.base_color_rect, material.mr_rect, material.emissive_rect }) |rect| {
            const is_used: bool = rect[2] > 0.0;
            const is_inside: bool = rect[0] + rect[2] <= _f32(rk.tex_atlas_width) and rect[1] + rect[3] <= row_count;
            assertf(!is_used or is_inside, @src(), "a picture is not in the {d} rows of its block", .{row_count});
        }
    }

    /// Takes a mesh out, and hands back the list of its materials, which the caller frees.
    fn takeMeshOut(self: *RtWorld, mesh: MeshHandle) []MaterialHandle {
        const entity_count: u32 = self.meshes.at(mesh).entity_count;
        assertf(entity_count == 0, @src(), "{d} entities still show this mesh", .{entity_count});
        const slot: MeshSlot = self.meshes.remove(mesh);
        const tree: *Qbvh8 = &self.trees.items[mesh.index];
        const root: *u32 = &self.tree_roots.items[mesh.index];
        self.node_places.giveBack(root.*, _u32(tree.nodes.len));
        self.triangle_places.giveBack(slot.first_triangle, _u32(tree.prims.len));
        tree.deinit(self.gpa);
        tree.* = no_tree;
        root.* = bvtree.invalid_id;
        for (slot.materials) |material| {
            self.materials.at(material).user_count -= 1;
        }
        return slot.materials;
    }

    /// Walks the trees, the robust way: a ray slips through no seam between two triangles.
    fn trace(
        self: *const RtWorld,
        comptime kind: QueryKind,
        ray: TraceRay,
        mask: u8,
    ) ?Hit {
        self.assertFresh();
        const trees: []const Qbvh8 = self.trees.items;
        var stats: TraceStats = .{};
        const hit: ?Hit = bvtree.traceTwoLevelQbvh8(
            kind,
            .robust_pluecker,
            .none,
            &self.top,
            trees,
            ray,
            mask,
            &stats,
        );
        const was_cut_short: bool = stats.stack_overflows > 0;
        if (was_cut_short and !@atomicRmw(bool, &warned_walk_cut_short, .Xchg, true, .monotonic)) {
            std.log.warn("raytracer world: a ray met more boxes than its list holds, and may have missed a thing", .{});
        }
        return hit;
    }

    /// `sphereOverlap` below one node of the top.
    fn overlapBelow(
        self: *const RtWorld,
        gpa: Allocator,
        node_index: u32,
        reach: Reach,
        mask: u8,
        out_entities: *ArrayList(EntityHandle),
    ) Allocator.Error!void {
        const node: *const Qbvh8Node = &self.top.nodes[node_index];
        for (0..bvtree.qbvh8_branching) |slot_index| {
            const slot: u32 = _u32(slot_index);
            const meta: u32 = node.slotMeta(slot);
            if (meta == bvtree.qbvh8_meta_empty) {
                break; // and so are the slots after it
            }
            if (!reach.touchesBox(node.slotBounds(slot))) {
                continue;
            }
            if (bvtree.isQbvh8InternalMeta(meta)) {
                const child: u32 = node.child_base_idx + bvtree.qbvh8InternalChildOffset(meta);
                try self.overlapBelow(gpa, child, reach, mask, out_entities);
                continue;
            }
            const first: u32 = node.tri_base_idx + bvtree.qbvh8LeafPrimOffset(meta);
            for (self.top.ordered_instances[first..][0..bvtree.qbvh8LeafPrimCount(meta)]) |*instance| {
                const tree: *const Qbvh8 = &self.trees.items[instance.blas_index];
                const can_be_seen: bool = (instance.mask & mask) != 0 and tree.nodes.len > 0;
                if (can_be_seen and reach.touchesMesh(tree, 0, instance, reach.boxInMesh(instance))) {
                    try out_entities.append(gpa, self.entities.handleAt(instance.instance_id));
                }
            }
        }
    }

    fn writeMesh(
        self: *const RtWorld,
        arena: Allocator,
        mesh_index: usize,
        first_triangle: u32,
        writes: *ArrayList(Write),
    ) Allocator.Error!void {
        const first_node: u32 = self.tree_roots.items[mesh_index];
        var tree: Qbvh8 = self.trees.items[mesh_index];
        tree.nodes = try movedNodes(arena, tree.nodes, first_node, first_triangle);
        const node_words: []u32 = try arena.alloc(u32, tree.nodes.len * bvtree.qbvh8_node_words);
        const corner_words: []u32 = try arena.alloc(u32, tree.prims.len * bvtree.tri_vertex_words);
        const meta_words: []u32 = try arena.alloc(u32, tree.prims.len * bvtree.tri_meta_words);
        tree.packGpuBuffers(node_words, corner_words, meta_words);
        const node_offset: usize = @as(usize, first_node) * bvtree.qbvh8_node_words;
        const corner_offset: usize = @as(usize, first_triangle) * bvtree.tri_vertex_words;
        const meta_offset: usize = @as(usize, first_triangle) * bvtree.tri_meta_words;
        try writes.append(arena, .{ .nodes = .{ .offset = node_offset, .data = node_words } });
        try writes.append(arena, .{ .prims = .{ .offset = corner_offset, .data = corner_words } });
        try writes.append(arena, .{ .prim_meta = .{ .offset = meta_offset, .data = meta_words } });
    }

    /// The top's leaves count instances, which the GPU has from 0 on in the top's own order.
    fn writeTop(
        self: *const RtWorld,
        arena: Allocator,
        writes: *ArrayList(Write),
    ) Allocator.Error!void {
        var top: TlasQbvh8 = self.top;
        top.nodes = try movedNodes(arena, top.nodes, self.top_root, 0);
        const node_words: []u32 = try arena.alloc(u32, top.nodes.len * bvtree.qbvh8_node_words);
        const rows: []Vec = try arena.alloc(Vec, top.ordered_instances.len * bvtree.instance_vec4s);
        bvtree.packTlasUpdateQbvh8Gpu(&top, self.tree_roots.items, node_words, rows);
        const node_offset: usize = @as(usize, self.top_root) * bvtree.qbvh8_node_words;
        try writes.append(arena, .{ .nodes = .{ .offset = node_offset, .data = node_words } });
        try writes.append(arena, .{ .instances = .{ .offset = 0, .data = rows } });
    }
};

// ---- Tests: the world beside plain lists, where each triangle is asked by itself -----------------------------------

test {
    // With a filter, too, this brings the tests of the table of lights.
    _ = raytracer_lights;
}

/// THE KERNELS' BUFFERS ON THE PROCESSOR (`rk.g.B`) in a pipe's place: one that gets another length is empty, as after
/// `raytracer.resizePipe`.
const TestPipe = struct {
    /// Room for a picture, which nobody makes.
    const pixel_room: u32 = 64;

    frame: ArenaAllocator,
    nodes: u32 = 0,
    prims: u32 = 0,
    prim_meta: u32 = 0,
    instances: u32 = 0,

    fn init(gpa: Allocator) TestPipe {
        return .{ .frame = ArenaAllocator.init(gpa) };
    }

    fn deinit(self: *TestPipe) void {
        self.frame.deinit();
    }

    /// Does what `raytracer.sendWorld` does, and sets the kernels up for a picture. Gives back the writes, which are
    /// good until the next ones.
    fn send(self: *TestPipe, world: *RtWorld) ![]const Write {
        const wanted: RenderBudget = world.budget(pixel_room);
        try expect(wanted.fits(.twin)); // or the processor's own arrays are too short
        const layout: GpuArenaLayout = .compute(wanted);
        inline for (.{ "nodes", "prims", "prim_meta", "instances" }) |name| {
            const wanted_length: u32 = @field(layout, name);
            if (@field(self, name) != wanted_length) {
                @memset(sliceAsBytes(@field(rk.g.B, name)[0..wanted_length]), 0);
                @field(self, name) = wanted_length;
            }
        }
        _ = self.frame.reset(.retain_capacity);
        const writes: []const Write = try world.takeWrites(self.frame.allocator());
        for (writes) |write| {
            switch (write) {
                inline else => |part, field| {
                    const end: usize = part.offset + part.data.len;
                    try expect(end <= @field(layout, @tagName(field)));
                    @memcpy(@field(rk.g.B, @tagName(field))[part.offset..end], part.data);
                },
            }
        }
        rk.g.P = .{};
        world.fillParams(&rk.g.P, pixel_room);
        return writes;
    }
};

/// A box around the middle, of twelve triangles.
fn boxTriangles(half: Vec) [12]Triangle {
    // Each side's corners on the way around it. The bits of a corner's number say on which side of x, y and z it is.
    const sides = [6][4]u32{
        .{ 0, 2, 6, 4 },
        .{ 1, 3, 7, 5 },
        .{ 0, 1, 5, 4 },
        .{ 2, 3, 7, 6 },
        .{ 0, 1, 3, 2 },
        .{ 4, 5, 7, 6 },
    };
    var triangles: [12]Triangle = undefined;
    for (sides, 0..) |side, index| {
        var corners: [4]Vec = undefined;
        for (side, &corners) |number, *corner| {
            const x: f32 = if (number & 1 == 0) -half[0] else half[0];
            const y: f32 = if (number & 2 == 0) -half[1] else half[1];
            const z: f32 = if (number & 4 == 0) -half[2] else half[2];
            corner.* = vec(x, y, z);
        }
        const first: u32 = _u32(2 * index);
        triangles[2 * index] = .{ .v0 = corners[0], .v1 = corners[1], .v2 = corners[2], .prim_id = first };
        triangles[2 * index + 1] = .{ .v0 = corners[0], .v1 = corners[2], .v2 = corners[3], .prim_id = first + 1 };
    }
    return triangles;
}

/// A mesh as a test knows it.
const PlainMesh = struct {
    handle: MeshHandle,
    triangles: []const Triangle,
    /// What its triangles' `material_id`s name: places in `PlainWorld.materials`.
    materials: []const usize,
    /// The block of textures a model brought. A plain mesh has none.
    texels: []const u32,
    is_there: bool = true,
};

/// An entity as a test knows it.
const PlainEntity = struct {
    handle: EntityHandle,
    mesh: usize,
    /// In place of the mesh's own.
    material: ?usize,
    mask: u8,
    transform: Affine3,
    is_there: bool = true,
};

/// A light without a mesh as a test knows it.
const PlainLight = struct {
    handle: LightHandle,
    ball: ShiningBall,
    is_there: bool = true,
};

/// A triangle that is a light of the table, where it stands in the world, with a point before its front.
const PlainLamp = struct {
    corners: [3]Vec,
    before: Vec,
    radiance: Vec,
};

/// WHAT A WORLD SHOULD HOLD, in plain lists beside it. Nothing is taken out of them, only marked as gone.
const PlainWorld = struct {
    const rays_a_check: usize = 10;
    const lamps_a_check: usize = 20;

    arena: Allocator,
    random: Random,
    /// As they were given last. The first few are `shared`.
    materials: ArrayList(Material) = .empty,
    /// Materials that stay, for plain meshes and in place of a mesh's own.
    shared: ArrayList(MaterialHandle) = .empty,
    meshes: ArrayList(PlainMesh) = .empty,
    entities: ArrayList(PlainEntity) = .empty,
    lights: ArrayList(PlainLight) = .empty,
    /// How many rays met something, and how many lamps of meshes were looked up.
    hit_count: u32 = 0,
    lamp_count: usize = 0,
    /// The pictures whose lamps were so many that there were lists of the near ones.
    list_count: usize = 0,

    fn between(self: *const PlainWorld, low: f32, high: f32) f32 {
        return low + (high - low) * self.random.float(f32);
    }

    fn pointWithin(self: *const PlainWorld, half: f32) Vec {
        return vec(self.between(-half, half), self.between(-half, half), self.between(-half, half));
    }

    /// A place not far from the middle: turned, stretched along each axis by itself, and half of the time mirrored.
    fn somePlace(self: *const PlainWorld) Affine3 {
        const side: f32 = if (self.random.boolean()) 1.0 else -1.0;
        const scale: Vec = vec(side * self.between(0.3, 1.6), self.between(0.3, 1.6), self.between(0.3, 1.6));
        return .fromTrs(self.pointWithin(2.0), self.pointWithin(3.1), scale);
    }

    fn someMask(self: *const PlainWorld) u8 {
        const masks = [_]u8{ 0xFF, 0x01, 0x02 };
        return masks[self.random.uintLessThan(usize, masks.len)];
    }

    fn someColour(self: *const PlainWorld) Vec {
        return vec(self.between(0.0, 1.0), self.between(0.0, 1.0), self.between(0.0, 1.0));
    }

    /// Half of the paints glow, and half of those are lights of the table.
    fn somePaint(self: *const PlainWorld) Material {
        const glows: bool = self.random.boolean();
        return .{
            .albedo = self.someColour(),
            .emission = if (glows) self.someColour() else vec(0.0, 0.0, 0.0),
            .roughness = self.between(0.0, 1.0),
            .glow = if (glows and self.random.boolean()) rk.glow_in_table else rk.glow_by_chance,
        };
    }

    fn someBall(self: *const PlainWorld) ShiningBall {
        return .{ .centre = self.pointWithin(3.0), .radius = self.between(0.0, 0.3), .intensity = self.someColour() };
    }

    /// A picture four texels wide in a block of textures, down to the block's end.
    fn somePicture(self: *const PlainWorld, row_count: u32) Vec {
        const column: u32 = self.random.uintLessThan(u32, rk.tex_atlas_width - 4);
        const row: u32 = self.random.uintLessThan(u32, row_count);
        return vec4(_f32(column), _f32(row), 4.0, _f32(row_count - row));
    }

    /// The triangles of the next mesh. No two in the world have one number, and each names a material by lot.
    fn someTriangles(
        self: *const PlainWorld,
        material_count: usize,
    ) ![]const Triangle {
        const triangles: []Triangle = switch (self.random.uintLessThan(u32, 3)) {
            0 => try bvtree.buildTorusMesh(self.arena, 0.6, 0.25, 3 + self.random.uintLessThan(u32, 10), 5, 0),
            1 => try bvtree.buildCrystalSpireMesh(self.arena, 0),
            else => try self.arena.dupe(Triangle, &boxTriangles(vec(0.5, 0.3, 0.8))),
        };
        for (triangles, 1000 * self.meshes.items.len..) |*triangle, number| {
            triangle.prim_id = _u32(number);
            triangle.material_id = _u32(self.random.uintLessThan(usize, material_count));
        }
        return triangles;
    }

    fn addShared(self: *PlainWorld, world: *RtWorld) !void {
        const paint: Material = self.somePaint();
        try self.materials.append(self.arena, paint);
        try self.shared.append(self.arena, try world.addMaterial(paint, null));
    }

    fn addMesh(self: *PlainWorld, world: *RtWorld) !void {
        // A list may name one material twice.
        const material_count: usize = 1 + self.random.uintLessThan(usize, 3);
        const materials: []usize = try self.arena.alloc(usize, material_count);
        const handles: []MaterialHandle = try self.arena.alloc(MaterialHandle, material_count);
        for (materials, handles) |*material, *handle| {
            material.* = self.random.uintLessThan(usize, self.shared.items.len);
            handle.* = self.shared.items[material.*];
        }
        const triangles: []const Triangle = try self.someTriangles(material_count);
        const mesh: MeshHandle = try world.addMesh(triangles, handles, .{});
        try self.meshes.append(self.arena, .{
            .handle = mesh,
            .triangles = triangles,
            .materials = materials,
            .texels = &.{},
        });
    }

    fn addModel(self: *PlainWorld, world: *RtWorld) !void {
        const row_count: u32 = 1 + self.random.uintLessThan(u32, 3);
        const texels: []u32 = try self.arena.alloc(u32, row_count * rk.tex_atlas_width);
        for (texels) |*texel| {
            texel.* = self.random.int(u32);
        }
        const material_count: usize = 1 + self.random.uintLessThan(usize, 2);
        const materials: []usize = try self.arena.alloc(usize, material_count);
        const first_material: usize = self.materials.items.len;
        for (materials, first_material..) |*material, place| {
            material.* = place;
            var paint: Material = self.somePaint();
            paint.glow = rk.glow_by_chance; // no light of the table has a picture on it
            paint.base_color_rect = self.somePicture(row_count);
            paint.mr_rect = self.somePicture(row_count);
            paint.emissive_rect = self.somePicture(row_count);
            try self.materials.append(self.arena, paint);
        }
        const triangles: []const Triangle = try self.someTriangles(material_count);
        const paints: []const Material = self.materials.items[first_material..];
        const mesh: MeshHandle = try world.addModel(triangles, paints, texels, .{});
        try self.meshes.append(self.arena, .{
            .handle = mesh,
            .triangles = triangles,
            .materials = materials,
            .texels = texels,
        });
    }

    /// One of the things that are there, by lot, or null when none is.
    fn pick(self: *const PlainWorld, comptime Thing: type, things: []const Thing) ?usize {
        if (things.len == 0) {
            return null;
        }
        const first: usize = self.random.uintLessThan(usize, things.len);
        for (0..things.len) |step| {
            const place: usize = (first + step) % things.len;
            if (things[place].is_there) {
                return place;
            }
        }
        return null;
    }

    fn spawn(self: *PlainWorld, world: *RtWorld) !void {
        const mesh: usize = self.pick(PlainMesh, self.meshes.items) orelse return;
        const wears_its_own: bool = self.random.uintLessThan(u32, 4) > 0;
        const material: ?usize = if (wears_its_own) null else self.random.uintLessThan(usize, self.shared.items.len);
        const options: SpawnOptions = .{
            .material = if (material) |place| self.shared.items[place] else null,
            .mask = self.someMask(),
        };
        const transform: Affine3 = self.somePlace();
        const entity: EntityHandle = try world.spawnEntity(self.meshes.items[mesh].handle, transform, options);
        try self.entities.append(self.arena, .{
            .handle = entity,
            .mesh = mesh,
            .material = material,
            .mask = options.mask,
            .transform = transform,
        });
    }

    fn move(self: *PlainWorld, world: *RtWorld) void {
        const place: usize = self.pick(PlainEntity, self.entities.items) orelse return;
        const entity: *PlainEntity = &self.entities.items[place];
        entity.transform = self.somePlace();
        world.setEntityTransform(entity.handle, entity.transform);
    }

    fn removeEntity(self: *PlainWorld, world: *RtWorld) void {
        const place: usize = self.pick(PlainEntity, self.entities.items) orelse return;
        world.removeEntity(self.entities.items[place].handle);
        self.entities.items[place].is_there = false;
    }

    /// Takes a mesh away, and first all that shows it.
    fn removeMesh(self: *PlainWorld, world: *RtWorld) void {
        const place: usize = self.pick(PlainMesh, self.meshes.items) orelse return;
        for (self.entities.items) |*entity| {
            if (entity.is_there and entity.mesh == place) {
                world.removeEntity(entity.handle);
                entity.is_there = false;
            }
        }
        const mesh: *PlainMesh = &self.meshes.items[place];
        if (mesh.texels.len > 0) {
            world.removeModel(mesh.handle);
        } else {
            world.removeMesh(mesh.handle);
        }
        mesh.is_there = false;
    }

    fn repaint(self: *PlainWorld, world: *RtWorld) void {
        const place: usize = self.random.uintLessThan(usize, self.shared.items.len);
        self.materials.items[place] = self.somePaint();
        world.setMaterial(self.shared.items[place], self.materials.items[place]);
    }

    fn addLight(self: *PlainWorld, world: *RtWorld) !void {
        const ball: ShiningBall = self.someBall();
        try self.lights.append(self.arena, .{ .handle = try world.addLight(ball), .ball = ball });
    }

    fn setLight(self: *PlainWorld, world: *RtWorld) void {
        const place: usize = self.pick(PlainLight, self.lights.items) orelse return;
        const light: *PlainLight = &self.lights.items[place];
        light.ball = self.someBall();
        world.setLight(light.handle, light.ball);
    }

    fn removeLight(self: *PlainWorld, world: *RtWorld) void {
        const place: usize = self.pick(PlainLight, self.lights.items) orelse return;
        world.removeLight(self.lights.items[place].handle);
        self.lights.items[place].is_there = false;
    }

    /// Does one thing to both, by lot.
    fn change(self: *PlainWorld, world: *RtWorld) !void {
        switch (self.random.uintLessThan(u32, 16)) {
            0, 1 => try self.addMesh(world),
            2 => try self.addModel(world),
            3, 4, 5, 6 => try self.spawn(world),
            7, 8 => self.move(world),
            9 => self.removeEntity(world),
            10 => self.removeMesh(world),
            11 => self.repaint(world),
            12, 13 => try self.addLight(world),
            14 => self.setLight(world),
            else => self.removeLight(world),
        }
    }

    /// WHAT RAYS BY LOT MEET, asked of the world, and of the kernels' own walk through what the pipe holds. The right
    /// answers come from every triangle of every entity, moved into the world and asked by itself.
    fn expectRays(self: *PlainWorld, world: *const RtWorld) !void {
        var triangles: ArrayList([]const Triangle) = .empty;
        for (self.meshes.items) |mesh| {
            try triangles.append(self.arena, mesh.triangles);
        }
        var shown: ArrayList(Instance) = .empty;
        for (self.entities.items, 0..) |entity, index| {
            try expectEqual(entity.is_there, world.contains(entity.handle));
            if (entity.is_there) {
                const instance: Instance = .init(entity.transform, _u32(entity.mesh), _u32(index), 0, entity.mask);
                try shown.append(self.arena, instance);
            }
        }
        for (0..rays_a_check) |_| {
            const from: Vec = normalize3(self.pointWithin(1.0)) * splat(8.0);
            const along: Vec = self.pointWithin(2.0) - from;
            const ray: TraceRay = .{ .origin = from, .dir = along, .t_far = self.between(0.7, 2.0) };
            const mask: u8 = self.someMask();
            const right: ?Hit = bvtree.traceInstancedBruteForce(
                .closest,
                .robust_pluecker,
                .none,
                triangles.items,
                shown.items,
                ray,
                mask,
            );
            const found: ?RayHit = world.raycast(ray, mask);
            const by_kernels: rk.GpuHit = rk.traceQbvh8Gpu(
                .closest,
                .robust_pluecker,
                .none,
                rk.g.P.tlas_root,
                rk.g.P.node_count,
                rk.g.P.tlas_enabled != 0,
                mask,
                ray,
            );
            const should_hit: bool = right != null;
            try expectEqual(should_hit, found != null);
            try expectEqual(should_hit, world.occluded(ray, mask));
            try expectEqual(should_hit, by_kernels.hit);
            if (right) |hit| {
                self.hit_count += 1;
                try self.expectHit(world, ray, hit, found.?, by_kernels);
            }
        }
    }

    /// One ray's two answers beside the right one: one entity, one triangle, one material, one place.
    fn expectHit(
        self: *const PlainWorld,
        world: *const RtWorld,
        ray: TraceRay,
        right: Hit,
        found: RayHit,
        by_kernels: rk.GpuHit,
    ) !void {
        const entity: PlainEntity = self.entities.items[right.instance_id];
        const mesh: PlainMesh = self.meshes.items[entity.mesh];
        const triangle: Triangle = mesh.triangles[right.prim_index];
        const material: Material = self.materials.items[entity.material orelse mesh.materials[triangle.material_id]];
        const a: Vec = entity.transform.transformPoint(triangle.v0);
        const b: Vec = entity.transform.transformPoint(triangle.v1);
        const c: Vec = entity.transform.transformPoint(triangle.v2);

        try expect(found.entity.eql(entity.handle));
        try expectEqual(triangle.prim_id, found.prim_id);
        try expect(std.meta.eql(material, world.materialOf(found.material)));
        try expectApproxEqAbs(right.t, found.distance, 1.0e-4);
        const by_corners: Vec = a * splat(1.0 - found.u - found.v) + b * splat(found.u) + c * splat(found.v);
        try expect(distance3(by_corners, found.position) < 1.0e-3);
        try expect(@abs(dot3(normalize3(cross(b - a, c - a)), found.normal)) > 0.9999);
        try expect(dot3(found.normal, ray.dir) <= 0.0);

        const words: []const u32 = rk.g.B.prim_meta[by_kernels.tri_index * bvtree.tri_meta_words ..][0..2];
        const material_number: u32 = if (by_kernels.material_override > 0)
            by_kernels.material_override - 1
        else
            words[1] & 0xFFFF;
        const rows: []const Vec = rk.g.B.materials[material_number * rk.material_vec4s ..][0..4];
        const right_rows: [rk.material_vec4s]Vec = material.pack();
        try expectEqual(entity.handle.index, by_kernels.instance_id);
        try expectEqual(triangle.prim_id, words[0]);
        try expectApproxEqAbs(right.t, by_kernels.t, 1.0e-4);
        for (right_rows[0..4], rows) |right_row, row| {
            try expect(std.meta.eql(right_row, row));
        }
    }

    /// THE TABLE OF LIGHTS the kernels are told of has every lamp that stands in the world, once, and every light
    /// without a mesh, and nothing else. The lamps are looked up by lot. The lists of the near ones lie there as the
    /// world has them.
    fn expectLights(self: *PlainWorld, world: *const RtWorld) !void {
        const count: u32 = rk.g.P.light_count;
        const sent: []const Vec = rk.g.B.instances[rk.g.P.light_base..][0 .. count * rk.light_vec4s];
        const rows: []const [rk.light_vec4s]Vec = @ptrCast(sent);
        const P: *const rk.Params = &rk.g.P;
        const place_count: u32 = P.near_count_x * P.near_count_y * P.near_count_z;
        try expect((place_count > 0) == (count > 16));
        const lists: []const Vec = rk.g.B.instances[P.near_base..][0 .. place_count * rk.near_vec4s];
        for (world.near_lamps.rows.items[0..lists.len], lists) |right_row, row| {
            try expect(std.meta.eql(right_row, row));
        }
        self.list_count += @intFromBool(place_count > 0);
        var right_count: usize = 0;
        for (self.lights.items) |light| {
            if (!light.is_there) {
                continue;
            }
            right_count += 1;
            var times_found: u32 = 0;
            for (rows) |row| {
                const is_there: bool = distance3(row[1], light.ball.centre) == 0.0;
                const is_as_large: bool = row[1][3] == light.ball.radius;
                const its_light: Vec = vec(row[3][1], row[3][2], row[3][3]);
                const is_as_bright: bool = distance3(its_light, light.ball.intensity) == 0.0;
                times_found += @intFromBool(is_there and is_as_large and is_as_bright);
            }
            try expectEqual(1, times_found);
        }

        var lamps: ArrayList(PlainLamp) = .empty;
        for (self.entities.items) |entity| {
            if (!entity.is_there) {
                continue;
            }
            const mesh: PlainMesh = self.meshes.items[entity.mesh];
            for (mesh.triangles) |triangle| {
                const material_place: usize = entity.material orelse mesh.materials[triangle.material_id];
                const material: Material = self.materials.items[material_place];
                if (material.glow != rk.glow_in_table) {
                    continue;
                }
                // A point before the triangle in its mesh shows which side is its front in the world.
                const middle: Vec = (triangle.v0 + triangle.v1 + triangle.v2) / splat(3.0);
                const normal: Vec = normalize3(cross(triangle.v1 - triangle.v0, triangle.v2 - triangle.v0));
                try lamps.append(self.arena, .{
                    .corners = .{
                        entity.transform.transformPoint(triangle.v0),
                        entity.transform.transformPoint(triangle.v1),
                        entity.transform.transformPoint(triangle.v2),
                    },
                    .before = entity.transform.transformPoint(middle + normal),
                    .radiance = material.emission,
                });
            }
        }
        right_count += lamps.items.len;
        // A light that went left its row behind, a dark one, until another takes its place.
        const left_count: usize = if (right_count > 0) world.lights.free.items.len else 0;
        try expectEqual(right_count + left_count, count);
        var dark_count: usize = 0;
        for (rows) |row| {
            const is_at_zero: bool = distance3(row[1], splat(0.0)) == 0.0;
            dark_count += @intFromBool(is_at_zero and row[0][2] == 0.0 and row[3][1] + row[3][2] + row[3][3] == 0.0);
        }
        try expectEqual(left_count, dark_count);
        for (0..@min(lamps.items.len, lamps_a_check)) |_| {
            const lamp: PlainLamp = lamps.items[self.random.uintLessThan(usize, lamps.items.len)];
            const middle: Vec = (lamp.corners[0] + lamp.corners[1] + lamp.corners[2]) / splat(3.0);
            var times_found: u32 = 0;
            for (rows) |row| {
                const corner: Vec = row[1];
                const edge_1: Vec = vec(row[1][3], row[2][0], row[2][1]);
                const edge_2: Vec = vec(row[2][2], row[2][3], row[3][0]);
                const row_middle: Vec = corner + (edge_1 + edge_2) / splat(3.0);
                const has_its_light: bool = distance3(vec(row[3][1], row[3][2], row[3][3]), lamp.radiance) == 0.0;
                if (has_its_light and distance3(middle, row_middle) < 1.0e-4) {
                    times_found += 1;
                    try expect(dot3(cross(edge_1, edge_2), lamp.before - middle) > 0.0);
                    for ([_]Vec{ corner, corner + edge_1, corner + edge_2 }) |row_corner| {
                        const to_corners: Vec = vec(
                            distance3(row_corner, lamp.corners[0]),
                            distance3(row_corner, lamp.corners[1]),
                            distance3(row_corner, lamp.corners[2]),
                        );
                        try expect(@min(to_corners[0], to_corners[1], to_corners[2]) < 1.0e-4);
                    }
                }
            }
            try expectEqual(1, times_found);
            self.lamp_count += 1;
        }
    }

    /// Each picture of each model's materials, looked at in the kernels' own way, shows the model's own texels.
    fn expectPictures(self: *const PlainWorld, world: *const RtWorld) !void {
        for (self.meshes.items) |mesh| {
            if (!mesh.is_there or mesh.texels.len == 0) {
                continue;
            }
            for (mesh.materials, world.meshes.at(mesh.handle).materials) |place, handle| {
                const given: [rk.material_vec4s]Vec = self.materials.items[place].pack();
                const sent: []const Vec = rk.g.B.materials[handle.index * rk.material_vec4s ..][0..rk.material_vec4s];
                for (given[4..], sent[4..]) |given_picture, sent_picture| {
                    const first_column: u32 = @trunc(given_picture[0]);
                    const first_row: u32 = @trunc(given_picture[1]);
                    const row_count: u32 = @trunc(given_picture[3]);
                    const column: u32 = self.random.uintLessThan(u32, 4);
                    const row: u32 = self.random.uintLessThan(u32, row_count);
                    const texel: u32 = mesh.texels[(first_row + row) * rk.tex_atlas_width + first_column + column];
                    const uv: Vec = vec((_f32(column) + 0.5) / 4.0, (_f32(row) + 0.5) / _f32(row_count), 0.0);
                    const color: Vec = rk.sampleAtlasBilinear(sent_picture, uv, false);
                    try expectApproxEqAbs(_f32(texel & 0xFF) / 255.0, color[0], 1.0e-3);
                    try expectApproxEqAbs(_f32((texel >> 8) & 0xFF) / 255.0, color[1], 1.0e-3);
                    try expectApproxEqAbs(_f32((texel >> 16) & 0xFF) / 255.0, color[2], 1.0e-3);
                }
            }
        }
    }
};

/// WHAT IS IN A WORLD, counted: living things, and the runs and places taken in the three buffers.
const Census = struct {
    textures: usize,
    materials: usize,
    material_users: usize,
    meshes: usize,
    entities: usize,
    lights: usize,
    instances: usize,
    runs: [3]u32,
    places: [3]u32,

    fn of(world: *const RtWorld) Census {
        var users: usize = 0;
        for (world.materials.slots.items) |slot| {
            if (slot.value) |material| {
                users += material.user_count;
            }
        }
        var runs: [3]u32 = undefined;
        var taken: [3]u32 = undefined;
        for ([_]*const Places{ &world.node_places, &world.triangle_places, &world.row_places }, 0..) |places, index| {
            runs[index] = places.taken_count;
            taken[index] = places.length;
            for (places.free.items) |run| {
                taken[index] -= run.count;
            }
        }
        return .{
            .textures = world.textures.slots.items.len - world.textures.free.items.len,
            .materials = world.materials.slots.items.len - world.materials.free.items.len,
            .material_users = users,
            .meshes = world.meshes.slots.items.len - world.meshes.free.items.len,
            .entities = world.entities.slots.items.len - world.entities.free.items.len,
            .lights = world.lights.slots.items.len - world.lights.free.items.len,
            .instances = world.instances.items.len,
            .runs = runs,
            .places = taken,
        };
    }
};

test "raytracer world: whatever comes, moves and goes, rays meet what each triangle asked by itself says" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    var prng: DefaultPrng = .init(0x5EED);
    var plain: PlainWorld = .{ .arena = arena_state.allocator(), .random = prng.random() };
    var world: RtWorld = .init(testing_allocator);
    defer world.deinit();
    var pipe: TestPipe = .init(testing_allocator);
    defer pipe.deinit();

    for (0..4) |_| {
        try plain.addShared(&world);
    }
    for (0..60) |_| {
        for (0..4) |_| {
            try plain.change(&world);
        }
        // A game may ask its world something before the last changes of a picture.
        if (plain.random.boolean()) {
            try world.refresh();
            try plain.change(&world);
        }
        try world.refresh();
        _ = try pipe.send(&world);
        try plain.expectRays(&world);
        try plain.expectPictures(&world);
        try plain.expectLights(&world);
    }
    // Enough of the 600 rays met something, enough lamps were looked up and there were lists of them often enough for
    // this to say much.
    try expect(plain.hit_count > 150 and plain.lamp_count > 500 and plain.list_count > 25);

    // All goes, and what it had is free again. The top alone keeps its room.
    while (plain.pick(PlainMesh, plain.meshes.items) != null) {
        plain.removeMesh(&world);
    }
    while (plain.pick(PlainLight, plain.lights.items) != null) {
        plain.removeLight(&world);
    }
    try world.refresh();
    _ = try pipe.send(&world);
    try plain.expectRays(&world);
    try plain.expectLights(&world);
    try expectEqual(Census{
        .textures = 0,
        .materials = 4,
        .material_users = 0,
        .meshes = 0,
        .entities = 0,
        .lights = 0,
        .instances = 0,
        .runs = .{ 1, 0, 0 },
        .places = .{ world.top_room, 0, 0 },
    }, Census.of(&world));
    try expect(!warned_walk_cut_short);
}

test "raytracer world: the GPU is told only what has changed" {
    var world: RtWorld = .init(testing_allocator);
    defer world.deinit();
    var pipe: TestPipe = .init(testing_allocator);
    defer pipe.deinit();
    const torus: []Triangle = try bvtree.buildTorusMesh(testing_allocator, 0.6, 0.25, 12, 8, 0);
    defer testing_allocator.free(torus);
    const paint: MaterialHandle = try world.addMaterial(.{}, null);
    const mesh: MeshHandle = try world.addMesh(torus, &.{paint}, .{});
    const first: EntityHandle = try world.spawnEntity(mesh, .identity, .{});
    _ = try world.spawnEntity(mesh, .fromTranslation(vec(3.0, 0.0, 0.0)), .{});

    // The material; the mesh's nodes, corners and words; the top's nodes, and where things stand.
    try world.refresh();
    try expectEqual(6, (try pipe.send(&world)).len);

    // Nothing moved, or only to where it stood.
    try world.refresh();
    try expectEqual(0, (try pipe.send(&world)).len);
    world.setEntityTransform(first, .identity);
    try world.refresh();
    try expectEqual(0, (try pipe.send(&world)).len);

    // One thing moved: the top, and where things stand.
    world.setEntityTransform(first, .fromTranslation(vec(0.0, 1.0, 0.0)));
    try world.refresh();
    const moved: []const Write = try pipe.send(&world);
    try expectEqual(2, moved.len);
    try expect(moved[0] == .nodes and moved[1] == .instances);
    try expectEqual(world.top.nodes.len * bvtree.qbvh8_node_words, moved[0].nodes.data.len);

    // Another paint, and nothing else.
    world.setMaterial(paint, .{ .roughness = 0.5 });
    const painted: []const Write = try pipe.send(&world);
    try expectEqual(1, painted.len);
    try expect(painted[0] == .materials);

    // More entities than there is room for: a longer buffer for them, but the mesh stays where it is.
    const room: u32 = world.instance_room;
    for (0..room) |index| {
        _ = try world.spawnEntity(mesh, .fromTranslation(vec(_f32(index), 4.0, 0.0)), .{});
    }
    try world.refresh();
    const spawned: []const Write = try pipe.send(&world);
    try expect(world.instance_room > room);
    try expectEqual(2, spawned.len);
    try expect(spawned[0] == .nodes and spawned[1] == .instances);

    // A new pipe has nothing.
    world.markAllUnsent();
    try expectEqual(6, (try pipe.send(&world)).len);
}

/// The last two of the writes are the whole table of lights and all the lists.
fn expectAllLights(world: *const RtWorld, writes: []const Write) !void {
    const table: Write.Vecs = writes[writes.len - 2].instances;
    const lists: Write.Vecs = writes[writes.len - 1].instances;
    try expectEqual(world.instance_room * bvtree.instance_vec4s, table.offset);
    try expectEqual(world.light_table.len * rk.light_vec4s, table.data.len);
    try expectEqual(rk.g.P.near_base, lists.offset);
    try expectEqual(world.near_lamps.rows.items.len, lists.data.len);
}

test "raytracer world: the table of lights is made and sent when a light has changed, and only then" {
    var world: RtWorld = .init(testing_allocator);
    defer world.deinit();
    var pipe: TestPipe = .init(testing_allocator);
    defer pipe.deinit();
    const box: [12]Triangle = boxTriangles(vec(0.5, 0.5, 0.5));
    const paint: MaterialHandle = try world.addMaterial(.{}, null);
    const glow: Material = .{ .emission = splat(2.0), .glow = rk.glow_in_table };
    const lamp_paint: MaterialHandle = try world.addMaterial(glow, null);
    const mesh: MeshHandle = try world.addMesh(&box, &.{paint}, .{});
    const crate: EntityHandle = try world.spawnEntity(mesh, .identity, .{});
    const lamp: EntityHandle = try world.spawnEntity(mesh, .identity, .{ .material = lamp_paint });
    const torch: LightHandle = try world.addLight(.{ .centre = vec(0.0, 3.0, 0.0), .intensity = splat(1.0) });

    // Two materials, the mesh's three parts, the top's two, and the table: the box's six square metres of light 2, and
    // a point that sends 1 every way, which is 4 pi. A new pipe has none of it.
    try world.refresh();
    try expectEqual(8, (try pipe.send(&world)).len);
    world.markAllUnsent();
    try expectEqual(8, (try pipe.send(&world)).len);
    try expectEqual(13, rk.g.P.light_count);
    try expectApproxEqAbs(12.0 + 4.0, rk.g.P.light_power, 1.0e-4);

    // What is no lamp may come, move, go and change its paint.
    world.setEntityTransform(crate, .fromTranslation(vec(2.0, 0.0, 0.0)));
    world.setMaterial(paint, .{ .emission = splat(1.0) });
    world.removeEntity(try world.spawnEntity(mesh, .identity, .{}));
    try world.refresh();
    try expectEqual(3, (try pipe.send(&world)).len); // the material, the top, where things stand

    // The lamp grows to twice its size, and the table goes behind the entities.
    world.setEntityTransform(lamp, .fromScale(splat(2.0)));
    try world.refresh();
    const grown: []const Write = try pipe.send(&world);
    try expectEqual(3, grown.len);
    try expectEqual(rk.g.P.light_base, grown[2].instances.offset);
    try expectEqual(13 * rk.light_vec4s, grown[2].instances.data.len);
    try expectApproxEqAbs(48.0 + 4.0, rk.g.P.light_power, 1.0e-3);

    // Its paint flickers, the torch is carried, and what shines without a mesh leaves the trees alone.
    world.setMaterial(lamp_paint, .{ .emission = splat(1.0), .glow = rk.glow_in_table });
    try world.refresh();
    const flickered: []const Write = try pipe.send(&world);
    try expectEqual(2, flickered.len);
    try expect(flickered[0] == .materials and flickered[1] == .instances);
    var carried: ShiningBall = world.lightOf(torch);
    carried.centre = vec(1.0, 3.0, 0.0);
    world.setLight(torch, carried);
    try world.refresh();
    const moved: []const Write = try pipe.send(&world);
    try expectEqual(1, moved.len);
    try expectEqual(rk.g.P.light_base, moved[0].instances.offset);
    try expectApproxEqAbs(24.0 + 4.0, rk.g.P.light_power, 1.0e-3);

    // Squeezed flat it is no lamp, and neither is it when its paint stops being one.
    world.setEntityTransform(lamp, .fromScale(vec(1.0, 0.0, 1.0)));
    try world.refresh();
    _ = try pipe.send(&world);
    try expectEqual(1, rk.g.P.light_count);
    world.setEntityTransform(lamp, .identity);
    try world.refresh();
    _ = try pipe.send(&world);
    try expectEqual(13, rk.g.P.light_count);
    for ([_]Material{ .{ .emission = splat(1.0) }, glow }, [_]u32{ 1, 13 }) |other_paint, light_count| {
        world.setMaterial(lamp_paint, other_paint);
        try world.refresh();
        _ = try pipe.send(&world);
        try expectEqual(light_count, rk.g.P.light_count);
    }

    // More lights than there is room for: a longer buffer, which wants the entities again.
    const room: u32 = world.light_room;
    while (world.lights.slots.items.len <= room) {
        _ = try world.addLight(.{ .centre = vec(0.0, 4.0, 0.0), .intensity = splat(1.0) });
    }
    try world.refresh();
    // Now there are more than a path looks at, so the places get their lists, behind the table.
    const added: []const Write = try pipe.send(&world);
    try expect(world.light_room > room);
    try expectEqual(4, added.len);
    try expect(added[0] == .nodes and added[1].instances.offset == 0);
    const place_count: usize = world.near_lamps.placeCount();
    try expectEqual(rk.g.P.near_base, added[3].instances.offset);
    try expectEqual(place_count * rk.near_vec4s, added[3].instances.data.len);

    // The torch flickers, and only the table goes. Carried on, it takes the lists of some places along.
    carried.intensity = splat(1.4);
    world.setLight(torch, carried);
    try world.refresh();
    try expectEqual(1, (try pipe.send(&world)).len);
    carried.centre = vec(1.0, 3.0, 0.4);
    world.setLight(torch, carried);
    try world.refresh();
    const with_lists: []const Write = try pipe.send(&world);
    try expect(with_lists.len > 1);
    try expectEqual(rk.g.P.light_base, with_lists[0].instances.offset);
    try expect(with_lists[1].instances.offset >= rk.g.P.near_base);

    // More entities than there is room for, and room enough for their tree, where a large mesh was: the table and the
    // lists lie elsewhere, and go again though no light has changed.
    const torus: []Triangle = try bvtree.buildTorusMesh(testing_allocator, 0.6, 0.25, 24, 16, 0);
    defer testing_allocator.free(torus);
    world.removeMesh(try world.addMesh(torus, &.{paint}, .{}));
    try world.refresh();
    _ = try pipe.send(&world);
    const node_words: u32 = world.budget(1).node_words;
    const entity_room: u32 = world.instance_room;
    for (0..entity_room) |_| {
        _ = try world.spawnEntity(mesh, .identity, .{});
    }
    try world.refresh();
    const spawned: []const Write = try pipe.send(&world);
    try expect(world.instance_room > entity_room);
    try expectEqual(node_words, world.budget(1).node_words);
    try expectEqual(4, spawned.len); // the top's two, the table, the lists
    try expectAllLights(&world, spawned);
    // And a new pipe has none of it, whatever another one was sent.
    world.markAllUnsent();
    try expectAllLights(&world, try pipe.send(&world));

    // All are switched off: there is no light to draw, and no table and no list to send.
    for (0..world.lights.slots.items.len) |index| {
        world.setLight(world.lights.handleAt(_u32(index)), .{ .centre = splat(0.0), .intensity = splat(0.0) });
    }
    world.setMaterial(lamp_paint, .{ .glow = rk.glow_in_table });
    try world.refresh();
    const dark: []const Write = try pipe.send(&world);
    try expectEqual(1, dark.len);
    try expect(dark[0] == .materials);
    try expectEqual(0, rk.g.P.light_count);
    try expectEqual(0, rk.g.P.near_count_x);
}

test "raytracer world: the first light that is lit makes room for the lists, and where things stand goes again" {
    var world: RtWorld = .init(testing_allocator);
    defer world.deinit();
    var pipe: TestPipe = .init(testing_allocator);
    defer pipe.deinit();
    const box: [12]Triangle = boxTriangles(vec(0.5, 0.5, 0.5));
    const paint: MaterialHandle = try world.addMaterial(.{}, null);
    _ = try world.spawnEntity(try world.addMesh(&box, &.{paint}, .{}), .identity, .{});
    var ball: ShiningBall = .{ .centre = vec(0.0, 3.0, 0.0), .intensity = splat(0.0) };
    const first: LightHandle = try world.addLight(ball);
    for (0..19) |_| {
        _ = try world.addLight(ball);
    }
    try world.refresh();
    _ = try pipe.send(&world);
    try expectEqual(0, rk.g.P.light_count);

    const light_room: u32 = world.light_room;
    ball.intensity = splat(1.0);
    world.setLight(first, ball);
    try world.refresh();
    const lit: []const Write = try pipe.send(&world);
    try expectEqual(light_room, world.light_room);
    try expectEqual(20, rk.g.P.light_count);
    try expectEqual(4, lit.len); // the top's two, the table, the lists
    try expectEqual(0, lit[1].instances.offset);
}

test "raytracer world: a lamp whose triangles are split between the leaves of its tree shines once" {
    const slats: []Triangle = try bvtree.buildDiagonalSlatsMesh(testing_allocator);
    defer testing_allocator.free(slats);
    var world: RtWorld = .init(testing_allocator);
    defer world.deinit();
    const glow: Material = .{ .emission = splat(1.0), .glow = rk.glow_in_table };
    const paint: MaterialHandle = try world.addMaterial(glow, null);
    for (slats) |*slat| {
        slat.material_id = 0;
    }
    const mesh: MeshHandle = try world.addMesh(slats, &.{paint}, .{ .quality = .high });
    try expect(world.trees.items[mesh.index].prims.len > slats.len);
    var area: f32 = 0.0;
    for (slats) |slat| {
        area += 0.5 * length3(cross(slat.v1 - slat.v0, slat.v2 - slat.v0));
    }
    for (1..3) |entity_count| {
        _ = try world.spawnEntity(mesh, .fromTranslation(vec(_f32(entity_count), 0.0, 0.0)), .{});
        try world.refresh();
        try expectEqual(entity_count * slats.len, world.light_table.len);
        try expectApproxEqAbs(_f32(entity_count) * area, world.light_power, 1.0e-3 * area);
    }
}

test "raytracer world: an old handle never names what stands in its place now" {
    var world: RtWorld = .init(testing_allocator);
    defer world.deinit();
    const box: [12]Triangle = boxTriangles(vec(0.5, 0.5, 0.5));
    const paint: MaterialHandle = try world.addMaterial(.{}, null);
    const mesh: MeshHandle = try world.addMesh(&box, &.{paint}, .{});
    const first: EntityHandle = try world.spawnEntity(mesh, .identity, .{});
    world.removeEntity(first);
    try expect(!world.contains(first));
    const second: EntityHandle = try world.spawnEntity(mesh, .identity, .{});
    try expectEqual(first.index, second.index);
    try expect(!first.eql(second));
    try expect(!world.contains(first));
    try expect(world.contains(second));

    // The compiler refuses one kind's handle where another's belongs.
    try expect(MeshHandle != MaterialHandle);
    try expect(MeshHandle != EntityHandle);
    try expect(MaterialHandle != TexturesHandle);
}

test "raytracer world: an entity remembers where it stood in the last picture" {
    var world: RtWorld = .init(testing_allocator);
    defer world.deinit();
    var pipe: TestPipe = .init(testing_allocator);
    defer pipe.deinit();
    const box: [12]Triangle = boxTriangles(vec(0.5, 0.5, 0.5));
    const paint: MaterialHandle = try world.addMaterial(.{}, null);
    const mesh: MeshHandle = try world.addMesh(&box, &.{paint}, .{});
    const here: Affine3 = .fromTranslation(vec(1.0, 0.0, 0.0));
    const there: Affine3 = .fromTranslation(vec(2.0, 0.0, 0.0));
    const entity: EntityHandle = try world.spawnEntity(mesh, here, .{});
    try expect(std.meta.eql(here, world.lastEntityTransform(entity)));
    try world.refresh();
    _ = try pipe.send(&world);

    world.setEntityTransform(entity, there);
    try world.refresh();
    try expect(std.meta.eql(there, world.entityTransform(entity)));
    try expect(std.meta.eql(here, world.lastEntityTransform(entity)));
    _ = try pipe.send(&world);
    try expect(std.meta.eql(there, world.lastEntityTransform(entity)));
}

test "raytracer world: what is squeezed flat or sent nowhere is not seen, and comes back as it was" {
    const saved_log_level: std.log.Level = std.testing.log_level;
    std.testing.log_level = .err; // the warning is what is asked for: a passing test stays silent
    defer std.testing.log_level = saved_log_level;
    warned_no_place = false;

    var world: RtWorld = .init(testing_allocator);
    defer world.deinit();
    const box: [12]Triangle = boxTriangles(vec(0.5, 0.5, 0.5));
    const paint: MaterialHandle = try world.addMaterial(.{}, null);
    const mesh: MeshHandle = try world.addMesh(&box, &.{paint}, .{});
    const down: TraceRay = .{ .origin = vec(0.1, 5.0, 0.2), .dir = vec(0.0, -1.0, 0.0) };
    const entity: EntityHandle = try world.spawnEntity(mesh, .identity, .{ .mask = 0x02 });
    try world.refresh();
    try expect(world.raycast(down, 0x02) != null);
    try expect(world.raycast(down, 0x01) == null);

    // Flat.
    world.setEntityTransform(entity, .fromScale(vec(1.0, 0.0, 1.0)));
    try world.refresh();
    try expect(world.raycast(down, 0xFF) == null);

    // And up again, one higher: seen by the rays that saw it before, and by no others.
    const one_up: Affine3 = .fromTranslation(vec(0.0, 1.0, 0.0));
    world.setEntityTransform(entity, one_up);
    try world.refresh();
    try expectApproxEqAbs(3.5, world.raycast(down, 0x02).?.distance, 1.0e-5);
    try expect(world.raycast(down, 0x01) == null);

    // Nowhere: it stays where it was.
    for ([_]f32{ nan(f32), inf(f32), 1.0e20 }) |wild| {
        world.setEntityTransform(entity, .fromTranslation(vec(0.0, wild, 0.0)));
        try expect(std.meta.eql(one_up, world.entityTransform(entity)));
    }
    try expect(warned_no_place);

    // Spawned nowhere: not seen until it stands somewhere.
    const lost: EntityHandle = try world.spawnEntity(mesh, .fromTranslation(vec(nan(f32), 0.0, 0.0)), .{});
    try world.refresh();
    try expect(world.raycast(down, 0xFF).?.entity.eql(entity));
    world.setEntityTransform(lost, .fromTranslation(vec(0.0, 3.0, 0.0)));
    try world.refresh();
    try expect(world.raycast(down, 0xFF).?.entity.eql(lost));
}

test "raytracer world: a mesh a tenth of a millimetre wide, shown a thousand times larger, has its normals" {
    var world: RtWorld = .init(testing_allocator);
    defer world.deinit();
    const box: [12]Triangle = boxTriangles(vec(5.0e-5, 5.0e-5, 5.0e-5));
    const paint: MaterialHandle = try world.addMaterial(.{}, null);
    const mesh: MeshHandle = try world.addMesh(&box, &.{paint}, .{});
    _ = try world.spawnEntity(mesh, .fromScale(splat(1000.0)), .{});
    try world.refresh();
    const sideways: TraceRay = .{ .origin = vec(3.0, 0.01, 0.02), .dir = vec(-1.0, 0.0, 0.0) };
    const hit: RayHit = world.raycast(sideways, 0xFF) orelse return error.TestUnexpectedResult;
    try expectApproxEqAbs(2.95, hit.distance, 1.0e-4);
    try expect(distance3(vec(1.0, 0.0, 0.0), hit.normal) < 1.0e-4);
}

/// The nearest point of a triangle, by which of its seven regions the point lies over: another way than
/// `distanceSqToTriangle`'s (C. Ericson, Real-Time Collision Detection, 5.1.5).
fn nearestOnTriangle(point: Vec, a: Vec, b: Vec, c: Vec) Vec {
    const ab: Vec = b - a;
    const ac: Vec = c - a;
    const along_ab_from_a: f32 = dot3(ab, point - a);
    const along_ac_from_a: f32 = dot3(ac, point - a);
    if (along_ab_from_a <= 0.0 and along_ac_from_a <= 0.0) {
        return a;
    }
    const along_ab_from_b: f32 = dot3(ab, point - b);
    const along_ac_from_b: f32 = dot3(ac, point - b);
    if (along_ab_from_b >= 0.0 and along_ac_from_b <= along_ab_from_b) {
        return b;
    }
    const along_ab_from_c: f32 = dot3(ab, point - c);
    const along_ac_from_c: f32 = dot3(ac, point - c);
    if (along_ac_from_c >= 0.0 and along_ab_from_c <= along_ac_from_c) {
        return c;
    }
    const over_c: f32 = along_ab_from_a * along_ac_from_b - along_ab_from_b * along_ac_from_a;
    if (over_c <= 0.0 and along_ab_from_a >= 0.0 and along_ab_from_b <= 0.0) {
        return a + ab * splat(along_ab_from_a / (along_ab_from_a - along_ab_from_b));
    }
    const over_b: f32 = along_ab_from_c * along_ac_from_a - along_ab_from_a * along_ac_from_c;
    if (over_b <= 0.0 and along_ac_from_a >= 0.0 and along_ac_from_c <= 0.0) {
        return a + ac * splat(along_ac_from_a / (along_ac_from_a - along_ac_from_c));
    }
    const over_a: f32 = along_ab_from_b * along_ac_from_c - along_ab_from_c * along_ac_from_b;
    const beyond_b: f32 = along_ac_from_b - along_ab_from_b;
    const beyond_c: f32 = along_ab_from_c - along_ac_from_c;
    if (over_a <= 0.0 and beyond_b >= 0.0 and beyond_c >= 0.0) {
        return b + (c - b) * splat(beyond_b / (beyond_b + beyond_c));
    }
    const all: f32 = over_a + over_b + over_c;
    return a + ab * splat(over_b / all) + ac * splat(over_c / all);
}

test "raytracer world: how far a point is from a triangle, said two ways" {
    var prng: DefaultPrng = .init(0x7219);
    const random: Random = prng.random();
    for (0..2000) |_| {
        // Three corners and the point.
        var places: [4]Vec = undefined;
        for (&places) |*place| {
            place.* = vec(random.float(f32), random.float(f32), random.float(f32)) * splat(4.0);
        }
        const point: Vec = places[3];
        const nearest: Vec = nearestOnTriangle(point, places[0], places[1], places[2]);
        const said: f32 = @sqrt(distanceSqToTriangle(point, .{ places[0], places[1], places[2] }));
        try expectApproxEqAbs(distance3(point, nearest), said, 1.0e-3);
    }
}

test "raytracer world: a sphere finds every surface within its radius, once, and no other" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    var prng: DefaultPrng = .init(0xB0B);
    var plain: PlainWorld = .{ .arena = arena_state.allocator(), .random = prng.random() };
    var world: RtWorld = .init(testing_allocator);
    defer world.deinit();
    try plain.addShared(&world);
    for (0..5) |_| {
        try plain.addMesh(&world);
    }
    for (0..14) |_| {
        try plain.spawn(&world);
    }
    try world.refresh();

    var found: ArrayList(EntityHandle) = .empty;
    defer found.deinit(testing_allocator);
    var found_count: usize = 0;
    var missed_count: usize = 0;
    for (0..400) |_| {
        const center: Vec = plain.pointWithin(3.5);
        const radius: f32 = plain.between(0.02, 1.2);
        const mask: u8 = plain.someMask();
        found.clearRetainingCapacity();
        try world.sphereOverlap(testing_allocator, center, radius, mask, &found);
        for (plain.entities.items) |entity| {
            var nearest: f32 = inf(f32);
            for (plain.meshes.items[entity.mesh].triangles) |triangle| {
                const a: Vec = entity.transform.transformPoint(triangle.v0);
                const b: Vec = entity.transform.transformPoint(triangle.v1);
                const c: Vec = entity.transform.transformPoint(triangle.v2);
                nearest = @min(nearest, distance3(center, nearestOnTriangle(center, a, b, c)));
            }
            var times_found: usize = 0;
            for (found.items) |handle| {
                times_found += @intFromBool(handle.eql(entity.handle));
            }
            const is_asked_for: bool = (entity.mask & mask) != 0;
            const should_be_found: bool = is_asked_for and nearest <= radius;
            const is_at_the_rim: bool = @abs(nearest - radius) < 1.0e-4; // rounding decides
            if (!is_at_the_rim) {
                try expectEqual(@intFromBool(should_be_found), times_found);
                found_count += times_found;
                missed_count += @intFromBool(is_asked_for and !should_be_found);
            }
        }
    }
    try expect(found_count > 20 and missed_count > 20);
}

test "raytracer world: places are given out once, grow when they must, and are whole again when all come back" {
    const most_places: u32 = 300;
    var places: Places = .{ .most = most_places };
    defer places.deinit(testing_allocator);
    // Whose each place is. 0 is nobody.
    var owners: [most_places]u32 = @splat(0);
    var taken: ArrayList(Places.Run) = .empty;
    defer taken.deinit(testing_allocator);
    var prng: DefaultPrng = .init(71);
    const random: Random = prng.random();
    var refused_count: u32 = 0;
    for (1..600) |owner| {
        const takes: bool = taken.items.len == 0 or random.uintLessThan(u32, 100) < 55;
        if (takes) {
            const count: u32 = 1 + random.uintLessThan(u32, 40);
            const length_before: u32 = places.length;
            if (places.take(testing_allocator, count)) |first| {
                // It begins where a gap begins, at the buffer's end too: what lies free there is not left behind.
                try expect(first == 0 or owners[first - 1] != 0);
                for (owners[first..][0..count]) |*place_owner| {
                    try expectEqual(0, place_owner.*);
                    place_owner.* = _u32(owner);
                }
                try taken.append(testing_allocator, .{ .first = first, .count = count });
            } else |err| {
                // It is true: no gap is long enough, not even with all there may be.
                try expectEqual(error.WorldTooLarge, err);
                try expectEqual(length_before, places.length);
                var gap: u32 = 0;
                for (owners) |place_owner| {
                    gap = if (place_owner == 0) gap + 1 else 0;
                    try expect(gap < count);
                }
                refused_count += 1;
            }
        } else {
            const run: Places.Run = taken.swapRemove(random.uintLessThan(usize, taken.items.len));
            for (owners[run.first..][0..run.count]) |*place_owner| {
                place_owner.* = 0;
            }
            places.giveBack(run.first, run.count);
        }

        // The free runs are the gaps between the owners, each of them whole, in order.
        var free_count: usize = 0;
        var place: u32 = 0;
        while (place < places.length) {
            if (owners[place] != 0) {
                place += 1;
                continue;
            }
            const first: u32 = place;
            while (place < places.length and owners[place] == 0) {
                place += 1;
            }
            try expect(free_count < places.free.items.len);
            try expectEqual(Places.Run{ .first = first, .count = place - first }, places.free.items[free_count]);
            free_count += 1;
        }
        try expectEqual(places.free.items.len, free_count);
        try expectEqual(taken.items.len, places.taken_count);
    }
    try expect(refused_count > 0);

    for (taken.items) |run| {
        places.giveBack(run.first, run.count);
    }
    try expectEqual(1, places.free.items.len);
    try expectEqual(Places.Run{ .first = 0, .count = places.length }, places.free.items[0]);
    try expectEqual(0, places.taken_count);
}

test "raytracer world: a world in motion asks for no memory" {
    var counting: FailingAllocator = .init(testing_allocator, .{});
    var world: RtWorld = .init(counting.allocator());
    defer world.deinit();
    const box: [12]Triangle = boxTriangles(vec(0.5, 0.5, 0.5));
    // All of it glows, so the table of lights moves with it.
    const paint: MaterialHandle = try world.addMaterial(.{ .emission = splat(1.0), .glow = rk.glow_in_table }, null);
    const mesh: MeshHandle = try world.addMesh(&box, &.{paint}, .{});
    var prng: DefaultPrng = .init(9);
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const plain: PlainWorld = .{ .arena = arena_state.allocator(), .random = prng.random() };
    var entities: [40]EntityHandle = undefined;
    var places: [2][entities.len]Affine3 = undefined;
    for (&entities, 0..) |*entity, index| {
        places[0][index] = plain.somePlace();
        places[1][index] = plain.somePlace();
        entity.* = try world.spawnEntity(mesh, places[0][index], .{});
    }

    // To and fro. The first times it learns how much it needs.
    var calls_when_warm: usize = 0;
    for (0..12) |round| {
        if (round == 6) {
            calls_when_warm = counting.alloc_index + counting.resize_index;
        }
        for (entities, places[round % 2]) |entity, place| {
            world.setEntityTransform(entity, place);
        }
        try world.refresh();
    }
    try expect(calls_when_warm > 0);
    try expectEqual(calls_when_warm, counting.alloc_index + counting.resize_index);
    try expectEqual(entities.len * box.len, world.light_table.len);
}

/// A short story with everything in it that asks for memory.
fn tellShortStory(gpa: Allocator) !void {
    var world: RtWorld = .init(gpa);
    defer world.deinit();
    const box: [12]Triangle = boxTriangles(vec(0.5, 0.5, 0.5));
    const texels: [rk.tex_atlas_width]u32 = @splat(0xFF8040);
    const picture: Vec = vec4(0.0, 0.0, 4.0, 1.0);
    const paint: MaterialHandle = try world.addMaterial(.{}, null);
    const mesh: MeshHandle = try world.addMesh(&box, &.{paint}, .{});
    const model: MeshHandle = try world.addModel(&box, &.{ .{ .base_color_rect = picture }, .{} }, &texels, .{});
    const lamp: MaterialHandle = try world.addMaterial(.{ .emission = splat(1.0), .glow = rk.glow_in_table }, null);
    _ = try world.spawnEntity(mesh, .fromTranslation(vec(0.0, 9.0, 0.0)), .{ .material = lamp });
    _ = try world.addLight(.{ .centre = splat(0.0), .intensity = splat(1.0) });
    for (0..20) |index| {
        const shown: MeshHandle = if (index % 2 == 0) mesh else model;
        _ = try world.spawnEntity(shown, .fromTranslation(vec(_f32(index), 0.0, 0.0)), .{});
    }
    try world.refresh();

    var frame: ArenaAllocator = .init(gpa);
    defer frame.deinit();
    _ = try world.takeWrites(frame.allocator());
    var found: ArrayList(EntityHandle) = .empty;
    defer found.deinit(gpa);
    try world.sphereOverlap(gpa, vec(0.0, 0.0, 0.0), 3.0, 0xFF, &found);
    try expectEqual(4, found.items.len);
}

test "raytracer world: wherever memory runs out, nothing leaks and nothing is freed twice" {
    try std.testing.checkAllAllocationFailures(testing_allocator, tellShortStory, .{});
}

test "raytracer world: what does not go in leaves the world as it was" {
    var failing: FailingAllocator = .init(testing_allocator, .{});
    const never: usize = failing.fail_index;
    const box: [12]Triangle = boxTriangles(vec(0.5, 0.5, 0.5));
    const texels: [rk.tex_atlas_width]u32 = @splat(0xFF8040);
    const picture: Vec = vec4(0.0, 0.0, 4.0, 1.0);
    const paints = [2]Material{ .{ .base_color_rect = picture }, .{} };
    const down: TraceRay = .{ .origin = vec(0.1, 5.0, 0.2), .dir = vec(0.0, -1.0, 0.0) };

    // A model, then what shows it, then the top: one allocation after another fails, each in a world of its own, until
    // none is left to fail. What has failed goes in the next time.
    var failed_count: usize = 0;
    var has_failed: bool = true;
    while (has_failed) {
        has_failed = false;
        var world: RtWorld = .init(failing.allocator());
        defer world.deinit();
        const empty: Census = .of(&world);
        failing.fail_index = failing.alloc_index + failed_count;
        const model: MeshHandle = world.addModel(&box, &paints, &texels, .{}) catch |err| again: {
            failing.fail_index = never;
            has_failed = true;
            try expectEqual(error.OutOfMemory, err);
            try expectEqual(empty, Census.of(&world));
            break :again try world.addModel(&box, &paints, &texels, .{});
        };
        const with_model: Census = .of(&world);
        const entity: EntityHandle = world.spawnEntity(model, .identity, .{}) catch |err| again: {
            failing.fail_index = never;
            has_failed = true;
            try expectEqual(error.OutOfMemory, err);
            try expectEqual(with_model, Census.of(&world));
            break :again try world.spawnEntity(model, .identity, .{});
        };
        world.refresh() catch |err| {
            failing.fail_index = never;
            has_failed = true;
            try expectEqual(error.OutOfMemory, err);
            try world.refresh();
        };
        failing.fail_index = never;
        try expect(world.raycast(down, 0xFF).?.entity.eql(entity));
        try expectEqual(2, Census.of(&world).runs[0]); // the model's nodes and the top's
        failed_count += 1;
    }
    try expect(failed_count > 20);

    // The buffer for the nodes may not grow any more. First another mesh finds no place there, after its triangles
    // found theirs, and then a top that has grown. The place it had before goes back once.
    var world: RtWorld = .init(testing_allocator);
    defer world.deinit();
    const torus: []Triangle = try bvtree.buildTorusMesh(testing_allocator, 0.6, 0.25, 12, 8, 0);
    defer testing_allocator.free(torus);
    const paint: MaterialHandle = try world.addMaterial(.{}, null);
    const mesh: MeshHandle = try world.addMesh(&box, &.{paint}, .{});
    const with_mesh: Census = .of(&world);
    _ = try world.spawnEntity(mesh, .identity, .{});
    try world.refresh();
    const with_top: Census = .of(&world);
    world.node_places.most = world.node_places.length;
    try expectError(error.WorldTooLarge, world.addMesh(torus, &.{paint}, .{}));
    try expectEqual(with_top, Census.of(&world));
    for (0..100) |index| {
        _ = try world.spawnEntity(mesh, .fromTranslation(vec(_f32(index), 0.0, 0.0)), .{});
    }
    for (0..2) |_| {
        try expectError(error.WorldTooLarge, world.refresh());
        try expectEqual(with_mesh.runs, Census.of(&world).runs);
        try expectEqual(with_mesh.places, Census.of(&world).places);
    }
    world.node_places.most = most_nodes;
    try world.refresh();
    try expect(world.raycast(down, 0xFF) != null);

    // The GPU has room for so many materials and no more.
    while (Census.of(&world).materials < rk.max_materials) {
        _ = try world.addMaterial(.{}, null);
    }
    const full: Census = .of(&world);
    try expectError(error.WorldTooLarge, world.addMaterial(.{}, null));
    try expectError(error.WorldTooLarge, world.addModel(&box, &.{.{}}, &texels, .{}));
    try expectEqual(full, Census.of(&world));
}
