//! The land that is loaded around the player, kept in step (`examples/cubyz/land.zig`): which columns of it are there
//! (`streaming.zig`), their blocks (`world_sim.zig`), their meshes (`meshing.zig`), and which of those are drawn.
//!
//! `ClientApp.streamLand` (`cubyz.zig`) has columns of untouched land built off the main thread (`column_kernel.zig`)
//! and hands them to `settle`. What was dug and built there before comes from the world's files, and takes the place of
//! the untouched chunk. Whatever changes blocks later goes through `apply` or `takeChunk`. Once a frame, `tidy` puts
//! away what lies too far behind and tells the meshes which of them are drawn.
//!
//! It knows neither the GPU nor threads, so its tests walk away and come back without a window.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const Io = std.Io;
const zm = @import("zm");
const _i32 = zm._i32;
const column_kernel = @import("column_kernel.zig");
const items = @import("items.zig");
const meshing = @import("meshing.zig");
const streaming = @import("streaming.zig");
const voxel = @import("voxel.zig");
const world_sim = @import("world_sim.zig");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const Writer = Io.Writer;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectError = std.testing.expectError;
const testing_allocator = std.testing.allocator;

/// So many meshes that no longer fit what lies around them are made anew each frame.
const stale_meshes_per_frame: usize = 2;

/// What `column_kernel.buildColumn` has to be asked for to fulfill `wish`.
pub fn headerOf(world_seed: u64, wish: streaming.Wish) column_kernel.ColumnHeader {
    return .{
        .world_seed = world_seed,
        .world_x = wish.column.world_x,
        .world_y = wish.column.world_y,
        .first_layer = wish.first_layer,
        .past_layer = wish.past_layer,
        .voxel_size = @intCast(wish.column.voxel_size),
        .with_ground = if (wish.isUnderGround()) 0 else 1,
    };
}

pub const Land = struct {
    allocator: Allocator,
    columns: streaming.Streaming,
    /// Whether something may be loaded that lies in no column that is there. In a world that opens nobody knows yet.
    may_have_strays: bool = true,
    /// `MeshStorage.next_revision` when the meshes were last told which of them are drawn.
    shown_revision: u64 = 0,

    pub fn init(allocator: Allocator) Land {
        return .{ .allocator = allocator, .columns = streaming.Streaming.init(allocator) };
    }

    pub fn deinit(self: *Land) void {
        self.columns.deinit();
    }

    /// Puts what was built for `wish` in its place. Returns false where it is no longer of use.
    pub fn settle(
        self: *Land,
        world: *world_sim.ServerWorld,
        virtual_fs: *const world_sim.VirtualFs,
        meshes: *meshing.MeshStorage,
        wish: streaming.Wish,
        built: []const u8,
    ) !bool {
        errdefer {
            self.columns.giveUp(wish);
            self.may_have_strays = true;
        }
        if (!self.columns.isStillWanted(wish)) {
            self.columns.giveUp(wish);
            return false;
        }
        const column: voxel.ChunkPosition = wish.column;
        const is_full_detail: bool = column.voxel_size == 1;
        var reader: column_kernel.ColumnReader = try .init(built);
        if (is_full_detail and !wish.isUnderGround()) {
            try world.grounds.put(world.allocator, column, reader.ground);
            try world.restoreSavedChunks(virtual_fs, column);
        }
        // They come from the highest to the lowest.
        var first_layer: i32 = wish.first_layer;
        var past_layer: i32 = wish.past_layer;
        var is_highest: bool = true;
        while (try reader.next()) |chunk| {
            const layer: i32 = @divExact(chunk.world_z, column.chunkWidthBlocks());
            first_layer = layer;
            if (is_highest) {
                past_layer = layer + 1;
                is_highest = false;
            }
            const chunk_pos: voxel.ChunkPosition = column.beside(.{ 0, 0, layer });
            // A chunk that was changed stands there already.
            if (is_full_detail and world.loaded_chunks.contains(chunk_pos)) {
                continue;
            }
            _ = try meshes.installPrebuiltMesh(
                chunk_pos,
                chunk.bounds,
                chunk.opaque_faces,
                chunk.transparent_faces,
            );
            if (is_full_detail) {
                const arrived: *const voxel.Chunk =
                    try world.insertCompressedChunk(chunk_pos, chunk.packed_blocks, true);
                try meshes.noteArrival(world, arrived);
            }
        }
        if (is_full_detail) {
            var chunk_iter: world_sim.ServerWorld.ChunkMap.ValueIterator = world.loaded_chunks.valueIterator();
            while (chunk_iter.next()) |chunk_ptr| {
                const chunk: *const voxel.Chunk = chunk_ptr.*;
                if (chunk.pos.column().eqlPos(column) and !meshes.entries.contains(chunk.pos)) {
                    _ = try meshes.rebuildChunk(world, chunk.pos);
                    try meshes.noteArrival(world, chunk);
                }
            }
        }
        try self.columns.land(wish, first_layer, past_layer);
        return true;
    }

    /// Builds the columns around the block (`world_x`, `world_y`) here and now, three by three, so that a world does
    /// not open on an empty place. `follow` has to have been told of the place before. `room` takes one built column.
    pub fn buildAtOnce(
        self: *Land,
        world: *world_sim.ServerWorld,
        virtual_fs: *const world_sim.VirtualFs,
        meshes: *meshing.MeshStorage,
        world_x: i32,
        world_y: i32,
        room: []u8,
    ) !void {
        var arena_state: ArenaAllocator = .init(self.allocator);
        defer arena_state.deinit();
        const middle: voxel.ChunkPosition = .fromWorldPos(.{ world_x, world_y, 0 }, .lod_1);
        for (0..9) |which| {
            const wish: streaming.Wish = .{
                .column = middle.beside(.{ _i32(which / 3) - 1, _i32(which % 3) - 1, 0 }),
            };
            if (!try self.columns.takeWish(wish.column)) {
                continue;
            }
            _ = arena_state.reset(.retain_capacity);
            var writer: Writer = .fixed(room);
            const header: column_kernel.ColumnHeader = headerOf(world.world_seed, wish);
            column_kernel.buildColumn(arena_state.allocator(), header, &.{}, &writer) catch |err| {
                self.columns.giveUp(wish);
                return err;
            };
            _ = try self.settle(world, virtual_fs, meshes, wish, writer.buffered());
        }
        try meshes.rebuildStale(world, meshes.stale.items.len);
    }

    /// Does an edit, the player's own or another's, shows it, and returns how many blocks it changed. What lies in no
    /// column that is there is kept in the world's files (`tidy`) until the player comes near.
    pub fn apply(
        self: *Land,
        world: *world_sim.ServerWorld,
        virtual_fs: *const world_sim.VirtualFs,
        meshes: *meshing.MeshStorage,
        edit: world_sim.Edit,
    ) !u32 {
        self.may_have_strays = true;
        const changed_count: u32 = try world.apply(virtual_fs, edit);
        if (changed_count > 0 and edit.kind == .fell) {
            try meshes.markStaleUnderTree(world, world.reachOf(edit));
        } else if (changed_count > 0) {
            try meshes.rebuildAroundBlocks(world, edit.box);
        }
        return changed_count;
    }

    /// Unconditionally applies a host-authoritative block state at `pos`, rebuilding meshes only when the block
    /// actually differed from what was already here (so confirming a local optimistic edit costs no re-mesh).
    pub fn applyOverride(
        self: *Land,
        world: *world_sim.ServerWorld,
        virtual_fs: *const world_sim.VirtualFs,
        meshes: *meshing.MeshStorage,
        pos: [3]i32,
        block: voxel.Block,
    ) !bool {
        self.may_have_strays = true;
        const changed: bool = try world.setBlockOverride(virtual_fs, pos, block);
        if (changed) {
            try meshes.rebuildAroundBlocks(world, .around(pos, 0));
        }
        return changed;
    }

    /// Puts a chunk that somebody else has changed in the place of the one here.
    pub fn takeChunk(
        self: *Land,
        world: *world_sim.ServerWorld,
        meshes: *meshing.MeshStorage,
        chunk_pos: voxel.ChunkPosition,
        packed_blocks: []const u8,
    ) !void {
        if (chunk_pos.voxel_size != 1) {
            return error.NotInFullDetail;
        }
        self.may_have_strays = true;
        const chunk: *voxel.Chunk = try world.insertCompressedChunk(chunk_pos, packed_blocks, false);
        chunk.is_modified = true;
        if (self.columns.isThere(chunk_pos)) {
            _ = try meshes.rebuildChunk(world, chunk_pos);
            try meshes.noteArrival(world, chunk);
        }
    }

    /// Puts away every chunk and every mesh that lies in no column that is there. Changed chunks are saved first.
    fn putStraysAway(
        self: *Land,
        world: *world_sim.ServerWorld,
        virtual_fs: *world_sim.VirtualFs,
        meshes: *meshing.MeshStorage,
    ) !void {
        var strays: ArrayList(voxel.ChunkPosition) = .empty;
        defer strays.deinit(self.allocator);
        var chunk_iter: world_sim.ServerWorld.ChunkMap.KeyIterator = world.loaded_chunks.keyIterator();
        while (chunk_iter.next()) |chunk_pos| {
            if (!self.columns.isThere(chunk_pos.*)) {
                try strays.append(self.allocator, chunk_pos.*);
            }
        }
        for (strays.items) |chunk_pos| {
            _ = try world.evictChunk(virtual_fs, chunk_pos);
        }
        strays.clearRetainingCapacity();
        var mesh_iter: meshing.MeshStorage.EntryMap.KeyIterator = meshes.entries.keyIterator();
        while (mesh_iter.next()) |chunk_pos| {
            if (!self.columns.isThere(chunk_pos.*)) {
                try strays.append(self.allocator, chunk_pos.*);
            }
        }
        for (strays.items) |chunk_pos| {
            _ = meshes.removeChunk(chunk_pos);
        }
        strays.clearRetainingCapacity();
        var ground_iter: world_sim.ServerWorld.GroundMap.KeyIterator = world.grounds.keyIterator();
        while (ground_iter.next()) |column| {
            if (!self.columns.isThere(column.*)) {
                try strays.append(self.allocator, column.*);
            }
        }
        for (strays.items) |column| {
            _ = world.grounds.remove(column);
        }
        self.may_have_strays = false;
    }

    /// Called every frame, after all that changes the land and before the meshes go to the GPU: puts away what the
    /// player has left behind, brings a few meshes up to date with what lies around them, and hides those in whose
    /// place others are drawn.
    pub fn tidy(
        self: *Land,
        world: *world_sim.ServerWorld,
        virtual_fs: *world_sim.VirtualFs,
        meshes: *meshing.MeshStorage,
    ) !void {
        var has_chosen: bool = try self.columns.choose();
        while (self.columns.nextToLeave()) |_| {
            self.may_have_strays = true;
        }
        if (try self.columns.choose()) {
            has_chosen = true;
        }
        if (self.may_have_strays) {
            try self.putStraysAway(world, virtual_fs, meshes);
        }
        try meshes.rebuildStale(world, stale_meshes_per_frame);

        // A new mesh does not know yet whether another is drawn in its place.
        if (!has_chosen and meshes.next_revision == self.shown_revision) {
            return;
        }
        var is_any_other: bool = false;
        var entry_iter: meshing.MeshStorage.EntryMap.ValueIterator = meshes.entries.valueIterator();
        while (entry_iter.next()) |entry_ptr| {
            const entry: *meshing.ChunkMeshEntry = entry_ptr.*;
            const is_hidden: bool = !self.columns.isDrawn(entry.pos);
            if (entry.is_hidden != is_hidden) {
                entry.is_hidden = is_hidden;
                is_any_other = true;
            }
        }
        if (is_any_other) {
            meshes.next_revision += 1;
        }
        self.shown_revision = meshes.next_revision;
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

const test_seed: u64 = 0x5A17_C0B12;
/// Where the known world starts, in blocks.
const test_start = [2]i32{ -304 * voxel.blocks_per_m, 304 * voxel.blocks_per_m };

/// A world with the land around a player, for the tests to hike in.
const Hike = struct {
    blocks: voxel.BlockRegistry,
    item_reg: items.ItemRegistry,
    vfs: world_sim.VirtualFs,
    world: world_sim.ServerWorld,
    meshes: meshing.MeshStorage,
    land: Land,
    room: []u8,

    fn init(self: *Hike) !void {
        var blocks: voxel.BlockRegistry = try .initDefault(testing_allocator);
        errdefer blocks.deinit();
        var meshes: meshing.MeshStorage = try .init(testing_allocator);
        errdefer meshes.deinit();
        self.* = .{
            .blocks = blocks,
            .item_reg = items.ItemRegistry.init(testing_allocator),
            .vfs = world_sim.VirtualFs.initMemory(testing_allocator),
            .world = undefined,
            .meshes = meshes,
            .land = Land.init(testing_allocator),
            .room = try testing_allocator.alloc(u8, column_kernel.most_output),
        };
        // It points at the two registries where they lie now.
        self.world = world_sim.ServerWorld.init(testing_allocator, test_seed, &self.blocks, &self.item_reg);
    }

    fn deinit(self: *Hike) void {
        testing_allocator.free(self.room);
        self.land.deinit();
        self.meshes.deinit();
        self.world.deinit();
        self.vfs.deinit();
        self.item_reg.deinit();
        self.blocks.deinit();
    }

    /// Lets the player stand at a place, with the land right around it.
    fn arriveAt(self: *Hike, place: [2]i32) !void {
        try self.land.columns.follow(.{ place[0], place[1], 30 }, 500.0);
        try self.land.tidy(&self.world, &self.vfs, &self.meshes);
        try self.land.buildAtOnce(&self.world, &self.vfs, &self.meshes, place[0], place[1], self.room);
        try self.land.tidy(&self.world, &self.vfs, &self.meshes);
    }

    /// Builds one column and hands it over.
    fn bring(self: *Hike, column: voxel.ChunkPosition) !void {
        try expect(try self.land.columns.takeWish(column));
        const wish: streaming.Wish = .{ .column = column };
        var arena_state: ArenaAllocator = .init(testing_allocator);
        defer arena_state.deinit();
        var writer: Writer = .fixed(self.room);
        try column_kernel.buildColumn(arena_state.allocator(), headerOf(test_seed, wish), &.{}, &writer);
        try expect(try self.land.settle(&self.world, &self.vfs, &self.meshes, wish, writer.buffered()));
        try self.land.tidy(&self.world, &self.vfs, &self.meshes);
    }

    /// The highest block of the untouched ground at a place.
    fn groundAt(self: *const Hike, place: [2]i32) [3]i32 {
        const surface_z: i32 = self.world.terrain_generator.sampleColumn(place[0], place[1]).surface_height;
        return .{ place[0], place[1], surface_z };
    }

    fn blockAt(self: *const Hike, place: [3]i32) ?voxel.Block {
        return self.world.getLoadedBlock(place[0], place[1], place[2]);
    }

    /// Every loaded chunk has its mesh, and those in the column of `place` look as if they were all made just now. A
    /// worker that made one knew all the land around it. Where some of that is not loaded, there is nothing to compare
    /// with.
    fn expectAllUpToDate(self: *Hike, place: [2]i32) !void {
        const column: voxel.ChunkPosition =
            .fromWorldPos(.{ place[0], place[1], 0 }, .lod_1);
        try expectEqual(0, self.meshes.stale.items.len);
        var fresh: meshing.MeshStorage = try .init(testing_allocator);
        defer fresh.deinit();
        var compared: usize = 0;
        var chunk_iter: world_sim.ServerWorld.ChunkMap.KeyIterator = self.world.loaded_chunks.keyIterator();
        while (chunk_iter.next()) |chunk_pos| {
            const found: *const meshing.ChunkMeshEntry = self.meshes.entries.get(chunk_pos.*).?;
            if (!chunk_pos.column().eqlPos(column)) {
                continue;
            }
            const expected: *const meshing.ChunkMeshEntry = (try fresh.rebuildChunk(&self.world, chunk_pos.*)).?;
            if (expected.waits_for_neighbors and !found.waits_for_neighbors) {
                continue;
            }
            try expectEqual(expected.bounds, found.bounds);
            try expectEqualSlices(meshing.FaceData, expected.opaque_faces.items, found.opaque_faces.items);
            try expectEqualSlices(meshing.FaceData, expected.transparent_faces.items, found.transparent_faces.items);
            compared += 1;
        }
        try expect(compared > 0);
    }
};

test "a hole is still there when its digger comes back, and so are its shadows" {
    var hike: Hike = undefined;
    try hike.init();
    defer hike.deinit();
    try hike.arriveAt(test_start);
    try expectEqual(9, hike.land.columns.columnCount());
    try hike.expectAllUpToDate(test_start);

    // Three strokes down, and planks laid beside the hole.
    const top: [3]i32 = hike.groundAt(test_start);
    for (0..3) |stroke| {
        const edit: world_sim.Edit = hike.world.strokeAt(.{ top[0], top[1], top[2] - _i32(stroke) }).?;
        _ = try hike.land.apply(&hike.world, &hike.vfs, &hike.meshes, edit);
    }
    const beside: [3]i32 = hike.groundAt(.{ top[0] + 6, top[1] });
    const planks: voxel.Block = .fromType(hike.blocks.built_ins.oak_planks);
    const in_hole: [3]i32 = .{ top[0], top[1], top[2] - 2 };
    const in_planks: [3]i32 = .{ beside[0], beside[1], beside[2] + 1 };
    _ = try hike.land.apply(&hike.world, &hike.vfs, &hike.meshes, .setDown(in_planks, planks));
    try hike.expectAllUpToDate(test_start);
    try expectEqual(voxel.Block.air, hike.blockAt(in_hole).?);
    try expectEqual(planks, hike.blockAt(in_planks).?);
    const chunks_before: usize = hike.world.loaded_chunks.count();

    // Two kilometers away nothing of it is left in memory.
    try hike.land.columns.follow(.{ test_start[0] + 6000, test_start[1], 30 }, 500.0);
    try hike.land.tidy(&hike.world, &hike.vfs, &hike.meshes);
    try expectEqual(0, hike.world.loaded_chunks.count());
    try expectEqual(0, hike.world.grounds.count());
    try expectEqual(0, hike.meshes.entries.count());

    try hike.arriveAt(test_start);
    try expectEqual(chunks_before, hike.world.loaded_chunks.count());
    try expectEqual(voxel.Block.air, hike.blockAt(in_hole).?);
    try expectEqual(planks, hike.blockAt(in_planks).?);
    try hike.expectAllUpToDate(test_start);
}

test "what others do far away waits for the player to come by" {
    var hike: Hike = undefined;
    try hike.init();
    defer hike.deinit();
    try hike.arriveAt(test_start);
    const chunks_before: usize = hike.world.loaded_chunks.count();

    const far: [2]i32 = .{ test_start[0], test_start[1] + 3000 };
    const top: [3]i32 = hike.groundAt(far);
    const planks: voxel.Block = .fromType(hike.blocks.built_ins.oak_planks);
    const put: world_sim.Edit = .setDown(.{ top[0], top[1], top[2] + 1 }, planks);
    _ = try hike.land.apply(&hike.world, &hike.vfs, &hike.meshes, put);
    // A whole chunk of theirs, right over it.
    var theirs: voxel.Chunk = try .init(testing_allocator, .fromWorldPos(.{ far[0], far[1], top[2] + 40 }, .lod_1));
    defer theirs.deinit(testing_allocator);
    try theirs.setBlock(testing_allocator, 4, 5, 6, planks);
    const blob: []u8 = try theirs.voxels.serializeCompressed(testing_allocator);
    defer testing_allocator.free(blob);
    try hike.land.takeChunk(&hike.world, &hike.meshes, theirs.pos, blob);
    var coarse: voxel.ChunkPosition = theirs.pos;
    coarse.voxel_size = 2;
    try expectError(
        error.NotInFullDetail,
        hike.land.takeChunk(&hike.world, &hike.meshes, coarse, blob),
    );
    try hike.land.tidy(&hike.world, &hike.vfs, &hike.meshes);
    try expectEqual(chunks_before, hike.world.loaded_chunks.count());
    try expectEqual(chunks_before, hike.meshes.entries.count());

    try hike.arriveAt(far);
    try expectEqual(planks, hike.blockAt(.{ top[0], top[1], top[2] + 1 }).?);
    const in_theirs: [3]i32 = .{ theirs.pos.world_x + 4, theirs.pos.world_y + 5, theirs.pos.world_z + 6 };
    try expectEqual(planks, hike.blockAt(in_theirs).?);
    try hike.expectAllUpToDate(far);

    // The same chunk again, empty now, while the player stands under it.
    try theirs.setBlock(testing_allocator, 4, 5, 6, .air);
    const emptied: []u8 = try theirs.voxels.serializeCompressed(testing_allocator);
    defer testing_allocator.free(emptied);
    try hike.land.takeChunk(&hike.world, &hike.meshes, theirs.pos, emptied);
    for (0..20) |_| {
        try hike.land.tidy(&hike.world, &hike.vfs, &hike.meshes);
    }
    try expectEqual(voxel.Block.air, hike.blockAt(in_theirs).?);
    try hike.expectAllUpToDate(far);
}

test "a coarse column is drawn until the last of the four finer ones has come" {
    var hike: Hike = undefined;
    try hike.init();
    defer hike.deinit();
    try hike.land.columns.follow(.{ test_start[0], test_start[1], 30 }, 500.0);
    const coarse: voxel.ChunkPosition = .fromWorldPos(.{ test_start[0], test_start[1], 0 }, .lod_2);
    const first: voxel.ChunkPosition = .{ .world_x = coarse.world_x, .world_y = coarse.world_y, .world_z = 0 };
    const Seen = struct {
        fn count(meshes: *const meshing.MeshStorage, voxel_size: u31) usize {
            var seen: usize = 0;
            var entry_iter: meshing.MeshStorage.EntryMap.ValueIterator = meshes.entries.valueIterator();
            while (entry_iter.next()) |entry_ptr| {
                seen += @intFromBool(entry_ptr.*.pos.voxel_size == voxel_size and !entry_ptr.*.is_hidden);
            }
            return seen;
        }
    };
    try hike.bring(first);
    try expect(Seen.count(&hike.meshes, 1) > 0);
    try hike.bring(coarse);
    for ([_][3]i32{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 1, 1, 0 } }) |steps| {
        try expectEqual(0, Seen.count(&hike.meshes, 1));
        try expect(Seen.count(&hike.meshes, 2) > 0);
        try hike.bring(first.beside(steps));
    }
    try expectEqual(0, Seen.count(&hike.meshes, 2));
    try expectEqual(hike.world.loaded_chunks.count(), Seen.count(&hike.meshes, 1));

    // An edit makes meshes anew. They stay as they are drawn.
    const top: [3]i32 = hike.groundAt(.{ first.world_x + 5, first.world_y + 5 });
    const edit: world_sim.Edit = hike.world.strokeAt(top).?;
    _ = try hike.land.apply(&hike.world, &hike.vfs, &hike.meshes, edit);
    try hike.land.tidy(&hike.world, &hike.vfs, &hike.meshes);
    try expectEqual(0, Seen.count(&hike.meshes, 2));
    try expectEqual(hike.world.loaded_chunks.count(), Seen.count(&hike.meshes, 1));
}
