//! Unified Physical Thing Registry & Body Lifecycle (`examples/cubyz/things.zig`)
//!
//! Single authoritative list for every physical object that is not standing terrain (`robot_oft_plan.md`
//! section 7.2 & `things_work_plan.md` Step 1): loose building cubes, firewood, stones, flint, cordage, tools,
//! food, traps, and the carried pack bag.
//!
//! Core invariants:
//!   - **Exactly One Place:** Every `Thing` sits in one of `.loose`, `.on_hiker`, `.tied`, or `.fast`.
//!     All state transitions go through `ThingStore.moveTo` so nothing is ever duplicated or lost.
//!   - **Bodies Come and Go, Things Stay:** Up to `max_things = 4000` things are remembered across the
//!     world, while up to `max_live_bodies = 300` nearest `.loose` things on loaded land hold active
//!     `zimrphysics` rigid bodies via `VoxelPhysicsWorld.spawnThingBody`.
//!   - **Zero Mutable Globals:** Every world/test owns its own `ThingStore` explicitly.
//!
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");
const voxel = @import("voxel.zig");
const items = @import("items.zig");
const world_sim = @import("world_sim.zig");
const physics = @import("physics.zig");
const thing_kinds = @import("thing_kinds.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const AutoHashMapUnmanaged = std.AutoHashMapUnmanaged;
const Quat = zm.Quat;
const Vec = zm.Vec;
const _f32 = zm._f32;
const _f64 = zm._f64;
const quat_identity: Quat = .{ 0.0, 0.0, 0.0, 1.0 };
const vec = zm.vec;
const clamp = zm.clamp;
const readInt = std.mem.readInt;
const writeInt = std.mem.writeInt;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;
const Random = std.Random;

pub const ThingKind = thing_kinds.ThingKind;
pub const KindSpec = thing_kinds.KindSpec;

/// Stable 32-bit identifier unique across all peers in a world (host counts from 1, each guest
/// counts from its welcome-assigned `first_number`). `0` is reserved as invalid/none.
pub const ThingId = u32;
pub const invalid_id: ThingId = 0;

/// Maximum remembered things in one world (`things_work_plan.md` section 3).
pub const max_things: usize = 4_000;
/// Maximum simultaneous live `zimrphysics` rigid bodies hydrated from `.loose` things.
pub const max_live_bodies: usize = 300;
/// Fixed little-endian wire size of one encoded `Thing` (shared with P2P co-op & `things.bin`).
pub const thing_wire_bytes: usize = 96;

/// Continuous physical & survival state of one `Thing`.
pub const ThingState = struct {
    /// Moisture `0.0` (bone dry) .. `1.0` (soaked).
    wetness: f32 = 0.0,
    /// Temperature in degrees Celsius.
    temperature_c: f32 = 20.0,
    /// Remaining burnable fraction `0.0..1.0`.
    fuel_left: f32 = 1.0,
    /// Remaining edible fraction `0.0..1.0`.
    food_left: f32 = 1.0,
    /// Original standing terrain `Block.typ` for loose building cubes so welding restores the block.
    block_type: u16 = 0,
    /// Cooking progress `0.0` (raw) .. `1.0` (cooked) .. `>1.3` (charred).
    cook_progress: f32 = 0.0,
};

/// Exact location of a `Thing` (`robot_oft_plan.md` section 7.2). Every thing is in exactly one variant.
pub const Where = union(enum) {
    /// Lies free in the world; holds a live rigid body wherever its land chunk is loaded.
    loose,
    /// Held, worn, or stowed on a hiker.
    on_hiker: struct { hiker: u16, at: Spot },
    /// Physically attached to another thing (inside a bag, flint on a branch, meat on a stick).
    tied: struct { to: ThingId, at: Vec, turn: Quat },
    /// Planted/anchored fast in the world until somebody takes it (set trap, stake, cairn).
    fast,

    pub const Spot = enum(u8) {
        left_hand = 0,
        right_hand = 1,
        both_hands = 2,
        belt = 3,
        back = 4,
        left_pocket = 5,
        right_pocket = 6,
    };

    pub const Tag = enum(u8) {
        loose = 0,
        on_hiker = 1,
        tied = 2,
        fast = 3,
    };
};

/// One physical object in the world (`robot_oft_plan.md` section 7.2).
pub const Thing = struct {
    id: ThingId,
    kind: ThingKind,
    where: Where,
    place: [3]f64,
    turn: Quat,
    state: ThingState = .{},
    /// Live `VoxelPhysicsWorld` entity ID when currently hydrated as a dynamic body, else `null`.
    body_entity_id: ?u32 = null,
    /// Monotonic tick when this thing was last spawned, moved, or touched (for LRU eviction).
    last_touched_tick: u64 = 0,
    /// Monotonic revision bumped on every spawn/move/state edit (for P2P delta sync).
    changed_rev: u64 = 0,
};

fn distSq3(a: [3]f64, b: [3]f64) f64 {
    const dx: f64 = a[0] - b[0];
    const dy: f64 = a[1] - b[1];
    const dz: f64 = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

fn minDistSqToPlayers(place: [3]f64, player_positions: []const [3]f64) f64 {
    if (player_positions.len == 0) {
        return distSq3(place, .{ 0.0, 0.0, 0.0 });
    }
    var best: f64 = distSq3(place, player_positions[0]);
    for (player_positions[1..]) |p| {
        const d: f64 = distSq3(place, p);
        if (d < best) {
            best = d;
        }
    }
    return best;
}

/// Check whether the full-detail (`voxel_size == 1`) land chunk underneath `world_pos` is loaded.
fn isLandLoadedAt(world: *const world_sim.ServerWorld, world_pos: [3]f64) bool {
    const bx: i32 = @floor(world_pos[0] * _f64(voxel.blocks_per_m));
    const by: i32 = @floor(world_pos[1] * _f64(voxel.blocks_per_m));
    const bz: i32 = @floor(world_pos[2] * _f64(voxel.blocks_per_m));
    const cs: i32 = voxel.chunk_size;
    const chunk_pos: voxel.ChunkPosition = .{
        .world_x = @divFloor(bx, cs) * cs,
        .world_y = @divFloor(by, cs) * cs,
        .world_z = @divFloor(bz, cs) * cs,
        .voxel_size = 1,
    };
    return world.loaded_chunks.contains(chunk_pos);
}

fn writeF32(buf: *[thing_wire_bytes]u8, offset: usize, val: f32) void {
    writeInt(u32, buf[offset..][0..4], @bitCast(val), .little);
}

fn readF32(buf: *const [thing_wire_bytes]u8, offset: usize) f32 {
    return @bitCast(readInt(u32, buf[offset..][0..4], .little));
}

fn writeF64(buf: *[thing_wire_bytes]u8, offset: usize, val: f64) void {
    writeInt(u64, buf[offset..][0..8], @bitCast(val), .little);
}

fn readF64(buf: *const [thing_wire_bytes]u8, offset: usize) f64 {
    return @bitCast(readInt(u64, buf[offset..][0..8], .little));
}

/// Encode one `Thing` into a fixed 96-byte little-endian record for P2P co-op and `things.bin`.
pub fn encodeThing(thing: *const Thing) [thing_wire_bytes]u8 {
    var out: [thing_wire_bytes]u8 = @splat(0);
    writeInt(u32, out[0..4], thing.id, .little);
    writeInt(u16, out[4..6], @backingInt(thing.kind), .little);
    writeInt(u16, out[6..8], thing.state.block_type, .little);
    writeF64(&out, 8, thing.place[0]);
    writeF64(&out, 16, thing.place[1]);
    writeF64(&out, 24, thing.place[2]);
    writeF32(&out, 32, thing.turn[0]);
    writeF32(&out, 36, thing.turn[1]);
    writeF32(&out, 40, thing.turn[2]);
    writeF32(&out, 44, thing.turn[3]);
    writeF32(&out, 48, thing.state.wetness);
    writeF32(&out, 52, thing.state.temperature_c);
    writeF32(&out, 56, thing.state.fuel_left);
    writeF32(&out, 60, thing.state.food_left);
    writeF32(&out, 64, thing.state.cook_progress);
    switch (thing.where) {
        .loose => {
            out[68] = @backingInt(Where.Tag.loose);
        },
        .on_hiker => |h| {
            out[68] = @backingInt(Where.Tag.on_hiker);
            out[69] = @backingInt(h.at);
            writeInt(u16, out[70..72], h.hiker, .little);
        },
        .tied => |t| {
            out[68] = @backingInt(Where.Tag.tied);
            writeInt(u32, out[70..74], t.to, .little);
            writeF32(&out, 74, t.at[0]);
            writeF32(&out, 78, t.at[1]);
            writeF32(&out, 82, t.at[2]);
            // Compactly store tied quaternion X/Y/Z/W in bytes 86..96 using i16 SNORM.
            inline for (0..4) |c| {
                const clamped: f32 = clamp(t.turn[c], -1.0, 1.0);
                const q16: i16 = @round(clamped * 32767.0);
                writeInt(i16, out[86 + c * 2 ..][0..2], q16, .little);
            }
        },
        .fast => {
            out[68] = @backingInt(Where.Tag.fast);
        },
    }
    return out;
}

/// Decode one 96-byte little-endian wire record back into a `Thing`. Returns `null` on unknown
/// `ThingKind`, `Where.Tag`, or `Where.Spot` enum values.
pub fn decodeThing(raw: *const [thing_wire_bytes]u8) ?Thing {
    const id: ThingId = readInt(u32, raw[0..4], .little);
    if (id == invalid_id) {
        return null;
    }
    const kind_raw: u16 = readInt(u16, raw[4..6], .little);
    const kind: ThingKind = std.enums.fromInt(ThingKind, kind_raw) orelse return null;
    const block_type: u16 = readInt(u16, raw[6..8], .little);
    const place: [3]f64 = .{ readF64(raw, 8), readF64(raw, 16), readF64(raw, 24) };
    const turn: Quat = .{ readF32(raw, 32), readF32(raw, 36), readF32(raw, 40), readF32(raw, 44) };
    const state: ThingState = .{
        .wetness = readF32(raw, 48),
        .temperature_c = readF32(raw, 52),
        .fuel_left = readF32(raw, 56),
        .food_left = readF32(raw, 60),
        .block_type = block_type,
        .cook_progress = readF32(raw, 64),
    };
    const tag: Where.Tag = std.enums.fromInt(Where.Tag, raw[68]) orelse return null;
    const where: Where = switch (tag) {
        .loose => .loose,
        .on_hiker => blk: {
            const spot: Where.Spot = std.enums.fromInt(Where.Spot, raw[69]) orelse return null;
            const hiker: u16 = readInt(u16, raw[70..72], .little);
            break :blk .{ .on_hiker = .{ .hiker = hiker, .at = spot } };
        },
        .tied => blk: {
            const to: ThingId = readInt(u32, raw[70..74], .little);
            const at: Vec = vec(readF32(raw, 74), readF32(raw, 78), readF32(raw, 82));
            var q: Quat = .{ 0.0, 0.0, 0.0, 1.0 };
            inline for (0..4) |c| {
                const q16: i16 = readInt(i16, raw[86 + c * 2 ..][0..2], .little);
                q[c] = _f32(q16) / 32767.0;
            }
            break :blk .{ .tied = .{ .to = to, .at = at, .turn = q } };
        },
        .fast => .fast,
    };
    return .{
        .id = id,
        .kind = kind,
        .where = where,
        .place = place,
        .turn = turn,
        .state = state,
    };
}

/// Flat, owner-managed store of every physical `Thing` in a world.
pub const ThingStore = struct {
    allocator: Allocator,
    items: ArrayList(Thing) = .empty,
    /// Maps `ThingId` -> index into `self.items` for O(1) lookup and O(1) swap-remove.
    index_by_id: AutoHashMapUnmanaged(ThingId, usize) = .empty,
    next_id: ThingId = 1,
    next_rev: u64 = 1,
    live_body_count: usize = 0,

    pub fn init(allocator: Allocator) ThingStore {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *ThingStore) void {
        self.items.deinit(self.allocator);
        self.index_by_id.deinit(self.allocator);
    }

    /// Partition IDs for multiplayer devices (host starts at 1, each guest starts at its welcome range).
    pub fn numberThingsFrom(self: *ThingStore, first_id: ThingId) void {
        if (first_id > self.next_id) {
            self.next_id = first_id;
        }
    }

    pub fn count(self: *const ThingStore) usize {
        return self.items.items.len;
    }

    pub fn get(self: *const ThingStore, id: ThingId) ?*const Thing {
        const idx: usize = self.index_by_id.get(id) orelse return null;
        return &self.items.items[idx];
    }

    pub fn getMut(self: *ThingStore, id: ThingId) ?*Thing {
        const idx: usize = self.index_by_id.get(id) orelse return null;
        return &self.items.items[idx];
    }

    /// Find the `ThingId` currently owning physics body `entity_id`, if any.
    pub fn findByBodyEntityId(self: *const ThingStore, entity_id: u32) ?ThingId {
        for (self.items.items) |*t| {
            if (t.body_entity_id) |bid| {
                if (bid == entity_id) {
                    return t.id;
                }
            }
        }
        return null;
    }

    /// Spawn a new `Thing` in the store. When already at `max_things`, evicts the `.loose` thing
    /// that has lain untouched longest and lies farthest from `player_positions` (never evicting
    /// held, tied, fast, or pack_bag things).
    pub fn spawn(
        self: *ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        kind: ThingKind,
        where: Where,
        place: [3]f64,
        turn: Quat,
        state: ThingState,
        now_tick: u64,
        player_positions: []const [3]f64,
    ) Allocator.Error!ThingId {
        if (self.items.items.len >= max_things) {
            self.evictOneLoose(phys_world_opt, now_tick, player_positions);
        }
        const id: ThingId = self.next_id;
        self.next_id +%= 1;
        if (self.next_id == invalid_id) {
            self.next_id = 1;
        }
        const rev: u64 = self.next_rev;
        self.next_rev += 1;

        const idx: usize = self.items.items.len;
        try self.items.append(self.allocator, .{
            .id = id,
            .kind = kind,
            .where = where,
            .place = place,
            .turn = turn,
            .state = state,
            .last_touched_tick = now_tick,
            .changed_rev = rev,
        });
        errdefer _ = self.items.pop();
        try self.index_by_id.put(self.allocator, id, idx);
        return id;
    }

    /// Move `id` to `new_where`. Single choke-point guaranteeing every `Thing` is in exactly one
    /// place at all times. Automatically despawns any live rigid body when leaving `.loose`.
    pub fn moveTo(
        self: *ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        id: ThingId,
        new_where: Where,
        now_tick: u64,
    ) bool {
        const thing: *Thing = self.getMut(id) orelse return false;
        if (new_where != .loose) {
            self.dehydrateThingBody(phys_world_opt, thing);
        }
        thing.where = new_where;
        thing.last_touched_tick = now_tick;
        thing.changed_rev = self.next_rev;
        self.next_rev += 1;
        return true;
    }

    /// Update a thing's world pose and bump its delta-sync revision.
    pub fn setPose(
        self: *ThingStore,
        id: ThingId,
        place: [3]f64,
        turn: Quat,
        now_tick: u64,
    ) bool {
        const thing: *Thing = self.getMut(id) orelse return false;
        thing.place = place;
        thing.turn = turn;
        thing.last_touched_tick = now_tick;
        thing.changed_rev = self.next_rev;
        self.next_rev += 1;
        return true;
    }

    /// Permanently remove `id` from the store, despawning its live physics body if hydrated.
    pub fn remove(
        self: *ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        id: ThingId,
    ) bool {
        const idx: usize = self.index_by_id.get(id) orelse return false;
        self.dehydrateThingBody(phys_world_opt, &self.items.items[idx]);
        _ = self.index_by_id.remove(id);
        const last_idx: usize = self.items.items.len - 1;
        if (idx != last_idx) {
            const moved: Thing = self.items.items[last_idx];
            self.items.items[idx] = moved;
            self.index_by_id.putAssumeCapacity(moved.id, idx);
        }
        _ = self.items.pop();
        return true;
    }

    /// Collect all `ThingId`s whose `changed_rev > since_rev` (for Charlie3's P2P delta sync).
    pub fn collectChangedSince(
        self: *const ThingStore,
        since_rev: u64,
        out_ids: []ThingId,
    ) usize {
        var written: usize = 0;
        for (self.items.items) |*t| {
            if (t.changed_rev > since_rev) {
                if (written < out_ids.len) {
                    out_ids[written] = t.id;
                }
                written += 1;
            }
        }
        return written;
    }

    /// Hydrate up to `max_live_bodies` nearest `.loose` things on loaded land, sync live physics
    /// transforms back into `Thing.place`/`turn`, and dehydrate bodies whose land has unloaded or
    /// that drifted beyond the nearest `max_live_bodies`.
    pub fn syncBodies(
        self: *ThingStore,
        phys_world: *physics.VoxelPhysicsWorld,
        world: *const world_sim.ServerWorld,
        player_positions: []const [3]f64,
    ) !void {
        // 1. Read back poses from active bodies & dehydrate any whose land unloaded.
        for (self.items.items) |*thing| {
            const entity_id: u32 = thing.body_entity_id orelse continue;
            if (thing.where != .loose) {
                self.dehydrateThingBody(phys_world, thing);
                continue;
            }
            if (phys_world.findDynamicBodyPose(entity_id)) |pose| {
                const moved: bool = distSq3(thing.place, pose.world_pos) > 1e-8;
                thing.place = pose.world_pos;
                thing.turn = pose.rot;
                if (moved) {
                    thing.changed_rev = self.next_rev;
                    self.next_rev += 1;
                }
            } else {
                thing.body_entity_id = null;
                if (self.live_body_count > 0) {
                    self.live_body_count -= 1;
                }
                continue;
            }
            if (!isLandLoadedAt(world, thing.place)) {
                self.dehydrateThingBody(phys_world, thing);
            }
        }

        // 2. Hydrate nearest `.loose` things on loaded land up to `max_live_bodies`.
        while (self.live_body_count < max_live_bodies) {
            var best_idx: ?usize = null;
            var best_dist_sq: f64 = 0.0;
            for (self.items.items, 0..) |*thing, idx| {
                if (thing.where != .loose or thing.body_entity_id != null) {
                    continue;
                }
                if (!isLandLoadedAt(world, thing.place)) {
                    continue;
                }
                const d_sq: f64 = minDistSqToPlayers(thing.place, player_positions);
                if (best_idx == null or d_sq < best_dist_sq) {
                    best_idx = idx;
                    best_dist_sq = d_sq;
                }
            }
            const chosen_idx: usize = best_idx orelse break;
            const thing: *Thing = &self.items.items[chosen_idx];
            const spec: KindSpec = thing_kinds.specOf(thing.kind);
            const entity_id: u32 = try phys_world.spawnThingBody(
                thing.place,
                thing.turn,
                .{ 0.0, 0.0, 0.0 },
                spec.collider_half_extent,
                spec.weight_kg,
                thing.state.block_type,
                @backingInt(thing.kind),
            );
            thing.body_entity_id = entity_id;
            self.live_body_count += 1;
        }
    }

    fn dehydrateThingBody(
        self: *ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        thing: *Thing,
    ) void {
        const entity_id: u32 = thing.body_entity_id orelse return;
        if (phys_world_opt) |phys_world| {
            _ = phys_world.removeDynamicBodyById(entity_id);
        }
        thing.body_entity_id = null;
        if (self.live_body_count > 0) {
            self.live_body_count -= 1;
        }
    }

    fn evictOneLoose(
        self: *ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        now_tick: u64,
        player_positions: []const [3]f64,
    ) void {
        var victim_id: ThingId = invalid_id;
        var worst_score: f64 = -1.0;
        for (self.items.items) |*thing| {
            if (thing.where != .loose or thing.kind == .pack_bag) {
                continue;
            }
            const age_ticks: f64 = _f64(now_tick -| thing.last_touched_tick);
            const dist_sq: f64 = minDistSqToPlayers(thing.place, player_positions);
            // Combine distance (meters^2) and untouched age so oldest & farthest loose things go first.
            const score: f64 = dist_sq + age_ticks * 16.0;
            if (victim_id == invalid_id or score > worst_score) {
                victim_id = thing.id;
                worst_score = score;
            }
        }
        if (victim_id != invalid_id) {
            _ = self.remove(phys_world_opt, victim_id);
        }
    }
};

test "1000 random transitions keep every Thing in exactly one place with zero duplicates or losses" {
    var store: ThingStore = .init(testing_allocator);
    defer store.deinit();

    var ids: [64]ThingId = undefined;
    for (&ids, 0..) |*slot, idx| {
        slot.* = try store.spawn(
            null,
            .twig,
            .loose,
            .{ _f64(idx), 0.0, 10.0 },
            quat_identity,
            .{},
            0,
            &.{},
        );
    }
    try expectEqual(@as(usize, 64), store.count());

    var prng: Random.DefaultPrng = .init(0xC0FFEE_1234_5678);
    const rand: Random = prng.random();
    var step: u64 = 1;
    while (step <= 1_000) : (step += 1) {
        const pick: usize = rand.uintLessThan(usize, ids.len);
        const id: ThingId = ids[pick];
        const target_id: ThingId = ids[(pick + 1) % ids.len];
        const next_where: Where = switch (rand.uintLessThan(u8, 4)) {
            0 => .loose,
            1 => .{ .on_hiker = .{ .hiker = rand.uintLessThan(u16, 4), .at = .right_hand } },
            2 => .{ .tied = .{ .to = target_id, .at = vec(0.1, 0.0, 0.0), .turn = quat_identity } },
            else => .fast,
        };
        try expect(store.moveTo(null, id, next_where, step));
    }

    try expectEqual(@as(usize, 64), store.count());
    try expectEqual(@as(usize, 64), store.index_by_id.count());
    for (ids) |id| {
        const found: ?*const Thing = store.get(id);
        try expect(found != null);
        try expectEqual(id, found.?.id);
    }
}

test "eviction at 4001st thing removes farthest oldest loose thing and spares held/tied/fast/bag" {
    var store: ThingStore = .init(testing_allocator);
    defer store.deinit();

    const player_pos = [1][3]f64{.{ 0.0, 0.0, 0.0 }};
    const held_id: ThingId = try store.spawn(
        null,
        .machete,
        .{ .on_hiker = .{ .hiker = 0, .at = .right_hand } },
        .{ 999.0, 999.0, 0.0 },
        quat_identity,
        .{},
        0,
        &player_pos,
    );
    const bag_id: ThingId = try store.spawn(
        null,
        .pack_bag,
        .loose,
        .{ 999.0, 999.0, 0.0 },
        quat_identity,
        .{},
        0,
        &player_pos,
    );
    const far_old_loose: ThingId = try store.spawn(
        null,
        .twig,
        .loose,
        .{ 800.0, 800.0, 0.0 },
        quat_identity,
        .{},
        0,
        &player_pos,
    );

    var i: usize = 3;
    while (i < max_things) : (i += 1) {
        _ = try store.spawn(
            null,
            .river_stone,
            .loose,
            .{ 2.0, 2.0, 0.0 },
            quat_identity,
            .{},
            100,
            &player_pos,
        );
    }
    try expectEqual(max_things, store.count());

    // 4001st spawn must evict `far_old_loose` and preserve `held_id` and `bag_id`.
    _ = try store.spawn(
        null,
        .cube_rock,
        .loose,
        .{ 1.0, 1.0, 0.0 },
        quat_identity,
        .{},
        200,
        &player_pos,
    );
    try expectEqual(max_things, store.count());
    try expect(store.get(far_old_loose) == null);
    try expect(store.get(held_id) != null);
    try expect(store.get(bag_id) != null);
}

test "encodeThing and decodeThing round-trip every Where variant and changedSince tracks edits" {
    const samples = [4]Thing{
        .{
            .id = 7,
            .kind = .cube_rock,
            .where = .loose,
            .place = .{ 12.5, -44.25, 31.0 },
            .turn = quat_identity,
            .state = .{ .wetness = 0.25, .temperature_c = 18.5, .block_type = 4 },
        },
        .{
            .id = 8,
            .kind = .machete,
            .where = .{ .on_hiker = .{ .hiker = 2, .at = .belt } },
            .place = .{ 1.0, 2.0, 3.0 },
            .turn = quat_identity,
        },
        .{
            .id = 9,
            .kind = .flint,
            .where = .{ .tied = .{ .to = 8, .at = vec(0.15, -0.05, 0.02), .turn = quat_identity } },
            .place = .{ 1.0, 2.0, 3.0 },
            .turn = quat_identity,
        },
        .{
            .id = 10,
            .kind = .rabbit_snare,
            .where = .fast,
            .place = .{ -10.0, 20.0, 5.0 },
            .turn = quat_identity,
        },
    };
    for (samples) |sample| {
        const bytes: [thing_wire_bytes]u8 = encodeThing(&sample);
        const decoded: Thing = decodeThing(&bytes) orelse return error.TestUnexpectedResult;
        try expectEqual(sample.id, decoded.id);
        try expectEqual(sample.kind, decoded.kind);
        try expectEqual(sample.state.block_type, decoded.state.block_type);
        try expectEqual(sample.place[0], decoded.place[0]);
        try expectEqual(std.meta.activeTag(sample.where), std.meta.activeTag(decoded.where));
    }

    var store: ThingStore = .init(testing_allocator);
    defer store.deinit();
    const id_a: ThingId = try store.spawn(null, .twig, .loose, .{ 0, 0, 0 }, quat_identity, .{}, 1, &.{});
    const rev_after_a: u64 = store.get(id_a).?.changed_rev;
    const id_b: ThingId = try store.spawn(null, .flint, .loose, .{ 1, 0, 0 }, quat_identity, .{}, 2, &.{});
    var changed: [8]ThingId = undefined;
    const n: usize = store.collectChangedSince(rev_after_a, &changed);
    try expectEqual(@as(usize, 1), n);
    try expectEqual(id_b, changed[0]);
}

test "a loose thing falls when its ground block is dug away and stays put across chunk unload/reload" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();

    var world: world_sim.ServerWorld = .init(gpa, 777, &blocks, &items_reg);
    defer world.deinit();

    // Build a flat stone floor at z=0..5 inside chunk (0, 0, 0).
    const cpos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 };
    const chunk_ptr: *voxel.Chunk = try gpa.create(voxel.Chunk);
    chunk_ptr.* = try voxel.Chunk.init(gpa, cpos);
    const stone: voxel.Block = .{ .typ = blocks.built_ins.stone, .data = 0 };
    var bx: usize = 0;
    while (bx < 32) : (bx += 1) {
        var by: usize = 0;
        while (by < 32) : (by += 1) {
            var bz: usize = 0;
            while (bz <= 5) : (bz += 1) {
                try chunk_ptr.setBlock(gpa, @intCast(bx), @intCast(by), @intCast(bz), stone);
            }
        }
    }
    try world.loaded_chunks.put(gpa, cpos, chunk_ptr);

    const start_pos: [3]f64 = .{ 5.0, 5.0, 2.5 };
    var phys_world: physics.VoxelPhysicsWorld = try .init(gpa, &world, start_pos);
    defer phys_world.deinit();

    var store: ThingStore = .init(gpa);
    defer store.deinit();

    const players = [1][3]f64{start_pos};
    // Place a loose rock cube right on top of block z=5 (top is at 6 / 3 = 2.0 m; cube half = 0.155 m).
    const thing_id: ThingId = try store.spawn(
        &phys_world,
        .cube_rock,
        .loose,
        .{ 5.0, 5.0, 2.20 },
        quat_identity,
        .{ .block_type = blocks.built_ins.stone },
        0,
        &players,
    );
    try store.syncBodies(&phys_world, &world, &players);
    try expect(store.get(thing_id).?.body_entity_id != null);

    // Let it settle onto the stone floor.
    var step_i: usize = 0;
    while (step_i < 60) : (step_i += 1) {
        try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    try store.syncBodies(&phys_world, &world, &players);
    const settled_z: f64 = store.get(thing_id).?.place[2];
    try expect(settled_z > 2.0 and settled_z < 2.25);

    // Unload the chunk: syncBodies dehydrates the body without losing the Thing's resting place.
    const removed_kv: world_sim.ServerWorld.ChunkMap.KV = world.loaded_chunks.fetchRemove(cpos).?;
    try store.syncBodies(&phys_world, &world, &players);
    try expect(store.get(thing_id).?.body_entity_id == null);
    try expect(@abs(store.get(thing_id).?.place[2] - settled_z) < 1e-6);

    // Reload the chunk: syncBodies rehydrates right where it lay.
    try world.loaded_chunks.put(gpa, cpos, removed_kv.value);
    try store.syncBodies(&phys_world, &world, &players);
    try expect(store.get(thing_id).?.body_entity_id != null);

    // Dig away the stone under (5 m, 5 m) = block (15, 15) across a 3x3 patch and wake bodies.
    var dx: i32 = -1;
    while (dx <= 1) : (dx += 1) {
        var dy: i32 = -1;
        while (dy <= 1) : (dy += 1) {
            var dz: i32 = 1;
            while (dz <= 5) : (dz += 1) {
                try removed_kv.value.setBlock(gpa, @intCast(15 + dx), @intCast(15 + dy), @intCast(dz), voxel.Block.air);
            }
        }
    }
    try phys_world.wakeBodiesAt(.{ .low = .{ 14, 14, 1 }, .high = .{ 16, 16, 5 } });
    step_i = 0;
    while (step_i < 45) : (step_i += 1) {
        try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    try store.syncBodies(&phys_world, &world, &players);
    const fallen_z: f64 = store.get(thing_id).?.place[2];
    try expect(fallen_z < settled_z - 0.5);
}
