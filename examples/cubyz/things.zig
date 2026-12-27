//! Unified Physical Thing Registry, Body Lifecycle, Wire Codec & `things.bin` (`examples/cubyz/things.zig`)
//!
//! Single authoritative list for every physical object that is not standing terrain (`robot_oft_plan.md`
//! section 7.2 & `things_work_plan.md` Steps 1 & 3): loose building cubes, firewood, stones, flint,
//! cordage, tools, food, traps, and the carried pack bag.
//!
//! Core invariants:
//!   - **Exactly One Place:** Every `Thing` sits in one of `.loose`, `.on_hiker`, `.tied`, or `.fast`.
//!     All state transitions go through `ThingStore.moveTo` (or `apply` for P2P updates).
//!   - **Bodies Come and Go, Things Stay:** Up to `max_things = 4000` things are remembered across the
//!     world, while up to `max_live_bodies = 300` nearest `.loose` things on loaded land hold active
//!     `zimrphysics` rigid bodies via `VoxelPhysicsWorld.spawnThingBody`. When 300 bodies are alive,
//!     a nearer thing on loaded land swaps out the farthest hydrated body automatically.
//!   - **Co-op Ready (C2):** Separate `changed_rev` (structural/state/rest) vs `moved_rev` (motion),
//!     1,024-entry `removed_log`, `mover`/`taken` authority fields, host-only `allow_eviction`, and
//!     strictly validated 96-byte wire records shared verbatim with `things.bin` (+ CRC32).
//!   - **Zero Mutable Globals:** Every world/test owns its own `ThingStore` explicitly.
//!
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");
const voxel = @import("voxel.zig");
const items = @import("items.zig");
const world_sim = @import("world_sim.zig");
const physics = @import("physics.zig");
const entities_fx = @import("entities_fx.zig");
const thing_kinds = @import("thing_kinds.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const AutoHashMapUnmanaged = std.AutoHashMapUnmanaged;
const Quat = zm.Quat;
const Vec = zm.Vec;
const _f32 = zm._f32;
const _f64 = zm._f64;
const clamp = zm.clamp;
const rotate = zm.rotate;
const vec = zm.vec;
const readInt = std.mem.readInt;
const writeInt = std.mem.writeInt;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectError = std.testing.expectError;
const testing_allocator = std.testing.allocator;
const Random = std.Random;
const eql = std.mem.eql;

const quat_identity: Quat = .{ 0.0, 0.0, 0.0, 1.0 };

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
/// Ring buffer size of recently removed `{id, rev}` tombstones for P2P delta sync.
pub const removed_log_capacity: usize = 1_024;
/// Maximum world coordinate magnitude accepted by `decodeThing` (safely fits `i32` 1/3 m blocks).
pub const max_valid_coord_m: f64 = 1_000_000.0;

/// `things.bin` archive magic & version (`"OFTT"`, version 1, trailing CRC32).
pub const archive_magic = [4]u8{ 'O', 'F', 'T', 'T' };
pub const archive_version: u32 = 1;
pub const archive_header_bytes: usize = 12;
pub const archive_trailer_bytes: usize = 4;

pub const ArchiveError = error{
    CorruptThingsArchive,
    UnsupportedThingsVersion,
    OutOfMemory,
};

/// Tombstone entry recorded by `ThingStore.remove` so P2P delta sync knows what disappeared.
pub const RemovedRecord = struct {
    id: ThingId = invalid_id,
    rev: u64 = 0,
};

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
    /// Held, worn, or stowed on a hiker (`0` = host; guest = `(first_number >> 20) & 0x7ff`).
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
    /// Hiker index whose device currently simulates this thing's physics (`0` = host).
    mover: u16 = 0,
    /// Monotonic ownership generation bumped whenever a hiker takes over this thing.
    taken: u16 = 0,
    /// Live `VoxelPhysicsWorld` entity ID when currently hydrated as a dynamic body, else `null`.
    body_entity_id: ?u32 = null,
    /// True while the hydrated body was awake/moving on the previous sync (so coming to rest
    /// bumps `changed_rev` once instead of 60 times a second while rolling).
    was_moving: bool = false,
    /// Monotonic tick when this thing was last spawned, moved, or touched (for LRU eviction).
    last_touched_tick: u64 = 0,
    /// Structural/state/rest revision (must arrive reliably over P2P).
    changed_rev: u64 = 0,
    /// Motion-only revision bumped while rolling/falling (sent best-effort at ~10 Hz).
    moved_rev: u64 = 0,
};

fn isFiniteF32(val: f32) bool {
    return (val - val) == 0.0;
}

fn isFiniteF64(val: f64) bool {
    return (val - val) == 0.0;
}

fn isValidUnitQuat(q: Quat) bool {
    if (!isFiniteF32(q[0]) or !isFiniteF32(q[1]) or !isFiniteF32(q[2]) or !isFiniteF32(q[3])) {
        return false;
    }
    const len_sq: f32 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    return len_sq >= 0.85 and len_sq <= 1.15;
}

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
    if (!isFiniteF64(world_pos[0]) or !isFiniteF64(world_pos[1]) or !isFiniteF64(world_pos[2])) {
        return false;
    }
    if (@abs(world_pos[0]) > max_valid_coord_m or
        @abs(world_pos[1]) > max_valid_coord_m or
        @abs(world_pos[2]) > max_valid_coord_m)
    {
        return false;
    }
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

fn packUnitU16(val: f32) u16 {
    return @round(clamp(val, 0.0, 1.0) * 65535.0);
}

fn unpackUnitU16(raw: u16) f32 {
    return _f32(raw) / 65535.0;
}

/// Encode one `Thing` into a fixed 96-byte little-endian record shared by P2P co-op and `things.bin`.
/// Layout:
///   0..4   id (u32)
///   4..6   kind (u16)
///   6..8   state.block_type (u16)
///   8..32  place ([3]f64)
///   32..48 turn (Quat, 4 x f32)
///   48..50 state.wetness (u16 UNORM 0..1)
///   50..52 state.fuel_left (u16 UNORM 0..1)
///   52..54 state.food_left (u16 UNORM 0..1)
///   54..56 mover (u16)
///   56..58 taken (u16)
///   58..62 state.temperature_c (f32)
///   62..66 state.cook_progress (f32)
///   66     Where.Tag (u8)
///   67     Where.Spot (u8, for .on_hiker)
///   68..70 on_hiker.hiker (u16) OR 68..92 tied { to: u32, at: [3]f32, turn: [4]i16 SNORM }
///   92..96 reserved (0)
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
    writeInt(u16, out[48..50], packUnitU16(thing.state.wetness), .little);
    writeInt(u16, out[50..52], packUnitU16(thing.state.fuel_left), .little);
    writeInt(u16, out[52..54], packUnitU16(thing.state.food_left), .little);
    writeInt(u16, out[54..56], thing.mover, .little);
    writeInt(u16, out[56..58], thing.taken, .little);
    writeF32(&out, 58, thing.state.temperature_c);
    writeF32(&out, 62, thing.state.cook_progress);
    switch (thing.where) {
        .loose => {
            out[66] = @backingInt(Where.Tag.loose);
        },
        .on_hiker => |h| {
            out[66] = @backingInt(Where.Tag.on_hiker);
            out[67] = @backingInt(h.at);
            writeInt(u16, out[68..70], h.hiker, .little);
        },
        .tied => |t| {
            out[66] = @backingInt(Where.Tag.tied);
            writeInt(u32, out[68..72], t.to, .little);
            writeF32(&out, 72, t.at[0]);
            writeF32(&out, 76, t.at[1]);
            writeF32(&out, 80, t.at[2]);
            inline for (0..4) |c| {
                const clamped: f32 = clamp(t.turn[c], -1.0, 1.0);
                const q16: i16 = @round(clamped * 32767.0);
                writeInt(i16, out[84 + c * 2 ..][0..2], q16, .little);
            }
        },
        .fast => {
            out[66] = @backingInt(Where.Tag.fast);
        },
    }
    return out;
}

/// Decode one 96-byte little-endian wire record back into a `Thing`. Strictly refuses invalid
/// enums, NaN/Inf floats, out-of-world coordinates (`|place| > 1e6`), or non-unit quaternions so
/// a corrupt file or broken peer packet can never crash `syncBodies`.
pub fn decodeThing(raw: *const [thing_wire_bytes]u8) ?Thing {
    const id: ThingId = readInt(u32, raw[0..4], .little);
    if (id == invalid_id) {
        return null;
    }
    const kind_raw: u16 = readInt(u16, raw[4..6], .little);
    const kind: ThingKind = std.enums.fromInt(ThingKind, kind_raw) orelse return null;
    const block_type: u16 = readInt(u16, raw[6..8], .little);
    const place: [3]f64 = .{ readF64(raw, 8), readF64(raw, 16), readF64(raw, 24) };
    for (place) |coord| {
        if (!isFiniteF64(coord) or @abs(coord) > max_valid_coord_m) {
            return null;
        }
    }
    const turn: Quat = .{ readF32(raw, 32), readF32(raw, 36), readF32(raw, 40), readF32(raw, 44) };
    if (!isValidUnitQuat(turn)) {
        return null;
    }
    const temp_c: f32 = readF32(raw, 58);
    const cook_p: f32 = readF32(raw, 62);
    if (!isFiniteF32(temp_c) or !isFiniteF32(cook_p) or
        temp_c < -273.15 or temp_c > 5000.0 or cook_p < 0.0 or cook_p > 10.0)
    {
        return null;
    }
    const state: ThingState = .{
        .wetness = unpackUnitU16(readInt(u16, raw[48..50], .little)),
        .fuel_left = unpackUnitU16(readInt(u16, raw[50..52], .little)),
        .food_left = unpackUnitU16(readInt(u16, raw[52..54], .little)),
        .temperature_c = temp_c,
        .block_type = block_type,
        .cook_progress = cook_p,
    };
    const mover: u16 = readInt(u16, raw[54..56], .little);
    const taken: u16 = readInt(u16, raw[56..58], .little);
    const tag: Where.Tag = std.enums.fromInt(Where.Tag, raw[66]) orelse return null;
    const where: Where = switch (tag) {
        .loose => .loose,
        .on_hiker => blk: {
            const spot: Where.Spot = std.enums.fromInt(Where.Spot, raw[67]) orelse return null;
            const hiker: u16 = readInt(u16, raw[68..70], .little);
            break :blk .{ .on_hiker = .{ .hiker = hiker, .at = spot } };
        },
        .tied => blk: {
            const to: ThingId = readInt(u32, raw[68..72], .little);
            const ax: f32 = readF32(raw, 72);
            const ay: f32 = readF32(raw, 76);
            const az: f32 = readF32(raw, 80);
            if (!isFiniteF32(ax) or !isFiniteF32(ay) or !isFiniteF32(az) or
                @abs(ax) > 100.0 or @abs(ay) > 100.0 or @abs(az) > 100.0)
            {
                return null;
            }
            var q: Quat = .{ 0.0, 0.0, 0.0, 1.0 };
            inline for (0..4) |c| {
                const q16: i16 = readInt(i16, raw[84 + c * 2 ..][0..2], .little);
                q[c] = _f32(q16) / 32767.0;
            }
            if (!isValidUnitQuat(q)) {
                return null;
            }
            break :blk .{ .tied = .{ .to = to, .at = vec(ax, ay, az), .turn = q } };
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
        .mover = mover,
        .taken = taken,
    };
}

/// Return true if a thing in `where` holds an active physics rigid body (either lying `.loose`
/// in the world or actively carried in the hiker's hands by `building.Hold`).
pub fn keepsLiveBody(where: Where) bool {
    return switch (where) {
        .loose => true,
        .on_hiker => |h| h.at == .left_hand or h.at == .right_hand or h.at == .both_hands,
        .tied, .fast => false,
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
    /// Only the host evicts loose things at `max_things`; guests set this to `false`.
    allow_eviction: bool = true,
    /// Local hiker authority index (`0` = host/solo, `1..2047` = guest) so `syncBodies` only bumps
    /// outgoing revisions for things this peer currently owns (`mover == local_hiker_id`).
    local_hiker_id: u16 = 0,
    /// Ring buffer of the last 1,024 removed `{id, rev}` tombstones for P2P delta sync.
    removed_log: [removed_log_capacity]RemovedRecord = @splat(.{}),
    removed_head: usize = 0,

    pub fn init(allocator: Allocator) ThingStore {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *ThingStore) void {
        self.items.deinit(self.allocator);
        self.index_by_id.deinit(self.allocator);
    }

    /// Drop every remembered thing and despawn any live physics bodies (world teardown / reload).
    pub fn clear(self: *ThingStore, phys_world_opt: ?*physics.VoxelPhysicsWorld) void {
        if (phys_world_opt) |phys_world| {
            for (self.items.items) |*thing| {
                self.dehydrateThingBody(phys_world, thing);
            }
        }
        self.items.clearRetainingCapacity();
        self.index_by_id.clearRetainingCapacity();
        self.next_id = 1;
        self.next_rev = 1;
        self.live_body_count = 0;
        self.local_hiker_id = 0;
        self.removed_log = @splat(.{});
        self.removed_head = 0;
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

    /// Spawn a new `Thing` in the store. When already at `max_things` and `allow_eviction` is true
    /// (host only), evicts the `.loose` thing that has lain untouched longest and lies farthest from
    /// `player_positions` (never evicting held, tied, fast, or `pack_bag` things).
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
        if (self.items.items.len >= max_things and self.allow_eviction) {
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
            .mover = self.local_hiker_id,
            .last_touched_tick = now_tick,
            .changed_rev = rev,
            .moved_rev = rev,
        });
        errdefer _ = self.items.pop();
        try self.index_by_id.put(self.allocator, id, idx);
        return id;
    }

    /// Install or update a `Thing` received over P2P under its own `incoming.id` (C2).
    /// Respects ownership tie-breaking: higher `taken` wins, then lower `mover`.
    pub fn apply(
        self: *ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        incoming: Thing,
        now_tick: u64,
    ) Allocator.Error!bool {
        return self.applyInternal(phys_world_opt, incoming, now_tick, false, true);
    }

    /// Install or update a `Thing` received from a P2P peer without bumping local outgoing dirty
    /// revisions (preventing echo loops). When `force_host_authority` is true (on guests), host
    /// corrections override local ownership tie-breaks unconditionally.
    pub fn applyFromNetwork(
        self: *ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        incoming: Thing,
        now_tick: u64,
        force_host_authority: bool,
    ) Allocator.Error!bool {
        return self.applyInternal(phys_world_opt, incoming, now_tick, force_host_authority, false);
    }

    fn applyInternal(
        self: *ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        incoming: Thing,
        now_tick: u64,
        force_host_authority: bool,
        bump_rev: bool,
    ) Allocator.Error!bool {
        if (incoming.id == invalid_id) {
            return false;
        }
        if (self.index_by_id.get(incoming.id)) |idx| {
            const cur: *Thing = &self.items.items[idx];
            if (!force_host_authority and
                (incoming.taken < cur.taken or (incoming.taken == cur.taken and incoming.mover > cur.mover)))
            {
                return false;
            }
            const keep_body: ?u32 = cur.body_entity_id;
            if (incoming.where != .loose) {
                self.dehydrateThingBody(phys_world_opt, cur);
            }
            cur.kind = incoming.kind;
            cur.where = incoming.where;
            cur.place = incoming.place;
            cur.turn = incoming.turn;
            cur.state = incoming.state;
            cur.mover = incoming.mover;
            cur.taken = incoming.taken;
            cur.body_entity_id = if (incoming.where == .loose) keep_body else null;
            cur.was_moving = false;
            cur.last_touched_tick = now_tick;
            if (cur.where == .loose) {
                if (cur.body_entity_id) |bid| {
                    if (phys_world_opt) |phys_world| {
                        phys_world.putBodyAt(bid, cur.place, cur.turn, 0.05);
                    }
                }
            }
            if (bump_rev) {
                const rev: u64 = self.next_rev;
                self.next_rev += 1;
                cur.changed_rev = rev;
                cur.moved_rev = rev;
            } else {
                cur.changed_rev = 0;
                cur.moved_rev = 0;
            }
            return true;
        }
        var installed: Thing = incoming;
        installed.body_entity_id = null;
        installed.was_moving = false;
        installed.last_touched_tick = now_tick;
        if (bump_rev) {
            const rev: u64 = self.next_rev;
            self.next_rev += 1;
            installed.changed_rev = rev;
            installed.moved_rev = rev;
        } else {
            installed.changed_rev = 0;
            installed.moved_rev = 0;
        }
        const idx: usize = self.items.items.len;
        try self.items.append(self.allocator, installed);
        errdefer _ = self.items.pop();
        try self.index_by_id.put(self.allocator, installed.id, idx);
        return true;
    }

    /// Apply a best-effort Channel 0 motion pose update for a remotely moved/carried `Thing`
    /// without bumping local outgoing revisions.
    pub fn applyPoseFromNetwork(
        self: *ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        id: ThingId,
        place: [3]f64,
        turn: Quat,
        now_tick: u64,
    ) bool {
        const thing: *Thing = self.getMut(id) orelse return false;
        thing.place = place;
        thing.turn = turn;
        thing.last_touched_tick = now_tick;
        if (thing.where == .loose) {
            if (thing.body_entity_id) |bid| {
                if (phys_world_opt) |phys_world| {
                    phys_world.putBodyAt(bid, place, turn, 0.05);
                }
            }
        }
        return true;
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
        if (new_where == .on_hiker) {
            thing.mover = new_where.on_hiker.hiker;
            thing.taken +%= 1;
        }
        thing.last_touched_tick = now_tick;
        thing.changed_rev = self.next_rev;
        self.next_rev += 1;
        return true;
    }

    /// Update a thing's world pose and bump its motion-only revision (`moved_rev`).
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
        thing.moved_rev = self.next_rev;
        self.next_rev += 1;
        return true;
    }

    /// Permanently remove `id` from the store, despawning its live physics body if hydrated, and
    /// recording a tombstone in `removed_log` for P2P delta sync.
    pub fn remove(
        self: *ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        id: ThingId,
    ) bool {
        return self.removeInternal(phys_world_opt, id, true);
    }

    /// Remove `id` because another peer removed it, without emitting a duplicate outgoing tombstone.
    pub fn removeFromNetwork(
        self: *ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        id: ThingId,
    ) bool {
        return self.removeInternal(phys_world_opt, id, false);
    }

    fn removeInternal(
        self: *ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        id: ThingId,
        record_tombstone: bool,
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
        if (record_tombstone) {
            const rev: u64 = self.next_rev;
            self.next_rev += 1;
            self.removed_log[self.removed_head] = .{ .id = id, .rev = rev };
            self.removed_head = (self.removed_head + 1) % removed_log_capacity;
        }
        return true;
    }

    /// Release every `.on_hiker` thing owned by `hiker` back to `.loose` at `drop_place` (called on
    /// Host when a guest disconnects while carrying something so nothing stays stranded in limbo).
    pub fn releaseHikerThings(
        self: *ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        hiker: u16,
        drop_place: [3]f64,
        now_tick: u64,
    ) usize {
        var released: usize = 0;
        for (self.items.items) |*thing| {
            if (thing.where != .on_hiker or thing.where.on_hiker.hiker != hiker) {
                continue;
            }
            self.dehydrateThingBody(phys_world_opt, thing);
            thing.where = .loose;
            thing.place = .{ drop_place[0], drop_place[1], drop_place[2] + 0.25 };
            thing.mover = 0;
            thing.taken +%= 1;
            thing.last_touched_tick = now_tick;
            const rev: u64 = self.next_rev;
            self.next_rev += 1;
            thing.changed_rev = rev;
            thing.moved_rev = rev;
            released += 1;
        }
        return released;
    }

    /// Collect all `ThingId`s whose `changed_rev > since_rev` (reliable P2P sync).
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

    /// Collect all `ThingId`s whose `moved_rev > since_rev` (best-effort 10 Hz motion sync).
    pub fn collectMovedSince(
        self: *const ThingStore,
        since_rev: u64,
        out_ids: []ThingId,
    ) usize {
        var written: usize = 0;
        for (self.items.items) |*t| {
            if (t.moved_rev > since_rev) {
                if (written < out_ids.len) {
                    out_ids[written] = t.id;
                }
                written += 1;
            }
        }
        return written;
    }

    /// Collect recently removed `ThingId`s whose tombstone `rev > since_rev`.
    pub fn collectRemovedSince(
        self: *const ThingStore,
        since_rev: u64,
        out_ids: []ThingId,
    ) usize {
        var written: usize = 0;
        for (self.removed_log) |rec| {
            if (rec.id != invalid_id and rec.rev > since_rev) {
                if (written < out_ids.len) {
                    out_ids[written] = rec.id;
                }
                written += 1;
            }
        }
        return written;
    }

    /// Hydrate up to `max_live_bodies` nearest `.loose` things on loaded land, sync live physics
    /// transforms back into `Thing.place`/`turn` (bumping `moved_rev` while moving and `changed_rev`
    /// once when coming to rest), dehydrate bodies whose land unloaded, and swap out the farthest
    /// hydrated `.loose` body whenever a nearer `.loose` thing needs a slot. Hand-held things
    /// (`keepsLiveBody`) retain their live rigid body while carried by `building.Hold`.
    pub fn syncBodies(
        self: *ThingStore,
        phys_world: *physics.VoxelPhysicsWorld,
        world: *const world_sim.ServerWorld,
        player_positions: []const [3]f64,
    ) !void {
        // 1. Read back poses from active bodies & dehydrate any whose land unloaded.
        for (self.items.items) |*thing| {
            const entity_id: u32 = thing.body_entity_id orelse continue;
            if (!keepsLiveBody(thing.where)) {
                self.dehydrateThingBody(phys_world, thing);
                continue;
            }
            if (phys_world.findDynamicBodyPose(entity_id)) |pose| {
                const moved: bool = distSq3(thing.place, pose.world_pos) > 1e-8;
                thing.place = pose.world_pos;
                thing.turn = pose.rot;
                if (thing.mover == self.local_hiker_id) {
                    if (moved) {
                        thing.moved_rev = self.next_rev;
                        self.next_rev += 1;
                        thing.was_moving = true;
                    } else if (thing.was_moving and pose.asleep) {
                        // Came to rest: bump reliable `changed_rev` once so peers lock in final spot.
                        thing.was_moving = false;
                        thing.changed_rev = self.next_rev;
                        self.next_rev += 1;
                    }
                } else {
                    thing.was_moving = false;
                }
            } else {
                thing.body_entity_id = null;
                thing.was_moving = false;
                if (self.live_body_count > 0) {
                    self.live_body_count -= 1;
                }
                continue;
            }
            if (thing.where == .loose and !isLandLoadedAt(world, thing.place)) {
                self.dehydrateThingBody(phys_world, thing);
            }
        }

        // 2. Hydrate nearest `.loose` things on loaded land; if at `max_live_bodies`, swap out
        //    the farthest currently hydrated `.loose` body whenever a nearer one waits.
        while (true) {
            var nearest_idx: ?usize = null;
            var nearest_dist_sq: f64 = 0.0;
            for (self.items.items, 0..) |*thing, idx| {
                if (thing.where != .loose or thing.body_entity_id != null) {
                    continue;
                }
                if (!isLandLoadedAt(world, thing.place)) {
                    continue;
                }
                const d_sq: f64 = minDistSqToPlayers(thing.place, player_positions);
                if (nearest_idx == null or d_sq < nearest_dist_sq) {
                    nearest_idx = idx;
                    nearest_dist_sq = d_sq;
                }
            }
            const chosen_idx: usize = nearest_idx orelse break;

            if (self.live_body_count >= max_live_bodies) {
                // Find the farthest hydrated `.loose` body; swap only if strictly farther (hysteresis +1 m^2).
                var farthest_idx: ?usize = null;
                var farthest_dist_sq: f64 = 0.0;
                for (self.items.items, 0..) |*thing, idx| {
                    if (thing.where != .loose or thing.body_entity_id == null) {
                        continue;
                    }
                    const d_sq: f64 = minDistSqToPlayers(thing.place, player_positions);
                    if (farthest_idx == null or d_sq > farthest_dist_sq) {
                        farthest_idx = idx;
                        farthest_dist_sq = d_sq;
                    }
                }
                const evict_idx: usize = farthest_idx orelse break;
                if (farthest_dist_sq <= nearest_dist_sq + 1.0) {
                    break;
                }
                self.dehydrateThingBody(phys_world, &self.items.items[evict_idx]);
            }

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
            thing.was_moving = false;
            self.live_body_count += 1;
        }
    }

    /// Emit oriented box instances into `out_boxes` for every visible `.loose`, `.fast`, and
    /// hand-held physical `Thing` in floating-origin local space. Building cubes carry their
    /// original terrain block's texture layer and tint via `entities_fx.boxVisualForBlock`; all
    /// other kinds render their procedural `thing_kinds.KindSpec.boxes` parts.
    pub fn emitWorldBoxes(
        self: *const ThingStore,
        blocks: *const voxel.BlockRegistry,
        phys_world: *const physics.VoxelPhysicsWorld,
        out_boxes: []entities_fx.OrientedBoxInstance,
        io_count: *usize,
    ) void {
        const origin: [3]i32 = phys_world.floating_origin;
        for (self.items.items) |*thing| {
            if (io_count.* >= out_boxes.len) {
                return;
            }
            const visible: bool = switch (thing.where) {
                .loose => true,
                .fast => thing.kind != .rabbit_snare,
                .on_hiker => |h| h.at == .left_hand or h.at == .right_hand or h.at == .both_hands,
                .tied => false,
            };
            if (!visible) {
                continue;
            }
            var world_pos: [3]f64 = thing.place;
            var rot: Quat = thing.turn;
            if (thing.body_entity_id) |eid| {
                if (phys_world.findDynamicBodyPose(eid)) |pose| {
                    world_pos = pose.world_pos;
                    rot = pose.rot;
                }
            }
            const local_pos: [3]f32 = .{
                @floatCast(world_pos[0] - _f64(origin[0])),
                @floatCast(world_pos[1] - _f64(origin[1])),
                @floatCast(world_pos[2] - _f64(origin[2])),
            };
            const spec: KindSpec = thing_kinds.specOf(thing.kind);
            if (spec.caps.is_cube) {
                const block_type: u16 = if (thing.state.block_type != 0)
                    thing.state.block_type
                else switch (thing.kind) {
                    .cube_wood => blocks.built_ins.oak_log,
                    .cube_dirt => blocks.built_ins.dirt,
                    .cube_snow => blocks.built_ins.snow,
                    else => blocks.built_ins.stone,
                };
                const vis: entities_fx.BoxVisual = entities_fx.boxVisualForBlock(blocks, block_type);
                out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                    local_pos,
                    spec.collider_half_extent,
                    rot,
                    vis.tint,
                    vis.layer,
                );
                io_count.* += 1;
                continue;
            }
            for (spec.boxes) |part| {
                if (io_count.* >= out_boxes.len) {
                    return;
                }
                const offset_world: Vec = rotate(rot, vec(part.offset[0], part.offset[1], part.offset[2]));
                const center: [3]f32 = .{
                    local_pos[0] + offset_world[0],
                    local_pos[1] + offset_world[1],
                    local_pos[2] + offset_world[2],
                };
                const layer: f32 = if (part.texture_layer == 0) -1.0 else _f32(part.texture_layer);
                out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                    center,
                    part.half_extent,
                    rot,
                    .{ part.tint[0], part.tint[1], part.tint[2] },
                    layer,
                );
                io_count.* += 1;
            }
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
        thing.was_moving = false;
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

/// Serialize `store` into a `things.bin` byte slice (`"OFTT"` + version + count + records + CRC32).
/// Caller owns the returned slice and frees it with `allocator.free`.
pub fn encodeThingsBin(allocator: Allocator, store: *const ThingStore) Allocator.Error![]u8 {
    const record_count: usize = store.items.items.len;
    const total_bytes: usize = archive_header_bytes + record_count * thing_wire_bytes + archive_trailer_bytes;
    const buf: []u8 = try allocator.alloc(u8, total_bytes);
    @memcpy(buf[0..4], &archive_magic);
    writeInt(u32, buf[4..8], archive_version, .little);
    writeInt(u32, buf[8..12], @intCast(record_count), .little);
    var offset: usize = archive_header_bytes;
    for (store.items.items) |*thing| {
        const rec: [thing_wire_bytes]u8 = encodeThing(thing);
        @memcpy(buf[offset..][0..thing_wire_bytes], &rec);
        offset += thing_wire_bytes;
    }
    const crc: u32 = std.hash.Crc32.hash(buf[0..offset]);
    writeInt(u32, buf[offset..][0..4], crc, .little);
    return buf;
}

/// Parse a `things.bin` buffer into `out_store` (replacing any prior entries only after full
/// magic, version, length, CRC32, and per-record validation succeed). Any thing that was held by
/// a guest (`hiker != 0`) when the world was saved comes back `.loose` at its saved `place`.
pub fn decodeThingsBin(raw: []const u8, out_store: *ThingStore) ArchiveError!void {
    if (raw.len < archive_header_bytes + archive_trailer_bytes) {
        return error.CorruptThingsArchive;
    }
    if (!eql(u8, raw[0..4], &archive_magic)) {
        return error.CorruptThingsArchive;
    }
    const version: u32 = readInt(u32, raw[4..8], .little);
    if (version != archive_version) {
        return error.UnsupportedThingsVersion;
    }
    const record_count: u32 = readInt(u32, raw[8..12], .little);
    if (record_count > max_things) {
        return error.CorruptThingsArchive;
    }
    const payload_end: usize = archive_header_bytes + @as(usize, record_count) * thing_wire_bytes;
    if (raw.len != payload_end + archive_trailer_bytes) {
        return error.CorruptThingsArchive;
    }
    const expected_crc: u32 = readInt(u32, raw[payload_end..][0..4], .little);
    const actual_crc: u32 = std.hash.Crc32.hash(raw[0..payload_end]);
    if (actual_crc != expected_crc) {
        return error.CorruptThingsArchive;
    }

    // Validate every record before mutating `out_store` so a corrupt file leaves `out_store` untouched.
    var parsed: ArrayList(Thing) = .empty;
    defer parsed.deinit(out_store.allocator);
    try parsed.ensureTotalCapacity(out_store.allocator, record_count);

    var max_seen_id: ThingId = 0;
    var i: usize = 0;
    while (i < record_count) : (i += 1) {
        const start: usize = archive_header_bytes + i * thing_wire_bytes;
        const rec_ptr: *const [thing_wire_bytes]u8 = raw[start..][0..thing_wire_bytes];
        var thing: Thing = decodeThing(rec_ptr) orelse return error.CorruptThingsArchive;
        // Guest-held things drop loose where they were when the host reopens the world.
        if (thing.where == .on_hiker and thing.where.on_hiker.hiker != 0) {
            thing.where = .loose;
            thing.mover = 0;
        }
        if (thing.id > max_seen_id) {
            max_seen_id = thing.id;
        }
        parsed.appendAssumeCapacity(thing);
    }

    out_store.items.clearRetainingCapacity();
    out_store.index_by_id.clearRetainingCapacity();
    out_store.live_body_count = 0;
    for (parsed.items) |thing| {
        const idx: usize = out_store.items.items.len;
        try out_store.items.append(out_store.allocator, thing);
        try out_store.index_by_id.put(out_store.allocator, thing.id, idx);
    }
    if (max_seen_id >= out_store.next_id) {
        out_store.next_id = max_seen_id +% 1;
        if (out_store.next_id == invalid_id) {
            out_store.next_id = 1;
        }
    }
}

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

test "encodeThing/decodeThing validate NaN/Inf/bounds and C2 apply/removed/moved_rev work cleanly" {
    const samples = [4]Thing{
        .{
            .id = 7,
            .kind = .cube_rock,
            .where = .loose,
            .place = .{ 12.5, -44.25, 31.0 },
            .turn = quat_identity,
            .state = .{ .wetness = 0.25, .temperature_c = 18.5, .block_type = 4 },
            .mover = 2,
            .taken = 5,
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
        try expectEqual(sample.mover, decoded.mover);
        try expectEqual(sample.taken, decoded.taken);
        try expectEqual(sample.state.block_type, decoded.state.block_type);
        try expectEqual(sample.place[0], decoded.place[0]);
        try expectEqual(std.meta.activeTag(sample.where), std.meta.activeTag(decoded.where));
    }

    // Corrupt coordinate (1e300) and zero quaternion must be refused cleanly.
    var bad_coord: Thing = samples[0];
    bad_coord.place[0] = 1e300;
    const bad_coord_bytes: [thing_wire_bytes]u8 = encodeThing(&bad_coord);
    try expect(decodeThing(&bad_coord_bytes) == null);

    var bad_quat: Thing = samples[0];
    bad_quat.turn = .{ 0.0, 0.0, 0.0, 0.0 };
    const bad_quat_bytes: [thing_wire_bytes]u8 = encodeThing(&bad_quat);
    try expect(decodeThing(&bad_quat_bytes) == null);

    // C2: apply installs under incoming ID, respects taken/mover, remove records tombstone.
    var store: ThingStore = .init(testing_allocator);
    defer store.deinit();
    try expect(try store.apply(null, samples[0], 10));
    try expectEqual(@as(u16, 5), store.get(7).?.taken);
    var stale: Thing = samples[0];
    stale.taken = 4;
    try expect(!(try store.apply(null, stale, 11)));
    const rev_before_remove: u64 = store.next_rev - 1;
    try expect(store.remove(null, 7));
    var rem_buf: [8]ThingId = undefined;
    try expectEqual(@as(usize, 1), store.collectRemovedSince(rev_before_remove, &rem_buf));
    try expectEqual(@as(ThingId, 7), rem_buf[0]);
}

test "things.bin round-trips 4000 things byte-for-byte, refuses corrupt CRC, and drops guest-held loose" {
    const gpa: Allocator = testing_allocator;
    var store: ThingStore = .init(gpa);
    defer store.deinit();

    var i: usize = 0;
    while (i < max_things) : (i += 1) {
        const kind: ThingKind = ThingKind.all[i % ThingKind.all.len];
        const where: Where = if (i == 0)
            .{ .on_hiker = .{ .hiker = 0, .at = .right_hand } }
        else
            .loose;
        _ = try store.spawn(
            null,
            kind,
            where,
            .{ _f64(i) * 0.25, -_f64(i % 97), 12.0 },
            quat_identity,
            .{ .wetness = 0.25, .fuel_left = 0.75, .food_left = 1.0, .block_type = @intCast(i % 16) },
            i,
            &.{},
        );
    }
    const bytes1: []u8 = try encodeThingsBin(gpa, &store);
    defer gpa.free(bytes1);

    var reloaded: ThingStore = .init(gpa);
    defer reloaded.deinit();
    try decodeThingsBin(bytes1, &reloaded);
    try expectEqual(max_things, reloaded.count());

    const bytes2: []u8 = try encodeThingsBin(gpa, &reloaded);
    defer gpa.free(bytes2);
    try expectEqualSlices(u8, bytes1, bytes2);

    // Flipping a single byte must fail CRC check without mutating `reloaded`.
    bytes1[archive_header_bytes + 17] ^= 0x01;
    try expectError(error.CorruptThingsArchive, decodeThingsBin(bytes1, &reloaded));
    try expectEqual(max_things, reloaded.count());

    // Guest-held (`hiker != 0`) thing comes back `.loose` when the host reopens the world.
    var guest_store: ThingStore = .init(gpa);
    defer guest_store.deinit();
    const gid: ThingId = try guest_store.spawn(
        null,
        .machete,
        .{ .on_hiker = .{ .hiker = 3, .at = .right_hand } },
        .{ 4.0, 5.0, 6.0 },
        quat_identity,
        .{},
        1,
        &.{},
    );
    const gbytes: []u8 = try encodeThingsBin(gpa, &guest_store);
    defer gpa.free(gbytes);
    var g_out: ThingStore = .init(gpa);
    defer g_out.deinit();
    try decodeThingsBin(gbytes, &g_out);
    try expectEqual(Where.loose, g_out.get(gid).?.where);
}

test "a loose thing falls when its ground block is dug away and stays put across chunk unload/reload" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();

    var world: world_sim.ServerWorld = .init(gpa, 777, &blocks, &items_reg);
    defer world.deinit();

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

    var step_i: usize = 0;
    while (step_i < 60) : (step_i += 1) {
        try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    try store.syncBodies(&phys_world, &world, &players);
    const settled_z: f64 = store.get(thing_id).?.place[2];
    try expect(settled_z > 2.0 and settled_z < 2.25);

    const removed_kv: world_sim.ServerWorld.ChunkMap.KV = world.loaded_chunks.fetchRemove(cpos).?;
    try store.syncBodies(&phys_world, &world, &players);
    try expect(store.get(thing_id).?.body_entity_id == null);
    try expect(@abs(store.get(thing_id).?.place[2] - settled_z) < 1e-6);

    try world.loaded_chunks.put(gpa, cpos, removed_kv.value);
    try store.syncBodies(&phys_world, &world, &players);
    try expect(store.get(thing_id).?.body_entity_id != null);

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

test "emitWorldBoxes emits textured loose/held cubes, procedural parts, and skips stowed items" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var world: world_sim.ServerWorld = .init(gpa, 777, &blocks, &items_reg);
    defer world.deinit();

    const start_pos: [3]f64 = .{ 5.0, 5.0, 2.5 };
    var phys_world: physics.VoxelPhysicsWorld = try .init(gpa, &world, start_pos);
    defer phys_world.deinit();

    var store: ThingStore = .init(gpa);
    defer store.deinit();

    // 1. Loose oak log cube -> 1 textured box with layer >= 0.
    _ = try store.spawn(
        null,
        .cube_wood,
        .loose,
        .{ 5.0, 5.0, 2.0 },
        quat_identity,
        .{ .block_type = blocks.built_ins.oak_log },
        1,
        &.{start_pos},
    );
    // 2. Hand-held machete -> 2 procedural untextured parts (blade + handle).
    _ = try store.spawn(
        null,
        .machete,
        .{ .on_hiker = .{ .hiker = 0, .at = .right_hand } },
        .{ 5.0, 5.5, 2.5 },
        quat_identity,
        .{},
        2,
        &.{start_pos},
    );
    // 3. Stowed flint in pocket -> 0 boxes emitted.
    _ = try store.spawn(
        null,
        .flint,
        .{ .on_hiker = .{ .hiker = 0, .at = .left_pocket } },
        .{ 5.0, 5.0, 2.5 },
        quat_identity,
        .{},
        3,
        &.{start_pos},
    );

    var out: [16]entities_fx.OrientedBoxInstance = undefined;
    var emitted: usize = 0;
    store.emitWorldBoxes(&blocks, &phys_world, &out, &emitted);
    try expectEqual(@as(usize, 3), emitted);
    try expect(out[0].color_layer[3] >= 0.0);
    try expectEqual(@as(f32, -1.0), out[1].color_layer[3]);
    try expectEqual(@as(f32, -1.0), out[2].color_layer[3]);
}

test "P2P ThingStore: applyFromNetwork prevents echo loops, enforces authority, releases hikers" {
    const gpa: Allocator = testing_allocator;
    var host: ThingStore = .init(gpa);
    defer host.deinit();
    host.local_hiker_id = 0;

    var guest: ThingStore = .init(gpa);
    defer guest.deinit();
    guest.allow_eviction = false;
    guest.local_hiker_id = 3;
    guest.numberThingsFrom(0x8030_0000);

    const id: ThingId = try host.spawn(
        null,
        .twig,
        .loose,
        .{ 12.0, 14.0, 10.0 },
        quat_identity,
        .{},
        1,
        &.{},
    );
    const host_rec: [thing_wire_bytes]u8 = encodeThing(host.get(id).?);
    const decoded_on_guest: Thing = decodeThing(&host_rec).?;
    try expect(try guest.applyFromNetwork(null, decoded_on_guest, 1, true));
    // Receiving over network must not bump local outgoing revisions (prevents P2P echo loops).
    try expectEqual(@as(u64, 0), guest.get(id).?.changed_rev);
    try expectEqual(@as(u64, 0), guest.get(id).?.moved_rev);

    // Guest picks up the twig -> `mover = 3, taken = 1` -> host accepts higher `taken`.
    try expect(guest.moveTo(null, id, .{ .on_hiker = .{ .hiker = 3, .at = .right_hand } }, 2));
    try expect(try host.applyFromNetwork(null, guest.get(id).?.*, 2, false));
    try expectEqual(@as(u16, 3), host.get(id).?.mover);

    // Stale lower-taken peer update is rejected on host; host override with `force_host_authority` wins on guest.
    var stale: Thing = host.get(id).?.*;
    stale.taken = 0;
    stale.mover = 7;
    try expect(!try host.applyFromNetwork(null, stale, 3, false));
    var host_override: Thing = host.get(id).?.*;
    host_override.where = .loose;
    host_override.mover = 0;
    try expect(try guest.applyFromNetwork(null, host_override, 4, true));
    try expectEqual(Where.loose, guest.get(id).?.where);

    // Re-attach to guest 3 on host, then simulate disconnect -> `releaseHikerThings` drops it loose and bumps rev.
    try expect(host.moveTo(null, id, .{ .on_hiker = .{ .hiker = 3, .at = .right_hand } }, 5));
    const released: usize = host.releaseHikerThings(null, 3, .{ 20.0, 22.0, 11.0 }, 6);
    try expectEqual(@as(usize, 1), released);
    const dropped: *const Thing = host.get(id).?;
    try expectEqual(Where.loose, dropped.where);
    try expectEqual(@as(u16, 0), dropped.mover);
    try expect(dropped.changed_rev > 0);
}
