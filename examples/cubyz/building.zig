//! Physical Cube Carrying & Shelter Building (`examples/cubyz/building.zig`)
//!
//! Implements Step 2 of `things_work_plan.md`:
//!   - Struck standing blocks (`wood`, `dirt`/`grass`, `rock`, `snow`) loosen into real `31 cm`
//!     physical cubes in `ThingStore` (`loosenStandingBlock`) rather than flying into an inventory.
//!   - `Hold` carries one physical thing before the chest with bounded strength via
//!     `VoxelPhysicsWorld.steerDynamicBodyToward` (running in the 60 Hz physics step, never by
//!     frame rate). Because the carried thing stays a real physics body, it meets walls and trunks
//!     and automatically drops if it hangs more than `0.80 m` behind for `1/3 s`.
//!   - `findPlacement` validates a grid cell adjacent to standing land within `physics.hands_reach`
//!     that does not overlap the hiker; `weldHeldCube` welds the carried cube back into standing
//!     terrain (carrying others, blocking rain, casting shade, and saving like any cut cube).
//!
//! Architectural invariant: ZERO mutable module globals. Clean boundary (`Hold`: `take`, `layDown`,
//! `step`) so card A2 can drop real ragdoll hands behind it without changing callers.
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");
const voxel = @import("voxel.zig");
const items = @import("items.zig");
const world_sim = @import("world_sim.zig");
const meshing = @import("meshing.zig");
const physics = @import("physics.zig");
const backcountry = @import("backcountry.zig");
const thing_kinds = @import("thing_kinds.zig");
const things = @import("things.zig");

const Allocator = std.mem.Allocator;
const Quat = zm.Quat;
const _f64 = zm._f64;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

const quat_identity: Quat = .{ 0.0, 0.0, 0.0, 1.0 };

/// Distance in front of the chest where `Hold` pulls a carried thing (meters).
pub const hold_distance_m: f32 = 0.85;
/// Proportional velocity gain (1/s) pulling a carried body toward the hold target.
pub const hold_gain_per_sec: f32 = 12.0;
/// Maximum pull speed (m/s) representing a hiker's arm strength.
pub const hold_max_speed_mps: f32 = 8.0;
/// Distance threshold (m) past which a snagged carried thing begins to slip from the hands.
pub const drop_lag_distance_m: f32 = 0.80;
/// Duration (s) a carried thing may hang past `drop_lag_distance_m` before being let go.
pub const drop_lag_duration_sec: f32 = 1.0 / 3.0;

/// Validated grid cell where a held building cube can weld into standing terrain.
pub const PlacementTarget = struct {
    block_pos: [3]i32,
    center_world: [3]f64,
    normal: [3]i32,
};

/// Single-thing physical carry handle (`things_work_plan.md` section 3).
/// Camera stands in for hands until card A2 plugs real ragdoll hand targets into `step`.
pub const Hold = struct {
    thing_id: things.ThingId = things.invalid_id,
    hiker_id: u16 = 0,
    lag_sec: f32 = 0.0,
    in_hands: bool = false,
    prev_dist_m: f32 = 0.0,
    pickup_z: f64 = 0.0,

    pub fn isHolding(self: *const Hold) bool {
        return self.thing_id != things.invalid_id;
    }

    /// Take a `.loose` thing into the hiker's hands. Keeps its live physics body active so it
    /// collides with walls and trunks while carried. Returns false if already holding something or
    /// if `thing_id` is not currently `.loose`.
    pub fn take(
        self: *Hold,
        store: *things.ThingStore,
        phys_world: *physics.VoxelPhysicsWorld,
        thing_id: things.ThingId,
        hiker_id: u16,
        now_tick: u64,
    ) !bool {
        if (self.isHolding()) {
            return false;
        }
        const thing: *things.Thing = store.getMut(thing_id) orelse return false;
        if (thing.where != .loose) {
            return false;
        }
        if (thing.body_entity_id == null) {
            const spec: thing_kinds.KindSpec = thing_kinds.specOf(thing.kind);
            thing.body_entity_id = try phys_world.spawnThingBody(
                thing.place,
                thing.turn,
                .{ 0.0, 0.0, 0.0 },
                spec.collider_half_extent,
                spec.weight_kg,
                thing.state.block_type,
                @backingInt(thing.kind),
            );
            store.live_body_count += 1;
        }
        var current_z: f64 = thing.place[2];
        if (thing.body_entity_id) |eid| {
            if (phys_world.findDynamicBodyPose(eid)) |pose| {
                thing.place = pose.world_pos;
                thing.turn = pose.rot;
                current_z = pose.world_pos[2];
            }
        }
        const spot: things.Where.Spot = if (thing_kinds.specOf(thing.kind).caps.carry_both_hands)
            .both_hands
        else
            .right_hand;
        // Keep the live body while carried; update logical location, ownership, and revision directly.
        thing.where = .{ .on_hiker = .{ .hiker = hiker_id, .at = spot } };
        thing.mover = hiker_id;
        thing.taken +%= 1;
        thing.last_touched_tick = now_tick;
        thing.changed_rev = store.next_rev;
        store.next_rev += 1;

        self.thing_id = thing_id;
        self.hiker_id = hiker_id;
        self.lag_sec = 0.0;
        self.in_hands = false;
        self.prev_dist_m = 100.0;
        self.pickup_z = current_z;
        return true;
    }

    /// Drop local hand tracking without mutating `ThingStore` (used when the host overrides
    /// ownership of our held thing in a P2P pickup tie-break).
    pub fn clearLocalHold(self: *Hold) void {
        self.thing_id = things.invalid_id;
        self.lag_sec = 0.0;
        self.in_hands = false;
        self.prev_dist_m = 0.0;
        self.pickup_z = 0.0;
    }

    /// Release the currently held thing back to `.loose` at its live physics pose.
    pub fn layDown(
        self: *Hold,
        store: *things.ThingStore,
        phys_world: *const physics.VoxelPhysicsWorld,
        now_tick: u64,
    ) ?things.ThingId {
        if (!self.isHolding()) {
            return null;
        }
        const released_id: things.ThingId = self.thing_id;
        if (store.getMut(released_id)) |thing| {
            if (thing.body_entity_id) |eid| {
                if (phys_world.findDynamicBodyPose(eid)) |pose| {
                    thing.place = pose.world_pos;
                    thing.turn = pose.rot;
                }
            }
            thing.where = .loose;
            thing.taken +%= 1;
            thing.last_touched_tick = now_tick;
            thing.changed_rev = store.next_rev;
            store.next_rev += 1;
        }
        self.clearLocalHold();
        return released_id;
    }

    /// Fixed-timestep carry update (call at 60 Hz inside the physics loop, never by frame dt).
    /// Steers the carried body toward `target_world_pos` (lifting cleanly up out of any 1-block
    /// floor cavity first during initial pickup) and automatically drops it if snagged more than
    /// `drop_lag_distance_m` behind for `drop_lag_duration_sec`.
    /// Returns true while still holding, false if nothing is held or the thing was auto-dropped.
    pub fn step(
        self: *Hold,
        store: *things.ThingStore,
        phys_world: *physics.VoxelPhysicsWorld,
        target_world_pos: [3]f64,
        dt_sec: f32,
        now_tick: u64,
    ) !bool {
        if (!self.isHolding()) {
            return false;
        }
        const thing: *things.Thing = store.getMut(self.thing_id) orelse {
            self.thing_id = things.invalid_id;
            self.lag_sec = 0.0;
            self.in_hands = false;
            return false;
        };
        const entity_id: u32 = thing.body_entity_id orelse {
            _ = self.layDown(store, phys_world, now_tick);
            return false;
        };
        var steer_target: [3]f64 = target_world_pos;
        if (!self.in_hands) {
            if (phys_world.findDynamicBodyPose(entity_id)) |cur_pose| {
                const lift_clear_z: f64 = @min(target_world_pos[2], self.pickup_z + 0.42);
                if (cur_pose.world_pos[2] < lift_clear_z - 0.04) {
                    // Lift cleanly up out of a floor cavity before pulling horizontally toward the chest.
                    steer_target = .{ cur_pose.world_pos[0], cur_pose.world_pos[1], lift_clear_z + 0.25 };
                }
            }
        }
        const steer_dist_m: f32 = (try phys_world.steerDynamicBodyToward(
            entity_id,
            steer_target,
            hold_gain_per_sec,
            hold_max_speed_mps,
        )) orelse {
            _ = self.layDown(store, phys_world, now_tick);
            return false;
        };
        _ = steer_dist_m;
        var dist_m: f32 = 0.0;
        if (phys_world.findDynamicBodyPose(entity_id)) |pose| {
            thing.place = pose.world_pos;
            thing.turn = pose.rot;
            const dx: f64 = target_world_pos[0] - pose.world_pos[0];
            const dy: f64 = target_world_pos[1] - pose.world_pos[1];
            const dz: f64 = target_world_pos[2] - pose.world_pos[2];
            dist_m = @floatCast(@sqrt(dx * dx + dy * dy + dz * dz));
        }
        if (dist_m <= drop_lag_distance_m) {
            self.in_hands = true;
            self.lag_sec = 0.0;
        } else if (self.in_hands or dist_m >= self.prev_dist_m - 0.015) {
            // Either already in hands and pulled > 0.8 m behind, or stalled during initial pickup.
            self.lag_sec += dt_sec;
            if (self.lag_sec >= drop_lag_duration_sec) {
                _ = self.layDown(store, phys_world, now_tick);
                return false;
            }
        }
        self.prev_dist_m = dist_m;
        return true;
    }
};

/// Return true if `(bx, by, bz)` is empty air or water (valid space to weld a cube into).
fn isReplaceableForWeld(world: *const world_sim.ServerWorld, block_pos: [3]i32) bool {
    const blk: voxel.Block = world.getLoadedBlock(block_pos[0], block_pos[1], block_pos[2]) orelse return false;
    if (blk.isAir()) {
        return true;
    }
    return world.block_registry.blockSpec(blk.typ).is_fluid;
}

/// Return true if at least one of the 6 face neighbors of `block_pos` is solid standing land.
fn touchesStandingSolid(world: *const world_sim.ServerWorld, block_pos: [3]i32) bool {
    for (voxel.Neighbor.all) |dir| {
        const d: [3]i32 = dir.delta();
        const nb: voxel.Block = world.getLoadedBlock(
            block_pos[0] + d[0],
            block_pos[1] + d[1],
            block_pos[2] + d[2],
        ) orelse continue;
        if (!nb.isAir() and !world.block_registry.blockSpec(nb.typ).is_fluid) {
            return true;
        }
    }
    return false;
}

/// Return true if the 1/3 m cube at `block_pos` overlaps a hiker capsule at `player_feet_pos`.
fn overlapsHikerCapsule(
    block_pos: [3]i32,
    player_feet_pos: [3]f64,
    player_radius_m: f32,
    player_height_m: f32,
) bool {
    const center: [3]f64 = voxel.middleOf(block_pos);
    const half: f64 = 0.5 / _f64(voxel.blocks_per_m);
    const bmin_x: f64 = center[0] - half;
    const bmax_x: f64 = center[0] + half;
    const bmin_y: f64 = center[1] - half;
    const bmax_y: f64 = center[1] + half;
    const bmin_z: f64 = center[2] - half;
    const bmax_z: f64 = center[2] + half;

    const r: f64 = _f64(player_radius_m);
    const pmin_x: f64 = player_feet_pos[0] - r;
    const pmax_x: f64 = player_feet_pos[0] + r;
    const pmin_y: f64 = player_feet_pos[1] - r;
    const pmax_y: f64 = player_feet_pos[1] + r;
    const pmin_z: f64 = player_feet_pos[2];
    const pmax_z: f64 = player_feet_pos[2] + _f64(player_height_m);

    return bmin_x < pmax_x and bmax_x > pmin_x and
        bmin_y < pmax_y and bmax_y > pmin_y and
        bmin_z < pmax_z and bmax_z > pmin_z;
}

/// Validate a candidate placement cell (`target_block`, placed against `normal`) for welding a
/// carried building cube. Checks reach, replaceable air/water, solid support neighbor, and hiker
/// clearance.
pub fn validatePlacementCell(
    world: *const world_sim.ServerWorld,
    target_block: [3]i32,
    normal: [3]i32,
    eye_world_pos: [3]f64,
    player_feet_pos: [3]f64,
    player_radius_m: f32,
    player_height_m: f32,
) ?PlacementTarget {
    const center: [3]f64 = voxel.middleOf(target_block);
    const dx: f64 = center[0] - eye_world_pos[0];
    const dy: f64 = center[1] - eye_world_pos[1];
    const dz: f64 = center[2] - eye_world_pos[2];
    const max_reach: f64 = _f64(physics.hands_reach);
    if (dx * dx + dy * dy + dz * dz > max_reach * max_reach) {
        return null;
    }
    if (!isReplaceableForWeld(world, target_block)) {
        return null;
    }
    if (!touchesStandingSolid(world, target_block)) {
        return null;
    }
    if (overlapsHikerCapsule(target_block, player_feet_pos, player_radius_m, player_height_m)) {
        return null;
    }
    return .{
        .block_pos = target_block,
        .center_world = center,
        .normal = normal,
    };
}

/// Resolve the standing `Block.typ` represented by a building cube `thing`, falling back to a
/// canonical material block for its `ThingKind` if `state.block_type` is unset (`0`).
pub fn resolvedBlockType(thing: *const things.Thing, built_ins: voxel.BuiltInBlocks) u16 {
    if (thing.state.block_type != 0) {
        return thing.state.block_type;
    }
    return switch (thing.kind) {
        .cube_wood => built_ins.oak_log,
        .cube_dirt => built_ins.dirt,
        .cube_snow => built_ins.snow,
        else => built_ins.stone,
    };
}

/// Total mass in kg currently carried in `hold` (`0.0` when hands are empty).
pub fn heldWeightKg(hold: *const Hold, store: *const things.ThingStore) f32 {
    if (!hold.isHolding()) {
        return 0.0;
    }
    const thing: *const things.Thing = store.get(hold.thing_id) orelse return 0.0;
    return thing_kinds.specOf(thing.kind).weight_kg;
}

/// If `hold` currently carries a weldable building cube, return its standing `Block.typ`.
pub fn heldCubeBlockType(
    hold: *const Hold,
    store: *const things.ThingStore,
    built_ins: voxel.BuiltInBlocks,
) ?u16 {
    if (!hold.isHolding()) {
        return null;
    }
    const thing: *const things.Thing = store.get(hold.thing_id) orelse return null;
    if (!thing_kinds.specOf(thing.kind).caps.is_cube) {
        return null;
    }
    return resolvedBlockType(thing, built_ins);
}

/// Clean short display name shown under the crosshair for any physical `Thing` (procedural, zero
/// allocations). Distinguishes common timber/soil/stone block cubes while falling back to the
/// `thing_kinds` table name for all other kinds.
pub fn displayNameForThing(thing: *const things.Thing, blocks: *const voxel.BlockRegistry) []const u8 {
    const spec: thing_kinds.KindSpec = thing_kinds.specOf(thing.kind);
    if (!spec.caps.is_cube) {
        return spec.name;
    }
    const bi: voxel.BuiltInBlocks = blocks.built_ins;
    const bt: u16 = thing.state.block_type;
    if (bt == bi.oak_log) {
        return "Oak Log Cube";
    }
    if (bt == bi.spruce_log) {
        return "Spruce Log Cube";
    }
    if (bt == bi.birch_log) {
        return "Birch Log Cube";
    }
    if (bt == bi.pine_log) {
        return "Pine Log Cube";
    }
    if (bt == bi.dead_log) {
        return "Deadwood Cube";
    }
    if (bt == bi.oak_planks) {
        return "Oak Planks Cube";
    }
    if (bt == bi.sand) {
        return "Sand Cube";
    }
    if (bt == bi.cobblestone) {
        return "Cobble Cube";
    }
    if (bt == bi.mossy_stone) {
        return "Mossy Stone Cube";
    }
    if (bt == bi.scree_gravel) {
        return "Gravel Cube";
    }
    if (bt == bi.river_pebbles) {
        return "Pebble Cube";
    }
    if (bt == bi.coal_ore) {
        return "Coal Ore Cube";
    }
    if (bt == bi.iron_ore) {
        return "Iron Ore Cube";
    }
    if (bt == bi.gold_ore) {
        return "Gold Ore Cube";
    }
    return spec.name;
}

/// Spawn a loose `31 cm` building cube into `store` at the center of `block_pos` (normalizing
/// grass/flowers to dirt) and immediately hydrate its live physics rigid body with `initial_vel`
/// when under the live body cap so it pops smoothly out of the dug cavity on the exact frame it
/// breaks. Shared by `loosenStandingBlock` and `cubyz.zig`'s `strikeBlock`.
pub fn spawnLoosenedCube(
    store: *things.ThingStore,
    phys_world: *physics.VoxelPhysicsWorld,
    blocks: *const voxel.BlockRegistry,
    block_pos: [3]i32,
    original_block_type: u16,
    initial_vel: [3]f32,
    now_tick: u64,
    player_positions: []const [3]f64,
) !?things.ThingId {
    const cube_kind: thing_kinds.ThingKind = thing_kinds.cubeKindForBlock(
        original_block_type,
        blocks.built_ins,
    ) orelse return null;
    const block_type: u16 = thing_kinds.normalizedCubeBlockType(original_block_type, blocks.built_ins);
    const center: [3]f64 = voxel.middleOf(block_pos);
    const id: things.ThingId = try store.spawn(
        phys_world,
        cube_kind,
        .loose,
        center,
        quat_identity,
        .{ .block_type = block_type },
        now_tick,
        player_positions,
    );
    if (store.live_body_count < things.max_live_bodies) {
        if (store.getMut(id)) |thing| {
            const spec: thing_kinds.KindSpec = thing_kinds.specOf(cube_kind);
            thing.body_entity_id = try phys_world.spawnThingBody(
                center,
                quat_identity,
                initial_vel,
                spec.collider_half_extent,
                spec.weight_kg,
                block_type,
                @backingInt(cube_kind),
            );
            store.live_body_count += 1;
        }
    }
    return id;
}

/// Strike a standing terrain block loose: removes it from `world`, wakes nearby physics bodies,
/// and spawns a loose `31 cm` building cube in `store` remembering its normalized `block.typ`.
/// Returns `null` if the block is air, unloaded, or not a buildable cube (e.g. leaves/ferns).
pub fn loosenStandingBlock(
    store: *things.ThingStore,
    phys_world: *physics.VoxelPhysicsWorld,
    world: *world_sim.ServerWorld,
    vfs: *const world_sim.VirtualFs,
    block_pos: [3]i32,
    now_tick: u64,
    player_positions: []const [3]f64,
) !?things.ThingId {
    const existing: voxel.Block = world.getLoadedBlock(block_pos[0], block_pos[1], block_pos[2]) orelse return null;
    if (existing.isAir()) {
        return null;
    }
    if (thing_kinds.cubeKindForBlock(existing.typ, world.block_registry.built_ins) == null) {
        return null;
    }

    try world.setBlock(vfs, block_pos[0], block_pos[1], block_pos[2], voxel.Block.air);
    try phys_world.wakeBodiesAt(voxel.BlockBox.around(block_pos, 1));

    return spawnLoosenedCube(
        store,
        phys_world,
        world.block_registry,
        block_pos,
        existing.typ,
        .{ 0.0, 0.0, 0.0 },
        now_tick,
        player_positions,
    );
}

/// Consume the currently held cube after the terrain `.put` edit has succeeded (shared by
/// `weldHeldCube` and `cubyz.zig`'s `applyEdit` + `sendEdit` path).
pub fn finishWeldHeldCube(
    hold: *Hold,
    store: *things.ThingStore,
    phys_world: *physics.VoxelPhysicsWorld,
) bool {
    if (!hold.isHolding()) {
        return false;
    }
    const held_id: things.ThingId = hold.thing_id;
    _ = store.remove(phys_world, held_id);
    hold.thing_id = things.invalid_id;
    hold.lag_sec = 0.0;
    hold.in_hands = false;
    hold.prev_dist_m = 0.0;
    return true;
}

/// Re-attach any host hand-held thing (`hiker == 0`, `.left_hand`/`.right_hand`/`.both_hands`)
/// loaded from `things.bin` back into `hold` with an active rigid body. Any extra hand-held
/// record is dropped `.loose` cleanly so `hold` stays single-owner.
pub fn restoreHostHoldAfterLoad(
    hold: *Hold,
    store: *things.ThingStore,
    phys_world: *physics.VoxelPhysicsWorld,
    now_tick: u64,
) !void {
    hold.* = .{};
    var restored_id: things.ThingId = things.invalid_id;
    for (store.items.items) |*thing| {
        if (thing.where != .on_hiker) {
            continue;
        }
        const on_hiker = thing.where.on_hiker;
        const in_hand: bool = on_hiker.at == .left_hand or
            on_hiker.at == .right_hand or
            on_hiker.at == .both_hands;
        if (!in_hand) {
            continue;
        }
        if (on_hiker.hiker == 0 and restored_id == things.invalid_id) {
            thing.where = .loose;
            restored_id = thing.id;
        } else {
            thing.where = .loose;
        }
    }
    if (restored_id != things.invalid_id) {
        _ = try hold.take(store, phys_world, restored_id, 0, now_tick);
    }
}

/// Weld the currently held building cube into `target.block_pos` as standing terrain, freeing
/// the `Thing` and its live rigid body. Returns false if not holding a building cube or if the
/// target cell is no longer replaceable/supported.
pub fn weldHeldCube(
    hold: *Hold,
    store: *things.ThingStore,
    phys_world: *physics.VoxelPhysicsWorld,
    world: *world_sim.ServerWorld,
    vfs: *const world_sim.VirtualFs,
    target: PlacementTarget,
) !bool {
    const block_type: u16 = heldCubeBlockType(hold, store, world.block_registry.built_ins) orelse return false;
    if (!isReplaceableForWeld(world, target.block_pos) or !touchesStandingSolid(world, target.block_pos)) {
        return false;
    }

    try world.setBlock(vfs, target.block_pos[0], target.block_pos[1], target.block_pos[2], .{
        .typ = block_type,
        .data = 0,
    });
    return finishWeldHeldCube(hold, store, phys_world);
}

test "Hold pulls a carried cube smoothly and auto-drops when snagged > 0.8 m behind for 1/3 s" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var world: world_sim.ServerWorld = .init(gpa, 101, &blocks, &items_reg);
    defer world.deinit();

    // Flat stone floor at z=0..5.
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
    var store: things.ThingStore = .init(gpa);
    defer store.deinit();

    const players = [1][3]f64{start_pos};
    const cube_id: things.ThingId = try store.spawn(
        &phys_world,
        .cube_wood,
        .loose,
        .{ 5.0, 5.0, 2.3 },
        quat_identity,
        .{ .block_type = blocks.built_ins.oak_log },
        0,
        &players,
    );
    var hold: Hold = .{};
    try expect(try hold.take(&store, &phys_world, cube_id, 0, 1));
    try expect(hold.isHolding());

    // Pull smoothly toward (5.8, 5.0, 3.0) over 30 fixed steps: should stay held and arrive close.
    var s: usize = 0;
    while (s < 30) : (s += 1) {
        try expect(try hold.step(&store, &phys_world, .{ 5.8, 5.0, 3.0 }, 1.0 / 60.0, s + 2));
        try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    try expect(hold.isHolding());
    try expect(@abs(store.get(cube_id).?.place[0] - 5.8) < 0.25);

    // Pull target 5 m away so the cube lags > 0.8 m behind for >= 1/3 s -> auto-drops cleanly.
    var dropped: bool = false;
    s = 0;
    while (s < 30) : (s += 1) {
        if (!(try hold.step(&store, &phys_world, .{ 12.0, 5.0, 3.0 }, 1.0 / 60.0, s + 40))) {
            dropped = true;
            break;
        }
        try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    try expect(dropped);
    try expect(!hold.isHolding());
    try expectEqual(things.Where.loose, store.get(cube_id).?.where);
}

test "hut built from ~100 loosened cubes is dry inside, darker than outside, and conserves every cube" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var world: world_sim.ServerWorld = .init(gpa, 202, &blocks, &items_reg);
    defer world.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();

    // Flat stone floor at z=0..5 plus a quarry ledge at x=20..30, y=2..14, z=6..7 to loosen cubes from.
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
            if (bx >= 20 and bx <= 30 and by >= 2 and by <= 14) {
                try chunk_ptr.setBlock(gpa, @intCast(bx), @intCast(by), 6, stone);
            }
        }
    }
    try world.loaded_chunks.put(gpa, cpos, chunk_ptr);

    const builder_feet: [3]f64 = .{ 1.0, 1.0, 2.0 };
    var phys_world: physics.VoxelPhysicsWorld = try .init(gpa, &world, builder_feet);
    defer phys_world.deinit();
    var store: things.ThingStore = .init(gpa);
    defer store.deinit();
    var hold: Hold = .{};
    const players = [1][3]f64{builder_feet};

    // Build a 2 m x 1 m x 1 m interior hut (x=6..13 outer, y=6..10 outer, z=6..9 outer):
    // interior air is x=7..12 (6 blocks = 2 m), y=7..9 (3 blocks = 1 m), z=6..8 (3 blocks = 1 m),
    // roof at z=9, crawl doorway at x=6, y=8, z=6..7.
    var quarry_x: i32 = 20;
    var quarry_y: i32 = 2;
    var cubes_loosened: usize = 0;
    var cubes_welded: usize = 0;
    var tick: u64 = 1;

    var hz: i32 = 6;
    while (hz <= 9) : (hz += 1) {
        var hx: i32 = 6;
        while (hx <= 13) : (hx += 1) {
            var hy: i32 = 6;
            while (hy <= 10) : (hy += 1) {
                const is_roof: bool = hz == 9;
                const is_wall: bool = hx == 6 or hx == 13 or hy == 6 or hy == 10;
                const is_door: bool = hx == 6 and hy == 8 and (hz == 6 or hz == 7);
                if ((!is_roof and !is_wall) or is_door) {
                    continue;
                }
                const loose_id: things.ThingId = (try loosenStandingBlock(
                    &store,
                    &phys_world,
                    &world,
                    &vfs,
                    .{ quarry_x, quarry_y, 6 },
                    tick,
                    &players,
                )) orelse return error.TestUnexpectedResult;
                cubes_loosened += 1;
                quarry_x += 1;
                if (quarry_x > 30) {
                    quarry_x = 20;
                    quarry_y += 1;
                }
                tick += 1;

                try expect(try hold.take(&store, &phys_world, loose_id, 0, tick));
                const eye_pos: [3]f64 = .{
                    voxel.middleOf(.{ hx, hy, hz })[0] - 1.5,
                    voxel.middleOf(.{ hx, hy, hz })[1],
                    voxel.middleOf(.{ hx, hy, hz })[2] + 0.5,
                };
                const target: PlacementTarget = validatePlacementCell(
                    &world,
                    .{ hx, hy, hz },
                    .{ 0, 0, 1 },
                    eye_pos,
                    builder_feet,
                    0.14,
                    1.62,
                ) orelse return error.TestUnexpectedResult;
                try expect(try weldHeldCube(&hold, &store, &phys_world, &world, &vfs, target));
                cubes_welded += 1;
                tick += 1;
            }
        }
    }

    // Check cube count (~100 cubes) and exact conservation: loosened == welded + still_loose.
    try expect(cubes_welded >= 90 and cubes_welded <= 120);
    try expectEqual(cubes_loosened, cubes_welded + store.count());
    try expectEqual(@as(usize, 0), store.count());

    // Inside the hut is dry (computeOverheadShelter >= 0.5) while outside is exposed (0.0).
    const inside_pos: [3]f64 = voxel.middleOf(.{ 9, 8, 7 });
    const outside_pos: [3]f64 = voxel.middleOf(.{ 2, 2, 7 });
    try expect(backcountry.computeOverheadShelter(&world, inside_pos) >= 0.50);
    try expectEqual(@as(f32, 0.0), backcountry.computeOverheadShelter(&world, outside_pos));

    // Inside the hut is strictly darker than open sky outside (verified on meshed floor faces).
    var mesh_storage: meshing.MeshStorage = try .init(gpa);
    defer mesh_storage.deinit();
    const mesh: *meshing.ChunkMeshEntry = (try mesh_storage.rebuildChunk(&world, cpos)).?;
    var inside_sky: ?u4 = null;
    var outside_sky: ?u4 = null;
    for (mesh.opaque_faces.items) |face| {
        if (face.unpackDir() != .up) {
            continue;
        }
        const pos: [3]u5 = face.unpackLocalPos();
        if (pos[2] != 5) {
            continue;
        }
        const q: [2]u5 = face.unpackQuadSize();
        if (pos[0] <= 9 and 9 < @as(usize, pos[0]) + q[0] and pos[1] <= 8 and 8 < @as(usize, pos[1]) + q[1]) {
            inside_sky = face.unpackSkyLight();
        }
        if (pos[0] <= 2 and 2 < @as(usize, pos[0]) + q[0] and pos[1] <= 2 and 2 < @as(usize, pos[1]) + q[1]) {
            outside_sky = face.unpackSkyLight();
        }
    }
    try expect(inside_sky != null and outside_sky != null);
    try expect(inside_sky.? < outside_sky.?);
}

test "syncBodies preserves held cube body, grass loosens to dirt, and things.bin restores carry" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var world: world_sim.ServerWorld = .init(gpa, 303, &blocks, &items_reg);
    defer world.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();

    const cpos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 };
    const chunk_ptr: *voxel.Chunk = try gpa.create(voxel.Chunk);
    chunk_ptr.* = try voxel.Chunk.init(gpa, cpos);
    const grass: voxel.Block = .{ .typ = blocks.built_ins.grass, .data = 0 };
    const stone: voxel.Block = .{ .typ = blocks.built_ins.stone, .data = 0 };
    var bx: usize = 0;
    while (bx < 32) : (bx += 1) {
        var by: usize = 0;
        while (by < 32) : (by += 1) {
            var bz: usize = 0;
            while (bz <= 4) : (bz += 1) {
                try chunk_ptr.setBlock(gpa, @intCast(bx), @intCast(by), @intCast(bz), stone);
            }
            try chunk_ptr.setBlock(gpa, @intCast(bx), @intCast(by), 5, grass);
        }
    }
    try world.loaded_chunks.put(gpa, cpos, chunk_ptr);

    const start_pos: [3]f64 = .{ 5.0, 5.0, 2.5 };
    var phys_world: physics.VoxelPhysicsWorld = try .init(gpa, &world, start_pos);
    defer phys_world.deinit();
    var store: things.ThingStore = .init(gpa);
    defer store.deinit();
    var hold: Hold = .{};
    const players = [1][3]f64{start_pos};

    // Loosening grass gives a dirt cube with immediate live body and normalized block_type == dirt.
    const held_id: things.ThingId = (try loosenStandingBlock(
        &store,
        &phys_world,
        &world,
        &vfs,
        .{ 12, 15, 5 },
        1,
        &players,
    )) orelse return error.TestUnexpectedResult;
    const loose_id: things.ThingId = (try loosenStandingBlock(
        &store,
        &phys_world,
        &world,
        &vfs,
        .{ 16, 15, 5 },
        2,
        &players,
    )) orelse return error.TestUnexpectedResult;
    try expectEqual(blocks.built_ins.dirt, store.get(held_id).?.state.block_type);
    try expect(store.get(held_id).?.body_entity_id != null);

    // Take held_id and run syncBodies: live rigid body MUST survive (regression for syncBodies dehydration).
    try expect(try hold.take(&store, &phys_world, held_id, 0, 3));
    try expectEqual(@as(f32, 15.0), heldWeightKg(&hold, &store));
    try store.syncBodies(&phys_world, &world, &players);
    try expect(store.get(held_id).?.body_entity_id != null);
    try expect(try hold.step(&store, &phys_world, .{ 5.5, 5.0, 2.8 }, 1.0 / 60.0, 4));

    // Save to things.bin, reload into a fresh store + hold, and verify both loose and held cubes return.
    const encoded: []u8 = try things.encodeThingsBin(gpa, &store);
    defer gpa.free(encoded);

    var reloaded_phys: physics.VoxelPhysicsWorld = try .init(gpa, &world, start_pos);
    defer reloaded_phys.deinit();
    var reloaded_store: things.ThingStore = .init(gpa);
    defer reloaded_store.deinit();
    try things.decodeThingsBin(encoded, &reloaded_store);
    var reloaded_hold: Hold = .{};
    try restoreHostHoldAfterLoad(&reloaded_hold, &reloaded_store, &reloaded_phys, 10);
    try reloaded_store.syncBodies(&reloaded_phys, &world, &players);

    try expect(reloaded_hold.isHolding());
    try expectEqual(held_id, reloaded_hold.thing_id);
    try expect(reloaded_store.get(held_id).?.body_entity_id != null);
    try expect(reloaded_store.get(loose_id).?.body_entity_id != null);
    try expectEqual(things.Where.loose, reloaded_store.get(loose_id).?.where);
}

test "welding a cube onto a loose cube under a roof frees it cleanly without shooting away" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var world: world_sim.ServerWorld = .init(gpa, 404, &blocks, &items_reg);
    defer world.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();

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
            // Roof overhead at z = 9 (3 blocks = 1 m ceiling clearance above z = 6).
            if (bx >= 10 and bx <= 20 and by >= 10 and by <= 20) {
                try chunk_ptr.setBlock(gpa, @intCast(bx), @intCast(by), 9, stone);
            }
        }
    }
    try world.loaded_chunks.put(gpa, cpos, chunk_ptr);

    const start_pos: [3]f64 = .{ 2.0, 2.0, 2.5 };
    var phys_world: physics.VoxelPhysicsWorld = try .init(gpa, &world, start_pos);
    defer phys_world.deinit();
    var store: things.ThingStore = .init(gpa);
    defer store.deinit();
    const players = [1][3]f64{start_pos};

    // Place a loose rock cube resting inside cell (15, 15, 6) under the roof at z = 9.
    const cell: [3]i32 = .{ 15, 15, 6 };
    const loose_id: things.ThingId = (try spawnLoosenedCube(
        &store,
        &phys_world,
        &blocks,
        cell,
        blocks.built_ins.stone,
        .{ 0.0, 0.0, 0.0 },
        1,
        &players,
    )) orelse return error.TestUnexpectedResult;

    // Weld a new standing stone block directly at cell (15, 15, 6) and step physics.
    try world.setBlock(&vfs, cell[0], cell[1], cell[2], stone);
    try phys_world.wakeBodiesAt(voxel.BlockBox.around(cell, 1));
    var step_i: usize = 0;
    while (step_i < 20) : (step_i += 1) {
        try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    try store.syncBodies(&phys_world, &world, &players);

    const pos: [3]f64 = store.get(loose_id).?.place;
    const cell_center: [3]f64 = voxel.middleOf(cell);
    // Rescued cleanly above the newly welded block at z = 6 (above 7/3 m = 2.333 m), under the roof (3.0 m),
    // and NOT launched far horizontally.
    try expect(pos[2] >= voxel.heightOf(7));
    try expect(pos[2] < voxel.heightOf(9));
    try expect(@abs(pos[0] - cell_center[0]) < 0.5);
    try expect(@abs(pos[1] - cell_center[1]) < 0.5);
}

test "Hold lifts a cube cleanly out of a 1-block floor cavity from 2 m away without snagging" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();
    var world: world_sim.ServerWorld = .init(gpa, 505, &blocks, &items_reg);
    defer world.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();

    const cpos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 };
    const chunk_ptr: *voxel.Chunk = try gpa.create(voxel.Chunk);
    chunk_ptr.* = try voxel.Chunk.init(gpa, cpos);
    const grass: voxel.Block = .{ .typ = blocks.built_ins.grass, .data = 0 };
    const stone: voxel.Block = .{ .typ = blocks.built_ins.stone, .data = 0 };
    var bx: usize = 0;
    while (bx < 32) : (bx += 1) {
        var by: usize = 0;
        while (by < 32) : (by += 1) {
            var bz: usize = 0;
            while (bz <= 4) : (bz += 1) {
                try chunk_ptr.setBlock(gpa, @intCast(bx), @intCast(by), @intCast(bz), stone);
            }
            try chunk_ptr.setBlock(gpa, @intCast(bx), @intCast(by), 5, grass);
        }
    }
    try world.loaded_chunks.put(gpa, cpos, chunk_ptr);

    // Hiker standing at (5.0, 3.0, 2.0) looking +Y north; breaks block (15, 15, 5) ~2.1 m ahead.
    const feet_pos: [3]f64 = .{ 5.0, 3.0, 2.0 };
    var phys_world: physics.VoxelPhysicsWorld = try .init(gpa, &world, .{ 5.0, 3.0, 2.8 });
    defer phys_world.deinit();
    var store: things.ThingStore = .init(gpa);
    defer store.deinit();
    var hold: Hold = .{};
    const players = [1][3]f64{feet_pos};

    // Break cell (15, 15, 5) right inside the flat grass surface (a 1-block cavity).
    const cube_id: things.ThingId = (try loosenStandingBlock(
        &store,
        &phys_world,
        &world,
        &vfs,
        .{ 15, 15, 5 },
        1,
        &players,
    )) orelse return error.TestUnexpectedResult;

    // Let the cube settle inside the 1-block cavity for 20 steps.
    var s: usize = 0;
    while (s < 20) : (s += 1) {
        try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    try store.syncBodies(&phys_world, &world, &players);

    // Pick it up and pull to chest hold target (0.85 m in front of chest at y = 3.85, z = 2.70).
    const chest_target: [3]f64 = .{ 5.0, 3.85, 2.70 };
    try expect(try hold.take(&store, &phys_world, cube_id, 0, 25));
    s = 0;
    while (s < 45) : (s += 1) {
        try expect(try hold.step(&store, &phys_world, chest_target, 1.0 / 60.0, 26 + s));
        try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    try expect(hold.isHolding());
    const final_pos: [3]f64 = store.get(cube_id).?.place;
    const dx: f64 = final_pos[0] - chest_target[0];
    const dy: f64 = final_pos[1] - chest_target[1];
    const dz: f64 = final_pos[2] - chest_target[2];
    try expect(dx * dx + dy * dy + dz * dz < 0.25 * 0.25);
}
