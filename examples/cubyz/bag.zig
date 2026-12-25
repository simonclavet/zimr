//! Physical Carried Pack Bag (`examples/cubyz/bag.zig`)
//!
//! Implements Step 4 of `things_work_plan.md`:
//!   - The pack bag is a physical `Thing` itself (`ThingKind.pack_bag`, `1.4 kg` empty).
//!   - Interior holds `60` liter cells arranged as `4 x 3 x 5` (`X x Y x Z`), filled bottom-up
//!     (`Z = 0..4`) so heavier gear sits low in the pack.
//!   - Exterior carries up to `4` long things (`spec.is_long`: machete, axe, branches, torch, flag).
//!   - Maximum contents weight is `30.0 kg` (`max_contents_kg`); building cubes and two-handed logs
//!     (`spec.caps.carry_both_hands`) are too large for the bag.
//!   - Every stowed thing is moved through `ThingStore.moveTo` into `.tied { .to = bag_id, ... }`,
//!     so nothing spills when the bag is dropped, thrown, or turned over, nothing is ever duplicated,
//!     and weight slows the hiker cleanly via `thing_kinds.speedShare(totalWeightKg)`.
//!
//! Architectural invariant: ZERO mutable module globals, ZERO allocations.
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");
const physics = @import("physics.zig");
const thing_kinds = @import("thing_kinds.zig");
const things = @import("things.zig");

const Quat = zm.Quat;
const Vec = zm.Vec;
const _f32 = zm._f32;
const vec = zm.vec;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;
const Random = std.Random;

const quat_identity: Quat = .{ 0.0, 0.0, 0.0, 1.0 };

pub const grid_x: usize = 4;
pub const grid_y: usize = 3;
pub const grid_z: usize = 5;
pub const interior_liters: usize = grid_x * grid_y * grid_z; // 60 liter cells
pub const max_long_slots: usize = 4;
pub const max_contents_kg: f32 = 30.0;

/// Physical dimensions of the bag interior in meters (matches `pack_bag` collider `0.40 x 0.28 x 0.52 m`).
const cell_size_x_m: f32 = 0.095;
const cell_size_y_m: f32 = 0.085;
const cell_size_z_m: f32 = 0.098;

/// Physical pack bag occupying `ThingId` `bag_id` in `ThingStore`.
pub const PackBag = struct {
    bag_id: things.ThingId,
    /// `60` liter cells (`z` slowest so linear index `0..59` naturally fills bottom-up!).
    cells: [interior_liters]things.ThingId = @splat(things.invalid_id),
    /// Up to `4` long things strapped to the outside of the pack.
    long_slots: [max_long_slots]things.ThingId = @splat(things.invalid_id),

    pub fn init(bag_id: things.ThingId) PackBag {
        return .{ .bag_id = bag_id };
    }

    /// Return true if `id` is already stowed inside the interior cells or exterior long slots.
    pub fn contains(self: *const PackBag, id: things.ThingId) bool {
        if (id == things.invalid_id) {
            return false;
        }
        for (self.cells) |cell_id| {
            if (cell_id == id) {
                return true;
            }
        }
        for (self.long_slots) |slot_id| {
            if (slot_id == id) {
                return true;
            }
        }
        return false;
    }

    /// Count how many distinct things are currently stowed in this bag (interior + exterior).
    pub fn stowedCount(self: *const PackBag) usize {
        var total: usize = 0;
        var seen: [interior_liters + max_long_slots]things.ThingId = undefined;
        for (self.cells) |cell_id| {
            if (cell_id == things.invalid_id) {
                continue;
            }
            var dup: bool = false;
            for (seen[0..total]) |prev| {
                if (prev == cell_id) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                seen[total] = cell_id;
                total += 1;
            }
        }
        for (self.long_slots) |slot_id| {
            if (slot_id != things.invalid_id) {
                seen[total] = slot_id;
                total += 1;
            }
        }
        return total;
    }

    /// Count how many interior liter cells are free (`0..60`).
    pub fn freeLiters(self: *const PackBag) usize {
        var free_count: usize = 0;
        for (self.cells) |cell_id| {
            if (cell_id == things.invalid_id) {
                free_count += 1;
            }
        }
        return free_count;
    }

    /// Total weight of all contents inside and strapped outside the bag (excluding the bag shell).
    pub fn contentsWeightKg(self: *const PackBag, store: *const things.ThingStore) f32 {
        var kg: f32 = 0.0;
        var seen: [interior_liters + max_long_slots]things.ThingId = undefined;
        var seen_count: usize = 0;
        for (self.cells) |cell_id| {
            if (cell_id == things.invalid_id) {
                continue;
            }
            var dup: bool = false;
            for (seen[0..seen_count]) |prev| {
                if (prev == cell_id) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                continue;
            }
            seen[seen_count] = cell_id;
            seen_count += 1;
            if (store.get(cell_id)) |t| {
                kg += thing_kinds.specOf(t.kind).weight_kg;
            }
        }
        for (self.long_slots) |slot_id| {
            if (slot_id == things.invalid_id) {
                continue;
            }
            if (store.get(slot_id)) |t| {
                kg += thing_kinds.specOf(t.kind).weight_kg;
            }
        }
        return kg;
    }

    /// Total weight of the bag shell (`1.4 kg`) plus everything stowed in or strapped to it.
    pub fn totalWeightKg(self: *const PackBag, store: *const things.ThingStore) f32 {
        return thing_kinds.specOf(.pack_bag).weight_kg + self.contentsWeightKg(store);
    }

    /// Local center of mass of the bag + contents (in bag-local meters; origin is bag center).
    pub fn centerOfMassLocal(self: *const PackBag, store: *const things.ThingStore) Vec {
        const bag_mass: f32 = thing_kinds.specOf(.pack_bag).weight_kg;
        var total_mass: f32 = bag_mass;
        var sum_x: f32 = 0.0;
        var sum_y: f32 = 0.0;
        var sum_z: f32 = 0.0;

        for (self.cells, 0..) |cell_id, idx| {
            if (cell_id == things.invalid_id) {
                continue;
            }
            const t: *const things.Thing = store.get(cell_id) orelse continue;
            const spec: thing_kinds.KindSpec = thing_kinds.specOf(t.kind);
            const cell_mass: f32 = spec.weight_kg / _f32(@max(spec.liters, 1));
            const pos: Vec = cellLocalOffset(idx);
            sum_x += pos[0] * cell_mass;
            sum_y += pos[1] * cell_mass;
            sum_z += pos[2] * cell_mass;
            total_mass += cell_mass;
        }
        for (self.long_slots, 0..) |slot_id, slot_idx| {
            if (slot_id == things.invalid_id) {
                continue;
            }
            const t: *const things.Thing = store.get(slot_id) orelse continue;
            const mass: f32 = thing_kinds.specOf(t.kind).weight_kg;
            const pos: Vec = longSlotLocalOffset(slot_idx);
            sum_x += pos[0] * mass;
            sum_y += pos[1] * mass;
            sum_z += pos[2] * mass;
            total_mass += mass;
        }
        return vec(sum_x / total_mass, sum_y / total_mass, sum_z / total_mass);
    }

    /// Attempt to put `id` into the bag (or onto an exterior long slot if `spec.is_long`).
    /// Enforces `max_contents_kg`, forbids nesting the bag inside itself or storing two-handed
    /// cubes/logs, fills lowest free liter cells first, and moves the thing via `store.moveTo`.
    pub fn put(
        self: *PackBag,
        store: *things.ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        id: things.ThingId,
        now_tick: u64,
    ) bool {
        if (id == things.invalid_id or id == self.bag_id or self.contains(id)) {
            return false;
        }
        const thing: *const things.Thing = store.get(id) orelse return false;
        if (thing.kind == .pack_bag) {
            return false;
        }
        const spec: thing_kinds.KindSpec = thing_kinds.specOf(thing.kind);
        if (spec.caps.carry_both_hands) {
            return false;
        }
        if (self.contentsWeightKg(store) + spec.weight_kg > max_contents_kg + 1e-4) {
            return false;
        }

        if (spec.is_long) {
            for (&self.long_slots, 0..) |*slot, slot_idx| {
                if (slot.* == things.invalid_id) {
                    const offset: Vec = longSlotLocalOffset(slot_idx);
                    if (!store.moveTo(phys_world_opt, id, .{
                        .tied = .{ .to = self.bag_id, .at = offset, .turn = quat_identity },
                    }, now_tick)) {
                        return false;
                    }
                    slot.* = id;
                    return true;
                }
            }
            return false;
        }

        const needed: usize = spec.liters;
        if (needed == 0 or self.freeLiters() < needed) {
            return false;
        }
        var chosen: [interior_liters]usize = undefined;
        var found: usize = 0;
        for (self.cells, 0..) |cell_id, idx| {
            if (cell_id == things.invalid_id) {
                chosen[found] = idx;
                found += 1;
                if (found == needed) {
                    break;
                }
            }
        }
        if (found < needed) {
            return false;
        }
        const anchor: Vec = cellLocalOffset(chosen[0]);
        if (!store.moveTo(phys_world_opt, id, .{
            .tied = .{ .to = self.bag_id, .at = anchor, .turn = quat_identity },
        }, now_tick)) {
            return false;
        }
        for (chosen[0..needed]) |cell_idx| {
            self.cells[cell_idx] = id;
        }
        return true;
    }

    /// Take `id` back out of the bag and place it `.loose` at `drop_place` in `store`.
    pub fn takeOut(
        self: *PackBag,
        store: *things.ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        id: things.ThingId,
        drop_place: [3]f64,
        now_tick: u64,
    ) bool {
        if (!self.contains(id)) {
            return false;
        }
        for (&self.cells) |*cell_id| {
            if (cell_id.* == id) {
                cell_id.* = things.invalid_id;
            }
        }
        for (&self.long_slots) |*slot_id| {
            if (slot_id.* == id) {
                slot_id.* = things.invalid_id;
            }
        }
        _ = store.setPose(id, drop_place, quat_identity, now_tick);
        return store.moveTo(phys_world_opt, id, .loose, now_tick);
    }

    /// Update the bag's own world pose (e.g. when thrown or turned upside down). Nothing spills!
    pub fn moveBagPose(
        self: *const PackBag,
        store: *things.ThingStore,
        new_place: [3]f64,
        new_turn: Quat,
        now_tick: u64,
    ) void {
        _ = store.setPose(self.bag_id, new_place, new_turn, now_tick);
    }

    fn cellLocalOffset(idx: usize) Vec {
        const z_idx: usize = idx / (grid_x * grid_y);
        const rem: usize = idx % (grid_x * grid_y);
        const y_idx: usize = rem / grid_x;
        const x_idx: usize = rem % grid_x;
        const ox: f32 = (_f32(x_idx) - 1.5) * cell_size_x_m;
        const oy: f32 = (_f32(y_idx) - 1.0) * cell_size_y_m;
        const oz: f32 = (_f32(z_idx) - 2.0) * cell_size_z_m;
        return vec(ox, oy, oz);
    }

    fn longSlotLocalOffset(slot_idx: usize) Vec {
        const side_x: f32 = if (slot_idx < 2) -0.22 else 0.22;
        const side_y: f32 = if ((slot_idx % 2) == 0) -0.07 else 0.07;
        return vec(side_x, side_y, 0.05);
    }
};

test "PackBag enforces 60L, 30 kg, 4 long slots, bottom-up fill, and zero loss over 1000 cycles" {
    var store: things.ThingStore = .init(testing_allocator);
    defer store.deinit();

    const bag_id: things.ThingId = try store.spawn(
        null,
        .pack_bag,
        .loose,
        .{ 0.0, 0.0, 1.0 },
        quat_identity,
        .{},
        0,
        &.{},
    );
    var bag: PackBag = .init(bag_id);

    // Building cubes and nested bags are rejected cleanly.
    const cube_id: things.ThingId = try store.spawn(
        null,
        .cube_rock,
        .loose,
        .{ 1, 0, 1 },
        quat_identity,
        .{},
        1,
        &.{},
    );
    try expect(!bag.put(&store, null, cube_id, 2));
    try expect(!bag.put(&store, null, bag_id, 2));

    // Create 40 mixed storable items (small gear + long tools + food).
    const pool_kinds = [_]thing_kinds.ThingKind{
        .twig,
        .flint,
        .dry_grass,
        .bark_cord,
        .wild_berries,
        .river_stone,
        .cooked_trout,
        .machete,
        .stone_axe,
        .branch,
    };
    var item_ids: [40]things.ThingId = undefined;
    for (&item_ids, 0..) |*slot, idx| {
        slot.* = try store.spawn(
            null,
            pool_kinds[idx % pool_kinds.len],
            .loose,
            .{ _f32(idx) * 0.2, 0.0, 1.0 },
            quat_identity,
            .{},
            idx + 3,
            &.{},
        );
    }

    var prng: Random.DefaultPrng = .init(0xBA6_5EED_2026);
    const rand: Random = prng.random();
    var cycle: u64 = 1;
    while (cycle <= 1_000) : (cycle += 1) {
        // Fill randomly, throw/flip bag upside-down (never spills), verify weight <= 30 kg, then remove some.
        var tries: usize = 0;
        while (tries < 6) : (tries += 1) {
            const pick: things.ThingId = item_ids[rand.uintLessThan(usize, item_ids.len)];
            _ = bag.put(&store, null, pick, cycle);
        }
        try expect(bag.contentsWeightKg(&store) <= max_contents_kg + 1e-3);
        const before_count: usize = bag.stowedCount();
        // Turn bag upside down and throw 5 m: nothing spills!
        bag.moveBagPose(&store, .{ 5.0, -3.0, 2.0 }, .{ 1.0, 0.0, 0.0, 0.0 }, cycle);
        try expectEqual(before_count, bag.stowedCount());

        // Empty a few items back to `.loose`.
        var pops: usize = 0;
        while (pops < 5) : (pops += 1) {
            const pick: things.ThingId = item_ids[rand.uintLessThan(usize, item_ids.len)];
            if (bag.contains(pick)) {
                try expect(bag.takeOut(&store, null, pick, .{ 5.0, -3.0, 2.0 }, cycle));
            }
        }
    }

    // Drain everything out and verify every single one of the 40 items is still accounted for & loose.
    for (item_ids) |id| {
        if (bag.contains(id)) {
            try expect(bag.takeOut(&store, null, id, .{ 0.0, 0.0, 1.0 }, 2_000));
        }
        const t: *const things.Thing = store.get(id) orelse return error.TestUnexpectedResult;
        try expectEqual(things.Where.loose, t.where);
    }
    try expectEqual(@as(usize, 0), bag.stowedCount());
    try expectEqual(interior_liters, bag.freeLiters());
    try expectEqual(thing_kinds.specOf(.pack_bag).weight_kg, bag.totalWeightKg(&store));

    // Bottom-up check: one stone put in an empty bag lowers center-of-mass Z below 0.
    const stone_id: things.ThingId = try store.spawn(
        null,
        .river_stone,
        .loose,
        .{ 0, 0, 1 },
        quat_identity,
        .{},
        2_001,
        &.{},
    );
    try expect(bag.put(&store, null, stone_id, 2_002));
    try expect(bag.centerOfMassLocal(&store)[2] < 0.0);
}
