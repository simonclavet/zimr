//! Unified Physical Thing Kind Table (`examples/cubyz/thing_kinds.zig`)
//!
//! Single source of truth for every physical object that is not standing terrain: loose building
//! cubes, firewood, river stones, flint, cordage, tools, food, traps, and the carried pack bag.
//! Read by `things.zig`, `physics.zig`, `building.zig`, `bag.zig`, `making.zig`, and rendering so
//! collider dimensions, mass, visual box layout, and capabilities never drift apart.
//!
//! Every `ThingKind` has a fixed, never-renumbered `u16` tag because it is written into `things.bin`
//! and sent over P2P co-op.
//!
//! Architectural invariant: ZERO mutable module globals, ZERO allocations, pure comptime table.
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");
const voxel = @import("voxel.zig");

const clamp = zm.clamp;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// Minimum collider half-extent in meters so no physical thing ever tunnels through `zimrphysics`'s
/// `penetration_slop = 0.02 m` on 1/3 m terrain cubes.
pub const min_collider_half_extent_m: f32 = 0.046;

/// Half-extent of a loose building cube (31 cm wide vs 33.3 cm standing grid so a dug cube slides
/// cleanly out of a 1-block cavity and back into one).
pub const loose_cube_half_m: f32 = 0.155;

/// Fixed numeric identifier for every kind of physical `Thing`. Values are stable forever because
/// they are serialized into `things.bin` and P2P network messages.
pub const ThingKind = enum(u16) {
    // Loose building cubes (1..9).
    cube_wood = 1,
    cube_dirt = 2,
    cube_rock = 3,
    cube_snow = 4,

    // Natural gatherables & firecraft materials (10..19).
    twig = 10,
    branch = 11,
    log = 12,
    river_stone = 13,
    flint = 14,
    dry_grass = 15,
    bark_cord = 16,
    pitch_resin = 17,

    // Tools, traps, wayfinding & carried bag (20..39).
    machete = 20,
    stone_axe = 21,
    stone_knife = 22,
    torch_stick = 23,
    bow_drill = 24,
    brass_compass = 25,
    trail_flag = 26,
    pack_bag = 27,
    fishing_trap = 28,
    rabbit_snare = 29,

    // Edible wilderness food (40..49).
    wild_berries = 40,
    raw_rabbit = 41,
    cooked_rabbit = 42,
    raw_trout = 43,
    cooked_trout = 44,

    pub const all = [_]ThingKind{
        .cube_wood,
        .cube_dirt,
        .cube_rock,
        .cube_snow,
        .twig,
        .branch,
        .log,
        .river_stone,
        .flint,
        .dry_grass,
        .bark_cord,
        .pitch_resin,
        .machete,
        .stone_axe,
        .stone_knife,
        .torch_stick,
        .bow_drill,
        .brass_compass,
        .trail_flag,
        .pack_bag,
        .fishing_trap,
        .rabbit_snare,
        .wild_berries,
        .raw_rabbit,
        .cooked_rabbit,
        .raw_trout,
        .cooked_trout,
    };
};

/// One oriented box primitive used to render a `Thing` in the world or in hand.
pub const BoxPart = struct {
    half_extent: [3]f32,
    offset: [3]f32 = .{ 0.0, 0.0, 0.0 },
    tint: [4]f32 = .{ 1.0, 1.0, 1.0, 1.0 },
    texture_layer: u8 = 0,
};

/// Gameplay capabilities of a `ThingKind`.
pub const Capabilities = struct {
    /// Seconds of sustained burn when dry (0 = does not burn).
    burn_sec: f32 = 0.0,
    /// Cutting effectiveness against foliage/thickets (0 = cannot cut).
    cut_growth: f32 = 0.0,
    /// Cutting effectiveness against wood trunks (0 = cannot chop).
    cut_wood: f32 = 0.0,
    /// Breaking effectiveness against rock/stone (0 = cannot chip).
    cut_rock: f32 = 0.0,
    /// True if this thing can bind parts together in a physical recipe (`making.zig`).
    can_tie: bool = false,
    /// Food energy restored when eaten (`0` = inedible).
    food_kcal: f32 = 0.0,
    /// Dynamic light radius in meters when active/lit (`0` = no light).
    light_radius_m: f32 = 0.0,
    /// True when the hiker carries this thing with both hands (too large for the bag).
    carry_both_hands: bool = false,
    /// True for loose building cubes that weld back into standing terrain (`building.zig`).
    is_cube: bool = false,
};

/// Immutable specification for one `ThingKind`.
pub const KindSpec = struct {
    kind: ThingKind,
    name: []const u8,
    weight_kg: f32,
    liters: u8,
    is_long: bool = false,
    collider_half_extent: [3]f32,
    boxes: []const BoxPart,
    caps: Capabilities = .{},
};

const cube_wood_boxes = [_]BoxPart{
    .{
        .half_extent = .{ loose_cube_half_m, loose_cube_half_m, loose_cube_half_m },
        .tint = .{ 0.56, 0.40, 0.25, 1.0 },
    },
};
const cube_dirt_boxes = [_]BoxPart{
    .{
        .half_extent = .{ loose_cube_half_m, loose_cube_half_m, loose_cube_half_m },
        .tint = .{ 0.46, 0.34, 0.22, 1.0 },
    },
};
const cube_rock_boxes = [_]BoxPart{
    .{
        .half_extent = .{ loose_cube_half_m, loose_cube_half_m, loose_cube_half_m },
        .tint = .{ 0.52, 0.54, 0.56, 1.0 },
    },
};
const cube_snow_boxes = [_]BoxPart{
    .{
        .half_extent = .{ loose_cube_half_m, loose_cube_half_m, loose_cube_half_m },
        .tint = .{ 0.92, 0.95, 0.98, 1.0 },
    },
};
const twig_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.270, 0.046, 0.046 }, .tint = .{ 0.48, 0.34, 0.20, 1.0 } },
};
const branch_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.470, 0.054, 0.054 }, .tint = .{ 0.44, 0.30, 0.18, 1.0 } },
};
const log_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.640, 0.078, 0.078 }, .tint = .{ 0.38, 0.26, 0.16, 1.0 } },
};
const river_stone_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.120, 0.105, 0.068 }, .tint = .{ 0.54, 0.56, 0.58, 1.0 } },
};
const flint_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.075, 0.060, 0.046 }, .tint = .{ 0.24, 0.25, 0.28, 1.0 } },
};
const dry_grass_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.120, 0.095, 0.055 }, .tint = .{ 0.72, 0.62, 0.32, 1.0 } },
};
const bark_cord_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.105, 0.055, 0.036 }, .tint = .{ 0.74, 0.60, 0.36, 1.0 } },
    .{ .half_extent = .{ 0.055, 0.105, 0.032 }, .offset = .{ 0.0, 0.0, 0.014 }, .tint = .{ 0.62, 0.49, 0.28, 1.0 } },
};
const pitch_resin_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.065, 0.065, 0.050 }, .tint = .{ 0.78, 0.50, 0.14, 1.0 } },
};
const machete_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.180, 0.032, 0.012 }, .offset = .{ 0.10, 0.0, 0.0 }, .tint = .{ 0.72, 0.74, 0.78, 1.0 } },
    .{ .half_extent = .{ 0.085, 0.024, 0.024 }, .offset = .{ -0.14, 0.0, 0.0 }, .tint = .{ 0.36, 0.24, 0.14, 1.0 } },
};
const stone_axe_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.300, 0.026, 0.026 }, .tint = .{ 0.46, 0.32, 0.18, 1.0 } },
    .{ .half_extent = .{ 0.055, 0.095, 0.032 }, .offset = .{ 0.22, 0.04, 0.0 }, .tint = .{ 0.44, 0.46, 0.48, 1.0 } },
};
const stone_knife_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.080, 0.022, 0.012 }, .offset = .{ 0.05, 0.0, 0.0 }, .tint = .{ 0.30, 0.32, 0.36, 1.0 } },
    .{ .half_extent = .{ 0.060, 0.020, 0.020 }, .offset = .{ -0.07, 0.0, 0.0 }, .tint = .{ 0.42, 0.28, 0.16, 1.0 } },
};
const torch_stick_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.260, 0.028, 0.028 }, .tint = .{ 0.42, 0.28, 0.16, 1.0 } },
    .{ .half_extent = .{ 0.055, 0.042, 0.042 }, .offset = .{ 0.24, 0.0, 0.0 }, .tint = .{ 0.85, 0.45, 0.12, 1.0 } },
};
const bow_drill_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.220, 0.046, 0.046 }, .tint = .{ 0.50, 0.36, 0.20, 1.0 } },
};
const brass_compass_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.052, 0.052, 0.024 }, .tint = .{ 0.78, 0.62, 0.26, 1.0 } },
};
const trail_flag_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.022, 0.022, 0.240 }, .tint = .{ 0.44, 0.30, 0.18, 1.0 } },
    .{ .half_extent = .{ 0.110, 0.010, 0.065 }, .offset = .{ 0.11, 0.0, 0.14 }, .tint = .{ 0.90, 0.32, 0.14, 1.0 } },
};
const pack_bag_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.200, 0.140, 0.260 }, .tint = .{ 0.34, 0.38, 0.26, 1.0 } },
};
const fishing_trap_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.240, 0.160, 0.160 }, .tint = .{ 0.58, 0.46, 0.28, 1.0 } },
};
const rabbit_snare_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.140, 0.060, 0.060 }, .tint = .{ 0.54, 0.42, 0.24, 1.0 } },
};
const wild_berries_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.065, 0.065, 0.050 }, .tint = .{ 0.52, 0.12, 0.24, 1.0 } },
};
const raw_rabbit_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.140, 0.085, 0.062 }, .tint = .{ 0.66, 0.44, 0.38, 1.0 } },
};
const cooked_rabbit_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.135, 0.082, 0.060 }, .tint = .{ 0.52, 0.28, 0.14, 1.0 } },
};
const raw_trout_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.165, 0.058, 0.048 }, .tint = .{ 0.48, 0.60, 0.66, 1.0 } },
};
const cooked_trout_boxes = [_]BoxPart{
    .{ .half_extent = .{ 0.160, 0.056, 0.046 }, .tint = .{ 0.64, 0.42, 0.22, 1.0 } },
};

/// Return the immutable `KindSpec` for `kind`. Called across physics, bag, building, and making.
pub fn specOf(kind: ThingKind) KindSpec {
    return switch (kind) {
        .cube_wood => .{
            .kind = .cube_wood,
            .name = "Wood Cube",
            .weight_kg = 8.0,
            .liters = 30,
            .collider_half_extent = .{ loose_cube_half_m, loose_cube_half_m, loose_cube_half_m },
            .boxes = &cube_wood_boxes,
            .caps = .{ .burn_sec = 420.0, .carry_both_hands = true, .is_cube = true },
        },
        .cube_dirt => .{
            .kind = .cube_dirt,
            .name = "Dirt Cube",
            .weight_kg = 15.0,
            .liters = 30,
            .collider_half_extent = .{ loose_cube_half_m, loose_cube_half_m, loose_cube_half_m },
            .boxes = &cube_dirt_boxes,
            .caps = .{ .carry_both_hands = true, .is_cube = true },
        },
        .cube_rock => .{
            .kind = .cube_rock,
            .name = "Rock Cube",
            .weight_kg = 25.0,
            .liters = 30,
            .collider_half_extent = .{ loose_cube_half_m, loose_cube_half_m, loose_cube_half_m },
            .boxes = &cube_rock_boxes,
            .caps = .{ .carry_both_hands = true, .is_cube = true },
        },
        .cube_snow => .{
            .kind = .cube_snow,
            .name = "Snow Cube",
            .weight_kg = 5.0,
            .liters = 30,
            .collider_half_extent = .{ loose_cube_half_m, loose_cube_half_m, loose_cube_half_m },
            .boxes = &cube_snow_boxes,
            .caps = .{ .carry_both_hands = true, .is_cube = true },
        },
        .twig => .{
            .kind = .twig,
            .name = "Twig",
            .weight_kg = 0.45,
            .liters = 1,
            .collider_half_extent = .{ 0.270, 0.046, 0.046 },
            .boxes = &twig_boxes,
            .caps = .{ .burn_sec = 45.0 },
        },
        .branch => .{
            .kind = .branch,
            .name = "Branch",
            .weight_kg = 1.85,
            .liters = 3,
            .is_long = true,
            .collider_half_extent = .{ 0.470, 0.054, 0.054 },
            .boxes = &branch_boxes,
            .caps = .{ .burn_sec = 180.0 },
        },
        .log => .{
            .kind = .log,
            .name = "Log",
            .weight_kg = 5.60,
            .liters = 12,
            .is_long = true,
            .collider_half_extent = .{ 0.640, 0.078, 0.078 },
            .boxes = &log_boxes,
            .caps = .{ .burn_sec = 540.0, .carry_both_hands = true },
        },
        .river_stone => .{
            .kind = .river_stone,
            .name = "River Stone",
            .weight_kg = 3.20,
            .liters = 2,
            .collider_half_extent = .{ 0.120, 0.105, 0.068 },
            .boxes = &river_stone_boxes,
            .caps = .{ .cut_rock = 0.35 },
        },
        .flint => .{
            .kind = .flint,
            .name = "Flint",
            .weight_kg = 0.40,
            .liters = 1,
            .collider_half_extent = .{ 0.075, 0.060, 0.046 },
            .boxes = &flint_boxes,
            .caps = .{ .cut_growth = 0.4, .cut_wood = 0.2 },
        },
        .dry_grass => .{
            .kind = .dry_grass,
            .name = "Dry Grass",
            .weight_kg = 0.15,
            .liters = 1,
            .collider_half_extent = .{ 0.120, 0.095, 0.055 },
            .boxes = &dry_grass_boxes,
            .caps = .{ .burn_sec = 20.0 },
        },
        .bark_cord => .{
            .kind = .bark_cord,
            .name = "Bark Cord",
            .weight_kg = 0.20,
            .liters = 1,
            .collider_half_extent = .{ 0.095, 0.095, 0.046 },
            .boxes = &bark_cord_boxes,
            .caps = .{ .burn_sec = 15.0, .can_tie = true },
        },
        .pitch_resin => .{
            .kind = .pitch_resin,
            .name = "Pine Pitch",
            .weight_kg = 0.25,
            .liters = 1,
            .collider_half_extent = .{ 0.065, 0.065, 0.050 },
            .boxes = &pitch_resin_boxes,
            .caps = .{ .burn_sec = 120.0 },
        },
        .machete => .{
            .kind = .machete,
            .name = "Machete",
            .weight_kg = 1.10,
            .liters = 2,
            .is_long = true,
            .collider_half_extent = .{ 0.265, 0.048, 0.046 },
            .boxes = &machete_boxes,
            .caps = .{ .cut_growth = 1.0, .cut_wood = 0.45 },
        },
        .stone_axe => .{
            .kind = .stone_axe,
            .name = "Stone Axe",
            .weight_kg = 2.40,
            .liters = 4,
            .is_long = true,
            .collider_half_extent = .{ 0.300, 0.115, 0.046 },
            .boxes = &stone_axe_boxes,
            .caps = .{ .cut_growth = 0.6, .cut_wood = 1.0, .cut_rock = 0.35 },
        },
        .stone_knife => .{
            .kind = .stone_knife,
            .name = "Flint Knife",
            .weight_kg = 0.45,
            .liters = 1,
            .collider_half_extent = .{ 0.140, 0.046, 0.046 },
            .boxes = &stone_knife_boxes,
            .caps = .{ .cut_growth = 0.75, .cut_wood = 0.25 },
        },
        .torch_stick => .{
            .kind = .torch_stick,
            .name = "Torch",
            .weight_kg = 0.75,
            .liters = 2,
            .is_long = true,
            .collider_half_extent = .{ 0.295, 0.046, 0.046 },
            .boxes = &torch_stick_boxes,
            .caps = .{ .burn_sec = 300.0, .light_radius_m = 10.0 },
        },
        .bow_drill => .{
            .kind = .bow_drill,
            .name = "Bow Drill",
            .weight_kg = 0.80,
            .liters = 2,
            .collider_half_extent = .{ 0.220, 0.046, 0.046 },
            .boxes = &bow_drill_boxes,
            .caps = .{ .burn_sec = 90.0 },
        },
        .brass_compass => .{
            .kind = .brass_compass,
            .name = "Brass Compass",
            .weight_kg = 0.25,
            .liters = 1,
            .collider_half_extent = .{ 0.052, 0.052, 0.046 },
            .boxes = &brass_compass_boxes,
        },
        .trail_flag => .{
            .kind = .trail_flag,
            .name = "Trail Flag",
            .weight_kg = 0.30,
            .liters = 1,
            .is_long = true,
            .collider_half_extent = .{ 0.140, 0.046, 0.240 },
            .boxes = &trail_flag_boxes,
            .caps = .{ .burn_sec = 30.0 },
        },
        .pack_bag => .{
            .kind = .pack_bag,
            .name = "Pack Bag",
            .weight_kg = 1.40,
            .liters = 60,
            .collider_half_extent = .{ 0.200, 0.140, 0.260 },
            .boxes = &pack_bag_boxes,
        },
        .fishing_trap => .{
            .kind = .fishing_trap,
            .name = "Fish Trap",
            .weight_kg = 1.60,
            .liters = 12,
            .collider_half_extent = .{ 0.240, 0.160, 0.160 },
            .boxes = &fishing_trap_boxes,
            .caps = .{ .burn_sec = 90.0 },
        },
        .rabbit_snare => .{
            .kind = .rabbit_snare,
            .name = "Rabbit Snare",
            .weight_kg = 0.35,
            .liters = 2,
            .collider_half_extent = .{ 0.140, 0.060, 0.060 },
            .boxes = &rabbit_snare_boxes,
            .caps = .{ .burn_sec = 35.0 },
        },
        .wild_berries => .{
            .kind = .wild_berries,
            .name = "Wild Berries",
            .weight_kg = 0.20,
            .liters = 1,
            .collider_half_extent = .{ 0.065, 0.065, 0.050 },
            .boxes = &wild_berries_boxes,
            .caps = .{ .food_kcal = 180.0 },
        },
        .raw_rabbit => .{
            .kind = .raw_rabbit,
            .name = "Raw Rabbit",
            .weight_kg = 1.40,
            .liters = 2,
            .collider_half_extent = .{ 0.140, 0.085, 0.062 },
            .boxes = &raw_rabbit_boxes,
            .caps = .{ .food_kcal = 220.0 },
        },
        .cooked_rabbit => .{
            .kind = .cooked_rabbit,
            .name = "Cooked Rabbit",
            .weight_kg = 1.15,
            .liters = 2,
            .collider_half_extent = .{ 0.135, 0.082, 0.060 },
            .boxes = &cooked_rabbit_boxes,
            .caps = .{ .food_kcal = 720.0 },
        },
        .raw_trout => .{
            .kind = .raw_trout,
            .name = "Raw Trout",
            .weight_kg = 0.90,
            .liters = 2,
            .collider_half_extent = .{ 0.165, 0.058, 0.048 },
            .boxes = &raw_trout_boxes,
            .caps = .{ .food_kcal = 160.0 },
        },
        .cooked_trout => .{
            .kind = .cooked_trout,
            .name = "Cooked Trout",
            .weight_kg = 0.75,
            .liters = 2,
            .collider_half_extent = .{ 0.160, 0.056, 0.046 },
            .boxes = &cooked_trout_boxes,
            .caps = .{ .food_kcal = 540.0 },
        },
    };
}

/// Map a standing terrain block type to the loose building cube kind dropped when struck loose.
/// Leaves, ferns, reeds, and bushes return `null` (they drop twigs/berries, never cubes).
pub fn cubeKindForBlock(block_type: u16, built_ins: voxel.BuiltInBlocks) ?ThingKind {
    if (built_ins.isTrunk(block_type) or block_type == built_ins.oak_planks) {
        return .cube_wood;
    }
    if (block_type == built_ins.dirt or
        block_type == built_ins.grass or
        block_type == built_ins.flower_meadow or
        block_type == built_ins.sand)
    {
        return .cube_dirt;
    }
    if (block_type == built_ins.stone or
        block_type == built_ins.cobblestone or
        block_type == built_ins.mossy_stone or
        block_type == built_ins.scree_gravel or
        block_type == built_ins.river_pebbles or
        block_type == built_ins.coal_ore or
        block_type == built_ins.iron_ore or
        block_type == built_ins.gold_ore)
    {
        return .cube_rock;
    }
    if (block_type == built_ins.snow) {
        return .cube_snow;
    }
    return null;
}

/// Normalize the standing `block_type` remembered on a loosened building cube (`things_work_plan.md`
/// section 3: grass and meadow flowers become plain dirt when dug loose; all other solid cubes
/// remember their original block type so welding restores the exact material).
pub fn normalizedCubeBlockType(block_type: u16, built_ins: voxel.BuiltInBlocks) u16 {
    if (block_type == built_ins.grass or block_type == built_ins.flower_meadow) {
        return built_ins.dirt;
    }
    return block_type;
}

/// Walking speed multiplier for total carried mass (`things_work_plan.md` section 3):
/// 1.0 at 0 kg, 0.9 at 15 kg, 0.75 at 30 kg, 0.5 at 55 kg, linear between points, clamped >= 0.4.
pub fn speedShare(carried_kg: f32) f32 {
    if (carried_kg <= 0.0) {
        return 1.0;
    }
    if (carried_kg <= 15.0) {
        return 1.0 - 0.10 * (carried_kg / 15.0);
    }
    if (carried_kg <= 30.0) {
        return 0.90 - 0.15 * ((carried_kg - 15.0) / 15.0);
    }
    if (carried_kg <= 55.0) {
        return 0.75 - 0.25 * ((carried_kg - 30.0) / 25.0);
    }
    const extra: f32 = (carried_kg - 55.0) * 0.01;
    return clamp(0.50 - extra, 0.40, 0.50);
}

test "every ThingKind has a valid name, weight, safe collider, box, and unique fixed ID" {
    for (ThingKind.all, 0..) |kind, idx| {
        const spec: KindSpec = specOf(kind);
        try expectEqual(kind, spec.kind);
        try expect(spec.name.len > 0);
        try expect(spec.weight_kg > 0.0);
        try expect(spec.liters > 0);
        try expect(spec.boxes.len > 0);
        for (spec.collider_half_extent) |half| {
            try expect(half >= min_collider_half_extent_m);
        }
        // Center of mass (local origin 0,0,0) lies strictly inside the collider box.
        for (spec.boxes) |part| {
            for (part.half_extent) |box_half| {
                try expect(box_half > 0.0);
            }
        }
        // Check fixed numeric IDs are unique across `ThingKind.all`.
        var other: usize = idx + 1;
        while (other < ThingKind.all.len) : (other += 1) {
            try expect(@backingInt(kind) != @backingInt(ThingKind.all[other]));
        }
    }
}

test "speedShare follows the exact load curve and never drops below 0.4" {
    try expectEqual(@as(f32, 1.0), speedShare(-5.0));
    try expectEqual(@as(f32, 1.0), speedShare(0.0));
    try expect(@abs(speedShare(15.0) - 0.90) < 1e-5);
    try expect(@abs(speedShare(30.0) - 0.75) < 1e-5);
    try expect(@abs(speedShare(55.0) - 0.50) < 1e-5);
    try expectEqual(@as(f32, 0.40), speedShare(120.0));
    // Strictly non-increasing.
    var kg: f32 = 0.0;
    while (kg < 80.0) : (kg += 1.0) {
        try expect(speedShare(kg) >= speedShare(kg + 1.0));
    }
}

test "cubeKindForBlock covers all trunks, soils, rocks, snow and normalizes grass/flowers to dirt" {
    var reg: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer reg.deinit();
    const bi: voxel.BuiltInBlocks = reg.built_ins;

    try expectEqual(@as(?ThingKind, .cube_wood), cubeKindForBlock(bi.oak_log, bi));
    try expectEqual(@as(?ThingKind, .cube_wood), cubeKindForBlock(bi.pine_log, bi));
    try expectEqual(@as(?ThingKind, .cube_wood), cubeKindForBlock(bi.dead_log, bi));
    try expectEqual(@as(?ThingKind, .cube_dirt), cubeKindForBlock(bi.grass, bi));
    try expectEqual(@as(?ThingKind, .cube_dirt), cubeKindForBlock(bi.flower_meadow, bi));
    try expectEqual(@as(?ThingKind, .cube_rock), cubeKindForBlock(bi.mossy_stone, bi));
    try expectEqual(@as(?ThingKind, .cube_snow), cubeKindForBlock(bi.snow, bi));
    try expectEqual(@as(?ThingKind, null), cubeKindForBlock(bi.oak_leaves, bi));
    try expectEqual(@as(?ThingKind, null), cubeKindForBlock(bi.fern, bi));
    try expectEqual(@as(?ThingKind, null), cubeKindForBlock(bi.reed, bi));
    try expectEqual(@as(?ThingKind, null), cubeKindForBlock(bi.berry_bush, bi));

    try expectEqual(bi.dirt, normalizedCubeBlockType(bi.grass, bi));
    try expectEqual(bi.dirt, normalizedCubeBlockType(bi.flower_meadow, bi));
    try expectEqual(bi.pine_log, normalizedCubeBlockType(bi.pine_log, bi));
    try expectEqual(bi.mossy_stone, normalizedCubeBlockType(bi.mossy_stone, bi));
}
