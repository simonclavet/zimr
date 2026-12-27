//! Items, procedural tools, crafting recipes, inventories, drops, and block entities (`examples/cubyz/items.zig`).
//!
//! Adapted from PixelGuys/Cubyz (`items.zig`, `items/recipes.zig`, `Inventory.zig`, `itemdrop.zig`,
//! `block_entity.zig`, and `proceduralItem/**`), licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).
//!
//! How this file fits into the game:
//!   - `AssetStore` (in `cubyz.zig`) owns the immutable `ItemRegistry` and `RecipeBook`.
//!   - `ServerWorld` (in `world_sim.zig`) owns the live `InventoryStore`, `ItemDropPool`, and `BlockEntityStore`.
//!   - `game_ui.zig` reads and mutates player inventories for the hotbar, backpack, and crafting workbench.
//!   - `physics.zig` lets dug blocks tumble and puts them into the pack; `entities_fx.zig` draws what is in hand.
//!
//! One notable port improvement: upstream `Inventory.zig` relied on an OS `VirtualAlloc`/`mmap` list
//! reserving gigabytes of virtual address space, which does not exist on WebAssembly. Here
//! `InventoryStore` uses 32-slot heap shelves (`ArrayList(*[32]Inventory)`) -- pointer-stable,
//! zero virtual-memory tricks, and identical on Web and desktop. Everything lives in explicit structs
//! with zero mutable module globals.

const std = @import("std");
const zm = @import("zm");
const _f32 = zm._f32;
const trunci = zm.trunci;
const voxel = @import("voxel.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

pub const ItemId = u16;
pub const InventoryId = u32;

/// Tuning numbers for an item when used as a tool head, handle, or binding on the forging workbench.
/// Attached optionally to `BaseItemSpec.material` and combined by `ProceduralTool.forgeFromMaterialStats`.
pub const ToolMaterialStats = struct {
    mass_damage: f32 = 1.0,
    hardness_damage: f32 = 1.0,
    durability: u32 = 64,
    swing_speed: f32 = 1.0,
    texture_roughness: f32 = 1.0,
};

/// Static blueprint for one registered item type inside `ItemRegistry`.
pub const BaseItemSpec = struct {
    id: []const u8,
    display_name: []const u8,
    max_stack_size: u16 = 64,
    /// If set, right-clicking with this item places the referenced block type into the world.
    placed_block_type: ?u16 = null,
    /// If set, this item can be fed into the procedural tool forge as a head, handle, or binding.
    material: ?ToolMaterialStats = null,
};

/// A one-of-a-kind tool forged from three component materials (head, handle, binding).
/// Stored directly inside `ItemPayload.procedural_tool` with stack size 1 so durability travels with the slot.
pub const ProceduralTool = struct {
    seed: u32,
    head_item_id: ItemId,
    handle_item_id: ItemId,
    binding_item_id: ItemId,
    damage: f32,
    swing_speed: f32,
    max_durability: u32,
    durability: u32,

    /// Blend head, handle, and binding material stats into a freshly forged tool.
    /// Called by `ItemRegistry.forgeTool`, which in turn is triggered by the starter loadout in
    /// `game_ui.populateStarterInventory` and the Forging Workbench tab in `game_ui.zig`.
    /// The head dominates damage and durability while the handle drives swing speed.
    pub fn forgeFromMaterialStats(
        seed: u32,
        head_item_id: ItemId,
        head_mat: ToolMaterialStats,
        handle_item_id: ItemId,
        handle_mat: ToolMaterialStats,
        binding_item_id: ItemId,
        binding_mat: ToolMaterialStats,
    ) ProceduralTool {
        const combined_damage: f32 = head_mat.mass_damage * 0.65 +
            head_mat.hardness_damage * 0.35 +
            handle_mat.mass_damage * 0.15;
        const combined_speed: f32 = @max(
            0.25,
            handle_mat.swing_speed * 0.6 + binding_mat.swing_speed * 0.2 + head_mat.swing_speed * 0.2,
        );
        const raw_durability: f32 = _f32(head_mat.durability) * 0.7 +
            _f32(handle_mat.durability) * 0.2 +
            _f32(binding_mat.durability) * 0.35;
        const max_durability: u32 = @max(@as(u32, 1), trunci(u32, raw_durability));

        return .{
            .seed = seed,
            .head_item_id = head_item_id,
            .handle_item_id = handle_item_id,
            .binding_item_id = binding_item_id,
            .damage = combined_damage,
            .swing_speed = combined_speed,
            .max_durability = max_durability,
            .durability = max_durability,
        };
    }

    /// Compute effective mining damage against a specific block after subtracting its resistance.
    /// Returns 0 when the tool is too weak to scratch the block (for instance wood against hard ore).
    pub fn blockDamageAgainst(self: ProceduralTool, block_spec: voxel.BlockSpec) f32 {
        const effective_damage: f32 = self.damage - block_spec.block_resistance;
        return @max(0.0, effective_damage);
    }

    /// Deduct `cost` durability points from this tool; returns true if the tool just broke.
    /// Clamps cleanly at zero instead of underflowing `u32`.
    pub fn consumeDurability(self: *ProceduralTool, cost: u32) bool {
        if (cost >= self.durability) {
            self.durability = 0;
            return true;
        }
        self.durability -= cost;
        return false;
    }
};

/// What actually sits inside one inventory slot: nothing, a stackable base item ID, or a unique forged tool.
pub const ItemPayload = union(enum) {
    empty: void,
    base_item: ItemId,
    procedural_tool: ProceduralTool,
};

/// One slot in a hotbar, backpack, chest, or cursor drag state.
/// Invariant: an empty slot always has `count == 0` and `payload == .empty`.
pub const ItemStack = struct {
    payload: ItemPayload = .empty,
    count: u16 = 0,

    pub const empty: ItemStack = .{ .payload = .empty, .count = 0 };

    /// Build a stackable base-item stack; automatically collapses count 0 into `ItemStack.empty`.
    /// Used across starter kits, crafting recipes, and block drop spawning.
    pub fn fromBaseItem(item_id: ItemId, count: u16) ItemStack {
        if (count == 0) {
            return ItemStack.empty;
        }
        return .{ .payload = .{ .base_item = item_id }, .count = count };
    }

    /// Wrap a unique `ProceduralTool` into a single-item stack (tools never stack with each other).
    pub fn fromTool(tool: ProceduralTool) ItemStack {
        return .{ .payload = .{ .procedural_tool = tool }, .count = 1 };
    }

    /// Quick emptiness check guarding both `count == 0` and `.empty` so partial edits cannot drift.
    pub fn isEmpty(self: ItemStack) bool {
        return self.count == 0 or self.payload == .empty;
    }

    /// True when two stacks represent the exact same stackable base item and can be merged.
    /// Called by `Inventory.insertStackImpl` and `game_ui.swapOrMergeSlots`.
    pub fn canStackWith(self: ItemStack, other: ItemStack) bool {
        if (self.isEmpty() or other.isEmpty()) {
            return false;
        }
        return switch (self.payload) {
            .base_item => |id_a| switch (other.payload) {
                .base_item => |id_b| id_a == id_b,
                else => false,
            },
            else => false,
        };
    }

    /// Split half the stack off (rounding up so splitting a stack of 1 still hands back 1).
    /// Called by right-click splitting in `game_ui.splitSlotIntoEmpty`.
    pub fn splitHalf(self: *ItemStack) ItemStack {
        if (self.isEmpty()) {
            return ItemStack.empty;
        }
        const taken: u16 = (self.count + 1) / 2;
        self.count -= taken;
        const result: ItemStack = .{ .payload = self.payload, .count = taken };
        if (self.count == 0) {
            self.payload = .empty;
        }
        return result;
    }
};

/// Fast direct IDs for the standard built-in items so hot code never has to hash string names.
/// Populated once during `ItemRegistry.registerBuiltInItems`.
pub const BuiltInItems = struct {
    stone: ItemId = 0,
    dirt: ItemId = 0,
    sand: ItemId = 0,
    oak_log: ItemId = 0,
    oak_planks: ItemId = 0,
    cobblestone: ItemId = 0,
    glass: ItemId = 0,
    oak_fence: ItemId = 0,
    torch: ItemId = 0,
    coal: ItemId = 0,
    iron_ingot: ItemId = 0,
    gold_ingot: ItemId = 0,
    stick: ItemId = 0,
    spruce_log: ItemId = 0,
    birch_log: ItemId = 0,
    pine_log: ItemId = 0,
    dead_log: ItemId = 0,
    scree_gravel: ItemId = 0,
    river_pebbles: ItemId = 0,
    wild_berries: ItemId = 0,
    firewood_twig: ItemId = 0,
    firewood_branch: ItemId = 0,
    firewood_log: ItemId = 0,
    river_stone: ItemId = 0,
    matches: ItemId = 0,
    bow_drill: ItemId = 0,
    trail_flag: ItemId = 0,
    brass_compass: ItemId = 0,
    plant_fiber: ItemId = 0,
    raw_rabbit: ItemId = 0,
    cooked_rabbit: ItemId = 0,
    raw_trout: ItemId = 0,
    cooked_trout: ItemId = 0,
    charred_meat: ItemId = 0,
    rabbit_snare: ItemId = 0,
    fish_trap: ItemId = 0,
    machete: ItemId = 0,
    bark_cord: ItemId = 0,
};

/// Explicit owner of every item definition and its heap-duplicated string names.
/// Created inside `AssetStore.initDefault` (`cubyz.zig`) and passed by const pointer to UI,
/// physics drops, crafting, and world simulation.
pub const ItemRegistry = struct {
    allocator: Allocator,
    specs: ArrayList(BaseItemSpec) = .empty,
    owned_strings: ArrayList([]u8) = .empty,
    name_to_id: std.hash_map.String(ItemId) = .empty,
    built_ins: BuiltInItems = .{},

    /// Create an empty registry; call `registerBuiltInItems` or use `initDefault` to populate it.
    pub fn init(allocator: Allocator) ItemRegistry {
        return .{ .allocator = allocator };
    }

    /// Convenience constructor used by `AssetStore.initDefault` (`cubyz.zig`) that registers all
    /// built-in Cubyz items and links block-placing items to their matching `BlockRegistry` IDs.
    pub fn initDefault(allocator: Allocator, blocks: *const voxel.BlockRegistry) Allocator.Error!ItemRegistry {
        var registry: ItemRegistry = .init(allocator);
        errdefer registry.deinit();
        try registry.registerBuiltInItems(blocks);
        return registry;
    }

    /// Release all duplicated item strings and lookup tables. Called by `AssetStore.deinit`.
    pub fn deinit(self: *ItemRegistry) void {
        for (self.owned_strings.items) |owned_string| {
            self.allocator.free(owned_string);
        }
        self.owned_strings.deinit(self.allocator);
        self.specs.deinit(self.allocator);
        self.name_to_id.deinit(self.allocator);
    }

    /// Register a new item (or return its existing ID if `spec.id` was already registered).
    /// We reserve capacity in all three containers before duplicating strings so an OOM mid-way
    /// cleanly frees `owned_id` via `errdefer` and can never leave dangling pointers or double-frees.
    pub fn registerItem(self: *ItemRegistry, spec: BaseItemSpec) Allocator.Error!ItemId {
        if (self.name_to_id.get(spec.id)) |existing_id| {
            return existing_id;
        }
        const item_id: ItemId = @intCast(self.specs.items.len);
        try self.owned_strings.ensureUnusedCapacity(self.allocator, 2);
        try self.specs.ensureUnusedCapacity(self.allocator, 1);
        try self.name_to_id.ensureUnusedCapacity(self.allocator, 1);

        const owned_id: []u8 = try self.allocator.dupe(u8, spec.id);
        errdefer self.allocator.free(owned_id);
        const owned_name: []u8 = try self.allocator.dupe(u8, spec.display_name);

        var stored_spec: BaseItemSpec = spec;
        stored_spec.id = owned_id;
        stored_spec.display_name = owned_name;

        self.owned_strings.appendAssumeCapacity(owned_id);
        self.owned_strings.appendAssumeCapacity(owned_name);
        self.specs.appendAssumeCapacity(stored_spec);
        self.name_to_id.putAssumeCapacity(owned_id, item_id);
        return item_id;
    }

    /// Look up an item ID by string key like `"cubyz:oak_planks"` (used by commands and tests).
    pub fn findByName(self: *const ItemRegistry, id_text: []const u8) ?ItemId {
        return self.name_to_id.get(id_text);
    }

    /// Return the static spec for `item_id`, falling back to a harmless placeholder if out of range.
    /// Called constantly by UI tooltips (`game_ui.zig`), block placement (`cubyz.zig`), and stacking.
    pub fn specOf(self: *const ItemRegistry, item_id: ItemId) BaseItemSpec {
        if (item_id >= self.specs.items.len) {
            return .{ .id = "cubyz:unknown", .display_name = "Unknown" };
        }
        return self.specs.items[item_id];
    }

    /// Effective stack cap for a given `ItemStack` (0 for empty, 1 for forged tools, spec cap otherwise).
    /// Called by `Inventory.insertStackImpl` and `game_ui.swapOrMergeSlots`.
    pub fn maxStackSize(self: *const ItemRegistry, stack: ItemStack) u16 {
        return switch (stack.payload) {
            .empty => 0,
            .base_item => |item_id| self.specOf(item_id).max_stack_size,
            .procedural_tool => 1,
        };
    }

    /// The kind of block that is set down from this stack, or null where it holds no blocks.
    pub fn blockOf(self: *const ItemRegistry, stack: ItemStack) ?u16 {
        if (stack.isEmpty()) {
            return null;
        }
        return switch (stack.payload) {
            .base_item => |item_id| self.specOf(item_id).placed_block_type,
            .empty, .procedural_tool => null,
        };
    }

    /// Whether it is something to dig or to cut with.
    pub fn isTool(self: *const ItemRegistry, stack: ItemStack) bool {
        return switch (stack.payload) {
            .base_item => |item_id| item_id == self.built_ins.machete,
            .procedural_tool => true,
            .empty => false,
        };
    }

    /// Fetch the tool-forging material stats for an item, or mild defaults if it is not a tool material.
    pub fn materialStats(self: *const ItemRegistry, item_id: ItemId) ToolMaterialStats {
        return self.specOf(item_id).material orelse .{};
    }

    /// Forge a `ProceduralTool` directly from three registered item IDs.
    /// Called by `game_ui.populateStarterInventory` (gives new players a stone pickaxe) and by the
    /// interactive Forging Workbench tab in `game_ui.zig`.
    pub fn forgeTool(
        self: *const ItemRegistry,
        seed: u32,
        head_item_id: ItemId,
        handle_item_id: ItemId,
        binding_item_id: ItemId,
    ) ProceduralTool {
        return .forgeFromMaterialStats(
            seed,
            head_item_id,
            self.materialStats(head_item_id),
            handle_item_id,
            self.materialStats(handle_item_id),
            binding_item_id,
            self.materialStats(binding_item_id),
        );
    }

    /// Register Cubyz's built-in block items, ores, ingots, and tool parts in a deterministic order.
    /// Called by `ItemRegistry.initDefault` during session startup and in unit tests.
    pub fn registerBuiltInItems(self: *ItemRegistry, blocks: *const voxel.BlockRegistry) Allocator.Error!void {
        self.built_ins.stone = try self.registerItem(.{
            .id = "cubyz:slate/smooth",
            .display_name = "Slate Stone",
            .placed_block_type = blocks.built_ins.stone,
            .material = .{ .mass_damage = 3.5, .hardness_damage = 3.0, .durability = 110, .swing_speed = 0.9 },
        });
        self.built_ins.dirt = try self.registerItem(.{
            .id = "cubyz:dirt",
            .display_name = "Dirt",
            .placed_block_type = blocks.built_ins.dirt,
        });
        self.built_ins.sand = try self.registerItem(.{
            .id = "cubyz:sand",
            .display_name = "Sand",
            .placed_block_type = blocks.built_ins.sand,
        });
        self.built_ins.oak_log = try self.registerItem(.{
            .id = "cubyz:oak_log",
            .display_name = "Oak Log",
            .placed_block_type = blocks.built_ins.oak_log,
            .material = .{ .mass_damage = 2.0, .hardness_damage = 1.5, .durability = 64, .swing_speed = 1.2 },
        });
        self.built_ins.oak_planks = try self.registerItem(.{
            .id = "cubyz:oak_planks",
            .display_name = "Oak Planks",
            .placed_block_type = blocks.built_ins.oak_planks,
            .material = .{ .mass_damage = 1.8, .hardness_damage = 1.4, .durability = 56, .swing_speed = 1.25 },
        });
        self.built_ins.cobblestone = try self.registerItem(.{
            .id = "cubyz:cobblestone",
            .display_name = "Cobblestone",
            .placed_block_type = blocks.built_ins.cobblestone,
            .material = .{ .mass_damage = 3.2, .hardness_damage = 2.8, .durability = 96, .swing_speed = 0.95 },
        });
        self.built_ins.glass = try self.registerItem(.{
            .id = "cubyz:glass",
            .display_name = "Glass",
            .placed_block_type = blocks.built_ins.glass,
        });
        self.built_ins.oak_fence = try self.registerItem(.{
            .id = "cubyz:oak_fence",
            .display_name = "Oak Fence",
            .placed_block_type = blocks.built_ins.oak_fence,
        });
        self.built_ins.torch = try self.registerItem(.{
            .id = "cubyz:torch",
            .display_name = "Torch",
            .placed_block_type = blocks.built_ins.torch,
        });
        self.built_ins.coal = try self.registerItem(.{
            .id = "cubyz:coal",
            .display_name = "Coal",
        });
        self.built_ins.iron_ingot = try self.registerItem(.{
            .id = "cubyz:iron_ingot",
            .display_name = "Iron Ingot",
            .material = .{ .mass_damage = 6.0, .hardness_damage = 6.5, .durability = 280, .swing_speed = 1.05 },
        });
        self.built_ins.gold_ingot = try self.registerItem(.{
            .id = "cubyz:gold_ingot",
            .display_name = "Gold Ingot",
            .material = .{ .mass_damage = 4.5, .hardness_damage = 5.0, .durability = 120, .swing_speed = 1.4 },
        });
        self.built_ins.stick = try self.registerItem(.{
            .id = "cubyz:stick",
            .display_name = "Wooden Stick",
            .material = .{ .mass_damage = 1.0, .hardness_damage = 1.0, .durability = 48, .swing_speed = 1.35 },
        });
        self.built_ins.spruce_log = try self.registerItem(.{
            .id = "cubyz:spruce_log",
            .display_name = "Spruce Log",
            .placed_block_type = blocks.built_ins.spruce_log,
            .material = .{ .mass_damage = 2.0, .hardness_damage = 1.5, .durability = 64, .swing_speed = 1.2 },
        });
        self.built_ins.birch_log = try self.registerItem(.{
            .id = "cubyz:birch_log",
            .display_name = "Birch Log",
            .placed_block_type = blocks.built_ins.birch_log,
            .material = .{ .mass_damage = 1.9, .hardness_damage = 1.5, .durability = 60, .swing_speed = 1.25 },
        });
        self.built_ins.pine_log = try self.registerItem(.{
            .id = "cubyz:pine_log",
            .display_name = "Pine Log",
            .placed_block_type = blocks.built_ins.pine_log,
            .material = .{ .mass_damage = 1.8, .hardness_damage = 1.4, .durability = 56, .swing_speed = 1.25 },
        });
        self.built_ins.dead_log = try self.registerItem(.{
            .id = "cubyz:dead_log",
            .display_name = "Dead Log",
            .placed_block_type = blocks.built_ins.dead_log,
            .material = .{ .mass_damage = 1.4, .hardness_damage = 1.2, .durability = 32, .swing_speed = 1.4 },
        });
        self.built_ins.scree_gravel = try self.registerItem(.{
            .id = "cubyz:scree_gravel",
            .display_name = "Alpine Scree",
            .placed_block_type = blocks.built_ins.scree_gravel,
        });
        self.built_ins.river_pebbles = try self.registerItem(.{
            .id = "cubyz:river_pebbles",
            .display_name = "River Pebbles",
            .placed_block_type = blocks.built_ins.river_pebbles,
        });
        self.built_ins.wild_berries = try self.registerItem(.{
            .id = "cubyz:wild_berries",
            .display_name = "Wild Berries",
            .max_stack_size = 32,
        });
        self.built_ins.firewood_twig = try self.registerItem(.{
            .id = "cubyz:firewood_twig",
            .display_name = "Dry Twig",
            .max_stack_size = 32,
        });
        self.built_ins.firewood_branch = try self.registerItem(.{
            .id = "cubyz:firewood_branch",
            .display_name = "Medium Branch",
            .max_stack_size = 16,
        });
        self.built_ins.firewood_log = try self.registerItem(.{
            .id = "cubyz:firewood_log",
            .display_name = "Thick Log",
            .max_stack_size = 8,
        });
        self.built_ins.river_stone = try self.registerItem(.{
            .id = "cubyz:river_stone",
            .display_name = "River Stone",
            .max_stack_size = 24,
        });
        self.built_ins.matches = try self.registerItem(.{
            .id = "cubyz:matches",
            .display_name = "Matches",
            .max_stack_size = 64,
        });
        self.built_ins.bow_drill = try self.registerItem(.{
            .id = "cubyz:bow_drill",
            .display_name = "Bow Drill",
            .max_stack_size = 1,
        });
        self.built_ins.trail_flag = try self.registerItem(.{
            .id = "cubyz:trail_flag",
            .display_name = "Trail Flag",
            .max_stack_size = 32,
        });
        self.built_ins.brass_compass = try self.registerItem(.{
            .id = "cubyz:brass_compass",
            .display_name = "Brass Compass",
            .max_stack_size = 1,
        });
        self.built_ins.plant_fiber = try self.registerItem(.{
            .id = "cubyz:plant_fiber",
            .display_name = "Plant Fiber",
            .max_stack_size = 64,
        });
        self.built_ins.raw_rabbit = try self.registerItem(.{
            .id = "cubyz:raw_rabbit",
            .display_name = "Raw Rabbit",
            .max_stack_size = 16,
        });
        self.built_ins.cooked_rabbit = try self.registerItem(.{
            .id = "cubyz:cooked_rabbit",
            .display_name = "Cooked Rabbit",
            .max_stack_size = 16,
        });
        self.built_ins.raw_trout = try self.registerItem(.{
            .id = "cubyz:raw_trout",
            .display_name = "Raw Brook Trout",
            .max_stack_size = 16,
        });
        self.built_ins.cooked_trout = try self.registerItem(.{
            .id = "cubyz:cooked_trout",
            .display_name = "Cooked Brook Trout",
            .max_stack_size = 16,
        });
        self.built_ins.charred_meat = try self.registerItem(.{
            .id = "cubyz:charred_meat",
            .display_name = "Charred Meat",
            .max_stack_size = 16,
        });
        self.built_ins.rabbit_snare = try self.registerItem(.{
            .id = "cubyz:rabbit_snare",
            .display_name = "Rabbit Snare",
            .max_stack_size = 8,
        });
        self.built_ins.fish_trap = try self.registerItem(.{
            .id = "cubyz:fish_trap",
            .display_name = "Wicker Fish Trap",
            .max_stack_size = 4,
        });
        self.built_ins.machete = try self.registerItem(.{
            .id = "cubyz:machete",
            .display_name = "Machete",
            .max_stack_size = 1,
        });
        self.built_ins.bark_cord = try self.registerItem(.{
            .id = "cubyz:bark_cord",
            .display_name = "Bark Cord",
            .max_stack_size = 16,
        });
    }
};

/// A fixed-slot container (36 slots for a player's 9-slot hotbar + 27-slot backpack, or a chest).
/// Owned inside `InventoryStore` shelves so pointers stay stable across new inventory allocations.
pub const Inventory = struct {
    id: InventoryId = 0,
    slots: []ItemStack = &.{},
    is_active: bool = false,

    /// Total number of `item_id` items across every slot in this inventory.
    /// Called by `RecipeBook.canCraft` and the recipe availability badges in `game_ui.zig`.
    pub fn countBaseItem(self: *const Inventory, item_id: ItemId) u32 {
        var total_count: u32 = 0;
        for (self.slots) |slot| {
            switch (slot.payload) {
                .base_item => |slot_item_id| {
                    if (slot_item_id == item_id) {
                        total_count += slot.count;
                    }
                },
                else => {},
            }
        }
        return total_count;
    }

    /// Single shared implementation for both `insertStack` (mutating) and `simulateInsertRemaining`
    /// (read-only dry run). Keeping them unified guarantees our space check can never disagree
    /// with the actual insert pass. Always tops up partial matching stacks before touching empty slots.
    fn insertStackImpl(
        comptime apply_mutation: bool,
        slots: if (apply_mutation) []ItemStack else []const ItemStack,
        registry: *const ItemRegistry,
        incoming: ItemStack,
    ) u16 {
        if (incoming.isEmpty()) {
            return 0;
        }
        const max_stack: u16 = registry.maxStackSize(incoming);
        if (max_stack == 0) {
            return incoming.count;
        }
        var remaining: u16 = incoming.count;

        for (slots) |*slot| {
            if (slot.canStackWith(incoming) and slot.count < max_stack) {
                const free_space: u16 = max_stack - slot.count;
                const insertable_count: u16 = @min(free_space, remaining);
                if (apply_mutation) {
                    slot.count += insertable_count;
                }
                remaining -= insertable_count;
                if (remaining == 0) {
                    return 0;
                }
            }
        }
        for (slots) |*slot| {
            if (slot.isEmpty()) {
                const insertable_count: u16 = @min(max_stack, remaining);
                if (apply_mutation) {
                    slot.* = .{ .payload = incoming.payload, .count = insertable_count };
                }
                remaining -= insertable_count;
                if (remaining == 0) {
                    return 0;
                }
            }
        }
        return remaining;
    }

    /// Dry-run version of `insertStack`: returns how many items from `incoming` would NOT fit.
    /// Called by `RecipeBook.craftOnce` (to verify output fits after consuming inputs) and by the pull on
    /// dug blocks (`physics.zig`), so that they don't orbit a full player forever.
    pub fn simulateInsertRemaining(
        self: *const Inventory,
        registry: *const ItemRegistry,
        incoming: ItemStack,
    ) u16 {
        return insertStackImpl(false, self.slots, registry, incoming);
    }

    /// Insert `incoming` into matching partial stacks first, then empty slots; returns whatever did not fit.
    /// Called when picking up dug blocks (`physics.zig`), crafting (`RecipeBook`),
    /// running `/give` (`world_sim.zig`), and populating the starter hotbar (`game_ui.zig`).
    pub fn insertStack(
        self: *Inventory,
        registry: *const ItemRegistry,
        incoming: ItemStack,
    ) u16 {
        return insertStackImpl(true, self.slots, registry, incoming);
    }

    /// The slot a hand sets a block down from while slot `held` is chosen: that one, if it holds blocks. With a tool or
    /// nothing in hand it is the one with `dug_last`, or else the first that holds blocks. Null where there is none and
    /// where another thing is in hand.
    pub fn slotToBuildFrom(
        self: *const Inventory,
        registry: *const ItemRegistry,
        held: usize,
        dug_last: ItemId,
    ) ?usize {
        const in_hand: ItemStack = self.slots[held];
        if (registry.blockOf(in_hand) != null) {
            return held;
        }
        if (!in_hand.isEmpty() and !registry.isTool(in_hand)) {
            return null;
        }
        var first: ?usize = null;
        for (self.slots, 0..) |slot, index| {
            if (registry.blockOf(slot) == null) {
                continue;
            }
            if (slot.payload.base_item == dug_last) {
                return index;
            }
            first = first orelse index;
        }
        return first;
    }

    /// Uses up one of the things in slot `index`.
    pub fn takeOne(self: *Inventory, index: usize) void {
        const slot: *ItemStack = &self.slots[index];
        slot.count -|= 1;
        if (slot.count == 0) {
            slot.* = .empty;
        }
    }

    /// Pull up to `requested` items of `item_id` out of this inventory across however many slots it takes.
    /// Returns the actual count removed. Called by `RecipeBook.craftOnce` when spending ingredients.
    pub fn removeBaseItem(self: *Inventory, item_id: ItemId, requested: u16) u16 {
        var remaining: u16 = requested;
        for (self.slots) |*slot| {
            if (remaining == 0) {
                break;
            }
            switch (slot.payload) {
                .base_item => |slot_item_id| {
                    if (slot_item_id == item_id) {
                        const taken_count: u16 = @min(slot.count, remaining);
                        slot.count -= taken_count;
                        remaining -= taken_count;
                        if (slot.count == 0) {
                            slot.payload = .empty;
                        }
                    }
                },
                else => {},
            }
        }
        return requested - remaining;
    }
};

/// One required item and quantity inside a shapeless `Recipe`.
pub const RecipeIngredient = struct {
    item_id: ItemId,
    count: u16,
};

/// Shapeless crafting recipe mapping up to 4 deduplicated inputs to one output stack.
pub const Recipe = struct {
    ingredient_count: u8,
    ingredients: [4]RecipeIngredient,
    output: ItemStack,
};

/// Explicit crafting recipe table owned by `AssetStore` (`cubyz.zig`) and queried by `game_ui.zig`.
pub const RecipeBook = struct {
    allocator: Allocator,
    recipes: ArrayList(Recipe) = .empty,

    /// Create an empty recipe book; call `registerBuiltInRecipes` or use `initDefault` to populate it.
    pub fn init(allocator: Allocator) RecipeBook {
        return .{ .allocator = allocator };
    }

    /// Convenience constructor called by `AssetStore.initDefault` (`cubyz.zig`).
    pub fn initDefault(allocator: Allocator, item_registry: *const ItemRegistry) Allocator.Error!RecipeBook {
        var book: RecipeBook = .init(allocator);
        errdefer book.deinit();
        try book.registerBuiltInRecipes(item_registry);
        return book;
    }

    /// Free the recipe list. Called by `AssetStore.deinit`.
    pub fn deinit(self: *RecipeBook) void {
        self.recipes.deinit(self.allocator);
    }

    /// Add one shapeless recipe. Duplicate `item_id` entries in `ingredients` are automatically
    /// summed together so `canCraft` never checks each duplicate against the same inventory items twice.
    pub fn addRecipe(
        self: *RecipeBook,
        ingredients: []const RecipeIngredient,
        output: ItemStack,
    ) Allocator.Error!void {
        var stored_ingredients: [4]RecipeIngredient = @splat(.{ .item_id = 0, .count = 0 });
        var stored_count: usize = 0;
        for (ingredients) |incoming_ingredient| {
            // Merge duplicate item_ids so `canCraft` never under-checks summed requirements.
            var merged: bool = false;
            var existing_index: usize = 0;
            while (existing_index < stored_count) : (existing_index += 1) {
                if (stored_ingredients[existing_index].item_id == incoming_ingredient.item_id) {
                    stored_ingredients[existing_index].count +|= incoming_ingredient.count;
                    merged = true;
                    break;
                }
            }
            if (!merged and stored_count < stored_ingredients.len) {
                stored_ingredients[stored_count] = incoming_ingredient;
                stored_count += 1;
            }
        }
        try self.recipes.append(self.allocator, .{
            .ingredient_count = @intCast(stored_count),
            .ingredients = stored_ingredients,
            .output = output,
        });
    }

    /// Register Cubyz's starter survival and backcountry firecraft recipes.
    pub fn registerBuiltInRecipes(self: *RecipeBook, item_registry: *const ItemRegistry) Allocator.Error!void {
        const built_in_items: BuiltInItems = item_registry.built_ins;
        try self.addRecipe(
            &.{.{ .item_id = built_in_items.oak_log, .count = 1 }},
            .fromBaseItem(built_in_items.oak_planks, 4),
        );
        try self.addRecipe(
            &.{.{ .item_id = built_in_items.oak_planks, .count = 2 }},
            .fromBaseItem(built_in_items.stick, 4),
        );
        try self.addRecipe(
            &.{
                .{ .item_id = built_in_items.stick, .count = 1 },
                .{ .item_id = built_in_items.coal, .count = 1 },
            },
            .fromBaseItem(built_in_items.torch, 4),
        );
        try self.addRecipe(
            &.{
                .{ .item_id = built_in_items.oak_planks, .count = 4 },
                .{ .item_id = built_in_items.stick, .count = 2 },
            },
            .fromBaseItem(built_in_items.oak_fence, 3),
        );
        try self.addRecipe(
            &.{.{ .item_id = built_in_items.spruce_log, .count = 1 }},
            .fromBaseItem(built_in_items.oak_planks, 4),
        );
        try self.addRecipe(
            &.{.{ .item_id = built_in_items.birch_log, .count = 1 }},
            .fromBaseItem(built_in_items.oak_planks, 4),
        );
        try self.addRecipe(
            &.{.{ .item_id = built_in_items.pine_log, .count = 1 }},
            .fromBaseItem(built_in_items.oak_planks, 4),
        );
        // Backcountry firecraft & wayfinding recipes.
        try self.addRecipe(
            &.{.{ .item_id = built_in_items.birch_log, .count = 1 }},
            .fromBaseItem(built_in_items.plant_fiber, 4),
        );
        try self.addRecipe(
            &.{.{ .item_id = built_in_items.spruce_log, .count = 1 }},
            .fromBaseItem(built_in_items.firewood_branch, 3),
        );
        try self.addRecipe(
            &.{.{ .item_id = built_in_items.oak_log, .count = 1 }},
            .fromBaseItem(built_in_items.firewood_branch, 3),
        );
        try self.addRecipe(
            &.{.{ .item_id = built_in_items.pine_log, .count = 1 }},
            .fromBaseItem(built_in_items.firewood_branch, 3),
        );
        try self.addRecipe(
            &.{.{ .item_id = built_in_items.dead_log, .count = 1 }},
            .fromBaseItem(built_in_items.firewood_branch, 3),
        );
        try self.addRecipe(
            &.{.{ .item_id = built_in_items.firewood_branch, .count = 1 }},
            .fromBaseItem(built_in_items.firewood_twig, 3),
        );
        try self.addRecipe(
            &.{
                .{ .item_id = built_in_items.firewood_twig, .count = 2 },
                .{ .item_id = built_in_items.plant_fiber, .count = 1 },
                .{ .item_id = built_in_items.firewood_branch, .count = 1 },
            },
            .fromBaseItem(built_in_items.bow_drill, 1),
        );
        try self.addRecipe(
            &.{.{ .item_id = built_in_items.plant_fiber, .count = 1 }},
            .fromBaseItem(built_in_items.trail_flag, 8),
        );
        try self.addRecipe(
            &.{.{ .item_id = built_in_items.river_pebbles, .count = 1 }},
            .fromBaseItem(built_in_items.river_stone, 3),
        );
        // Rabbit snares are crafted in place by piling 2 twigs + 1 bark cord on the ground (`rabbits.zig`),
        // never pre-crafted in the inventory.
        try self.addRecipe(
            &.{
                .{ .item_id = built_in_items.firewood_twig, .count = 4 },
                .{ .item_id = built_in_items.river_stone, .count = 2 },
            },
            .fromBaseItem(built_in_items.fish_trap, 1),
        );
        try self.addRecipe(
            &.{
                .{ .item_id = built_in_items.firewood_branch, .count = 2 },
                .{ .item_id = built_in_items.river_stone, .count = 2 },
            },
            .fromBaseItem(built_in_items.fish_trap, 1),
        );
    }

    /// Check whether `inventory` holds enough of every ingredient for `recipe_index`.
    /// Called by the Crafting Recipes UI (`game_ui.zig`) to enable/disable craft buttons and by `craftOnce`.
    pub fn canCraft(
        self: *const RecipeBook,
        recipe_index: usize,
        inventory: *const Inventory,
    ) bool {
        if (recipe_index >= self.recipes.items.len) {
            return false;
        }
        const recipe: Recipe = self.recipes.items[recipe_index];
        var ingredient_index: usize = 0;
        while (ingredient_index < recipe.ingredient_count) : (ingredient_index += 1) {
            const required_ingredient: RecipeIngredient = recipe.ingredients[ingredient_index];
            if (inventory.countBaseItem(required_ingredient.item_id) < required_ingredient.count) {
                return false;
            }
        }
        return true;
    }

    /// Spend ingredients and drop the crafted output into `inventory`; returns true if it succeeded.
    /// Called when the player clicks Craft in `game_ui.zig`. We remove inputs before checking output
    /// space (and roll them back if the output still cannot fit) so crafting still works when your
    /// bag is completely full and consuming the last ingredient frees up a slot.
    pub fn craftOnce(
        self: *const RecipeBook,
        recipe_index: usize,
        item_registry: *const ItemRegistry,
        inventory: *Inventory,
    ) bool {
        if (!self.canCraft(recipe_index, inventory)) {
            return false;
        }
        const recipe: Recipe = self.recipes.items[recipe_index];
        var ingredient_index: usize = 0;
        while (ingredient_index < recipe.ingredient_count) : (ingredient_index += 1) {
            const required_ingredient: RecipeIngredient = recipe.ingredients[ingredient_index];
            _ = inventory.removeBaseItem(required_ingredient.item_id, required_ingredient.count);
        }
        const leftover_after_consume: u16 = inventory.simulateInsertRemaining(item_registry, recipe.output);
        if (leftover_after_consume != 0) {
            // Roll back consumed ingredients cleanly if output still cannot fit.
            var restore_index: usize = 0;
            while (restore_index < recipe.ingredient_count) : (restore_index += 1) {
                const restored: RecipeIngredient = recipe.ingredients[restore_index];
                _ = inventory.insertStack(item_registry, .fromBaseItem(restored.item_id, restored.count));
            }
            return false;
        }
        _ = inventory.insertStack(item_registry, recipe.output);
        return true;
    }
};

/// Pointer-stable inventory pool backed by fixed 32-entry heap shelves, owned by `ServerWorld`.
/// Because shelves never relocate when new ones are appended, `*Inventory` pointers handed to UI
/// or gameplay code remain valid even if another player joins mid-frame. Works identically on
/// WebAssembly and native desktop with zero virtual-address-space reservation.
pub const InventoryStore = struct {
    pub const shelf_capacity: usize = 32;
    pub const Shelf = [shelf_capacity]Inventory;

    allocator: Allocator,
    shelves: ArrayList(*Shelf) = .empty,
    len: usize = 0,
    free_ids: ArrayList(InventoryId) = .empty,

    /// Create an empty inventory pool (owned by `ServerWorld.init` in `world_sim.zig`).
    pub fn init(allocator: Allocator) InventoryStore {
        return .{ .allocator = allocator };
    }

    /// Translate a flat inventory ID into its stable shelf slot pointer.
    fn slotPtr(self: *InventoryStore, inventory_index: usize) *Inventory {
        return &self.shelves.items[inventory_index / shelf_capacity][inventory_index % shelf_capacity];
    }

    /// Free every live inventory's slot slice, every shelf, and the reuse freelist.
    pub fn deinit(self: *InventoryStore) void {
        var inventory_index: usize = 0;
        while (inventory_index < self.len) : (inventory_index += 1) {
            const inventory: *Inventory = self.slotPtr(inventory_index);
            if (inventory.slots.len > 0) {
                self.allocator.free(inventory.slots);
                inventory.slots = &.{};
            }
        }
        for (self.shelves.items) |shelf| {
            self.allocator.destroy(shelf);
        }
        self.shelves.deinit(self.allocator);
        self.free_ids.deinit(self.allocator);
    }

    /// Allocate a fresh `slot_count`-slot inventory, recycling a freed ID when one is available.
    /// Called by `ServerWorld.addPlayer` (`world_sim.zig`) when a player joins. Notice we pre-reserve
    /// `free_ids` capacity right here so `destroyInventory` can never fail on OOM inside an `errdefer`.
    pub fn createInventory(self: *InventoryStore, slot_count: usize) Allocator.Error!InventoryId {
        const slots: []ItemStack = try self.allocator.alloc(ItemStack, slot_count);
        @memset(slots, ItemStack.empty);
        errdefer self.allocator.free(slots);

        if (self.free_ids.items.len > 0) {
            const reused_id: InventoryId = self.free_ids.pop().?;
            const slot_ptr: *Inventory = self.slotPtr(reused_id);
            slot_ptr.* = .{ .id = reused_id, .slots = slots, .is_active = true };
            return reused_id;
        }

        const capacity: usize = self.shelves.items.len * shelf_capacity;
        if (self.len == capacity) {
            const new_shelf: *Shelf = try self.allocator.create(Shelf);
            errdefer self.allocator.destroy(new_shelf);
            @memset(new_shelf, Inventory{});
            try self.shelves.append(self.allocator, new_shelf);
        }
        try self.free_ids.ensureTotalCapacity(self.allocator, self.len + 1);

        const new_id: InventoryId = @intCast(self.len);
        const slot_ptr: *Inventory = self.slotPtr(self.len);
        self.len += 1;
        slot_ptr.* = .{ .id = new_id, .slots = slots, .is_active = true };
        return new_id;
    }

    /// Look up an active inventory by ID, returning null if out of bounds or already destroyed.
    /// Called every frame by `cubyz.zig` and `game_ui.zig` to read/render the player's hotbar and bag.
    pub fn get(self: *InventoryStore, inventory_id: InventoryId) ?*Inventory {
        if (inventory_id >= self.len) {
            return null;
        }
        const inventory: *Inventory = self.slotPtr(inventory_id);
        if (!inventory.is_active) {
            return null;
        }
        return inventory;
    }

    /// Free an inventory's slots and push its ID onto the freelist for reuse.
    /// Infallible by design (capacity was reserved in `createInventory`) so `ServerWorld.addPlayer`
    /// and `ServerWorld.removePlayer` can call it cleanly during cleanup and disconnects.
    pub fn destroyInventory(self: *InventoryStore, inventory_id: InventoryId) void {
        const inventory: *Inventory = self.get(inventory_id) orelse return;
        self.allocator.free(inventory.slots);
        inventory.slots = &.{};
        inventory.is_active = false;
        self.free_ids.appendAssumeCapacity(inventory_id);
    }
};

/// Server-side record of a dropped item in world space, including a quaternion orientation
/// for smooth rigid-body tumbling when synchronized with `zimrphysics`.
pub const ItemDrop = struct {
    id: u32,
    stack: ItemStack,
    position: [3]f64,
    velocity: [3]f32 = .{ 0, 0, 0 },
    orientation_quat: [4]f32 = .{ 0, 0, 0, 1 },
    age_seconds: f32 = 0.0,
    despawn_seconds: f32 = 300.0,
};

/// Explicit pool of active server-side item drops owned by `ServerWorld` (`world_sim.zig`).
pub const ItemDropPool = struct {
    allocator: Allocator,
    drops: ArrayList(ItemDrop) = .empty,
    next_id: u32 = 1,

    /// Create an empty drop pool inside `ServerWorld.init`.
    pub fn init(allocator: Allocator) ItemDropPool {
        return .{ .allocator = allocator };
    }

    /// Release the drop list on world teardown.
    pub fn deinit(self: *ItemDropPool) void {
        self.drops.deinit(self.allocator);
    }

    /// Spawn a new world drop with a monotonic ID and initial throw velocity.
    pub fn spawn(
        self: *ItemDropPool,
        stack: ItemStack,
        position: [3]f64,
        initial_velocity: [3]f32,
    ) Allocator.Error!u32 {
        const assigned_id: u32 = self.next_id;
        self.next_id += 1;
        try self.drops.append(self.allocator, .{
            .id = assigned_id,
            .stack = stack,
            .position = position,
            .velocity = initial_velocity,
        });
        return assigned_id;
    }

    /// Age all active drops by `delta_seconds` and swap-remove any past `despawn_seconds`.
    /// Called on every 20 Hz simulation tick by `ServerWorld.tickSimulation` (`world_sim.zig`).
    pub fn tickAges(self: *ItemDropPool, delta_seconds: f32) usize {
        var despawned_count: usize = 0;
        var drop_index: usize = 0;
        while (drop_index < self.drops.items.len) {
            self.drops.items[drop_index].age_seconds += delta_seconds;
            const is_expired: bool =
                self.drops.items[drop_index].age_seconds >= self.drops.items[drop_index].despawn_seconds;
            if (is_expired) {
                _ = self.drops.swapRemove(drop_index);
                despawned_count += 1;
            } else {
                drop_index += 1;
            }
        }
        return despawned_count;
    }
};

/// Extra per-block data that does not fit inside a 32-bit `voxel.Block` (sign text, chest inventory links).
pub const BlockEntityData = union(enum) {
    sign: struct {
        text: [128]u8 = @splat(0),
        text_len: u8 = 0,
    },
    chest: struct {
        inventory_id: InventoryId,
    },
};

/// Sparse map from `[3]i32` world block coordinates to attached `BlockEntityData`.
/// Owned by `ServerWorld` (`world_sim.zig`), populated by the spawn showcase and sign editor
/// (`cubyz.zig`), cleaned up automatically when blocks are broken in `ServerWorld.setBlock`,
/// and read by `renderer.zig` / `entities_fx.zig` to draw 3D wooden signposts.
pub const BlockEntityStore = struct {
    allocator: Allocator,
    entities: std.hash_map.Auto([3]i32, BlockEntityData) = .empty,

    /// Create an empty block-entity store inside `ServerWorld.init`.
    pub fn init(allocator: Allocator) BlockEntityStore {
        return .{ .allocator = allocator };
    }

    /// Release the underlying hash map on world teardown.
    pub fn deinit(self: *BlockEntityStore) void {
        self.entities.deinit(self.allocator);
    }

    /// Detach and delete any block entity at `world_pos`; returns true if one existed.
    /// Called by `ServerWorld.setBlock` (`world_sim.zig`) whenever a block is broken or replaced
    /// so orphaned signs never float in mid-air after mining the block beneath them.
    pub fn remove(self: *BlockEntityStore, world_pos: [3]i32) bool {
        return self.entities.remove(world_pos);
    }

    /// Store or overwrite sign text at `world_pos` (clamped cleanly to 128 bytes).
    /// Called by `ClientApp.buildSpawnShowcase` and `ClientApp.saveSignFromEditor` in `cubyz.zig`.
    pub fn putSign(
        self: *BlockEntityStore,
        world_pos: [3]i32,
        text: []const u8,
    ) Allocator.Error!void {
        var entry: BlockEntityData = .{ .sign = .{} };
        const clamped_len: usize = @min(text.len, entry.sign.text.len);
        @memcpy(entry.sign.text[0..clamped_len], text[0..clamped_len]);
        entry.sign.text_len = @intCast(clamped_len);
        try self.entities.put(self.allocator, world_pos, entry);
    }

    /// Look up the block entity attached at `world_pos`, if any.
    pub fn get(self: *const BlockEntityStore, world_pos: [3]i32) ?BlockEntityData {
        return self.entities.get(world_pos);
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "a hand builds with the blocks it holds, and a tool with what was dug last" {
    var block_reg: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer block_reg.deinit();
    var item_reg: ItemRegistry = try .initDefault(testing_allocator, &block_reg);
    defer item_reg.deinit();
    const built_ins: *const BuiltInItems = &item_reg.built_ins;
    var slots: [6]ItemStack = .{
        .fromBaseItem(built_ins.machete, 1),
        .fromBaseItem(built_ins.matches, 3),
        .empty,
        .fromBaseItem(built_ins.stone, 1),
        .fromBaseItem(built_ins.dirt, 2),
        .fromTool(item_reg.forgeTool(1, built_ins.iron_ingot, built_ins.stick, built_ins.stick)),
    };
    const pack: Inventory = .{ .slots = &slots };

    // Blocks in hand are the ones to build with, whatever was dug.
    try expectEqual(3, pack.slotToBuildFrom(&item_reg, 3, built_ins.dirt));
    try expectEqual(4, pack.slotToBuildFrom(&item_reg, 4, built_ins.stone));
    // A tool, or an empty hand, takes what was dug last out of the pack, or else the first blocks there.
    for ([_]usize{ 0, 2, 5 }) |held| {
        try expectEqual(4, pack.slotToBuildFrom(&item_reg, held, built_ins.dirt));
        try expectEqual(3, pack.slotToBuildFrom(&item_reg, held, built_ins.oak_log));
    }
    // Nobody builds with a match in hand.
    try expectEqual(null, pack.slotToBuildFrom(&item_reg, 1, built_ins.dirt));

    // Every block set down is one less in the pack, down to the last one.
    var inventory: Inventory = pack;
    for ([_]usize{ 4, 4, 3 }) |expected| {
        const slot: usize = inventory.slotToBuildFrom(&item_reg, 0, built_ins.dirt).?;
        try expectEqual(expected, slot);
        inventory.takeOne(slot);
    }
    try expect(slots[3].isEmpty() and slots[4].isEmpty());
    try expectEqual(null, inventory.slotToBuildFrom(&item_reg, 0, built_ins.dirt));
}

test "InventoryStore: SegmentedList pointer stability, stack splitting, and recipe crafting" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    try block_reg.registerBuiltInBlocks();

    var item_reg: ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    try item_reg.registerBuiltInItems(&block_reg);

    var recipes: RecipeBook = .init(testing_allocator);
    defer recipes.deinit();
    try recipes.registerBuiltInRecipes(&item_reg);

    var store: InventoryStore = .init(testing_allocator);
    defer store.deinit();

    const player_inv_id: InventoryId = try store.createInventory(32);
    const first_ptr: *Inventory = store.get(player_inv_id).?;

    // Grow across multiple SegmentedList shelves (>32 inventories) and verify first_ptr never moves!
    var extra: usize = 0;
    while (extra < 40) : (extra += 1) {
        _ = try store.createInventory(8);
    }
    try expectEqual(first_ptr, store.get(player_inv_id).?);

    // Insert 2 oak logs, split stack, and craft 4 oak planks (recipe 0).
    const leftover: u16 = first_ptr.insertStack(&item_reg, .fromBaseItem(item_reg.built_ins.oak_log, 3));
    try expectEqual(@as(u16, 0), leftover);
    const half: ItemStack = first_ptr.slots[0].splitHalf();
    try expectEqual(@as(u16, 2), half.count);
    try expectEqual(@as(u16, 1), first_ptr.slots[0].count);

    try expect(recipes.canCraft(0, first_ptr));
    try expect(recipes.craftOnce(0, &item_reg, first_ptr));
    try expectEqual(@as(u32, 0), first_ptr.countBaseItem(item_reg.built_ins.oak_log));
    try expectEqual(@as(u32, 4), first_ptr.countBaseItem(item_reg.built_ins.oak_planks));

    // Forge an iron/stick procedural pickaxe and verify damage & durability wear.
    const tool: ProceduralTool = item_reg.forgeTool(
        0xCAFE,
        item_reg.built_ins.iron_ingot,
        item_reg.built_ins.stick,
        item_reg.built_ins.oak_planks,
    );
    var forged: ProceduralTool = tool;
    const stone_spec: voxel.BlockSpec = block_reg.blockSpec(block_reg.built_ins.stone);
    try expect(forged.blockDamageAgainst(stone_spec) > 4.0);
    try expect(!forged.consumeDurability(1));
    try expect(forged.consumeDurability(forged.max_durability));
    try expectEqual(@as(u32, 0), forged.durability);
}
