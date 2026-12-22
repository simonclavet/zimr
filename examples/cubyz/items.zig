//! Cubyz Items, Procedural Tools, Recipes, Inventories & Item Drops (examples/cubyz/items.zig)
//!
//! Adapted from PixelGuys/Cubyz (`items.zig`, `items/recipes.zig`, `Inventory.zig`, `itemdrop.zig`,
//! `block_entity.zig`, and `proceduralItem/**`), licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).
//!
//! Key zero-dependency / WebAssembly improvement:
//!   - Upstream `Inventory.zig:165` relied on `VirtualList` (OS `VirtualAlloc`/`mmap` reserving 4+ GiB
//!     virtual address space - impossible on wasm32). Here `InventoryStore` uses a fixed-shelf pool
//!     (`ArrayList(*[32]Inventory)`), which is 100% pure Zig, pointer-stable, zero-VA-reserve, and
//!     identical on Web and native.
//!   - Zero module-level mutable globals: every registry, inventory, item drop, and block entity lives
//!     inside explicit structs owned by `AssetStore` or `ServerWorld`.

const std = @import("std");
const zm = @import("zm");
const _f32 = zm._f32;
const trunci = zm.trunci;
const voxel = @import("voxel.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const StringHashMapUnmanaged = std.StringHashMapUnmanaged;
const AutoHashMapUnmanaged = std.AutoHashMapUnmanaged;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

pub const ItemId = u16;
pub const InventoryId = u32;

/// Material properties of a craftable tool component (stone, wood, copper, iron, gold, diamond).
pub const ToolMaterialStats = struct {
    mass_damage: f32 = 1.0,
    hardness_damage: f32 = 1.0,
    durability: u32 = 64,
    swing_speed: f32 = 1.0,
    texture_roughness: f32 = 1.0,
};

/// Static definition of one base item in `ItemRegistry`.
pub const BaseItemSpec = struct {
    id: []const u8,
    display_name: []const u8,
    max_stack_size: u16 = 64,
    /// Optional block placed when using this item in the world.
    placed_block_type: ?u16 = null,
    /// Optional material properties when used in the procedural tool workbench.
    material: ?ToolMaterialStats = null,
};

/// Procedural tool forged on the 5x5 crafting grid from head, binding, and handle materials.
pub const ProceduralTool = struct {
    seed: u32,
    head_item_id: ItemId,
    handle_item_id: ItemId,
    binding_item_id: ItemId,
    damage: f32,
    swing_speed: f32,
    max_durability: u32,
    durability: u32,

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

    pub fn blockDamageAgainst(self: ProceduralTool, block_spec: voxel.BlockSpec) f32 {
        const effective_damage: f32 = self.damage - block_spec.block_resistance;
        return @max(0.0, effective_damage);
    }

    /// Spend durability points; returns true if the tool broke (reached zero durability).
    pub fn consumeDurability(self: *ProceduralTool, cost: u32) bool {
        if (cost >= self.durability) {
            self.durability = 0;
            return true;
        }
        self.durability -= cost;
        return false;
    }
};

/// One item slot payload: empty, a stackable base item, or a unique procedural tool.
pub const ItemPayload = union(enum) {
    empty: void,
    base_item: ItemId,
    procedural_tool: ProceduralTool,
};

/// An item slot holding a payload and stack quantity (0 when empty).
pub const ItemStack = struct {
    payload: ItemPayload = .empty,
    count: u16 = 0,

    pub const empty: ItemStack = .{ .payload = .empty, .count = 0 };

    pub fn fromBaseItem(item_id: ItemId, count: u16) ItemStack {
        if (count == 0) {
            return ItemStack.empty;
        }
        return .{ .payload = .{ .base_item = item_id }, .count = count };
    }

    pub fn fromTool(tool: ProceduralTool) ItemStack {
        return .{ .payload = .{ .procedural_tool = tool }, .count = 1 };
    }

    pub fn isEmpty(self: ItemStack) bool {
        return self.count == 0 or self.payload == .empty;
    }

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

    /// Split off half (rounded up) of this stack into a returned stack.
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

/// Canonical item IDs populated by `ItemRegistry.registerBuiltInItems`.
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
};

/// Explicit owner of all registered item specifications (zero globals).
pub const ItemRegistry = struct {
    allocator: Allocator,
    specs: ArrayList(BaseItemSpec) = .empty,
    owned_strings: ArrayList([]u8) = .empty,
    name_to_id: StringHashMapUnmanaged(ItemId) = .empty,
    built_ins: BuiltInItems = .{},

    pub fn init(allocator: Allocator) ItemRegistry {
        return .{ .allocator = allocator };
    }

    pub fn initDefault(allocator: Allocator, blocks: *const voxel.BlockRegistry) Allocator.Error!ItemRegistry {
        var registry: ItemRegistry = .init(allocator);
        errdefer registry.deinit();
        try registry.registerBuiltInItems(blocks);
        return registry;
    }

    pub fn deinit(self: *ItemRegistry) void {
        for (self.owned_strings.items) |str| {
            self.allocator.free(str);
        }
        self.owned_strings.deinit(self.allocator);
        self.specs.deinit(self.allocator);
        self.name_to_id.deinit(self.allocator);
    }

    pub fn registerItem(self: *ItemRegistry, spec: BaseItemSpec) Allocator.Error!ItemId {
        if (self.name_to_id.get(spec.id)) |existing| {
            return existing;
        }
        const item_id: ItemId = @intCast(self.specs.items.len);
        const owned_id: []u8 = try self.allocator.dupe(u8, spec.id);
        errdefer self.allocator.free(owned_id);
        try self.owned_strings.append(self.allocator, owned_id);

        const owned_name: []u8 = try self.allocator.dupe(u8, spec.display_name);
        errdefer self.allocator.free(owned_name);
        try self.owned_strings.append(self.allocator, owned_name);

        var stored: BaseItemSpec = spec;
        stored.id = owned_id;
        stored.display_name = owned_name;
        try self.specs.append(self.allocator, stored);
        try self.name_to_id.put(self.allocator, owned_id, item_id);
        return item_id;
    }

    pub fn findByName(self: *const ItemRegistry, id_text: []const u8) ?ItemId {
        return self.name_to_id.get(id_text);
    }

    pub fn specOf(self: *const ItemRegistry, item_id: ItemId) BaseItemSpec {
        if (item_id >= self.specs.items.len) {
            return .{ .id = "cubyz:unknown", .display_name = "Unknown" };
        }
        return self.specs.items[item_id];
    }

    pub fn maxStackSize(self: *const ItemRegistry, stack: ItemStack) u16 {
        return switch (stack.payload) {
            .empty => 0,
            .base_item => |id| self.specOf(id).max_stack_size,
            .procedural_tool => 1,
        };
    }

    pub fn materialStats(self: *const ItemRegistry, item_id: ItemId) ToolMaterialStats {
        return self.specOf(item_id).material orelse .{};
    }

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
    }
};

/// A fixed-slot container (player hotbar+backpack, chest, workbench).
pub const Inventory = struct {
    id: InventoryId = 0,
    slots: []ItemStack = &.{},
    is_active: bool = false,

    pub fn countBaseItem(self: *const Inventory, item_id: ItemId) u32 {
        var total: u32 = 0;
        for (self.slots) |slot| {
            switch (slot.payload) {
                .base_item => |id| {
                    if (id == item_id) {
                        total += slot.count;
                    }
                },
                else => {},
            }
        }
        return total;
    }

    pub fn simulateInsertRemaining(
        self: *const Inventory,
        registry: *const ItemRegistry,
        incoming: ItemStack,
    ) u16 {
        if (incoming.isEmpty()) {
            return 0;
        }
        const max_stack: u16 = registry.maxStackSize(incoming);
        var remaining: u16 = incoming.count;

        for (self.slots) |slot| {
            if (slot.canStackWith(incoming) and slot.count < max_stack) {
                const space: u16 = max_stack - slot.count;
                const fit: u16 = @min(space, remaining);
                remaining -= fit;
                if (remaining == 0) {
                    return 0;
                }
            }
        }
        for (self.slots) |slot| {
            if (slot.isEmpty()) {
                const fit: u16 = @min(max_stack, remaining);
                remaining -= fit;
                if (remaining == 0) {
                    return 0;
                }
            }
        }
        return remaining;
    }

    /// Insert `incoming` into matching partial stacks first, then empty slots. Returns leftover count.
    pub fn insertStack(
        self: *Inventory,
        registry: *const ItemRegistry,
        incoming: ItemStack,
    ) u16 {
        if (incoming.isEmpty()) {
            return 0;
        }
        const max_stack: u16 = registry.maxStackSize(incoming);
        var remaining: u16 = incoming.count;

        for (self.slots) |*slot| {
            if (slot.canStackWith(incoming) and slot.count < max_stack) {
                const space: u16 = max_stack - slot.count;
                const moved: u16 = @min(space, remaining);
                slot.count += moved;
                remaining -= moved;
                if (remaining == 0) {
                    return 0;
                }
            }
        }
        for (self.slots) |*slot| {
            if (slot.isEmpty()) {
                const moved: u16 = @min(max_stack, remaining);
                slot.* = .{ .payload = incoming.payload, .count = moved };
                remaining -= moved;
                if (remaining == 0) {
                    return 0;
                }
            }
        }
        return remaining;
    }

    /// Remove up to `requested` items of `item_id` across slots. Returns the count actually removed.
    pub fn removeBaseItem(self: *Inventory, item_id: ItemId, requested: u16) u16 {
        var remaining: u16 = requested;
        for (self.slots) |*slot| {
            if (remaining == 0) {
                break;
            }
            switch (slot.payload) {
                .base_item => |id| {
                    if (id == item_id) {
                        const taken: u16 = @min(slot.count, remaining);
                        slot.count -= taken;
                        remaining -= taken;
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

/// One shapeless crafting recipe ingredient.
pub const RecipeIngredient = struct {
    item_id: ItemId,
    count: u16,
};

/// Shapeless crafting recipe mapping up to 4 inputs to one output stack.
pub const Recipe = struct {
    ingredient_count: u8,
    ingredients: [4]RecipeIngredient,
    output: ItemStack,
};

/// Explicit crafting recipe table (zero globals).
pub const RecipeBook = struct {
    allocator: Allocator,
    recipes: ArrayList(Recipe) = .empty,

    pub fn init(allocator: Allocator) RecipeBook {
        return .{ .allocator = allocator };
    }

    pub fn initDefault(allocator: Allocator, item_registry: *const ItemRegistry) Allocator.Error!RecipeBook {
        var book: RecipeBook = .init(allocator);
        errdefer book.deinit();
        try book.registerBuiltInRecipes(item_registry);
        return book;
    }

    pub fn deinit(self: *RecipeBook) void {
        self.recipes.deinit(self.allocator);
    }

    pub fn addRecipe(
        self: *RecipeBook,
        ingredients: []const RecipeIngredient,
        output: ItemStack,
    ) Allocator.Error!void {
        var stored_ingredients: [4]RecipeIngredient = @splat(.{ .item_id = 0, .count = 0 });
        const kept_count: usize = @min(ingredients.len, stored_ingredients.len);
        var idx: usize = 0;
        while (idx < kept_count) : (idx += 1) {
            stored_ingredients[idx] = ingredients[idx];
        }
        try self.recipes.append(self.allocator, .{
            .ingredient_count = @intCast(kept_count),
            .ingredients = stored_ingredients,
            .output = output,
        });
    }

    pub fn registerBuiltInRecipes(self: *RecipeBook, item_registry: *const ItemRegistry) Allocator.Error!void {
        const b: BuiltInItems = item_registry.built_ins;
        try self.addRecipe(&.{.{ .item_id = b.oak_log, .count = 1 }}, .fromBaseItem(b.oak_planks, 4));
        try self.addRecipe(&.{.{ .item_id = b.oak_planks, .count = 2 }}, .fromBaseItem(b.stick, 4));
        try self.addRecipe(
            &.{ .{ .item_id = b.stick, .count = 1 }, .{ .item_id = b.coal, .count = 1 } },
            .fromBaseItem(b.torch, 4),
        );
        try self.addRecipe(
            &.{ .{ .item_id = b.oak_planks, .count = 4 }, .{ .item_id = b.stick, .count = 2 } },
            .fromBaseItem(b.oak_fence, 3),
        );
    }

    pub fn canCraft(
        self: *const RecipeBook,
        recipe_index: usize,
        inventory: *const Inventory,
    ) bool {
        if (recipe_index >= self.recipes.items.len) {
            return false;
        }
        const recipe: Recipe = self.recipes.items[recipe_index];
        var i: usize = 0;
        while (i < recipe.ingredient_count) : (i += 1) {
            const req: RecipeIngredient = recipe.ingredients[i];
            if (inventory.countBaseItem(req.item_id) < req.count) {
                return false;
            }
        }
        return true;
    }

    /// Consume ingredients and insert the crafted output into `inventory`. Returns true if crafted.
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
        const leftover_check: u16 = inventory.simulateInsertRemaining(item_registry, recipe.output);
        if (leftover_check != 0) {
            return false;
        }
        var i: usize = 0;
        while (i < recipe.ingredient_count) : (i += 1) {
            const req: RecipeIngredient = recipe.ingredients[i];
            _ = inventory.removeBaseItem(req.item_id, req.count);
        }
        _ = inventory.insertStack(item_registry, recipe.output);
        return true;
    }
};

/// Pointer-stable inventory table backed by fixed 32-entry heap shelves (replaces OS `VirtualList`
/// `mmap`, so zero virtual address space is reserved and WebAssembly works identically to native).
pub const InventoryStore = struct {
    pub const shelf_capacity: usize = 32;
    pub const Shelf = [shelf_capacity]Inventory;

    allocator: Allocator,
    shelves: ArrayList(*Shelf) = .empty,
    len: usize = 0,
    free_ids: ArrayList(InventoryId) = .empty,

    pub fn init(allocator: Allocator) InventoryStore {
        return .{ .allocator = allocator };
    }

    fn slotPtr(self: *InventoryStore, index: usize) *Inventory {
        return &self.shelves.items[index / shelf_capacity][index % shelf_capacity];
    }

    pub fn deinit(self: *InventoryStore) void {
        var idx: usize = 0;
        while (idx < self.len) : (idx += 1) {
            const inv: *Inventory = self.slotPtr(idx);
            if (inv.slots.len > 0) {
                self.allocator.free(inv.slots);
                inv.slots = &.{};
            }
        }
        for (self.shelves.items) |shelf| {
            self.allocator.destroy(shelf);
        }
        self.shelves.deinit(self.allocator);
        self.free_ids.deinit(self.allocator);
    }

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

        const new_id: InventoryId = @intCast(self.len);
        const slot_ptr: *Inventory = self.slotPtr(self.len);
        self.len += 1;
        slot_ptr.* = .{ .id = new_id, .slots = slots, .is_active = true };
        return new_id;
    }

    pub fn get(self: *InventoryStore, id: InventoryId) ?*Inventory {
        if (id >= self.len) {
            return null;
        }
        const inv: *Inventory = self.slotPtr(id);
        if (!inv.is_active) {
            return null;
        }
        return inv;
    }

    pub fn destroyInventory(self: *InventoryStore, id: InventoryId) Allocator.Error!void {
        const inv: *Inventory = self.get(id) orelse return;
        self.allocator.free(inv.slots);
        inv.slots = &.{};
        inv.is_active = false;
        try self.free_ids.append(self.allocator, id);
    }
};

/// A dropped item entity in 3D world space (carries a quaternion ready for Stage C6 `zimrphysics` tumbling).
pub const ItemDrop = struct {
    id: u32,
    stack: ItemStack,
    position: [3]f64,
    velocity: [3]f32 = .{ 0, 0, 0 },
    orientation_quat: [4]f32 = .{ 0, 0, 0, 1 },
    age_seconds: f32 = 0.0,
    despawn_seconds: f32 = 300.0,
};

/// Explicit pool of active item drops in a world (zero globals).
pub const ItemDropPool = struct {
    allocator: Allocator,
    drops: ArrayList(ItemDrop) = .empty,
    next_id: u32 = 1,

    pub fn init(allocator: Allocator) ItemDropPool {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *ItemDropPool) void {
        self.drops.deinit(self.allocator);
    }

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

    /// Advance item drop lifetime and despawn expired drops; returns count despawned.
    pub fn tickAges(self: *ItemDropPool, dt_seconds: f32) usize {
        var despawned: usize = 0;
        var idx: usize = 0;
        while (idx < self.drops.items.len) {
            self.drops.items[idx].age_seconds += dt_seconds;
            const is_expired: bool = self.drops.items[idx].age_seconds >= self.drops.items[idx].despawn_seconds;
            if (is_expired) {
                _ = self.drops.swapRemove(idx);
                despawned += 1;
            } else {
                idx += 1;
            }
        }
        return despawned;
    }
};

/// Per-block persistent entity state (signs, chests, workbenches).
pub const BlockEntityData = union(enum) {
    sign: struct {
        text: [128]u8 = @splat(0),
        text_len: u8 = 0,
    },
    chest: struct {
        inventory_id: InventoryId,
    },
};

/// Explicit map from world block coordinate to its attached block entity.
pub const BlockEntityStore = struct {
    allocator: Allocator,
    entities: AutoHashMapUnmanaged([3]i32, BlockEntityData) = .empty,

    pub fn init(allocator: Allocator) BlockEntityStore {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *BlockEntityStore) void {
        self.entities.deinit(self.allocator);
    }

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

    pub fn get(self: *const BlockEntityStore, world_pos: [3]i32) ?BlockEntityData {
        return self.entities.get(world_pos);
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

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
