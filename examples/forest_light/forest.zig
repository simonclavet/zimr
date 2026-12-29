//! The lab's forest: hills under birches, oaks and spruces, young trees and bushes between them, a clearing with a
//! fireplace in the middle, mountains far away. Small cubes a third of a metre wide, as dense as a game's woods.
//!
//! It is a function of a seed. `fillChunk` makes any chunk of any ring by itself, so the land can be built a little in
//! every frame, in any order. Lengths are in cubes of the finest ring; z is up.

const zm = @import("zm");
const vr = @import("forest_light_kernels").voxel_ray;

const Kind = vr.Kind;
const Place = vr.Place;
const Vec = zm.Vec;
const _f32 = zm._f32;
const _i32 = zm._i32;
const _u32 = zm._u32;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const hash32 = zm.hash32;
const lerp = zm.lerp;
const max = zm.max;
const min = zm.min;
const splat = zm.splat;
const sqrt = zm.sqrt;
const vec = zm.vec;

/// How many cubes a metre has.
pub const cubes_per_metre: f32 = 3.0; // lint:off dead-code: documents forest voxel scale (3 cubes/m)

/// What a cube is made of. The lab's picture has a colour for each (`albedo`).
pub const Material = enum(u8) {
    air = 0,
    grass,
    fallen_leaves,
    moss,
    earth,
    stone,
    birch_bark,
    oak_bark,
    spruce_bark,
    birch_leaves,
    oak_leaves,
    spruce_needles,
    bush_leaves,
    ash,
};

pub const material_count: u32 = @typeInfo(Material).@"enum".field_names.len;

/// How light takes a material.
pub fn kindOf(material: Material) Kind {
    return switch (material) {
        .air => .open,
        .birch_leaves, .oak_leaves, .spruce_needles, .bush_leaves => .leaves,
        else => .solid,
    };
}

/// The share of the light each material gives back, for red, green and blue.
pub fn albedo(material: Material) Vec {
    return switch (material) {
        .air => splat(0.0),
        .grass => vec(0.13, 0.22, 0.05),
        .fallen_leaves => vec(0.24, 0.14, 0.06),
        .moss => vec(0.10, 0.17, 0.04),
        .earth => vec(0.16, 0.10, 0.06),
        .stone => vec(0.27, 0.27, 0.26),
        .birch_bark => vec(0.62, 0.60, 0.55),
        .oak_bark => vec(0.20, 0.14, 0.09),
        .spruce_bark => vec(0.17, 0.11, 0.08),
        .birch_leaves => vec(0.24, 0.36, 0.07),
        .oak_leaves => vec(0.13, 0.26, 0.05),
        .spruce_needles => vec(0.06, 0.14, 0.05),
        .bush_leaves => vec(0.15, 0.29, 0.07),
        .ash => vec(0.09, 0.09, 0.09),
    };
}

/// The clearing's radius: no tree stands in it.
const clearing_radius: f32 = 25.0;

/// How far apart the big trees stand, and the small ones between them.
const tree_spacing: i32 = 10;
const small_spacing: i32 = 8;

/// From this ring on, where a cube is as wide as a crown, the woods are a layer over the ground, not trees.
const first_canopy_ring: u32 = 3;

/// The most a tree reaches beside its trunk, and above the ground.
const widest_crown: f32 = 10.0;
const tallest_tree: f32 = 60.0;

const Shape = enum { birch, oak, spruce, young_spruce, bush };

const Tree = struct {
    shape: Shape,
    /// The cube its trunk stands in, and the first one above the ground there.
    x: i32,
    y: i32,
    base: i32,
    height: f32,
    /// Where the crown begins, above the base, and how wide it is at its widest, from the middle.
    crown_from: f32,
    crown_radius: f32,
    seed: u32,

    /// How many cubes wide the trunk is; 0 for a bush.
    fn trunkWidth(tree: Tree) i32 {
        return switch (tree.shape) {
            .oak => 2,
            .bush => 0,
            else => 1,
        };
    }

    fn bark(tree: Tree) Material {
        return switch (tree.shape) {
            .birch => .birch_bark,
            .oak => .oak_bark,
            else => .spruce_bark,
        };
    }

    fn leaf(tree: Tree) Material {
        return switch (tree.shape) {
            .birch => .birch_leaves,
            .oak => .oak_leaves,
            .spruce, .young_spruce => .spruce_needles,
            .bush => .bush_leaves,
        };
    }

    /// How wide the crown is at a height above the base, from the middle.
    fn crownRadiusAt(tree: Tree, height: f32) f32 {
        const up: f32 = (height - tree.crown_from) / (tree.height - tree.crown_from);
        if (up < 0.0 or up > 1.0) {
            return 0.0;
        }
        return switch (tree.shape) {
            // Round: widest a little under the middle.
            .birch, .oak, .bush => tree.crown_radius * sqrt(max(1.0 - (2.0 * up - 0.8) * (2.0 * up - 0.8) / 1.44, 0.0)),
            // A cone of whorls, each wider at its lower end.
            .spruce, .young_spruce => blk: {
                const whorl: f32 = up * tree.height / 4.0;
                const in_whorl: f32 = whorl - @floor(whorl);
                break :blk tree.crown_radius * (1.0 - up) * (1.0 - 0.4 * in_whorl) + 0.6;
            },
        };
    }

    /// The share of the crown's cubes that are leaves, not air.
    fn fullness(tree: Tree) f32 {
        return switch (tree.shape) {
            .birch => 0.42,
            .oak => 0.55,
            .spruce, .young_spruce => 0.62,
            .bush => 0.6,
        };
    }
};

/// A number from 0 to 1 that a place keeps.
fn chance(x: i32, y: i32, z: i32, seed: u32) f32 {
    const a: u32 = hash32(@as(u32, @bitCast(x)) *% 0x8DA6_B343 +% seed);
    const b: u32 = hash32(a +% @as(u32, @bitCast(y)) *% 0xD816_3841);
    return _f32(hash32(b +% @as(u32, @bitCast(z)) *% 0xCB1A_B31F) >> 8) / 16777216.0;
}

/// Smooth hills from -1 to 1, one wide in each direction.
fn hills(x: f32, y: f32, seed: u32) f32 {
    const cell_x: i32 = @floor(x);
    const cell_y: i32 = @floor(y);
    const in_x: f32 = x - @floor(x);
    const in_y: f32 = y - @floor(y);
    const smooth_x: f32 = in_x * in_x * (3.0 - 2.0 * in_x);
    const smooth_y: f32 = in_y * in_y * (3.0 - 2.0 * in_y);
    const low: f32 = lerp(chance(cell_x, cell_y, 0, seed), chance(cell_x + 1, cell_y, 0, seed), smooth_x);
    const high: f32 = lerp(chance(cell_x, cell_y + 1, 0, seed), chance(cell_x + 1, cell_y + 1, 0, seed), smooth_x);
    return 2.0 * lerp(low, high, smooth_y) - 1.0;
}

/// One of `width` places in a row, by chance.
fn placeIn(width: i32, share: f32) i32 {
    return @floor(share * _f32(width));
}

pub const Forest = struct {
    seed: u32,

    /// Where the ground ends and the air begins.
    pub fn groundAt(forest: Forest, x: f32, y: f32) f32 {
        const from_middle: f32 = sqrt(x * x + y * y);
        const wide_hills: f32 = 9.0 * hills(x / 170.0, y / 170.0, forest.seed);
        const near: f32 = wide_hills + 2.5 * hills(x / 45.0, y / 45.0, forest.seed + 1);
        // The clearing lies flat, and beyond the last trees one sees the mountains stand.
        const roughness: f32 = clamp01((from_middle - clearing_radius) / 40.0);
        const far: f32 = clamp01((from_middle - 700.0) / 2500.0);
        const mountain: f32 = 0.5 + 0.5 * hills(x / 1300.0, y / 1300.0, forest.seed + 2);
        const ridge: f32 = 0.5 + 0.5 * hills(x / 420.0, y / 420.0, forest.seed + 3);
        return 40.0 + roughness * near + far * far * (900.0 * mountain * mountain + 160.0 * ridge);
    }

    /// The first open cube above the ground.
    fn baseAt(forest: Forest, x: i32, y: i32) i32 {
        return @ceil(forest.groundAt(_f32(x) + 0.5, _f32(y) + 0.5));
    }

    /// Where the fire burns: the middle of the clearing, a cube above the ground.
    pub fn firePlace(forest: Forest) Vec {
        return vec(0.5, 0.5, _f32(forest.baseAt(0, 0)) + 1.3);
    }

    fn isInClearing(forest: Forest, x: i32, y: i32) bool {
        const from_middle: f32 = sqrt(_f32(x) * _f32(x) + _f32(y) * _f32(y));
        const edge: f32 = clearing_radius + 7.0 * hills(_f32(x) / 14.0, _f32(y) / 14.0, forest.seed + 4);
        return from_middle < edge;
    }

    /// The big tree of a cell of the woods, or null.
    fn treeIn(forest: Forest, cell_x: i32, cell_y: i32) ?Tree {
        const seed: u32 = hash32(forest.seed +% @as(u32, @bitCast(cell_x)) *% 0x9E37_79B1 +% hash32(@bitCast(cell_y)));
        const pick: f32 = chance(cell_x, cell_y, 0, seed);
        const x: i32 = cell_x * tree_spacing + placeIn(tree_spacing - 2, chance(cell_x, cell_y, 1, seed));
        const y: i32 = cell_y * tree_spacing + placeIn(tree_spacing - 2, chance(cell_x, cell_y, 2, seed));
        if (pick > 0.92 or forest.isInClearing(x, y)) {
            return null;
        }
        const size: f32 = chance(cell_x, cell_y, 3, seed);
        // Spruces keep together, and so do the others.
        const spruce_share: f32 = clamp(0.35 + 0.6 * hills(_f32(x) / 90.0, _f32(y) / 90.0, forest.seed + 5), 0.05, 0.9);
        const base: i32 = forest.baseAt(x, y);
        if (chance(cell_x, cell_y, 4, seed) < spruce_share) {
            const height: f32 = 36.0 + 18.0 * size;
            return .{
                .shape = .spruce,
                .x = x,
                .y = y,
                .base = base,
                .height = height,
                .crown_from = 6.0,
                .crown_radius = 5.0 + 2.5 * size,
                .seed = seed,
            };
        }
        const height: f32 = 27.0 + 12.0 * size;
        const is_oak: bool = pick > 0.55;
        return .{
            .shape = if (is_oak) .oak else .birch,
            .x = x,
            .y = y,
            .base = base,
            .height = height,
            .crown_from = if (is_oak) 11.0 else 10.0 + 4.0 * size,
            .crown_radius = if (is_oak) 6.5 + 2.5 * size else 4.0 + 1.5 * size,
            .seed = seed,
        };
    }

    /// The young tree or the bush of a cell between the big ones, or null.
    fn smallIn(forest: Forest, cell_x: i32, cell_y: i32) ?Tree {
        const seed_y: u32 = hash32(@bitCast(cell_y));
        const seed: u32 = hash32(forest.seed +% 77 +% @as(u32, @bitCast(cell_x)) *% 0x85EB_CA6B +% seed_y);
        const pick: f32 = chance(cell_x, cell_y, 0, seed);
        const x: i32 = cell_x * small_spacing + placeIn(small_spacing, chance(cell_x, cell_y, 1, seed));
        const y: i32 = cell_y * small_spacing + placeIn(small_spacing, chance(cell_x, cell_y, 2, seed));
        if (pick > 0.6 or forest.isInClearing(x, y)) {
            return null;
        }
        const size: f32 = chance(cell_x, cell_y, 3, seed);
        const base: i32 = forest.baseAt(x, y);
        const is_spruce: bool = pick < 0.38;
        return .{
            .shape = if (is_spruce) .young_spruce else .bush,
            .x = x,
            .y = y,
            .base = base,
            .height = if (is_spruce) 6.0 + 8.0 * size else 3.0 + 2.0 * size,
            .crown_from = if (is_spruce) 1.0 else -1.0,
            .crown_radius = if (is_spruce) 1.8 + 1.4 * size else 2.0 + 1.5 * size,
            .seed = seed,
        };
    }

    /// The lowest and the highest chunk of a column that is not all ground or all air, both included.
    pub fn layersOf(forest: Forest, ring: u32, column_x: i32, column_y: i32) [2]i32 {
        const width: i32 = @as(i32, 1) << @intCast(ring);
        var lowest: f32 = 1.0e9;
        var highest: f32 = -1.0e9;
        const steps: u32 = 8;
        for (0..steps + 1) |j| {
            for (0..steps + 1) |i| {
                const x: i32 = (column_x * _i32(vr.chunk_side) + _i32(i * vr.chunk_side / steps)) * width;
                const y: i32 = (column_y * _i32(vr.chunk_side) + _i32(j * vr.chunk_side / steps)) * width;
                const ground: f32 = forest.groundAt(_f32(x), _f32(y));
                lowest = min(lowest, ground);
                highest = max(highest, ground);
            }
        }
        // The ground between two of those places may lie a little lower or higher than at both.
        const slack: f32 = 4.0 + 0.6 * (highest - lowest);
        const chunk_width: f32 = _f32(width * _i32(vr.chunk_side));
        return .{
            @floor((lowest - slack) / chunk_width),
            @floor((highest + slack + tallest_tree) / chunk_width),
        };
    }

    /// Makes a chunk: what each of its cubes is, by `vr.kindIndex`.
    pub fn fillChunk(
        forest: Forest,
        ring: u32,
        chunk: Place,
        out: *[vr.cubes_per_chunk]Material,
    ) void {
        const width: i32 = @as(i32, 1) << @intCast(ring);
        const side: i32 = _i32(vr.chunk_side);
        const low: Place = .{ .x = chunk.x * side, .y = chunk.y * side, .z = chunk.z * side };
        const half: f32 = 0.5 * _f32(width);
        @memset(out, .air);
        for (0..vr.chunk_side) |j| {
            for (0..vr.chunk_side) |i| {
                const x: i32 = (low.x + _i32(i)) * width;
                const y: i32 = (low.y + _i32(j)) * width;
                const ground: f32 = forest.groundAt(_f32(x) + half, _f32(y) + half);
                const cover: Material = forest.coverAt(x, y);
                const canopy_top: f32 = ground + 33.0 + 11.0 * hills(_f32(x) / 13.0, _f32(y) / 13.0, forest.seed + 6);
                const is_canopy: bool = ring >= first_canopy_ring and !forest.isInClearing(x, y) and ground < 420.0;
                for (0..vr.chunk_side) |k| {
                    const z: i32 = low.z + _i32(k);
                    const middle: f32 = _f32(z * width) + half;
                    const depth: f32 = ground - middle;
                    const material: Material = if (depth > 6.0)
                        .stone
                    else if (depth > max(1.0, _f32(width)))
                        .earth
                    else if (depth > 0.0)
                        cover
                    else if (is_canopy and middle > ground + 7.0 and middle < canopy_top and
                        chance(x, y, z, forest.seed + 7) < 0.72)
                        forest.canopyLeaf(x, y)
                    else
                        .air;
                    out[vr.kindIndex(i, j, k)] = material;
                }
            }
        }
        if (ring < first_canopy_ring) {
            forest.plant(ring, low, tree_spacing, treeIn, out);
            forest.plant(ring, low, small_spacing, smallIn, out);
        }
        if (ring == 0) {
            forest.layFire(low, out);
        }
    }

    /// What lies on the ground.
    fn coverAt(forest: Forest, x: i32, y: i32) Material {
        if (forest.groundAt(_f32(x), _f32(y)) > 420.0) {
            return .stone;
        }
        if (forest.isInClearing(x, y)) {
            return .grass;
        }
        const patch: f32 = hills(_f32(x) / 11.0, _f32(y) / 11.0, forest.seed + 8);
        const mix: f32 = patch + 0.6 * (chance(x, y, 0, forest.seed + 9) - 0.5);
        return if (mix > 0.25) .moss else if (mix > -0.35) .fallen_leaves else .grass;
    }

    fn canopyLeaf(forest: Forest, x: i32, y: i32) Material {
        const spruce_share: f32 = 0.35 + 0.6 * hills(_f32(x) / 90.0, _f32(y) / 90.0, forest.seed + 5);
        const pick: f32 = chance(x >> 3, y >> 3, 0, forest.seed + 10);
        return if (pick < spruce_share) .spruce_needles else if (pick < 0.8) .oak_leaves else .birch_leaves;
    }

    /// Plants what stands in the cells around a chunk that begins at the cube `low`.
    fn plant(
        forest: Forest,
        ring: u32,
        low: Place,
        spacing: i32,
        comptime inCell: fn (Forest, i32, i32) ?Tree,
        out: *[vr.cubes_per_chunk]Material,
    ) void {
        const width: i32 = @as(i32, 1) << @intCast(ring);
        const side: i32 = _i32(vr.chunk_side);
        const reach: i32 = @ceil(widest_crown);
        const last_x: i32 = @divFloor((low.x + side) * width + reach, spacing);
        const last_y: i32 = @divFloor((low.y + side) * width + reach, spacing);
        var cell_y: i32 = @divFloor(low.y * width - reach, spacing) - 1;
        while (cell_y <= last_y) : (cell_y += 1) {
            var cell_x: i32 = @divFloor(low.x * width - reach, spacing) - 1;
            while (cell_x <= last_x) : (cell_x += 1) {
                if (inCell(forest, cell_x, cell_y)) |tree| {
                    putTree(tree, ring, low, out);
                }
            }
        }
    }

    fn putTree(
        tree: Tree,
        ring: u32,
        low: Place,
        out: *[vr.cubes_per_chunk]Material,
    ) void {
        const width: i32 = @as(i32, 1) << @intCast(ring);
        const half: f32 = 0.5 * _f32(width);
        const side: i32 = _i32(vr.chunk_side);
        const trunk: i32 = tree.trunkWidth();
        const middle_x: f32 = _f32(tree.x) + 0.5 * _f32(max(trunk, 1));
        const middle_y: f32 = _f32(tree.y) + 0.5 * _f32(max(trunk, 1));
        const reach: i32 = @ceil(tree.crown_radius + 1.0);
        const from_x: i32 = max(@divFloor(tree.x - reach, width), low.x);
        const from_y: i32 = max(@divFloor(tree.y - reach, width), low.y);
        const from_z: i32 = max(@divFloor(tree.base - 1, width), low.z);
        const to_x: i32 = min(@divFloor(tree.x + trunk + reach, width), low.x + side - 1);
        const to_y: i32 = min(@divFloor(tree.y + trunk + reach, width), low.y + side - 1);
        const height_in_cubes: i32 = @ceil(tree.height);
        const to_z: i32 = min(@divFloor(tree.base + height_in_cubes, width), low.z + side - 1);
        // A trunk as wide as a far cube would be a tower.
        const has_trunk: bool = trunk > 0 and ring < 2;
        const is_broadleaf: bool = tree.shape == .birch or tree.shape == .oak;
        const trunk_height: f32 = if (is_broadleaf) 0.8 * tree.height else tree.height - 2.0;
        var z: i32 = from_z;
        while (z <= to_z) : (z += 1) {
            const height: f32 = _f32(z * width) + half - _f32(tree.base);
            const radius: f32 = tree.crownRadiusAt(height);
            var y: i32 = from_y;
            while (y <= to_y) : (y += 1) {
                var x: i32 = from_x;
                while (x <= to_x) : (x += 1) {
                    const index: usize = vr.kindIndex(@intCast(x - low.x), @intCast(y - low.y), @intCast(z - low.z));
                    const is_trunk_column: bool = @divFloor(tree.x, width) <= x and
                        @divFloor(tree.x + trunk - 1, width) >= x and
                        @divFloor(tree.y, width) <= y and
                        @divFloor(tree.y + trunk - 1, width) >= y;
                    if (has_trunk and is_trunk_column and height > 0.0 and height < trunk_height) {
                        out[index] = tree.bark();
                        continue;
                    }
                    if (out[index] != .air or radius <= 0.0) {
                        continue;
                    }
                    const off_x: f32 = _f32(x * width) + half - middle_x;
                    const off_y: f32 = _f32(y * width) + half - middle_y;
                    const from_trunk: f32 = sqrt(off_x * off_x + off_y * off_y);
                    if (from_trunk > radius) {
                        continue;
                    }
                    // Thinner near the trunk, where leaves have no light.
                    const shade: f32 = 0.55 + 0.45 * clamp01(from_trunk / max(radius, 1.0));
                    if (chance(x, y, z, tree.seed) < tree.fullness() * shade) {
                        out[index] = tree.leaf();
                    }
                }
            }
        }
    }

    /// The fireplace: stones around ash, and three logs.
    fn layFire(forest: Forest, low: Place, out: *[vr.cubes_per_chunk]Material) void {
        const base: i32 = forest.baseAt(0, 0);
        const side: i32 = _i32(vr.chunk_side);
        var y: i32 = -3;
        while (y <= 3) : (y += 1) {
            var x: i32 = -3;
            while (x <= 3) : (x += 1) {
                const from_middle: i32 = x * x + y * y;
                const is_stone: bool = from_middle >= 6 and from_middle <= 10 and @mod(x + 2 * y, 3) != 0;
                const material: Material = if (from_middle < 6) .ash else if (is_stone) .stone else continue;
                const at: Place = .{ .x = x, .y = y, .z = if (is_stone) base else base - 1 };
                const is_inside: bool = at.x >= low.x and at.x < low.x + side and
                    at.y >= low.y and at.y < low.y + side and
                    at.z >= low.z and at.z < low.z + side;
                if (is_inside) {
                    const index: usize = vr.kindIndex(_u32(at.x - low.x), _u32(at.y - low.y), _u32(at.z - low.z));
                    out[index] = material;
                }
            }
        }
    }
};

/// The kinds of a chunk's cubes, and the colour of each of its blocks: the mean of what is in it.
pub fn describeChunk(
    materials: *const [vr.cubes_per_chunk]Material,
    out_kinds: *[vr.cubes_per_chunk]Kind,
    out_colors: *[vr.blocks_per_chunk]u32,
) void {
    var sums: [vr.blocks_per_chunk]Vec = @splat(splat(0.0));
    for (0..vr.chunk_side) |z| {
        for (0..vr.chunk_side) |y| {
            for (0..vr.chunk_side) |x| {
                const index: usize = vr.kindIndex(x, y, z);
                const material: Material = materials[index];
                out_kinds[index] = kindOf(material);
                if (material != .air) {
                    const color: Vec = albedo(material);
                    // A 1 beside the colour counts what is in the sum.
                    sums[vr.blockIndex(_u32(x), _u32(y), _u32(z))] += .{ color[0], color[1], color[2], 1.0 };
                }
            }
        }
    }
    for (out_colors, sums) |*out_color, sum| {
        const count: f32 = max(sum[3], 1.0);
        out_color.* = vr.packColor(sum / splat(count));
    }
}
