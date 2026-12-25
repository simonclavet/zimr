//! life_rules - what every kind of particle feels for every other: numbers drawn from a seed, and three sliders that
//! say what to make of them.
//!
//! No list of recipes: a seed is a whole world. The same seed gives the same table on every machine, so a good one can
//! be told to a friend.
const std = @import("std");
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const indexOfScalar = std.mem.indexOfScalar;
const zm = @import("zm");
const _f32 = zm._f32;
const Vec = zm.Vec;
const clamp = zm.clamp;
const cosTurns = zm.cosTurns;
const hash32 = zm.hash32;
const sinTurns = zm.sinTurns;

/// Past eight, the eye no longer tells their colours apart.
pub const most_kinds: u32 = 8;

/// The seeds "new rules" goes through: worlds full of runners, and of blobs that turn or beat. `life_search` proposed
/// all but 5 and 14, and each was looked at. They are for the usual sliders. A life begins with the first.
pub const lively_seeds = [_]u32{ 5, 1757, 4093, 8846, 9297, 11816, 14, 14779, 3405, 4587, 847, 13987 };

/// The same for a room, where not all of them do as well. Those here, and the sixty seeds with the most promising
/// tables, have lived in one: these twelve were among the fastest, each has ships of its own, and none makes such a
/// crowd that a phone gets slow.
pub const lively_seeds_3d = [_]u32{ 8846, 4587, 847, 13987, 4114, 1757, 13666, 980, 14779, 19985, 4271, 9149 };

/// The seed after this one on a list, and after the last the first, or the one before for a `by` of -1. From a seed
/// that is not on the list one comes to the first, or to the last.
pub fn livelySeed(list: []const u32, seed: u32, by: i32) u32 {
    const count: i32 = @intCast(list.len);
    const outside: i32 = if (by > 0) -1 else count;
    const place: i32 = if (indexOfScalar(u32, list, seed)) |found| @intCast(found) else outside;
    return list[@intCast(@mod(place + by, count))];
}

/// The two ends of a number: of its slider, and of what a pasted text may ask for. Then what it does, in the few words
/// the panel has room for.
pub const Range = struct { f32, f32, []const u8 };

/// What one kind feels for another. Lengths are in reaches: 1 is the longest there is.
pub const Pair = struct {
    /// From -1, it flees it, to 1, it goes after it.
    pull: f32,
    /// Closer than this, everybody pushes.
    core: f32,
    /// Farther than this, it feels nothing.
    reach: f32,

    pub const ranges = struct {
        pub const pull: Range = .{ -1, 1, "above 0 it likes, below 0 it flees" };
        pub const core: Range = .{ 0.02, 0.9, "closer than this they push off" };
        pub const reach: Range = .{ 0.1, 1, "farther than this it feels nothing" };
    };
};

/// What the kind `mine` feels for the kind `other` is `table[mine][other]`. The two need not agree.
pub const Table = [most_kinds][most_kinds]Pair;

/// A seed, and what to make of the numbers it gives.
pub const Rules = struct {
    seed: u32 = lively_seeds[0],
    kinds: u32 = 6,
    /// At 0 two kinds feel the same for each other, and the world comes to rest. At 1 one goes after the other, which
    /// flees it, and nothing holds together. Life is in between.
    chase: f32 = 0.45,
    /// How much more a kind likes itself than the others.
    kinship: f32 = 0.3,
    /// At 0 all the pairs have the same core and the same reach. At 1 each has its own.
    variety: f32 = 0.5,

    pub const ranges = struct {
        pub const kinds: Range = .{ 1, most_kinds, "how many colours there are" };
        pub const chase: Range = .{ 0, 1, "one goes after, the other flees" };
        pub const kinship: Range = .{ -1, 1, "how much each likes its own kind" };
        pub const variety: Range = .{ 0, 1, "how unlike the pairs are" };
    };
};

/// A number from 0 to 1, always the same one for the same seed and the same place.
fn drawn(seed: u32, place: u32) f32 {
    return _f32(hash32(hash32(seed) +% place) >> 8) / (1 << 24);
}

/// The table of all eight kinds, however many are in use: one kind more leaves the others as they are.
pub fn tableOf(rules: Rules) Table {
    var table: Table = undefined;
    for (&table, 0..) |*row, mine| {
        for (row, 0..) |*pair, other| {
            // Two kinds draw the same four numbers. The first is what they both feel. The second is what one feels and
            // the other feels the opposite of. `chase` turns from the one to the other.
            const low: u32 = @intCast(@min(mine, other));
            const high: u32 = @intCast(@max(mine, other));
            const place: u32 = 4 * (low * most_kinds + high);
            const shared: f32 = 2 * drawn(rules.seed, place) - 1;
            const opposed: f32 = 2 * drawn(rules.seed, place + 1) - 1;
            const side: f32 = if (mine < other) 1 else if (mine > other) -1 else 0;
            const kin: f32 = if (mine == other) rules.kinship else 0;
            const quarter: f32 = rules.chase / 4;
            const pull: f32 = shared * cosTurns(quarter) + side * opposed * sinTurns(quarter) + kin;
            const reach: f32 = 1 - 0.6 * rules.variety * drawn(rules.seed, place + 2);
            const core_share: f32 = 0.375 - 0.2 * rules.variety * drawn(rules.seed, place + 3);
            pair.* = .{ .pull = clamp(pull, -1, 1), .core = reach * core_share, .reach = reach };
        }
    }
    return table;
}

/// A pair as `pullAt` takes it, ready for a loop that asks it a billion times: the pull, one over the core, the
/// distance where the pull is whole, and one over the way from there to where it is nothing.
pub fn packPair(pair: Pair) Vec {
    const half_way: f32 = (pair.reach - pair.core) / 2;
    return .{ pair.pull, 1 / pair.core, pair.core + half_way, 1 / half_way };
}

/// What every kind feels for every other, as the kernels hold it.
pub fn packTable(table: Table) [most_kinds * most_kinds]Vec {
    var pairs: [most_kinds * most_kinds]Vec = undefined;
    for (table, 0..) |row, mine| {
        for (row, 0..) |pair, other| {
            pairs[mine * most_kinds + other] = packPair(pair);
        }
    }
    return pairs;
}

/// How hard a particle goes toward another at `distance`; below zero, away from it. Inside the core everybody pushes,
/// the closer the harder. From there the pair's own pull grows until half-way to the reach, and is nothing again at the
/// reach.
pub fn pullAt(distance: f32, pair: Vec, core_push: f32) f32 {
    const inside: f32 = @min(distance * pair[1] - 1, 0) * core_push;
    const outside: f32 = @max(1 - @abs(distance - pair[2]) * pair[3], 0) * pair[0];
    return inside + outside;
}

test "life_rules: new rules go round all the lively seeds once, back comes home, and a seed from elsewhere finds them" {
    for ([_][]const u32{ &lively_seeds, &lively_seeds_3d }) |list| {
        var seed: u32 = list[0];
        for (list[1..]) |expected| {
            const before: u32 = seed;
            seed = livelySeed(list, seed, 1);
            try expectEqual(expected, seed);
            try expectEqual(before, livelySeed(list, seed, -1));
        }
        try expectEqual(list[0], livelySeed(list, seed, 1));
        try expectEqual(list[0], livelySeed(list, 4_000_000_000, 1));
        try expectEqual(list[list.len - 1], livelySeed(list, 4_000_000_000, -1));
        // One seed twice, and the way round would never get past it.
        for (list, 0..) |one, index| {
            try expectEqual(index, indexOfScalar(u32, list, one));
        }
    }
}

test "life_rules: with no chase two kinds feel the same, with nothing else the opposite" {
    const agreed: Table = tableOf(.{ .seed = 7, .chase = 0 });
    const opposed: Table = tableOf(.{ .seed = 7, .chase = 1, .kinship = 0 });
    var strongest: f32 = 0;
    for (0..most_kinds) |mine| {
        for (0..most_kinds) |other| {
            try expectEqual(agreed[other][mine].pull, agreed[mine][other].pull);
            try expectApproxEqAbs(-opposed[other][mine].pull, opposed[mine][other].pull, 1e-6);
            strongest = @max(strongest, @abs(opposed[mine][other].pull));
        }
    }
    try expect(strongest > 0.5);
}

test "life_rules: every core is inside its reach, and every reach within the grid's" {
    for (0..50) |seed| {
        const table: Table = tableOf(.{ .seed = @intCast(seed), .variety = 1, .kinship = 1 });
        for (table) |row| {
            for (row) |pair| {
                try expect(pair.core > 0.05 and pair.core < pair.reach and pair.reach <= 1);
                try expect(@abs(pair.pull) <= 1);
            }
        }
    }
}

test "life_rules: another seed is another table, and without variety all reaches are one" {
    const first: Table = tableOf(.{ .seed = 1, .variety = 0 });
    const second: Table = tableOf(.{ .seed = 2, .variety = 0 });
    var differing: u32 = 0;
    for (first, second) |first_row, second_row| {
        for (first_row, second_row) |a, b| {
            differing += @intFromBool(@abs(a.pull - b.pull) > 0.05);
            try expectEqual(@as(f32, 1), a.reach);
            try expectEqual(a.core, b.core);
        }
    }
    try expect(differing > 40);
}
