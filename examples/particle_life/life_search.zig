//! life_search - finds the seeds whose worlds are full of creatures (`zig build life-search`), for
//! `life_rules.lively_seeds`.
//!
//! In two rounds. The first looks at nothing but tables, twenty thousand of them, for the makings of runners (one kind
//! goes after another) and of wheels (three kinds go after each other in a ring). The second lets the most promising
//! live, by the app's own kernels as plain Zig on the processor, and measures: how far do creatures get, does a motion
//! come back, and what does a step cost? The eye has the last word: look at a seed before it goes on the list.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Random = std.Random;
const Io = std.Io;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectApproxEqRel = std.testing.expectApproxEqRel;
const testing_allocator = std.testing.allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const eql = std.mem.eql;
const parseFloat = std.fmt.parseFloat;
const parseInt = std.fmt.parseInt;
const sortSlice = std.mem.sort;
const zm = @import("zm");
const _f32 = zm._f32;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const dot = zm.dot;
const length = zm.length;
const splat2 = zm.splat2;
const cosTurns = zm.cosTurns;
const pi = zm.pi;
const sinTurns = zm.sinTurns;
const life = @import("life_kernels.zig");
const g = life.g;
const life_rules = @import("life_rules.zig");
const Table = life_rules.Table;
const life_settings = @import("life_settings.zig");
const Settings = life_settings.Settings;
const step_seconds = life_settings.step_seconds;

/// Small enough to try hundreds of them, large enough for a dozen creatures.
const usual: Settings = .{ .shape = 1, .physics = .{ .count = 4096 } };
const kinds: usize = usual.rules.kinds;

const tables_seen: u32 = 20_000;
/// So many worlds live for their runners, and so many for their wheels.
const lives_of_a_sort: u32 = 100;
/// A world settles for eight seconds, and is watched for twelve.
const settling_steps: u32 = 8 * 60;
const steps_a_moment: u32 = 6;
const moment_count: u32 = 121;
const moment_seconds: f32 = _f32(steps_a_moment) * step_seconds;

// ---- What a table promises ----

/// How well `mine` runs after `other`. Two kinds hold together by what they feel for each other in all, and run by the
/// difference: a link is only as good as the weaker of the two.
fn link(table: *const Table, mine: usize, other: usize) f32 {
    const there: f32 = table[mine][other].pull;
    const back: f32 = table[other][mine].pull;
    return @min(there + back, there - back);
}

/// The makings of runners: kinds that like their own make blobs, and linked blobs run. A kind that likes its own too
/// little flows around the one it goes after, and both come to rest. Of a few weights, a half foretold best.
fn runnerPromise(table: *const Table) f32 {
    var promise: f32 = 0;
    for (0..kinds) |mine| {
        promise += @max(table[mine][mine].pull, 0);
        for (0..mine) |other| {
            const best_link: f32 = @max(link(table, mine, other), link(table, other, mine), 0);
            const fondest: f32 = @max(table[mine][mine].pull, table[other][other].pull, 0);
            promise += best_link * fondest / 2;
        }
    }
    return promise;
}

/// The makings of a wheel: three blobs, each linked to the next one round. A ring is as good as its weakest part.
fn wheelPromise(table: *const Table) f32 {
    var promise: f32 = 0;
    for (0..kinds) |a| {
        for (0..kinds) |b| {
            for (0..kinds) |c| {
                if (a == b or b == c or c == a) {
                    continue;
                }
                const weakest_link: f32 = @min(link(table, a, b), link(table, b, c), link(table, c, a));
                const least_fond: f32 = @min(table[a][a].pull, table[b][b].pull, table[c][c].pull);
                const ring: f32 = @min(weakest_link, least_fond + 0.5);
                promise = @max(promise, ring);
            }
        }
    }
    return promise;
}

/// A seed, how it did, and what it costs.
const Scored = struct {
    seed: u32,
    score: f32,
    cost: f32 = 1,

    fn isBetter(_: void, a: Scored, b: Scored) bool {
        return a.score > b.score;
    }
};

/// The seeds whose tables promise most.
fn mostPromising(
    arena: Allocator,
    comptime promiseOf: fn (*const Table) f32,
    count: usize,
) ![]const Scored {
    const all: []Scored = try arena.alloc(Scored, tables_seen);
    for (all, 0..) |*scored, seed| {
        const table: Table = life_rules.tableOf(.{ .seed = @intCast(seed) });
        scored.* = .{ .seed = @intCast(seed), .score = promiseOf(&table) };
    }
    sortSlice(Scored, all, {}, Scored.isBetter);
    return all[0..count];
}

// ---- What becomes of it ----

/// One's company is who is within a quarter of a reach.
const company_radius: f32 = 0.25;

/// What was seen of a world.
const Film = struct {
    size: Vec2,
    count: u32,
    /// Where every particle was at every moment. One that leaves the world on the right goes on to the right here, so
    /// that its path has no jump in it.
    places: []Vec2,

    fn moment(film: Film, index: usize) []Vec2 {
        return film.places[index * film.count ..][0..film.count];
    }

    fn momentCount(film: Film) usize {
        return film.places.len / film.count;
    }

    fn areNear(film: Film, a: Vec2, b: Vec2, distance: f32) bool {
        const straight: Vec2 = b - a;
        const way: Vec2 = straight - film.size * @round(straight / film.size);
        return dot(way, way) < distance * distance;
    }

    /// How many particles there are around one in an even world, no farther than this.
    fn evenCrowd(film: Film, radius: f32) f32 {
        return _f32(film.count) * pi * radius * radius / (film.size[0] * film.size[1]);
    }
};

fn step(count: u32) void {
    for (0..count) |particle| {
        life.countCells(@intCast(particle));
    }
    life.sumCells(0);
    for (0..count) |particle| {
        life.placeInCells(@intCast(particle));
    }
    for (0..count) |particle| {
        life.gather(@intCast(particle));
    }
    for (0..count) |particle| {
        life.live(@intCast(particle));
    }
}

/// Lets the world of a seed settle, then live for `film`.
fn watch(seed: u32, film: Film) void {
    var settings: Settings = usual;
    settings.rules.seed = seed;
    g.P = settings.params(life.layoutOf(film.count, film.size));
    g.B.pairs = life_rules.packTable(settings.table());
    settings.scatter(g.B.bodies[0..film.count]);
    @memset(g.B.velocity[0..film.count], .{ 0, 0 });
    @memset(&g.B.counts, 0);
    for (0..settling_steps) |_| {
        step(film.count);
    }
    for (g.B.bodies[0..film.count]) |body| {
        film.places[@trunc(body[3])] = life.placeOf(body);
    }
    for (1..film.momentCount()) |index| {
        const now: []Vec2 = film.moment(index);
        @memcpy(now, film.moment(index - 1));
        for (0..steps_a_moment) |_| {
            step(film.count);
            for (g.B.bodies[0..film.count], g.B.velocity[0..film.count]) |body, velocity| {
                now[@trunc(body[3])] += velocity * splat2(step_seconds);
            }
        }
    }
}

fn meanOf(ways: []const Vec2) Vec2 {
    var sum: Vec2 = .{ 0, 0 };
    for (ways) |way| {
        sum += way;
    }
    return sum / splat2(_f32(ways.len));
}

/// The mean of the best `share` of the scores, which it puts in order.
fn meanOfBest(scores: []f32, share: f32) f32 {
    sortSlice(f32, scores, {}, std.sort.desc(f32));
    const best: []const f32 = scores[0..@trunc(@ceil(_f32(scores.len) * share))];
    var sum: f32 = 0;
    for (best) |score| {
        sum += score;
    }
    return sum / _f32(best.len);
}

/// How fast its creatures are, in reaches a second. What counts is how far a particle gets in two seconds in the
/// company it has. In a gas one gets far, but alone. In a crystal one keeps one's company, and stays. In a creature one
/// does both. It is the mean over the tenth of them that does it best.
fn travelOf(film: Film, scores: []f32) f32 {
    const looks: usize = 3;
    const moments_away: usize = 20;
    @memset(scores, 0);
    for (0..looks) |look| {
        const first: usize = look * (film.momentCount() - moments_away - 1) / (looks - 1);
        const before: []const Vec2 = film.moment(first);
        const after: []const Vec2 = film.moment(first + moments_away);
        const drift: Vec2 = meanOf(after) - meanOf(before);
        for (before, after, scores) |start, end, *score| {
            var company: u32 = 0;
            var kept: u32 = 0;
            for (before, after) |other_start, other_end| {
                if (film.areNear(start, other_start, company_radius)) {
                    company += 1;
                    kept += @intFromBool(film.areNear(end, other_end, 1.5 * company_radius));
                }
            }
            // One is in one's own company, and is not to count.
            const others: f32 = _f32(company - 1);
            const share_kept: f32 = _f32(kept - 1) / @max(others, 1);
            const crowded: f32 = @min(others / (2 * film.evenCrowd(company_radius)), 1);
            const speed: f32 = length(end - start - drift) / (_f32(moments_away) * moment_seconds);
            score.* += share_kept * crowded * speed / _f32(looks);
        }
    }
    return meanOfBest(scores, 0.1);
}

const Beat = struct {
    /// How fast what beats goes, in reaches a second, times how well it keeps time.
    strength: f32 = 0,
    seconds: f32 = 0,
};

/// How well a motion comes back: `ways` is laid over itself, later and later. First the two go against each other, and
/// after one beat they agree again.
fn beatIn(ways: []const Vec2) Beat {
    const steady: Vec2 = meanOf(ways);
    var energy: f32 = 0;
    for (ways) |way| {
        energy += dot(way - steady, way - steady);
    }
    // Any wild motion comes back this well by chance, and that does not count.
    const by_chance: f32 = 0.35;
    var clearness: f32 = 0;
    var beat_moments: usize = 0;
    var lowest: f32 = 1;
    for (1..ways.len * 9 / 20) |later| {
        var agreement: f32 = 0;
        var of_first: f32 = 1e-12;
        var of_second: f32 = 1e-12;
        for (ways[0 .. ways.len - later], ways[later..]) |first, second| {
            agreement += dot(first - steady, second - steady);
            of_first += dot(first - steady, first - steady);
            of_second += dot(second - steady, second - steady);
        }
        agreement /= @sqrt(of_first * of_second);
        lowest = @min(lowest, agreement);
        const comes_back: f32 = @min(agreement, -lowest);
        if (comes_back > clearness) {
            clearness = comes_back;
            beat_moments = later;
        } else if (clearness > by_chance and agreement < clearness - 0.2) {
            // That was the beat. It is no clearer after two of them, or three.
            break;
        }
    }
    const speed: f32 = @sqrt(energy / _f32(ways.len)) / moment_seconds;
    return .{ .strength = @max(clearness - by_chance, 0) * speed, .seconds = _f32(beat_moments) * moment_seconds };
}

/// How its blobs beat: what turns, swells or goes to and fro in a steady time. Of the twentieth that does it best.
fn beatOf(film: Film, arena: Allocator) !Beat {
    const ways: []Vec2 = try arena.alloc(Vec2, film.momentCount() - 1);
    const beats: []Beat = try arena.alloc(Beat, film.count);
    const drifts: []Vec2 = try arena.alloc(Vec2, ways.len);
    for (drifts, 0..) |*drift, index| {
        drift.* = meanOf(film.moment(index + 1)) - meanOf(film.moment(index));
    }
    for (beats, 0..) |*beat, particle| {
        for (ways, drifts, 0..) |*way, drift, index| {
            way.* = film.moment(index + 1)[particle] - film.moment(index)[particle] - drift;
        }
        beat.* = beatIn(ways);
        if (beat.strength == 0) {
            continue;
        }
        // A wave through an even mist beats too, but there is no blob to see. One has to be in a crowd all the time.
        var least_crowded: f32 = 1;
        for (0..8) |look| {
            const places: []const Vec2 = film.moment(look * ways.len / 7);
            var company: u32 = 0;
            for (places) |place| {
                company += @intFromBool(film.areNear(places[particle], place, company_radius));
            }
            const crowd: f32 = _f32(company - 1) / film.evenCrowd(company_radius);
            least_crowded = @min(least_crowded, clamp(crowd - 0.8, 0, 1));
        }
        beat.strength *= least_crowded;
    }
    sortSlice(Beat, beats, {}, struct {
        fn isStronger(_: void, a: Beat, b: Beat) bool {
            return a.strength > b.strength;
        }
    }.isStronger);
    const best: []const Beat = beats[0 .. beats.len / 20];
    var sum: f32 = 0;
    for (best) |beat| {
        sum += beat.strength;
    }
    return .{ .strength = sum / _f32(best.len), .seconds = best[best.len / 2].seconds };
}

/// What a step costs at the end, beside one of an even world: the more there are around everybody, the more there is to
/// feel. Where all end up in one heap, a phone gets slow.
fn costOf(film: Film) f32 {
    const places: []const Vec2 = film.moment(film.momentCount() - 1);
    var felt: f32 = 0;
    for (places) |mine| {
        for (places) |other| {
            felt += _f32(@intFromBool(film.areNear(mine, other, 1)));
        }
    }
    return felt / _f32(film.count) / film.evenCrowd(1);
}

// ---- The search ----

fn lookAtShare(arena: Allocator, out: *Io.Writer, share: usize, shares: usize) !void {
    const size: Vec2 = usual.world();
    const count: u32 = usual.physics.count;
    const film: Film = .{ .size = size, .count = count, .places = try arena.alloc(Vec2, moment_count * count) };
    const scores: []f32 = try arena.alloc(f32, count);
    const promising = [_][]const Scored{
        try mostPromising(arena, runnerPromise, lives_of_a_sort),
        try mostPromising(arena, wheelPromise, lives_of_a_sort),
    };
    for (promising) |of_a_sort| {
        var turn: usize = share;
        while (turn < of_a_sort.len) : (turn += shares) {
            const seed: u32 = of_a_sort[turn].seed;
            watch(seed, film);
            const travel: f32 = travelOf(film, scores);
            const beat: Beat = try beatOf(film, arena);
            try out.print("{d} {d:.3} {d:.4} {d:.2}\n", .{ seed, travel, beat.strength, costOf(film) });
            try out.flush();
        }
    }
}

fn tellBest(
    io: Io,
    arena: Allocator,
    out: *Io.Writer,
    files: []const [:0]const u8,
) !void {
    var runners: ArrayList(Scored) = .empty;
    var wheels: ArrayList(Scored) = .empty;
    for (files) |file| {
        const lines: []const u8 = try Io.Dir.cwd().readFileAlloc(io, file, arena, .unlimited);
        var words = std.mem.tokenizeAny(u8, lines, " \n");
        while (words.next()) |word| {
            const seed: u32 = try parseInt(u32, word, 10);
            var numbers: [3]f32 = undefined;
            for (&numbers) |*number| {
                number.* = try parseFloat(f32, words.next() orelse return error.LineIsCut);
            }
            const travel: f32, const beat: f32, const cost: f32 = numbers;
            try runners.append(arena, .{ .seed = seed, .score = travel, .cost = cost });
            try wheels.append(arena, .{ .seed = seed, .score = beat, .cost = cost });
        }
    }
    try out.print("seed (score, cost of a step beside an even world)\n", .{});
    for ([_][]Scored{ runners.items, wheels.items }, [_][]const u8{ "fastest", "beat best" }) |found, title| {
        sortSlice(Scored, found, {}, Scored.isBetter);
        try out.print("{s}:", .{title});
        for (found[0..@min(found.len, 40)], 0..) |scored, index| {
            // A seed with the makings of both has lived twice, the same life, and is here twice, side by side.
            const is_again: bool = index > 0 and found[index - 1].seed == scored.seed;
            if (!is_again) {
                try out.print(" {d} ({d:.2}, {d:.1})", .{ scored.seed, scored.score, scored.cost });
            }
        }
        try out.print("\n", .{});
    }
}

/// `life_search look <share> <shares>` lets its share of the promising worlds live, a line for each. `life_search best
/// <file>...` puts the lines of all shares in order.
pub fn main(init: std.process.Init) !void {
    const arena: Allocator = init.arena.allocator();
    const arguments: []const [:0]const u8 = try init.minimal.args.toSlice(arena);
    var buffer: [4096]u8 = undefined;
    var writer: Io.File.Writer = Io.File.stdout().writerStreaming(init.io, &buffer);
    const out: *Io.Writer = &writer.interface;
    if (arguments.len == 4 and eql(u8, arguments[1], "look")) {
        const share: usize = try parseInt(usize, arguments[2], 10);
        const shares: usize = try parseInt(usize, arguments[3], 10);
        try lookAtShare(arena, out, share, shares);
    } else if (arguments.len > 2 and eql(u8, arguments[1], "best")) {
        try tellBest(init.io, arena, out, arguments[2..]);
    } else {
        return error.SayLookOrBest;
    }
    try out.flush();
}

test {
    // No test runs it, and the build of the tests compiles it all the same.
    _ = &main;
}

test "life_search: a link holds and runs, a runner likes itself, and a ring is as good as its weakest part" {
    var table: Table = @splat(@splat(.{ .pull = -1, .core = 0.2, .reach = 1 }));
    // Each goes after the next, which does not care for it.
    for ([_][2]usize{ .{ 0, 1 }, .{ 1, 2 }, .{ 2, 0 } }) |pair| {
        table[pair[0]][pair[1]].pull = 0.8;
        table[pair[1]][pair[0]].pull = -0.1;
        table[pair[0]][pair[0]].pull = 0.5;
    }
    try expectApproxEqAbs(0.7, link(&table, 0, 1), 1e-6);
    try expect(link(&table, 1, 0) < 0);
    try expectApproxEqAbs(0.7, wheelPromise(&table), 1e-6);
    try expectApproxEqAbs(3 * 0.5 + 3 * 0.7 * 0.5 / 2.0, runnerPromise(&table), 1e-6);
    // Friends hold, and do not run.
    table[1][0].pull = 0.8;
    try expectApproxEqAbs(0, link(&table, 0, 1), 1e-6);
    try expectApproxEqAbs(0, wheelPromise(&table), 1e-6);
    // The last one goes the other way round: a chain, and no ring.
    table[1][0].pull = -0.1;
    table[2][0].pull = -0.1;
    table[0][2].pull = 0.8;
    try expectApproxEqAbs(0, wheelPromise(&table), 1e-6);
}

/// Two blobs side by side, with a world to themselves.
const Couple = struct {
    /// What the first kind feels for the second, and the second for the first.
    after: f32,
    back: f32,
    /// What both feel for their own kind.
    own: f32 = 1,
    sizes: [2]u32 = .{ 100, 100 },

    /// How fast the two go after five seconds, in reaches a second.
    fn speed(couple: Couple) f32 {
        const count: u32 = couple.sizes[0] + couple.sizes[1];
        const world: Vec2 = .{ 8, 8 };
        var settings: Settings = .{ .physics = .{ .count = count } };
        settings.rules.kinds = 2;
        g.P = settings.params(life.layoutOf(count, world));
        var table: Table = @splat(@splat(.{ .pull = couple.own, .core = 0.2, .reach = 1 }));
        table[0][1].pull = couple.after;
        table[1][0].pull = couple.back;
        g.B.pairs = life_rules.packTable(table);
        var dice: Random.DefaultPrng = .init(7);
        const random: Random = dice.random();
        for (g.B.bodies[0..count], 0..) |*body, particle| {
            const kind: f32 = if (particle < couple.sizes[0]) 0 else 1;
            const from_middle: f32 = 0.2 * @sqrt(random.float(f32));
            const turns: f32 = random.float(f32);
            const x: f32 = 3.7 + 0.6 * kind + from_middle * cosTurns(turns);
            body.* = .{ x, 4 + from_middle * sinTurns(turns), kind, _f32(particle) };
        }
        const velocity: []Vec2 = g.B.velocity[0..count];
        @memset(velocity, .{ 0, 0 });
        @memset(&g.B.counts, 0);
        for (0..300) |_| {
            step(count);
        }
        return length(meanOf(velocity));
    }
};

test "life_search: a couple runs by the difference of its feelings, if it holds together and likes its own" {
    const slow: f32 = (Couple{ .after = 0.3, .back = -0.1 }).speed();
    try expectApproxEqAbs(0.415, slow, 0.005);
    // Twice the difference, twice the speed. And three quarters of it for 50 and 150: 50 x 150 / 200 instead of 50.
    const fast: f32 = (Couple{ .after = 0.5, .back = -0.3 }).speed();
    try expectApproxEqRel(2 * slow, fast, 0.03);
    const unequal: f32 = (Couple{ .after = 0.3, .back = -0.1, .sizes = .{ 50, 150 } }).speed();
    try expectApproxEqRel(0.75 * slow, unequal, 0.1);
    // Friends stay where they are. Where one flees harder than the other follows, the two part, and come to rest.
    const friends: f32 = (Couple{ .after = 0.1, .back = 0.1 }).speed();
    try expect(friends < 0.001);
    const parted: f32 = (Couple{ .after = 0.1, .back = -0.3 }).speed();
    try expect(parted < 0.1 * slow);
    // The fast ones again, but the chaser likes its own too little: it flows around the other, and that is the end.
    const swallowed: f32 = (Couple{ .after = 0.5, .back = -0.3, .own = 0.25 }).speed();
    try expect(swallowed < 0.1 * fast);
}

/// A made-up world: a hundred particles in each of two blobs, and three hundred on their own.
const Made = struct {
    film: Film,

    const blob_size: u32 = 100;

    /// `blobPlace` says where the blobs' particles are, from where they are in the blob, and the time. `gas_speed` is
    /// for the others, each its own way.
    fn init(
        arena: Allocator,
        gas_speed: f32,
        comptime blobPlace: fn (blob: usize, place: Vec2, seconds: f32) Vec2,
    ) !Made {
        const count: u32 = 5 * blob_size;
        const film: Film = .{
            .size = .{ 8, 8 },
            .count = count,
            .places = try arena.alloc(Vec2, moment_count * count),
        };
        var dice: Random.DefaultPrng = .init(1);
        const random: Random = dice.random();
        for (0..count) |particle| {
            const a: Vec2 = .{ random.float(f32), random.float(f32) };
            const blob: usize = particle / blob_size;
            const in_blob: Vec2 = splat2(0.3 * @sqrt(a[0])) * Vec2{ cosTurns(a[1]), sinTurns(a[1]) };
            // Two by two they go opposite ways, so that all together stay where they are.
            const side: f32 = if (particle % 2 == 0) 1 else -1;
            const angle_turns: f32 = _f32(particle / 2) * 0.381966;
            const gas_way: Vec2 =
                splat2(side * gas_speed) * Vec2{ cosTurns(angle_turns), sinTurns(angle_turns) };
            for (0..moment_count) |index| {
                const seconds: f32 = _f32(index) * moment_seconds;
                film.moment(index)[particle] = if (blob < 2)
                    Vec2{ 2, 2 + 4 * _f32(blob) } + blobPlace(blob, in_blob, seconds)
                else
                    a * film.size + gas_way * splat2(seconds);
            }
        }
        return .{ .film = film };
    }

    fn stays(_: usize, place: Vec2, _: f32) Vec2 {
        return place;
    }

    fn travels(blob: usize, place: Vec2, seconds: f32) Vec2 {
        return place + Vec2{ if (blob == 0) 0.5 * seconds else -0.5 * seconds, 0 };
    }

    fn drifts(_: usize, place: Vec2, seconds: f32) Vec2 {
        return place + Vec2{ 2 * seconds, 0 };
    }

    /// Once round in a second and a half, on its way somewhere.
    fn turns(blob: usize, place: Vec2, seconds: f32) Vec2 {
        const cos: f32 = cosTurns(seconds / 1.5);
        const sin: f32 = sinTurns(seconds / 1.5);
        const turned: Vec2 = .{ place[0] * cos - place[1] * sin, place[0] * sin + place[1] * cos };
        return travels(blob, turned, seconds);
    }

    fn swells(_: usize, place: Vec2, seconds: f32) Vec2 {
        return place * splat2(1 + 0.25 * sinTurns(seconds / 2));
    }

    /// Here and there, and never twice the same way.
    fn wanders(_: usize, place: Vec2, seconds: f32) Vec2 {
        return place + Vec2{ sinTurns(seconds * seconds / 40), cosTurns(seconds * seconds / 60) };
    }
};

test "life_search: blobs that get somewhere are fast; blobs that stay, a gas, and a drift of all are not" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const scores: []f32 = try arena.alloc(f32, 5 * Made.blob_size);
    const fast: Made = try .init(arena, 1, Made.travels);
    try expectApproxEqAbs(0.5, travelOf(fast.film, scores), 0.01);
    const still: Made = try .init(arena, 1, Made.stays);
    try expect(travelOf(still.film, scores) < 0.1);
    var drifting: Made = try .init(arena, 0, Made.drifts);
    for (0..moment_count) |index| {
        for (drifting.film.moment(index)[2 * Made.blob_size ..]) |*place| {
            place.* += Vec2{ 2 * _f32(index) * moment_seconds, 0 };
        }
    }
    try expect(travelOf(drifting.film, scores) < 0.01);
}

test "life_search: a step costs more where many are together" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const made: Made = try .init(arena, 0, Made.stays);
    // Of 500, a blob's 100 have each other and few else, in a world where 25 are around one on the mean.
    try expectApproxEqAbs(2.5, costOf(made.film), 0.3);
    const last: []Vec2 = made.film.moment(moment_count - 1);
    for (last, 0..) |*place, particle| {
        place.* = Vec2{ _f32(particle % 25) * 0.32, _f32(particle / 25) * 0.4 };
    }
    try expectApproxEqAbs(1, costOf(made.film), 0.1);
}

test "life_search: what turns and what swells has a beat, in its own time; what wanders and what is no blob has none" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const turning: Made = try .init(arena, 0.2, Made.turns);
    const turn: Beat = try beatOf(turning.film, arena);
    try expect(turn.strength > 0.3);
    try expectApproxEqAbs(1.5, turn.seconds, 0.11);
    const swelling: Made = try .init(arena, 0.2, Made.swells);
    const swell: Beat = try beatOf(swelling.film, arena);
    try expect(swell.strength > 0.05);
    try expectApproxEqAbs(2, swell.seconds, 0.11);
    const wandering: Made = try .init(arena, 0.2, Made.wanders);
    try expect((try beatOf(wandering.film, arena)).strength < 0.01);
    // The same turn, but each particle about a place of its own, far from the others.
    const alone: Made = try .init(arena, 0, Made.stays);
    for (0..moment_count) |index| {
        const seconds: f32 = _f32(index) * moment_seconds;
        for (alone.film.moment(index), 0..) |*place, particle| {
            const spread: Vec2 = .{ _f32(particle % 25) * 0.32, _f32(particle / 25) * 0.4 };
            place.* = spread + Vec2{ 0.3 * cosTurns(seconds / 1.5), 0.3 * sinTurns(seconds / 1.5) };
        }
    }
    try expect((try beatOf(alone.film, arena)).strength < 0.01);
}
