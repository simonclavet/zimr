//! What the player's hands do, and how long it takes them.
//!
//! There is one pair of hands, and they do one thing at a time: a blow, a cube set down, a bite to eat, a flag tied on.
//! Each takes its time, and nothing else begins before it is over, so a finger that hammers on a button gets no further
//! than one that stays on it. `cubyz.zig` tells them in each frame what the buttons ask for (`Hands.step`), and does
//! what they have come to. How much of a cube one blow takes is here too (`shareOfBlow`), and what blows have left of
//! the cubes that still stand (`Marks`).
//!
//! The times are Minecraft's, or close to them, for what there is in both games: 0.6 s for a swing of a blade, 1.6 s
//! for a meal, four cubes set down in a second; with bare hands 0.7 s for a cube of soil, close to 3 s for one of a
//! trunk and 7 s for one of stone; with a pickaxe a good second for stone.
//!
//! Nothing here asks the engine, so the tests play whole seconds of hammering natively.

const std = @import("std");
const zm = @import("zm");
const items = @import("items.zig");
const voxel = @import("voxel.zig");

const EnumArray = std.EnumArray;
const _f32 = zm._f32;
const clamp = zm.clamp;
const copyForwards = std.mem.copyForwards;
const eql = std.mem.eql;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// The buttons that ask something of the hands: the mouse's left one and the thumbs' HIT, its right one and USE, the E
/// key and TAKE.
pub const Button = enum { hit, use, take };

/// One thing the hands do, and its times.
pub const Act = struct {
    pub const Kind = enum {
        blow,
        strike_match,
        set_cube,
        lay_down,
        take,
        eat,
        tie_flag,
        set_trap,
        make_snare,
        dismantle_snare,
        strip_bark,
        twist_cord,
    };

    kind: Kind,
    /// From its beginning to its effect, in seconds.
    lands_s: f32,
    /// From its beginning until the hands are free again, in seconds.
    lasts_s: f32,
    /// Whether it comes to nothing once the button is let go, or once it cannot be done there any more. All that takes
    /// longer than a blow is like that, so that nobody eats or gives away a thing by a slip of the finger.
    needs_holding: bool = false,

    pub const strike_match: Act = .{ .kind = .strike_match, .lands_s = 0.30, .lasts_s = 0.75 };
    /// A cube out of the pack. It lies there at once; the time is what the next one waits.
    pub const set_cube: Act = .{ .kind = .set_cube, .lands_s = 0.0, .lasts_s = 0.25 };
    /// A piece of wood, a stone or raw food.
    pub const lay_down: Act = .{ .kind = .lay_down, .lands_s = 0.0, .lasts_s = 0.35 };
    pub const take: Act = .{ .kind = .take, .lands_s = 0.0, .lasts_s = 0.25 };
    pub const eat_meal: Act = .{ .kind = .eat, .lands_s = 1.6, .lasts_s = 1.6, .needs_holding = true };
    pub const eat_berries: Act = .{ .kind = .eat, .lands_s = 0.8, .lasts_s = 0.8, .needs_holding = true };
    pub const tie_flag: Act = .{ .kind = .tie_flag, .lands_s = 0.8, .lasts_s = 0.8, .needs_holding = true };
    pub const set_trap: Act = .{ .kind = .set_trap, .lands_s = 1.5, .lasts_s = 1.5, .needs_holding = true };
    /// Deliberate in-place tying of a ground pile (`2 twigs + 1 bark cord`) into an anchored snare (3.5 s).
    pub const make_snare: Act = .{ .kind = .make_snare, .lands_s = 3.5, .lasts_s = 3.5, .needs_holding = true };
    /// Untying an unused armed snare in place (cord frayed/lost, twigs dropped loose).
    pub const dismantle_snare: Act = .{
        .kind = .dismantle_snare,
        .lands_s = 1.2,
        .lasts_s = 1.2,
        .needs_holding = true,
    };
    /// Deliberate stripping of inner bark from a living trunk to twist into a physical bark cord.
    pub const strip_bark: Act = .{ .kind = .strip_bark, .lands_s = 2.4, .lasts_s = 2.4, .needs_holding = true };
    /// Twisting gathered plant fiber into a physical loose bark cord on the ground.
    pub const twist_cord: Act = .{ .kind = .twist_cord, .lands_s = 1.6, .lasts_s = 1.6, .needs_holding = true };

    /// A blow that the next one can follow after `pace_s`. It meets what it is aimed at while the arm is farthest out.
    pub fn blow(pace_s: f32) Act {
        return .{ .kind = .blow, .lands_s = 0.4 * pace_s, .lasts_s = pace_s };
    }
};

/// What a button asks of the hands in this frame.
pub const Ask = struct {
    /// What it begins, with the thing in hand and what is before the eyes now. Null where that is nothing.
    act: ?Act = null,
    /// Whether it begins the same again for as long as it is held.
    goes_on: bool = false,
    is_pressed: bool = false,
    is_down: bool = false,
};

/// What all the buttons ask for in this frame.
pub const Asks = EnumArray(Button, Ask);

/// What a frame brings.
pub const News = struct {
    /// What the hands begin in it.
    begun: ?Act = null,
    /// What has its effect in it.
    landed: ?Act = null,
    /// Whether what landed is what the button was pressed for, and not what a held button went on with.
    is_first: bool = false,
};

/// How early a tap may come, in seconds: it waits for the hands that long. One that comes earlier is forgotten, so
/// that nothing happens long after the finger has stopped.
const longest_wait_s: f32 = 0.3;

/// The pair of hands.
pub const Hands = struct {
    /// What has become of the last press of a button.
    const Press = struct {
        const State = enum {
            /// Let go. A button that was down before the hands could see it is like that too, and does nothing.
            over,
            /// Not answered yet: for as long as the button is held, or for a moment after a tap.
            waits,
            /// Answered with `kind`, and the button is still down.
            answered,
        };

        state: State = .over,
        kind: Act.Kind = .blow,
        age_s: f32 = 0.0,
    };

    /// What the hands are at.
    const Work = struct {
        act: Act,
        button: Button,
        is_first: bool,
        age_s: f32,
        has_landed: bool = false,

        /// Has its effect in this frame if the time for it has come, unless another act had its own in the same frame.
        fn land(work: *Work, news: *News) void {
            if (work.has_landed or news.landed != null or work.age_s < work.act.lands_s) {
                return;
            }
            work.has_landed = true;
            news.landed = work.act;
            news.is_first = work.is_first;
        }
    };

    work: ?Work = null,
    presses: EnumArray(Button, Press) = .initFill(.{}),

    /// Drops what they are at and forgets every button: a menu has opened.
    pub fn letGo(self: *Hands) void {
        self.* = .{};
    }

    /// What they are at that takes longer than a blow, for the arm and the sounds that go with it.
    pub fn longWork(self: *const Hands) ?Act.Kind {
        const work: Work = self.work orelse return null;
        return if (work.act.needs_holding) work.act.kind else null;
    }

    /// Completion fraction `[0, 1]` of the active hold action, or `null` when idle / instant.
    pub fn workProgress(self: *const Hands) ?f32 {
        const work: Work = self.work orelse return null;
        if (!work.act.needs_holding or work.act.lands_s <= 1e-4) {
            return null;
        }
        return clamp(work.age_s / work.act.lands_s, 0.0, 1.0);
    }

    /// Goes through a frame that came `elapsed_s` after the last one, with what each button asks for now. One act at
    /// most has its effect in a frame, however long that was.
    pub fn step(self: *Hands, asks: Asks, elapsed_s: f32) News {
        for (std.enums.values(Button)) |button| {
            const ask: Ask = asks.get(button);
            const press: *Press = self.presses.getPtr(button);
            press.age_s += elapsed_s;
            if (ask.is_pressed) {
                press.* = .{ .state = .waits };
            } else if (!ask.is_down and (press.state == .answered or press.age_s > longest_wait_s)) {
                press.state = .over;
            }
        }

        var news: News = .{};
        // What the act before has left of this frame. The next one begins with it, so that the pace is the same at any
        // frame rate.
        var left_s: f32 = 0.0;
        if (self.work) |*work| {
            const ask: Ask = asks.get(work.button);
            const is_dropped: bool = work.act.needs_holding and
                !(ask.is_down and std.meta.eql(ask.act, @as(?Act, work.act)));
            work.age_s += elapsed_s;
            if (is_dropped) {
                // Still held, the button begins afresh as soon as it can be done again.
                self.presses.getPtr(work.button).state = if (ask.is_down) .waits else .over;
                self.work = null;
            } else {
                work.land(&news);
                if (work.age_s >= work.act.lasts_s) {
                    left_s = work.age_s - work.act.lasts_s;
                    self.work = null;
                }
            }
        }
        if (self.work == null) {
            news.begun = self.begin(asks, left_s);
        }
        if (self.work) |*work| {
            work.land(&news);
        }
        return news;
    }

    /// Begins what a new press asks for, or else what a held button goes on with. That is the same thing only: whoever
    /// has lit a fire with their last match does not dig on with the button still down.
    fn begin(self: *Hands, asks: Asks, left_s: f32) ?Act {
        for ([_]Press.State{ .waits, .answered }) |state| {
            for (std.enums.values(Button)) |button| {
                const ask: Ask = asks.get(button);
                const press: *Press = self.presses.getPtr(button);
                const act: Act = ask.act orelse continue;
                const is_wanted: bool = state == .waits or (ask.goes_on and act.kind == press.kind);
                if (press.state != state or !is_wanted) {
                    continue;
                }
                press.state = .answered;
                press.kind = act.kind;
                self.work = .{
                    .act = act,
                    .button = button,
                    .is_first = state == .waits,
                    .age_s = @min(left_s, act.lasts_s),
                };
                return act;
            }
        }
        return null;
    }
};

/// What a blow is struck with: a tool out of the forge, the machete, or the hand, with whatever else is in it.
pub const Striker = union(enum) {
    hand,
    machete,
    forged: items.ProceduralTool,

    /// From one blow to the next, in seconds.
    pub fn paceS(striker: Striker) f32 {
        return switch (striker) {
            .hand => 0.35,
            .machete => 0.60,
            .forged => |tool| clamp(0.55 / tool.swing_speed, 0.30, 0.90),
        };
    }
};

/// What a cube is made of, as far as a blow is concerned.
pub const Stuff = enum {
    growth,
    /// And whatever else breaks as easily: sand, snow, gravel, glass, a torch.
    soil,
    wood,
    stone,

    pub fn of(kinds: *const voxel.BuiltInBlocks, block_type: u16) Stuff {
        if (kinds.isGrowth(block_type)) {
            return .growth;
        }
        if (kinds.isTrunk(block_type) or block_type == kinds.oak_planks or block_type == kinds.oak_fence) {
            return .wood;
        }
        const stones = [_]u16{
            kinds.stone,    kinds.mossy_stone, kinds.cobblestone, kinds.coal_ore,
            kinds.iron_ore, kinds.gold_ore,    kinds.bedrock,
        };
        for (stones) |stone| {
            if (block_type == stone) {
                return .stone;
            }
        }
        return .soil;
    }
};

/// The share of a whole cube of `block_type` that one blow takes: 1 or more where it goes with the first.
pub fn shareOfBlow(
    striker: Striker,
    blocks: *const voxel.BlockRegistry,
    block_type: u16,
) f32 {
    const spec: voxel.BlockSpec = blocks.blockSpec(block_type);
    const stuff: Stuff = .of(&blocks.built_ins, block_type);
    const strength: f32 = switch (striker) {
        .hand => switch (stuff) {
            .growth, .soil => 3.4,
            .wood => 1.5,
            .stone => 0.8,
        },
        .machete => switch (stuff) {
            .growth, .wood => 5.0,
            .soil => 3.4,
            .stone => 1.3,
        },
        // Made to split stone, it takes little of wood, which gives way.
        .forged => |tool| if (stuff == .wood) tool.damage / 3.0 else @max(0.8, tool.blockDamageAgainst(spec)),
    };
    return strength / spec.block_health;
}

/// Cubes that have been struck and still stand. A cube does not heal: whoever slips off a trunk, or puts a blow into
/// the one beside it, finds the first as they left it. Only the last few are kept.
pub const Marks = struct {
    pub const most: usize = 8;
    /// A cube with less than this share left goes with the blow: nobody strikes once more for a crumb.
    const crumb: f32 = 0.05;

    pub const Mark = struct {
        block: [3]i32,
        /// What stood there when it was struck. Another block in the same place has no marks.
        block_type: u16,
        /// The side that was struck last, as a step out of the cube.
        side: [3]i32,
        /// The share of it that is gone.
        taken: f32,
    };

    /// The one struck last comes last.
    list: [most]Mark = undefined,
    count: usize = 0,

    pub fn slice(self: *const Marks) []const Mark {
        return self.list[0..self.count];
    }

    /// Takes `share` from the cube at `block`, and says whether that was the last of it.
    pub fn strike(
        self: *Marks,
        block: [3]i32,
        block_type: u16,
        side: [3]i32,
        share: f32,
    ) bool {
        var taken: f32 = share;
        for (self.slice(), 0..) |mark, index| {
            if (eql(i32, &mark.block, &block)) {
                taken += if (mark.block_type == block_type) mark.taken else 0.0;
                self.remove(index);
                break;
            }
        }
        if (taken > 1.0 - crumb) {
            return true;
        }
        if (self.count == most) {
            self.remove(0);
        }
        self.list[self.count] = .{ .block = block, .block_type = block_type, .side = side, .taken = taken };
        self.count += 1;
        return false;
    }

    fn remove(self: *Marks, index: usize) void {
        copyForwards(Mark, self.list[index .. self.count - 1], self.list[index + 1 .. self.count]);
        self.count -= 1;
    }
};

// ---- Tests ----

/// Only HIT asks for something.
fn hitAsks(ask: Ask) Asks {
    return Asks.init(.{ .hit = ask, .use = .{}, .take = .{} });
}

/// How many times `act` has its effect in `whole_s` seconds of frames of `frame_s`, with a button that is held, or
/// pressed anew every `press_every_s` seconds and let go at once.
fn countActs(act: Act, whole_s: f32, frame_s: f32, press_every_s: ?f32) u32 {
    var hands: Hands = .{};
    var acts: u32 = 0;
    var next_press_s: f32 = 0.0;
    var frame: u32 = 0;
    while (_f32(frame) * frame_s < whole_s) : (frame += 1) {
        var ask: Ask = .{ .act = act, .goes_on = true, .is_pressed = frame == 0, .is_down = true };
        if (press_every_s) |every_s| {
            ask.is_pressed = _f32(frame) * frame_s >= next_press_s;
            ask.is_down = ask.is_pressed;
            next_press_s += if (ask.is_pressed) every_s else 0.0;
        }
        acts += @intFromBool(hands.step(hitAsks(ask), frame_s).landed != null);
    }
    return acts;
}

test "a finger that hammers on a button gets no further than one that stays on it" {
    const acts = [_]Act{ .blow(0.35), .blow(0.43), .blow(0.60), .set_cube, .lay_down, .take, .strike_match };
    for (acts) |act| {
        const held: u32 = countActs(act, 12.0, 1.0 / 60.0, null);
        // As many as there is room for, and the first at once.
        try expectApproxEqAbs(12.0 / act.lasts_s, _f32(held), 1.0);
        // From 30 taps in a second, more than any finger makes, down to 4.
        for ([_]f32{ 1.0 / 30.0, 0.05, 0.08, 0.10, 0.125, 0.16, 0.20, 0.25 }) |every_s| {
            const tapped: u32 = countActs(act, 12.0, 1.0 / 60.0, every_s);
            try expect(tapped <= held);
            // And not much less far: a tap that comes a little early is not lost.
            try expect(tapped * 10 >= held * 8);
        }
    }
}

test "the pace is the same at any frame rate" {
    for ([_]Act{ .blow(0.35), .blow(0.60), .set_cube }) |act| {
        for ([_]f32{ 1.0 / 240.0, 1.0 / 144.0, 1.0 / 60.0, 1.0 / 24.0, 1.0 / 11.0 }) |frame_s| {
            try expectApproxEqAbs(20.0 / act.lasts_s, _f32(countActs(act, 20.0, frame_s, null)), 1.0);
        }
    }
    // A frame of a quarter of a second, the longest the game counts, is not made up for with two blows.
    try expect(countActs(.blow(0.35), 20.0, 0.25, null) <= 58);
}

test "a blow meets its aim while the arm is out, and a cube lies there at once" {
    const blow: Ask = .{ .act = .blow(0.60), .is_pressed = true, .is_down = true };
    const held_on: Ask = .{ .act = .blow(0.60), .is_down = true };
    var hands: Hands = .{};
    var news: News = hands.step(hitAsks(blow), 0.01);
    try expectEqual(Act.Kind.blow, news.begun.?.kind);
    try expect(news.landed == null);
    news = hands.step(hitAsks(held_on), 0.23);
    try expect(news.landed == null and news.begun == null);
    news = hands.step(hitAsks(held_on), 0.02);
    try expectEqual(Act.Kind.blow, news.landed.?.kind);
    try expect(news.is_first);
    // It has its effect once, and it does not go on where there is nothing more to strike.
    for (0..200) |_| {
        news = hands.step(hitAsks(held_on), 0.01);
        try expect(news.landed == null and news.begun == null);
    }

    hands = .{};
    news = hands.step(hitAsks(.{ .act = .set_cube, .is_pressed = true }), 0.01);
    try expectEqual(Act.Kind.set_cube, news.begun.?.kind);
    try expectEqual(Act.Kind.set_cube, news.landed.?.kind);

    // Held on where there is more to strike, it strikes again, and only the first blow is what it was pressed for.
    hands = .{};
    _ = hands.step(hitAsks(.{ .act = .blow(0.60), .goes_on = true, .is_pressed = true, .is_down = true }), 0.01);
    var blows: u32 = 0;
    var first_blows: u32 = 0;
    for (0..200) |_| {
        news = hands.step(hitAsks(.{ .act = .blow(0.60), .goes_on = true, .is_down = true }), 0.01);
        blows += @intFromBool(news.landed != null);
        first_blows += @intFromBool(news.is_first);
    }
    try expectEqual(@as(u32, 3), blows);
    try expectEqual(@as(u32, 1), first_blows);
}

test "a tap that comes a little early waits, and one that comes far too early is forgotten" {
    const tap: Ask = .{ .act = .blow(0.60), .is_pressed = true, .is_down = true };
    const let_go: Ask = .{ .act = .blow(0.60) };
    // How long after the first tap the second one comes, and whether a second blow follows.
    const Case = struct { second_tap_s: f32, blows: u32 };
    for ([_]Case{ .{ .second_tap_s = 0.45, .blows = 2 }, .{ .second_tap_s = 0.10, .blows = 1 } }) |case| {
        var hands: Hands = .{};
        var blows: u32 = 0;
        for (0..300) |frame| {
            const at_s: f32 = _f32(frame) * 0.01;
            const is_tap: bool = frame == 0 or @abs(at_s - case.second_tap_s) < 0.005;
            blows += @intFromBool(hands.step(hitAsks(if (is_tap) tap else let_go), 0.01).landed != null);
        }
        try expectEqual(case.blows, blows);
    }
}

test "what takes long comes to nothing when the button is let go, and begins anew" {
    const holds: Ask = .{ .act = .eat_meal, .is_down = true };
    var hands: Hands = .{};
    _ = hands.step(hitAsks(.{ .act = .eat_meal, .is_pressed = true, .is_down = true }), 0.01);
    for (0..150) |_| {
        try expect(hands.step(hitAsks(holds), 0.01).landed == null);
        try expectEqual(Act.Kind.eat, hands.longWork().?);
    }
    // Let go a tenth of a second too early: nothing is eaten, and the hands are free at once.
    try expect(hands.step(hitAsks(.{ .act = .eat_meal }), 0.01).landed == null);
    try expect(hands.longWork() == null);

    // Held to the end: one meal, and no second one for a finger that stays.
    _ = hands.step(hitAsks(.{ .act = .eat_meal, .is_pressed = true, .is_down = true }), 0.01);
    var meals: u32 = 0;
    for (0..1000) |_| {
        meals += @intFromBool(hands.step(hitAsks(holds), 0.01).landed != null);
    }
    try expectEqual(@as(u32, 1), meals);

    // The eyes slip off the trunk while the flag is tied, and come back: it takes the whole time once more.
    _ = hands.step(hitAsks(.{ .act = .tie_flag, .is_pressed = true, .is_down = true }), 0.01);
    for (0..70) |_| {
        try expect(hands.step(hitAsks(.{ .act = .tie_flag, .is_down = true }), 0.01).landed == null);
    }
    try expect(hands.step(hitAsks(.{ .is_down = true }), 0.01).landed == null);
    for (0..75) |_| {
        try expect(hands.step(hitAsks(.{ .act = .tie_flag, .is_down = true }), 0.01).landed == null);
    }
    var flags: u32 = 0;
    for (0..20) |_| {
        flags += @intFromBool(hands.step(hitAsks(.{ .act = .tie_flag, .is_down = true }), 0.01).landed != null);
    }
    try expectEqual(@as(u32, 1), flags);
}

test "one pair of hands does one thing at a time, and a held button goes on only with what it began" {
    var hands: Hands = .{};
    // Both buttons are held: a cube is set down only between two blows, never during one.
    var asks: Asks = .init(.{
        .hit = .{ .act = .blow(0.60), .goes_on = true, .is_pressed = true, .is_down = true },
        .use = .{},
        .take = .{},
    });
    _ = hands.step(asks, 0.01);
    asks.getPtr(.hit).is_pressed = false;
    asks.set(.use, .{ .act = .set_cube, .is_pressed = true, .is_down = true });
    var cube_after_s: f32 = 0.0;
    for (1..200) |frame| {
        const news: News = hands.step(asks, 0.01);
        asks.getPtr(.use).is_pressed = false;
        if (news.landed != null and news.landed.?.kind == .set_cube) {
            cube_after_s = _f32(frame) * 0.01;
            break;
        }
    }
    try expectApproxEqAbs(0.60, cube_after_s, 0.02);
    // The blows go on after it.
    var blows: u32 = 0;
    for (0..300) |_| {
        blows += @intFromBool(hands.step(asks, 0.01).landed != null);
    }
    try expect(blows >= 4);

    // The last match has lit the wood, and the empty hand would dig on with the button that is still down.
    hands = .{};
    _ = hands.step(hitAsks(.{ .act = .strike_match, .is_pressed = true, .is_down = true }), 0.01);
    var matches: u32 = 0;
    for (0..60) |_| {
        const news: News = hands.step(hitAsks(.{ .act = .strike_match, .is_down = true }), 0.01);
        matches += @intFromBool(news.landed != null);
    }
    try expectEqual(@as(u32, 1), matches);
    for (0..300) |_| {
        const news: News = hands.step(hitAsks(.{ .act = .blow(0.35), .goes_on = true, .is_down = true }), 0.01);
        try expect(news.begun == null);
    }

    // A menu opens in the middle of the digging: a button that is still down when it closes does nothing.
    const digs_on: Asks = hitAsks(.{ .act = .blow(0.35), .goes_on = true, .is_down = true });
    hands = .{};
    _ = hands.step(hitAsks(.{ .act = .blow(0.35), .goes_on = true, .is_pressed = true, .is_down = true }), 0.01);
    blows = 0;
    for (0..100) |_| {
        blows += @intFromBool(hands.step(digs_on, 0.01).landed != null);
    }
    try expect(blows >= 2);
    hands.letGo();
    for (0..300) |_| {
        const news: News = hands.step(digs_on, 0.01);
        try expect(news.begun == null and news.landed == null);
    }
}

test "a cube takes about as long as in Minecraft, and the right tool is the fast one" {
    var blocks: voxel.BlockRegistry = .init(testing_allocator);
    defer blocks.deinit();
    try blocks.registerBuiltInBlocks();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    try item_reg.registerBuiltInItems(&blocks);
    const stick: items.ItemId = item_reg.built_ins.stick;
    const pickaxe: Striker = .{ .forged = item_reg.forgeTool(0xABC, item_reg.built_ins.iron_ingot, stick, stick) };

    const kinds: voxel.BuiltInBlocks = blocks.built_ins;
    // How many blows, and between which two times in seconds.
    const Case = struct { striker: Striker, block: u16, blows: u32, least_s: f32, most_s: f32 };
    const cases = [_]Case{
        // Minecraft, by hand: dirt 0.75 s, a log 3 s, stone 7.5 s.
        .{ .striker = .hand, .block = kinds.dirt, .blows = 2, .least_s = 0.65, .most_s = 0.80 },
        .{ .striker = .hand, .block = kinds.oak_log, .blows = 8, .least_s = 2.4, .most_s = 3.2 },
        .{ .striker = .hand, .block = kinds.stone, .blows = 19, .least_s = 6.5, .most_s = 7.6 },
        .{ .striker = .hand, .block = kinds.oak_leaves, .blows = 1, .least_s = 0.3, .most_s = 0.4 },
        // Stone with a pickaxe of wood 1.15 s, of iron 0.4 s.
        .{ .striker = pickaxe, .block = kinds.stone, .blows = 3, .least_s = 0.8, .most_s = 1.4 },
        .{ .striker = pickaxe, .block = kinds.dirt, .blows = 1, .least_s = 0.3, .most_s = 0.5 },
        .{ .striker = pickaxe, .block = kinds.oak_log, .blows = 6, .least_s = 2.0, .most_s = 2.8 },
        // A log with an axe of wood 1.5 s.
        .{ .striker = .machete, .block = kinds.oak_log, .blows = 3, .least_s = 1.4, .most_s = 2.0 },
        .{ .striker = .machete, .block = kinds.dead_log, .blows = 2, .least_s = 1.0, .most_s = 1.4 },
        .{ .striker = .machete, .block = kinds.oak_leaves, .blows = 1, .least_s = 0.5, .most_s = 0.7 },
        // A blade is no better on stone than the hand.
        .{ .striker = .machete, .block = kinds.stone, .blows = 12, .least_s = 6.5, .most_s = 7.6 },
    };
    for (cases) |case| {
        var marks: Marks = .{};
        const share: f32 = shareOfBlow(case.striker, &blocks, case.block);
        var blows: u32 = 1;
        while (blows < 100 and !marks.strike(.{ 1, 2, 3 }, case.block, .{ 0, 0, 1 }, share)) {
            blows += 1;
        }
        try expectEqual(case.blows, blows);
        const whole_s: f32 = _f32(blows) * case.striker.paceS();
        try expect(whole_s >= case.least_s and whole_s <= case.most_s);
        // Nothing is left of the cube, nor of what was known about it.
        try expectEqual(@as(usize, 0), marks.count);
    }
}

test "a cube keeps its marks while others are struck, and another block in its place has none" {
    var marks: Marks = .{};
    const up: [3]i32 = .{ 0, 0, 1 };
    const east: [3]i32 = .{ 1, 0, 0 };
    try expect(!marks.strike(.{ 5, 5, 5 }, 7, up, 0.4));
    try expect(!marks.strike(.{ 6, 5, 5 }, 7, up, 0.4));
    try expect(!marks.strike(.{ 5, 5, 5 }, 7, east, 0.4));
    // The one struck last is the last one, with the side it was struck on.
    try expectEqual(@as(usize, 2), marks.count);
    const last: Marks.Mark = marks.slice()[1];
    try expectApproxEqAbs(0.8, last.taken, 1.0e-5);
    try expectEqual(east, last.side);
    try expect(marks.strike(.{ 5, 5, 5 }, 7, up, 0.4));
    try expectEqual(@as(usize, 1), marks.count);

    // Somebody has put another block where the second one stood.
    try expect(!marks.strike(.{ 6, 5, 5 }, 9, up, 0.7));
    try expectApproxEqAbs(0.7, marks.slice()[0].taken, 1.0e-5);

    // With more cubes than there is room for, the one struck longest ago is whole again.
    for (0..Marks.most) |which| {
        try expect(!marks.strike(.{ @intCast(which), 0, 0 }, 7, up, 0.5));
    }
    try expectEqual(Marks.most, marks.count);
    try expect(!marks.strike(.{ 6, 5, 5 }, 9, up, 0.7));
    try expect(marks.strike(.{ Marks.most - 1, 0, 0 }, 7, up, 0.5));
}
