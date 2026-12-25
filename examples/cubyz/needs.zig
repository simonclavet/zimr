//! Hunger and cold, and all that is left of them: a line of text now and then.
//!
//! Nobody dies in this game. Whoever is hungry or cold walks as fast and sees as well as ever, and the game says it in
//! one line: "You are hungry." after 40 minutes without food, "You are cold." after a minute of night or of snow
//! without a fire or a roof. The line stands there for five seconds. With the first bite, or beside a fire, it goes at
//! once. Only these two lines and the save may ask for the numbers in here.
//!
//! The times are those of `src/notes/robot_oft_plan.md` (5.12). They are times of play and not of the world's clock,
//! for how long a day lasts is a setting.

const std = @import("std");
const zm = @import("zm");

const _f32 = zm._f32;
const clamp01 = zm.clamp01;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;

/// Hunger, or cold: how far it has come, and when the next line about it is due.
pub const Need = struct {
    /// For how long a line stands there, in seconds.
    const line_s: f32 = 5.0;

    /// From none of it to the first line, in seconds.
    first_s: f32,
    /// From one line to the next, in seconds.
    again_s: f32,
    /// From 0, none of it, to 1, where the hiker feels it. The save keeps this number.
    level: f32 = 0.0,
    /// For how many seconds no line comes. Whoever eats a handful of berries, or warms up for a moment, is not told
    /// again any sooner than whoever does nothing.
    quiet_s: f32 = 0.0,
    /// For how many seconds the line still stands there.
    shown_s: f32 = 0.0,

    pub fn isShown(self: *const Need) bool {
        return self.shown_s > 0.0;
    }

    /// Goes through `elapsed_s` seconds, in which `level` changes by `change`.
    fn step(self: *Need, change: f32, elapsed_s: f32) void {
        self.level = clamp01(self.level + change);
        self.quiet_s = @max(0.0, self.quiet_s - elapsed_s);
        self.shown_s = @max(0.0, self.shown_s - elapsed_s);
        if (self.level >= 1.0 and self.quiet_s <= 0.0) {
            self.quiet_s = self.again_s;
            self.shown_s = line_s;
        }
    }
};

/// How cold it is where the hiker is.
pub const Place = enum {
    /// Beside a fire, or under a roof.
    warm,
    /// Under the open sky, by day.
    mild,
    /// Under the open sky, at night or in the snow.
    cold,
};

/// What the hiker needs. `backcountry.BackcountryState.stepVitals` tells it where they are, `ClientApp` when they eat.
pub const Needs = struct {
    hunger: Need = .{ .first_s = 40.0 * 60.0, .again_s = 20.0 * 60.0 },
    cold: Need = .{ .first_s = 60.0, .again_s = 5.0 * 60.0 },

    /// Goes through `elapsed_s` seconds of play at such a place.
    pub fn step(self: *Needs, place: Place, elapsed_s: f32) void {
        self.hunger.step(elapsed_s / self.hunger.first_s, elapsed_s);
        const change_per_s: f32 = switch (place) {
            // Five seconds by a fire take all of it away.
            .warm => -1.0 / 5.0,
            .mild => -1.0 / self.cold.first_s,
            .cold => 1.0 / self.cold.first_s,
        };
        self.cold.step(change_per_s * elapsed_s, elapsed_s);
        if (place == .warm) {
            self.cold.shown_s = 0.0;
        }
    }

    /// The hiker eats something that fills them for `minutes`.
    pub fn eat(self: *Needs, minutes: f32) void {
        self.hunger.level = clamp01(self.hunger.level - 60.0 * minutes / self.hunger.first_s);
        self.hunger.shown_s = 0.0;
    }

    /// Takes both lines away: in creative mode nobody needs anything.
    pub fn hush(self: *Needs) void {
        self.hunger.shown_s = 0.0;
        self.cold.shown_s = 0.0;
    }
};

/// The lines about one need, as the player sees them. For the tests here and in `backcountry.zig`.
pub const Seen = struct {
    /// When each one came, in minutes.
    came_min: [16]f32 = @splat(0.0),
    /// How long each one stood there, in seconds.
    stood_s: [16]f32 = @splat(0.0),
    count: usize = 0,
    is_there: bool = false,

    pub fn look(self: *Seen, need: *const Need, now_s: f32, frame_s: f32) void {
        if (need.isShown() and !self.is_there) {
            self.came_min[self.count] = now_s / 60.0;
            self.count += 1;
        }
        self.is_there = need.isShown();
        if (self.is_there) {
            self.stood_s[self.count - 1] += frame_s;
        }
    }

    /// Whether they came at these minutes, give or take 15 seconds, and stood there for five seconds each.
    pub fn expectAt(self: *const Seen, minutes: []const f32) !void {
        try expectEqual(minutes.len, self.count);
        for (minutes, self.came_min[0..self.count], self.stood_s[0..self.count]) |wanted, came, stood| {
            try expectApproxEqAbs(wanted, came, 0.25);
            try expectApproxEqAbs(@as(f32, 5.0), stood, 0.3);
        }
    }
};

/// A hiker and what they are told.
const Player = struct {
    needs: Needs = .{},
    hunger: Seen = .{},
    cold: Seen = .{},
    now_s: f32 = 0.0,
    /// As long as the game waits from one look at the hiker's place to the next.
    frame_s: f32 = 0.25,

    fn spend(self: *Player, place: Place, minutes: f32) void {
        const frames: usize = @round(60.0 * minutes / self.frame_s);
        const from_s: f32 = self.now_s;
        for (1..frames + 1) |frame| {
            self.now_s = from_s + _f32(frame) * self.frame_s;
            self.needs.step(place, self.frame_s);
            self.hunger.look(&self.needs.hunger, self.now_s, self.frame_s);
            self.cold.look(&self.needs.cold, self.now_s, self.frame_s);
        }
    }
};

test "the lines come when the plan says, at any frame rate, and stand there for five seconds" {
    for ([_]f32{ 1.0 / 144.0, 1.0 / 60.0, 0.1, 0.25 }) |frame_s| {
        // Fifteen minutes of day, a night of twelve and a day of an hour.
        var player: Player = .{ .frame_s = frame_s };
        player.spend(.mild, 15.0);
        player.spend(.cold, 12.0);
        player.spend(.mild, 63.0);
        try player.hunger.expectAt(&.{ 40.0, 60.0, 80.0 });
        try player.cold.expectAt(&.{ 16.0, 21.0, 26.0 });
    }
}

test "a meal fills for as long as the plan says, and one bite takes the line away" {
    // Eaten ten minutes after the first line: a rabbit fills for 40 minutes, a fish for 20. A handful of berries fills
    // for 7, and the next line comes no sooner for it than after nothing at all.
    for ([_]f32{ 40.0, 20.0, 7.0, 0.0 }, [_]f32{ 90.0, 70.0, 60.0, 60.0 }) |minutes, next_min| {
        var player: Player = .{};
        player.spend(.mild, 50.0);
        player.needs.eat(minutes);
        player.spend(.mild, next_min - 49.0);
        try player.hunger.expectAt(&.{ 40.0, next_min });
    }

    var hungry: Player = .{};
    hungry.spend(.mild, 40.0 + 2.0 / 60.0);
    try expect(hungry.needs.hunger.isShown());
    hungry.needs.eat(7.0);
    try expect(!hungry.needs.hunger.isShown());

    // Nobody eats ahead: whoever is full is hungry 40 minutes later, however much there was.
    var full: Player = .{};
    full.spend(.mild, 10.0);
    full.needs.eat(40.0);
    full.needs.eat(40.0);
    full.spend(.mild, 41.0);
    try full.hunger.expectAt(&.{50.0});
}

test "the line about the cold goes beside a fire, and a moment there brings the next one no sooner" {
    var player: Player = .{};
    player.spend(.cold, 62.0 / 60.0);
    try expect(player.needs.cold.isShown());
    player.spend(.warm, 1.0 / 60.0);
    try expect(!player.needs.cold.isShown());

    // After ten seconds by the fire out into the night again: the next line comes five minutes after the first.
    player.spend(.warm, 9.0 / 60.0);
    try expectEqual(0.0, player.needs.cold.level);
    player.spend(.cold, 6.0);
    try expectEqual(2, player.cold.count);
    try expectApproxEqAbs(6.0, player.cold.came_min[1], 0.25);

    // A longer rest, and it is a minute that counts again.
    player.spend(.warm, 5.0);
    const out_min: f32 = player.now_s / 60.0;
    player.spend(.cold, 2.0);
    try expectEqual(3, player.cold.count);
    try expectApproxEqAbs(out_min + 1.0, player.cold.came_min[2], 0.25);

    // Whoever sits by the fire all night and walks by day never hears of it.
    var warm: Player = .{};
    warm.spend(.warm, 20.0);
    warm.spend(.mild, 20.0);
    try expectEqual(0, warm.cold.count);
}
