//! The chat's history: the last lines that came, each with its age. `game_ui.zig` draws them all while the player
//! types; at other times a touch screen, which has no room to spare, shows only what just came.
//!
//! Plain data that never asks the engine, so its tests run natively.

const std = @import("std");

const bufPrint = std.fmt.bufPrint;
const eql = std.mem.eql;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;

/// Seconds a touch screen shows a line after it came.
const glance_sec: f32 = 8.0;
/// How many lines a touch screen shows at once.
const glance_line_count: usize = 3;

/// The first line, for a keyboard. `#rrggbb` colours what follows it, up to `##`.
const greeting_for_keys: []const u8 = "#78d48c[Outfirst Trails]## Walk into the woods, clear a place, light a fire. " ++
    "#ffcf5cI## Pack, #ffcf5cE## Pick up, #ffcf5cT## Chat, #ffcf5cEsc## Host Co-op.";
/// The first line, for thumbs, which have buttons for all that and only commands left to learn. A day has 24000 ticks,
/// and its noon is at 6000. Each comma is in its word's colour: a line breaks between two colours.
const greeting_for_thumbs: []const u8 = "#78d48c[Outfirst Trails]## Commands: #ffcf5c/time 6000## (noon), " ++
    "#ffcf5c/tp x y z,## #ffcf5c/stats,## #ffcf5c/seed##";

/// One line, stored inline.
pub const ChatLine = struct {
    buf: [192]u8 = @splat(0),
    len: usize = 0,
    /// Seconds since it came.
    age_sec: f32 = 0.0,

    fn init(text: []const u8, age_sec: f32) ChatLine {
        var line: ChatLine = .{ .len = @min(text.len, 192), .age_sec = age_sec };
        @memcpy(line.buf[0..line.len], text[0..line.len]);
        return line;
    }

    pub fn slice(self: *const ChatLine) []const u8 {
        return self.buf[0..self.len];
    }
};

/// The last twelve lines, oldest first.
pub const ChatLog = struct {
    lines: [12]ChatLine = @splat(.{}),
    count: usize = 0,

    /// A history that begins with the greeting. It is old from the start, so that a touch screen, which it does not
    /// concern, shows it only when the chat is open.
    pub fn init() ChatLog {
        var log: ChatLog = .{ .count = 1 };
        log.lines[0] = ChatLine.init(greeting_for_keys, glance_sec);
        return log;
    }

    /// Adds a line; when the history is full, the oldest makes room.
    pub fn push(self: *ChatLog, text: []const u8) void {
        if (self.count == self.lines.len) {
            for (self.lines[0 .. self.lines.len - 1], self.lines[1..]) |*older, newer| {
                older.* = newer;
            }
            self.count -= 1;
        }
        self.lines[self.count] = ChatLine.init(text, 0.0);
        self.count += 1;
    }

    pub fn tick(self: *ChatLog, delta_seconds: f32) void {
        for (self.lines[0..self.count]) |*line| {
            line.age_sec += delta_seconds;
        }
    }

    /// The first of the lines a touch screen shows while nobody types: the last three at most, each for a while after
    /// it came. `count` when there is none.
    pub fn firstAtAGlance(self: *const ChatLog) usize {
        var first: usize = self.count;
        while (first > 0 and self.count - first < glance_line_count) {
            if (self.lines[first - 1].age_sec >= glance_sec) {
                break;
            }
            first -= 1;
        }
        return first;
    }

    /// The first finger on the screen turns the greeting's keys into what a thumb can type.
    pub fn greetThumbs(self: *ChatLog) void {
        if (self.count > 0 and eql(u8, self.lines[0].slice(), greeting_for_keys)) {
            self.lines[0] = ChatLine.init(greeting_for_thumbs, self.lines[0].age_sec);
        }
    }
};

test "a touch screen shows the lines that just came, three at most, and not the greeting" {
    var log: ChatLog = .init();
    try expectEqual(log.count, log.firstAtAGlance());

    log.push("one");
    try expectEqual(@as(usize, 1), log.firstAtAGlance());
    log.tick(5.0);
    log.push("two");
    try expectEqual(@as(usize, 1), log.firstAtAGlance());
    // "one" is now eight seconds old, "two" three.
    log.tick(3.0);
    try expectEqual(@as(usize, 2), log.firstAtAGlance());

    for ([_][]const u8{ "three", "four", "five" }) |text| {
        log.push(text);
    }
    try expectEqual(@as(usize, 3), log.firstAtAGlance());
    try expectEqualStrings("three", log.lines[3].slice());
}

test "a full history lets the oldest go, and each line keeps its own age as it moves up" {
    var log: ChatLog = .init();
    var text_buf: [8]u8 = undefined;
    var number: usize = 0;
    while (number < 30) : (number += 1) {
        log.push(try bufPrint(&text_buf, "{d}", .{number}));
        log.tick(1.0);
    }
    try expectEqual(log.lines.len, log.count);
    try expectEqualStrings("18", log.lines[0].slice());
    try expectEqualStrings("29", log.lines[log.lines.len - 1].slice());
    try expectEqual(@as(f32, 12.0), log.lines[0].age_sec);
    try expectEqual(@as(f32, 1.0), log.lines[log.lines.len - 1].age_sec);
}

test "the first finger turns the greeting's keys into commands, and leaves any other line alone" {
    var log: ChatLog = .init();
    log.greetThumbs();
    try expectEqualStrings(greeting_for_thumbs, log.lines[0].slice());
    try expectEqual(log.count, log.firstAtAGlance());

    log.lines[0] = ChatLine.init("hello", 0.0);
    log.greetThumbs();
    try expectEqualStrings("hello", log.lines[0].slice());
}

test "a line longer than its room is cut, not lost" {
    var log: ChatLog = .init();
    const long: [300]u8 = @splat('a');
    log.push(&long);
    try expect(log.lines[1].slice().len == 192);
}
