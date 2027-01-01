//! seats - who plays at this machine, and which part of the screen each of them sees. Up to four people sit here: one
//! on the keyboard and mouse, the rest on gamepads, or thumbs on a phone. The screen is two halves, and a half holds
//! one player or two, so whoever comes in changes only one other picture. This file knows nothing of networks: it is
//! the couch alone. The party (`party.zig`) adds the friends on other machines.
//!
//!     var halves: z.Halves = .{ .cut = .side_by_side };
//!     halves.come(0);                    // the first sits in the first half
//!     halves.come(1);                    // the second in the other
//!     const part: z.Rectangle = halves.partOf(1, whole_screen);
//!
//! How the halves lie is a setting, and anybody at the machine may change it while they play. Until somebody chooses,
//! the longer side of the screen is cut, so a wide laptop starts side by side and a tall phone one above the other.

const std = @import("std");
const Random = std.Random;
const types = @import("types.zig");
const Rectangle = types.Rectangle;
const zm = @import("zm");
const assert = zm.assert;
const _f32 = zm._f32;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;

/// How many people may sit at one machine.
pub const most_seats: u3 = 4;

/// How the two halves of the screen lie. A setting, changeable while everybody plays.
pub const Cut = enum {
    side_by_side,
    one_above_the_other,

    /// The cut across this one: a half that holds two players is cut the other way.
    pub fn other(cut: Cut) Cut {
        return switch (cut) {
            .side_by_side => .one_above_the_other,
            .one_above_the_other => .side_by_side,
        };
    }
};

/// What a person plays with. Their gamepad is number 0 in their own input.
pub const Hands = union(enum) {
    /// The keyboard and mouse of this machine.
    desk,
    /// Thumbs on the glass of a phone.
    thumbs,
    /// A gamepad, by its slot at this machine.
    pad: u2,
};

/// One of the two halves of a rectangle, by the cut. `which` 0 is the left or the top, 1 the right or the bottom.
fn cutOff(screen: Rectangle, cut: Cut, which: u1) Rectangle {
    const across: f32 = _f32(which);
    return switch (cut) {
        .side_by_side => .{
            .x = screen.x + across * screen.width * 0.5,
            .y = screen.y,
            .width = screen.width * 0.5,
            .height = screen.height,
        },
        .one_above_the_other => .{
            .x = screen.x,
            .y = screen.y + across * screen.height * 0.5,
            .width = screen.width,
            .height = screen.height * 0.5,
        },
    };
}

/// The screen is two halves, and a half holds one player or two. The first has the first half; who comes later goes to
/// the second until it is full, then back to the first. When somebody with a whole half leaves and two stay in the
/// other, one of those two moves over, so no half stands empty while another is crowded.
pub const Halves = struct {
    cut: Cut = .side_by_side,
    /// Which half each seat is in. Null: nobody sits there.
    half_of: [most_seats]?u1 = @splat(null),

    /// How many sit in a half.
    pub fn countIn(halves: *const Halves, half: u1) u3 {
        var count: u3 = 0;
        for (halves.half_of) |where| {
            if (where != null and where.? == half) {
                count += 1;
            }
        }
        return count;
    }

    /// The lowest seat in a half. Only called when the half has somebody.
    pub fn firstIn(halves: *const Halves, half: u1) u2 {
        for (halves.half_of, 0..) |where, seat| {
            if (where != null and where.? == half) {
                return @intCast(seat);
            }
        }
        unreachable;
    }

    /// Somebody sits down. The first has the first half; the next the second, until it holds two, then the first again.
    pub fn come(halves: *Halves, seat: u2) void {
        assert(halves.half_of[seat] == null, @src());
        halves.half_of[seat] = if (halves.countIn(0) == 0 or halves.countIn(1) == 2) 0 else 1;
    }

    /// Somebody leaves. If their half stands empty and the other holds two, one of those two moves over.
    pub fn leave(halves: *Halves, seat: u2) void {
        const was_in: u1 = halves.half_of[seat].?;
        halves.half_of[seat] = null;
        const other_half: u1 = 1 - was_in;
        if (halves.countIn(was_in) == 0 and halves.countIn(other_half) == 2) {
            halves.half_of[halves.firstIn(other_half)] = was_in;
        }
    }

    /// The part of the screen a seat sees. Alone, the whole of it; with somebody in the other half, their own half; and
    /// if two share the half, a quarter of the screen, cut the other way.
    pub fn partOf(halves: *const Halves, seat: u2, screen: Rectangle) Rectangle {
        const half: u1 = halves.half_of[seat].?;
        const other_half: u1 = 1 - half;
        if (halves.countIn(other_half) == 0) {
            return screen;
        }
        const own: Rectangle = cutOff(screen, halves.cut, half);
        if (halves.countIn(half) == 1) {
            return own;
        }
        const which: u1 = if (halves.firstIn(half) == seat) 0 else 1;
        return cutOff(own, halves.cut.other(), which);
    }
};

test "seats: one to four players tile the screen, the halves lying both ways" {
    const screen: Rectangle = .{ .x = 0, .y = 0, .width = 1920, .height = 1080 };
    inline for (.{ Cut.side_by_side, Cut.one_above_the_other }) |cut| {
        var halves: Halves = .{ .cut = cut };
        // One: the whole screen.
        halves.come(0);
        try expectEqual(screen, halves.partOf(0, screen));
        // Two: each a half.
        halves.come(1);
        try expectEqual(cutOff(screen, cut, 0), halves.partOf(0, screen));
        try expectEqual(cutOff(screen, cut, 1), halves.partOf(1, screen));
        // Three: the first keeps a whole half, the other two share the other in quarters.
        halves.come(2);
        try expectEqual(cutOff(screen, cut, 0), halves.partOf(0, screen));
        const shared: Rectangle = cutOff(screen, cut, 1);
        try expectEqual(cutOff(shared, cut.other(), 0), halves.partOf(1, screen));
        try expectEqual(cutOff(shared, cut.other(), 1), halves.partOf(2, screen));
        // Four: four quarters.
        halves.come(3);
        const first_half: Rectangle = cutOff(screen, cut, 0);
        try expectEqual(cutOff(first_half, cut.other(), 0), halves.partOf(0, screen));
        try expectEqual(cutOff(first_half, cut.other(), 1), halves.partOf(3, screen));
        try expectEqual(cutOff(shared, cut.other(), 0), halves.partOf(1, screen));
        try expectEqual(cutOff(shared, cut.other(), 1), halves.partOf(2, screen));
    }
}

test "seats: the first press takes the first half, and a lone half's leaving moves one of two over" {
    var halves: Halves = .{};
    halves.come(0);
    halves.come(1);
    halves.come(2);
    // Seat 0 alone in half 0; seats 1 and 2 in half 1.
    try expectEqual(@as(u3, 1), halves.countIn(0));
    try expectEqual(@as(u3, 2), halves.countIn(1));
    // The one with a whole half leaves: one of the two moves over, and the screen is two halves again.
    halves.leave(0);
    try expectEqual(@as(?u1, 0), halves.half_of[1]);
    try expectEqual(@as(?u1, 1), halves.half_of[2]);
    try expectEqual(@as(u3, 1), halves.countIn(0));
    try expectEqual(@as(u3, 1), halves.countIn(1));
}

/// Whether two rectangles overlap by more than a hair.
fn overlaps(a: Rectangle, b: Rectangle) bool {
    const eps: f32 = 1e-3;
    return a.x + eps < b.x + b.width and b.x + eps < a.x + a.width and
        a.y + eps < b.y + b.height and b.y + eps < a.y + a.height;
}

/// The seats that are present, in order.
fn present(halves: *const Halves, seats: *[most_seats]u2) u3 {
    var count: u3 = 0;
    for (halves.half_of, 0..) |where, seat| {
        if (where != null) {
            seats[count] = @intCast(seat);
            count += 1;
        }
    }
    return count;
}

test "seats: comings and goings keep the screen whole and move at most one other picture" {
    const screen: Rectangle = .{ .x = 0, .y = 0, .width = 1920, .height = 1080 };
    const area: f32 = screen.width * screen.height;
    var dice: Random.DefaultPrng = .init(7);
    const random: Random = dice.random();
    inline for (.{ Cut.side_by_side, Cut.one_above_the_other }) |cut| {
        var halves: Halves = .{ .cut = cut };
        var seats: [most_seats]u2 = undefined;
        var before: [most_seats]Rectangle = undefined;
        var was_here: [most_seats]bool = @splat(false);
        for (0..100_000) |_| {
            was_here = @splat(false);
            const count: u3 = present(&halves, &seats);
            // Remember every present seat's picture before the change, by its own number.
            for (seats[0..count]) |seat| {
                before[seat] = halves.partOf(seat, screen);
                was_here[seat] = true;
            }
            const seat: u2 = @intCast(random.uintLessThan(u32, most_seats));
            const is_here: bool = halves.half_of[seat] != null;
            // The documented exception: a seat alone in its half leaves while two stay in the other.
            var lone_leaving: bool = false;
            if (is_here) {
                const was_in: u1 = halves.half_of[seat].?;
                lone_leaving = halves.countIn(was_in) == 1 and halves.countIn(1 - was_in) == 2;
                halves.leave(seat);
            } else {
                halves.come(seat);
            }
            const now: u3 = present(&halves, &seats);
            // The screen is whole: the parts do not overlap and together cover it.
            var total: f32 = 0;
            for (seats[0..now], 0..) |a, i| {
                const ra: Rectangle = halves.partOf(a, screen);
                try expect(ra.width > 0 and ra.height > 0);
                try expect(ra.x >= screen.x - 1e-3 and ra.y >= screen.y - 1e-3);
                try expect(ra.x + ra.width <= screen.x + screen.width + 1e-3);
                try expect(ra.y + ra.height <= screen.y + screen.height + 1e-3);
                total += ra.width * ra.height;
                for (seats[i + 1 .. now]) |b| {
                    try expect(!overlaps(ra, halves.partOf(b, screen)));
                }
            }
            if (now > 0) {
                try expectApproxEqAbs(area, total, 1.0);
            }
            // At most one other picture changes, except the lone-half leaving, when two may.
            var changed: u3 = 0;
            for (0..most_seats) |index| {
                const other: u2 = @intCast(index);
                if (other == seat or !was_here[other] or halves.half_of[other] == null) {
                    continue;
                }
                if (!std.meta.eql(halves.partOf(other, screen), before[other])) {
                    changed += 1;
                }
            }
            const most: u3 = if (lone_leaving) 2 else 1;
            try expect(changed <= most);
        }
    }
}
