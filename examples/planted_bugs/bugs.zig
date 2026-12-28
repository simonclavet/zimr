//! THE PLANTED BUGS: small pieces of a game, each with a mistake that a debug build finds and a ship build lets pass.
//!
//! Each `pub const` below is one bug. Its comment tells what happens, what a ship build makes of it and how to write it
//! right. `wrong` holds the mistake, on the line marked "the bug", and `right` is the same piece without it. None of
//! them runs unless it is chosen:
//!
//!     zbuild run-planted-bugs                         the window: read a bug, run it, see its report
//!     zig-out/linux/planted_bugs plant grown_list     one bug in a terminal; `right` behind its name runs that side
//!     zbuild memory-bugs                              the check: every bug, both sides, in each of the four builds
//!
//! On Windows the program is `zig-out/windows/planted_bugs.exe`.
//!
//! THE FOUR BUILDS:
//!
//! - DEBUG is what `zbuild run-<app>` builds, and `zbuild <app>-headless`, the smoke check, which fails on any report.
//!   It has zimr's checked heap, Zig's own checks, the locks of lists and Vulkan's validation layer, all at once.
//! - `-Dsanitize=address` (Linux and Windows) adds the stack: pointers to variables that are gone.
//! - `-Dsanitize=thread` (Linux) watches which thread touches what.
//! - SHIP, `-Dmode=ship`, checks nothing and pays for nothing. A mistake that comes this far goes on unseen.
//!
//! `-Dmode=release` stands between debug and ship: it keeps Zig's checks, the locks and the validation layer, on the
//! plain heap.

const std = @import("std");
const Io = std.Io;
const z = @import("zimr");
const zm = @import("zm");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Writer = Io.Writer;
const allocPrint = std.fmt.allocPrint;
const bufPrint = std.fmt.bufPrint;
const eql = std.mem.eql;
const startsWith = std.mem.startsWith;
const trimStart = std.mem.trimStart;
const indexOfPos = std.mem.indexOfPos;
const lastIndexOfScalar = std.mem.lastIndexOfScalar;
const countScalar = std.mem.countScalar;
const asBytes = std.mem.asBytes;
const readInt = std.mem.readInt;
const sliceAsBytes = std.mem.sliceAsBytes;
const trim = std.mem.trim;
const vec = zm.vec;
const _u32 = zm._u32;
const _u8 = zm._u8;
const wgpu = z.wgpu;
const zp = z.zimrphysics;

/// Who finds a bug, and how.
pub const Finder = enum {
    /// ZIMR'S CHECKED HEAP. In every debug build, for all memory from `z.host.heap`, from a `z.FrameArena` and from the
    /// allocators made of them. Each block lies on pages of its own. They are closed when it is freed, and the page
    /// behind its end is closed from the start, so the processor itself stops the program at the first wrong touch.
    ///
    /// The report shows the line that touched the block, the line that freed it and the line that made it. When the
    /// program ends, it lists the blocks that nobody freed. To make and free a block costs 3 millionths of a second
    /// instead of a tenth of one.
    heap,
    /// ZIG'S OWN CHECKS. In debug and in release, for every index, every sum and every conversion. Ship leaves them
    /// out, and then the language promises nothing about a line that breaks its rules: the compiler makes the right
    /// numbers fast, and whatever that does to a wrong one is what happens.
    zig,
    /// THE LOCK OF A LIST. `list.lockPointers()` says: from here on, somebody holds a pointer into this list. Until
    /// `list.unlockPointers()`, debug and release stop at whatever would move or remove an entry. A hash map has the
    /// same two functions.
    ///
    /// The heap notices a pointer whose block was freed. A list that stays in its block and moves its entries looks
    /// fine to the heap, and only the lock notices. It pays where foreign code runs while pointers are held: zimr's
    /// physics locks its lists while the callbacks of a game run.
    lock,
    /// THE ADDRESS SANITIZER, `-Dsanitize=address`. A build of its own, on Linux and Windows, in which every load and
    /// store asks first whether its address may be used now. It finds what the heap's pages can't: mistakes on the
    /// stack, where the variables of functions lie.
    address,
    /// THE THREAD SANITIZER, `-Dsanitize=thread`. A build of its own, on Linux. It remembers which thread touched which
    /// memory, and reports two threads on the same memory when nothing puts one before the other. It does so on a run
    /// whose result is right, as nearly all of them are.
    ///
    /// The two have to be alive at the same time. A thread that is done before the other one begins can be missed.
    thread,
    /// VULKAN'S VALIDATION LAYER. In debug and in release, where the layer is installed. The driver checks nothing:
    /// what it does with a wrong call is its own affair, and each graphics card does something else. The layer stands
    /// in front of the driver and holds every call against the specification.
    ///
    /// The program runs on after a message, and a headless run fails at its end. The names given with `.label` come
    /// back in the messages, and the first message of each kind shows the lines of the program that made the call. The
    /// number that begins with VUID names the rule: search for it.
    vulkan,
    /// NOTHING FINDS THESE. No build stops at them. What helps is to write the code so that the mistake has no place.
    nothing,
};

/// What is known of a bug, and proved by `zbuild memory-bugs`.
pub const Facts = struct {
    found_by: Finder,
    /// Words of the report that name the mistake. Empty when nothing finds it.
    report: []const u8 = "",
    /// What the wrong side says in a ship build, and the right side in every build.
    ship: []const u8,
    right: []const u8,
    /// Whether ship says something else from run to run, or from one machine to the next: `ship` is then one example.
    is_ship_an_example: bool = false,
    /// Whether the report shows the marked line. One that comes later can only name the thing that was made there.
    has_line: bool = true,
};

const used_after_free: []const u8 = "MEMORY USED AFTER IT WAS FREED";
const used_after_return: []const u8 = "MEMORY USED AFTER ITS FUNCTION RETURNED";
const data_race: []const u8 = "WARNING: ThreadSanitizer: data race";
/// The function of std in which a locked list stops: the top of the report's calls.
const list_is_locked: []const u8 = "in assertUnlocked";

/// `value`, as if it came from outside the program: from a saved game, a player's hand, another machine. The compiler
/// can't foresee it. It would refuse a mistake that it can.
fn fromOutside(comptime T: type, value: T) T {
    var place: T = value;
    const read: *volatile T = &place;
    return read.*;
}

// ---- Found by zimr's checked heap: every debug build ----------------------------------------------------------------

/// A POINTER INTO A LIST THAT GROWS. The bow takes aim at the archer and keeps a pointer to them. Then wolves join. The
/// list has no room for them where it lies: it moves to a larger block and frees the old one, and `target` still points
/// there.
///
/// In ship the arrow hits the copy in the old block. The archer in the list loses nothing, and whoever is given that
/// memory next finds a number changed.
///
/// zimr's linter refuses this before it ever runs, unless the call is told to pass, as here. It would do so too if the
/// wolves came in three functions further down, in another file.
///
/// Right: keep the archer's place in the list, and look there when the arrow lands.
pub const grown_list = struct {
    pub const facts: Facts = .{
        .found_by = .heap,
        .report = used_after_free,
        .ship = "the archer has 100 health",
        .right = "the archer has 70 health",
    };
    const Enemy = struct { name: []const u8, health: i32 };

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        var enemies: ArrayList(Enemy) = .empty;
        defer enemies.deinit(gpa);
        try enemies.append(gpa, .{ .name = "archer", .health = 100 });
        const target: *Enemy = &enemies.items[0];
        // lint:off stale-pointer: planted
        try enemies.appendNTimes(gpa, .{ .name = "wolf", .health = 40 }, 30);
        target.health -= 30; // the bug: this is where the list was before the wolves came
        try out.print("the archer has {d} health", .{enemies.items[0].health});
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        var enemies: ArrayList(Enemy) = .empty;
        defer enemies.deinit(gpa);
        try enemies.append(gpa, .{ .name = "archer", .health = 100 });
        const target: usize = 0;
        try enemies.appendNTimes(gpa, .{ .name = "wolf", .health = 40 }, 30);
        enemies.items[target].health -= 30; // right: the place, looked up now
        try out.print("the archer has {d} health", .{enemies.items[0].health});
    }
};

/// A POINTER INTO A MAP THAT GROWS. A map moves all its entries to a larger table when it is full. That happens only
/// now and then, so the game runs well for an hour and then loses somebody's gold.
///
/// Ship pays the 50 gold into the old table, and Ana stays at 20.
///
/// The linter knows maps too, and has to be told to let the `put` pass.
///
/// Right: ask the map again after anything was put into it.
pub const grown_map = struct {
    pub const facts: Facts = .{
        .found_by = .heap,
        .report = used_after_free,
        .ship = "Ana has 20 gold",
        .right = "Ana has 70 gold",
    };
    const newcomers = [_][]const u8{ "Ben", "Cleo", "Dan", "Eva", "Finn", "Gus", "Hana", "Ida" };

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        var gold: std.StringHashMapUnmanaged(u32) = .empty;
        defer gold.deinit(gpa);
        try gold.put(gpa, "Ana", 20);
        const purse: *u32 = gold.getPtr("Ana").?;
        for (newcomers) |name| {
            // lint:off stale-pointer: planted
            try gold.put(gpa, name, 5);
        }
        purse.* += 50; // the bug: the map moved while the others came in
        try out.print("Ana has {d} gold", .{gold.get("Ana").?});
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        var gold: std.StringHashMapUnmanaged(u32) = .empty;
        defer gold.deinit(gpa);
        try gold.put(gpa, "Ana", 20);
        for (newcomers) |name| {
            try gold.put(gpa, name, 5);
        }
        gold.getPtr("Ana").?.* += 50; // right: asked for and used in one line
        try out.print("Ana has {d} gold", .{gold.get("Ana").?});
    }
};

/// A POINTER TO SOMEBODY WHO LEFT. The wolf runs off and its memory is freed, but the bow still aims at it. The
/// merchant who comes along next is given the same memory.
///
/// In ship the arrow hits the merchant.
///
/// Right: whoever removes somebody also clears what points at them. Where many things may point at them, hold a key of
/// a `z.entities.SlotMap` instead: it finds nothing once its owner is gone.
pub const freed_target = struct {
    pub const facts: Facts = .{
        .found_by = .heap,
        .report = used_after_free,
        .ship = "the merchant has 70 health",
        .right = "the merchant has 100 health",
    };
    const Person = struct { name: []const u8, health: i32 };

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        const wolf: *Person = try gpa.create(Person);
        wolf.* = .{ .name = "wolf", .health = 40 };
        const target: *Person = wolf;
        gpa.destroy(wolf);
        const merchant: *Person = try gpa.create(Person);
        defer gpa.destroy(merchant);
        merchant.* = .{ .name = "merchant", .health = 100 };
        target.health -= 30; // the bug: the wolf is gone, and somebody else lives here
        try out.print("the merchant has {d} health", .{merchant.health});
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        const wolf: *Person = try gpa.create(Person);
        wolf.* = .{ .name = "wolf", .health = 40 };
        var target: ?*Person = wolf;
        gpa.destroy(wolf);
        target = null; // right: cleared where the wolf goes
        const merchant: *Person = try gpa.create(Person);
        defer gpa.destroy(merchant);
        merchant.* = .{ .name = "merchant", .health = 100 };
        if (target) |person| {
            person.health -= 30;
        }
        try out.print("the merchant has {d} health", .{merchant.health});
    }
};

/// THE SAME MEMORY FREED TWICE. A plain heap writes the block down as free two times, and later gives it to two owners.
///
/// In ship the red picture and the blue one lie in the same memory, and the one painted last is seen in both.
///
/// Right: one owner frees it, once. A `defer` on the line after the one that makes it leaves no second place for that.
pub const freed_twice = struct {
    pub const facts: Facts = .{
        .found_by = .heap,
        .report = used_after_free,
        .ship = "the red picture is blue",
        .right = "the red picture is red",
    };

    fn paintTwo(gpa: Allocator, out: *Writer) !void {
        const red: []u32 = try gpa.alloc(u32, 16);
        const blue: []u32 = try gpa.alloc(u32, 16);
        @memset(red, 0xff0000);
        @memset(blue, 0x0000ff);
        try out.print("the red picture is {s}", .{if (red[0] == 0xff0000) "red" else "blue"});
        gpa.free(red);
        gpa.free(blue);
    }

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        const old: []u32 = try gpa.alloc(u32, 16);
        gpa.free(old);
        gpa.free(old); // the bug: it was given back already
        try paintTwo(gpa, out);
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        const old: []u32 = try gpa.alloc(u32, 16);
        gpa.free(old); // right: once
        try paintTwo(gpa, out);
    }
};

/// TEXT OF THE LAST FRAME. A `z.FrameArena` gives memory for one frame: its next `reset` takes all of it back at once.
/// The banner was written in one frame and is shown in the next, when other text was written there.
///
/// In ship the banner shows the beginning of that other text.
///
/// Right: what outlives the frame comes from an allocator that outlives it too.
pub const kept_past_the_frame = struct {
    pub const facts: Facts = .{
        .found_by = .heap,
        .report = used_after_free,
        .ship = "the banner says: gold 2",
        .right = "the banner says: wave 1",
    };

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        var frame: z.FrameArena = .init(gpa, 1 << 20, "a frame");
        defer frame.deinit();
        const banner: []const u8 = try allocPrint(frame.allocator(), "wave {d}", .{1});
        _ = frame.reset(.retain_capacity);
        _ = try allocPrint(frame.allocator(), "gold {d}", .{250});
        try out.print("the banner says: {s}", .{banner}); // the bug: the frame that wrote it is over
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        var frame: z.FrameArena = .init(gpa, 1 << 20, "a frame");
        defer frame.deinit();
        const banner: []const u8 = try allocPrint(gpa, "wave {d}", .{1}); // right: `gpa`, which no frame empties
        defer gpa.free(banner);
        _ = frame.reset(.retain_capacity);
        _ = try allocPrint(frame.allocator(), "gold {d}", .{250});
        try out.print("the banner says: {s}", .{banner});
    }
};

/// ONE PIXEL TOO FAR. A `[*]u32` points at numbers and doesn't know how many there are, so Zig can't check an index.
/// Such pointers come from C and from the graphics card's memory. Here the loop goes on to `width` itself.
///
/// In ship the last zero lands in the scores, which happen to lie behind the picture.
///
/// Right: pass a slice, `[]u32`. It carries its length, and every index is checked.
pub const past_the_end = struct {
    pub const facts: Facts = .{
        .found_by = .heap,
        .report = "MEMORY USED PAST ITS END",
        .ship = "the first score is 0",
        .right = "the first score is 7",
    };

    fn clearPixels(pixels: [*]u32, width: usize) void {
        var x: usize = 0;
        while (x <= width) : (x += 1) {
            pixels[x] = 0; // the bug: `<=` goes one too far
        }
    }

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        const pixels: []u32 = try gpa.alloc(u32, 32);
        defer gpa.free(pixels);
        const scores: []u32 = try gpa.alloc(u32, 32);
        defer gpa.free(scores);
        @memset(scores, 7);
        clearPixels(pixels.ptr, pixels.len);
        try out.print("the first score is {d}", .{scores[0]});
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        const pixels: []u32 = try gpa.alloc(u32, 32);
        defer gpa.free(pixels);
        const scores: []u32 = try gpa.alloc(u32, 32);
        defer gpa.free(scores);
        @memset(scores, 7);
        @memset(pixels, 0); // right: a slice knows where it ends
        try out.print("the first score is {d}", .{scores[0]});
    }
};

/// A PART GIVEN BACK FOR THE WHOLE. `readName` makes a block of 4096 bytes, writes three of them and returns only
/// those. Whoever frees the name gives back three bytes.
///
/// Nothing shows in ship. Its heap takes the block for one of the smallest and puts it with those: nearly 4 KB are lost
/// with every name.
///
/// Right: return a copy of the right size, and free the large block where it was made.
pub const freed_in_part = struct {
    pub const facts: Facts = .{
        .found_by = .heap,
        .report = "MEMORY FREED WITH ANOTHER LENGTH THAN IT WAS MADE WITH",
        .ship = "the name is Ana",
        .right = "the name is Ana",
    };

    fn readName(gpa: Allocator) ![]const u8 {
        const block: []u8 = try gpa.alloc(u8, 4096);
        return bufPrint(block, "Ana", .{});
    }

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        const name: []const u8 = try readName(gpa);
        try out.print("the name is {s}", .{name});
        gpa.free(name); // the bug: 3 bytes of 4096
    }

    fn readNameAlone(gpa: Allocator) ![]const u8 {
        const block: []u8 = try gpa.alloc(u8, 4096);
        defer gpa.free(block);
        return gpa.dupe(u8, try bufPrint(block, "Ana", .{})); // right: a block of its own size
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        const name: []const u8 = try readNameAlone(gpa);
        defer gpa.free(name);
        try out.print("the name is {s}", .{name});
    }
};

/// FREED FROM THE MIDDLE. `trim` makes nothing new: it returns a part of the line, which begins four bytes in. The heap
/// is given back another address than the one it handed out.
///
/// Nothing shows in ship. Its heap believes the address, and will hand it out again to somebody who needs all the bytes
/// behind it.
///
/// Right: free the line, which was made. The word is only a view into it.
pub const freed_trimmed = struct {
    pub const facts: Facts = .{
        .found_by = .heap,
        .report = "MEMORY FREED BY A POINTER INTO THE MIDDLE OF A BLOCK",
        .ship = "the word is rope",
        .right = "the word is rope",
    };

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        const line: []const u8 = try gpa.dupe(u8, "    rope");
        const word: []const u8 = trim(u8, line, " ");
        try out.print("the word is {s}", .{word});
        gpa.free(word); // the bug: `line` was made, not `word`
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        const line: []const u8 = try gpa.dupe(u8, "    rope");
        defer gpa.free(line); // right
        const word: []const u8 = trim(u8, line, " ");
        try out.print("the word is {s}", .{word});
    }
};

/// MEMORY THAT NEVER COMES BACK. Each level makes its map, and nobody frees the map of the one before.
///
/// Ship runs on and grows with every level, until the phone it runs on has had enough.
///
/// Right: a `defer` on the line after the one that makes it. The report comes when the program ends, names the line
/// that made the blocks, and fails the run.
pub const never_freed = struct {
    pub const facts: Facts = .{
        .found_by = .heap,
        .report = "MEMORY NEVER FREED: 3 blocks, 30000 bytes",
        .ship = "level 3 is loaded",
        .right = "level 3 is loaded",
    };

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        var level: u8 = 0;
        for (0..3) |_| {
            const map: []u8 = try gpa.alloc(u8, 10_000); // the bug: who frees it?
            level += 1;
            @memset(map, level);
        }
        try out.print("level {d} is loaded", .{level});
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        var level: u8 = 0;
        for (0..3) |_| {
            const map: []u8 = try gpa.alloc(u8, 10_000);
            defer gpa.free(map); // right: at the end of each level
            level += 1;
            @memset(map, level);
        }
        try out.print("level {d} is loaded", .{level});
    }
};

// ---- Found by Zig's own checks: debug and release -------------------------------------------------------------------

/// A PLACE THAT IS GONE. The hand holds the third thing in the bag. Then the sword is taken out, and the bag has two.
///
/// Ship reads what lay there before: the hand still shows the sword, which somebody else carries by now.
///
/// Right: compare a place that was kept from earlier with the length of today.
pub const past_the_last = struct {
    pub const facts: Facts = .{
        .found_by = .zig,
        .report = "index out of bounds: index 2, len 2",
        .ship = "in the hand: sword",
        .right = "in the hand: nothing",
    };

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        var bag: ArrayList([]const u8) = .empty;
        defer bag.deinit(gpa);
        try bag.appendSlice(gpa, &.{ "rope", "knife", "sword" });
        const selected: usize = 2;
        _ = bag.pop();
        try out.print("in the hand: {s}", .{bag.items[selected]}); // the bug: the bag has two things now
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        var bag: ArrayList([]const u8) = .empty;
        defer bag.deinit(gpa);
        try bag.appendSlice(gpa, &.{ "rope", "knife", "sword" });
        const selected: usize = 2;
        _ = bag.pop();
        const is_there: bool = selected < bag.items.len; // right: asked anew
        try out.print("in the hand: {s}", .{if (is_there) bag.items[selected] else "nothing"});
    }
};

/// LESS THAN NOTHING. Two arrows and three shots. A number without a sign has nothing below zero: it goes around to the
/// largest one it can hold.
///
/// In ship the quiver holds 255 arrows after the last shot.
///
/// Right: ask before one is taken away, or subtract with `-|=`, which stops at zero.
pub const below_zero = struct {
    pub const facts: Facts = .{
        .found_by = .zig,
        .report = "integer overflow",
        .ship = "255 arrows left",
        .right = "0 arrows left",
    };

    pub fn wrong(_: Allocator, out: *Writer) !void {
        var arrow_count: u8 = fromOutside(u8, 2);
        for (0..3) |_| {
            arrow_count -= 1; // the bug: the third shot takes an arrow that isn't there
        }
        try out.print("{d} arrows left", .{arrow_count});
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        var arrow_count: u8 = fromOutside(u8, 2);
        for (0..3) |_| {
            arrow_count -|= 1; // right: 0 - 1 is 0 here
        }
        try out.print("{d} arrows left", .{arrow_count});
    }
};

/// A NUMBER TOO LARGE FOR ITS PLACE. 300 points go into a byte, which ends at 255. `zm._u8` is zimr's short form of
/// `@intCast`: it promises that the number fits.
///
/// Ship keeps the lowest eight bits, which are 44 points.
///
/// Right: a type that is large enough. For a number from outside, `std.math.cast` answers null when it does not fit.
pub const too_large = struct {
    pub const facts: Facts = .{
        .found_by = .zig,
        .report = "integer does not fit in destination type",
        .ship = "44 points",
        .right = "300 points",
    };

    noinline fn pointsOf(score: u32) u8 {
        return _u8(score); // the bug: a score can be larger than 255
    }

    pub fn wrong(_: Allocator, out: *Writer) !void {
        try out.print("{d} points", .{pointsOf(fromOutside(u32, 300))});
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        const points: u32 = fromOutside(u32, 300); // right: it stays a u32
        try out.print("{d} points", .{points});
    }
};

/// TWO LISTS OF DIFFERENT LENGTHS. Four balls, and speeds for three of them. A `for` over two lists promises that both
/// are equally long.
///
/// Ship goes by the first one and reads a fourth speed from whatever lies behind the third. The ball is gone.
///
/// Right: find out why they differ, or take the smaller length for both.
pub const two_lengths = struct {
    pub const facts: Facts = .{
        .found_by = .zig,
        .report = "for loop over objects with non-equal lengths",
        .ship = "the last ball is at 500 m",
        .right = "the last ball is at 0 m",
    };
    /// The speeds of three balls, and behind them a number that has nothing to do with balls.
    const numbers = [_]f32{ 1, 2, 3, 500 };

    pub fn wrong(_: Allocator, out: *Writer) !void {
        const speeds: []const f32 = numbers[0..fromOutside(usize, 3)];
        var places: [4]f32 = @splat(0);
        for (places[0..fromOutside(usize, 4)], speeds) |*place, speed| { // the bug: 4 places, 3 speeds
            place.* += speed;
        }
        try out.print("the last ball is at {d} m", .{places[3]});
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        const speeds: []const f32 = numbers[0..fromOutside(usize, 3)];
        var places: [4]f32 = @splat(0);
        const moving_count: usize = @min(places.len, speeds.len); // right: as many as have both
        for (places[0..moving_count], speeds[0..moving_count]) |*place, speed| {
            place.* += speed;
        }
        try out.print("the last ball is at {d} m", .{places[3]});
    }
};

/// THE WRONG FIELD OF A UNION. A shape is a ball or a box, and both lie in the same memory. The code takes the box
/// without asking which of the two it is.
///
/// Ship reads the ball's radius as the width of a box.
///
/// Right: `switch`. It hands out the field that is there, and doesn't compile when a kind is forgotten.
pub const wrong_field = struct {
    pub const facts: Facts = .{
        .found_by = .zig,
        .report = "access of union field 'box' while field 'ball' is active",
        .ship = "a box, 2 m wide",
        .right = "a ball of 2 m",
    };
    const Shape = union(enum) { ball: f32, box: [3]f32 };

    pub fn wrong(_: Allocator, out: *Writer) !void {
        const shape: Shape = .{ .ball = fromOutside(f32, 2) };
        try out.print("a box, {d} m wide", .{shape.box[0]}); // the bug: it is a ball
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        const shape: Shape = .{ .ball = fromOutside(f32, 2) };
        switch (shape) { // right: each kind has its own answer
            .ball => |radius| try out.print("a ball of {d} m", .{radius}),
            .box => |size| try out.print("a box, {d} m wide", .{size[0]}),
        }
    }
};

/// NOTHING THERE. The enemy falls, and the bow forgets its target. `.?` says that there surely is one.
///
/// Ship reads the number of a target that is not set and aims at enemy 0, who has done nothing.
///
/// Right: `if (bow.target) |enemy|`, and an answer for the other case.
pub const nothing_there = struct {
    pub const facts: Facts = .{
        .found_by = .zig,
        .report = "attempt to use null value",
        .ship = "the bow aims at enemy 0",
        .right = "the bow aims at nobody",
    };

    const Bow = struct {
        target: ?u32,

        fn forget(bow: *Bow, fallen: u32) void {
            if (bow.target == fallen) {
                bow.target = null;
            }
        }
    };

    pub fn wrong(_: Allocator, out: *Writer) !void {
        var bow: Bow = .{ .target = fromOutside(u32, 3) };
        bow.forget(3);
        try out.print("the bow aims at enemy {d}", .{bow.target.?}); // the bug: the target may be null
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        var bow: Bow = .{ .target = fromOutside(u32, 3) };
        bow.forget(3);
        if (bow.target) |enemy| { // right
            try out.print("the bow aims at enemy {d}", .{enemy});
        } else {
            try out.print("the bow aims at nobody", .{});
        }
    }
};

/// A LINE THAT IS REACHED AFTER ALL. `unreachable` promises that the program never comes here. That was true until
/// somebody added a third kind of ground.
///
/// Ship has no instructions for that line. Here it falls into the answer for stone; it can just as well run on into
/// another function.
///
/// Right: an answer for everything that comes from outside. For what comes from the program itself, a `switch` over an
/// enum without `else`: the compiler then asks for the new kind.
pub const never_reached = struct {
    pub const facts: Facts = .{
        .found_by = .zig,
        .report = "reached unreachable code",
        .ship = "steps on stone",
        .right = "steps on something new",
    };

    fn groundName(kind: u8) []const u8 {
        return switch (kind) {
            0 => "grass",
            1 => "stone",
            else => unreachable, // the bug: kind 2 exists by now
        };
    }

    pub fn wrong(_: Allocator, out: *Writer) !void {
        try out.print("steps on {s}", .{groundName(fromOutside(u8, 2))});
    }

    fn anyGroundName(kind: u8) []const u8 {
        return switch (kind) {
            0 => "grass",
            1 => "stone",
            else => "something new", // right
        };
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        try out.print("steps on {s}", .{anyGroundName(fromOutside(u8, 2))});
    }
};

/// ONE DIVIDED BY ZERO. The first frame took 0 seconds. For a float that is no mistake: 1 / 0 is infinity. But no
/// integer can hold infinity.
///
/// Ship shows -2147483648 frames a second.
///
/// Right: ask for the zero before the division.
pub const infinite_float = struct {
    pub const facts: Facts = .{
        .found_by = .zig,
        .report = "integer part of floating point value out of bounds",
        .ship = "-2147483648 frames a second",
        .right = "0 frames a second",
    };

    pub fn wrong(_: Allocator, out: *Writer) !void {
        const seconds: f32 = fromOutside(f32, 0);
        const frames_per_second: i32 = @trunc(1 / seconds); // the bug: infinity does not fit
        try out.print("{d} frames a second", .{frames_per_second});
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        const seconds: f32 = fromOutside(f32, 0);
        const frames_per_second: i32 = if (seconds > 0) @trunc(1 / seconds) else 0; // right
        try out.print("{d} frames a second", .{frames_per_second});
    }
};

/// A NUMBER FROM A FILE, TAKEN FOR A NAME. The saved game says 9, and there are three gaits.
///
/// Ship carries on with a gait that does not exist. Each question about it is answered with no, so the player walks.
///
/// Right: `std.enums.fromInt` answers null for a number without a name. Whatever comes from a file or from the net can
/// be wrong.
pub const enum_from_file = struct {
    pub const facts: Facts = .{
        .found_by = .zig,
        .report = "invalid enum value",
        .ship = "the player walks",
        .right = "the saved game is damaged",
    };
    const Gait = enum(u8) { walk, run, swim };

    pub fn wrong(_: Allocator, out: *Writer) !void {
        const gait: Gait = @fromBackingInt(@intCast(fromOutside(u8, 9))); // the bug: nobody asked whether 9 has a name
        const is_swimming: bool = gait == .swim;
        const is_running: bool = gait == .run;
        try out.print("the player {s}", .{if (is_swimming) "swims" else if (is_running) "runs" else "walks"});
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        const gait: Gait = std.enums.fromInt(Gait, fromOutside(u8, 9)) orelse { // right: null for a stranger
            return out.print("the saved game is damaged", .{});
        };
        try out.print("the player's gait: {t}", .{gait});
    }
};

/// A NUMBER AT A CROOKED ADDRESS. The level is stored in four bytes that begin at byte 1 of the file. A pointer to a
/// `u32` promises an address that four divides.
///
/// Nothing shows in ship here: this processor reads a single number from any address. In a loop the compiler takes the
/// promise at its word and uses instructions that need it, and then ship crashes where debug would have explained.
///
/// Right: `std.mem.readInt`. It reads bytes from any address and is told in which order they lie.
pub const crooked_pointer = struct {
    pub const facts: Facts = .{
        .found_by = .zig,
        .report = "incorrect alignment",
        .ship = "level 42",
        .right = "level 42",
    };
    const file align(8) = [_]u8{ 1, 42, 0, 0, 0, 0, 0, 0 };

    pub fn wrong(_: Allocator, out: *Writer) !void {
        const start: usize = fromOutside(usize, 1);
        const level: *const u32 = @ptrCast(@alignCast(file[start..].ptr)); // the bug: `@alignCast` promises too much
        try out.print("level {d}", .{level.*});
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        const start: usize = fromOutside(usize, 1);
        const level: u32 = readInt(u32, file[start..][0..4], .little); // right
        try out.print("level {d}", .{level});
    }
};

/// A COPY ONTO ITSELF. The history moves up by one place to make room for the newest number. `@memcpy` promises that
/// what is read and what is written do not overlap.
///
/// Ship depends on the C library of the machine. The one here copies in an order that comes out right.
///
/// Right: `@memmove`, which is made for this.
pub const copy_onto_itself = struct {
    pub const facts: Facts = .{
        .found_by = .zig,
        .report = "@memcpy arguments alias",
        .ship = "place 100 holds 99",
        .right = "place 100 holds 99",
        .is_ship_an_example = true,
    };

    fn count(history: []u32) void {
        for (history, 0..) |*place, number| {
            place.* = _u32(number);
        }
    }

    pub fn wrong(_: Allocator, out: *Writer) !void {
        var history: [200]u32 = undefined;
        count(&history);
        const kept: usize = fromOutside(usize, history.len - 1);
        @memcpy(history[1..][0..kept], history[0..kept]); // the bug: the two overlap in all but one place
        try out.print("place 100 holds {d}", .{history[100]});
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        var history: [200]u32 = undefined;
        count(&history);
        const kept: usize = fromOutside(usize, history.len - 1);
        @memmove(history[1..][0..kept], history[0..kept]); // right
        try out.print("place 100 holds {d}", .{history[100]});
    }
};

/// ONE MORE THAN THERE IS ROOM. `appendAssumeCapacity` doesn't ask whether the list has to grow, which is worth it in a
/// loop that runs often. The room was made for 32 sparks, and 33 fly.
///
/// Ship writes the last one behind the list, into the scores.
///
/// Right: make room for as many as really come, or use `append`.
pub const full_list = struct {
    pub const facts: Facts = .{
        .found_by = .zig,
        .report = "reached unreachable code",
        .ship = "the first score is 32",
        .right = "the first score is 7",
    };

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        var sparks: ArrayList(u32) = try .initCapacity(gpa, 32);
        defer sparks.deinit(gpa);
        const scores: []u32 = try gpa.alloc(u32, 32);
        defer gpa.free(scores);
        @memset(scores, 7);
        for (0..fromOutside(usize, 33)) |number| {
            sparks.appendAssumeCapacity(_u32(number)); // the bug: spark 33 has no room
        }
        try out.print("the first score is {d}", .{scores[0]});
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        const spark_count: usize = fromOutside(usize, 33);
        var sparks: ArrayList(u32) = try .initCapacity(gpa, spark_count); // right: counted first
        defer sparks.deinit(gpa);
        const scores: []u32 = try gpa.alloc(u32, 32);
        defer gpa.free(scores);
        @memset(scores, 7);
        for (0..spark_count) |number| {
            sparks.appendAssumeCapacity(_u32(number));
        }
        try out.print("the first score is {d}", .{scores[0]});
    }
};

/// A RULE OF YOUR OWN. The ring has room for four keys, and only you know that a fifth must not come. `zm.assertf`
/// writes that down. Debug and release stop there, with your text and the numbers.
///
/// In ship the check is gone and its promise stays: the compiler believes that the count is below four, leaves out the
/// `%` as useless, and writes the fifth key behind the ring, into the score.
///
/// Right: turn the fifth key away. The assert stays, for the next one who calls `push`.
pub const own_assert = struct {
    pub const facts: Facts = .{
        .found_by = .zig,
        .report = "the ring is full: key 5 finds no place",
        .ship = "the score is 5",
        .right = "the score is 100",
    };

    const Player = struct {
        key_count: usize = 0,
        keys: [4]u32 = @splat(0),
        score: u32 = 100,

        noinline fn push(player: *Player, key: u32) void {
            const has_room: bool = player.key_count < player.keys.len;
            zm.assertf(has_room, @src(), "the ring is full: key {d} finds no place", .{key});
            player.keys[player.key_count % player.keys.len] = key;
            player.key_count += 1;
        }
    };

    pub fn wrong(_: Allocator, out: *Writer) !void {
        var player: Player = .{};
        for (0..fromOutside(usize, 5)) |number| {
            player.push(_u32(number + 1)); // the bug: five keys for four places
        }
        try out.print("the score is {d}", .{player.score});
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        var player: Player = .{};
        for (0..fromOutside(usize, 5)) |number| {
            if (player.key_count < player.keys.len) { // right
                player.push(_u32(number + 1));
            }
        }
        try out.print("the score is {d}", .{player.score});
    }
};

// ---- Found by the lock of a list: debug and release -----------------------------------------------------------------

/// SOMEBODY REMOVED WHILE ANOTHER IS HEALED. `removeFallen` takes the rat out of the list, and everybody behind it
/// moves up by one place. The list stays in its block, so the heap sees nothing wrong with the pointer `patient`: it is
/// one place off.
///
/// Ship heals the goblin, and the knight stays at 40.
///
/// Right: the lock marks the lines in which a pointer is held. Remove before them or behind them.
pub const removed_while_held = struct {
    pub const facts: Facts = .{
        .found_by = .lock,
        .report = list_is_locked,
        .ship = "goblin 100, knight 40",
        .right = "goblin 30, knight 100",
    };
    const Unit = struct { name: []const u8, health: i32 };
    const band = [_]Unit{
        .{ .name = "rat", .health = 0 },
        .{ .name = "knight", .health = 40 },
        .{ .name = "goblin", .health = 30 },
    };

    fn removeFallen(units: *ArrayList(Unit)) void {
        var index: usize = units.items.len;
        while (index > 0) {
            index -= 1;
            if (units.items[index].health <= 0) {
                _ = units.orderedRemove(index);
            }
        }
    }

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        var units: ArrayList(Unit) = .empty;
        defer units.deinit(gpa);
        try units.appendSlice(gpa, &band);
        units.lockPointers();
        defer units.unlockPointers();
        const patient: *Unit = &units.items[1];
        removeFallen(&units); // the bug: `patient` is held
        patient.health = 100;
        try out.print("goblin {d}, knight {d}", .{ units.items[1].health, units.items[0].health });
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        var units: ArrayList(Unit) = .empty;
        defer units.deinit(gpa);
        try units.appendSlice(gpa, &band);
        {
            units.lockPointers();
            defer units.unlockPointers();
            const patient: *Unit = &units.items[1];
            patient.health = 100;
        }
        removeFallen(&units); // right: nobody holds a pointer any more
        try out.print("goblin {d}, knight {d}", .{ units.items[1].health, units.items[0].health });
    }
};

/// A LIST THAT GROWS WHILE IT IS WALKED. Each spark throws off a new one into the same list. The loop took the list's
/// address when it began. The first append moves the list, and from then on the loop cools sparks that nobody sees.
///
/// Ship cools the first spark and leaves the 15 others hot.
///
/// The heap would stop too, one spark later, at the loop's next touch. The lock stops where the mistake is. And the
/// linter refuses the line before it runs: a loop over a list holds a pointer into it.
///
/// Right: walk by number, up to the count of before, and look each spark up.
pub const grows_while_walked = struct {
    pub const facts: Facts = .{
        .found_by = .lock,
        .report = list_is_locked,
        .ship = "1 of 16 sparks cooled",
        .right = "16 of 16 sparks cooled",
    };
    const Spark = struct { heat: i32 };

    fn countCooled(sparks: []const Spark) usize {
        var count: usize = 0;
        for (sparks[0..16]) |spark| {
            count += @intFromBool(spark.heat == 5);
        }
        return count;
    }

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        var sparks: ArrayList(Spark) = try .initCapacity(gpa, 16);
        defer sparks.deinit(gpa);
        sparks.appendNTimesAssumeCapacity(.{ .heat = 9 }, 16);
        {
            sparks.lockPointers();
            defer sparks.unlockPointers();
            for (sparks.items) |*spark| {
                spark.heat -= 4;
                // lint:off stale-pointer: planted
                try sparks.append(gpa, .{ .heat = 1 }); // the bug: the loop walks this list
            }
        }
        try out.print("{d} of 16 sparks cooled", .{countCooled(sparks.items)});
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        var sparks: ArrayList(Spark) = try .initCapacity(gpa, 16);
        defer sparks.deinit(gpa);
        sparks.appendNTimesAssumeCapacity(.{ .heat = 9 }, 16);
        for (0..16) |number| {
            sparks.items[number].heat -= 4; // right: `items` is read anew each time
            try sparks.append(gpa, .{ .heat = 1 });
        }
        try out.print("{d} of 16 sparks cooled", .{countCooled(sparks.items)});
    }
};

/// A CALLBACK THAT CHANGES WHAT THE PHYSICS WORKS ON. A ball hits the wall. The callback takes it away and throws the
/// next one, two meters back. But the step has only reported the touch, and is about to work it out: it knows the ball
/// by its number, and that number is the new ball's by now. zimr's step locks its lists while a callback runs, so
/// nothing has to be written for this one.
///
/// In ship the wall stops the new ball, which is nowhere near it.
///
/// Right: the callback only notes what happened, and the world is changed when the step is done.
pub const callback_removes = struct {
    pub const facts: Facts = .{
        .found_by = .lock,
        .report = list_is_locked,
        .ship = "the next ball flies at 0 m/s",
        .right = "the next ball flies at 10 m/s",
    };

    const Game = struct {
        world: *zp.World,
        ball_shape: zp.ShapeId,
        ball: zp.BodyHandle = .nil,
        is_hit: bool = false,

        /// A wall whose side is at x = 2.1, and a ball that has just reached it.
        fn init(gpa: Allocator, world: *zp.World) !Game {
            const wall_shape: zp.ShapeId = try world.shapes.add(gpa, .{
                .box = .{ .half_extent = vec(0.5, 5, 5), .convex_radius = 0.02 },
            });
            _ = try world.createBody(.{ .shape = wall_shape, .position = vec(2.6, 0, 0), .motion_type = .static });
            const ball_shape: zp.ShapeId = try world.shapes.add(gpa, .{ .sphere = .{ .radius = 0.1 } });
            var game: Game = .{ .world = world, .ball_shape = ball_shape };
            try game.throwBall(2);
            return game;
        }

        fn throwBall(game: *Game, x: f32) !void {
            game.ball = try game.world.createBody(.{ .shape = game.ball_shape, .position = vec(x, 0, 0) });
            try game.world.setLinearVelocity(game.world.allocator, game.ball, vec(10, 0, 0));
        }

        fn takeBall(game: *Game) void {
            _ = game.world.removeBody(game.ball.index());
        }

        fn ballSpeed(game: *const Game) f32 {
            return @abs(game.world.getLinearVelocity(game.ball.index())[0]);
        }
    };

    /// The step calls it when two bodies begin to touch.
    fn throwNextBall(
        context: ?*anyopaque,
        _: *const zp.World,
        _: zp.BodyIndex,
        _: zp.BodyIndex,
        _: u32,
        _: *const zp.Manifold,
        _: *zp.ContactSettings,
    ) void {
        const game: *Game = @ptrCast(@alignCast(context.?));
        game.takeBall(); // the bug: the step still works on this ball
        game.throwBall(0) catch @panic("out of memory");
    }

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        var world: zp.World = try .init(gpa, 16);
        defer world.deinit(gpa);
        var game: Game = try .init(gpa, &world);
        world.contact_listener = .{ .context = &game, .on_contact_added = throwNextBall };
        try zp.step(&world, 1.0 / 60.0);
        try out.print("the next ball flies at {d:.0} m/s", .{game.ballSpeed()});
    }

    fn noteHit(
        context: ?*anyopaque,
        _: *const zp.World,
        _: zp.BodyIndex,
        _: zp.BodyIndex,
        _: u32,
        _: *const zp.Manifold,
        _: *zp.ContactSettings,
    ) void {
        const game: *Game = @ptrCast(@alignCast(context.?));
        game.is_hit = true; // right: a note, and nothing else
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        var world: zp.World = try .init(gpa, 16);
        defer world.deinit(gpa);
        var game: Game = try .init(gpa, &world);
        world.contact_listener = .{ .context = &game, .on_contact_added = noteHit };
        try zp.step(&world, 1.0 / 60.0);
        if (game.is_hit) {
            game.takeBall(); // right: the step is done
            try game.throwBall(0);
        }
        try out.print("the next ball flies at {d:.0} m/s", .{game.ballSpeed()});
    }
};

// ---- Found by the address sanitizer: -Dsanitize=address -------------------------------------------------------------

/// TEXT IN A BUFFER THAT IS GONE. `playerName` writes into a buffer of its own and returns the text. When the function
/// ends, that part of the stack belongs to the next one that is called.
///
/// In ship the second name is written over the first.
///
/// A slice hides it from the compiler. zimr's linter knows this form and refuses it, unless the line is told to pass,
/// as here.
///
/// Right: the caller brings the buffer, and so knows how long the text lives.
pub const returned_buffer = struct {
    pub const facts: Facts = .{
        .found_by = .address,
        .report = used_after_return,
        .ship = "player 2 against player 2",
        .right = "player 1 against player 2",
    };

    noinline fn playerName(number: u32) []const u8 {
        var buffer: [2048]u8 = undefined;
        // lint:off returned-stack-reference: planted
        return bufPrint(&buffer, "player {d}", .{number}) catch "?";
    }

    pub fn wrong(_: Allocator, out: *Writer) !void {
        const first: []const u8 = playerName(1);
        const second: []const u8 = playerName(2);
        try out.print("{s} against {s}", .{ first, second }); // the bug: both buffers are gone
    }

    fn writePlayerName(buffer: []u8, number: u32) []const u8 {
        return bufPrint(buffer, "player {d}", .{number}) catch "?";
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        var first_buffer: [32]u8 = undefined;
        var second_buffer: [32]u8 = undefined; // right: they live as long as the names
        const first: []const u8 = writePlayerName(&first_buffer, 1);
        const second: []const u8 = writePlayerName(&second_buffer, 2);
        try out.print("{s} against {s}", .{ first, second });
    }
};

/// A POINTER TO A COUNT THAT IS GONE. A plot shows a number as it changes, so it keeps a pointer to it. `watch` was
/// given a copy of the number, and it is the copy that the plot points to.
///
/// In ship both plots show the last number that was watched.
///
/// Right: give `watch` the pointer, to a number that lives as long as the plot.
pub const own_variable = struct {
    pub const facts: Facts = .{
        .found_by = .address,
        .report = used_after_return,
        .ship = "the plots show 7 and 7",
        .right = "the plots show 41 and 7",
    };

    noinline fn watch(plots: *ArrayList(*const u32), gpa: Allocator, number: u32) !void {
        var watched: u32 = number;
        try plots.append(gpa, &watched);
    }

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        var plots: ArrayList(*const u32) = .empty;
        defer plots.deinit(gpa);
        try watch(&plots, gpa, 41);
        try watch(&plots, gpa, 7);
        try out.print("the plots show {d} and {d}", .{ plots.items[0].*, plots.items[1].* }); // the bug
    }

    fn watchInPlace(
        plots: *ArrayList(*const u32),
        gpa: Allocator,
        number: *const u32,
    ) !void {
        try plots.append(gpa, number); // right: the pointer comes from the owner
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        var plots: ArrayList(*const u32) = .empty;
        defer plots.deinit(gpa);
        const wood: u32 = 41;
        const stone: u32 = 7;
        try watchInPlace(&plots, gpa, &wood);
        try watchInPlace(&plots, gpa, &stone);
        try out.print("the plots show {d} and {d}", .{ plots.items[0].*, plots.items[1].* });
    }
};

/// A VALUE THAT POINTS INTO ITSELF. `used` points at the `points` of the same path. To return a path is to copy it, and
/// the copy's `used` still points at the variable inside of `init`, which is gone.
///
/// In ship the way home is as long as the hunt, which was made after it.
///
/// The allocator of an arena is such a pointer too. A struct that holds an arena and `arena.allocator()` side by side
/// must never be moved. zimr's linter knows the form that stands here, and refuses it.
///
/// Right: keep the count, and make the slice when it is asked for.
pub const points_into_itself = struct {
    pub const facts: Facts = .{
        .found_by = .address,
        .report = used_after_return,
        .ship = "the way home is 15 m long",
        .right = "the way home is 6 m long",
    };

    fn sumOf(parts: []const f32) f32 {
        var sum: f32 = 0;
        for (parts) |part| {
            sum += part;
        }
        return sum;
    }

    const Path = struct {
        points: [16]f32,
        used: []const f32,

        noinline fn init(count: usize, meters: f32) Path {
            var path: Path = .{ .points = @splat(meters), .used = &.{} };
            // lint:off returned-stack-reference: planted
            path.used = path.points[0..count];
            return path;
        }
    };

    pub fn wrong(_: Allocator, out: *Writer) !void {
        const home: Path = .init(fromOutside(usize, 3), 2);
        const hunt: Path = .init(fromOutside(usize, 3), 5);
        const way: f32 = sumOf(home.used); // the bug: `used` points into the `init` of before
        try out.print("the way home is {d} m long", .{way});
        std.mem.doNotOptimizeAway(&hunt);
    }

    const CountedPath = struct {
        points: [16]f32,
        count: usize,

        fn init(count: usize, meters: f32) CountedPath {
            return .{ .points = @splat(meters), .count = count };
        }

        fn used(path: *const CountedPath) []const f32 {
            return path.points[0..path.count]; // right: of the path that is asked
        }
    };

    pub fn right(_: Allocator, out: *Writer) !void {
        const home: CountedPath = .init(fromOutside(usize, 3), 2);
        try out.print("the way home is {d} m long", .{sumOf(home.used())});
    }
};

/// THE SEVENTH DIE. Six dice lie in a variable, and `sum` was given a pointer without a length and the number of the
/// last die. It was given how many there are instead.
///
/// Ship adds whatever lies behind the dice.
///
/// Right: a slice, and a `for` that ends where it ends.
pub const past_a_variable = struct {
    pub const facts: Facts = .{
        .found_by = .address,
        .report = "MEMORY USED BESIDE A VARIABLE",
        .ship = "the dice show 3348929965",
        .right = "the dice show 21",
        .is_ship_an_example = true,
    };

    noinline fn sum(dice: [*]const u32, last: usize) u32 {
        var total: u32 = 0;
        var index: usize = 0;
        while (index <= last) : (index += 1) {
            total +%= dice[index]; // the bug: `last` is 6, and the last die is number 5
        }
        return total;
    }

    pub fn wrong(_: Allocator, out: *Writer) !void {
        var dice: [6]u32 = .{ 1, 2, 3, 4, 5, 6 };
        try out.print("the dice show {d}", .{sum(&dice, dice.len)});
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        const dice: [6]u32 = .{ 1, 2, 3, 4, 5, 6 };
        var total: u32 = 0;
        for (dice) |number| { // right
            total += number;
        }
        try out.print("the dice show {d}", .{total});
    }
};

// ---- Found by the thread sanitizer: -Dsanitize=thread, Linux --------------------------------------------------------

/// TWO THREADS COUNT TOGETHER. `count += 1` is three steps: read, add, write. When both threads read the same number,
/// one of the two leaves is lost.
///
/// Ship is right on most days: the compiler turns the loop into one addition of 10000, and the two threads hardly ever
/// meet there. In the debug build half of the leaves can be gone.
///
/// Right: each thread counts for itself, and the counts are added when both are done. Where all must see one number at
/// all times, `std.atomic.Value` makes the three steps one.
pub const two_counts = struct {
    pub const facts: Facts = .{
        .found_by = .thread,
        .report = data_race,
        .ship = "20000 of 20000 leaves",
        .right = "20000 of 20000 leaves",
        .is_ship_an_example = true,
    };

    fn countLeaves(count: *u32) void {
        for (0..10_000) |_| {
            count.* += 1;
        }
    }

    pub fn wrong(_: Allocator, out: *Writer) !void {
        var count: u32 = 0;
        const helper: std.Thread = try .spawn(.{}, countLeaves, .{&count});
        countLeaves(&count); // the bug: the helper counts here too
        helper.join();
        try out.print("{d} of 20000 leaves", .{count});
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        var count: u32 = 0;
        var helper_count: u32 = 0; // right: a count for each
        const helper: std.Thread = try .spawn(.{}, countLeaves, .{&helper_count});
        countLeaves(&count);
        helper.join();
        try out.print("{d} of 20000 leaves", .{count + helper_count});
    }
};

/// READY BEFORE IT IS WRITTEN. The loader writes how many rooms there are, and then says that the level is ready.
/// `.monotonic` promises nothing about the order in which another thread sees the two.
///
/// Ship is right on a PC, whose processor keeps the order of what is written. On a phone the flag can arrive before the
/// rooms do, once in a million levels.
///
/// Right: write the flag with `.release` and read it with `.acquire`. Whoever sees the flag then sees all that was
/// written before it.
pub const early_flag = struct {
    pub const facts: Facts = .{
        .found_by = .thread,
        .report = data_race,
        .ship = "the level has 12 rooms",
        .right = "the level has 12 rooms",
        .is_ship_an_example = true,
    };

    const Level = struct {
        room_count: u32 = 0,
        is_ready: std.atomic.Value(bool) = .init(false),

        fn load(level: *Level) void {
            level.room_count = 12;
            level.is_ready.store(true, .monotonic);
        }

        fn loadInOrder(level: *Level) void {
            level.room_count = 12;
            level.is_ready.store(true, .release); // right
        }
    };

    pub fn wrong(_: Allocator, out: *Writer) !void {
        var level: Level = .{};
        const loader: std.Thread = try .spawn(.{}, Level.load, .{&level});
        defer loader.join();
        while (!level.is_ready.load(.monotonic)) {
            std.atomic.spinLoopHint();
        }
        const room_count: u32 = level.room_count; // the bug: the flag says nothing about the rooms
        try out.print("the level has {d} rooms", .{room_count});
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        var level: Level = .{};
        const loader: std.Thread = try .spawn(.{}, Level.loadInOrder, .{&level});
        defer loader.join();
        while (!level.is_ready.load(.acquire)) { // right
            std.atomic.spinLoopHint();
        }
        const room_count: u32 = level.room_count;
        try out.print("the level has {d} rooms", .{room_count});
    }
};

/// ONE LIST FOR TWO THREADS. To append is to read the length, write the entry and write the length. Two threads that
/// read the same length write their sparks into the same place.
///
/// Ship loses sparks wherever the two meet, another number in every run. If the list had to grow as well, both would
/// free the old block.
///
/// Right: a list for each thread, put together when both are done.
pub const list_from_two_threads = struct {
    pub const facts: Facts = .{
        .found_by = .thread,
        .report = data_race,
        .ship = "70561 of 100000 sparks",
        .right = "100000 of 100000 sparks",
        .is_ship_an_example = true,
    };

    fn addSparks(sparks: *ArrayList(u32)) void {
        for (0..50_000) |number| {
            sparks.appendAssumeCapacity(_u32(number));
        }
    }

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        var sparks: ArrayList(u32) = try .initCapacity(gpa, 100_000);
        defer sparks.deinit(gpa);
        const helper: std.Thread = try .spawn(.{}, addSparks, .{&sparks});
        addSparks(&sparks); // the bug: the helper fills this list too
        helper.join();
        try out.print("{d} of 100000 sparks", .{sparks.items.len});
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        var sparks: ArrayList(u32) = try .initCapacity(gpa, 100_000);
        defer sparks.deinit(gpa);
        var helper_sparks: ArrayList(u32) = try .initCapacity(gpa, 50_000); // right: a list for each
        defer helper_sparks.deinit(gpa);
        const helper: std.Thread = try .spawn(.{}, addSparks, .{&helper_sparks});
        addSparks(&sparks);
        helper.join();
        sparks.appendSliceAssumeCapacity(helper_sparks.items);
        try out.print("{d} of 100000 sparks", .{sparks.items.len});
    }
};

// ---- A graphics card for the bugs below -----------------------------------------------------------------------------

const triangle_vs_io = @import("pipeline_basic_vs_io.zig");
const triangle_fs_io = @import("pipeline_basic_fs_io.zig");

/// Of each corner the place, x and y from -1 to 1, and the color.
const Triangle = [3][5]f32;
const white_triangle: Triangle = .{
    .{ 0, 0.9, 1, 1, 1 },
    .{ -0.9, -0.9, 1, 1, 1 },
    .{ 0.9, -0.9, 1, 1, 1 },
};

/// A graphics card without a window: what the bugs below draw and copy with.
const Card = struct {
    device: wgpu.DeviceHandle,
    queue: wgpu.QueueHandle,

    const picture_format: wgpu.TextureFormat = .rgba8_unorm;
    const picture_size: u32 = 64;
    /// How far apart the rows of a picture lie in a buffer it was copied to: a multiple of 256, always.
    const row_bytes: u32 = 256;

    fn open() !Card {
        try wgpu.vulkan_host.startHeadless();
        const device: wgpu.DeviceHandle = wgpu.initDevice();
        return .{ .device = device, .queue = wgpu.getQueue(device) };
    }

    /// A buffer that holds `numbers`, to be copied from and to.
    fn buffer(card: Card, label: []const u8, numbers: []const u32) wgpu.BufferHandle {
        const made: wgpu.BufferHandle = wgpu.createBuffer(card.device, .{
            .label = label,
            .size = numbers.len * 4,
            .usage = .{ .copy_src = true, .copy_dst = true },
        });
        wgpu.queueWriteBuffer(card.queue, made, 0, sliceAsBytes(numbers));
        return made;
    }

    /// An empty picture, to be drawn into and copied from.
    fn picture(card: Card, label: []const u8) wgpu.TextureHandle {
        return wgpu.createTexture(card.device, .{
            .label = label,
            .width = picture_size,
            .height = picture_size,
            .format = picture_format,
            .usage = .{ .render_attachment = true, .copy_src = true },
        });
    }

    /// The first number in `source`, read back from the card.
    fn firstNumber(card: Card, source: wgpu.BufferHandle) u32 {
        const landing: wgpu.BufferHandle = wgpu.createBuffer(card.device, .{
            .label = "landing",
            .size = 4,
            .usage = .{ .map_read = true, .copy_dst = true },
        });
        defer wgpu.destroyBuffer(landing);
        const encoder: wgpu.CommandEncoderHandle = wgpu.createCommandEncoder(card.device);
        wgpu.copyBufferToBuffer(encoder, source, 0, landing, 0, 4);
        wgpu.queueSubmit(card.queue, wgpu.finishCommandEncoder(encoder));
        wgpu.queueWaitIdle(card.queue);
        const read: wgpu.BufferRead = wgpu.bufferReadStart(landing, 4);
        defer wgpu.bufferReadRelease(read);
        while (!wgpu.bufferReadPoll(read)) {}
        var number: u32 = 0;
        wgpu.bufferReadInto(read, asBytes(&number));
        return number;
    }
};

/// A picture to draw into, and the view that a pass needs of it.
const Target = struct {
    picture: wgpu.TextureHandle,
    view: wgpu.TextureViewHandle,

    fn init(card: Card) Target {
        const picture: wgpu.TextureHandle = card.picture("target");
        return .{ .picture = picture, .view = wgpu.createTextureView(picture) };
    }

    fn deinit(target: Target) void {
        wgpu.destroyTextureView(target.view);
        wgpu.destroyTexture(target.picture);
    }

    /// A pass that begins by making the picture black.
    fn beginPass(target: Target, encoder: wgpu.CommandEncoderHandle) wgpu.RenderPassEncoderHandle {
        return wgpu.render_pass.begin(.{
            .encoder = encoder,
            .color_view = target.view,
            .clear = .{ .r = 0, .g = 0, .b = 0, .a = 1 },
        });
    }
};

/// Draws a white triangle over the middle of a black picture, with a pipeline made for pictures of `format`, and
/// says which color the middle has.
fn drawTriangle(
    card: Card,
    gpa: Allocator,
    corners: wgpu.BufferHandle,
    format: wgpu.TextureFormat,
) ![]const u8 {
    wgpu.queueWriteBuffer(card.queue, corners, 0, asBytes(&white_triangle));
    var pipelines: z.PipelineCache = .init(gpa, card.device);
    defer pipelines.deinit();
    var frame: z.GpuFrame = .{ .device = card.device, .queue = card.queue, .pipeline_cache = &pipelines };
    var shader: z.shader.LoadedShader(triangle_fs_io) = try z.shader.loadShaderVF(triangle_vs_io, triangle_fs_io, .{
        .f = &frame,
        .gpa = gpa,
        .vs_wgsl_source = @embedFile("pipeline_basic_vs.wgsl"),
        .fs_wgsl_source = @embedFile("pipeline_basic_fs.wgsl"),
        .vertex_buffer_layouts = &.{z.shader.vertexLayout(triangle_vs_io)},
        .color_format = format,
        .label = "triangle",
    });
    defer shader.deinit();
    const target: Target = .init(card);
    defer target.deinit();
    const encoder: wgpu.CommandEncoderHandle = wgpu.createCommandEncoder(card.device);
    const pass: wgpu.RenderPassEncoderHandle = target.beginPass(encoder);
    var state: z.PassState = .{ .pass = pass };
    shader.bindForDraw(&state);
    shader.setVertex(&state, 0, corners, @sizeOf(Triangle));
    shader.draw(&state, white_triangle.len, 1);
    wgpu.render_pass.end(pass);
    const size: u32 = Card.picture_size;
    const black: [Card.row_bytes * size / 4]u32 = @splat(0);
    const pixels: wgpu.BufferHandle = card.buffer("pixels", &black);
    defer wgpu.destroyBuffer(pixels);
    wgpu.copyTextureToBuffer(encoder, target.picture, pixels, Card.row_bytes, size, size);
    const middle: wgpu.BufferHandle = card.buffer("middle", &.{0});
    defer wgpu.destroyBuffer(middle);
    wgpu.copyBufferToBuffer(encoder, pixels, (Card.row_bytes + 4) * size / 2, middle, 0, 4);
    wgpu.queueSubmit(card.queue, wgpu.finishCommandEncoder(encoder));
    return switch (card.firstNumber(middle)) {
        0xffffffff => "white",
        0xff000000 => "black",
        else => "of another color",
    };
}

// ---- Found by Vulkan's validation layer: debug and release ----------------------------------------------------------

/// A COPY LARGER THAN ITS PLACE. 512 bytes are copied into a buffer that has 256.
///
/// In ship the graphics card goes on behind the buffer and writes over the scores. Another card may stop instead, and
/// take the whole picture with it.
///
/// The layer says: "size (512) is greater than the destination buffer size (256)".
///
/// Right: copy no more than fits.
pub const copy_past_the_end = struct {
    pub const facts: Facts = .{
        .found_by = .vulkan,
        .report = "VUID-vkCmdCopyBuffer-size-00116",
        .ship = "the first score is 7",
        .right = "the first score is 1",
    };

    fn copySevens(out: *Writer, byte_count: u32) !void {
        const card: Card = try .open();
        const sevens: wgpu.BufferHandle = card.buffer("sevens", &@as([128]u32, @splat(7)));
        defer wgpu.destroyBuffer(sevens);
        const small: wgpu.BufferHandle = card.buffer("small", &@as([64]u32, @splat(0)));
        defer wgpu.destroyBuffer(small);
        const scores: wgpu.BufferHandle = card.buffer("scores", &@as([64]u32, @splat(1)));
        defer wgpu.destroyBuffer(scores);
        const encoder: wgpu.CommandEncoderHandle = wgpu.createCommandEncoder(card.device);
        wgpu.copyBufferToBuffer(encoder, sevens, 0, small, 0, byte_count);
        wgpu.queueSubmit(card.queue, wgpu.finishCommandEncoder(encoder));
        try out.print("the first score is {d}", .{card.firstNumber(scores)});
    }

    pub fn wrong(_: Allocator, out: *Writer) !void {
        try copySevens(out, 512); // the bug: `small` has 256 bytes
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        try copySevens(out, 256); // right
    }
};

/// A BUFFER USED FOR SOMETHING ELSE. A buffer says when it is made what it will be used for, and the driver chooses its
/// memory by that. This one says only that it is copied into, and is then drawn from.
///
/// Ship draws the triangle all the same, on this card. A card that keeps its kinds of memory apart may not, and a
/// browser refuses.
///
/// The layer says: "requires VK_BUFFER_USAGE_VERTEX_BUFFER_BIT", names the buffer "corners" and the line that draws.
///
/// Right: `.vertex = true`.
pub const missing_use = struct {
    pub const facts: Facts = .{
        .found_by = .vulkan,
        .report = "VUID-vkCmdBindVertexBuffers-pBuffers-00627",
        .ship = "the triangle is white",
        .right = "the triangle is white",
        .is_ship_an_example = true,
        .has_line = false,
    };

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        const card: Card = try .open();
        const corners: wgpu.BufferHandle = wgpu.createBuffer(card.device, .{
            .label = "corners",
            .size = @sizeOf(Triangle),
            .usage = .{ .copy_dst = true }, // the bug: nothing about drawing
        });
        defer wgpu.destroyBuffer(corners);
        try out.print("the triangle is {s}", .{try drawTriangle(card, gpa, corners, .rgba8_unorm)});
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        const card: Card = try .open();
        const corners: wgpu.BufferHandle = wgpu.createBuffer(card.device, .{
            .label = "corners",
            .size = @sizeOf(Triangle),
            .usage = .{ .copy_dst = true, .vertex = true }, // right
        });
        defer wgpu.destroyBuffer(corners);
        try out.print("the triangle is {s}", .{try drawTriangle(card, gpa, corners, .rgba8_unorm)});
    }
};

/// A SHADER MADE FOR ANOTHER FORMAT. A pipeline is made for pictures of one format. This one was made for blue, green,
/// red, and draws into a picture of red, green, blue.
///
/// Ship draws. White looks right, so nobody notices until the first red thing is blue, on some cards.
///
/// The layer says that the picture's format "must match corresponding format" of the pipeline, and names both.
///
/// Right: take the format from the picture that is drawn into.
pub const other_format = struct {
    pub const facts: Facts = .{
        .found_by = .vulkan,
        .report = "VUID-vkCmdDraw-dynamicRenderingUnusedAttachments-08910",
        .ship = "the triangle is white",
        .right = "the triangle is white",
        .is_ship_an_example = true,
    };

    fn draw(gpa: Allocator, out: *Writer, format: wgpu.TextureFormat) !void {
        const card: Card = try .open();
        const corners: wgpu.BufferHandle = wgpu.createBuffer(card.device, .{
            .label = "corners",
            .size = @sizeOf(Triangle),
            .usage = .{ .copy_dst = true, .vertex = true },
        });
        defer wgpu.destroyBuffer(corners);
        try out.print("the triangle is {s}", .{try drawTriangle(card, gpa, corners, format)});
    }

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        try draw(gpa, out, .bgra8_unorm); // the bug: `Card.picture` makes them as `.rgba8_unorm`
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        try draw(gpa, out, Card.picture_format); // right
    }
};

/// A PICTURE THAT NOBODY RELEASES. What lies on the graphics card is not on the heap, and `z.host.heap` knows nothing
/// of it. The layer does: it says at the end that the picture "has not been destroyed".
///
/// Ship runs on until the card's memory is full.
///
/// Right: `defer`, as for any other memory. The label is what the report has to go by, so give every picture one.
pub const never_released = struct {
    pub const facts: Facts = .{
        .found_by = .vulkan,
        .report = "VUID-vkDestroyDevice-device-05137",
        .ship = "the picture is there",
        .right = "the picture is there",
        .has_line = false,
    };

    pub fn wrong(_: Allocator, out: *Writer) !void {
        const card: Card = try .open();
        const picture: wgpu.TextureHandle = card.picture("sky"); // the bug: who releases it?
        try out.print("the picture is {s}", .{if (picture == .invalid) "missing" else "there"});
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        const card: Card = try .open();
        const picture: wgpu.TextureHandle = card.picture("sky");
        defer wgpu.destroyTexture(picture); // right
        try out.print("the picture is {s}", .{if (picture == .invalid) "missing" else "there"});
    }
};

/// A COPY IN THE MIDDLE OF DRAWING. Between the beginning and the end of a render pass, a card may only draw: some
/// cards keep the picture in small pieces for that time, and nothing else fits in.
///
/// Ship copies, on this card. On a phone the piece of the picture that was being drawn can be lost.
///
/// The layer says that the copy must not come "inside an active VkRenderPass".
///
/// Right: copy before the pass begins, or after it ends.
pub const copy_in_a_pass = struct {
    pub const facts: Facts = .{
        .found_by = .vulkan,
        .report = "VUID-vkCmdCopyBuffer-renderpass",
        .ship = "the first score is 7",
        .right = "the first score is 7",
        .is_ship_an_example = true,
    };

    pub fn wrong(_: Allocator, out: *Writer) !void {
        const card: Card = try .open();
        const scores: wgpu.BufferHandle = card.buffer("scores", &.{1});
        defer wgpu.destroyBuffer(scores);
        const sevens: wgpu.BufferHandle = card.buffer("sevens", &.{7});
        defer wgpu.destroyBuffer(sevens);
        const target: Target = .init(card);
        defer target.deinit();
        const encoder: wgpu.CommandEncoderHandle = wgpu.createCommandEncoder(card.device);
        const pass: wgpu.RenderPassEncoderHandle = target.beginPass(encoder);
        wgpu.copyBufferToBuffer(encoder, sevens, 0, scores, 0, 4); // the bug: the pass is open
        wgpu.render_pass.end(pass);
        wgpu.queueSubmit(card.queue, wgpu.finishCommandEncoder(encoder));
        try out.print("the first score is {d}", .{card.firstNumber(scores)});
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        const card: Card = try .open();
        const scores: wgpu.BufferHandle = card.buffer("scores", &.{1});
        defer wgpu.destroyBuffer(scores);
        const sevens: wgpu.BufferHandle = card.buffer("sevens", &.{7});
        defer wgpu.destroyBuffer(sevens);
        const target: Target = .init(card);
        defer target.deinit();
        const encoder: wgpu.CommandEncoderHandle = wgpu.createCommandEncoder(card.device);
        wgpu.copyBufferToBuffer(encoder, sevens, 0, scores, 0, 4); // right: before the pass
        const pass: wgpu.RenderPassEncoderHandle = target.beginPass(encoder);
        wgpu.render_pass.end(pass);
        wgpu.queueSubmit(card.queue, wgpu.finishCommandEncoder(encoder));
        try out.print("the first score is {d}", .{card.firstNumber(scores)});
    }
};

/// A PASS THAT NOBODY ENDED. An early `return` between the beginning and the end of a pass is enough.
///
/// Ship clears the picture, on this card.
///
/// The layer says that the list of commands was closed "inside an active VkRenderPass".
///
/// Right: a `defer` on the line after the one that begins it, in a block of its own.
pub const pass_left_open = struct {
    pub const facts: Facts = .{
        .found_by = .vulkan,
        .report = "VUID-vkEndCommandBuffer-commandBuffer-00060",
        .ship = "the picture is cleared",
        .right = "the picture is cleared",
        .is_ship_an_example = true,
    };

    pub fn wrong(_: Allocator, out: *Writer) !void {
        const card: Card = try .open();
        const target: Target = .init(card);
        defer target.deinit();
        const encoder: wgpu.CommandEncoderHandle = wgpu.createCommandEncoder(card.device);
        _ = target.beginPass(encoder);
        wgpu.queueSubmit(card.queue, wgpu.finishCommandEncoder(encoder)); // the bug: the pass is still open
        try out.print("the picture is cleared", .{});
    }

    pub fn right(_: Allocator, out: *Writer) !void {
        const card: Card = try .open();
        const target: Target = .init(card);
        defer target.deinit();
        const encoder: wgpu.CommandEncoderHandle = wgpu.createCommandEncoder(card.device);
        {
            const pass: wgpu.RenderPassEncoderHandle = target.beginPass(encoder);
            defer wgpu.render_pass.end(pass); // right: every way out of this block ends it
        }
        wgpu.queueSubmit(card.queue, wgpu.finishCommandEncoder(encoder));
        try out.print("the picture is cleared", .{});
    }
};

// ---- Found by nothing -----------------------------------------------------------------------------------------------

/// A NUMBER THAT WAS NEVER SET. The new lamp gets a place and a reach, and nobody sets its brightness. It has whatever
/// was in that memory before.
///
/// In ship the new lamp is as bright as the one that hung there before it.
///
/// A debug build fills new memory with the byte 0xAA, and that is all the help there is when it runs: as a float it is
/// -0.0000000000003, as a `u32` 2863311530. When you see one of these, look for what was never set. zimr's linter knows
/// this one form of it, new memory whose fields are set one by one, and refuses it unless the line is told to pass, as
/// here.
///
/// Right: set the whole struct at once. The compiler then asks for every field that has no default.
pub const never_set = struct {
    pub const facts: Facts = .{
        .found_by = .nothing,
        .ship = "the new lamp has a brightness of 9",
        .right = "the new lamp has a brightness of 1",
    };
    const Lamp = struct { place: [3]f32, reach: f32, brightness: f32 };

    fn hangOldLamp(gpa: Allocator) !void {
        const lamp: *Lamp = try gpa.create(Lamp);
        defer gpa.destroy(lamp);
        lamp.* = .{ .place = .{ 0, 3, 0 }, .reach = 5, .brightness = 9 };
        std.mem.doNotOptimizeAway(lamp);
    }

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        try hangOldLamp(gpa);
        const lamp: *Lamp = try gpa.create(Lamp);
        defer gpa.destroy(lamp);
        // lint:off whole-init-first: planted
        lamp.place = .{ 1, 3, 0 };
        lamp.reach = 5; // the bug: and the brightness?
        try out.print("the new lamp has a brightness of {d}", .{lamp.brightness});
    }

    pub fn right(gpa: Allocator, out: *Writer) !void {
        try hangOldLamp(gpa);
        const lamp: *Lamp = try gpa.create(Lamp);
        defer gpa.destroy(lamp);
        lamp.* = .{ .place = .{ 1, 3, 0 }, .reach = 5, .brightness = 1 }; // right: nothing can be forgotten
        try out.print("the new lamp has a brightness of {d}", .{lamp.brightness});
    }
};

/// A NUMBER THAT MEANS SOMEBODY ELSE BY NOW. To keep a place in a list is better than to keep a pointer, and still a
/// place says nothing about who is there. The wolf falls and `swapRemove` puts the last one of the list, the merchant,
/// in its place.
///
/// In every build the arrow that was meant for the wolf hits the merchant. No memory was used wrongly, so nothing
/// stops.
///
/// Right: a `z.entities.SlotMap`. Its key holds the place and how many were there before; once the wolf is gone, its
/// key finds nothing.
pub const stale_place = struct {
    pub const facts: Facts = .{
        .found_by = .nothing,
        .ship = "the merchant has 70 health",
        .right = "the merchant has 100 health",
    };
    const Person = struct { name: []const u8, health: i32 };

    pub fn wrong(gpa: Allocator, out: *Writer) !void {
        var people: ArrayList(Person) = .empty;
        defer people.deinit(gpa);
        try people.append(gpa, .{ .name = "wolf", .health = 40 });
        try people.append(gpa, .{ .name = "merchant", .health = 100 });
        const target: usize = 0;
        _ = people.swapRemove(0);
        people.items[target].health -= 30; // the bug: place 0 is the merchant's now
        try out.print("the {s} has {d} health", .{ people.items[0].name, people.items[0].health });
    }

    const People = z.entities.SlotMap(Person, .{});

    pub fn right(gpa: Allocator, out: *Writer) !void {
        var people: People = try .init(gpa, 16);
        defer people.deinit(gpa);
        const wolf: People.Key = try people.put(.{ .name = "wolf", .health = 40 });
        const merchant: People.Key = try people.put(.{ .name = "merchant", .health = 100 });
        const target: People.Key = wolf;
        people.remove(wolf);
        if (people.get(target)) |person| { // right: null, as the wolf is gone
            person.health -= 30;
        }
        const person: *const Person = people.get(merchant).?;
        try out.print("the {s} has {d} health", .{ person.name, person.health });
    }
};

// ---- To read and to run them ----------------------------------------------------------------------------------------

const this_file = @This();

pub const Side = enum { wrong, right };

/// Where a bug stands in this file, for the window that shows it and the check that looks for its line in a report.
pub const Passage = struct {
    /// Its lines from behind the facts to its end, and the number of the first of them.
    code: []const u8,
    first_line: usize,
    /// The number of the line marked "the bug".
    bug_line: usize,
};

/// All the bugs together: their names, what this file says about them, and the way to run one.
pub const all = struct {
    /// This file as text.
    const source: []const u8 = @embedFile("bugs.zig");

    /// Every struct above that has `facts`, in the order of this file.
    pub const names: []const []const u8 = blk: {
        var found: []const []const u8 = &.{};
        for (std.meta.declarations(this_file)) |name| {
            const is_type: bool = @TypeOf(@field(this_file, name)) == type;
            if (is_type and @hasDecl(@field(this_file, name), "facts")) {
                found = found ++ .{name};
            }
        }
        break :blk found;
    };

    pub fn factsOf(name: []const u8) ?Facts {
        inline for (names) |known| {
            if (eql(u8, known, name)) {
                return @field(this_file, known).facts;
            }
        }
        return null;
    }

    pub fn passageOf(name: []const u8) Passage {
        const start: usize = placeOf("pub const {s} = struct {{", name);
        const facts_end: usize = indexOfPos(u8, source, start, "\n    };\n").? + "\n    };\n".len;
        const code_start: usize = facts_end + @intFromBool(source[facts_end] == '\n');
        const code_end: usize = indexOfPos(u8, source, code_start, "\n};\n").?;
        const bug: usize = indexOfPos(u8, source, code_start, "// the bug").?;
        return .{
            .code = source[code_start..code_end],
            .first_line = lineAt(code_start),
            .bug_line = lineAt(bug),
        };
    }

    /// What this file says at its head, with its slashes.
    pub fn introduction() []const u8 {
        return source[0..indexOfPos(u8, source, 0, "\n\n").?];
    }

    /// What the comment above a bug says, with its slashes.
    pub fn commentOfBug(name: []const u8) []const u8 {
        return commentAbove(placeOf("pub const {s} = struct {{", name));
    }

    /// What the comment above one of the finders says, with its slashes.
    pub fn commentOfFinder(finder: Finder) []const u8 {
        return commentAbove(placeOf("    {s},", @tagName(finder)));
    }

    /// Where the line begins that has `name` in the place of the `{s}` in `line`.
    fn placeOf(comptime line: []const u8, name: []const u8) usize {
        var buffer: [128]u8 = undefined;
        const wanted: []const u8 = bufPrint(&buffer, "\n" ++ line ++ "\n", .{name}) catch @panic("a longer name");
        return indexOfPos(u8, source, 0, wanted).? + 1;
    }

    /// The lines of comment that end right above the line at `start`.
    fn commentAbove(start: usize) []const u8 {
        var first: usize = start;
        while (true) {
            const before: usize = if (lastIndexOfScalar(u8, source[0 .. first - 1], '\n')) |end| end + 1 else 0;
            if (!startsWith(u8, trimStart(u8, source[before..first], " "), "///")) {
                return source[first..start];
            }
            first = before;
        }
    }

    fn lineAt(place: usize) usize {
        return 1 + countScalar(u8, source[0..place], '\n');
    }

    /// Runs one side of a bug as the only thing its program does, for a bug stops the program that has it. What it says
    /// goes to standard output, a report to standard error. Returns what the program ends with: 0 when nothing was
    /// found, 1 for blocks that were not freed or a message of the validation layer, 2 for a name that no bug has.
    ///
    /// Without `has_graphics` the bugs that need a graphics card are left out, and the engine with them.
    pub fn plant(
        comptime has_graphics: bool,
        io: Io,
        name: []const u8,
        side: Side,
    ) !u8 {
        var buffer: [256]u8 = undefined;
        var stdout: Io.File.Writer = Io.File.stdout().writerStreaming(io, &buffer);
        const is_known: bool = try runPlanted(has_graphics, name, side, z.host.heap, &stdout.interface);
        if (!is_known) {
            return 2;
        }
        try stdout.interface.writeByte('\n');
        try stdout.interface.flush();
        if (has_graphics) {
            const messages: wgpu.vulkan_host.MessageCounts = wgpu.vulkan_host.shutdown();
            if (messages.errors + messages.warnings > 0) {
                return 1;
            }
        }
        return @intFromBool(!z.host.isHeapEmpty());
    }

    /// Its name tells the window where the calls of a bug end and those that every report has begin.
    fn runPlanted(
        comptime has_graphics: bool,
        name: []const u8,
        side: Side,
        gpa: Allocator,
        out: *Writer,
    ) !bool {
        inline for (names) |known| {
            const Bug: type = @field(this_file, known);
            const is_left_out: bool = !has_graphics and Bug.facts.found_by == .vulkan;
            if (comptime is_left_out) {
                continue;
            }
            if (eql(u8, known, name)) {
                switch (side) {
                    .wrong => try Bug.wrong(gpa, out),
                    .right => try Bug.right(gpa, out),
                }
                return true;
            }
        }
        return false;
    }
};
