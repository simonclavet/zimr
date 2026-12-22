//! lint:alias memwatch
//! MemWatch - a per-frame wasm-linear-memory growth watchdog.
//!
//! Wasm linear memory only ever grows; an unbounded per-frame leak therefore
//! marches silently into the ~2GB trap and kills the tab with no diagnostic.
//! This is a smoke detector: sample `@wasmMemorySize` once per frame and shout
//! (once, then throttled) when memory climbs well past where it last settled.
//! It does not say *where* - it converts "silent death in 20s" into "something
//! is leaking, go look", which is the expensive half of the diagnosis.
//!
//! False positives are avoided without any manual hooks: a legitimate one-time
//! load (scene change, launcher child swap) grows memory then *plateaus*. When
//! growth stalls for `plateau_needed` frames we accept the new high-water as the
//! settled floor, so only growth that *keeps going* (a real leak) ever warns. And one
//! frame's growth counts for at most `most_counted_a_frame_pages`: a load larger than the
//! whole warning margin - a 90 MB capture dropped on a page, and the job's answer - is a
//! step or two, not a climb.
//!
//! State lives in a struct (held on the App), not a module global, and the whole
//! thing compiles to nothing in ship.
const std = @import("std");
const Allocator = std.mem.Allocator;
const testing_allocator = std.testing.allocator;
const ArrayList = std.ArrayList;
const builtin = @import("builtin");
const build_options = @import("build_options");
const leakwatch = @import("leakwatch.zig");

// lint:off arch-check: wasm's linear memory is what is watched
const is_wasm: bool = builtin.target.cpu.arch == .wasm32;
/// On in debug / release-with-asserts; compiled out in ship (matches assertf).
const active: bool = builtin.mode == .debug or
    (@hasDecl(build_options, "assert_log") and build_options.assert_log);

pub const MemWatch = struct {
    high_water_pages: u32 = 0, // most wasm pages (64 KiB) seen so far
    baseline_pages: u32 = 0, // last settled floor; growth is measured from here
    plateau_frames: u32 = 0, // consecutive frames with no new high-water
    /// The climb counted so far, each frame's growth for at most `most_counted_a_frame_pages`:
    /// from the settled floor, or from the last warning.
    climbed_pages: u32 = 0,

    const page_kib: u32 = 64;
    /// A counted climb this high is a leak: warn. Counted again from there, so a continuing
    /// leak keeps shouting, once a margin rather than every frame.
    const warn_margin_pages: u32 = (128 * 1024) / page_kib; // 128 MiB
    /// The most that one frame's growth counts for. A leak that passes it still warns after 16 of
    /// its frames, before the ~2GB trap unless it leaks over 128 MiB in each.
    const most_counted_a_frame_pages: u32 = (8 * 1024) / page_kib; // 8 MiB
    /// Frames of no growth before we accept the high-water as the new floor.
    const plateau_needed: u32 = 120; // ~2s at 60fps

    /// A climb to warn of: how far above the settled floor the memory is, and its size, in MiB.
    const Climb = struct { grew_mib: u32, total_mib: u32 };

    /// One frame's look at the memory, `pages` its size now: null, or the climb to warn of.
    fn look(self: *MemWatch, pages: u32) ?Climb {
        const is_the_first_look: bool = self.high_water_pages == 0;
        if (is_the_first_look) {
            self.high_water_pages = pages;
            self.baseline_pages = pages;
            return null;
        }
        const has_grown: bool = pages > self.high_water_pages;
        if (has_grown) {
            self.climbed_pages += @min(pages - self.high_water_pages, most_counted_a_frame_pages);
            self.high_water_pages = pages;
            self.plateau_frames = 0;
        } else {
            self.plateau_frames += 1;
            const has_settled: bool = self.plateau_frames >= plateau_needed;
            if (has_settled) {
                // Settled - treat the current high-water as legitimate so a
                // one-time load doesn't read as a leak.
                self.baseline_pages = self.high_water_pages;
                self.climbed_pages = 0;
            }
        }
        const is_a_climb: bool = self.climbed_pages >= warn_margin_pages;
        if (!is_a_climb) {
            return null;
        }
        self.climbed_pages = 0;
        return .{
            .grew_mib = ((self.high_water_pages - self.baseline_pages) * page_kib) / 1024,
            .total_mib = (self.high_water_pages * page_kib) / 1024,
        };
    }

    /// Call once per frame, after the frame's work. `frame` is any monotonic
    /// per-frame counter (used only for the message).
    pub fn tick(self: *MemWatch, frame: u64) void {
        if (comptime !active) {
            return;
        }
        if (comptime !is_wasm) {
            return;
        }
        if (self.look(@intCast(@wasmMemorySize(0)))) |climb| {
            std.log.err(
                "memwatch: wasm memory climbed {d} MiB above its settled floor (now {d} MiB) " ++
                    "without plateauing (frame {d}) — likely a per-frame leak: an unreset frame " ++
                    "arena, an unfreed GPU readback, or a growing list. Wasm memory never shrinks, " ++
                    "so this trends toward the ~2GB trap.",
                .{ climb.grew_mib, climb.total_mib, frame },
            );
        }
    }
};

/// An allocator shim that tracks NET live bytes through a backing allocator, for
/// the smoke harness's per-lifecycle CPU-leak probe - the precise, fragmentation-
/// free twin of the GPU handle census.
///
/// The app runs TWO of these over the same backing allocator - `label = "example"`
/// for what the example allocates, `"engine"` for the engine's own subsystems - so a
/// leak report can say which side grew (see `App.engine_gpa`).
///
/// ** THE ONE MISUSE A COUNTER CAN SEE BY ITSELF: freeing more than it handed out.
/// That means memory allocated through the OTHER counter was freed through this one -
/// an ownership mix-up, since both share the backing allocator and nothing else would
/// notice. Without a check it is a bare "integer overflow" panic in a Debug build and
/// a silent wrap in a release one. Instead it is logged with the label and the sizes,
/// counted in `wrong_side_frees`, and the tally clamps at zero. It cannot catch the
/// mirror case (a cross-free that does not underflow) - that is what the gate's
/// "net live bytes grew" on one side and shrank on the other would show.
pub const CountingAllocator = struct {
    backing: Allocator,
    live_bytes: usize = 0,
    /// Which side this counts ("example" / "engine"), for the misuse message.
    label: []const u8 = "",
    /// Frees (or shrinks) that took more bytes than this counter had live - see above.
    wrong_side_frees: u32 = 0,
    /// The attribution tracer, when a host turned it on (`--leak-trace`): it sits UNDER
    /// this counter (`backing` is its allocator) and records every allocation with its
    /// side, phase and scope. Null the rest of the time, which costs one branch per call.
    watch: ?*leakwatch.LeakWatch = null,

    const vtable: Allocator.VTable = .{
        .alloc = alloc,
        .resize = resize,
        .remap = remap,
        .free = free,
    };

    /// Remove `n` bytes from the tally, catching an ownership mix-up instead of
    /// wrapping around or panicking on an overflow nobody could read.
    fn subtract(self: *CountingAllocator, n: usize) void {
        if (n > self.live_bytes) {
            self.wrong_side_frees += 1;
            // `warn`, not `err`: the smoke gate fails on `wrong_side_frees` itself (a
            // number, not a log line), and an `err` log would fail this guard's own test.
            std.log.warn(
                "memwatch: the '{s}' allocator was asked to free {d} bytes but only {d} are live " ++
                    "through it - memory allocated through the OTHER allocator (example vs engine) " ++
                    "was freed through this one. Free with the allocator that made it.",
                .{ self.label, n, self.live_bytes },
            );
            self.live_bytes = 0;
            return;
        }
        self.live_bytes -= n;
    }

    pub fn allocator(self: *CountingAllocator) Allocator {
        return .{ .ptr = self, .vtable = &vtable };
    }

    /// Tell the tracer (if any) which side the next call comes through.
    fn noteSide(self: *CountingAllocator) void {
        if (self.watch) |w| {
            w.side_hint = self.label;
        }
    }

    fn alloc(
        ctx: *anyopaque,
        len: usize,
        alignment: std.mem.Alignment,
        ra: usize,
    ) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.noteSide();
        const p: [*]u8 = self.backing.rawAlloc(len, alignment, ra) orelse return null;
        self.live_bytes += len;
        return p;
    }

    /// Apply a size change: growth adds, shrinkage goes through `subtract`.
    fn adjust(self: *CountingAllocator, old_len: usize, new_len: usize) void {
        if (new_len >= old_len) {
            self.live_bytes += new_len - old_len;
        } else {
            self.subtract(old_len - new_len);
        }
    }

    fn resize(
        ctx: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        ra: usize,
    ) bool {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.noteSide();
        if (self.backing.rawResize(memory, alignment, new_len, ra)) {
            self.adjust(memory.len, new_len);
            return true;
        }
        return false;
    }

    fn remap(
        ctx: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        ra: usize,
    ) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.noteSide();
        const p: [*]u8 = self.backing.rawRemap(memory, alignment, new_len, ra) orelse return null;
        self.adjust(memory.len, new_len);
        return p;
    }

    fn free(
        ctx: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        ra: usize,
    ) void {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.subtract(memory.len);
        self.backing.rawFree(memory, alignment, ra);
    }
};

/// The tracer under `gpa`, when `gpa` is a `CountingAllocator` that has one. Recognised by
/// its vtable - the one thing an `Allocator` value says about what it is.
fn tracerOf(gpa: Allocator) ?*leakwatch.LeakWatch {
    if (gpa.vtable != &CountingAllocator.vtable) {
        return null;
    }
    const counting: *CountingAllocator = @ptrCast(@alignCast(gpa.ptr));
    return counting.watch;
}

/// Label everything allocated through `gpa` until the matching `popScope` - for the
/// `--leak-trace` report, so a surviving block says WHICH subsystem made it
/// ("frame: glyph_cache"). Engine code calls it at subsystem entry points with the
/// allocator it already holds; no global is involved.
///
/// A no-op unless `gpa` is a `CountingAllocator` with a tracer attached - i.e. everywhere
/// except a smoke run with `--leak-trace` - so it is safe to leave in hot-ish paths.
pub fn pushScope(gpa: Allocator, label: []const u8) void {
    if (tracerOf(gpa)) |w| {
        w.push(label);
    }
}

/// End the scope `pushScope` began. Same no-op rule.
pub fn popScope(gpa: Allocator) void {
    if (tracerOf(gpa)) |w| {
        w.pop();
    }
}

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;

/// What a watch warned of over some frames: how many times, and the last climb.
const TestClimbs = struct { count: u32 = 0, last: ?MemWatch.Climb = null };

/// `watch` shown `frame_count` frames, the memory `growth_mib` MiB larger at each.
fn testGrowth(watch: *MemWatch, frame_count: usize, growth_mib: u32) TestClimbs {
    const pages_a_mib: u32 = 1024 / MemWatch.page_kib;
    var climbs: TestClimbs = .{};
    for (0..frame_count) |_| {
        if (watch.look(watch.high_water_pages + growth_mib * pages_a_mib)) |climb| {
            climbs.count += 1;
            climbs.last = climb;
        }
    }
    return climbs;
}

test "MemWatch: a leak of 1 MiB a frame warns once every 128 frames, and one of 50 MiB after 16" {
    const Climb = MemWatch.Climb;
    const first_pages: u32 = 1600; // 100 MiB
    var watch: MemWatch = .{};
    try expect(watch.look(first_pages) == null);
    try expectEqual(@as(u32, 0), testGrowth(&watch, 127, 1).count);
    try expectEqual(Climb{ .grew_mib = 128, .total_mib = 228 }, testGrowth(&watch, 1, 1).last.?);
    try expectEqual(@as(u32, 0), testGrowth(&watch, 127, 1).count);
    try expectEqual(Climb{ .grew_mib = 256, .total_mib = 356 }, testGrowth(&watch, 1, 1).last.?);
    var fast: MemWatch = .{};
    try expect(fast.look(first_pages) == null);
    try expectEqual(@as(u32, 0), testGrowth(&fast, 15, 50).count);
    try expectEqual(Climb{ .grew_mib = 800, .total_mib = 900 }, testGrowth(&fast, 1, 50).last.?);
}

test "MemWatch: a leak that grows the memory once a second is a climb too: a second of quiet is not a settling" {
    const first_pages: u32 = 1600;
    var watch: MemWatch = .{};
    try expect(watch.look(first_pages) == null);
    var climb_count: u32 = 0;
    for (0..128) |_| {
        climb_count += testGrowth(&watch, 1, 1).count;
        climb_count += testGrowth(&watch, 59, 0).count;
    }
    try expectEqual(@as(u32, 1), climb_count);
}

test "MemWatch: one load is no leak, whatever its size, and a climb that settles is forgotten" {
    const first_pages: u32 = 1600;
    var watch: MemWatch = .{};
    try expect(watch.look(first_pages) == null);
    // two captures dropped at once: their bytes, then what their jobs hand back, a second apart
    for ([_]u32{ 85, 78, 62, 64 }) |load_mib| {
        try expectEqual(@as(u32, 0), testGrowth(&watch, 1, load_mib).count);
        try expectEqual(@as(u32, 0), testGrowth(&watch, 60, 0).count);
    }
    // 100 MiB in 100 frames after two seconds of quiet, three times over: never 128 in one climb
    for (0..3) |_| {
        try expectEqual(@as(u32, 0), testGrowth(&watch, 120, 0).count);
        try expectEqual(@as(u32, 0), testGrowth(&watch, 100, 1).count);
    }
}

test "CountingAllocator: net live bytes follow alloc, grow, shrink and free" {
    var counting: CountingAllocator = .{ .backing = testing_allocator, .label = "example" };
    const gpa: Allocator = counting.allocator();
    var list: ArrayList(u8) = .empty;
    try list.appendNTimes(gpa, 7, 100);
    try expectEqual(list.capacity, counting.live_bytes);
    list.shrinkAndFree(gpa, 10);
    try expectEqual(list.capacity, counting.live_bytes);
    list.deinit(gpa);
    try expectEqual(@as(usize, 0), counting.live_bytes);
    try expectEqual(@as(u32, 0), counting.wrong_side_frees);
}

test "CountingAllocator: a free through the wrong counter is caught, not wrapped" {
    // Two counters over one backing allocator, as the app runs them. The example
    // allocates; the ENGINE frees it. The engine never handed those bytes out, so its
    // tally would underflow - instead it counts the mix-up and clamps.
    var example: CountingAllocator = .{ .backing = testing_allocator, .label = "example" };
    var engine: CountingAllocator = .{ .backing = testing_allocator, .label = "engine" };
    const saved_log_level: std.log.Level = std.testing.log_level;
    std.testing.log_level = .err; // the warning IS the behaviour under test; keep a pass silent
    defer std.testing.log_level = saved_log_level;
    const block: []u8 = try example.allocator().alloc(u8, 64);
    engine.allocator().free(block);
    try expectEqual(@as(u32, 1), engine.wrong_side_frees);
    try expectEqual(@as(usize, 0), engine.live_bytes);
    // ...and the example's side still shows the 64 bytes as live: its lifecycle check
    // would report them, which is the other half of how a mix-up surfaces.
    try expectEqual(@as(usize, 64), example.live_bytes);
}

test "pushScope: engine code labels its allocations through the allocator it holds" {
    // The `--leak-trace` wiring: a tracer UNDER a counter, and engine code that only holds
    // the counter's `Allocator`. `pushScope` must find the tracer through it, and each entry
    // must record which side it came through.
    var watch: leakwatch.LeakWatch = .init(testing_allocator, testing_allocator);
    defer watch.deinit();
    var engine: CountingAllocator = .{ .backing = watch.allocator(), .label = "engine" };
    engine.watch = &watch;
    const engine_gpa: Allocator = engine.allocator();

    pushScope(engine_gpa, "glyph_cache");
    const block: []u8 = try engine_gpa.alloc(u8, 32);
    defer engine_gpa.free(block);
    popScope(engine_gpa);

    var it: @TypeOf(watch.live).ValueIterator = watch.live.valueIterator();
    const entry: *leakwatch.Entry = it.next().?;
    try expectEqualStrings("glyph_cache", entry.label);
    try expectEqualStrings("engine", entry.side);

    // Any other allocator: a no-op, not a crash.
    pushScope(testing_allocator, "ignored");
    popScope(testing_allocator);
    try expectEqual(@as(usize, 0), watch.scopes.items.len);
}
