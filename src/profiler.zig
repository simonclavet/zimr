//! lint:alias profiler
//! profiler.zig - zimr's integrated, in-process profiler (Tracy-inspired): where a frame's time goes, on the app's own
//! thread, on the graphics card and on the workers.
//!
//! Comptime-gated by `build_options.profile_enabled` (derived from `-Dmode`: on for `debug`/`release`, stripped in
//! `ship`). When disabled every entry point is an empty inline no-op and NO storage is reserved, so a `ship` build pays
//! nothing (the functions that touch `store` live only inside `if (enabled)` comptime-dead branches and are never
//! analyzed).
//!
//! A GPU build compiles the profiler to nothing as well: a kernel (robot.zig compiled for robotgpu) has no clock, no
//! zone store and no `build_options` module, so the profiler is disabled there whatever the mode, and a zone's
//! `@src()` never becomes a run-time value - the SPIR-V backend crashes on a `SourceLocation` passed at run time.
//!
//! WHAT IT RECORDS. A frame runs from one `frameMark` to the next, and everything is on one clock, in milliseconds:
//!
//!   - THE APP'S THREAD, as ZONES: scopes the code opens and ends (`zone`, `zoneNamed`; `Parts` for the sections of a
//!     long function), nested as the calls are. A zone that only waits (`zoneWait`) is no work. Only the thread that
//!     marks the frames records zones: a zone opened on any other thread is nothing.
//!   - THE GRAPHICS CARD, as SPANS: one for each pass, timed by the card itself and handed over a few frames later
//!     (`recordGpuSpans`). A pass has no name of its own: it takes the zone's that was open when it was begun
//!     (`openTag`), so one zone names the work of both.
//!   - THE WORKERS, as SPANS too: one for each job (`recordWorkerSpan`).
//!
//! Identity is the comptime `@src()` call site with its name, so statistics aggregate by location; optional per-call
//! `.text()`/`.value()`/`.setColor()` annotate a single zone for the detail view without changing its identity.
//!
//! TWO SWITCHES. `setRecording(false)` turns the profiler off: a zone then costs one test and does not read the clock.
//! `freeze` holds the picture that is there, to look at it, and `unfreeze` lets it go: the frames of the time between
//! the two are not recorded.
//!
//! WHICH FRAME TO LOOK AT. Rings hold the last 256 frames. `worstFrame` is the one of the last two seconds that cost
//! the most (`Frame.cost`): the hitch, not the average - by its work, not by its length from mark to mark, for the
//! longest frame is often one that only waited. `typicalFrame` is the one in the middle.
//!
//! THE CARD'S CLOCK is another clock than the app's, and nothing says how far apart the two are; `GpuClock` finds it
//! from the times themselves.
//!
//! This file only collects: the views are profiler_ui.zig's, and the engine marks the frames (wgpu_app.zig).

const std = @import("std");
const Io = std.Io;
const eql = std.mem.eql;
const expectEqualStrings = std.testing.expectEqualStrings;
const sortSlice = std.mem.sort;
const zm = @import("zm");
const _f64 = zm._f64;
const inf = zm.inf;
/// The build's options. A GPU build - robot.zig compiled into a kernel, which opens zones - has no `build_options`
/// module and no use for a profiler, so it gets an empty stand-in: `enabled` is then false, and every zone folds to
/// nothing (the module's head).
const build_options = if (zm.is_gpu) struct {} else @import("build_options");
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const SourceLocation = std.builtin.SourceLocation;

/// Compile-time master switch.  Defensive `@hasDecl` so any module whose
/// build_options predate this option simply compiles the profiler out
/// instead of failing - only `debug`/`release` of the main modules turn it on.
pub const enabled: bool = if (@hasDecl(build_options, "profile_enabled"))
    build_options.profile_enabled
else
    false;

// ---- static capacities (BSS-resident, and only when enabled) ----
const frame_cap: usize = 256; // ring of frames (>= 2s even at 128 fps)
const zone_cap: usize = 1 << 16; // 65536 zone events shared across frames
/// The zones one frame may record: a quarter of the ring, so that no frame can overwrite its own first zones, and the
/// last few always stay whole. A zone past it is counted (`Frame.dropped`) and does not even read the clock.
const frame_zone_budget: u32 = zone_cap / 4;
const span_cap: usize = 1 << 14; // spans of the other lanes: the graphics card's passes and the workers' jobs
pub const src_cap: usize = 1024; // distinct instrumented call sites
const src_slot_cap: usize = 2 * src_cap; // the hash table that finds a call site: never more than half full
const open_cap: usize = 64; // how deep the names of the open zones are kept
const window_ms: f64 = 2000.0; // rolling worst-frame window
const text_inline: usize = 31; // inline annotation text per zone (no arena)
const no_zone: u32 = ~@as(u32, 0); // sentinel: "not recording" (u32 max)
// When disabled the arrays collapse to length 0 (storage stripped); the impl
// that indexes them lives only in comptime-dead branches and is never analyzed.
const fcap: usize = if (enabled) frame_cap else 0;
const zcap: usize = if (enabled) zone_cap else 0;
const pcap: usize = if (enabled) span_cap else 0;
const scap: usize = if (enabled) src_cap else 0;
const hcap: usize = if (enabled) src_slot_cap else 0;

/// A distinct instrumented call site, interned once from `@src()`.
pub const SourceLoc = struct {
    name: []const u8 = "",
    function: []const u8 = "",
    file: []const u8 = "",
    line: u32 = 0, // 0 for a name that belongs to no line (`nameId`)
};

/// One timed scope.  `t1 == t0` until the zone is ended.
pub const ZoneEvent = struct {
    src: u32 = 0, // index into the source registry
    t0: f64 = 0, // begin timestamp (ms)
    t1: f64 = 0, // end timestamp (ms)
    depth: u16 = 0, // nesting depth within the frame
    waits: bool = false, // the thread only waited in it (`zoneWait`)
    color: u32 = 0, // 0 => by its call site
    value: u64 = 0,
    has_value: bool = false,
    text_len: u8 = 0,
    text: [text_inline]u8 = undefined,

    /// What `Zone.text` wrote.
    pub fn annotation(self: *const ZoneEvent) []const u8 {
        return self.text[0..self.text_len];
    }
};

/// One frame's bounds, what it cost, and the zones it owns in the zone ring.
pub const Frame = struct {
    index: u64 = 0, // monotonic frame number
    t0: f64 = 0,
    t1: f64 = 0,
    dur: f64 = 0, // t1 - t0 (ms)
    work_ms: f64 = 0, // the app's thread inside its zones, what it waited there taken off
    wait_ms: f64 = 0, // what it waited inside them
    gpu_ms: f64 = 0, // how long the card was busy with the frame's passes; known a few frames later, 0 until then
    zone_first: u64 = 0, // monotonic zone index of its first zone
    zone_count: u32 = 0,
    dropped: u32 = 0, // zones past the frame's budget, which were not recorded
    span_first: u64 = 0, // the spans that end within this frame or later are this one and those after it

    /// What the frame cost: the app's thread and the card work at the same time, so the slower of the two.
    pub fn cost(self: Frame) f64 {
        return @max(self.work_ms, self.gpu_ms);
    }
};

/// The graphics card's lane (`Span.lane`); the workers' are numbered from 1.
pub const gpu_lane: u16 = 0;

/// A stretch of time beside the app's thread: a pass on the graphics card, or a job on a worker.
pub const Span = struct {
    t0: f64 = 0,
    t1: f64 = 0,
    src: u32 = 0, // its name, in the source registry
    lane: u16 = gpu_lane,
    depth: u16 = 0, // on the card: 0 a whole pass, 1 a part of the pass around it
    frame: u64 = 0, // a pass: the frame that recorded it; a job: the frame in which its end was heard of
};

/// One pass's time as the graphics card's host hands it over (`recordGpuSpans`). Five numbers of one kind, so that a
/// browser writes a row into the program's memory as it is.
pub const GpuRow = extern struct {
    tag: f64 = 0, // the pass's `openTag`
    depth: f64 = 0, // `Span.depth`
    submitted_ms: f64 = 0, // when its commands were handed to the card, on the app's clock
    begin_ms: f64 = 0, // on the card's own clock
    end_ms: f64 = 0,
};

// ---- clock: pluggable so the engine can install the fast performance.now()
// import in wasm while native tests drive a deterministic fake clock. ----
// Default until the engine installs the real clock.  Returns 0 so an
// un-wired build is harmless (zero-duration frames) rather than dragging in
// a platform time API; wasm sets performance.now(), tests set a fake clock.
fn fallbackClock() f64 {
    return 0;
}
var clock_fn: *const fn () f64 = &fallbackClock; // lint:off module-var: profiler clock, installed by engine startup

/// Install the real high-resolution clock (engine calls this at startup with
/// a thin `() => performance.now()` accessor).
pub fn setClock(f: *const fn () f64) void {
    if (enabled) {
        clock_fn = f;
    }
}

var timer_res_ms: f64 = 0; // lint:off module-var: measured clock resolution (one-shot probe)

/// Sample the installed clock to estimate its resolution: the smallest non-zero
/// delta between consecutive reads. Call once after setClock. Without cross-origin
/// isolation browsers clamp performance.now() to ~100us; with it, ~5us - this
/// reports which you actually got, so a sub-resolution phase reading 0 is explained.
pub fn probeResolution() void {
    if (enabled) {
        var best: f64 = 1.0e9;
        var prev: f64 = clock_fn();
        var i: usize = 0;
        while (i < 4000) : (i += 1) {
            const t: f64 = clock_fn();
            const d: f64 = t - prev;
            if (d > 0 and d < best) {
                best = d;
            }
            prev = t;
        }
        timer_res_ms = if (best >= 1.0e9) 0 else best;
    }
}

/// The time on the profiler's clock, for what is timed on another thread and handed over later (`recordWorkerSpan`).
/// Any thread may ask.
pub fn nowMs() f64 {
    if (enabled) {
        return clock_fn();
    }
    return 0;
}

/// The probed clock resolution in milliseconds (0 if not probed / unavailable).
pub fn timerResolutionMs() f64 {
    if (enabled) {
        return timer_res_ms;
    }
    return 0;
}

/// HOW FAR THE CARD'S CLOCK IS FROM THE APP'S. The card stamps its passes with a clock of its own, which starts
/// anywhere. But no pass begins before its commands were handed over, so `submitted - begin`, the one on the app's
/// clock and the other on the card's, is never more than the difference between the two clocks - and is that difference
/// for a pass the card began at once. So the largest one seen is the answer: exact when the card was idle, and
/// otherwise too early by the shortest time a pass had to wait for the card. No pass is ever drawn before its commands
/// exist.
const GpuClock = struct {
    known: bool = false,
    ahead_ms: f64 = 0, // the app's clock less the card's
    seen_ms: f64 = 0, // the app's clock when `ahead_ms` was last looked at

    /// Two clocks drift apart by some millionths, so an answer loses this much of itself in a millisecond, and a newer
    /// one takes its place.
    const drift: f64 = 1.0e-4;
    /// No card is this far behind its commands: an answer that much larger than what a pass says is another clock's,
    /// from before the card was lost and found again.
    const lost_ms: f64 = 1000;

    fn learn(self: *GpuClock, row: GpuRow) void {
        const at_least: f64 = row.submitted_ms - row.begin_ms;
        const elapsed: f64 = @max(0, row.submitted_ms - self.seen_ms);
        const kept: f64 = self.ahead_ms - elapsed * drift;
        const starts_over: bool = !self.known or kept - at_least > lost_ms;
        self.ahead_ms = if (starts_over) at_least else @max(kept, at_least);
        self.seen_ms = row.submitted_ms;
        self.known = true;
    }
};

// ---- storage: a single struct, void (zero size) when disabled ----
const Store = struct {
    frames: [fcap]Frame = undefined, // a ring: frame `index` is at `index % frame_cap`
    frame_count: usize = 0, // valid frames (<= frame_cap)
    frame_seq: u64 = 0, // monotonic frame counter: the number of the frame in progress

    zones: [zcap]ZoneEvent = undefined,
    zone_seq: u64 = 0, // monotonic zone counter; next slot = zone_seq % zone_cap

    spans: [pcap]Span = undefined,
    span_seq: u64 = 0, // monotonic span counter; next slot = span_seq % span_cap

    srcs: [scap]SourceLoc = undefined, // 0 is nobody's: a pass outside every zone, or a name past the last place
    src_count: u32 = 1,
    src_slots: [hcap]u16 = @splat(0), // by hash: the call site that is there, 0 for none

    recording: bool = true, // `setRecording`
    frozen: bool = false, // `freeze`
    live: bool = false, // a frame is in progress and being recorded: the one thing a zone has to ask

    open_frame: Frame = .{}, // the frame in progress
    depth: u16 = 0, // how many zones are open
    waits_open: u16 = 0, // and how many of them wait
    open_srcs: [open_cap]u32 = @splat(0), // their call sites, outermost first

    tag_listener: ?*const fn (tag: u32) void = null, // `setTagListener`

    gpu_clock: GpuClock = .{},
    gpu_until_ms: f64 = 0, // the card's clock when the last pass counted into a frame's `gpu_ms` ended
    gpu_until_frame: u64 = 0, // and that frame
};

var store: Store = .{}; // lint:off module-var: the profiler ring buffers (one in-process collector)

/// Whether this thread is the one that marks the frames. Zones are kept in one ring without a lock, so a zone opened on
/// any other thread - a job's code that the app also calls - has to leave it alone.
threadlocal var marks_frames: bool = false; // lint:off module-var: each thread's own answer

fn ptrEq(a: []const u8, b: []const u8) bool {
    return a.ptr == b.ptr and a.len == b.len;
}

/// Where a call site is looked for first. The addresses of its two texts stand for them, as in `ptrEq`: they are
/// literals, and stay where they are.
fn srcSlot(line: u32, file: []const u8, name: []const u8) usize {
    const file_word: u32 = @truncate(@intFromPtr(file.ptr));
    const name_word: u32 = @truncate(@intFromPtr(name.ptr));
    const mixed: u32 = (line *% 0x9E37_79B1) ^ (file_word *% 0x85EB_CA77) ^ (name_word *% 0xC2B2_AE3D);
    return (mixed ^ (mixed >> 15)) % src_slot_cap;
}

fn internSrc(src: SourceLocation, name: []const u8) u32 {
    var slot: usize = srcSlot(src.line, src.file, name);
    while (store.src_slots[slot] != 0) : (slot = (slot + 1) % src_slot_cap) {
        const id: u32 = store.src_slots[slot];
        const known: *const SourceLoc = &store.srcs[id];
        const is_same: bool = known.line == src.line and ptrEq(known.file, src.file) and ptrEq(known.name, name);
        if (is_same) {
            return id;
        }
    }
    if (store.src_count >= src_cap) {
        return 0; // registry full: everything further is nobody's
    }
    const id: u32 = store.src_count;
    store.srcs[id] = .{ .name = name, .function = src.fn_name, .file = src.file, .line = src.line };
    store.src_slots[slot] = @intCast(id);
    store.src_count += 1;
    return id;
}

/// The low bits of a tag (`openTag`): a call site and one, so that no tag of a recorded frame is 0.
const tag_src_bits: u5 = 11;
const tag_frame_mask: u32 = (1 << (32 - @as(u32, tag_src_bits))) - 1;
comptime {
    if (src_cap >= 1 << tag_src_bits) {
        @compileError("a tag has too few bits for a call site's number");
    }
}

/// The number of a name that belongs to no line of the program: a job's, asked for as the job is handed out, or a
/// compute kernel's. 0 while nothing is recorded, and then the job is not timed. The name is a literal, as a zone's is.
pub fn nameId(name: []const u8) u32 {
    if (enabled) {
        if (store.recording) {
            return internSrc(.{ .module = "", .file = "", .fn_name = "", .line = 0, .column = 0 }, name);
        }
    }
    return 0;
}

fn tagOf(src: u32) u32 {
    const frame: u32 = @as(u32, @truncate(store.frame_seq)) & tag_frame_mask;
    return (frame << tag_src_bits) | (src + 1);
}

/// WHAT A PASS IS MARKED WITH AS IT IS BEGUN: the zone that is open and the frame it is in, in one number, which the
/// card's host keeps beside the pass and hands back with its time (`GpuRow.tag`). 0 while nothing is recorded.
pub fn openTag() u32 {
    if (enabled) {
        if (!store.live or !marks_frames) {
            return 0;
        }
        const src: u32 = if (store.depth == 0) 0 else store.open_srcs[@min(store.depth, open_cap) - 1];
        return tagOf(src);
    }
    return 0;
}

/// `openTag` with a name of its own in the open zone's place, for what has one: a compute kernel.
pub fn tagNamed(name: []const u8) u32 {
    if (enabled) {
        if (store.live and marks_frames) {
            return tagOf(nameId(name));
        }
    }
    return 0;
}

/// Who is told the open zone's tag as zones begin and end, and null for nobody: the card's host, while a render pass is
/// open, on a host that can time what is drawn inside one.
pub fn setTagListener(listener: ?*const fn (tag: u32) void) void {
    if (enabled) {
        store.tag_listener = listener;
    }
}

/// Tells the graphics card's host, while a render pass is open, which zone is open now (`setTagListener`).
fn tellListener() void {
    if (store.tag_listener) |listener| {
        listener(openTag());
    }
}

/// A live zone handle.  End it with `defer z.end();`.
pub const Zone = struct {
    slot: u32 = no_zone, // its place in the zone ring
    frame: u32 = 0, // the low bits of its frame's number: a zone ended in a later frame than its own is let go

    pub inline fn end(self: Zone) void {
        if (enabled) {
            self.recordEnd();
        }
    }
    pub inline fn text(self: Zone, s: []const u8) void {
        if (enabled) {
            self.recordText(s);
        }
    }
    pub inline fn value(self: Zone, v: u64) void {
        if (enabled) {
            self.recordValue(v);
        }
    }
    /// The zone's colour in the views, as 0xRRGGBB.
    pub inline fn setColor(self: Zone, c: u32) void {
        if (enabled) {
            self.recordColor(c);
        }
    }

    // The recording itself, out of line: the `inline` methods above are what callers see, and they fold to
    // nothing when the profiler is off; with it on, each call site pays one call, not a copy of the body.

    /// The zone's place in the ring, while that is still its own.
    fn event(self: Zone) ?*ZoneEvent {
        const is_of_this_frame: bool = self.frame == @as(u32, @truncate(store.frame_seq));
        if (self.slot == no_zone or !is_of_this_frame) {
            return null;
        }
        return &store.zones[self.slot];
    }

    fn recordEnd(self: Zone) void {
        const ended: *ZoneEvent = self.event() orelse return;
        ended.t1 = clock_fn();
        // The zones left open inside this one, by a missing `end`, are over with it.
        store.depth = @min(store.depth, ended.depth);
        tellListener();
        const duration: f64 = ended.t1 - ended.t0;
        if (ended.waits) {
            store.waits_open -|= 1;
            if (store.waits_open == 0) {
                store.open_frame.wait_ms += duration;
            }
        }
        if (ended.depth == 0) {
            store.open_frame.work_ms += duration;
        }
    }

    fn recordText(self: Zone, s: []const u8) void {
        const noted: *ZoneEvent = self.event() orelse return;
        const n: usize = @min(s.len, text_inline);
        @memcpy(noted.text[0..n], s[0..n]);
        noted.text_len = @intCast(n);
    }

    fn recordValue(self: Zone, v: u64) void {
        const noted: *ZoneEvent = self.event() orelse return;
        noted.value = v;
        noted.has_value = true;
    }

    fn recordColor(self: Zone, c: u32) void {
        const noted: *ZoneEvent = self.event() orelse return;
        noted.color = c;
    }
};

fn beginZone(src: SourceLocation, name: []const u8, waits: bool) Zone {
    if (!store.live or !marks_frames) {
        return .{};
    }
    const recorded: u64 = store.zone_seq - store.open_frame.zone_first;
    if (recorded >= frame_zone_budget) {
        store.open_frame.dropped += 1;
        return .{};
    }
    const id: u32 = internSrc(src, name);
    const slot: u32 = @intCast(store.zone_seq % zone_cap);
    const begun: *ZoneEvent = &store.zones[slot];
    begun.* = .{ .src = id, .depth = store.depth, .waits = waits };
    store.zone_seq += 1;
    if (store.depth < open_cap) {
        store.open_srcs[store.depth] = id;
    }
    store.depth +|= 1;
    if (waits) {
        store.waits_open += 1;
    }
    tellListener();
    // The clock last here and first in `end`: the profiler's own work falls outside the zone, into the one around it.
    begun.t0 = clock_fn();
    begun.t1 = begun.t0;
    return .{ .slot = slot, .frame = @truncate(store.frame_seq) };
}

// ---- public API (inline, folds to nothing when disabled) ----

/// Begin a zone auto-named from the enclosing function.
pub inline fn zone(src: SourceLocation) Zone {
    if (enabled) {
        return beginZone(src, src.fn_name, false);
    }
    return .{};
}

/// Begin a zone with an explicit label (identity is still the call site). The label is a literal: its address is what
/// the profiler knows it by.
pub inline fn zoneNamed(src: SourceLocation, name: []const u8) Zone {
    if (enabled) {
        return beginZone(src, name, false);
    }
    return .{};
}

/// Begin a zone in which the thread only waits, for the graphics card or the screen: it is in the picture, and is not
/// counted as the frame's work.
pub inline fn zoneWait(src: SourceLocation, name: []const u8) Zone {
    if (enabled) {
        return beginZone(src, name, true);
    }
    return .{};
}

/// THE SECTIONS OF A LONG FUNCTION, one zone after the other: `next` ends the last and begins another, so that each
/// section is a row of its own with one line where it begins, and no block around it. A `return` out of the middle
/// closes the section it is in, and an `end` before the function's closes the last one there:
///
///     var part: profiler.Parts = .begin(@src(), "find what is in view");
///     defer part.end();
///     ...
///     part.next(@src(), "sun shadow");
pub const Parts = struct {
    open: Zone = .{},

    pub inline fn begin(src: SourceLocation, name: []const u8) Parts {
        return .{ .open = zoneNamed(src, name) };
    }

    pub inline fn next(self: *Parts, src: SourceLocation, name: []const u8) void {
        self.open.end();
        self.open = zoneNamed(src, name);
    }

    pub inline fn end(self: *Parts) void {
        self.open.end();
        self.open = .{};
    }
};

// ---- auto-freeze-on-spike ----
var auto_armed: bool = false; // lint:off module-var: auto-freeze armed by the app

var dur_ema: f64 = 0; // lint:off module-var: smoothed frame-duration baseline

var spike_factor: f64 = 2.0; // lint:off module-var: spike = dur > factor * baseline

var spike_floor_ms: f64 = 4.0; // lint:off module-var: ignore spikes under this (ms)

var auto_froze: bool = false; // lint:off module-var: set when a spike auto-froze

fn openFrame(now: f64) void {
    store.open_frame = .{
        .index = store.frame_seq,
        .t0 = now,
        .zone_first = store.zone_seq,
        .span_first = store.span_seq,
    };
    store.depth = 0; // safety: never let an unbalanced zone leak across frames
    store.waits_open = 0;
    store.live = true;
}

fn closeFrame(now: f64) void {
    var frame: Frame = store.open_frame;
    frame.t1 = now;
    frame.dur = now - frame.t0;
    frame.zone_count = @intCast(store.zone_seq - frame.zone_first);
    // The outermost zones' time, less what was waited in them. A frame that opened no zone says nothing of its work.
    frame.work_ms = if (frame.zone_count == 0) frame.dur else @max(0, frame.work_ms - frame.wait_ms);
    store.frames[@intCast(frame.index % frame_cap)] = frame;
    store.frame_count = @min(store.frame_count + 1, frame_cap);
    store.frame_seq += 1;
    // Auto-freeze on a relative spike: a frame much worse than the smoothed
    // baseline (and over an absolute floor) freezes the rings so the hitch is
    // captured without racing to hit a button. Steady-slow scenes don't trip it
    // (the baseline tracks them); only genuine outliers do.
    if (auto_armed and store.frame_count > 20 and dur_ema > 0) {
        if (frame.dur > spike_factor * dur_ema and frame.dur > spike_floor_ms) {
            store.frozen = true;
            store.live = false;
            auto_froze = true;
        }
    }
    if (dur_ema <= 0) {
        dur_ema = frame.dur;
    } else {
        dur_ema = dur_ema * 0.9 + frame.dur * 0.1;
    }
}

fn markFrame() void {
    marks_frames = true;
    if (!store.recording or store.frozen) {
        return;
    }
    const now: f64 = clock_fn();
    // Nothing in progress - the first mark, or the first after a hold - and there is nothing to close: the time since
    // the last frame is nobody's.
    if (store.live) {
        closeFrame(now);
    }
    if (!store.frozen) {
        openFrame(now);
    }
}

/// Close the current frame and open the next.  Call once per rendered frame.
pub inline fn frameMark() void {
    if (enabled) {
        markFrame();
    }
}

/// Clear all recorded state (used by tests and a manual reset button). Whether it records stays as it is, and so do the
/// names and the frames' numbers: passes and jobs on their way bring back a name's number and their frame's.
pub fn reset() void {
    if (enabled) {
        store.frame_count = 0;
        store.live = false;
        store.frozen = false;
        store.depth = 0;
        store.waits_open = 0;
        store.gpu_clock = .{};
        dur_ema = 0;
        auto_froze = false;
    }
}

/// Turns the profiler on, from nothing, or off: then a zone costs one test, and no clock is read. On is the default; a
/// program that shows its profile only now and then turns it off when it starts.
pub fn setRecording(on: bool) void {
    if (enabled) {
        if (on and !store.recording) {
            reset();
        }
        store.recording = on;
        store.live = store.live and on;
    }
}
/// Whether the profiler is on (`setRecording`), held or not.
pub fn isRecording() bool {
    if (enabled) {
        return store.recording;
    }
    return false;
}

/// Hold the picture that is there, to look at it. The frame in progress is let go, and recording
/// resumes, with a new frame, at the first mark after `unfreeze()`.
pub fn freeze() void {
    if (enabled) {
        store.frozen = true;
        store.live = false;
    }
}
pub fn unfreeze() void {
    if (enabled) {
        store.frozen = false;
        auto_froze = false;
    }
}
pub fn isFrozen() bool {
    if (enabled) {
        return store.frozen;
    }
    return false;
}

/// Arm auto-freeze: the next frame whose duration exceeds `factor` x the smoothed
/// baseline (and is at least `floor_ms`) freezes the profiler automatically. Stays
/// armed across unfreeze, so it re-captures the next spike until disarmed.
pub fn armAutoFreeze(factor: f64, floor_ms: f64) void {
    if (enabled) {
        auto_armed = true;
        auto_froze = false;
        spike_factor = factor;
        spike_floor_ms = floor_ms;
    }
}
pub fn disarmAutoFreeze() void {
    if (enabled) {
        auto_armed = false;
        auto_froze = false;
    }
}
pub fn isAutoArmed() bool {
    if (enabled) {
        return auto_armed;
    }
    return false;
}
/// True when the current frozen snapshot was triggered by a spike (not a manual freeze).
pub fn autoFroze() bool {
    if (enabled) {
        return auto_froze;
    }
    return false;
}

// ---- the other lanes: the graphics card's passes and the workers' jobs ----

/// The retained frame a tag names, or null when the ring has it no more.
fn frameOfTag(tag: u32) ?*Frame {
    const newest: u32 = @truncate(store.frame_seq);
    const age: u32 = (newest -% (tag >> tag_src_bits)) & tag_frame_mask;
    const is_retained: bool = age >= 1 and age <= store.frame_count;
    if (!is_retained) {
        return null;
    }
    return &store.frames[@intCast((store.frame_seq - age) % frame_cap)];
}

fn addSpan(span: Span) void {
    store.spans[@intCast(store.span_seq % span_cap)] = span;
    store.span_seq += 1;
}

/// The times of a frame's passes, in the order the card ran them, once the card has handed them back. Passes of a frame
/// that is held are taken too: the last ones before a hold come after it.
pub fn recordGpuSpans(rows: []const GpuRow) void {
    if (enabled) {
        for (rows) |row| {
            store.gpu_clock.learn(row);
        }
        for (rows) |row| {
            const tag: u32 = @trunc(row.tag);
            const frame: *Frame = (if (tag == 0) null else frameOfTag(tag)) orelse continue;
            const is_a_pass: bool = row.depth == 0;
            if (is_a_pass) {
                // The card runs passes side by side where it may: time that two of them share counts once.
                const continues: bool = store.gpu_until_frame == frame.index and frame.gpu_ms > 0;
                const busy_from: f64 = if (continues) @max(row.begin_ms, store.gpu_until_ms) else row.begin_ms;
                frame.gpu_ms += @max(0, row.end_ms - busy_from);
                store.gpu_until_ms = if (continues) @max(row.end_ms, store.gpu_until_ms) else row.end_ms;
                store.gpu_until_frame = frame.index;
            }
            addSpan(.{
                .t0 = row.begin_ms + store.gpu_clock.ahead_ms,
                .t1 = @max(row.begin_ms, row.end_ms) + store.gpu_clock.ahead_ms,
                .src = (tag & ((1 << tag_src_bits) - 1)) - 1,
                .lane = gpu_lane,
                .depth = @trunc(row.depth),
                .frame = frame.index,
            });
        }
    }
}

/// A job that worker number `worker`, from 1, did from `t0` to `t1`, on the app's clock, under the name `src`
/// (`nameId`). Called on the thread that marks the frames, when it hears of the job's end. While the picture is held,
/// only what began before the hold belongs to it.
pub fn recordWorkerSpan(worker: u16, src: u32, t0: f64, t1: f64) void {
    if (enabled) {
        const is_wanted: bool = store.recording and store.frame_count > 0 and src != 0;
        if (!is_wanted) {
            return;
        }
        const newest: *const Frame = &store.frames[@intCast((store.frame_seq - 1) % frame_cap)];
        const is_after_the_hold: bool = store.frozen and t0 > newest.t1;
        if (is_after_the_hold) {
            return;
        }
        addSpan(.{ .t0 = t0, .t1 = t1, .src = src, .lane = @max(worker, 1), .frame = store.frame_seq });
    }
}

// ---- reading it ----

/// Number of valid frames currently retained.
pub fn frameCount() usize {
    if (enabled) {
        return store.frame_count;
    }
    return 0;
}

/// The i-th most recent retained frame (i = 0 is newest), or null.
pub fn frameAt(i: usize) ?Frame {
    if (enabled) {
        if (i >= store.frame_count) {
            return null;
        }
        return store.frames[@intCast((store.frame_seq - 1 - i) % frame_cap)];
    }
    return null;
}

/// The retained frame with this number, or null when the ring has it no more.
pub fn frameWithIndex(index: u64) ?Frame {
    if (enabled) {
        if (index >= store.frame_seq) {
            return null;
        }
        return frameAt(@intCast(@min(store.frame_seq - 1 - index, frame_cap)));
    }
    return null;
}

/// The frames of the rolling window of two seconds, newest first.
const WindowIter = struct {
    back: usize = 0,

    fn next(self: *WindowIter) ?Frame {
        const newest: Frame = frameAt(0) orelse return null;
        const frame: Frame = frameAt(self.back) orelse return null;
        if (newest.t1 - frame.t1 > window_ms) {
            return null;
        }
        self.back += 1;
        return frame;
    }
};

/// The frame of the rolling window of two seconds that cost the most (`Frame.cost`), or null if there is none yet.
pub fn worstFrame() ?Frame {
    if (enabled) {
        var worst: ?Frame = null;
        var frames: WindowIter = .{};
        while (frames.next()) |frame| {
            if (worst == null or frame.cost() > worst.?.cost()) {
                worst = frame;
            }
        }
        return worst;
    }
    return null;
}

/// The rolling window's mean frame.
pub const WindowMeans = struct {
    frame_count: usize = 0,
    frame_ms: f64 = 0, // from mark to mark
    work_ms: f64 = 0, // `Frame.work_ms`
    wait_ms: f64 = 0, // `Frame.wait_ms`
    gpu_ms: f64 = 0, // `Frame.gpu_ms`, over the frames whose passes have been handed back; 0 if none has
};
pub fn windowMeans() WindowMeans {
    var means: WindowMeans = .{};
    if (enabled) {
        var gpu_frames: usize = 0;
        var frames: WindowIter = .{};
        while (frames.next()) |frame| {
            means.frame_count += 1;
            means.frame_ms += frame.dur;
            means.work_ms += frame.work_ms;
            means.wait_ms += frame.wait_ms;
            means.gpu_ms += frame.gpu_ms;
            gpu_frames += @intFromBool(frame.gpu_ms > 0);
        }
        means.frame_ms /= _f64(@max(means.frame_count, 1));
        means.work_ms /= _f64(@max(means.frame_count, 1));
        means.wait_ms /= _f64(@max(means.frame_count, 1));
        means.gpu_ms /= _f64(@max(gpu_frames, 1));
    }
    return means;
}

fn costsLess(_: void, a: Frame, b: Frame) bool {
    return a.cost() < b.cost();
}

/// The frame of the rolling window that cost more than one half of the others and less than the other half, or null if
/// there is none yet. A frame whose passes the card has not handed back yet is left out where others have theirs: half
/// of its picture would be missing.
pub fn typicalFrame() ?Frame {
    if (enabled) {
        var sorted: [frame_cap]Frame = undefined;
        const means: WindowMeans = windowMeans();
        var count: usize = 0;
        var frames: WindowIter = .{};
        while (frames.next()) |frame| {
            const is_whole: bool = frame.gpu_ms > 0 or means.gpu_ms == 0;
            if (is_whole) {
                sorted[count] = frame;
                count += 1;
            }
        }
        if (count == 0) {
            return null;
        }
        sortSlice(Frame, sorted[0..count], {}, costsLess);
        return sorted[count / 2];
    }
    return null;
}

/// Iterator over one frame's zones (handles the shared zone ring's wrap).
pub const ZoneIter = struct {
    seq: u64 = 0,
    end_seq: u64 = 0,

    pub fn next(self: *ZoneIter) ?ZoneEvent {
        if (enabled) {
            if (self.seq >= self.end_seq) {
                return null;
            }
            const slot: usize = @intCast(self.seq % zone_cap);
            self.seq += 1;
            return store.zones[slot];
        }
        return null;
    }
};

/// Zones belonging to `f`, oldest-first (depth order is begin order). None when newer frames have taken any of their
/// places in the ring: half a frame would be a wrong picture.
pub fn frameZones(f: Frame) ZoneIter {
    if (enabled) {
        const is_whole: bool = store.zone_seq - f.zone_first <= zone_cap;
        if (is_whole) {
            return .{ .seq = f.zone_first, .end_seq = f.zone_first + f.zone_count };
        }
    }
    return .{};
}

/// Iterator over the spans that overlap a stretch of time.
pub const SpanIter = struct {
    seq: u64 = 0,
    end_seq: u64 = 0,
    from: f64 = 0,
    to: f64 = 0,

    pub fn next(self: *SpanIter) ?Span {
        if (enabled) {
            while (self.seq < self.end_seq) {
                const span: Span = store.spans[@intCast(self.seq % span_cap)];
                self.seq += 1;
                const overlaps: bool = span.t1 >= self.from and span.t0 <= self.to;
                if (overlaps) {
                    return span;
                }
            }
        }
        return null;
    }
};

/// What the graphics card and the workers did from the beginning of `f` to `to`, in the order it was heard of: the
/// frame's own passes, those of its neighbours that ran in that time, and jobs, which may be far longer than it.
pub fn spansFrom(f: Frame, to: f64) SpanIter {
    if (enabled) {
        const oldest: u64 = store.span_seq -| span_cap;
        return .{ .seq = @max(f.span_first, oldest), .end_seq = store.span_seq, .from = f.t0, .to = to };
    }
    return .{};
}

/// The interned source location for a zone's or a span's `src` id.
pub fn srcOf(id: u32) SourceLoc {
    if (enabled) {
        const is_known: bool = id > 0 and id < store.src_count;
        if (is_known) {
            return store.srcs[id];
        }
    }
    return .{ .name = "(no zone)" };
}

/// A zone that has ended, and what of its time is what.
const ZoneSum = struct {
    src: u32,
    waits: bool,
    all_ms: f64, // with the zones inside it, but without what the thread waited in there
    own_ms: f64, // without any zone inside it
};

/// Walks the zones of a frame in the order they ENDED, though the ring holds them in the order they began, each with
/// its depth:
///
///     began     update 0   simulate 1   wait 2   draw 1   shadow 2
///     ended     wait       simulate     shadow   draw     update
///
/// So the walk keeps the zones that are open around the place it has come to, one at each depth. When one of the same
/// depth or a lesser one comes by, they have ended, and their sums are known: the time of the zones inside has come off
/// a zone's own, and what was waited inside has come off all of it. A wait inside a wait is the same wait, and comes
/// off once.
const ZoneSumIter = struct {
    zones: ZoneIter,
    ahead: ?ZoneEvent, // the zone the walk has come to
    open: [open_cap]ZoneSum = undefined,
    open_count: usize = 0,
    waited_until: f64 = -inf(f64),

    fn init(frame: Frame) ZoneSumIter {
        var zones: ZoneIter = frameZones(frame);
        const first: ?ZoneEvent = zones.next();
        return .{ .zones = zones, .ahead = first };
    }

    fn next(self: *ZoneSumIter) ?ZoneSum {
        while (self.ahead) |event| {
            if (self.open_count > event.depth) {
                break;
            }
            self.ahead = self.zones.next();
            if (self.open_count == open_cap) {
                continue; // too deep to follow: it stays the own time of the last zone that is followed
            }
            const duration: f64 = event.t1 - event.t0;
            if (self.open_count > 0) {
                self.open[self.open_count - 1].own_ms -= duration;
            }
            if (event.waits and event.t0 >= self.waited_until) {
                self.waited_until = event.t1;
                for (self.open[0..self.open_count]) |*around| {
                    around.all_ms -= duration;
                }
            }
            self.open[self.open_count] =
                .{ .src = event.src, .waits = event.waits, .all_ms = duration, .own_ms = duration };
            self.open_count += 1;
        }
        if (self.open_count == 0) {
            return null;
        }
        self.open_count -= 1;
        return self.open[self.open_count];
    }
};

/// Who did the work that a place's name stands for.
pub const Worked = enum { main_thread, gpu, workers };

/// Per-source-location aggregate over the rolling window (the "statistics").
pub const SrcStat = struct {
    src: u32 = 0,
    count: u32 = 0, // zones
    total_ms: f64 = 0, // their time with the zones inside them, but without what was waited in there
    self_ms: f64 = 0, // and without any zone inside them: these add up to the frames' whole time
    min_ms: f64 = 0, // the shortest and the longest zone, as `total_ms` counts them
    max_ms: f64 = 0,
    gpu_ms: f64 = 0, // the card's time on the passes that have this name
    worker_ms: f64 = 0, // the workers' time on the jobs that have it
    waits: bool = false, // the thread only waited in it: none of this is work (`zoneWait`)

    /// The work done in it by one of the three. What was only waited is nobody's work.
    fn workOf(self: SrcStat, who: Worked) f64 {
        return switch (who) {
            .main_thread => if (self.waits) 0 else self.self_ms,
            .gpu => self.gpu_ms,
            .workers => self.worker_ms,
        };
    }

    fn hasMoreWork(who: Worked, a: SrcStat, b: SrcStat) bool {
        return a.workOf(who) > b.workOf(who);
    }

    /// What it is ranked by: its own time on the main thread, the card's or the workers', whichever is the longest.
    fn cost(self: SrcStat) f64 {
        return @max(self.workOf(.main_thread), @max(self.workOf(.gpu), self.workOf(.workers)));
    }

    fn costsMore(_: void, a: SrcStat, b: SrcStat) bool {
        return a.cost() > b.cost();
    }

    /// The headings of a table of places, and a place's row in it: milliseconds in an average one of `frame_count`
    /// frames, but for its longest zone and for how many zones a frame has. Null where there is nothing to say.
    pub const headings = [_][]const u8{ "own", "all", "longest", "calls", "GPU", "workers" };

    pub fn row(self: SrcStat, frame_count: usize) [headings.len]?f64 {
        const frames: f64 = _f64(@max(frame_count, 1));
        const has_zones: bool = self.count > 0;
        return .{
            if (has_zones) self.self_ms / frames else null,
            if (has_zones) self.total_ms / frames else null,
            if (has_zones) self.max_ms else null,
            if (has_zones) _f64(self.count) / frames else null,
            if (self.gpu_ms > 0) self.gpu_ms / frames else null,
            if (self.worker_ms > 0) self.worker_ms / frames else null,
        };
    }
};

/// Accumulate per-call-site stats across every frame in the ~2s window into
/// `out` (indexed by src id). Returns the number of entries written; entries
/// with count == 0 opened no zone in the window (a job's name never does).
pub fn aggregate(out: []SrcStat) usize {
    if (enabled) {
        const n: usize = @min(store.src_count, out.len);
        for (out[0..n], 0..) |*stat, id| {
            stat.* = .{ .src = @intCast(id) };
        }
        var oldest: ?Frame = null;
        var frames: WindowIter = .{};
        while (frames.next()) |frame| {
            oldest = frame;
            var sums: ZoneSumIter = .init(frame);
            while (sums.next()) |zone_sum| {
                if (zone_sum.src >= n) {
                    continue;
                }
                const stat: *SrcStat = &out[zone_sum.src];
                stat.min_ms = if (stat.count == 0) zone_sum.all_ms else @min(stat.min_ms, zone_sum.all_ms);
                stat.max_ms = @max(stat.max_ms, zone_sum.all_ms);
                stat.total_ms += zone_sum.all_ms;
                stat.self_ms += zone_sum.own_ms;
                stat.count += 1;
                stat.waits = zone_sum.waits;
            }
        }
        const from: Frame = oldest orelse return n;
        var pass_src: u32 = 0;
        var spans: SpanIter = spansFrom(from, inf(f64));
        while (spans.next()) |span| {
            const duration: f64 = span.t1 - span.t0;
            const is_a_job: bool = span.lane != gpu_lane;
            const is_a_part: bool = span.depth > 0;
            if (!is_a_job and !is_a_part) {
                pass_src = span.src;
            }
            if (is_a_part and pass_src < n) {
                out[pass_src].gpu_ms -= duration; // a part's time is its own, and not its pass's as well
            }
            if (span.src < n) {
                if (is_a_job) {
                    out[span.src].worker_ms += duration;
                } else {
                    out[span.src].gpu_ms += duration;
                }
            }
        }
        return n;
    }
    return 0;
}

/// THE PLACES THAT COST SOMETHING, the costliest first: `aggregate`'s sums, sorted, without the places that only
/// waited. They stand at the front of `room`, which has room for every name with `src_cap` entries.
pub fn costliest(room: []SrcStat) []SrcStat {
    const all: []SrcStat = room[0..aggregate(room)];
    sortSlice(SrcStat, all, {}, SrcStat.costsMore);
    for (all, 0..) |stat, rank| {
        if (stat.cost() <= 0) {
            return all[0..rank];
        }
    }
    return all;
}

/// The same in words, for a log: a line about the average frame of the window, one of headings, and one for each of the
/// `most_lines` costliest places.
pub fn writeCosts(out: *Io.Writer, most_lines: usize) Io.Writer.Error!void {
    if (enabled) {
        const means: WindowMeans = windowMeans();
        try out.print("a frame of {d:.2} ms: main thread {d:.2} ms and waited {d:.2}, GPU {d:.2} ms\n", .{
            means.frame_ms,
            means.work_ms,
            means.wait_ms,
            means.gpu_ms,
        });
        for (SrcStat.headings) |heading| {
            try out.print("{s:>9}", .{heading});
        }
        try out.writeByte('\n');
        var room: [src_cap]SrcStat = undefined;
        const costs: []const SrcStat = costliest(&room);
        for (costs[0..@min(costs.len, most_lines)]) |stat| {
            for (stat.row(means.frame_count)) |figure| {
                if (figure) |value| {
                    try out.print("{d:>9.2}", .{value});
                } else {
                    try out.splatByteAll(' ', 9);
                }
            }
            try out.print("  {s}\n", .{srcOf(stat.src).name});
        }
    }
}

/// The same in one line for a small screen, about the work of one of the three: up to `most_places` names, the
/// costliest first, each with its milliseconds in an average frame, and how many zones of it a frame has where it has
/// several: `"land 2.93; write a buffer 1.90 in 61; sky 0.41"`. Without a word where there is nothing to say.
pub fn writeCostliest(
    out: *Io.Writer,
    who: Worked,
    most_places: usize,
) Io.Writer.Error!void {
    if (enabled) {
        const frames: f64 = _f64(@max(windowMeans().frame_count, 1));
        var room: [src_cap]SrcStat = undefined;
        const all: []SrcStat = room[0..aggregate(&room)];
        sortSlice(SrcStat, all, who, SrcStat.hasMoreWork);
        for (all[0..@min(all.len, most_places)], 0..) |stat, rank| {
            const a_frame_ms: f64 = stat.workOf(who) / frames;
            const is_worth_a_word: bool = a_frame_ms >= 0.01;
            if (!is_worth_a_word) {
                return;
            }
            try out.print("{s}{s} {d:.2}", .{ if (rank > 0) "; " else "", srcOf(stat.src).name, a_frame_ms });
            const zones_a_frame: f64 = _f64(stat.count) / frames;
            if (who == .main_thread and zones_a_frame >= 1.5) {
                try out.print(" in {d:.0}", .{zones_a_frame});
            }
        }
    }
}

/// Fills `out` with one value for each frame of the rolling window, newest first: what the zones of `src` took in it,
/// as `SrcStat.total_ms` counts it. Returns the count. For the bars of one place, frame by frame.
pub fn frameSeriesFor(src: u32, out: []f64) usize {
    var n: usize = 0;
    if (enabled) {
        var frames: WindowIter = .{};
        while (n < out.len) : (n += 1) {
            const frame: Frame = frames.next() orelse break;
            var frame_ms: f64 = 0;
            var sums: ZoneSumIter = .init(frame);
            while (sums.next()) |zone_sum| {
                if (zone_sum.src == src) {
                    frame_ms += zone_sum.all_ms;
                }
            }
            out[n] = frame_ms;
        }
    }
    return n;
}

// ---- tests (deterministic fake clock) ----
var test_now: f64 = 0; // lint:off module-var: test-only fake clock
fn testClock() f64 {
    return test_now;
}

/// Starts a test: the fake clock at `now`, nothing recorded, no spike waited for.
fn testStart(now: f64) void {
    setClock(&testClock);
    test_now = now;
    disarmAutoFreeze();
    store = .{};
    dur_ema = 0;
}

test "records frames and picks the worst in the window" {
    if (!enabled) {
        return;
    }
    setClock(&testClock);
    test_now = 0;
    reset();

    frameMark(); // starts the first frame at t=0
    {
        const z: Zone = zone(@src());
        test_now += 4;
        z.end();
    }
    test_now += 6;
    frameMark(); // close frame 1: ~10ms

    test_now += 25;
    frameMark(); // close frame 2: ~25ms (the hitch)

    test_now += 8;
    frameMark(); // close frame 3: ~8ms

    try expectEqual(@as(usize, 3), frameCount());
    const w: Frame = worstFrame().?;
    try expect(w.dur >= 24.0 and w.dur <= 26.0);
}

test "auto-freeze fires on a spike but not on steady frames" {
    if (!enabled) {
        return;
    }
    setClock(&testClock);
    test_now = 0;
    reset();
    disarmAutoFreeze();
    armAutoFreeze(2.0, 4.0);

    frameMark(); // start
    // 30 steady ~10ms frames: baseline settles, no spike.
    var i: usize = 0;
    while (i < 30) : (i += 1) {
        test_now += 10;
        frameMark();
    }
    try expect(!isFrozen());

    // one 40ms hitch: > 2x the ~10ms baseline and over the 4ms floor -> auto-freeze.
    test_now += 40;
    frameMark();
    try expect(isFrozen());
    try expect(autoFroze());

    // frozen rings: further marks don't advance the frame count.
    const fc: usize = frameCount();
    test_now += 10;
    frameMark();
    try expectEqual(fc, frameCount());
}

/// Frames of `work_ms` inside one zone and `idle_ms` after it, each closed by a frame mark.
fn testFrames(count: usize, work_ms: f64, idle_ms: f64) void {
    for (0..count) |_| {
        const work: Zone = zoneNamed(@src(), "work");
        test_now += work_ms;
        work.end();
        test_now += idle_ms;
        frameMark();
    }
}

test "letting go of a held profile does not record the hold as a frame" {
    if (!enabled) {
        return;
    }
    setClock(&testClock);
    test_now = 0;
    reset();
    disarmAutoFreeze();
    frameMark();
    testFrames(30, 5, 11);
    freeze();
    testFrames(300, 5, 11); // 4.8 seconds pass while the profile is held
    unfreeze();
    testFrames(5, 5, 11);
    for (0..frameCount()) |back| {
        const frame: Frame = frameAt(back).?;
        try expect(frame.dur < 16.5);
    }
}

test "a frame with more zones than the ring holds keeps its first zone" {
    if (!enabled) {
        return;
    }
    setClock(&testClock);
    test_now = 0;
    reset();
    frameMark();
    {
        const planner: Zone = zoneNamed(@src(), "planner");
        defer planner.end();
        for (0..70_000) |_| {
            const step: Zone = zoneNamed(@src(), "step");
            test_now += 0.001;
            step.end();
        }
    }
    frameMark();
    var zones: ZoneIter = frameZones(frameAt(0).?);
    const first: ZoneEvent = zones.next().?;
    try expect(eql(u8, "planner", srcOf(first.src).name));
    try expectEqual(@as(u16, 0), first.depth);
    try expectApproxEqAbs(@as(f64, 70), first.t1 - first.t0, 0.01);
}

test "the worst frame is the one with the most work, not the one that waited longest" {
    if (!enabled) {
        return;
    }
    testStart(0);
    frameMark();
    testFrames(3, 5, 11);
    testFrames(1, 1, 1019); // a browser tab that was put aside: a second between two marks, one millisecond of work
    testFrames(1, 30, 0); // the hitch
    testFrames(3, 5, 11);
    const worst: Frame = worstFrame().?;
    try expectEqual(@as(u64, 4), worst.index);
}

var test_clock_reads: u32 = 0; // lint:off module-var: test-only, how often the clock was read
fn testCountedClock() f64 {
    test_clock_reads += 1;
    return test_now;
}

test "turned off, a zone and a frame mark do not even read the clock, and turned on again it starts from nothing" {
    if (!enabled) {
        return;
    }
    testStart(0);
    frameMark();
    testFrames(4, 5, 11);
    setRecording(false);
    setClock(&testCountedClock);
    test_clock_reads = 0;
    testFrames(10, 5, 11);
    try expectEqual(@as(u32, 0), test_clock_reads);
    try expectEqual(@as(u32, 0), openTag());

    setRecording(true);
    try expectEqual(@as(usize, 0), frameCount());
    testFrames(3, 5, 11);
    try expect(test_clock_reads > 0);
    try expectEqual(@as(usize, 2), frameCount()); // the first of the three marks only opens a frame
    try expectApproxEqAbs(@as(f64, 16), frameAt(1).?.dur, 1e-9);
}

test "what a zone waits is in the picture and not in the frame's work" {
    if (!enabled) {
        return;
    }
    testStart(0);
    frameMark();
    {
        const update: Zone = zoneNamed(@src(), "update");
        defer update.end();
        test_now += 3;
        const image: Zone = zoneWait(@src(), "wait for the screen");
        test_now += 9;
        const card: Zone = zoneWait(@src(), "wait for the card"); // a wait inside a wait counts once
        test_now += 2;
        card.end();
        image.end();
        test_now += 1;
    }
    test_now += 1.5;
    frameMark();
    const frame: Frame = frameAt(0).?;
    try expectApproxEqAbs(@as(f64, 4), frame.work_ms, 1e-9);
    try expectApproxEqAbs(@as(f64, 11), frame.wait_ms, 1e-9);
    try expectApproxEqAbs(@as(f64, 16.5), frame.dur, 1e-9);
    var zones: ZoneIter = frameZones(frame);
    try expect(!zones.next().?.waits);
    try expect(zones.next().?.waits);
    // The sums over the window say the same: 11 of its 15 ms are the update's in name only.
    try expectApproxEqAbs(@as(f64, 11), windowMeans().wait_ms, 1e-9);
    var stats: [src_cap]SrcStat = undefined;
    var work_ms: f64 = 0;
    var wait_ms: f64 = 0;
    var update_src: u32 = 0;
    for (stats[0..aggregate(&stats)]) |stat| {
        if (stat.waits) {
            wait_ms += stat.self_ms;
        } else {
            work_ms += stat.self_ms;
        }
        if (stat.count > 0 and eql(u8, srcOf(stat.src).name, "update")) {
            update_src = stat.src;
        }
    }
    try expectApproxEqAbs(@as(f64, 4), work_ms, 1e-9);
    try expectApproxEqAbs(@as(f64, 11), wait_ms, 1e-9);
    // And so does the update's own row, and its bar in the series of the frames.
    try expectApproxEqAbs(@as(f64, 4), stats[update_src].total_ms, 1e-9);
    try expectApproxEqAbs(@as(f64, 4), stats[update_src].max_ms, 1e-9);
    var series: [4]f64 = undefined;
    try expectEqual(@as(usize, 1), frameSeriesFor(update_src, &series));
    try expectApproxEqAbs(@as(f64, 4), series[0], 1e-9);
}

test "the costliest places are told in words, and waiting is none of them" {
    if (!enabled) {
        return;
    }
    testStart(0);
    frameMark();
    for (0..2) |_| {
        const update: Zone = zoneNamed(@src(), "update");
        const physics: Zone = zoneNamed(@src(), "physics");
        test_now += 2;
        physics.end();
        const draw: Zone = zoneNamed(@src(), "draw");
        test_now += 5.25;
        draw.end();
        const card: Zone = zoneWait(@src(), "wait for the card");
        test_now += 8;
        card.end();
        test_now += 1;
        update.end();
        test_now += 0.5;
        frameMark();
    }
    const told: []const u8 =
        \\a frame of 16.75 ms: main thread 8.25 ms and waited 8.00, GPU 0.00 ms
        \\      own      all  longest    calls      GPU  workers
        \\     5.25     5.25     5.25     1.00                    draw
        \\     2.00     2.00     2.00     1.00                    physics
        \\
    ;
    var text: [1024]u8 = undefined;
    var out: Io.Writer = .fixed(&text);
    try writeCosts(&out, 2);
    try expectEqualStrings(told, out.buffered());
    // The update's own time is what it did itself, and all of it what it did and called: neither holds the 8 ms that it
    // waited.
    out = .fixed(&text);
    try writeCosts(&out, 100);
    try expectEqualStrings(told ++ "     1.00     8.25     8.25     1.00                    update\n", out.buffered());
}

test "the costliest places of the main thread and of the card fit in a line each" {
    if (!enabled) {
        return;
    }
    testStart(0);
    frameMark();
    for (0..2) |_| {
        const update: Zone = zoneNamed(@src(), "update");
        for (0..3) |_| {
            const write: Zone = zoneNamed(@src(), "write a buffer");
            test_now += 0.5;
            write.end();
        }
        const card: Zone = zoneWait(@src(), "wait for the card");
        test_now += 8;
        card.end();
        const land: Zone = zoneNamed(@src(), "land");
        const land_tag: u32 = openTag();
        test_now += 0.25;
        land.end();
        const sky: Zone = zoneNamed(@src(), "sky");
        const sky_tag: u32 = openTag();
        test_now += 0.004; // too little to be told
        sky.end();
        test_now += 1;
        update.end();
        frameMark();
        recordGpuSpans(&.{
            .{ .tag = _f64(sky_tag), .submitted_ms = test_now, .begin_ms = test_now, .end_ms = test_now + 1 },
            .{ .tag = _f64(land_tag), .submitted_ms = test_now, .begin_ms = test_now + 1, .end_ms = test_now + 4.5 },
        });
    }
    var text: [256]u8 = undefined;
    var out: Io.Writer = .fixed(&text);
    try writeCostliest(&out, .main_thread, 10);
    try expectEqualStrings("write a buffer 1.50 in 3; update 1.00; land 0.25", out.buffered());
    out = .fixed(&text);
    try writeCostliest(&out, .gpu, 10);
    try expectEqualStrings("land 3.50; sky 1.00", out.buffered());
    out = .fixed(&text);
    try writeCostliest(&out, .gpu, 1);
    try expectEqualStrings("land 3.50", out.buffered());
    out = .fixed(&text);
    try writeCostliest(&out, .workers, 10);
    try expectEqualStrings("", out.buffered());
}

/// A function with two sections, left from inside the second.
fn testSections() void {
    var part: Parts = .begin(@src(), "first section");
    defer part.end();
    test_now += 2;
    part.next(@src(), "second section");
    test_now += 5;
    if (test_now > 0) {
        return;
    }
    part.next(@src(), "never reached");
}

test "the sections of a function follow each other, and an early return closes the one it leaves" {
    if (!enabled) {
        return;
    }
    testStart(0);
    frameMark();
    testSections();
    const after: Zone = zoneNamed(@src(), "after");
    test_now += 1;
    after.end();
    frameMark();
    var zones: ZoneIter = frameZones(frameAt(0).?);
    const names = [_][]const u8{ "first section", "second section", "after" };
    const lengths = [_]f64{ 2, 5, 1 };
    for (names, lengths) |name, length| {
        const event: ZoneEvent = zones.next().?;
        try expectEqualStrings(name, srcOf(event.src).name);
        try expectApproxEqAbs(length, event.t1 - event.t0, 1e-9);
        try expectEqual(@as(u16, 0), event.depth);
    }
    try expect(zones.next() == null);
}

test "a frame past its budget of zones counts the rest, and a frame that lost zones to newer ones shows none" {
    if (!enabled) {
        return;
    }
    testStart(0);
    frameMark();
    testFrames(1, 1, 0);
    for (0..5) |_| {
        for (0..frame_zone_budget + 100) |_| {
            zoneNamed(@src(), "step").end();
        }
        test_now += 1;
        frameMark();
    }
    const newest: Frame = frameAt(0).?;
    try expectEqual(frame_zone_budget, newest.zone_count);
    try expectEqual(@as(u32, 100), newest.dropped);
    var oldest_zones: ZoneIter = frameZones(frameAt(5).?);
    try expect(oldest_zones.next() == null);
    var newest_zones: ZoneIter = frameZones(newest);
    try expect(newest_zones.next() != null);
}

test "a zone ended after its frame leaves the next frame's zones alone" {
    if (!enabled) {
        return;
    }
    testStart(0);
    frameMark();
    const forgotten: Zone = zoneNamed(@src(), "forgotten");
    test_now += 1;
    frameMark();
    const outer: Zone = zoneNamed(@src(), "outer");
    test_now += 1;
    forgotten.end();
    const inner: Zone = zoneNamed(@src(), "inner");
    test_now += 1;
    inner.end();
    outer.end();
    frameMark();
    var zones: ZoneIter = frameZones(frameAt(0).?);
    try expectEqual(@as(u16, 0), zones.next().?.depth);
    try expectEqual(@as(u16, 1), zones.next().?.depth);
    try expectApproxEqAbs(@as(f64, 2), frameAt(0).?.work_ms, 1e-9);
}

fn testZonesElsewhere() void {
    for (0..100) |_| {
        zoneNamed(@src(), "elsewhere").end();
    }
}

test "zones on another thread than the one that marks the frames are nothing" {
    if (!enabled) {
        return;
    }
    testStart(0);
    frameMark();
    const other: std.Thread = try .spawn(.{}, testZonesElsewhere, .{});
    other.join();
    testFrames(1, 1, 0);
    try expectEqual(@as(u32, 1), frameAt(0).?.zone_count);
}

/// Two zones of 4 ms, side by side.
fn testFramesInner() void {
    for (0..2) |_| {
        const inner: Zone = zoneNamed(@src(), "inner");
        test_now += 4;
        inner.end();
    }
}

test "self times add up to the frames' whole time" {
    if (!enabled) {
        return;
    }
    testStart(0);
    frameMark();
    for (0..3) |_| {
        const frame: Zone = zoneNamed(@src(), "frame");
        test_now += 1;
        const update: Zone = zoneNamed(@src(), "update");
        test_now += 2;
        testFramesInner();
        update.end();
        test_now += 0.5;
        frame.end();
        frameMark();
    }
    var stats: [src_cap]SrcStat = undefined;
    var selves: f64 = 0;
    for (stats[0..aggregate(&stats)]) |stat| {
        selves += stat.self_ms;
        const name: []const u8 = srcOf(stat.src).name;
        if (eql(u8, name, "update")) {
            try expectApproxEqAbs(@as(f64, 3 * 2), stat.self_ms, 1e-9);
            try expectApproxEqAbs(@as(f64, 3 * 10), stat.total_ms, 1e-9);
        }
    }
    try expectApproxEqAbs(@as(f64, 3 * 11.5), selves, 1e-9);
}

test "the typical frame is the one in the middle" {
    if (!enabled) {
        return;
    }
    testStart(0);
    frameMark();
    for ([_]f64{ 9, 2, 30, 4, 3 }) |work_ms| {
        testFrames(1, work_ms, 1);
    }
    try expectApproxEqAbs(@as(f64, 4), typicalFrame().?.work_ms, 1e-9);
    try expectApproxEqAbs(@as(f64, 30), worstFrame().?.work_ms, 1e-9);
}

test "a pass takes the open zone's name and its own frame, and time that passes share counts once" {
    if (!enabled) {
        return;
    }
    testStart(100);
    frameMark();
    var shadow_tag: u32 = 0;
    var land_tag: u32 = 0;
    var kernel_tag: u32 = 0;
    {
        const render: Zone = zoneNamed(@src(), "render");
        defer render.end();
        test_now += 1;
        const shadow: Zone = zoneNamed(@src(), "shadow");
        shadow_tag = openTag();
        shadow.end();
        const land: Zone = zoneNamed(@src(), "land");
        land_tag = openTag();
        kernel_tag = tagNamed("pressure");
        land.end();
        test_now += 1;
    }
    test_now += 6;
    frameMark();
    testFrames(2, 1, 7);

    // The card's clock is 5000 ms behind the app's; it began at once, 2 ms after the frame did.
    const submitted: f64 = 102;
    recordGpuSpans(&.{
        .{ .tag = _f64(shadow_tag), .submitted_ms = submitted, .begin_ms = submitted - 5000, .end_ms = -4895 },
        .{ .tag = _f64(land_tag), .submitted_ms = submitted, .begin_ms = -4896, .end_ms = -4890 },
        .{ .tag = _f64(kernel_tag), .depth = 1, .submitted_ms = submitted, .begin_ms = -4896, .end_ms = -4892 },
        .{ .tag = 0, .submitted_ms = submitted, .begin_ms = -4890, .end_ms = -4880 }, // nobody was recording
    });
    const drawn: Frame = frameAt(2).?;
    try expectApproxEqAbs(@as(f64, 8), drawn.gpu_ms, 1e-9); // -4898 to -4890, although the two overlap by 1 ms
    try expectApproxEqAbs(@as(f64, 8), drawn.cost(), 1e-9);
    try expectEqual(@as(f64, 0), frameAt(1).?.gpu_ms);

    var spans: SpanIter = spansFrom(drawn, 1e9);
    const shadow_span: Span = spans.next().?;
    const land_span: Span = spans.next().?;
    const part_span: Span = spans.next().?;
    try expect(spans.next() == null);
    try expectEqualStrings("shadow", srcOf(shadow_span.src).name);
    try expectEqualStrings("land", srcOf(land_span.src).name);
    try expectApproxEqAbs(@as(f64, 102), shadow_span.t0, 1e-9);
    try expectApproxEqAbs(@as(f64, 105), shadow_span.t1, 1e-9);
    try expectEqualStrings("pressure", srcOf(part_span.src).name);
    try expectEqual(@as(u16, 1), part_span.depth);
    try expectEqual(drawn.index, land_span.frame);
    try expectEqual(drawn.index, part_span.frame);

    // A name's time on the card is without the parts that have a name of their own.
    var stats: [src_cap]SrcStat = undefined;
    _ = aggregate(&stats);
    try expectApproxEqAbs(@as(f64, 2), stats[land_span.src].gpu_ms, 1e-9);
    try expectApproxEqAbs(@as(f64, 4), stats[part_span.src].gpu_ms, 1e-9);
    try expectApproxEqAbs(@as(f64, 3), stats[shadow_span.src].gpu_ms, 1e-9);
}

test "the card's clock is found from the passes it began at once, and followed as it drifts" {
    // The truth, which the estimate is held against: the card's clock 7 seconds ahead of the app's, and slower or
    // faster by 50 millionths. Every tenth pass begins at once; the others wait for the card, up to 12 ms.
    for ([_]f64{ 50e-6, -50e-6 }) |drift| {
        var clock: GpuClock = .{};
        var random_state: u32 = 12345;
        var worst_error: f64 = 0;
        for (0..20_000) |i| {
            const submitted: f64 = 8.0 * _f64(i);
            random_state = random_state *% 1664525 +% 1013904223;
            const queue_ms: f64 = if (i % 10 == 0) 0 else 12.0 * _f64(random_state >> 8) / _f64(@as(u32, 1 << 24));
            const true_ahead: f64 = -7000 + submitted * drift;
            const begin: f64 = submitted + queue_ms - true_ahead;
            clock.learn(.{ .submitted_ms = submitted, .begin_ms = begin, .end_ms = begin + 1 });
            if (i >= 10) {
                worst_error = @max(worst_error, @abs(clock.ahead_ms - true_ahead));
            }
        }
        try expect(worst_error < 0.05);

        // A card that was lost and found again counts from another moment: believed at once.
        clock.learn(.{ .submitted_ms = 160_000, .begin_ms = 1_000_000, .end_ms = 1_000_001 });
        try expectApproxEqAbs(@as(f64, -840_000), clock.ahead_ms, 1e-6);
    }
}

test "a job is seen from every frame it ran through, and one from after the hold from none" {
    if (!enabled) {
        return;
    }
    testStart(0);
    frameMark();
    testFrames(6, 2, 8);
    const kernel: u32 = nameId("build a column");
    recordWorkerSpan(2, kernel, 15, 42); // from the second frame into the fifth
    freeze();
    recordWorkerSpan(1, kernel, 55, 70); // begun before the hold: it belongs to the last frame
    recordWorkerSpan(1, kernel, 61, 70);
    const seen = [_]usize{ 0, 1, 1, 1, 1, 1 }; // by frame, oldest first: the sixth sees the other job
    for (seen, 0..) |expected_count, frame_number| {
        const frame: Frame = frameWithIndex(frame_number).?;
        const is_the_last: bool = frame_number == 5;
        var spans: SpanIter = spansFrom(frame, if (is_the_last) 1e9 else frame.t1);
        var count: usize = 0;
        while (spans.next()) |span| {
            count += 1;
            try expectEqual(kernel, span.src);
            try expectEqual(@as(u16, if (is_the_last) 1 else 2), span.lane);
        }
        try expectEqual(expected_count, count);
    }
}

test "disabled build is inert" {
    // When stripped, the API must still be callable and cost nothing.
    if (enabled) {
        return;
    }
    const z: Zone = zone(@src());
    z.end();
    frameMark();
    try expectEqual(@as(usize, 0), frameCount());
    try expect(worstFrame() == null);
}

test "what was on its way when the profiler was cleared lands on nobody's frame, and names keep their numbers" {
    if (!enabled) {
        return;
    }
    testStart(0);
    frameMark();
    testFrames(3, 1, 1);
    const zone_before: Zone = zoneNamed(@src(), "land");
    const tag_before: u32 = openTag();
    zone_before.end();
    testFrames(1, 1, 1);
    const kernel_before: u32 = nameId("build a column");

    setRecording(false);
    try expectEqual(@as(u32, 0), nameId("build a column"));
    setRecording(true);
    try expectEqual(@as(usize, 0), frameCount());
    frameMark();
    testFrames(8, 1, 1);
    recordGpuSpans(&.{.{ .tag = _f64(tag_before), .submitted_ms = 3, .begin_ms = 3, .end_ms = 9 }});
    for (0..frameCount()) |back| {
        try expectEqual(@as(f64, 0), frameAt(back).?.gpu_ms);
    }
    try expectEqual(kernel_before, nameId("build a column"));
}
