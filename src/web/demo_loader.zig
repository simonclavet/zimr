//! src/web/demo_loader.zig - the landing page's demo loader: Zig, carried to JavaScript by c2js.
//!
//! The landing page (`src/web/readme.html`) runs examples inline, each in a box of its own: a
//! `<figure data-demo="<name>/">` holding an empty `<iframe>`. So does a tutorial that shows its demo live
//! (`src/notes/tutorials/particle-life-tutorial.html`). Fifteen apps running at once would hold fifteen GPU
//! devices and fifteen frame loops, so this program starts a demo only when its box comes into view, stops it when the
//! box is far away, and keeps at most three running (two on a phone):
//!
//!   - A box is IN VIEW while any of it lies in the middle half of the screen: an IntersectionObserver whose root is
//!     the screen shrunk by a quarter of its height at the top and at the bottom.
//!   - Once the page has held still for a moment (`settle_milliseconds`), each box in view whose demo is not running
//!     starts it: a new `<iframe src="<name>/">` takes the place of the box's empty one. A new frame rather than a new
//!     `src`, so that the frame's navigations never enter the page's history - the gallery's way
//!     (`src/web/index.html`). Waiting for the page to hold still keeps a fling down the page from starting every
//!     demo it passes.
//!   - A box FAR AWAY - more than a screen's height above or below the screen, a second observer's verdict - stops its
//!     demo: an empty frame takes the place of the running one, and the app's document goes with it: its wasm, its GPU
//!     device, its audio.
//!   - Starting one more when the most are running stops the running demo out of view that came into view least
//!     recently (`demoToStop`). A demo in view is never stopped for another; the newcomer waits for room.
//!   - Each caption gains a "fullscreen" link that takes its box's frame fullscreen, where the browser can (Safari on
//!     iPhone cannot: there the caption keeps its "open" alone). In a box, a demo's page therefore hides the button it
//!     has for that, which covers a corner of the picture, and its log (`boxed_page_style`).
//!
//! Without JavaScript the boxes stay empty, and each box's caption still links its demo's own page.
//!
//! How this file becomes the page's script - the way the web worker's program does (`src/jobs_worker.zig`):
//!
//!     src/web/demo_loader.zig --(zig build-obj -ofmt=c)--> .c --(c2js --start-on-load)--> demo_loader.js
//!
//! `--start-on-load` ends the program with a call of its `start` once the page's document has been read, so the page
//! holds only `<script src="demo_loader.js" defer></script>`. Every JavaScript value here is a handle into the c2js
//! runtime's table (`tools/c2js.zig`, its kernel). A callback the browser calls opens a scope (`js_mark`) and closes
//! it (`js_reset`) before returning, so that the handles it made are reclaimed; the handles `start` makes live as long
//! as the page.

const std = @import("std");
const expect = std.testing.expect;

/// A handle into the c2js runtime's table of JavaScript values; 0 is none.
const Handle = u32;

// ---- The c2js runtime's functions this file calls (`tools/c2js.zig`, its kernel) ----
extern fn js_global() Handle;
extern fn js_get(object: Handle, name_pointer: [*]const u8, name_length: u32) Handle;
extern fn js_get_num(object: Handle, name_pointer: [*]const u8, name_length: u32) f64;
extern fn js_set(
    object: Handle,
    name_pointer: [*]const u8,
    name_length: u32,
    value: Handle,
) void;
extern fn js_get_index(object: Handle, index: u32) Handle;
extern fn js_len(value: Handle) u32;
extern fn js_call1(
    object: Handle,
    name_pointer: [*]const u8,
    name_length: u32,
    first_argument: Handle,
) Handle;
extern fn js_call2(
    object: Handle,
    name_pointer: [*]const u8,
    name_length: u32,
    first_argument: Handle,
    second_argument: Handle,
) Handle;
/// `object[name]()` with its result dropped.
extern fn js_call0v(object: Handle, name_pointer: [*]const u8, name_length: u32) void;
/// `js_call1` with its result dropped, so that no handle is made for it.
extern fn js_call1v(
    object: Handle,
    name_pointer: [*]const u8,
    name_length: u32,
    first_argument: Handle,
) void;
/// `js_call2` with its result dropped.
extern fn js_call2v(
    object: Handle,
    name_pointer: [*]const u8,
    name_length: u32,
    first_argument: Handle,
    second_argument: Handle,
) void;
extern fn js_new2(
    constructor: Handle,
    first_argument: Handle,
    second_argument: Handle,
) Handle;
extern fn js_obj() Handle;
extern fn js_str(text_pointer: [*]const u8, text_length: u32) Handle;
extern fn js_num(number: f64) Handle;
extern fn js_to_num(value: Handle) f64;
extern fn js_strict_eq(first: Handle, second: Handle) u32;
/// Whether the value is null or undefined.
extern fn js_is_null(value: Handle) u32;
/// Whether the value counts as true.
extern fn js_truthy(value: Handle) u32;
/// A JavaScript function calling the Zig function `function`: its arguments arrive as handles, freed after the call.
extern fn js_func(function: *const anyopaque) Handle;
extern fn js_mark() Handle;
extern fn js_reset(mark: Handle) void;

// ---- Helpers over the handles ----

/// `object[name]`.
fn property(object: Handle, comptime name: []const u8) Handle {
    return js_get(object, name.ptr, name.len);
}

/// `+object[name]`.
fn numberProperty(object: Handle, comptime name: []const u8) f64 {
    return js_get_num(object, name.ptr, name.len);
}

/// `object[name] = value`.
fn setProperty(object: Handle, comptime name: []const u8, value: Handle) void {
    js_set(object, name.ptr, name.len, value);
}

/// A JavaScript string of `text`.
fn string(text: []const u8) Handle {
    return js_str(text.ptr, @intCast(text.len));
}

/// `object.name(argument)`: the result as a handle.
fn call1(object: Handle, comptime name: []const u8, argument: Handle) Handle {
    return js_call1(object, name.ptr, name.len, argument);
}

/// `object.name(first, second)`: the result as a handle.
fn call2(
    object: Handle,
    comptime name: []const u8,
    first: Handle,
    second: Handle,
) Handle {
    return js_call2(object, name.ptr, name.len, first, second);
}

/// `object.name(argument)`, for a result that is not wanted.
fn callVoid1(object: Handle, comptime name: []const u8, argument: Handle) void {
    js_call1v(object, name.ptr, name.len, argument);
}

/// `object.name(first, second)`, for a result that is not wanted.
fn callVoid2(
    object: Handle,
    comptime name: []const u8,
    first: Handle,
    second: Handle,
) void {
    js_call2v(object, name.ptr, name.len, first, second);
}

// ---- The demos and which one makes room ----

/// The most boxes a page may hold (`tools/doc_gate.zig` checks every published page against this limit).
pub const most_demos: usize = 128;

/// The most demos running at once where the pointer is fine (a mouse), and where it is coarse (a finger, a phone).
const most_running_with_mouse: usize = 3;
const most_running_with_finger: usize = 2;

/// How long the page must hold still before the boxes in view start their demos, in milliseconds.
const settle_milliseconds: f64 = 300;

/// Where a box is in view: the screen less a quarter of its height at the top and at the bottom.
const in_view_margin: []const u8 = "-25% 0px";

/// Where a box is near: the screen and a screen's height above and below it. Past it, a box is far away.
const near_margin: []const u8 = "100% 0px";

/// What a demo's page hides when it runs in a box: its fullscreen button - the caption has a link for that - and the
/// strip of log lines it shows at its bottom, a `<pre>` known by its place in the stack. An error's panel still shows.
/// (Both are the page's that `tools/c2js.zig` writes around every app.)
const boxed_page_style: []const u8 = "#fsbtn, pre[style*='99997'] { display: none !important; }";

/// One box of the page, and its demo.
const Demo = struct {
    /// The `<figure data-demo="<name>/">` holding the demo's frame, made by `start`; it lives as long as the page.
    box: Handle = 0,
    /// Whether the box's frame runs its demo.
    is_running: bool = false,
    /// Whether any of the box lies in the middle half of the screen.
    is_in_view: bool = false,
    /// When the box last came into view, as `Loader.view_clock` counted it.
    last_came_into_view: u32 = 0,
};

/// How many of `demos` are running.
fn runningCount(demos: []const Demo) usize {
    var running_count: usize = 0;
    for (demos) |demo| {
        if (demo.is_running) {
            running_count += 1;
        }
    }
    return running_count;
}

/// The running demo to stop so that another can start: the one out of view that came into view least recently - or
/// null when every running demo is in view, since a demo in view is never stopped for another.
fn demoToStop(demos: []const Demo) ?usize {
    var stop_index: ?usize = null;
    var stop_came_into_view: u32 = 0;
    for (demos, 0..) |demo, demo_index| {
        const may_stop: bool = demo.is_running and !demo.is_in_view;
        if (!may_stop) {
            continue;
        }
        const is_least_recent: bool = stop_index == null or demo.last_came_into_view < stop_came_into_view;
        if (is_least_recent) {
            stop_index = demo_index;
            stop_came_into_view = demo.last_came_into_view;
        }
    }
    return stop_index;
}

// ---- The page's loader ----

/// The page's boxes, and the handles `start` made for the page's life.
const Loader = struct {
    demos: [most_demos]Demo = @splat(.{}),
    demo_count: usize = 0,
    /// The most demos running at once: `most_running_with_mouse` or `most_running_with_finger`.
    most_running: usize = most_running_with_mouse,
    /// Counts the boxes coming into view: each takes the next count as its `last_came_into_view`.
    view_clock: u32 = 0,
    global: Handle = 0,
    document: Handle = 0,
    /// `onSettled`, `onFrameLoaded` and `onFullscreenClicked` as JavaScript functions, made once.
    settled_callback: Handle = 0,
    frame_loaded_callback: Handle = 0,
    fullscreen_clicked_callback: Handle = 0,
    /// The id of the pending settle timer (`setTimeout`), or 0 when none is pending.
    settle_timer: f64 = 0,
};

// lint:off module-var: the page's one loader - the browser's callbacks reach it, and they take no context
var loader: Loader = .{};

/// Writes `text` to the browser's console as an error.
fn reportError(text: []const u8) void {
    const console: Handle = property(loader.global, "console");
    callVoid1(console, "error", string(text));
}

/// The frame `demo`'s box holds now.
fn frameOf(demo: Demo) Handle {
    return call1(demo.box, "querySelector", string("iframe"));
}

/// A new frame, empty, with `old_frame`'s title.
fn frameLike(old_frame: Handle) Handle {
    const new_frame: Handle = call1(loader.document, "createElement", string("iframe"));
    setProperty(new_frame, "title", property(old_frame, "title"));
    return new_frame;
}

/// Starts `demo`'s app: a new frame running the box's `data-demo` page takes the place of its empty one.
fn startDemo(demo: *Demo) void {
    const old_frame: Handle = frameOf(demo.*);
    const new_frame: Handle = frameLike(old_frame);
    setProperty(new_frame, "allow", string("autoplay; fullscreen"));
    setProperty(new_frame, "src", call1(demo.box, "getAttribute", string("data-demo")));
    callVoid2(new_frame, "addEventListener", string("load"), loader.frame_loaded_callback);
    callVoid1(old_frame, "replaceWith", new_frame);
    demo.is_running = true;
}

/// Stops `demo`'s app: an empty frame takes the place of the running one, whose document - the app - goes with it.
fn stopDemo(demo: *Demo) void {
    const old_frame: Handle = frameOf(demo.*);
    callVoid1(old_frame, "replaceWith", frameLike(old_frame));
    demo.is_running = false;
}

/// The demo whose box is `box`. Only the boxes are observed, and only their captions gain a link, so it is always one
/// of them.
fn demoOfBox(box: Handle) *Demo {
    for (loader.demos[0..loader.demo_count]) |*demo| {
        const is_its_box: bool = js_strict_eq(demo.box, box) != 0;
        if (is_its_box) {
            return demo;
        }
    }
    unreachable;
}

/// A demo's page has loaded in its box: it hides what it shows for itself alone (`boxed_page_style`). The page comes
/// from this one's site, so its document is within reach.
fn onFrameLoaded(event: Handle) void {
    const mark: Handle = js_mark();
    defer js_reset(mark);
    const frame_document: Handle = property(property(event, "target"), "contentDocument");
    const is_out_of_reach: bool = js_is_null(frame_document) != 0;
    if (is_out_of_reach) {
        return;
    }
    const style: Handle = call1(frame_document, "createElement", string("style"));
    setProperty(style, "textContent", string(boxed_page_style));
    callVoid1(property(frame_document, "documentElement"), "appendChild", style);
}

/// Makes sure `demo` runs, stopping the running demo out of view seen least recently when the most are running. False
/// when every running demo is in view: a demo in view is never stopped for another.
fn startWithRoom(demo: *Demo) bool {
    if (demo.is_running) {
        return true;
    }
    const demos: []Demo = loader.demos[0..loader.demo_count];
    const has_room: bool = runningCount(demos) < loader.most_running;
    if (!has_room) {
        const stop_index: usize = demoToStop(demos) orelse return false;
        stopDemo(&demos[stop_index]);
    }
    startDemo(demo);
    return true;
}

/// Once the page has held still: starts the demo of every box in view not running yet, the ones there is no room for
/// left waiting (`startWithRoom`).
fn onSettled() void {
    const mark: Handle = js_mark();
    defer js_reset(mark);
    loader.settle_timer = 0;
    for (loader.demos[0..loader.demo_count]) |*demo| {
        if (demo.is_in_view) {
            _ = startWithRoom(demo);
        }
    }
}

/// A click on a caption's "fullscreen": the box's frame goes fullscreen, its demo started first if it was not running,
/// and takes the keyboard. With no room for it, the link does what a link does: it opens the demo's own page.
fn onFullscreenClicked(event: Handle) void {
    const mark: Handle = js_mark();
    defer js_reset(mark);
    const box: Handle = call1(property(event, "currentTarget"), "closest", string("figure"));
    const demo: *Demo = demoOfBox(box);
    if (!startWithRoom(demo)) {
        return;
    }
    js_call0v(event, "preventDefault", "preventDefault".len);
    const frame: Handle = frameOf(demo.*);
    js_call0v(frame, "requestFullscreen", "requestFullscreen".len);
    js_call0v(frame, "focus", "focus".len);
}

/// Adds "fullscreen" to the caption of `demo`'s box, before its first link to a page of its own, its "open".
fn addFullscreenLink(demo: Demo) void {
    const open_link: Handle = call1(demo.box, "querySelector", string("figcaption a[href$='/']"));
    const link: Handle = call1(loader.document, "createElement", string("a"));
    setProperty(link, "href", property(open_link, "href"));
    setProperty(link, "textContent", string("fullscreen"));
    callVoid2(link, "addEventListener", string("click"), loader.fullscreen_clicked_callback);
    callVoid2(open_link, "before", link, string(" \u{b7} "));
}

/// Has `onSettled` run once the page has held still for `settle_milliseconds` from now - in place of a run already
/// pending, so that each change pushes the start back.
fn armSettleTimer() void {
    const has_pending_timer: bool = loader.settle_timer != 0;
    if (has_pending_timer) {
        callVoid1(loader.global, "clearTimeout", js_num(loader.settle_timer));
    }
    const timer: Handle = call2(
        loader.global,
        "setTimeout",
        loader.settled_callback,
        js_num(settle_milliseconds),
    );
    loader.settle_timer = js_to_num(timer);
}

/// The in-view observer: notes each box coming into the middle half of the screen or leaving it, then waits for the
/// page to hold still before starting anything (`onSettled`).
fn onViewChanged(entries: Handle) void {
    const mark: Handle = js_mark();
    defer js_reset(mark);
    const entry_count: u32 = js_len(entries);
    var entry_index: u32 = 0;
    while (entry_index < entry_count) : (entry_index += 1) {
        const entry: Handle = js_get_index(entries, entry_index);
        const demo: *Demo = demoOfBox(property(entry, "target"));
        const is_in_view: bool = numberProperty(entry, "isIntersecting") != 0;
        const came_into_view: bool = is_in_view and !demo.is_in_view;
        if (came_into_view) {
            loader.view_clock += 1;
            demo.last_came_into_view = loader.view_clock;
        }
        demo.is_in_view = is_in_view;
    }
    armSettleTimer();
}

/// The nearness observer: stops the demo of each box that goes far away. The room it makes goes to a box in view
/// waiting for some, once the page holds still.
fn onNearnessChanged(entries: Handle) void {
    const mark: Handle = js_mark();
    defer js_reset(mark);
    const entry_count: u32 = js_len(entries);
    var stopped_any: bool = false;
    var entry_index: u32 = 0;
    while (entry_index < entry_count) : (entry_index += 1) {
        const entry: Handle = js_get_index(entries, entry_index);
        const demo: *Demo = demoOfBox(property(entry, "target"));
        const is_far_away: bool = numberProperty(entry, "isIntersecting") == 0;
        const should_stop: bool = is_far_away and demo.is_running;
        if (should_stop) {
            stopDemo(demo);
            stopped_any = true;
        }
    }
    if (stopped_any) {
        armSettleTimer();
    }
}

/// An IntersectionObserver calling `callback` as its boxes cross the edge of the screen grown by `root_margin`.
fn observer(callback: *const anyopaque, root_margin: []const u8) Handle {
    const options: Handle = js_obj();
    setProperty(options, "rootMargin", string(root_margin));
    return js_new2(property(loader.global, "IntersectionObserver"), js_func(callback), options);
}

/// The program's start, once the page's document has been read (`c2js --start-on-load`): it finds the boxes and has
/// both observers watch every one.
fn start() callconv(.c) void {
    loader.global = js_global();
    loader.document = property(loader.global, "document");
    const coarse_pointer_query: Handle = call1(loader.global, "matchMedia", string("(pointer: coarse)"));
    const has_coarse_pointer: bool = numberProperty(coarse_pointer_query, "matches") != 0;
    loader.most_running = if (has_coarse_pointer) most_running_with_finger else most_running_with_mouse;
    loader.settled_callback = js_func(&onSettled);
    loader.frame_loaded_callback = js_func(&onFrameLoaded);
    loader.fullscreen_clicked_callback = js_func(&onFullscreenClicked);
    // Undefined, not false, where the browser has no such thing: read as a number, it would be no number and no zero.
    const has_fullscreen: bool = js_truthy(property(loader.document, "fullscreenEnabled")) != 0;

    const boxes: Handle = call1(loader.document, "querySelectorAll", string("figure[data-demo]"));
    const box_count: u32 = js_len(boxes);
    const boxes_fit: bool = box_count <= most_demos;
    if (!boxes_fit) {
        reportError("demo_loader: the page holds more demo boxes than most_demos; no demo starts");
        return;
    }
    loader.demo_count = box_count;
    const in_view_observer: Handle = observer(&onViewChanged, in_view_margin);
    const nearness_observer: Handle = observer(&onNearnessChanged, near_margin);
    for (loader.demos[0..loader.demo_count], 0..) |*demo, box_index| {
        demo.* = .{ .box = js_get_index(boxes, @intCast(box_index)) };
        if (has_fullscreen) {
            addFullscreenLink(demo.*);
        }
        callVoid1(in_view_observer, "observe", demo.box);
        callVoid1(nearness_observer, "observe", demo.box);
    }
}

comptime {
    // Exported only as the program's root - the page's script - so that a test build, whose root is the test runner,
    // asks the linker for none of the c2js runtime's functions.
    const is_program_root: bool = @import("root") == @This();
    if (is_program_root) {
        @export(&start, .{ .name = "start" });
    }
}

test "demo_loader: the demo stopped for room is the running one out of view seen least recently" {
    const demos: [4]Demo = .{
        .{ .is_running = true, .is_in_view = false, .last_came_into_view = 5 },
        .{ .is_running = true, .is_in_view = false, .last_came_into_view = 2 },
        // Seen longer ago, but not running: nothing to stop.
        .{ .is_running = false, .is_in_view = false, .last_came_into_view = 1 },
        // Seen longest ago, but in view: never stopped for another.
        .{ .is_running = true, .is_in_view = true, .last_came_into_view = 0 },
    };
    try expect(demoToStop(&demos).? == 1);
    try expect(runningCount(&demos) == 3);
}

test "demo_loader: no demo is stopped while every running one is in view" {
    const demos: [3]Demo = .{
        .{ .is_running = true, .is_in_view = true, .last_came_into_view = 3 },
        .{ .is_running = true, .is_in_view = true, .last_came_into_view = 1 },
        .{ .is_running = false, .is_in_view = false, .last_came_into_view = 0 },
    };
    try expect(demoToStop(&demos) == null);
}
