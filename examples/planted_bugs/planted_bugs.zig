//! planted_bugs.zig - the window of the planted bugs: choose one, read its code, run it, and see who finds it.
//!
//! THE BUGS STAND IN bugs.zig, with all that is said about them. This file shows it: the texts are the comments of that
//! file, and the code is its lines as they are, with their numbers.
//!
//! RUNNING ONE takes a process of its own, for a bug stops the program that has it. That process is this program again,
//! with the words `plant <name>` behind it. So the window shows what its own build makes of a bug: build it with
//! `-Dmode=ship`, and the very same bugs go by unnoticed. A page in a browser can't start a process, and only shows.

const std = @import("std");
const builtin = @import("builtin");
const z = @import("zimr");
const zm = @import("zm");
const bugs = @import("bugs.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Color = zm.Color;
const Rectangle = z.Rectangle;
const Vec2 = zm.Vec2;
const DrawListHandle = z.ui.DrawListHandle;
const Ui = z.ui.Ui;
const allocPrint = std.fmt.allocPrint;
const clamp = zm.clamp;
const countScalar = std.mem.countScalar;
const eql = std.mem.eql;
const indexOf = std.mem.indexOf;
const indexOfPos = std.mem.indexOfPos;
const isUpper = std.ascii.isUpper;
const lastIndexOf = std.mem.lastIndexOf;
const lastIndexOfScalar = std.mem.lastIndexOfScalar;
const splitScalar = std.mem.splitScalar;
const startsWith = std.mem.startsWith;
const trim = std.mem.trim;
const trimStart = std.mem.trimStart;
const Io = std.Io;
const bufPrint = std.fmt.bufPrint;
const _f32 = zm._f32;

/// The program's root routes `std.log`, says which memory a crash was about, and what a panic does: this file is the
/// root.
pub const std_options: std.Options = z.std_options;
pub const debug = z.host.debug;
pub const panic = z.panic;

pub var zimr_app: z.App = .{};

const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

/// Whether this program can start another.
const can_run: bool = z.host.kind != .web;

/// What this build is called on the command line.
const build_name: []const u8 = switch (builtin.mode) {
    .debug => "debug",
    .safe => "release",
    .fast, .small => "ship",
};

// ---- Text in color --------------------------------------------------------------------------------------------------

const window_color: Color = .{ .r = 24, .g = 26, .b = 33, .a = 255 };
const code_color: Color = .{ .r = 17, .g = 19, .b = 25, .a = 255 };
const chosen_color: Color = .{ .r = 49, .g = 68, .b = 104, .a = 255 };
const hovered_color: Color = .{ .r = 40, .g = 45, .b = 57, .a = 255 };
const bug_band_color: Color = .{ .r = 92, .g = 29, .b = 36, .a = 255 };
const right_band_color: Color = .{ .r = 24, .g = 68, .b = 44, .a = 255 };

/// What a letter belongs to, and so its color.
const Ink = enum(u8) {
    plain,
    quiet,
    keyword,
    type_name,
    called,
    string,
    number,
    comment,
    /// Of the bug: its line, and what ship says.
    red,
    /// Of the right way to write it.
    green,
    /// Of whoever finds it.
    gold,

    fn color(self: Ink) Color {
        return switch (self) {
            .plain => .{ .r = 218, .g = 222, .b = 231, .a = 255 },
            .quiet => .{ .r = 135, .g = 143, .b = 160, .a = 255 },
            .keyword => .{ .r = 201, .g = 134, .b = 224, .a = 255 },
            .type_name => .{ .r = 229, .g = 196, .b = 130, .a = 255 },
            .called => .{ .r = 110, .g = 180, .b = 245, .a = 255 },
            .string => .{ .r = 156, .g = 201, .b = 125, .a = 255 },
            .number => .{ .r = 222, .g = 160, .b = 110, .a = 255 },
            .comment => .{ .r = 128, .g = 137, .b = 155, .a = 255 },
            .red => .{ .r = 255, .g = 137, .b = 137, .a = 255 },
            .green => .{ .r = 124, .g = 220, .b = 152, .a = 255 },
            .gold => .{ .r = 250, .g = 206, .b = 98, .a = 255 },
        };
    }
};

/// A text, and an ink for each of its letters.
const Inked = struct {
    text: []const u8,
    inks: []const Ink,

    fn part(self: Inked, start: usize, end: usize) Inked {
        return .{ .text = self.text[start..end], .inks = self.inks[start..end] };
    }
};

/// How the comment begins that marks the wrong line of a bug, and a right one.
const bug_mark: []const u8 = "// the bug";
const right_mark: []const u8 = "// right";

/// `text`, all of it in one ink.
fn inked(arena: Allocator, text: []const u8, ink: Ink) !Inked {
    const inks: []Ink = try arena.alloc(Ink, text.len);
    @memset(inks, ink);
    return .{ .text = text, .inks = inks };
}

/// `who` says `said`, which is in `ink`.
fn inkedSaying(
    arena: Allocator,
    who: []const u8,
    said: []const u8,
    ink: Ink,
) !Inked {
    const text: []const u8 = try allocPrint(arena, "{s}: {s}", .{ who, said });
    const inks: []Ink = try arena.alloc(Ink, text.len);
    @memset(inks, ink);
    @memset(inks[0 .. who.len + 1], .plain);
    return .{ .text = text, .inks = inks };
}

/// Zig code: `std.zig.Tokenizer` finds the words, and passes over the comments, which are therefore what is left.
fn inkedCode(arena: Allocator, code: []const u8) !Inked {
    // It stands four spaces in, being inside a struct.
    const moved: []const u8 = try std.mem.replaceOwned(u8, arena, trimStart(u8, code, " "), "\n    ", "\n");
    const text: [:0]const u8 = try arena.dupeSentinel(u8, moved, 0);
    const inks: []Ink = try arena.alloc(Ink, text.len);
    @memset(inks, .comment);
    var tokenizer: std.zig.Tokenizer = .init(text);
    // A name with a parenthesis behind it is a call, which only the next word tells.
    var name_before: []Ink = &.{};
    while (true) {
        const token: std.zig.Token = tokenizer.next();
        if (token.tag == .eof) {
            break;
        }
        const word: []const u8 = text[token.loc.start..token.loc.end];
        const word_inks: []Ink = inks[token.loc.start..token.loc.end];
        if (token.tag == .l_paren) {
            @memset(name_before, .called);
        }
        name_before = &.{};
        const ink: Ink = switch (token.tag) {
            .string_literal, .char_literal, .multiline_string_literal_line => .string,
            .number_literal => .number,
            .builtin => .called,
            .identifier => if (isUpper(word[0]) or std.zig.isPrimitive(word)) .type_name else .plain,
            else => if (startsWith(u8, @tagName(token.tag), "keyword_")) .keyword else .quiet,
        };
        @memset(word_inks, ink);
        if (ink == .plain) {
            name_before = word_inks;
        }
    }
    for ([_][]const u8{ bug_mark, right_mark }, [_]Ink{ .red, .green }) |mark, ink| {
        var start: usize = 0;
        while (indexOfPos(u8, text, start, mark)) |place| {
            start = indexOfPos(u8, text, place, "\n") orelse text.len;
            @memset(inks[place..start], ink);
        }
    }
    return .{ .text = text, .inks = inks };
}

/// Words of a comment: what stands between backticks is code, and the backticks go.
fn inkedWords(arena: Allocator, words: []const u8) !Inked {
    var text: ArrayList(u8) = .empty;
    var inks: ArrayList(Ink) = .empty;
    var is_code: bool = false;
    for (words) |letter| {
        if (letter == '`') {
            is_code = !is_code;
            continue;
        }
        try text.append(arena, letter);
        try inks.append(arena, if (is_code) .called else .plain);
    }
    const right: []const u8 = "Right:";
    if (startsWith(u8, text.items, right)) {
        @memset(inks.items[0..right.len], .green);
    }
    return .{ .text = text.items, .inks = inks.items };
}

/// How many letters of `text` go on a line of `columns`: all of them, or as many as end at a space.
fn lettersOnLine(text: []const u8, columns: usize) usize {
    if (text.len <= columns) {
        return text.len;
    }
    const space: usize = lastIndexOfScalar(u8, text[0 .. columns + 1], ' ') orelse return columns;
    return if (space == 0) columns else space + 1;
}

/// Writes in a font whose letters are all as wide as one another, so that a place in a text is a place on the screen.
const Pen = struct {
    into: DrawListHandle,
    font: ?*const z.Font,
    size: f32,
    letter_width: f32,
    line_height: f32,
    /// What lies above or below these can't be seen, and is not drawn.
    top: f32,
    bottom: f32,

    fn take(u: Ui, size: f32) Pen {
        const style: *const z.ui.Style = u.style();
        const ten_letters: f32 = u.calcTextSize("0000000000")[0];
        const top: f32 = u.getWindowPos()[1];
        return .{
            .into = u.getWindowDrawList(),
            .font = style.font,
            .size = size,
            .letter_width = ten_letters / 10.0 * size / style.font_size,
            .line_height = @round(size * 1.4),
            .top = top,
            .bottom = top + u.getWindowSize()[1],
        };
    }

    fn columnsIn(self: *const Pen, width: f32) usize {
        return @trunc(@max(8.0, width / self.letter_width));
    }

    /// One line at `at`, each stretch of one ink in its color.
    fn write(self: *const Pen, at: Vec2, line: Inked) void {
        if (at[1] + self.line_height < self.top or at[1] > self.bottom) {
            return;
        }
        var start: usize = 0;
        while (start < line.text.len) {
            const ink: Ink = line.inks[start];
            var end: usize = start + 1;
            while (end < line.text.len and line.inks[end] == ink) {
                end += 1;
            }
            self.into.text(
                .{ at[0] + self.letter_width * _f32(start), at[1] + (self.line_height - self.size) / 2.0 },
                line.text[start..end],
                .{ .size = self.size, .color = ink.color(), .font = self.font, .spacing = 0 },
            );
            start = end;
        }
    }

    /// Where a text begins, and how it is broken into lines (`Setting.hanging`).
    const Place = struct { at: Vec2, columns: usize, hanging: usize };

    /// Lays out one line of a text, which goes on below where it is longer than the place is wide. Writes it, or only
    /// measures; returns how high it stands.
    fn flow(
        self: *const Pen,
        place: Place,
        text: Inked,
        purpose: enum { measure, write },
    ) f32 {
        const spaces: usize = text.text.len - trimStart(u8, text.text, " ").len;
        var rest: Inked = text.part(spaces, text.text.len);
        var indent: usize = spaces;
        var height: f32 = 0;
        while (true) {
            const count: usize = lettersOnLine(rest.text, @max(8, place.columns -| indent));
            if (purpose == .write) {
                const x: f32 = place.at[0] + self.letter_width * _f32(indent);
                self.write(.{ x, place.at[1] + height }, rest.part(0, count));
            }
            height += self.line_height;
            rest = rest.part(count, rest.text.len);
            if (rest.text.len == 0) {
                return height;
            }
            indent = spaces + place.hanging;
        }
    }
};

/// How a text stands in the window.
const Setting = struct {
    /// A line that goes on below goes on this many letters further in.
    hanging: usize = 0,
    /// Pixels between the left edge and the text.
    left: f32 = 0,
    /// Pixels below it.
    space_below: f32 = 0,
};

/// Writes `text` where the window's next thing goes, as wide as there is room.
fn writeText(
    u: Ui,
    pen: *const Pen,
    text: Inked,
    setting: Setting,
) void {
    const at: Vec2 = u.getCursorScreenPos();
    const width: f32 = u.getContentRegionAvail()[0];
    const place: Pen.Place = .{
        .at = .{ at[0] + setting.left, at[1] },
        .columns = pen.columnsIn(width - setting.left),
        .hanging = setting.hanging,
    };
    u.dummy(.{ width, pen.flow(place, text, .write) + setting.space_below });
}

// ---- What there is to read ------------------------------------------------------------------------------------------

/// A comment of bugs.zig: what it begins with in capitals, and the paragraphs that follow.
const Story = struct {
    title: []const u8,
    paragraphs: []const Paragraph,

    const Paragraph = struct { words: Inked, form: Form = .sentences };
    const Form = enum { sentences, item, command, purpose };

    /// Up to where the capitals go: a period, a colon, or the comma before a command.
    fn endOfTitle(text: []const u8) usize {
        for (text, 0..) |letter, k| {
            const ends_title: bool = letter == '.' or letter == ':' or startsWith(u8, text[k..], ", `");
            if (ends_title) {
                return k;
            }
        }
        return text.len;
    }

    fn read(arena: Allocator, comment: []const u8) !Story {
        var paragraphs: ArrayList(Paragraph) = .empty;
        var title: []const u8 = "";
        var words: ArrayList(u8) = .empty;
        var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, comment, '\n');
        while (true) {
            // The slashes, the mark behind them and a space.
            const line: ?[]const u8 = lines.next();
            const whole: []const u8 = trimStart(u8, line orelse "", " ");
            const said: []const u8 = if (whole.len > 4) whole[4..] else "";
            const is_command: bool = startsWith(u8, said, "    ");
            const is_new_paragraph: bool = said.len == 0 or is_command or startsWith(u8, said, "- ");
            if (is_new_paragraph and words.items.len > 0) {
                var paragraph: []const u8 = words.items;
                if (title.len == 0) {
                    const title_end: usize = endOfTitle(paragraph);
                    const lowered: []u8 = try std.ascii.allocLowerString(arena, paragraph[0..title_end]);
                    lowered[0] = std.ascii.toUpper(lowered[0]);
                    title = lowered;
                    const rest: []u8 = try arena.dupe(u8, trimStart(u8, paragraph[title_end..], ".:, "));
                    rest[0] = std.ascii.toUpper(rest[0]);
                    paragraph = rest;
                }
                const form: Form = if (startsWith(u8, paragraph, "- ")) .item else .sentences;
                try paragraphs.append(arena, .{ .words = try inkedWords(arena, paragraph), .form = form });
                words = .empty;
            }
            if (line == null) {
                return .{ .title = title, .paragraphs = paragraphs.items };
            }
            if (is_command) {
                // A few spaces behind the command, what it is for.
                const both: []const u8 = trimStart(u8, said, " ");
                const command_end: usize = indexOf(u8, both, "  ") orelse both.len;
                const command: Inked = try inked(arena, both[0..command_end], .called);
                try paragraphs.append(arena, .{ .words = command, .form = .command });
                const purpose: Inked = try inkedWords(arena, trimStart(u8, both[command_end..], " "));
                try paragraphs.append(arena, .{ .words = purpose, .form = .purpose });
                continue;
            }
            if (words.items.len > 0) {
                try words.append(arena, ' ');
            }
            try words.appendSlice(arena, trim(u8, said, " "));
        }
    }
};

/// What the page beside the list shows.
const Choice = union(enum) { introduction, finder: bugs.Finder, bug: usize };

/// Which builds have this finder.
fn buildsOf(finder: bugs.Finder) []const u8 {
    return switch (finder) {
        .heap => "debug",
        .zig, .lock, .vulkan => "debug and release",
        .address => "-Dsanitize=address",
        .thread => "-Dsanitize=thread",
        .nothing => "every build",
    };
}

/// What stands under a line of the code: what the builds make of it.
const Note = struct { line: usize, words: Inked };

/// The chosen thing, read from bugs.zig once and kept until another is chosen.
const Page = struct {
    story: Story,
    /// Of a bug: its code, the number of its first line, and what is noted under its marked lines.
    code: Inked = .{ .text = "", .inks = &.{} },
    first_line: usize = 0,
    notes: []const Note = &.{},

    fn read(arena: Allocator, choice: Choice) !Page {
        const bug: usize = switch (choice) {
            .introduction => return .{ .story = try .read(arena, bugs.all.introduction()) },
            .finder => |finder| return .{ .story = try .read(arena, bugs.all.commentOfFinder(finder)) },
            .bug => |index| index,
        };
        const name: []const u8 = bugs.all.names[bug];
        const passage: bugs.Passage = bugs.all.passageOf(name);
        const facts: bugs.Facts = bugs.all.factsOf(name).?;
        const last_right: usize = lastIndexOf(u8, passage.code, right_mark).?;
        const right_line: usize = passage.first_line + countScalar(u8, passage.code[0..last_right], '\n');
        const found: []const u8 = if (facts.found_by == .nothing) "silent" else facts.report;
        const ship: []const u8 = if (facts.is_ship_an_example) "ship, one time" else "ship";
        const notes = [_]Note{
            .{ .line = passage.bug_line, .words = try inkedSaying(arena, buildsOf(facts.found_by), found, .gold) },
            .{ .line = passage.bug_line, .words = try inkedSaying(arena, ship, facts.ship, .red) },
            .{ .line = right_line, .words = try inkedSaying(arena, "every build", facts.right, .green) },
        };
        return .{
            .story = try .read(arena, bugs.all.commentOfBug(name)),
            .code = try inkedCode(arena, passage.code),
            .first_line = passage.first_line,
            .notes = try arena.dupe(Note, &notes),
        };
    }
};

/// What the list says of a bug, read once at the start.
const Entry = struct { name: []const u8, title: []const u8, facts: bugs.Facts };

fn readEntries(arena: Allocator) ![]const Entry {
    const entries: []Entry = try arena.alloc(Entry, bugs.all.names.len);
    for (entries, bugs.all.names) |*entry, name| {
        const story: Story = try .read(arena, bugs.all.commentOfBug(name));
        entry.* = .{ .name = name, .title = story.title, .facts = bugs.all.factsOf(name).? };
    }
    return entries;
}

// ---- Running --------------------------------------------------------------------------------------------------------

/// One side of one bug, run by this program.
const Run = struct {
    /// Whoever sees `done` here may read the rest: the worker writes this last, and the window reads it first.
    progress: std.atomic.Value(Progress) = .init(.never),
    /// Whether the program was stopped, or ended with something to report.
    was_found: bool = false,
    said: []const u8 = "",
    report: []const u8 = "",

    const Progress = enum(u8) { never, waiting, running, done };

    fn isDone(self: *const Run) bool {
        return self.progress.load(.acquire) == .done;
    }
};

/// The report without what is the same in each: the engine's words at its start, the calls below the bug's own, and
/// the way to the folder of the sources.
fn readableReport(gpa: Allocator, report: []const u8) ![]const u8 {
    var kept: ArrayList(u8) = .empty;
    defer kept.deinit(gpa);
    var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, trim(u8, report, "\r\n"), '\n');
    var is_below_the_bug: bool = false;
    while (lines.next()) |line| {
        if (line.len == 0) {
            is_below_the_bug = false;
        } else if (indexOf(u8, line, "runPlanted") != null) {
            is_below_the_bug = true;
        }
        if (is_below_the_bug or startsWith(u8, line, "[zimr] ")) {
            continue;
        }
        // Up to `examples`, `src` or `tools`, a path says where this copy of zimr lies.
        const place: usize = indexOf(u8, line, ".zig:") orelse 0;
        const path_start: usize = if (lastIndexOfScalar(u8, line[0..place], ' ')) |space| space + 1 else 0;
        try kept.appendSlice(gpa, line[0..path_start]);
        const path: []const u8 = line[path_start..place];
        const cut: usize = for ([_][]const u8{ "examples", "src", "tools" }) |folder| {
            if (indexOf(u8, path, folder)) |folder_start| {
                break folder_start;
            }
        } else 0;
        try kept.appendSlice(gpa, line[path_start + cut ..]);
        try kept.append(gpa, '\n');
    }
    return gpa.dupe(u8, trim(u8, kept.items, "\n"));
}

/// The runs of all the bugs. A click marks one as waiting, and up to four workers take what waits.
const Runs = struct {
    const Sides = std.EnumArray(bugs.Side, Run);

    of: [bugs.all.names.len]Sides = @splat(.initFill(.{})),
    worker_count: std.atomic.Value(u32) = .init(0),

    const most_workers: u32 = 4;
    /// Shared with the workers, so it has to stand being used by several at once: the process heap does.
    const gpa: Allocator = z.host.heap;

    /// Called by the window.
    fn ask(self: *Runs, bug: usize, side: bugs.Side) void {
        const run: *Run = self.of[bug].getPtr(side);
        const progress: Run.Progress = run.progress.load(.acquire);
        if (progress == .waiting or progress == .running) {
            return;
        }
        gpa.free(run.said);
        gpa.free(run.report);
        run.said = "";
        run.report = "";
        run.was_found = false;
        run.progress.store(.waiting, .release);
    }

    fn countOf(self: *const Runs, progress: Run.Progress) u32 {
        var count: u32 = 0;
        for (&self.of) |*sides| {
            for (&sides.values) |*run| {
                count += @intFromBool(run.progress.load(.acquire) == progress);
            }
        }
        return count;
    }

    /// Called by the window at each frame: a worker ends when nothing waits, so new ones are started for what does.
    fn keepGoing(self: *Runs) void {
        var waiting: u32 = self.countOf(.waiting);
        const io: Io = z.native_os.servicesIo();
        while (waiting > 0 and self.worker_count.load(.acquire) < most_workers) : (waiting -= 1) {
            _ = self.worker_count.fetchAdd(1, .acq_rel);
            const worker: std.Thread = std.Thread.spawn(.{}, work, .{ self, io }) catch {
                _ = self.worker_count.fetchSub(1, .acq_rel);
                return;
            };
            worker.detach();
        }
    }

    /// A worker: takes one run after the other until none waits.
    fn work(self: *Runs, io: Io) void {
        defer _ = self.worker_count.fetchSub(1, .acq_rel);
        for (&self.of, bugs.all.names) |*sides, name| {
            for (&sides.values, std.enums.values(bugs.Side)) |*run, side| {
                if (run.progress.cmpxchgStrong(.waiting, .running, .acq_rel, .acquire) == null) {
                    start(io, name, side, run) catch |failure| {
                        run.report = allocPrint(gpa, "it could not be started: {t}", .{failure}) catch "";
                    };
                    run.progress.store(.done, .release);
                }
            }
        }
    }

    fn start(
        io: Io,
        name: []const u8,
        side: bugs.Side,
        out_run: *Run,
    ) !void {
        const own_path: [:0]u8 = try std.process.executablePathAlloc(io, gpa);
        defer gpa.free(own_path);
        const result: std.process.RunResult = try std.process.run(gpa, io, .{
            .argv = &.{ own_path, "plant", name, @tagName(side) },
            .timeout = .{ .duration = .{ .raw = .fromSeconds(60), .clock = .awake } },
        });
        defer gpa.free(result.stdout);
        defer gpa.free(result.stderr);
        out_run.was_found = !std.meta.eql(result.term, .{ .exited = 0 });
        out_run.said = try gpa.dupe(u8, trim(u8, result.stdout, "\r\n"));
        out_run.report = try readableReport(gpa, result.stderr);
    }
};

// ---- The window -----------------------------------------------------------------------------------------------------

const State = struct {
    font: z.Font,
    ui_host: z.UiHost,
    entries: []const Entry,
    choice: Choice = .{ .bug = 0 },
    page: Page,
    /// Holds what `page` points at. Given back when another thing is chosen, and `page` is read anew right after.
    page_arena: z.FrameArena,
    /// On a narrow screen there is room for one of the two: the list, or the page of what was chosen in it.
    is_list_open: bool = true,
    has_new_page: bool = false,
    /// For so many frames more the page scrolls to the wrong line.
    frames_to_the_bug: u8 = 0,
    has_console: bool = false,
    runs: Runs = .{},

    fn choose(s: *State, choice: Choice) void {
        s.choice = choice;
        s.is_list_open = false;
        s.has_new_page = true;
        s.has_console = false;
        _ = s.page_arena.reset(.retain_capacity);
        s.page = Page.read(s.page_arena.allocator(), choice) catch @panic("out of memory");
    }
};

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 30);
    // The list's words stay for the program's whole life.
    const entries: []const Entry = try readEntries(gpa);
    s.* = .{
        .font = font,
        .ui_host = z.UiHost.init(gpa, font),
        .entries = entries,
        .page = undefined,
        .page_arena = z.FrameArena.init(gpa, z.FrameArena.usual_ceiling, "the page of a bug"),
    };
    s.choose(s.choice);
    s.is_list_open = true;
}

/// A row of the list.
const Row = struct {
    id: []const u8,
    words: []const u8,
    ink: Ink,
    /// How far in the words begin.
    indent: f32,
    /// What stands at the right end.
    mark: []const u8 = "",
    mark_ink: Ink = .quiet,
    is_chosen: bool,
};

/// Draws a row, and returns whether it was clicked.
fn drawRow(
    u: Ui,
    pen: *const Pen,
    height: f32,
    row: Row,
) bool {
    const at: Vec2 = u.getCursorScreenPos();
    const width: f32 = u.getContentRegionAvail()[0];
    const is_clicked: bool = u.invisibleButton(row.id, .{ width, height });
    const is_hovered: bool = u.isItemHovered(.{});
    if (row.is_chosen or is_hovered) {
        const color: Color = if (row.is_chosen) chosen_color else hovered_color;
        pen.into.rect(.{ .x = at[0], .y = at[1], .width = width, .height = height }, .{ .color = color });
    }
    const y: f32 = at[1] + (height - pen.size) / 2.0;
    const mark_width: f32 = pen.letter_width * _f32(row.mark.len + 1);
    const room: usize = pen.columnsIn(width - row.indent - mark_width) - 1;
    const is_cut: bool = row.words.len > room;
    const words: []const u8 = if (is_cut) row.words[0 .. room - 2] else row.words;
    const cut_mark: []const u8 = if (is_cut) ".." else "";
    const words_x: f32 = at[0] + row.indent;
    const pieces = [_]struct { x: f32, text: []const u8, ink: Ink }{
        .{ .x = words_x, .text = words, .ink = row.ink },
        .{ .x = words_x + pen.letter_width * _f32(words.len), .text = cut_mark, .ink = .quiet },
        .{ .x = at[0] + width - mark_width, .text = row.mark, .ink = row.mark_ink },
    };
    for (pieces) |piece| {
        pen.into.text(.{ piece.x, y }, piece.text, .{
            .size = pen.size,
            .color = piece.ink.color(),
            .font = pen.font,
            .spacing = 0,
        });
    }
    return is_clicked;
}

/// What became of a bug in this build, for the end of its row.
const Mark = struct { words: []const u8, ink: Ink };

fn markOf(s: *const State, bug: usize) Mark {
    const run: *const Run = s.runs.of[bug].getPtrConst(.wrong);
    return switch (run.progress.load(.acquire)) {
        .never => .{ .words = "", .ink = .quiet },
        .waiting, .running => .{ .words = "...", .ink = .quiet },
        .done => if (run.was_found) .{ .words = "found", .ink = .green } else .{ .words = "unnoticed", .ink = .red },
    };
}

fn finderName(finder: bugs.Finder) []const u8 {
    return switch (finder) {
        .heap => "zimr's checked heap",
        .zig => "Zig's own checks",
        .lock => "The lock of a list",
        .address => "The address sanitizer",
        .thread => "The thread sanitizer",
        .vulkan => "Vulkan's validation layer",
        .nothing => "Nothing finds these",
    };
}

fn drawList(
    u: Ui,
    s: *State,
    size: Vec2,
    is_narrow: bool,
) void {
    if (!u.beginChild("the bugs", size, .{ .always_use_window_padding = true })) {
        return;
    }
    defer u.endChild();
    u.pushStyle("item_spacing", Vec2{ 0, 0 });
    defer u.popStyle();
    const font_size: f32 = @round(u.style().font_size * if (is_narrow) @as(f32, 1.0) else 0.9);
    const pen: Pen = .take(u, font_size);
    // A finger needs more room than the point of a mouse.
    const height: f32 = @round(font_size * if (is_narrow) @as(f32, 2.5) else 1.6);
    if (drawRow(u, &pen, height, .{
        .id = "introduction",
        .words = "How this works",
        .ink = .plain,
        .indent = font_size * 0.4,
        .is_chosen = s.choice == .introduction,
    })) {
        s.choose(.introduction);
    }
    for (std.enums.values(bugs.Finder)) |finder| {
        u.dummy(.{ 1, font_size * 0.5 });
        var count: usize = 0;
        for (s.entries) |*entry| {
            count += @intFromBool(entry.facts.found_by == finder);
        }
        var count_buffer: [16]u8 = undefined;
        const is_finder: bool = switch (s.choice) {
            .finder => |chosen| chosen == finder,
            else => false,
        };
        if (drawRow(u, &pen, height, .{
            .id = @tagName(finder),
            .words = finderName(finder),
            .ink = .gold,
            .indent = font_size * 0.4,
            .mark = bufPrint(&count_buffer, "{d}", .{count}) catch "",
            .is_chosen = is_finder,
        })) {
            s.choose(.{ .finder = finder });
        }
        for (s.entries, 0..) |*entry, index| {
            if (entry.facts.found_by != finder) {
                continue;
            }
            const mark: Mark = markOf(s, index);
            const is_chosen: bool = switch (s.choice) {
                .bug => |chosen| chosen == index,
                else => false,
            };
            if (drawRow(u, &pen, height, .{
                .id = entry.name,
                .words = entry.title,
                .ink = .plain,
                .indent = font_size * 1.4,
                .mark = mark.words,
                .mark_ink = mark.ink,
                .is_chosen = is_chosen,
            })) {
                s.choose(.{ .bug = index });
            }
        }
    }
}

/// The band under a line of code that is marked, and a bar at its left.
fn drawMark(pen: *const Pen, line: []const u8, band: Rectangle) void {
    const is_bug: bool = indexOf(u8, line, bug_mark) != null;
    if (!is_bug and indexOf(u8, line, right_mark) == null) {
        return;
    }
    pen.into.rect(band, .{ .color = if (is_bug) bug_band_color else right_band_color });
    const ink: Ink = if (is_bug) .red else .green;
    pen.into.rect(.{ .x = band.x, .y = band.y, .width = 3, .height = band.height }, .{ .color = ink.color() });
}

/// The lines of a bug on a darker ground: the wrong one in red, the right one in green, each with a bar at its left and
/// what the builds make of it below. Returns where on the screen the wrong one is.
fn drawCode(u: Ui, pen: *const Pen, page: *const Page) f32 {
    const at: Vec2 = u.getCursorScreenPos();
    const width: f32 = u.getContentRegionAvail()[0];
    const margin: f32 = pen.size * 0.6;
    // Four digits and a space, where there is room for them.
    const has_numbers: bool = pen.columnsIn(width) > 70;
    const code_x: f32 = at[0] + margin + if (has_numbers) pen.letter_width * 5.0 else 0;
    const columns: usize = pen.columnsIn(at[0] + width - margin - code_x);
    // The ground lies under the lines, and how high it is they only tell once they are laid out: so once to measure,
    // and once to draw.
    var ground_height: f32 = 0;
    var bug_y: f32 = at[1];
    for ([_]bool{ false, true }) |is_drawing| {
        if (is_drawing) {
            const ground: Rectangle = .{ .x = at[0], .y = at[1], .width = width, .height = ground_height };
            pen.into.rect(ground, .{ .color = code_color });
        }
        var y: f32 = at[1] + margin;
        var start: usize = 0;
        var number: usize = page.first_line;
        while (start < page.code.text.len) : (number += 1) {
            const end: usize = indexOfPos(u8, page.code.text, start, "\n") orelse page.code.text.len;
            const line: Inked = page.code.part(start, end);
            start = end + 1;
            const place: Pen.Place = .{ .at = .{ code_x, y }, .columns = columns, .hanging = 4 };
            var height: f32 = pen.flow(place, line, .measure);
            const indent: usize = line.text.len - trimStart(u8, line.text, " ").len;
            var note_place: Pen.Place = .{
                .at = .{ code_x + pen.letter_width * _f32(indent), y + height },
                .columns = @max(8, columns -| indent),
                .hanging = 2,
            };
            for (page.notes) |note| {
                if (note.line == number) {
                    height += pen.flow(note_place, note.words, .measure);
                }
            }
            if (indexOf(u8, line.text, bug_mark) != null) {
                bug_y = y;
            }
            if (is_drawing) {
                drawMark(pen, line.text, .{ .x = at[0], .y = y, .width = width, .height = height });
                if (has_numbers) {
                    var buffer: [8]u8 = undefined;
                    const digits: []const u8 = bufPrint(&buffer, "{d:>4}", .{number}) catch "";
                    const inks: [8]Ink = @splat(.quiet);
                    pen.write(.{ at[0] + margin, y }, .{ .text = digits, .inks = inks[0..digits.len] });
                }
                _ = pen.flow(place, line, .write);
                for (page.notes) |note| {
                    if (note.line == number) {
                        note_place.at[1] += pen.flow(note_place, note.words, .write);
                    }
                }
            }
            y += height;
        }
        ground_height = y + margin - at[1];
    }
    u.dummy(.{ width, ground_height });
    return bug_y;
}

/// Writes a line that is in one ink all along; what is past the 2,048th letter is left out.
fn writeLine(
    u: Ui,
    pen: *const Pen,
    line: []const u8,
    ink: Ink,
) void {
    var inks: [2048]Ink = undefined;
    const words: []const u8 = line[0..@min(line.len, inks.len)];
    @memset(inks[0..words.len], ink);
    writeText(u, pen, .{ .text = words, .inks = inks[0..words.len] }, .{ .hanging = 4 });
}

/// The lines of a report: the one with the words `mistake`, or with the thread sanitizer's own for it, in gold, and the
/// places in bugs.zig, with the line of code below each, brighter than those of std and of the engine.
fn writeReport(
    u: Ui,
    pen: *const Pen,
    report: []const u8,
    mistake: []const u8,
) void {
    if (report.len == 0) {
        return;
    }
    var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, report, '\n');
    var is_place: bool = false;
    var is_of_the_bug: bool = false;
    while (lines.next()) |line| {
        const is_code: bool = is_place;
        is_place = indexOf(u8, line, ".zig:") != null;
        if (is_place) {
            is_of_the_bug = indexOf(u8, line, "bugs.zig:") != null;
        }
        const names_the_mistake: bool = (mistake.len > 0 and indexOf(u8, line, mistake) != null) or
            startsWith(u8, line, "WARNING: ThreadSanitizer:");
        const is_caret: bool = eql(u8, trimStart(u8, line, " "), "^");
        const ink: Ink = if (names_the_mistake)
            .gold
        else if (is_place)
            (if (is_of_the_bug) .called else .quiet)
        else if (is_code)
            (if (is_of_the_bug) .red else .quiet)
        else if (is_caret)
            .quiet
        else
            .plain;
        writeLine(u, pen, line, ink);
    }
}

/// Below the page: the buttons that run the bug, and what this build made of it.
fn drawConsole(
    u: Ui,
    s: *State,
    size: Vec2,
    bug: usize,
) void {
    if (!u.beginChild("the console", size, .{ .always_use_window_padding = true })) {
        return;
    }
    defer u.endChild();
    const pen: Pen = .take(u, u.style().font_size);
    if (u.button("Run the bug", .{})) {
        s.runs.ask(bug, .wrong);
    }
    u.sameLine(.{});
    if (u.button("Run it written right", .{})) {
        s.runs.ask(bug, .right);
    }
    if (pen.columnsIn(size[0]) > 90) {
        u.sameLine(.{});
        u.alignTextToFramePadding();
        u.textDisabled("in a terminal: planted_bugs plant {s}", .{s.entries[bug].name});
    }
    u.pushStyle("item_spacing", Vec2{ 0, 0 });
    defer u.popStyle();
    const facts: *const bugs.Facts = &s.entries[bug].facts;
    const right: *const Run = s.runs.of[bug].getPtrConst(.right);
    if (right.isDone()) {
        writeLine(u, &pen, if (right.was_found) "Written right, and yet found:" else "Written right, it says:", .quiet);
        writeLine(u, &pen, right.said, .green);
        writeReport(u, &pen, right.report, "");
        u.dummy(.{ 1, pen.size * 0.5 });
    }
    const wrong: *const Run = s.runs.of[bug].getPtrConst(.wrong);
    if (!wrong.isDone()) {
        return;
    }
    if (wrong.was_found) {
        writeLine(u, &pen, "This " ++ build_name ++ " build found it:", .quiet);
        writeReport(u, &pen, wrong.report, facts.report);
        return;
    }
    writeLine(u, &pen, "This " ++ build_name ++ " build noticed nothing. The bug ran on and says:", .quiet);
    writeLine(u, &pen, wrong.said, .red);
    writeReport(u, &pen, wrong.report, "");
    // Every build but ship turns the validation layer on, where there is one.
    const lacks_the_layer: bool = facts.found_by == .vulkan and !eql(u8, build_name, "ship");
    if (lacks_the_layer) {
        writeLine(u, &pen, "Vulkan's validation layer, which finds it, is not installed on this machine.", .gold);
    } else if (facts.found_by != .nothing) {
        writeLine(u, &pen, "Builds that find it:", .quiet);
        writeLine(u, &pen, buildsOf(facts.found_by), .gold);
    }
}

fn drawPage(
    u: Ui,
    s: *State,
    size: Vec2,
    is_narrow: bool,
) void {
    if (!u.beginChild("the page", size, .{ .always_use_window_padding = true })) {
        return;
    }
    defer u.endChild();
    if (s.has_new_page) {
        u.setScrollY(0);
        s.has_new_page = false;
    }
    const font_size: f32 = u.style().font_size;
    const pen: Pen = .take(u, font_size);
    if (is_narrow and u.button("< all bugs", .{})) {
        s.is_list_open = true;
    }
    const page: *const Page = &s.page;
    const title_pen: Pen = .take(u, @round(font_size * 1.4));
    var title_inks: [96]Ink = @splat(.plain);
    const title: Inked = .{ .text = page.story.title, .inks = title_inks[0..page.story.title.len] };
    writeText(u, &title_pen, title, .{});
    var form_before: Story.Form = .sentences;
    for (page.story.paragraphs) |paragraph| {
        if (paragraph.form == .sentences and form_before != .sentences) {
            u.dummy(.{ 1, font_size * 0.3 });
        }
        form_before = paragraph.form;
        writeText(u, &pen, paragraph.words, switch (paragraph.form) {
            .sentences => .{ .space_below = font_size * 0.3 },
            .item => .{ .hanging = 2 },
            .command => .{ .left = pen.letter_width * 2.0 },
            .purpose => .{ .left = pen.letter_width * 6.0 },
        });
    }
    if (s.choice != .bug) {
        return;
    }
    const bug_y: f32 = drawCode(u, &pen, page);
    // The page has become smaller for the console below it. How far it can be scrolled now, it only knows after a
    // frame at its new size.
    if (s.frames_to_the_bug > 0) {
        s.frames_to_the_bug -= 1;
        u.setScrollY(u.getScrollY() + bug_y - (pen.top + size[1] * 0.45));
    }
}

/// The page, and the console below it: a row of buttons, until there is something to read in it.
fn drawChoice(
    u: Ui,
    s: *State,
    size: Vec2,
    is_narrow: bool,
) void {
    const bug: usize = switch (s.choice) {
        .bug => |index| index,
        .introduction, .finder => {
            drawPage(u, s, size, is_narrow);
            return;
        },
    };
    if (comptime !can_run) {
        drawPage(u, s, size, is_narrow);
        return;
    }
    if (!u.beginChild("the choice", size, .{})) {
        return;
    }
    defer u.endChild();
    const sides: *const Runs.Sides = &s.runs.of[bug];
    const has_words: bool = sides.getPtrConst(.wrong).isDone() or sides.getPtrConst(.right).isDone();
    if (has_words and !s.has_console) {
        s.frames_to_the_bug = 3;
    }
    s.has_console = has_words;
    const style: *const z.ui.Style = u.style();
    const row_height: f32 = style.font_size + 2.0 * (style.frame_padding[1] + style.window_padding[1]);
    const console_height: f32 = if (has_words) @round(size[1] * 0.42) else row_height;
    drawPage(u, s, .{ size[0], size[1] - console_height - style.item_spacing[1] }, is_narrow);
    drawConsole(u, s, .{ size[0], console_height }, bug);
}

/// The line above both: what this is, and how the bugs fared in this build.
fn drawHead(u: Ui, s: *State, is_narrow: bool) void {
    var findable: usize = 0;
    for (s.entries) |*entry| {
        findable += @intFromBool(entry.facts.found_by != .nothing);
    }
    if (comptime !can_run) {
        u.textWrapped("{d} bugs that a ship build lets pass. A debug build or a sanitizer finds {d} of them. " ++
            "The native program also runs them.", .{ s.entries.len, findable });
        return;
    }
    if (u.button("Run all", .{})) {
        for (0..s.entries.len) |bug| {
            s.runs.ask(bug, .wrong);
        }
    }
    u.sameLine(.{});
    u.alignTextToFramePadding();
    var found: usize = 0;
    var done: usize = 0;
    for (0..s.entries.len) |bug| {
        const run: *const Run = s.runs.of[bug].getPtrConst(.wrong);
        if (run.isDone()) {
            done += 1;
            found += @intFromBool(run.was_found);
        }
    }
    if (done > 0) {
        u.text("this " ++ build_name ++ " build: {d} found, {d} unnoticed", .{ found, done - found });
    } else if (is_narrow) {
        u.text("{d} planted bugs", .{s.entries.len});
    } else {
        u.text("{d} bugs that a ship build lets pass. A debug build or a sanitizer finds {d} of them. " ++
            "This is a " ++ build_name ++ " build.", .{ s.entries.len, findable });
    }
}

/// The arrow keys go through the bugs, and Enter runs the one at hand.
fn readKeys(f: *z.Frame, s: *State) void {
    const bug: usize = switch (s.choice) {
        .bug => |index| index,
        .introduction, .finder => return,
    };
    if (z.isKeyPressed(f.input, .down) and bug + 1 < s.entries.len) {
        s.choose(.{ .bug = bug + 1 });
    }
    if (z.isKeyPressed(f.input, .up) and bug > 0) {
        s.choose(.{ .bug = bug - 1 });
    }
    if (can_run and z.isKeyPressed(f.input, .enter)) {
        s.runs.ask(bug, .wrong);
    }
}

fn update(f: *z.Frame, s: *State) void {
    z.beginDrawing(f.gl);
    defer z.endDrawing(f.gl);
    z.clearViewport(f, window_color);
    readKeys(f, s);
    if (comptime can_run) {
        s.runs.keepGoing();
    }
    const u: Ui = s.ui_host.begin(f);
    defer s.ui_host.render(f);
    const width: f32 = f.window.widthf();
    const height: f32 = f.window.heightf();
    const is_narrow: bool = Ui.isNarrow(width);
    const style: *z.ui.Style = u.style();
    style.font_size = @round(clamp(width / 80.0, 13.0, 17.0));
    style.window_padding = if (is_narrow) .{ 5, 5 } else .{ 10, 10 };
    style.window_bg = window_color;
    style.font = &s.font;
    u.setNextWindowPos(.{ 0, 0 }, .{});
    u.setNextWindowSize(.{ width, height }, .{});
    const flags: z.ui.WindowFlags = .{
        .no_move = true,
        .no_resize = true,
        .no_title_bar = true,
        .no_scrollbar = true,
    };
    const window: z.ui.WindowHandle = u.window("planted bugs", .{ .flags = flags }) orelse return;
    defer window.close();
    if (!is_narrow or s.is_list_open) {
        drawHead(u, s, is_narrow);
    }
    const room: Vec2 = u.getContentRegionAvail();
    if (is_narrow) {
        if (s.is_list_open) {
            drawList(u, s, room, true);
        } else {
            drawChoice(u, s, room, true);
        }
        return;
    }
    const list_width: f32 = style.font_size * 25.0;
    drawList(u, s, .{ list_width, room[1] }, false);
    u.sameLine(.{});
    drawChoice(u, s, .{ room[0] - list_width - style.item_spacing[0], room[1] }, false);
}

fn openWindow() !void {
    try zimr_app.run(.{
        .window = .{ .title = "zimr - planted bugs", .width = 1360, .height = 860, .scale_mode = .responsive },
    }, State, initState, update);
    zimr_app.runNative();
}

/// Without words on the command line the window; with `plant <name>` the one bug, and `right` behind it its right side.
fn runNatively(init: std.process.Init) !u8 {
    const words: []const [:0]const u8 = try init.minimal.args.toSlice(init.arena.allocator());
    if (words.len < 3 or !eql(u8, words[1], "plant")) {
        try openWindow();
        return 0;
    }
    const side: bugs.Side = if (words.len > 3 and eql(u8, words[3], "right")) .right else .wrong;
    return bugs.all.plant(true, init.io, words[2], side);
}

pub const main = if (can_run) runNatively else openWindow;
