//! THE GAMEPAD TABLE'S GENERATOR - writes `src/gamepad_table.zig` from the tables that SDL and its community keep.
//!
//! A gamepad that zimr has no driver of its own for says "button 3" and "axis 2", and nothing about where those are.
//! SDL keeps a table of that, one line of text for each gamepad and system:
//!
//!     03000000790000000600000000000000,Generic USB Gamepad,a:b2,b:b1,back:b8,dpup:h0.1,leftx:a0,platform:Windows,
//!
//! The first field names the gamepad: its bus, vendor, product and version, as 16 bytes. Then come its name, and for
//! each place of a gamepad what the system reports there: `b2` a button, `h0.1` a direction of a hat (the d-pad), `a0`
//! an axis, `+a0` and `-a0` its halves, `a0~` the axis turned over. This tool reads such lines, takes the first line
//! of each gamepad, gives every different layout a number, and writes the numbers down in the least space:
//!
//!     read      the lines, and from which system each is
//!     encode    a layout becomes one byte for each of its places (`places`), a source of each byte (`encodeSource`)
//!     render    layouts and gamepads become Zig, one line each
//!
//! It reads three more facts: SDL's list of which gamepad is of which make, for the names of the buttons; from the hint
//! at a line's end, which gamepads carry Nintendo's letters; and SDL's lists of the keyboards, mice and tablets that
//! call themselves gamepads.
//!
//! Run it with `zig build gamepad-table-gen -Dsdl-joystick=<folder> -Dgamepad-tables=<gamecontrollerdb.txt>`: the first
//! is `src/joystick` in the sources of SDL 3, the second the community's SDL_GameControllerDB (more than one, with
//! commas between). Where two tables know a gamepad, SDL's is believed, then the one named first. The build itself
//! never needs it.

const std = @import("std");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Io = std.Io;
const allocPrint = std.fmt.allocPrint;
const eql = std.mem.eql;
const indexOf = std.mem.indexOf;
const indexOfScalar = std.mem.indexOfScalar;
const join = std.mem.join;
const parseInt = std.fmt.parseInt;
const splitScalar = std.mem.splitScalar;
const sortSlice = std.mem.sort;
const startsWith = std.mem.startsWith;
const trim = std.mem.trim;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const ArenaAllocator = std.heap.ArenaAllocator;
const testing_allocator = std.testing.allocator;

const GenerateError = error{ MalformedLine, MalformedOutput, OutOfMemory };

/// The systems whose numbering differs, so that each has a table of its own. A page's browser hands on what its system
/// says, so a page needs all three.
const System = enum { windows, mac, linux };

/// A gamepad's places, in the order of a layout's bytes, by SDL's names: the buttons in the contract's order
/// (`contract.GamepadButton`), then each stick's axes as two halves, so that one source is one number from 0 to 1
/// everywhere. A line may give an axis as a whole (`leftx:a0`) or by its halves (`-leftx:h0.8,+leftx:h0.2`).
const places = [_][]const u8{
    "a",           "b",            "x",      "y",       "leftshoulder", "rightshoulder",
    "lefttrigger", "righttrigger", "back",   "start",   "leftstick",    "rightstick",
    "dpup",        "dpdown",       "dpleft", "dpright", "guide",        "-leftx",
    "+leftx",      "-lefty",       "+lefty", "-rightx", "+rightx",      "-righty",
    "+righty",
};

/// The byte of a place that the gamepad does not have.
const nothing: u8 = 0xff;

const Layout = [places.len]u8;

/// One gamepad's line, read.
const Pad = struct {
    system: System,
    bus: u16,
    vendor: u16,
    product: u16,
    version: u16,
    /// The checksum of the gamepad's name (`crc:` in a line), for the few that share their numbers with another; 0
    /// where the numbers are enough.
    name_crc: u16,
    has_nintendo_letters: bool,
    layout: Layout,
    name: []const u8,

    /// Whether two lines are about the same gamepad on the same system.
    fn isSamePad(pad: Pad, other: Pad) bool {
        const same_numbers: bool = pad.vendor == other.vendor and pad.product == other.product;
        const same_version: bool = pad.version == other.version and pad.bus == other.bus;
        return same_numbers and same_version and pad.name_crc == other.name_crc and pad.system == other.system;
    }

    /// Its place among the others: by its maker's numbers first, then as the system tells namesakes apart.
    fn rank(pad: Pad) u72 {
        const makers_numbers: u32 = (@as(u32, pad.vendor) << 16) | pad.product;
        const rest: u40 = (@as(u40, pad.bus) << 32) | (@as(u40, pad.version) << 16) | pad.name_crc;
        return (@as(u72, makers_numbers) << 40) | rest;
    }

    fn isBefore(_: void, pad: Pad, other: Pad) bool {
        return pad.rank() < other.rank();
    }
};

/// What is printed on a gamepad's buttons, by SDL's list of makes: `contract.GamepadKind`'s names.
const Make = struct { vendor: u16, product: u16, kind: []const u8 };

// ===== Encoding a source =====

/// Which half of an axis a place reads.
const Half = enum { whole, plus, minus };

/// The byte of a source: 0x00 to 0x7f a button; 0x80 to 0x9f a whole axis, -1 being 0 and 1 being 1, as a trigger
/// reads it; 0xa0 to 0xaf the same turned over; 0xb0 to 0xbf an axis's upper half and 0xc0 to 0xcf its lower half; 0xd0
/// to 0xdf a hat's direction, four to each hat: up, right, down, left. Null for a source out of these ranges.
fn encodeSource(text: []const u8, wanted_half: Half) ?u8 {
    var rest: []const u8 = text;
    var half: Half = wanted_half;
    if (rest.len > 0 and (rest[0] == '+' or rest[0] == '-')) {
        half = if (rest[0] == '+') .plus else .minus;
        rest = rest[1..];
    }
    const is_turned_over: bool = rest.len > 0 and rest[rest.len - 1] == '~';
    if (is_turned_over) {
        rest = rest[0 .. rest.len - 1];
    }
    if (rest.len < 2) {
        return null;
    }
    const number_text: []const u8 = rest[1..];
    switch (rest[0]) {
        'b' => {
            const button: u8 = parseInt(u8, number_text, 10) catch return null;
            return if (button < 0x80) button else null;
        },
        'h' => {
            const dot: usize = indexOfScalar(u8, number_text, '.') orelse return null;
            const hat: u8 = parseInt(u8, number_text[0..dot], 10) catch return null;
            const direction_bit: u8 = parseInt(u8, number_text[dot + 1 ..], 10) catch return null;
            const is_one_direction: bool = direction_bit <= 8 and @popCount(direction_bit) == 1;
            if (hat > 3 or !is_one_direction) {
                return null;
            }
            return 0xd0 + hat * 4 + @ctz(direction_bit);
        },
        'a' => {
            const axis: u8 = parseInt(u8, number_text, 10) catch return null;
            const range: u8 = if (half == .whole and !is_turned_over) 32 else 16;
            if (axis >= range) {
                return null;
            }
            return switch (half) {
                .whole => if (is_turned_over) 0xa0 + axis else 0x80 + axis,
                .plus => if (is_turned_over) 0xc0 + axis else 0xb0 + axis,
                .minus => if (is_turned_over) 0xb0 + axis else 0xc0 + axis,
            };
        },
        else => return null,
    }
}

fn placeIndex(name: []const u8) ?usize {
    for (places, 0..) |place, index| {
        if (eql(u8, place, name)) {
            return index;
        }
    }
    return null;
}

/// Writes one `place:source` of a line into the layout. A stick's axis given as a whole fills both its halves; places
/// that zimr does not have (paddles, a share button) are passed over.
fn setPlace(layout: *Layout, place: []const u8, source: []const u8) void {
    const stick_axes = [_][]const u8{ "leftx", "lefty", "rightx", "righty" };
    for (stick_axes, 0..) |stick_axis, axis_index| {
        if (eql(u8, place, stick_axis)) {
            const first_half: usize = 17 + axis_index * 2;
            layout[first_half] = encodeSource(source, .minus) orelse nothing;
            layout[first_half + 1] = encodeSource(source, .plus) orelse nothing;
            return;
        }
    }
    const index: usize = placeIndex(place) orelse return;
    const is_unset: bool = layout[index] == nothing;
    if (is_unset) {
        layout[index] = encodeSource(source, .whole) orelse nothing;
    }
}

// ===== Reading the tables =====

fn readWord(guid: []const u8, byte_index: usize) GenerateError!u16 {
    const low: u8 = parseInt(u8, guid[byte_index * 2 ..][0..2], 16) catch return GenerateError.MalformedLine;
    const high: u8 = parseInt(u8, guid[byte_index * 2 + 2 ..][0..2], 16) catch return GenerateError.MalformedLine;
    return (@as(u16, high) << 8) | low;
}

/// Whether `text` begins with a gamepad's 32 hexadecimal digits and a comma.
fn beginsWithGuid(text: []const u8) bool {
    if (text.len < 33 or text[32] != ',') {
        return false;
    }
    for (text[0..32]) |character| {
        if (!std.ascii.isHex(character)) {
            return false;
        }
    }
    return true;
}

fn systemNamed(platform: []const u8) ?System {
    if (eql(u8, platform, "Windows")) {
        return .windows;
    }
    if (eql(u8, platform, "Mac OS X")) {
        return .mac;
    }
    return if (eql(u8, platform, "Linux")) .linux else null;
}

/// The system of a section of SDL's own table, from the `#if` line that opens it; null for a system zimr has none of.
fn systemOfSection(line: []const u8) ?System {
    if (indexOf(u8, line, "SDL_JOYSTICK_DINPUT") != null) {
        return .windows;
    }
    if (indexOf(u8, line, "SDL_PLATFORM_MACOS") != null) {
        return .mac;
    }
    return if (indexOf(u8, line, "SDL_JOYSTICK_LINUX") != null) .linux else null;
}

/// One gamepad's line, or null for one that zimr has no use for: of another system, or a gamepad that is named by the
/// letters of its name instead of its numbers.
fn readPad(line: []const u8, section: ?System) GenerateError!?Pad {
    const guid: []const u8 = line[0..32];
    const zeros_stand_between: bool = eql(u8, guid[12..16], "0000") and eql(u8, guid[20..24], "0000");
    if (!zeros_stand_between or !eql(u8, guid[2..8], "000000")) {
        return null;
    }
    var fields = splitScalar(u8, line[33..], ',');
    var pad: Pad = .{
        .system = section orelse .windows,
        .bus = try readWord(guid, 0),
        .vendor = try readWord(guid, 4),
        .product = try readWord(guid, 8),
        .version = try readWord(guid, 12),
        .name_crc = 0,
        .has_nintendo_letters = false,
        .layout = @splat(nothing),
        .name = fields.first(),
    };
    var system: ?System = section;
    while (fields.next()) |field| {
        const colon: usize = indexOfScalar(u8, field, ':') orelse continue;
        const key: []const u8 = field[0..colon];
        const value: []const u8 = field[colon + 1 ..];
        if (eql(u8, key, "platform")) {
            system = systemNamed(value);
        } else if (eql(u8, key, "crc")) {
            pad.name_crc = parseInt(u16, value, 16) catch return GenerateError.MalformedLine;
        } else if (eql(u8, key, "hint")) {
            // SDL says a line twice where the letters are Nintendo's: by the place of a button, and by its letter. The
            // first is the one with the `!`, "not by the letters".
            const is_by_letter: bool = startsWith(u8, value, "SDL_GAMECONTROLLER_USE_BUTTON_LABELS");
            if (is_by_letter) {
                return null;
            }
            pad.has_nintendo_letters = startsWith(u8, value, "!SDL_GAMECONTROLLER_USE_BUTTON_LABELS");
        } else {
            setPlace(&pad.layout, key, value);
        }
    }
    pad.system = system orelse return null;
    if (pad.vendor == 0) {
        return null;
    }
    return pad;
}

/// Adds the gamepads of one table that no table before it knew.
fn readTable(
    arena: Allocator,
    pads: *ArrayList(Pad),
    text: []const u8,
) GenerateError!void {
    var section: ?System = null;
    var lines = splitScalar(u8, text, '\n');
    lines: while (lines.next()) |raw_line| {
        const line: []const u8 = trim(u8, raw_line, " \t\r\"");
        if (startsWith(u8, line, "#if")) {
            section = systemOfSection(line);
            continue;
        }
        if (!beginsWithGuid(line)) {
            continue;
        }
        const pad: Pad = try readPad(line, section) orelse continue;
        for (pads.items) |known| {
            if (known.isSamePad(pad)) {
                continue :lines;
            }
        }
        try pads.append(arena, pad);
    }
}

/// The kind of gamepad (`contract.GamepadKind`) for a type of SDL's list, or null where its buttons carry the usual
/// letters or the list is not sure.
fn kindOfMake(make: []const u8) ?[]const u8 {
    const names = [_]struct { make: []const u8, kind: []const u8 }{
        .{ .make = "XBox360Controller", .kind = "xbox_360" },
        .{ .make = "XBoxOneController", .kind = "xbox_one" },
        .{ .make = "PS3Controller", .kind = "playstation_3" },
        .{ .make = "PS4Controller", .kind = "playstation_4" },
        .{ .make = "XInputPS4Controller", .kind = "playstation_4" },
        .{ .make = "PS5Controller", .kind = "playstation_5" },
        .{ .make = "SwitchProController", .kind = "switch_pro" },
        .{ .make = "SwitchInputOnlyController", .kind = "switch_pro" },
        .{ .make = "XInputSwitchController", .kind = "switch_pro" },
        .{ .make = "SwitchJoyConPair", .kind = "joycon_pair" },
        .{ .make = "SwitchJoyConLeft", .kind = "joycon_left" },
        .{ .make = "SwitchJoyConRight", .kind = "joycon_right" },
    };
    for (names) |name| {
        if (eql(u8, name.make, make)) {
            return name.kind;
        }
    }
    return null;
}

/// Reads SDL's list of makes, lines such as `{ MAKE_CONTROLLER_ID( 0x054c, 0x0268 ), k_eControllerType_PS3Controller,
/// NULL },`.
fn readMakes(
    arena: Allocator,
    makes: *ArrayList(Make),
    text: []const u8,
) GenerateError!void {
    const id_opens: []const u8 = "MAKE_CONTROLLER_ID";
    const type_opens: []const u8 = "k_eControllerType_";
    var lines = splitScalar(u8, text, '\n');
    lines: while (lines.next()) |raw_line| {
        const line: []const u8 = trim(u8, raw_line, " \t\r");
        const id_at: usize = indexOf(u8, line, id_opens) orelse continue;
        const type_at: usize = indexOf(u8, line, type_opens) orelse continue;
        if (startsWith(u8, line, "//") or type_at < id_at) {
            continue;
        }
        var numbers = splitScalar(u8, line[id_at + id_opens.len .. type_at], ',');
        const vendor_text: []const u8 = trim(u8, numbers.first(), " \t()");
        const product_text: []const u8 = trim(u8, numbers.next() orelse continue, " \t()");
        const vendor: u16 = parseInt(u16, vendor_text, 0) catch return GenerateError.MalformedLine;
        const product: u16 = parseInt(u16, product_text, 0) catch return GenerateError.MalformedLine;
        const type_text: []const u8 = line[type_at + type_opens.len ..];
        const type_end: usize = indexOfScalar(u8, type_text, ',') orelse continue;
        const kind: []const u8 = kindOfMake(type_text[0..type_end]) orelse continue;
        for (makes.items) |known| {
            if (known.vendor == vendor and known.product == product) {
                continue :lines;
            }
        }
        try makes.append(arena, .{ .vendor = vendor, .product = product, .kind = kind });
    }
}

// ===== Writing the table =====

const header: []const u8 =
    \\//! src/gamepad_table.zig - where the buttons and sticks of other makers' gamepads are, for `gamepads.zig`.
    \\//!
    \\//! WRITTEN BY `tools/gamepad_table_gen.zig`, whose head says from what and how; do not edit it. A layout is one
    \\//! byte for each place of a gamepad: the 17 buttons in the contract's order, then left x, left y, right x and
    \\//! right y, each as its lower and its upper half. `gamepads.sourceValue` says what a byte stands for.
    \\//!
    \\//! Altered from two tables, SDL 3's own and the community's SDL_GameControllerDB, and SDL 3's list of makes,
    \\//! which come under this license:
    \\//!
    \\//!     Simple DirectMedia Layer
    \\//!     Copyright (C) 1997-2026 Sam Lantinga <slouken@libsdl.org>
    \\//!
    \\//!     This software is provided 'as-is', without any express or implied warranty. In no event will the authors
    \\//!     be held liable for any damages arising from the use of this software.
    \\//!
    \\//!     Permission is granted to anyone to use this software for any purpose, including commercial applications,
    \\//!     and to alter it and redistribute it freely, subject to the following restrictions:
    \\//!
    \\//!     1. The origin of this software must not be misrepresented; you must not claim that you wrote the original
    \\//!        software. If you use this software in a product, an acknowledgment in the product documentation would
    \\//!        be appreciated but is not required.
    \\//!     2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the
    \\//!        original software.
    \\//!     3. This notice may not be removed or altered from any source distribution.
    \\
    \\const GamepadKind = @import("platform/contract.zig").GamepadKind;
    \\
    \\pub const place_count: usize = 25;
    \\
    \\/// One byte for each place: where the gamepad reports it, 0xff for a place that it does not have.
    \\pub const Layout = [place_count]u8;
    \\
    \\/// One gamepad of the tables, by the numbers its system gives.
    \\pub const Pad = struct {
    \\    vendor: u16,
    \\    product: u16,
    \\    /// The version of its firmware or driver, which decides on Linux and on a Mac; 0 on Windows.
    \\    version: u16 = 0,
    \\    /// The checksum of its name, for the few that share their numbers with another gamepad; 0 elsewhere.
    \\    name_crc: u16 = 0,
    \\    /// Its layout's place in the system's list.
    \\    layout: u16,
    \\    /// How it is connected, as Linux numbers it: 3 a cable, 5 Bluetooth, 6 no device but a program.
    \\    bus: u8 = 3,
    \\    /// Whether A is to the right and B below, as Nintendo prints them.
    \\    has_nintendo_letters: bool = false,
    \\};
    \\
    \\/// What is printed on the buttons of a gamepad, by its numbers.
    \\pub const Make = struct { vendor: u16, product: u16, kind: GamepadKind };
    \\
    \\/// One system's gamepads and the layouts they share.
    \\pub const Table = struct { pads: []const Pad, layouts: []const Layout };
    \\
;

/// A name for a comment: its plain letters, cut where it would make the line too long.
fn commentName(arena: Allocator, name: []const u8) GenerateError![]const u8 {
    var kept: ArrayList(u8) = .empty;
    for (name) |character| {
        const is_plain: bool = character >= ' ' and character < 0x7f;
        if (is_plain and kept.items.len < 32) {
            try kept.append(arena, character);
        }
    }
    return trim(u8, kept.items, " ");
}

/// One gamepad's row, in the layout that the formatter keeps: on one line, or a line for each field where that would
/// reach past column 120. A comment that would is left out: the numbers say which gamepad it is.
fn padLines(
    arena: Allocator,
    fields: []const []const u8,
    name: []const u8,
) GenerateError![]const u8 {
    const line: []const u8 = try allocPrint(arena, "    .{{ {s} }},", .{try join(arena, ", ", fields)});
    if (line.len > 120) {
        const on_lines: []const u8 = try join(arena, ",\n        ", fields);
        return try allocPrint(arena, "    .{{\n        {s},\n    }},\n", .{on_lines});
    }
    const with_name: []const u8 = try allocPrint(arena, "{s} // {s}", .{ line, name });
    return try allocPrint(arena, "{s}\n", .{if (with_name.len > 120) line else with_name});
}

/// Reads the numbers between the braces of one of SDL's lists, lines such as `MAKE_VIDPID(0x045e, 0x009d), // Desktop`.
fn readImpostors(
    arena: Allocator,
    impostors: *ArrayList(Make),
    text: []const u8,
    list: []const u8,
) GenerateError!void {
    const list_at: usize = indexOf(u8, text, list) orelse return GenerateError.MalformedLine;
    const list_length: usize = indexOf(u8, text[list_at..], "};") orelse return GenerateError.MalformedLine;
    const opens: []const u8 = "MAKE_VIDPID(";
    var lines = splitScalar(u8, text[list_at..][0..list_length], '\n');
    while (lines.next()) |raw_line| {
        const line: []const u8 = trim(u8, raw_line, " \t\r");
        if (!startsWith(u8, line, opens)) {
            continue;
        }
        var numbers = splitScalar(u8, line[opens.len .. indexOfScalar(u8, line, ')') orelse continue], ',');
        const vendor: u16 = parseInt(u16, trim(u8, numbers.first(), " "), 0) catch return GenerateError.MalformedLine;
        const product: u16 = parseInt(u16, trim(u8, numbers.rest(), " "), 0) catch return GenerateError.MalformedLine;
        try impostors.append(arena, .{ .vendor = vendor, .product = product, .kind = "" });
    }
}

/// One system's table: its layouts, then its gamepads in the order of their numbers.
fn renderSystem(
    arena: Allocator,
    out: *ArrayList(u8),
    all_pads: []const Pad,
    system: System,
) GenerateError!void {
    var pads: ArrayList(Pad) = .empty;
    for (all_pads) |pad| {
        if (pad.system == system) {
            try pads.append(arena, pad);
        }
    }
    sortSlice(Pad, pads.items, {}, Pad.isBefore);
    var layouts: ArrayList(Layout) = .empty;
    var pad_lines: ArrayList(u8) = .empty;
    for (pads.items) |pad| {
        const layout_index: usize = for (layouts.items, 0..) |known, index| {
            if (eql(u8, &known, &pad.layout)) {
                break index;
            }
        } else new: {
            try layouts.append(arena, pad.layout);
            break :new layouts.items.len - 1;
        };
        var fields: ArrayList([]const u8) = .empty;
        try fields.append(arena, try allocPrint(arena, ".vendor = 0x{x:0>4}", .{pad.vendor}));
        try fields.append(arena, try allocPrint(arena, ".product = 0x{x:0>4}", .{pad.product}));
        if (pad.version != 0) {
            try fields.append(arena, try allocPrint(arena, ".version = 0x{x:0>4}", .{pad.version}));
        }
        if (pad.name_crc != 0) {
            try fields.append(arena, try allocPrint(arena, ".name_crc = 0x{x:0>4}", .{pad.name_crc}));
        }
        try fields.append(arena, try allocPrint(arena, ".layout = {d}", .{layout_index}));
        if (pad.bus != 3) {
            try fields.append(arena, try allocPrint(arena, ".bus = {d}", .{pad.bus}));
        }
        if (pad.has_nintendo_letters) {
            try fields.append(arena, ".has_nintendo_letters = true");
        }
        try pad_lines.appendSlice(arena, try padLines(arena, fields.items, try commentName(arena, pad.name)));
    }
    const name: []const u8 = @tagName(system);
    try out.appendSlice(arena, try allocPrint(arena, "\nconst {s}_layouts = [_]Layout{{\n", .{name}));
    for (layouts.items) |layout| {
        try out.appendSlice(arena, "    \"");
        for (layout) |byte| {
            try out.appendSlice(arena, try allocPrint(arena, "\\x{x:0>2}", .{byte}));
        }
        try out.appendSlice(arena, "\".*,\n");
    }
    try out.appendSlice(arena, try allocPrint(arena, "}};\n\nconst {s}_pads = [_]Pad{{\n", .{name}));
    try out.appendSlice(arena, pad_lines.items);
    try out.appendSlice(arena, try allocPrint(
        arena,
        "}};\n\npub const {s}: Table = .{{ .pads = &{s}_pads, .layouts = &{s}_layouts }};\n",
        .{ name, name, name },
    ));
}

/// The whole of `src/gamepad_table.zig`.
fn render(
    arena: Allocator,
    pads: []const Pad,
    makes: []const Make,
    impostors: []const Make,
) GenerateError![]const u8 {
    var out: ArrayList(u8) = .empty;
    try out.appendSlice(arena, header);
    for (std.enums.values(System)) |system| {
        try renderSystem(arena, &out, pads, system);
    }
    try out.appendSlice(arena, "\npub const makes = [_]Make{\n");
    for (makes) |make| {
        try out.appendSlice(arena, try allocPrint(
            arena,
            "    .{{ .vendor = 0x{x:0>4}, .product = 0x{x:0>4}, .kind = .{s} }},\n",
            .{ make.vendor, make.product, make.kind },
        ));
    }
    try out.appendSlice(arena, "};\n\n");
    try out.appendSlice(arena, "/// Keyboards, mice and tablets that call themselves gamepads: vendor and product.\n");
    try out.appendSlice(arena, "pub const impostors = [_][2]u16{\n");
    for (impostors) |impostor| {
        try out.appendSlice(arena, try allocPrint(
            arena,
            "    .{{ 0x{x:0>4}, 0x{x:0>4} }},\n",
            .{ impostor.vendor, impostor.product },
        ));
    }
    try out.appendSlice(arena, "};\n");
    const terminated: [:0]const u8 = try arena.dupeSentinel(u8, out.items, 0);
    var tree: std.zig.Ast = try .parse(arena, terminated, .{});
    if (tree.errors.len > 0) {
        return GenerateError.MalformedOutput;
    }
    return tree.renderAlloc(arena);
}

pub fn main(init: std.process.Init) !u8 {
    const arena: Allocator = init.arena.allocator();
    const io: Io = init.io;
    const arguments: []const [:0]const u8 = try init.minimal.args.toSlice(arena);
    if (arguments.len < 3) {
        std.debug.print("usage: gamepad_table_gen <gamepad_table.zig> <SDL 3's src/joystick> [<table>...]\n", .{});
        return 2;
    }
    const cwd: Io.Dir = .cwd();
    const sdl: Io.Dir = try cwd.openDir(io, arguments[2], .{});
    var makes: ArrayList(Make) = .empty;
    try readMakes(arena, &makes, try sdl.readFileAlloc(io, "controller_list.h", arena, .unlimited));
    var impostors: ArrayList(Make) = .empty;
    const sdl_joystick: []const u8 = try sdl.readFileAlloc(io, "SDL_joystick.c", arena, .unlimited);
    try readImpostors(arena, &impostors, sdl_joystick, "initial_blacklist_devices[] = {");
    try readImpostors(arena, &impostors, sdl_joystick, "initial_rog_gamepad_mice[] = {");
    var pads: ArrayList(Pad) = .empty;
    try readTable(arena, &pads, try sdl.readFileAlloc(io, "SDL_gamepad_db.h", arena, .unlimited));
    std.debug.print("SDL 3: {d} gamepads\n", .{pads.items.len});
    for (arguments[3..]) |table_path| {
        const known_before: usize = pads.items.len;
        try readTable(arena, &pads, try cwd.readFileAlloc(io, table_path, arena, .unlimited));
        std.debug.print("{s}: {d} gamepads\n", .{ table_path, pads.items.len - known_before });
    }
    const table: []const u8 = try render(arena, pads.items, makes.items, impostors.items);
    try cwd.writeFile(io, .{ .sub_path = arguments[1], .data = table });
    std.debug.print("{d} gamepads and {d} makes -> {s}\n", .{ pads.items.len, makes.items.len, arguments[1] });
    return 0;
}

test "encodeSource: buttons, hats, whole axes and halves" {
    try expectEqual(@as(?u8, 0x0b), encodeSource("b11", .whole));
    try expectEqual(@as(?u8, null), encodeSource("b161", .whole));
    try expectEqual(@as(?u8, 0xd0), encodeSource("h0.1", .whole));
    try expectEqual(@as(?u8, 0xd3), encodeSource("h0.8", .whole));
    try expectEqual(@as(?u8, 0x83), encodeSource("a3", .whole));
    try expectEqual(@as(?u8, 0xa3), encodeSource("a3~", .whole));
    try expectEqual(@as(?u8, 0xb2), encodeSource("+a2", .whole));
    try expectEqual(@as(?u8, 0xc2), encodeSource("-a2", .whole));
    // A stick turned over: what is its upper half in the table is the axis's lower one.
    try expectEqual(@as(?u8, 0xc1), encodeSource("a1~", .plus));
    try expectEqual(@as(?u8, 0xb1), encodeSource("a1~", .minus));
}

test "readTable: a line of each table, the first one believed" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const sdl_table: []const u8 =
        \\#ifdef SDL_JOYSTICK_DINPUT
        \\    "030000007e0500000920000000000000,Pro,a:b0,b:b1,leftx:a0,hint:!SDL_GAMECONTROLLER_USE_BUTTON_LABELS:=1,",
        \\#endif
        \\#ifdef SDL_PLATFORM_ANDROID
        \\    "050000007e0500000920000000000000,Pro,a:b5,",
        \\#endif
    ;
    const community_table: []const u8 =
        \\# Windows
        \\030000007e0500000920000000000000,Pro,a:b7,platform:Windows,
        \\030000007e0500000920000011810000,Pro,crc:15b7,a:b2,+lefty:h0.4,platform:Linux,
    ;
    var pads: ArrayList(Pad) = .empty;
    try readTable(arena, &pads, sdl_table);
    try readTable(arena, &pads, community_table);
    try expectEqual(@as(usize, 2), pads.items.len);
    const on_windows: Pad = pads.items[0];
    try expectEqual(System.windows, on_windows.system);
    try expectEqual(@as(u16, 0x057e), on_windows.vendor);
    try expectEqual(@as(u16, 0x2009), on_windows.product);
    try expectEqual(@as(u8, 0), on_windows.layout[0]);
    try expectEqual(true, on_windows.has_nintendo_letters);
    try expectEqual(@as(u8, 0xc0), on_windows.layout[17]);
    try expectEqual(@as(u8, 0xb0), on_windows.layout[18]);
    const on_linux: Pad = pads.items[1];
    try expectEqual(@as(u16, 0x8111), on_linux.version);
    try expectEqual(@as(u16, 0x15b7), on_linux.name_crc);
    try expectEqual(@as(u8, 0xd2), on_linux.layout[20]);
}

test "readMakes: the kinds that zimr knows, lines in comments passed over" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const list: []const u8 =
        \\    { MAKE_CONTROLLER_ID( 0x054c, 0x0268 ), k_eControllerType_PS3Controller, NULL }, // Sony PS3 Controller
        \\    //{ MAKE_CONTROLLER_ID( 0x046d, 0xc24f ), k_eControllerType_PS3Controller, NULL }, // Logitech G29 (PS3)
        \\    { MAKE_CONTROLLER_ID (0x9886,  0x24 ), k_eControllerType_XInputPS4Controller, NULL }, // Astro C40
        \\    { MAKE_CONTROLLER_ID( 0x28de, 0x1102 ), k_eControllerType_SteamController, NULL },
    ;
    var makes: ArrayList(Make) = .empty;
    try readMakes(arena, &makes, list);
    try expectEqual(@as(usize, 2), makes.items.len);
    try expectEqual(@as(u16, 0x0268), makes.items[0].product);
    try expectEqualStrings("playstation_3", makes.items[0].kind);
    try expectEqual(@as(u16, 0x0024), makes.items[1].product);
}

test "readImpostors: the numbers of the list that was asked for" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const text: []const u8 =
        \\static Uint32 initial_blacklist_devices[] = {
        \\    // Microsoft Wireless Desktop
        \\    MAKE_VIDPID(0x045e, 0x009d),
        \\    MAKE_VIDPID(0x046d, 0xc30a), // Logitech keyboard
        \\};
        \\static Uint32 initial_wheel_devices[] = {
        \\    MAKE_VIDPID(0x046d, 0xc294),
        \\};
    ;
    var impostors: ArrayList(Make) = .empty;
    try readImpostors(arena_state.allocator(), &impostors, text, "initial_blacklist_devices[] = {");
    try expectEqual(@as(usize, 2), impostors.items.len);
    try expectEqual(@as(u16, 0xc30a), impostors.items[1].product);
}
