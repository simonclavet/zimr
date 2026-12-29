//! src/gamepads.zig - GAMEPADS: what each make says, what is printed on its buttons, and who sits in which slot.
//!
//! An app sees every gamepad as one thing, `contract.Gamepad`: its buttons by their places, its sticks, what it is and
//! who it is. What comes in differs from make to make. This file knows the differences; a platform only finds the
//! gamepads and carries their bytes. In the order of the file:
//!
//!     names       what a gamepad is, by its maker's numbers (`kindOf`), and what its buttons are called (`buttonName`)
//!     layouts     where the gamepads of other makers have their buttons, by a table (`gamepad_table.zig`)
//!     browsers    a gamepad as a page gets it, which its browser may or may not know (`PageReader`)
//!     Sony        the reports of a DualShock 4 and a DualSense, by cable and by radio; their motors and lights
//!     Nintendo    those of a Switch Pro Controller and the Joy-Cons, which have to be asked before they say much
//!     converse    the whole talk with one gamepad, from its first report to its last, over a platform's `link`
//!     `Pool`      the gamepads found, what each said last, and the slots they sit in
//!
//! A platform gives the pool what it hears (`Pool.tell`), from as many threads as it likes under a lock of its own, and
//! asks it once a frame for the slots (`Pool.look`). Windows has no driver that hands a PlayStation or a Switch gamepad
//! to a program ready made, so there `converse` does all the talking; on Linux the kernel does it, and in a page the
//! browser.
//!
//! What Sony's and Nintendo's gamepads say, and want to hear, is known from SDL 3's sources (zlib license, Sam Lantinga
//! and contributors); the code here is zimr's own.

const std = @import("std");
const contract = @import("platform/contract.zig");
const gamepad_table = @import("gamepad_table.zig");
const zm = @import("zm");

const _f32 = zm._f32;
const Crc32 = std.hash.Crc32;
const EnumArray = std.EnumArray;
const Gamepad = contract.Gamepad;
const GamepadAxis = contract.GamepadAxis;
const GamepadButton = contract.GamepadButton;
const GamepadKind = contract.GamepadKind;
const GamepadSlot = contract.GamepadSlot;
const Layout = gamepad_table.Layout;
const Rumble = contract.Rumble;
const Table = gamepad_table.Table;
const clamp = zm.clamp;
const log2 = zm.log2;
const _u32 = zm._u32;
const enumValues = std.enums.values;
const eql = std.mem.eql;
const gamepad_slots = contract.gamepad_slots;
const parseInt = std.fmt.parseInt;
const readInt = std.mem.readInt;
const trim = std.mem.trim;
const writeInt = std.mem.writeInt;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectEqualStrings = std.testing.expectEqualStrings;
const findIgnoreCase = std.ascii.findIgnoreCase;
const indexOf = std.mem.indexOf;
const indexOfScalar = std.mem.indexOfScalar;
const lastIndexOf = std.mem.lastIndexOf;
const splitScalar = std.mem.splitScalar;
const startsWith = std.mem.startsWith;

// ---- Names ----

const microsoft: u16 = 0x045e;
const sony: u16 = 0x054c;
pub const nintendo: u16 = 0x057e;

/// The grip that charges two Joy-Cons, and lets both speak through one cable. Chrome calls every pair by its number.
const charging_grip_product: u16 = 0x200e;

/// What a gamepad is, by the numbers its maker gave it.
pub fn kindOf(vendor: u16, product: u16) GamepadKind {
    if (vendor == nintendo and product == charging_grip_product) {
        return .joycon_pair;
    }
    for (gamepad_table.makes) |make| {
        if (make.vendor == vendor and make.product == product) {
            return make.kind;
        }
    }
    // A model newer than the list: most likely like its maker's latest.
    return switch (vendor) {
        microsoft => .xbox_one,
        sony => .playstation_5,
        nintendo => .switch_pro,
        else => .other,
    };
}

/// How far down a button counts as down.
const down_from: f32 = 0.5;

const button_count: usize = enumValues(GamepadButton).len;
const stick_names = [_][]const u8{ "Left Stick", "Right Stick" };
const dpad_names = [_][]const u8{ "D-pad Up", "D-pad Down", "D-pad Left", "D-pad Right" };
/// What a kind that lacks the d-pad, or a stick's button, has there.
const no_names = [_][]const u8{ "", "", "", "" };

/// The names of one kind's buttons in the order of `GamepadButton`: the four on the right from the lower one on (south,
/// east, west, north), the shoulders and triggers, back and start, the sticks, the d-pad, and the guide button.
fn nameButtons(
    comptime face: [4][]const u8,
    comptime shoulders: [4][]const u8,
    comptime middle: [2][]const u8,
    comptime sticks: [2][]const u8,
    comptime dpad: [4][]const u8,
    comptime guide: []const u8,
) [button_count][]const u8 {
    return face ++ shoulders ++ middle ++ sticks ++ dpad ++ [_][]const u8{guide};
}

const xbox_letters = [_][]const u8{ "A", "B", "X", "Y" };
const xbox_shoulders = [_][]const u8{ "LB", "RB", "LT", "RT" };
const sony_shapes = [_][]const u8{ "Cross", "Circle", "Square", "Triangle" };
const sony_shoulders = [_][]const u8{ "L1", "R1", "L2", "R2" };
const sony_sticks = [_][]const u8{ "L3", "R3" };
const nintendo_letters = [_][]const u8{ "B", "A", "Y", "X" };
const nintendo_shoulders = [_][]const u8{ "L", "R", "ZL", "ZR" };
const rail_names = [_][]const u8{ "SL", "SR", "", "" };
/// A left Joy-Con's four buttons are arrows. Held sideways, each points to where it is.
const arrow_names = [_][]const u8{ "Down Arrow", "Right Arrow", "Left Arrow", "Up Arrow" };
/// A right Joy-Con's four, held sideways.
const turned_letters = [_][]const u8{ "A", "X", "B", "Y" };
const xbox_360_names: [button_count][]const u8 =
    nameButtons(xbox_letters, xbox_shoulders, .{ "Back", "Start" }, stick_names, dpad_names, "Guide");
const switch_names: [button_count][]const u8 =
    nameButtons(nintendo_letters, nintendo_shoulders, .{ "Minus", "Plus" }, stick_names, dpad_names, "Home");

const button_names: EnumArray(GamepadKind, [button_count][]const u8) = .init(.{
    .other = xbox_360_names,
    .xbox_360 = xbox_360_names,
    .xbox_one = nameButtons(xbox_letters, xbox_shoulders, .{ "View", "Menu" }, stick_names, dpad_names, "Xbox"),
    .playstation_3 = nameButtons(sony_shapes, sony_shoulders, .{ "Select", "Start" }, sony_sticks, dpad_names, "PS"),
    .playstation_4 = nameButtons(sony_shapes, sony_shoulders, .{ "Share", "Options" }, sony_sticks, dpad_names, "PS"),
    .playstation_5 = nameButtons(sony_shapes, sony_shoulders, .{ "Create", "Options" }, sony_sticks, dpad_names, "PS"),
    .switch_pro = switch_names,
    .joycon_pair = switch_names,
    .joycon_left = nameButtons(arrow_names, rail_names, .{ "", "Minus" }, .{ "Stick", "" }, no_names, "Capture"),
    .joycon_right = nameButtons(turned_letters, rail_names, .{ "", "Plus" }, .{ "Stick", "" }, no_names, "Home"),
});

/// What is printed on a button, by its place, on a gamepad of this kind: the lower one of the four on the right,
/// `.south`, is A on an Xbox gamepad, Cross on a PlayStation one and B on a Switch one. Empty for a button that the
/// kind does not have, as a Joy-Con by itself has no triggers.
pub fn buttonName(kind: GamepadKind, button: GamepadButton) []const u8 {
    return button_names.get(kind)[@backingInt(button)];
}

/// A gamepad's name for a person to read, by its kind.
fn kindName(kind: GamepadKind) []const u8 {
    return switch (kind) {
        .other => "Gamepad",
        .xbox_360 => "Xbox 360 Controller",
        .xbox_one => "Xbox Controller",
        .playstation_3 => "PS3 Controller",
        .playstation_4 => "PS4 Controller",
        .playstation_5 => "PS5 Controller",
        .switch_pro => "Switch Pro Controller",
        .joycon_pair => "Joy-Cons (L/R)",
        .joycon_left => "Joy-Con (L)",
        .joycon_right => "Joy-Con (R)",
    };
}

/// The name to show for a gamepad: the one its system gives, except for those of the three console makers, whose
/// gamepads call themselves "Wireless Controller" and "Controller". Empty where its kind says it best.
pub fn displayName(vendor: u16, given: []const u8) []const u8 {
    const is_console_maker: bool = vendor == microsoft or vendor == sony or vendor == nintendo;
    return if (is_console_maker) "" else trim(u8, given, " \t\x00");
}

/// Who a gamepad is, from what does not change about it: its hardware address, or the socket it is plugged into.
/// Never 0, which stands for nobody.
pub fn identify(text: []const u8) u32 {
    const hash: u32 = @truncate(std.hash.Wyhash.hash(0, text));
    return if (hash == 0) 1 else hash;
}

/// The hardware address in a serial number such as "a0:ab:51:12:34:56" or "a0ab51123456", or null for a serial number
/// of another kind: makers of cheap gamepads print the same one on all of them.
pub fn addressOf(serial: []const u8) ?[6]u8 {
    var digits: [12]u8 = undefined;
    var digit_count: usize = 0;
    for (serial) |character| {
        if (character == ':' or character == '-') {
            continue;
        }
        if (digit_count == digits.len) {
            return null;
        }
        digits[digit_count] = std.fmt.charToDigit(character, 16) catch return null;
        digit_count += 1;
    }
    if (digit_count != digits.len) {
        return null;
    }
    var address: [6]u8 = undefined;
    for (&address, 0..) |*byte, index| {
        byte.* = digits[index * 2] * 16 + digits[index * 2 + 1];
    }
    const is_blank: bool = eql(u8, &address, &@as([6]u8, @splat(0))) or eql(u8, &address, &@as([6]u8, @splat(0xff)));
    return if (is_blank) null else address;
}

/// Whether a gamepad is one that Steam makes, out of another one or of a Steam Deck's own buttons.
pub fn isSteams(vendor: u16, product: u16) bool {
    return vendor == 0x28de and product == 0x11ff;
}

/// Which gamepads the person's settings let in. Steam can put a gamepad of its own in place of a real one, and tells
/// the programs it starts so by variables of the environment that SDL made up; a person may set them too. A list holds
/// "0x054c/0x0ce6,0x057e/0x2009": a vendor and a product each.
pub const Filter = struct {
    /// `SDL_GAMECONTROLLER_IGNORE_DEVICES`: these stay out.
    ignored: []const u8 = "",
    /// `SDL_GAMECONTROLLER_IGNORE_DEVICES_EXCEPT`: where it holds any, all others stay out.
    excepted: []const u8 = "",
    /// `SDL_GAMECONTROLLER_ALLOW_STEAM_VIRTUAL_GAMEPAD`: Steam's own comes in, which else would show a real one twice.
    has_steams: bool = false,

    fn holds(list: []const u8, vendor: u16, product: u16) bool {
        var entries = splitScalar(u8, list, ',');
        while (entries.next()) |entry| {
            var numbers = splitScalar(u8, trim(u8, entry, " "), '/');
            const listed_vendor: u16 = parseInt(u16, numbers.first(), 0) catch continue;
            const listed_product: u16 = parseInt(u16, numbers.rest(), 0) catch continue;
            if (listed_vendor == vendor and listed_product == product) {
                return true;
            }
        }
        return false;
    }

    /// Whether the app gets to see such a gamepad. A mouse or a keyboard that calls itself one never does: it would
    /// take the first slot from the gamepad in somebody's hands.
    pub fn lets(filter: *const Filter, vendor: u16, product: u16) bool {
        for (gamepad_table.impostors) |impostor| {
            if (impostor[0] == vendor and impostor[1] == product) {
                return false;
            }
        }
        if (isSteams(vendor, product)) {
            return filter.has_steams;
        }
        if (filter.excepted.len > 0) {
            return holds(filter.excepted, vendor, product);
        }
        return !holds(filter.ignored, vendor, product);
    }
};

// ---- Layouts ----

/// The directions of a hat - the d-pad of most gamepads - as bits: two of them down is a diagonal.
pub const hat_up: u8 = 1;
pub const hat_right: u8 = 2;
pub const hat_down: u8 = 4;
pub const hat_left: u8 = 8;

/// The directions of a hat that says its position in eighths of a turn, clockwise from 0, up; any other, centered.
pub fn hatOfPosition(position: u32) u8 {
    const turns = [_]u8{
        hat_up,
        hat_up | hat_right,
        hat_right,
        hat_right | hat_down,
        hat_down,
        hat_down | hat_left,
        hat_left,
        hat_left | hat_up,
    };
    return if (position < turns.len) turns[position] else 0;
}

/// A gamepad as its system sees it: buttons, axes and hats by number, and nothing about where those are.
pub const RawPad = struct {
    buttons: [128]bool = @splat(false),
    /// Each from -1 to 1.
    axes: [32]f32 = @splat(0),
    hats: [4]u8 = @splat(0),
};

/// From this byte on a layout's source is a direction of a hat, up to the byte of a place that is nowhere.
const first_hat_source: u8 = 0xd0;
const no_source: u8 = 0xff;

/// How far down a place of the layout is, from 0 to 1, by the byte that says where the gamepad reports it
/// (`tools/gamepad_table_gen.zig`, `encodeSource`): a button, a whole axis - a trigger at rest is at -1 - or one turned
/// over, the upper or the lower half of an axis, or a direction of a hat.
fn sourceValue(raw: *const RawPad, source: u8) f32 {
    const number: u8 = source & 0x0f;
    const value: f32 = switch (source) {
        0x00...0x7f => if (raw.buttons[source]) 1 else 0,
        0x80...0x9f => (raw.axes[source - 0x80] + 1) * 0.5,
        0xa0...0xaf => (1 - raw.axes[number]) * 0.5,
        0xb0...0xbf => raw.axes[number],
        0xc0...0xcf => -raw.axes[number],
        0xd0...0xdf => if (raw.hats[number / 4] & (@as(u8, 1) << @intCast(number % 4)) != 0) 1 else 0,
        else => 0,
    };
    return clamp(value, 0, 1);
}

/// A gamepad's buttons and sticks by their places, from its numbers and the layout that says which is where.
pub fn readLayout(raw: *const RawPad, layout: *const Layout) Gamepad {
    var pad: Gamepad = .{};
    for (enumValues(GamepadButton), 0..) |button, place| {
        pad.buttons.set(button, sourceValue(raw, layout[place]));
    }
    for (enumValues(GamepadAxis), 0..) |axis, index| {
        const lower_half: f32 = sourceValue(raw, layout[button_count + index * 2]);
        const upper_half: f32 = sourceValue(raw, layout[button_count + index * 2 + 1]);
        pad.axes.set(axis, upper_half - lower_half);
    }
    return pad;
}

/// The layout that more gamepads have than any other, for one that no table knows: the four buttons first, from the
/// left one to the lower, the right and the upper one; then the shoulders, the triggers, back and start, the sticks'
/// own and the guide button; the d-pad a hat, and the right stick the third and the fourth axis.
pub const commonest_layout: Layout =
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*;

/// What a system says of a gamepad, to find it in its table.
pub const Label = struct {
    vendor: u16,
    product: u16,
    version: u16 = 0,
    /// 3 by cable, 5 by Bluetooth.
    bus: u8 = 3,
    name: []const u8 = "",
};

/// The checksum of a gamepad's name that the tables tell namesakes by: a CRC-16 of the polynomial 0xa001.
fn nameChecksum(name: []const u8) u16 {
    var checksum: u16 = 0;
    for (name) |character| {
        checksum ^= character;
        for (0..8) |_| {
            const is_odd: bool = checksum & 1 != 0;
            checksum = (checksum >> 1) ^ if (is_odd) @as(u16, 0xa001) else 0;
        }
    }
    return checksum;
}

/// The table's entry that fits a gamepad best, or null when it knows none with its numbers. Namesakes are told apart by
/// their name; the version and the connection matter on Linux, where a kernel driver numbers the same gamepad anew.
pub fn findPad(table: *const Table, label: Label) ?*const gamepad_table.Pad {
    const name_crc: u16 = nameChecksum(label.name);
    // The kernel's own drivers for Sony's and Nintendo's gamepads mark their version with this bit.
    const driver_bit: u16 = 0x8000;
    var best: ?*const gamepad_table.Pad = null;
    var best_score: u32 = 0;
    for (table.pads) |*pad| {
        const has_another_name: bool = pad.name_crc != 0 and pad.name_crc != name_crc;
        if (pad.vendor != label.vendor or pad.product != label.product or has_another_name) {
            continue;
        }
        var score: u32 = 1;
        score += if (pad.name_crc != 0) 8 else 0;
        score += if (pad.version == label.version) 4 else 0;
        score += if (pad.version & driver_bit == label.version & driver_bit) 2 else 0;
        score += if (pad.bus == label.bus) 1 else 0;
        if (score > best_score) {
            best = pad;
            best_score = score;
        }
    }
    return best;
}

// ---- Browsers ----
//
// A browser knows the usual gamepads, and gives a page their buttons and sticks by their places: "standard". Of any
// other it gives the parts by numbers, and leaves the rest to the page. Chrome and Firefox number much alike. On
// Windows and on a Mac an axis has the number of its usage in the gamepad's own description, so that some are missing
// in between and stay at exactly 0, and a hat is one more axis: -1 for up, clockwise to 1, and out of that range while
// nobody presses it. On Linux the axes come in the order of the kernel's codes, and a hat is the last two.

/// The system that the page's browser runs on, by which it numbers things.
pub const PageSystem = enum(u8) { other, windows, mac, linux, android };

/// A gamepad as a page gets it from `navigator.getGamepads`.
pub const PagePad = struct {
    is_standard: bool = false,
    button_count: usize = 0,
    axis_count: usize = 0,
    buttons: [32]f32 = @splat(0),
    axes: [16]f32 = @splat(0),
};

/// What a browser's text for a gamepad says of it: "Wireless Controller (STANDARD GAMEPAD Vendor: 054c Product: 09cc)"
/// in Chrome, "054c-09cc-Wireless Controller" in Firefox, "DualSense Wireless Controller Extended Gamepad" in Safari,
/// which gives no numbers.
pub fn labelOfPage(text: []const u8) Label {
    var parts = splitScalar(u8, text, '-');
    const first_number: ?u16 = parseInt(u16, parts.first(), 16) catch null;
    const second_number: ?u16 = parseInt(u16, parts.next() orelse "", 16) catch null;
    if (first_number != null and second_number != null) {
        return .{ .vendor = first_number.?, .product = second_number.?, .name = trim(u8, parts.rest(), " ") };
    }
    var label: Label = .{ .vendor = 0, .product = 0 };
    const number_len: usize = 4;
    const words = [_][]const u8{ "Vendor: ", "Product: " };
    for (words, [_]*u16{ &label.vendor, &label.product }) |word, number| {
        const start: usize = (indexOf(u8, text, word) orelse continue) + word.len;
        number.* = parseInt(u16, text[start..@min(start + number_len, text.len)], 16) catch 0;
    }
    const end: usize = indexOf(u8, text, " Extended Gamepad") orelse lastIndexOf(u8, text, " (") orelse text.len;
    label.name = trim(u8, text[0..end], " ");
    return label;
}

/// What a gamepad is by its name, where a browser says no more. Every gamepad that Windows passes off as an Xbox one
/// has the same name, "Xbox 360 Controller" in Chrome and "xinput" in Firefox.
fn kindOfName(name: []const u8) GamepadKind {
    const words = [_]struct { word: []const u8, kind: GamepadKind }{
        .{ .word = "DualSense", .kind = .playstation_5 },
        .{ .word = "DualShock 4", .kind = .playstation_4 },
        .{ .word = "DualShock 3", .kind = .playstation_3 },
        .{ .word = "Joy-Con (L/R)", .kind = .joycon_pair },
        .{ .word = "Joy-Con (L)", .kind = .joycon_left },
        .{ .word = "Joy-Con (R)", .kind = .joycon_right },
        .{ .word = "Joy-Con", .kind = .joycon_pair },
        .{ .word = "Pro Controller", .kind = .switch_pro },
        .{ .word = "Xbox", .kind = .xbox_one },
        .{ .word = "XInput", .kind = .xbox_one },
    };
    for (words) |known| {
        if (findIgnoreCase(name, known.word) != null) {
            return known.kind;
        }
    }
    return .other;
}

/// Where the kernel's driver for Xbox gamepads, and for the many that pass for one, has their parts: A, B, X and Y
/// first, the triggers whole axes, the third and the sixth.
const xbox_on_linux: Layout =
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x09\x0a\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*;

/// How one gamepad of a page is read.
pub const PageReader = struct {
    kind: GamepadKind,
    system: PageSystem,
    /// Where its parts are; null where the browser has put them in their places.
    layout: ?Layout = null,
    /// The axes that it has: X and Y, as every gamepad, and those that ever were anywhere but at exactly 0. A bit each.
    known_axes: u16 = 0b11,
    /// The axis that is a hat.
    hat_axis: ?usize = null,

    /// Learns how to read a gamepad, from what its browser says of it (`labelOfPage`) and the first that it gave.
    pub fn init(label: Label, page_pad: *const PagePad, system: PageSystem) PageReader {
        var reader: PageReader = .{
            .kind = if (label.vendor != 0) kindOf(label.vendor, label.product) else kindOfName(label.name),
            .system = system,
        };
        // A browser on Android passes on what Android itself has put in place, whatever it calls it.
        if (page_pad.is_standard or system == .android) {
            return reader;
        }
        const tables: []const *const Table = switch (system) {
            .mac => &.{ &gamepad_table.mac, &gamepad_table.windows },
            .linux => &.{&gamepad_table.linux},
            else => &.{&gamepad_table.windows},
        };
        for (tables) |table| {
            if (findPad(table, label)) |pad| {
                reader.layout = table.layouts[pad.layout];
                if (reader.kind == .other and pad.has_nintendo_letters) {
                    reader.kind = .switch_pro;
                }
                return reader;
            }
        }
        const looks_like_xbox: bool = system == .linux and page_pad.button_count == 11 and page_pad.axis_count == 8;
        reader.layout = if (looks_like_xbox) xbox_on_linux else commonest_layout;
        return reader;
    }

    /// The gamepad's axes and hat by the tables' numbers, from a browser on Linux.
    fn takeLinuxAxes(page_pad: *const PagePad, layout: *const Layout, raw: *RawPad) void {
        const uses_hat: bool = for (layout) |source| {
            if (source >= first_hat_source and source != no_source) {
                break true;
            }
        } else false;
        const hat_axis_count: usize = if (uses_hat and page_pad.axis_count >= 2) 2 else 0;
        const plain_count: usize = page_pad.axis_count - hat_axis_count;
        @memcpy(raw.axes[0..plain_count], page_pad.axes[0..plain_count]);
        if (hat_axis_count > 0) {
            const sideways: f32 = page_pad.axes[plain_count];
            const down: f32 = page_pad.axes[plain_count + 1];
            raw.hats[0] |= if (sideways > down_from) hat_right else if (sideways < -down_from) hat_left else 0;
            raw.hats[0] |= if (down > down_from) hat_down else if (down < -down_from) hat_up else 0;
        }
    }

    /// The same from a browser on Windows or a Mac: the axes that are there, one after the other.
    fn takeAxesByUsage(reader: *PageReader, page_pad: *const PagePad, raw: *RawPad) void {
        const axes: []const f32 = page_pad.axes[0..page_pad.axis_count];
        const hats_usage: usize = 9;
        for (axes, 0..) |value, index| {
            if (value != 0) {
                reader.known_axes |= @as(u16, 1) << @intCast(index);
            }
            if (@abs(value) > most_in_range or (index == hats_usage and reader.hat_axis == null)) {
                reader.hat_axis = index;
            }
        }
        // A right stick is Z and its rotation, or the rotations of X and Y. Where only the first of these two can be,
        // Z is there, though it rests at exactly 0.
        const z: u16 = 1 << 2;
        const other_rotations: u16 = (1 << 3) | (1 << 4);
        const rotation_of_z: u16 = 1 << 5;
        if (reader.known_axes & rotation_of_z != 0 and reader.known_axes & other_rotations == 0) {
            reader.known_axes |= z;
        }
        var number: usize = 0;
        for (axes, 0..) |value, index| {
            const is_there: bool = reader.known_axes & (@as(u16, 1) << @intCast(index)) != 0;
            if (reader.hat_axis == index) {
                const is_pressed: bool = @abs(value) <= most_in_range;
                raw.hats[0] = if (is_pressed) hatOfPosition(@round((@max(value, -1) + 1) * 3.5)) else 0;
            } else if (is_there) {
                raw.axes[number] = value;
                number += 1;
            }
        }
    }

    /// What the gamepad says now.
    pub fn read(reader: *PageReader, page_pad: *const PagePad) Gamepad {
        if (reader.layout) |*layout| {
            var raw: RawPad = .{};
            for (page_pad.buttons, 0..) |value, number| {
                raw.buttons[number] = value >= down_from;
            }
            if (reader.system == .linux) {
                takeLinuxAxes(page_pad, layout, &raw);
            } else {
                reader.takeAxesByUsage(page_pad, &raw);
            }
            return readLayout(&raw, layout);
        }
        var pad: Gamepad = .{};
        for (enumValues(GamepadButton), page_pad.buttons[0..button_count]) |button, value| {
            pad.buttons.set(button, clamp(value, 0, 1));
        }
        for (enumValues(GamepadAxis), page_pad.axes[0..enumValues(GamepadAxis).len]) |axis, value| {
            pad.axes.set(axis, clamp(value, -1, 1));
        }
        return pad;
    }

    /// The largest value of an axis, and a little for the rounding of a browser. A hat that nobody presses is further
    /// out.
    const most_in_range: f32 = 1.01;
};

// ---- Reports ----

/// What a gamepad says at one moment.
pub const Reading = struct {
    pad: Gamepad = .{},
    /// The two small buttons on a Joy-Con's rail, by their places when it is held sideways (SL and SR).
    is_rail_left_down: bool = false,
    is_rail_right_down: bool = false,
};

/// Which half of a pair a Joy-Con is; any other gamepad is whole.
pub const Part = enum { whole, left_half, right_half };

/// How strong the two motors run, from 0 to 1.
pub const Motors = struct {
    low: f32 = 0,
    high: f32 = 0,

    pub fn isStill(motors: Motors) bool {
        return motors.low == 0 and motors.high == 0;
    }

    pub fn isSame(motors: Motors, other: Motors) bool {
        return motors.low == other.low and motors.high == other.high;
    }
};

/// One button's bit in a report.
const ButtonBit = struct { byte: u8, bit: u8, button: GamepadButton };

fn readButtons(pad: *Gamepad, bytes: []const u8, buttons: []const ButtonBit) void {
    for (buttons) |button| {
        const is_down: bool = bytes[button.byte] & button.bit != 0;
        pad.buttons.set(button.button, if (is_down) 1 else 0);
    }
}

fn setHat(pad: *Gamepad, hat: u8) void {
    pad.buttons.set(.dpad_up, if (hat & hat_up != 0) 1 else 0);
    pad.buttons.set(.dpad_right, if (hat & hat_right != 0) 1 else 0);
    pad.buttons.set(.dpad_down, if (hat & hat_down != 0) 1 else 0);
    pad.buttons.set(.dpad_left, if (hat & hat_left != 0) 1 else 0);
}

/// A motor's strength as a byte.
fn motorByte(strength: f32) u8 {
    return @round(clamp(strength, 0, 1) * 255);
}

// ---- Sony ----

const SonyModel = enum { dualshock_4, dualsense };

const sony_buttons = [_]ButtonBit{
    .{ .byte = 0, .bit = 0x10, .button = .west },
    .{ .byte = 0, .bit = 0x20, .button = .south },
    .{ .byte = 0, .bit = 0x40, .button = .east },
    .{ .byte = 0, .bit = 0x80, .button = .north },
    .{ .byte = 1, .bit = 0x01, .button = .left_shoulder },
    .{ .byte = 1, .bit = 0x02, .button = .right_shoulder },
    .{ .byte = 1, .bit = 0x10, .button = .back },
    .{ .byte = 1, .bit = 0x20, .button = .start },
    .{ .byte = 1, .bit = 0x40, .button = .left_stick },
    .{ .byte = 1, .bit = 0x80, .button = .right_stick },
    .{ .byte = 2, .bit = 0x01, .button = .guide },
};

/// A stick's place on one axis, from a byte that says 128 at rest.
fn stickOfByte(value: u8) f32 {
    return clamp((_f32(value) - 128) / 127, -1, 1);
}

/// How far a trigger is pulled. Makers whose triggers are plain buttons set only the bit.
fn triggerOfByte(value: u8, is_down: bool) f32 {
    return if (value == 0 and is_down) 1 else _f32(value) / 255;
}

/// Sticks, buttons and triggers of a Sony gamepad. They are the first bytes of every form of its report; only a
/// DualSense's full report has the triggers before the buttons, with a counter between them.
fn readSonyState(state: []const u8, are_triggers_first: bool) Gamepad {
    const triggers: []const u8 = if (are_triggers_first) state[4..6] else state[7..9];
    const buttons: []const u8 = if (are_triggers_first) state[7..10] else state[4..7];
    var pad: Gamepad = .{};
    pad.axes.set(.left_x, stickOfByte(state[0]));
    pad.axes.set(.left_y, stickOfByte(state[1]));
    pad.axes.set(.right_x, stickOfByte(state[2]));
    pad.axes.set(.right_y, stickOfByte(state[3]));
    setHat(&pad, hatOfPosition(buttons[0] & 0x0f));
    readButtons(&pad, buttons, &sony_buttons);
    pad.buttons.set(.left_trigger, triggerOfByte(triggers[0], buttons[1] & 0x04 != 0));
    pad.buttons.set(.right_trigger, triggerOfByte(triggers[1], buttons[1] & 0x08 != 0));
    return pad;
}

/// How long the full reports by radio are, and the packets that answer them; the last four bytes are a checksum.
const sony_radio_length: usize = 78;

/// The checksum of a report by radio, which counts the byte that Bluetooth puts before it: 0xa1 before what comes in,
/// 0xa2 before what goes out.
fn sonyChecksum(direction: u8, bytes: []const u8) u32 {
    var crc: Crc32 = .init();
    crc.update(&.{direction});
    crc.update(bytes);
    return crc.final();
}

fn hasSonyChecksum(report: []const u8) bool {
    const covered: []const u8 = report[0 .. sony_radio_length - 4];
    return readInt(u32, report[sony_radio_length - 4 ..][0..4], .little) == sonyChecksum(0xa1, covered);
}

/// A report of a Sony gamepad, understood.
const SonyReading = struct {
    pad: Gamepad,
    /// Whether it is a full report by radio, which a gamepad sends once it has been written to.
    is_full: bool = false,
    /// A DualSense's own clock, in thirds of a microsecond since it was switched on.
    clock: u32 = 0,
};

/// Reads a report of a Sony gamepad, its number first; null for one that says nothing of its buttons.
fn readSonyReport(model: SonyModel, report: []const u8) ?SonyReading {
    if (report.len < 10) {
        return null;
    }
    const number: u8 = report[0];
    if (number == 0x01) {
        // By cable the report has 64 bytes. By radio it has 10 until the gamepad is asked for more, which Windows fills
        // up with zeros to the length of the longest, 78.
        const is_full_length: bool = report.len == 64;
        const is_dongle_alone: bool = model == .dualshock_4 and is_full_length and report[31] & 0x04 != 0;
        if (is_dongle_alone) {
            // Sony's radio stick for the DualShock 4, with no gamepad switched on.
            return null;
        }
        return .{ .pad = readSonyState(report[1..], model == .dualsense and is_full_length) };
    }
    if (report.len < sony_radio_length) {
        return null;
    }
    if (model == .dualsense) {
        if (number != 0x31 or !hasSonyChecksum(report)) {
            return null;
        }
        const state: []const u8 = report[2..];
        return .{ .pad = readSonyState(state, true), .is_full = true, .clock = readInt(u32, state[27..31], .little) };
    }
    const has_buttons: bool = number >= 0x11 and number <= 0x19 and report[1] & 0x80 != 0;
    // The longer ones carry sound behind the first 78 bytes, and their checksum at another place.
    const is_damaged: bool = number == 0x11 and !hasSonyChecksum(report);
    if (!has_buttons or is_damaged) {
        return null;
    }
    return .{ .pad = readSonyState(report[3..], false), .is_full = true };
}

/// The colors by which the first players of a console know their gamepads, red, green and blue; the first four are the
/// PlayStation's own.
const player_colors = [_][3]u8{
    .{ 0x00, 0x00, 0x40 },
    .{ 0x40, 0x00, 0x00 },
    .{ 0x00, 0x40, 0x00 },
    .{ 0x20, 0x00, 0x20 },
    .{ 0x20, 0x10, 0x00 },
    .{ 0x00, 0x10, 0x10 },
    .{ 0x10, 0x10, 0x10 },
    .{ 0x20, 0x20, 0x00 },
};
/// The five white lights under a DualSense's touchpad, for each player: one, two, three, four and all five of them,
/// then the outer two, the inner three, and none.
const player_lights = [_]u8{ 0x04, 0x0a, 0x15, 0x1b, 0x1f, 0x11, 0x0e, 0x00 };

/// What a packet to a DualSense is for. A gamepad keeps what a packet does not name.
const DualSensePurpose = enum {
    /// Nothing: a packet that only makes it send full reports.
    wake,
    /// The motors' first packet after a pause, which takes them away from the sound that may drive them.
    motors_begin,
    motors,
    /// Ends the lights' own show for a new connection, without which they keep their color.
    lights_begin,
    lights,
};

/// A packet for a Sony gamepad, as many bytes of `buffer` as it has.
const PacketBuffer = [sony_radio_length]u8;

/// Puts the packet's number, and by radio its checksum, around the effects that `buffer` holds, and says how much of it
/// is the packet.
fn sealSonyPacket(
    buffer: *PacketBuffer,
    model: SonyModel,
    is_radio: bool,
    is_sony: bool,
) []const u8 {
    if (model == .dualsense) {
        if (!is_radio) {
            buffer[0] = 0x02;
            return buffer[0..48];
        }
        buffer[0..3].* = .{ 0x31, 0x00, 0x10 };
    } else if (is_radio and is_sony) {
        // The second byte also says how often it is to report: every 4 milliseconds.
        buffer[0..4].* = .{ 0x11, 0xc4, 0x00, 0x03 };
    } else {
        // Another maker's gamepad takes the cable's packet by radio too, with a checksum.
        buffer[0..2].* = .{ 0x05, 0x07 };
        if (!is_radio) {
            return buffer[0..32];
        }
        writeInt(u32, buffer[28..32], sonyChecksum(0xa2, buffer[0..28]), .little);
        return buffer[0..32];
    }
    const covered: []const u8 = buffer[0 .. sony_radio_length - 4];
    writeInt(u32, buffer[sony_radio_length - 4 ..], sonyChecksum(0xa2, covered), .little);
    return buffer;
}

/// Writes a DualSense's packet for one purpose. `has_new_motors`: since its firmware of 2021 it runs the motors at
/// their full strength by another bit; the older way runs them at twice what an Xbox gamepad would.
fn dualSensePacket(
    buffer: *PacketBuffer,
    is_radio: bool,
    purpose: DualSensePurpose,
    motors: Motors,
    has_new_motors: bool,
    slot: GamepadSlot,
) []const u8 {
    buffer.* = @splat(0);
    const effects: *[47]u8 = if (is_radio) buffer[3..50] else buffer[1..48];
    if (!motors.isStill()) {
        const heavy: u8 = motorByte(motors.low);
        const light: u8 = motorByte(motors.high);
        effects[0] |= 0x02;
        effects[2] = if (has_new_motors) light else light / 2;
        effects[3] = if (has_new_motors) heavy else heavy / 2;
        if (has_new_motors) {
            effects[38] |= 0x04;
        } else {
            effects[0] |= 0x01;
        }
    }
    switch (purpose) {
        .wake, .motors => {},
        .motors_begin => effects[0] |= 0x02,
        .lights_begin => effects[1] |= 0x08,
        .lights => {
            effects[1] |= 0x04 | 0x10;
            effects[43] = player_lights[slot % player_lights.len] | 0x20;
            effects[44..47].* = player_colors[slot % player_colors.len];
        },
    }
    return sealSonyPacket(buffer, .dualsense, is_radio, true);
}

/// Writes a DualShock 4's packet, which always says both how its motors run and which color it has.
fn dualShockPacket(
    buffer: *PacketBuffer,
    is_radio: bool,
    is_sony: bool,
    motors: Motors,
    slot: GamepadSlot,
) []const u8 {
    buffer.* = @splat(0);
    const effects: *[5]u8 = if (is_radio and is_sony) buffer[6..11] else buffer[4..9];
    effects[0] = motorByte(motors.high);
    effects[1] = motorByte(motors.low);
    effects[2..5].* = player_colors[slot % player_colors.len];
    return sealSonyPacket(buffer, .dualshock_4, is_radio, is_sony);
}

// ---- Nintendo ----

/// One axis of a stick of a Switch gamepad: the number it says at rest, and how far it has gone to each side, which
/// begins at a part of what the gamepad's own calibration says and grows as the stick is moved.
const SwitchAxis = struct {
    center: f32 = 2048,
    least: f32 = 1000,
    most: f32 = 1000,

    /// Where the stick is, from -1 to 1.
    fn place(axis: *SwitchAxis, raw: f32) f32 {
        const offset: f32 = raw - axis.center;
        if (offset < 0) {
            axis.least = @max(axis.least, -offset);
            return offset / axis.least;
        }
        axis.most = @max(axis.most, offset);
        return offset / axis.most;
    }
};

/// Left x, left y, right x, right y; up is positive.
const SwitchSticks = [4]SwitchAxis;

/// Two numbers of 12 bits, as a Switch gamepad packs them into three bytes.
fn unpackPair(bytes: *const [3]u8) [2]u16 {
    return .{
        bytes[0] | (@as(u16, bytes[1] & 0x0f) << 8),
        (bytes[1] >> 4) | (@as(u16, bytes[2]) << 4),
    };
}

/// One stick's calibration from the gamepad's memory: three pairs, whose order differs between the two sticks.
fn readStickCalibration(sticks: *SwitchSticks, is_right: bool, bytes: *const [9]u8) void {
    const pairs = [3][2]u16{ unpackPair(bytes[0..3]), unpackPair(bytes[3..6]), unpackPair(bytes[6..9]) };
    const above: [2]u16 = if (is_right) pairs[2] else pairs[0];
    const centers: [2]u16 = if (is_right) pairs[0] else pairs[1];
    const below: [2]u16 = if (is_right) pairs[1] else pairs[2];
    // Memory that nobody wrote has all its bits set.
    const unwritten: u16 = 0xfff;
    for (0..2) |index| {
        const axis: *SwitchAxis = &sticks[if (is_right) index + 2 else index];
        axis.center = if (centers[index] == unwritten) 2048 else _f32(centers[index]);
        const usual_reach: f32 = axis.center * 0.7;
        const reach_above: f32 = if (above[index] == unwritten) usual_reach else _f32(above[index]);
        const reach_below: f32 = if (below[index] == unwritten) usual_reach else _f32(below[index]);
        // A calibration of zero would make the smallest move the largest.
        axis.most = @max(reach_above * 0.7, 100);
        axis.least = @max(reach_below * 0.7, 100);
    }
}

const switch_buttons = [_]ButtonBit{
    .{ .byte = 0, .bit = 0x01, .button = .west },
    .{ .byte = 0, .bit = 0x02, .button = .north },
    .{ .byte = 0, .bit = 0x04, .button = .south },
    .{ .byte = 0, .bit = 0x08, .button = .east },
    .{ .byte = 0, .bit = 0x40, .button = .right_shoulder },
    .{ .byte = 0, .bit = 0x80, .button = .right_trigger },
    .{ .byte = 1, .bit = 0x01, .button = .back },
    .{ .byte = 1, .bit = 0x02, .button = .start },
    .{ .byte = 1, .bit = 0x04, .button = .right_stick },
    .{ .byte = 1, .bit = 0x08, .button = .left_stick },
    .{ .byte = 1, .bit = 0x10, .button = .guide },
    .{ .byte = 2, .bit = 0x01, .button = .dpad_down },
    .{ .byte = 2, .bit = 0x02, .button = .dpad_up },
    .{ .byte = 2, .bit = 0x04, .button = .dpad_right },
    .{ .byte = 2, .bit = 0x08, .button = .dpad_left },
    .{ .byte = 2, .bit = 0x40, .button = .left_shoulder },
    .{ .byte = 2, .bit = 0x80, .button = .left_trigger },
};

/// The short report's two bytes of buttons, which a gamepad sends by radio before it is asked for the full one.
const switch_short_buttons = [_]ButtonBit{
    .{ .byte = 0, .bit = 0x01, .button = .south },
    .{ .byte = 0, .bit = 0x02, .button = .east },
    .{ .byte = 0, .bit = 0x04, .button = .west },
    .{ .byte = 0, .bit = 0x08, .button = .north },
    .{ .byte = 0, .bit = 0x10, .button = .left_shoulder },
    .{ .byte = 0, .bit = 0x20, .button = .right_shoulder },
    .{ .byte = 0, .bit = 0x40, .button = .left_trigger },
    .{ .byte = 0, .bit = 0x80, .button = .right_trigger },
    .{ .byte = 1, .bit = 0x01, .button = .back },
    .{ .byte = 1, .bit = 0x02, .button = .start },
    .{ .byte = 1, .bit = 0x04, .button = .left_stick },
    .{ .byte = 1, .bit = 0x08, .button = .right_stick },
    .{ .byte = 1, .bit = 0x10, .button = .guide },
};

/// Exchanges A with B and X with Y: Nintendo's gamepads for old games, whose buttons do not stand in a diamond, are
/// read by their letters.
fn swapLetters(pad: *Gamepad) void {
    const south: f32 = pad.buttons.get(.south);
    const west: f32 = pad.buttons.get(.west);
    pad.buttons.set(.south, pad.buttons.get(.east));
    pad.buttons.set(.east, south);
    pad.buttons.set(.west, pad.buttons.get(.north));
    pad.buttons.set(.north, west);
}

/// Reads a Switch gamepad's full report (0x30, or 0x31, which has more behind it), its number first; null for another.
/// A Joy-Con's is read as the half of a gamepad that it is when held upright.
fn readSwitchReport(sticks: *SwitchSticks, part: Part, report: []const u8) ?Reading {
    const is_full: bool = report.len >= 12 and (report[0] == 0x30 or report[0] == 0x31);
    if (!is_full) {
        return null;
    }
    var reading: Reading = .{};
    readButtons(&reading.pad, report[3..6], &switch_buttons);
    const left: [2]u16 = unpackPair(report[6..9]);
    const right: [2]u16 = unpackPair(report[9..12]);
    if (part != .right_half) {
        reading.pad.axes.set(.left_x, sticks[0].place(_f32(left[0])));
        reading.pad.axes.set(.left_y, -sticks[1].place(_f32(left[1])));
    }
    if (part != .left_half) {
        reading.pad.axes.set(.right_x, sticks[2].place(_f32(right[0])));
        reading.pad.axes.set(.right_y, -sticks[3].place(_f32(right[1])));
    }
    if (part != .whole) {
        const rail: u8 = if (part == .left_half) report[5] else report[3];
        reading.is_rail_right_down = rail & 0x10 != 0;
        reading.is_rail_left_down = rail & 0x20 != 0;
    }
    return reading;
}

/// Reads the short report (0x3f) of a whole gamepad: two bytes of buttons, a hat, and four numbers of 16 bits for the
/// sticks, whose middle is 0x8000, down positive.
fn readShortSwitchReport(sticks: *SwitchSticks, report: []const u8) ?Reading {
    if (report.len < 12 or report[0] != 0x3f) {
        return null;
    }
    var reading: Reading = .{};
    readButtons(&reading.pad, report[1..3], &switch_short_buttons);
    setHat(&reading.pad, hatOfPosition(report[3]));
    for (enumValues(GamepadAxis), 0..) |axis, index| {
        const raw: u16 = readInt(u16, report[4 + index * 2 ..][0..2], .little);
        reading.pad.axes.set(axis, sticks[index].place(_f32(raw)));
    }
    return reading;
}

/// A motor's strength, from 0 to 1, as the number from 0 to 100 that a Switch gamepad counts it in: a logarithmic
/// scale, with 32 steps for the last doubling, 16 for the one before it, and 4 for each below.
fn switchStrength(strength: f32) u8 {
    if (strength <= 0) {
        return 0;
    }
    const doublings: f32 = log2(@min(strength, 1));
    const step: f32 = if (strength > 0.23)
        100 + 32 * doublings
    else if (strength > 0.1175)
        65.5 + 16 * doublings
    else
        27.6 + 4 * doublings;
    return @round(clamp(step, 1, 100));
}

/// The four bytes that run one side's motor: a high and a low tone, each with a frequency - always the same two here -
/// and a strength, whose bits share bytes.
fn switchMotor(motors: Motors) [4]u8 {
    if (motors.isStill()) {
        return .{ 0x00, 0x01, 0x40, 0x40 };
    }
    const high_frequency: u8 = 0x74;
    const low_frequency: u8 = 0x3d;
    const high_step: u8 = switchStrength(motors.high);
    const low_step: u8 = switchStrength(motors.low);
    const low_step_is_odd: u8 = low_step & 1;
    return .{ high_frequency, high_step * 2, low_frequency | (low_step_is_odd << 7), 0x40 + low_step / 2 };
}

// ---- A talk with one gamepad ----

/// Who a gamepad is, as its talk finds out.
pub const Introduction = struct {
    kind: GamepadKind,
    part: Part = .whole,
    /// Its hardware address, where it has one: the same by cable and by radio.
    address: ?[6]u8 = null,
    /// Its own name, where its kind does not say it.
    name: []const u8 = "",
};

/// How long a read waits for a report before the talk looks at the motors again, in milliseconds.
const listen_ms: u32 = 8;
/// How long a gamepad that reports all the time may be silent before nobody counts on it any more.
const silence_ms: u64 = 1000;
/// How often the motors are told the same again while they run: some stop by themselves.
const motors_again_ms: u64 = 2000;

/// What a Sony gamepad can do beside its buttons.
const SonyAbilities = struct { has_motors: bool, has_lights: bool };

/// Asks another maker's gamepad for PlayStations what it has; Sony's own have both. Motors and lights are only written
/// to where they are: one of the others hangs after such a packet.
fn askSonyAbilities(link: anytype, model: SonyModel) SonyAbilities {
    if (link.vendor == sony) {
        return .{ .has_motors = true, .has_lights = true };
    }
    const pdp: u16 = 0x0e6f;
    const razer: u16 = 0x1532;
    const hangs_when_written_to: bool = link.vendor == pdp and (link.product == 0x0203 or link.product == 0x0207);
    if (hangs_when_written_to) {
        return .{ .has_motors = false, .has_lights = false };
    }
    var buffer: [64]u8 = @splat(0);
    buffer[0] = 0x03;
    const signature: u8 = if (model == .dualsense) 0x28 else 0x27;
    if (link.feature(&buffer)) |answer| {
        if (answer.len == 48 and answer[2] == signature) {
            return .{ .has_motors = answer[4] & 0x08 != 0, .has_lights = answer[4] & 0x04 != 0 };
        }
    }
    return .{ .has_motors = model == .dualshock_4 and link.vendor == razer, .has_lights = false };
}

/// Reads a Sony gamepad's hardware address by cable; by radio its system knows it, and asking would make the gamepad
/// change its reports.
fn askSonyAddress(link: anytype, model: SonyModel) ?[6]u8 {
    if (link.is_radio or link.vendor != sony) {
        return null;
    }
    var buffer: [64]u8 = @splat(0);
    buffer[0] = if (model == .dualsense) 0x09 else 0x12;
    const answer: []const u8 = link.feature(&buffer) orelse return null;
    if (answer.len < 7) {
        return null;
    }
    // The last byte of the address comes first.
    const address: [6]u8 = .{ answer[6], answer[5], answer[4], answer[3], answer[2], answer[1] };
    return if (eql(u8, &address, &@as([6]u8, @splat(0)))) null else address;
}

/// Whether a DualSense runs its motors the newer way: its firmware is of 2.24 or later, or does not say.
fn hasNewMotors(link: anytype) bool {
    const edge: u16 = 0x0df2;
    if (link.vendor != sony) {
        return false;
    }
    if (link.is_radio or link.product == edge) {
        return true;
    }
    var buffer: [64]u8 = @splat(0);
    buffer[0] = 0x20;
    const answer: []const u8 = link.feature(&buffer) orelse return true;
    if (answer.len < 46) {
        return true;
    }
    const firmware: u16 = readInt(u16, answer[44..46], .little);
    return firmware == 0 or firmware >= 0x0224;
}

/// The talk with a DualShock 4 or a DualSense. By cable it says all it knows at once. By radio it sends short reports,
/// with everything an app needs, until it is written to; then full ones, which other programs that read it as a plain
/// gamepad do not understand until it connects anew - so it is written to only once an app runs its motors.
fn converseSony(link: anytype, model: SonyModel) void {
    const abilities: SonyAbilities = askSonyAbilities(link, model);
    const has_new_motors: bool = model == .dualsense and hasNewMotors(link);
    link.introduce(.{
        .kind = if (model == .dualsense) .playstation_5 else .playstation_4,
        .address = askSonyAddress(link, model),
    });
    const is_sony: bool = link.vendor == sony;
    // The show of the lights for a new connection by radio takes this long on a DualSense's own clock.
    const lights_show_over: u32 = 10_200_000;
    var packet: PacketBuffer = undefined;
    var buffer: [128]u8 = undefined;
    var takes_packets: bool = !link.is_radio;
    var are_lights_free: bool = !link.is_radio or model == .dualshock_4;
    var lit_slot: ?GamepadSlot = null;
    var sent: Motors = .{};
    var sent_at: u64 = 0;
    // When it will have changed over to full reports, and takes the next packet.
    var ready_at: u64 = 0;
    var heard_at: u64 = link.milliseconds();
    var is_silent: bool = false;
    while (link.isWanted()) {
        const report: ?[]const u8 = link.read(&buffer, listen_ms) catch return;
        const now: u64 = link.milliseconds();
        if (report) |bytes| {
            if (readSonyReport(model, bytes)) |reading| {
                if (is_silent and !reading.is_full) {
                    // It was switched off, and has forgotten all it was told.
                    takes_packets = false;
                    are_lights_free = model == .dualshock_4;
                    lit_slot = null;
                    sent = .{};
                }
                heard_at = now;
                is_silent = false;
                link.tell(.{ .pad = reading.pad });
                if (reading.is_full) {
                    takes_packets = true;
                    if (!are_lights_free and reading.clock >= lights_show_over) {
                        link.write(dualSensePacket(&packet, link.is_radio, .lights_begin, sent, has_new_motors, 0));
                        are_lights_free = true;
                    }
                }
            }
        }
        // By radio nothing says that a gamepad was switched off or carried away. A DualShock 4 in its short reports may
        // be another maker's, which speaks only when something changes.
        const always_speaks: bool = model == .dualsense or (takes_packets and is_sony);
        if (link.is_radio and always_speaks and !is_silent and now - heard_at >= silence_ms) {
            is_silent = true;
            link.silence();
            if (takes_packets) {
                // A packet without its checksum changes nothing in the gamepad, and makes the system notice that it is
                // gone.
                packet = @splat(0);
                packet[0] = if (model == .dualsense) 0x31 else 0x11;
                packet[1] = if (model == .dualsense) 0x02 else 0xc0;
                link.write(&packet);
            }
        }
        if (is_silent or now < ready_at) {
            continue;
        }
        const wanted: Motors = link.motors();
        const slot: ?GamepadSlot = link.slot();
        const is_due: bool = !sent.isStill() and now - sent_at >= motors_again_ms;
        const has_motor_news: bool = abilities.has_motors and (!wanted.isSame(sent) or is_due);
        const can_light: bool = abilities.has_lights and are_lights_free and takes_packets;
        const has_light_news: bool = can_light and slot != null and lit_slot != slot;
        if (!has_motor_news and !has_light_news) {
            continue;
        }
        const player: GamepadSlot = slot orelse lit_slot orelse 0;
        if (model == .dualshock_4) {
            link.write(dualShockPacket(&packet, link.is_radio, is_sony, wanted, player));
            lit_slot = slot;
        } else {
            if (!takes_packets) {
                link.write(dualSensePacket(&packet, link.is_radio, .wake, .{}, has_new_motors, player));
                takes_packets = true;
                ready_at = now + 10;
                continue;
            }
            if (has_motor_news) {
                if (sent.isStill()) {
                    link.write(dualSensePacket(&packet, link.is_radio, .motors_begin, .{}, has_new_motors, player));
                }
                link.write(dualSensePacket(&packet, link.is_radio, .motors, wanted, has_new_motors, player));
            }
            if (has_light_news) {
                link.write(dualSensePacket(&packet, link.is_radio, .lights, wanted, has_new_motors, player));
                lit_slot = slot;
            }
        }
        takes_packets = true;
        sent = wanted;
        sent_at = now;
    }
    if (!sent.isStill()) {
        const player: GamepadSlot = lit_slot orelse 0;
        link.write(if (model == .dualsense)
            dualSensePacket(&packet, link.is_radio, .motors, .{}, has_new_motors, player)
        else
            dualShockPacket(&packet, link.is_radio, is_sony, .{}, player));
    }
}

const switch_pro_product: u16 = 0x2009;
const joycon_left_product: u16 = 0x2006;
const joycon_right_product: u16 = 0x2007;
const super_nintendo_product: u16 = 0x2017;
const nintendo_64_product: u16 = 0x2019;
const genesis_product: u16 = 0x201e;

/// The command, by cable, to report by cable from now on, and not by radio.
const speak_by_cable: u8 = 0x04;

/// What a Switch gamepad says of itself.
const SwitchAbout = struct { type_byte: u8 = 0, address: ?[6]u8 = null };

/// The talk with a gamepad for the Switch: questions with answers, which come among its reports.
fn SwitchTalk(comptime Link: type) type {
    return struct {
        link: Link,
        /// Counts the packets sent, from 0 to 15.
        packet_number: u8 = 0,
        motors: Motors = .{},
        buffer: [128]u8 = undefined,

        const Talk = @This();

        const Error = error{Gone};

        /// Sends a packet, filled up with zeros to the length that the connection wants.
        fn send(talk: *Talk, bytes: []const u8) void {
            var packet: [64]u8 = @splat(0);
            @memcpy(packet[0..bytes.len], bytes);
            const packet_len: usize = if (talk.link.is_radio) 49 else 64;
            talk.link.write(packet[0..packet_len]);
        }

        /// How often a question is asked before it counts as not understood: the charging grip is slow.
        fn mostTries(talk: *const Talk) usize {
            return if (talk.link.product == charging_grip_product) 20 else 5;
        }

        fn tellCable(talk: *Talk, command: u8) void {
            talk.send(&.{ 0x80, command });
        }

        /// Asks the part of the gamepad that minds its cable; null when no answer came.
        fn askCable(talk: *Talk, command: u8) Error!?[]const u8 {
            for (0..talk.mostTries()) |_| {
                talk.send(&.{ 0x80, command });
                const until: u64 = talk.link.milliseconds() + 100;
                while (talk.link.milliseconds() < until) {
                    const report: []const u8 = try talk.link.read(&talk.buffer, listen_ms) orelse continue;
                    if (report.len >= 10 and report[0] == 0x81 and report[1] == command) {
                        return report;
                    }
                }
            }
            return null;
        }

        /// Asks the gamepad itself, and gives what stands behind the question's number in its answer, ten bytes at
        /// least; null when none came.
        fn ask(talk: *Talk, question: u8, data: []const u8) Error!?[]const u8 {
            for (0..talk.mostTries()) |_| {
                talk.sendQuestion(question, data);
                const until: u64 = talk.link.milliseconds() + 100;
                while (talk.link.milliseconds() < until) {
                    const report: []const u8 = try talk.link.read(&talk.buffer, listen_ms) orelse continue;
                    const is_yes: bool = report.len >= 25 and report[0] == 0x21 and report[13] & 0x80 != 0;
                    if (!is_yes or report[14] != question) {
                        continue;
                    }
                    const answer: []const u8 = report[15..];
                    // An answer from its memory begins with the address asked for: an older question's is passed over.
                    const reads_memory: bool = question == 0x10;
                    if (reads_memory and !eql(u8, answer[0..data.len], data)) {
                        continue;
                    }
                    return answer;
                }
            }
            return null;
        }

        /// Sends a question without waiting for its answer. Every question also says how the motors run.
        fn sendQuestion(talk: *Talk, question: u8, data: []const u8) void {
            var packet: [48]u8 = @splat(0);
            packet[0] = 0x01;
            packet[1] = talk.packet_number;
            packet[2..6].* = switchMotor(talk.motors);
            packet[6..10].* = switchMotor(talk.motors);
            packet[10] = question;
            @memcpy(packet[11..][0..data.len], data);
            talk.packet_number = (talk.packet_number + 1) & 0x0f;
            talk.send(&packet);
        }

        fn sendMotors(talk: *Talk, motors: Motors) void {
            var packet: [10]u8 = undefined;
            packet[0] = 0x10;
            packet[1] = talk.packet_number;
            packet[2..6].* = switchMotor(motors);
            packet[6..10].* = switchMotor(motors);
            talk.motors = motors;
            talk.packet_number = (talk.packet_number + 1) & 0x0f;
            talk.send(&packet);
        }

        /// Reads a piece of the gamepad's memory.
        fn askMemory(
            talk: *Talk,
            address: u32,
            comptime length: u8,
        ) Error!?*const [length]u8 {
            var question: [5]u8 = undefined;
            writeInt(u32, question[0..4], address, .little);
            question[4] = length;
            const answer: []const u8 = try talk.ask(0x10, &question) orelse return null;
            if (answer.len < question.len + length) {
                return null;
            }
            return answer[question.len..][0..length];
        }

        /// Reads both sticks' calibration: a person's own, where the console kept one, else the factory's.
        fn askSticks(talk: *Talk, sticks: *SwitchSticks) Error!void {
            if (try talk.askMemory(0x603d, 18)) |factory| {
                readStickCalibration(sticks, false, factory[0..9]);
                readStickCalibration(sticks, true, factory[9..18]);
            }
            const own: *const [22]u8 = try talk.askMemory(0x8010, 22) orelse return;
            if (own[0] == 0xb2 and own[1] == 0xa1) {
                readStickCalibration(sticks, false, own[2..11]);
            }
            if (own[11] == 0xb2 and own[12] == 0xa1) {
                readStickCalibration(sticks, true, own[13..22]);
            }
        }

        /// Greets it, and asks what it is; null when it does not answer.
        fn begin(talk: *Talk) Error!?SwitchAbout {
            if (talk.link.is_radio) {
                const answer: []const u8 = try talk.ask(0x02, &.{}) orelse return null;
                return .{ .type_byte = answer[2], .address = answer[4..10].* };
            }
            var about: SwitchAbout = .{};
            if (try talk.askCable(0x01)) |answer| {
                // The last byte of the address comes first.
                const address: [6]u8 = .{ answer[9], answer[8], answer[7], answer[6], answer[5], answer[4] };
                about = .{ .type_byte = answer[3], .address = address };
            }
            if (try talk.askCable(0x02) == null) {
                return null;
            }
            // Three megabits a second instead of one, and the greeting again at that speed. Some do without either.
            _ = try talk.askCable(0x03);
            _ = try talk.askCable(0x02);
            talk.tellCable(speak_by_cable);
            return about;
        }

        /// Waits for a report of any kind. By cable no longer than a second: a gamepad that was not greeted says
        /// nothing there.
        fn waitForReport(talk: *Talk) Error!bool {
            const began_at: u64 = talk.link.milliseconds();
            while (talk.link.isWanted()) {
                if (try talk.link.read(&talk.buffer, 100) != null) {
                    return true;
                }
                if (!talk.link.is_radio and talk.link.milliseconds() - began_at >= 1000) {
                    return false;
                }
            }
            return false;
        }
    };
}

/// What a Switch gamepad says it is, by the byte in its answer; the product's number tells where it does not say.
fn switchPart(type_byte: u8, product: u16, is_first_in_grip: bool) Part {
    return switch (type_byte) {
        1 => .left_half,
        2 => .right_half,
        0 => switch (product) {
            joycon_left_product => .left_half,
            joycon_right_product => .right_half,
            charging_grip_product => if (is_first_in_grip) .right_half else .left_half,
            else => .whole,
        },
        else => .whole,
    };
}

/// Hears a Switch gamepad out, its questions answered, until it is silent for long - true: it may come back, and has to
/// be asked everything again - or gone, false.
fn listenToSwitch(
    link: anytype,
    talk: anytype,
    part: Part,
    sticks: *SwitchSticks,
) bool {
    const reads_letters: bool = link.vendor == nintendo and
        (link.product == nintendo_64_product or link.product == genesis_product);
    var short_sticks: SwitchSticks = @splat(.{ .center = 32768, .least = 16384, .most = 16384 });
    var buffer: [128]u8 = undefined;
    var heard_at: u64 = link.milliseconds();
    var full_at: u64 = heard_at;
    var nudged_at: u64 = heard_at;
    var motors_at: u64 = 0;
    var lit_slot: ?GamepadSlot = null;
    var is_silent: bool = false;
    while (link.isWanted()) {
        const report: ?[]const u8 = link.read(&buffer, listen_ms) catch return false;
        const now: u64 = link.milliseconds();
        if (report) |bytes| {
            heard_at = now;
            is_silent = false;
            const full: ?Reading = readSwitchReport(sticks, part, bytes);
            const short: ?Reading = if (part == .whole) readShortSwitchReport(&short_sticks, bytes) else null;
            if (full != null) {
                full_at = now;
            }
            if (full orelse short) |reading| {
                var told: Reading = reading;
                if (reads_letters) {
                    swapLetters(&told.pad);
                }
                link.tell(told);
            }
        }
        if (now - heard_at >= silence_ms and !is_silent) {
            is_silent = true;
            link.silence();
        }
        if (now - heard_at >= 3 * silence_ms) {
            return true;
        }
        // Another program may have sent it back to sleep, or to its short reports.
        const is_in_grip: bool = link.product == charging_grip_product;
        const has_stopped: bool = now - full_at >= 100 and now - nudged_at >= 100;
        if (has_stopped and !link.is_radio and !is_in_grip) {
            nudged_at = now;
            talk.tellCable(speak_by_cable);
        }
        const speaks_short: bool = heard_at > full_at + silence_ms and now - nudged_at >= silence_ms;
        if (speaks_short and link.is_radio) {
            nudged_at = now;
            talk.sendQuestion(0x03, &.{0x30});
        }
        if (is_silent) {
            continue;
        }
        const slot: ?GamepadSlot = link.slot();
        if (slot != lit_slot) {
            // The lights that the console shows its first eight players.
            const patterns = [_]u8{ 0x01, 0x03, 0x07, 0x0f, 0x09, 0x05, 0x0d, 0x06 };
            talk.sendQuestion(0x30, &.{patterns[(slot orelse 0) % patterns.len]});
            lit_slot = slot;
        }
        // The motors run on for a moment by themselves, so they are told again and again, though never too often.
        const wanted: Motors = link.motors();
        const has_news: bool = !wanted.isSame(talk.motors);
        const waited: u64 = now - motors_at;
        if ((has_news and waited >= 30) or (!wanted.isStill() and waited >= 50)) {
            talk.sendMotors(wanted);
            motors_at = now;
        }
    }
    if (!talk.motors.isStill()) {
        talk.sendMotors(.{});
    }
    return false;
}

/// The talk with a gamepad for the Switch. By cable it says nothing before a greeting; by radio it sends a short report
/// when something changes. Asked for it, it sends the full one all the time. False for one that speaks and does not
/// answer: a plain gamepad after all.
fn converseNintendo(link: anytype) bool {
    var talk: SwitchTalk(@TypeOf(link)) = .{ .link = link };
    // How often it spoke, and gave no answer.
    var deaf_count: usize = 0;
    // Once for each time it comes: a gamepad that was away has forgotten what it was asked.
    while (link.isWanted()) {
        const about: SwitchAbout = (talk.begin() catch return true) orelse {
            if (talk.waitForReport() catch return true) {
                deaf_count += 1;
            }
            if (deaf_count == 3) {
                return false;
            }
            continue;
        };
        const part: Part = switchPart(about.type_byte, link.product, link.is_first_interface);
        link.introduce(.{
            .kind = switch (part) {
                .whole => .switch_pro,
                .left_half => .joycon_left,
                .right_half => .joycon_right,
            },
            .part = part,
            .address = about.address,
            .name = switch (link.product) {
                nintendo_64_product => "N64 Controller",
                genesis_product => "Genesis Controller",
                super_nintendo_product => "SNES Controller",
                else => displayName(link.vendor, link.given_name),
            },
        });
        var sticks: SwitchSticks = @splat(.{});
        talk.askSticks(&sticks) catch return true;
        // Its motors on, and full reports from now on.
        _ = talk.ask(0x48, &.{1}) catch return true;
        _ = talk.ask(0x03, &.{0x30}) catch return true;
        if (!link.is_radio) {
            talk.tellCable(speak_by_cable);
        }
        if (!listenToSwitch(link, &talk, part, &sticks)) {
            return true;
        }
    }
    return true;
}

/// Google's Stadia gamepad: a plain one, whose motors take one simple packet.
fn stadiaPacket(motors: Motors) [5]u8 {
    var packet: [5]u8 = undefined;
    packet[0] = 0x05;
    writeInt(u16, packet[1..3], @round(clamp(motors.low, 0, 1) * 65535), .little);
    writeInt(u16, packet[3..5], @round(clamp(motors.high, 0, 1) * 65535), .little);
    return packet;
}

/// The talk with a gamepad of another maker: it speaks, and its system knows how to read its numbers.
fn conversePlain(link: anytype) void {
    const is_stadia: bool = link.vendor == 0x18d1 and link.product == 0x9400;
    var buffer: [128]u8 = undefined;
    var sent: Motors = .{};
    link.introduce(.{ .kind = link.kind, .name = displayName(link.vendor, link.given_name) });
    while (link.isWanted()) {
        const report: ?[]const u8 = link.read(&buffer, 2 * listen_ms) catch return;
        if (report) |bytes| {
            if (link.readPlain(bytes)) |pad| {
                link.tell(.{ .pad = pad });
            }
        }
        const wanted: Motors = link.motors();
        if (is_stadia and !wanted.isSame(sent)) {
            sent = wanted;
            link.write(&stadiaPacket(wanted));
        }
    }
    if (is_stadia and !sent.isStill()) {
        link.write(&stadiaPacket(.{}));
    }
}

/// Whether a gamepad speaks as a Switch gamepad does: Nintendo's own, and the wireless ones made after them. The ones
/// with a cable that other makers sell for the Switch are plain gamepads.
fn speaksNintendo(vendor: u16, product: u16) bool {
    const makes = [_]struct { vendor: u16, product: u16 }{
        .{ .vendor = nintendo, .product = switch_pro_product },
        .{ .vendor = nintendo, .product = joycon_left_product },
        .{ .vendor = nintendo, .product = joycon_right_product },
        .{ .vendor = nintendo, .product = charging_grip_product },
        .{ .vendor = nintendo, .product = super_nintendo_product },
        .{ .vendor = nintendo, .product = nintendo_64_product },
        .{ .vendor = nintendo, .product = genesis_product },
        .{ .vendor = 0x0f0d, .product = 0x00f6 },
        .{ .vendor = 0x0e6f, .product = 0x0186 },
        .{ .vendor = 0x0e6f, .product = 0x018c },
    };
    for (makes) |make| {
        if (make.vendor == vendor and make.product == product) {
            return true;
        }
    }
    return false;
}

/// Talks with one gamepad until it is gone or nobody wants it any more: greets it, asks what has to be asked, hears its
/// reports, and runs its motors and lights in between. `link` is the platform's line to it, a pointer to something
/// with:
///
///     vendor, product: u16         its maker's numbers
///     kind: GamepadKind            what it is, by those numbers (`kindOf`) or by what the platform knows beside them
///     is_radio: bool               connected by Bluetooth, not by a cable
///     is_first_interface: bool     the first of the gamepads behind one cable, in the Joy-Cons' charging grip
///     given_name: []const u8       what it calls itself, or nothing
///     read(buffer, milliseconds) error{Gone}!?[]const u8     its next report, the number first; null when none came
///     write(packet) void           a report to it, the number first
///     feature(buffer) ?[]const u8  asks for the report whose number stands in the buffer, and gives it
///     readPlain(report) ?Gamepad   a report understood by what the gamepad told its system about its reports
///     milliseconds() u64           a clock
///     introduce(Introduction) void who it is, before it is first told of
///     tell(Reading) void           what it says now
///     silence() void               it does not speak any more, and may again
///     motors() Motors              how its motors should run now
///     slot() ?GamepadSlot          where it sits, for its lights
///     isWanted() bool              false when the program ends
pub fn converse(link: anytype) void {
    if (speaksNintendo(link.vendor, link.product)) {
        if (converseNintendo(link)) {
            return;
        }
        conversePlain(link);
        return;
    }
    switch (link.kind) {
        .playstation_4 => converseSony(link, .dualshock_4),
        .playstation_5 => converseSony(link, .dualsense),
        else => conversePlain(link),
    }
}

// ---- Who sits where ----

/// How many gamepads can be known at one time: more than there are slots, since two Joy-Cons share one, as do the cable
/// and the radio of one gamepad.
pub const most_devices: usize = 2 * gamepad_slots;

/// The gamepads that a platform has found, what each said last, and the slots they sit in. A platform whose threads
/// talk with gamepads holds its own lock around every call.
pub const Pool = struct {
    devices: [most_devices]Device = @splat(.{}),
    seats: [gamepad_slots]Seat = @splat(.{}),

    const Device = struct {
        /// Whether the place is given to a gamepad (`arrive`).
        is_taken: bool = false,
        /// Whether it has said something, and is not silent since.
        is_heard: bool = false,
        /// Who it is (`identify`).
        id: u32 = 0,
        is_radio: bool = false,
        part: Part = .whole,
        reading: Reading = .{},
        /// How far down each button was that went down since the app last looked, so that a tap between two frames is
        /// not lost.
        taps: EnumArray(GamepadButton, f32) = .initFill(0),
        motors: Motors = .{},
        /// When the motors are to stop, on the platform's clock.
        motors_until_ms: u64 = 0,
    };

    /// A slot, and who has it: one gamepad, or a left and a right Joy-Con.
    const Seat = struct {
        is_taken: bool = false,
        is_pair: bool = false,
        /// Whether a Joy-Con here was taken out of its pair on purpose, and joins nobody who comes.
        stays_alone: bool = false,
        /// Who sits here, or sat here last: by `Part`, a whole gamepad or a left half in the first place, a right half
        /// in the second.
        ids: [2]u32 = .{ 0, 0 },
        /// Who the app is told that it is: whoever of the two came first.
        id: u32 = 0,

        fn has(seat: Seat, id: u32) bool {
            return seat.ids[0] == id or seat.ids[1] == id;
        }
    };

    /// Which of a seat's two places a part takes.
    fn placeOf(part: Part) usize {
        return if (part == .right_half) 1 else 0;
    }

    /// The id for a gamepad at `index` that calls itself `id`. One gamepad may be connected by cable and by radio at a
    /// time; two that come the same way and say the same are two, whose makers gave them one number.
    fn distinctId(pool: *const Pool, index: usize, id: u32, is_radio: bool) u32 {
        var distinct: u32 = id;
        for (0..most_devices) |_| {
            const is_used: bool = for (&pool.devices, 0..) |*other, other_index| {
                if (other_index != index and other.is_taken and other.id == distinct and other.is_radio == is_radio) {
                    break true;
                }
            } else false;
            if (!is_used) {
                break;
            }
            distinct = @max(distinct +% 1, 1);
        }
        return distinct;
    }

    /// A place for a gamepad just found, or null when there is none left. Nobody is shown it before it speaks (`tell`).
    pub fn arrive(pool: *Pool, id: u32, is_radio: bool) ?usize {
        for (&pool.devices, 0..) |*device, index| {
            if (!device.is_taken) {
                const own_id: u32 = pool.distinctId(index, id, is_radio);
                device.* = .{ .is_taken = true, .id = own_id, .is_radio = is_radio };
                return index;
            }
        }
        return null;
    }

    /// Says what a gamepad is, once that is known, and who, where its address was found.
    pub fn introduce(pool: *Pool, index: usize, about: Introduction) void {
        const device: *Device = &pool.devices[index];
        device.part = about.part;
        device.reading.pad.kind = about.kind;
        device.reading.pad.setName(if (about.name.len > 0) about.name else kindName(about.kind));
        if (about.address) |address| {
            device.id = pool.distinctId(index, identify(&address), device.is_radio);
        }
    }

    /// Takes what a gamepad says now.
    pub fn tell(pool: *Pool, index: usize, reading: Reading) void {
        const device: *Device = &pool.devices[index];
        for (enumValues(GamepadButton)) |button| {
            const before: f32 = device.reading.pad.buttons.get(button);
            const now: f32 = reading.pad.buttons.get(button);
            if (before < down_from and now >= down_from and device.is_heard) {
                device.taps.set(button, now);
            }
        }
        device.reading.pad.buttons = reading.pad.buttons;
        device.reading.pad.axes = reading.pad.axes;
        device.reading.is_rail_left_down = reading.is_rail_left_down;
        device.reading.is_rail_right_down = reading.is_rail_right_down;
        device.is_heard = true;
    }

    /// Takes back what a gamepad said: it is out of reach, or asleep.
    pub fn silence(pool: *Pool, index: usize) void {
        const device: *Device = &pool.devices[index];
        device.is_heard = false;
        device.motors = .{};
    }

    /// Gives back the place of a gamepad that is gone.
    pub fn leave(pool: *Pool, index: usize) void {
        pool.devices[index] = .{};
    }

    /// Whether the app gets this gamepad's own words: of one that is connected twice, the cable's.
    fn isSpeaker(pool: *const Pool, index: usize) bool {
        const device: *const Device = &pool.devices[index];
        if (!device.is_heard) {
            return false;
        }
        for (&pool.devices, 0..) |*other, other_index| {
            const is_twin: bool = other_index != index and other.is_heard and other.id == device.id;
            const is_better: bool = (device.is_radio and !other.is_radio) or
                (device.is_radio == other.is_radio and other_index < index);
            if (is_twin and is_better) {
                return false;
            }
        }
        return true;
    }

    /// Where a gamepad sits, or null for one that found no slot.
    pub fn slotOf(pool: *const Pool, index: usize) ?GamepadSlot {
        const device: *const Device = &pool.devices[index];
        if (!device.is_taken or device.id == 0) {
            return null;
        }
        for (&pool.seats, 0..) |*seat, slot| {
            if (seat.is_taken and seat.has(device.id)) {
                return @intCast(slot);
            }
        }
        return null;
    }

    fn isHere(pool: *const Pool, id: u32) bool {
        for (&pool.devices) |*device| {
            if (device.is_heard and device.id == id) {
                return true;
            }
        }
        return false;
    }

    /// The gamepad heard with this id, or null.
    fn speakerOf(pool: *const Pool, id: u32) ?*const Device {
        for (&pool.devices, 0..) |*device, index| {
            if (id != 0 and device.id == id and pool.isSpeaker(index)) {
                return device;
            }
        }
        return null;
    }

    /// Seats a gamepad by itself, on the first slot that is free.
    fn seatAlone(pool: *Pool, device: *const Device, stays_alone: bool) void {
        for (&pool.seats) |*seat| {
            if (!seat.is_taken) {
                seat.* = .{ .is_taken = true, .stays_alone = stays_alone, .id = device.id };
                seat.ids[placeOf(device.part)] = device.id;
                return;
            }
        }
    }

    /// The seat where a Joy-Con's other half is without it, or null.
    fn seatOfOtherHalf(pool: *Pool, device: *const Device) ?*Seat {
        if (device.part == .whole) {
            return null;
        }
        const other_part: Part = if (device.part == .left_half) .right_half else .left_half;
        for (&pool.seats) |*seat| {
            const other: *const Device = pool.speakerOf(seat.ids[placeOf(other_part)]) orelse continue;
            const has_room: bool = !seat.stays_alone and !pool.isHere(seat.ids[placeOf(device.part)]);
            if (seat.is_taken and has_room and other.part == other_part) {
                return seat;
            }
        }
        return null;
    }

    /// Seats a gamepad that has just come: on the slot it had before, while nobody else took it; a Joy-Con beside its
    /// other half; anybody else on the first slot that is free.
    fn seatNewcomer(pool: *Pool, device: *const Device) void {
        for (&pool.seats) |*seat| {
            if (!seat.is_taken and seat.has(device.id)) {
                seat.is_taken = true;
                return;
            }
        }
        if (pool.seatOfOtherHalf(device)) |seat| {
            seat.is_pair = true;
            seat.ids[placeOf(device.part)] = device.id;
            return;
        }
        pool.seatAlone(device, false);
    }

    /// Both small buttons on a Joy-Con's rail held: as on the console, "I hold this one by itself".
    fn asksToBeAlone(device: *const Device) bool {
        return device.reading.is_rail_left_down and device.reading.is_rail_right_down;
    }

    /// Whether a Joy-Con that sits by itself has both its shoulder button and its trigger held. With another's too that
    /// says, as the console asks it, "these two are one".
    fn asksToBePaired(pool: *const Pool, seat: *const Seat, part: Part) bool {
        const device: *const Device = pool.speakerOf(seat.ids[placeOf(part)]) orelse return false;
        if (!seat.is_taken or seat.is_pair or device.part != part) {
            return false;
        }
        const pad: *const Gamepad = &device.reading.pad;
        const shoulder: GamepadButton = if (part == .left_half) .left_shoulder else .right_shoulder;
        const trigger: GamepadButton = if (part == .left_half) .left_trigger else .right_trigger;
        return pad.buttons.get(shoulder) >= down_from and pad.buttons.get(trigger) >= down_from;
    }

    /// Takes a pair of Joy-Cons apart, and puts two together, as their buttons ask.
    fn regroupJoyCons(pool: *Pool) void {
        for (&pool.seats) |*seat| {
            if (!seat.is_taken or !seat.is_pair) {
                continue;
            }
            for (0..2) |place| {
                const device: *const Device = pool.speakerOf(seat.ids[place]) orelse continue;
                if (!asksToBeAlone(device)) {
                    continue;
                }
                // The other half keeps the slot. Where it is away, there is only the one to keep it.
                const other_id: u32 = seat.ids[1 - place];
                if (pool.isHere(other_id)) {
                    seat.ids[place] = 0;
                    seat.id = other_id;
                    pool.seatAlone(device, true);
                } else {
                    seat.ids[1 - place] = 0;
                    seat.id = device.id;
                }
                seat.is_pair = false;
                seat.stays_alone = true;
                break;
            }
        }
        for (&pool.seats, 0..) |*left_seat, left_slot| {
            if (!pool.asksToBePaired(left_seat, .left_half)) {
                continue;
            }
            for (&pool.seats, 0..) |*right_seat, right_slot| {
                if (!pool.asksToBePaired(right_seat, .right_half)) {
                    continue;
                }
                const ids: [2]u32 = .{ left_seat.ids[0], right_seat.ids[1] };
                const kept: *Seat = if (left_slot < right_slot) left_seat else right_seat;
                const given_up: *Seat = if (left_slot < right_slot) right_seat else left_seat;
                kept.* = .{ .is_taken = true, .is_pair = true, .ids = ids, .id = kept.id };
                given_up.* = .{};
                break;
            }
        }
    }

    /// Everybody sits: those who left give up their slots, those who came get one.
    fn arrange(pool: *Pool) void {
        for (&pool.seats) |*seat| {
            seat.is_taken = seat.is_taken and (pool.isHere(seat.ids[0]) or pool.isHere(seat.ids[1]));
        }
        for (&pool.devices, 0..) |*device, index| {
            if (pool.isSpeaker(index) and pool.slotOf(index) == null) {
                pool.seatNewcomer(device);
            }
        }
        pool.regroupJoyCons();
    }

    /// What a gamepad shows to the app now: its last words, and what was tapped since the app last looked.
    fn shownBy(device: *const Device) Reading {
        var reading: Reading = device.reading;
        for (enumValues(GamepadButton)) |button| {
            const value: f32 = @max(reading.pad.buttons.get(button), device.taps.get(button));
            reading.pad.buttons.set(button, value);
        }
        return reading;
    }

    /// A Joy-Con by itself, turned a quarter to lie in both hands, its rail up: a left one counterclockwise, a right
    /// one clockwise. The lower button is then the left arrow or A, and up is where its side was.
    fn holdSideways(reading: Reading, part: Part) Gamepad {
        const upright: *const Gamepad = &reading.pad;
        const is_left: bool = part == .left_half;
        const turned = [_]struct { to: GamepadButton, left: GamepadButton, right: GamepadButton }{
            .{ .to = .south, .left = .dpad_left, .right = .east },
            .{ .to = .east, .left = .dpad_down, .right = .north },
            .{ .to = .west, .left = .dpad_up, .right = .south },
            .{ .to = .north, .left = .dpad_right, .right = .west },
            .{ .to = .start, .left = .back, .right = .start },
            .{ .to = .left_stick, .left = .left_stick, .right = .right_stick },
            .{ .to = .guide, .left = .guide, .right = .guide },
        };
        var pad: Gamepad = reading.pad;
        pad.buttons = .initFill(0);
        pad.axes = .initFill(0);
        for (turned) |turn| {
            pad.buttons.set(turn.to, upright.buttons.get(if (is_left) turn.left else turn.right));
        }
        pad.buttons.set(.left_shoulder, if (reading.is_rail_left_down) 1 else 0);
        pad.buttons.set(.right_shoulder, if (reading.is_rail_right_down) 1 else 0);
        if (is_left) {
            pad.axes.set(.left_x, upright.axes.get(.left_y));
            pad.axes.set(.left_y, -upright.axes.get(.left_x));
        } else {
            pad.axes.set(.left_x, -upright.axes.get(.right_y));
            pad.axes.set(.left_y, upright.axes.get(.right_x));
        }
        return pad;
    }

    /// Two Joy-Cons as one gamepad; a half that is out of reach is still.
    fn joinHalves(left: ?Gamepad, right: ?Gamepad) Gamepad {
        const left_pad: Gamepad = left orelse .{};
        const right_pad: Gamepad = right orelse .{};
        var pad: Gamepad = .{ .kind = .joycon_pair };
        pad.setName(kindName(.joycon_pair));
        for (enumValues(GamepadButton)) |button| {
            pad.buttons.set(button, @max(left_pad.buttons.get(button), right_pad.buttons.get(button)));
        }
        pad.axes.set(.left_x, left_pad.axes.get(.left_x));
        pad.axes.set(.left_y, left_pad.axes.get(.left_y));
        pad.axes.set(.right_x, right_pad.axes.get(.right_x));
        pad.axes.set(.right_y, right_pad.axes.get(.right_y));
        return pad;
    }

    /// The slots as they are now, for one frame of the app: `contract`'s `gamepads`.
    pub fn look(pool: *Pool) [gamepad_slots]?Gamepad {
        pool.arrange();
        var slots: [gamepad_slots]?Gamepad = @splat(null);
        for (&pool.seats, 0..) |*seat, slot| {
            if (!seat.is_taken) {
                continue;
            }
            const first: ?Reading = if (pool.speakerOf(seat.ids[0])) |device| shownBy(device) else null;
            const second: ?Reading = if (pool.speakerOf(seat.ids[1])) |device| shownBy(device) else null;
            var pad: Gamepad = undefined;
            if (seat.is_pair) {
                const left: ?Gamepad = if (first) |reading| reading.pad else null;
                const right: ?Gamepad = if (second) |reading| reading.pad else null;
                pad = joinHalves(left, right);
            } else {
                const device: *const Device = pool.speakerOf(seat.id) orelse continue;
                const reading: Reading = first orelse second orelse continue;
                pad = if (device.part == .whole) reading.pad else holdSideways(reading, device.part);
            }
            pad.id = seat.id;
            slots[slot] = pad;
        }
        for (&pool.devices) |*device| {
            device.taps = .initFill(0);
        }
        return slots;
    }

    /// Runs the motors of the gamepad in a slot, for as long as `rumble` says from `now_ms` on, on the platform's
    /// clock. Of two Joy-Cons the left one has the low motor, the right one the high.
    pub fn setRumble(pool: *Pool, slot: GamepadSlot, rumble: Rumble, now_ms: u64) void {
        if (slot >= gamepad_slots or !pool.seats[slot].is_taken) {
            return;
        }
        const seat: *const Seat = &pool.seats[slot];
        for (&pool.devices, 0..) |*device, index| {
            if (!seat.has(device.id) or !pool.isSpeaker(index)) {
                continue;
            }
            device.motors = .{ .low = clamp(rumble.low, 0, 1), .high = clamp(rumble.high, 0, 1) };
            if (seat.is_pair and device.part == .left_half) {
                device.motors.high = 0;
            }
            if (seat.is_pair and device.part == .right_half) {
                device.motors.low = 0;
            }
            device.motors_until_ms = now_ms + rumble.milliseconds;
        }
    }

    /// How a gamepad's motors should run now.
    pub fn motorsOf(pool: *const Pool, index: usize, now_ms: u64) Motors {
        const device: *const Device = &pool.devices[index];
        return if (now_ms < device.motors_until_ms) device.motors else .{};
    }
};

// ---- Tests, with gamepads that are not there ----

/// A gamepad that only pretends: it answers as the real one does what `converse` asks, on a clock that moves only when
/// somebody waits for it, and does at given times what its test wants (`Step`).
const PretendGamepad = struct {
    vendor: u16,
    product: u16,
    kind: GamepadKind = .other,
    is_radio: bool = false,
    is_first_interface: bool = true,
    given_name: []const u8 = "",
    pool: *Pool,
    index: usize = 0,
    steps: []const Step = &.{},
    step_count: usize = 0,
    clock_ms: u64 = 0,
    is_away: bool = false,
    is_gone: bool = false,
    is_ended: bool = false,

    /// What it says: the four sticks, then its buttons as its own reports have them, and the triggers.
    sticks: [4]u8 = @splat(0x80),
    buttons: [3]u8 = @splat(0),
    triggers: [2]u8 = @splat(0),
    /// A Sony gamepad's full reports by radio, a Switch gamepad's report number.
    is_full: bool = false,
    report_number: u8 = 0x3f,
    /// A Switch gamepad by cable speaks once it is told to.
    is_speaking: bool = false,
    type_byte: u8 = 3,
    lights: u8 = 0,
    /// Whether it leaves every question unanswered.
    is_deaf: bool = false,
    answer: [64]u8 = undefined,
    answer_len: usize = 0,

    packets: [200]Packet = undefined,
    packet_count: usize = 0,
    looks: [16][gamepad_slots]?Gamepad = undefined,
    look_count: usize = 0,

    const Packet = struct {
        at_ms: u64,
        bytes: [sony_radio_length]u8,
        len: usize,
    };

    const Step = struct { at_ms: u64, what: What };

    const What = union(enum) {
        buttons: [3]u8,
        sticks: [4]u8,
        triggers: [2]u8,
        /// The app runs the motors of slot 0.
        rumble: Rumble,
        /// The app looks at the slots, as it does each frame.
        look,
        away: bool,
        gone,
        end,
    };

    const address: [6]u8 = .{ 0xa0, 0xab, 0x51, 0x12, 0x34, 0x56 };

    fn isSony(pretend: *const PretendGamepad) bool {
        return kindOf(pretend.vendor, pretend.product) == .playstation_4 or
            kindOf(pretend.vendor, pretend.product) == .playstation_5;
    }

    fn isDualSense(pretend: *const PretendGamepad) bool {
        return kindOf(pretend.vendor, pretend.product) == .playstation_5;
    }

    fn doSteps(pretend: *PretendGamepad) void {
        while (pretend.step_count < pretend.steps.len) {
            const step: Step = pretend.steps[pretend.step_count];
            if (step.at_ms > pretend.clock_ms) {
                return;
            }
            pretend.step_count += 1;
            switch (step.what) {
                .buttons => |buttons| pretend.buttons = buttons,
                .sticks => |sticks| pretend.sticks = sticks,
                .triggers => |triggers| pretend.triggers = triggers,
                .rumble => |rumble| pretend.pool.setRumble(0, rumble, pretend.clock_ms),
                .look => {
                    pretend.looks[pretend.look_count] = pretend.pool.look();
                    pretend.look_count += 1;
                },
                .away => |is_away| {
                    pretend.is_away = is_away;
                    // Whoever comes back has forgotten what it was asked.
                    pretend.is_full = false;
                    pretend.report_number = 0x3f;
                },
                .gone => pretend.is_gone = true,
                .end => pretend.is_ended = true,
            }
        }
    }

    fn sonyReport(pretend: *const PretendGamepad, buffer: []u8) []const u8 {
        @memset(buffer, 0);
        const is_long: bool = !pretend.is_radio or pretend.is_full;
        const start: usize = if (!is_long or !pretend.is_radio) 1 else if (pretend.isDualSense()) 2 else 3;
        const state: []u8 = buffer[start..];
        const are_triggers_first: bool = is_long and pretend.isDualSense();
        state[0..4].* = pretend.sticks;
        if (are_triggers_first) {
            state[4..6].* = pretend.triggers;
            state[7..10].* = pretend.buttons;
            writeInt(u32, state[27..31], @intCast(pretend.clock_ms * 3000), .little);
        } else {
            state[4..7].* = pretend.buttons;
            state[7..9].* = pretend.triggers;
        }
        if (!is_long) {
            buffer[0] = 0x01;
            return buffer[0..10];
        }
        if (!pretend.is_radio) {
            buffer[0] = 0x01;
            return buffer[0..64];
        }
        buffer[0] = if (pretend.isDualSense()) 0x31 else 0x11;
        buffer[1] = if (pretend.isDualSense()) 0x10 else 0xc0;
        const covered: []const u8 = buffer[0 .. sony_radio_length - 4];
        writeInt(u32, buffer[sony_radio_length - 4 ..][0..4], sonyChecksum(0xa1, covered), .little);
        return buffer[0..sony_radio_length];
    }

    /// The first bytes of a Switch gamepad's full report and of its answers. A stick at 0x80 rests at 2000 of 4095.
    fn putSwitchState(pretend: *const PretendGamepad, report: []u8) void {
        report[3..6].* = pretend.buttons;
        for (0..2) |stick| {
            const x: u16 = 2000 + @as(u16, pretend.sticks[stick * 2]) * 10 - 1280;
            const y: u16 = 2000 + @as(u16, pretend.sticks[stick * 2 + 1]) * 10 - 1280;
            const bytes: *[3]u8 = report[6 + stick * 3 ..][0..3];
            bytes.* = .{ @truncate(x), @intCast((x >> 8) | ((y & 0x0f) << 4)), @truncate(y >> 4) };
        }
    }

    fn switchReport(pretend: *const PretendGamepad, buffer: []u8) []const u8 {
        @memset(buffer, 0);
        buffer[0] = pretend.report_number;
        if (pretend.report_number == 0x3f) {
            buffer[1..3].* = pretend.buttons[0..2].*;
            buffer[3] = pretend.buttons[2];
            for (0..4) |index| {
                buffer[4 + index * 2 + 1] = pretend.sticks[index];
            }
            return buffer[0..12];
        }
        pretend.putSwitchState(buffer);
        return buffer[0..49];
    }

    /// Its memory: the factory's calibration, both sticks resting at 2000 and reaching 1000 to each side.
    fn memoryAt(from: u32) []const u8 {
        const rest_and_reach = [_]u8{ 0xe8, 0x83, 0x3e, 0xd0, 0x07, 0x7d, 0xe8, 0x83, 0x3e };
        const right_stick = [_]u8{ 0xd0, 0x07, 0x7d, 0xe8, 0x83, 0x3e, 0xe8, 0x83, 0x3e };
        const unwritten: [22]u8 = @splat(0xff);
        return if (from == 0x603d) &(rest_and_reach ++ right_stick) else &unwritten;
    }

    fn answerSwitch(pretend: *PretendGamepad, packet: []const u8) void {
        if (packet[0] == 0x80) {
            pretend.is_speaking = pretend.is_speaking or packet[1] == speak_by_cable;
            if (packet[1] == speak_by_cable) {
                return;
            }
            pretend.answer = @splat(0);
            pretend.answer[0..2].* = .{ 0x81, packet[1] };
            if (packet[1] == 0x01) {
                pretend.answer[3] = pretend.type_byte;
                for (0..6) |index| {
                    pretend.answer[4 + index] = address[5 - index];
                }
            }
            pretend.answer_len = 64;
            return;
        }
        if (packet[0] != 0x01) {
            return;
        }
        const question: u8 = packet[10];
        const data: []const u8 = packet[11..];
        pretend.answer = @splat(0);
        pretend.answer[0] = 0x21;
        pretend.putSwitchState(&pretend.answer);
        pretend.answer[13..15].* = .{ 0x80, question };
        const answer: []u8 = pretend.answer[15..];
        switch (question) {
            0x02 => {
                answer[0..4].* = .{ 0x04, 0x33, pretend.type_byte, 0x02 };
                answer[4..10].* = address;
            },
            0x03 => pretend.report_number = data[0],
            0x10 => {
                const wanted: usize = data[4];
                @memcpy(answer[0..5], data[0..5]);
                @memcpy(answer[5..][0..wanted], memoryAt(readInt(u32, data[0..4], .little))[0..wanted]);
            },
            0x30 => pretend.lights = data[0],
            else => {},
        }
        pretend.answer_len = 49;
    }

    // The line, as a platform has it.

    pub fn read(
        pretend: *PretendGamepad,
        buffer: []u8,
        wait_ms: u32,
    ) error{Gone}!?[]const u8 {
        pretend.doSteps();
        if (pretend.is_gone) {
            return error.Gone;
        }
        if (pretend.answer_len > 0) {
            pretend.clock_ms += 1;
            @memcpy(buffer[0..pretend.answer_len], pretend.answer[0..pretend.answer_len]);
            const answer: []const u8 = buffer[0..pretend.answer_len];
            pretend.answer_len = 0;
            return answer;
        }
        const is_switch: bool = speaksNintendo(pretend.vendor, pretend.product);
        const waits_for_greeting: bool = is_switch and !pretend.is_radio and !pretend.is_speaking;
        if (pretend.is_away or waits_for_greeting) {
            pretend.clock_ms += wait_ms;
            return null;
        }
        pretend.clock_ms += 4;
        return if (pretend.isSony()) pretend.sonyReport(buffer) else pretend.switchReport(buffer);
    }

    pub fn write(pretend: *PretendGamepad, bytes: []const u8) void {
        if (pretend.packet_count < pretend.packets.len) {
            const packet: *Packet = &pretend.packets[pretend.packet_count];
            packet.* = .{ .at_ms = pretend.clock_ms, .bytes = @splat(0), .len = bytes.len };
            @memcpy(packet.bytes[0..bytes.len], bytes);
            pretend.packet_count += 1;
        }
        if (pretend.is_away or pretend.is_deaf) {
            return;
        }
        if (pretend.isSony()) {
            const covered: []const u8 = bytes[0 .. bytes.len - 4];
            const checksum: u32 = readInt(u32, bytes[bytes.len - 4 ..][0..4], .little);
            pretend.is_full = pretend.is_full or (pretend.is_radio and checksum == sonyChecksum(0xa2, covered));
            return;
        }
        pretend.answerSwitch(bytes);
    }

    pub fn feature(pretend: *PretendGamepad, buffer: []u8) ?[]const u8 {
        switch (buffer[0]) {
            0x09, 0x12 => {
                for (0..6) |index| {
                    buffer[1 + index] = address[5 - index];
                }
                return buffer[0..20];
            },
            0x20 => {
                writeInt(u16, buffer[44..46], 0x0224, .little);
                return buffer[0..64];
            },
            else => return null,
        }
        _ = pretend;
    }

    pub fn readPlain(pretend: *PretendGamepad, report: []const u8) ?Gamepad {
        _ = pretend;
        var raw: RawPad = .{};
        for (0..8) |index| {
            raw.buttons[index] = report[1] & (@as(u8, 1) << @intCast(index)) != 0;
        }
        return readLayout(&raw, &commonest_layout);
    }

    pub fn milliseconds(pretend: *const PretendGamepad) u64 {
        return pretend.clock_ms;
    }

    pub fn introduce(pretend: *PretendGamepad, about: Introduction) void {
        pretend.pool.introduce(pretend.index, about);
    }

    pub fn tell(pretend: *PretendGamepad, reading: Reading) void {
        pretend.pool.tell(pretend.index, reading);
    }

    pub fn silence(pretend: *PretendGamepad) void {
        pretend.pool.silence(pretend.index);
    }

    pub fn motors(pretend: *const PretendGamepad) Motors {
        return pretend.pool.motorsOf(pretend.index, pretend.clock_ms);
    }

    pub fn slot(pretend: *const PretendGamepad) ?GamepadSlot {
        return pretend.pool.slotOf(pretend.index);
    }

    pub fn isWanted(pretend: *const PretendGamepad) bool {
        return !pretend.is_ended;
    }

    /// Takes a place in the pool and talks until its steps end it.
    fn play(pretend: *PretendGamepad, place_name: []const u8) !void {
        pretend.index = pretend.pool.arrive(identify(place_name), pretend.is_radio) orelse return error.PoolIsFull;
        pretend.kind = kindOf(pretend.vendor, pretend.product);
        converse(pretend);
    }

    /// The packets that begin with these bytes.
    fn countPackets(pretend: *const PretendGamepad, beginning: []const u8) usize {
        var count: usize = 0;
        for (pretend.packets[0..pretend.packet_count]) |*packet| {
            if (startsWith(u8, &packet.bytes, beginning)) {
                count += 1;
            }
        }
        return count;
    }
};

fn expectDown(pad: ?Gamepad, down: []const GamepadButton) !void {
    const shown: Gamepad = pad orelse return error.NoGamepad;
    for (enumValues(GamepadButton)) |button| {
        const is_expected: bool = indexOfScalar(GamepadButton, down, button) != null;
        if (is_expected != (shown.buttons.get(button) >= down_from)) {
            // The names in the failure say which button it is.
            try expectEqualStrings("", @tagName(button));
        }
    }
}

test "names: a button is called by its place and by what is printed there" {
    try expectEqual(GamepadKind.playstation_5, kindOf(sony, 0x0ce6));
    try expectEqual(GamepadKind.playstation_4, kindOf(sony, 0x09cc));
    try expectEqual(GamepadKind.playstation_3, kindOf(sony, 0x0268));
    try expectEqual(GamepadKind.switch_pro, kindOf(nintendo, switch_pro_product));
    try expectEqual(GamepadKind.joycon_left, kindOf(nintendo, joycon_left_product));
    try expectEqual(GamepadKind.xbox_360, kindOf(microsoft, 0x028e));
    try expectEqual(GamepadKind.xbox_one, kindOf(microsoft, 0x0b13));
    try expectEqual(GamepadKind.other, kindOf(0x1234, 0x5678));
    try expectEqualStrings("Cross", buttonName(.playstation_5, .south));
    try expectEqualStrings("Create", buttonName(.playstation_5, .back));
    try expectEqualStrings("R2", buttonName(.playstation_3, .right_trigger));
    try expectEqualStrings("A", buttonName(.xbox_one, .south));
    try expectEqualStrings("Menu", buttonName(.xbox_one, .start));
    try expectEqualStrings("Start", buttonName(.xbox_360, .start));
    try expectEqualStrings("B", buttonName(.switch_pro, .south));
    try expectEqualStrings("ZR", buttonName(.switch_pro, .right_trigger));
    try expectEqualStrings("A", buttonName(.joycon_right, .south));
    try expectEqualStrings("SL", buttonName(.joycon_left, .left_shoulder));
    try expectEqualStrings("", buttonName(.joycon_left, .right_trigger));
    try expectEqualStrings("", displayName(sony, "Wireless Controller"));
    try expectEqualStrings("8BitDo SN30 Pro", displayName(0x2dc8, " 8BitDo SN30 Pro\x00"));
}

test "addressOf: hardware addresses, and serial numbers that are none" {
    try expectEqual(PretendGamepad.address, addressOf("a0:ab:51:12:34:56").?);
    try expectEqual(PretendGamepad.address, addressOf("A0AB51123456").?);
    try expectEqual(@as(?[6]u8, null), addressOf("00:00:00:00:00:00"));
    try expectEqual(@as(?[6]u8, null), addressOf("000000000001A"));
    try expectEqual(@as(?[6]u8, null), addressOf("BP-3A1"));
    try expectEqual(@as(?[6]u8, null), addressOf(""));
}

test "Filter: what Steam and a person's settings let in" {
    const usual: Filter = .{};
    try expect(usual.lets(sony, 0x0ce6));
    try expect(!usual.lets(0x28de, 0x11ff));
    // A wireless keyboard by Microsoft.
    try expect(!usual.lets(microsoft, 0x0745));
    const under_steam: Filter = .{ .excepted = "0x28de/0x11ff,0x28de/0x1142", .has_steams = true };
    try expect(!under_steam.lets(sony, 0x0ce6));
    try expect(under_steam.lets(0x28de, 0x11ff));
    const without_two: Filter = .{ .ignored = "0x054c/0x0ce6, 0x057e/0x2009,,nonsense" };
    try expect(!without_two.lets(sony, 0x0ce6));
    try expect(!without_two.lets(nintendo, switch_pro_product));
    try expect(without_two.lets(sony, 0x09cc));
}

test "layouts: a gamepad's numbers become its places" {
    var raw: RawPad = .{};
    raw.buttons[1] = true;
    raw.hats[0] = hat_down | hat_left;
    raw.axes[0] = -0.5;
    raw.axes[3] = 1;
    const pad: Gamepad = readLayout(&raw, &commonest_layout);
    try expectDown(pad, &.{ .south, .dpad_down, .dpad_left });
    try expectEqual(@as(f32, -0.5), pad.axes.get(.left_x));
    try expectEqual(@as(f32, 1), pad.axes.get(.right_y));
    // A trigger that is an axis rests at its lower end, and one turned over at its upper end.
    raw.axes[5] = -1;
    try expectEqual(@as(f32, 0), sourceValue(&raw, 0x85));
    try expectEqual(@as(f32, 1), sourceValue(&raw, 0xa5));
    raw.axes[5] = 0;
    try expectEqual(@as(f32, 0.5), sourceValue(&raw, 0x85));
    try expectEqual(@as(f32, 0), sourceValue(&raw, 0xff));
}

test "findPad: by numbers, by name among namesakes, by version where there are several" {
    try expectEqual(@as(u16, 0xbb3d), nameChecksum("123456789"));
    const pads = [_]gamepad_table.Pad{
        .{ .vendor = 1, .product = 2, .version = 0x0111, .layout = 0 },
        .{ .vendor = 1, .product = 2, .version = 0x8111, .layout = 1 },
        .{ .vendor = 1, .product = 2, .version = 0x0111, .name_crc = 0xbb3d, .layout = 2 },
        .{ .vendor = 1, .product = 2, .version = 0x8100, .layout = 3, .bus = 5 },
    };
    const table: Table = .{ .pads = &pads, .layouts = &.{} };
    try expectEqual(@as(u16, 0), findPad(&table, .{ .vendor = 1, .product = 2, .version = 0x0111 }).?.layout);
    try expectEqual(@as(u16, 1), findPad(&table, .{ .vendor = 1, .product = 2, .version = 0x8111 }).?.layout);
    const by_name: Label = .{ .vendor = 1, .product = 2, .version = 0x0111, .name = "123456789" };
    try expectEqual(@as(u16, 2), findPad(&table, by_name).?.layout);
    // A version that the table does not have: one of the same driver's, and the same connection's.
    const newer: Label = .{ .vendor = 1, .product = 2, .version = 0x8120, .bus = 5 };
    try expectEqual(@as(u16, 3), findPad(&table, newer).?.layout);
    try expect(findPad(&table, .{ .vendor = 1, .product = 3 }) == null);
}

test "every table's layouts name a source for the first buttons, and every gamepad a layout" {
    for ([_]*const Table{ &gamepad_table.windows, &gamepad_table.mac, &gamepad_table.linux }) |table| {
        var with_south_count: usize = 0;
        for (table.pads) |pad| {
            try expect(pad.layout < table.layouts.len);
            if (table.layouts[pad.layout][0] != 0xff) {
                with_south_count += 1;
            }
        }
        // A steering wheel or a dance mat may lack the lower button.
        try expect(with_south_count * 100 >= table.pads.len * 97);
    }
}

test "browsers: who a gamepad is, by what each of them calls it" {
    const Known = struct { text: []const u8, vendor: u16, product: u16, name: []const u8, kind: GamepadKind };
    const known = [_]Known{
        .{
            .text = "Wireless Controller (STANDARD GAMEPAD Vendor: 054c Product: 09cc)",
            .vendor = sony,
            .product = 0x09cc,
            .name = "Wireless Controller",
            .kind = .playstation_4,
        },
        .{
            .text = "Joy-Con L+R (STANDARD GAMEPAD Vendor: 057e Product: 200e)",
            .vendor = nintendo,
            .product = charging_grip_product,
            .name = "Joy-Con L+R",
            .kind = .joycon_pair,
        },
        .{
            .text = "Joy-Con (L) (STANDARD GAMEPAD Vendor: 057e Product: 2006)",
            .vendor = nintendo,
            .product = joycon_left_product,
            .name = "Joy-Con (L)",
            .kind = .joycon_left,
        },
        .{
            .text = "Xbox 360 Controller (XInput STANDARD GAMEPAD)",
            .vendor = 0,
            .product = 0,
            .name = "Xbox 360 Controller",
            .kind = .xbox_one,
        },
        .{ .text = "xinput", .vendor = 0, .product = 0, .name = "xinput", .kind = .xbox_one },
        .{
            .text = "054c-0ce6-Sony Interactive Entertainment Wireless Controller",
            .vendor = sony,
            .product = 0x0ce6,
            .name = "Sony Interactive Entertainment Wireless Controller",
            .kind = .playstation_5,
        },
        .{
            .text = "DUALSHOCK 4 Wireless Controller Extended Gamepad",
            .vendor = 0,
            .product = 0,
            .name = "DUALSHOCK 4 Wireless Controller",
            .kind = .playstation_4,
        },
        .{
            .text = "Joy-Con (L/R) Extended Gamepad",
            .vendor = 0,
            .product = 0,
            .name = "Joy-Con (L/R)",
            .kind = .joycon_pair,
        },
        .{ .text = "", .vendor = 0, .product = 0, .name = "", .kind = .other },
    };
    for (known) |expected| {
        const label: Label = labelOfPage(expected.text);
        try expectEqual(expected.vendor, label.vendor);
        try expectEqual(expected.product, label.product);
        try expectEqualStrings(expected.name, label.name);
        const reader: PageReader = .init(label, &.{ .is_standard = true }, .windows);
        try expectEqual(expected.kind, reader.kind);
        try expect(reader.layout == null);
    }
}

test "browsers: a standard gamepad comes in its places" {
    var page_pad: PagePad = .{ .is_standard = true, .button_count = 18, .axis_count = 4 };
    page_pad.buttons[0] = 1;
    page_pad.buttons[7] = 0.75;
    page_pad.buttons[17] = 1;
    page_pad.axes[1] = -1;
    var reader: PageReader = .init(labelOfPage("Xbox Wireless Controller (STANDARD GAMEPAD)"), &page_pad, .mac);
    const pad: Gamepad = reader.read(&page_pad);
    try expectDown(pad, &.{ .south, .right_trigger });
    try expectEqual(@as(f32, 0.75), pad.buttons.get(.right_trigger));
    try expectEqual(@as(f32, -1), pad.axes.get(.left_y));
}

test "browsers: a gamepad that Chrome does not know, on Windows and on Linux" {
    // An 8BitDo SN30 Pro: X, Y, Z and the rotation of Z are axes, the d-pad a hat, 8 while nobody presses it.
    const text: []const u8 = "8BitDo SN30 Pro (Vendor: 2dc8 Product: 6001)";
    const centered: f32 = 8 * 2.0 / 7.0 - 1;
    var page_pad: PagePad = .{ .button_count = 15, .axis_count = 10 };
    page_pad.axes[0..10].* = .{ 0.004, 0.004, 0.004, 0, 0, 0.004, 0, 0, 0, centered };
    var reader: PageReader = .init(labelOfPage(text), &page_pad, .windows);
    try expectDown(reader.read(&page_pad), &.{});
    // B, below, is its button 1; A, to the right, its button 0.
    page_pad.buttons[1] = 1;
    page_pad.axes[2] = 1;
    page_pad.axes[5] = -1;
    page_pad.axes[9] = 3 * 2.0 / 7.0 - 1;
    const on_windows: Gamepad = reader.read(&page_pad);
    try expectDown(on_windows, &.{ .south, .dpad_down, .dpad_right });
    try expectEqual(@as(f32, 1), on_windows.axes.get(.right_x));
    try expectEqual(@as(f32, -1), on_windows.axes.get(.right_y));

    // The same by a cable to Linux, where the hat is the last two axes.
    var linux_pad: PagePad = .{ .button_count = 15, .axis_count = 6 };
    linux_pad.buttons[0] = 1;
    linux_pad.axes[0..6].* = .{ 0, 0.5, 0, -0.5, -1, 0 };
    var linux_reader: PageReader = .init(labelOfPage(text), &linux_pad, .linux);
    const on_linux: Gamepad = linux_reader.read(&linux_pad);
    try expectDown(on_linux, &.{ .east, .dpad_left });
    try expectEqual(@as(f32, 0.5), on_linux.axes.get(.left_y));
}

test "browsers: gamepads that nobody knows" {
    // On Linux with the parts that the kernel gives an Xbox gamepad: read as one, its triggers at rest at -1.
    var like_xbox: PagePad = .{ .button_count = 11, .axis_count = 8 };
    like_xbox.axes[0..8].* = .{ 0, 0, -1, 0, 0, 1, 0, -1 };
    like_xbox.buttons[2] = 1;
    const xbox_label: Label = labelOfPage("Generic X-Box pad (Vendor: 1234 Product: 5678)");
    var xbox_reader: PageReader = .init(xbox_label, &like_xbox, .linux);
    try expectDown(xbox_reader.read(&like_xbox), &.{ .west, .right_trigger, .dpad_up });
    try expectEqual(GamepadKind.other, xbox_reader.kind);

    // In Firefox on a Mac the axes come one after the other, the hat as the fifth; and this gamepad's rest at exactly
    // 0, so that the right stick shows itself only when it moves.
    const centered: f32 = 8 * 2.0 / 7.0 - 1;
    var page_pad: PagePad = .{ .button_count = 12, .axis_count = 10 };
    page_pad.axes[9] = centered;
    page_pad.axes[5] = 0.5;
    var reader: PageReader = .init(labelOfPage("1234-5679-USB Gamepad"), &page_pad, .windows);
    try expectEqual(@as(f32, 0.5), reader.read(&page_pad).axes.get(.right_y));
    var in_a_row: PagePad = .{ .button_count = 12, .axis_count = 5 };
    in_a_row.axes[0..5].* = .{ 0.004, 0.004, 0.5, 0.004, centered };
    var row_reader: PageReader = .init(labelOfPage("1234-5679-USB Gamepad"), &in_a_row, .mac);
    try expectDown(row_reader.read(&in_a_row), &.{});
    in_a_row.axes[4] = -1;
    const in_row: Gamepad = row_reader.read(&in_a_row);
    try expectDown(in_row, &.{.dpad_up});
    try expectEqual(@as(f32, 0.5), in_row.axes.get(.right_x));
}

test "a DualSense by cable: its buttons, its name, its lights and its motors" {
    var pool: Pool = .{};
    var pretend: PretendGamepad = .{
        .vendor = sony,
        .product = 0x0ce6,
        .pool = &pool,
        .buttons = .{ 0x08, 0, 0 },
        .steps = &.{
            .{ .at_ms = 20, .what = .look },
            .{ .at_ms = 30, .what = .{ .buttons = .{ 0x22, 0x08, 0x01 } } },
            .{ .at_ms = 30, .what = .{ .sticks = .{ 0x00, 0xff, 0x80, 0x40 } } },
            .{ .at_ms = 30, .what = .{ .triggers = .{ 0x33, 0x00 } } },
            .{ .at_ms = 50, .what = .look },
            .{ .at_ms = 100, .what = .{ .rumble = .{ .low = 1, .high = 0.5, .milliseconds = 100 } } },
            .{ .at_ms = 300, .what = .end },
        },
    };
    try pretend.play("usb-1");
    const resting: Gamepad = pretend.looks[0][0].?;
    try expectDown(resting, &.{});
    try expectEqualStrings("PS5 Controller", resting.name());
    try expectEqual(GamepadKind.playstation_5, resting.kind);
    try expectEqual(identify(&PretendGamepad.address), resting.id);
    try expectEqual(@as(f32, 0), resting.axes.get(.left_x));
    const pressed: Gamepad = pretend.looks[1][0].?;
    // R2 is down by its bit alone.
    try expectDown(pressed, &.{ .south, .dpad_right, .right_trigger, .guide });
    try expectApproxEqAbs(@as(f32, 0.2), pressed.buttons.get(.left_trigger), 0.001);
    try expectEqual(@as(f32, -1), pressed.axes.get(.left_x));
    try expectEqual(@as(f32, 1), pressed.axes.get(.left_y));
    try expectApproxEqAbs(@as(f32, -0.504), pressed.axes.get(.right_y), 0.001);

    // Its lights first, by its slot; then a packet that frees the motors, one that starts them, and one that stops
    // them.
    try expectEqual(@as(usize, 4), pretend.packet_count);
    for (pretend.packets[0..4]) |packet| {
        try expectEqual(@as(usize, 48), packet.len);
        try expectEqual(@as(u8, 0x02), packet.bytes[0]);
    }
    const lights: []const u8 = pretend.packets[0].bytes[1..48];
    try expectEqual(@as(u8, 0x14), lights[1]);
    try expectEqualSlices(u8, &.{ 0x24, 0x00, 0x00, 0x40 }, lights[43..47]);
    try expectEqualSlices(u8, &.{ 0x02, 0x00, 0x00, 0x00 }, pretend.packets[1].bytes[1..5]);
    const running: []const u8 = pretend.packets[2].bytes[1..48];
    try expectEqualSlices(u8, &.{ 0x02, 0x00, 0x80, 0xff }, running[0..4]);
    try expectEqual(@as(u8, 0x04), running[38]);
    try expect(pretend.packets[2].at_ms >= 100 and pretend.packets[2].at_ms <= 110);
    try expectEqualSlices(u8, &.{ 0x00, 0x00, 0x00, 0x00 }, pretend.packets[3].bytes[1..5]);
    try expect(pretend.packets[3].at_ms >= 200 and pretend.packets[3].at_ms <= 210);
}

test "a DualSense by radio: short reports until its motors run, then full ones, and its lights after their show" {
    var pool: Pool = .{};
    var pretend: PretendGamepad = .{
        .vendor = sony,
        .product = 0x0ce6,
        .is_radio = true,
        .pool = &pool,
        .buttons = .{ 0x48, 0x10, 0 },
        .steps = &.{
            .{ .at_ms = 100, .what = .look },
            .{ .at_ms = 1000, .what = .{ .rumble = .{ .low = 0.5, .high = 0, .milliseconds = 200 } } },
            .{ .at_ms = 1100, .what = .look },
            .{ .at_ms = 5000, .what = .{ .away = true } },
            .{ .at_ms = 5900, .what = .look },
            .{ .at_ms = 6100, .what = .look },
            .{ .at_ms = 8000, .what = .{ .away = false } },
            .{ .at_ms = 8100, .what = .look },
            .{ .at_ms = 8200, .what = .gone },
        },
    };
    try pretend.play("radio");
    try expectDown(pretend.looks[0][0], &.{ .east, .back });
    try expectDown(pretend.looks[1][0], &.{ .east, .back });
    try expect(pretend.looks[2][0] != null);
    try expect(pretend.looks[3][0] == null);
    try expectDown(pretend.looks[4][0], &.{ .east, .back });

    const packets: []const PretendGamepad.Packet = pretend.packets[0..pretend.packet_count];
    try expectEqual(@as(usize, 7), packets.len);
    // Nothing is written to it before the app wants its motors.
    try expect(packets[0].at_ms >= 1000);
    for (packets[0..6]) |packet| {
        try expectEqual(@as(usize, 78), packet.len);
        try expectEqualSlices(u8, &.{ 0x31, 0x00, 0x10 }, packet.bytes[0..3]);
        try expectEqual(sonyChecksum(0xa2, packet.bytes[0..74]), readInt(u32, packet.bytes[74..78], .little));
    }
    // It is woken, and gets the motors' packets a moment later.
    try expectEqualSlices(u8, &@as([47]u8, @splat(0)), packets[0].bytes[3..50]);
    try expect(packets[1].at_ms >= packets[0].at_ms + 10);
    try expectEqualSlices(u8, &.{ 0x02, 0x00, 0x00, 0x00 }, packets[1].bytes[3..7]);
    try expectEqualSlices(u8, &.{ 0x02, 0x00, 0x00, 0x80 }, packets[2].bytes[3..7]);
    try expectEqualSlices(u8, &.{ 0x00, 0x00, 0x00, 0x00 }, packets[3].bytes[3..7]);
    // Its clock, 3000 ticks a millisecond, says that its own show is over after 3400 of them.
    try expect(packets[4].at_ms >= 3400);
    try expectEqual(@as(u8, 0x08), packets[4].bytes[4]);
    try expectEqual(@as(u8, 0x14), packets[5].bytes[4]);
    // Once it is silent, a packet with no checksum makes the system look for it.
    try expectEqualSlices(u8, &.{ 0x31, 0x02, 0x00, 0x00 }, packets[6].bytes[0..4]);
}

test "a DualShock 4 by cable and by radio: one packet for motors and color" {
    var pool: Pool = .{};
    const steps = [_]PretendGamepad.Step{
        .{ .at_ms = 50, .what = .look },
        .{ .at_ms = 100, .what = .{ .rumble = .{ .low = 1, .high = 0, .milliseconds = 50 } } },
        .{ .at_ms = 120, .what = .look },
        .{ .at_ms = 200, .what = .end },
    };
    var by_cable: PretendGamepad = .{
        .vendor = sony,
        .product = 0x09cc,
        .pool = &pool,
        .buttons = .{ 0x88, 0x20, 0 },
        .triggers = .{ 0xff, 0x00 },
        .steps = &steps,
    };
    try by_cable.play("usb-1");
    try expectDown(by_cable.looks[0][0], &.{ .north, .start, .left_trigger });
    try expectEqualStrings("PS4 Controller", by_cable.looks[0][0].?.name());
    try expectEqual(@as(usize, 3), by_cable.packet_count);
    try expectEqual(@as(usize, 32), by_cable.packets[0].len);
    try expectEqualSlices(u8, &.{ 0x05, 0x07, 0, 0, 0x00, 0x00, 0, 0, 0x40 }, by_cable.packets[0].bytes[0..9]);
    try expectEqualSlices(u8, &.{ 0x05, 0x07, 0, 0, 0x00, 0xff, 0, 0, 0x40 }, by_cable.packets[1].bytes[0..9]);
    try expectEqualSlices(u8, &.{ 0x05, 0x07, 0, 0, 0x00, 0x00, 0, 0, 0x40 }, by_cable.packets[2].bytes[0..9]);

    pool = .{};
    var by_radio: PretendGamepad = .{
        .vendor = sony,
        .product = 0x09cc,
        .is_radio = true,
        .pool = &pool,
        .buttons = .{ 0x88, 0x20, 0 },
        .triggers = .{ 0xff, 0x00 },
        .steps = &steps,
    };
    try by_radio.play("radio");
    try expectDown(by_radio.looks[0][0], &.{ .north, .start, .left_trigger });
    // The same from its full reports.
    try expectDown(by_radio.looks[1][0], &.{ .north, .start, .left_trigger });
    try expectEqual(@as(usize, 2), by_radio.packet_count);
    try expectEqual(@as(usize, 78), by_radio.packets[0].len);
    const running: []const u8 = by_radio.packets[0].bytes[0..78];
    try expectEqualSlices(u8, &.{ 0x11, 0xc4, 0x00, 0x03, 0, 0, 0x00, 0xff, 0, 0, 0x40 }, running[0..11]);
    try expectEqual(sonyChecksum(0xa2, running[0..74]), readInt(u32, running[74..78], .little));
}

test "a damaged report by radio is passed over" {
    var pool: Pool = .{};
    var pretend: PretendGamepad = .{ .vendor = sony, .product = 0x0ce6, .is_radio = true, .pool = &pool };
    pretend.is_full = true;
    var buffer: [128]u8 = undefined;
    const report: []const u8 = pretend.sonyReport(&buffer);
    try expect(readSonyReport(.dualsense, report).?.is_full);
    buffer[10] ^= 0x40;
    try expect(readSonyReport(.dualsense, report) == null);
    try expect(readSonyReport(.dualsense, report[0..5]) == null);
}

test "a Switch Pro Controller by cable: greeted, calibrated, and its letters by their places" {
    var pool: Pool = .{};
    var pretend: PretendGamepad = .{
        .vendor = nintendo,
        .product = switch_pro_product,
        .pool = &pool,
        .steps = &.{
            .{ .at_ms = 100, .what = .look },
            .{ .at_ms = 110, .what = .{ .buttons = .{ 0x04, 0x02, 0x82 } } },
            .{ .at_ms = 110, .what = .{ .sticks = .{ 0xff, 0x80, 0x00, 0xff } } },
            .{ .at_ms = 150, .what = .look },
            .{ .at_ms = 200, .what = .{ .rumble = .{ .low = 1, .high = 1, .milliseconds = 120 } } },
            .{ .at_ms = 500, .what = .end },
        },
    };
    try pretend.play("usb-2");
    const resting: Gamepad = pretend.looks[0][0].?;
    try expectDown(resting, &.{});
    try expectEqualStrings("Switch Pro Controller", resting.name());
    try expectEqual(identify(&PretendGamepad.address), resting.id);
    try expectEqual(@as(f32, 0), resting.axes.get(.left_x));
    const pressed: Gamepad = pretend.looks[1][0].?;
    // B is the lower button.
    try expectDown(pressed, &.{ .south, .start, .dpad_up, .left_trigger });
    try expectEqual(@as(f32, 1), pressed.axes.get(.left_x));
    try expectEqual(@as(f32, 0), pressed.axes.get(.left_y));
    try expectEqual(@as(f32, -1), pressed.axes.get(.right_x));
    // Its up is positive, the app's down.
    try expectEqual(@as(f32, -1), pressed.axes.get(.right_y));

    // What is it, hello, faster, hello, by cable from now on: in this order.
    for ([_]u8{ 0x01, 0x02, 0x03, 0x02, 0x04 }, 0..) |command, index| {
        try expectEqualSlices(u8, &.{ 0x80, command }, pretend.packets[index].bytes[0..2]);
        try expectEqual(@as(usize, 64), pretend.packets[index].len);
    }
    try expectEqual(@as(u8, 0x30), pretend.report_number);
    try expectEqual(@as(u8, 0x01), pretend.lights);
    // Its packets are numbered from 0 to 15, over and over.
    var number: u8 = 0;
    for (pretend.packets[0..pretend.packet_count]) |packet| {
        if (packet.bytes[0] == 0x80) {
            continue;
        }
        try expectEqual(number, packet.bytes[1]);
        number = (number + 1) & 0x0f;
    }
    // The motors are told again and again while they run, and to stop once.
    try expect(pretend.countPackets(&.{0x10}) >= 3);
    const last: *const PretendGamepad.Packet = &pretend.packets[pretend.packet_count - 1];
    const stopped = [_]u8{ 0x00, 0x01, 0x40, 0x40 };
    try expectEqualSlices(u8, &(stopped ++ stopped), last.bytes[2..10]);
    try expect(last.at_ms >= 320 and last.at_ms <= 380);
    const strongest = [_]u8{ 0x74, 0xc8, 0x3d, 0x72 };
    const running: *const PretendGamepad.Packet = &pretend.packets[pretend.packet_count - 2];
    try expectEqualSlices(u8, &(strongest ++ strongest), running.bytes[2..10]);
}

test "a Switch gamepad that does not answer is read as a plain one" {
    var pool: Pool = .{};
    var pretend: PretendGamepad = .{
        .vendor = nintendo,
        .product = switch_pro_product,
        .is_radio = true,
        .is_deaf = true,
        .given_name = "Copycat",
        .pool = &pool,
        .buttons = .{ 0x02, 0, 0x08 },
        .steps = &.{
            .{ .at_ms = 3000, .what = .look },
            .{ .at_ms = 3100, .what = .end },
        },
    };
    try pretend.play("radio");
    try expectDown(pretend.looks[0][0], &.{.south});
}

test "a Joy-Con away and back is asked everything again" {
    var pool: Pool = .{};
    var pretend: PretendGamepad = .{
        .vendor = nintendo,
        .product = joycon_left_product,
        .is_radio = true,
        .type_byte = 1,
        .pool = &pool,
        // The arrow to the left, which is the lower button of one held sideways.
        .buttons = .{ 0, 0, 0x08 },
        // Pushed up when upright: to the left when sideways.
        .sticks = .{ 0x80, 0xff, 0x80, 0x80 },
        .steps = &.{
            .{ .at_ms = 500, .what = .look },
            .{ .at_ms = 600, .what = .{ .away = true } },
            .{ .at_ms = 1500, .what = .look },
            .{ .at_ms = 1800, .what = .look },
            .{ .at_ms = 9000, .what = .{ .away = false } },
            .{ .at_ms = 9500, .what = .look },
            .{ .at_ms = 9600, .what = .end },
        },
    };
    try pretend.play("radio");
    try expectDown(pretend.looks[0][0], &.{.south});
    try expectEqual(GamepadKind.joycon_left, pretend.looks[0][0].?.kind);
    try expectEqual(@as(f32, -1), pretend.looks[0][0].?.axes.get(.left_x));
    try expect(pretend.looks[1][0] != null);
    try expect(pretend.looks[2][0] == null);
    try expectDown(pretend.looks[3][0], &.{.south});
    try expectEqual(pretend.looks[0][0].?.id, pretend.looks[3][0].?.id);
    try expectEqual(@as(u8, 0x30), pretend.report_number);
}

test "switchStrength: the steps that the console's own table has" {
    const steps = [_]struct { amplitude: f32, step: u8 }{
        .{ .amplitude = 0, .step = 0 },
        .{ .amplitude = 775, .step = 2 },
        .{ .amplitude = 1550, .step = 6 },
        .{ .amplitude = 7372, .step = 15 },
        .{ .amplitude = 11369, .step = 25 },
        .{ .amplitude = 15067, .step = 32 },
        .{ .amplitude = 23236, .step = 52 },
        .{ .amplitude = 65535, .step = 100 },
    };
    for (steps) |known| {
        const step: f32 = _f32(switchStrength(known.amplitude / 65535));
        try expectApproxEqAbs(_f32(known.step), step, 1);
    }
}

/// A gamepad put into a pool by hand.
fn sitDown(pool: *Pool, id: u32, is_radio: bool, part: Part) !usize {
    const index: usize = pool.arrive(id, is_radio) orelse return error.PoolIsFull;
    pool.introduce(index, .{ .kind = .other, .part = part });
    pool.tell(index, .{});
    return index;
}

fn holding(buttons: []const GamepadButton) Reading {
    var reading: Reading = .{};
    for (buttons) |button| {
        reading.pad.buttons.set(button, 1);
    }
    return reading;
}

test "Pool: a gamepad keeps its slot, finds it again, and a ninth waits for one" {
    var pool: Pool = .{};
    var indices: [8]usize = undefined;
    for (&indices, 0..) |*index, order| {
        index.* = try sitDown(&pool, @intCast(order + 1), false, .whole);
    }
    const ninth: usize = try sitDown(&pool, 9, false, .whole);
    const full: [gamepad_slots]?Gamepad = pool.look();
    for (full, 0..) |pad, slot| {
        try expectEqual(_u32(slot + 1), pad.?.id);
    }
    try expectEqual(@as(?GamepadSlot, null), pool.slotOf(ninth));
    // Who leaves makes room for the one that waits, and comes back to the next slot that is free.
    pool.leave(indices[2]);
    pool.leave(indices[5]);
    var slots: [gamepad_slots]?Gamepad = pool.look();
    try expectEqual(@as(u32, 9), slots[2].?.id);
    try expect(slots[5] == null);
    _ = try sitDown(&pool, 3, false, .whole);
    slots = pool.look();
    try expectEqual(@as(u32, 3), slots[5].?.id);
    // A slot that nobody took is found again, also where a lower one is free.
    pool.leave(indices[0]);
    pool.leave(indices[7]);
    _ = pool.look();
    _ = try sitDown(&pool, 8, false, .whole);
    slots = pool.look();
    try expect(slots[0] == null);
    try expectEqual(@as(u32, 8), slots[7].?.id);
}

test "Pool: one gamepad by cable and by radio is one, and the cable speaks" {
    var pool: Pool = .{};
    const by_radio: usize = try sitDown(&pool, 7, true, .whole);
    pool.tell(by_radio, holding(&.{.south}));
    try expectDown(pool.look()[0], &.{.south});
    const by_cable: usize = try sitDown(&pool, 7, false, .whole);
    pool.tell(by_cable, holding(&.{.east}));
    const slots: [gamepad_slots]?Gamepad = pool.look();
    try expectDown(slots[0], &.{.east});
    try expect(slots[1] == null);
    // Its motors run once.
    pool.setRumble(0, .{ .low = 1, .high = 1, .milliseconds = 100 }, 1000);
    try expect(pool.motorsOf(by_radio, 1000).isStill());
    try expect(!pool.motorsOf(by_cable, 1000).isStill());
    try expect(pool.motorsOf(by_cable, 1100).isStill());
    // The cable pulled, the radio goes on in the same slot.
    pool.leave(by_cable);
    try expectDown(pool.look()[0], &.{.south});
}

test "Pool: two gamepads that call themselves the same are two" {
    var pool: Pool = .{};
    const first: usize = try sitDown(&pool, 7, false, .whole);
    const second: usize = try sitDown(&pool, 7, false, .whole);
    pool.tell(first, holding(&.{.south}));
    pool.tell(second, holding(&.{.east}));
    const slots: [gamepad_slots]?Gamepad = pool.look();
    try expectDown(slots[0], &.{.south});
    try expectDown(slots[1], &.{.east});
    try expect(slots[0].?.id != slots[1].?.id);
    // One that says who it is only later.
    const third: usize = try sitDown(&pool, 1, false, .whole);
    pool.introduce(third, .{ .kind = .other, .address = PretendGamepad.address });
    const fourth: usize = try sitDown(&pool, 2, false, .whole);
    pool.introduce(fourth, .{ .kind = .other, .address = PretendGamepad.address });
    try expect(pool.look()[3] != null);
}

test "Pool: a tap between two looks is seen, once" {
    var pool: Pool = .{};
    const index: usize = try sitDown(&pool, 1, false, .whole);
    try expectDown(pool.look()[0], &.{});
    pool.tell(index, holding(&.{.south}));
    pool.tell(index, .{});
    try expectDown(pool.look()[0], &.{.south});
    try expectDown(pool.look()[0], &.{});
    // A button that was held comes up at once.
    pool.tell(index, holding(&.{.east}));
    try expectDown(pool.look()[0], &.{.east});
    pool.tell(index, .{});
    try expectDown(pool.look()[0], &.{});
}

test "Pool: two Joy-Cons are one gamepad until one asks to be alone, and again when both ask" {
    var pool: Pool = .{};
    const right: usize = try sitDown(&pool, 1, true, .right_half);
    try expect(pool.look()[0] != null);
    const left: usize = try sitDown(&pool, 2, true, .left_half);
    pool.tell(left, holding(&.{.dpad_up}));
    pool.tell(right, holding(&.{.south}));
    var slots: [gamepad_slots]?Gamepad = pool.look();
    try expectDown(slots[0], &.{ .dpad_up, .south });
    try expectEqual(GamepadKind.joycon_pair, slots[0].?.kind);
    try expectEqual(@as(u32, 1), slots[0].?.id);
    try expect(slots[1] == null);
    // One side's motor each.
    pool.setRumble(0, .{ .low = 1, .high = 1, .milliseconds = 100 }, 0);
    try expect(pool.motorsOf(left, 0).isSame(.{ .low = 1, .high = 0 }));
    try expect(pool.motorsOf(right, 0).isSame(.{ .low = 0, .high = 1 }));

    // The small buttons on the left one's rail, both: it takes a slot of its own.
    var alone: Reading = .{ .is_rail_left_down = true, .is_rail_right_down = true };
    alone.pad.buttons.set(.dpad_left, 1);
    pool.tell(left, alone);
    pool.tell(right, holding(&.{.east}));
    slots = pool.look();
    // The right one's A, and the left one's arrow to the left, are now their lower buttons.
    try expectDown(slots[0], &.{.south});
    try expectDown(slots[1], &.{ .south, .left_shoulder, .right_shoulder });
    try expectEqual(@as(u32, 1), slots[0].?.id);
    try expectEqual(@as(u32, 2), slots[1].?.id);
    // Neither is joined by another that comes.
    const other_left: usize = try sitDown(&pool, 3, true, .left_half);
    slots = pool.look();
    try expectEqual(@as(u32, 3), slots[2].?.id);
    pool.leave(other_left);

    // All four shoulder buttons held: one gamepad again, in the lower slot.
    pool.tell(left, holding(&.{ .left_shoulder, .left_trigger }));
    pool.tell(right, holding(&.{ .right_shoulder, .right_trigger }));
    slots = pool.look();
    try expectDown(slots[0], &.{ .left_shoulder, .left_trigger, .right_shoulder, .right_trigger });
    try expect(slots[1] == null);
    // Out of reach, half of it is still; back, it finds its place.
    pool.silence(right);
    try expectDown(pool.look()[0], &.{ .left_shoulder, .left_trigger });
    pool.silence(left);
    try expect(pool.look()[0] == null);
    pool.tell(right, holding(&.{.south}));
    pool.tell(left, holding(&.{.dpad_down}));
    try expectDown(pool.look()[0], &.{ .south, .dpad_down });
}
