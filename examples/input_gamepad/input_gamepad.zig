//! input_gamepad - the test page for real gamepads: eight slots, and in each what the engine says of its gamepad. That
//! is its kind, its id and its name; each button where it sits, with what is printed on it, lit while it is held - a
//! trigger fills with its travel - and both sticks as a dot in their circle, with their numbers. A button that this
//! kind should not have, and that goes down all the same, shows as "?". Below the slots stands who came and who left,
//! with the id by which a gamepad that comes back is known.
//!
//! The left shoulder button runs the heavy motor for half a second, the right one the light motor, and both together
//! run both: every kind has these two, a Joy-Con by itself too, and one motor at a time shows whether they are swapped.
//! A browser shows a page its gamepads only once a button is pressed while the page has the focus.

const std = @import("std");
const Allocator = std.mem.Allocator;
const z = @import("zimr");
const zm = @import("zm");
const Color = zm.Color;
const Vec2 = zm.Vec2;
const _f32 = zm._f32;
const span = std.mem.span;

const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

const background: Color = .{ .r = 24, .g = 26, .b = 34, .a = 255 };
const panel: Color = .{ .r = 36, .g = 40, .b = 52, .a = 255 };
const resting: Color = .{ .r = 70, .g = 76, .b = 92, .a = 255 };
/// A trigger on its way, before it counts as down.
const pulled: Color = .{ .r = 72, .g = 108, .b = 160, .a = 255 };
const held: Color = .{ .r = 96, .g = 165, .b = 250, .a = 255 };
const text_color: Color = .{ .r = 230, .g = 230, .b = 235, .a = 255 };
const dim_color: Color = .{ .r = 140, .g = 145, .b = 160, .a = 255 };

// The page is laid out once, in these units, and scaled as a whole to the window (`.scale_mode = .fit`).
const page_width: u32 = 1400;
const page_height: u32 = 750;
const margin: f32 = 8;
const panel_width: f32 = 340;
const panel_height: f32 = 300;
const panels_top: f32 = 32;
const panels_per_row: usize = 4;
const news_top: f32 = 650;
const news_line_height: f32 = 18;
const button_width: f32 = 76;
const button_height: f32 = 22;
const stick_radius: f32 = 32;

/// Where a panel shows each button: the place that it has on the gamepad, from the panel's corner.
const button_places = [_]struct { button: z.GamepadButton, x: f32, y: f32 }{
    .{ .button = .left_trigger_2, .x = 8, .y = 52 },
    .{ .button = .left_trigger_1, .x = 88, .y = 52 },
    .{ .button = .right_trigger_1, .x = 176, .y = 52 },
    .{ .button = .right_trigger_2, .x = 256, .y = 52 },
    .{ .button = .left_face_up, .x = 48, .y = 82 },
    .{ .button = .left_face_left, .x = 8, .y = 108 },
    .{ .button = .left_face_right, .x = 88, .y = 108 },
    .{ .button = .left_face_down, .x = 48, .y = 134 },
    .{ .button = .right_face_up, .x = 216, .y = 82 },
    .{ .button = .right_face_left, .x = 176, .y = 108 },
    .{ .button = .right_face_right, .x = 256, .y = 108 },
    .{ .button = .right_face_down, .x = 216, .y = 134 },
    .{ .button = .middle_left, .x = 52, .y = 164 },
    .{ .button = .middle, .x = 132, .y = 164 },
    .{ .button = .middle_right, .x = 212, .y = 164 },
    .{ .button = .left_thumb, .x = 84, .y = 198 },
    .{ .button = .right_thumb, .x = 180, .y = 198 },
};

const heavy_motor_button: z.GamepadButton = .left_trigger_1;
const light_motor_button: z.GamepadButton = .right_trigger_1;
const motor_seconds: f32 = 0.5;

/// Who sits in a slot, kept from one frame to the next: a gamepad that has left can no longer be asked for its name.
const Guest = struct {
    id: u32 = 0,
    kind: z.GamepadKind = .other,
    name: z.Str(48) = .{},
};

/// Which motors a slot's gamepad was last asked to run, and until when.
const MotorRun = struct {
    is_heavy: bool = false,
    is_light: bool = false,
    end_seconds: f32 = 0,
};

const NewsLine = z.Str(192);
const news_room: usize = 5;

const State = struct {
    font: z.Font,
    guests: [z.max_gamepads]Guest = @splat(.{}),
    motor_runs: [z.max_gamepads]MotorRun = @splat(.{}),
    /// Who came and who left, the latest first.
    news: [news_room]NewsLine = @splat(.{}),
};

/// Who sits in a slot now.
fn guestIn(f: *const z.Frame, slot: i32) Guest {
    const name: []const u8 = if (z.getGamepadName(f.input, slot)) |given| span(given) else "";
    return .{
        .id = z.getGamepadId(f.input, slot),
        .kind = z.getGamepadKind(f.input, slot),
        .name = .print("{s}", .{name}),
    };
}

fn deinit(gpa: Allocator, s: *State) void {
    z.unloadFont(gpa, s.font);
}

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 16);
    s.* = .{ .font = font };
    // Whoever is here before the page's first frame - it can be opened from another one - never arrives.
    for (&s.guests, 0..) |*guest, index| {
        guest.* = guestIn(f, @intCast(index));
    }
}

/// Puts a line on top of the news; the oldest one falls off.
fn tell(s: *State, line: NewsLine) void {
    @memmove(s.news[1..], s.news[0 .. news_room - 1]);
    s.news[0] = line;
}

/// Tells who came to a slot and who left it, and who became another kind there: a Joy-Con whose other half joins it.
fn followGuest(f: *z.Frame, s: *State, slot: i32) void {
    const guest: *Guest = &s.guests[@intCast(slot)];
    const before: Guest = guest.*;
    const now: Guest = guestIn(f, slot);
    const seconds: f32 = f.time.time;
    if (z.hasGamepadLeft(f.input, slot)) {
        tell(s, .print("{d:.1} s   slot {d}: {s} ({t}, id {x:0>8}) left", .{
            seconds,
            slot,
            before.name.slice(),
            before.kind,
            before.id,
        }));
    }
    if (z.hasGamepadArrived(f.input, slot)) {
        tell(s, .print("{d:.1} s   slot {d}: {s} ({t}, id {x:0>8}) came", .{
            seconds,
            slot,
            now.name.slice(),
            now.kind,
            now.id,
        }));
    } else if (now.id != 0 and now.kind != before.kind) {
        tell(s, .print("{d:.1} s   slot {d}: {s} ({t}) is now {s} ({t})", .{
            seconds,
            slot,
            before.name.slice(),
            before.kind,
            now.name.slice(),
            now.kind,
        }));
    }
    guest.* = now;
}

/// Runs the motors that a slot's shoulder buttons ask for, from the moment one of them goes down.
fn runMotors(f: *z.Frame, s: *State, slot: i32) void {
    const is_asked: bool = z.isGamepadButtonPressed(f.input, slot, heavy_motor_button) or
        z.isGamepadButtonPressed(f.input, slot, light_motor_button);
    if (!is_asked) {
        return;
    }
    const is_heavy: bool = z.isGamepadButtonDown(f.input, slot, heavy_motor_button);
    const is_light: bool = z.isGamepadButtonDown(f.input, slot, light_motor_button);
    s.motor_runs[@intCast(slot)] = .{
        .is_heavy = is_heavy,
        .is_light = is_light,
        .end_seconds = f.time.time + motor_seconds,
    };
    const heavy_strength: f32 = if (is_heavy) 1 else 0;
    const light_strength: f32 = if (is_light) 1 else 0;
    z.setGamepadVibration(f.input, slot, heavy_strength, light_strength, motor_seconds);
}

/// The size to write `text` at, so that it is no wider than `room`: `size`, or what is left of it.
fn fittingSize(
    s: *const State,
    text: []const u8,
    room: f32,
    size: f32,
) f32 {
    const width: f32 = z.measureText(s.font, text, size)[0];
    return if (width > room) size * room / width else size;
}

/// A line of text from `corner` on, no wider than `room`.
fn drawLine(
    f: *z.Frame,
    s: *const State,
    corner: Vec2,
    text: []const u8,
    room: f32,
    color: Color,
) void {
    const size: f32 = fittingSize(s, text, room, 14);
    f.gl.text(corner, text, .{ .size = size, .color = color, .font = &s.font });
}

/// A box with a label in its middle, filled from the left by `fill`, from 0 to 1.
fn drawBox(
    f: *z.Frame,
    s: *const State,
    box: z.Rectangle,
    label: []const u8,
    fill: f32,
    fill_color: Color,
) void {
    f.gl.rect(box, .{ .color = resting });
    f.gl.rect(.{ .x = box.x, .y = box.y, .width = box.width * fill, .height = box.height }, .{ .color = fill_color });
    const size: f32 = fittingSize(s, label, box.width - 8, 13);
    const extent: Vec2 = z.measureText(s.font, label, size);
    const corner: Vec2 = .{ box.x + (box.width - extent[0]) / 2, box.y + (box.height - extent[1]) / 2 };
    f.gl.text(corner, label, .{ .size = size, .color = text_color, .font = &s.font });
}

/// A button of a slot's gamepad under what is printed on it. One that this kind does not have is left out, unless it
/// goes down: then the gamepad is read wrongly, or is not what it is taken for.
fn drawButton(
    f: *z.Frame,
    s: *const State,
    slot: i32,
    button: z.GamepadButton,
    corner: Vec2,
) void {
    const name: []const u8 = z.getGamepadButtonName(f.input, slot, button);
    const is_down: bool = z.isGamepadButtonDown(f.input, slot, button);
    if (name.len == 0 and !is_down) {
        return;
    }
    const travel: f32 = switch (button) {
        .left_trigger_2 => z.getGamepadAxisMovement(f.input, slot, .left_trigger),
        .right_trigger_2 => z.getGamepadAxisMovement(f.input, slot, .right_trigger),
        else => if (is_down) 1 else 0,
    };
    const box: z.Rectangle = .{ .x = corner[0], .y = corner[1], .width = button_width, .height = button_height };
    drawBox(f, s, box, if (name.len > 0) name else "?", travel, if (is_down) held else pulled);
}

/// A stick: its circle, a dot where it points, and its two numbers at `numbers_corner`.
fn drawStick(
    f: *z.Frame,
    s: *const State,
    center: Vec2,
    numbers_corner: Vec2,
    position: Vec2,
) void {
    f.gl.circle(center, stick_radius, .{ .color = resting, .segments = 32 });
    const tip: Vec2 = .{ center[0] + position[0] * stick_radius, center[1] + position[1] * stick_radius };
    f.gl.circle(tip, 7, .{ .color = held, .segments = 16 });
    const numbers: z.Str(32) = .print("{d:.2} {d:.2}", .{ position[0], position[1] });
    drawLine(f, s, numbers_corner, numbers.slice(), button_width, text_color);
}

/// One motor of a slot's gamepad, lit while it is asked to run, under the button that asks for it.
fn drawMotor(
    f: *z.Frame,
    s: *const State,
    corner: Vec2,
    button_name: []const u8,
    motor_name: []const u8,
    is_running: bool,
) void {
    const label: z.Str(48) = .print("{s}: {s} motor", .{ button_name, motor_name });
    const box: z.Rectangle = .{ .x = corner[0], .y = corner[1], .width = 160, .height = button_height };
    drawBox(f, s, box, label.slice(), if (is_running) 1 else 0, held);
}

/// A slot's panel: who is there, its buttons, its sticks and its motors.
fn drawSlot(f: *z.Frame, s: *const State, slot: i32) void {
    const index: usize = @intCast(slot);
    const x: f32 = margin + _f32(index % panels_per_row) * (panel_width + margin);
    const y: f32 = panels_top + _f32(index / panels_per_row) * (panel_height + margin);
    f.gl.rect(.{ .x = x, .y = y, .width = panel_width, .height = panel_height }, .{ .color = panel });
    const text_room: f32 = panel_width - 2 * margin;
    if (!z.isGamepadAvailable(f.input, slot)) {
        const empty: z.Str(32) = .print("slot {d}: empty", .{slot});
        drawLine(f, s, .{ x + margin, y + 8 }, empty.slice(), text_room, dim_color);
        return;
    }
    const guest: *const Guest = &s.guests[index];
    const heading: z.Str(64) = .print("slot {d}: {t}, id {x:0>8}", .{ slot, guest.kind, guest.id });
    drawLine(f, s, .{ x + margin, y + 8 }, heading.slice(), text_room, dim_color);
    drawLine(f, s, .{ x + margin, y + 28 }, guest.name.slice(), text_room, text_color);
    for (button_places) |place| {
        drawButton(f, s, slot, place.button, .{ x + place.x, y + place.y });
    }
    const left: Vec2 = .{
        z.getGamepadAxisMovement(f.input, slot, .left_x),
        z.getGamepadAxisMovement(f.input, slot, .left_y),
    };
    drawStick(f, s, .{ x + 44, y + 230 }, .{ x + 84, y + 226 }, left);
    // A Joy-Con by itself has one stick, the left one.
    const has_right_stick: bool = z.getGamepadButtonName(f.input, slot, .right_thumb).len > 0;
    if (has_right_stick) {
        const right: Vec2 = .{
            z.getGamepadAxisMovement(f.input, slot, .right_x),
            z.getGamepadAxisMovement(f.input, slot, .right_y),
        };
        drawStick(f, s, .{ x + 296, y + 230 }, .{ x + 180, y + 226 }, right);
    }
    const run: MotorRun = s.motor_runs[index];
    const is_running: bool = f.time.time < run.end_seconds;
    const heavy_name: []const u8 = z.getGamepadButtonName(f.input, slot, heavy_motor_button);
    const light_name: []const u8 = z.getGamepadButtonName(f.input, slot, light_motor_button);
    drawMotor(f, s, .{ x + 8, y + 270 }, heavy_name, "heavy", is_running and run.is_heavy);
    drawMotor(f, s, .{ x + 172, y + 270 }, light_name, "light", is_running and run.is_light);
}

fn update(f: *z.Frame, s: *State) void {
    z.clearViewport(f, background);
    const how_to_start: []const u8 = if (comptime z.host.is_browser)
        "Press a button on each gamepad: a browser shows none before."
    else
        "Connect a gamepad, by cable or by radio.";
    const help: z.Str(192) = .print(
        "{s} Left shoulder button: the heavy motor, half a second. Right one: the light motor.",
        .{how_to_start},
    );
    const page_room: f32 = _f32(page_width) - 2 * margin;
    drawLine(f, s, .{ margin, 8 }, help.slice(), page_room, text_color);
    for (0..z.max_gamepads) |index| {
        const slot: i32 = @intCast(index);
        followGuest(f, s, slot);
        runMotors(f, s, slot);
        drawSlot(f, s, slot);
    }
    for (&s.news, 0..) |*line, index| {
        const line_color: Color = if (index == 0) text_color else dim_color;
        drawLine(f, s, .{ margin, news_top + _f32(index) * news_line_height }, line.slice(), page_room, line_color);
    }
}

pub const app: z.AppSpec(State) = .{
    .config = .{
        .window = .{
            .title = "zimr - gamepads",
            .width = page_width,
            .height = page_height,
            .scale_mode = .fit,
        },
    },
    .init = initState,
    .memory = .managed,
    .deinit = deinit,
    .update = update,
};
