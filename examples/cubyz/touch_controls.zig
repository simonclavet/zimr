//! Thumb controls for a touch screen, in the manner of `examples/fps_playground`: a stick wherever the left thumb
//! lands, the view under the right thumb, and round buttons on the right thumb's arc. `cubyz.zig` reads the fingers
//! once a frame while the player walks (`TouchControls.read`), and `game_ui.zig` draws what `Layout` places, so what
//! is seen is what answers.
//!
//! The UI library cannot read these. A browser reports every finger on one shared mouse: while a thumb holds the
//! stick, that mouse's button is already down, so a second finger's tap is no click to a widget.
//!
//! Nothing here asks the engine: the fingers come in as a slice of `Touch`, so the tests play whole gestures natively.

const std = @import("std");
const zm = @import("zm");

const EnumArray = std.EnumArray;
const EnumSet = std.EnumSet;
const Vec2 = zm.Vec2;
const _f32 = zm._f32;
const clamp = zm.clamp;
const length = zm.length;
const splat2 = zm.splat2;
const sqrt = zm.sqrt;
const startsWith = std.mem.startsWith;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;

/// Radians the view turns per logical pixel a finger slides, at the settings' look sensitivity of 1.
pub const look_rad_per_pixel: f32 = 0.005;

/// On a touch screen the land is drawn with about this many pixels at most and stretched. A phone has twice as many,
/// more than anybody sees in a moving picture, and its GPU pays for each.
const most_land_pixels: f32 = 1_100_000.0;

/// The share of a touch screen's width and height that the land is drawn with, where the settings say `wished`. A
/// screen has `screen_pixels`, or 0 before the first frame.
pub fn resolutionScaleFor(wished: f32, screen_pixels: f32) f32 {
    return wished * clamp(sqrt(most_land_pixels / @max(screen_pixels, 1.0)), 0.5, 1.0);
}
/// How many slots the hotbar has.
pub const hotbar_slots: usize = 9;

/// How far the thumb leaves the place it landed before the stick counts, in logical pixels.
const stick_dead_radius: f32 = 8.0;
/// The player walks at full speed with the thumb on the stick's ring, and runs with it this many ring radii out.
const run_reach: f32 = 1.35;
/// A button answers a little beyond its rim: nobody looks at their thumb.
const button_forgiveness: f32 = 1.2;
/// The square in the bottom right corner where a zimr page has its own fullscreen button, in logical pixels: nothing
/// here lies there, or a thumb would leave fullscreen by jumping.
const page_corner: f32 = 66.0;

/// What a finger does. It is decided where the finger lands and kept until it lifts, wherever it travels: a thumb on
/// the stick that crosses the middle of the screen still walks.
pub const Role = enum {
    /// The left half of the screen: a stick whose middle is where the thumb landed.
    stick,
    /// The right half: sliding turns the view.
    look,
    /// The hotbar: the slot under the finger is taken in hand.
    hotbar,
    /// Up: a jump on the ground, a climb in flight and under water.
    jump,
    /// Down, in flight and under water.
    sink,
    /// The mouse's left button: break, push, strike a match, spin the bow drill.
    hit,
    /// The mouse's right button: place, tie, set, drop, eat.
    use,
    /// The E key, while there is something to pick up.
    take,
    /// The H key, for whoever has the settings' dev cheats on.
    fly,
    /// The I key: the backpack.
    pack,
    /// The Escape key: the pause menu.
    menu,

    /// Whether a finger with this role turns the view when it slides. One on a button does too, so a block is aimed at
    /// by the thumb that breaks it.
    fn turnsView(role: Role) bool {
        return switch (role) {
            .look, .jump, .sink, .hit, .use, .take => true,
            .stick, .hotbar, .fly, .pack, .menu => false,
        };
    }
};

/// A finger on the screen now: an id that lasts until it lifts, and where it is, in logical pixels.
pub const Touch = struct { id: i32, position: Vec2 };

/// A finger the controls follow since it landed.
const Finger = struct { id: i32, landed_at: Vec2, position: Vec2 };

pub const Circle = struct {
    center: Vec2,
    radius: f32,

    /// How far `point` lies from the middle, in radii: 1 on the rim.
    fn distanceInRadii(circle: Circle, point: Vec2) f32 {
        return length(point - circle.center) / circle.radius;
    }
};

/// The row of nine slots, as it lies on a touch screen.
pub const Hotbar = struct {
    /// Around the slots, and between two of them, in logical pixels.
    pub const padding: f32 = 6.0;
    pub const gap: f32 = 4.0;

    corner: Vec2 = .{ 0, 0 },
    slot_size: f32 = 44.0,

    pub fn size(hotbar: Hotbar) Vec2 {
        const slots: f32 = _f32(hotbar_slots) * hotbar.slot_size;
        const gaps: f32 = _f32(hotbar_slots - 1) * gap;
        return .{ slots + gaps + 2.0 * padding, hotbar.slot_size + 2.0 * padding };
    }

    /// The slot under `point`, or null outside the bar. The gaps and the border belong to the slot beside them.
    fn slotAt(hotbar: Hotbar, point: Vec2) ?usize {
        const inside: Vec2 = point - hotbar.corner;
        const bar: Vec2 = hotbar.size();
        const is_on_bar: bool = inside[0] >= 0.0 and inside[0] < bar[0] and inside[1] >= 0.0 and inside[1] < bar[1];
        if (!is_on_bar) {
            return null;
        }
        const slot: f32 = (inside[0] - padding + gap / 2.0) / (hotbar.slot_size + gap);
        return @trunc(clamp(slot, 0.0, _f32(hotbar_slots - 1)));
    }
};

/// Where everything a finger can touch lies, in logical pixels.
pub const Layout = struct {
    /// What there is a button for only at times.
    pub const Shown = struct {
        /// Something in reach can be picked up.
        has_take: bool = false,
        /// The player flies or swims, and can go down.
        has_sink: bool = false,
        /// The settings let the player fly.
        has_fly: bool = false,
        /// Tutorial gating (Stage 0 hides HIT/USE/PACK/hotbar until reaching the clearing).
        has_actions: bool = true,
        has_pack: bool = true,
        has_hotbar: bool = true,
    };

    screen: Vec2 = .{ 0, 0 },
    /// Each button's place, or null for one not shown now. The stick, the view and the hotbar are not buttons.
    buttons: EnumArray(Role, ?Circle) = .initFill(null),
    hotbar: Hotbar = .{},
    has_hotbar: bool = true,
    stick_radius: f32 = 66.0,
    /// Where the stick waits, faint, to show that the left thumb has one.
    stick_rest: Vec2 = .{ 0, 0 },
    /// Where the prompt's last line ends: above the crosshair, and above TAKE, which stands beside the crosshair on an
    /// upright screen. It is the same whether TAKE is there or not, so that the words do not jump as it comes.
    prompt_bottom: f32 = 0.0,

    pub fn init(screen: Vec2, shown: Shown) Layout {
        const width: f32 = screen[0];
        const height: f32 = screen[1];
        const is_upright: bool = height > width;

        // The hotbar runs along the bottom. Held sideways, it leaves the page's corner free; upright there is no room
        // for both, and it lies above.
        const side_margin: f32 = if (is_upright) 6.0 else page_corner;
        const between_slots: f32 = 2.0 * Hotbar.padding + _f32(hotbar_slots - 1) * Hotbar.gap;
        const room: f32 = width - 2.0 * side_margin - between_slots;
        var hotbar: Hotbar = .{ .slot_size = @floor(clamp(room / _f32(hotbar_slots), 20.0, 44.0)) };
        const bar: Vec2 = hotbar.size();
        const bar_bottom: f32 = if (is_upright) height - page_corner else height - 6.0;
        hotbar.corner = .{ @round((width - bar[0]) / 2.0), @round(bar_bottom - bar[1]) };

        // Everything the thumbs hold lies above this line on an upright phone, or above the corner fullscreen button
        // when narrow landscape phones leave no bottom-row room beside the hotbar.
        const lowest: f32 = if (is_upright) hotbar.corner[1] - 4.0 else height - page_corner;
        const thumb_scale: f32 = if (is_upright) 0.11 else 0.102;
        const thumb: f32 = clamp(thumb_scale * @min(width, height), 32.0, 56.0);
        const unit: Vec2 = splat2(thumb);

        var jump: Vec2 = .{ width - 1.5 * thumb, lowest - 1.3 * thumb };
        var hit: Vec2 = jump + Vec2{ -2.2, -1.35 } * unit;
        var use: Vec2 = jump + Vec2{ 0.0, -2.7 } * unit;
        var take_center: Vec2 = jump + Vec2{ -1.2, -4.9 } * unit;
        var sink_center: Vec2 = jump + Vec2{ -1.9, 0.6 } * unit;
        if (!is_upright) {
            const bar_right: f32 = hotbar.corner[0] + bar[0];
            const corner_left: f32 = width - page_corner;
            if (corner_left - bar_right >= 2.0 * thumb + 10.0) {
                // Wide horizontal phone / tablet: tuck JUMP into the bottom row beside the fullscreen button and bring
                // USE, HIT, SINK, and TAKE down into the lower-right thumb arc.
                jump = .{ corner_left - thumb - 4.0, height - thumb - 10.0 };
                const use_x: f32 = width - 1.25 * thumb;
                const dx_ju: f32 = use_x - jump[0];
                const min_dy_ju: f32 = sqrt(@max(0.0, (2.22 * thumb) * (2.22 * thumb) - dx_ju * dx_ju));
                use = .{ use_x, @min(lowest - 1.05 * thumb, jump[1] - min_dy_ju) };
                hit = .{
                    jump[0] - 1.95 * thumb,
                    @min(jump[1] - 1.45 * thumb, hotbar.corner[1] - 1.15 * thumb - 4.0),
                };
                sink_center = .{ hit[0] - 2.05 * thumb, hotbar.corner[1] - 0.72 * thumb - 4.0 };
                take_center = .{ hit[0] - 2.25 * thumb, sink_center[1] - 1.98 * thumb };
            } else {
                // Narrow horizontal phone where hotbar + corner fill the bottom row: seat JUMP right onto `lowest`
                // and tighten HIT/USE/TAKE/SINK onto a lower compact arc.
                jump = .{ width - 1.30 * thumb, lowest - 1.02 * thumb };
                hit = jump + Vec2{ -2.35, -0.20 } * unit;
                use = jump + Vec2{ 0.0, -2.25 } * unit;
                take_center = jump + Vec2{ -4.55, -1.65 } * unit;
                sink_center = jump + Vec2{ -4.35, 0.25 } * unit;
            }
        }

        // The small ones, out of the thumbs' way in the top right corner: a row, or a column on an upright screen,
        // whose width the day and the place need.
        const small: f32 = 22.0;
        const first_small: Vec2 = .{ width - 12.0 - small, 12.0 + small };
        const next_small: Vec2 = if (is_upright) .{ 0, 2.0 * small + 8.0 } else .{ -2.0 * small - 8.0, 0 };

        var buttons: EnumArray(Role, ?Circle) = .initFill(null);
        buttons.set(.jump, .{ .center = jump, .radius = thumb });
        if (shown.has_actions) {
            buttons.set(.hit, .{ .center = hit, .radius = 1.1 * thumb });
            buttons.set(.use, .{ .center = use, .radius = thumb });
        }
        const take: Circle = .{ .center = take_center, .radius = thumb };
        if (shown.has_take and shown.has_actions) {
            buttons.set(.take, take);
        }
        if (shown.has_sink) {
            buttons.set(.sink, .{ .center = sink_center, .radius = 0.72 * thumb });
        }
        buttons.set(.menu, .{ .center = first_small, .radius = small });
        if (shown.has_pack) {
            buttons.set(.pack, .{ .center = first_small + next_small, .radius = small });
        }
        if (shown.has_fly) {
            buttons.set(.fly, .{ .center = first_small + next_small * splat2(2.0), .radius = small });
        }

        const stick_radius: f32 = clamp(0.17 * @min(width, height), 50.0, 70.0);
        return .{
            .screen = screen,
            .buttons = buttons,
            .hotbar = hotbar,
            .has_hotbar = shown.has_hotbar,
            .stick_radius = stick_radius,
            .stick_rest = .{ 14.0 + stick_radius, lowest - 4.0 - stick_radius },
            .prompt_bottom = @min(height / 2.0 - 28.0, take.center[1] - take.radius - 4.0),
        };
    }

    /// The role of a finger landing at `point`: the nearest button's in reach, else the hotbar's, else the half of the
    /// screen's.
    fn roleAt(layout: *const Layout, point: Vec2) Role {
        var nearest_button: ?Role = null;
        var nearest_distance: f32 = button_forgiveness;
        for (std.enums.values(Role)) |role| {
            const circle: Circle = layout.buttons.get(role) orelse continue;
            const distance: f32 = circle.distanceInRadii(point);
            if (distance < nearest_distance) {
                nearest_button = role;
                nearest_distance = distance;
            }
        }
        if (nearest_button) |role| {
            return role;
        }
        if (layout.has_hotbar and layout.hotbar.slotAt(point) != null) {
            return .hotbar;
        }
        const is_on_left_half: bool = point[0] < layout.screen[0] / 2.0;
        return if (is_on_left_half) .stick else .look;
    }
};

/// What the fingers ask for this frame.
pub const Wishes = struct {
    /// Where to go, seen from the player: to the right, and forward. No longer than 1.
    move: Vec2 = .{ 0, 0 },
    is_running: bool = false,
    /// How far the fingers that turn the view slid, in logical pixels: to the right, and down.
    look: Vec2 = .{ 0, 0 },
    /// The roles whose finger landed this frame.
    pressed: EnumSet(Role) = .empty,
    /// The roles whose finger is down.
    held: EnumSet(Role) = .empty,
    /// The buttons a finger lifted from this frame, after landing on them. What opens a menu waits for this: acting as
    /// the finger lands, it would leave that finger pressing whatever the menu has there.
    tapped: EnumSet(Role) = .empty,
    /// The hotbar's slot a finger landed on this frame.
    slot: ?usize = null,
};

/// The fingers followed from their landing to their lifting, at most one for each role.
pub const TouchControls = struct {
    /// Whether the player's latest pointer is a finger, so that the screen shows these controls.
    is_in_use: bool = false,
    layout: Layout = .{},
    fingers: EnumArray(Role, ?Finger) = .initFill(null),
    /// Whether the player has walked, and turned the view, with their thumbs: a hint says how until then.
    has_walked: bool = false,
    has_looked: bool = false,

    /// Whether the player has found out what each thumb is for.
    pub fn isLearned(controls: *const TouchControls) bool {
        return controls.has_walked and controls.has_looked;
    }

    /// Forgets every finger: a menu has opened, and what they do there is not for the player.
    pub fn letGo(controls: *TouchControls) void {
        controls.fingers = .initFill(null);
    }

    pub fn isHeld(controls: *const TouchControls, role: Role) bool {
        return controls.fingers.get(role) != null;
    }

    /// Where the stick's thumb landed and how far it is pulled from there, in logical pixels; null with no thumb down.
    pub fn stickPull(controls: *const TouchControls) ?struct { landed_at: Vec2, pull: Vec2 } {
        const thumb: Finger = controls.fingers.get(.stick) orelse return null;
        return .{ .landed_at = thumb.landed_at, .pull = thumb.position - thumb.landed_at };
    }

    /// Whether a pull this long, in logical pixels, runs.
    pub fn isRunning(controls: *const TouchControls, pull_length: f32) bool {
        return pull_length > run_reach * controls.layout.stick_radius;
    }

    fn roleOf(controls: *const TouchControls, id: i32) ?Role {
        for (std.enums.values(Role)) |role| {
            const finger: Finger = controls.fingers.get(role) orelse continue;
            if (finger.id == id) {
                return role;
            }
        }
        return null;
    }

    /// Follows the fingers on the screen now, `touches`, and says what they ask for.
    pub fn read(controls: *TouchControls, touches: []const Touch) Wishes {
        var wishes: Wishes = .{};

        for (std.enums.values(Role)) |role| {
            const finger: Finger = controls.fingers.get(role) orelse continue;
            const is_down: bool = for (touches) |touch| {
                if (touch.id == finger.id) {
                    break true;
                }
            } else false;
            if (is_down) {
                continue;
            }
            controls.fingers.set(role, null);
            // Sliding off a button before lifting takes the tap back.
            const button: Circle = controls.layout.buttons.get(role) orelse continue;
            if (button.distanceInRadii(finger.position) < button_forgiveness) {
                wishes.tapped.insert(role);
            }
        }

        for (touches) |touch| {
            if (controls.roleOf(touch.id)) |role| {
                const finger: *Finger = &controls.fingers.getPtr(role).*.?;
                if (role.turnsView()) {
                    wishes.look += touch.position - finger.position;
                }
                finger.position = touch.position;
                continue;
            }
            const role: Role = controls.layout.roleAt(touch.position);
            if (controls.isHeld(role)) {
                continue;
            }
            const landed: Finger = .{ .id = touch.id, .landed_at = touch.position, .position = touch.position };
            controls.fingers.set(role, landed);
            wishes.pressed.insert(role);
            if (role == .hotbar) {
                wishes.slot = controls.layout.hotbar.slotAt(touch.position);
            }
        }

        for (std.enums.values(Role)) |role| {
            wishes.held.setPresent(role, controls.isHeld(role));
        }
        if (controls.stickPull()) |thumb| {
            const pull_length: f32 = length(thumb.pull);
            if (pull_length > stick_dead_radius) {
                const strength: f32 = @min(1.0, pull_length / controls.layout.stick_radius);
                // Up on screen, a negative y, is forward.
                wishes.move = Vec2{ thumb.pull[0], -thumb.pull[1] } * splat2(strength / pull_length);
                wishes.is_running = controls.isRunning(pull_length);
                controls.has_walked = true;
            }
        }
        if (length(wishes.look) > 0.0) {
            controls.has_looked = true;
        }
        return wishes;
    }
};

/// Whether DOWN has something to do: for who flies, and for who swims, more than half of the body under water. A body
/// at rest in the water goes back and forth over that line with every step of the physics, so a button that `is_shown`
/// stays until less than half is wet.
pub fn canSink(is_flying: bool, wet_fraction: f32, is_shown: bool) bool {
    return is_flying or wet_fraction > 0.5 or (is_shown and wet_fraction == 0.5);
}

/// A key in the crosshair's prompts (`backcountry.buildInteractPrompt`), and what a thumb presses for it.
const PromptKey = struct { key: []const u8, button: []const u8 };
const prompt_keys = [_]PromptKey{
    .{ .key = "[E]", .button = "TAKE:" },
    .{ .key = "[RMB]", .button = "USE:" },
    .{ .key = "[LMB]", .button = "HIT:" },
    .{ .key = "[LMB/RMB]", .button = "HIT:" },
    .{ .key = "[Hold LMB]", .button = "Hold HIT:" },
    .{ .key = "[Hold RMB]", .button = "Hold USE:" },
    .{ .key = "([R] ", .button = "(its slot again: " },
};

/// The crosshair's prompt with the thumbs' buttons in place of the keys, written into `out_buf` and cut where that is
/// full.
pub fn promptForThumbs(prompt: []const u8, out_buf: []u8) []const u8 {
    var read_count: usize = 0;
    var written: usize = 0;
    while (read_count < prompt.len) {
        const rest: []const u8 = prompt[read_count..];
        const found: PromptKey = for (prompt_keys) |candidate| {
            if (startsWith(u8, rest, candidate.key)) {
                break candidate;
            }
        } else .{ .key = rest[0..1], .button = rest[0..1] };
        if (written + found.button.len > out_buf.len) {
            break;
        }
        @memcpy(out_buf[written..][0..found.button.len], found.button);
        written += found.button.len;
        read_count += found.key.len;
    }
    return out_buf[0..written];
}

// ---- Tests ----

/// The phones and tablets the layout is held to, in logical pixels, each held both ways.
const tested_screens = [_]Vec2{
    .{ 320, 568 },
    .{ 360, 640 },
    .{ 360, 800 },
    .{ 375, 667 },
    .{ 390, 844 },
    .{ 412, 915 },
    .{ 768, 1024 },
};

fn controlsOn(screen: Vec2) TouchControls {
    return .{ .layout = Layout.init(screen, .{ .has_take = true, .has_sink = true, .has_fly = true }) };
}

fn middleOf(controls: *const TouchControls, role: Role) Vec2 {
    return controls.layout.buttons.get(role).?.center;
}

/// How far apart two circles are, rim to rim; negative where they overlap.
fn gapBetween(a: Circle, b: Circle) f32 {
    return length(a.center - b.center) - a.radius - b.radius;
}

/// How far a circle is from a rectangle given by its corners; negative or zero where they overlap.
fn gapToBox(circle: Circle, lowest: Vec2, highest: Vec2) f32 {
    const nearest: Vec2 = clamp(circle.center, lowest, highest);
    return length(circle.center - nearest) - circle.radius;
}

test "on every phone, held either way, nothing a thumb needs lies over anything else or off the screen" {
    for (tested_screens) |upright| {
        for ([_]Vec2{ upright, .{ upright[1], upright[0] } }) |screen| {
            const layout: Layout = .init(screen, .{ .has_take = true, .has_sink = true, .has_fly = true });
            const bar_low: Vec2 = layout.hotbar.corner;
            const bar_high: Vec2 = bar_low + layout.hotbar.size();
            try expect(bar_low[0] >= 0.0 and bar_high[0] <= screen[0] and bar_high[1] <= screen[1]);
            // A slot a finger can hit.
            try expect(layout.hotbar.slot_size >= 28.0);
            const corner_low: Vec2 = screen - splat2(62.0);
            try expect(bar_high[0] <= corner_low[0] or bar_high[1] <= corner_low[1]);

            const crosshair: Circle = .{ .center = screen / splat2(2.0), .radius = 12.0 };
            // The prompt's words lie over no button either, and stay where they are as TAKE comes and goes.
            const take: Circle = layout.buttons.get(.take).?;
            try expect(layout.prompt_bottom < take.center[1] - take.radius);
            try expect(layout.prompt_bottom < crosshair.center[1] - crosshair.radius);
            try expectEqual(layout.prompt_bottom, Layout.init(screen, .{}).prompt_bottom);
            const resting_stick: Circle = .{ .center = layout.stick_rest, .radius = layout.stick_radius };
            try expect(gapToBox(resting_stick, bar_low, bar_high) > 0.0);
            for (std.enums.values(Role), 0..) |role, role_index| {
                const circle: Circle = layout.buttons.get(role) orelse continue;
                const is_whole: bool = circle.center[0] >= circle.radius and circle.center[1] >= circle.radius and
                    circle.center[0] <= screen[0] - circle.radius and circle.center[1] <= screen[1] - circle.radius;
                try expect(is_whole);
                try expect(gapToBox(circle, bar_low, bar_high) > 0.0);
                try expect(gapToBox(circle, corner_low, screen) > 0.0);
                try expect(gapBetween(circle, crosshair) > 0.0);
                try expect(gapBetween(circle, resting_stick) > 0.0);
                for (std.enums.values(Role)[0..role_index]) |other_role| {
                    const other: Circle = layout.buttons.get(other_role) orelse continue;
                    try expect(gapBetween(circle, other) > 0.0);
                }
            }
        }
    }
}

test "FLY is there only for whoever has the cheats on, and nothing takes its place" {
    for (tested_screens) |upright| {
        for ([_]Vec2{ upright, .{ upright[1], upright[0] } }) |screen| {
            const with_cheats: Layout = .init(screen, .{ .has_fly = true });
            const without: Layout = .init(screen, .{});
            const place: Vec2 = with_cheats.buttons.get(.fly).?.center;
            try expectEqual(Role.fly, with_cheats.roleAt(place));
            try expect(without.buttons.get(.fly) == null);
            try expectEqual(Role.look, without.roleAt(place));
            for ([_]Role{ .menu, .pack, .jump, .hit, .use }) |role| {
                try expectEqual(with_cheats.buttons.get(role), without.buttons.get(role));
            }
        }
    }
}

test "the middle of every slot takes that slot, and just outside the bar takes none" {
    for (tested_screens) |upright| {
        const layout: Layout = .init(.{ upright[1], upright[0] }, .{});
        const hotbar: Hotbar = layout.hotbar;
        for (0..hotbar_slots) |slot| {
            const across: f32 = Hotbar.padding + (_f32(slot) + 0.5) * hotbar.slot_size + _f32(slot) * Hotbar.gap;
            const middle: Vec2 = hotbar.corner + Vec2{ across, Hotbar.padding + hotbar.slot_size / 2.0 };
            try expectEqual(@as(?usize, slot), hotbar.slotAt(middle));
        }
        try expectEqual(@as(?usize, 0), hotbar.slotAt(hotbar.corner));
        try expectEqual(@as(?usize, 8), hotbar.slotAt(hotbar.corner + hotbar.size() - splat2(0.5)));
        try expectEqual(@as(?usize, null), hotbar.slotAt(hotbar.corner - Vec2{ 0, 1 }));
        try expectEqual(@as(?usize, null), hotbar.slotAt(hotbar.corner - Vec2{ 1, 0 }));
    }
}

test "the left thumb walks while the right one looks, and a finger keeps its role wherever it slides" {
    var controls: TouchControls = controlsOn(.{ 844, 390 });
    const ring: f32 = controls.layout.stick_radius;
    _ = controls.read(&.{.{ .id = 7, .position = .{ 150, 200 } }});

    // Half the ring up: half speed forward. The view's thumb has only landed.
    var wishes: Wishes = controls.read(&.{
        .{ .id = 7, .position = .{ 150, 200 - ring / 2.0 } },
        .{ .id = 9, .position = .{ 480, 90 } },
    });
    try expectApproxEqAbs(@as(f32, 0.0), wishes.move[0], 1e-5);
    try expectApproxEqAbs(@as(f32, 0.5), wishes.move[1], 1e-5);
    try expect(!wishes.is_running);
    try expectEqual(Vec2{ 0, 0 }, wishes.look);

    // The stick's thumb crosses the middle of the screen to the right: still the stick, at full speed, and running.
    // The view's thumb slides, over HIT at that: it looks, and presses nothing.
    wishes = controls.read(&.{
        .{ .id = 7, .position = .{ 600, 200 } },
        .{ .id = 9, .position = middleOf(&controls, .hit) },
    });
    try expectApproxEqAbs(@as(f32, 1.0), wishes.move[0], 1e-5);
    try expectApproxEqAbs(@as(f32, 0.0), wishes.move[1], 1e-5);
    try expect(wishes.is_running);
    try expectEqual(middleOf(&controls, .hit) - Vec2{ 480, 90 }, wishes.look);
    try expect(!wishes.held.contains(.hit) and !wishes.pressed.contains(.hit));

    // Both lift: all stops.
    wishes = controls.read(&.{});
    try expectEqual(Vec2{ 0, 0 }, wishes.move);
    try expect(!wishes.is_running and wishes.held.count() == 0);
}

test "the hint on what the thumbs do lasts until both have done it, through the menus between" {
    var controls: TouchControls = controlsOn(.{ 844, 390 });
    _ = controls.read(&.{ .{ .id = 1, .position = .{ 120, 250 } }, .{ .id = 2, .position = .{ 500, 100 } } });
    try expect(!controls.isLearned());
    _ = controls.read(&.{ .{ .id = 1, .position = .{ 120, 200 } }, .{ .id = 2, .position = .{ 500, 100 } } });
    try expect(!controls.isLearned());
    controls.letGo();
    _ = controls.read(&.{.{ .id = 3, .position = .{ 500, 100 } }});
    _ = controls.read(&.{.{ .id = 3, .position = .{ 520, 100 } }});
    try expect(controls.isLearned());
}

test "a resting thumb does not walk, one on the ring walks at full speed, and past the ring it runs" {
    var controls: TouchControls = controlsOn(.{ 390, 844 });
    const ring: f32 = controls.layout.stick_radius;
    const landed_at: Vec2 = .{ 90, 500 };
    _ = controls.read(&.{.{ .id = 1, .position = landed_at }});
    const still: Wishes = controls.read(&.{.{ .id = 1, .position = landed_at + Vec2{ 5, 5 } }});
    try expectEqual(Vec2{ 0, 0 }, still.move);
    const walking: Wishes = controls.read(&.{.{ .id = 1, .position = landed_at + Vec2{ 0, ring } }});
    try expectApproxEqAbs(@as(f32, -1.0), walking.move[1], 1e-5);
    try expect(!walking.is_running);
    const running: Wishes = controls.read(&.{.{ .id = 1, .position = landed_at + Vec2{ 0, 1.4 * ring } }});
    try expectApproxEqAbs(@as(f32, -1.0), running.move[1], 1e-5);
    try expect(running.is_running);
}

test "a second finger hits while the first walks: once as it lands, held until it lifts, aiming as it slides" {
    var controls: TouchControls = controlsOn(.{ 844, 390 });
    const walking: Touch = .{ .id = 1, .position = .{ 120, 300 } };
    const on_hit: Vec2 = middleOf(&controls, .hit);
    _ = controls.read(&.{walking});

    var wishes: Wishes = controls.read(&.{ walking, .{ .id = 2, .position = on_hit } });
    try expect(wishes.pressed.contains(.hit) and wishes.held.contains(.hit));
    wishes = controls.read(&.{ walking, .{ .id = 2, .position = on_hit + Vec2{ 12, -4 } } });
    try expect(!wishes.pressed.contains(.hit) and wishes.held.contains(.hit));
    try expectEqual(Vec2{ 12, -4 }, wishes.look);
    wishes = controls.read(&.{walking});
    try expect(!wishes.held.contains(.hit) and wishes.held.contains(.stick));

    // The first finger lifts and the second takes its place in the list: it is known by its id, not by its place.
    _ = controls.read(&.{ walking, .{ .id = 3, .position = on_hit } });
    wishes = controls.read(&.{.{ .id = 3, .position = on_hit }});
    try expect(wishes.held.contains(.hit) and !wishes.pressed.contains(.hit) and !wishes.held.contains(.stick));
}

test "the menu's button acts as its finger lifts, unless the finger slid off first" {
    var controls: TouchControls = controlsOn(.{ 844, 390 });
    const on_menu: Vec2 = middleOf(&controls, .menu);
    var wishes: Wishes = controls.read(&.{.{ .id = 4, .position = on_menu }});
    try expect(!wishes.tapped.contains(.menu));
    wishes = controls.read(&.{});
    try expect(wishes.tapped.contains(.menu));
    wishes = controls.read(&.{});
    try expect(!wishes.tapped.contains(.menu));

    _ = controls.read(&.{.{ .id = 5, .position = on_menu }});
    _ = controls.read(&.{.{ .id = 5, .position = on_menu + Vec2{ -200, 100 } }});
    wishes = controls.read(&.{});
    try expect(!wishes.tapped.contains(.menu));
}

test "TAKE and DOWN answer only while they are shown, and a held finger outlives its button" {
    const screen: Vec2 = .{ 844, 390 };
    var controls: TouchControls = controlsOn(screen);
    const on_take: Vec2 = middleOf(&controls, .take);
    controls.layout = Layout.init(screen, .{});
    const elsewhere: Wishes = controls.read(&.{.{ .id = 1, .position = on_take }});
    try expect(elsewhere.held.contains(.look) and !elsewhere.held.contains(.take));
    _ = controls.read(&.{});

    controls.layout = Layout.init(screen, .{ .has_take = true });
    try expect(controls.read(&.{.{ .id = 2, .position = on_take }}).pressed.contains(.take));
    // The thing is in the backpack, its button gone: the finger still on the glass presses nothing new.
    controls.layout = Layout.init(screen, .{});
    const after: Wishes = controls.read(&.{.{ .id = 2, .position = on_take }});
    try expect(after.held.contains(.take) and after.pressed.count() == 0);
}

test "a tapped slot is taken in hand once, as the finger lands" {
    var controls: TouchControls = controlsOn(.{ 390, 844 });
    const hotbar: Hotbar = controls.layout.hotbar;
    const on_third: Vec2 = hotbar.corner + Vec2{ Hotbar.padding + 2.5 * hotbar.slot_size + 2.0 * Hotbar.gap, 20 };
    try expectEqual(@as(?usize, 2), controls.read(&.{.{ .id = 1, .position = on_third }}).slot);
    try expectEqual(@as(?usize, null), controls.read(&.{.{ .id = 1, .position = on_third }}).slot);
}

test "DOWN comes with deep water, does not blink while the swimmer floats, and goes on the shore" {
    var is_shown: bool = false;
    // Wading in, up to the waist; swimming; floating; wading out.
    const wet_fractions = [_]f32{ 0.0, 0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.75, 0.5, 0.5, 0.75, 0.25, 0.5, 0.0 };
    const expected = [_]bool{
        false, false, false, true, true, true, true, true, true, true, true, false, false, false,
    };
    for (wet_fractions, expected) |wet_fraction, is_expected| {
        is_shown = canSink(false, wet_fraction, is_shown);
        try expectEqual(is_expected, is_shown);
    }
    try expect(canSink(true, 0.0, false));
}

test "prompts name the thumbs' buttons instead of the keys" {
    var buf: [96]u8 = undefined;
    try expectEqualStrings("TAKE: Pick up River Stone", promptForThumbs("[E] Pick up River Stone", &buf));
    try expectEqualStrings("HIT: Strike Match on Twig", promptForThumbs("[LMB/RMB] Strike Match on Twig", &buf));
    try expectEqualStrings("Hold HIT: Spin Bow Drill", promptForThumbs("[Hold LMB] Spin Bow Drill", &buf));
    try expectEqualStrings("Hold USE: Eat Wild Berries", promptForThumbs("[Hold RMB] Eat Wild Berries", &buf));
    try expectEqualStrings(
        "USE: Tie Orange Trail Flag  (its slot again: Color)",
        promptForThumbs("[RMB] Tie Orange Trail Flag  ([R] Color)", &buf),
    );
    try expectEqualStrings("Burning Wood", promptForThumbs("Burning Wood", &buf));
    var short_buf: [8]u8 = undefined;
    try expectEqualStrings("TAKE: Pi", promptForThumbs("[E] Pick up River Stone", &short_buf));
}

test "a phone draws the land with half its pixels, and a small screen with all of them" {
    const phone: f32 = resolutionScaleFor(1.0, 1080.0 * 2096.0);
    try expect(phone > 0.68 and phone < 0.71);
    try expectEqual(1.0, resolutionScaleFor(1.0, 822.0 * 1200.0));
    try expectEqual(0.8, resolutionScaleFor(0.8, 0.0));
    // The slider still counts, and a very large screen is not drawn from a handful of pixels.
    try expectEqual(phone * 1.5, resolutionScaleFor(1.5, 1080.0 * 2096.0));
    try expectEqual(0.5, resolutionScaleFor(1.0, 1.0e8));
}

test "on a horizontal phone, the right buttons sit low in the natural thumb arc" {
    for ([_]Vec2{ .{ 800, 360 }, .{ 844, 390 }, .{ 915, 412 } }) |screen| {
        const layout: Layout = .init(screen, .{ .has_take = true, .has_sink = true });
        const jump: Circle = layout.buttons.get(.jump).?;
        const hit: Circle = layout.buttons.get(.hit).?;
        const use: Circle = layout.buttons.get(.use).?;
        // All three main action buttons sit comfortably in the lower third rather than floating up into the top half.
        try expect(jump.center[1] >= 0.80 * screen[1]);
        try expect(hit.center[1] >= 0.65 * screen[1]);
        try expect(use.center[1] >= 0.65 * screen[1]);
    }
}
