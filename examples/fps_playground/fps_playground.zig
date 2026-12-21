//! fps_playground - a first-person character walking a world of physics cubes.
//! The player is a `CharacterVirtual` (the engine's ported Jolt capsule character
//! controller): a capsule that sweeps through the world, slides along walls, walks
//! up small steps, sticks to the floor on slopes, and reports whether it is on the
//! ground. Scattered around are random-sized dynamic cubes that fall into a pile
//! you can walk into, jump on top of, pick up, stack and throw. Everything the
//! character touches is real physics.
//!
//! The same wishes (`Wishes`) come from a keyboard and a mouse, or from two thumbs:
//!
//!                  keyboard and mouse      phone
//!   move           WASD                    left half of the screen: a stick where the thumb lands
//!   look           the mouse               right half of the screen: dragging
//!   jump           space                   the JUMP button
//!   grab, throw    left button, or E       the GRAB button, which becomes THROW
//!
//! A click on the view goes fullscreen and hands the mouse over: it aims with no button down, and Escape gives both
//! back. Where a page may not hold the mouse, dragging with the left button looks.
//!
//! Grabbing and throwing are one action (`Hand`). A press takes the cube under the crosshair. With a cube in hand, a
//! tap puts it down, and holding winds up a throw that letting go makes.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Random = std.Random;
const ArenaAllocator = std.heap.ArenaAllocator;
const EnumArray = std.EnumArray;
const z = @import("zimr");
const zm = @import("zm");
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const conjugate = zm.conjugate;
const length = zm.length;
const length3 = zm.length3;
const lerp = zm.lerp;
const normalize3 = zm.normalize3;
const qmul = zm.qmul;
const common = @import("example_common");

/// A wasm safety trap is a bare `RuntimeError: unreachable` without this - no message, no line.
/// See `common.reportPanic`: six turns of debugging went to a panic that named itself in one
/// build once a handler existed.
pub const panic = std.debug.FullPanic(common.reportPanic);
const render = @import("render.zig");

const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Quat = zm.Quat;
const Color = zm.Color;
const Camera3D = zm.Camera3D;
const _f32 = zm._f32;
const vec = zm.vec;
const splat = zm.splat;
const splat2 = zm.splat2;
const pi = zm.pi;
const tau = zm.tau;
const c = z.colors;
const zp = z.zimrphysics;
const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

const num_cubes: usize = 18;
const eye_height: f32 = 1.5; // camera height above the capsule origin
const cap_half_height: f32 = 0.6; // capsule cylinder half-height
const cap_radius: f32 = 0.35;
const move_speed: f32 = 5.0; // m/s on the ground
const jump_speed: f32 = 6.0; // m/s launched upward
const jump_buffer_time: f32 = 0.15; // s a jump request survives waiting for the ground
const pitch_limit: f32 = pi * 0.49; // short of straight up or down, where the view would flip over
const player_home: Vec = vec(0.0, 1.2, 9.0);
/// What falls below this height, over the floor's edge, is put back where it started.
const lost_height: f32 = -15.0;

/// The longest physics step, and the most time one frame simulates, in seconds. A frame is cut into equal steps no
/// longer than the first, so every frame moves the world. With steps of a fixed sixtieth, most frames of a 144 Hz
/// screen would turn the view alone, and a cube in hand would stutter in front of it.
const longest_step: f32 = 1.0 / 60.0;
const longest_frame: f32 = 4.0 * longest_step;

const sky_col: Color = .{ .r = 30, .g = 38, .b = 52, .a = 255 };
const cross_col: Color = .{ .r = 220, .g = 228, .b = 240, .a = 220 };
const cross_edge_col: Color = .{ .r = 15, .g = 23, .b = 42, .a = 150 };
const mark_col: Color = .{ .r = 251, .g = 191, .b = 36, .a = 255 };
const rim_col: Color = .{ .r = 226, .g = 232, .b = 240, .a = 210 };
const face_col: Color = .{ .r = 15, .g = 23, .b = 42, .a = 130 };
const pressed_face_col: Color = .{ .r = 148, .g = 163, .b = 184, .a = 150 };
const label_col: Color = .{ .r = 248, .g = 250, .b = 252, .a = 255 };
const stick_col: Color = .{ .r = 148, .g = 163, .b = 184, .a = 70 };
const stick_knob_col: Color = .{ .r = 226, .g = 232, .b = 240, .a = 190 };

const cube_palette = [_]Color{
    c.amber_400,
    c.emerald_400,
    c.sky_400,
    c.rose_400,
    c.violet_400,
    c.green_400,
};

/// Where the player looks from, and where to.
const View = struct {
    eye: Vec,
    yaw: f32, // radians, 0 looks down -Z, growing towards +X
    pitch: f32, // radians, growing upwards

    fn direction(view: View) Vec {
        const level: f32 = @cos(view.pitch);
        return vec(@sin(view.yaw) * level, @sin(view.pitch), -@cos(view.yaw) * level);
    }
};

// ---- The hand: taking hold of a body, carrying it, throwing it ----

/// How far from the eye a body can be taken, in metres.
const reach: f32 = 6.0;
/// How stiffly a body is carried: this many metres from its place, it heads there at `carry_stiffness` times that, in
/// m/s, up to `carry_speed`. It turns to its bearing by the same factor.
const carry_stiffness: f32 = 10.0;
const carry_speed: f32 = 9.0;
/// The most that carrying changes a body's velocity, in m/s per second, and its spin, in rad/s per second.
const carry_acceleration: f32 = 100.0;
const carry_spin_acceleration: f32 = 200.0;
/// A body is carried ahead of the view even when the player looks lower than this, in radians of pitch.
const lowest_carry_pitch: f32 = -0.5;
/// How far above the ground the player stands on a body is carried at the least, in metres.
const carry_clearance: f32 = 0.05;
/// What a body weighs in the hand, as a share of its own weight: light enough to nudge the others where its full
/// weight would shove them about. It has its whole weight again as soon as it is let go or thrown.
const held_weight: f32 = 0.05;
/// A body farther than this from its place, in metres, is being kept from it. The longer that lasts, the more it
/// weighs, so it pushes its way through a pile; after this long, in seconds, it is stuck, and is let go.
const carry_slack: f32 = 0.75;
const longest_strain: f32 = 2.0;
/// A press let go sooner than this, in seconds, is a tap: it puts the body down.
const tap_time: f32 = 0.2;
/// How long a throw takes to wind up fully, in seconds; the speeds of the weakest and the strongest throw, in m/s.
const full_wind_up_time: f32 = 0.8;
const weakest_throw: f32 = 6.0;
const strongest_throw: f32 = 20.0;
/// How far past the place it is carried at a thrown body would meet the line of sight, in metres, if it flew straight.
const throw_convergence: f32 = 4.0;

/// `v`, shortened to `longest` when it is longer.
fn atMost(v: Vec, longest: f32) Vec {
    const v_length: f32 = length3(v);
    return if (v_length > longest) v * splat(longest / v_length) else v;
}

/// The radius of a sphere around a body, centred on it: exact for a box or a ball, and for any other shape taken from
/// the body's bounds, which is never too small.
fn radiusAround(world: *const zp.World, body: *const zp.Body) f32 {
    return switch (world.shapes.get(body.shape).*) {
        .box => |box| length3(box.half_extent),
        .sphere => |sphere| sphere.radius,
        else => length3(body.bounds.max - body.bounds.min) / 2.0,
    };
}

/// `rotation`, turned the short way until the body axis nearest to the vertical is vertical. A leaning cube sits flat
/// in the hand: it stacks, and the crosshair sees over it.
fn straightened(rotation: Quat) Quat {
    const up: Vec = vec(0.0, 1.0, 0.0);
    var nearest: Vec = up;
    var nearest_rise: f32 = 0.0;
    for ([_]Vec{ vec(1.0, 0.0, 0.0), vec(0.0, 1.0, 0.0), vec(0.0, 0.0, 1.0) }) |body_axis| {
        const axis: Vec = zm.rotate(rotation, body_axis);
        // An axis pointing down is as vertical as one pointing up.
        const upwards: Vec = if (axis[1] < 0.0) -axis else axis;
        if (upwards[1] > nearest_rise) {
            nearest_rise = upwards[1];
            nearest = upwards;
        }
    }
    return qmul(zm.quatFromTo(nearest, up), rotation);
}

/// The body under the crosshair, near enough to take: what a press would take now, and what is marked on screen.
fn bodyInReach(world: *const zp.World, view: View) ?zp.BodyIndex {
    const filter: zp.QueryFilter = .{ .include_sensors = false };
    const hit: zp.RayHit = zp.castRayClosest(world, view.eye, view.direction(), reach, filter) orelse return null;
    const can_be_taken: bool = world.bodies.data[hit.body].motion_type == .dynamic;
    return if (can_be_taken) hit.body else null;
}

/// Lets the player collide again with a body they held, once nothing of it touches them: a body let go against the
/// player would otherwise throw them aside.
fn meetAgainOnceClear(world: *const zp.World, carrier: *zp.CharacterVirtual) void {
    const index: zp.BodyIndex = carrier.filter.exclude;
    if (index == zp.none_body) {
        return;
    }
    const body: *const zp.Body = &world.bodies.data[index];
    const clear_distance: f32 = radiusAround(world, body) + cap_half_height + cap_radius;
    if (length3(body.com_pos - carrier.position) > clear_distance) {
        carrier.filter.exclude = zp.none_body;
    }
}

/// A body in the hand: how it is held, where the player faced when taking it, and what it weighs.
const Held = struct {
    body: zp.BodyHandle,
    /// The radius of the sphere around it, which sets how far away it is carried.
    radius: f32,
    /// How it is held, for a player who still faces the way they did when they took it.
    rotation: Quat,
    yaw_when_taken: f32,
    /// The inverses of its own mass and inertia, given back when it is let go.
    inverse_mass: f32,
    inverse_inertia: Vec,
    /// How long it has been kept from its place, in seconds.
    strain: f32 = 0,

    /// Makes the body weigh this share of its own weight.
    fn setWeight(held: *const Held, world: *zp.World, share: f32) void {
        const motion: *zp.Motion = &world.motion[held.body.index()];
        motion.inv_mass = held.inverse_mass / share;
        motion.inv_inertia_diagonal = held.inverse_inertia / splat(share);
    }

    /// How far ahead of the eye the body is carried: a larger one farther away.
    fn carryDistance(held: *const Held) f32 {
        return 1.2 + 1.5 * held.radius;
    }

    /// Where the body is carried: ahead of the view, its top just under the crosshair, which sees over it. It is never
    /// held into the ground the player stands on, whose friction would keep it from following.
    fn carryPlace(
        held: *const Held,
        body: *const zp.Body,
        carrier: *const zp.CharacterVirtual,
        view: View,
    ) Vec {
        const level_view: View = .{ .eye = view.eye, .yaw = view.yaw, .pitch = @max(view.pitch, lowest_carry_pitch) };
        const half_height: f32 = (body.bounds.max[1] - body.bounds.min[1]) / 2.0;
        const below_the_aim: Vec = vec(0.0, -half_height - 0.2 * held.radius, 0.0);
        var place: Vec = view.eye + level_view.direction() * splat(held.carryDistance()) + below_the_aim;
        const feet: f32 = carrier.position[1] - cap_half_height - cap_radius;
        place[1] = @max(place[1], feet + half_height + carry_clearance);
        return place;
    }

    /// The way the body is thrown. It is carried below the crosshair, so it flies up towards the line of sight: thrown
    /// with full strength, it stays near what the crosshair points at.
    fn throwDirection(held: *const Held, body: *const zp.Body, view: View) Vec {
        const aimed_at: Vec = view.eye + view.direction() * splat(held.carryDistance() + throw_convergence);
        return normalize3(aimed_at - body.com_pos);
    }
};

/// What the press of the action that is down now is for.
const Press = union(enum) {
    /// Nothing is pressed.
    none,
    /// Begun with the hand empty: it takes the first body the crosshair meets.
    seeking,
    /// It has done its work: the press that took a body winds no throw up, only the next one does.
    spent,
    /// Begun with the hand full: a throw, wound up for this long, in seconds.
    winding_up: f32,
};

/// The hand carries a body without freezing it. The body stays dynamic: each physics step the hand sets how fast it
/// should move to reach the place it is carried at, and the solver does the rest, so it bumps into the floor and the
/// other cubes instead of passing through them. How much a step may change that speed is limited: a body wedged
/// somewhere is pressed, never fired.
const Hand = struct {
    held: ?Held = null,
    press: Press = .none,

    /// How much of a full throw is wound up, from 0 to 1: 0 while the press is still short enough to be a tap.
    fn throwStrength(hand: *const Hand) f32 {
        return switch (hand.press) {
            .winding_up => |wound_up| clamp01((wound_up - tap_time) / (full_wind_up_time - tap_time)),
            .none, .seeking, .spent => 0,
        };
    }

    /// Lets go of the body, which keeps its speed.
    fn letGo(hand: *Hand, world: *zp.World) void {
        if (hand.held) |held| {
            held.setWeight(world, 1.0);
        }
        hand.held = null;
        if (hand.press == .winding_up) {
            hand.press = .spent;
        }
    }

    /// Takes the body under the crosshair, if there is one. The player stops colliding with it: a cube in hand must
    /// neither block its carrier nor lift them.
    fn take(
        hand: *Hand,
        world: *zp.World,
        carrier: *zp.CharacterVirtual,
        view: View,
    ) void {
        const index: zp.BodyIndex = bodyInReach(world, view) orelse return;
        const body: *const zp.Body = &world.bodies.data[index];
        const motion: *const zp.Motion = &world.motion[index];
        const held: Held = .{
            .body = .pack(@intCast(index), world.bodies.cycle[index]),
            .radius = radiusAround(world, body),
            .rotation = straightened(body.rot),
            .yaw_when_taken = view.yaw,
            .inverse_mass = motion.inv_mass,
            .inverse_inertia = motion.inv_inertia_diagonal,
        };
        held.setWeight(world, held_weight);
        hand.held = held;
        hand.press = .spent;
        carrier.filter.exclude = index;
    }

    /// The action's part of a frame: takes, winds up, throws or puts down. `carrier_velocity` is the player's, which a
    /// body thrown adds to its own.
    fn act(
        hand: *Hand,
        world: *zp.World,
        carrier: *zp.CharacterVirtual,
        carrier_velocity: Vec,
        view: View,
        is_action_down: bool,
        frame_time: f32,
    ) !void {
        if (is_action_down) {
            if (hand.press == .none) {
                hand.press = if (hand.held == null) .seeking else .{ .winding_up = 0 };
            }
            switch (hand.press) {
                .seeking => hand.take(world, carrier, view),
                .winding_up => |*wound_up| wound_up.* += frame_time,
                .none, .spent => {},
            }
            return;
        }
        switch (hand.press) {
            .winding_up => |wound_up| {
                const is_tap: bool = wound_up < tap_time;
                if (hand.held) |held| {
                    if (!is_tap) {
                        const body: *const zp.Body = &world.bodies.data[held.body.index()];
                        const throw_speed: f32 = lerp(weakest_throw, strongest_throw, hand.throwStrength());
                        const thrown: Vec = held.throwDirection(body, view) * splat(throw_speed) + carrier_velocity;
                        try world.setLinearVelocity(world.allocator, held.body, thrown);
                    }
                }
                hand.letGo(world);
            },
            .none, .seeking, .spent => {},
        }
        hand.press = .none;
    }

    /// The hand's part of a physics step, before the world's: moves the held body towards its place in front of the
    /// view.
    fn carry(
        hand: *Hand,
        world: *zp.World,
        carrier: *const zp.CharacterVirtual,
        carrier_velocity: Vec,
        view: View,
        step_time: f32,
    ) !void {
        const held: *Held = if (hand.held) |*body_held| body_held else return;
        const index: zp.BodyIndex = held.body.index();
        const body: *const zp.Body = &world.bodies.data[index];
        const to_place: Vec = held.carryPlace(body, carrier, view) - body.com_pos;

        const is_strained: bool = length3(to_place) > carry_slack;
        held.strain = if (is_strained) held.strain + step_time else 0;
        if (held.strain > longest_strain) {
            hand.letGo(world);
            return;
        }
        held.setWeight(world, lerp(held_weight, 1.0, held.strain / longest_strain));

        // The player's own velocity comes on top, or a body carried at a run would trail behind.
        const wanted_velocity: Vec = atMost(to_place * splat(carry_stiffness), carry_speed) + carrier_velocity;
        const velocity: Vec = world.getLinearVelocity(index);
        const velocity_change: Vec = atMost(wanted_velocity - velocity, carry_acceleration * step_time);
        // The world's step adds gravity to what is set here. Taken off beforehand, it does not make the body sag.
        const against_gravity: Vec = world.gravity * splat(-step_time);
        try world.setLinearVelocity(world.allocator, held.body, velocity + velocity_change + against_gravity);

        // The body turns with the player, who keeps seeing the side they took. The view's yaw grows clockwise seen
        // from above, a rotation about +Y the other way.
        const turned: Quat = zm.quatFromAxisAngle(vec(0.0, 1.0, 0.0), held.yaw_when_taken - view.yaw);
        const wanted_rotation: Quat = qmul(turned, held.rotation);
        const to_rotation: Quat = qmul(wanted_rotation, conjugate(body.rot));
        // q and -q are the same rotation: the one whose w is positive is the short way round.
        const short_way: f32 = if (to_rotation[3] < 0.0) -1.0 else 1.0;
        const turn_to_go: Vec = vec(to_rotation[0], to_rotation[1], to_rotation[2]) * splat(2.0 * short_way);
        const spin: Vec = world.getAngularVelocity(index);
        const spin_change: Vec =
            atMost(turn_to_go * splat(carry_stiffness) - spin, carry_spin_acceleration * step_time);
        try world.setAngularVelocity(world.allocator, held.body, spin + spin_change);
    }
};

// ---- The controls: what the player wants, whichever device they hold ----

/// Radians the view turns per logical pixel: of the mouse, and of a finger.
const mouse_sens: f32 = 0.0026;
const drag_sens: f32 = 0.005;
/// How far the thumb leaves the place it landed before the stick counts, and where it asks for full speed, in logical
/// pixels.
const stick_dead_radius: f32 = 8.0;
const stick_radius: f32 = 70.0;
/// A button answers a little beyond its rim: nobody looks at their thumb.
const button_forgiveness: f32 = 1.2;
/// The height of the bottom right corner that the page takes for its own fullscreen button, in logical pixels: JUMP
/// stays above it, or a thumb would leave fullscreen by jumping.
const page_corner: f32 = 66.0;

/// What the player wants this frame.
const Wishes = struct {
    /// Where to go, seen from the player: to the right, and forward. No longer than 1.
    move: Vec2 = .{ 0, 0 },
    /// How far to turn the view, in radians: to the right, and up.
    turn: Vec2 = .{ 0, 0 },
    /// Whether a jump was asked for this frame.
    jump: bool = false,
    /// Whether the action is held down (`Hand`).
    is_action_down: bool = false,

    fn addTurn(wishes: *Wishes, motion: Vec2, sensitivity: f32) void {
        // Down on screen, a positive y, is down for the view too.
        wishes.turn += Vec2{ motion[0], -motion[1] } * splat2(sensitivity);
    }
};

const Button = enum { jump, action };

const Circle = struct {
    center: Vec2,
    radius: f32,

    fn holds(circle: Circle, point: Vec2) bool {
        return length(point - circle.center) <= circle.radius * button_forgiveness;
    }
};

/// Where a button is: JUMP under the right thumb, the action beyond it on the thumb's arc, both sized by the screen's
/// shorter side.
fn circleOf(f: *const z.Frame, button: Button) Circle {
    const width: f32 = f.window.widthf();
    const height: f32 = f.window.heightf();
    const jump_radius: f32 = clamp(@min(width, height) * 0.11, 36.0, 56.0);
    const jump_center: Vec2 = .{ width - 1.5 * jump_radius, height - page_corner - 1.3 * jump_radius };
    return switch (button) {
        .jump => .{ .center = jump_center, .radius = jump_radius },
        .action => .{
            .center = jump_center - Vec2{ 1.9 * jump_radius, 1.7 * jump_radius },
            .radius = 1.1 * jump_radius,
        },
    };
}

/// What a finger does. It is decided where the finger lands and kept until it lifts, wherever it travels: a thumb on
/// the stick that crosses the middle of the screen still walks.
const FingerRole = enum { stick, look, jump, action };

/// A finger on the screen now, and one the controls follow since it landed.
const Touch = struct { id: i32, position: Vec2 };
const Finger = struct { id: i32, landed_at: Vec2, position: Vec2 };

fn roleForLanding(f: *const z.Frame, position: Vec2) FingerRole {
    if (circleOf(f, .action).holds(position)) {
        return .action;
    }
    if (circleOf(f, .jump).holds(position)) {
        return .jump;
    }
    const is_on_left_half: bool = position[0] < f.window.widthf() / 2.0;
    return if (is_on_left_half) .stick else .look;
}

/// The finger in this slot, or null past the last one. Windows reports a finger as the left mouse button, without a
/// touch point: it is one like the others here, under an id that no touch point has.
fn touchAt(f: *const z.Frame, slot: i32) ?Touch {
    const touch_point_count: i32 = z.getTouchPointCount(f.input);
    if (slot < touch_point_count) {
        return .{ .id = z.getTouchPointId(f.input, slot), .position = z.getTouchPosition(f.input, slot) };
    }
    const is_button_finger: bool = touch_point_count == 0 and slot == 0 and z.isMouseButtonDown(f.input, .left);
    return if (is_button_finger) .{ .id = -1, .position = z.getMousePosition(f.input) } else null;
}

fn isFingerDown(f: *const z.Frame, id: i32) bool {
    var slot: i32 = 0;
    while (touchAt(f, slot)) |touch| : (slot += 1) {
        if (touch.id == id) {
            return true;
        }
    }
    return false;
}

/// What the mouse's left button went down on, until it is let go.
const MousePress = enum { none, view, jump, action };

/// Whether the window holds the mouse, which then aims with no button down.
fn isMouseAiming(f: *const z.Frame) bool {
    return z.isPointerLocked(f.input);
}

const Controls = struct {
    fingers: EnumArray(FingerRole, ?Finger) = .initFill(null),
    mouse_press: MousePress = .none,
    /// Whether the mouse turned the view last frame. The frame a look begins is skipped: its motion includes the
    /// pointer's way to the click.
    was_mouse_looking: bool = false,

    fn isPressed(controls: *const Controls, button: Button) bool {
        return switch (button) {
            .jump => controls.fingers.get(.jump) != null or controls.mouse_press == .jump,
            .action => controls.fingers.get(.action) != null or controls.mouse_press == .action,
        };
    }

    fn roleOf(controls: *const Controls, id: i32) ?FingerRole {
        for (std.enums.values(FingerRole)) |role| {
            const finger: Finger = controls.fingers.get(role) orelse continue;
            if (finger.id == id) {
                return role;
            }
        }
        return null;
    }

    fn readKeyboard(f: *z.Frame, wishes: *Wishes) void {
        if (z.isKeyDown(f.input, .d)) {
            wishes.move[0] += 1;
        }
        if (z.isKeyDown(f.input, .a)) {
            wishes.move[0] -= 1;
        }
        if (z.isKeyDown(f.input, .w)) {
            wishes.move[1] += 1;
        }
        if (z.isKeyDown(f.input, .s)) {
            wishes.move[1] -= 1;
        }
        wishes.jump = z.isKeyPressed(f.input, .space);
        wishes.is_action_down = z.isKeyDown(f.input, .e);
        // A browser's own Escape ends fullscreen and gives the mouse back by itself; everywhere else this does.
        if (z.isKeyPressed(f.input, .escape)) {
            z.enableCursor(f.input);
            z.requestFullscreen(false);
        }
    }

    /// A click on the view asks for the mouse and the whole screen. Once the platform hands the mouse over, it aims
    /// with no button down, never meets a screen edge, and its left button is the action. Until then, or where that is
    /// refused, dragging with the left button looks, and the buttons on screen can be clicked.
    fn readMouse(controls: *Controls, f: *z.Frame, wishes: *Wishes) void {
        const is_aiming: bool = isMouseAiming(f);
        if (z.isMouseButtonPressed(f.input, .left)) {
            const position: Vec2 = z.getMousePosition(f.input);
            controls.mouse_press = if (is_aiming or circleOf(f, .action).holds(position))
                .action
            else if (circleOf(f, .jump).holds(position))
                .jump
            else
                .view;
            wishes.jump = wishes.jump or controls.mouse_press == .jump;
            if (controls.mouse_press == .view) {
                // The mouse first: a browser grants both for one click, and its fullscreen request uses the click up.
                z.disableCursor(f.input);
                z.requestFullscreen(true);
            }
        }
        // The click that hands the mouse over stays a press on the view until it is let go: it grabs nothing.
        wishes.is_action_down = wishes.is_action_down or controls.mouse_press == .action;

        const is_looking: bool = is_aiming or controls.mouse_press == .view;
        if (is_looking and controls.was_mouse_looking) {
            wishes.addTurn(z.getMouseDelta(f.input), mouse_sens);
        }
        controls.was_mouse_looking = is_looking;
        if (!z.isMouseButtonDown(f.input, .left)) {
            controls.mouse_press = .none;
        }

        // Hidden exactly while the window holds it. A refusal, Escape, or another window taking the focus must not
        // leave the pointer invisible.
        if (is_aiming) {
            z.hideCursor(f.input);
        } else {
            z.showCursor(f.input);
        }
    }

    /// Each finger by its role. A finger on a button looks too when it slides, so a throw is aimed by the thumb that
    /// winds it up.
    fn readFingers(controls: *Controls, f: *const z.Frame, wishes: *Wishes) void {
        for (std.enums.values(FingerRole)) |role| {
            const finger: Finger = controls.fingers.get(role) orelse continue;
            if (!isFingerDown(f, finger.id)) {
                controls.fingers.set(role, null);
            }
        }

        var slot: i32 = 0;
        while (touchAt(f, slot)) |touch| : (slot += 1) {
            if (controls.roleOf(touch.id)) |role| {
                const finger: *Finger = &controls.fingers.getPtr(role).*.?;
                if (role != .stick) {
                    wishes.addTurn(touch.position - finger.position, drag_sens);
                }
                finger.position = touch.position;
                continue;
            }
            const role: FingerRole = roleForLanding(f, touch.position);
            const is_role_free: bool = controls.fingers.get(role) == null;
            if (is_role_free) {
                const landed: Finger = .{ .id = touch.id, .landed_at = touch.position, .position = touch.position };
                controls.fingers.set(role, landed);
                // Once, as the thumb lands: one resting on the button must not jump again at every landing.
                wishes.jump = wishes.jump or role == .jump;
            }
        }

        wishes.is_action_down = wishes.is_action_down or controls.fingers.get(.action) != null;
        if (controls.fingers.get(.stick)) |thumb| {
            const pull: Vec2 = thumb.position - thumb.landed_at;
            const pull_length: f32 = length(pull);
            if (pull_length > stick_dead_radius) {
                const strength: f32 = @min(pull_length, stick_radius) / stick_radius;
                // Up on screen, a negative y, is forward.
                wishes.move += Vec2{ pull[0], -pull[1] } * splat2(strength / pull_length);
            }
        }
    }

    fn read(controls: *Controls, f: *z.Frame) Wishes {
        var wishes: Wishes = .{};
        readKeyboard(f, &wishes);

        // The mouse or fingers, never both: two look drivers must not be live at once. A browser reports every press as
        // a touch point, a mouse's included, and every finger as a left button, so neither count tells which it is.
        // The pointer's kind does. (Counting touch points took a mouse click for a finger: on the web the mouse was
        // never handed over, and moved the thumb stick instead.)
        if (z.pointerKind(f.input) == .mouse) {
            controls.fingers = .initFill(null);
            controls.readMouse(f, &wishes);
        } else {
            controls.mouse_press = .none;
            controls.was_mouse_looking = false;
            controls.readFingers(f, &wishes);
        }

        // Two keys at once are no faster than one.
        const wished_speed: f32 = length(wishes.move);
        if (wished_speed > 1.0) {
            wishes.move /= splat2(wished_speed);
        }
        return wishes;
    }
};

// ---- The demo ----

/// One of the scattered cubes, and the place it fell from.
const Cube = struct { body: zp.BodyHandle, home: Vec };

const State = struct {
    font: z.Font,
    scratch: ArenaAllocator,
    rng: Random.DefaultPrng,

    world: zp.World,
    cubes: [num_cubes]Cube,
    player: zp.CharacterVirtual,
    /// How the player really moved over the last physics step, walls and steps included, in m/s.
    player_velocity: Vec = splat(0.0),
    vel_y: f32 = 0, // vertical velocity we own (character owns horizontal slide)
    yaw: f32 = 0, // radians, 0 looks down -Z
    pitch: f32 = 0, // radians, clamped
    /// Seconds left on a buffered jump request. A tap lasts ONE frame; if that
    /// frame happens not to be a grounded one the jump would be silently lost,
    /// which is what made the button feel like it worked only once. Standard
    /// jump-buffering: remember the request briefly and spend it on landing.
    jump_buffer: f32 = 0,
    hand: Hand = .{},
    controls: Controls = .{},

    fn view(s: *const State) View {
        const eye: Vec = s.player.position + vec(0.0, eye_height, 0.0);
        return .{ .eye = eye, .yaw = s.yaw, .pitch = s.pitch };
    }
};

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    var world: zp.World = try .init(gpa, 256);

    // Floor: a big flat static box centred at the origin, top at y = 0.
    const floor_shape: zp.ShapeId = try world.shapes.add(gpa, .{
        .box = .{ .half_extent = vec(30.0, 0.5, 30.0), .convex_radius = 0.05 },
    });
    _ = try world.createBody(.{
        .shape = floor_shape,
        .position = vec(0.0, -0.5, 0.0),
        .motion_type = .static,
        .material = 0,
    });

    var rng: Random.DefaultPrng = .init(0xF00D_CA75);
    const rand: Random = rng.random();

    // A scatter of random-sized dynamic cubes that fall into a loose pile.
    var cubes: [num_cubes]Cube = undefined;
    for (&cubes, 0..) |*cube, i| {
        const he: f32 = 0.3 + rand.float(f32) * 0.7; // half-extent 0.3 .. 1.0
        const shape: zp.ShapeId = try world.shapes.add(gpa, .{
            .box = .{ .half_extent = vec(he, he, he), .convex_radius = 0.03 },
        });
        const px: f32 = (rand.float(f32) - 0.5) * 12.0;
        const pz: f32 = (rand.float(f32) - 0.5) * 12.0;
        const py: f32 = 2.0 + rand.float(f32) * 6.0;
        const home: Vec = vec(px, py, pz);
        const body: zp.BodyHandle = try world.createBody(.{
            .shape = shape,
            .position = home,
            .material = @intCast(1 + (i % cube_palette.len)),
        });
        cube.* = .{ .body = body, .home = home };
    }

    // The player: a capsule character controller, dropped in a clear spot.
    const cap_shape: zp.ShapeId = try world.shapes.add(gpa, .{
        .capsule = .{ .half_height = cap_half_height, .radius = cap_radius },
    });

    s.* = .{
        .font = try z.loadFont(f, gpa, atkinson_mono_ttf, 20),
        .scratch = ArenaAllocator.init(gpa),
        .rng = rng,
        .world = world,
        .cubes = cubes,
        .player = .{
            .shape = cap_shape,
            .position = player_home,
        },
        .yaw = 0, // look toward -Z, into the pile
    };
}

fn deinit(gpa: Allocator, s: *State) void {
    z.unloadFont(gpa, s.font);
    s.player.deinit(gpa);
    s.world.deinit(gpa);
    s.scratch.deinit();
}

/// Puts back what went over the floor's edge: a thrown cube falls from where it first fell, and the player starts
/// again. Nothing here may fall forever, gathering speed without end.
fn returnTheLost(s: *State) !void {
    const gpa: Allocator = s.world.allocator;
    for (s.cubes) |cube| {
        const index: zp.BodyIndex = cube.body.index();
        if (s.world.bodies.data[index].com_pos[1] > lost_height) {
            continue;
        }
        try s.world.setTransform(gpa, index, cube.home, zm.quat_identity);
        try s.world.setLinearVelocity(gpa, cube.body, splat(0.0));
        try s.world.setAngularVelocity(gpa, cube.body, splat(0.0));
    }
    if (s.player.position[1] < lost_height) {
        s.player.position = player_home;
        s.vel_y = 0;
        s.hand.letGo(&s.world);
    }
}

/// The world's part of a frame: the hand acts, then step by step the character walks, the hand carries, and the bodies
/// move.
fn simulate(s: *State, wishes: Wishes, delta_time: f32) !void {
    const frame_time: f32 = clamp(delta_time, 0.0, longest_frame);
    if (frame_time == 0.0) {
        return;
    }
    try s.hand.act(&s.world, &s.player, s.player_velocity, s.view(), wishes.is_action_down, frame_time);

    // Vertical velocity: we integrate gravity ourselves and set it on the
    // character; the character owns the horizontal slide against the world.
    const grounded: bool = s.player.isSupported();
    if (grounded and s.vel_y < 0) {
        s.vel_y = 0; // rest on the ground
    }
    // Buffer the request rather than requiring the tap to land on a grounded
    // frame: isSupported() flickers while the capsule settles, so a one-frame
    // request loses the race often enough to feel broken.
    if (wishes.jump) {
        s.jump_buffer = jump_buffer_time;
    }
    if (s.jump_buffer > 0 and grounded) {
        s.vel_y = jump_speed;
        s.jump_buffer = 0;
    }
    s.jump_buffer = @max(0.0, s.jump_buffer - frame_time);
    s.vel_y += s.world.gravity[1] * frame_time;

    // Compose the character velocity: horizontal from input, vertical from us.
    const forward: Vec = vec(@sin(s.yaw), 0.0, -@cos(s.yaw));
    const right: Vec = vec(@cos(s.yaw), 0.0, @sin(s.yaw));
    const walk: Vec = (right * splat(wishes.move[0]) + forward * splat(wishes.move[1])) * splat(move_speed);

    // The twentieth taken off keeps a frame measured a hair over a sixtieth of a second in one step.
    const step_count: u32 = @max(1, zm.ceili(u32, frame_time / longest_step - 0.05));
    const step_time: f32 = frame_time / _f32(step_count);
    for (0..step_count) |_| {
        const position_before: Vec = s.player.position;
        s.player.linear_velocity = vec(walk[0], s.vel_y, walk[2]);
        const scratch: Allocator = s.scratch.allocator();
        try zp.characterExtendedUpdate(&s.world, &s.player, step_time, s.world.gravity, .{}, scratch);
        s.player_velocity = (s.player.position - position_before) / splat(step_time);

        if (s.hand.held == null) {
            meetAgainOnceClear(&s.world, &s.player);
        }
        try s.hand.carry(&s.world, &s.player, s.player_velocity, s.view(), step_time);
        try zp.step(&s.world, step_time);
    }
    try returnTheLost(s);
}

// ---- The screen ----

fn faded(color: Color, strength: f32) Color {
    var result: Color = color;
    result.a = @round(_f32(color.a) * strength);
    return result;
}

/// A ring just outside `radius` that fills clockwise from the top as a throw winds up.
fn drawWindUp(f: *z.Frame, center: Vec2, radius: f32, wound_up: f32) void {
    const top: f32 = -pi / 2.0;
    f.gl.ring(center, radius + 4.0, radius + 10.0, top, top + tau * wound_up, 36, .{ .color = mark_col });
}

/// A button's face and rim; one with nothing to do is faint.
fn drawFace(f: *z.Frame, circle: Circle, is_pressed: bool, strength: f32) void {
    const face: Color = if (is_pressed) pressed_face_col else face_col;
    f.gl.circle(circle.center, circle.radius, .{ .color = faded(face, strength) });
    f.gl.circle(circle.center, circle.radius, .{ .color = faded(rim_col, strength), .outline = 2.5 });
}

/// Text centred across a button, `lower` button radii below its middle, `size` radii tall.
fn drawLabel(
    f: *z.Frame,
    font: *const z.Font,
    circle: Circle,
    label: []const u8,
    lower: f32,
    size: f32,
    strength: f32,
) void {
    const text_size: f32 = size * circle.radius;
    const middle: Vec2 = circle.center + Vec2{ 0, lower * circle.radius };
    const corner: Vec2 = middle - z.measureText(font.*, label, text_size) / splat2(2.0);
    f.gl.text(corner, label, .{ .size = text_size, .color = faded(label_col, strength), .font = font });
}

/// An arrow head pointing up, in a button's upper half: two bars meeting at its tip, their ends rounded.
fn drawUpArrow(f: *z.Frame, circle: Circle) void {
    const reach_out: f32 = 0.34 * circle.radius;
    const thickness: f32 = 0.13 * circle.radius;
    const tip: Vec2 = circle.center - Vec2{ 0, 0.48 * circle.radius };
    f.gl.circle(tip, thickness / 2.0, .{ .color = label_col });
    for ([_]f32{ -1.0, 1.0 }) |side| {
        const foot: Vec2 = tip + Vec2{ side * reach_out, reach_out };
        f.gl.line(tip, foot, .{ .color = label_col, .thickness = thickness });
        f.gl.circle(foot, thickness / 2.0, .{ .color = label_col });
    }
}

fn drawStick(f: *z.Frame, center: Vec2, knob: Vec2, strength: f32) void {
    f.gl.circle(center, stick_radius, .{ .color = faded(stick_col, strength) });
    f.gl.circle(center, stick_radius, .{ .color = faded(rim_col, strength), .outline = 2.0 });
    f.gl.circle(knob, 28.0, .{ .color = faded(stick_knob_col, strength) });
}

/// Whether to speak to thumbs: the last pointer was a finger, or the window is as narrow as a phone's - which has seen
/// no finger yet when the page opens.
fn isForThumbs(f: *const z.Frame) bool {
    return z.pointerKind(f.input) != .mouse or z.ui.Ui.isNarrow(f.window.widthf());
}

/// The thumb stick and the two buttons. The stick is where the thumb landed; until one does, it waits in the corner,
/// faint, to show that the left thumb has one.
fn drawTouchControls(f: *z.Frame, s: *const State, can_take: bool) void {
    if (s.controls.fingers.get(.stick)) |thumb| {
        const pull: Vec2 = thumb.position - thumb.landed_at;
        const kept: f32 = @min(1.0, stick_radius / @max(length(pull), 1.0));
        drawStick(f, thumb.landed_at, thumb.landed_at + pull * splat2(kept), 1.0);
    } else if (isForThumbs(f)) {
        const corner: Vec2 = .{ 1.4 * stick_radius, f.window.heightf() - 1.4 * stick_radius };
        drawStick(f, corner, corner, 0.35);
    }

    const jump: Circle = circleOf(f, .jump);
    drawFace(f, jump, s.controls.isPressed(.jump), 1.0);
    drawUpArrow(f, jump);
    drawLabel(f, &s.font, jump, "JUMP", 0.4, 0.36, 1.0);

    const action: Circle = circleOf(f, .action);
    const is_full: bool = s.hand.held != null;
    const strength: f32 = if (is_full or can_take) 1.0 else 0.4;
    drawFace(f, action, s.controls.isPressed(.action), strength);
    if (is_full) {
        drawLabel(f, &s.font, action, "THROW", -0.1, 0.4, strength);
        drawLabel(f, &s.font, action, "tap: put down", 0.36, 0.2, strength);
    } else {
        drawLabel(f, &s.font, action, "GRAB", 0.0, 0.4, strength);
    }
    const wound_up: f32 = s.hand.throwStrength();
    if (wound_up > 0.0) {
        drawWindUp(f, action.center, action.radius, wound_up);
    }
}

/// What a keyboard and a mouse can do now.
fn mouseHint(f: *const z.Frame, s: *const State) []const u8 {
    const is_full: bool = s.hand.held != null;
    if (isMouseAiming(f)) {
        return if (is_full)
            "left button: tap to put down, hold to throw"
        else
            "WASD: move - space: jump - left button: grab - esc: leave";
    }
    return if (is_full)
        "E: tap to put down, hold to throw"
    else
        "click: fullscreen mouse aim - WASD: move - space: jump - E: grab";
}

fn drawCross(
    f: *z.Frame,
    center: Vec2,
    arm: f32,
    thickness: f32,
    color: Color,
) void {
    f.gl.line(center - Vec2{ arm, 0 }, center + Vec2{ arm, 0 }, .{ .color = color, .thickness = thickness });
    f.gl.line(center - Vec2{ 0, arm }, center + Vec2{ 0, arm }, .{ .color = color, .thickness = thickness });
}

/// The crosshair lights up over a cube near enough to take. Its dark edge keeps it in sight on a cube of its colour.
fn drawHud(f: *z.Frame, s: *const State, can_take: bool) void {
    const center: Vec2 = .{ f.window.widthf() / 2.0, f.window.heightf() / 2.0 };
    drawCross(f, center, 11.5, 5.0, cross_edge_col);
    drawCross(f, center, 10.0, 2.0, if (can_take) mark_col else cross_col);

    // The window holding the mouse leaves no pointer to press the buttons with, and no need to.
    if (isMouseAiming(f)) {
        const wound_up: f32 = s.hand.throwStrength();
        if (wound_up > 0.0) {
            drawWindUp(f, center, 14.0, wound_up);
        }
    } else {
        drawTouchControls(f, s, can_take);
    }

    if (isForThumbs(f)) {
        // Short enough for a phone held upright; the buttons say the rest.
        common.caption(f.gl, s.font, "left thumb: move - right thumb: look");
    } else {
        const footing: []const u8 = if (s.player.isSupported()) "on ground" else "in air";
        common.captionf(f.gl, s.font, "{s} - {s}", .{ mouseHint(f, s), footing });
    }
}

fn update(f: *z.Frame, s: *State) void {
    _ = s.scratch.reset(.retain_capacity);

    const wishes: Wishes = s.controls.read(f);
    s.yaw += wishes.turn[0];
    s.pitch = clamp(s.pitch + wishes.turn[1], -pitch_limit, pitch_limit);
    // This can only fail by running out of memory: the frame callback that contains it returns `void` by
    // the engine's design, so there is nothing to propagate to. Swallowing leaves the world un-stepped for
    // one frame, which is the least-bad outcome available here - and is why the rule wants it said out
    // loud rather than written silently.
    // lint:off catch-suppression: OOM only, void callback - see above
    simulate(s, wishes, f.time.delta_time) catch {};

    const view: View = s.view();
    const in_reach: ?zp.BodyIndex = if (s.hand.held == null) bodyInReach(&s.world, view) else null;
    const cam: Camera3D = .{
        .position = view.eye,
        .target = view.eye + view.direction(),
        .up = vec(0.0, 1.0, 0.0),
        .fovy_deg = 70,
        .projection = 0,
    };

    z.beginDrawing(f.gl);
    z.clearBackground(f.gl, sky_col);

    z.beginMode3D(f.gl, cam);
    const style: render.Style = .{
        .palette = &cube_palette,
        .static_color = c.slate_600,
        .marked_body = in_reach,
    };
    render.drawWorld(f.gl, &s.world, style);
    z.endMode3D(f.gl);

    drawHud(f, s, in_reach != null);
    z.endDrawing(f.gl);
}

/// Descriptor-only: the runner (standalone) or a launcher drives this.
pub const app: z.AppSpec(State) = .{
    .config = .{
        .window = .{
            .title = "zimr - WebGPU - fps playground",
            .width = 900,
            .height = 520,
            .scale_mode = .responsive,
            .depth_format = .depth24_plus,
        },
    },
    .init = initState,
    .memory = .managed,
    .deinit = deinit,
    .update = update,
};
