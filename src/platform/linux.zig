//! src/platform/linux.zig - the Linux platform: the contract's requests (`contract.zig`), carried out with the X11
//! window `native_loop.zig` owns (`x11.zig`), ALSA (`alsa.zig`), Linux evdev (`/dev/input/event*`), and the system's
//! own calls (`native_os.zig`).
//!
//! Stages L3 through L8 (`linux_port_plan.md`) are all wired here:
//!   - L3/L4: window size, title, fullscreen, show/position/limits, cursors, pointer lock, layout key names
//!   - L5: X11 `CLIPBOARD` copy/paste, `keepAwake`, `openUrl` (`xdg-open`), monitors
//!   - L6: ALSA (`libasound.so.2` via `dlopen`) pull-thread audio with silent real-time fallback when absent
//!   - L7: gamepads (`/dev/input/event*`): each driver's codes read by a table or by their meaning, `FF_RUMBLE`
//!   - L8: XDND dropped files and `zenity`/`kdialog` Open/Save dialogs (driven in `native_loop.zig`)

const std = @import("std");
const builtin = @import("builtin");
const bufPrint = std.fmt.bufPrint;
const parseInt = std.fmt.parseInt;
const startsWith = std.mem.startsWith;
const alsa = @import("../alsa.zig");
const contract = @import("contract.zig");
const console = @import("console.zig");
const gamepad_table = @import("../gamepad_table.zig");
const gamepads_file = @import("../gamepads.zig");
const native_input = @import("../native_input.zig");
const native_websocket = @import("../net_core.zig").native_websocket;
const native_loop = @import("../native_loop.zig");
const native_os = @import("../native_os.zig");
const native_window = @import("../native_window.zig");
const zm = @import("zm");
const _f32 = zm._f32;
const clamp = zm.clamp;
const _usize = zm._usize;
const trunci = zm.trunci;
const Size = contract.Size;
const Cursor = contract.Cursor;
const FullscreenWay = contract.FullscreenWay;
const TextInputOptions = contract.TextInputOptions;
const TextInputArea = contract.TextInputArea;
const AudioFormat = contract.AudioFormat;
const AudioOutputKind = contract.AudioOutputKind;
const AudioRenderCallback = contract.AudioRenderCallback;
const GamepadSlot = contract.GamepadSlot;
const Gamepad = contract.Gamepad;
const GamepadButton = contract.GamepadButton;
const GamepadKind = contract.GamepadKind;
const Motors = gamepads_file.Motors;
const gamepad_slots = contract.gamepad_slots;
const Rumble = contract.Rumble;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;

/// How this platform's output gets its frames (`contract.AudioOutputKind`): ALSA's render thread asks the renderer
/// for them as the device needs them (stage L6).
pub const audio_output_kind: AudioOutputKind = .pull_on_audio_thread;

// ---- Stage L5: browser launch child process ----

// lint:off module-var: the child watcher for `xdg-open` so launched browsers are reaped without zombie processes
var url_opener: native_os.ChildProgram = .{};

// ---- Stage L6: ALSA pull-thread sound output ----

const audio_block_frames: usize = 512;
const audio_max_channels: usize = 2;
const audio_target_latency_us: c_uint = 20_000;

const AudioState = struct {
    running: std.atomic.Value(bool) = .init(false),
    stopping: std.atomic.Value(bool) = .init(false),
    sample_rate: u32 = 48_000,
    channels: u8 = 2,
    callback: ?AudioRenderCallback = null,
    thread: ?std.Thread = null,
    latency_ms_bits: std.atomic.Value(u64) = .init(0),
    output_kind: std.atomic.Value(u8) = .init(0), // 0 = inactive, 1 = alsa default, 2 = silent fallback
};

// lint:off module-var: the Linux platform's one sound output and its render thread
var audio_state: AudioState = .{};

fn storeLatencyMs(ms: f64) void {
    audio_state.latency_ms_bits.store(@bitCast(ms), .release);
}

fn loadLatencyMs() f64 {
    return @bitCast(audio_state.latency_ms_bits.load(.acquire));
}

fn sleepMilliseconds(ms: u32) void {
    var req: std.os.linux.timespec = .{
        .sec = @intCast(ms / 1000),
        .nsec = @intCast((ms % 1000) * 1_000_000),
    };
    _ = std.os.linux.nanosleep(&req, null);
}

fn drainWithoutDevice(
    callback: AudioRenderCallback,
    sample_rate: u32,
    channels: u8,
) void {
    audio_state.output_kind.store(2, .release);
    storeLatencyMs(0);
    var scratch: [audio_block_frames * audio_max_channels]f32 = undefined;
    const ch_count: usize = @min(@max(@as(usize, channels), 1), audio_max_channels);
    const block_samples: usize = audio_block_frames * ch_count;
    const block_ms: u32 = @max(trunci(u32, alsa.framesToMilliseconds(audio_block_frames, sample_rate)), 1);
    var elapsed_ms: u32 = 0;
    while (!audio_state.stopping.load(.acquire) and elapsed_ms < 1000) {
        const now_ms: f64 = native_os.monotonicMilliseconds();
        callback.render(callback.context, scratch[0..block_samples], .{
            .asked_at_ms = now_ms,
            .first_frame_out_ms = now_ms,
        });
        sleepMilliseconds(block_ms);
        elapsed_ms += block_ms;
    }
}

fn streamAlsaOnce(
    asound: *const alsa.Asound,
    pcm: *alsa.Pcm,
    callback: AudioRenderCallback,
    sample_rate: u32,
    channels: u8,
) void {
    var buffer_frames: alsa.Uframes = 0;
    var period_frames: alsa.Uframes = 0;
    if (asound.snd_pcm_get_params(pcm, &buffer_frames, &period_frames) < 0) {
        buffer_frames = @intCast((sample_rate * 20) / 1000);
    }
    const ch_count: usize = @min(@max(@as(usize, channels), 1), audio_max_channels);
    audio_state.output_kind.store(1, .release);
    storeLatencyMs(alsa.framesToMilliseconds(@intCast(buffer_frames), sample_rate));

    var samples: [audio_block_frames * audio_max_channels]f32 = undefined;
    while (!audio_state.stopping.load(.acquire)) {
        const wait_rc: c_int = asound.snd_pcm_wait(pcm, 100);
        if (wait_rc < 0) {
            if (asound.snd_pcm_recover(pcm, wait_rc, 1) < 0) {
                return;
            }
            continue;
        }
        if (wait_rc == 0) {
            continue;
        }
        const avail: alsa.Sframes = asound.snd_pcm_avail_update(pcm);
        if (avail < 0) {
            if (asound.snd_pcm_recover(pcm, @intCast(avail), 1) < 0) {
                return;
            }
            continue;
        }
        if (avail == 0) {
            continue;
        }
        const room_u64: u64 = @intCast(avail);
        const queued: u64 = alsa.queuedFramesAhead(@intCast(buffer_frames), room_u64);
        const to_write: usize = @min(_usize(room_u64), audio_block_frames);
        const now_ms: f64 = native_os.monotonicMilliseconds();
        const lead_ms: f64 = alsa.framesToMilliseconds(queued, sample_rate);
        callback.render(callback.context, samples[0 .. to_write * ch_count], .{
            .asked_at_ms = now_ms,
            .first_frame_out_ms = now_ms + lead_ms,
        });
        const written: alsa.Sframes = asound.snd_pcm_writei(pcm, @ptrCast(&samples[0]), @intCast(to_write));
        if (written == alsa.err_again) {
            continue;
        }
        if (written < 0) {
            if (asound.snd_pcm_recover(pcm, @intCast(written), 1) < 0) {
                return;
            }
            continue;
        }
        if (asound.snd_pcm_state(pcm) == alsa.SND_PCM_STATE_PREPARED) {
            _ = asound.snd_pcm_start(pcm);
        }
    }
}

fn audioThreadMain() void {
    const callback: AudioRenderCallback = audio_state.callback orelse return;
    const rate: u32 = audio_state.sample_rate;
    const channels: u8 = audio_state.channels;

    const asound_opt: ?alsa.Asound = alsa.load() catch null;
    if (asound_opt == null) {
        while (!audio_state.stopping.load(.acquire)) {
            drainWithoutDevice(callback, rate, channels);
        }
        return;
    }
    const asound: alsa.Asound = asound_opt.?;
    _ = asound.snd_lib_error_set_handler(@ptrCast(&alsa.silentErrorHandler));

    while (!audio_state.stopping.load(.acquire)) {
        var pcm_opt: ?*alsa.Pcm = null;
        const open_rc: c_int = asound.snd_pcm_open(
            &pcm_opt,
            "default",
            alsa.SND_PCM_STREAM_PLAYBACK,
            alsa.SND_PCM_NONBLOCK,
        );
        if (open_rc < 0 or pcm_opt == null) {
            drainWithoutDevice(callback, rate, channels);
            continue;
        }
        const pcm: *alsa.Pcm = pcm_opt.?;
        const params_rc: c_int = asound.snd_pcm_set_params(
            pcm,
            alsa.SND_PCM_FORMAT_FLOAT_LE,
            alsa.SND_PCM_ACCESS_RW_INTERLEAVED,
            channels,
            rate,
            1,
            audio_target_latency_us,
        );
        if (params_rc < 0) {
            _ = asound.snd_pcm_close(pcm);
            drainWithoutDevice(callback, rate, channels);
            continue;
        }
        streamAlsaOnce(&asound, pcm, callback, rate, channels);
        _ = asound.snd_pcm_drop(pcm);
        _ = asound.snd_pcm_close(pcm);
        if (!audio_state.stopping.load(.acquire)) {
            sleepMilliseconds(100);
        }
    }
}

// ---- Stage L7: gamepads, each an event device of the kernel (`/dev/input/event*`) ----
//
// The kernel's drivers do the talking with a gamepad; what comes out are changes of keys and axes, by codes. The tables
// of other makers' gamepads count those codes in their order (`EvdevReader.number`), and a gamepad that no table knows
// is read by what the codes mean (`EvdevReader.layoutByMeaning`).

const ev_syn: u16 = 0x00;
const ev_key: u16 = 0x01;
const ev_abs: u16 = 0x03;
const ev_ff: u16 = 0x15;
const syn_report: u16 = 0;
const syn_dropped: u16 = 3;

const btn_joystick: u16 = 0x120;
const btn_south: u16 = 0x130;
const btn_east: u16 = 0x131;
const btn_north: u16 = 0x133;
const btn_west: u16 = 0x134;
const btn_tl: u16 = 0x136;
const btn_tr: u16 = 0x137;
const btn_tl2: u16 = 0x138;
const btn_tr2: u16 = 0x139;
const btn_select: u16 = 0x13a;
const btn_start: u16 = 0x13b;
const btn_mode: u16 = 0x13c;
const btn_thumbl: u16 = 0x13d;
const btn_thumbr: u16 = 0x13e;
const btn_digi: u16 = 0x140;
const btn_dpad_up: u16 = 0x220;
const btn_dpad_down: u16 = 0x221;
const btn_dpad_left: u16 = 0x222;
const btn_dpad_right: u16 = 0x223;
const btn_trigger_happy: u16 = 0x2c0;

const abs_x: u16 = 0x00;
const abs_y: u16 = 0x01;
const abs_z: u16 = 0x02;
const abs_rx: u16 = 0x03;
const abs_ry: u16 = 0x04;
const abs_rz: u16 = 0x05;
const abs_gas: u16 = 0x09;
const abs_brake: u16 = 0x0a;
const abs_hat0x: u16 = 0x10;
const abs_hat0y: u16 = 0x11;
const abs_hat2x: u16 = 0x14;
const abs_hat2y: u16 = 0x15;
const abs_hat3y: u16 = 0x17;

const ff_rumble: u16 = 0x50;
const accelerometer_property: usize = 0x06;

const key_code_count: usize = 0x300;
const axis_code_count: usize = 0x40;

const EvdevEvent = extern struct {
    sec: c_long = 0,
    usec: c_long = 0,
    type: u16 = 0,
    code: u16 = 0,
    value: i32 = 0,
};

const EvdevId = extern struct { bus: u16 = 0, vendor: u16 = 0, product: u16 = 0, version: u16 = 0 };

const EvdevAxis = extern struct {
    value: i32 = 0,
    minimum: i32 = 0,
    maximum: i32 = 0,
    fuzz: i32 = 0,
    flat: i32 = 0,
    resolution: i32 = 0,

    /// A value of the axis, from -1 at its minimum to 1 at its maximum.
    fn place(axis: EvdevAxis, value: i32) f32 {
        const reach: f32 = _f32(axis.maximum) - _f32(axis.minimum);
        if (reach <= 0) {
            return 0;
        }
        return clamp((_f32(value) - _f32(axis.minimum)) / reach * 2 - 1, -1, 1);
    }

    /// Whether it may be one axis of a hat, which has three places, and not of a stick: the kernel does not say.
    fn isDigital(axis: EvdevAxis) bool {
        const has_three_places: bool = axis.minimum == -1 and axis.maximum == 1;
        return has_three_places or (axis.fuzz == 0 and axis.flat == 0 and axis.resolution == 0);
    }
};

const FfTrigger = extern struct { button: u16 = 0, interval: u16 = 0 };
const FfReplay = extern struct { length: u16 = 0, delay: u16 = 0 };
const FfRumbleEffect = extern struct { strong_magnitude: u16 = 0, weak_magnitude: u16 = 0 };
const FfPeriodicPad = extern struct { words: [3]u64 = .{ 0, 0, 0 }, ptr: ?*anyopaque = null };
const FfEffect = extern struct {
    type: u16 = ff_rumble,
    id: i16 = -1,
    direction: u16 = 0,
    trigger: FfTrigger = .{},
    replay: FfReplay = .{},
    u: extern union {
        rumble: FfRumbleEffect,
        pad: FfPeriodicPad,
    } = .{ .rumble = .{} },
};

comptime {
    if (builtin.target.os.tag == .linux and @sizeOf(c_long) == 8) {
        const has_kernel_sizes: bool = @sizeOf(EvdevEvent) == 24 and @sizeOf(EvdevAxis) == 24 and
            @sizeOf(EvdevId) == 8 and @sizeOf(FfEffect) == 48;
        if (!has_kernel_sizes) {
            @compileError("the event devices' structs do not have the sizes of linux/input.h");
        }
    }
}

fn testBit(bits: []const u8, bit: usize) bool {
    const byte_index: usize = bit / 8;
    return byte_index < bits.len and bits[byte_index] & (@as(u8, 1) << @intCast(bit % 8)) != 0;
}

/// What an event device says of itself when it is opened.
const EvdevAbout = struct {
    id: EvdevId = .{},
    name: []const u8 = "",
    /// One bit for each code that the device has.
    keys: [key_code_count / 8]u8 = @splat(0),
    axes: [axis_code_count / 8]u8 = @splat(0),
    /// Each axis's reach, by its code.
    ranges: [axis_code_count]EvdevAxis = @splat(.{}),
    /// An accelerometer in a gamepad is a device of its own.
    is_accelerometer: bool = false,

    fn hasKey(about: *const EvdevAbout, code: u16) bool {
        return testBit(&about.keys, code);
    }

    fn hasAxis(about: *const EvdevAbout, code: u16) bool {
        return testBit(&about.axes, code);
    }

    /// Whether the kernel's own driver for Sony's or Nintendo's gamepads speaks: it marks the version so, and gives the
    /// four buttons codes by their places, where other drivers go by the letters of an Xbox gamepad.
    fn isKernelDriver(about: *const EvdevAbout) bool {
        return about.id.version & 0x8000 != 0;
    }
};

/// How one gamepad's codes become its buttons and sticks, and what it says now.
const EvdevReader = struct {
    kind: GamepadKind = .other,
    part: gamepads_file.Part = .whole,
    layout: gamepad_table.Layout = @splat(no_source),
    /// For each key code the number of its button, or `no_number`.
    button_numbers: [key_code_count]u8 = @splat(no_number),
    /// For each axis code the number of its axis - of its hat, for the codes of one - or `no_number`.
    axis_numbers: [axis_code_count]u8 = @splat(no_number),
    are_hats: [4]bool = @splat(false),
    ranges: [axis_code_count]EvdevAxis = @splat(.{}),
    raw: gamepads_file.RawPad = .{},

    const no_number: u8 = 0xff;
    const no_source: u8 = 0xff;

    /// The reader for a device, or null for one that is no gamepad.
    fn init(about: *const EvdevAbout) ?EvdevReader {
        const table_pad: ?*const gamepad_table.Pad = gamepads_file.findPad(&gamepad_table.linux, .{
            .vendor = about.id.vendor,
            .product = about.id.product,
            .version = about.id.version,
            .bus = @truncate(about.id.bus),
            .name = about.name,
        });
        var has_joystick_key: bool = false;
        for (btn_joystick..btn_digi) |code| {
            has_joystick_key = has_joystick_key or about.hasKey(@intCast(code));
        }
        const has_stick_or_pad: bool = about.hasAxis(abs_x) or about.hasAxis(abs_rx) or about.hasAxis(abs_hat0x) or
            about.hasKey(btn_dpad_up);
        const looks_like_one: bool = about.hasKey(btn_south) or about.hasKey(btn_dpad_up);
        const is_gamepad: bool = !about.is_accelerometer and has_stick_or_pad and
            (looks_like_one or (has_joystick_key and table_pad != null));
        if (!is_gamepad) {
            return null;
        }
        var reader: EvdevReader = .{
            .kind = gamepads_file.kindOf(about.id.vendor, about.id.product),
            .ranges = about.ranges,
        };
        reader.number(about);
        const nintendo: u16 = 0x057e;
        const is_joycon: bool = about.id.vendor == nintendo and about.isKernelDriver() and
            about.hasAxis(abs_x) != about.hasAxis(abs_rx);
        if (is_joycon) {
            const is_left: bool = about.hasAxis(abs_x);
            reader.part = if (is_left) .left_half else .right_half;
            reader.kind = if (is_left) .joycon_left else .joycon_right;
        }
        if (table_pad != null and !is_joycon) {
            reader.layout = gamepad_table.linux.layouts[table_pad.?.layout];
            if (reader.kind == .other and table_pad.?.has_nintendo_letters) {
                reader.kind = .switch_pro;
            }
        } else {
            reader.layout = reader.layoutByMeaning(about);
        }
        return reader;
    }

    /// Gives the codes their numbers, in the order in which the tables count them: the keys from the first joystick's
    /// on, then those before it; the hats; and the axes that belong to no hat.
    fn number(reader: *EvdevReader, about: *const EvdevAbout) void {
        var button_count: u8 = 0;
        for (0..key_code_count) |index| {
            const code: usize = (index + btn_joystick) % key_code_count;
            if (about.hasKey(@intCast(code)) and button_count < reader.raw.buttons.len) {
                reader.button_numbers[code] = button_count;
                button_count += 1;
            }
        }
        var hat_count: u8 = 0;
        for (&reader.are_hats, 0..) |*is_hat, hat| {
            const code_x: u16 = @intCast(abs_hat0x + hat * 2);
            const has_x: bool = about.hasAxis(code_x);
            const has_y: bool = about.hasAxis(code_x + 1);
            is_hat.* = (has_x or has_y) and (!has_x or about.ranges[code_x].isDigital()) and
                (!has_y or about.ranges[code_x + 1].isDigital());
            if (is_hat.*) {
                reader.axis_numbers[code_x] = hat_count;
                reader.axis_numbers[code_x + 1] = hat_count;
                hat_count += 1;
            }
        }
        var axis_count: u8 = 0;
        for (0..axis_code_count) |code| {
            if (about.hasAxis(@intCast(code)) and !reader.isHatCode(code) and axis_count < reader.raw.axes.len) {
                reader.axis_numbers[code] = axis_count;
                axis_count += 1;
            }
        }
    }

    fn isHatCode(reader: *const EvdevReader, code: usize) bool {
        return code >= abs_hat0x and code <= abs_hat3y and reader.are_hats[(code - abs_hat0x) / 2];
    }

    /// The source of a place that a key says, for a layout (`gamepads.sourceValue`).
    fn keySource(reader: *const EvdevReader, code: u16) u8 {
        const button: u8 = reader.button_numbers[code];
        return if (button < 0x80) button else no_source;
    }

    /// The source of a place that an axis says: a whole one from 0x80 on, its upper half from 0xb0, its lower from
    /// 0xc0.
    fn axisSource(reader: *const EvdevReader, code: u16, first: u8) u8 {
        const axis: u8 = reader.axis_numbers[code];
        return if (axis < 0x10 and !reader.isHatCode(code)) first + axis else no_source;
    }

    /// Where a gamepad's buttons are that no table knows, by what the kernel's codes mean.
    fn layoutByMeaning(reader: *const EvdevReader, about: *const EvdevAbout) gamepad_table.Layout {
        const sony: u16 = 0x054c;
        const goes_by_place: bool = about.id.vendor == sony or about.isKernelDriver();
        var sources: std.EnumArray(GamepadButton, u8) = .init(.{
            .south = reader.keySource(btn_south),
            .east = reader.keySource(btn_east),
            .west = reader.keySource(if (goes_by_place) btn_west else btn_north),
            .north = reader.keySource(if (goes_by_place) btn_north else btn_west),
            .left_shoulder = reader.keySource(btn_tl),
            .right_shoulder = reader.keySource(btn_tr),
            .left_trigger = reader.keySource(btn_tl2),
            .right_trigger = reader.keySource(btn_tr2),
            .back = reader.keySource(btn_select),
            .start = reader.keySource(btn_start),
            .left_stick = reader.keySource(btn_thumbl),
            .right_stick = reader.keySource(btn_thumbr),
            .dpad_up = reader.keySource(btn_dpad_up),
            .dpad_down = reader.keySource(btn_dpad_down),
            .dpad_left = reader.keySource(btn_dpad_left),
            .dpad_right = reader.keySource(btn_dpad_right),
            .guide = reader.keySource(btn_mode),
        });
        // A right stick without codes of its own takes those that are the triggers' elsewhere.
        const has_right_stick: bool = about.hasAxis(abs_rx) and about.hasAxis(abs_ry);
        const right_x: u16 = if (has_right_stick) abs_rx else abs_z;
        const right_y: u16 = if (has_right_stick) abs_ry else abs_rz;
        const trigger_axes = [_][2]u16{ .{ abs_hat2y, abs_hat2x }, .{ abs_brake, abs_gas }, .{ abs_z, abs_rz } };
        for (trigger_axes) |codes| {
            const left: u8 = reader.axisSource(codes[0], 0x80);
            const right: u8 = reader.axisSource(codes[1], 0x80);
            const is_free: bool = has_right_stick or codes[0] != abs_z;
            if (is_free and left != no_source and right != no_source) {
                sources.set(.left_trigger, left);
                sources.set(.right_trigger, right);
                break;
            }
        }
        if (!about.hasKey(btn_dpad_up) and reader.are_hats[0]) {
            sources.set(.dpad_up, 0xd0);
            sources.set(.dpad_right, 0xd1);
            sources.set(.dpad_down, 0xd2);
            sources.set(.dpad_left, 0xd3);
        } else if (!about.hasKey(btn_dpad_up) and about.hasKey(btn_trigger_happy)) {
            // The Xbox 360's receiver and some mats say the d-pad so: left, right, up, down.
            sources.set(.dpad_left, reader.keySource(btn_trigger_happy));
            sources.set(.dpad_right, reader.keySource(btn_trigger_happy + 1));
            sources.set(.dpad_up, reader.keySource(btn_trigger_happy + 2));
            sources.set(.dpad_down, reader.keySource(btn_trigger_happy + 3));
        }
        // On a Joy-Con these are the small buttons on its rail (`reading`).
        if (reader.part == .left_half) {
            sources.set(.right_shoulder, no_source);
            sources.set(.right_trigger, no_source);
        }
        if (reader.part == .right_half) {
            sources.set(.left_shoulder, no_source);
            sources.set(.left_trigger, no_source);
        }
        var layout: gamepad_table.Layout = @splat(no_source);
        for (std.enums.values(GamepadButton), 0..) |button, place| {
            layout[place] = sources.get(button);
        }
        const first_stick_place: usize = std.enums.values(GamepadButton).len;
        for ([_]u16{ abs_x, abs_y, right_x, right_y }, 0..) |code, index| {
            layout[first_stick_place + index * 2] = reader.axisSource(code, 0xc0);
            layout[first_stick_place + index * 2 + 1] = reader.axisSource(code, 0xb0);
        }
        return layout;
    }

    fn setKey(reader: *EvdevReader, code: usize, is_down: bool) void {
        const button: u8 = if (code < key_code_count) reader.button_numbers[code] else no_number;
        if (button != no_number) {
            reader.raw.buttons[button] = is_down;
        }
    }

    fn setAxis(reader: *EvdevReader, code: usize, value: i32) void {
        const axis: u8 = if (code < axis_code_count) reader.axis_numbers[code] else no_number;
        if (axis == no_number) {
            return;
        }
        const place: f32 = reader.ranges[code].place(value);
        if (!reader.isHatCode(code)) {
            reader.raw.axes[axis] = place;
            return;
        }
        const is_x: bool = code % 2 == 0;
        const lower: u8 = if (is_x) gamepads_file.hat_left else gamepads_file.hat_up;
        const upper: u8 = if (is_x) gamepads_file.hat_right else gamepads_file.hat_down;
        const hat: *u8 = &reader.raw.hats[axis];
        hat.* &= ~(lower | upper);
        hat.* |= if (place < -0.5) lower else if (place > 0.5) upper else 0;
    }

    fn take(reader: *EvdevReader, event: EvdevEvent) void {
        switch (event.type) {
            ev_key => reader.setKey(event.code, event.value != 0),
            ev_abs => reader.setAxis(event.code, event.value),
            else => {},
        }
    }

    fn isKeyDown(reader: *const EvdevReader, code: u16) bool {
        const button: u8 = reader.button_numbers[code];
        return button != no_number and reader.raw.buttons[button];
    }

    /// What the gamepad says now.
    fn reading(reader: *const EvdevReader) gamepads_file.Reading {
        const rail_left: u16 = if (reader.part == .left_half) btn_tr else btn_tl;
        const rail_right: u16 = if (reader.part == .left_half) btn_tr2 else btn_tl2;
        const has_rail: bool = reader.part != .whole;
        return .{
            .pad = gamepads_file.readLayout(&reader.raw, &reader.layout),
            .is_rail_left_down = has_rail and reader.isKeyDown(rail_left),
            .is_rail_right_down = has_rail and reader.isKeyDown(rail_right),
        };
    }
};

/// Asks an event device for something that fits `value`; false when it does not know it.
fn askEvdev(fd: i32, comptime number: u8, value: anytype) bool {
    const Value = @TypeOf(value.*);
    const request: u32 = std.os.linux.IOCTL.IOR('E', number, Value);
    return std.os.linux.errno(std.os.linux.ioctl(fd, request, @intFromPtr(value))) == .SUCCESS;
}

/// A text that an event device says of itself, without the zeros behind it.
fn askEvdevText(fd: i32, comptime number: u8, buffer: *[128]u8) []const u8 {
    buffer.* = @splat(0);
    return if (askEvdev(fd, number, buffer)) std.mem.sliceTo(buffer, 0) else "";
}

const eviocgid: u8 = 0x02;
const eviocgname: u8 = 0x06;
const eviocgphys: u8 = 0x07;
const eviocguniq: u8 = 0x08;
const eviocgprop: u8 = 0x09;
const eviocgkey: u8 = 0x18;
const eviocgbit: u8 = 0x20;
const eviocgabs: u8 = 0x40;
const eviocsff: u32 = std.os.linux.IOCTL.IOW('E', 0x80, FfEffect);
const eviocgrab: u32 = std.os.linux.IOCTL.IOW('E', 0x90, c_int);

/// One gamepad that is open.
const EvdevPad = struct {
    fd: i32 = -1,
    /// The number in its node's name.
    node: u16 = 0,
    /// Its place in the pool.
    place: usize = 0,
    reader: EvdevReader = .{},
    can_rumble: bool = false,
    effect_id: i16 = -1,
    sent: Motors = .{},
    sent_at_ms: u64 = 0,
    /// Whether the kernel had no room left for what the gamepad said, until its next whole report.
    has_missed_events: bool = false,

    /// Every key and axis as it is now: at the start, and after events that the kernel had to drop.
    fn readState(pad: *EvdevPad) void {
        var keys: [key_code_count / 8]u8 = @splat(0);
        if (askEvdev(pad.fd, eviocgkey, &keys)) {
            for (0..key_code_count) |code| {
                pad.reader.setKey(code, testBit(&keys, code));
            }
        }
        inline for (0..axis_code_count) |code| {
            var axis: EvdevAxis = .{};
            const is_known: bool = pad.reader.axis_numbers[code] != EvdevReader.no_number;
            if (is_known and askEvdev(pad.fd, eviocgabs + code, &axis)) {
                pad.reader.setAxis(code, axis.value);
            }
        }
    }

    /// Whether another program has taken the device for itself, as one that makes a pair of two Joy-Cons does: then
    /// nothing comes from it any more.
    fn isHeldByAnother(pad: *const EvdevPad) bool {
        const result: usize = std.os.linux.ioctl(pad.fd, eviocgrab, 1);
        if (std.os.linux.errno(result) == .BUSY) {
            return true;
        }
        _ = std.os.linux.ioctl(pad.fd, eviocgrab, 0);
        return false;
    }

    /// Makes the motors run as they should, where that is news, or where the effect would soon end by itself.
    fn runMotors(pad: *EvdevPad, wanted: Motors, now_ms: u64) void {
        const longest_effect_ms: u16 = 5000;
        const is_due: bool = !wanted.isStill() and now_ms - pad.sent_at_ms >= longest_effect_ms / 2;
        if (!pad.can_rumble or (wanted.isSame(pad.sent) and !is_due)) {
            return;
        }
        pad.sent = wanted;
        pad.sent_at_ms = now_ms;
        var effect: FfEffect = .{
            .id = pad.effect_id,
            .replay = .{ .length = longest_effect_ms },
            .u = .{ .rumble = .{
                .strong_magnitude = @round(wanted.low * 65535),
                .weak_magnitude = @round(wanted.high * 65535),
            } },
        };
        if (std.os.linux.errno(std.os.linux.ioctl(pad.fd, eviocsff, @intFromPtr(&effect))) != .SUCCESS) {
            return;
        }
        pad.effect_id = effect.id;
        const play: EvdevEvent = .{
            .type = ev_ff,
            .code = @intCast(effect.id),
            .value = if (wanted.isStill()) 0 else 1,
        };
        _ = std.os.linux.write(pad.fd, @ptrCast(&play), @sizeOf(EvdevEvent));
    }
};

/// The clock in whole milliseconds.
fn wholeMilliseconds() u64 {
    return @trunc(native_os.monotonicMilliseconds());
}

/// The gamepads of this computer.
const EvdevGamepads = struct {
    pads: [gamepads_file.most_devices]EvdevPad = @splat(.{}),
    pool: gamepads_file.Pool = .{},
    /// What says that a device came, went, or may be opened now (inotify); -1 before the folder could be watched.
    watch_fd: i32 = -1,
    looked_at_ms: ?u64 = null,

    const folder: [:0]const u8 = "/dev/input";
    /// How often every node is tried where the folder cannot be watched, in milliseconds.
    const look_again_ms: u64 = 3000;

    fn close(all: *EvdevGamepads, pad: *EvdevPad) void {
        all.pool.leave(pad.place);
        _ = std.os.linux.close(pad.fd);
        pad.* = .{};
    }

    /// Who a gamepad is: its address, where the driver knows one, else where it is plugged in. Cheap gamepads say the
    /// same serial number for every one made.
    fn identityOf(fd: i32, about: *const EvdevAbout) u32 {
        const bluetooth: u16 = 5;
        var buffer: [128]u8 = undefined;
        const serial: []const u8 = askEvdevText(fd, eviocguniq, &buffer);
        if (about.id.bus == bluetooth or about.isKernelDriver()) {
            if (gamepads_file.addressOf(serial)) |address| {
                return gamepads_file.identify(&address);
            }
        }
        const plug: []const u8 = askEvdevText(fd, eviocgphys, &buffer);
        var text: [192]u8 = undefined;
        const identity: []const u8 = bufPrint(&text, "{x} {x} {s}", .{ about.id.vendor, about.id.product, plug }) catch
            plug;
        return gamepads_file.identify(identity);
    }

    /// Opens a node, if it is there, may be read, and is a gamepad that is not open yet.
    fn open(all: *EvdevGamepads, node: u16) void {
        var free: ?*EvdevPad = null;
        for (&all.pads) |*pad| {
            if (pad.fd >= 0 and pad.node == node) {
                return;
            }
            if (pad.fd < 0 and free == null) {
                free = pad;
            }
        }
        const pad: *EvdevPad = free orelse return;
        var path_buffer: [32]u8 = undefined;
        const path: [:0]const u8 = std.fmt.bufPrintSentinel(&path_buffer, "{s}/event{d}", .{ folder, node }, 0) catch
            return;
        // The motors need a device that may be written to; the buttons do not.
        var opened: usize = std.os.linux.open(path, .{ .ACCMODE = .RDWR, .NONBLOCK = true, .CLOEXEC = true }, 0);
        const can_write: bool = std.os.linux.errno(opened) == .SUCCESS;
        if (!can_write) {
            opened = std.os.linux.open(path, .{ .ACCMODE = .RDONLY, .NONBLOCK = true, .CLOEXEC = true }, 0);
        }
        if (std.os.linux.errno(opened) != .SUCCESS) {
            return;
        }
        const fd: i32 = @intCast(opened);
        var name_buffer: [128]u8 = undefined;
        var about: EvdevAbout = .{ .name = askEvdevText(fd, eviocgname, &name_buffer) };
        const is_known: bool = askEvdev(fd, eviocgid, &about.id) and askEvdev(fd, eviocgbit + ev_key, &about.keys) and
            askEvdev(fd, eviocgbit + ev_abs, &about.axes);
        var properties: [4]u8 = @splat(0);
        _ = askEvdev(fd, eviocgprop, &properties);
        about.is_accelerometer = testBit(&properties, accelerometer_property);
        inline for (0..axis_code_count) |code| {
            if (about.hasAxis(code)) {
                _ = askEvdev(fd, eviocgabs + code, &about.ranges[code]);
            }
        }
        const reader: ?EvdevReader = if (is_known) EvdevReader.init(&about) else null;
        const is_let_in: bool = native_loop.gamepadFilter().lets(about.id.vendor, about.id.product);
        const is_wanted: bool = reader != null and is_let_in;
        const place: ?usize = if (is_wanted) all.pool.arrive(identityOf(fd, &about), false) else null;
        if (place == null) {
            _ = std.os.linux.close(fd);
            return;
        }
        var effects: [16]u8 = @splat(0);
        pad.* = .{ .fd = fd, .node = node, .place = place.?, .reader = reader.? };
        pad.can_rumble = can_write and askEvdev(fd, eviocgbit + ev_ff, &effects) and testBit(&effects, ff_rumble);
        all.pool.introduce(pad.place, .{
            .kind = pad.reader.kind,
            .part = pad.reader.part,
            .name = gamepads_file.displayName(about.id.vendor, about.name),
        });
        pad.readState();
        all.pool.tell(pad.place, pad.reader.reading());
    }

    /// Tries every node there may be.
    fn openAll(all: *EvdevGamepads) void {
        for (0..256) |node| {
            all.open(@intCast(node));
        }
    }

    /// The node's number in a file's name, `event7`; null for another file's.
    fn nodeOf(name: []const u8) ?u16 {
        const beginning: []const u8 = "event";
        return if (startsWith(u8, name, beginning)) parseInt(u16, name[beginning.len..], 10) catch null else null;
    }

    /// Opens the gamepads that came since the last look. The kernel makes a node before this program may read it: the
    /// change of its rights is told too.
    fn findNew(all: *EvdevGamepads, now_ms: u64) void {
        const linux = std.os.linux;
        if (all.watch_fd < 0) {
            const is_due: bool = if (all.looked_at_ms) |looked_at| now_ms - looked_at >= look_again_ms else true;
            if (!is_due) {
                return;
            }
            all.looked_at_ms = now_ms;
            const made: usize = linux.inotify_init1(linux.IN.NONBLOCK | linux.IN.CLOEXEC);
            if (linux.errno(made) == .SUCCESS) {
                const watched: usize = linux.inotify_add_watch(
                    @intCast(made),
                    folder,
                    linux.IN.CREATE | linux.IN.ATTRIB | linux.IN.MOVED_TO,
                );
                if (linux.errno(watched) == .SUCCESS) {
                    all.watch_fd = @intCast(made);
                } else {
                    _ = linux.close(@intCast(made));
                }
            }
            all.openAll();
            return;
        }
        var buffer: [4096]u8 align(@alignOf(linux.inotify_event)) = undefined;
        while (true) {
            const count: usize = linux.read(all.watch_fd, &buffer, buffer.len);
            if (linux.errno(count) != .SUCCESS or count == 0) {
                return;
            }
            var at: usize = 0;
            while (at < count) {
                const event: *const linux.inotify_event = @ptrCast(@alignCast(&buffer[at]));
                at += @sizeOf(linux.inotify_event) + event.len;
                const has_lost_some: bool = event.mask & linux.IN.Q_OVERFLOW != 0;
                if (has_lost_some) {
                    all.openAll();
                } else if (event.getName()) |name| {
                    if (nodeOf(name)) |node| {
                        all.open(node);
                        all.closeHeldByAnother();
                    }
                }
            }
        }
    }

    /// Lets go of the Joy-Cons that another program has taken to make one gamepad of two, which has just come.
    fn closeHeldByAnother(all: *EvdevGamepads) void {
        for (&all.pads) |*pad| {
            if (pad.fd >= 0 and pad.reader.part != .whole and pad.isHeldByAnother()) {
                all.close(pad);
            }
        }
    }

    /// Takes what a gamepad said since the last look, one report after the other.
    fn listenTo(all: *EvdevGamepads, pad: *EvdevPad) void {
        var events: [64]EvdevEvent = undefined;
        while (true) {
            const count: usize = std.os.linux.read(pad.fd, @ptrCast(&events), @sizeOf(@TypeOf(events)));
            switch (std.os.linux.errno(count)) {
                .SUCCESS => {},
                .AGAIN, .INTR => return,
                else => {
                    all.close(pad);
                    return;
                },
            }
            if (count == 0) {
                all.close(pad);
                return;
            }
            for (events[0 .. count / @sizeOf(EvdevEvent)]) |event| {
                if (event.type == ev_syn and event.code == syn_dropped) {
                    pad.has_missed_events = true;
                } else if (event.type == ev_syn and event.code == syn_report) {
                    if (pad.has_missed_events) {
                        pad.has_missed_events = false;
                        pad.readState();
                    }
                    all.pool.tell(pad.place, pad.reader.reading());
                } else if (!pad.has_missed_events) {
                    pad.reader.take(event);
                }
            }
        }
    }

    fn closeAll(all: *EvdevGamepads) void {
        for (&all.pads) |*pad| {
            if (pad.fd >= 0) {
                all.close(pad);
            }
        }
        if (all.watch_fd >= 0) {
            _ = std.os.linux.close(all.watch_fd);
            all.watch_fd = -1;
        }
    }

    /// What every gamepad says now.
    fn look(all: *EvdevGamepads) [gamepad_slots]?Gamepad {
        const now_ms: u64 = wholeMilliseconds();
        all.findNew(now_ms);
        for (&all.pads) |*pad| {
            if (pad.fd >= 0) {
                all.listenTo(pad);
            }
        }
        const slots: [gamepad_slots]?Gamepad = all.pool.look();
        all.runMotors(now_ms);
        return slots;
    }

    fn runMotors(all: *EvdevGamepads, now_ms: u64) void {
        for (&all.pads) |*pad| {
            if (pad.fd >= 0) {
                pad.runMotors(all.pool.motorsOf(pad.place, now_ms), now_ms);
            }
        }
    }
};

// lint:off module-var: the computer's gamepads, asked once a frame by the frame driver
var evdev_gamepads: EvdevGamepads = .{};

// ---- Platform Contract Implementation ----

/// The monotonic clock (`CLOCK_MONOTONIC`), in nanoseconds.
pub fn now() u64 {
    return @trunc(native_os.monotonicMilliseconds() * 1_000_000.0);
}

/// The window's drawing area, in logical pixels, and its scale.
pub fn size() Size {
    return native_loop.size();
}

/// The title bar's text (`x11.Window.setTitle`).
pub fn setTitle(title: []const u8) void {
    native_loop.setTitle(title);
}

/// Fullscreen through the window manager (`x11.Window.setFullscreen`); the outcome arrives as an event.
pub fn requestFullscreen(on: bool) void {
    native_loop.setFullscreen(on);
}

pub fn fullscreenWay() FullscreenWay {
    return .on_request;
}

/// The system cursor shown over the window (`x11.Window.setCursor`).
pub fn setCursor(cursor: Cursor) void {
    native_loop.theWindow().setCursor(cursor);
}

/// Locks the pointer inside the window (`x11.Window.lockPointer`).
pub fn requestPointerLock() void {
    native_loop.requestPointerLock();
}

pub fn releasePointerLock() void {
    native_loop.releasePointerLock();
}

/// Keeps the display awake while `on` (`x11.Window.keepAwake`).
pub fn keepAwake(on: bool) void {
    native_loop.theWindow().keepAwake(on);
}

pub fn runWhileHidden(on: bool) void {
    _ = on;
    @compileError("linux platform: `runWhileHidden` is not written: a minimized window has no image to draw into");
}

/// Text input on (`native_loop.startTextInput`).
pub fn startTextInput(options: TextInputOptions) void {
    const is_password: bool = options.kind == .password or options.kind == .numeric_password;
    native_loop.startTextInput(!is_password);
}

/// Nothing to place: an X11 input method places its own window, at the pointer or the focus.
pub fn setTextInputArea(area: TextInputArea) void {
    _ = area;
}

pub fn stopTextInput() void {
    native_loop.stopTextInput();
}

/// Copies UTF-8 `text` onto the X11 `CLIPBOARD` selection (`x11.Window.setClipboardText`).
pub fn setClipboardText(text: []const u8) void {
    native_loop.theWindow().setClipboardText(text);
}

/// Requests clipboard text from X11 `CLIPBOARD` (`x11.Window.requestPaste`); arrives as a `.paste` event.
pub fn requestPaste() void {
    native_loop.requestPaste();
}

/// A native app was loaded from no web address.
pub fn pageAddress(buffer: []u8) []const u8 {
    return buffer[0..0];
}

/// The user's preferred locale from `LC_ALL`, `LC_MESSAGES`, or `LANG` (ignoring `"C"` / `"POSIX"`), or empty.
pub fn preferredLanguage(buffer: []u8) []const u8 {
    const names = [_][]const u8{ "LC_ALL", "LC_MESSAGES", "LANG" };
    inline for (names) |env_name| {
        if (native_os.environmentVariable(env_name, buffer)) |val| {
            const is_default_c: bool = val.len == 0 or
                (val.len == 1 and val[0] == 'C') or
                startsWith(u8, val, "C.") or
                startsWith(u8, val, "POSIX");
            if (!is_default_c) {
                return val;
            }
        }
    }
    return buffer[0..0];
}

/// Linux loads system TTF/TTC/OTF fonts directly in `system_font.zig`.
pub fn rasterizeFallbackGlyph(
    codepoint: u21,
    size_px: f32,
    script: contract.ScriptHint,
    coverage: []u8,
) ?contract.FallbackGlyph {
    _ = codepoint;
    _ = size_px;
    _ = script;
    _ = coverage;
    return null;
}

/// Opens an `http://`, `https://`, or `mailto:` address in the system browser via `xdg-open`.
pub fn openUrl(url: []const u8) void {
    const schemes = [_][]const u8{ "http://", "https://", "mailto:" };
    const is_web_address: bool = for (schemes) |scheme| {
        if (startsWith(u8, url, scheme)) {
            break true;
        }
    } else false;
    if (!is_web_address or url.len >= 2048) {
        console.log(.warn, "openUrl: not opened - only http, https and mailto addresses are allowed");
        return;
    }
    const argv = [_][]const u8{ "xdg-open", url };
    url_opener.start(native_os.servicesIo(), &argv);
}

/// Saved values: files under `$XDG_DATA_HOME/zimr/<program>/`, or `~/.local/share/zimr/<program>/` (`native_os`).
pub fn loadValue(key: []const u8, buffer: []u8) ?[]u8 {
    return native_os.loadValue(key, buffer);
}

pub fn saveValue(key: []const u8, bytes: []const u8) void {
    native_os.saveValue(key, bytes);
}

pub fn removeValue(key: []const u8) void {
    native_os.removeValue(key);
}

/// Stops the ALSA pull thread and closes its device cleanly.
pub fn stopAudio() void {
    audio_state.stopping.store(true, .release);
    if (audio_state.thread) |thread| {
        thread.join();
        audio_state.thread = null;
    }
    audio_state.running.store(false, .release);
    audio_state.output_kind.store(0, .release);
    storeLatencyMs(0);
}

/// Starts the ALSA audio pull thread (falling back silently at real time when no ALSA device is available).
pub fn startAudioPull(wanted: AudioFormat, render_callback: AudioRenderCallback) AudioFormat {
    stopAudio();
    const granted: AudioFormat = .{
        .sample_rate = if (wanted.sample_rate > 0) wanted.sample_rate else 48_000,
        .channels = @min(@max(wanted.channels, 1), @as(u8, audio_max_channels)),
    };
    audio_state.sample_rate = granted.sample_rate;
    audio_state.channels = granted.channels;
    audio_state.callback = render_callback;
    audio_state.stopping.store(false, .release);
    audio_state.running.store(true, .release);
    audio_state.thread = std.Thread.spawn(.{}, audioThreadMain, .{}) catch |err| {
        audio_state.running.store(false, .release);
        var msg_buf: [128]u8 = undefined;
        const msg: []const u8 = bufPrint(
            &msg_buf,
            "linux audio: could not spawn render thread ({s})",
            .{@errorName(err)},
        ) catch "linux audio: could not spawn render thread";
        console.log(.warn, msg);
        return granted;
    };
    return granted;
}

/// The clock sound is timed by: the system's monotonic clock, as the main thread and an audio thread both read it.
pub fn audioClockMilliseconds() f64 {
    return native_os.monotonicMilliseconds();
}

pub fn audioOutputLatencyMilliseconds() f64 {
    return loadLatencyMs();
}

pub fn audioOutputName() []const u8 {
    return switch (audio_state.output_kind.load(.acquire)) {
        1 => "ALSA default",
        2 => "silent fallback (no ALSA device)",
        else => "inactive",
    };
}

/// The gamepads as they are now: the computer's, and a script's in the slots that it plays.
pub fn gamepads() [gamepad_slots]?Gamepad {
    return native_loop.withScriptedGamepads(evdev_gamepads.look());
}

/// Runs a gamepad's motors, where its driver can (`FF_RUMBLE`).
pub fn setGamepadRumble(slot: GamepadSlot, rumble: Rumble) void {
    const now_ms: u64 = wholeMilliseconds();
    evdev_gamepads.pool.setRumble(slot, rumble, now_ms);
    evdev_gamepads.runMotors(now_ms);
}

/// Closes the gamepads. The kernel stops their motors with it: an effect belongs to the file that asked for it.
pub fn stopGamepads() void {
    evdev_gamepads.closeAll();
}

/// Standard error, each line prefixed with its level (`console.zig`).
pub const log = console.log;

comptime {
    _ = &now;
    _ = &size;
    _ = &log;
}

/// Queued files from XDND drops and `zenity`/`kdialog` Open/Save dialogs (`native_loop.zig`).
pub fn pendingFileCount() u32 {
    return native_loop.pendingFileCount();
}

pub fn nextFileSize() u32 {
    return native_loop.nextFileSize();
}

pub fn nextFileName(out: []u8) u32 {
    return native_loop.nextFileName(out);
}

pub fn readNextFile(out: []u8) u32 {
    return native_loop.readNextFile(out);
}

pub fn discardNextFile() void {
    native_loop.discardNextFile();
}

pub fn setFilePickerArea(area: contract.ButtonArea, accept: []const u8) void {
    native_loop.setFilePickerArea(area, accept);
}

pub fn hideFilePicker() void {
    native_loop.hideFilePicker();
}

pub fn offerFile(bytes: []const u8, name: []const u8) void {
    native_loop.offerFile(bytes, name);
}

pub fn setSaveArea(area: contract.ButtonArea) void {
    native_loop.setSaveArea(area);
}

pub fn hideSave() void {
    native_loop.hideSave();
}

/// WebSockets through the native client (`net_core.native_websocket`), which speaks the protocol itself.
pub fn openSocket(url: []const u8) u32 {
    return native_websocket.open(url);
}

pub fn socketState(handle: u32) contract.SocketState {
    comptime contract.requireSameValues(native_websocket.State, contract.SocketState);
    return @fromBackingInt(@intCast(@backingInt(native_websocket.state(handle))));
}

pub fn sendSocket(handle: u32, bytes: []const u8) void {
    native_websocket.send(handle, bytes);
}

pub fn sendSocketBinary(handle: u32, bytes: []const u8) void {
    native_websocket.sendBinary(handle, bytes);
}

pub fn pollSocket(handle: u32, out: []u8) ?[]const u8 {
    return native_websocket.poll(handle, out);
}

pub fn closeSocket(handle: u32) void {
    native_websocket.close(handle);
}

/// Local signaling server origin URL for native builds.
pub fn socketOriginUrl(out: []u8) []const u8 {
    const local_server: []const u8 = "ws://127.0.0.1:7777";
    if (out.len < local_server.len) {
        return out[0..0];
    }
    @memcpy(out[0..local_server.len], local_server);
    return out[0..local_server.len];
}

/// The wall clock (`CLOCK_REALTIME`), in milliseconds since the Unix epoch.
pub fn epochMillis() f64 {
    var wall_time: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.REALTIME, &wall_time);
    const seconds: f64 = @floatFromInt(wall_time.sec);
    const nanoseconds: f64 = @floatFromInt(wall_time.nsec);
    return seconds * 1000.0 + nanoseconds / 1_000_000.0;
}

/// The monotonic clock (`CLOCK_MONOTONIC`), in milliseconds.
pub fn monotonicMilliseconds() f64 {
    return native_os.monotonicMilliseconds();
}

pub fn monitorCount() u32 {
    return 1;
}

/// The X screen as the primary monitor: its size in logical pixels at the window's scale.
pub fn monitor(index: u32) ?contract.Monitor {
    if (index != 0) {
        return null;
    }
    const window: *native_window.Window = native_loop.theWindow();
    const window_scale: f32 = window.scale();
    const screen_width: c_int = window.xlib.XDisplayWidth(window.display, window.screen);
    const screen_height: c_int = window.xlib.XDisplayHeight(window.display, window.screen);
    var described: contract.Monitor = .{
        .x = 0,
        .y = 0,
        .width = _f32(screen_width) / window_scale,
        .height = _f32(screen_height) / window_scale,
        .scale = window_scale,
        .refresh_hz = 0,
        .is_primary = true,
    };
    described.setName("X screen");
    return described;
}

pub fn currentMonitor() u32 {
    return 0;
}

/// Shows the window as normal, minimized, or maximized (`x11.Window.show`).
pub fn showWindow(show: contract.WindowShow) void {
    native_loop.theWindow().show(show);
}

/// Asks to bring the window to the front (`x11.Window.bringToFront`).
pub fn focusWindow() void {
    native_loop.focusWindow();
}

/// Moves the window's client area to `(x, y)` in logical pixels on `monitor_index`.
pub fn setWindowPosition(monitor_index: u32, x: f32, y: f32) void {
    const mon: contract.Monitor = monitor(monitor_index) orelse monitor(0) orelse return;
    const window: *native_window.Window = native_loop.theWindow();
    const scale: f32 = window.scale();
    const phys_x: i32 = @round((mon.x + x) * scale);
    const phys_y: i32 = @round((mon.y + y) * scale);
    window.moveClientTo(phys_x, phys_y);
}

/// The drawing area's size limits, handed to the window manager and applied at once (`x11.Window.applySizeLimits`).
pub fn setWindowSizeLimits(limits: contract.SizeLimits) void {
    native_loop.setWindowSizeLimits(limits);
}

/// The app asks to end (`native_loop.requestQuit`): the window closes as if its close button were pressed.
pub fn requestQuit() void {
    native_loop.requestQuit();
}

/// Returns the key's printed label in the active X11 keyboard layout, falling back to US key names.
pub fn keyName(key: contract.KeyboardKey, buffer: []u8) ?[]const u8 {
    if (native_input.x11KeycodeOfEngineKey(key)) |keycode| {
        const window: *native_window.Window = native_loop.theWindow();
        if (window.handle != 0) {
            if (window.keyLabel(keycode, buffer)) |label| {
                return label;
            }
        }
    }
    return contract.usKeyName(key, buffer);
}

/// What an event device of a gamepad would say, for a test: its codes, all axes with the same reach but the hat's.
fn aboutOf(id: EvdevId, keys: []const u16, axes: []const u16) EvdevAbout {
    var about: EvdevAbout = .{ .id = id };
    for (keys) |code| {
        about.keys[code / 8] |= @as(u8, 1) << @intCast(code % 8);
    }
    for (axes) |code| {
        about.axes[code / 8] |= @as(u8, 1) << @intCast(code % 8);
        const is_hat: bool = code >= abs_hat0x and code <= abs_hat3y;
        about.ranges[code] = if (is_hat) .{ .minimum = -1, .maximum = 1 } else .{ .maximum = 255, .flat = 15 };
    }
    return about;
}

const xbox_keys = [_]u16{ 0x130, 0x131, 0x133, 0x134, 0x136, 0x137, 0x13a, 0x13b, 0x13c, 0x13d, 0x13e };
const driver_keys = xbox_keys ++ [_]u16{ btn_tl2, btn_tr2 };
const usual_axes = [_]u16{ abs_x, abs_y, abs_z, abs_rx, abs_ry, abs_rz, abs_hat0x, abs_hat0y };
const stick_axes = [_]u16{ abs_x, abs_y, abs_rx, abs_ry, abs_hat0x, abs_hat0y };

test "gamepads: the tables of other people and the meaning of the kernel's codes say the same" {
    const known = [_]EvdevAbout{
        // The kernel's `xpad` for an Xbox 360, an Xbox One S and a Series X gamepad.
        aboutOf(.{ .bus = 3, .vendor = 0x045e, .product = 0x028e, .version = 0x0114 }, &xbox_keys, &usual_axes),
        aboutOf(.{ .bus = 3, .vendor = 0x045e, .product = 0x02ea, .version = 0x0408 }, &xbox_keys, &usual_axes),
        aboutOf(.{ .bus = 3, .vendor = 0x045e, .product = 0x0b12, .version = 0x0507 }, &xbox_keys, &usual_axes),
        // Its `hid-playstation` for a DualShock 4 and a DualSense, by cable and by radio.
        aboutOf(.{ .bus = 3, .vendor = 0x054c, .product = 0x09cc, .version = 0x8111 }, &driver_keys, &usual_axes),
        aboutOf(.{ .bus = 3, .vendor = 0x054c, .product = 0x0ce6, .version = 0x8111 }, &driver_keys, &usual_axes),
        aboutOf(.{ .bus = 5, .vendor = 0x054c, .product = 0x0ce6, .version = 0x8100 }, &driver_keys, &usual_axes),
        // Its `hid-nintendo` for a Switch Pro Controller, whose capture button stands between the others.
        aboutOf(
            .{ .bus = 3, .vendor = 0x057e, .product = 0x2009, .version = 0x8111 },
            &(driver_keys ++ [_]u16{0x135}),
            &stick_axes,
        ),
    };
    for (&known) |*about| {
        const reader: EvdevReader = EvdevReader.init(about) orelse return error.NoGamepad;
        const by_meaning: gamepad_table.Layout = reader.layoutByMeaning(about);
        try expectEqualSlices(u8, &by_meaning, &reader.layout);
    }
}

test "gamepads: a DualSense's events, by the kernel's driver" {
    const about: EvdevAbout =
        aboutOf(.{ .bus = 3, .vendor = 0x054c, .product = 0x0ce6, .version = 0x8111 }, &driver_keys, &usual_axes);
    var reader: EvdevReader = EvdevReader.init(&about) orelse return error.NoGamepad;
    try expectEqual(GamepadKind.playstation_5, reader.kind);
    const events = [_]EvdevEvent{
        .{ .type = ev_abs, .code = abs_x, .value = 0 },
        .{ .type = ev_abs, .code = abs_y, .value = 255 },
        .{ .type = ev_abs, .code = abs_rz, .value = 255 },
        .{ .type = ev_abs, .code = abs_hat0x, .value = -1 },
        .{ .type = ev_key, .code = btn_north, .value = 1 },
    };
    for (events) |event| {
        reader.take(event);
    }
    const pad: Gamepad = reader.reading().pad;
    try expectEqual(@as(f32, -1), pad.axes.get(.left_x));
    try expectEqual(@as(f32, 1), pad.axes.get(.left_y));
    try expectEqual(@as(f32, 1), pad.buttons.get(.right_trigger));
    // Triangle, which the kernel calls by its place.
    try expectEqual(@as(f32, 1), pad.buttons.get(.north));
    try expectEqual(@as(f32, 0), pad.buttons.get(.west));
    try expectEqual(@as(f32, 1), pad.buttons.get(.dpad_left));
    reader.take(.{ .type = ev_abs, .code = abs_hat0x, .value = 1 });
    try expectEqual(@as(f32, 0), reader.reading().pad.buttons.get(.dpad_left));
    try expectEqual(@as(f32, 1), reader.reading().pad.buttons.get(.dpad_right));
}

test "gamepads: one that no table knows, a Joy-Con, and what is no gamepad" {
    // The buttons as Android wants them, the right stick on Z and RZ, the triggers on the pedals' axes.
    const plain_keys = [_]u16{0x132} ++ driver_keys;
    const plain_axes = [_]u16{ abs_x, abs_y, abs_z, abs_rz, abs_gas, abs_brake, abs_hat0x, abs_hat0y };
    const plain: EvdevAbout = aboutOf(.{ .bus = 5, .vendor = 0x1234, .product = 0x5678 }, &plain_keys, &plain_axes);
    var reader: EvdevReader = EvdevReader.init(&plain) orelse return error.NoGamepad;
    reader.take(.{ .type = ev_abs, .code = abs_gas, .value = 0 });
    reader.take(.{ .type = ev_key, .code = btn_north, .value = 1 });
    reader.take(.{ .type = ev_abs, .code = abs_z, .value = 255 });
    reader.take(.{ .type = ev_abs, .code = abs_rz, .value = 0 });
    reader.take(.{ .type = ev_abs, .code = abs_brake, .value = 255 });
    const pad: Gamepad = reader.reading().pad;
    // X by its letter, which is to the left.
    try expectEqual(@as(f32, 1), pad.buttons.get(.west));
    try expectEqual(@as(f32, 1), pad.axes.get(.right_x));
    try expectEqual(@as(f32, -1), pad.axes.get(.right_y));
    try expectEqual(@as(f32, 1), pad.buttons.get(.left_trigger));
    try expectEqual(@as(f32, 0), pad.buttons.get(.right_trigger));

    const left_keys = [_]u16{ 0x135, 0x136, 0x137, 0x138, 0x139, 0x13a, 0x13d, 0x220, 0x221, 0x222, 0x223 };
    const left: EvdevAbout =
        aboutOf(.{ .bus = 5, .vendor = 0x057e, .product = 0x2006, .version = 0x8001 }, &left_keys, &.{ abs_x, abs_y });
    reader = EvdevReader.init(&left) orelse return error.NoGamepad;
    try expectEqual(gamepads_file.Part.left_half, reader.part);
    reader.take(.{ .type = ev_key, .code = btn_tr, .value = 1 });
    reader.take(.{ .type = ev_key, .code = btn_tl2, .value = 1 });
    reader.take(.{ .type = ev_key, .code = btn_dpad_left, .value = 1 });
    const half: gamepads_file.Reading = reader.reading();
    try expect(half.is_rail_left_down and !half.is_rail_right_down);
    try expectEqual(@as(f32, 0), half.pad.buttons.get(.right_shoulder));
    try expectEqual(@as(f32, 1), half.pad.buttons.get(.left_trigger));
    try expectEqual(@as(f32, 1), half.pad.buttons.get(.dpad_left));

    // The motion sensor of a gamepad, a mouse, and a keyboard.
    var sensor: EvdevAbout = aboutOf(.{ .bus = 3, .vendor = 0x054c, .product = 0x0ce6 }, &.{}, &usual_axes);
    sensor.is_accelerometer = true;
    try expect(EvdevReader.init(&sensor) == null);
    try expect(EvdevReader.init(&aboutOf(.{ .vendor = 1 }, &.{ 0x110, 0x111 }, &.{})) == null);
    try expect(EvdevReader.init(&aboutOf(.{ .vendor = 1 }, &.{ 1, 2, 3, 30 }, &.{})) == null);
    try expectEqual(@as(?u16, 17), EvdevGamepads.nodeOf("event17"));
    try expectEqual(@as(?u16, null), EvdevGamepads.nodeOf("js0"));
}
