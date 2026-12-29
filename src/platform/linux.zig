//! src/platform/linux.zig - the Linux platform: the contract's requests (`contract.zig`), carried out with the X11
//! window `native_loop.zig` owns (`x11.zig`), ALSA (`alsa.zig`), Linux evdev (`/dev/input/event*`), and the system's
//! own calls (`native_os.zig`).
//!
//! Stages L3 through L8 (`linux_port_plan.md`) are all wired here:
//!   - L3/L4: window size, title, fullscreen, show/position/limits, cursors, pointer lock, layout key names
//!   - L5: X11 `CLIPBOARD` copy/paste, `keepAwake`, `openUrl` (`xdg-open`), monitors
//!   - L6: ALSA (`libasound.so.2` via `dlopen`) pull-thread audio with silent real-time fallback when absent
//!   - L7: `/dev/input/event*` evdev hardware gamepads + `FF_RUMBLE` force feedback
//!   - L8: XDND dropped files and `zenity`/`kdialog` Open/Save dialogs (driven in `native_loop.zig`)

const std = @import("std");
const builtin = @import("builtin");
const bufPrint = std.fmt.bufPrint;
const startsWith = std.mem.startsWith;
const alsa = @import("../alsa.zig");
const contract = @import("contract.zig");
const console = @import("console.zig");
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
const Rumble = contract.Rumble;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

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

// ---- Stage L7: Linux evdev gamepads (`/dev/input/event*`) ----

const ev_syn: u16 = 0x00;
const ev_key: u16 = 0x01;
const ev_abs: u16 = 0x03;
const ev_ff: u16 = 0x15;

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
const btn_dpad_up: u16 = 0x220;
const btn_dpad_down: u16 = 0x221;
const btn_dpad_left: u16 = 0x222;
const btn_dpad_right: u16 = 0x223;

const abs_x: u16 = 0x00;
const abs_y: u16 = 0x01;
const abs_z: u16 = 0x02;
const abs_rx: u16 = 0x03;
const abs_ry: u16 = 0x04;
const abs_rz: u16 = 0x05;
const abs_hat0x: u16 = 0x10;
const abs_hat0y: u16 = 0x11;

const ff_rumble: u16 = 0x50;

pub const EvdevInputEvent = extern struct {
    sec: c_long = 0,
    usec: c_long = 0,
    type: u16 = 0,
    code: u16 = 0,
    value: i32 = 0,
};

pub const EvdevAbsInfo = extern struct {
    value: i32 = 0,
    minimum: i32 = -32768,
    maximum: i32 = 32767,
    fuzz: i32 = 0,
    flat: i32 = 0,
    resolution: i32 = 0,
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
        if (@sizeOf(EvdevInputEvent) != 24) {
            @compileError("EvdevInputEvent size mismatch against linux/input.h");
        }
        if (@sizeOf(EvdevAbsInfo) != 24) {
            @compileError("EvdevAbsInfo size mismatch against linux/input.h");
        }
        if (@sizeOf(FfEffect) != 48) {
            @compileError("FfEffect size mismatch against linux/input.h");
        }
    }
}

fn eviocgbit(comptime ev_type: u8, comptime len: usize) u32 {
    return std.os.linux.IOCTL.IOR('E', 0x20 + ev_type, [len]u8);
}

fn eviocgabs(abs_code: u8) u32 {
    return std.os.linux.IOCTL.IOR('E', 0x40 + abs_code, EvdevAbsInfo);
}

const eviocsff: u32 = std.os.linux.IOCTL.IOW('E', 0x80, FfEffect);

fn testBit(bits: []const u8, bit: usize) bool {
    const byte_idx: usize = bit / 8;
    if (byte_idx >= bits.len) {
        return false;
    }
    return (bits[byte_idx] & (@as(u8, 1) << @intCast(bit % 8))) != 0;
}

/// Normalize a signed evdev axis value into `[-1, 1]` using the device's `minimum`/`maximum`/`flat` deadzone.
pub fn normalizeEvdevAxis(value: i32, info: EvdevAbsInfo) f32 {
    const span_i64: i64 = @as(i64, info.maximum) - @as(i64, info.minimum);
    if (span_i64 <= 0) {
        return 0;
    }
    const center: f32 = _f32(@as(i64, info.minimum) + @as(i64, info.maximum)) * 0.5;
    const half_span: f32 = _f32(span_i64) * 0.5;
    const offset: f32 = _f32(value) - center;
    if (@abs(offset) <= _f32(info.flat)) {
        return 0;
    }
    return clamp(offset / half_span, -1.0, 1.0);
}

/// Normalize an analog trigger axis into `[0, 1]`.
pub fn normalizeEvdevTrigger(value: i32, info: EvdevAbsInfo) f32 {
    const span_i64: i64 = @as(i64, info.maximum) - @as(i64, info.minimum);
    if (span_i64 <= 0) {
        return 0;
    }
    const shifted: f32 = _f32(@as(i64, value) - @as(i64, info.minimum));
    return clamp(shifted / _f32(span_i64), 0.0, 1.0);
}

/// Map a standard Linux gamepad `BTN_*` code (`Documentation/input/gamepad.rst`) to W3C `GamepadButton`.
pub fn mapEvdevButton(code: u16) ?GamepadButton {
    return switch (code) {
        btn_south => .south,
        btn_east => .east,
        btn_west => .west,
        btn_north => .north,
        btn_tl => .left_shoulder,
        btn_tr => .right_shoulder,
        btn_tl2 => .left_trigger,
        btn_tr2 => .right_trigger,
        btn_select => .back,
        btn_start => .start,
        btn_thumbl => .left_stick,
        btn_thumbr => .right_stick,
        btn_dpad_up => .dpad_up,
        btn_dpad_down => .dpad_down,
        btn_dpad_left => .dpad_left,
        btn_dpad_right => .dpad_right,
        btn_mode => .guide,
        else => null,
    };
}

const EvdevAbsTable = struct {
    x: EvdevAbsInfo = .{},
    y: EvdevAbsInfo = .{},
    rx: EvdevAbsInfo = .{},
    ry: EvdevAbsInfo = .{},
    z: EvdevAbsInfo = .{ .minimum = 0, .maximum = 255 },
    rz: EvdevAbsInfo = .{ .minimum = 0, .maximum = 255 },
};

/// Apply one decoded `EvdevInputEvent` onto a `Gamepad` state using its calibrated `EvdevAbsTable`.
pub fn applyEvdevEvent(pad: *Gamepad, abs: EvdevAbsTable, ev: EvdevInputEvent) void {
    if (ev.type == ev_key) {
        if (mapEvdevButton(ev.code)) |btn| {
            pad.buttons.set(btn, if (ev.value != 0) 1.0 else 0.0);
        }
        return;
    }
    if (ev.type == ev_abs) {
        switch (ev.code) {
            abs_x => pad.axes.set(.left_x, normalizeEvdevAxis(ev.value, abs.x)),
            abs_y => pad.axes.set(.left_y, normalizeEvdevAxis(ev.value, abs.y)),
            abs_rx => pad.axes.set(.right_x, normalizeEvdevAxis(ev.value, abs.rx)),
            abs_ry => pad.axes.set(.right_y, normalizeEvdevAxis(ev.value, abs.ry)),
            abs_z => pad.buttons.set(.left_trigger, normalizeEvdevTrigger(ev.value, abs.z)),
            abs_rz => pad.buttons.set(.right_trigger, normalizeEvdevTrigger(ev.value, abs.rz)),
            abs_hat0x => {
                pad.buttons.set(.dpad_left, if (ev.value < 0) 1.0 else 0.0);
                pad.buttons.set(.dpad_right, if (ev.value > 0) 1.0 else 0.0);
            },
            abs_hat0y => {
                pad.buttons.set(.dpad_up, if (ev.value < 0) 1.0 else 0.0);
                pad.buttons.set(.dpad_down, if (ev.value > 0) 1.0 else 0.0);
            },
            else => {},
        }
    }
}

const max_evdev_slots: usize = 4;
const max_evdev_devices: usize = 32;

const EvdevSlot = struct {
    fd: i32 = -1,
    event_index: u8 = 255,
    can_rumble: bool = false,
    rumble_effect_id: i16 = -1,
    abs: EvdevAbsTable = .{},
    state: Gamepad = .{
        .buttons = .initFill(0),
        .axes = .initFill(0),
    },
};

const EvdevManager = struct {
    slots: [max_evdev_slots]EvdevSlot = @splat(.{}),
    last_scan_ms: f64 = -10_000.0,
};

// lint:off module-var: Linux evdev gamepad file descriptors and cached axis/button state
var evdev_mgr: EvdevManager = .{};

fn closeEvdevSlot(slot: *EvdevSlot) void {
    if (slot.fd >= 0) {
        _ = std.os.linux.close(slot.fd);
    }
    slot.* = .{};
}

fn readAbsInfo(fd: i32, code: u8, fallback: EvdevAbsInfo) EvdevAbsInfo {
    var info: EvdevAbsInfo = fallback;
    const rc: usize = std.os.linux.ioctl(fd, eviocgabs(code), @intFromPtr(&info));
    if (std.os.linux.errno(rc) != .SUCCESS) {
        return fallback;
    }
    return info;
}

fn tryOpenEvdevGamepad(event_index: u8) ?EvdevSlot {
    var path_buf: [32:0]u8 = @splat(0);
    const path: []const u8 = bufPrint(&path_buf, "/dev/input/event{d}", .{event_index}) catch return null;
    path_buf[path.len] = 0;

    // Prefer O_RDWR so FF_RUMBLE works; fall back to O_RDONLY when user only has read permission.
    const o_nonblock: std.os.linux.O = .{ .ACCMODE = .RDWR, .NONBLOCK = true, .CLOEXEC = true };
    var rc: usize = std.os.linux.open(&path_buf, o_nonblock, 0);
    var writable: bool = true;
    if (std.os.linux.errno(rc) != .SUCCESS) {
        const o_rdonly: std.os.linux.O = .{ .ACCMODE = .RDONLY, .NONBLOCK = true, .CLOEXEC = true };
        rc = std.os.linux.open(&path_buf, o_rdonly, 0);
        if (std.os.linux.errno(rc) != .SUCCESS) {
            return null;
        }
        writable = false;
    }
    const fd: i32 = @intCast(rc);

    var key_bits: [96]u8 = @splat(0);
    var abs_bits: [16]u8 = @splat(0);
    _ = std.os.linux.ioctl(fd, eviocgbit(ev_key, key_bits.len), @intFromPtr(&key_bits));
    _ = std.os.linux.ioctl(fd, eviocgbit(ev_abs, abs_bits.len), @intFromPtr(&abs_bits));
    const is_gamepad: bool = testBit(&key_bits, btn_south) and testBit(&abs_bits, abs_x);
    if (!is_gamepad) {
        _ = std.os.linux.close(fd);
        return null;
    }

    var ff_bits: [16]u8 = @splat(0);
    var has_rumble: bool = false;
    if (writable) {
        _ = std.os.linux.ioctl(fd, eviocgbit(ev_ff, ff_bits.len), @intFromPtr(&ff_bits));
        has_rumble = testBit(&ff_bits, ff_rumble);
    }

    return .{
        .fd = fd,
        .event_index = event_index,
        .can_rumble = has_rumble,
        .abs = .{
            .x = readAbsInfo(fd, abs_x, .{}),
            .y = readAbsInfo(fd, abs_y, .{}),
            .rx = readAbsInfo(fd, abs_rx, .{}),
            .ry = readAbsInfo(fd, abs_ry, .{}),
            .z = readAbsInfo(fd, abs_z, .{ .minimum = 0, .maximum = 255 }),
            .rz = readAbsInfo(fd, abs_rz, .{ .minimum = 0, .maximum = 255 }),
        },
    };
}

fn evdevIndexAlreadyOpen(event_index: u8) bool {
    for (evdev_mgr.slots) |slot| {
        if (slot.fd >= 0 and slot.event_index == event_index) {
            return true;
        }
    }
    return false;
}

fn scanEvdevDevicesIfDue() void {
    const now_ms: f64 = native_os.monotonicMilliseconds();
    if (now_ms - evdev_mgr.last_scan_ms < 1000.0) {
        return;
    }
    evdev_mgr.last_scan_ms = now_ms;
    for (0..max_evdev_devices) |i| {
        const idx: u8 = @intCast(i);
        if (evdevIndexAlreadyOpen(idx)) {
            continue;
        }
        const free_slot: ?usize = for (evdev_mgr.slots, 0..) |slot, s_idx| {
            if (slot.fd < 0) {
                break s_idx;
            }
        } else null;
        const target: usize = free_slot orelse break;
        if (tryOpenEvdevGamepad(idx)) |opened| {
            evdev_mgr.slots[target] = opened;
        }
    }
}

fn drainEvdevSlot(slot: *EvdevSlot) void {
    if (slot.fd < 0) {
        return;
    }
    var events: [32]EvdevInputEvent = undefined;
    while (true) {
        const raw: [*]u8 = @ptrCast(&events[0]);
        const rc: usize = std.os.linux.read(slot.fd, raw, @sizeOf(@TypeOf(events)));
        const err: std.os.linux.E = std.os.linux.errno(rc);
        if (err == .AGAIN) {
            return;
        }
        if (err != .SUCCESS or rc == 0) {
            closeEvdevSlot(slot);
            return;
        }
        const count: usize = rc / @sizeOf(EvdevInputEvent);
        for (events[0..count]) |ev| {
            if (ev.type != ev_syn) {
                applyEvdevEvent(&slot.state, slot.abs, ev);
            }
        }
    }
}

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

/// Scripted gamepads take precedence; otherwise polls Linux `/dev/input/event*` hardware gamepads (stage L7).
pub fn gamepad(slot: GamepadSlot) ?Gamepad {
    if (native_loop.scriptedGamepad(slot)) |scripted_slot| {
        return scripted_slot.scripted;
    }
    if (slot >= max_evdev_slots) {
        return null;
    }
    scanEvdevDevicesIfDue();
    drainEvdevSlot(&evdev_mgr.slots[slot]);
    if (evdev_mgr.slots[slot].fd < 0) {
        return null;
    }
    return evdev_mgr.slots[slot].state;
}

/// Drives dual-motor rumble on an evdev gamepad supporting `FF_RUMBLE` (`EVIOCSFF` + `EV_FF`).
pub fn setGamepadRumble(slot: GamepadSlot, rumble: Rumble) void {
    if (slot >= max_evdev_slots) {
        return;
    }
    const dev: *EvdevSlot = &evdev_mgr.slots[slot];
    if (dev.fd < 0 or !dev.can_rumble) {
        return;
    }
    const strong: u16 = @round(clamp(rumble.low, 0.0, 1.0) * 65535.0);
    const weak: u16 = @round(clamp(rumble.high, 0.0, 1.0) * 65535.0);
    const length_ms: u16 = @intCast(@min(rumble.milliseconds, 65535));
    var effect: FfEffect = .{
        .type = ff_rumble,
        .id = dev.rumble_effect_id,
        .replay = .{ .length = length_ms, .delay = 0 },
        .u = .{ .rumble = .{ .strong_magnitude = strong, .weak_magnitude = weak } },
    };
    const rc: usize = std.os.linux.ioctl(dev.fd, eviocsff, @intFromPtr(&effect));
    if (std.os.linux.errno(rc) != .SUCCESS) {
        return;
    }
    dev.rumble_effect_id = effect.id;
    var play: EvdevInputEvent = .{
        .type = ev_ff,
        .code = @intCast(effect.id),
        .value = if (strong == 0 and weak == 0) 0 else 1,
    };
    const bytes: [*]const u8 = @ptrCast(&play);
    _ = std.os.linux.write(dev.fd, bytes, @sizeOf(EvdevInputEvent));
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

test "linux evdev: axis normalization, deadzone, trigger scaling, and W3C button mapping" {
    const stick: EvdevAbsInfo = .{ .minimum = -32768, .maximum = 32767, .flat = 128 };
    try expectEqual(@as(f32, 0.0), normalizeEvdevAxis(0, stick));
    try expectEqual(@as(f32, 0.0), normalizeEvdevAxis(100, stick));
    try expect(normalizeEvdevAxis(32767, stick) > 0.99);
    try expect(normalizeEvdevAxis(-32768, stick) < -0.99);

    const trig: EvdevAbsInfo = .{ .minimum = 0, .maximum = 255 };
    try expectEqual(@as(f32, 0.0), normalizeEvdevTrigger(0, trig));
    try expect(@abs(normalizeEvdevTrigger(128, trig) - 0.5) < 0.01);
    try expectEqual(@as(f32, 1.0), normalizeEvdevTrigger(255, trig));

    var pad: Gamepad = .{
        .buttons = .initFill(0),
        .axes = .initFill(0),
    };
    const abs_table: EvdevAbsTable = .{};
    applyEvdevEvent(&pad, abs_table, .{ .type = ev_key, .code = btn_south, .value = 1 });
    applyEvdevEvent(&pad, abs_table, .{ .type = ev_abs, .code = abs_x, .value = 32767 });
    applyEvdevEvent(&pad, abs_table, .{ .type = ev_abs, .code = abs_hat0y, .value = -1 });
    applyEvdevEvent(&pad, abs_table, .{ .type = ev_abs, .code = abs_rz, .value = 255 });
    try expectEqual(@as(f32, 1.0), pad.buttons.get(.south));
    try expect(pad.axes.get(.left_x) > 0.99);
    try expectEqual(@as(f32, 1.0), pad.buttons.get(.dpad_up));
    try expectEqual(@as(f32, 0.0), pad.buttons.get(.dpad_down));
    try expectEqual(@as(f32, 1.0), pad.buttons.get(.right_trigger));
}
