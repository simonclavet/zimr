//! src/platform/windows.zig - the Windows platform: the contract's requests (`contract.zig`), carried out with the
//! window `native_loop.zig` owns and the system's own calls.
//!
//! Windows can carry out every request; a request that refuses names the call it is waiting for.

const std = @import("std");
const utf8ToUtf16LeStringLiteral = std.unicode.utf8ToUtf16LeStringLiteral;
const sliceAsBytes = std.mem.sliceAsBytes;
const zeroes = std.mem.zeroes;
const asBytes = std.mem.asBytes;
const eql = std.mem.eql;
const startsWith = std.mem.startsWith;
const endsWith = std.mem.endsWith;
const lastIndexOfScalar = std.mem.lastIndexOfScalar;
const bufPrint = std.fmt.bufPrint;
const indexOfScalar = std.mem.indexOfScalar;
const expectEqual = std.testing.expectEqual;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const contract = @import("contract.zig");
const gamepad_table = @import("../gamepad_table.zig");
const gamepads_file = @import("../gamepads.zig");
const native_websocket = @import("../net_core.zig").native_websocket;
const console = @import("console.zig");
const native_loop = @import("../native_loop.zig");
const native_input = @import("../native_input.zig");
const native_os = @import("../native_os.zig");
const win32 = @import("../win32.zig");
const zm = @import("zm");
const _f32 = zm._f32;
const _f64 = zm._f64;
const clamp = zm.clamp;
const maxInt = zm.maxInt;
const _u8 = zm._u8;
const Size = contract.Size;
const Cursor = contract.Cursor;
const FullscreenWay = contract.FullscreenWay;
const TextInputOptions = contract.TextInputOptions;
const TextInputArea = contract.TextInputArea;
const AudioFormat = contract.AudioFormat;
const AudioOutputKind = contract.AudioOutputKind;
const AudioRenderCallback = contract.AudioRenderCallback;
const AudioRenderTiming = contract.AudioRenderTiming;

/// How this platform's output gets its frames (`contract.AudioOutputKind`): WASAPI's render thread asks the
/// renderer for exactly the frames the device's buffer has room for, as the device signals it (`startAudioPull`).
pub const audio_output_kind: AudioOutputKind = .pull_on_audio_thread;
const GamepadSlot = contract.GamepadSlot;
const Gamepad = contract.Gamepad;
const Motors = gamepads_file.Motors;
const gamepad_slots = contract.gamepad_slots;
const Rumble = contract.Rumble;

/// The performance counter's time, in nanoseconds.
pub fn now() u64 {
    return @trunc(native_os.monotonicMilliseconds() * 1_000_000.0);
}

/// The window's drawing area, in logical pixels, and its scale.
pub fn size() Size {
    return native_loop.size();
}

/// The title bar's text.
pub fn setTitle(title: []const u8) void {
    native_loop.setTitle(title);
}

/// Borderless fullscreen over the window's monitor (`win32.Window.setFullscreen`).
pub fn requestFullscreen(on: bool) void {
    native_loop.setFullscreen(on);
}

pub fn fullscreenWay() FullscreenWay {
    return .on_request;
}

/// The system cursor shown over the window, by the contract's name for it.
pub fn setCursor(cursor: Cursor) void {
    const cursor_id: ?usize = switch (cursor) {
        .default => win32.IDC_ARROW,
        .text => win32.IDC_IBEAM,
        .pointer => win32.IDC_HAND,
        .crosshair => win32.IDC_CROSS,
        .move => win32.IDC_SIZEALL,
        .resize_horizontal => win32.IDC_SIZEWE,
        .resize_vertical => win32.IDC_SIZENS,
        .resize_diagonal_down => win32.IDC_SIZENWSE,
        .resize_diagonal_up => win32.IDC_SIZENESW,
        .not_allowed => win32.IDC_NO,
        .wait => win32.IDC_WAIT,
        .hidden => null,
    };
    native_loop.setCursorShape(cursor_id);
}

/// The cursor hidden and confined to the window, the mouse's motion read from raw input.
pub fn requestPointerLock() void {
    native_loop.requestPointerLock();
}

pub fn releasePointerLock() void {
    native_loop.releasePointerLock();
}

/// The display and the system kept on while `on`, as a video player keeps them; the screen saver and sleep wait.
pub fn keepAwake(on: bool) void {
    const awake: u32 = win32.ES_CONTINUOUS | win32.ES_DISPLAY_REQUIRED | win32.ES_SYSTEM_REQUIRED;
    _ = win32.SetThreadExecutionState(if (on) awake else win32.ES_CONTINUOUS);
}

pub fn runWhileHidden(on: bool) void {
    _ = on;
    @compileError("windows platform: `runWhileHidden` is not written: a minimized window has no image to draw into");
}

/// Text input on, through the window's input method (`native_loop.startTextInput`) - except for a password, which
/// takes its keys straight, as the contract's options ask of a desktop.
pub fn startTextInput(options: TextInputOptions) void {
    const is_password: bool = options.kind == .password or options.kind == .numeric_password;
    native_loop.startTextInput(!is_password);
}

/// Places the input method's windows at the field (`native_loop.setTextInputArea`).
pub fn setTextInputArea(area: TextInputArea) void {
    native_loop.setTextInputArea(area);
}

/// Text input off, the input method with it.
pub fn stopTextInput() void {
    native_loop.stopTextInput();
}

/// Puts `text` on the clipboard as UTF-16, the clipboard's text format. The clipboard is opened for the window - an
/// owner it needs to accept the data - emptied, which makes the window its owner, and handed movable global memory,
/// which it owns from then on. Text that is not UTF-8 is not copied.
pub fn setClipboardText(text: []const u8) void {
    const unit_count: usize = std.unicode.calcUtf16LeLen(text) catch {
        console.log(.warn, "setClipboardText: the text is not UTF-8, and was not copied");
        return;
    };
    const memory: *anyopaque = win32.GlobalAlloc(win32.GMEM_MOVEABLE, (unit_count + 1) * @sizeOf(u16)) orelse return;
    const locked: *anyopaque = win32.GlobalLock(memory) orelse {
        _ = win32.GlobalFree(memory);
        return;
    };
    const units: [*]u16 = @ptrCast(@alignCast(locked));
    _ = std.unicode.utf8ToUtf16Le(units[0..unit_count], text) catch 0;
    units[unit_count] = 0;
    _ = win32.GlobalUnlock(memory);
    if (win32.OpenClipboard(native_loop.windowHandle()) == 0) {
        _ = win32.GlobalFree(memory);
        return;
    }
    _ = win32.EmptyClipboard();
    if (win32.SetClipboardData(win32.CF_UNICODETEXT, memory) == null) {
        _ = win32.GlobalFree(memory);
    }
    _ = win32.CloseClipboard();
}

/// The clipboard's text, delivered as a `paste` event. Ctrl+V and Shift+Insert paste without asking, as a browser's
/// paste command does (`win32.Window`'s WM_KEYDOWN).
pub fn requestPaste() void {
    native_loop.requestPaste();
}

/// A native app was loaded from no web address.
pub fn pageAddress(buffer: []u8) []const u8 {
    return buffer[0..0];
}

/// The user's default Windows locale as a BCP-47 tag (e.g. `"fr-CA"`, `"en-US"`), or empty.
pub fn preferredLanguage(buffer: []u8) []const u8 {
    return win32.userLocaleName(buffer);
}

/// Windows loads system TTF/TTC fonts directly in `system_font.zig`.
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

/// Opens a web address in the default browser. Only `http:`, `https:` and `mailto:` addresses are opened: the
/// shell's `open` would also start programs and open files, which a browser's `window.open` never does. An address
/// longer than 2047 UTF-16 units, or not UTF-8, is left unopened too.
pub fn openUrl(url: []const u8) void {
    const schemes = [_][]const u8{ "http://", "https://", "mailto:" };
    const is_web_address: bool = for (schemes) |scheme| {
        if (startsWith(u8, url, scheme)) {
            break true;
        }
    } else false;
    if (!is_web_address or url.len >= 2048) {
        console.log(.warn, "openUrl: not opened - only http, https and mailto addresses are");
        return;
    }
    var wide_url: [2048:0]u16 = @splat(0);
    const wide_url_length: usize = std.unicode.utf8ToUtf16Le(&wide_url, url) catch return;
    wide_url[wide_url_length] = 0;
    const open_verb: [*:0]const u16 = std.unicode.utf8ToUtf16LeStringLiteral("open");
    _ = win32.ShellExecuteW(null, open_verb, &wide_url, null, null, win32.SW_SHOWNORMAL);
}

// ---- Saved values: one file per key ----
//
// A program's values live in its own folder under the user's application data - %APPDATA%\zimr\<program>\, the
// program named by its executable - one file per key, `<key>.value`. A key's characters that a file name cannot hold
// are written as `%` and two hex digits. A value is written beside its file first and then moved over it in one step,
// so a crash in the middle of a save leaves the previous value whole.

/// Paths are built as UTF-8 here and converted once; this many bytes, and UTF-16 units, is room for any of them.
const path_room: usize = 1024;

/// `path` as a zero-terminated UTF-16 path in `wide`; null when it is not UTF-8 or does not fit.
fn wideOf(path: []const u8, wide: *[path_room:0]u16) ?[*:0]const u16 {
    if (path.len >= path_room) {
        return null;
    }
    const wide_path_length: usize = std.unicode.utf8ToUtf16Le(wide, path) catch return null;
    wide[wide_path_length] = 0;
    return wide;
}

/// Creates a folder; one that exists already is left as it is.
fn createFolder(path: []const u8) void {
    var wide: [path_room:0]u16 = undefined;
    const wide_path: [*:0]const u16 = wideOf(path, &wide) orelse return;
    _ = win32.CreateDirectoryW(wide_path, null);
}

/// The folder of this program's values, with a trailing separator, written into `buffer`; created with its parent
/// when `create` is set. Null when %APPDATA% is not set or the path does not fit.
fn valuesFolder(buffer: []u8, create: bool) ?[]const u8 {
    var appdata_buffer: [512]u8 = undefined;
    const appdata: []const u8 = win32.environmentVariable("APPDATA", &appdata_buffer) orelse return null;
    var module_units: [512]u16 = undefined;
    const module_length: usize = win32.GetModuleFileNameW(null, &module_units, module_units.len);
    var module_buffer: [1024]u8 = undefined;
    const module_utf8_length: usize = std.unicode.utf16LeToUtf8(&module_buffer, module_units[0..module_length]) catch
        return null;
    const module_path: []const u8 = module_buffer[0..module_utf8_length];
    const file_name: []const u8 = module_path[(lastIndexOfScalar(u8, module_path, '\\') orelse 0) + 1 ..];
    const program: []const u8 = if (endsWith(u8, file_name, ".exe")) file_name[0 .. file_name.len - 4] else file_name;
    if (create) {
        const zimr_folder: []const u8 = bufPrint(buffer, "{s}\\zimr", .{appdata}) catch return null;
        createFolder(zimr_folder);
    }
    const folder: []const u8 = bufPrint(buffer, "{s}\\zimr\\{s}\\", .{ appdata, program }) catch return null;
    if (create) {
        createFolder(folder[0 .. folder.len - 1]);
    }
    return folder;
}

/// The path of `key`'s file, with `suffix` after it, written into `buffer`.
fn valuePath(
    key: []const u8,
    suffix: []const u8,
    create_folder: bool,
    buffer: []u8,
) ?[]const u8 {
    const folder: []const u8 = valuesFolder(buffer, create_folder) orelse return null;
    var path_length: usize = folder.len;
    for (key) |byte| {
        // A letter, a digit, or one of "-_." stays as it is.
        const is_plain: bool = std.ascii.isAlphanumeric(byte) or indexOfScalar(u8, "-_.", byte) != null;
        const written: []const u8 = if (is_plain)
            bufPrint(buffer[path_length..], "{c}", .{byte}) catch return null
        else
            bufPrint(buffer[path_length..], "%{X:0>2}", .{byte}) catch return null;
        path_length += written.len;
    }
    const ending: []const u8 = bufPrint(buffer[path_length..], ".value{s}", .{suffix}) catch return null;
    return buffer[0 .. path_length + ending.len];
}

/// Whether a handle `CreateFileW` answered is its failure value, all bits set.
fn isInvalidHandle(handle: win32.HANDLE) bool {
    return @intFromPtr(handle) == ~@as(usize, 0);
}

/// Opens `wide_path` with `access`, as `disposition` says - open an existing file, or create one afresh.
fn openFile(
    wide_path: [*:0]const u16,
    access: win32.DWORD,
    share: win32.DWORD,
    disposition: win32.DWORD,
) win32.HANDLE {
    return win32.CreateFileW(wide_path, access, share, null, disposition, win32.FILE_ATTRIBUTE_NORMAL, null);
}

/// The value saved under `key`, read into `buffer`: null when there is none, or when it does not fit.
pub fn loadValue(key: []const u8, buffer: []u8) ?[]u8 {
    var path_buffer: [path_room]u8 = undefined;
    const path: []const u8 = valuePath(key, "", false, &path_buffer) orelse return null;
    var wide: [path_room:0]u16 = undefined;
    const wide_path: [*:0]const u16 = wideOf(path, &wide) orelse return null;
    const file: win32.HANDLE = openFile(wide_path, win32.GENERIC_READ, win32.FILE_SHARE_READ, win32.OPEN_EXISTING);
    if (isInvalidHandle(file)) {
        return null;
    }
    defer _ = win32.CloseHandle(file);
    var file_size: i64 = 0;
    if (win32.GetFileSizeEx(file, &file_size) == 0 or file_size < 0 or file_size > buffer.len) {
        return null;
    }
    const value: []u8 = buffer[0..@intCast(file_size)];
    var read_total: usize = 0;
    while (read_total < value.len) {
        const chunk: win32.DWORD = @intCast(@min(value.len - read_total, 1 << 30));
        var read_count: win32.DWORD = 0;
        if (win32.ReadFile(file, value.ptr + read_total, chunk, &read_count, null) == 0 or read_count == 0) {
            return null;
        }
        read_total += read_count;
    }
    return value;
}

/// Saves `bytes` under `key`: written beside the value's file, then moved over it in one step. A failure is logged,
/// and the previous value stays.
pub fn saveValue(key: []const u8, bytes: []const u8) void {
    var path_buffer: [path_room]u8 = undefined;
    var temporary_buffer: [path_room]u8 = undefined;
    const path: []const u8 = valuePath(key, "", true, &path_buffer) orelse return;
    const temporary: []const u8 = valuePath(key, ".new", false, &temporary_buffer) orelse return;
    var wide: [path_room:0]u16 = undefined;
    var temporary_wide: [path_room:0]u16 = undefined;
    const wide_path: [*:0]const u16 = wideOf(path, &wide) orelse return;
    const wide_temporary: [*:0]const u16 = wideOf(temporary, &temporary_wide) orelse return;
    const file: win32.HANDLE = openFile(wide_temporary, win32.GENERIC_WRITE, 0, win32.CREATE_ALWAYS);
    if (isInvalidHandle(file)) {
        console.log(.warn, "saveValue: the value's file could not be created");
        return;
    }
    var written_total: usize = 0;
    const is_written: bool = while (written_total < bytes.len) {
        const chunk: win32.DWORD = @intCast(@min(bytes.len - written_total, 1 << 30));
        var written_count: win32.DWORD = 0;
        if (win32.WriteFile(file, bytes.ptr + written_total, chunk, &written_count, null) == 0) {
            break false;
        }
        written_total += written_count;
    } else true;
    _ = win32.CloseHandle(file);
    const flags: win32.DWORD = win32.MOVEFILE_REPLACE_EXISTING | win32.MOVEFILE_WRITE_THROUGH;
    if (!is_written or win32.MoveFileExW(wide_temporary, wide_path, flags) == 0) {
        _ = win32.DeleteFileW(wide_temporary);
        console.log(.warn, "saveValue: the value could not be written; the previous one stays");
    }
}

/// Removes the value saved under `key`, if there is one.
pub fn removeValue(key: []const u8) void {
    var path_buffer: [path_room]u8 = undefined;
    const path: []const u8 = valuePath(key, "", false, &path_buffer) orelse return;
    var wide: [path_room:0]u16 = undefined;
    const wide_path: [*:0]const u16 = wideOf(path, &wide) orelse return;
    _ = win32.DeleteFileW(wide_path);
}

// ---- Sound: WASAPI ----
//
// The output pulls: a thread of the output's own, the render thread, asks the mixer's renderer for each block the
// device's stream has room for, as the stream signals it, and the renderer writes the block straight into the
// stream's buffer - no queue between the renderer and the device, and a sound starts in the next block the device
// asks for. The main thread only sends the renderer its commands, through the mixer's queues.
//
// The render thread owns everything of WASAPI's, from COM's initialization on. It opens the default output device in
// shared mode, event-driven - Windows signals an event whenever the stream's buffer has room - trying the low-latency
// stream first (`IAudioClient3`, a period as short as the device allows) and the standard one after, with Windows
// converting the format on the standard one (`AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM`), so that the engine mixes 48 000 Hz
// stereo float whatever the device's own format. At each signal it asks how much of the buffer is still waiting to
// play (`GetCurrentPadding`), borrows the rest (`GetBuffer`), has the renderer fill it, and gives it back
// (`ReleaseBuffer`); the renderer is told when the block will be heard - after the padding before it - for the
// latency readout (`AudioRenderTiming`).
//
// When the device goes away (`AUDCLNT_E_DEVICE_INVALIDATED`) or the default device changes - headphones plugged in -
// the thread opens the default device anew. Windows reports a change of default through `device_change_listener`, an
// `IMMNotificationClient` of the engine's own, called on a thread of Windows'. With no device at all, the thread asks
// the renderer for the frames that would have played, at the real rate, and drops them, as if playing to nowhere, so
// that the mixer's voices still advance and end; it looks for a device again each second, or at once when the default
// changes.

/// The most channels the output plays: the mixer's two.
const audio_most_channels: u16 = 2;
/// The stream's buffer asked for: 20 ms, two of the audio engine's usual 10 ms periods, in units of 100 ns.
const audio_stream_buffer_duration: win32.REFERENCE_TIME = 200_000;
/// How long the render thread waits for a device's signal before waiting again, in milliseconds; and how long it waits,
/// with no device, before looking for one again.
const audio_wait_milliseconds: win32.DWORD = 2_000;
const audio_device_retry_ms: f64 = 1_000;
/// How long the render thread pauses before opening a stream again after one failed.
const audio_stream_retry_ms: f64 = 100;

/// The frames rendered at once while no device is open, to be dropped (`renderAndDiscard`).
const discarded_block_frame_capacity: usize = 1_024;

/// The output's state, shared by the main thread and the render thread as each field says.
const WasapiOutput = struct {
    /// The format the output was opened at; written by `startAudioPull` before the render thread starts.
    format: AudioFormat = .{ .sample_rate = 48_000, .channels = 2 },
    thread: ?std.Thread = null,
    /// The renderer the render thread asks for frames (`startAudioPull`). Written before the thread starts, and not
    /// changed while it runs; null while the output is stopped.
    render_callback: ?AudioRenderCallback = null,
    /// Frames rendered while no device is open, to be dropped: the sound keeps its time, as a device would have played
    /// it (`drainWithoutDevice`). Render thread only.
    discard_samples: [discarded_block_frame_capacity * audio_most_channels]f32 = undefined,
    /// Signaled to wake the render thread at once: to stop, or to reopen the default device.
    wake_event: ?win32.HANDLE = null,
    is_stopping: std.atomic.Value(bool) = .{ .raw = false },
    is_device_change_pending: std.atomic.Value(bool) = .{ .raw = false },
    /// The stream open now, for the latency readout: whether it is the low-latency kind, and its latency as WASAPI
    /// reports it (`GetStreamLatency`), in microseconds. Written by the render thread when a stream opens, read by the
    /// main thread.
    is_low_latency_stream: std.atomic.Value(bool) = .{ .raw = false },
    stream_latency_microseconds: std.atomic.Value(u32) = .{ .raw = 0 },
    /// The stream's buffer and, for the low-latency stream, its periods - the one it runs at, the shortest the device
    /// allows and its default - in frames (`openLowLatencyClient`, `playOnDefaultDevice`): what the readout's output
    /// line shows (`audioOutputName`), how soon a sound can start depending on them. 0 where unknown. Written by the
    /// render thread when a stream opens, read by the main thread.
    stream_buffer_frames: std.atomic.Value(u32) = .{ .raw = 0 },
    stream_period_frames: std.atomic.Value(u32) = .{ .raw = 0 },
    shortest_period_frames: std.atomic.Value(u32) = .{ .raw = 0 },
    default_period_frames: std.atomic.Value(u32) = .{ .raw = 0 },
    /// The output line `audioOutputName` writes, with the stream's numbers. Main thread only.
    output_name_buffer: [160]u8 = undefined,
};

// lint:off module-var: the one sound output: its state, shared with its render thread, and the thread itself
var audio_output: WasapiOutput = .{};

/// Asks the renderer for `frame_count` frames and drops them, in blocks the discard room holds: with no device, the
/// renderer still runs at the real rate, so that its voices keep their time and end. Render thread only.
fn renderAndDiscard(render_callback: AudioRenderCallback, frame_count: u64) void {
    const channel_count: usize = audio_output.format.channels;
    var frames_left: u64 = frame_count;
    while (frames_left > 0) {
        const block_frame_count: usize = @intCast(@min(frames_left, discarded_block_frame_capacity));
        const block: []f32 = audio_output.discard_samples[0 .. block_frame_count * channel_count];
        // Played to nowhere: the block is out as soon as it is asked for.
        const now_ms: f64 = native_os.monotonicMilliseconds();
        const timing: AudioRenderTiming = .{ .asked_at_ms = now_ms, .first_frame_out_ms = now_ms };
        render_callback.render(render_callback.context, block, timing);
        frames_left -= block_frame_count;
    }
}

/// With no device: waits up to `duration_ms`, waking every 10 ms to take the frames that would have played meanwhile,
/// until the output stops or the default device changes. Render thread only.
fn drainWithoutDevice(duration_ms: f64) void {
    const wake_event: win32.HANDLE = audio_output.wake_event orelse return;
    const wake_events: [1]win32.HANDLE = .{wake_event};
    const frames_per_millisecond: f64 = _f64(audio_output.format.sample_rate) / 1000.0;
    const started_ms: f64 = native_os.monotonicMilliseconds();
    var drained_until_ms: f64 = started_ms;
    while (!audio_output.is_stopping.load(.acquire) and !audio_output.is_device_change_pending.load(.acquire)) {
        const current_ms: f64 = native_os.monotonicMilliseconds();
        if (current_ms - started_ms >= duration_ms) {
            return;
        }
        _ = win32.WaitForMultipleObjects(1, &wake_events, 0, 10);
        const due_frames: u64 = @floor((native_os.monotonicMilliseconds() - drained_until_ms) * frames_per_millisecond);
        if (due_frames == 0) {
            continue;
        }
        const due_frames_float: f64 = @floatFromInt(due_frames);
        drained_until_ms += due_frames_float / frames_per_millisecond;
        const render_callback: AudioRenderCallback = audio_output.render_callback orelse return;
        renderAndDiscard(render_callback, due_frames);
    }
}

/// The listener Windows calls when output devices change (`IMMNotificationClient`), on a thread of Windows'. A static
/// object: its reference count is fixed, Windows' `AddRef` and `Release` changing nothing. A new default device for
/// ordinary sound marks the stream for reopening and wakes the render thread; every other notice is acknowledged.
const DeviceChangeListener = struct {
    fn queryInterface(
        listener: *win32.IMMNotificationClient,
        interface_id: *const win32.GUID,
        object: *?*anyopaque,
    ) callconv(.winapi) win32.HRESULT {
        const is_unknown: bool = eql(u8, asBytes(interface_id), asBytes(&win32.IID_IUnknown));
        const is_notification_client: bool = eql(u8, asBytes(interface_id), asBytes(&win32.IID_IMMNotificationClient));
        if (!is_unknown and !is_notification_client) {
            object.* = null;
            return win32.E_NOINTERFACE;
        }
        object.* = listener;
        return win32.S_OK;
    }

    fn addRef(listener: *win32.IMMNotificationClient) callconv(.winapi) u32 {
        _ = listener;
        return 1;
    }

    fn release(listener: *win32.IMMNotificationClient) callconv(.winapi) u32 {
        _ = listener;
        return 1;
    }

    fn onDeviceStateChanged(
        listener: *win32.IMMNotificationClient,
        device_id: [*:0]const u16,
        new_state: win32.DWORD,
    ) callconv(.winapi) win32.HRESULT {
        _ = listener;
        _ = device_id;
        _ = new_state;
        return win32.S_OK;
    }

    fn onDeviceAddedOrRemoved(
        listener: *win32.IMMNotificationClient,
        device_id: [*:0]const u16,
    ) callconv(.winapi) win32.HRESULT {
        _ = listener;
        _ = device_id;
        return win32.S_OK;
    }

    fn onDefaultDeviceChanged(
        listener: *win32.IMMNotificationClient,
        flow: win32.DWORD,
        role: win32.DWORD,
        device_id: ?[*:0]const u16,
    ) callconv(.winapi) win32.HRESULT {
        _ = listener;
        _ = device_id;
        const is_default_output: bool = flow == win32.eRender and role == win32.eConsole;
        if (is_default_output) {
            audio_output.is_device_change_pending.store(true, .release);
            if (audio_output.wake_event) |wake_event| {
                _ = win32.SetEvent(wake_event);
            }
        }
        return win32.S_OK;
    }

    fn onPropertyValueChanged(
        listener: *win32.IMMNotificationClient,
        device_id: [*:0]const u16,
        key: win32.PROPERTYKEY,
    ) callconv(.winapi) win32.HRESULT {
        _ = listener;
        _ = device_id;
        _ = key;
        return win32.S_OK;
    }

    const vtable: win32.IMMNotificationClient.VTable = .{
        .QueryInterface = &queryInterface,
        .AddRef = &addRef,
        .Release = &release,
        .OnDeviceStateChanged = &onDeviceStateChanged,
        .OnDeviceAdded = &onDeviceAddedOrRemoved,
        .OnDeviceRemoved = &onDeviceAddedOrRemoved,
        .OnDefaultDeviceChanged = &onDefaultDeviceChanged,
        .OnPropertyValueChanged = &onPropertyValueChanged,
    };
};

// lint:off module-var: the device-change listener Windows holds while it is registered
var device_change_listener: win32.IMMNotificationClient = .{ .vtable = &DeviceChangeListener.vtable };

/// How a stream ended: the output stopped; the default device changed or the device went away, and the default is
/// to be opened at once; or the stream failed, and is to be opened again after a pause (`audio_stream_retry_ms`), so
/// that a failure repeating at once does not spin the thread.
const StreamEnd = enum { stopped, device_changed, failed };

/// Fills `room_frames` frames of the stream's buffer: borrows them (`GetBuffer`), has the renderer write the block
/// into them, and gives them back (`ReleaseBuffer`). False when the stream refuses. `padding_frames` are already in
/// the buffer, waiting to play: the new frames reach the device after them, which is what the renderer is told
/// (`AudioRenderTiming`). Render thread only.
fn fillStreamRoom(
    render_client: *win32.IAudioRenderClient,
    room_frames: u32,
    padding_frames: u32,
) bool {
    var stream_bytes: ?[*]u8 = null;
    if (render_client.vtable.GetBuffer(render_client, room_frames, &stream_bytes) < 0) {
        return false;
    }
    const channel_count: usize = audio_output.format.channels;
    const stream_floats: [*]f32 = @ptrCast(@alignCast(stream_bytes.?));
    const stream_samples: []f32 = stream_floats[0 .. room_frames * channel_count];
    // The renderer writes straight into the device's buffer: the device's room is the block. Its first frame plays
    // once the `padding_frames` before it have played: `padding / rate` after now.
    const render_callback: AudioRenderCallback = audio_output.render_callback orelse return false;
    const asked_at_ms: f64 = native_os.monotonicMilliseconds();
    const sample_rate: f64 = _f64(audio_output.format.sample_rate);
    const padding_ms: f64 = _f64(padding_frames) * 1000.0 / sample_rate;
    const timing: AudioRenderTiming = .{
        .asked_at_ms = asked_at_ms,
        .first_frame_out_ms = asked_at_ms + padding_ms,
    };
    render_callback.render(render_callback.context, stream_samples, timing);
    return render_client.vtable.ReleaseBuffer(render_client, room_frames, 0) >= 0;
}

/// The stream's loop: at each signal of `render_event`, has the renderer fill the room in the stream's buffer, until
/// the output stops, the default device changes, or the stream fails. Render thread only.
/// How far ahead of the device the low-latency stream is kept, beyond one period: 2 ms, 96 frames at 48 kHz.
const fill_margin_milliseconds: f64 = 2;

/// How full the stream's buffer is kept, in frames (`streamUntilChange`). The audio engine reads one period from the
/// buffer each period and then signals the render thread, which has until the engine's next read - a period - to
/// write the next one: that is its slack against a dropout, however full the buffer is. Sound queued beyond one period
/// only delays every new sound by as much. So the low-latency stream, whose period is known
/// (`stream_period_frames`), is kept at one period and a small margin, in case the engine reads a little early; the
/// standard stream, whose period is the engine's own and unreported, is kept full, as before.
fn fillTargetFrames(buffer_frames: u32) u32 {
    const period_frames: u32 = audio_output.stream_period_frames.load(.acquire);
    if (period_frames == 0) {
        return buffer_frames;
    }
    const frames_per_millisecond: f64 = _f64(audio_output.format.sample_rate) / 1000.0;
    const margin_frames: u32 = @round(fill_margin_milliseconds * frames_per_millisecond);
    return @min(buffer_frames, period_frames + margin_frames);
}

fn streamUntilChange(
    client: *win32.IAudioClient,
    render_client: *win32.IAudioRenderClient,
    render_event: win32.HANDLE,
    buffer_frames: u32,
) StreamEnd {
    const wake_event: win32.HANDLE = audio_output.wake_event orelse return .stopped;
    const wait_events: [2]win32.HANDLE = .{ render_event, wake_event };
    while (true) {
        const wait_result: win32.DWORD = win32.WaitForMultipleObjects(2, &wait_events, 0, audio_wait_milliseconds);
        if (audio_output.is_stopping.load(.acquire)) {
            return .stopped;
        }
        if (audio_output.is_device_change_pending.load(.acquire)) {
            return .device_changed;
        }
        if (wait_result == win32.WAIT_TIMEOUT) {
            continue;
        }
        var padding_frames: u32 = 0;
        const padding_result: win32.HRESULT = client.vtable.GetCurrentPadding(client, &padding_frames);
        if (padding_result == win32.AUDCLNT_E_DEVICE_INVALIDATED) {
            return .device_changed;
        }
        if (padding_result < 0) {
            return .failed;
        }
        // Topped up to the fill target (`fillTargetFrames`), not to the buffer's end.
        const target_frames: u32 = fillTargetFrames(buffer_frames);
        if (padding_frames >= target_frames) {
            continue;
        }
        const room_frames: u32 = target_frames - padding_frames;
        if (!fillStreamRoom(render_client, room_frames, padding_frames)) {
            return .failed;
        }
    }
}

/// Activates a fresh `IAudioClient` on `device`: each attempt at opening a stream gets its own, a client whose stream
/// failed to open being released rather than tried again. Null when the device refuses.
fn activateClient(device: *win32.IMMDevice) ?*win32.IAudioClient {
    var client_object: ?*anyopaque = null;
    if (device.vtable.Activate(device, &win32.IID_IAudioClient, win32.CLSCTX_ALL, null, &client_object) < 0) {
        return null;
    }
    return @ptrCast(@alignCast(client_object.?));
}

/// Opens a low-latency shared stream on `device` (`IAudioClient3`, Windows 10 and later) at the engine's shortest
/// period for `stream_format` - often 128 to 160 frames at 48 kHz, 2.7 to 3.3 ms, where the device's driver allows
/// less than the standard 10 ms - so that a sound starts within one short period of being asked for. No conversion
/// is asked for: the engine must run at the stream's format. Null when the device has no `IAudioClient3`, or refuses
/// the format or the period; the caller then opens the standard stream (`openStandardClient`). Render thread only.
fn openLowLatencyClient(device: *win32.IMMDevice, stream_format: *const win32.WAVEFORMATEX) ?*win32.IAudioClient {
    const client: *win32.IAudioClient = activateClient(device) orelse return null;
    var client3_object: ?*anyopaque = null;
    if (client.vtable.QueryInterface(client, &win32.IID_IAudioClient3, &client3_object) < 0) {
        _ = client.vtable.Release(client);
        return null;
    }
    const client3: *win32.IAudioClient3 = @ptrCast(@alignCast(client3_object.?));
    defer _ = client3.vtable.Release(client3);
    var default_period_frames: u32 = 0;
    var period_step_frames: u32 = 0;
    var shortest_period_frames: u32 = 0;
    var longest_period_frames: u32 = 0;
    const period_result: win32.HRESULT = client3.vtable.GetSharedModeEnginePeriod(
        client3,
        stream_format,
        &default_period_frames,
        &period_step_frames,
        &shortest_period_frames,
        &longest_period_frames,
    );
    if (period_result < 0) {
        _ = client.vtable.Release(client);
        return null;
    }
    const stream_result: win32.HRESULT = client3.vtable.InitializeSharedAudioStream(
        client3,
        win32.AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
        shortest_period_frames,
        stream_format,
        null,
    );
    if (stream_result < 0) {
        _ = client.vtable.Release(client);
        return null;
    }
    audio_output.stream_period_frames.store(shortest_period_frames, .release);
    audio_output.shortest_period_frames.store(shortest_period_frames, .release);
    audio_output.default_period_frames.store(default_period_frames, .release);
    return client;
}

/// Opens the standard shared stream on `device`: the engine's own period, 10 ms, a 20 ms buffer
/// (`audio_stream_buffer_duration`), and Windows converting the stream's format to the engine's. Null when the device
/// refuses it. Render thread only.
fn openStandardClient(device: *win32.IMMDevice, stream_format: *const win32.WAVEFORMATEX) ?*win32.IAudioClient {
    const client: *win32.IAudioClient = activateClient(device) orelse return null;
    const stream_flags: win32.DWORD = win32.AUDCLNT_STREAMFLAGS_EVENTCALLBACK |
        win32.AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
        win32.AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY |
        win32.AUDCLNT_STREAMFLAGS_NOPERSIST;
    const initialize_result: win32.HRESULT = client.vtable.Initialize(
        client,
        win32.AUDCLNT_SHAREMODE_SHARED,
        stream_flags,
        audio_stream_buffer_duration,
        0,
        stream_format,
        null,
    );
    if (initialize_result < 0) {
        _ = client.vtable.Release(client);
        return null;
    }
    return client;
}

/// Says which stream opened and the size of its buffer, once for each device: how soon a sound can start depends on
/// it.
fn reportStream(is_low_latency: bool, buffer_frames: u32) void {
    var message_buffer: [96]u8 = undefined;
    const stream_kind: []const u8 = if (is_low_latency) "a low-latency" else "the standard";
    const message: []const u8 = bufPrint(
        &message_buffer,
        "windows audio: {s} shared stream, a buffer of {d} frames",
        .{ stream_kind, buffer_frames },
    ) catch "windows audio: a shared stream";
    console.log(.info, message);
}

/// Plays on the default output device until the output stops, the device changes or goes, or the stream fails, and
/// says which; null when no stream could be opened on it. Render thread only.
fn playOnDefaultDevice(enumerator: *win32.IMMDeviceEnumerator) ?StreamEnd {
    // The event outlives the client holding it: made first, it is closed last.
    const render_event: win32.HANDLE = win32.CreateEventW(null, 0, 0, null) orelse return null;
    defer _ = win32.CloseHandle(render_event);
    var default_device: ?*win32.IMMDevice = null;
    const device_result: win32.HRESULT = enumerator.vtable.GetDefaultAudioEndpoint(
        enumerator,
        win32.eRender,
        win32.eConsole,
        &default_device,
    );
    if (device_result < 0) {
        return null;
    }
    const device: *win32.IMMDevice = default_device.?;
    defer _ = device.vtable.Release(device);
    const format: AudioFormat = audio_output.format;
    const bytes_per_frame: u16 = @sizeOf(f32) * format.channels;
    const stream_format: win32.WAVEFORMATEX = .{
        .wFormatTag = win32.WAVE_FORMAT_IEEE_FLOAT,
        .nChannels = format.channels,
        .nSamplesPerSec = format.sample_rate,
        .nAvgBytesPerSec = format.sample_rate * bytes_per_frame,
        .nBlockAlign = bytes_per_frame,
        .wBitsPerSample = 32,
        .cbSize = 0,
    };
    // The low-latency stream first; a device without it, or refusing the format, gets the standard one.
    const low_latency_client: ?*win32.IAudioClient = openLowLatencyClient(device, &stream_format);
    const client: *win32.IAudioClient = low_latency_client orelse openStandardClient(device, &stream_format) orelse {
        return null;
    };
    defer _ = client.vtable.Release(client);
    var buffer_frames: u32 = 0;
    if (client.vtable.GetBufferSize(client, &buffer_frames) < 0) {
        return null;
    }
    reportStream(low_latency_client != null, buffer_frames);
    audio_output.stream_buffer_frames.store(buffer_frames, .release);
    if (low_latency_client == null) {
        // The standard stream's period is the engine's own, which it does not say; none shown.
        audio_output.stream_period_frames.store(0, .release);
        audio_output.shortest_period_frames.store(0, .release);
        audio_output.default_period_frames.store(0, .release);
    }
    // WASAPI's own latency past the buffer, in units of 100 ns: kept for the latency readout.
    var stream_latency: win32.REFERENCE_TIME = 0;
    if (client.vtable.GetStreamLatency(client, &stream_latency) >= 0) {
        const stream_latency_microseconds: u32 = @intCast(@divTrunc(@max(stream_latency, 0), 10));
        audio_output.stream_latency_microseconds.store(stream_latency_microseconds, .release);
    }
    audio_output.is_low_latency_stream.store(low_latency_client != null, .release);
    if (client.vtable.SetEventHandle(client, render_event) < 0) {
        return null;
    }
    var render_client_object: ?*anyopaque = null;
    if (client.vtable.GetService(client, &win32.IID_IAudioRenderClient, &render_client_object) < 0) {
        return null;
    }
    const render_client: *win32.IAudioRenderClient = @ptrCast(@alignCast(render_client_object.?));
    defer _ = render_client.vtable.Release(render_client);
    // The buffer is filled to its target (`fillTargetFrames`) before the stream starts, so that the device's first
    // period has something to play rather than an empty buffer.
    if (!fillStreamRoom(render_client, fillTargetFrames(buffer_frames), 0)) {
        return null;
    }
    if (client.vtable.Start(client) < 0) {
        return null;
    }
    defer _ = client.vtable.Stop(client);
    return streamUntilChange(client, render_client, render_event, buffer_frames);
}

/// The render thread: COM for itself, the device enumerator, Windows' notice of device changes - then streams on the
/// default device, one after another, until the output stops; between them, with no device, it renders to nowhere at
/// the real rate (`drainWithoutDevice`). Subnormal numbers are the renderer's own concern: it flushes them for each
/// block it renders, on whatever thread (`sound.zig`, `enterFlushToZero`).
fn renderThreadMain() void {
    // Scheduled as audio work (MMCSS's "Pro Audio" task), ahead of ordinary threads, while the thread lives.
    var multimedia_task_index: win32.DWORD = 0;
    const pro_audio_task: [*:0]const u16 = utf8ToUtf16LeStringLiteral("Pro Audio");
    const multimedia_registration: ?win32.HANDLE = win32.AvSetMmThreadCharacteristicsW(
        pro_audio_task,
        &multimedia_task_index,
    );
    defer if (multimedia_registration) |registration| {
        _ = win32.AvRevertMmThreadCharacteristics(registration);
    };
    const com_result: win32.HRESULT = win32.CoInitializeEx(null, win32.COINIT_MULTITHREADED);
    if (com_result < 0) {
        console.log(.err, "windows audio: COM would not start on the render thread; the sound drains unplayed");
        while (!audio_output.is_stopping.load(.acquire)) {
            drainWithoutDevice(audio_device_retry_ms);
        }
        return;
    }
    defer win32.CoUninitialize();
    var enumerator_object: ?*anyopaque = null;
    const enumerator_result: win32.HRESULT = win32.CoCreateInstance(
        &win32.CLSID_MMDeviceEnumerator,
        null,
        win32.CLSCTX_ALL,
        &win32.IID_IMMDeviceEnumerator,
        &enumerator_object,
    );
    if (enumerator_result < 0) {
        console.log(.err, "windows audio: no device enumerator; the sound drains unplayed");
        while (!audio_output.is_stopping.load(.acquire)) {
            drainWithoutDevice(audio_device_retry_ms);
        }
        return;
    }
    const enumerator: *win32.IMMDeviceEnumerator = @ptrCast(@alignCast(enumerator_object.?));
    defer _ = enumerator.vtable.Release(enumerator);
    const listener_result: win32.HRESULT = enumerator.vtable.RegisterEndpointNotificationCallback(
        enumerator,
        &device_change_listener,
    );
    defer if (listener_result >= 0) {
        _ = enumerator.vtable.UnregisterEndpointNotificationCallback(enumerator, &device_change_listener);
    };
    var has_reported_no_device: bool = false;
    while (!audio_output.is_stopping.load(.acquire)) {
        audio_output.is_device_change_pending.store(false, .release);
        if (playOnDefaultDevice(enumerator)) |stream_end| {
            has_reported_no_device = false;
            if (stream_end == .failed) {
                drainWithoutDevice(audio_stream_retry_ms);
            }
            continue;
        }
        if (!has_reported_no_device) {
            const no_device_message: []const u8 =
                "windows audio: no output device could be opened; the sound drains unplayed until one is";
            console.log(.warn, no_device_message);
            has_reported_no_device = true;
        }
        drainWithoutDevice(audio_device_retry_ms);
    }
}

/// Stops the render thread - it closes the stream - and drops what was queued.
pub fn stopAudio() void {
    const thread: std.Thread = audio_output.thread orelse return;
    audio_output.is_stopping.store(true, .release);
    if (audio_output.wake_event) |wake_event| {
        _ = win32.SetEvent(wake_event);
    }
    thread.join();
    audio_output.thread = null;
    audio_output.render_callback = null;
    if (audio_output.wake_event) |wake_event| {
        _ = win32.CloseHandle(wake_event);
    }
    audio_output.wake_event = null;
}

/// The clock sound is timed by: the system's monotonic clock (the performance counter), the same on every thread.
pub fn audioClockMilliseconds() f64 {
    return native_os.monotonicMilliseconds();
}

/// Past the device's buffer, what WASAPI reports of its stream's latency (`GetStreamLatency`); the buffer itself is
/// in each block's timing already (`padding`). The driver and the converter beyond it are not reported.
pub fn audioOutputLatencyMilliseconds() f64 {
    const microseconds: u32 = audio_output.stream_latency_microseconds.load(.acquire);
    return _f64(microseconds) / 1000.0;
}

/// Which stream plays: the low-latency one (`IAudioClient3`) or the standard one.
/// The output, as the latency readout's first line names it: the stream, and the numbers how soon a sound can start
/// depends on - its period (the shortest the device allows, and its default), its buffer, and how full the render
/// thread keeps it (`fillTargetFrames`), in milliseconds at the stream's rate. The low-latency stream runs at the
/// shortest period, kept one period and a margin full: that margin is about what is queued ahead of a new block.
pub fn audioOutputName() []const u8 {
    const is_low_latency: bool = audio_output.is_low_latency_stream.load(.acquire);
    const stream_kind: []const u8 = if (is_low_latency) "low-latency stream" else "standard stream";
    const frames_per_millisecond: f64 = _f64(audio_output.format.sample_rate) / 1000.0;
    const buffer_ms: f64 = _f64(audio_output.stream_buffer_frames.load(.acquire)) / frames_per_millisecond;
    const period_ms: f64 = _f64(audio_output.stream_period_frames.load(.acquire)) / frames_per_millisecond;
    const shortest_ms: f64 = _f64(audio_output.shortest_period_frames.load(.acquire)) / frames_per_millisecond;
    const default_ms: f64 = _f64(audio_output.default_period_frames.load(.acquire)) / frames_per_millisecond;
    const buffer: []u8 = &audio_output.output_name_buffer;
    if (period_ms > 0) {
        const kept_frames: u32 = fillTargetFrames(audio_output.stream_buffer_frames.load(.acquire));
        const kept_ms: f64 = _f64(kept_frames) / frames_per_millisecond;
        return bufPrint(
            buffer,
            "WASAPI, {s}: period {d:.1} ms (shortest {d:.1}, default {d:.1}), buffer {d:.1} ms, kept {d:.1} ms",
            .{ stream_kind, period_ms, shortest_ms, default_ms, buffer_ms, kept_ms },
        ) catch stream_kind;
    }
    if (buffer_ms > 0) {
        return bufPrint(buffer, "WASAPI, {s}: buffer {d:.1} ms", .{ stream_kind, buffer_ms }) catch stream_kind;
    }
    return bufPrint(buffer, "WASAPI, {s}", .{stream_kind}) catch stream_kind;
}

/// Opens the output at `wanted` - up to two channels; Windows converts the rate on the standard stream - and starts
/// its render thread, which opens the device and asks `render_callback` for the frames the device has room for, at
/// each of its signals. The format is granted at once: the device opens on the render thread, and a device that cannot
/// open makes the thread render to nowhere at the real rate (`drainWithoutDevice`) rather than refuse the format.
/// `render_callback` is written before the render thread starts, which makes it visible there.
pub fn startAudioPull(wanted: AudioFormat, render_callback: AudioRenderCallback) AudioFormat {
    stopAudio();
    const granted: AudioFormat = .{
        .sample_rate = wanted.sample_rate,
        .channels = @min(wanted.channels, audio_most_channels),
    };
    audio_output.format = granted;
    audio_output.render_callback = render_callback;
    audio_output.is_stopping.store(false, .monotonic);
    audio_output.is_device_change_pending.store(false, .monotonic);
    const wake_event: win32.HANDLE = win32.CreateEventW(null, 0, 0, null) orelse {
        console.log(.err, "windows audio: no event to wake a render thread; the sound is not played");
        return granted;
    };
    audio_output.wake_event = wake_event;
    audio_output.thread = std.Thread.spawn(.{}, renderThreadMain, .{}) catch {
        console.log(.err, "windows audio: no render thread could start; the sound is not played");
        _ = win32.CloseHandle(wake_event);
        audio_output.wake_event = null;
        return granted;
    };
    return granted;
}

// ---- Gamepads ----
//
// Two ways lead to a gamepad. XInput reads the Xbox ones, and those that pass for one: four slots, asked in every
// frame. Any other is a HID device, a file whose reports no part of Windows explains to a program: a thread for each
// talks with it (`gamepads.converse`) over its `HidLine`. One more thread looks every second for those that have come.
// All of them tell one pool (`GamepadHub.pool`), which knows who sits in which slot.

/// XInput's four slots.
const xinput_slot_count: usize = 4;

/// `XInputGetCapabilitiesEx`'s answer, which no header declares: a gamepad's capabilities, and its maker's numbers.
const XInputIdentity = extern struct {
    capabilities: win32.XINPUT_CAPABILITIES,
    vendor: u16,
    product: u16,
    version: u16,
    reserved: u16,
    reserved_too: u32,
};
const XInputIdentityFn = *const fn (
    must_be_one: win32.DWORD,
    slot: win32.DWORD,
    flags: win32.DWORD,
    identity: *XInputIdentity,
) callconv(.winapi) win32.DWORD;

/// XInput's functions, looked up at first use (`lookUpXInput`); null when Windows has no XInput, and so no Xbox
/// gamepads.
const XInput = struct {
    get_state: ?win32.XInputGetStateFn = null,
    set_state: ?win32.XInputSetStateFn = null,
    get_identity: ?XInputIdentityFn = null,
};

/// One of XInput's functions that have no name, only a number.
fn xinputFunction(library: win32.HMODULE, comptime number: usize) ?*const anyopaque {
    return win32.GetProcAddress(library, @ptrFromInt(number));
}

/// Finds XInput: the newest of its DLLs Windows has - `xinput1_4` since Windows 8, `xinput1_3` with the DirectX
/// runtime, `xinput9_1_0` since Vista - loaded by name, as GLFW and SDL load it, so that no version is needed for
/// the program to start. The function number 100 is `XInputGetState` with the guide button in it.
fn lookUpXInput() XInput {
    const library_names = [_][:0]const u16{
        utf8ToUtf16LeStringLiteral("xinput1_4.dll"),
        utf8ToUtf16LeStringLiteral("xinput1_3.dll"),
        utf8ToUtf16LeStringLiteral("xinput9_1_0.dll"),
    };
    for (library_names) |library_name| {
        const library: win32.HMODULE = win32.LoadLibraryW(library_name) orelse continue;
        const get_state: *const anyopaque = xinputFunction(library, 100) orelse
            win32.GetProcAddress(library, "XInputGetState") orelse continue;
        return .{
            .get_state = @ptrCast(get_state),
            .set_state = @ptrCast(win32.GetProcAddress(library, "XInputSetState")),
            .get_identity = @ptrCast(xinputFunction(library, 108)),
        };
    }
    return .{};
}

/// A stick's position, from XInput's -32768 to 32767 into the contract's -1 to 1.
fn stickPosition(value: i16) f32 {
    return @max(_f32(value) / 32767, -1);
}

/// The contract's gamepad from XInput's: each button 0 or 1, the triggers from 0 to 1, the sticks' vertical axes
/// turned over - XInput's up is positive, the contract's (the browser's) down.
fn gamepadOfXInput(pad: win32.XINPUT_GAMEPAD) Gamepad {
    const guide_bit: u16 = 0x0400;
    var read: Gamepad = .{};
    const button_bits = [_]struct { button: contract.GamepadButton, bit: u16 }{
        .{ .button = .south, .bit = win32.XINPUT_GAMEPAD_A },
        .{ .button = .east, .bit = win32.XINPUT_GAMEPAD_B },
        .{ .button = .west, .bit = win32.XINPUT_GAMEPAD_X },
        .{ .button = .north, .bit = win32.XINPUT_GAMEPAD_Y },
        .{ .button = .left_shoulder, .bit = win32.XINPUT_GAMEPAD_LEFT_SHOULDER },
        .{ .button = .right_shoulder, .bit = win32.XINPUT_GAMEPAD_RIGHT_SHOULDER },
        .{ .button = .back, .bit = win32.XINPUT_GAMEPAD_BACK },
        .{ .button = .start, .bit = win32.XINPUT_GAMEPAD_START },
        .{ .button = .left_stick, .bit = win32.XINPUT_GAMEPAD_LEFT_THUMB },
        .{ .button = .right_stick, .bit = win32.XINPUT_GAMEPAD_RIGHT_THUMB },
        .{ .button = .dpad_up, .bit = win32.XINPUT_GAMEPAD_DPAD_UP },
        .{ .button = .dpad_down, .bit = win32.XINPUT_GAMEPAD_DPAD_DOWN },
        .{ .button = .dpad_left, .bit = win32.XINPUT_GAMEPAD_DPAD_LEFT },
        .{ .button = .dpad_right, .bit = win32.XINPUT_GAMEPAD_DPAD_RIGHT },
        .{ .button = .guide, .bit = guide_bit },
    };
    for (button_bits) |button_bit| {
        const is_down: bool = pad.wButtons & button_bit.bit != 0;
        read.buttons.set(button_bit.button, if (is_down) 1 else 0);
    }
    read.buttons.set(.left_trigger, _f32(pad.bLeftTrigger) / 255);
    read.buttons.set(.right_trigger, _f32(pad.bRightTrigger) / 255);
    read.axes.set(.left_x, stickPosition(pad.sThumbLX));
    read.axes.set(.left_y, -stickPosition(pad.sThumbLY));
    read.axes.set(.right_x, stickPosition(pad.sThumbRX));
    read.axes.set(.right_y, -stickPosition(pad.sThumbRY));
    return read;
}

/// The clock in whole milliseconds.
fn wholeMilliseconds() u64 {
    return @trunc(native_os.monotonicMilliseconds());
}

/// Whether a device's path holds `text`, which is in small letters; Windows writes paths in both.
fn pathHolds(path: []const u16, text: []const u8) bool {
    if (path.len < text.len) {
        return false;
    }
    for (0..path.len - text.len + 1) |start| {
        const fits: bool = for (text, path[start..][0..text.len]) |character, unit| {
            const small: u16 = if (unit >= 'A' and unit <= 'Z') unit + ('a' - 'A') else unit;
            if (small != character) {
                break false;
            }
        } else true;
        if (fits) {
            return true;
        }
    }
    return false;
}

/// How a plain gamepad's reports become buttons, axes and hats by number. The numbers are DirectInput's, for which the
/// tables of other people were made: buttons as they come, axes in the order X, Y, Z, their rotations, sliders.
const HidReader = struct {
    description: ?*win32.hidp_preparsed_data = null,
    /// What each number in `HidP_GetData`'s answers stands for.
    parts: [most_parts]ReportPart = @splat(.{}),
    layout: gamepad_table.Layout = gamepads_file.commonest_layout,
    raw: gamepads_file.RawPad = .{},

    const most_parts: usize = 512;

    const ReportPart = struct {
        stands_for: enum { nothing, button, axis, hat } = .nothing,
        /// The report it is in: a gamepad may have several, and says one at a time.
        report: u8 = 0,
        number: u8 = 0,
        bit_count: u8 = 0,
        least: i64 = 0,
        most: i64 = 0,

        /// The value that a report's bits are.
        fn valueOf(part: ReportPart, bits: u32) i64 {
            if (part.least >= 0 or part.bit_count == 0 or part.bit_count >= 32) {
                return if (part.least >= 0) bits else @as(i32, @bitCast(bits));
            }
            const spare: u5 = @intCast(32 - @as(u6, @intCast(part.bit_count)));
            return @as(i32, @bitCast(bits << spare)) >> spare;
        }

        /// An axis's position, from -1 at its least to 1 at its most.
        fn position(part: ReportPart, value: i64) f32 {
            const reach: f32 = _f32(part.most - part.least);
            return if (reach > 0) clamp(_f32(value - part.least) / reach * 2 - 1, -1, 1) else 0;
        }

        /// A hat's directions: its values go around clockwise from up. One that is not among them is the middle.
        fn directions(part: ReportPart, value: i64) u8 {
            const place_count: i64 = part.most - part.least + 1;
            if (value < part.least or value > part.most or place_count <= 0) {
                return 0;
            }
            return gamepads_file.hatOfPosition(@intCast(@divFloor((value - part.least) * 8, place_count)));
        }
    };

    /// Where DirectInput puts a value among the axes, or null for one that is no axis. The second page is that of
    /// steering wheels and flight sticks.
    fn axisOrder(page: u16, usage: u16) ?u8 {
        return switch ((@as(u32, page) << 16) | usage) {
            0x1_0030, 0x2_00c8 => 0, // x, steering
            0x1_0031, 0x2_00c4 => 1, // y, accelerator
            0x1_0032, 0x1_0038 => 2, // z, wheel
            0x1_0033 => 3, // the rotations
            0x1_0034 => 4,
            0x1_0035, 0x2_00c5, 0x2_00ba => 5, // brake, rudder
            0x1_0036, 0x1_0037, 0x2_00bb => 6, // slider, dial, throttle
            else => null,
        };
    }

    /// Gives the parts of the reports their numbers.
    fn number(
        reader: *HidReader,
        buttons: []const win32.HIDP_BUTTON_CAPS,
        values: []const win32.HIDP_VALUE_CAPS,
    ) void {
        const first_page_of_makers_own: u16 = 0xff00;
        const hat_usage: u16 = 0x39;
        var button_count: u8 = 0;
        for (buttons) |button| {
            if (button.IsAlias != 0 or button.UsagePage >= first_page_of_makers_own) {
                continue;
            }
            const last_usage: u16 = if (button.IsRange != 0) button.Range.UsageMax else button.Range.UsageMin;
            for (0..@as(usize, last_usage -| button.Range.UsageMin) + 1) |offset| {
                const index: usize = button.Range.DataIndexMin + offset;
                if (index < most_parts and button_count < reader.raw.buttons.len) {
                    reader.parts[index] =
                        .{ .stands_for = .button, .report = button.ReportID, .number = button_count };
                    button_count += 1;
                }
            }
        }
        var axis_count: u8 = 0;
        var hat_count: u8 = 0;
        const slider_order: u8 = 6;
        for (0..slider_order + 1) |order| {
            for (values) |value| {
                const last_usage: u16 = if (value.IsRange != 0) value.Range.UsageMax else value.Range.UsageMin;
                for (0..@as(usize, last_usage -| value.Range.UsageMin) + 1) |offset| {
                    const index: usize = value.Range.DataIndexMin + offset;
                    const usage: u16 = value.Range.UsageMin + @as(u16, @intCast(offset));
                    const is_hat: bool = order == 0 and value.UsagePage == win32.HID_USAGE_PAGE_GENERIC and
                        usage == hat_usage and hat_count < reader.raw.hats.len;
                    const is_axis: bool = axisOrder(value.UsagePage, usage) == _u8(order) and
                        axis_count < reader.raw.axes.len;
                    if (value.IsAlias != 0 or index >= most_parts or !(is_hat or is_axis)) {
                        continue;
                    }
                    // Some say their most as a negative number, and mean all bits of it.
                    const all_bits: i64 = (@as(i64, 1) << @intCast(@min(value.BitSize, 32))) - 1;
                    reader.parts[index] = .{
                        .stands_for = if (is_hat) .hat else .axis,
                        .report = value.ReportID,
                        .number = if (is_hat) hat_count else axis_count,
                        .bit_count = @intCast(@min(value.BitSize, 32)),
                        .least = value.LogicalMin,
                        .most = if (value.LogicalMax < value.LogicalMin) all_bits else value.LogicalMax,
                    };
                    hat_count += if (is_hat) 1 else 0;
                    axis_count += if (is_axis) 1 else 0;
                }
            }
        }
    }

    /// Takes what one report says: the numbers of the buttons that are down in it, and all its values.
    fn take(reader: *HidReader, report: u8, data: []const win32.HIDP_DATA) void {
        for (&reader.parts) |part| {
            if (part.stands_for == .button and part.report == report) {
                reader.raw.buttons[part.number] = false;
            }
        }
        for (data) |one| {
            const part: ReportPart = if (one.DataIndex < most_parts) reader.parts[one.DataIndex] else .{};
            const value: i64 = part.valueOf(one.RawValue);
            switch (part.stands_for) {
                .nothing => {},
                .button => reader.raw.buttons[part.number] = true,
                .axis => reader.raw.axes[part.number] = part.position(value),
                .hat => reader.raw.hats[part.number] = part.directions(value),
            }
        }
    }

    /// The gamepad after one more report, whose first byte is its number; null for a report that is none.
    fn read(reader: *HidReader, report: []const u8) ?Gamepad {
        const description: *win32.hidp_preparsed_data = reader.description orelse return null;
        var data: [most_parts]win32.HIDP_DATA = undefined;
        var count: u32 = data.len;
        const status: i32 = win32.HidP_GetData(
            win32.HidP_Input,
            &data,
            &count,
            description,
            report.ptr,
            @intCast(report.len),
        );
        if (status != win32.HIDP_STATUS_SUCCESS) {
            return null;
        }
        reader.take(report[0], data[0..count]);
        return gamepads_file.readLayout(&reader.raw, &reader.layout);
    }
};

/// A HID device that is a gamepad, as raw input lists it: nothing of this needs the device to be opened, which some
/// keyboards do not take well.
const HidFound = struct {
    path: [path_room:0]u16 = @splat(0),
    path_length: usize = 0,
    vendor: u16,
    product: u16,
    version: u16,
    /// Its descriptor says "gamepad"; one that says "joystick" may be a flight stick, and is believed only when a table
    /// knows it.
    says_gamepad: bool,

    /// What a raw input device is, or null for one that is no gamepad, or that XInput reads.
    fn init(device: ?win32.HANDLE) ?HidFound {
        const failed: win32.UINT = maxInt(win32.UINT);
        var about: win32.RID_DEVICE_INFO = zeroes(win32.RID_DEVICE_INFO);
        about.cbSize = @sizeOf(win32.RID_DEVICE_INFO);
        var about_size: win32.UINT = about.cbSize;
        if (win32.GetRawInputDeviceInfoW(device, win32.RIDI_DEVICEINFO, &about, &about_size) == failed) {
            return null;
        }
        const hid: win32.RID_DEVICE_INFO_HID = about.info.hid;
        const is_joystick: bool = hid.usUsage == win32.HID_USAGE_GENERIC_JOYSTICK;
        const is_gamepad: bool = hid.usUsage == win32.HID_USAGE_GENERIC_GAMEPAD;
        if (hid.usUsagePage != win32.HID_USAGE_PAGE_GENERIC or !(is_joystick or is_gamepad)) {
            return null;
        }
        var found: HidFound = .{
            .vendor = @truncate(hid.dwVendorId),
            .product = @truncate(hid.dwProductId),
            .version = @truncate(hid.dwVersionNumber),
            .says_gamepad = is_gamepad,
        };
        var path_size: win32.UINT = path_room;
        const written: win32.UINT =
            win32.GetRawInputDeviceInfoW(device, win32.RIDI_DEVICENAME, &found.path, &path_size);
        if (written == failed or written == 0) {
            return null;
        }
        found.path_length = indexOfScalar(u16, &found.path, 0) orelse path_room;
        const is_xinputs: bool = pathHolds(found.pathText(), "ig_");
        const is_let_in: bool = native_loop.gamepadFilter().lets(found.vendor, found.product);
        return if (is_xinputs or !is_let_in) null else found;
    }

    fn pathText(found: *const HidFound) []const u16 {
        return found.path[0..found.path_length];
    }

    /// Whether it is connected by Bluetooth, classic or low energy: their services' numbers stand in the path.
    fn isRadio(found: *const HidFound) bool {
        return pathHolds(found.pathText(), "{00001124-") or pathHolds(found.pathText(), "{00001812-");
    }

    /// Whether it is the first of the devices behind its cable.
    fn isFirstInterface(found: *const HidFound) bool {
        return !pathHolds(found.pathText(), "&mi_") or pathHolds(found.pathText(), "&mi_00");
    }

    /// A number for its path, which names the socket it is plugged into; never 0.
    fn pathNumber(found: *const HidFound) u32 {
        return gamepads_file.identify(sliceAsBytes(found.pathText()));
    }
};

/// What the threads of the gamepads share: the pool, which one of them at a time holds to say or ask something.
const SharedPool = struct {
    lock: win32.SRWLOCK = .{},
    pool: gamepads_file.Pool = .{},
    /// Whether the program ends, and every talk with it.
    is_ending: std.atomic.Value(bool) = .init(false),

    /// Waits for the pool and keeps everyone else from it, until `letGo`.
    fn hold(shared: *SharedPool) *gamepads_file.Pool {
        win32.AcquireSRWLockExclusive(&shared.lock);
        return &shared.pool;
    }

    fn letGo(shared: *SharedPool) void {
        win32.ReleaseSRWLockExclusive(&shared.lock);
    }
};

/// The line to one HID gamepad, over which `gamepads.converse` talks with it.
const HidLine = struct {
    shared: *SharedPool,
    vendor: u16,
    product: u16,
    kind: contract.GamepadKind,
    is_radio: bool,
    is_first_interface: bool,
    given_name: []const u8 = "",
    file: win32.HANDLE,
    lengths: win32.HIDP_CAPS,
    reader: HidReader = .{},
    /// Its place in the pool.
    place: usize = 0,
    /// The request for its next report, which waits while the talk goes on, and what comes of it.
    read_request: win32.OVERLAPPED = .{},
    read_done: win32.HANDLE,
    is_reading: bool = false,
    report: [longest_report]u8 = @splat(0),
    /// What is sent to it, or asked from it.
    other_done: win32.HANDLE,
    packet: [longest_report]u8 = @splat(0),

    const longest_report: usize = 2048;

    /// Its next report, the number first (0 where it has only one kind); null when none comes in `wait_ms`.
    pub fn read(line: *HidLine, buffer: []u8, wait_ms: u32) error{Gone}!?[]const u8 {
        var count: win32.DWORD = 0;
        if (!line.is_reading) {
            line.read_request = .{ .hEvent = line.read_done };
            _ = win32.ResetEvent(line.read_done);
            const wanted: win32.DWORD = line.lengths.InputReportByteLength;
            const is_done: bool = win32.ReadFile(line.file, &line.report, wanted, &count, &line.read_request) != 0;
            if (!is_done and win32.GetLastError() != win32.ERROR_IO_PENDING) {
                return error.Gone;
            }
            line.is_reading = true;
        }
        if (win32.WaitForSingleObject(line.read_done, wait_ms) == win32.WAIT_TIMEOUT) {
            return null;
        }
        line.is_reading = false;
        if (win32.GetOverlappedResult(line.file, &line.read_request, &count, 0) == 0) {
            return error.Gone;
        }
        @memset(line.report[count..], 0);
        const kept: usize = @min(count, buffer.len);
        @memcpy(buffer[0..kept], line.report[0..kept]);
        return buffer[0..kept];
    }

    /// Waits for a request that has just begun, at most a second; how many bytes it moved, or null when it failed.
    fn waitFor(line: *HidLine, request: *win32.OVERLAPPED, is_done: bool) ?win32.DWORD {
        if (!is_done and win32.GetLastError() != win32.ERROR_IO_PENDING) {
            return null;
        }
        if (win32.WaitForSingleObject(line.other_done, 1000) == win32.WAIT_TIMEOUT) {
            _ = win32.CancelIoEx(line.file, request);
        }
        var count: win32.DWORD = 0;
        const has_worked: bool = win32.GetOverlappedResult(line.file, request, &count, 1) != 0;
        return if (has_worked) count else null;
    }

    /// Sends a report, filled up with zeros to the length that Windows wants of any.
    pub fn write(line: *HidLine, bytes: []const u8) void {
        const packet_len: usize = @max(bytes.len, line.lengths.OutputReportByteLength);
        if (packet_len > longest_report) {
            return;
        }
        @memset(line.packet[0..packet_len], 0);
        @memcpy(line.packet[0..bytes.len], bytes);
        var request: win32.OVERLAPPED = .{ .hEvent = line.other_done };
        _ = win32.ResetEvent(line.other_done);
        var count: win32.DWORD = 0;
        const is_done: bool =
            win32.WriteFile(line.file, &line.packet, @intCast(packet_len), &count, &request) != 0;
        _ = line.waitFor(&request, is_done);
    }

    /// Asks for the feature report whose number stands in `buffer`.
    pub fn feature(line: *HidLine, buffer: []u8) ?[]const u8 {
        const packet_len: usize = @max(buffer.len, line.lengths.FeatureReportByteLength);
        if (packet_len > longest_report) {
            return null;
        }
        @memset(line.packet[0..packet_len], 0);
        line.packet[0] = buffer[0];
        var request: win32.OVERLAPPED = .{ .hEvent = line.other_done };
        _ = win32.ResetEvent(line.other_done);
        var ignored: win32.DWORD = 0;
        const is_done: bool = win32.DeviceIoControl(
            line.file,
            win32.IOCTL_HID_GET_FEATURE,
            &line.packet,
            @intCast(packet_len),
            &line.packet,
            @intCast(packet_len),
            &ignored,
            &request,
        ) != 0;
        const count: usize = @min(line.waitFor(&request, is_done) orelse return null, buffer.len);
        @memcpy(buffer[0..count], line.packet[0..count]);
        return buffer[0..count];
    }

    /// The last report, by the gamepad's own description of it.
    pub fn readPlain(line: *HidLine, report: []const u8) ?Gamepad {
        _ = report;
        return line.reader.read(line.report[0..line.lengths.InputReportByteLength]);
    }

    pub fn milliseconds(line: *const HidLine) u64 {
        _ = line;
        return wholeMilliseconds();
    }

    pub fn introduce(line: *const HidLine, about: gamepads_file.Introduction) void {
        const pool: *gamepads_file.Pool = line.shared.hold();
        defer line.shared.letGo();
        pool.introduce(line.place, about);
    }

    pub fn tell(line: *const HidLine, reading: gamepads_file.Reading) void {
        const pool: *gamepads_file.Pool = line.shared.hold();
        defer line.shared.letGo();
        pool.tell(line.place, reading);
    }

    pub fn silence(line: *const HidLine) void {
        const pool: *gamepads_file.Pool = line.shared.hold();
        defer line.shared.letGo();
        pool.silence(line.place);
    }

    pub fn motors(line: *const HidLine) Motors {
        const pool: *gamepads_file.Pool = line.shared.hold();
        defer line.shared.letGo();
        return pool.motorsOf(line.place, wholeMilliseconds());
    }

    pub fn slot(line: *const HidLine) ?GamepadSlot {
        const pool: *gamepads_file.Pool = line.shared.hold();
        defer line.shared.letGo();
        return pool.slotOf(line.place);
    }

    pub fn isWanted(line: *const HidLine) bool {
        return !line.shared.is_ending.load(.acquire);
    }

    /// Finds out how a plain gamepad's reports are read. False for one that is most likely no gamepad.
    fn learnReports(line: *HidLine, found: *const HidFound) bool {
        const most_caps: u16 = 128;
        const description: *win32.hidp_preparsed_data = line.reader.description orelse return false;
        var buttons: [most_caps]win32.HIDP_BUTTON_CAPS = undefined;
        var button_caps_count: u16 = @min(line.lengths.NumberInputButtonCaps, most_caps);
        const has_buttons: bool = button_caps_count > 0 and win32.HidP_GetButtonCaps(
            win32.HidP_Input,
            &buttons,
            &button_caps_count,
            description,
        ) == win32.HIDP_STATUS_SUCCESS;
        var values: [most_caps]win32.HIDP_VALUE_CAPS = undefined;
        var value_caps_count: u16 = @min(line.lengths.NumberInputValueCaps, most_caps);
        const has_values: bool = value_caps_count > 0 and win32.HidP_GetValueCaps(
            win32.HidP_Input,
            &values,
            &value_caps_count,
            description,
        ) == win32.HIDP_STATUS_SUCCESS;
        line.reader.number(
            if (has_buttons) buttons[0..button_caps_count] else &.{},
            if (has_values) values[0..value_caps_count] else &.{},
        );
        const table_pad: ?*const gamepad_table.Pad = gamepads_file.findPad(&gamepad_table.windows, .{
            .vendor = found.vendor,
            .product = found.product,
            .version = found.version,
            .name = line.given_name,
        });
        if (table_pad) |pad| {
            line.reader.layout = gamepad_table.windows.layouts[pad.layout];
            if (line.kind == .other and pad.has_nintendo_letters) {
                line.kind = .switch_pro;
            }
        }
        return has_buttons and (found.says_gamepad or table_pad != null);
    }
};

/// One of the texts that a HID device says of itself, in UTF-8; empty when it says none.
fn hidText(
    file: win32.HANDLE,
    comptime ask: fn (win32.HANDLE, [*]u16, u32) callconv(.winapi) u8,
    buffer: *[384]u8,
) []const u8 {
    // Windows gives at most 126 characters of a USB device's text, and fails where the room is larger than 4 KB.
    var units: [128]u16 = @splat(0);
    if (ask(file, &units, @sizeOf(@TypeOf(units)) - @sizeOf(u16)) == 0) {
        return "";
    }
    const unit_count: usize = indexOfScalar(u16, &units, 0) orelse units.len;
    return buffer[0 .. std.unicode.utf16LeToUtf8(buffer, units[0..unit_count]) catch 0];
}

/// How a talk with a HID device ended.
const TalkEnd = enum {
    /// It was a gamepad, and is gone.
    gone,
    /// It would not be opened: some program keeps it for itself.
    refused,
    /// It is no gamepad, whatever it says.
    no_gamepad,
};

/// Opens a HID gamepad and talks with it until it is gone.
fn talkWithHidGamepad(shared: *SharedPool, found: *const HidFound) TalkEnd {
    const access: win32.DWORD = win32.GENERIC_READ | win32.GENERIC_WRITE;
    const share: win32.DWORD = win32.FILE_SHARE_READ | win32.FILE_SHARE_WRITE;
    const file: win32.HANDLE =
        win32.CreateFileW(&found.path, access, share, null, win32.OPEN_EXISTING, win32.FILE_FLAG_OVERLAPPED, null);
    if (isInvalidHandle(file)) {
        return .refused;
    }
    defer _ = win32.CloseHandle(file);
    const read_done: win32.HANDLE = win32.CreateEventW(null, 1, 0, null) orelse return .refused;
    defer _ = win32.CloseHandle(read_done);
    const other_done: win32.HANDLE = win32.CreateEventW(null, 1, 0, null) orelse return .refused;
    defer _ = win32.CloseHandle(other_done);
    // Reports that come while a packet is sent wait in Windows, this many of them.
    _ = win32.HidD_SetNumInputBuffers(file, 64);
    var description: ?*win32.hidp_preparsed_data = null;
    if (win32.HidD_GetPreparsedData(file, &description) == 0 or description == null) {
        return .refused;
    }
    defer _ = win32.HidD_FreePreparsedData(description.?);
    var lengths: win32.HIDP_CAPS = undefined;
    if (win32.HidP_GetCaps(description.?, &lengths) != win32.HIDP_STATUS_SUCCESS) {
        return .no_gamepad;
    }
    const has_reports: bool = lengths.InputReportByteLength > 0 and
        lengths.InputReportByteLength <= HidLine.longest_report;
    if (!has_reports) {
        return .no_gamepad;
    }

    var name_buffer: [384]u8 = undefined;
    var serial_buffer: [384]u8 = undefined;
    var line: HidLine = .{
        .shared = shared,
        .vendor = found.vendor,
        .product = found.product,
        .kind = gamepads_file.kindOf(found.vendor, found.product),
        .is_radio = found.isRadio(),
        .is_first_interface = found.isFirstInterface(),
        .given_name = hidText(file, win32.HidD_GetProductString, &name_buffer),
        .file = file,
        .lengths = lengths,
        .reader = .{ .description = description },
        .read_done = read_done,
        .other_done = other_done,
    };
    if (!line.learnReports(found) and line.kind == .other) {
        return .no_gamepad;
    }
    // By radio the serial number is the gamepad's address, the same that a Sony or a Switch gamepad says by cable.
    const serial: []const u8 =
        if (line.is_radio) hidText(file, win32.HidD_GetSerialNumberString, &serial_buffer) else "";
    const address: ?[6]u8 = gamepads_file.addressOf(serial);
    const id: u32 = if (address) |known| gamepads_file.identify(&known) else found.pathNumber();
    const arrived_at: ?usize = shared.hold().arrive(id, line.is_radio);
    shared.letGo();
    line.place = arrived_at orelse return .refused;
    gamepads_file.converse(&line);
    if (line.is_reading) {
        // The request writes into this thread's memory: it has to end before the thread does.
        var count: win32.DWORD = 0;
        _ = win32.CancelIoEx(file, &line.read_request);
        _ = win32.GetOverlappedResult(file, &line.read_request, &count, 1);
    }
    shared.hold().leave(line.place);
    shared.letGo();
    return .gone;
}

/// All gamepads of this computer.
const GamepadHub = struct {
    shared: SharedPool = .{},
    // Under the pool's lock: these three.
    /// The HID gamepads that a thread talks with, and the devices to leave alone.
    talks: [most_talks]Talk = @splat(.{}),
    /// Where the gamepads of XInput's slots are in the pool; null for an empty slot.
    xinput_places: [xinput_slot_count]?usize = @splat(null),
    is_watching: bool = false,

    /// Set when the program ends; null before the first look.
    end_event: ?win32.HANDLE = null,
    xinput: XInput = .{},
    /// How each XInput gamepad's motors were last told to run.
    xinput_motors: [xinput_slot_count]Motors = @splat(.{}),

    const Talk = struct {
        /// The number of its device's path; 0 where there is no talk.
        path_number: u32 = 0,
        is_going_on: bool = false,
        /// When the device is asked again, after a talk that came to nothing. One that is no gamepad never is, unless
        /// it is plugged in once more.
        again_at_ms: u64 = maxInt(u64),
    };

    const most_talks: usize = 64;
    /// How often somebody looks for new gamepads, in milliseconds. To ask XInput about an empty slot is slow - it looks
    /// for a gamepad there each time - so no frame does it.
    const look_again_ms: u32 = 1000;
    /// How long a device that another program keeps for itself is left alone.
    const refused_ms: u64 = 5000;
    const stack_size: usize = 512 * 1024;

    /// The talk with the device of this path, which nobody else begins now; null when there is one, or no room.
    fn beginTalk(all: *GamepadHub, path_number: u32) ?*Talk {
        _ = all.shared.hold();
        defer all.shared.letGo();
        var free: ?*Talk = null;
        for (&all.talks) |*talk| {
            if (talk.path_number == path_number) {
                return null;
            }
            if (talk.path_number == 0 and free == null) {
                free = talk;
            }
        }
        if (free) |talk| {
            talk.* = .{ .path_number = path_number, .is_going_on = true };
        }
        return free;
    }

    fn endTalk(all: *GamepadHub, talk: *Talk, end: TalkEnd) void {
        _ = all.shared.hold();
        defer all.shared.letGo();
        talk.is_going_on = false;
        switch (end) {
            .gone => talk.* = .{},
            .refused => talk.again_at_ms = wholeMilliseconds() + refused_ms,
            .no_gamepad => {},
        }
    }

    /// Forgets the devices left alone that are to be asked again, or are not plugged in any more.
    fn forgetOldTalks(all: *GamepadHub, listed_numbers: []const u32) void {
        _ = all.shared.hold();
        defer all.shared.letGo();
        for (&all.talks) |*talk| {
            const is_listed: bool = indexOfScalar(u32, listed_numbers, talk.path_number) != null;
            const is_old: bool = !is_listed or talk.again_at_ms <= wholeMilliseconds();
            if (!talk.is_going_on and is_old) {
                talk.* = .{};
            }
        }
    }

    /// A thread's work: one talk.
    fn talkUntilGone(all: *GamepadHub, talk: *Talk, found: HidFound) void {
        all.endTalk(talk, talkWithHidGamepad(&all.shared, &found));
    }

    /// Starts a talk with every HID gamepad that nobody talks with yet.
    fn lookForHidGamepads(all: *GamepadHub) void {
        const most_listed: usize = 256;
        var devices: [most_listed]win32.RAWINPUTDEVICELIST = undefined;
        var device_count: win32.UINT = devices.len;
        const listed: win32.UINT =
            win32.GetRawInputDeviceList(&devices, &device_count, @sizeOf(win32.RAWINPUTDEVICELIST));
        if (listed > devices.len) {
            return;
        }
        var numbers: [most_listed]u32 = undefined;
        var number_count: usize = 0;
        for (devices[0..listed]) |device| {
            if (device.dwType != win32.RIM_TYPEHID) {
                continue;
            }
            const found: HidFound = HidFound.init(device.hDevice) orelse continue;
            const path_number: u32 = found.pathNumber();
            numbers[number_count] = path_number;
            number_count += 1;
            const talk: *Talk = all.beginTalk(path_number) orelse continue;
            const thread: std.Thread =
                std.Thread.spawn(.{ .stack_size = stack_size }, talkUntilGone, .{ all, talk, found }) catch {
                    all.endTalk(talk, .refused);
                    continue;
                };
            thread.detach();
        }
        all.forgetOldTalks(numbers[0..number_count]);
    }

    /// Asks XInput about the slots that were empty.
    fn lookForXInputGamepads(all: *GamepadHub) void {
        const get_state: win32.XInputGetStateFn = all.xinput.get_state orelse return;
        for (0..xinput_slot_count) |slot| {
            _ = all.shared.hold();
            const is_known: bool = all.xinput_places[slot] != null;
            all.shared.letGo();
            var state: win32.XINPUT_STATE = zeroes(win32.XINPUT_STATE);
            if (is_known or get_state(@intCast(slot), &state) != 0) {
                continue;
            }
            var identity: XInputIdentity = zeroes(XInputIdentity);
            if (all.xinput.get_identity) |get_identity| {
                _ = get_identity(1, @intCast(slot), 0, &identity);
            }
            const has_numbers: bool = identity.vendor != 0;
            if (has_numbers and !native_loop.gamepadFilter().lets(identity.vendor, identity.product)) {
                continue;
            }
            const kind: contract.GamepadKind = gamepads_file.kindOf(identity.vendor, identity.product);
            var text: [48]u8 = undefined;
            const socket: []const u8 = bufPrint(&text, "xinput {d} {x} {x}", .{
                slot,
                identity.vendor,
                identity.product,
            }) catch "xinput";
            const pool: *gamepads_file.Pool = all.shared.hold();
            defer all.shared.letGo();
            const place: usize = pool.arrive(gamepads_file.identify(socket), false) orelse continue;
            pool.introduce(place, .{ .kind = if (kind == .other and !has_numbers) .xbox_one else kind });
            pool.tell(place, .{ .pad = gamepadOfXInput(state.Gamepad) });
            all.xinput_places[slot] = place;
        }
    }

    /// A thread's work: looks for new gamepads until the program ends.
    fn watch(all: *GamepadHub, end_event: win32.HANDLE) void {
        while (!all.shared.is_ending.load(.acquire)) {
            all.lookForXInputGamepads();
            all.lookForHidGamepads();
            _ = win32.WaitForSingleObject(end_event, look_again_ms);
        }
        _ = all.shared.hold();
        defer all.shared.letGo();
        all.is_watching = false;
    }

    /// Starts the watch, once.
    fn start(all: *GamepadHub) void {
        if (all.end_event != null) {
            return;
        }
        const end_event: win32.HANDLE = win32.CreateEventW(null, 1, 0, null) orelse return;
        all.end_event = end_event;
        all.xinput = lookUpXInput();
        // Read here, before any other thread asks for it.
        _ = native_loop.gamepadFilter();
        all.is_watching = true;
        const thread: std.Thread = std.Thread.spawn(.{ .stack_size = stack_size }, watch, .{ all, end_event }) catch {
            all.is_watching = false;
            console.log(.err, "windows: no thread could start to look for gamepads");
            return;
        };
        thread.detach();
    }

    /// Reads XInput's gamepads that are there.
    fn readXInput(all: *GamepadHub) void {
        const get_state: win32.XInputGetStateFn = all.xinput.get_state orelse return;
        for (0..xinput_slot_count) |slot| {
            _ = all.shared.hold();
            const known_place: ?usize = all.xinput_places[slot];
            all.shared.letGo();
            const place: usize = known_place orelse continue;
            var state: win32.XINPUT_STATE = zeroes(win32.XINPUT_STATE);
            const is_here: bool = get_state(@intCast(slot), &state) == 0;
            const pool: *gamepads_file.Pool = all.shared.hold();
            defer all.shared.letGo();
            if (is_here) {
                pool.tell(place, .{ .pad = gamepadOfXInput(state.Gamepad) });
            } else {
                pool.leave(place);
                all.xinput_places[slot] = null;
                all.xinput_motors[slot] = .{};
            }
        }
    }

    /// Tells XInput's gamepads how their motors should run, where that is news: they run until told otherwise.
    fn runXInputMotors(all: *GamepadHub) void {
        const set_state: win32.XInputSetStateFn = all.xinput.set_state orelse return;
        const is_ending: bool = all.shared.is_ending.load(.acquire);
        for (&all.xinput_motors, 0..) |*told, slot| {
            const pool: *gamepads_file.Pool = all.shared.hold();
            const place: ?usize = all.xinput_places[slot];
            const asked: Motors = if (place) |known| pool.motorsOf(known, wholeMilliseconds()) else .{};
            all.shared.letGo();
            const wanted: Motors = if (is_ending) .{} else asked;
            if (wanted.isSame(told.*)) {
                continue;
            }
            told.* = wanted;
            var vibration: win32.XINPUT_VIBRATION = .{
                .wLeftMotorSpeed = @round(wanted.low * 65535),
                .wRightMotorSpeed = @round(wanted.high * 65535),
            };
            _ = set_state(@intCast(slot), &vibration);
        }
    }

    fn isAnybodyWorking(all: *GamepadHub) bool {
        _ = all.shared.hold();
        defer all.shared.letGo();
        const is_talking: bool = for (&all.talks) |*talk| {
            if (talk.is_going_on) {
                break true;
            }
        } else false;
        return all.is_watching or is_talking;
    }
};

// lint:off module-var: the computer's gamepads, which threads of their own talk with
var hub: GamepadHub = .{};

/// The gamepads as they are now: the computer's, and a script's in the slots that it plays.
pub fn gamepads() [gamepad_slots]?Gamepad {
    hub.start();
    hub.readXInput();
    const slots: [gamepad_slots]?Gamepad = hub.shared.hold().look();
    hub.shared.letGo();
    hub.runXInputMotors();
    return native_loop.withScriptedGamepads(slots);
}

/// Runs a gamepad's two motors, the heavy one (`low`) and the light one (`high`), for `rumble.milliseconds`; 0 of them
/// stops both.
pub fn setGamepadRumble(slot: GamepadSlot, rumble: Rumble) void {
    hub.shared.hold().setRumble(slot, rumble, wholeMilliseconds());
    hub.shared.letGo();
    hub.runXInputMotors();
}

/// Ends the talks with the gamepads, each with a last packet that stops its motors. Waits for it a third of a second
/// at most.
pub fn stopGamepads() void {
    const end_event: win32.HANDLE = hub.end_event orelse return;
    hub.shared.is_ending.store(true, .release);
    _ = win32.SetEvent(end_event);
    hub.runXInputMotors();
    const wait_ms: u32 = 5;
    for (0..60) |_| {
        if (!hub.isAnybodyWorking()) {
            return;
        }
        win32.Sleep(wait_ms);
    }
}

/// Standard error, each line prefixed with its level (`console.zig`).
pub const log = console.log;

// The requests written here, compiled in every build that runs on this platform - so a mistake in one fails the build
// before the engine calls it. A refusal cannot be named: compiling it is the refusal.
comptime {
    _ = &now;
    _ = &size;
    _ = &log;
}

/// Files the person hands the app - chosen with the system's Open dialog from the app's Load button, or dropped on
/// the window - and the file it offers, saved where the person chooses in the Save dialog (`native_loop`).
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

/// A native app came from no server, so its origin is the signaling server on this machine, at the port both
/// multiplayer servers listen on unless told otherwise (`zig build signal-server`).
pub fn socketOriginUrl(out: []u8) []const u8 {
    const local_server: []const u8 = "ws://127.0.0.1:7777";
    // An address cut short would lead elsewhere - another port - so a buffer too small for it gets none.
    if (out.len < local_server.len) {
        return out[0..0];
    }
    @memcpy(out[0..local_server.len], local_server);
    return out[0..local_server.len];
}

/// The system's clock reads 100-nanosecond ticks since 1601; the Unix epoch is 11 644 473 600 seconds later.
pub fn epochMillis() f64 {
    var file_time: win32.FILETIME = undefined;
    win32.GetSystemTimePreciseAsFileTime(&file_time);
    const ticks_since_1601: u64 = (@as(u64, file_time.dwHighDateTime) << 32) | file_time.dwLowDateTime;
    const ticks_at_unix_epoch: u64 = 116_444_736_000_000_000;
    const ticks_since_unix_epoch: u64 = ticks_since_1601 -| ticks_at_unix_epoch;
    const ticks_per_millisecond: f64 = 10_000;
    const ticks: f64 = @floatFromInt(ticks_since_unix_epoch);
    return ticks / ticks_per_millisecond;
}

/// The performance counter (`QueryPerformanceCounter`), in milliseconds.
pub fn monotonicMilliseconds() f64 {
    return native_os.monotonicMilliseconds();
}

/// The monitors, as Windows lists them (`native_loop.monitorCount`, `monitor`, `currentMonitor`).
pub fn monitorCount() u32 {
    return native_loop.monitorCount();
}

pub fn monitor(index: u32) ?contract.Monitor {
    return native_loop.monitor(index);
}

pub fn currentMonitor() u32 {
    return native_loop.currentMonitor();
}

/// How the window is shown, its focus, placement and size limits (`native_loop`).
pub fn showWindow(show: contract.WindowShow) void {
    native_loop.showWindow(show);
}

pub fn focusWindow() void {
    native_loop.focusWindow();
}

pub fn setWindowPosition(monitor_index: u32, x: f32, y: f32) void {
    native_loop.setWindowPosition(monitor_index, x, y);
}

/// The app asks to end (`native_loop.requestQuit`): the window closes as if its close button were pressed.
pub fn requestQuit() void {
    native_loop.requestQuit();
}

pub fn setWindowSizeLimits(limits: contract.SizeLimits) void {
    native_loop.setWindowSizeLimits(limits);
}

/// A key's label in the current keyboard layout, as Windows names it (`GetKeyNameTextW`): for a letter key, the
/// letter it types in that layout; for the others, the layout's own name, in its language. The key's position is its
/// scancode (`native_input.scancodeOfEngineKey`).
pub fn keyName(key: contract.KeyboardKey, buffer: []u8) ?[]const u8 {
    const scancode: u16 = native_input.scancodeOfEngineKey(key) orelse return null;
    // As a key message's lParam: the scancode in bits 16 to 23, the extended flag in bit 24.
    const is_extended: bool = scancode >= 0x100;
    const extended_bit: i32 = if (is_extended) 1 << 24 else 0;
    const key_parameter: i32 = (@as(i32, scancode & 0xff) << 16) | extended_bit;
    var name_units: [64]u16 = undefined;
    const unit_count: i32 = win32.GetKeyNameTextW(key_parameter, &name_units, name_units.len);
    if (unit_count <= 0) {
        return null;
    }
    var name_bytes: [256]u8 = undefined;
    const name_utf16: []const u16 = name_units[0..@intCast(unit_count)];
    const byte_count: usize = std.unicode.utf16LeToUtf8(&name_bytes, name_utf16) catch return null;
    if (byte_count > buffer.len) {
        return null;
    }
    @memcpy(buffer[0..byte_count], name_bytes[0..byte_count]);
    return buffer[0..byte_count];
}

// ---- Tests: a HID gamepad's reports, by made-up capabilities ----

/// The usages `first` to `last` of a page as `HidP_GetButtonCaps` gives them, their `DataIndex`es from `data_index` on.
/// Of a single usage Windows leaves the places of `UsageMax` and `DataIndexMax` zero.
fn madeButtons(
    page: u16,
    report: u8,
    first: u16,
    last: u16,
    data_index: u16,
) win32.HIDP_BUTTON_CAPS {
    var caps: win32.HIDP_BUTTON_CAPS = zeroes(win32.HIDP_BUTTON_CAPS);
    caps.UsagePage = page;
    caps.ReportID = report;
    caps.Range.UsageMin = first;
    caps.Range.DataIndexMin = data_index;
    if (last != first) {
        caps.IsRange = 1;
        caps.Range.UsageMax = last;
        caps.Range.DataIndexMax = data_index + (last - first);
    }
    return caps;
}

/// One value of `bit_count` bits that says `least` to `most`, as `HidP_GetValueCaps` gives it.
fn madeValue(
    page: u16,
    usage: u16,
    data_index: u16,
    bit_count: u16,
    least: i32,
    most: i32,
) win32.HIDP_VALUE_CAPS {
    var caps: win32.HIDP_VALUE_CAPS = zeroes(win32.HIDP_VALUE_CAPS);
    caps.UsagePage = page;
    caps.BitSize = bit_count;
    caps.ReportCount = 1;
    caps.LogicalMin = least;
    caps.LogicalMax = most;
    caps.Range.UsageMin = usage;
    caps.Range.DataIndexMin = data_index;
    return caps;
}

/// One entry of `HidP_GetData`'s answer: a button that is down, or a value's bits.
fn madeData(data_index: u16, bits: u32) win32.HIDP_DATA {
    return .{ .DataIndex = data_index, .Reserved = 0, .RawValue = bits };
}

const PartKind = @FieldType(HidReader.ReportPart, "stands_for");

fn expectPart(
    reader: *const HidReader,
    data_index: usize,
    kind: PartKind,
    number: u8,
) !void {
    try expectEqual(kind, reader.parts[data_index].stands_for);
    try expectEqual(number, reader.parts[data_index].number);
}

test "gamepads: made-up capabilities have the size of Windows' own" {
    // By `hidpi.h`. A struct of another size would pass every test below and misread a real gamepad.
    try expectEqual(@as(usize, 72), @sizeOf(win32.HIDP_BUTTON_CAPS));
    try expectEqual(@as(usize, 72), @sizeOf(win32.HIDP_VALUE_CAPS));
    try expectEqual(@as(usize, 8), @sizeOf(win32.HIDP_DATA));
}

test "gamepads: a HID gamepad's buttons are numbered as its capabilities list them" {
    var alias: win32.HIDP_BUTTON_CAPS = madeButtons(0x09, 1, 9, 9, 30);
    alias.IsAlias = 1;
    const buttons = [_]win32.HIDP_BUTTON_CAPS{
        madeButtons(0x09, 1, 1, 3, 10),
        // A maker's own page, and a second name for a button: neither counts.
        madeButtons(0xff00, 1, 1, 4, 20),
        alias,
        // One usage alone, of another page.
        madeButtons(0x0c, 1, 0x223, 0x223, 3),
        // Another report's go on where the first's ended.
        madeButtons(0x09, 2, 4, 5, 0),
    };
    var reader: HidReader = .{};
    reader.number(&buttons, &.{});
    try expectPart(&reader, 10, .button, 0);
    try expectPart(&reader, 11, .button, 1);
    try expectPart(&reader, 12, .button, 2);
    try expectPart(&reader, 3, .button, 3);
    try expectPart(&reader, 0, .button, 4);
    try expectPart(&reader, 1, .button, 5);
    try expectEqual(@as(u8, 1), reader.parts[3].report);
    try expectEqual(@as(u8, 2), reader.parts[1].report);
    for ([_]usize{ 2, 4, 13, 20, 23, 30 }) |untouched| {
        try expectPart(&reader, untouched, .nothing, 0);
    }
}

test "gamepads: a HID gamepad's axes are numbered in DirectInput's order, its hats as they come" {
    const values = [_]win32.HIDP_VALUE_CAPS{
        madeValue(0x01, 0x39, 0, 4, 0, 7), // a hat
        madeValue(0x01, 0x35, 1, 8, 0, 255), // Rz
        madeValue(0x01, 0x36, 2, 8, 0, 255), // a slider
        madeValue(0x01, 0x31, 3, 8, 0, 255), // Y
        madeValue(0xff00, 0x20, 4, 8, 0, 255), // the maker's own
        madeValue(0x01, 0x30, 5, 8, 0, 255), // X
        madeValue(0x01, 0x32, 6, 8, 0, 255), // Z
        madeValue(0x01, 0x39, 7, 4, 0, 7), // a second hat
    };
    var reader: HidReader = .{};
    reader.number(&.{}, &values);
    // There is no Rx and no Ry, so Rz is the fourth axis, not the sixth.
    try expectPart(&reader, 5, .axis, 0);
    try expectPart(&reader, 3, .axis, 1);
    try expectPart(&reader, 6, .axis, 2);
    try expectPart(&reader, 1, .axis, 3);
    try expectPart(&reader, 2, .axis, 4);
    try expectPart(&reader, 0, .hat, 0);
    try expectPart(&reader, 7, .hat, 1);
    try expectPart(&reader, 4, .nothing, 0);
}

test "gamepads: a run of values is numbered usage by usage, and a wheel's pedals have their places" {
    var run: win32.HIDP_VALUE_CAPS = madeValue(0x01, 0x30, 8, 8, 0, 255);
    run.IsRange = 1;
    run.Range.UsageMax = 0x35;
    run.Range.DataIndexMax = 13;
    var reader: HidReader = .{};
    reader.number(&.{}, &.{run});
    for (0..6) |offset| {
        try expectPart(&reader, 8 + offset, .axis, @intCast(offset));
    }

    const wheel = [_]win32.HIDP_VALUE_CAPS{
        madeValue(0x02, 0xbb, 0, 8, 0, 255), // throttle
        madeValue(0x02, 0xc5, 1, 8, 0, 255), // brake
        madeValue(0x02, 0xc4, 2, 8, 0, 255), // accelerator
        madeValue(0x02, 0xc8, 3, 16, 0, 65535), // steering
    };
    reader = .{};
    reader.number(&.{}, &wheel);
    try expectPart(&reader, 3, .axis, 0);
    try expectPart(&reader, 2, .axis, 1);
    try expectPart(&reader, 1, .axis, 2);
    try expectPart(&reader, 0, .axis, 3);
}

test "gamepads: what a HID gamepad has beyond the room for it is left out" {
    var values: [39]win32.HIDP_VALUE_CAPS = undefined;
    // 33 sliders where 32 axes have room, 5 hats where 4 have, and an X past the last part.
    for (values[0..33], 0..) |*value, index| {
        value.* = madeValue(0x01, 0x36, @intCast(200 + index), 8, 0, 255);
    }
    for (values[33..38], 0..) |*value, index| {
        value.* = madeValue(0x01, 0x39, @intCast(300 + index), 4, 0, 7);
    }
    values[38] = madeValue(0x01, 0x30, HidReader.most_parts, 8, 0, 255);
    const buttons = [_]win32.HIDP_BUTTON_CAPS{
        madeButtons(0x09, 0, 1, 130, 0),
        madeButtons(0x09, 0, 131, 131, 600),
    };
    var reader: HidReader = .{};
    reader.number(&buttons, &values);
    try expectPart(&reader, 127, .button, 127);
    try expectPart(&reader, 128, .nothing, 0);
    // X is first in DirectInput's order but has no part to be in, so it takes no number from the sliders.
    try expectPart(&reader, 200, .axis, 0);
    try expectPart(&reader, 231, .axis, 31);
    try expectPart(&reader, 232, .nothing, 0);
    try expectPart(&reader, 303, .hat, 3);
    try expectPart(&reader, 304, .nothing, 0);
}

test "gamepads: a run of all 65,536 usages is counted without overflow" {
    var every_value: win32.HIDP_VALUE_CAPS = madeValue(0xff00, 0, 0, 8, 0, 255);
    every_value.IsRange = 1;
    every_value.Range.UsageMax = 0xffff;
    every_value.Range.DataIndexMax = 0xffff;
    var reader: HidReader = .{};
    reader.number(&.{madeButtons(0x09, 0, 0, 0xffff, 0)}, &.{every_value});
    try expectPart(&reader, 0, .button, 0);
    try expectPart(&reader, 127, .button, 127);
}

test "gamepads: a report says which of its own buttons are down, and leaves those of other reports" {
    const buttons = [_]win32.HIDP_BUTTON_CAPS{ madeButtons(0x09, 1, 1, 3, 0), madeButtons(0x09, 2, 4, 5, 3) };
    var reader: HidReader = .{};
    reader.number(&buttons, &.{});
    const down: *const [128]bool = &reader.raw.buttons;

    reader.take(1, &.{ madeData(0, 1), madeData(2, 1) });
    try expectEqual([5]bool{ true, false, true, false, false }, down[0..5].*);
    reader.take(2, &.{madeData(4, 1)});
    try expectEqual([5]bool{ true, false, true, false, true }, down[0..5].*);
    reader.take(1, &.{madeData(1, 1)});
    try expectEqual([5]bool{ false, true, false, false, true }, down[0..5].*);
    reader.take(2, &.{});
    try expectEqual([5]bool{ false, true, false, false, false }, down[0..5].*);
}

test "gamepads: a report's bits become axes from -1 to 1" {
    const values = [_]win32.HIDP_VALUE_CAPS{
        madeValue(0x01, 0x30, 0, 8, 0, 255),
        madeValue(0x01, 0x31, 1, 8, -127, 127),
        madeValue(0x01, 0x32, 2, 10, -512, 511),
        // Both say their most as -1, and mean all their bits.
        madeValue(0x01, 0x33, 3, 8, 0, -1),
        madeValue(0x01, 0x34, 4, 16, 0, -1),
        madeValue(0x01, 0x35, 5, 16, -32768, 32767),
    };
    var reader: HidReader = .{};
    reader.number(&.{}, &values);
    const axes: *const [32]f32 = &reader.raw.axes;

    reader.take(0, &.{
        madeData(0, 0),
        madeData(1, 0x81), // -127 in 8 bits
        madeData(2, 0x200), // -512 in 10 bits
        madeData(3, 0),
        madeData(4, 0),
        madeData(5, 0x8000),
    });
    try expectEqual([6]f32{ -1, -1, -1, -1, -1, -1 }, axes[0..6].*);
    reader.take(0, &.{
        madeData(0, 255),
        madeData(1, 0x7f),
        madeData(2, 0x1ff),
        madeData(3, 255),
        madeData(4, 65535),
        madeData(5, 0x7fff),
    });
    try expectEqual([6]f32{ 1, 1, 1, 1, 1, 1 }, axes[0..6].*);

    // 51 is a fifth of 255; 0xc0 is -64, which is 63 of the 254 steps up from -127.
    reader.take(0, &.{ madeData(0, 51), madeData(1, 0xc0) });
    try expectApproxEqAbs(@as(f32, -0.6), axes[0], 1e-6);
    try expectApproxEqAbs(@as(f32, -0.503937), axes[1], 1e-6);
    // An axis that a report is silent about stays where it was, and one past its most stops there.
    try expectEqual(@as(f32, 1), axes[2]);
    reader.take(0, &.{madeData(0, 300)});
    try expectEqual(@as(f32, 1), axes[0]);
}

test "gamepads: a report's hats become directions, clockwise from up" {
    const values = [_]win32.HIDP_VALUE_CAPS{
        madeValue(0x01, 0x39, 0, 4, 0, 7), // eight ways, from 0
        madeValue(0x01, 0x39, 1, 4, 1, 4), // four ways, from 1
    };
    var reader: HidReader = .{};
    reader.number(&.{}, &values);
    const up: u8 = gamepads_file.hat_up;
    const right: u8 = gamepads_file.hat_right;
    const down: u8 = gamepads_file.hat_down;
    const left: u8 = gamepads_file.hat_left;

    const eight_ways = [_]u8{ up, up | right, right, right | down, down, down | left, left, left | up };
    for (eight_ways, 0..) |directions, position| {
        reader.take(0, &.{madeData(0, @intCast(position))});
        try expectEqual(directions, reader.raw.hats[0]);
    }
    const four_ways = [_]u8{ up, right, down, left };
    for (four_ways, 1..) |directions, position| {
        reader.take(0, &.{madeData(1, @intCast(position))});
        try expectEqual(directions, reader.raw.hats[1]);
    }
    // At rest a hat says a number that is none of its positions.
    for ([_]u32{ 0, 5, 15 }) |at_rest| {
        reader.take(0, &.{madeData(1, 4)});
        reader.take(0, &.{madeData(1, at_rest)});
        try expectEqual(@as(u8, 0), reader.raw.hats[1]);
    }
    reader.take(0, &.{madeData(0, 8)});
    try expectEqual(@as(u8, 0), reader.raw.hats[0]);
}

test "gamepads: what a report says of no known part changes nothing" {
    var reader: HidReader = .{};
    reader.number(&.{madeButtons(0x09, 0, 1, 1, 0)}, &.{madeValue(0x01, 0x30, 1, 8, 0, 255)});
    reader.take(0, &.{ madeData(0, 1), madeData(1, 255) });
    const before: gamepads_file.RawPad = reader.raw;
    // A part that stands for nothing, the first past the last, and the farthest there can be.
    reader.take(0, &.{ madeData(0, 1), madeData(1, 255), madeData(7, 1) });
    reader.take(0, &.{ madeData(0, 1), madeData(HidReader.most_parts, 1), madeData(0xffff, 1) });
    try expectEqual(before, reader.raw);
}
