//! THE LINUX SOUND LAYER (ALSA) - libasound loaded at run time, declared by hand (`linux_port_plan.md`, stage L6).
//! lint:off screaming-const: ALSA's own constants (`SND_PCM_STREAM_PLAYBACK`, `SND_PCM_FORMAT_FLOAT_LE`), exactly as
//! `<alsa/asoundlib.h>` names them.
//!
//! No ALSA development headers are required at build time: `load` opens `libasound.so.2` with `dlopen` and resolves
//! the small PCM playback surface by name. On a headless container or machine without ALSA, `load` returns
//! `error.LibraryMissing` and `platform/linux.zig` falls back to draining the mixer at real time with silence.

const std = @import("std");
const zm = @import("zm");
const _f64 = zm._f64;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

/// Opaque ALSA PCM handle (`snd_pcm_t`).
pub const Pcm = opaque {};

/// Frame counts in `<alsa/pcm.h>` (`snd_pcm_uframes_t` / `snd_pcm_sframes_t`).
pub const Uframes = c_ulong;
pub const Sframes = c_long;

// Playback constants from `<alsa/pcm.h>`.
pub const SND_PCM_STREAM_PLAYBACK: c_int = 0;
pub const SND_PCM_NONBLOCK: c_int = 1;
pub const SND_PCM_ACCESS_RW_INTERLEAVED: c_int = 3;
pub const SND_PCM_FORMAT_FLOAT_LE: c_int = 14;
pub const SND_PCM_STATE_PREPARED: c_int = 2;
pub const SND_PCM_STATE_RUNNING: c_int = 3; // lint:off dead-code: ALSA <alsa/pcm.h> state constant

/// `-EAGAIN` on Linux (non-blocking write when the ring buffer is momentarily full).
pub const err_again: c_int = -11;

/// libasound's playback functions, resolved at run time by their exact C symbol names.
pub const Asound = struct {
    snd_pcm_open: *const fn (
        pcmp: *?*Pcm,
        name: [*:0]const u8,
        stream: c_int,
        mode: c_int,
    ) callconv(.c) c_int,
    snd_pcm_close: *const fn (pcm: *Pcm) callconv(.c) c_int,
    snd_pcm_set_params: *const fn (
        pcm: *Pcm,
        format: c_int,
        access: c_int,
        channels: c_uint,
        rate: c_uint,
        soft_resample: c_int,
        latency: c_uint,
    ) callconv(.c) c_int,
    snd_pcm_get_params: *const fn (
        pcm: *Pcm,
        buffer_size: *Uframes,
        period_size: *Uframes,
    ) callconv(.c) c_int,
    snd_pcm_wait: *const fn (pcm: *Pcm, timeout_ms: c_int) callconv(.c) c_int,
    snd_pcm_avail_update: *const fn (pcm: *Pcm) callconv(.c) Sframes,
    snd_pcm_delay: *const fn (pcm: *Pcm, delayp: *Sframes) callconv(.c) c_int,
    snd_pcm_writei: *const fn (
        pcm: *Pcm,
        buffer: *const anyopaque,
        size: Uframes,
    ) callconv(.c) Sframes,
    snd_pcm_recover: *const fn (
        pcm: *Pcm,
        err: c_int,
        silent: c_int,
    ) callconv(.c) c_int,
    snd_pcm_start: *const fn (pcm: *Pcm) callconv(.c) c_int,
    snd_pcm_state: *const fn (pcm: *Pcm) callconv(.c) c_int,
    snd_pcm_drop: *const fn (pcm: *Pcm) callconv(.c) c_int,
    snd_strerror: *const fn (errnum: c_int) callconv(.c) [*:0]const u8,
    snd_lib_error_set_handler: *const fn (handler: ?*const anyopaque) callconv(.c) c_int,
};

pub const LoadError = error{
    LibraryMissing,
    SymbolMissing,
};

const library_names = [_][:0]const u8{ "libasound.so.2", "libasound.so" };

/// Opens `libasound.so.2` (or `libasound.so`) via `dlopen` and populates an `Asound` dispatch table.
pub fn load() LoadError!Asound {
    const handle: *anyopaque = for (library_names) |name| {
        if (std.c.dlopen(name, .{ .LAZY = true })) |opened| {
            break opened;
        }
    } else return LoadError.LibraryMissing;

    var table: Asound = undefined;
    const fields: std.lang.Type.Struct = @typeInfo(Asound).@"struct";
    inline for (fields.field_names, fields.field_types) |field_name, FieldType| {
        const symbol: *anyopaque = std.c.dlsym(handle, field_name) orelse {
            return LoadError.SymbolMissing;
        };
        @field(table, field_name) = @as(FieldType, @ptrCast(@alignCast(symbol)));
    }
    return table;
}

/// No-op ALSA error callback installed via `snd_lib_error_set_handler` so missing devices do not spam stderr.
pub fn silentErrorHandler(
    file: ?[*:0]const u8,
    line: c_int,
    function: ?[*:0]const u8,
    err: c_int,
    fmt: ?[*:0]const u8,
) callconv(.c) void {
    _ = file;
    _ = line;
    _ = function;
    _ = err;
    _ = fmt;
}

/// Convert a queued frame count into milliseconds at `sample_rate` Hz (0 when rate is 0).
pub fn framesToMilliseconds(frames: u64, sample_rate: u32) f64 {
    if (sample_rate == 0) {
        return 0;
    }
    const frames_f: f64 = _f64(frames);
    const rate_f: f64 = _f64(sample_rate);
    return (frames_f * 1000.0) / rate_f;
}

/// Clamp the number of queued frames ahead of the next write given `buffer_frames` and available `room_frames`.
pub fn queuedFramesAhead(buffer_frames: u64, room_frames: u64) u64 {
    return if (buffer_frames > room_frames) buffer_frames - room_frames else 0;
}

test "alsa: framesToMilliseconds and queuedFramesAhead compute exact audio latency" {
    try expectEqual(@as(f64, 20.0), framesToMilliseconds(960, 48_000));
    try expectEqual(@as(f64, 0.0), framesToMilliseconds(960, 0));
    try expectEqual(@as(u64, 480), queuedFramesAhead(960, 480));
    try expectEqual(@as(u64, 0), queuedFramesAhead(480, 960));
    try expect(framesToMilliseconds(256, 44_100) > 5.8 and framesToMilliseconds(256, 44_100) < 5.81);
}
