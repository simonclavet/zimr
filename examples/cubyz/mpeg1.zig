//! Pure-Zig ISO/IEC 11172-2 MPEG-1 Video elementary stream decoder and `.zvid` container demuxer
//! (`examples/cubyz/mpeg1.zig`).
//!
//! Decodes MPEG-1 I, P, and B pictures into planar 4:2:0 Y / Cb / Cr `u8` planes ready for direct upload into
//! `r8_unorm` textures (`video_yuv_fs.zig`) on both WebGPU and Vulkan with zero C/C++ dependencies.
//!
//! Container format (`.zvid`, little-endian):
//!   [0..4]   magic = "ZVID"
//!   [4..8]   version = 1 (u32)
//!   [8..10]  width (u16)
//!   [10..12] height (u16)
//!   [12..16] fps_num (u32)
//!   [16..20] fps_den (u32)
//!   [20..24] video_len (u32) -- MPEG-1 video elementary stream (`.m1v`, starts with `00 00 01 B3`)
//!   [24..28] audio_len (u32) -- Ogg Vorbis stream (`.ogg`, 0 for silent clips)
//!   [28..]   video_bytes[0..video_len] followed by audio_bytes[0..audio_len]
//!
//! `demuxZvid` also accepts a raw MPEG-1 `.m1v` elementary stream directly (yielding empty `audio_bytes`).
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");

const Allocator = std.mem.Allocator;
const readInt = std.mem.readInt;
const writeInt = std.mem.writeInt;
const _f32 = zm._f32;
const _i32 = zm._i32;
const _f64 = zm._f64;
const _u8 = zm._u8;
const _usize = zm._usize;
const clamp = zm.clamp;
const pi = zm.pi;

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;
const ArrayList = std.ArrayList;
const eql = std.mem.eql;

pub const zvid_magic: [4]u8 = .{ 'Z', 'V', 'I', 'D' };
pub const zvid_version: u32 = 1;
pub const zvid_header_bytes: usize = 28;

pub const ZvidStreams = struct {
    video_bytes: []const u8,
    audio_bytes: []const u8,
    header_fps: f32,
};

/// Parse a `.zvid` container or pass through a raw MPEG-1 video elementary stream (`00 00 01 B3`).
pub fn demuxZvid(raw: []const u8) error{InvalidFormat}!ZvidStreams {
    if (raw.len >= zvid_header_bytes and eql(u8, raw[0..4], &zvid_magic)) {
        const version: u32 = readInt(u32, raw[4..8], .little);
        if (version != zvid_version) {
            return error.InvalidFormat;
        }
        const fps_num: u32 = readInt(u32, raw[12..16], .little);
        const fps_den: u32 = readInt(u32, raw[16..20], .little);
        const video_len: usize = readInt(u32, raw[20..24], .little);
        const audio_len: usize = readInt(u32, raw[24..28], .little);
        if (zvid_header_bytes + video_len + audio_len > raw.len) {
            return error.InvalidFormat;
        }
        const fps: f32 = if (fps_num > 0 and fps_den > 0) _f32(fps_num) / _f32(fps_den) else 24.0;
        return .{
            .video_bytes = raw[zvid_header_bytes .. zvid_header_bytes + video_len],
            .audio_bytes = raw[zvid_header_bytes + video_len .. zvid_header_bytes + video_len + audio_len],
            .header_fps = fps,
        };
    }
    if (raw.len >= 4 and raw[0] == 0x00 and raw[1] == 0x00 and raw[2] == 0x01 and raw[3] == 0xB3) {
        return .{ .video_bytes = raw, .audio_bytes = &.{}, .header_fps = 24.0 };
    }
    return error.InvalidFormat;
}

/// Pack MPEG-1 elementary video bytes and optional Ogg Vorbis audio bytes into a `.zvid` blob.
pub fn packZvid(
    allocator: Allocator,
    width: u16,
    height: u16,
    fps_num: u32,
    fps_den: u32,
    video_bytes: []const u8,
    audio_bytes: []const u8,
) Allocator.Error![]u8 {
    const out: []u8 = try allocator.alloc(u8, zvid_header_bytes + video_bytes.len + audio_bytes.len);
    @memcpy(out[0..4], &zvid_magic);
    writeInt(u32, out[4..8], zvid_version, .little);
    writeInt(u16, out[8..10], width, .little);
    writeInt(u16, out[10..12], height, .little);
    writeInt(u32, out[12..16], fps_num, .little);
    writeInt(u32, out[16..20], fps_den, .little);
    writeInt(u32, out[20..24], @intCast(video_bytes.len), .little);
    writeInt(u32, out[24..28], @intCast(audio_bytes.len), .little);
    @memcpy(out[zvid_header_bytes .. zvid_header_bytes + video_bytes.len], video_bytes);
    @memcpy(out[zvid_header_bytes + video_bytes.len ..], audio_bytes);
    return out;
}

/// Decoded planar YCbCr 4:2:0 frame view (backed by `VideoDecoder` buffers; valid until next `decodeNextFrame`).
pub const Frame = struct {
    width: u32,
    height: u32,
    luma_width: u32,
    luma_height: u32,
    chroma_width: u32,
    chroma_height: u32,
    y: []const u8,
    cb: []const u8,
    cr: []const u8,
    time_sec: f64,
};

const PlaneBuf = struct {
    y: []u8 = &.{},
    cb: []u8 = &.{},
    cr: []u8 = &.{},

    fn alloc(
        allocator: Allocator,
        luma_w: usize,
        luma_h: usize,
    ) Allocator.Error!PlaneBuf {
        const y_len: usize = luma_w * luma_h;
        const c_len: usize = (luma_w / 2) * (luma_h / 2);
        const y_buf: []u8 = try allocator.alloc(u8, y_len);
        errdefer allocator.free(y_buf);
        const cb_buf: []u8 = try allocator.alloc(u8, c_len);
        errdefer allocator.free(cb_buf);
        const cr_buf: []u8 = try allocator.alloc(u8, c_len);
        @memset(y_buf, 16);
        @memset(cb_buf, 128);
        @memset(cr_buf, 128);
        return .{ .y = y_buf, .cb = cb_buf, .cr = cr_buf };
    }

    fn deinit(self: *PlaneBuf, allocator: Allocator) void {
        if (self.y.len > 0) {
            allocator.free(self.y);
        }
        if (self.cb.len > 0) {
            allocator.free(self.cb);
        }
        if (self.cr.len > 0) {
            allocator.free(self.cr);
        }
        self.* = .{};
    }
};

const BitReader = struct {
    data: []const u8,
    bit_pos: usize = 0,

    fn remainingBits(self: *const BitReader) usize {
        const total: usize = self.data.len * 8;
        return if (self.bit_pos >= total) 0 else total - self.bit_pos;
    }

    fn peekBits(self: *const BitReader, count: u6) u32 {
        if (count == 0) {
            return 0;
        }
        var acc: u32 = 0;
        var pos: usize = self.bit_pos;
        var i: u6 = 0;
        while (i < count) : (i += 1) {
            acc <<= 1;
            const byte_idx: usize = pos >> 3;
            if (byte_idx < self.data.len) {
                const shift: u3 = @intCast(7 - (pos & 7));
                acc |= (self.data[byte_idx] >> shift) & 1;
            }
            pos += 1;
        }
        return acc;
    }

    fn skipBits(self: *BitReader, count: usize) void {
        self.bit_pos = @min(self.data.len * 8, self.bit_pos + count);
    }

    fn readBits(self: *BitReader, count: u6) u32 {
        const val: u32 = self.peekBits(count);
        self.skipBits(count);
        return val;
    }

    fn alignToByte(self: *BitReader) void {
        const rem: usize = self.bit_pos & 7;
        if (rem != 0) {
            self.skipBits(8 - rem);
        }
    }

    /// Scan forward to the next MPEG-1 start code (`0x00 0x00 0x01 <code>`) and return `code`.
    fn nextStartCode(self: *BitReader) ?u8 {
        self.alignToByte();
        var byte_pos: usize = self.bit_pos >> 3;
        while (byte_pos + 3 < self.data.len) : (byte_pos += 1) {
            if (self.data[byte_pos] == 0x00 and
                self.data[byte_pos + 1] == 0x00 and
                self.data[byte_pos + 2] == 0x01)
            {
                const code: u8 = self.data[byte_pos + 3];
                self.bit_pos = (byte_pos + 4) * 8;
                return code;
            }
        }
        self.bit_pos = self.data.len * 8;
        return null;
    }

    /// Check if the next 24 bits (byte-aligned) are a start-code prefix `00 00 01` without consuming them.
    fn atStartCode(self: *const BitReader) bool {
        if (self.remainingBits() < 24) {
            return true;
        }
        return self.peekBits(24) == 0x000001;
    }
};

const VlcEntry = struct {
    bits: u16,
    len: u5,
    value: i16,
};

fn decodeVlc(reader: *BitReader, table: []const VlcEntry) ?i16 {
    const window: u32 = reader.peekBits(17);
    for (table) |entry| {
        const shift: u5 = @intCast(17 - @as(u6, entry.len));
        if ((window >> shift) == entry.bits) {
            reader.skipBits(entry.len);
            return entry.value;
        }
    }
    return null;
}

const frame_rates = [_]f32{
    24.0,
    23.976,
    24.0,
    25.0,
    29.97,
    30.0,
    50.0,
    59.94,
    60.0,
};

const zig_zag = [64]u8{
    0,  1,  8,  16, 9,  2,  3,  10,
    17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
};

const default_intra_quant = [64]u8{
    8,  16, 19, 22, 26, 27, 29, 34,
    16, 16, 22, 24, 27, 29, 34, 37,
    19, 22, 26, 27, 29, 34, 34, 38,
    22, 22, 26, 27, 29, 34, 37, 40,
    22, 26, 27, 29, 32, 35, 40, 48,
    26, 27, 29, 32, 35, 40, 48, 58,
    26, 27, 29, 34, 38, 46, 56, 69,
    27, 29, 35, 38, 46, 56, 69, 83,
};

const default_non_intra_quant = [64]u8{
    16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16,
};

// ISO/IEC 11172-2 Table B-1: macroblock_address_increment (34 = stuffing, 35 = escape +33).
const vlc_mb_addr_inc = [_]VlcEntry{
    .{ .bits = 0b1, .len = 1, .value = 1 },
    .{ .bits = 0b011, .len = 3, .value = 2 },
    .{ .bits = 0b010, .len = 3, .value = 3 },
    .{ .bits = 0b0011, .len = 4, .value = 4 },
    .{ .bits = 0b0010, .len = 4, .value = 5 },
    .{ .bits = 0b00011, .len = 5, .value = 6 },
    .{ .bits = 0b00010, .len = 5, .value = 7 },
    .{ .bits = 0b0000111, .len = 7, .value = 8 },
    .{ .bits = 0b0000110, .len = 7, .value = 9 },
    .{ .bits = 0b00001011, .len = 8, .value = 10 },
    .{ .bits = 0b00001010, .len = 8, .value = 11 },
    .{ .bits = 0b00001001, .len = 8, .value = 12 },
    .{ .bits = 0b00001000, .len = 8, .value = 13 },
    .{ .bits = 0b00000111, .len = 8, .value = 14 },
    .{ .bits = 0b00000110, .len = 8, .value = 15 },
    .{ .bits = 0b0000010111, .len = 10, .value = 16 },
    .{ .bits = 0b0000010110, .len = 10, .value = 17 },
    .{ .bits = 0b0000010101, .len = 10, .value = 18 },
    .{ .bits = 0b0000010100, .len = 10, .value = 19 },
    .{ .bits = 0b0000010011, .len = 10, .value = 20 },
    .{ .bits = 0b0000010010, .len = 10, .value = 21 },
    .{ .bits = 0b00000100011, .len = 11, .value = 22 },
    .{ .bits = 0b00000100010, .len = 11, .value = 23 },
    .{ .bits = 0b00000100001, .len = 11, .value = 24 },
    .{ .bits = 0b00000100000, .len = 11, .value = 25 },
    .{ .bits = 0b00000011111, .len = 11, .value = 26 },
    .{ .bits = 0b00000011110, .len = 11, .value = 27 },
    .{ .bits = 0b00000011101, .len = 11, .value = 28 },
    .{ .bits = 0b00000011100, .len = 11, .value = 29 },
    .{ .bits = 0b00000011011, .len = 11, .value = 30 },
    .{ .bits = 0b00000011010, .len = 11, .value = 31 },
    .{ .bits = 0b00000011001, .len = 11, .value = 32 },
    .{ .bits = 0b00000011000, .len = 11, .value = 33 },
    .{ .bits = 0b00000001111, .len = 11, .value = 34 },
    .{ .bits = 0b00000001000, .len = 11, .value = 35 },
};

// Macroblock type flag bits: bit4=quant, bit3=motion_fwd, bit2=motion_bwd, bit1=pattern, bit0=intra.
const mb_flag_intra: u8 = 1 << 0;
const mb_flag_pattern: u8 = 1 << 1;
const mb_flag_bwd: u8 = 1 << 2;
const mb_flag_fwd: u8 = 1 << 3;
const mb_flag_quant: u8 = 1 << 4;

const vlc_mb_type_i = [_]VlcEntry{
    .{ .bits = 0b1, .len = 1, .value = mb_flag_intra },
    .{ .bits = 0b01, .len = 2, .value = mb_flag_intra | mb_flag_quant },
};

const vlc_mb_type_p = [_]VlcEntry{
    .{ .bits = 0b1, .len = 1, .value = mb_flag_fwd | mb_flag_pattern },
    .{ .bits = 0b01, .len = 2, .value = mb_flag_pattern },
    .{ .bits = 0b001, .len = 3, .value = mb_flag_fwd },
    .{ .bits = 0b00011, .len = 5, .value = mb_flag_intra },
    .{ .bits = 0b00010, .len = 5, .value = mb_flag_fwd | mb_flag_pattern | mb_flag_quant },
    .{ .bits = 0b00001, .len = 5, .value = mb_flag_pattern | mb_flag_quant },
    .{ .bits = 0b000001, .len = 6, .value = mb_flag_intra | mb_flag_quant },
};

const vlc_mb_type_b = [_]VlcEntry{
    .{ .bits = 0b10, .len = 2, .value = mb_flag_fwd | mb_flag_bwd },
    .{ .bits = 0b11, .len = 2, .value = mb_flag_fwd | mb_flag_bwd | mb_flag_pattern },
    .{ .bits = 0b010, .len = 3, .value = mb_flag_bwd },
    .{ .bits = 0b011, .len = 3, .value = mb_flag_bwd | mb_flag_pattern },
    .{ .bits = 0b0010, .len = 4, .value = mb_flag_fwd },
    .{ .bits = 0b0011, .len = 4, .value = mb_flag_fwd | mb_flag_pattern },
    .{ .bits = 0b00011, .len = 5, .value = mb_flag_intra },
    .{ .bits = 0b00010, .len = 5, .value = mb_flag_fwd | mb_flag_bwd | mb_flag_pattern | mb_flag_quant },
    .{ .bits = 0b000011, .len = 6, .value = mb_flag_fwd | mb_flag_pattern | mb_flag_quant },
    .{ .bits = 0b000010, .len = 6, .value = mb_flag_bwd | mb_flag_pattern | mb_flag_quant },
    .{ .bits = 0b000001, .len = 6, .value = mb_flag_intra | mb_flag_quant },
};

// ISO/IEC 11172-2 Table B-4: motion_code (-16..+16).
const vlc_motion_code = [_]VlcEntry{
    .{ .bits = 0b1, .len = 1, .value = 0 },
    .{ .bits = 0b010, .len = 3, .value = 1 },
    .{ .bits = 0b011, .len = 3, .value = -1 },
    .{ .bits = 0b0010, .len = 4, .value = 2 },
    .{ .bits = 0b0011, .len = 4, .value = -2 },
    .{ .bits = 0b00010, .len = 5, .value = 3 },
    .{ .bits = 0b00011, .len = 5, .value = -3 },
    .{ .bits = 0b0000110, .len = 7, .value = 4 },
    .{ .bits = 0b0000111, .len = 7, .value = -4 },
    .{ .bits = 0b00001010, .len = 8, .value = 5 },
    .{ .bits = 0b00001011, .len = 8, .value = -5 },
    .{ .bits = 0b00001000, .len = 8, .value = 6 },
    .{ .bits = 0b00001001, .len = 8, .value = -6 },
    .{ .bits = 0b00000110, .len = 8, .value = 7 },
    .{ .bits = 0b00000111, .len = 8, .value = -7 },
    .{ .bits = 0b0000010110, .len = 10, .value = 8 },
    .{ .bits = 0b0000010111, .len = 10, .value = -8 },
    .{ .bits = 0b0000010100, .len = 10, .value = 9 },
    .{ .bits = 0b0000010101, .len = 10, .value = -9 },
    .{ .bits = 0b0000010010, .len = 10, .value = 10 },
    .{ .bits = 0b0000010011, .len = 10, .value = -10 },
    .{ .bits = 0b00000100010, .len = 11, .value = 11 },
    .{ .bits = 0b00000100011, .len = 11, .value = -11 },
    .{ .bits = 0b00000100000, .len = 11, .value = 12 },
    .{ .bits = 0b00000100001, .len = 11, .value = -12 },
    .{ .bits = 0b00000011110, .len = 11, .value = 13 },
    .{ .bits = 0b00000011111, .len = 11, .value = -13 },
    .{ .bits = 0b00000011100, .len = 11, .value = 14 },
    .{ .bits = 0b00000011101, .len = 11, .value = -14 },
    .{ .bits = 0b00000011010, .len = 11, .value = 15 },
    .{ .bits = 0b00000011011, .len = 11, .value = -15 },
    .{ .bits = 0b00000011000, .len = 11, .value = 16 },
    .{ .bits = 0b00000011001, .len = 11, .value = -16 },
};

// ISO/IEC 11172-2 Table B-9: coded_block_pattern (1..63).
const vlc_cbp = [_]VlcEntry{
    .{ .bits = 0b111, .len = 3, .value = 60 },
    .{ .bits = 0b1101, .len = 4, .value = 4 },
    .{ .bits = 0b1100, .len = 4, .value = 8 },
    .{ .bits = 0b1011, .len = 4, .value = 16 },
    .{ .bits = 0b1010, .len = 4, .value = 32 },
    .{ .bits = 0b10011, .len = 5, .value = 12 },
    .{ .bits = 0b10010, .len = 5, .value = 48 },
    .{ .bits = 0b10001, .len = 5, .value = 20 },
    .{ .bits = 0b10000, .len = 5, .value = 40 },
    .{ .bits = 0b01111, .len = 5, .value = 28 },
    .{ .bits = 0b01110, .len = 5, .value = 44 },
    .{ .bits = 0b01101, .len = 5, .value = 52 },
    .{ .bits = 0b01100, .len = 5, .value = 56 },
    .{ .bits = 0b01011, .len = 5, .value = 1 },
    .{ .bits = 0b01010, .len = 5, .value = 61 },
    .{ .bits = 0b01001, .len = 5, .value = 2 },
    .{ .bits = 0b01000, .len = 5, .value = 62 },
    .{ .bits = 0b001111, .len = 6, .value = 24 },
    .{ .bits = 0b001110, .len = 6, .value = 36 },
    .{ .bits = 0b001101, .len = 6, .value = 3 },
    .{ .bits = 0b001100, .len = 6, .value = 63 },
    .{ .bits = 0b0010111, .len = 7, .value = 5 },
    .{ .bits = 0b0010110, .len = 7, .value = 9 },
    .{ .bits = 0b0010101, .len = 7, .value = 17 },
    .{ .bits = 0b0010100, .len = 7, .value = 33 },
    .{ .bits = 0b0010011, .len = 7, .value = 6 },
    .{ .bits = 0b0010010, .len = 7, .value = 10 },
    .{ .bits = 0b0010001, .len = 7, .value = 18 },
    .{ .bits = 0b0010000, .len = 7, .value = 34 },
    .{ .bits = 0b00011111, .len = 8, .value = 7 },
    .{ .bits = 0b00011110, .len = 8, .value = 11 },
    .{ .bits = 0b00011101, .len = 8, .value = 19 },
    .{ .bits = 0b00011100, .len = 8, .value = 35 },
    .{ .bits = 0b00011011, .len = 8, .value = 13 },
    .{ .bits = 0b00011010, .len = 8, .value = 49 },
    .{ .bits = 0b00011001, .len = 8, .value = 21 },
    .{ .bits = 0b00011000, .len = 8, .value = 41 },
    .{ .bits = 0b00010111, .len = 8, .value = 14 },
    .{ .bits = 0b00010110, .len = 8, .value = 50 },
    .{ .bits = 0b00010101, .len = 8, .value = 22 },
    .{ .bits = 0b00010100, .len = 8, .value = 42 },
    .{ .bits = 0b00010011, .len = 8, .value = 15 },
    .{ .bits = 0b00010010, .len = 8, .value = 51 },
    .{ .bits = 0b00010001, .len = 8, .value = 23 },
    .{ .bits = 0b00010000, .len = 8, .value = 43 },
    .{ .bits = 0b00001111, .len = 8, .value = 25 },
    .{ .bits = 0b00001110, .len = 8, .value = 37 },
    .{ .bits = 0b00001101, .len = 8, .value = 26 },
    .{ .bits = 0b00001100, .len = 8, .value = 38 },
    .{ .bits = 0b00001011, .len = 8, .value = 29 },
    .{ .bits = 0b00001010, .len = 8, .value = 45 },
    .{ .bits = 0b00001001, .len = 8, .value = 53 },
    .{ .bits = 0b00001000, .len = 8, .value = 57 },
    .{ .bits = 0b00000111, .len = 8, .value = 30 },
    .{ .bits = 0b00000110, .len = 8, .value = 46 },
    .{ .bits = 0b00000101, .len = 8, .value = 54 },
    .{ .bits = 0b00000100, .len = 8, .value = 58 },
    .{ .bits = 0b000000111, .len = 9, .value = 31 },
    .{ .bits = 0b000000110, .len = 9, .value = 47 },
    .{ .bits = 0b000000101, .len = 9, .value = 55 },
    .{ .bits = 0b000000100, .len = 9, .value = 59 },
    .{ .bits = 0b000000011, .len = 9, .value = 27 },
    .{ .bits = 0b000000010, .len = 9, .value = 39 },
};

// ISO/IEC 11172-2 Table B-12 & B-13: intra DC differential size.
const vlc_dc_lum = [_]VlcEntry{
    .{ .bits = 0b100, .len = 3, .value = 0 },
    .{ .bits = 0b00, .len = 2, .value = 1 },
    .{ .bits = 0b01, .len = 2, .value = 2 },
    .{ .bits = 0b101, .len = 3, .value = 3 },
    .{ .bits = 0b110, .len = 3, .value = 4 },
    .{ .bits = 0b1110, .len = 4, .value = 5 },
    .{ .bits = 0b11110, .len = 5, .value = 6 },
    .{ .bits = 0b111110, .len = 6, .value = 7 },
    .{ .bits = 0b1111110, .len = 7, .value = 8 },
};

const vlc_dc_chr = [_]VlcEntry{
    .{ .bits = 0b00, .len = 2, .value = 0 },
    .{ .bits = 0b01, .len = 2, .value = 1 },
    .{ .bits = 0b10, .len = 2, .value = 2 },
    .{ .bits = 0b110, .len = 3, .value = 3 },
    .{ .bits = 0b1110, .len = 4, .value = 4 },
    .{ .bits = 0b11110, .len = 5, .value = 5 },
    .{ .bits = 0b111110, .len = 6, .value = 6 },
    .{ .bits = 0b1111110, .len = 7, .value = 7 },
    .{ .bits = 0b11111110, .len = 8, .value = 8 },
};

// Packed run/level entry for ISO/IEC 11172-2 Table B-14 (sign bit immediately follows each code).
const RunLevelVlc = struct {
    bits: u16,
    len: u5,
    run: u8,
    level: u8,
};

const vlc_dct_coeff = [_]RunLevelVlc{
    .{ .bits = 0b11, .len = 2, .run = 0, .level = 1 },
    .{ .bits = 0b011, .len = 3, .run = 1, .level = 1 },
    .{ .bits = 0b0100, .len = 4, .run = 0, .level = 2 },
    .{ .bits = 0b0101, .len = 4, .run = 2, .level = 1 },
    .{ .bits = 0b00101, .len = 5, .run = 0, .level = 3 },
    .{ .bits = 0b00111, .len = 5, .run = 3, .level = 1 },
    .{ .bits = 0b00110, .len = 5, .run = 4, .level = 1 },
    .{ .bits = 0b000110, .len = 6, .run = 1, .level = 2 },
    .{ .bits = 0b000111, .len = 6, .run = 5, .level = 1 },
    .{ .bits = 0b000101, .len = 6, .run = 6, .level = 1 },
    .{ .bits = 0b000100, .len = 6, .run = 7, .level = 1 },
    .{ .bits = 0b0000110, .len = 7, .run = 0, .level = 4 },
    .{ .bits = 0b0000100, .len = 7, .run = 2, .level = 2 },
    .{ .bits = 0b0000111, .len = 7, .run = 8, .level = 1 },
    .{ .bits = 0b0000101, .len = 7, .run = 9, .level = 1 },
    .{ .bits = 0b00100110, .len = 8, .run = 0, .level = 5 },
    .{ .bits = 0b00100001, .len = 8, .run = 0, .level = 6 },
    .{ .bits = 0b00100101, .len = 8, .run = 1, .level = 3 },
    .{ .bits = 0b00100100, .len = 8, .run = 3, .level = 2 },
    .{ .bits = 0b00100111, .len = 8, .run = 10, .level = 1 },
    .{ .bits = 0b00100011, .len = 8, .run = 11, .level = 1 },
    .{ .bits = 0b00100010, .len = 8, .run = 12, .level = 1 },
    .{ .bits = 0b00100000, .len = 8, .run = 13, .level = 1 },
    .{ .bits = 0b0000001010, .len = 10, .run = 0, .level = 7 },
    .{ .bits = 0b0000001100, .len = 10, .run = 1, .level = 4 },
    .{ .bits = 0b0000001011, .len = 10, .run = 2, .level = 3 },
    .{ .bits = 0b0000001111, .len = 10, .run = 4, .level = 2 },
    .{ .bits = 0b0000001001, .len = 10, .run = 5, .level = 2 },
    .{ .bits = 0b0000001110, .len = 10, .run = 14, .level = 1 },
    .{ .bits = 0b0000001101, .len = 10, .run = 15, .level = 1 },
    .{ .bits = 0b0000001000, .len = 10, .run = 16, .level = 1 },
    .{ .bits = 0b000000011101, .len = 12, .run = 0, .level = 8 },
    .{ .bits = 0b000000011000, .len = 12, .run = 0, .level = 9 },
    .{ .bits = 0b000000010011, .len = 12, .run = 0, .level = 10 },
    .{ .bits = 0b000000010000, .len = 12, .run = 0, .level = 11 },
    .{ .bits = 0b000000011011, .len = 12, .run = 1, .level = 5 },
    .{ .bits = 0b000000010100, .len = 12, .run = 2, .level = 4 },
    .{ .bits = 0b000000011100, .len = 12, .run = 3, .level = 3 },
    .{ .bits = 0b000000010010, .len = 12, .run = 4, .level = 3 },
    .{ .bits = 0b000000011110, .len = 12, .run = 6, .level = 2 },
    .{ .bits = 0b000000010101, .len = 12, .run = 7, .level = 2 },
    .{ .bits = 0b000000010001, .len = 12, .run = 8, .level = 2 },
    .{ .bits = 0b000000011111, .len = 12, .run = 17, .level = 1 },
    .{ .bits = 0b000000011010, .len = 12, .run = 18, .level = 1 },
    .{ .bits = 0b000000011001, .len = 12, .run = 19, .level = 1 },
    .{ .bits = 0b000000010111, .len = 12, .run = 20, .level = 1 },
    .{ .bits = 0b000000010110, .len = 12, .run = 21, .level = 1 },
    .{ .bits = 0b0000000011010, .len = 13, .run = 0, .level = 12 },
    .{ .bits = 0b0000000011001, .len = 13, .run = 0, .level = 13 },
    .{ .bits = 0b0000000011000, .len = 13, .run = 0, .level = 14 },
    .{ .bits = 0b0000000010111, .len = 13, .run = 0, .level = 15 },
    .{ .bits = 0b0000000010110, .len = 13, .run = 1, .level = 6 },
    .{ .bits = 0b0000000010101, .len = 13, .run = 1, .level = 7 },
    .{ .bits = 0b0000000010100, .len = 13, .run = 2, .level = 5 },
    .{ .bits = 0b0000000010011, .len = 13, .run = 3, .level = 4 },
    .{ .bits = 0b0000000010010, .len = 13, .run = 5, .level = 3 },
    .{ .bits = 0b0000000010001, .len = 13, .run = 9, .level = 2 },
    .{ .bits = 0b0000000010000, .len = 13, .run = 10, .level = 2 },
    .{ .bits = 0b0000000011111, .len = 13, .run = 22, .level = 1 },
    .{ .bits = 0b0000000011110, .len = 13, .run = 23, .level = 1 },
    .{ .bits = 0b0000000011101, .len = 13, .run = 24, .level = 1 },
    .{ .bits = 0b0000000011100, .len = 13, .run = 25, .level = 1 },
    .{ .bits = 0b0000000011011, .len = 13, .run = 26, .level = 1 },
    .{ .bits = 0b00000000011111, .len = 14, .run = 0, .level = 16 },
    .{ .bits = 0b00000000011110, .len = 14, .run = 0, .level = 17 },
    .{ .bits = 0b00000000011101, .len = 14, .run = 0, .level = 18 },
    .{ .bits = 0b00000000011100, .len = 14, .run = 0, .level = 19 },
    .{ .bits = 0b00000000011011, .len = 14, .run = 0, .level = 20 },
    .{ .bits = 0b00000000011010, .len = 14, .run = 0, .level = 21 },
    .{ .bits = 0b00000000011001, .len = 14, .run = 0, .level = 22 },
    .{ .bits = 0b00000000011000, .len = 14, .run = 0, .level = 23 },
    .{ .bits = 0b00000000010111, .len = 14, .run = 0, .level = 24 },
    .{ .bits = 0b00000000010110, .len = 14, .run = 0, .level = 25 },
    .{ .bits = 0b00000000010101, .len = 14, .run = 0, .level = 26 },
    .{ .bits = 0b00000000010100, .len = 14, .run = 0, .level = 27 },
    .{ .bits = 0b00000000010011, .len = 14, .run = 0, .level = 28 },
    .{ .bits = 0b00000000010010, .len = 14, .run = 0, .level = 29 },
    .{ .bits = 0b00000000010001, .len = 14, .run = 0, .level = 30 },
    .{ .bits = 0b00000000010000, .len = 14, .run = 0, .level = 31 },
    .{ .bits = 0b000000000011111, .len = 15, .run = 0, .level = 32 },
    .{ .bits = 0b000000000011110, .len = 15, .run = 0, .level = 33 },
    .{ .bits = 0b000000000011101, .len = 15, .run = 0, .level = 34 },
    .{ .bits = 0b000000000011100, .len = 15, .run = 0, .level = 35 },
    .{ .bits = 0b000000000011011, .len = 15, .run = 0, .level = 36 },
    .{ .bits = 0b000000000011010, .len = 15, .run = 0, .level = 37 },
    .{ .bits = 0b000000000011001, .len = 15, .run = 0, .level = 38 },
    .{ .bits = 0b000000000011000, .len = 15, .run = 0, .level = 39 },
    .{ .bits = 0b000000000010111, .len = 15, .run = 0, .level = 40 },
    .{ .bits = 0b000000000010110, .len = 15, .run = 1, .level = 8 },
    .{ .bits = 0b000000000010101, .len = 15, .run = 1, .level = 9 },
    .{ .bits = 0b000000000010100, .len = 15, .run = 1, .level = 10 },
    .{ .bits = 0b000000000010011, .len = 15, .run = 1, .level = 11 },
    .{ .bits = 0b000000000010010, .len = 15, .run = 1, .level = 12 },
    .{ .bits = 0b000000000010001, .len = 15, .run = 1, .level = 13 },
    .{ .bits = 0b000000000010000, .len = 15, .run = 1, .level = 14 },
    .{ .bits = 0b0000000000011111, .len = 16, .run = 1, .level = 15 },
    .{ .bits = 0b0000000000011110, .len = 16, .run = 1, .level = 16 },
    .{ .bits = 0b0000000000011101, .len = 16, .run = 1, .level = 17 },
    .{ .bits = 0b0000000000011100, .len = 16, .run = 1, .level = 18 },
    .{ .bits = 0b0000000000011011, .len = 16, .run = 6, .level = 3 },
    .{ .bits = 0b0000000000011010, .len = 16, .run = 11, .level = 2 },
    .{ .bits = 0b0000000000011001, .len = 16, .run = 12, .level = 2 },
    .{ .bits = 0b0000000000011000, .len = 16, .run = 13, .level = 2 },
    .{ .bits = 0b0000000000010111, .len = 16, .run = 14, .level = 2 },
    .{ .bits = 0b0000000000010110, .len = 16, .run = 15, .level = 2 },
    .{ .bits = 0b0000000000010101, .len = 16, .run = 16, .level = 2 },
    .{ .bits = 0b0000000000010100, .len = 16, .run = 27, .level = 1 },
    .{ .bits = 0b0000000000010011, .len = 16, .run = 28, .level = 1 },
    .{ .bits = 0b0000000000010010, .len = 16, .run = 29, .level = 1 },
    .{ .bits = 0b0000000000010001, .len = 16, .run = 30, .level = 1 },
    .{ .bits = 0b0000000000010000, .len = 16, .run = 31, .level = 1 },
};

const MotionState = struct {
    full_pel: bool = false,
    r_size: u4 = 0,
    h: i32 = 0,
    v: i32 = 0,
};

fn sampleHalfPel(
    src: []const u8,
    w: usize,
    h: usize,
    x_half: i32,
    y_half: i32,
) u8 {
    const x0: usize = @intCast(clamp(x_half >> 1, 0, _i32(w) - 1));
    const y0: usize = @intCast(clamp(y_half >> 1, 0, _i32(h) - 1));
    const x1: usize = @min(x0 + 1, w - 1);
    const y1: usize = @min(y0 + 1, h - 1);
    const hx: bool = (x_half & 1) != 0;
    const hy: bool = (y_half & 1) != 0;
    const p00: u32 = src[y0 * w + x0];
    if (!hx and !hy) {
        return @intCast(p00);
    }
    if (hx and !hy) {
        return @intCast((p00 + src[y0 * w + x1] + 1) >> 1);
    }
    if (!hx and hy) {
        return @intCast((p00 + src[y1 * w + x0] + 1) >> 1);
    }
    const sum: u32 = p00 + src[y0 * w + x1] + src[y1 * w + x0] + src[y1 * w + x1] + 2;
    return @intCast(sum >> 2);
}

fn predictPlaneSingle(
    dst: []u8,
    src: []const u8,
    w: usize,
    h: usize,
    bx: i32,
    by: i32,
    size: usize,
    mv: MotionState,
    sub: i32,
) void {
    const mv_x: i32 = @divTrunc(mv.h, sub);
    const mv_y: i32 = @divTrunc(mv.v, sub);
    for (0..size) |row| {
        const y_half: i32 = (by + _i32(row)) * 2 + mv_y;
        const dst_off: usize = _usize(by + _i32(row)) * w + _usize(bx);
        for (0..size) |col| {
            const x_half: i32 = (bx + _i32(col)) * 2 + mv_x;
            dst[dst_off + col] = sampleHalfPel(src, w, h, x_half, y_half);
        }
    }
}

fn predictPlaneAvg(
    dst: []u8,
    src_a: []const u8,
    src_b: []const u8,
    w: usize,
    h: usize,
    bx: i32,
    by: i32,
    size: usize,
    mv_a: MotionState,
    mv_b: MotionState,
    sub: i32,
) void {
    const ax: i32 = @divTrunc(mv_a.h, sub);
    const ay: i32 = @divTrunc(mv_a.v, sub);
    const bx_mv: i32 = @divTrunc(mv_b.h, sub);
    const by_mv: i32 = @divTrunc(mv_b.v, sub);
    for (0..size) |row| {
        const dst_off: usize = _usize(by + _i32(row)) * w + _usize(bx);
        for (0..size) |col| {
            const pa: u32 = sampleHalfPel(src_a, w, h, (bx + _i32(col)) * 2 + ax, (by + _i32(row)) * 2 + ay);
            const pb: u32 = sampleHalfPel(src_b, w, h, (bx + _i32(col)) * 2 + bx_mv, (by + _i32(row)) * 2 + by_mv);
            dst[dst_off + col] = @intCast((pa + pb + 1) >> 1);
        }
    }
}

/// Exact comptime cosine basis for separable 8x8 Type-II IDCT matching ISO/IEC 11172-2 Annex A.
const idct_basis: [8][8]f32 = blk: {
    var table: [8][8]f32 = undefined;
    for (0..8) |x| {
        for (0..8) |u| {
            const alpha: f64 = if (u == 0) 0.5 / @sqrt(2.0) else 0.5;
            const angle: f64 = (2.0 * _f64(x) + 1.0) * _f64(u) * _f64(pi) / 16.0;
            table[x][u] = @floatCast(alpha * @cos(angle));
        }
    }
    break :blk table;
};

fn idct8x8(in_coeffs: *const [64]f32, out_pixels: *[64]i32) void {
    var tmp: [64]f32 = undefined;
    // Row 1D IDCT.
    for (0..8) |y| {
        const row_off: usize = y * 8;
        for (0..8) |x| {
            var sum: f32 = 0.0;
            inline for (0..8) |u| {
                sum += in_coeffs[row_off + u] * idct_basis[x][u];
            }
            tmp[row_off + x] = sum;
        }
    }
    // Column 1D IDCT.
    for (0..8) |x| {
        for (0..8) |y| {
            var sum: f32 = 0.0;
            inline for (0..8) |v| {
                sum += tmp[v * 8 + x] * idct_basis[y][v];
            }
            out_pixels[y * 8 + x] = @round(sum);
        }
    }
}

pub const VideoDecoder = struct {
    allocator: Allocator,
    reader: BitReader,
    width: u32 = 0,
    height: u32 = 0,
    mb_width: u32 = 0,
    mb_height: u32 = 0,
    luma_width: u32 = 0,
    luma_height: u32 = 0,
    fps: f32 = 24.0,
    intra_quant: [64]u8 = default_intra_quant,
    non_intra_quant: [64]u8 = default_non_intra_quant,
    frame_current: PlaneBuf = .{},
    frame_forward: PlaneBuf = .{},
    frame_backward: PlaneBuf = .{},
    has_ref_frames: bool = false,
    frames_decoded: u32 = 0,
    quantizer_scale: i32 = 8,
    dc_predictor: [3]i32 = .{ 128, 128, 128 },
    motion_fwd: MotionState = .{},
    motion_bwd: MotionState = .{},
    next_start_code: ?u8 = null,

    pub fn init(allocator: Allocator, mpeg1_bytes: []const u8) error{ InvalidFormat, OutOfMemory }!VideoDecoder {
        var dec: VideoDecoder = .{
            .allocator = allocator,
            .reader = .{ .data = mpeg1_bytes },
        };
        errdefer dec.deinit();
        try dec.readSequenceHeader();
        return dec;
    }

    pub fn deinit(self: *VideoDecoder) void {
        self.frame_current.deinit(self.allocator);
        self.frame_forward.deinit(self.allocator);
        self.frame_backward.deinit(self.allocator);
    }

    pub fn rewind(self: *VideoDecoder) void {
        self.reader.bit_pos = 0;
        self.frames_decoded = 0;
        self.has_ref_frames = false;
        self.next_start_code = null;
        _ = self.reader.nextStartCode();
    }

    fn readSequenceHeader(self: *VideoDecoder) error{ InvalidFormat, OutOfMemory }!void {
        while (self.reader.nextStartCode()) |code| {
            if (code != 0xB3) {
                continue;
            }
            if (self.reader.remainingBits() < 64) {
                return error.InvalidFormat;
            }
            self.width = self.reader.readBits(12);
            self.height = self.reader.readBits(12);
            if (self.width == 0 or self.height == 0 or self.width > 4096 or self.height > 4096) {
                return error.InvalidFormat;
            }
            _ = self.reader.readBits(4); // aspect_ratio_code
            const fps_code: u32 = self.reader.readBits(4);
            self.fps = if (fps_code < frame_rates.len) frame_rates[fps_code] else 24.0;
            self.reader.skipBits(18 + 1 + 10 + 1); // bit_rate, marker, vbv_buffer_size, constrained_params

            if (self.reader.readBits(1) != 0) {
                for (0..64) |idx| {
                    self.intra_quant[zig_zag[idx]] = @intCast(self.reader.readBits(8));
                }
            } else {
                self.intra_quant = default_intra_quant;
            }
            if (self.reader.readBits(1) != 0) {
                for (0..64) |idx| {
                    self.non_intra_quant[zig_zag[idx]] = @intCast(self.reader.readBits(8));
                }
            } else {
                self.non_intra_quant = default_non_intra_quant;
            }

            self.mb_width = (self.width + 15) / 16;
            self.mb_height = (self.height + 15) / 16;
            self.luma_width = self.mb_width * 16;
            self.luma_height = self.mb_height * 16;
            self.frame_current = try PlaneBuf.alloc(self.allocator, self.luma_width, self.luma_height);
            self.frame_forward = try PlaneBuf.alloc(self.allocator, self.luma_width, self.luma_height);
            self.frame_backward = try PlaneBuf.alloc(self.allocator, self.luma_width, self.luma_height);
            return;
        }
        return error.InvalidFormat;
    }

    /// Decode the next picture in the elementary stream, or return `null` at sequence end.
    pub fn decodeNextFrame(self: *VideoDecoder) ?Frame {
        while (true) {
            const code: u8 = if (self.next_start_code) |pending| blk: {
                self.next_start_code = null;
                break :blk pending;
            } else (self.reader.nextStartCode() orelse return null);

            if (code == 0xB7) {
                return null;
            }
            if (code == 0xB3) {
                // Repeat sequence header (e.g. GOP boundary): refresh quant matrices if present.
                self.reader.skipBits(12 + 12 + 4 + 4 + 18 + 1 + 10 + 1);
                if (self.reader.readBits(1) != 0) {
                    for (0..64) |idx| {
                        self.intra_quant[zig_zag[idx]] = @intCast(self.reader.readBits(8));
                    }
                }
                if (self.reader.readBits(1) != 0) {
                    for (0..64) |idx| {
                        self.non_intra_quant[zig_zag[idx]] = @intCast(self.reader.readBits(8));
                    }
                }
                continue;
            }
            if (code != 0x00) {
                continue;
            }

            // Picture header (0x00).
            if (self.reader.remainingBits() < 32) {
                return null;
            }
            _ = self.reader.readBits(10); // temporal_reference
            const picture_type: u32 = self.reader.readBits(3);
            _ = self.reader.readBits(16); // vbv_delay
            if (picture_type == 0 or picture_type > 3) {
                continue;
            }

            self.motion_fwd = .{};
            self.motion_bwd = .{};
            if (picture_type == 2 or picture_type == 3) {
                self.motion_fwd.full_pel = self.reader.readBits(1) != 0;
                const fwd_f_code: u32 = self.reader.readBits(3);
                self.motion_fwd.r_size = if (fwd_f_code > 0) @intCast(fwd_f_code - 1) else 0;
            }
            if (picture_type == 3) {
                self.motion_bwd.full_pel = self.reader.readBits(1) != 0;
                const bwd_f_code: u32 = self.reader.readBits(3);
                self.motion_bwd.r_size = if (bwd_f_code > 0) @intCast(bwd_f_code - 1) else 0;
            }
            while (self.reader.readBits(1) != 0) {
                self.reader.skipBits(8);
            }

            // Rotate reference buffers on I/P pictures (backward ref becomes forward ref).
            if (picture_type == 1 or picture_type == 2) {
                const tmp: PlaneBuf = self.frame_forward;
                self.frame_forward = self.frame_backward;
                self.frame_backward = tmp;
                self.has_ref_frames = true;
            }

            const dest: *PlaneBuf = if (picture_type == 3) &self.frame_current else &self.frame_backward;
            self.decodePictureSlices(picture_type, dest);

            // Output frame: B-pictures display immediately; I/P-pictures display into `dest`.
            const display_buf: *const PlaneBuf = dest;
            const time_sec: f64 = _f64(self.frames_decoded) / _f64(self.fps);
            self.frames_decoded += 1;
            return .{
                .width = self.width,
                .height = self.height,
                .luma_width = self.luma_width,
                .luma_height = self.luma_height,
                .chroma_width = self.luma_width / 2,
                .chroma_height = self.luma_height / 2,
                .y = display_buf.y,
                .cb = display_buf.cb,
                .cr = display_buf.cr,
                .time_sec = time_sec,
            };
        }
    }

    fn decodePictureSlices(self: *VideoDecoder, picture_type: u32, dest: *PlaneBuf) void {
        const total_mbs: i32 = _i32(self.mb_width * self.mb_height);
        var mb_address: i32 = -1;

        while (self.reader.nextStartCode()) |code| {
            if (code < 0x01 or code > 0xAF) {
                self.next_start_code = code;
                break;
            }
            const slice_row: i32 = _i32(code) - 1;
            if (slice_row >= _i32(self.mb_height)) {
                continue;
            }
            self.quantizer_scale = @intCast(self.reader.readBits(5));
            while (self.reader.readBits(1) != 0) {
                self.reader.skipBits(8);
            }
            self.dc_predictor = .{ 128, 128, 128 };
            self.motion_fwd.h = 0;
            self.motion_fwd.v = 0;
            self.motion_bwd.h = 0;
            self.motion_bwd.v = 0;
            mb_address = slice_row * _i32(self.mb_width) - 1;

            var first_in_slice: bool = true;
            while (!self.reader.atStartCode()) {
                var inc: i32 = 0;
                while (true) {
                    const sym: i16 = decodeVlc(&self.reader, &vlc_mb_addr_inc) orelse return;
                    if (sym == 34) {
                        continue; // macroblock stuffing
                    }
                    if (sym == 35) {
                        inc += 33;
                        continue;
                    }
                    inc += sym;
                    break;
                }
                if (inc <= 0) {
                    break;
                }

                // Skipped macroblocks between previous coded MB and current MB.
                if (!first_in_slice and inc > 1) {
                    self.dc_predictor = .{ 128, 128, 128 };
                    if (picture_type == 2) {
                        self.motion_fwd.h = 0;
                        self.motion_fwd.v = 0;
                    }
                    var skip_i: i32 = 1;
                    while (skip_i < inc) : (skip_i += 1) {
                        mb_address += 1;
                        if (mb_address >= 0 and mb_address < total_mbs) {
                            const mb_x: usize = @intCast(@rem(mb_address, _i32(self.mb_width)));
                            const mb_y: usize = @intCast(@divFloor(mb_address, _i32(self.mb_width)));
                            self.copyPredictedMacroblock(picture_type, dest, mb_x, mb_y, true, picture_type == 3);
                        }
                    }
                }
                first_in_slice = false;
                mb_address += 1;
                if (mb_address < 0 or mb_address >= total_mbs) {
                    break;
                }
                const mb_x: usize = @intCast(@rem(mb_address, _i32(self.mb_width)));
                const mb_y: usize = @intCast(@divFloor(mb_address, _i32(self.mb_width)));
                self.decodeMacroblock(picture_type, dest, mb_x, mb_y);
            }
        }
    }

    fn decodeMotionVector(reader: *BitReader, state: *MotionState) void {
        state.h = decodeMotionAxis(reader, state.r_size, state.full_pel, state.h);
        state.v = decodeMotionAxis(reader, state.r_size, state.full_pel, state.v);
    }

    fn decodeMotionAxis(reader: *BitReader, r_size: u4, full_pel: bool, prev: i32) i32 {
        const code: i32 = decodeVlc(reader, &vlc_motion_code) orelse 0;
        const f: i32 = @as(i32, 1) << r_size;
        var delta: i32 = 0;
        if (code != 0 and r_size != 0) {
            const residual: i32 = @intCast(reader.readBits(@intCast(r_size)));
            if (code > 0) {
                delta = ((code - 1) << r_size) + residual + 1;
            } else {
                delta = -(((-code - 1) << r_size) + residual + 1);
            }
        } else {
            delta = code;
        }
        const scale: i32 = if (full_pel) 2 else 1;
        const limit: i32 = 16 * f;
        var next_val: i32 = @divTrunc(prev, scale) + delta;
        if (next_val < -limit) {
            next_val += 2 * limit;
        } else if (next_val >= limit) {
            next_val -= 2 * limit;
        }
        return next_val * scale;
    }

    fn decodeMacroblock(
        self: *VideoDecoder,
        picture_type: u32,
        dest: *PlaneBuf,
        mb_x: usize,
        mb_y: usize,
    ) void {
        const type_table: []const VlcEntry = switch (picture_type) {
            1 => &vlc_mb_type_i,
            2 => &vlc_mb_type_p,
            else => &vlc_mb_type_b,
        };
        const flags: u8 = @intCast(decodeVlc(&self.reader, type_table) orelse return);
        if ((flags & mb_flag_quant) != 0) {
            self.quantizer_scale = @intCast(self.reader.readBits(5));
        }

        const is_intra: bool = (flags & mb_flag_intra) != 0;
        const has_fwd: bool = (flags & mb_flag_fwd) != 0;
        const has_bwd: bool = (flags & mb_flag_bwd) != 0;

        if (has_fwd) {
            decodeMotionVector(&self.reader, &self.motion_fwd);
        } else if (picture_type == 2) {
            self.motion_fwd.h = 0;
            self.motion_fwd.v = 0;
        }
        if (has_bwd) {
            decodeMotionVector(&self.reader, &self.motion_bwd);
        }
        if (is_intra and picture_type == 3) {
            self.motion_fwd.h = 0;
            self.motion_fwd.v = 0;
            self.motion_bwd.h = 0;
            self.motion_bwd.v = 0;
        }

        var cbp: u8 = 0;
        if (is_intra) {
            cbp = 0x3F;
        } else {
            self.dc_predictor = .{ 128, 128, 128 };
            self.copyPredictedMacroblock(picture_type, dest, mb_x, mb_y, has_fwd or picture_type == 2, has_bwd);
            if ((flags & mb_flag_pattern) != 0) {
                cbp = @intCast(decodeVlc(&self.reader, &vlc_cbp) orelse 0);
            }
        }

        var block_idx: usize = 0;
        while (block_idx < 6) : (block_idx += 1) {
            const bit_mask: u8 = @as(u8, 1) << @intCast(5 - block_idx);
            if ((cbp & bit_mask) != 0) {
                self.decodeBlock(dest, mb_x, mb_y, block_idx, is_intra);
            }
        }
    }

    fn copyPredictedMacroblock(
        self: *const VideoDecoder,
        picture_type: u32,
        dest: *PlaneBuf,
        mb_x: usize,
        mb_y: usize,
        use_fwd: bool,
        use_bwd: bool,
    ) void {
        _ = picture_type;
        const lw: usize = self.luma_width;
        const lh: usize = self.luma_height;
        const cw: usize = lw / 2;
        const ch: usize = lh / 2;
        const bx: i32 = _i32(mb_x * 16);
        const by: i32 = _i32(mb_y * 16);
        const cx: i32 = _i32(mb_x * 8);
        const cy: i32 = _i32(mb_y * 8);

        if (use_fwd and use_bwd) {
            predictPlaneAvg(
                dest.y,
                self.frame_forward.y,
                self.frame_backward.y,
                lw,
                lh,
                bx,
                by,
                16,
                self.motion_fwd,
                self.motion_bwd,
                1,
            );
            predictPlaneAvg(
                dest.cb,
                self.frame_forward.cb,
                self.frame_backward.cb,
                cw,
                ch,
                cx,
                cy,
                8,
                self.motion_fwd,
                self.motion_bwd,
                2,
            );
            predictPlaneAvg(
                dest.cr,
                self.frame_forward.cr,
                self.frame_backward.cr,
                cw,
                ch,
                cx,
                cy,
                8,
                self.motion_fwd,
                self.motion_bwd,
                2,
            );
        } else if (use_bwd) {
            predictPlaneSingle(dest.y, self.frame_backward.y, lw, lh, bx, by, 16, self.motion_bwd, 1);
            predictPlaneSingle(dest.cb, self.frame_backward.cb, cw, ch, cx, cy, 8, self.motion_bwd, 2);
            predictPlaneSingle(dest.cr, self.frame_backward.cr, cw, ch, cx, cy, 8, self.motion_bwd, 2);
        } else {
            predictPlaneSingle(dest.y, self.frame_forward.y, lw, lh, bx, by, 16, self.motion_fwd, 1);
            predictPlaneSingle(dest.cb, self.frame_forward.cb, cw, ch, cx, cy, 8, self.motion_fwd, 2);
            predictPlaneSingle(dest.cr, self.frame_forward.cr, cw, ch, cx, cy, 8, self.motion_fwd, 2);
        }
    }

    fn decodeBlock(
        self: *VideoDecoder,
        dest: *PlaneBuf,
        mb_x: usize,
        mb_y: usize,
        block_idx: usize,
        is_intra: bool,
    ) void {
        var coeffs: [64]f32 = @splat(0.0);
        const q_scale: i32 = self.quantizer_scale;
        var scan_idx: usize = 0;

        if (is_intra) {
            const comp: usize = if (block_idx < 4) 0 else block_idx - 3;
            const dc_table: []const VlcEntry = if (comp == 0) &vlc_dc_lum else &vlc_dc_chr;
            const size_val: i16 = decodeVlc(&self.reader, dc_table) orelse 0;
            var diff: i32 = 0;
            if (size_val > 0) {
                const size_u6: u6 = @intCast(size_val);
                const raw: i32 = @intCast(self.reader.readBits(size_u6));
                const half: i32 = @as(i32, 1) << @intCast(size_val - 1);
                diff = if (raw < half) raw - ((@as(i32, 1) << @intCast(size_val)) - 1) else raw;
            }
            self.dc_predictor[comp] += diff;
            coeffs[0] = _f32(self.dc_predictor[comp] * 8);
            scan_idx = 1;
        }

        // Decode AC coefficients (and non-intra DC at scan_idx == 0).
        var is_first_non_intra: bool = !is_intra;
        while (scan_idx < 64) {
            if (!is_first_non_intra and self.reader.peekBits(2) == 0b10) {
                self.reader.skipBits(2); // EOB
                break;
            }
            var run: u32 = 0;
            var level: i32 = 0;
            if (is_first_non_intra and self.reader.peekBits(1) == 0b1) {
                self.reader.skipBits(1);
                const sign: u32 = self.reader.readBits(1);
                run = 0;
                level = if (sign != 0) -1 else 1;
            } else if (self.reader.peekBits(6) == 0b000001) {
                // Escape sequence: 6-bit run + 8-bit (or 16-bit extended) signed level.
                self.reader.skipBits(6);
                run = self.reader.readBits(6);
                const lv8: i32 = @as(i8, @bitCast(_u8(self.reader.readBits(8))));
                if (lv8 == 0) {
                    level = @intCast(self.reader.readBits(8));
                } else if (lv8 == -128) {
                    level = _i32(self.reader.readBits(8)) - 256;
                } else {
                    level = lv8;
                }
            } else {
                const win: u32 = self.reader.peekBits(16);
                var matched: bool = false;
                for (vlc_dct_coeff) |entry| {
                    const shift: u5 = @intCast(16 - @as(u6, entry.len));
                    if ((win >> shift) == entry.bits) {
                        self.reader.skipBits(entry.len);
                        const sign: u32 = self.reader.readBits(1);
                        run = entry.run;
                        level = if (sign != 0) -@as(i32, entry.level) else @as(i32, entry.level);
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    break;
                }
            }
            is_first_non_intra = false;
            scan_idx += run;
            if (scan_idx >= 64) {
                break;
            }
            const zz: usize = zig_zag[scan_idx];
            var deq: i32 = 0;
            if (is_intra) {
                deq = @divTrunc(level * q_scale * _i32(self.intra_quant[zz]), 8);
            } else {
                const sign_adj: i32 = if (level > 0) 1 else -1;
                deq = @divTrunc((2 * level + sign_adj) * q_scale * _i32(self.non_intra_quant[zz]), 16);
            }
            if ((deq & 1) == 0 and deq != 0) {
                deq -= if (deq > 0) 1 else -1;
            }
            coeffs[zz] = _f32(clamp(deq, -2048, 2047));
            scan_idx += 1;
        }

        var pixels: [64]i32 = undefined;
        idct8x8(&coeffs, &pixels);

        const plane: []u8 = if (block_idx < 4) dest.y else if (block_idx == 4) dest.cb else dest.cr;
        const stride: usize = if (block_idx < 4) self.luma_width else self.luma_width / 2;
        const origin_x: usize = if (block_idx < 4) mb_x * 16 + (block_idx & 1) * 8 else mb_x * 8;
        const origin_y: usize = if (block_idx < 4) mb_y * 16 + (block_idx >> 1) * 8 else mb_y * 8;

        for (0..8) |row| {
            const dst_row: usize = (origin_y + row) * stride + origin_x;
            for (0..8) |col| {
                const val: i32 = if (is_intra)
                    pixels[row * 8 + col]
                else
                    _i32(plane[dst_row + col]) + pixels[row * 8 + col];
                plane[dst_row + col] = @intCast(clamp(val, 0, 255));
            }
        }
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

const BitWriter = struct {
    bytes: ArrayList(u8) = .empty,
    cur_byte: u8 = 0,
    bit_count: u4 = 0,

    fn deinit(self: *BitWriter, allocator: Allocator) void {
        self.bytes.deinit(allocator);
    }

    fn writeBits(self: *BitWriter, allocator: Allocator, val: u32, count: u6) !void {
        var rem: u6 = count;
        while (rem > 0) {
            rem -= 1;
            const bit: u8 = @intCast((val >> @intCast(rem)) & 1);
            self.cur_byte = (self.cur_byte << 1) | bit;
            self.bit_count += 1;
            if (self.bit_count == 8) {
                try self.bytes.append(allocator, self.cur_byte);
                self.cur_byte = 0;
                self.bit_count = 0;
            }
        }
    }

    fn alignByte(self: *BitWriter, allocator: Allocator) !void {
        if (self.bit_count != 0) {
            try self.writeBits(allocator, 0, @intCast(8 - self.bit_count));
        }
    }

    fn writeStartCode(self: *BitWriter, allocator: Allocator, code: u8) !void {
        try self.alignByte(allocator);
        try self.bytes.appendSlice(allocator, &.{ 0x00, 0x00, 0x01, code });
    }
};

test "MPEG-1 decoder decodes valid I-frame and P-frame inside ZVID container with exact Y/Cb/Cr values" {
    // Hand-encode a minimal 16x16 (1 macroblock) 24 fps ISO/IEC 11172-2 elementary stream:
    // Frame 0 (I-frame): Y blocks DC = +32 -> 128 + 32 = 160; Cb DC = -16 -> 112; Cr DC = +16 -> 144.
    // Frame 1 (P-frame): 0 MV, skips/copies Frame 0 unchanged (pattern=0, fwd=1, mv=0).
    var bw: BitWriter = .{};
    defer bw.deinit(testing_allocator);

    // Sequence Header (0xB3): 16x16, aspect=1, fps_code=2 (24 fps), default quant matrices.
    try bw.writeStartCode(testing_allocator, 0xB3);
    try bw.writeBits(testing_allocator, 16, 12);
    try bw.writeBits(testing_allocator, 16, 12);
    try bw.writeBits(testing_allocator, 1, 4);
    try bw.writeBits(testing_allocator, 2, 4);
    try bw.writeBits(testing_allocator, 1000, 18);
    try bw.writeBits(testing_allocator, 1, 1);
    try bw.writeBits(testing_allocator, 20, 10);
    try bw.writeBits(testing_allocator, 0, 1);
    try bw.writeBits(testing_allocator, 0, 1); // no custom intra quant
    try bw.writeBits(testing_allocator, 0, 1); // no custom non-intra quant

    // Picture 0: I-frame (picture_type = 1).
    try bw.writeStartCode(testing_allocator, 0x00);
    try bw.writeBits(testing_allocator, 0, 10); // temporal_reference
    try bw.writeBits(testing_allocator, 1, 3); // I-picture
    try bw.writeBits(testing_allocator, 0xFFFF, 16); // vbv_delay
    try bw.writeBits(testing_allocator, 0, 1); // extra_bit_picture = 0

    // Slice 1 (row 0): q_scale = 8.
    try bw.writeStartCode(testing_allocator, 0x01);
    try bw.writeBits(testing_allocator, 8, 5);
    try bw.writeBits(testing_allocator, 0, 1);
    try bw.writeBits(testing_allocator, 0b1, 1); // mb_addr_inc = 1
    try bw.writeBits(testing_allocator, 0b1, 1); // mb_type_i = intra
    // Block 0 (Y0): dc_size_lum=6 (11110), diff=+32 (100000), EOB (10) -> pred = 160.
    try bw.writeBits(testing_allocator, 0b11110, 5);
    try bw.writeBits(testing_allocator, 0b100000, 6);
    try bw.writeBits(testing_allocator, 0b10, 2);
    // Blocks 1..3 (Y1..Y3): dc_size_lum=0 (100), EOB (10) -> keep pred = 160.
    for (0..3) |_| {
        try bw.writeBits(testing_allocator, 0b100, 3);
        try bw.writeBits(testing_allocator, 0b10, 2);
    }
    // Block 4 (Cb): dc_size_chr=5 (11110), diff=-16 (01111 = 15 -> 15 - 31 = -16), EOB (10) -> 112.
    try bw.writeBits(testing_allocator, 0b11110, 5);
    try bw.writeBits(testing_allocator, 15, 5);
    try bw.writeBits(testing_allocator, 0b10, 2);
    // Block 5 (Cr): dc_size_chr=5 (11110), diff=+16 (10000 = 16), EOB (10) -> 144.
    try bw.writeBits(testing_allocator, 0b11110, 5);
    try bw.writeBits(testing_allocator, 16, 5);
    try bw.writeBits(testing_allocator, 0b10, 2);

    // Picture 1: P-frame (picture_type = 2), zero forward MV, zero residual -> copies Frame 0.
    try bw.writeStartCode(testing_allocator, 0x00);
    try bw.writeBits(testing_allocator, 1, 10);
    try bw.writeBits(testing_allocator, 2, 3); // P-picture
    try bw.writeBits(testing_allocator, 0xFFFF, 16);
    try bw.writeBits(testing_allocator, 0, 1); // full_pel_fwd = 0
    try bw.writeBits(testing_allocator, 1, 3); // fwd_f_code = 1 (r_size = 0)
    try bw.writeBits(testing_allocator, 0, 1); // extra_bit_picture = 0

    try bw.writeStartCode(testing_allocator, 0x01);
    try bw.writeBits(testing_allocator, 8, 5);
    try bw.writeBits(testing_allocator, 0, 1);
    try bw.writeBits(testing_allocator, 0b1, 1); // mb_addr_inc = 1
    try bw.writeBits(testing_allocator, 0b001, 3); // mb_type_p = fwd only (no pattern)
    try bw.writeBits(testing_allocator, 0b1, 1); // mv_h = 0
    try bw.writeBits(testing_allocator, 0b1, 1); // mv_v = 0
    try bw.writeStartCode(testing_allocator, 0xB7); // sequence end

    const fake_ogg: []const u8 = "OggS-dummy";
    const zvid_blob: []u8 = try packZvid(testing_allocator, 16, 16, 24, 1, bw.bytes.items, fake_ogg);
    defer testing_allocator.free(zvid_blob);

    const streams: ZvidStreams = try demuxZvid(zvid_blob);
    try expectEqual(@as(usize, fake_ogg.len), streams.audio_bytes.len);

    var dec: VideoDecoder = try .init(testing_allocator, streams.video_bytes);
    defer dec.deinit();
    try expectEqual(@as(u32, 16), dec.width);
    try expectEqual(@as(u32, 16), dec.height);

    const frame0: Frame = dec.decodeNextFrame() orelse return error.NoFrame0;
    try expectEqual(@as(u8, 160), frame0.y[0]);
    try expectEqual(@as(u8, 160), frame0.y[255]);
    try expectEqual(@as(u8, 112), frame0.cb[0]);
    try expectEqual(@as(u8, 144), frame0.cr[0]);

    const frame1: Frame = dec.decodeNextFrame() orelse return error.NoFrame1;
    try expectEqual(@as(u8, 160), frame1.y[128]);
    try expectEqual(@as(u8, 112), frame1.cb[32]);
    try expectEqual(@as(u8, 144), frame1.cr[32]);
    try expect(dec.decodeNextFrame() == null);
}
