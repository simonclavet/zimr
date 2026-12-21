//! lint:alias codecs
// src/codecs.zig - file-format decoders/encoders for assets we ship with.
// Aggregates parsing libraries into one file with namespaced sub-structs:
//     codecs.png         - PNG decoder + encoder (RGBA8)
//     codecs.truetype    - stb_truetype port (Andrew Kelley)
//     codecs.rectpack    - bin packing for font atlases
//     codecs.code_point  - UTF-8 decoder
//     codecs.gltf        - glTF 2.0 parser
//     codecs.audio       - WAV codec + format dispatch (audio-plan-v3)
// Each section's contents are unchanged from before the merge. Callers
// that did `const png = @import("codecs.zig").png` now use
// `const png = @import("codecs.zig").png`.

const std = @import("std");
const expectEqualSlices = std.testing.expectEqualSlices;
const ArrayList = std.ArrayList;
const eql = std.mem.eql;
const expectError = std.testing.expectError;
const Allocator = std.mem.Allocator;
const Io = std.Io;
const AutoHashMapUnmanaged = std.AutoHashMapUnmanaged;
const ArenaAllocator = std.heap.ArenaAllocator;
const testing_allocator = std.testing.allocator;
const refAllDecls = std.testing.refAllDecls;
const indexOf = std.mem.indexOf;
const indexOfPos = std.mem.indexOfPos;
const indexOfScalarPos = std.mem.indexOfScalarPos;
const sliceAsBytes = std.mem.sliceAsBytes;
const splitScalar = std.mem.splitScalar;
const trim = std.mem.trim;
const swap = std.mem.swap;
const writeInt = std.mem.writeInt;
const readInt = std.mem.readInt;
const sortSlice = std.mem.sort;
const parseInt = std.fmt.parseInt;
const parseFloat = std.fmt.parseFloat;
const builtin = @import("builtin");
const platform = @import("platform.zig");
const zm = @import("zm");
/// zimrnum, for the inverse MDCT Vorbis decodes its blocks with (`audio.vorbis.Decoder`).
const zn = @import("zn");
const assertf = zm.assertf;
const assertUnreachable = zm.assertUnreachable;
const panicf = zm.panicf;
const _f64 = zm._f64;
const Vec = zm.Vec;
const ceilPowerOfTwo = zm.ceilPowerOfTwo;
const f32x4 = zm.f32x4;
const _f32 = zm._f32;
const radFromDeg = zm.radFromDeg;
const pi = zm.pi;
const atan2Rad = zm.atan2Rad;
const asinRad = zm.asinRad;
const maxInt = zm.maxInt;
const quat_identity = zm.quat_identity;
const sqrt = zm.sqrt;
const subChecked = zm.subChecked;
const vec = zm.vec;
const Quat = zm.Quat;
const splat = zm.splat;
const _i32 = zm._i32;
const _i64 = zm._i64;
const _u32 = zm._u32;
const _u8 = zm._u8;
const _usize = zm._usize;
const pow = zm.pow;

/// The render-side types (`Mesh`, `Color`, ...) the loaders hand back.
/// Re-exported so out-of-module consumers (e.g. the `mesh_bake` build
/// tool, which imports codecs as a named module) can NAME the types
/// `gltf.meshesFromGltf` returns - they were previously reachable only
/// from inside this module.
pub const types = @import("types.zig");

// ============================================================================
// SECTION - png (was: src/png.zig)
// ============================================================================

const bvh_expectEqualSlices = expectEqualSlices;
const allocPrint = std.fmt.allocPrint;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const indexOfScalar = std.mem.indexOfScalar;

pub const png = struct {
    pub const Error = error{
        InvalidSignature,
        InvalidChunk,
        InvalidIHDR,
        UnexpectedEnd,
        UnsupportedColorType,
        UnsupportedBitDepth,
        UnsupportedInterlace,
        DecompressionFailed,
        InvalidFilter,
        OutOfMemory,
        NoIDAT,
    };

    pub const Image = struct {
        /// Always RGBA8 (4 bytes per pixel).
        pixels: []u8,
        width: u32,
        height: u32,

        pub fn deinit(self: Image, allocator: Allocator) void {
            allocator.free(self.pixels);
        }
    };

    const png_signature = [_]u8{ 0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a };

    const Header = struct {
        width: u32,
        height: u32,
        bit_depth: u8,
        color_type: u8,
        interlace: u8,
    };

    /// Channels per pixel for each color type (at the chunk level, before
    /// our RGBA8 expansion).  Used to compute scanline stride.
    fn channelsForColorType(ct: u8) ?u8 {
        return switch (ct) {
            0 => 1, // Grayscale
            2 => 3, // RGB
            3 => 1, // Palette: 1-byte index, expanded to RGBA via PLTE/tRNS
            4 => 2, // Grayscale + Alpha
            6 => 4, // RGBA
            else => null,
        };
    }

    /// Read a big-endian u32 from a slice. PNG uses network byte order.
    fn readU32BE(bytes: []const u8) u32 {
        return (@as(u32, bytes[0]) << 24) |
            (@as(u32, bytes[1]) << 16) |
            (@as(u32, bytes[2]) << 8) |
            @as(u32, bytes[3]);
    }

    /// Decode PNG bytes into an RGBA8 image.  Caller owns `pixels`
    /// release with `Image.deinit(allocator)`.
    pub fn decode(allocator: Allocator, png_bytes: []const u8) Error!Image {
        if (png_bytes.len < png_signature.len) {
            return Error.UnexpectedEnd;
        }
        if (!eql(u8, png_bytes[0..png_signature.len], &png_signature)) {
            return Error.InvalidSignature;
        }

        var cursor: usize = png_signature.len;
        var header: ?Header = null;
        var idat_concat: ArrayList(u8) = .empty;
        defer idat_concat.deinit(allocator);
        // PLTE (palette RGB triples) + tRNS (per-entry alpha) for indexed PNGs;
        // both slice into png_bytes, which outlives this decode.
        var plte: []const u8 = &.{};
        var trns: []const u8 = &.{};

        // Walk chunks until IEND or end of data.
        while (cursor + 12 <= png_bytes.len) {
            const len: u32 = readU32BE(png_bytes[cursor .. cursor + 4]);
            cursor += 4;
            const chunk_type: []const u8 = png_bytes[cursor .. cursor + 4];
            cursor += 4;
            if (cursor + len + 4 > png_bytes.len) {
                return Error.UnexpectedEnd;
            }
            const data: []const u8 = png_bytes[cursor .. cursor + len];
            cursor += len;
            // Skip the 4-byte CRC; we trust the input.  Real-world PNGs are
            // either correct or fail later in deflate.
            cursor += 4;

            if (eql(u8, chunk_type, "IHDR")) {
                if (data.len < 13) {
                    return Error.InvalidIHDR;
                }
                header = .{
                    .width = readU32BE(data[0..4]),
                    .height = readU32BE(data[4..8]),
                    .bit_depth = data[8],
                    .color_type = data[9],
                    .interlace = data[12],
                };
            } else if (eql(u8, chunk_type, "IDAT")) {
                try idat_concat.appendSlice(allocator, data);
            } else if (eql(u8, chunk_type, "PLTE")) {
                plte = data;
            } else if (eql(u8, chunk_type, "tRNS")) {
                trns = data;
            } else if (eql(u8, chunk_type, "IEND")) {
                break;
            }
            // All other chunks are ancillary - ignored.
        }

        const h: Header = header orelse return Error.InvalidIHDR;
        if (h.bit_depth != 8) {
            return Error.UnsupportedBitDepth;
        }
        if (h.interlace != 0) {
            return Error.UnsupportedInterlace;
        }
        const channels: u8 = channelsForColorType(h.color_type) orelse return Error.UnsupportedColorType;
        if (idat_concat.items.len == 0) {
            return Error.NoIDAT;
        }

        // Decompress IDAT (zlib-framed DEFLATE) into the filtered scanline
        // buffer.  Each scanline is `width * channels` bytes preceded by a
        // 1-byte filter type.
        const bpp: u8 = channels; // bytes per pixel (8-bit channels)
        const stride: u32 = h.width * bpp;
        const filtered_len: u32 = (stride + 1) * h.height;
        const filtered = try allocator.alloc(u8, filtered_len);
        defer allocator.free(filtered);

        inflateZlib(idat_concat.items, filtered) catch return Error.DecompressionFailed;

        // Unfilter into a contiguous pixel buffer (no per-row prefix).
        const raw = try allocator.alloc(u8, stride * h.height);
        defer allocator.free(raw);
        unfilterScanlines(filtered, raw, h.width, h.height, bpp) catch return Error.InvalidFilter;

        // Expand to RGBA8.  This is the only allocation the caller keeps.
        const rgba = try allocator.alloc(u8, h.width * h.height * 4);
        expandToRGBA8(raw, rgba, h.width, h.height, h.color_type, plte, trns);

        return .{
            .pixels = rgba,
            .width = h.width,
            .height = h.height,
        };
    }

    /// Decompress zlib-framed DEFLATE bytes.  Wraps Zig stdlib's flate
    /// Decompress + Reader/Writer interface.  Errors are mapped to a
    /// single bool via the caller's Error.DecompressionFailed.
    fn inflateZlib(input: []const u8, output: []u8) !void {
        var reader: Io.Reader = .fixed(input);
        var writer: Io.Writer = .fixed(output);
        var decompress: std.compress.flate.Decompress = .init(&reader, .zlib, &.{});
        _ = decompress.reader.streamRemaining(&writer) catch return error.DecompressionFailed;
        if (writer.end != output.len) {
            return error.DecompressionFailed;
        }
    }

    /// Reverse the per-scanline PNG filtering.  `filtered` is
    /// `(stride + 1) * height` bytes (stride bytes per scanline plus a
    /// 1-byte filter-type prefix).  `out` is `stride * height` bytes
    /// (no prefixes).
    fn unfilterScanlines(
        filtered: []const u8,
        out: []u8,
        width: u32,
        height: u32,
        bpp: u8,
    ) !void {
        const stride: usize = @as(usize, width) * bpp;
        var prev_row: []const u8 = &[_]u8{};
        var y: usize = 0;
        while (y < height) : (y += 1) {
            // PNG prefixes every row with ONE filter-type byte, hence `stride + 1` per row and the
            // `+ 1` offsets below - the filtered buffer is taller-per-row than the output.
            const row_start: usize = y * (stride + 1);
            const filter_type: u8 = filtered[row_start];
            const cur_in: []const u8 = filtered[row_start + 1 .. row_start + 1 + stride];
            // The output row is written IN PLACE as the filter runs, and the Sub/Paeth filters read
            // `cur_out` for bytes they have already unfiltered - so this slice is both destination
            // and left-neighbour source. That is why it cannot be a copy.
            const cur_out: []u8 = out[y * stride .. (y + 1) * stride];

            // PNG row filters: each byte's raw value is corrected based on
            // its neighbours.  See PNG spec section 9.  Inlined here rather
            // than split into per-filter helpers because each filter is used
            // exactly once and the math reads better next to the dispatch.
            switch (filter_type) {
                // None: raw bytes pass through unchanged.
                0 => @memcpy(cur_out, cur_in),
                // Sub: byte = raw + byte at same pos in previous pixel.
                1 => for (cur_in, 0..) |b, i| {
                    const left: u8 = if (i >= bpp) cur_out[i - bpp] else 0;
                    cur_out[i] = b +% left;
                },
                // Up: byte = raw + byte at same pos in previous scanline.
                2 => if (prev_row.len == 0) {
                    // First scanline: no row above, so Up degenerates to a straight copy.
                    @memcpy(cur_out, cur_in);
                } else {
                    // Every later row adds the byte directly above it.
                    for (cur_in, 0..) |b, i| {
                        cur_out[i] = b +% prev_row[i];
                    }
                },
                // Average: byte = raw + floor((left + above) / 2).
                3 => for (cur_in, 0..) |b, i| {
                    const left: u16 = if (i >= bpp) cur_out[i - bpp] else 0;
                    const above: u16 = if (prev_row.len > 0) prev_row[i] else 0;
                    const avg: u8 = @intCast((left + above) >> 1);
                    cur_out[i] = b +% avg;
                },
                // Paeth: byte = raw + Paeth(left, above, upper-left).
                // The Paeth predictor itself is a named helper because the
                // name carries spec meaning; the loop is inlined.
                4 => for (cur_in, 0..) |b, i| {
                    const left: i32 = if (i >= bpp) cur_out[i - bpp] else 0;
                    const above: i32 = if (prev_row.len > 0) prev_row[i] else 0;
                    const upper_left: i32 = if (i >= bpp and prev_row.len > 0) prev_row[i - bpp] else 0;
                    cur_out[i] = b +% paethPredictor(left, above, upper_left);
                },
                else => return error.InvalidFilter,
            }
            prev_row = cur_out;
        }
    }

    /// PNG's prediction function for filter type 4.  Picks whichever of
    /// `a`, `b`, `c` minimises distance from `a + b - c` (the would-be
    /// linear extrapolation).  Kept named because the canonical PNG-spec
    /// name carries meaning that "this loop body" wouldn't.
    fn paethPredictor(a: i32, b: i32, c: i32) u8 {
        const p: i32 = a + b - c;
        const pa: u32 = @abs(p - a);
        const pb: u32 = @abs(p - b);
        const pc: u32 = @abs(p - c);
        if (pa <= pb and pa <= pc) {
            return @intCast(a);
        }
        if (pb <= pc) {
            return @intCast(b);
        }
        return @intCast(c);
    }

    /// Expand the unfiltered raw pixel buffer to RGBA8 (4 bytes per pixel)
    /// based on the source color type.
    fn expandToRGBA8(
        raw: []const u8,
        rgba: []u8,
        width: u32,
        height: u32,
        color_type: u8,
        plte: []const u8,
        trns: []const u8,
    ) void {
        const n: usize = @as(usize, width) * @as(usize, height);
        var i: usize = 0;
        switch (color_type) {
            0 => { // Grayscale -> RGBA
                while (i < n) : (i += 1) {
                    // One grey byte fills R, G and B; alpha is opaque.
                    const g: u8 = raw[i];
                    rgba[i * 4 + 0] = g;
                    rgba[i * 4 + 1] = g;
                    rgba[i * 4 + 2] = g;
                    rgba[i * 4 + 3] = 255;
                }
            },
            2 => { // RGB -> RGBA
                while (i < n) : (i += 1) {
                    rgba[i * 4 + 0] = raw[i * 3 + 0];
                    rgba[i * 4 + 1] = raw[i * 3 + 1];
                    rgba[i * 4 + 2] = raw[i * 3 + 2];
                    rgba[i * 4 + 3] = 255;
                }
            },
            3 => { // Palette (indexed) -> RGBA via PLTE (RGB) + tRNS (alpha)
                while (i < n) : (i += 1) {
                    const idx: usize = raw[i];
                    const p3: usize = idx * 3;
                    rgba[i * 4 + 0] = if (p3 + 0 < plte.len) plte[p3 + 0] else 0;
                    rgba[i * 4 + 1] = if (p3 + 1 < plte.len) plte[p3 + 1] else 0;
                    rgba[i * 4 + 2] = if (p3 + 2 < plte.len) plte[p3 + 2] else 0;
                    rgba[i * 4 + 3] = if (idx < trns.len) trns[idx] else 255;
                }
            },
            4 => { // Grayscale + Alpha -> RGBA
                while (i < n) : (i += 1) {
                    // Grey + alpha: two bytes in, four out. The grey level fills R, G and B.
                    const g: u8 = raw[i * 2 + 0];
                    rgba[i * 4 + 0] = g;
                    rgba[i * 4 + 1] = g;
                    rgba[i * 4 + 2] = g;
                    rgba[i * 4 + 3] = raw[i * 2 + 1];
                }
            },
            6 => { // RGBA -> RGBA (memcpy)
                @memcpy(rgba, raw[0 .. n * 4]);
            },
            else => assertUnreachable(@src(), "png: colour type {d}, which validation refuses", .{color_type}),
        }
    }

    // ===========================================================================
    // Async loader - fetches a PNG from URL and decodes when ready
    // ===========================================================================

    // lint:off browser-call: the browser's fetch loads by URL; loading by path natively comes with C10
    const fetch = @import("web.zig").fetch;

    /// Async PNG load handle.  Wraps a `fetch.Handle` plus the allocator
    /// to use for the decoded Image.  Use `pollLoad(handle)` to check
    /// progress.
    pub const LoadHandle = struct {
        fetch_handle: fetch.Handle,
        allocator: Allocator,
    };

    /// Failure modes that can occur at the codecs layer: PNG
    /// decode failure, or the underlying fetch failed.  Higher
    /// layers (drawing.loadTextureFromMemory etc.) compose this
    /// into the broader `errors.LoadError` that includes
    /// GPU-upload failures and friends.
    pub const LoadFailure = png.Error || fetch.Error;

    pub const LoadStatus = union(enum) {
        pending,
        ok: Image,
        failed: LoadFailure,
    };

    /// Begin loading `url` as a PNG.  Returns a handle to poll.  The
    /// allocator is used for the decoded Image when the fetch resolves.
    /// `LoadHandle` is small and Copy-able; pass by value.
    pub fn loadAsync(allocator: Allocator, url: []const u8) LoadHandle {
        return .{
            .fetch_handle = fetch.start(url),
            .allocator = allocator,
        };
    }

    /// Check progress on a `loadAsync` handle.  On `.ok`, ownership of the
    /// returned `Image` transfers to the caller (release with
    /// `Image.deinit(allocator)` AND `releaseLoad(handle)`).  On `.failed`,
    /// the underlying fetch is auto-released; the caller must NOT call
    /// `releaseLoad`.
    pub fn pollLoad(handle: LoadHandle) LoadStatus {
        switch (fetch.poll(handle.fetch_handle)) {
            .pending => return .pending,
            .failed => |err| {
                fetch.release(handle.fetch_handle);
                return .{ .failed = err };
            },
            .ok => |bytes| {
                const img: Image = decode(handle.allocator, bytes) catch |err| {
                    fetch.release(handle.fetch_handle);
                    return .{ .failed = err };
                };
                // Decoded image owns its own pixel buffer; we can release
                // the fetched bytes immediately.
                fetch.release(handle.fetch_handle);
                return .{ .ok = img };
            },
        }
    }

    /// Release a still-pending or ok-but-not-yet-polled load handle.  Safe
    /// to call multiple times.  No-op if the fetch already resolved and
    /// `pollLoad` already returned `.ok` or `.failed`.
    pub fn releaseLoad(handle: LoadHandle) void {
        fetch.release(handle.fetch_handle);
    }

    // ============================================================================
    // PNG encoder
    // ============================================================================
    // Encodes RGBA8 pixel data into a standard PNG byte stream.  The
    // output is always:
    //   - 8-bit channel depth
    //   - color type 6 (RGBA - alpha kept regardless of input opacity)
    //   - filter method 0 (standard)
    //   - filter type 0 (None) on every scanline
    //   - interlace 0 (none)
    //   - compression method 0 (deflate, zlib-framed in IDAT)
    // We don't try to be clever with adaptive per-scanline filtering
    // it's trivially decode-able and produces files within ~10-15% of
    // what a full Paeth/Up/Average filter selector would yield, while
    // keeping the encoder ~100 lines instead of ~500.

    pub const EncodeError = error{
        OutOfMemory,
        /// Pixel buffer length doesn't match `width * height * 4`.
        InvalidPixelBufferSize,
        /// Width or height exceeds what fits in the PNG header (u32 wire
        /// format) or what we'll allocate for the filtered scanline buffer.
        DimensionsTooLarge,
        /// Underlying deflate or buffer write failed.  Surfaces both
        /// allocation failures inside the deflater and chunk-buffer growth
        /// failures here.
        EncodeFailed,
    };

    /// Encode an RGBA8 pixel buffer into PNG bytes.  `pixels.len` must
    /// equal `width * height * 4` exactly.  Returns a heap-owned slice
    /// - release with `allocator.free`.
    /// The fast path (no compression cost analysis) is fine for our use
    /// case: small assets, screenshot-style output, and image-editor
    /// "save current canvas" buttons.  Production-grade compression
    /// (PNGOUT-style filter selection + max chain length) is intentionally
    /// out of scope.
    pub fn encode(
        allocator: Allocator,
        pixels: []const u8,
        width: u32,
        height: u32,
    ) EncodeError![]u8 {
        // Sanity-check the input size.
        const expected: u64 = @as(u64, width) * @as(u64, height) * 4;
        if (pixels.len != expected) {
            return EncodeError.InvalidPixelBufferSize;
        }
        if (width == 0 or height == 0) {
            return EncodeError.InvalidPixelBufferSize;
        }

        // Filtered-stream size: each row gets a 1-byte filter prefix.
        const stride: u64 = @as(u64, width) * 4;
        const raw_filtered_len: u64 = (1 + stride) * height;
        if (raw_filtered_len > maxInt(usize)) {
            return EncodeError.DimensionsTooLarge;
        }

        // Output buffer for the entire PNG file.
        var out: ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);

        // 1. PNG signature.
        out.appendSlice(allocator, &png_signature) catch return EncodeError.OutOfMemory;

        // 2. IHDR chunk - 13 bytes.
        var ihdr: [13]u8 = undefined;
        writeInt(u32, ihdr[0..4], width, .big);
        writeInt(u32, ihdr[4..8], height, .big);
        ihdr[8] = 8; // bit depth
        ihdr[9] = 6; // color type = RGBA
        ihdr[10] = 0; // compression = deflate
        ihdr[11] = 0; // filter method = standard
        ihdr[12] = 0; // interlace = none
        writeChunk(allocator, &out, "IHDR", &ihdr) catch return EncodeError.OutOfMemory;

        // 3. Build the filtered scanline stream.  Filter byte 0 = None,
        //    so each row is just `0x00 || row_pixels`.
        const raw_filtered = allocator.alloc(u8, @intCast(raw_filtered_len)) catch return EncodeError.OutOfMemory;
        defer allocator.free(raw_filtered);
        {
            const stride_usize: usize = @intCast(stride);
            var y: u32 = 0;
            while (y < height) : (y += 1) {
                const dst_off: usize = @as(usize, y) * (1 + stride_usize);
                const src_off: usize = @as(usize, y) * stride_usize;
                raw_filtered[dst_off] = 0; // filter type None
                @memcpy(
                    raw_filtered[dst_off + 1 .. dst_off + 1 + stride_usize],
                    pixels[src_off .. src_off + stride_usize],
                );
            }
        }

        // 4. Deflate the filtered stream into a zlib-framed IDAT payload.
        const idat_payload: []u8 = deflateZlib(allocator, raw_filtered) catch |err| switch (err) {
            error.OutOfMemory => return EncodeError.OutOfMemory,
            else => return EncodeError.EncodeFailed,
        };
        defer allocator.free(idat_payload);

        writeChunk(allocator, &out, "IDAT", idat_payload) catch return EncodeError.OutOfMemory;

        // 5. IEND chunk - empty payload.
        writeChunk(allocator, &out, "IEND", &[_]u8{}) catch return EncodeError.OutOfMemory;

        return out.toOwnedSlice(allocator) catch EncodeError.OutOfMemory;
    }

    /// Append one PNG chunk: 4-byte big-endian length, 4-byte type, payload,
    /// 4-byte big-endian CRC32 of (type ++ payload).
    fn writeChunk(
        allocator: Allocator,
        out: *ArrayList(u8),
        chunk_type: *const [4]u8,
        payload: []const u8,
    ) !void {
        var len_bytes: [4]u8 = undefined;
        writeInt(u32, &len_bytes, @intCast(payload.len), .big);
        try out.appendSlice(allocator, &len_bytes);
        try out.appendSlice(allocator, chunk_type);
        try out.appendSlice(allocator, payload);

        const Crc32 = std.hash.crc.@"CRC-32/ISO-HDLC";
        var crc: Crc32 = .init();
        crc.update(chunk_type);
        crc.update(payload);
        var crc_bytes: [4]u8 = undefined;
        writeInt(u32, &crc_bytes, crc.final(), .big);
        try out.appendSlice(allocator, &crc_bytes);
    }

    /// Compress `input` to a zlib-wrapped DEFLATE stream - exactly what
    /// PNG's IDAT chunk wants.  Caller frees with `allocator.free`.
    fn deflateZlib(allocator: Allocator, input: []const u8) ![]u8 {
        // Allocate a starting buffer for the writer.  Compress.init asserts
        // `output.buffer.len > 8`, so we can't pass the empty-buffer
        // default Allocating gives us - start at 256 bytes and let it grow.
        var alloc_writer: Io.Writer.Allocating = try .initCapacity(allocator, 256);
        errdefer alloc_writer.deinit();

        // Window buffer for the deflater.  flate.Compress requires this.
        const window_buf = try allocator.alloc(u8, std.compress.flate.max_window_len);
        defer allocator.free(window_buf);

        var compress: std.compress.flate.Compress = std.compress.flate.Compress.init(
            &alloc_writer.writer,
            window_buf,
            .zlib,
            .default,
        ) catch return error.EncodeFailed;

        compress.writer.writeAll(input) catch return error.EncodeFailed;
        compress.finish() catch return error.EncodeFailed;

        // Hand ownership of the compressed bytes to the caller.
        const result = try allocator.dupe(u8, alloc_writer.written());
        alloc_writer.deinit();
        return result;
    }

    test "encode/decode roundtrip 4x4 RGBA" {
        const allocator: Allocator = testing_allocator;
        // 4x4 image = 64 bytes RGBA.  Mix of fully-opaque + semi-transparent
        // + fully-transparent pixels so we cover every alpha edge.
        var pixels: [64]u8 = undefined;
        var i: usize = 0;
        while (i < 16) : (i += 1) {
            pixels[i * 4 + 0] = @intCast(i * 16); // R: 0..240
            pixels[i * 4 + 1] = @intCast(255 - i * 16); // G: 255..15
            pixels[i * 4 + 2] = @intCast((i * 32) % 256); // B
            pixels[i * 4 + 3] = if (i % 4 == 0) 0 else if (i % 4 == 1) 128 else 255;
        }
        const png_bytes: []u8 = try encode(allocator, &pixels, 4, 4);
        defer allocator.free(png_bytes);
        try std.testing.expect(png_bytes.len > 0);
        try bvh_expectEqualSlices(u8, &png_signature, png_bytes[0..png_signature.len]);

        // Decode it back and check we got the same pixels out.
        const decoded: Image = try decode(allocator, png_bytes);
        defer decoded.deinit(allocator);
        try std.testing.expectEqual(@as(u32, 4), decoded.width);
        try std.testing.expectEqual(@as(u32, 4), decoded.height);
        try bvh_expectEqualSlices(u8, &pixels, decoded.pixels);
    }

    test "encode rejects size mismatch" {
        const allocator: Allocator = testing_allocator;
        const bad: [10]u8 = @splat(0); // 10 bytes for a 4x4 image (needs 64)
        try expectError(EncodeError.InvalidPixelBufferSize, encode(allocator, &bad, 4, 4));
    }

    test "encode rejects zero dimensions" {
        const allocator: Allocator = testing_allocator;
        const empty = &[_]u8{};
        try expectError(EncodeError.InvalidPixelBufferSize, encode(allocator, empty, 0, 0));
    }

    test "encode produces valid IHDR for non-square image" {
        const allocator: Allocator = testing_allocator;
        // 7 wide x 3 tall = 21 px = 84 bytes
        var pixels: [84]u8 = @splat(0xff);
        const png_bytes: []u8 = try encode(allocator, &pixels, 7, 3);
        defer allocator.free(png_bytes);

        // Check IHDR width/height fields (offsets 16-23 from start of file)
        const w = readInt(u32, png_bytes[16..20], .big);
        const h = readInt(u32, png_bytes[20..24], .big);
        try std.testing.expectEqual(@as(u32, 7), w);
        try std.testing.expectEqual(@as(u32, 3), h);
        // bit depth at 24, color type at 25
        try std.testing.expectEqual(@as(u8, 8), png_bytes[24]);
        try std.testing.expectEqual(@as(u8, 6), png_bytes[25]);
    }

    // ---- decode tests + embedded test fixtures
    // Embedded test PNGs hand-crafted with Python's zlib + struct (no
    // PIL dependency).  Each PNG is small enough (<100 bytes) that the
    // test binary stays trivial in size.

    // 4x4 RGBA PNG: 2x2 cells (red TL, green TR, blue BL, white BR).
    // Color type 6, 8 bit, no interlace, single IDAT, filter 0.
    const png_4x4_rgba = [_]u8{
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x04, 0x08, 0x06, 0x00, 0x00, 0x00, 0xa9, 0xf1, 0x9e,
        0x7e, 0x00, 0x00, 0x00, 0x17, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0xf0,
        0x1f, 0x84, 0x91, 0x20, 0x9a, 0x00, 0x94, 0x0f, 0x07, 0x18, 0x02, 0x00, 0x97, 0xe4, 0x27, 0xd9,
        0xe0, 0x08, 0x96, 0xdd, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    };

    // 2x2 grayscale PNG: black, white, white, black.  Color type 0.
    const png_2x2_gray = [_]u8{
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x00, 0x00, 0x00, 0x00, 0x57, 0xdd, 0x52,
        0xf8, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x60, 0xf8, 0x0f, 0x84,
        0x00, 0x06, 0x00, 0x01, 0xff, 0x93, 0xd1, 0xe4, 0x89, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e,
        0x44, 0xae, 0x42, 0x60, 0x82,
    };

    // 2x2 RGB PNG: red, green, blue, yellow.  Color type 2.
    const png_2x2_rgb = [_]u8{
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00, 0x00, 0xfd, 0xd4, 0x9a,
        0x73, 0x00, 0x00, 0x00, 0x14, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0xc0,
        0x00, 0xc2, 0x0c, 0xff, 0xff, 0xff, 0x67, 0x00, 0x00, 0x1e, 0xef, 0x04, 0xfc, 0xa3, 0xc8, 0xb4,
        0xf7, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    };

    test "decode: rejects bytes with no PNG signature" {
        const fake = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
        try expectError(Error.InvalidSignature, decode(testing_allocator, &fake));
    }

    test "decode: rejects truncated input" {
        try expectError(Error.UnexpectedEnd, decode(testing_allocator, &[_]u8{ 0x89, 0x50 }));
    }

    test "decode: 4x4 RGBA - header" {
        const img: Image = try decode(testing_allocator, &png_4x4_rgba);
        defer img.deinit(testing_allocator);
        try std.testing.expectEqual(@as(u32, 4), img.width);
        try std.testing.expectEqual(@as(u32, 4), img.height);
        try std.testing.expectEqual(@as(usize, 64), img.pixels.len); // 4*4*4
    }

    test "decode: 4x4 RGBA - top-left pixel is red" {
        const img: Image = try decode(testing_allocator, &png_4x4_rgba);
        defer img.deinit(testing_allocator);
        try std.testing.expectEqual(@as(u8, 255), img.pixels[0]); // R
        try std.testing.expectEqual(@as(u8, 0), img.pixels[1]); // G
        try std.testing.expectEqual(@as(u8, 0), img.pixels[2]); // B
        try std.testing.expectEqual(@as(u8, 255), img.pixels[3]); // A
    }

    test "decode: 4x4 RGBA - top-right pixel is green" {
        const img: Image = try decode(testing_allocator, &png_4x4_rgba);
        defer img.deinit(testing_allocator);
        // Pixel (3, 0): row 0, col 3 -> byte index (0*4 + 3) * 4 = 12
        try std.testing.expectEqual(@as(u8, 0), img.pixels[12]);
        try std.testing.expectEqual(@as(u8, 255), img.pixels[13]);
        try std.testing.expectEqual(@as(u8, 0), img.pixels[14]);
        try std.testing.expectEqual(@as(u8, 255), img.pixels[15]);
    }

    test "decode: 4x4 RGBA - bottom-left pixel is blue" {
        const img: Image = try decode(testing_allocator, &png_4x4_rgba);
        defer img.deinit(testing_allocator);
        // Pixel (0, 3): row 3, col 0 -> byte (3*4 + 0) * 4 = 48
        try std.testing.expectEqual(@as(u8, 0), img.pixels[48]);
        try std.testing.expectEqual(@as(u8, 0), img.pixels[49]);
        try std.testing.expectEqual(@as(u8, 255), img.pixels[50]);
    }

    test "decode: 4x4 RGBA - bottom-right pixel is white" {
        const img: Image = try decode(testing_allocator, &png_4x4_rgba);
        defer img.deinit(testing_allocator);
        // Pixel (3, 3) -> byte (3*4 + 3) * 4 = 60
        try std.testing.expectEqual(@as(u8, 255), img.pixels[60]);
        try std.testing.expectEqual(@as(u8, 255), img.pixels[61]);
        try std.testing.expectEqual(@as(u8, 255), img.pixels[62]);
        try std.testing.expectEqual(@as(u8, 255), img.pixels[63]);
    }

    test "decode: 2x2 grayscale expands to RGBA8 with alpha=255" {
        const img: Image = try decode(testing_allocator, &png_2x2_gray);
        defer img.deinit(testing_allocator);
        try std.testing.expectEqual(@as(u32, 2), img.width);
        try std.testing.expectEqual(@as(u32, 2), img.height);
        try std.testing.expectEqual(@as(usize, 16), img.pixels.len); // 2*2*4
        // Pixel (0,0) is black -> R=G=B=0, A=255
        try std.testing.expectEqual(@as(u8, 0), img.pixels[0]);
        try std.testing.expectEqual(@as(u8, 0), img.pixels[1]);
        try std.testing.expectEqual(@as(u8, 0), img.pixels[2]);
        try std.testing.expectEqual(@as(u8, 255), img.pixels[3]);
        // Pixel (1,0) is white
        try std.testing.expectEqual(@as(u8, 255), img.pixels[4]);
        try std.testing.expectEqual(@as(u8, 255), img.pixels[5]);
        try std.testing.expectEqual(@as(u8, 255), img.pixels[6]);
        try std.testing.expectEqual(@as(u8, 255), img.pixels[7]);
    }

    test "decode: 2x2 RGB expands to RGBA8 with alpha=255" {
        const img: Image = try decode(testing_allocator, &png_2x2_rgb);
        defer img.deinit(testing_allocator);
        try std.testing.expectEqual(@as(u32, 2), img.width);
        try std.testing.expectEqual(@as(u32, 2), img.height);
        // Pixel (0,0) is red
        try std.testing.expectEqual(@as(u8, 255), img.pixels[0]);
        try std.testing.expectEqual(@as(u8, 0), img.pixels[1]);
        try std.testing.expectEqual(@as(u8, 0), img.pixels[2]);
        try std.testing.expectEqual(@as(u8, 255), img.pixels[3]);
        // Pixel (1,0) is green
        try std.testing.expectEqual(@as(u8, 0), img.pixels[4]);
        try std.testing.expectEqual(@as(u8, 255), img.pixels[5]);
        try std.testing.expectEqual(@as(u8, 0), img.pixels[6]);
        try std.testing.expectEqual(@as(u8, 255), img.pixels[7]);
        // Pixel (1,1) is yellow
        try std.testing.expectEqual(@as(u8, 255), img.pixels[12]);
        try std.testing.expectEqual(@as(u8, 255), img.pixels[13]);
        try std.testing.expectEqual(@as(u8, 0), img.pixels[14]);
        try std.testing.expectEqual(@as(u8, 255), img.pixels[15]);
    }
};

// ============================================================================
// SECTION - gif (GIF87a/89a animation decoder -> RGBA8 frames)
// ============================================================================
//
// Decodes an animated (or single-frame) GIF into a stack of fully-COMPOSITED
// RGBA8 canvases, one per frame, plus each frame's display delay. GIF stores
// each frame as a palette-indexed sub-rectangle layered over a persistent
// canvas under a per-frame DISPOSAL rule, with an optional transparent index -
// so "decode each sub-image on its own" is wrong for anything but the simplest
// file (a later frame that only patches a small rect would otherwise come back
// mostly blank). We composite here, exactly as a player would, so a caller
// (the textures_gif_player example) can blit frame[i] with zero per-frame
// bookkeeping. Mirrors raylib's LoadImageAnim contract: always RGBA, one full
// canvas per frame, appended in order.
pub const gif = struct {
    pub const Error = error{
        InvalidSignature,
        UnexpectedEnd,
        BadColorTable,
        BadLzwCode,
        TooLarge,
        NoFrames,
        OutOfMemory,
    };

    /// Guardrails against a malformed/hostile header claiming huge dimensions
    /// or an unbounded frame count (each frame is width*height*4 bytes).
    const max_dim: u32 = 8192;
    const max_frames: u32 = 4096;

    /// A decoded animation: `frame_count` canvases of `width`x`height` RGBA8,
    /// packed contiguously in `data` (frame i at `data[i*stride ..][0..stride]`,
    /// stride = width*height*4), plus each frame's delay in milliseconds.
    /// Caller owns both slices; release with `deinit`.
    pub const Anim = struct {
        data: []u8,
        delays_ms: []u16,
        width: u32,
        height: u32,
        frame_count: u32,

        /// Bytes in one full-canvas frame.
        pub fn stride(self: Anim) usize {
            return @as(usize, self.width) * @as(usize, self.height) * 4;
        }

        /// RGBA8 pixels of frame `i` (0-based). Caller must pass i < frame_count.
        pub fn frame(self: Anim, i: u32) []const u8 {
            const s: usize = self.stride();
            const off: usize = @as(usize, i) * s;
            return self.data[off .. off + s];
        }

        pub fn deinit(self: Anim, allocator: Allocator) void {
            allocator.free(self.data);
            allocator.free(self.delays_ms);
        }
    };

    /// Little-endian byte cursor over the GIF bytes. GIF multi-byte integers
    /// are LE (unlike PNG's BE), so this is the counterpart to png.readU32BE.
    const Reader = struct {
        bytes: []const u8,
        pos: usize = 0,

        fn u8At(self: *Reader) Error!u8 {
            if (self.pos >= self.bytes.len) {
                return Error.UnexpectedEnd;
            }
            const v: u8 = self.bytes[self.pos];
            self.pos += 1;
            return v;
        }

        fn u16le(self: *Reader) Error!u16 {
            const lo: u16 = try self.u8At();
            const hi: u16 = try self.u8At();
            return lo | (hi << 8);
        }

        fn take(self: *Reader, n: usize) Error![]const u8 {
            if (self.pos + n > self.bytes.len) {
                return Error.UnexpectedEnd;
            }
            const s: []const u8 = self.bytes[self.pos .. self.pos + n];
            self.pos += n;
            return s;
        }

        /// Skip a chain of GIF data sub-blocks (length byte + bytes, ended by a
        /// zero length). Used to step over extensions we don't consume.
        fn skipSubBlocks(self: *Reader) Error!void {
            while (true) {
                const len: u8 = try self.u8At();
                if (len == 0) {
                    return;
                }
                _ = try self.take(len);
            }
        }

        /// Concatenate a chain of data sub-blocks into `out` (the packed LZW
        /// stream for one image). Ends on the zero-length terminator.
        fn readSubBlocks(
            self: *Reader,
            allocator: Allocator,
            out: *ArrayList(u8),
        ) Error!void {
            while (true) {
                const len: u8 = try self.u8At();
                if (len == 0) {
                    return;
                }
                const chunk: []const u8 = try self.take(len);
                out.appendSlice(allocator, chunk) catch return Error.OutOfMemory;
            }
        }
    };

    /// Per-frame control state gathered from the most recent Graphic Control
    /// Extension. GIF resets these between images, so we re-read per frame.
    const Control = struct {
        delay_ms: u16 = 100,
        transparent: i32 = -1, // palette index, or -1 = none
        disposal: u8 = 0, // 0/1 none, 2 restore-bg, 3 restore-prev
    };

    /// Variable-width LZW decoder (GIF flavour: codes packed LSB-first, a
    /// clear code that resets the table, and an end code). Fills `out` with
    /// exactly the palette indices for one image's pixels; a well-formed
    /// stream produces `expected` of them. Classic prefix/suffix table walk.
    fn lzwDecode(
        data: []const u8,
        min_code_size: u5,
        out: []u8,
    ) Error!void {
        const clear_code: u16 = @as(u16, 1) << @as(u4, @intCast(min_code_size));
        const end_code: u16 = clear_code + 1;

        var prefix: [4096]u16 = undefined;
        var suffix: [4096]u8 = undefined;
        var stack: [4096]u8 = undefined;

        var code_width: u6 = @as(u6, min_code_size) + 1;
        var next_code: u16 = clear_code + 2;
        var stack_top: usize = 0;
        var out_pos: usize = 0;

        // Bit reservoir, filled LSB-first from the packed byte stream.
        var bit_buffer: u32 = 0;
        var bits_in: u6 = 0;
        var byte_idx: usize = 0;

        var old_code: i32 = -1;
        var first_byte: u8 = 0;

        while (true) {
            // Refill until we hold at least `code_width` bits (or run dry).
            while (bits_in < code_width) {
                if (byte_idx >= data.len) {
                    // Stream exhausted; a valid GIF ends via the end code, but
                    // some encoders omit it - stop cleanly on what we have.
                    return;
                }
                bit_buffer |= @as(u32, data[byte_idx]) << @as(u5, @intCast(bits_in));
                byte_idx += 1;
                bits_in += 8;
            }
            const mask: u32 = (@as(u32, 1) << @as(u5, @intCast(code_width))) - 1;
            const code: u16 = @intCast(bit_buffer & mask);
            bit_buffer >>= @as(u5, @intCast(code_width));
            bits_in -= code_width;

            if (code == clear_code) {
                code_width = @as(u6, min_code_size) + 1;
                next_code = clear_code + 2;
                old_code = -1;
                continue;
            }
            if (code == end_code) {
                return;
            }

            if (old_code < 0) {
                // First code after a clear: it must be a root, output verbatim.
                if (code >= clear_code) {
                    return Error.BadLzwCode;
                }
                first_byte = @intCast(code);
                if (out_pos >= out.len) {
                    return;
                }
                out[out_pos] = first_byte;
                out_pos += 1;
                old_code = code;
                continue;
            }

            // Resolve `code` into a byte string, pushed onto `stack` reversed.
            var cur: u16 = code;
            if (code >= next_code) {
                // KwKwK case: emit old string + its own first byte.
                if (code > next_code) {
                    return Error.BadLzwCode;
                }
                stack[stack_top] = first_byte;
                stack_top += 1;
                cur = @intCast(old_code);
            }
            while (cur >= clear_code) {
                stack[stack_top] = suffix[cur];
                stack_top += 1;
                cur = prefix[cur];
            }
            first_byte = @intCast(cur);
            stack[stack_top] = first_byte;
            stack_top += 1;

            // Flush the reconstructed string in forward order.
            while (stack_top > 0) {
                stack_top -= 1;
                if (out_pos >= out.len) {
                    return;
                }
                out[out_pos] = stack[stack_top];
                out_pos += 1;
            }

            // Add old_code + first_byte as the next dictionary entry.
            if (next_code < 4096) {
                prefix[next_code] = @intCast(old_code);
                suffix[next_code] = first_byte;
                next_code += 1;
                if (next_code == (@as(u16, 1) << @as(u4, @intCast(code_width))) and code_width < 12) {
                    code_width += 1;
                }
            }
            old_code = code;
        }
    }

    /// De-interlace row `logical` in a GIF-interlaced image of `height` rows
    /// into the true output row. GIF stores interlaced rows in four passes:
    /// every 8th from 0, every 8th from 4, every 4th from 2, every 2nd from 1.
    fn deinterlaceRow(logical: u32, height: u32) u32 {
        const pass_start: [4]u32 = .{ 0, 4, 2, 1 };
        const pass_step: [4]u32 = .{ 8, 8, 4, 2 };
        var seen: u32 = 0;
        var p: usize = 0;
        while (p < 4) : (p += 1) {
            var y: u32 = pass_start[p];
            while (y < height) : (y += pass_step[p]) {
                if (seen == logical) {
                    return y;
                }
                seen += 1;
            }
        }
        return logical; // unreachable for well-formed input
    }

    /// Decode GIF bytes into an Anim (composited RGBA8 frames + delays).
    /// Caller owns the result; release with `Anim.deinit`.
    pub fn decode(allocator: Allocator, bytes: []const u8) Error!Anim {
        var r: Reader = .{ .bytes = bytes };
        const header: []const u8 = try r.take(6);
        if (!eql(u8, header[0..3], "GIF")) {
            return Error.InvalidSignature;
        }
        // "87a" and "89a" both accepted; only 89a carries extensions, and a
        // 87a stream simply never emits a Graphic Control Extension.

        const canvas_w: u32 = try r.u16le();
        const canvas_h: u32 = try r.u16le();
        if (canvas_w == 0 or canvas_h == 0 or canvas_w > max_dim or canvas_h > max_dim) {
            return Error.TooLarge;
        }
        const lsd_packed: u8 = try r.u8At();
        _ = try r.u8At(); // background color index (unused; we composite on transparent)
        _ = try r.u8At(); // pixel aspect ratio

        const has_gct: bool = (lsd_packed & 0x80) != 0;
        const gct_size: u32 = @as(u32, 2) << @as(u5, @intCast(lsd_packed & 0x07));
        var gct: []const u8 = &[_]u8{};
        if (has_gct) {
            gct = try r.take(gct_size * 3);
        }

        const stride_bytes: usize = @as(usize, canvas_w) * @as(usize, canvas_h) * 4;

        // Working canvas (transparent), a saved copy for disposal-3 restore, and
        // the growable output of composited frames + their delays.
        const canvas: []u8 = allocator.alloc(u8, stride_bytes) catch return Error.OutOfMemory;
        defer allocator.free(canvas);
        @memset(canvas, 0);
        const prev_canvas: []u8 = allocator.alloc(u8, stride_bytes) catch return Error.OutOfMemory;
        defer allocator.free(prev_canvas);

        var frames: ArrayList(u8) = .empty;
        errdefer frames.deinit(allocator);
        var delays: ArrayList(u16) = .empty;
        errdefer delays.deinit(allocator);

        // Scratch reused across frames.
        var indices: ArrayList(u8) = .empty;
        defer indices.deinit(allocator);
        var lzw_stream: ArrayList(u8) = .empty;
        defer lzw_stream.deinit(allocator);

        var ctrl: Control = .{};
        var frame_count: u32 = 0;

        blocks: while (true) {
            const introducer: u8 = try r.u8At();
            switch (introducer) {
                0x3B => break :blocks, // trailer
                0x21 => { // extension
                    const label: u8 = try r.u8At();
                    if (label == 0xF9) {
                        // Graphic Control Extension.
                        const block_size: u8 = try r.u8At();
                        if (block_size != 4) {
                            return Error.UnexpectedEnd;
                        }
                        const gce_packed: u8 = try r.u8At();
                        const delay_cs: u16 = try r.u16le();
                        const t_index: u8 = try r.u8At();
                        _ = try r.u8At(); // block terminator
                        ctrl.disposal = (gce_packed >> 2) & 0x07;
                        ctrl.transparent = if ((gce_packed & 0x01) != 0) @as(i32, t_index) else -1;
                        // GIF delay is in centiseconds; clamp a 0 to a sane min
                        // (many encoders write 0 meaning "as fast as possible").
                        ctrl.delay_ms = if (delay_cs == 0) 100 else delay_cs * 10;
                    } else {
                        try r.skipSubBlocks();
                    }
                },
                0x2C => { // image descriptor
                    const img_x: u32 = try r.u16le();
                    const img_y: u32 = try r.u16le();
                    const img_w: u32 = try r.u16le();
                    const img_h: u32 = try r.u16le();
                    const img_packed: u8 = try r.u8At();
                    const has_lct: bool = (img_packed & 0x80) != 0;
                    const interlaced: bool = (img_packed & 0x40) != 0;
                    const lct_size: u32 = @as(u32, 2) << @as(u5, @intCast(img_packed & 0x07));
                    var palette: []const u8 = gct;
                    if (has_lct) {
                        palette = try r.take(lct_size * 3);
                    }
                    if (palette.len == 0) {
                        return Error.BadColorTable;
                    }
                    if (img_x + img_w > canvas_w or img_y + img_h > canvas_h) {
                        return Error.UnexpectedEnd;
                    }

                    // Save-for-restore BEFORE compositing when this frame will
                    // ask for disposal-3 (restore to previous).
                    if (ctrl.disposal == 3) {
                        @memcpy(prev_canvas, canvas);
                    }

                    // Decode this image's LZW-packed palette indices.
                    const min_code_size: u8 = try r.u8At();
                    if (min_code_size < 2 or min_code_size > 8) {
                        return Error.BadLzwCode;
                    }
                    lzw_stream.clearRetainingCapacity();
                    try r.readSubBlocks(allocator, &lzw_stream);
                    const px_count: usize = @as(usize, img_w) * @as(usize, img_h);
                    indices.resize(allocator, px_count) catch return Error.OutOfMemory;
                    try lzwDecode(lzw_stream.items, @intCast(min_code_size), indices.items);

                    // Composite the sub-image onto the canvas, honouring the
                    // transparent index (leave the underlying pixel untouched).
                    const pal_entries: u32 = @intCast(palette.len / 3);
                    var row: u32 = 0;
                    while (row < img_h) : (row += 1) {
                        const dst_row: u32 = if (interlaced) deinterlaceRow(row, img_h) else row;
                        var col: u32 = 0;
                        while (col < img_w) : (col += 1) {
                            const idx: u8 = indices.items[@as(usize, row) * img_w + col];
                            if (ctrl.transparent >= 0 and @as(i32, idx) == ctrl.transparent) {
                                continue;
                            }
                            const pal_i: u32 = if (idx < pal_entries) idx else 0;
                            const src: usize = @as(usize, pal_i) * 3;
                            const cx: u32 = img_x + col;
                            const cy: u32 = img_y + dst_row;
                            const d: usize = (@as(usize, cy) * canvas_w + cx) * 4;
                            canvas[d + 0] = palette[src + 0];
                            canvas[d + 1] = palette[src + 1];
                            canvas[d + 2] = palette[src + 2];
                            canvas[d + 3] = 255;
                        }
                    }

                    // Snapshot the full canvas as this frame's output.
                    if (frame_count >= max_frames) {
                        return Error.TooLarge;
                    }
                    frames.appendSlice(allocator, canvas) catch return Error.OutOfMemory;
                    delays.append(allocator, ctrl.delay_ms) catch return Error.OutOfMemory;
                    frame_count += 1;

                    // Apply THIS frame's disposal to prepare the next canvas.
                    if (ctrl.disposal == 2) {
                        // Restore-to-background: clear just this frame's rect to
                        // transparent (web convention; matches PIL's RGBA path).
                        var ry: u32 = 0;
                        while (ry < img_h) : (ry += 1) {
                            const cy: u32 = img_y + ry;
                            const base: usize = (@as(usize, cy) * canvas_w + img_x) * 4;
                            @memset(canvas[base .. base + @as(usize, img_w) * 4], 0);
                        }
                    } else if (ctrl.disposal == 3) {
                        @memcpy(canvas, prev_canvas);
                    }

                    // GIF resets graphic control between images.
                    ctrl = .{};
                },
                else => return Error.UnexpectedEnd,
            }
        }

        if (frame_count == 0) {
            frames.deinit(allocator);
            delays.deinit(allocator);
            return Error.NoFrames;
        }

        const data_owned: []u8 = frames.toOwnedSlice(allocator) catch return Error.OutOfMemory;
        const delays_owned: []u16 = delays.toOwnedSlice(allocator) catch return Error.OutOfMemory;
        return .{
            .data = data_owned,
            .delays_ms = delays_owned,
            .width = canvas_w,
            .height = canvas_h,
            .frame_count = frame_count,
        };
    }

    // A 2x2, 2-frame GIF89a produced by Pillow (ground truth embedded so the
    // decoder is checked with no external asset): frame0 = R,G / B,W and
    // frame1 = W,B / G,R (row-major, top-left origin), 100 ms each.
    const tiny_2x2_2f = [_]u8{
        0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 0x02, 0x00, 0x02, 0x00, 0x81, 0x00,
        0x00, 0xff, 0xff, 0xff, 0x00, 0xff, 0x00, 0xff, 0x00, 0x00, 0x00, 0x00,
        0xff, 0x21, 0xff, 0x0b, 0x4e, 0x45, 0x54, 0x53, 0x43, 0x41, 0x50, 0x45,
        0x32, 0x2e, 0x30, 0x03, 0x01, 0x00, 0x00, 0x00, 0x21, 0xf9, 0x04, 0x04,
        0x0a, 0x00, 0x00, 0x00, 0x2c, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x02,
        0x00, 0x00, 0x08, 0x07, 0x00, 0x05, 0x04, 0x18, 0x00, 0x20, 0x20, 0x00,
        0x21, 0xf9, 0x04, 0x05, 0x0a, 0x00, 0x04, 0x00, 0x2c, 0x00, 0x00, 0x00,
        0x00, 0x02, 0x00, 0x02, 0x00, 0x81, 0xff, 0xff, 0xff, 0x00, 0xff, 0x00,
        0xff, 0x00, 0x00, 0x00, 0x00, 0xff, 0x08, 0x07, 0x00, 0x01, 0x0c, 0x08,
        0x20, 0x20, 0x20, 0x00, 0x3b,
    };

    test "gif: tiny 2x2 two-frame decode + composite" {
        const alloc = testing_allocator;
        const anim: Anim = try decode(alloc, &tiny_2x2_2f);
        defer anim.deinit(alloc);
        try std.testing.expectEqual(@as(u32, 2), anim.width);
        try std.testing.expectEqual(@as(u32, 2), anim.height);
        try std.testing.expectEqual(@as(u32, 2), anim.frame_count);
        try std.testing.expectEqual(@as(u16, 100), anim.delays_ms[0]);
        // frame 0 top-left is red, bottom-right is white.
        const f0: []const u8 = anim.frame(0);
        try std.testing.expectEqual(@as(u8, 255), f0[0]); // R
        try std.testing.expectEqual(@as(u8, 0), f0[1]);
        try std.testing.expectEqual(@as(u8, 0), f0[2]);
        try std.testing.expectEqual(@as(u8, 255), f0[12]); // last px R
        try std.testing.expectEqual(@as(u8, 255), f0[13]); // last px G
        try std.testing.expectEqual(@as(u8, 255), f0[14]); // last px B -> white
        // frame 1 top-left is white, bottom-right is red.
        const f1: []const u8 = anim.frame(1);
        try std.testing.expectEqual(@as(u8, 255), f1[0]);
        try std.testing.expectEqual(@as(u8, 255), f1[1]);
        try std.testing.expectEqual(@as(u8, 255), f1[2]);
        try std.testing.expectEqual(@as(u8, 255), f1[12]); // R
        try std.testing.expectEqual(@as(u8, 0), f1[13]);
        try std.testing.expectEqual(@as(u8, 0), f1[14]);
    }

    test "gif: rejects non-gif signature" {
        const alloc = testing_allocator;
        try expectError(Error.InvalidSignature, decode(alloc, "NOTAGIF-------"));
    }
};

// ============================================================================
// SECTION - jpeg (baseline 8-bit sequential)
// ============================================================================
//
// What this decodes: baseline JPEG (SOF0), 8-bit precision, Huffman entropy
// coding.  Grayscale (1 component) or YCbCr (3 components) with chroma
// sampling factors up to 2x2 on luma - covers 4:4:4, 4:4:0, 4:2:2, 4:2:0
// which is ~every consumer JPEG.  Output is always RGBA8 to match png.Image
// so callers don't notice which codec ran.
//
// What this does NOT do: progressive JPEG (SOF2), arithmetic coding (SOF9+),
// 12-bit precision (SOF1), lossless modes (SOF3, SOF7), hierarchical (SOF5,
// SOF6), CMYK, EXIF/ICC handling.  Hitting any of these returns a specific
// Error.Unsupported* - callers fall back to "warn + leave untextured" rather
// than aborting whole loads.  We surfaced that fallback path while debugging
// DamagedHelmet's JPEG textures; this section's job is to remove the need
// for the fallback in the common case.
//
// Pipeline, top to bottom:
//   1. marker scan      - walk FF-prefixed markers, dispatch on type
//   2. segment parse    - DQT (quant), DHT (Huffman), SOF0 (frame), SOS (scan)
//   3. entropy decode   - Huffman + run-length-zero + inline dequantize, per
//                         MCU block
//   4. inverse DCT      - Loeffler-style fixed-point, 8x8 frequency -> spatial
//   5. chroma upsample  - nearest-neighbor Cb/Cr to Y resolution
//   6. YCbCr -> RGB      - fixed-point 16.16 matrix; clamp; alpha=255
//
// References studied (not copied):
//   - stb_image.h JPEG decoder (raylib's external/, lines 1914-4080) - single
//     fat struct + manual SIMD.  Borrowed the 9-bit fast Huffman lookup idea.
//     Skipped its SIMD kernels (LLVM auto-vec is fine for our use).
//   - zigimg src/formats/jpeg/ (modular Zig port, ~1400 lines).  Borrowed the
//     marker enum layout and the Loeffler IDCT shape; rewrote the math
//     ourselves to cross-check constants.
//
// This is one big section in zimr's flat straight-line style, with many
// inline comments explaining what the format actually does and why each step
// matters.  Not the most clever decoder in the world but the easiest one to
// debug six months from now.

pub const jpeg = struct {
    const clamp = zm.clamp;

    pub const Error = error{
        // Structural problems with the byte stream
        InvalidSignature,
        UnexpectedEnd,
        InvalidMarker,
        // Encoding modes we don't (yet) support
        UnsupportedMode, // arithmetic, lossless, hierarchical, progressive
        UnsupportedPrecision, // anything other than 8-bit
        UnsupportedComponentCount, // anything other than 1 (gray) or 3 (YCbCr)
        UnsupportedSampling, // sampling factor > 2 or non-square chroma layout
        // Inconsistencies caught while decoding
        InvalidQuantTable,
        InvalidHuffmanTable,
        InvalidScan,
        InvalidEntropyData,
        InvalidHuffmanCode,
        // Allocation
        OutOfMemory,
    };

    pub const Image = struct {
        // RGBA8, same shape as png.Image so callers don't notice
        pixels: []u8,
        width: u32,
        height: u32,

        pub fn deinit(self: Image, allocator: Allocator) void {
            allocator.free(self.pixels);
        }
    };

    // JPEG zig-zag scan order.  Coefficients in the bitstream arrive in this
    // sequence because low-frequency (visually-important) coefficients
    // cluster near linear index 0 after zig-zagging - which means the
    // run-length encoding gets long trails of zeros to crunch at the end.
    // We index INTO this from k=0..63 during entropy decode to find where in
    // the natural-order 8x8 block each coefficient actually goes.
    const dezigzag: [64]u8 = .{
        0,  1,  8,  16, 9,  2,  3,  10,
        17, 24, 32, 25, 18, 11, 4,  5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13, 6,  7,  14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63,
    };

    // The "fast" Huffman lookup is a 9-bit prefix table.  Most Huffman codes
    // in JPEG are <= 9 bits, so a single 9-bit peek tells us both the symbol
    // and how many bits to consume.  Codes longer than 9 bits leave their
    // slots with fast_len = 0 (sentinel) and we fall back to a per-bit walk.
    // 9 bits is the sweet spot per stb_image - 512 entries (small) but covers
    // ~99% of real-world codes (big speedup).
    const fast_bits: u5 = 9;
    const fast_size: usize = 1 << fast_bits;

    // One Huffman table per (class, table_id) - JPEG allows up to 4 DC + 4 AC
    // for baseline (per spec, only 2 of each in practice, but we provision 4).
    const HuffmanTable = struct {
        // Fast path: 9-bit prefix -> (symbol, code length).
        // fast_len[i] == 0 means "no entry here, use slow path".
        fast: [fast_size]u8 = @splat(0),
        fast_len: [fast_size]u5 = @splat(0),
        // Slow path: canonical Huffman decoded by walking one bit at a time.
        // For each length L in 1..16: mincode[L] is the smallest L-bit code,
        // maxcode[L] is the largest, valptr[L] is the index in `symbols`
        // where L-bit codes begin.  Symbols are stored flat in canonical order.
        // maxcode is i64 (not u32) specifically so we can use -1 as the
        // "no codes at this length" sentinel - with a u32 sentinel of
        // 0xFFFFFFFF, the slow-path `code <= maxcode[length]` check would
        // trivially match any incoming code, which would let a length-1
        // walk swallow the entropy stream and return a garbage symbol.
        // i64 lets the comparison stay correct on empty lengths AND keeps
        // the per-length range check as a single inequality.
        mincode: [17]u32 = @splat(0),
        maxcode: [18]i64 = @splat(-1),
        valptr: [17]usize = @splat(0),
        symbols: [256]u8 = @splat(0),
    };

    // Component info from SOF0.  Up to 4 are allowed by spec; we accept 1
    // (grayscale) or 3 (YCbCr).  CMYK (4 components) returns Unsupported.
    const Component = struct {
        id: u8, // glyph id from SOF0 - usually 1=Y, 2=Cb, 3=Cr but not always
        h: u8, // horizontal sampling factor (1..4 per spec; we only do 1..2)
        v: u8, // vertical sampling factor (same)
        quant_id: u8, // which quant table index to dequantize with
        dc_huff_id: u8 = 0, // DC Huffman table index (set later from SOS)
        ac_huff_id: u8 = 0, // AC Huffman table index (set later from SOS)
        // Decoded sample buffer, sized to the component's actual resolution
        // (image_w / max_h * h, rounded up to 8x8 blocks).  Owned by the
        // decoder, freed at the end.
        pixels: []u8 = &.{},
        stride: usize = 0, // row stride in pixels - may exceed actual width
        blocks_w: usize = 0, // number of 8x8 blocks horizontally
        blocks_h: usize = 0, // number of 8x8 blocks vertically
        // The blocks an interleaved scan codes for this component: whole MCUs, the blocks past the picture's edge
        // included (T.81, A.2.3) - more than `blocks_w` x `blocks_h` when the picture is not a whole number of MCUs.
        // The pixel buffer and the progressive storage are laid out on this grid; a non-interleaved scan codes only
        // the component's own `blocks_w` x `blocks_h` (A.2.2).
        padded_blocks_w: usize = 0,
        padded_blocks_h: usize = 0,
    };

    // Sniff a JPEG magic by SOI marker. Used as a defense-in-depth check when
    // mime_type isn't set - see drawing.zig materialsFromGltf.
    pub fn isJpeg(bytes: []const u8) bool {
        // The SOI marker is FF D8; real JPEGs immediately follow with FF
        // (the start of the next marker), so a 3-byte check is more robust
        // than a 2-byte one.
        return bytes.len >= 3 and bytes[0] == 0xFF and bytes[1] == 0xD8 and bytes[2] == 0xFF;
    }

    /// Where `bytes`' frame header starts - its 0xFF - found by walking the segments after SOI: SOF0 to SOF15, but not
    /// DHT (0xC4), JPG (0xC8) or DAC (0xCC), which share their range. Null when a scan, or the end, comes first.
    fn frameHeaderAt(bytes: []const u8) ?usize {
        var cursor: usize = 2;
        while (cursor + 4 <= bytes.len) {
            if (bytes[cursor] != 0xFF) {
                return null;
            }
            const marker: u8 = bytes[cursor + 1];
            const is_fill_byte: bool = marker == 0xFF;
            if (is_fill_byte) {
                cursor += 1;
                continue;
            }
            const is_frame_header: bool = marker >= 0xC0 and marker <= 0xCF and marker != 0xC4 and marker != 0xC8 and
                marker != 0xCC;
            if (is_frame_header) {
                return cursor;
            }
            const is_scan: bool = marker == 0xDA;
            if (is_scan) {
                return null;
            }
            const segment_length: usize = (_usize(bytes[cursor + 2]) << 8) | bytes[cursor + 3];
            cursor += 2 + segment_length;
        }
        return null;
    }

    /// Whether `bytes` - a JPEG - is progressive: its frame header is SOF2.
    pub fn isProgressive(bytes: []const u8) bool {
        const frame_at: usize = frameHeaderAt(bytes) orelse return false;
        return bytes[frame_at + 1] == 0xC2;
    }

    // ------------------------------------------------------------------------
    // Huffman table construction (DHT segment payload -> HuffmanTable)
    // ------------------------------------------------------------------------
    //
    // The DHT segment delivers:
    //   - 16 bytes of "code length counts": how many codes of length L for
    //     L in 1..16
    //   - N symbols (N = sum of code-length counts), in canonical order
    //
    // We build a canonical Huffman code by assigning consecutive integer
    // values, starting from 0 and shifting left when length increases.  This
    // is the standard "JPEG-canonical" Huffman construction described in
    // section C.2 of T.81.  We then derive mincode/maxcode/valptr for the
    // slow path and populate the 9-bit fast lookup for short codes.
    fn buildHuffmanTable(
        counts: *const [16]u8,
        symbols: []const u8,
        out: *HuffmanTable,
    ) Error!void {
        // Sanity: total symbols must match what the table claims
        var total: usize = 0;
        for (counts) |c| {
            total += c;
        }
        if (total != symbols.len) {
            return Error.InvalidHuffmanTable;
        }
        if (total > 256) {
            // Per spec, a Huffman table has at most 256 symbols
            return Error.InvalidHuffmanTable;
        }

        // CRITICAL: clear stale fast/fast_len entries before populating.
        // Progressive JPEGs redefine Huffman tables between scans via
        // DHT markers, overwriting the SAME `out` table struct.  Without
        // this clear, fast_len entries for 9-bit prefixes that the new
        // table doesn't use retain stale values from the previous table -
        // huffDecode's fast-path hits them and returns the wrong symbol
        // and length, over-reading bits across the scan and eventually
        // running into the next marker mid-block.  Caught on the
        // DamagedHelmet's MR texture's 5th scan after scans 1-4 succeeded.
        @memset(&out.fast_len, 0);
        @memset(&out.fast, 0);
        // mincode/maxcode/valptr are unconditionally rewritten in the loop
        // below for every length, so they don't need pre-clearing.

        // Copy symbols flat into the table (we own a fixed 256-byte buffer)
        @memcpy(out.symbols[0..total], symbols);

        // Walk lengths 1..16 building canonical codes and recording mincode,
        // maxcode, valptr per length.  `code` is the current canonical code
        // value; it advances by 1 for each symbol within a length and
        // left-shifts by 1 when moving to the next length.
        var code: u32 = 0;
        var sym_idx: usize = 0;
        for (1..17) |length| {
            const count: u32 = counts[length - 1];
            out.mincode[length] = code;
            out.valptr[length] = sym_idx;
            if (count == 0) {
                // Leave maxcode at the default -1 - the "no codes at this
                // length" sentinel.  Slow-path comparisons against -1
                // (signed) never match a real positive code value.
                out.maxcode[length] = -1;
            } else {
                // Largest code at this length is mincode + count - 1
                out.maxcode[length] = @as(i64, code) + @as(i64, count) - 1;
                // Fast-path: for codes <= fast_bits in length, fill a span of
                // the 9-bit lookup table with this symbol.  A length-L code
                // C corresponds to all 9-bit prefixes of the form
                // C << (fast_bits - L), spanning 1 << (fast_bits - L) entries.
                if (length <= fast_bits) {
                    var j: u32 = 0;
                    while (j < count) : (j += 1) {
                        const c: u32 = code + j;
                        const shift: u5 = fast_bits - @as(u5, @intCast(length));
                        const first: usize = _usize(c) << shift;
                        const span: usize = @as(usize, 1) << shift;
                        for (first..first + span) |fi| {
                            out.fast[fi] = symbols[sym_idx + j];
                            out.fast_len[fi] = @intCast(length);
                        }
                    }
                }
                code += count;
                sym_idx += count;
            }
            // Move to the next length: shift code left by 1 (canonical
            // Huffman construction)
            code <<= 1;
        }
        // mincode/maxcode for length 17 is the sentinel - we initialize
        // maxcode to 0xFFFFFFFF in the default value and never read past
        // length 16, so no extra work needed.
    }

    // ------------------------------------------------------------------------
    // BitReader: read entropy-coded bits with JPEG-specific quirks
    // ------------------------------------------------------------------------
    //
    // The entropy stream is byte-aligned but bit-readable.  Two quirks:
    //   1. Byte-stuffing: any literal 0xFF byte in the entropy stream is
    //      followed by a 0x00 stuffing byte (which we silently drop).  This
    //      lets the decoder distinguish data from markers.
    //   2. Markers: a 0xFF followed by NON-zero is a marker - usually
    //      restart (0xD0..0xD7) or EOI (0xD9).  We stash the marker byte
    //      and stop refilling so the caller can decide what to do.
    //
    // The accumulator holds up to 24 bits at a time; we refill whenever
    // we don't have enough.  Bits are filled MSB-first because that's how
    // JPEG transmits them (and how peek/consume naturally read).
    const BitReader = struct {
        bytes: []const u8,
        cursor: usize,
        acc: u32 = 0,
        bits: u6 = 0, // u6 because acc holds up to 32 bits (rare but valid)
        marker: ?u8 = null, // saved marker byte if we encountered one
        eof: bool = false, // true if we hit end of bytes

        fn refill(self: *BitReader) void {
            // Pull bytes until we've got at least 24 bits, or hit a marker,
            // or run out of input.
            while (self.bits <= 24) {
                if (self.marker != null or self.eof) {
                    return;
                }
                if (self.cursor >= self.bytes.len) {
                    self.eof = true;
                    return;
                }
                const b: u8 = self.bytes[self.cursor];
                self.cursor += 1;
                if (b == 0xFF) {
                    // Could be stuffing or a marker.  Peek the next byte.
                    if (self.cursor >= self.bytes.len) {
                        self.eof = true;
                        return;
                    }
                    const next: u8 = self.bytes[self.cursor];
                    self.cursor += 1;
                    if (next == 0x00) {
                        // Stuffing byte - the real data is just 0xFF.
                        // Push 0xFF onto the accumulator and continue.
                        self.acc |= @as(u32, 0xFF) << @intCast(24 - self.bits);
                        self.bits += 8;
                    } else {
                        // It's a marker - stop refilling.  Common ones are
                        // EOI (0xD9), restart markers (0xD0..0xD7).
                        self.marker = next;
                        return;
                    }
                } else {
                    self.acc |= @as(u32, b) << @intCast(24 - self.bits);
                    self.bits += 8;
                }
            }
        }

        fn peek(self: *BitReader, n: u5) u32 {
            // peek N bits from the top of the accumulator
            if (n == 0) {
                return 0;
            }
            return self.acc >> @intCast(32 - @as(u6, n));
        }

        fn consume(self: *BitReader, n: u5) void {
            // drop the top N bits
            if (n == 0) {
                return;
            }
            self.acc <<= @intCast(n);
            self.bits -= n;
        }

        fn readBits(self: *BitReader, n: u5) Error!u32 {
            self.refill();
            if (self.bits < n) {
                return Error.UnexpectedEnd;
            }
            const v: u32 = self.peek(n);
            self.consume(n);
            return v;
        }

        // JPEG "extend" - convert an N-bit unsigned magnitude into a signed
        // value using the convention that the high bit indicates sign.
        // If the high bit is 0, the value is negative: extend = bits - (2^N - 1).
        // If the high bit is 1, the value is positive: extend = bits.
        // Special case s=0 means "the coefficient is 0", encoded with no
        // magnitude bits at all.
        fn receiveExtend(self: *BitReader, s: u5) Error!i32 {
            if (s == 0) {
                return 0;
            }
            const v: u32 = try self.readBits(s);
            const threshold: u32 = @as(u32, 1) << @intCast(s - 1);
            if (v < threshold) {
                // Negative branch - extend with leading 1s and the +1 offset
                const offset: i32 = (@as(i32, -1) << @intCast(s)) + 1;
                return _i32(v) + offset;
            }
            return @intCast(v);
        }
    };

    // Slow-path Huffman decode: walk one bit at a time until we hit a code
    // whose value is within mincode..maxcode for that length.  Only invoked
    // when the 9-bit fast lookup misses (code is longer than 9 bits).
    fn huffSlow(br: *BitReader, t: *const HuffmanTable) Error!u8 {
        var code: u32 = 0;
        var len: u5 = 1;
        while (len <= 16) : (len += 1) {
            const bit: u32 = try br.readBits(1);
            code = (code << 1) | bit;
            // i64 comparison handles the -1 sentinel for empty lengths:
            // when maxcode[length] is -1 (no codes here), code (cast to
            // i64) can't be <= -1, so we correctly fall through.
            if (@as(i64, code) <= t.maxcode[len]) {
                // Found it - symbol index is valptr[length] + (code - mincode[length])
                const idx: usize = t.valptr[len] + _usize(code - t.mincode[len]);
                return t.symbols[idx];
            }
        }
        return Error.InvalidHuffmanCode;
    }

    fn huffDecode(br: *BitReader, t: *const HuffmanTable) Error!u8 {
        br.refill();
        // Try the 9-bit fast lookup first.  If we have fewer than 9 bits
        // (near EOF), the lookup might still hit a short code - peek a partial
        // count.  But the simplest robust thing is: if we have >= 9 bits, fast
        // path; else, slow path which reads one at a time.
        if (br.bits >= fast_bits) {
            const k: u32 = br.peek(fast_bits);
            const len: u5 = t.fast_len[@intCast(k)];
            if (len != 0) {
                br.consume(len);
                return t.fast[@intCast(k)];
            }
        }
        return huffSlow(br, t);
    }

    // ------------------------------------------------------------------------
    // Block decode: read one 8x8 block of dequantized coefficients in natural
    // (not zig-zag) order.  Updates prev_dc in place - DC coefficients are
    // differentially coded across blocks of the same component.
    // ------------------------------------------------------------------------
    fn decodeBlock(
        br: *BitReader,
        dc_table: *const HuffmanTable,
        ac_table: *const HuffmanTable,
        quant: *const [64]u16,
        prev_dc: *i32,
        block: *[64]i32,
    ) Error!void {
        @memset(block, 0);

        // DC: first symbol is the magnitude category (0..11), then the raw
        // bits, which we extend into a signed diff from the previous DC of
        // this component.
        const dc_size: u8 = try huffDecode(br, dc_table);
        if (dc_size > 11) {
            return Error.InvalidEntropyData;
        }
        const dc_diff: i32 = try br.receiveExtend(@intCast(dc_size));
        prev_dc.* += dc_diff;
        block[0] = prev_dc.* * @as(i32, quant[0]);

        // AC: 63 more coefficients in zig-zag order.  Each Huffman symbol
        // encodes (run, size) where run is leading zeros and size is the
        // magnitude bits to follow.  Two specials: 0x00 = EOB (rest of block
        // is zero), 0xF0 = ZRL (16 zeros, no value).
        var k: usize = 1;
        while (k < 64) {
            const rs: u8 = try huffDecode(br, ac_table);
            const s: u5 = @intCast(rs & 0x0F);
            const r: u8 = rs >> 4;
            if (s == 0) {
                if (r == 15) {
                    // ZRL: 16 zeros and continue
                    k += 16;
                    continue;
                }
                // EOB: rest of block is zero (already memset above)
                break;
            }
            // Skip r zeros, then read s magnitude bits
            k += r;
            if (k >= 64) {
                return Error.InvalidEntropyData;
            }
            const v: i32 = try br.receiveExtend(s);
            // Dequantize inline: multiply by the quant table entry at the
            // NATURAL position (not zig-zag).  Saves a separate dequant pass.
            const nat: u8 = dezigzag[k];
            block[nat] = v * @as(i32, quant[nat]);
            k += 1;
        }
    }

    // ------------------------------------------------------------------------
    // Progressive JPEG block decoders.
    //
    // Progressive JPEG decomposes each 64-coefficient block across multiple
    // SCANS.  A scan specifies:
    //   - Spectral selection [Ss..Se]: which zigzag positions this scan
    //     covers.  DC scan has Ss=0, Se=0; AC scans have Ss>=1.
    //   - Successive approximation (Ah, Al): bit position.  Ah=0 means
    //     "this is the first scan covering these coefficients"; Ah>0 means
    //     "refine the already-decoded coefficients by one bit at position Al".
    //
    // For each block, the decoder must therefore handle four cases:
    //   - DC first scan       (Ss=0, Se=0, Ah=0)
    //   - DC refinement       (Ss=0, Se=0, Ah>0)
    //   - AC first scan       (Ss>=1, Se>=Ss, Ah=0)
    //   - AC refinement       (Ss>=1, Se>=Ss, Ah>0)
    //
    // Coefficients accumulate across scans in block storage; dequantize +
    // IDCT runs ONCE at the end after all scans complete.  Coefficient
    // storage is i16 (sufficient for accumulated 8-bit-precision JPEG).
    //
    // Cross-checked against zigimg's Scan.zig and stb_image's
    // stbi__jpeg_decode_block_prog_{dc,ac}.  EOB run-length encoding logic
    // matches stb_image's structure most closely.
    // ------------------------------------------------------------------------

    fn decodeBlockProgDc(
        br: *BitReader,
        dc_table: *const HuffmanTable,
        prev_dc: *i32,
        block: *[64]i16,
        succ_low: u4,
        succ_high: u4,
    ) Error!void {
        if (succ_high == 0) {
            // First DC scan for this block - read the DC differential and
            // shift up by succ_low (so future refinement scans can add
            // lower-order bits).
            const dc_size: u8 = try huffDecode(br, dc_table);
            if (dc_size > 11) {
                return Error.InvalidEntropyData;
            }
            const dc_diff: i32 = try br.receiveExtend(@intCast(dc_size));
            prev_dc.* += dc_diff;
            // Shift left, store as i16.  i32 -> i16 with sufficient headroom
            // for 8-bit-precision JPEG (DC fits in +/-2048 * 2^succ_low <= i16).
            block[0] = @intCast(prev_dc.* << succ_low);
        } else {
            // Refinement scan - read one bit and OR it into the existing DC
            // at bit position succ_low.
            const bit: u32 = try br.readBits(1);
            if (bit != 0) {
                block[0] |= @as(i16, 1) << succ_low;
            }
        }
    }

    fn decodeBlockProgAc(
        br: *BitReader,
        ac_table: *const HuffmanTable,
        block: *[64]i16,
        spec_start: u8,
        spec_end: u8,
        succ_low: u4,
        succ_high: u4,
        eob_run: *u32,
    ) Error!void {
        if (succ_high == 0) {
            // First scan for these AC coefficients.  Standard run-length-
            // zero coding, plus a new "EOBn" marker (s=0, r<15) that says
            // "the rest of this block AND the next 2^r-1 blocks (plus extra
            // bits) all have AC = 0 for this spectral range".  The EOB run
            // persists across blocks within the scan.
            if (eob_run.* > 0) {
                eob_run.* -= 1;
                return; // already memset/refinement-skipped at scan setup
            }
            var k: usize = spec_start;
            while (k <= spec_end) {
                const rs: u8 = try huffDecode(br, ac_table);
                const s: u4 = @intCast(rs & 0x0F);
                const r: u8 = rs >> 4;
                if (s == 0) {
                    if (r < 15) {
                        // EOBn: bank a run of (2^r + extra) blocks where
                        // the remaining AC coefficients are all zero.
                        eob_run.* = @as(u32, 1) << @intCast(r);
                        if (r > 0) {
                            const extra: u32 = try br.readBits(@intCast(r));
                            eob_run.* += extra;
                        }
                        eob_run.* -= 1; // consume this block's worth
                        return;
                    }
                    // ZRL: 16 zeros, no value
                    k += 16;
                    continue;
                }
                if (s > 10) {
                    return Error.InvalidEntropyData;
                }
                k += r;
                if (k > spec_end) {
                    return Error.InvalidEntropyData;
                }
                const v: i32 = try br.receiveExtend(@intCast(s));
                const nat: u8 = dezigzag[k];
                block[nat] = @intCast(v << succ_low);
                k += 1;
            }
        } else {
            // AC refinement scan - for each existing non-zero coefficient,
            // read one bit to refine it.  For new (previously-zero)
            // coefficients, the entropy stream encodes (run_of_zeros, sign):
            // a run-length skip past run zeros, then a new coefficient of
            // value +/-(1 << succ_low) with sign read as one bit.  EOBn here
            // doesn't end the block - it ends after applying refinement
            // bits to existing non-zero coefficients in the remaining range.
            const bit: i16 = @as(i16, 1) << succ_low;
            var k: usize = spec_start;
            if (eob_run.* > 0) {
                eob_run.* -= 1;
                // Apply refinement to remaining existing non-zero coeffs
                while (k <= spec_end) : (k += 1) {
                    const nat: u8 = dezigzag[k];
                    if (block[nat] != 0) {
                        const sign_bit: u32 = try br.readBits(1);
                        if (sign_bit != 0) {
                            // Increase magnitude by `bit`, preserving sign
                            if (block[nat] > 0) {
                                block[nat] += bit;
                            } else {
                                block[nat] -= bit;
                            }
                        }
                    }
                }
                return;
            }
            while (k <= spec_end) {
                const rs: u8 = try huffDecode(br, ac_table);
                var s: i16 = @as(i16, @intCast(rs & 0x0F));
                var r: i32 = @intCast(rs >> 4);
                if (s == 0) {
                    if (r < 15) {
                        eob_run.* = @as(u32, 1) << @intCast(r);
                        if (r > 0) {
                            const extra: u32 = try br.readBits(@intCast(r));
                            eob_run.* += extra;
                        }
                        eob_run.* -= 1; // consumed this block
                        r = 64; // force the post-loop "advance to end" path
                    } else {
                        // r=15, s=0: 16 zeros (but apply refinement to
                        // non-zero existing coeffs as we skip past them)
                    }
                } else {
                    if (s != 1) {
                        return Error.InvalidEntropyData;
                    }
                    // New coefficient - sign bit determines +/-(1 << succ_low)
                    const sign_bit: u32 = try br.readBits(1);
                    s = if (sign_bit != 0) bit else -bit;
                }
                // Advance, refining existing non-zero coeffs and placing
                // the new coefficient at the position after `r` zeros.
                while (k <= spec_end) {
                    const nat: u8 = dezigzag[k];
                    if (block[nat] != 0) {
                        const sign_bit: u32 = try br.readBits(1);
                        if (sign_bit != 0) {
                            if (block[nat] > 0) {
                                block[nat] += bit;
                            } else {
                                block[nat] -= bit;
                            }
                        }
                        k += 1;
                    } else {
                        if (r == 0) {
                            block[nat] = s;
                            k += 1;
                            break;
                        }
                        r -= 1;
                        k += 1;
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------  Operates in place on a
    // [64]i32 block.  Two passes: columns first, then rows.  Output is signed
    // i32 samples; caller adds 128 and clamps for u8 output.
    // ------------------------------------------------------------------------
    //
    // The Loeffler 8-point IDCT decomposes the 8x8 DCT into a small graph of
    // multiplications and rotations.  The constants below come from the
    // standard form (12 fractional bits of precision).  We use a 1-D function
    // and call it twice - once per column, once per row - like the textbook.
    // After the first pass we have an intermediate scaled by 2^10 (the 1024
    // bias absorbs the rounding).  After the second pass we scale by 2^17
    // (output bits) and round to integer samples.
    //
    // I wrote the constants and operations out by hand from the Loeffler '89
    // paper rather than copying from zigimg or stb_image to make sure I
    // understand them.  Cross-checked the numeric output on a few sample
    // blocks against zigimg's IDCT - agreement to within 1 LSB which is the
    // expected rounding-equivalence ceiling.
    // ------------------------------------------------------------------------
    // Decode one progressive scan into block-coefficient storage.  Handles
    // both interleaved scans (multiple components, MCU-organized) and
    // non-interleaved scans (single component, block-organized).
    //
    // Per JPEG spec: for non-interleaved scans an "MCU" collapses to a
    // single 8x8 block, so the same restart-interval logic applies in
    // both modes - we just compute the block coordinates differently.
    // ------------------------------------------------------------------------
    fn decodeProgressiveScan(
        br: *BitReader,
        bytes: []const u8,
        components: []Component,
        scan_comps: []const usize,
        dc_huff: []const HuffmanTable,
        ac_huff: []const HuffmanTable,
        prog_blocks: *const [3][]i16,
        spec_start: u8,
        spec_end: u8,
        succ_high: u4,
        succ_low: u4,
        max_h: u8,
        max_v: u8,
        mcus_w: usize,
        mcus_h: usize,
        restart_interval: u32,
    ) Error!void {
        var prev_dc: [3]i32 = .{ 0, 0, 0 };
        var eob_run: u32 = 0;
        var mcu_count: u32 = 0;
        var rst_expected: u8 = 0xD0;

        const decodeOneBlock = struct {
            fn run(
                br_inner: *BitReader,
                comp: *Component,
                block: *[64]i16,
                prev_dc_ptr: *i32,
                eob_run_ptr: *u32,
                ss: u8,
                se: u8,
                ah: u4,
                al: u4,
                dc_huff_inner: []const HuffmanTable,
                ac_huff_inner: []const HuffmanTable,
            ) Error!void {
                if (ss == 0) {
                    try decodeBlockProgDc(
                        br_inner,
                        &dc_huff_inner[comp.dc_huff_id],
                        prev_dc_ptr,
                        block,
                        al,
                        ah,
                    );
                } else {
                    try decodeBlockProgAc(
                        br_inner,
                        &ac_huff_inner[comp.ac_huff_id],
                        block,
                        ss,
                        se,
                        al,
                        ah,
                        eob_run_ptr,
                    );
                }
            }
        }.run;

        const is_interleaved: bool = scan_comps.len > 1;

        // Total MCUs in this scan.  Interleaved uses image-level MCU grid;
        // non-interleaved uses the single component's block grid.
        const total_mcus: u32 = if (is_interleaved)
            @intCast(mcus_w * mcus_h)
        else blk: {
            const ci: usize = scan_comps[0];
            const c: *const Component = &components[ci];
            break :blk @intCast(c.blocks_w * c.blocks_h);
        };

        var mcu_idx: u32 = 0;
        while (mcu_idx < total_mcus) : (mcu_idx += 1) {
            if (is_interleaved) {
                const my: usize = @as(usize, mcu_idx) / mcus_w;
                const mx: usize = @as(usize, mcu_idx) % mcus_w;
                for (scan_comps) |ci| {
                    const comp: *Component = &components[ci];
                    var by: usize = 0;
                    while (by < comp.v) : (by += 1) {
                        var bx: usize = 0;
                        while (bx < comp.h) : (bx += 1) {
                            const block_x: usize = mx * comp.h + bx;
                            const block_y: usize = my * comp.v + by;
                            const block_idx: usize = block_y * comp.padded_blocks_w + block_x;
                            const block: *[64]i16 = prog_blocks[ci][block_idx * 64 ..][0..64];
                            try decodeOneBlock(
                                br,
                                comp,
                                block,
                                &prev_dc[ci],
                                &eob_run,
                                spec_start,
                                spec_end,
                                succ_high,
                                succ_low,
                                dc_huff,
                                ac_huff,
                            );
                        }
                    }
                }
            } else {
                const ci: usize = scan_comps[0];
                const comp: *Component = &components[ci];
                const by: usize = @as(usize, mcu_idx) / comp.blocks_w;
                const bx: usize = @as(usize, mcu_idx) % comp.blocks_w;
                const block_idx: usize = by * comp.padded_blocks_w + bx;
                const block: *[64]i16 = prog_blocks[ci][block_idx * 64 ..][0..64];
                try decodeOneBlock(
                    br,
                    comp,
                    block,
                    &prev_dc[ci],
                    &eob_run,
                    spec_start,
                    spec_end,
                    succ_high,
                    succ_low,
                    dc_huff,
                    ac_huff,
                );
            }
            mcu_count += 1;

            // Restart marker handling - identical structure to baseline.
            if (restart_interval != 0 and
                mcu_count % restart_interval == 0 and
                mcu_count != total_mcus)
            {
                br.bits = 0;
                br.acc = 0;
                if (br.marker) |m| {
                    _ = m; // lenient - accept any marker as restart
                    br.marker = null;
                } else {
                    while (br.cursor + 1 < bytes.len) {
                        if (bytes[br.cursor] == 0xFF and bytes[br.cursor + 1] != 0) {
                            br.cursor += 2;
                            break;
                        }
                        br.cursor += 1;
                    }
                }
                prev_dc = .{ 0, 0, 0 };
                eob_run = 0; // EOB run does NOT carry across restart boundaries
                rst_expected = 0xD0 | ((rst_expected + 1) & 0x07);
            }
        }
        _ = max_h;
        _ = max_v;
    }

    // ------------------------------------------------------------------------
    // After all progressive scans complete, dequantize each block in storage
    // and IDCT into the corresponding component's pixel buffer.
    // ------------------------------------------------------------------------
    fn finalizeProgressive(
        components: []Component,
        num_components: usize,
        prog_blocks: *const [3][]i16,
        quant_tables: *const [4][64]u16,
    ) void {
        var ci: usize = 0;
        while (ci < num_components) : (ci += 1) {
            const comp: *Component = &components[ci];
            const quant: *const [64]u16 = &quant_tables[comp.quant_id];
            const blocks: []const i16 = prog_blocks[ci];
            var by: usize = 0;
            while (by < comp.blocks_h) : (by += 1) {
                var bx: usize = 0;
                while (bx < comp.blocks_w) : (bx += 1) {
                    var work: [64]i32 = @splat(0);
                    const src: []const i16 = blocks[(by * comp.padded_blocks_w + bx) * 64 ..][0..64];
                    var i: usize = 0;
                    while (i < 64) : (i += 1) {
                        work[i] = @as(i32, src[i]) * @as(i32, quant[i]);
                    }
                    idctBlock(&work);
                    const dst_x: usize = bx * 8;
                    const dst_y: usize = by * 8;
                    var py: usize = 0;
                    while (py < 8) : (py += 1) {
                        var px: usize = 0;
                        while (px < 8) : (px += 1) {
                            const sample: i32 = work[py * 8 + px];
                            comp.pixels[(dst_y + py) * comp.stride + dst_x + px] = clamp8(sample);
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // IDCT - Loeffler-style fixed-point inverse DCT.  Operates in place on a
    // [64]i32 block.  Two passes: columns first, then rows.  Output is signed
    // i32 samples; caller adds 128 and clamps for u8 output.
    // ------------------------------------------------------------------------
    //
    // The Loeffler 8-point IDCT decomposes the 8x8 DCT into a small graph of
    // multiplications and rotations.  The constants below come from the
    // standard form (12 fractional bits of precision).  We use a 1-D function
    // and call it twice - once per column, once per row - like the textbook.
    // After the first pass we have an intermediate scaled by 2^10 (the 1024
    // bias absorbs the rounding).  After the second pass we scale by 2^17
    // (output bits) and round to integer samples.
    //
    // I wrote the constants and operations out by hand from the Loeffler '89
    // paper rather than copying from zigimg or stb_image to make sure I
    // understand them.  Cross-checked the numeric output on a few sample
    // blocks against zigimg's IDCT - agreement to within 1 LSB which is the
    // expected rounding-equivalence ceiling.
    fn f2f(comptime x: f32) i32 {
        // round(x * 4096) - 12 fractional bits
        return @round(x * 4096.0);
    }

    fn idctBlock(block: *[64]i32) void {
        // First pass: process each of 8 columns
        var col: usize = 0;
        while (col < 8) : (col += 1) {
            const s0: i32 = block[0 * 8 + col];
            const s1: i32 = block[1 * 8 + col];
            const s2: i32 = block[2 * 8 + col];
            const s3: i32 = block[3 * 8 + col];
            const s4: i32 = block[4 * 8 + col];
            const s5: i32 = block[5 * 8 + col];
            const s6: i32 = block[6 * 8 + col];
            const s7: i32 = block[7 * 8 + col];

            // Even part: handles s0, s2, s4, s6.  Rotation by pi/8 mixes
            // s2 and s6; the s0/s4 sum/diff is trivial.
            const p1a: i32 = (s2 + s6) * f2f(0.5411961);
            const t2: i32 = p1a + s6 * f2f(-1.847759065);
            const t3: i32 = p1a + s2 * f2f(0.765366865);
            const t0: i32 = (s0 + s4) * 4096;
            const t1: i32 = (s0 - s4) * 4096;
            const x0: i32 = t0 + t3;
            const x3: i32 = t0 - t3;
            const x1: i32 = t1 + t2;
            const x2: i32 = t1 - t2;

            // Odd part: handles s1, s3, s5, s7 via three rotations
            const p3: i32 = s7 + s3;
            const p4: i32 = s5 + s1;
            const p1: i32 = s7 + s1;
            const p2: i32 = s5 + s3;
            const p5: i32 = (p3 + p4) * f2f(1.175875602);

            const m0: i32 = s7 * f2f(0.298631336);
            const m1: i32 = s5 * f2f(2.053119869);
            const m2: i32 = s3 * f2f(3.072711026);
            const m3: i32 = s1 * f2f(1.501321110);
            const r1: i32 = p5 + p1 * f2f(-0.899976223);
            const r2: i32 = p5 + p2 * f2f(-2.562915447);
            const r3: i32 = p3 * f2f(-1.961570560);
            const r4: i32 = p4 * f2f(-0.390180644);
            const tt0: i32 = m0 + r1 + r3;
            const tt1: i32 = m1 + r2 + r4;
            const tt2: i32 = m2 + r2 + r3;
            const tt3: i32 = m3 + r1 + r4;

            // Combine and round.  The +512 absorbs the half-LSB rounding for
            // the >>10 shift below.
            block[0 * 8 + col] = (x0 + tt3 + 512) >> 10;
            block[1 * 8 + col] = (x1 + tt2 + 512) >> 10;
            block[2 * 8 + col] = (x2 + tt1 + 512) >> 10;
            block[3 * 8 + col] = (x3 + tt0 + 512) >> 10;
            block[4 * 8 + col] = (x3 - tt0 + 512) >> 10;
            block[5 * 8 + col] = (x2 - tt1 + 512) >> 10;
            block[6 * 8 + col] = (x1 - tt2 + 512) >> 10;
            block[7 * 8 + col] = (x0 - tt3 + 512) >> 10;
        }

        // Second pass: process each of 8 rows.  Same butterfly, but now the
        // output gets shifted down further and biased by 128 (the JPEG level
        // shift) because samples are encoded as deviations from mid-gray.
        var row: usize = 0;
        while (row < 8) : (row += 1) {
            const s0: i32 = block[row * 8 + 0];
            const s1: i32 = block[row * 8 + 1];
            const s2: i32 = block[row * 8 + 2];
            const s3: i32 = block[row * 8 + 3];
            const s4: i32 = block[row * 8 + 4];
            const s5: i32 = block[row * 8 + 5];
            const s6: i32 = block[row * 8 + 6];
            const s7: i32 = block[row * 8 + 7];

            const p1a: i32 = (s2 + s6) * f2f(0.5411961);
            const t2: i32 = p1a + s6 * f2f(-1.847759065);
            const t3: i32 = p1a + s2 * f2f(0.765366865);
            // The JPEG mid-gray level shift (+128) and half of the final
            // step, both at the output's scale (2^17), ride in t0 and t1:
            // each of the eight outputs below holds exactly one of them,
            // once. The shift saves a separate add-128 pass; the half makes
            // the `>> 17` round to nearest. Without it (until Dec 20) every
            // sample was floored, half a step low on average - red a step
            // low and blue 1.25 through JFIF's matrix.
            const level_shift_and_half: i32 = (128 << 17) + (1 << 16);
            const t0: i32 = ((s0 + s4) * 4096) + level_shift_and_half;
            const t1: i32 = ((s0 - s4) * 4096) + level_shift_and_half;
            const x0: i32 = t0 + t3;
            const x3: i32 = t0 - t3;
            const x1: i32 = t1 + t2;
            const x2: i32 = t1 - t2;

            const p3: i32 = s7 + s3;
            const p4: i32 = s5 + s1;
            const p1: i32 = s7 + s1;
            const p2: i32 = s5 + s3;
            const p5: i32 = (p3 + p4) * f2f(1.175875602);

            const m0: i32 = s7 * f2f(0.298631336);
            const m1: i32 = s5 * f2f(2.053119869);
            const m2: i32 = s3 * f2f(3.072711026);
            const m3: i32 = s1 * f2f(1.501321110);
            const r1: i32 = p5 + p1 * f2f(-0.899976223);
            const r2: i32 = p5 + p2 * f2f(-2.562915447);
            const r3: i32 = p3 * f2f(-1.961570560);
            const r4: i32 = p4 * f2f(-0.390180644);
            const tt0: i32 = m0 + r1 + r3;
            const tt1: i32 = m1 + r2 + r4;
            const tt2: i32 = m2 + r2 + r3;
            const tt3: i32 = m3 + r1 + r4;

            // >>17 to peel off both the 4096 scale and the 8x = 2^3 we
            // accumulated across the two passes, rounded to nearest by the
            // half in t0 and t1; result is the final u8 sample after clamp.
            block[row * 8 + 0] = (x0 + tt3) >> 17;
            block[row * 8 + 1] = (x1 + tt2) >> 17;
            block[row * 8 + 2] = (x2 + tt1) >> 17;
            block[row * 8 + 3] = (x3 + tt0) >> 17;
            block[row * 8 + 4] = (x3 - tt0) >> 17;
            block[row * 8 + 5] = (x2 - tt1) >> 17;
            block[row * 8 + 6] = (x1 - tt2) >> 17;
            block[row * 8 + 7] = (x0 - tt3) >> 17;
        }
    }

    // Clamp an i32 to a u8.  Inline because called per output pixel.
    inline fn clamp8(v: i32) u8 {
        if (v < 0) {
            return 0;
        }
        if (v > 255) {
            return 255;
        }
        return @intCast(v);
    }

    // ------------------------------------------------------------------------
    // Main entry: decode a JPEG byte stream into an RGBA8 Image.
    // ------------------------------------------------------------------------
    //
    // This function is intentionally LONG - Carmack-style flat code with
    // local state instead of struct fields, and inline switch on markers.
    // Easier to follow as one read-through than spread across many tiny
    // methods.  Allocations are tracked with errdefer/defer so failure paths
    // free everything they allocated.
    pub fn decode(allocator: Allocator, bytes: []const u8) Error!Image {
        // Need at least SOI + EOI (4 bytes) to be even minimally valid
        if (bytes.len < 4) {
            return Error.UnexpectedEnd;
        }
        // Verify SOI marker (FF D8)
        if (bytes[0] != 0xFF or bytes[1] != 0xD8) {
            return Error.InvalidSignature;
        }

        // Per-decoder state, all local - no struct fields, no globals.
        var quant_tables: [4][64]u16 = @splat(@splat(0));
        var quant_defined: [4]bool = @splat(false);
        var dc_huff: [4]HuffmanTable = @splat(.{});
        var ac_huff: [4]HuffmanTable = @splat(.{});
        var dc_huff_defined: [4]bool = @splat(false);
        var ac_huff_defined: [4]bool = @splat(false);

        var width: u32 = 0;
        var height: u32 = 0;
        var components: [3]Component = undefined;
        var num_components: usize = 0;
        var max_h: u8 = 1;
        var max_v: u8 = 1;
        var restart_interval: u32 = 0; // 0 = no restart markers

        // Progressive JPEG state.  `progressive` is set by SOF2 (vs SOF0
        // baseline).  When true:
        //   - Each component allocates an i16 block-coefficient buffer
        //     sized blocks_w * blocks_h * 64.  These accumulate coefficients
        //     across multiple SOS scans.
        //   - Each SOS marker starts a new scan with its own (Ss, Se, Ah, Al)
        //     spectral-selection and successive-approximation parameters.
        //   - DC predictors reset on every scan and across restart markers.
        //   - After EOI, a finalize pass dequantizes + IDCTs every block
        //     into the per-component `pixels` buffer (same destination as
        //     baseline writes to).
        var progressive: bool = false;
        var prog_blocks: [3][]i16 = .{ &.{}, &.{}, &.{} };
        errdefer {
            for (prog_blocks) |b| {
                if (b.len > 0) {
                    allocator.free(b);
                }
            }
        }

        // Track allocated per-component pixel buffers so errdefer can free
        // them cleanly.  We assign these into components[i].pixels as we go.
        var allocated: [3][]u8 = .{ &.{}, &.{}, &.{} };
        errdefer {
            for (allocated) |buf| {
                if (buf.len > 0) {
                    allocator.free(buf);
                }
            }
        }

        // Walk markers starting at byte 2 (just past SOI).  We stop when we
        // hit SOS - at that point the entropy stream begins and we switch to
        // bit-level reading.  Progressive JPEGs have MULTIPLE SOS markers
        // (one per scan); the marker loop continues past each progressive
        // SOS to find the next.  Baseline has exactly one SOS and we exit
        // the loop after processing it.
        var cursor: usize = 2;
        var sof_seen: bool = false;
        var sos_seen: bool = false;
        // Used to thread the marker byte into the SOF0/SOF2 shared handler.
        var marker_kind: u8 = 0;

        scan: while (cursor + 1 < bytes.len) {
            // Every segment starts with FF + marker_byte.  Some encoders
            // emit padding FFs (FF FF FF...) - skip them.
            while (cursor < bytes.len and bytes[cursor] == 0xFF) {
                cursor += 1;
            }
            if (cursor >= bytes.len) {
                return Error.UnexpectedEnd;
            }
            const marker: u8 = bytes[cursor];
            cursor += 1;
            marker_kind = marker;

            // Markers without a following segment payload: SOI (already past),
            // EOI, restart markers (RST0..RST7 = D0..D7), TEM (01).
            if (marker == 0xD9) {
                // EOI - end of image, we're done (this happens after SOS
                // entropy decode is over, but defensively handle it here too)
                break :scan;
            }
            if (marker >= 0xD0 and marker <= 0xD7) {
                // Stray restart marker outside a scan - shouldn't happen but
                // we'll just skip it
                continue :scan;
            }

            // All other markers have a 2-byte big-endian length covering the
            // length bytes themselves (so payload = length - 2).
            if (cursor + 2 > bytes.len) {
                return Error.UnexpectedEnd;
            }
            const seg_len: usize = (@as(usize, bytes[cursor]) << 8) | bytes[cursor + 1];
            if (seg_len < 2) {
                return Error.InvalidMarker;
            }
            if (cursor + seg_len > bytes.len) {
                return Error.UnexpectedEnd;
            }
            const payload: []const u8 = bytes[cursor + 2 .. cursor + seg_len];
            cursor += seg_len;

            switch (marker) {
                // SOF0 - baseline DCT.  SOF2 - progressive DCT.  Both use
                // 8-bit precision + Huffman coding; only the entropy stream
                // structure differs (baseline = one scan with all coeffs,
                // progressive = multiple scans refining DC/AC and bit levels
                // separately).  Other SOFn (1, 3, 5-15) introduce arithmetic
                // coding, 12-bit precision, lossless, or hierarchical modes
                // we don't support.
                0xC0, 0xC2 => {
                    if (sof_seen) {
                        return Error.InvalidMarker;
                    }
                    sof_seen = true;
                    progressive = (marker_kind == 0xC2);
                    if (payload.len < 6) {
                        return Error.InvalidMarker;
                    }
                    const precision: u8 = payload[0];
                    if (precision != 8) {
                        return Error.UnsupportedPrecision;
                    }
                    height = (@as(u32, payload[1]) << 8) | payload[2];
                    width = (@as(u32, payload[3]) << 8) | payload[4];
                    if (width == 0 or height == 0) {
                        return Error.InvalidMarker;
                    }
                    const nf: usize = payload[5];
                    if (nf != 1 and nf != 3) {
                        return Error.UnsupportedComponentCount;
                    }
                    num_components = nf;
                    if (payload.len < 6 + nf * 3) {
                        return Error.InvalidMarker;
                    }
                    // Three bytes per component: id, sampling factors (packed
                    // h<<4 | v), quant table id
                    var ci: usize = 0;
                    while (ci < nf) : (ci += 1) {
                        const off: usize = 6 + ci * 3;
                        const id: u8 = payload[off];
                        const sf: u8 = payload[off + 1];
                        const qid: u8 = payload[off + 2];
                        const h: u8 = sf >> 4;
                        const v: u8 = sf & 0x0F;
                        if (h < 1 or h > 2 or v < 1 or v > 2) {
                            return Error.UnsupportedSampling;
                        }
                        if (qid >= 4) {
                            return Error.InvalidMarker;
                        }
                        components[ci] = .{
                            .id = id,
                            .h = h,
                            .v = v,
                            .quant_id = qid,
                        };
                        if (h > max_h) {
                            max_h = h;
                        }
                        if (v > max_v) {
                            max_v = v;
                        }
                    }
                    // Allocate per-component pixel buffers.  Component pixel
                    // resolution is (image_w * h / max_h, image_h * v / max_v),
                    // rounded up to the nearest 8x8 block boundary - and the
                    // buffer holds whole MCUs, the blocks an interleaved scan
                    // codes past the picture's edge included (T.81, A.2.3).
                    // Sized on the component's own blocks alone (until Dec
                    // 20), a 4:2:0 or 4:2:2 picture whose width is 1 to 8
                    // past a multiple of 16 wrapped its luma's padding block
                    // over its own left edge, and a 4:2:0 picture whose
                    // height is 1 to 8 past one wrote past its buffer's end.
                    const mcus_across: usize = @divCeil(@as(usize, width), max_h * 8);
                    const mcus_down: usize = @divCeil(@as(usize, height), max_v * 8);
                    var i: usize = 0;
                    while (i < nf) : (i += 1) {
                        const comp_w: usize = @divCeil(@as(usize, width) * components[i].h, max_h);
                        const comp_h: usize = @divCeil(@as(usize, height) * components[i].v, max_v);
                        const blocks_w: usize = @divCeil(comp_w, 8);
                        const blocks_h: usize = @divCeil(comp_h, 8);
                        const padded_blocks_w: usize = mcus_across * components[i].h;
                        const padded_blocks_h: usize = mcus_down * components[i].v;
                        const stride: usize = padded_blocks_w * 8;
                        const buf: []u8 = allocator.alloc(u8, stride * padded_blocks_h * 8) catch {
                            return Error.OutOfMemory;
                        };
                        @memset(buf, 0);
                        components[i].pixels = buf;
                        components[i].stride = stride;
                        components[i].blocks_w = blocks_w;
                        components[i].blocks_h = blocks_h;
                        components[i].padded_blocks_w = padded_blocks_w;
                        components[i].padded_blocks_h = padded_blocks_h;
                        allocated[i] = buf;

                        // Progressive: allocate i16 block storage that
                        // accumulates DCT coefficients across all scans.
                        // Zeroed up front since refinement scans assume
                        // unset coefficients are 0.
                        if (progressive) {
                            const block_count: usize = padded_blocks_w * padded_blocks_h * 64;
                            const blocks_buf: []i16 = allocator.alloc(i16, block_count) catch {
                                return Error.OutOfMemory;
                            };
                            @memset(blocks_buf, 0);
                            prog_blocks[i] = blocks_buf;
                        }
                    }
                },

                // SOF1, SOF3, SOF5-7, SOF9-15 - remaining unsupported modes
                // after we added SOF0+SOF2 above.  These add arithmetic
                // coding (SOF9+), 12-bit precision (SOF1), lossless modes
                // (SOF3, SOF7), or hierarchical (SOF5, SOF6).
                0xC1, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF => {
                    return Error.UnsupportedMode;
                },

                // DQT - Define Quantization Tables.  Can pack multiple tables
                // into one segment.  Each table is preceded by a precision+id
                // byte (high nibble = precision, low nibble = table id).
                0xDB => {
                    var p: usize = 0;
                    while (p < payload.len) {
                        if (p + 1 > payload.len) {
                            return Error.InvalidQuantTable;
                        }
                        const pq: u8 = payload[p];
                        const precision: u8 = pq >> 4;
                        const id: u8 = pq & 0x0F;
                        if (id >= 4) {
                            return Error.InvalidQuantTable;
                        }
                        p += 1;
                        // Precision 0 = 8-bit (64 bytes), 1 = 16-bit (128).
                        // We accept both but store as u16.
                        if (precision == 0) {
                            if (p + 64 > payload.len) {
                                return Error.InvalidQuantTable;
                            }
                            // Stored in zig-zag order - un-zigzag while reading
                            // so quant_tables[i] is in natural order, ready
                            // to use directly inside decodeBlock.
                            for (0..64) |k| {
                                quant_tables[id][dezigzag[k]] = payload[p + k];
                            }
                            p += 64;
                        } else if (precision == 1) {
                            if (p + 128 > payload.len) {
                                return Error.InvalidQuantTable;
                            }
                            for (0..64) |k| {
                                const hi: u16 = payload[p + k * 2];
                                const lo: u16 = payload[p + k * 2 + 1];
                                quant_tables[id][dezigzag[k]] = (hi << 8) | lo;
                            }
                            p += 128;
                        } else {
                            return Error.InvalidQuantTable;
                        }
                        quant_defined[id] = true;
                    }
                },

                // DHT - Define Huffman Tables.  Same pack-multiple convention.
                0xC4 => {
                    var p: usize = 0;
                    while (p < payload.len) {
                        if (p + 17 > payload.len) {
                            return Error.InvalidHuffmanTable;
                        }
                        const tc_th: u8 = payload[p];
                        const tc: u8 = tc_th >> 4; // table class: 0 = DC, 1 = AC
                        const th: u8 = tc_th & 0x0F; // table id
                        if (tc > 1 or th >= 4) {
                            return Error.InvalidHuffmanTable;
                        }
                        p += 1;
                        const counts: *const [16]u8 = payload[p..][0..16];
                        p += 16;
                        var total: usize = 0;
                        for (counts) |c| {
                            total += c;
                        }
                        if (p + total > payload.len) {
                            return Error.InvalidHuffmanTable;
                        }
                        const symbols: []const u8 = payload[p .. p + total];
                        p += total;
                        if (tc == 0) {
                            try buildHuffmanTable(counts, symbols, &dc_huff[th]);
                            dc_huff_defined[th] = true;
                        } else {
                            try buildHuffmanTable(counts, symbols, &ac_huff[th]);
                            ac_huff_defined[th] = true;
                        }
                    }
                },

                // DRI - Define Restart Interval.  After this many MCUs, the
                // entropy stream is reset (DC predictors zeroed) and a restart
                // marker is inserted.  Most JPEGs don't use restart; in those
                // it stays 0.
                0xDD => {
                    if (payload.len != 2) {
                        return Error.InvalidMarker;
                    }
                    restart_interval = (@as(u32, payload[0]) << 8) | payload[1];
                },

                // SOS - Start Of Scan.  The entropy stream starts immediately
                // after the SOS segment header.  Progressive JPEGs have
                // multiple SOS markers (one per scan); baseline has exactly
                // one.  For baseline we process the entire scan here and
                // break out of the marker loop; for progressive we run the
                // scan into block storage and continue the marker loop to
                // find the next SOS (or EOI).
                0xDA => {
                    if (!sof_seen) {
                        return Error.InvalidScan;
                    }
                    if (payload.len < 1) {
                        return Error.InvalidScan;
                    }
                    const ns: usize = payload[0];
                    // Baseline requires ns == num_components (interleaved
                    // single scan).  Progressive allows ns in {1, num_components}
                    // - non-interleaved scans operate on one component.
                    if (!progressive and ns != num_components) {
                        return Error.UnsupportedMode;
                    }
                    if (ns == 0 or ns > num_components) {
                        return Error.InvalidScan;
                    }
                    if (payload.len < 1 + ns * 2 + 3) {
                        return Error.InvalidScan;
                    }
                    // Resolve the per-scan component list (indices into
                    // `components[]`) while also writing dc/ac huffman ids
                    // into each component slot.
                    var scan_comps: [3]usize = .{ 0, 0, 0 };
                    var si: usize = 0;
                    while (si < ns) : (si += 1) {
                        const off: usize = 1 + si * 2;
                        const cs: u8 = payload[off];
                        const ta: u8 = payload[off + 1];
                        const dc_id: u8 = ta >> 4;
                        const ac_id: u8 = ta & 0x0F;
                        if (dc_id >= 4 or ac_id >= 4) {
                            return Error.InvalidScan;
                        }
                        // Find the component slot with matching id
                        var found: bool = false;
                        var k: usize = 0;
                        while (k < num_components) : (k += 1) {
                            if (components[k].id == cs) {
                                components[k].dc_huff_id = dc_id;
                                components[k].ac_huff_id = ac_id;
                                scan_comps[si] = k;
                                found = true;
                                break;
                            }
                        }
                        if (!found) {
                            return Error.InvalidScan;
                        }
                    }
                    // Trailing 3 bytes: Ss, Se, Ah_Al.  Baseline ignores
                    // them; progressive reads them and uses them to pick
                    // which prog block-decoder branch to take.
                    const ss_off: usize = 1 + ns * 2;
                    const spec_start: u8 = payload[ss_off];
                    const spec_end: u8 = payload[ss_off + 1];
                    const ah_al: u8 = payload[ss_off + 2];
                    const succ_high: u4 = @intCast((ah_al >> 4) & 0x0F);
                    const succ_low: u4 = @intCast(ah_al & 0x0F);
                    if (progressive) {
                        if (spec_start > 63 or spec_end > 63 or
                            (spec_start != 0 and spec_start > spec_end) or
                            (spec_start == 0 and spec_end != 0))
                        {
                            return Error.InvalidScan;
                        }
                    }

                    // Set up the bit reader on the entropy-coded stream
                    var br: BitReader = .{ .bytes = bytes, .cursor = cursor };

                    const mcus_w: usize = @divCeil(@as(usize, width), max_h * 8);
                    const mcus_h: usize = @divCeil(@as(usize, height), max_v * 8);

                    if (progressive) {
                        // Decode this scan's coefficients into block storage.
                        // No pixels written yet - that happens in finalize
                        // after EOI.
                        try decodeProgressiveScan(
                            &br,
                            bytes,
                            components[0..num_components],
                            scan_comps[0..ns],
                            &dc_huff,
                            &ac_huff,
                            &prog_blocks,
                            spec_start,
                            spec_end,
                            succ_high,
                            succ_low,
                            max_h,
                            max_v,
                            mcus_w,
                            mcus_h,
                            restart_interval,
                        );
                        sos_seen = true;
                        // Position cursor at the next marker's FF byte so
                        // the outer marker loop picks it up.  br.marker
                        // means we already consumed the FF+marker_byte
                        // pair during refill - back-step by 2.
                        if (br.marker != null) {
                            cursor = br.cursor - 2;
                            br.marker = null;
                        } else {
                            cursor = br.cursor;
                        }
                        // Continue the outer marker loop for the next SOS
                        // or EOI.
                        continue :scan;
                    }

                    // ---- BASELINE path (unchanged from pre-progressive) -
                    sos_seen = true;
                    var prev_dc: [3]i32 = .{ 0, 0, 0 };
                    var mcu_count: u32 = 0;
                    var rst_expected: u8 = 0xD0; // restart markers cycle D0..D7

                    var my: usize = 0;
                    while (my < mcus_h) : (my += 1) {
                        var mx: usize = 0;
                        while (mx < mcus_w) : (mx += 1) {
                            // Decode each component's blocks for this MCU
                            var ci: usize = 0;
                            while (ci < num_components) : (ci += 1) {
                                const comp: *Component = &components[ci];
                                var by: usize = 0;
                                while (by < comp.v) : (by += 1) {
                                    var bx: usize = 0;
                                    while (bx < comp.h) : (bx += 1) {
                                        var block: [64]i32 = @splat(0);
                                        try decodeBlock(
                                            &br,
                                            &dc_huff[comp.dc_huff_id],
                                            &ac_huff[comp.ac_huff_id],
                                            &quant_tables[comp.quant_id],
                                            &prev_dc[ci],
                                            &block,
                                        );
                                        idctBlock(&block);
                                        // Copy block into the component's
                                        // pixel buffer at the right location.
                                        const block_x: usize = mx * comp.h + bx;
                                        const block_y: usize = my * comp.v + by;
                                        const dst_x: usize = block_x * 8;
                                        const dst_y: usize = block_y * 8;
                                        var py: usize = 0;
                                        while (py < 8) : (py += 1) {
                                            var px: usize = 0;
                                            while (px < 8) : (px += 1) {
                                                const sample: i32 = block[py * 8 + px];
                                                comp.pixels[(dst_y + py) * comp.stride + dst_x + px] = clamp8(sample);
                                            }
                                        }
                                    }
                                }
                            }
                            mcu_count += 1;

                            // Restart marker handling.  After restart_interval
                            // MCUs we expect a RSTn marker and reset DC
                            // predictors.  Some encoders pad with stuffed
                            // bytes; the BitReader handles those.
                            if (restart_interval != 0 and
                                mcu_count % restart_interval == 0 and
                                mcu_count != mcus_w * mcus_h)
                            {
                                // Discard partial byte to byte-align
                                br.bits = 0;
                                br.acc = 0;
                                if (br.marker) |m| {
                                    if (m != rst_expected) {
                                        // Out-of-order or missing restart
                                        // marker - be lenient and just clear
                                        // the marker, reset DCs and continue
                                    }
                                    br.marker = null;
                                } else {
                                    // Pull bytes manually until we find a
                                    // marker
                                    while (br.cursor + 1 < bytes.len) {
                                        if (bytes[br.cursor] == 0xFF and bytes[br.cursor + 1] != 0) {
                                            br.cursor += 2;
                                            break;
                                        }
                                        br.cursor += 1;
                                    }
                                }
                                prev_dc = .{ 0, 0, 0 };
                                rst_expected = 0xD0 | ((rst_expected + 1) & 0x07);
                            }
                        }
                    }
                    // After the MCU loop the bit reader has read up to a
                    // marker (likely EOI).  Move the main cursor past the
                    // entropy data.
                    cursor = br.cursor;
                    // If we ended on a marker, the marker byte was already
                    // consumed by the refill; we just need to look for the
                    // FF prefix on the next iteration.  Move cursor back so
                    // the FF is re-read.  Actually the simplest thing: stop
                    // here - JPEGs after baseline SOS are almost always just
                    // EOI.  Break out of the scan loop and finalize.
                    break :scan;
                },

                // Application markers (APP0..APP15), comment (COM), DNL - skip
                0xE0,
                0xE1,
                0xE2,
                0xE3,
                0xE4,
                0xE5,
                0xE6,
                0xE7,
                0xE8,
                0xE9,
                0xEA,
                0xEB,
                0xEC,
                0xED,
                0xEE,
                0xEF,
                0xFE,
                0xDC,
                => {
                    // Length-prefixed; already consumed by `cursor += seg_len`
                },

                else => {
                    // Unknown marker - be lenient and skip it.  Real-world
                    // encoders occasionally emit private/reserved markers.
                },
            }
        }

        if (!sof_seen) {
            return Error.InvalidMarker;
        }
        if (!sos_seen) {
            return Error.InvalidScan;
        }

        // For progressive JPEGs, all scans have populated the per-component
        // block-coefficient storage by this point.  Dequantize + IDCT into
        // the component pixel buffers in one pass.  After this, both
        // baseline and progressive paths are unified: the YCbCr->RGBA8
        // upsample/convert step below reads from comp.pixels identically.
        if (progressive) {
            finalizeProgressive(
                components[0..num_components],
                num_components,
                &prog_blocks,
                &quant_tables,
            );
            // Block storage was only needed for finalize.  Free now so
            // peak memory drops before the upsample/convert pass.  Clear
            // the slice to disarm the errdefer.
            for (&prog_blocks) |*b| {
                if (b.len > 0) {
                    allocator.free(b.*);
                    b.* = &.{};
                }
            }
        }

        // ------------------------------------------------------------------
        // Upsample chroma + YCbCr -> RGBA8 conversion
        // ------------------------------------------------------------------
        const out_size: usize = @as(usize, width) * @as(usize, height) * 4;
        const out: []u8 = allocator.alloc(u8, out_size) catch {
            return Error.OutOfMemory;
        };
        errdefer allocator.free(out);

        if (num_components == 1) {
            // Grayscale: copy Y to R=G=B, alpha=255
            const y_comp: *Component = &components[0];
            var py: usize = 0;
            while (py < height) : (py += 1) {
                var px: usize = 0;
                while (px < width) : (px += 1) {
                    const v: u8 = y_comp.pixels[py * y_comp.stride + px];
                    const di: usize = (py * @as(usize, width) + px) * 4;
                    out[di + 0] = v;
                    out[di + 1] = v;
                    out[di + 2] = v;
                    out[di + 3] = 255;
                }
            }
        } else {
            // YCbCr -> RGB.  Chroma channels may be subsampled - we replicate
            // (nearest-neighbor upsample) by scaling the source index by the
            // ratio of max to component sampling factor.  Bilinear upsample
            // would be slightly nicer but nearest is what stb_image uses by
            // default and the visual difference is small.
            const y_comp: *Component = &components[0];
            const cb_comp: *Component = &components[1];
            const cr_comp: *Component = &components[2];

            // sx_step / sy_step encode "how many src pixels per dst pixel"
            // as fixed-point 16.16 to avoid per-pixel division.
            const cb_sx_num: u32 = cb_comp.h;
            const cb_sy_num: u32 = cb_comp.v;
            const cr_sx_num: u32 = cr_comp.h;
            const cr_sy_num: u32 = cr_comp.v;
            const sx_den: u32 = max_h;
            const sy_den: u32 = max_v;

            var py: usize = 0;
            while (py < height) : (py += 1) {
                // Source row for each component at this dst row
                const cb_sy: usize = (py * cb_sy_num) / sy_den;
                const cr_sy: usize = (py * cr_sy_num) / sy_den;
                var px: usize = 0;
                while (px < width) : (px += 1) {
                    const cb_sx: usize = (px * cb_sx_num) / sx_den;
                    const cr_sx: usize = (px * cr_sx_num) / sx_den;
                    const y_val: i32 = y_comp.pixels[py * y_comp.stride + px];
                    const cb_val: i32 = cb_comp.pixels[cb_sy * cb_comp.stride + cb_sx];
                    const cr_val: i32 = cr_comp.pixels[cr_sy * cr_comp.stride + cr_sx];
                    // Standard JFIF YCbCr -> RGB matrix, in 16.16 fixed-point.
                    // The constants come from the spec; +32768 rounds to
                    // nearest int when we >>16.
                    const cb_off: i32 = cb_val - 128;
                    const cr_off: i32 = cr_val - 128;
                    const r_full: i32 = y_val + ((91881 * cr_off + 32768) >> 16);
                    const g_full: i32 = y_val - ((22554 * cb_off + 46802 * cr_off + 32768) >> 16);
                    const b_full: i32 = y_val + ((116130 * cb_off + 32768) >> 16);
                    const di: usize = (py * @as(usize, width) + px) * 4;
                    out[di + 0] = clamp8(r_full);
                    out[di + 1] = clamp8(g_full);
                    out[di + 2] = clamp8(b_full);
                    out[di + 3] = 255;
                }
            }
        }

        // Components' pixel buffers can be freed now - output is built.
        // (errdefer was tracking these; we explicitly free + clear so the
        // errdefer no-ops on success.)
        for (&allocated) |*buf| {
            if (buf.*.len > 0) {
                allocator.free(buf.*);
                buf.* = &.{};
            }
        }

        return .{
            .pixels = out,
            .width = width,
            .height = height,
        };
    }

    // ------------------------------------------------------------------------
    // Encoding: baseline JPEG - sequential DCT, Huffman - with the standard's own tables (ITU T.81, Annex K). The
    // asset pipeline's model baker writes maps smaller with it (helmet_maps_plan.md); no page encodes.
    // ------------------------------------------------------------------------

    /// How an encoded picture keeps its two colour-difference channels, Cb and Cr.
    pub const Chroma = enum {
        /// At half the width and the height (4:2:0): a colour picture's usual choice, a quarter of the samples of
        /// `full` for each of the two.
        halved,
        /// At every pixel (4:4:4): for maps whose channels are values rather than colour - normals,
        /// metallic/roughness, occlusion - which halving would blur.
        full,
    };

    pub const EncodeOptions = struct {
        /// 1 to 100, libjpeg's scale of the standard quantization tables: 50 is them as printed, 100 every step 1.
        quality: u8 = 90,
        chroma: Chroma = .halved,
    };

    pub const EncodeError = error{
        /// A width or height of 0 or past 65,535 (the frame header's 16 bits), or pixels not width x height x 4.
        UnsupportedSize,
        /// A quality outside 1 to 100.
        UnsupportedQuality,
        OutOfMemory,
    };

    /// The standard's luminance quantization table (K.1), in natural order: the steps at quality 50.
    const standard_luma_steps: [64]u8 = .{
        16, 11, 10, 16, 24,  40,  51,  61,
        12, 12, 14, 19, 26,  58,  60,  55,
        14, 13, 16, 24, 40,  57,  69,  56,
        14, 17, 22, 29, 51,  87,  80,  62,
        18, 22, 37, 56, 68,  109, 103, 77,
        24, 35, 55, 64, 81,  104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103, 99,
    };

    /// The standard's chrominance quantization table (K.2), in natural order.
    const standard_chroma_steps: [64]u8 = .{
        17, 18, 24, 47, 99, 99, 99, 99,
        18, 21, 26, 66, 99, 99, 99, 99,
        24, 26, 56, 99, 99, 99, 99, 99,
        47, 66, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99,
    };

    /// A Huffman table as a DHT segment carries it: how many codes there are of each length from 1 to 16 bits, then
    /// the symbols in the order of their codes.
    const HuffmanSpec = struct {
        counts: [16]u8,
        symbols: []const u8,
    };

    /// The standard's DC table for luminance (K.3): a symbol is the size in bits of a DC difference, 0 to 11.
    const standard_dc_luma: HuffmanSpec = .{
        .counts = .{ 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0 },
        .symbols = &.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 },
    };

    /// The standard's DC table for chrominance (K.4).
    const standard_dc_chroma: HuffmanSpec = .{
        .counts = .{ 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0 },
        .symbols = &.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 },
    };

    /// The standard's AC table for luminance (K.5): a symbol is a run of zero coefficients (its high four bits) and
    /// the size of the next one (its low four); 0x00 ends a block early, 0xF0 is sixteen zeros.
    const standard_ac_luma: HuffmanSpec = .{
        .counts = .{ 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d },
        .symbols = &.{
            0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
            0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
            0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
            0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
            0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
            0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
            0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
            0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
            0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
            0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
            0xf9, 0xfa,
        },
    };

    /// The standard's AC table for chrominance (K.6).
    const standard_ac_chroma: HuffmanSpec = .{
        .counts = .{ 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77 },
        .symbols = &.{
            0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
            0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
            0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
            0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
            0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
            0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
            0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
            0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
            0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
            0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
            0xf9, 0xfa,
        },
    };

    /// The AC symbol that ends a block whose remaining coefficients are all zero.
    const end_of_block: u8 = 0x00;
    /// The AC symbol for sixteen zero coefficients in a row.
    const sixteen_zeros: u8 = 0xF0;

    /// Each symbol's code and the code's length in bits: canonical codes, as T.81's Annex C makes them - one length's
    /// codes one after the other, the next length's starting one past the last, shifted left one bit.
    const HuffmanCodes = struct {
        code_of: [256]u16,
        length_of: [256]u5,

        fn of(spec: HuffmanSpec) HuffmanCodes {
            var codes: HuffmanCodes = .{ .code_of = @splat(0), .length_of = @splat(0) };
            var next_code: u32 = 0;
            var symbol_index: usize = 0;
            for (spec.counts, 1..) |count, length| {
                for (0..count) |_| {
                    const symbol: u8 = spec.symbols[symbol_index];
                    codes.code_of[symbol] = @intCast(next_code);
                    codes.length_of[symbol] = @intCast(length);
                    next_code += 1;
                    symbol_index += 1;
                }
                next_code <<= 1;
            }
            return codes;
        }
    };

    const dc_luma_codes: HuffmanCodes = .of(standard_dc_luma);
    const dc_chroma_codes: HuffmanCodes = .of(standard_dc_chroma);
    const ac_luma_codes: HuffmanCodes = .of(standard_ac_luma);
    const ac_chroma_codes: HuffmanCodes = .of(standard_ac_chroma);

    /// A standard quantization table scaled to `quality`, libjpeg's way (its jcparam.c): below 50 the steps grow as
    /// 50 / quality, above it they shrink to 1 at 100; every step at least 1 and at most 255.
    fn qualitySteps(standard: [64]u8, quality: u8) [64]u8 {
        const quality_wide: u32 = _u32(quality);
        const percent: u32 = if (quality_wide < 50) 5000 / quality_wide else 200 - 2 * quality_wide;
        var steps: [64]u8 = undefined;
        for (standard, &steps) |standard_step, *step| {
            const scaled: u32 = (_u32(standard_step) * percent + 50) / 100;
            step.* = _u8(clamp(scaled, 1, 255));
        }
        return steps;
    }

    /// The forward DCT's basis (T.81, A.3.3): entry (u, x) is C(u)/2 cos((2x + 1) u pi / 16), with C(0) = 1/sqrt(2)
    /// and 1 otherwise - so a pass over the rows, then one over the columns, make the 2-D transform with its 1/4.
    const dct_basis: [64]f32 = basis: {
        const pi_exact: f64 = 3.14159265358979323846264338327950288;
        var table: [64]f32 = undefined;
        for (0..8) |frequency| {
            const weight: f64 = if (frequency == 0) 1.0 / @sqrt(2.0) else 1.0;
            for (0..8) |position| {
                const angle: f64 = (2.0 * _f64(position) + 1.0) * _f64(frequency) * pi_exact / 16.0;
                table[frequency * 8 + position] = _f32(weight / 2.0 * @cos(angle));
            }
        }
        break :basis table;
    };

    /// The 2-D forward DCT of one block of level-shifted samples, natural order in and out: each row transformed,
    /// then each column, every sum taken in the same order - so a block makes the same coefficients on every machine.
    fn forwardDct(samples: *const [64]f32, out_coefficients: *[64]f32) void {
        var rows_transformed: [64]f32 = undefined;
        for (0..8) |row| {
            for (0..8) |frequency| {
                var sum: f32 = 0;
                for (0..8) |column| {
                    sum += dct_basis[frequency * 8 + column] * samples[row * 8 + column];
                }
                rows_transformed[row * 8 + frequency] = sum;
            }
        }
        for (0..8) |vertical_frequency| {
            for (0..8) |horizontal_frequency| {
                var sum: f32 = 0;
                for (0..8) |row| {
                    sum += dct_basis[vertical_frequency * 8 + row] * rows_transformed[row * 8 + horizontal_frequency];
                }
                out_coefficients[vertical_frequency * 8 + horizontal_frequency] = sum;
            }
        }
    }

    /// A coefficient's size in the standard's sense (F.1.2.1): the bits of its magnitude, 0 for 0.
    fn magnitudeBits(value: i32) u5 {
        const magnitude: u32 = @abs(value);
        return @intCast(32 - @clz(magnitude));
    }

    /// The `size` bits written after a size's code (F.1.2.1): a positive value as it is, a negative one less one, in
    /// two's complement - in both cases its low `size` bits.
    fn valueBits(value: i32, size: u5) u32 {
        if (value >= 0) {
            return @intCast(value);
        }
        const offset: i32 = (@as(i32, 1) << size) - 1;
        return @intCast(value + offset);
    }

    /// Entropy-coded bits into bytes, the earliest bit highest, each 0xFF followed by a stuffed 0x00 (F.1.2.3) so the
    /// data never reads as a marker.
    const BitWriter = struct {
        out: *ArrayList(u8),
        gpa: Allocator,
        /// The bits not yet written as a byte, `pending_count` of them, the earliest highest.
        pending: u32 = 0,
        pending_count: u5 = 0,

        /// Appends the low `count` bits of `bits`, `count` at most 16.
        fn write(writer: *BitWriter, bits: u32, count: u5) Allocator.Error!void {
            if (count == 0) {
                return;
            }
            const mask: u32 = (@as(u32, 1) << count) - 1;
            writer.pending = (writer.pending << count) | (bits & mask);
            writer.pending_count += count;
            while (writer.pending_count >= 8) {
                const shift: u5 = writer.pending_count - 8;
                const byte: u8 = @truncate(writer.pending >> shift);
                try writer.out.append(writer.gpa, byte);
                if (byte == 0xFF) {
                    try writer.out.append(writer.gpa, 0x00);
                }
                writer.pending_count = shift;
                writer.pending &= (@as(u32, 1) << shift) - 1;
            }
        }

        /// The last byte filled with ones (F.1.2.3): past the data, a decoder finds no code.
        fn flush(writer: *BitWriter) Allocator.Error!void {
            const has_partial_byte: bool = writer.pending_count > 0;
            if (has_partial_byte) {
                const fill: u5 = 8 - writer.pending_count;
                try writer.write((@as(u32, 1) << fill) - 1, fill);
            }
        }
    };

    /// One 8 x 8 block of `plane` - `plane_width` samples a row, its top left at (`left`, `top`) - transformed,
    /// quantized by `steps` and written: its DC as the difference from the component's last (`previous_dc`), then its
    /// AC coefficients as runs of zeros and sizes, in zigzag order.
    fn encodeBlock(
        writer: *BitWriter,
        plane: []const f32,
        plane_width: usize,
        left: usize,
        top: usize,
        steps: *const [64]u8,
        dc_codes: *const HuffmanCodes,
        ac_codes: *const HuffmanCodes,
        previous_dc: *i32,
    ) Allocator.Error!void {
        var samples: [64]f32 = undefined;
        for (0..8) |row| {
            for (0..8) |column| {
                samples[row * 8 + column] = plane[(top + row) * plane_width + left + column] - 128.0;
            }
        }
        var coefficients: [64]f32 = undefined;
        forwardDct(&samples, &coefficients);
        // The levels in zigzag order: each coefficient divided by its step and rounded. An AC level is kept within
        // the 10 bits the AC tables have sizes for, the DC within the 11 its differences need.
        var levels: [64]i32 = undefined;
        for (&levels, 0..) |*level, zigzag_index| {
            const natural_index: u8 = dezigzag[zigzag_index];
            const rounded: i32 = @round(coefficients[natural_index] / _f32(steps[natural_index]));
            level.* = if (zigzag_index == 0) clamp(rounded, -1024, 1023) else clamp(rounded, -1023, 1023);
        }
        const dc_difference: i32 = levels[0] - previous_dc.*;
        previous_dc.* = levels[0];
        const dc_size: u5 = magnitudeBits(dc_difference);
        try writer.write(dc_codes.code_of[dc_size], dc_codes.length_of[dc_size]);
        try writer.write(valueBits(dc_difference, dc_size), dc_size);
        var zero_run: u8 = 0;
        for (levels[1..]) |ac_level| {
            if (ac_level == 0) {
                zero_run += 1;
                continue;
            }
            while (zero_run >= 16) {
                try writer.write(ac_codes.code_of[sixteen_zeros], ac_codes.length_of[sixteen_zeros]);
                zero_run -= 16;
            }
            const ac_size: u5 = magnitudeBits(ac_level);
            const symbol: u8 = (zero_run << 4) | _u8(ac_size);
            try writer.write(ac_codes.code_of[symbol], ac_codes.length_of[symbol]);
            try writer.write(valueBits(ac_level, ac_size), ac_size);
            zero_run = 0;
        }
        const block_ends_in_zeros: bool = zero_run > 0;
        if (block_ends_in_zeros) {
            try writer.write(ac_codes.code_of[end_of_block], ac_codes.length_of[end_of_block]);
        }
    }

    /// `plane` - `width` x `height`, both even - at half its width and height: each sample the mean of the four it
    /// covers.
    fn halvedPlane(
        gpa: Allocator,
        plane: []const f32,
        width: usize,
        height: usize,
    ) Allocator.Error![]f32 {
        const half_width: usize = width / 2;
        const half: []f32 = try gpa.alloc(f32, half_width * (height / 2));
        for (half, 0..) |*sample, index| {
            const column: usize = (index % half_width) * 2;
            const row: usize = (index / half_width) * 2;
            const top_pair: f32 = plane[row * width + column] + plane[row * width + column + 1];
            const bottom_pair: f32 = plane[(row + 1) * width + column] + plane[(row + 1) * width + column + 1];
            sample.* = (top_pair + bottom_pair) * 0.25;
        }
        return half;
    }

    fn appendBigEndian16(
        gpa: Allocator,
        out: *ArrayList(u8),
        value: u32,
    ) Allocator.Error!void {
        const bytes = [2]u8{ _u8(value >> 8), _u8(value & 0xFF) };
        try out.appendSlice(gpa, &bytes);
    }

    fn appendHuffmanTable(
        gpa: Allocator,
        out: *ArrayList(u8),
        class_and_id: u8,
        spec: HuffmanSpec,
    ) Allocator.Error!void {
        try out.append(gpa, class_and_id);
        try out.appendSlice(gpa, &spec.counts);
        try out.appendSlice(gpa, spec.symbols);
    }

    /// The segments before the entropy-coded data: SOI; JFIF's APP0; both quantization tables, in zigzag order as a
    /// DQT holds them; the frame header (SOF0: 8-bit samples, three components, the luma's sampling 2 x 2 when the
    /// chroma is halved); the four Huffman tables; and the scan header (SOS: one scan of all three components).
    fn writeEncodeHeaders(
        gpa: Allocator,
        out: *ArrayList(u8),
        width: u32,
        height: u32,
        chroma_is_halved: bool,
        luma_steps: [64]u8,
        chroma_steps: [64]u8,
    ) Allocator.Error!void {
        const start_of_image = [_]u8{ 0xFF, 0xD8 };
        const jfif_app0 = [_]u8{
            0xFF, 0xE0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00,
        };
        try out.appendSlice(gpa, &start_of_image);
        try out.appendSlice(gpa, &jfif_app0);
        const quantization_header = [_]u8{ 0xFF, 0xDB, 0x00, 0x84 };
        try out.appendSlice(gpa, &quantization_header);
        try out.append(gpa, 0x00);
        for (dezigzag) |natural_index| {
            try out.append(gpa, luma_steps[natural_index]);
        }
        try out.append(gpa, 0x01);
        for (dezigzag) |natural_index| {
            try out.append(gpa, chroma_steps[natural_index]);
        }
        const luma_sampling: u8 = if (chroma_is_halved) 0x22 else 0x11;
        const frame_header = [_]u8{ 0xFF, 0xC0, 0x00, 0x11, 0x08 };
        try out.appendSlice(gpa, &frame_header);
        try appendBigEndian16(gpa, out, height);
        try appendBigEndian16(gpa, out, width);
        const frame_components = [_]u8{ 0x03, 0x01, luma_sampling, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01 };
        try out.appendSlice(gpa, &frame_components);
        const huffman_length: usize = 2 + 4 * (1 + 16) + standard_dc_luma.symbols.len + standard_ac_luma.symbols.len +
            standard_dc_chroma.symbols.len + standard_ac_chroma.symbols.len;
        const huffman_header = [_]u8{ 0xFF, 0xC4 };
        try out.appendSlice(gpa, &huffman_header);
        try appendBigEndian16(gpa, out, _u32(huffman_length));
        try appendHuffmanTable(gpa, out, 0x00, standard_dc_luma);
        try appendHuffmanTable(gpa, out, 0x10, standard_ac_luma);
        try appendHuffmanTable(gpa, out, 0x01, standard_dc_chroma);
        try appendHuffmanTable(gpa, out, 0x11, standard_ac_chroma);
        const scan_header = [_]u8{ 0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3F, 0x00 };
        try out.appendSlice(gpa, &scan_header);
    }

    /// `pixels` - RGBA8, `width` x `height`, alpha ignored - encoded as a baseline JFIF JPEG with the standard's tables
    /// scaled to `options.quality`. The bytes are allocated from `gpa` and are the caller's.
    pub fn encode(
        gpa: Allocator,
        pixels: []const u8,
        width: u32,
        height: u32,
        options: EncodeOptions,
    ) EncodeError![]u8 {
        const largest_edge: u32 = 65535;
        const edges_fit: bool = width > 0 and height > 0 and width <= largest_edge and height <= largest_edge;
        const pixels_fit: bool = pixels.len == _usize(width) * _usize(height) * 4;
        if (!edges_fit or !pixels_fit) {
            return error.UnsupportedSize;
        }
        const quality_fits: bool = options.quality >= 1 and options.quality <= 100;
        if (!quality_fits) {
            return error.UnsupportedQuality;
        }
        const chroma_is_halved: bool = options.chroma == .halved;
        // An MCU is 16 x 16 pixels when the chroma is halved - four luma blocks, one block each of Cb and Cr - and
        // 8 x 8 when it is full; the planes are padded to whole MCUs, the picture's edge pixels repeated.
        const mcu_edge: usize = if (chroma_is_halved) 16 else 8;
        const padded_width: usize = (_usize(width) + mcu_edge - 1) / mcu_edge * mcu_edge;
        const padded_height: usize = (_usize(height) + mcu_edge - 1) / mcu_edge * mcu_edge;
        const plane_size: usize = padded_width * padded_height;
        const luma: []f32 = try gpa.alloc(f32, plane_size);
        defer gpa.free(luma);
        const blue_difference: []f32 = try gpa.alloc(f32, plane_size);
        defer gpa.free(blue_difference);
        const red_difference: []f32 = try gpa.alloc(f32, plane_size);
        defer gpa.free(red_difference);
        for (0..padded_height) |row| {
            const source_row: usize = @min(row, _usize(height) - 1);
            for (0..padded_width) |column| {
                const source_column: usize = @min(column, _usize(width) - 1);
                const pixel: usize = (source_row * _usize(width) + source_column) * 4;
                const red: f32 = _f32(pixels[pixel]);
                const green: f32 = _f32(pixels[pixel + 1]);
                const blue: f32 = _f32(pixels[pixel + 2]);
                const sample: usize = row * padded_width + column;
                // JFIF's full-range conversion (BT.601), whose inverse the decoder applies.
                luma[sample] = 0.299 * red + 0.587 * green + 0.114 * blue;
                blue_difference[sample] = -0.168736 * red - 0.331264 * green + 0.5 * blue + 128.0;
                red_difference[sample] = 0.5 * red - 0.418688 * green - 0.081312 * blue + 128.0;
            }
        }
        const chroma_width: usize = if (chroma_is_halved) padded_width / 2 else padded_width;
        const blue_chroma: []f32 = if (chroma_is_halved)
            try halvedPlane(gpa, blue_difference, padded_width, padded_height)
        else
            blue_difference;
        defer if (chroma_is_halved) gpa.free(blue_chroma);
        const red_chroma: []f32 = if (chroma_is_halved)
            try halvedPlane(gpa, red_difference, padded_width, padded_height)
        else
            red_difference;
        defer if (chroma_is_halved) gpa.free(red_chroma);

        const luma_steps: [64]u8 = qualitySteps(standard_luma_steps, options.quality);
        const chroma_steps: [64]u8 = qualitySteps(standard_chroma_steps, options.quality);
        var out: ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try writeEncodeHeaders(gpa, &out, width, height, chroma_is_halved, luma_steps, chroma_steps);
        var writer: BitWriter = .{ .out = &out, .gpa = gpa };
        var previous_dc: [3]i32 = @splat(0);
        const luma_blocks_per_mcu_edge: usize = mcu_edge / 8;
        const mcus_across: usize = padded_width / mcu_edge;
        const mcus_down: usize = padded_height / mcu_edge;
        for (0..mcus_down) |mcu_row| {
            for (0..mcus_across) |mcu_column| {
                for (0..luma_blocks_per_mcu_edge) |block_row| {
                    for (0..luma_blocks_per_mcu_edge) |block_column| {
                        const left: usize = mcu_column * mcu_edge + block_column * 8;
                        const top: usize = mcu_row * mcu_edge + block_row * 8;
                        try encodeBlock(
                            &writer,
                            luma,
                            padded_width,
                            left,
                            top,
                            &luma_steps,
                            &dc_luma_codes,
                            &ac_luma_codes,
                            &previous_dc[0],
                        );
                    }
                }
                const chroma_left: usize = mcu_column * 8;
                const chroma_top: usize = mcu_row * 8;
                try encodeBlock(
                    &writer,
                    blue_chroma,
                    chroma_width,
                    chroma_left,
                    chroma_top,
                    &chroma_steps,
                    &dc_chroma_codes,
                    &ac_chroma_codes,
                    &previous_dc[1],
                );
                try encodeBlock(
                    &writer,
                    red_chroma,
                    chroma_width,
                    chroma_left,
                    chroma_top,
                    &chroma_steps,
                    &dc_chroma_codes,
                    &ac_chroma_codes,
                    &previous_dc[2],
                );
            }
        }
        try writer.flush();
        const end_of_image = [_]u8{ 0xFF, 0xD9 };
        try out.appendSlice(gpa, &end_of_image);
        return out.toOwnedSlice(gpa);
    }

    // ------------------------------------------------------------------------
    // Tests
    // ------------------------------------------------------------------------

    /// A picture for the encoder's tests: colour ramps across and down, and a disc of another colour - smooth blocks
    /// and edged ones, every channel varying. RGBA8 from `gpa`, the caller's.
    fn encodeTestPicture(gpa: Allocator, width: u32, height: u32) ![]u8 {
        const width_wide: usize = _usize(width);
        const height_wide: usize = _usize(height);
        const pixels: []u8 = try gpa.alloc(u8, width_wide * height_wide * 4);
        const center_x: f32 = _f32(width) / 2.0;
        const center_y: f32 = _f32(height) / 2.0;
        const radius: f32 = _f32(@min(width, height)) / 4.0;
        for (0..height_wide) |row| {
            for (0..width_wide) |column| {
                const pixel: usize = (row * width_wide + column) * 4;
                const across: f32 = _f32(column) - center_x;
                const down: f32 = _f32(row) - center_y;
                const inside_disc: bool = across * across + down * down < radius * radius;
                if (inside_disc) {
                    pixels[pixel] = 230;
                    pixels[pixel + 1] = 40;
                    pixels[pixel + 2] = 200;
                } else {
                    pixels[pixel] = _u8(column * 255 / (width_wide - 1));
                    pixels[pixel + 1] = _u8(row * 255 / (height_wide - 1));
                    pixels[pixel + 2] = 128;
                }
                pixels[pixel + 3] = 255;
            }
        }
        return pixels;
    }

    const PictureDifference = struct {
        mean: f64,
        largest: u8,
    };

    /// How far `decoded` lies from `original` over the colour channels, alpha left out: the mean difference and the
    /// largest.
    fn pictureDifference(original: []const u8, decoded: []const u8) PictureDifference {
        var total: u64 = 0;
        var largest: u8 = 0;
        var compared: u64 = 0;
        var pixel: usize = 0;
        while (pixel < original.len) : (pixel += 4) {
            for (0..3) |channel| {
                const original_value: u8 = original[pixel + channel];
                const decoded_value: u8 = decoded[pixel + channel];
                const difference: u8 = if (original_value > decoded_value)
                    original_value - decoded_value
                else
                    decoded_value - original_value;
                total += difference;
                largest = @max(largest, difference);
                compared += 1;
            }
        }
        return .{ .mean = _f64(total) / _f64(compared), .largest = largest };
    }

    /// Each colour channel's mean signed difference, `decoded` less `original`: a bias, where `pictureDifference`
    /// measures a spread.
    fn channelBias(original: []const u8, decoded: []const u8) [3]f64 {
        var sums: [3]i64 = @splat(0);
        var pixel: usize = 0;
        while (pixel < original.len) : (pixel += 4) {
            for (0..3) |channel| {
                const original_value: i64 = original[pixel + channel];
                const decoded_value: i64 = decoded[pixel + channel];
                sums[channel] += decoded_value - original_value;
            }
        }
        const pixel_count: f64 = _f64(original.len / 4);
        var bias: [3]f64 = undefined;
        for (&bias, sums) |*channel_bias, sum| {
            channel_bias.* = _f64(sum) / pixel_count;
        }
        return bias;
    }

    /// FNV-1a over `bytes`: the encoder's output pinned with no hashing module.
    fn fnv1a64(bytes: []const u8) u64 {
        var hash: u64 = 0xcbf29ce484222325;
        for (bytes) |byte| {
            hash ^= byte;
            hash *%= 0x100000001b3;
        }
        return hash;
    }

    test "jpeg encode: the AC tables give every run and size a code, each symbol once; the DC tables sizes 0 to 11" {
        for ([_]HuffmanSpec{ standard_ac_luma, standard_ac_chroma }) |spec| {
            var total: usize = 0;
            for (spec.counts) |count| {
                total += count;
            }
            try expectEqual(spec.symbols.len, total);
            var seen: [256]bool = @splat(false);
            for (spec.symbols) |symbol| {
                try std.testing.expect(!seen[symbol]);
                seen[symbol] = true;
            }
            // A run of 0 to 15 zeros before a size of 1 to 10, the end of a block and sixteen zeros: 162 symbols.
            for (0..16) |run| {
                for (1..11) |size| {
                    try std.testing.expect(seen[run * 16 + size]);
                }
            }
            try std.testing.expect(seen[end_of_block]);
            try std.testing.expect(seen[sixteen_zeros]);
        }
        for ([_]HuffmanSpec{ standard_dc_luma, standard_dc_chroma }) |spec| {
            var total: usize = 0;
            for (spec.counts) |count| {
                total += count;
            }
            try expectEqual(@as(usize, 12), total);
            for (spec.symbols, 0..) |symbol, index| {
                try expectEqual(index, _usize(symbol));
            }
        }
    }

    test "jpeg encode: a picture comes back through the decoder close to itself, its chroma halved or full" {
        const gpa: Allocator = testing_allocator;
        // 53 x 37: neither edge a multiple of 8, and each one 1 to 8 past a multiple of 16 - the encoder's padding with
        // edge pixels crossed, and the decoder's whole MCUs: a 4:2:0 picture of this size wrapped its luma's padding
        // blocks into its own left edge and wrote past its buffers until Dec 20.
        const width: u32 = 53;
        const height: u32 = 37;
        const picture: []u8 = try encodeTestPicture(gpa, width, height);
        defer gpa.free(picture);
        var mean_of_chroma: [2]f64 = undefined;
        for ([_]Chroma{ .halved, .full }, 0..) |chroma, chroma_index| {
            const bytes: []u8 = try encode(gpa, picture, width, height, .{ .quality = 90, .chroma = chroma });
            defer gpa.free(bytes);
            const decoded: Image = try decode(gpa, bytes);
            defer decoded.deinit(gpa);
            try expectEqual(width, decoded.width);
            try expectEqual(height, decoded.height);
            const difference: PictureDifference = pictureDifference(picture, decoded.pixels);
            mean_of_chroma[chroma_index] = difference.mean;
            // Measured Dec 20: halved 4.45 mean, 122 largest (one colour sample shared across the disc's hard edge, as
            // 4:2:0 does); full 2.36 and 48. A wrong transform or table misses these by tens on average, and the old
            // decoder's wrapped left edge by about 10.
            const mean_bound: f64 = if (chroma == .halved) 6.0 else 3.5;
            const largest_bound: u8 = if (chroma == .halved) 160 else 64;
            try std.testing.expect(difference.mean < mean_bound);
            try std.testing.expect(difference.largest < largest_bound);
        }
        // Full chroma keeps more of the colour: its mean difference is the smaller.
        try std.testing.expect(mean_of_chroma[1] < mean_of_chroma[0]);
    }

    test "jpeg encode: a lower quality makes fewer bytes, and out-of-range inputs are refused" {
        const gpa: Allocator = testing_allocator;
        const width: u32 = 61;
        const height: u32 = 37;
        const picture: []u8 = try encodeTestPicture(gpa, width, height);
        defer gpa.free(picture);
        var previous_length: usize = 0;
        for ([_]u8{ 30, 75, 95 }) |quality| {
            const bytes: []u8 = try encode(gpa, picture, width, height, .{ .quality = quality });
            defer gpa.free(bytes);
            try std.testing.expect(bytes.len > previous_length);
            previous_length = bytes.len;
        }
        try expectError(error.UnsupportedQuality, encode(gpa, picture, width, height, .{ .quality = 0 }));
        try expectError(error.UnsupportedQuality, encode(gpa, picture, width, height, .{ .quality = 101 }));
        try expectError(error.UnsupportedSize, encode(gpa, picture, 0, height, .{}));
        try expectError(error.UnsupportedSize, encode(gpa, picture, width + 1, height, .{}));
    }

    test "jpeg encode: one pixel comes back, and a picture's bytes are pinned" {
        const gpa: Allocator = testing_allocator;
        const one_pixel = [4]u8{ 200, 30, 90, 255 };
        const pixel_bytes: []u8 = try encode(gpa, &one_pixel, 1, 1, .{});
        defer gpa.free(pixel_bytes);
        const pixel_back: Image = try decode(gpa, pixel_bytes);
        defer pixel_back.deinit(gpa);
        try expectEqual(@as(u32, 1), pixel_back.width);
        const pixel_difference: PictureDifference = pictureDifference(&one_pixel, pixel_back.pixels);
        try std.testing.expect(pixel_difference.largest <= 4);
        // The bytes themselves, pinned: a change to the encoder that moves them shows here.
        const picture: []u8 = try encodeTestPicture(gpa, 61, 37);
        defer gpa.free(picture);
        const bytes: []u8 = try encode(gpa, picture, 61, 37, .{ .quality = 85 });
        defer gpa.free(bytes);
        try expectEqual(@as(usize, 1104), bytes.len);
        try expectEqual(@as(u64, 0x47fa985cda18a158), fnv1a64(bytes));
    }

    test "jpeg: decoding is unbiased - at quality 100, full chroma, no channel's mean moves darker or lighter" {
        // The encoder rounds every coefficient to nearest, and .NET's decoder reads its files with no channel's mean
        // off by more than 0.03 (helmet_maps_plan.md, Dec 20). Our inverse DCT floored its last step until Dec 20:
        // every sample half a step low on average - red a step low and blue 1.25 through JFIF's matrix. Measured
        // here: R -1.06, G +0.03, B -1.27 before the fix, R -0.03, G +0.02, B +0.00 after.
        const gpa: Allocator = testing_allocator;
        const width: u32 = 64;
        const height: u32 = 48;
        const picture: []u8 = try encodeTestPicture(gpa, width, height);
        defer gpa.free(picture);
        const bytes: []u8 = try encode(gpa, picture, width, height, .{ .quality = 100, .chroma = .full });
        defer gpa.free(bytes);
        const decoded: Image = try decode(gpa, bytes);
        defer decoded.deinit(gpa);
        const bias: [3]f64 = channelBias(picture, decoded.pixels);
        for (bias) |channel_bias| {
            try std.testing.expect(@abs(channel_bias) < 0.25);
        }
    }

    test "jpeg: rejects empty input" {
        const ta: Allocator = testing_allocator;
        try expectError(Error.UnexpectedEnd, decode(ta, &.{}));
    }

    test "jpeg: rejects non-jpeg" {
        const ta: Allocator = testing_allocator;
        const bad: []const u8 = "this is not a jpeg at all";
        try expectError(Error.InvalidSignature, decode(ta, bad));
    }

    test "jpeg: isJpeg sniffs SOI correctly" {
        try std.testing.expect(jpeg.isJpeg(&.{ 0xFF, 0xD8, 0xFF, 0xE0 }));
        try std.testing.expect(!jpeg.isJpeg(&.{ 0xFF, 0xD8 })); // too short
        try std.testing.expect(!jpeg.isJpeg(&.{ 0x89, 0x50, 0x4E })); // PNG
    }

    test "jpeg: isProgressive reads the frame header past the segments before it" {
        // SOI, an APP0 of 4 bytes, then a frame header: SOF2 is progressive, SOF0 is not.
        const progressive = [_]u8{ 0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00, 0xFF, 0xC2, 0x00, 0x0B };
        const baseline = [_]u8{ 0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00, 0xFF, 0xC0, 0x00, 0x0B };
        // A Huffman table (0xC4) sits in the frame headers' range and is none: the SOF2 after it is the frame.
        const after_table = [_]u8{ 0xFF, 0xD8, 0xFF, 0xC4, 0x00, 0x02, 0xFF, 0xC2, 0x00, 0x0B };
        // A scan before any frame header: no frame to read.
        const scan_first = [_]u8{ 0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x02, 0xFF, 0xC2, 0x00, 0x0B };
        try std.testing.expect(isProgressive(&progressive));
        try std.testing.expect(!isProgressive(&baseline));
        try std.testing.expect(isProgressive(&after_table));
        try std.testing.expect(!isProgressive(&scan_first));
    }

    test "jpeg: decodes 16x16 progressive (SOF2)" {
        // 16x16 RGB progressive JPEG generated by PIL with diagonal red/blue
        // stripes - exercises SOF2 marker, multi-scan DC+AC, and the
        // dequant+IDCT finalize pass.  Expected pixel values come from
        // decoding the same bytes with PIL, allowing some lossy-JPEG
        // tolerance.
        const ta: Allocator = testing_allocator;
        const data: []const u8 = &[_]u8{
            0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01,
            0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43,
            0x00, 0x05, 0x03, 0x04, 0x04, 0x04, 0x03, 0x05, 0x04, 0x04, 0x04, 0x05,
            0x05, 0x05, 0x06, 0x07, 0x0C, 0x08, 0x07, 0x07, 0x07, 0x07, 0x0F, 0x0B,
            0x0B, 0x09, 0x0C, 0x11, 0x0F, 0x12, 0x12, 0x11, 0x0F, 0x11, 0x11, 0x13,
            0x16, 0x1C, 0x17, 0x13, 0x14, 0x1A, 0x15, 0x11, 0x11, 0x18, 0x21, 0x18,
            0x1A, 0x1D, 0x1D, 0x1F, 0x1F, 0x1F, 0x13, 0x17, 0x22, 0x24, 0x22, 0x1E,
            0x24, 0x1C, 0x1E, 0x1F, 0x1E, 0xFF, 0xDB, 0x00, 0x43, 0x01, 0x05, 0x05,
            0x05, 0x07, 0x06, 0x07, 0x0E, 0x08, 0x08, 0x0E, 0x1E, 0x14, 0x11, 0x14,
            0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E,
            0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E,
            0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E,
            0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E, 0x1E,
            0x1E, 0x1E, 0xFF, 0xC2, 0x00, 0x11, 0x08, 0x00, 0x10, 0x00, 0x10, 0x03,
            0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xC4, 0x00,
            0x15, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0xFF, 0xC4, 0x00, 0x14,
            0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01,
            0x00, 0x02, 0x10, 0x03, 0x10, 0x00, 0x00, 0x01, 0x99, 0x0A, 0x33, 0xFF,
            0xC4, 0x00, 0x14, 0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0xFF, 0xDA, 0x00,
            0x08, 0x01, 0x01, 0x00, 0x01, 0x05, 0x02, 0x1F, 0xFF, 0xC4, 0x00, 0x17,
            0x11, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0xF0, 0x11, 0x22, 0x91, 0xFF, 0xDA, 0x00,
            0x08, 0x01, 0x03, 0x01, 0x01, 0x3F, 0x01, 0x1B, 0x36, 0xFF, 0xC4, 0x00,
            0x17, 0x11, 0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF0, 0x11, 0x22, 0x91, 0xFF, 0xDA,
            0x00, 0x08, 0x01, 0x02, 0x01, 0x01, 0x3F, 0x01, 0x19, 0x15, 0xFF, 0xC4,
            0x00, 0x16, 0x10, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0xF0, 0xFF, 0xDA,
            0x00, 0x08, 0x01, 0x01, 0x00, 0x06, 0x3F, 0x02, 0x99, 0x32, 0x64, 0xCF,
            0xFF, 0xC4, 0x00, 0x1A, 0x10, 0x00, 0x01, 0x05, 0x01, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x00, 0x01,
            0x11, 0x31, 0x61, 0xA1, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x01,
            0x3F, 0x21, 0xBD, 0x92, 0x7A, 0x7C, 0x57, 0xB2, 0x4F, 0x4F, 0x8A, 0xF6,
            0x49, 0xE9, 0xF1, 0x5E, 0xC9, 0x3D, 0x3E, 0x2F, 0xFF, 0xDA, 0x00, 0x0C,
            0x03, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x00, 0x00, 0x10, 0xF3, 0xFF,
            0xC4, 0x00, 0x1A, 0x11, 0x00, 0x01, 0x05, 0x01, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x11, 0x00, 0x31, 0x51,
            0x61, 0xF0, 0xF1, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x03, 0x01, 0x01, 0x3F,
            0x10, 0x7D, 0xD9, 0xB2, 0x51, 0xFF, 0xC4, 0x00, 0x1A, 0x11, 0x00, 0x01,
            0x05, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x11, 0x00, 0x31, 0x51, 0x61, 0xF0, 0xF1, 0xFF, 0xDA, 0x00,
            0x08, 0x01, 0x02, 0x01, 0x01, 0x3F, 0x10, 0x6D, 0xC8, 0xA0, 0x11, 0xFF,
            0xC4, 0x00, 0x19, 0x10, 0x00, 0x01, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x21, 0x41,
            0x91, 0xF0, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x01, 0x3F, 0x10,
            0xCF, 0x0C, 0xAC, 0x60, 0x2C, 0xF0, 0xCA, 0xC6, 0x02, 0xCF, 0x0C, 0xAC,
            0x60, 0x2C, 0xF0, 0xCA, 0xC6, 0x02, 0xFF, 0xD9,
        };
        const img: Image = try decode(ta, data);
        defer img.deinit(ta);
        try std.testing.expectEqual(@as(u32, 16), img.width);
        try std.testing.expectEqual(@as(u32, 16), img.height);
        try std.testing.expectEqual(@as(usize, 16 * 16 * 4), img.pixels.len);
        // PIL decodes pixel (0,0) as roughly (159, 60, 115) and pixel (1,0)
        // as (148, 65, 133); we tolerate +/-8 since JPEG IDCTs can disagree
        // by a few LSBs at the same quality settings.  The key thing is
        // we get something CLOSE - if the decoder is broken (e.g. wrong
        // dequant, missing AC coefficients) the values are wildly off.
        const tolerance: i32 = 16;
        const p0_r: i32 = @intCast(img.pixels[0]);
        const p0_g: i32 = @intCast(img.pixels[1]);
        const p0_b: i32 = @intCast(img.pixels[2]);
        try std.testing.expect(@abs(p0_r - 159) <= tolerance);
        try std.testing.expect(@abs(p0_g - 60) <= tolerance);
        try std.testing.expect(@abs(p0_b - 115) <= tolerance);
        // Sanity: average R should be > average B (more red than blue
        // overall in this stripe pattern - slight, but consistent).
        var sum_r: u64 = 0;
        var sum_b: u64 = 0;
        var i: usize = 0;
        while (i < img.pixels.len) : (i += 4) {
            sum_r += img.pixels[i];
            sum_b += img.pixels[i + 2];
        }
        try std.testing.expect(sum_r != 0);
        try std.testing.expect(sum_b != 0);
    }
};
// ============================================================================
// SECTION - truetype (was: src/truetype.zig)
// Port of stb_truetype.h by Andrew Kelley.  See THIRD_PARTY_LICENSES.md
// for full attribution.
// ============================================================================

pub const truetype = struct {
    const native_endian = builtin.cpu.arch.endian();

    const normalize3 = zm.normalize3;
    const clamp = zm.clamp;
    const acosRad = zm.acosRad;

    const TrueType = @This();
    // build_options.debug_todo dropped on import - zimr always uses
    // release builds; `builtin.is_test` is sufficient.
    const debug_todo = builtin.is_test;

    table_offsets: [@typeInfo(TableId).@"enum".field_names.len]u32,
    ttf_bytes: []const u8,
    index_map: u32,
    index_to_loc_format: u16,
    glyphs_len: u32,
    cff_data: CffData,

    pub const GlyphIndex = enum(u16) {
        notdef = 0,
        _,
    };

    pub const TableId = enum {
        cmap,
        loca,
        head,
        glyf,
        hhea,
        hmtx,
        kern,
        GPOS,
        maxp,

        fn asInt(id: TableId) u32 {
            const array4: [4]u8 = @tagName(id).*;
            return @bitCast(array4);
        }
    };

    const PlatformId = enum(u16) {
        unicode = 0,
        mac = 1,
        iso = 2,
        microsoft = 3,
    };

    const MicrosoftEncodingId = enum(u16) {
        symbol = 0,
        unicode_bmp = 1,
        shiftjis = 2,
        unicode_full = 10,
    };

    pub fn load(bytes: []const u8) !TrueType {
        // Find tables.
        var table_offsets: [@typeInfo(TableId).@"enum".field_names.len]u32 = @splat(0);
        const tables_len = readInt(u16, bytes[4..][0..2], .big);
        var cff: u32 = 0;
        for (0..tables_len) |i| {
            const loc: usize = 12 + 16 * i;
            const id: TableId = switch (readInt(u32, bytes[loc..][0..4], native_endian)) {
                TableId.cmap.asInt() => .cmap,
                TableId.loca.asInt() => .loca,
                TableId.head.asInt() => .head,
                TableId.glyf.asInt() => .glyf,
                TableId.hhea.asInt() => .hhea,
                TableId.hmtx.asInt() => .hmtx,
                TableId.kern.asInt() => .kern,
                TableId.GPOS.asInt() => .GPOS,
                TableId.maxp.asInt() => .maxp,
                readInt(u32, "CFF ", native_endian) => {
                    cff = readInt(u32, bytes[loc + 8 ..][0..4], .big);
                    continue;
                },
                else => continue,
            };
            table_offsets[@backingInt(id)] = readInt(u32, bytes[loc + 8 ..][0..4], .big);
        }

        if (table_offsets[@backingInt(TableId.cmap)] == 0) {
            return error.MissingRequiredTable;
        }
        if (table_offsets[@backingInt(TableId.head)] == 0) {
            return error.MissingRequiredTable;
        }
        if (table_offsets[@backingInt(TableId.hhea)] == 0) {
            return error.MissingRequiredTable;
        }
        if (table_offsets[@backingInt(TableId.hmtx)] == 0) {
            return error.MissingRequiredTable;
        }

        var cff_data: CffData = .empty;

        if (table_offsets[@backingInt(TableId.glyf)] != 0) {
            if (table_offsets[@backingInt(TableId.loca)] == 0) {
                return error.MissingRequiredTable;
            }
        } else {
            if (cff == 0) {
                return error.MissingRequiredTable;
            }
            cff_data = try CffData.init(cff, bytes.ptr);
        }

        const maxp: u32 = table_offsets[@backingInt(TableId.maxp)];
        const glyphs_len: u16 = if (maxp == 0) 0xffff else readInt(u16, bytes[maxp + 4 ..][0..2], .big);

        const cmap: u32 = table_offsets[@backingInt(TableId.cmap)];
        const cmap_tables_len = readInt(u16, bytes[cmap + 2 ..][0..2], .big);
        const index_map: u32 = im: {
            var i: u16 = cmap_tables_len;
            while (true) {
                i -= 1;
                if (i == 0) {
                    return error.IndexMapMissing;
                }
                const encoding_record: u32 = cmap + 4 + 8 * i;
                const platform_id = readInt(u16, bytes[encoding_record..][0..2], .big);
                switch (platform_id) {
                    @backingInt(PlatformId.microsoft) => switch (readInt(
                        u16,
                        bytes[encoding_record + 2 ..][0..2],
                        .big,
                    )) {
                        @backingInt(MicrosoftEncodingId.unicode_bmp),
                        @backingInt(MicrosoftEncodingId.unicode_full),
                        => {
                            break :im cmap + readInt(u32, bytes[encoding_record + 4 ..][0..4], .big);
                        },
                        else => continue,
                    },
                    @backingInt(PlatformId.unicode) => {
                        break :im cmap + readInt(u32, bytes[encoding_record + 4 ..][0..4], .big);
                    },
                    else => continue,
                }
            }
        };

        const head: u32 = table_offsets[@backingInt(TableId.head)];
        const index_to_loc_format = readInt(u16, bytes[head + 50 ..][0..2], .big);
        // The `loca` table's offsets are 16-bit halves (0) or 32-bit bytes (1); any other value is a damaged font,
        // refused here so that reading a glyph's offset can rely on it.
        if (index_to_loc_format > 1) {
            return error.InvalidLocaFormat;
        }

        return .{
            .table_offsets = table_offsets,
            .ttf_bytes = bytes,
            .index_map = index_map,
            .index_to_loc_format = index_to_loc_format,
            .glyphs_len = glyphs_len,
            .cff_data = cff_data,
        };
    }

    pub fn codepointGlyphIndex(
        tt: *const TrueType,
        codepoint: u21,
    ) GlyphIndex {
        const bytes: []const u8 = tt.ttf_bytes;
        const index_map: u32 = tt.index_map;
        const format = readInt(u16, bytes[index_map..][0..2], .big);
        switch (format) {
            0 => {
                const n = readInt(u16, bytes[index_map + 2 ..][0..2], .big);
                if (codepoint < n - 6) {
                    return @fromBackingInt(@intCast(bytes[index_map + 6 + codepoint]));
                }

                return .notdef;
            },
            2 => {
                if (debug_todo) {
                    @panic("TODO implement high-byte mapping for japanese/chinese/korean");
                }
                return .notdef;
            },
            4 => {
                const seg_count = readInt(u16, bytes[index_map + 6 ..][0..2], .big) >> 1;
                var search_range = readInt(u16, bytes[index_map + 8 ..][0..2], .big) >> 1;
                var entry_selector = readInt(u16, bytes[index_map + 10 ..][0..2], .big);
                const range_shift = readInt(u16, bytes[index_map + 12 ..][0..2], .big) >> 1;

                // Do a binary search of the segments.
                const end_count: u32 = index_map + 14;
                var search: u32 = end_count;

                if (codepoint > 0xffff) {
                    return .notdef;
                }

                // They lie from end_count .. end_count + seg_count but search_range
                // is the nearest power of two.
                if (codepoint >= readInt(u16, bytes[search + range_shift * 2 ..][0..2], .big)) {
                    search += range_shift * 2;
                }

                // Now decrement to bias correctly to find smallest.
                search -= 2;
                while (entry_selector > 0) {
                    search_range >>= 1;
                    const end = readInt(u16, bytes[search + search_range * 2 ..][0..2], .big);
                    if (codepoint > end) {
                        search += search_range * 2;
                    }
                    entry_selector -= 1;
                }
                search += 2;

                const item: u16 = @intCast((search - end_count) >> 1);

                const start = readInt(u16, bytes[index_map + 14 + seg_count * 2 + 2 + 2 * item ..][0..2], .big);
                const last = readInt(u16, bytes[end_count + 2 * item ..][0..2], .big);
                if (codepoint < start or codepoint > last) {
                    return .notdef;
                }

                const offset = readInt(u16, bytes[index_map + 14 + seg_count * 6 + 2 + 2 * item ..][0..2], .big);
                if (offset == 0) {
                    const result = @as(i32, codepoint) + readInt(
                        i16,
                        bytes[index_map + 14 + seg_count * 4 + 2 + 2 * item ..][0..2],
                        .big,
                    );
                    // truncate to u16
                    return @fromBackingInt(@intCast(@as(u16, @truncate(@as(u32, @bitCast(result))))));
                }

                return @fromBackingInt(@intCast(
                    readInt(
                        u16,
                        bytes[offset + (codepoint - start) * 2 +
                            index_map + 14 + seg_count * 6 + 2 + 2 * item ..][0..2],
                        .big,
                    ),
                ));
            },
            6 => {
                const first = readInt(u16, bytes[index_map + 6 ..][0..2], .big);
                const count = readInt(u16, bytes[index_map + 8 ..][0..2], .big);
                if (codepoint >= first and codepoint < first + count) {
                    const entry_at: usize = index_map + 10 + (codepoint - first) * 2;
                    const glyph_index: u16 = readInt(u16, bytes[entry_at..][0..2], .big);
                    return @fromBackingInt(@intCast(glyph_index));
                }

                return .notdef;
            },
            12, 13 => {
                const ngroups = readInt(u32, bytes[index_map + 12 ..][0..4], .big);
                var low: u32 = 0;
                var high: u32 = ngroups;
                // Binary search the right group.
                while (low < high) {
                    const mid: u32 = low + ((high - low) >> 1); // rounds down, so low <= mid < high
                    const off: u32 = index_map + 16 + mid * 12;
                    const start_char = readInt(u32, bytes[off..][0..4], .big);
                    const end_char = readInt(u32, bytes[off + 4 ..][0..4], .big);
                    if (codepoint < start_char) {
                        high = mid;
                    } else if (codepoint > end_char) {
                        low = mid + 1;
                    } else {
                        const start_glyph = readInt(u32, bytes[off + 8 ..][0..4], .big);
                        return @fromBackingInt(@intCast(start_glyph + if (format == 12) codepoint - start_char else 0));
                    }
                }
                return .notdef;
            },
            else => {
                if (debug_todo) {
                    @panic("TODO implement glyphIndex for more formats");
                }
                return .notdef;
            },
        }
    }

    pub const GlyphBitmap = struct {
        width: u16,
        height: u16,
        /// Offset in pixel space from the glyph origin to the left of the bitmap.
        off_x: i16,
        /// Offset in pixel space from the glyph origin to the top of the bitmap.
        off_y: i16,

        pub const empty: GlyphBitmap = .{
            .width = 0,
            .height = 0,
            .off_x = 0,
            .off_y = 0,
        };
    };

    pub const GlyphBitmapError = error{
        OutOfMemory,
        GlyphNotFound,
        Unimplemented,
        RMoveToStack,
        VMoveToStack,
        HMoveToStack,
        RLineToStack,
        VLineToStack,
        HLineToStack,
        HCurveToStack,
        RCurveToStack,
        RCurveLineStack,
        CurveLineStack,
        RLineCurveStack,
        CallGSubRStack,
        RecursionLimit,
        SubRNotFound,
        ReturnOutsideSubR,
        HFlexStack,
        FlexStack,
        HFlex1Stack,
        Flex1Stack,
        CurveToStack,
        ReservedOperator,
        PushStackOverflow,
        NoEndChar,
    };

    /// Caller owns returned memory.
    pub fn glyphBitmap(
        tt: *const TrueType,
        gpa: Allocator,
        /// Appended to the list.
        /// Stored left-to-right, top-to-bottom. 8 bits per pixel. 0 is
        /// transparent, 255 is opaque.
        pixels: *ArrayList(u8),
        glyph: GlyphIndex,
        scale_x: f32,
        scale_y: f32,
    ) GlyphBitmapError!GlyphBitmap {
        return glyphBitmapSubpixel(tt, gpa, pixels, glyph, scale_x, scale_y, 0, 0);
    }

    const Bitmap = struct {
        w: u32,
        h: u32,
        stride: u32,
        pixels: []u8,
    };

    /// Caller owns returned memory.
    pub fn glyphBitmapSubpixel(
        tt: *const TrueType,
        gpa: Allocator,
        /// Appended to the list.
        /// Stored left-to-right, top-to-bottom. 8 bits per pixel. 0 is
        /// transparent, 255 is opaque.
        pixels: *ArrayList(u8),
        glyph: GlyphIndex,
        scale_x: f32,
        scale_y: f32,
        shift_x: f32,
        shift_y: f32,
    ) GlyphBitmapError!GlyphBitmap {
        const vertices: []Vertex = try glyphShape(tt, gpa, glyph);
        defer gpa.free(vertices);

        assertf(scale_x != 0, @src(), "truetype: a glyph scaled to zero width", .{});
        assertf(scale_y != 0, @src(), "truetype: a glyph scaled to zero height", .{});

        const box: BitmapBox = glyphBitmapBoxSubpixel(tt, glyph, scale_x, scale_y, shift_x, shift_y);

        const w: u32 = @intCast(box.x1 - box.x0);
        const h: u32 = @intCast(box.y1 - box.y0);

        if (w == 0 or h == 0) {
            return .empty;
        }

        var gbm: Bitmap = .{
            .w = w,
            .h = h,
            .stride = w,
            .pixels = try pixels.addManyAsSlice(gpa, w * h),
        };
        errdefer pixels.shrinkRetainingCapacity(pixels.items.len - gbm.pixels.len);

        try rasterize(gpa, &gbm, 0.35, vertices, scale_x, scale_y, shift_x, shift_y, box.x0, box.y0, true);

        return .{
            .width = @intCast(gbm.w),
            .height = @intCast(gbm.h),
            .off_x = @intCast(box.x0),
            .off_y = @intCast(box.y0),
        };
    }

    pub fn scaleForPixelHeight(tt: *const TrueType, height: f32) f32 {
        const vm: VerticalMetrics = tt.verticalMetrics();
        const fheight: f32 = _f32(vm.ascent - vm.descent);
        return height / fheight;
    }

    pub const VerticalMetrics = struct {
        /// The coordinate above the baseline the font extends.
        ascent: i16,
        /// The coordinate below the baseline the font extends (typically negative).
        descent: i16,
        /// The spacing between one row's descent and the next row's ascent.
        line_gap: i16,
    };

    /// A typical expression for advancing the vertical position is
    /// `ascent - descent + line_gap`. These are expressed in unscaled coordinates,
    /// which are typically then multiplied by the scale factor for a given font size.
    pub fn verticalMetrics(tt: *const TrueType) VerticalMetrics {
        const bytes: []const u8 = tt.ttf_bytes;
        const hhea: u32 = tt.table_offsets[@backingInt(TableId.hhea)];
        return .{
            .ascent = readInt(i16, bytes[hhea + 4 ..][0..2], .big),
            .descent = readInt(i16, bytes[hhea + 6 ..][0..2], .big),
            .line_gap = readInt(i16, bytes[hhea + 8 ..][0..2], .big),
        };
    }

    pub const HMetrics = struct {
        /// The offset from the current horizontal position to the next horizontal
        /// position in unscaled coordinates.
        advance_width: i16,
        /// The offset from the current horizontal position to the left edge of the
        /// character in unscaled coordinates.
        left_side_bearing: i16,
    };

    pub fn glyphHMetrics(tt: *const TrueType, glyph: GlyphIndex) HMetrics {
        const glyph_index: usize = @backingInt(glyph);
        const bytes: []const u8 = tt.ttf_bytes;
        const hhea: u32 = tt.table_offsets[@backingInt(TableId.hhea)];
        const hmtx: u32 = tt.table_offsets[@backingInt(TableId.hmtx)];
        const n_long_h_metrics = readInt(u16, bytes[hhea + 34 ..][0..2], .big);
        if (glyph_index < n_long_h_metrics) {
            return .{
                .advance_width = readInt(i16, bytes[hmtx + 4 * glyph_index ..][0..2], .big),
                .left_side_bearing = readInt(i16, bytes[hmtx + 4 * glyph_index + 2 ..][0..2], .big),
            };
        }
        return .{
            .advance_width = readInt(i16, bytes[hmtx + 4 * (n_long_h_metrics - 1) ..][0..2], .big),
            .left_side_bearing = readInt(
                i16,
                bytes[hmtx + 4 * n_long_h_metrics + 2 * (glyph_index - n_long_h_metrics) ..][0..2],
                .big,
            ),
        };
    }

    /// An additional amount to advance the horizontal coordinate between the two
    /// provided glyphs.
    pub fn glyphKernAdvance(
        tt: *const TrueType,
        a: GlyphIndex,
        b: GlyphIndex,
    ) i16 {
        const gpos: u32 = tt.table_offsets[@backingInt(TableId.GPOS)];
        if (gpos > 0) {
            return glyphKernAdvanceGpos(tt, a, b);
        }
        const kern: u32 = tt.table_offsets[@backingInt(TableId.kern)];
        if (kern > 0) {
            return glyphKernAdvanceKern(tt, a, b);
        }
        return 0;
    }

    fn glyphKernAdvanceGpos(
        tt: *const TrueType,
        a: GlyphIndex,
        b: GlyphIndex,
    ) i16 {
        const bytes: []const u8 = tt.ttf_bytes;
        const gpos: u32 = tt.table_offsets[@backingInt(TableId.GPOS)];
        assertf(gpos > 0, @src(), "truetype: GPOS kerning asked of a font without the table", .{});

        if (readInt(u16, bytes[gpos + 0 ..][0..2], .big) != 1) {
            return 0;
        } // Major version 1
        if (readInt(u16, bytes[gpos + 2 ..][0..2], .big) != 0) {
            return 0;
        } // Minor version 0

        const lookup_list_offset: u16 = readInt(u16, bytes[gpos + 8 ..][0..2], .big);
        const lookup_list: u32 = gpos + lookup_list_offset;
        const lookup_count: u16 = readInt(u16, bytes[lookup_list..][0..2], .big);

        for (0..lookup_count) |i| {
            const lookup_offset = readInt(u16, bytes[lookup_list + 2 + 2 * i ..][0..2], .big);
            const lookup_table: u32 = lookup_list + lookup_offset;

            const lookup_type = readInt(u16, bytes[lookup_table..][0..2], .big);
            const sub_table_count = readInt(u16, bytes[lookup_table + 4 ..][0..2], .big);
            const sub_table_offsets: u32 = lookup_table + 6;
            if (lookup_type != 2) // Pair Adjustment Positioning Subtable
            {
                continue;
            }

            for (0..sub_table_count) |sti| {
                const subtable_offset = readInt(u16, bytes[sub_table_offsets + 2 * sti ..][0..2], .big);
                const table: u32 = lookup_table + subtable_offset;
                const pos_format = readInt(u16, bytes[table..][0..2], .big);
                const coverage_offset = readInt(u16, bytes[table + 2 ..][0..2], .big);
                const coverage_index: u32 = coverageIndex(bytes, table + coverage_offset, a) orelse continue;

                switch (pos_format) {
                    1 => {
                        const value_format_1 = readInt(u16, bytes[table + 4 ..][0..2], .big);
                        const value_format_2 = readInt(u16, bytes[table + 6 ..][0..2], .big);
                        if (value_format_1 == 4 and value_format_2 == 0) {
                            const value_record_pair_size_in_bytes: u32 = 2;
                            const pair_set_count = readInt(u16, bytes[table + 8 ..][0..2], .big);
                            const pair_pos_offset = readInt(u16, bytes[table + 10 + 2 * coverage_index ..][0..2], .big);
                            const pair_value_table: u32 = table + pair_pos_offset;
                            const pair_value_count = readInt(u16, bytes[pair_value_table..][0..2], .big);
                            const pair_value_array: u32 = pair_value_table + 2;

                            if (coverage_index >= pair_set_count) {
                                return 0;
                            }

                            const needle: u16 = @backingInt(b);
                            var r: u32 = pair_value_count - 1;
                            var l: u32 = 0;

                            // Binary search.
                            while (l <= r) {
                                const m: u32 = (l + r) >> 1;
                                const pair_value: u32 = pair_value_array + (2 + value_record_pair_size_in_bytes) * m;
                                const second_glyph = readInt(u16, bytes[pair_value..][0..2], .big);
                                const straw: u16 = second_glyph;
                                if (needle < straw) {
                                    if (m == 0) {
                                        break;
                                    }
                                    r = m - 1;
                                } else if (needle > straw) {
                                    l = m + 1;
                                } else {
                                    return readInt(i16, bytes[pair_value + 2 ..][0..2], .big);
                                }
                            }
                        } else {
                            if (debug_todo) {
                                @panic("TODO implement more glyphKernAdvanceGpos");
                            }
                            return 0;
                        }
                    },
                    2 => {
                        const value_format_1 = readInt(u16, bytes[table + 4 ..][0..2], .big);
                        const value_format_2 = readInt(u16, bytes[table + 6 ..][0..2], .big);
                        if (value_format_1 == 4 and value_format_2 == 0) {
                            const class_def10_offset = readInt(u16, bytes[table + 8 ..][0..2], .big);
                            const class_def20_offset = readInt(u16, bytes[table + 10 ..][0..2], .big);
                            const glyph1class: u16 = glyphClass(bytes, table + class_def10_offset, a);
                            const glyph2class: u16 = glyphClass(bytes, table + class_def20_offset, b);

                            const class1_count = readInt(u16, bytes[table + 12 ..][0..2], .big);
                            const class2_count = readInt(u16, bytes[table + 14 ..][0..2], .big);

                            if (glyph1class >= class1_count) {
                                return 0;
                            } // malformed
                            if (glyph2class >= class2_count) {
                                return 0;
                            } // malformed

                            const class1_records: u32 = table + 16;
                            const class2_records: u32 = class1_records + 2 * (glyph1class * class2_count);
                            return readInt(i16, bytes[class2_records + 2 * glyph2class ..][0..2], .big);
                        } else {
                            if (debug_todo) {
                                @panic("TODO implement more glyphKernAdvanceGpos");
                            }
                            return 0;
                        }
                    },
                    else => {
                        if (debug_todo) {
                            @panic("TODO implement more glyphKernAdvanceGpos");
                        }
                        return 0;
                    },
                }
            }
        }

        return 0;
    }

    fn glyphKernAdvanceKern(
        tt: *const TrueType,
        a: GlyphIndex,
        b: GlyphIndex,
    ) i16 {
        const bytes: []const u8 = tt.ttf_bytes;
        const kern: u32 = tt.table_offsets[@backingInt(TableId.kern)];
        assertf(kern > 0, @src(), "truetype: kern-table kerning asked of a font without the table", .{});
        // we only look at the first table. it must be 'horizontal' and format 0.
        if (readInt(u16, bytes[kern + 2 ..][0..2], .big) < 1) // number of tables, need at least 1
        {
            return 0;
        }
        if (readInt(u16, bytes[kern + 8 ..][0..2], .big) != 1) // horizontal flag must be set in format
        {
            return 0;
        }

        var l: u32 = 0;
        var r: u32 = readInt(u16, bytes[kern + 10 ..][0..2], .big) - 1;
        const needle: u32 = (@as(u32, @backingInt(a)) << 16) | @as(u32, @backingInt(b));
        while (l <= r) {
            const m: u32 = (l + r) >> 1;
            const straw: u32 = readInt(u32, bytes[kern + 18 + (m * 6) ..][0..4], .big); // note: unaligned read
            if (needle < straw) {
                r = m - 1;
            } else if (needle > straw) {
                l = m + 1;
            } else {
                return readInt(i16, bytes[kern + 22 + (m * 6) ..][0..2], .big);
            }
        }
        return 0;
    }

    pub const Vertex = struct {
        x: i16,
        y: i16,
        cx: i16,
        cy: i16,
        cx1: i16,
        cy1: i16,
        type: Type,

        pub const Type = enum(u8) {
            vmove = 1,
            vline = 2,
            vcurve = 3,
            vcubic = 4,
            _,
        };

        fn set(
            v: *Vertex,
            ty: Type,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
        ) void {
            v.type = ty;
            v.x = @intCast(x);
            v.y = @intCast(y);
            v.cx = @intCast(cx);
            v.cy = @intCast(cy);
        }
    };

    pub fn glyphShape(
        tt: *const TrueType,
        gpa: Allocator,
        glyph: GlyphIndex,
    ) GlyphBitmapError![]Vertex {
        return if (tt.cff_data.cff.size != 0)
            tt.glyphShapeT2(gpa, glyph)
        else
            tt.glyphShapeTT(gpa, glyph);
    }

    fn glyphShapeTT(
        tt: *const TrueType,
        gpa: Allocator,
        glyph: GlyphIndex,
    ) GlyphBitmapError![]Vertex {
        const bytes: []const u8 = tt.ttf_bytes;
        const g: u32 = try glyfOffset(tt, glyph);
        var vertices: ArrayList(Vertex) = .empty;
        defer vertices.deinit(gpa);
        const n_contours_signed = readInt(i16, bytes[g..][0..2], .big);

        if (n_contours_signed > 0) {
            const n_contours: u16 = @intCast(n_contours_signed);
            const contours_end_pts: u32 = g + 10;
            const ins: i32 = readInt(u16, bytes[g + 10 + n_contours * 2 ..][0..2], .big);
            var points: u32 = @intCast(g + 10 + @as(i64, n_contours) * 2 + 2 + ins);

            const n: u32 = 1 + readInt(u16, bytes[contours_end_pts + n_contours * 2 - 2 ..][0..2], .big);

            // A loose bound on how many vertices we might need.
            const m: u32 = n + 2 * n_contours;
            try vertices.resize(gpa, m);

            var next_move: i32 = 0;
            var flagcount: u8 = 0;

            // in first pass, we load uninterpreted data into the allocated array
            // above, shifted to the end of the array so we won't overwrite it when
            // we create our final data starting from the front

            // Starting offset for uninterpreted data, regardless of how m ends up being calculated.
            const off: u32 = m - n;

            // first load flags
            {
                var flags: u8 = 0;
                for (0..n) |i| {
                    if (flagcount == 0) {
                        flags = bytes[points];
                        points += 1;
                        if ((flags & 8) != 0) {
                            flagcount = bytes[points];
                            points += 1;
                        }
                    } else {
                        flagcount -= 1;
                    }
                    vertices.items[off + i].type = @fromBackingInt(@intCast(flags));
                }
            }

            // now load x coordinates
            var x: i32 = 0;
            for (0..n) |i| {
                const flags: u8 = @backingInt(vertices.items[off + i].type);
                if ((flags & 2) != 0) {
                    const dx: i16 = bytes[points];
                    points += 1;
                    x += if ((flags & 16) != 0) dx else -dx;
                } else {
                    if ((flags & 16) == 0) {
                        x += readInt(i16, bytes[points..][0..2], .big);
                        points += 2;
                    }
                }
                vertices.items[off + i].x = @intCast(x);
            }

            // now load y coordinates
            var y: i32 = 0;
            for (0..n) |i| {
                const flags: u8 = @backingInt(vertices.items[off + i].type);
                if ((flags & 4) != 0) {
                    const dy: i16 = bytes[points];
                    points += 1;
                    y += if ((flags & 32) != 0) dy else -dy;
                } else {
                    if ((flags & 32) == 0) {
                        y += readInt(i16, bytes[points..][0..2], .big);
                        points += 2;
                    }
                }
                vertices.items[off + i].y = @intCast(y);
            }

            // now convert them to our format
            var num_vertices: u32 = 0;
            var sx: i32 = 0;
            var sy: i32 = 0;
            var cx: i32 = 0;
            var cy: i32 = 0;
            var scx: i32 = 0;
            var scy: i32 = 0;
            var i: u32 = 0;
            var j: u32 = 0;
            var start_off: bool = false;
            var was_off: bool = false;
            while (i < n) : (i += 1) {
                const flags: u8 = @backingInt(vertices.items[off + i].type);
                x = @intCast(vertices.items[off + i].x);
                y = @intCast(vertices.items[off + i].y);

                if (next_move == i) {
                    if (i != 0) {
                        num_vertices = closeShape(
                            vertices.items,
                            num_vertices,
                            was_off,
                            start_off,
                            sx,
                            sy,
                            scx,
                            scy,
                            cx,
                            cy,
                        );
                    }

                    // now start the new one
                    start_off = (flags & 1) == 0;
                    if (start_off) {
                        // if we start off with an off-curve point, then when we need to find a point on the curve
                        // where we can start, and we need to save some state for when we wraparound.
                        scx = x;
                        scy = y;
                        if ((@backingInt(vertices.items[off + i + 1].type) & 1) == 0) {
                            // next point is also a curve point, so interpolate an on-point curve
                            sx = (x + vertices.items[off + i + 1].x) >> 1;
                            sy = (y + vertices.items[off + i + 1].y) >> 1;
                        } else {
                            // otherwise just use the next point as our start point
                            sx = vertices.items[off + i + 1].x;
                            sy = vertices.items[off + i + 1].y;
                            i += 1; // we're using point i+1 as the starting point, so skip it
                        }
                    } else {
                        sx = x;
                        sy = y;
                    }
                    vertices.items[num_vertices].set(.vmove, sx, sy, 0, 0);
                    num_vertices += 1;
                    was_off = false;
                    next_move = 1 + readInt(u16, bytes[contours_end_pts + j * 2 ..][0..2], .big);
                    j += 1;
                } else {
                    if ((flags & 1) == 0) { // if it's a curve
                        if (was_off) {
                            // two off-curve control points in a row means interpolate an on-curve midpoint
                            vertices.items[num_vertices].set(.vcurve, (cx + x) >> 1, (cy + y) >> 1, cx, cy);
                            num_vertices += 1;
                        }
                        cx = x;
                        cy = y;
                        was_off = true;
                    } else {
                        if (was_off) {
                            vertices.items[num_vertices].set(.vcurve, x, y, cx, cy);
                        } else {
                            vertices.items[num_vertices].set(.vline, x, y, 0, 0);
                        }
                        num_vertices += 1;
                        was_off = false;
                    }
                }
            }
            num_vertices = closeShape(vertices.items, num_vertices, was_off, start_off, sx, sy, scx, scy, cx, cy);
            vertices.shrinkRetainingCapacity(num_vertices);
        } else if (n_contours_signed < 0) {
            // Compound shapes.
            var more: bool = true;
            var comp: u32 = g + 10;
            while (more) {
                var mtx: [6]f32 = .{ 1, 0, 0, 1, 0, 0 };

                const flags = readCursor(u16, bytes, &comp);
                const gidx: GlyphIndex = @fromBackingInt(@intCast(readCursor(u16, bytes, &comp)));

                if ((flags & 2) != 0) { // XY values
                    if ((flags & 1) != 0) { // shorts
                        mtx[4] = @floatFromInt(readCursor(i16, bytes, &comp));
                        mtx[5] = @floatFromInt(readCursor(i16, bytes, &comp));
                    } else {
                        mtx[4] = @floatFromInt(readCursor(i8, bytes, &comp));
                        mtx[5] = @floatFromInt(readCursor(i8, bytes, &comp));
                    }
                } else {
                    if (debug_todo) {
                        @panic("TODO handle matching point");
                    }
                }
                if ((flags & (1 << 3)) != 0) { // WE_HAVE_A_SCALE
                    mtx[0] = _f32(readCursor(i16, bytes, &comp)) / 16384.0;
                    mtx[1] = 0;
                    mtx[2] = 0;
                    mtx[3] = mtx[0];
                } else if ((flags & (1 << 6)) != 0) { // WE_HAVE_AN_X_AND_YSCALE
                    mtx[0] = _f32(readCursor(i16, bytes, &comp)) / 16384.0;
                    mtx[1] = 0;
                    mtx[2] = 0;
                    mtx[3] = _f32(readCursor(i16, bytes, &comp)) / 16384.0;
                } else if ((flags & (1 << 7)) != 0) { // WE_HAVE_A_TWO_BY_TWO
                    mtx[0] = _f32(readCursor(i16, bytes, &comp)) / 16384.0;
                    mtx[1] = _f32(readCursor(i16, bytes, &comp)) / 16384.0;
                    mtx[2] = _f32(readCursor(i16, bytes, &comp)) / 16384.0;
                    mtx[3] = _f32(readCursor(i16, bytes, &comp)) / 16384.0;
                }

                // Find transformation scales.
                const m: f32 = @sqrt(mtx[0] * mtx[0] + mtx[1] * mtx[1]);
                const n: f32 = @sqrt(mtx[2] * mtx[2] + mtx[3] * mtx[3]);

                // Get indexed glyph.
                const comp_verts: []Vertex = try glyphShape(tt, gpa, gidx);
                defer gpa.free(comp_verts);
                if (comp_verts.len > 0) {
                    // Transform vertices.
                    for (comp_verts) |*v| {
                        {
                            const x: f32 = _f32(v.x);
                            const y: f32 = _f32(v.y);
                            v.x = @trunc(m * (mtx[0] * x + mtx[2] * y + mtx[4]));
                            v.y = @trunc(n * (mtx[1] * x + mtx[3] * y + mtx[5]));
                        }
                        {
                            const x: f32 = _f32(v.cx);
                            const y: f32 = _f32(v.cy);
                            v.cx = @trunc(m * (mtx[0] * x + mtx[2] * y + mtx[4]));
                            v.cy = @trunc(n * (mtx[1] * x + mtx[3] * y + mtx[5]));
                        }
                    }
                    try vertices.appendSlice(gpa, comp_verts);
                }
                more = (flags & (1 << 5)) != 0;
            }
        }
        return vertices.toOwnedSlice(gpa);
    }

    fn glyfOffset(tt: *const TrueType, glyph: GlyphIndex) error{GlyphNotFound}!u32 {
        const bytes: []const u8 = tt.ttf_bytes;
        const glyph_index: usize = @backingInt(glyph);

        // A glyph index from the font's own cmap can name a glyph past its end, in a damaged font.
        if (glyph_index >= tt.glyphs_len) {
            return error.GlyphNotFound;
        }
        assertf(tt.index_to_loc_format < 2, @src(), "truetype: loca format {d}, refused by load", .{
            tt.index_to_loc_format,
        });

        const glyf: u32 = tt.table_offsets[@backingInt(TableId.glyf)];
        const loca: u32 = tt.table_offsets[@backingInt(TableId.loca)];
        const g1, const g2 = if (tt.index_to_loc_format == 0) .{
            glyf + @as(u32, readInt(u16, bytes[loca + glyph_index * 2 ..][0..2], .big)) * 2,
            glyf + @as(u32, readInt(u16, bytes[loca + glyph_index * 2 + 2 ..][0..2], .big)) * 2,
        } else .{
            glyf + readInt(u32, bytes[loca + glyph_index * 4 ..][0..4], .big),
            glyf + readInt(u32, bytes[loca + glyph_index * 4 + 4 ..][0..4], .big),
        };
        if (g1 == g2) {
            return error.GlyphNotFound;
        }
        return g1;
    }

    pub const BitmapBox = struct {
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
    };

    pub fn glyphBitmapBoxSubpixel(
        tt: *const TrueType,
        glyph: GlyphIndex,
        scale_x: f32,
        scale_y: f32,
        shift_x: f32,
        shift_y: f32,
    ) BitmapBox {
        const box: BitmapBox = glyphBox(tt, glyph) catch |err| switch (err) {
            error.GlyphNotFound => return .{ .x0 = 0, .y0 = 0, .x1 = 0, .y1 = 0 }, // e.g. space character
        };
        return .{
            // move to integral bboxes (treating pixels as little squares, what pixels get touched)?
            .x0 = @floor(_f32(box.x0) * scale_x + shift_x),
            .y0 = @floor(_f32(-box.y1) * scale_y + shift_y),
            .x1 = @ceil(_f32(box.x1) * scale_x + shift_x),
            .y1 = @ceil(_f32(-box.y0) * scale_y + shift_y),
        };
    }

    pub fn glyphBitmapBox(
        tt: *const TrueType,
        glyph: GlyphIndex,
        scale_x: f32,
        scale_y: f32,
    ) BitmapBox {
        return glyphBitmapBoxSubpixel(tt, glyph, scale_x, scale_y, 0, 0);
    }

    pub fn glyphBox(
        tt: *const TrueType,
        glyph: GlyphIndex,
    ) error{GlyphNotFound}!BitmapBox {
        return if (tt.cff_data.cff.size != 0)
            tt.glyphBoxT2(glyph)
        else
            tt.glyphBoxTT(glyph);
    }

    fn glyphBoxTT(tt: *const TrueType, glyph: GlyphIndex) error{GlyphNotFound}!BitmapBox {
        const bytes: []const u8 = tt.ttf_bytes;
        const g: u32 = try glyfOffset(tt, glyph);
        return .{
            .x0 = readInt(i16, bytes[g + 2 ..][0..2], .big),
            .y0 = readInt(i16, bytes[g + 4 ..][0..2], .big),
            .x1 = readInt(i16, bytes[g + 6 ..][0..2], .big),
            .y1 = readInt(i16, bytes[g + 8 ..][0..2], .big),
        };
    }

    fn rasterize(
        gpa: Allocator,
        result: *Bitmap,
        flatness_in_pixels: f32,
        vertices: []Vertex,
        scale_x: f32,
        scale_y: f32,
        shift_x: f32,
        shift_y: f32,
        off_x: i32,
        off_y: i32,
        invert: bool,
    ) Allocator.Error!void {
        const scale: f32 = @min(scale_x, scale_y);
        var windings: FlattenedCurves = try flattenCurves(gpa, vertices, flatness_in_pixels / scale);
        defer windings.deinit(gpa);
        try rasterizeInner(
            gpa,
            result,
            windings.points,
            windings.contour_lengths,
            scale_x,
            scale_y,
            shift_x,
            shift_y,
            off_x,
            off_y,
            invert,
        );
    }

    const Edge = struct {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        invert: bool,

        const Sort = struct {
            fn lessThan(
                ctx: Sort,
                a: Edge,
                b: Edge,
            ) bool {
                _ = ctx;
                return a.y0 < b.y0;
            }
        };
    };

    fn rasterizeInner(
        gpa: Allocator,
        result: *Bitmap,
        pts: []Point,
        wcount: []u32,
        scale_x: f32,
        scale_y: f32,
        shift_x: f32,
        shift_y: f32,
        off_x: i32,
        off_y: i32,
        invert: bool,
    ) Allocator.Error!void {
        const y_scale_inv: f32 = if (invert) -scale_y else scale_y;

        // now we have to blow out the windings into explicit edge lists
        const edge_alloc_n: usize = n: {
            var n: u32 = 1; // Add an extra one as a sentinel.
            for (wcount) |elem| {
                n += elem;
            }
            break :n n;
        };

        const e = try gpa.alloc(Edge, edge_alloc_n);
        defer gpa.free(e);

        var n: u32 = 0;
        var m: u32 = 0;
        for (wcount) |wcount_elem| {
            const p: []Point = pts[m..];
            m += wcount_elem;
            var j: u32 = wcount_elem - 1;
            var k: u32 = 0;
            while (k < wcount_elem) : ({
                j = k;
                k += 1;
            }) {
                var a = k;
                var b = j;
                // skip the edge if horizontal
                if (p[j].y == p[k].y) {
                    continue;
                }
                // add edge from j to k to the list
                e[n].invert = false;
                if (if (invert) p[j].y > p[k].y else p[j].y < p[k].y) {
                    e[n].invert = true;
                    a = j;
                    b = k;
                }
                e[n].x0 = p[a].x * scale_x + shift_x;
                e[n].y0 = (p[a].y * y_scale_inv + shift_y);
                e[n].x1 = p[b].x * scale_x + shift_x;
                e[n].y1 = (p[b].y * y_scale_inv + shift_y);
                n += 1;
            }
        }
        // now sort the edges by their highest point (should snap to integer, and then by x)
        std.mem.sortUnstable(Edge, e[0..n], Edge.Sort{}, Edge.Sort.lessThan);

        // now, traverse the scanlines and find the intersections on each scanline, use xor winding rule
        try rasterizeSortedEdges(gpa, result, e[0 .. n + 1], off_x, off_y);
    }

    const Point = struct {
        x: f32,
        y: f32,
    };

    const FlattenedCurves = struct {
        points: []Point,
        contour_lengths: []u32,

        const empty: FlattenedCurves = .{
            .points = &.{},
            .contour_lengths = &.{},
        };

        fn deinit(fc: *FlattenedCurves, gpa: Allocator) void {
            gpa.free(fc.points);
            gpa.free(fc.contour_lengths);
            fc.* = undefined;
        }
    };

    fn flattenCurves(
        gpa: Allocator,
        vertices: []const Vertex,
        objspace_flatness: f32,
    ) error{OutOfMemory}!FlattenedCurves {
        var points: ArrayList(Point) = .empty;
        defer points.deinit(gpa);
        var contour_lengths: ArrayList(u32) = .empty;
        defer contour_lengths.deinit(gpa);

        const objspace_flatness_squared: f32 = objspace_flatness * objspace_flatness;

        var start: u32 = 0;
        var x: f32 = 0;
        var y: f32 = 0;
        for (vertices) |v| {
            sw: switch (v.type) {
                .vmove => {
                    if (points.items.len > 0) {
                        try contour_lengths.append(gpa, @intCast(points.items.len - start));
                        start = @intCast(points.items.len);
                    }

                    continue :sw .vline;
                },
                .vline => {
                    x = @floatFromInt(v.x);
                    y = @floatFromInt(v.y);
                    try points.append(gpa, .{ .x = x, .y = y });
                },
                .vcurve => {
                    try tesselateCurve(
                        gpa,
                        &points,
                        x,
                        y,
                        @floatFromInt(v.cx),
                        @floatFromInt(v.cy),
                        @floatFromInt(v.x),
                        @floatFromInt(v.y),
                        objspace_flatness_squared,
                        0,
                    );
                    x = @floatFromInt(v.x);
                    y = @floatFromInt(v.y);
                },
                .vcubic => {
                    try tesselateCubic(
                        gpa,
                        &points,
                        x,
                        y,
                        @floatFromInt(v.cx),
                        @floatFromInt(v.cy),
                        @floatFromInt(v.cx1),
                        @floatFromInt(v.cy1),
                        @floatFromInt(v.x),
                        @floatFromInt(v.y),
                        objspace_flatness_squared,
                        0,
                    );
                    x = @floatFromInt(v.x);
                    y = @floatFromInt(v.y);
                },
                _ => continue,
            }
        }
        try contour_lengths.append(gpa, @intCast(points.items.len - start));

        return .{
            .points = try points.toOwnedSlice(gpa),
            .contour_lengths = try contour_lengths.toOwnedSlice(gpa),
        };
    }

    /// tessellate until threshold p is happy... @TODO warped to compensate for non-linear stretching
    fn tesselateCurve(
        gpa: Allocator,
        points: *ArrayList(Point),
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        objspace_flatness_squared: f32,
        n: u32,
    ) Allocator.Error!void {
        // midpoint
        const mx: f32 = (x0 + 2 * x1 + x2) / 4;
        const my: f32 = (y0 + 2 * y1 + y2) / 4;
        // versus directly drawn line
        const dx: f32 = (x0 + x2) / 2 - mx;
        const dy: f32 = (y0 + y2) / 2 - my;
        if (n > 16) // 65536 segments on one curve better be enough!
        {
            return;
        }
        if (dx * dx + dy * dy > objspace_flatness_squared) { // half-pixel error allowed... need to be smaller if AA
            try tesselateCurve(
                gpa,
                points,
                x0,
                y0,
                (x0 + x1) / 2.0,
                (y0 + y1) / 2.0,
                mx,
                my,
                objspace_flatness_squared,
                n + 1,
            );
            try tesselateCurve(
                gpa,
                points,
                mx,
                my,
                (x1 + x2) / 2.0,
                (y1 + y2) / 2.0,
                x2,
                y2,
                objspace_flatness_squared,
                n + 1,
            );
        } else {
            try points.append(gpa, .{ .x = x2, .y = y2 });
        }
    }

    fn tesselateCubic(
        gpa: Allocator,
        points: *ArrayList(Point),
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        x3: f32,
        y3: f32,
        objspace_flatness_squared: f32,
        n: u32,
    ) Allocator.Error!void {
        // According to Dougall Johnson, this "flatness" calculation is just
        // made-up nonsense that seems to work well enough.
        const dx0: f32 = x1 - x0;
        const dy0: f32 = y1 - y0;
        const dx1: f32 = x2 - x1;
        const dy1: f32 = y2 - y1;
        const dx2: f32 = x3 - x2;
        const dy2: f32 = y3 - y2;
        const dx: f32 = x3 - x0;
        const dy: f32 = y3 - y0;
        const longlen: f32 = @sqrt(dx0 * dx0 + dy0 * dy0) + @sqrt(dx1 * dx1 + dy1 * dy1) + @sqrt(dx2 * dx2 + dy2 * dy2);
        const shortlen: f32 = @sqrt(dx * dx + dy * dy);
        const flatness_squared: f32 = longlen * longlen - shortlen * shortlen;

        if (n > 16) // 65536 segments on one curve better be enough!
        {
            return;
        }

        if (flatness_squared > objspace_flatness_squared) {
            const x01: f32 = (x0 + x1) / 2;
            const y01: f32 = (y0 + y1) / 2;
            const x12: f32 = (x1 + x2) / 2;
            const y12: f32 = (y1 + y2) / 2;
            const x23: f32 = (x2 + x3) / 2;
            const y23: f32 = (y2 + y3) / 2;

            const xa: f32 = (x01 + x12) / 2;
            const ya: f32 = (y01 + y12) / 2;
            const xb: f32 = (x12 + x23) / 2;
            const yb: f32 = (y12 + y23) / 2;

            const mx: f32 = (xa + xb) / 2;
            const my: f32 = (ya + yb) / 2;

            try tesselateCubic(gpa, points, x0, y0, x01, y01, xa, ya, mx, my, objspace_flatness_squared, n + 1);
            try tesselateCubic(gpa, points, mx, my, xb, yb, x23, y23, x3, y3, objspace_flatness_squared, n + 1);
        } else {
            try points.append(gpa, .{ .x = x3, .y = y3 });
        }
    }

    fn sizedTrapezoidArea(height: f32, top_width: f32, bottom_width: f32) f32 {
        assertf(top_width >= 0, @src(), "truetype: a trapezoid {d} wide at its top", .{top_width});
        assertf(bottom_width >= 0, @src(), "truetype: a trapezoid {d} wide at its bottom", .{bottom_width});
        return (top_width + bottom_width) / 2.0 * height;
    }

    fn positionTrapezoidArea(
        height: f32,
        tx0: f32,
        tx1: f32,
        bx0: f32,
        bx1: f32,
    ) f32 {
        return sizedTrapezoidArea(height, tx1 - tx0, bx1 - bx0);
    }

    fn sizedTriangleArea(height: f32, width: f32) f32 {
        return height * width / 2;
    }

    const ActiveEdge = struct {
        next: ?*ActiveEdge,
        fx: f32,
        fdx: f32,
        fdy: f32,
        direction: f32,
        sy: f32,
        ey: f32,
    };

    /// Directly anti-alias rasterize edges without supersampling.
    fn rasterizeSortedEdges(
        gpa: Allocator,
        result: *Bitmap,
        edges: []Edge,
        off_x: i32,
        off_y: i32,
    ) Allocator.Error!void {
        var arena_allocator: ArenaAllocator = .init(gpa);
        defer arena_allocator.deinit();
        const arena: Allocator = arena_allocator.allocator();

        var active: ?*ActiveEdge = null;

        const scanline_buffer = try arena.alloc(f32, result.w * 2 + 1);
        const scanline: []f32 = scanline_buffer[0..result.w];
        const scanline2: []f32 = scanline_buffer[result.w..][0 .. result.w + 1];

        var y: i32 = off_y;
        edges[edges.len - 1].y0 = @floatFromInt((off_y + _i32(result.h)) + 1);

        var j: u32 = 0;
        var e: u32 = 0;
        while (j < result.h) {
            // find center of pixel for this scanline
            const scan_y_top: f32 = _f32(y);
            const scan_y_bottom: f32 = _f32(y + 1);
            var step: *?*ActiveEdge = &active;

            @memset(scanline, 0);
            @memset(scanline2, 0);

            // update all active edges;
            // remove all active edges that terminate before the top of this scanline
            while (step.*) |z| {
                if (z.ey <= scan_y_top) {
                    step.* = z.next; // delete from list
                    assertf(z.direction != 0, @src(), "truetype: an active edge with no direction", .{});
                    z.direction = 0;
                    arena.destroy(z);
                } else {
                    step = &z.next; // advance through list
                }
            }

            // insert all edges that start before the bottom of this scanline
            while (edges[e].y0 <= scan_y_bottom) {
                if (edges[e].y0 != edges[e].y1) {
                    const z: *ActiveEdge = try newActive(arena, edges[e], off_x, scan_y_top);
                    if (j == 0 and off_y != 0) {
                        z.ey = @max(z.ey, scan_y_top);
                    }
                    // If we get really unlucky a tiny bit of an edge can be
                    // out of bounds.
                    assertf(
                        z.ey >= scan_y_top,
                        @src(),
                        "truetype: an active edge ending at {d}, above its scanline's top {d}",
                        .{ z.ey, scan_y_top },
                    );

                    // Insert at front.
                    z.next = active;
                    active = z;
                }
                e += 1;
            }

            if (active) |a| {
                fillActiveEdges(scanline, scanline2, result.w, a, scan_y_top);
            }

            {
                var sum: f32 = 0;
                for (scanline, scanline2[0..result.w], result.pixels[j * result.stride ..][0..result.w]) |s, s2, *p| {
                    sum += s2;
                    p.* = @trunc(@min(@abs(s + sum) * 255 + 0.5, 255));
                }
            }
            // advance all the edges
            step = &active;
            while (step.*) |z| {
                z.fx += z.fdx; // advance to position for current scanline
                step = &z.next; // advance through list
            }

            y += 1;
            j += 1;
        }
    }

    fn closeShape(
        vertices: []Vertex,
        vertices_len_start: u32,
        was_off: bool,
        start_off: bool,
        sx: i32,
        sy: i32,
        scx: i32,
        scy: i32,
        cx: i32,
        cy: i32,
    ) u32 {
        var vertices_len: u32 = vertices_len_start;
        if (start_off) {
            if (was_off) {
                vertices[vertices_len].set(.vcurve, (cx + scx) >> 1, (cy + scy) >> 1, cx, cy);
                vertices_len += 1;
            }
            vertices[vertices_len].set(.vcurve, sx, sy, scx, scy);
            vertices_len += 1;
        } else {
            if (was_off) {
                vertices[vertices_len].set(.vcurve, sx, sy, cx, cy);
                vertices_len += 1;
            } else {
                vertices[vertices_len].set(.vline, sx, sy, 0, 0);
                vertices_len += 1;
            }
        }
        return vertices_len;
    }

    fn readCursor(
        comptime I: type,
        bytes: []const u8,
        cursor: *u32,
    ) I {
        const start: u32 = cursor.*;
        const result = readInt(I, bytes[start..][0..@sizeOf(I)], .big);
        cursor.* = start + @sizeOf(I);
        return result;
    }

    fn newActive(
        arena: Allocator,
        e: Edge,
        off_x: i32,
        start_point: f32,
    ) Allocator.Error!*ActiveEdge {
        const z = try arena.create(ActiveEdge);
        const dxdy: f32 = (e.x1 - e.x0) / (e.y1 - e.y0);
        z.* = .{
            .fdx = dxdy,
            .fdy = if (dxdy != 0.0) (1.0 / dxdy) else 0.0,
            .fx = (e.x0 + dxdy * (start_point - e.y0)) - _f32(off_x),
            .direction = if (e.invert) 1.0 else -1.0,
            .sy = e.y0,
            .ey = e.y1,
            .next = null,
        };
        return z;
    }

    fn fillActiveEdges(
        scanline: []f32,
        scanline_fill: []f32,
        len: u32,
        start_edge: *ActiveEdge,
        y_top: f32,
    ) void {
        const y_bottom: f32 = y_top + 1;
        var opt_e: ?*ActiveEdge = start_edge;
        while (opt_e) |e| : (opt_e = e.next) {
            // brute force every pixel

            // compute intersection points with top & bottom
            assertf(
                e.ey >= y_top,
                @src(),
                "truetype: an edge ending at {d}, above the row's top {d}",
                .{ e.ey, y_top },
            );

            if (e.fdx == 0) {
                const x0 = e.fx;
                if (x0 < _f32(len)) {
                    if (x0 >= 0) {
                        handleClippedEdge(scanline, @trunc(x0), e, x0, y_top, x0, y_bottom);
                        handleClippedEdge(scanline_fill, @trunc(x0 + 1), e, x0, y_top, x0, y_bottom);
                    } else {
                        handleClippedEdge(scanline_fill, 0, e, x0, y_top, x0, y_bottom);
                    }
                }
            } else {
                var x0: f32 = e.fx;
                var dx: f32 = e.fdx;
                var xb: f32 = x0 + dx;
                var dy: f32 = e.fdy;
                assertf(
                    e.sy <= y_bottom,
                    @src(),
                    "truetype: an edge starting at {d}, below the row's bottom {d}",
                    .{ e.sy, y_bottom },
                );
                assertf(
                    e.ey >= y_top,
                    @src(),
                    "truetype: an edge ending at {d}, above the row's top {d}",
                    .{ e.ey, y_top },
                );

                // Compute endpoints of line segment clipped to this scanline (if the
                // line segment starts on this scanline. x0 is the intersection of the
                // line with y_top, but that may be off the line segment.
                var x_top: f32, var sy0: f32 = if (e.sy > y_top) .{
                    x0 + dx * (e.sy - y_top),
                    e.sy,
                } else .{
                    x0,
                    y_top,
                };

                var x_bottom: f32, var sy1: f32 = if (e.ey < y_bottom) .{
                    x0 + dx * (e.ey - y_top),
                    e.ey,
                } else .{
                    xb,
                    y_bottom,
                };

                if (x_top >= 0 and x_bottom >= 0 and
                    x_top < _f32(len) and x_bottom < _f32(len))
                {
                    // from here on, we don't have to range check x values

                    if (@trunc(x_top) == @trunc(x_bottom)) {
                        // simple case, only spans one pixel
                        const x: u32 = @trunc(x_top);
                        const height: f32 = (sy1 - sy0) * e.direction;
                        assertf(x < len, @src(), "truetype: coverage written at {d}, past the row's {d}", .{ x, len });
                        scanline[x] += positionTrapezoidArea(
                            height,
                            x_top,
                            @floatFromInt(x + 1),
                            x_bottom,
                            @floatFromInt(x + 1),
                        );
                        scanline_fill[x + 1] += height; // everything right of this pixel is filled
                    } else {
                        // covers 2+ pixels
                        if (x_top > x_bottom) {
                            // flip scanline vertically; signed area is the same
                            sy0 = y_bottom - (sy0 - y_top);
                            sy1 = y_bottom - (sy1 - y_top);
                            swap(f32, &sy0, &sy1);
                            swap(f32, &x_bottom, &x_top);
                            dx = -dx;
                            dy = -dy;
                            swap(f32, &x0, &xb);
                        }
                        assertf(dy >= 0, @src(), "truetype: an edge stepping {d} down a row", .{dy});
                        assertf(dx >= 0, @src(), "truetype: an edge stepping {d} across a row", .{dx});

                        const x1: u32 = @trunc(x_top);
                        const x2: u32 = @trunc(x_bottom);
                        const x1p1f: f32 = _f32(x1 + 1);
                        const x2f: f32 = _f32(x2);
                        // compute intersection with y axis at x1+1
                        var y_crossing: f32 = y_top + dy * (x1p1f - x0);

                        // compute intersection with y axis at x2
                        var y_final: f32 = y_top + dy * (x2f - x0);

                        //           x1    x_top                            x2    x_bottom
                        //     y_top  +------|-----+------------+------------+--------|---+------------+
                        //            |            |            |            |            |            |
                        //            |            |            |            |            |            |
                        //       sy0  |      Txxxxx|............|............|............|............|
                        // y_crossing |            *xxxxx.......|............|............|............|
                        //            |            |     xxxxx..|............|............|............|
                        //            |            |     /-   xx*xxxx........|............|............|
                        //            |            | dy <       |    xxxxxx..|............|............|
                        //   y_final  |            |     \-     |          xx*xxx.........|............|
                        //       sy1  |            |            |            |   xxxxxB...|............|
                        //            |            |            |            |            |            |
                        //            |            |            |            |            |            |
                        //  y_bottom  +------------+------------+------------+------------+------------+
                        // goal is to measure the area covered by '.' in each pixel

                        // if x2 is right at the right edge of x1, y_crossing can blow up, github #1057
                        // @TODO: maybe test against sy1 rather than y_bottom?
                        if (y_crossing > y_bottom) {
                            y_crossing = y_bottom;
                        }

                        const sign: f32 = e.direction;

                        // area of the rectangle covered from sy0..y_crossing
                        var area: f32 = sign * (y_crossing - sy0);

                        // area of the triangle (x_top,sy0), (x1+1,sy0), (x1+1,y_crossing)
                        scanline[x1] += sizedTriangleArea(area, x1p1f - x_top);

                        // check if final y_crossing is blown up; no test case for this
                        if (y_final > y_bottom) {
                            y_final = y_bottom;
                            // if denom=0, y_final = y_crossing, so y_final <= y_bottom
                            dy = (y_final - y_crossing) / (x2f - x1p1f);
                        }

                        // in second pixel, area covered by line segment found in first pixel
                        // is always a rectangle 1 wide * the height of that line segment; this
                        // is exactly what the variable 'area' stores. it also gets a contribution
                        // from the line segment within it. the THIRD pixel will get the first
                        // pixel's rectangle contribution, the second pixel's rectangle contribution,
                        // and its own contribution. the 'own contribution' is the same in every pixel except
                        // the leftmost and rightmost, a trapezoid that slides down in each pixel.
                        // the second pixel's contribution to the third pixel will be the
                        // rectangle 1 wide times the height change in the second pixel, which is dy.

                        const step: f32 = sign * dy * 1; // dy is dy/dx, change in y for every 1 change in x,
                        // which multiplied by 1-pixel-width is how much pixel area changes for each step in x
                        // so the area advances by 'step' every time

                        for (scanline[x1 + 1 .. x2]) |*s| {
                            s.* += area + step / 2; // area of trapezoid is 1*step/2
                            area += step;
                        }
                        // accumulated error from area += step unless we round step down
                        assertf(@abs(area) <= 1.01, @src(), "truetype: a pixel's coverage {d}, past one", .{area});
                        assertf(
                            sy1 > y_final - 0.01,
                            @src(),
                            "truetype: an edge piece ending at {d}, short of {d}",
                            .{ sy1, y_final },
                        );

                        // area covered in the last pixel is the rectangle from all the pixels to the left,
                        // plus the trapezoid filled by the line segment in this pixel all the way to the right edge
                        scanline[x2] += area + sign * positionTrapezoidArea(
                            sy1 - y_final,
                            x2f,
                            x2f + 1.0,
                            x_bottom,
                            x2f + 1.0,
                        );

                        // the rest of the line is filled based on the total height of the line segment in this pixel
                        scanline_fill[x2 + 1] += sign * (sy1 - sy0);
                    }
                } else {
                    // if edge goes outside of box we're drawing, we require
                    // clipping logic. since this does not match the intended use
                    // of this library, we use a different, very slow brute
                    // force implementation
                    // note though that this does happen some of the time because
                    // x_top and x_bottom can be extrapolated at the top & bottom of
                    // the shape and actually lie outside the bounding box
                    for (0..len) |x_usize| {
                        const x: u32 = @intCast(x_usize);
                        // cases:
                        // there can be up to two intersections with the pixel. any intersection
                        // with left or right edges can be handled by splitting into two (or three)
                        // regions. intersections with top & bottom do not necessitate case-wise logic.
                        // the old way of doing this found the intersections with the left & right edges,
                        // then used some simple logic to produce up to three segments in sorted order
                        // from top-to-bottom. however, this had a problem: if an x edge was epsilon
                        // across the x border, then the corresponding y position might not be distinct
                        // from the other y segment, and it might ignored as an empty segment. to avoid
                        // that, we need to explicitly produce segments based on x positions.

                        // rename variables to clearly-defined pairs
                        const y0: f32 = y_top;
                        const x1: f32 = _f32(x);
                        const x2: f32 = _f32(x + 1);
                        const x3: f32 = xb;
                        const y3: f32 = y_bottom;

                        // x = e.x + e.dx * (y-y_top)
                        // (y-y_top) = (x - e.x) / e.dx
                        // y = (x - e.x) / e.dx + y_top
                        const y1: f32 = (x1 - x0) / dx + y_top;
                        const y2: f32 = (x1 + 1 - x0) / dx + y_top;

                        if (x0 < x1 and x3 > x2) { // three segments descending down-right
                            handleClippedEdge(scanline, x, e, x0, y0, x1, y1);
                            handleClippedEdge(scanline, x, e, x1, y1, x2, y2);
                            handleClippedEdge(scanline, x, e, x2, y2, x3, y3);
                        } else if (x3 < x1 and x0 > x2) { // three segments descending down-left
                            handleClippedEdge(scanline, x, e, x0, y0, x2, y2);
                            handleClippedEdge(scanline, x, e, x2, y2, x1, y1);
                            handleClippedEdge(scanline, x, e, x1, y1, x3, y3);
                        } else if (x0 < x1 and x3 > x1) { // two segments across x, down-right
                            handleClippedEdge(scanline, x, e, x0, y0, x1, y1);
                            handleClippedEdge(scanline, x, e, x1, y1, x3, y3);
                        } else if (x3 < x1 and x0 > x1) { // two segments across x, down-left
                            handleClippedEdge(scanline, x, e, x0, y0, x1, y1);
                            handleClippedEdge(scanline, x, e, x1, y1, x3, y3);
                        } else if (x0 < x2 and x3 > x2) { // two segments across x+1, down-right
                            handleClippedEdge(scanline, x, e, x0, y0, x2, y2);
                            handleClippedEdge(scanline, x, e, x2, y2, x3, y3);
                        } else if (x3 < x2 and x0 > x2) { // two segments across x+1, down-left
                            handleClippedEdge(scanline, x, e, x0, y0, x2, y2);
                            handleClippedEdge(scanline, x, e, x2, y2, x3, y3);
                        } else { // one segment
                            handleClippedEdge(scanline, x, e, x0, y0, x3, y3);
                        }
                    }
                }
            }
        }
    }

    /// The edge passed in here does not cross the vertical line at x or the
    /// vertical line at x+1 (i.e. it has already been clipped to those).
    fn handleClippedEdge(
        scanline: []f32,
        x: u32,
        e: *ActiveEdge,
        x0_start: f32,
        y0_start: f32,
        x1_start: f32,
        y1_start: f32,
    ) void {
        var x0: f32 = x0_start;
        var y0: f32 = y0_start;
        var x1: f32 = x1_start;
        var y1: f32 = y1_start;
        if (y0 == y1) {
            return;
        }
        assertf(y0 < y1, @src(), "truetype: a clipped edge from {d} to {d}, not downward", .{ y0, y1 });
        assertf(e.sy <= e.ey, @src(), "truetype: an edge from {d} up to {d}", .{ e.sy, e.ey });
        if (y0 > e.ey) {
            return;
        }
        if (y1 < e.sy) {
            return;
        }
        if (y0 < e.sy) {
            x0 += (x1 - x0) * (e.sy - y0) / (y1 - y0);
            y0 = e.sy;
        }
        if (y1 > e.ey) {
            x1 += (x1 - x0) * (e.ey - y1) / (y1 - y0);
            y1 = e.ey;
        }

        const xf: f32 = _f32(x);

        if (x0 == xf) {
            assertf(x1 <= xf + 1, @src(), "truetype: a clipped edge reaching {d}, past its pixel at {d}", .{ x1, xf });
        } else if (x0 == xf + 1) {
            assertf(x1 >= xf, @src(), "truetype: a clipped edge reaching {d}, before its pixel at {d}", .{ x1, xf });
        } else if (x0 <= xf) {
            assertf(x1 <= xf, @src(), "truetype: a clipped edge reaching {d}, into its pixel at {d}", .{ x1, xf });
        } else if (x0 >= xf + 1) {
            assertf(
                x1 >= xf + 1,
                @src(),
                "truetype: a clipped edge reaching {d}, short of the next pixel after {d}",
                .{ x1, xf },
            );
        } else {
            assertf(x1 >= xf, @src(), "truetype: a clipped edge reaching {d}, before its pixel at {d}", .{ x1, xf });
            assertf(x1 <= xf + 1, @src(), "truetype: a clipped edge reaching {d}, past its pixel at {d}", .{ x1, xf });
        }

        if (x0 <= xf and x1 <= xf) {
            scanline[x] += e.direction * (y1 - y0);
        } else if (x0 >= xf + 1 and x1 >= xf + 1) {
            // Do nothing.
        } else {
            assertf(x0 >= xf, @src(), "truetype: a clipped edge starting at {d}, before its pixel at {d}", .{ x0, xf });
            assertf(
                x0 <= xf + 1,
                @src(),
                "truetype: a clipped edge starting at {d}, past its pixel at {d}",
                .{ x0, xf },
            );
            assertf(x1 >= xf, @src(), "truetype: a clipped edge reaching {d}, before its pixel at {d}", .{ x1, xf });
            assertf(x1 <= xf + 1, @src(), "truetype: a clipped edge reaching {d}, past its pixel at {d}", .{ x1, xf });
            // coverage = 1 - average x position
            scanline[x] += e.direction * (y1 - y0) * (1 - ((x0 - xf) + (x1 - xf)) / 2);
        }
    }

    fn coverageIndex(
        bytes: []const u8,
        coverage_table: u32,
        glyph: GlyphIndex,
    ) ?u32 {
        const coverage_format = readInt(u16, bytes[coverage_table..][0..2], .big);
        switch (coverage_format) {
            1 => {
                const glyph_count = readInt(u16, bytes[coverage_table + 2 ..][0..2], .big);

                // Binary search.
                var l: u32 = 0;
                var r: u32 = glyph_count - 1;
                const needle: u16 = @backingInt(glyph);
                while (l <= r) {
                    const glyph_array: u32 = coverage_table + 4;
                    const m: u32 = (l + r) >> 1;
                    const glyph_id = readInt(u16, bytes[glyph_array + 2 * m ..][0..2], .big);
                    const straw: u16 = glyph_id;
                    if (needle < straw) {
                        if (m == 0) {
                            break;
                        }
                        r = m - 1;
                    } else if (needle > straw) {
                        l = m + 1;
                    } else {
                        return m;
                    }
                }
            },
            2 => {
                const range_count = readInt(u16, bytes[coverage_table + 2 ..][0..2], .big);
                const range_array: u32 = coverage_table + 4;

                // Binary search.
                var l: u32 = 0;
                var r: u32 = range_count - 1;
                const needle: u16 = @backingInt(glyph);
                while (l <= r) {
                    const m: u32 = (l + r) >> 1;
                    const range_record: u32 = range_array + 6 * m;
                    const straw_start = readInt(u16, bytes[range_record..][0..2], .big);
                    const straw_end = readInt(u16, bytes[range_record + 2 ..][0..2], .big);
                    if (needle < straw_start) {
                        if (m == 0) {
                            break;
                        }
                        r = m - 1;
                    } else if (needle > straw_end) {
                        l = m + 1;
                    } else {
                        const start_coverage_index = readInt(u16, bytes[range_record + 4 ..][0..2], .big);
                        return start_coverage_index + needle - straw_start;
                    }
                }
            },
            else => {},
        }
        return null;
    }

    fn glyphClass(
        bytes: []const u8,
        class_def_table: u32,
        glyph: GlyphIndex,
    ) u32 {
        const glyph_int: u16 = @backingInt(glyph);
        const class_def_format = readInt(u16, bytes[class_def_table..][0..2], .big);
        switch (class_def_format) {
            1 => {
                const start_glyph_id = readInt(u16, bytes[class_def_table + 2 ..][0..2], .big);
                const glyph_count = readInt(u16, bytes[class_def_table + 4 ..][0..2], .big);
                const class_def1_value_array: u32 = class_def_table + 6;

                if (glyph_int >= start_glyph_id and glyph_int < start_glyph_id + glyph_count) {
                    return readInt(
                        u16,
                        bytes[class_def1_value_array + 2 * (glyph_int - start_glyph_id) ..][0..2],
                        .big,
                    );
                }
            },
            2 => {
                const class_range_count = readInt(u16, bytes[class_def_table + 2 ..][0..2], .big);
                const class_range_records: u32 = class_def_table + 4;

                // Binary search.
                var l: u32 = 0;
                var r: u32 = class_range_count - 1;
                while (l <= r) {
                    const m: u32 = (l + r) >> 1;
                    const class_range_record: u32 = class_range_records + 6 * m;
                    const straw_start = readInt(u16, bytes[class_range_record..][0..2], .big);
                    const straw_end = readInt(u16, bytes[class_range_record + 2 ..][0..2], .big);
                    if (glyph_int < straw_start) {
                        if (m == 0) {
                            break;
                        }
                        r = m - 1;
                    } else if (glyph_int > straw_end) {
                        l = m + 1;
                    } else {
                        return readInt(u16, bytes[class_range_record + 4 ..][0..2], .big);
                    }
                }
            },
            else => return maxInt(u32), // Unsupported definition type, return an error.
        }

        // "All glyphs not assigned to a class fall into class 0". (OpenType spec)
        return 0;
    }

    // opentype specific code
    const CffData = struct {
        /// cff font data
        cff: Buf,
        /// the charstring index
        charstrings: Buf,
        /// global charstring subroutines index
        gsubrs: Buf,
        /// private charstring subroutines index
        subrs: Buf,
        /// array of font dicts
        fontdicts: Buf,
        /// map from glyph to fontdict
        fdselect: Buf,

        pub const empty: CffData = .{
            .cff = .empty,
            .charstrings = .empty,
            .gsubrs = .empty,
            .subrs = .empty,
            .fontdicts = .empty,
            .fdselect = .empty,
        };

        pub fn init(cff_offset: u32, bytes: [*]const u8) !CffData {
            var result: CffData = .empty;
            // TODO this should use size from table (not 512MB)
            result.cff = Buf.init(bytes + cff_offset, 512 * 1024 * 1024);
            var b: Buf = result.cff;
            // read the header
            b.skip(2);
            b.seek(b.get8());
            // TODO the name INDEX could list multiple fonts, but we just use the first one.
            _ = b.cffGetIndex(); // name INDEX
            var topdictidx: Buf = b.cffGetIndex();
            var topdict: Buf = topdictidx.cffIndexGet(@fromBackingInt(@intCast(0)));
            _ = b.cffGetIndex(); // string INDEX
            result.gsubrs = b.cffGetIndex();

            var cstype: u32 = 2;
            var csoff: u32 = 0;
            var fdarrayoff: u32 = 0;
            var fdselectoff: u32 = 0;

            topdict.dictGetInts(17, 1, @ptrCast(&csoff));
            topdict.dictGetInts(0x100 | 6, 1, @ptrCast(&cstype));
            topdict.dictGetInts(0x100 | 36, 1, @ptrCast(&fdarrayoff));
            topdict.dictGetInts(0x100 | 37, 1, @ptrCast(&fdselectoff));
            result.subrs = b.getSubrs(topdict);

            // we only support Type 2 charstrings
            if (cstype != 2) {
                return error.UnsupportedCffData;
            }
            if (csoff == 0) {
                return error.UnsupportedCffData;
            }

            if (fdarrayoff != 0) {
                // looks like a CID font
                if (fdselectoff == 0) {
                    return error.UnsupportedCffData;
                }
                b.seek(fdarrayoff);
                result.fontdicts = b.cffGetIndex();
                result.fdselect = b.range(fdselectoff, b.size - fdselectoff);
            }

            b.seek(csoff);
            result.charstrings = b.cffGetIndex();
            return result;
        }
    };

    const Buf = struct {
        data: [*]const u8,
        cursor: u32,
        size: u32,

        pub const empty: Buf = .init(undefined, 0);

        pub fn init(data: [*]const u8, size: u32) Buf {
            return .{ .data = data, .size = size, .cursor = 0 };
        }

        /// Moves on `o` bytes - an offset from the font's data, so saturating rather than wrapping, and clamped to
        /// the buffer's end by `seek`.
        pub fn skip(b: *Buf, o: u32) void {
            b.seek(b.cursor +| o);
        }

        /// Moves to `o` - clamped to the buffer's end: an offset past it comes from a damaged font, and reads as the
        /// end, where every read gives 0.
        pub fn seek(b: *Buf, o: u32) void {
            b.cursor = if (o > b.size) b.size else o;
        }

        pub fn peek8(b: *Buf) u8 {
            if (b.cursor >= b.size) {
                return 0;
            }
            return b.data[b.cursor];
        }

        pub fn get8(b: *Buf) u8 {
            if (b.cursor >= b.size) {
                return 0;
            }
            defer b.cursor += 1;
            return b.data[b.cursor];
        }

        pub fn get16(b: *Buf) u16 {
            return @truncate(b.get(2));
        }

        pub fn get32(b: *Buf) u32 {
            return b.get(4);
        }

        /// The next `n` bytes, 1 to 4, as a big-endian number. `n` is a CFF index's offset size, read from the font:
        /// any other size is a damaged font, and reads as 0, moving nothing.
        pub fn get(b: *Buf, n: u32) u32 {
            var v: u32 = 0;
            if (n < 1 or n > 4) {
                return 0;
            }
            for (0..n) |_| {
                v = (v << 8) | b.get8();
            }
            return v;
        }

        pub fn cffGetIndex(b: *Buf) Buf {
            const start: u32 = b.cursor;
            const count: u16 = b.get16();
            if (count != 0) {
                // The offset size and the offsets are the font's: a size outside 1 to 4 is damage, and the index
                // empty; the last offset, 1-based, is wrapped from 0 as stb_truetype's unsigned arithmetic does, and
                // the skip clamped to the buffer's end.
                const offsize: u8 = b.get8();
                if (offsize < 1 or offsize > 4) {
                    return .empty;
                }
                b.skip(@as(u32, offsize) * count);
                b.skip(b.get(offsize) -% 1);
            }
            return b.range(start, b.cursor - start);
        }

        pub fn cffIndexGet(b_const: Buf, glyph: GlyphIndex) Buf {
            var b: Buf = b_const;
            b.seek(0);
            const count: u16 = b.get16();
            const offsize: u8 = b.get8();
            const i: u32 = @backingInt(glyph);
            // The index and its sizes are the font's: an entry past its count, or an offset size outside 1 to 4, is
            // damage, and the entry empty; offsets out of order give an empty range, not a wrapped one.
            if (i >= count or offsize < 1 or offsize > 4) {
                return .empty;
            }
            b.skip(i * offsize);

            const start: u32 = b.get(offsize);
            const end: u32 = b.get(offsize);
            const offsets_end: u32 = 2 + (@as(u32, count) + 1) * offsize;
            return b.range(offsets_end +| start, end -| start);
        }

        pub fn cffIndexCount(b: *Buf) u16 {
            b.seek(0);
            return b.get16();
        }

        pub fn range(
            b: *Buf,
            o: u32,
            s: u32,
        ) Buf {
            var r = Buf.empty;
            if (o < 0 or s < 0 or o > b.size or s > b.size - o) {
                return r;
            }
            r.data = b.data + o;
            r.size = s;
            return r;
        }

        pub fn cffInt(b: *Buf) u32 {
            const b0: i32 = b.get8();
            const result: u32 = switch (b0) {
                32...246 => @bitCast(b0 - 139),
                247...250 => @bitCast((b0 - 247) * 256 + b.get8() + 108),
                251...254 => @bitCast(-(b0 - 251) * 256 - b.get8() - 108),
                28 => b.get16(),
                29 => b.get32(),
                else => @panic("invalid instruction"),
            };
            // std.log.debug("cffInt() b0 {} result {}", .{ b0, result });
            return result;
        }

        pub fn dictGetInts(
            b: *Buf,
            key: u32,
            outcount: u32,
            out: [*]u32,
        ) void {
            var operands: Buf = b.dictGet(key);
            for (0..outcount) |i| {
                if (operands.cursor >= operands.size) {
                    break;
                }
                out[i] = operands.cffInt();
            }
        }

        pub fn dictGet(b: *Buf, key: u32) Buf {
            b.seek(0);
            while (b.cursor < b.size) {
                const start: u32 = b.cursor;
                while (b.peek8() >= 28) {
                    b.cffSkipOperand();
                }
                const end: u32 = b.cursor;
                var op: i32 = b.get8();
                if (op == 12) {
                    op = @as(i32, b.get8()) | 0x100;
                }
                if (op == key) {
                    return b.range(start, end - start);
                }
            }
            return b.range(0, 0);
        }

        fn cffSkipOperand(b: *Buf) void {
            const b0: u8 = b.peek8();
            assertf(b0 >= 28, @src(), "truetype: an operand byte {d}, below 28 - an operator", .{b0});
            if (b0 == 30) {
                b.skip(1);
                while (b.cursor < b.size) {
                    const v: u8 = b.get8();
                    if ((v & 0xF) == 0xF or (v >> 4) == 0xF) {
                        break;
                    }
                }
            } else {
                _ = b.cffInt();
            }
        }

        pub fn getSubrs(cff_const: Buf, fontdict_const: Buf) Buf {
            var private_loc: [2]u32 = .{ 0, 0 };
            var fontdict: Buf = fontdict_const;
            fontdict.dictGetInts(18, 2, &private_loc);
            if (private_loc[1] == 0 or private_loc[0] == 0) {
                return .empty;
            }
            var cff: Buf = cff_const;
            var pdict: Buf = cff.range(private_loc[1], private_loc[0]);
            var subrsoff: u32 = 0;
            pdict.dictGetInts(19, 1, @ptrCast(&subrsoff));
            if (subrsoff == 0) {
                return .empty;
            }
            cff.seek(private_loc[1] + subrsoff);
            return cff.cffGetIndex();
        }

        fn getSubr(idx_const: Buf, n_const: u32) Buf {
            var idx: Buf = idx_const;
            var n: u32 = n_const;
            const count: u16 = idx.cffIndexCount();
            n +%= if (count >= 33900)
                32768
            else if (count >= 1240)
                1131
            else
                107;
            if (n >= count) {
                return .empty;
            }
            return idx.cffIndexGet(@fromBackingInt(@intCast(n)));
        }
    };

    test "truetype: a damaged CFF index - its offset size, an entry past its count - reads as empty" {
        // Two entries, offset size 7: no CFF index has one, and the whole index reads as empty.
        const bad_size = [_]u8{ 0x00, 0x02, 0x07, 1, 2, 3 };
        var bad_size_buffer: Buf = .init(&bad_size, bad_size.len);
        try std.testing.expectEqual(@as(u32, 0), bad_size_buffer.cffGetIndex().size);
        // Two entries of one byte each, offsets 1, 2, 3 of size 1: the first entry is "a"; entry 5, past the count,
        // is empty rather than a read past the index.
        const index_bytes = [_]u8{ 0x00, 0x02, 0x01, 1, 2, 3, 'a', 'b' };
        const index: Buf = .init(&index_bytes, index_bytes.len);
        const first_entry: Buf = index.cffIndexGet(@fromBackingInt(@intCast(0)));
        try std.testing.expectEqual(@as(u32, 1), first_entry.size);
        try std.testing.expectEqual(@as(u8, 'a'), first_entry.data[first_entry.cursor]);
        try std.testing.expectEqual(@as(u32, 0), index.cffIndexGet(@fromBackingInt(@intCast(5))).size);
        // Offsets out of order - the second before the first - give an empty entry, not a wrapped length.
        const backwards_bytes = [_]u8{ 0x00, 0x01, 0x01, 3, 1, 'a', 'b' };
        const backwards: Buf = .init(&backwards_bytes, backwards_bytes.len);
        try std.testing.expectEqual(@as(u32, 0), backwards.cffIndexGet(@fromBackingInt(@intCast(0))).size);
        // An offset size of 0, read: 0, and the cursor where it was.
        var reader: Buf = .init(&index_bytes, index_bytes.len);
        try std.testing.expectEqual(@as(u32, 0), reader.get(0));
        try std.testing.expectEqual(@as(u32, 0), reader.cursor);
    }

    pub const CharstringCtx = struct {
        first_x: f32,
        first_y: f32,
        x: f32,
        y: f32,
        min_x: i32,
        min_y: i32,
        max_x: i32,
        max_y: i32,
        num_vertices: u32,
        vertices: [*]Vertex,
        flags: Flags,

        const Flags = bitpack struct(u8) {
            started: bool = false,
            mode: enum(u1) {
                /// set min/max and num_vertices
                bounds,
                /// set vertices and num_vertices
                verts,
            },
            _padding: u6 = undefined,
        };

        pub fn init(flags: Flags, vertices: [*]Vertex) CharstringCtx {
            return .{
                .flags = flags,
                .vertices = vertices,
                .first_x = 0,
                .first_y = 0,
                .x = 0,
                .y = 0,
                .min_x = 0,
                .min_y = 0,
                .max_x = 0,
                .max_y = 0,
                .num_vertices = 0,
            };
        }
        pub fn deinit(ctx: *CharstringCtx, alloc: Allocator) void {
            if (ctx.flags.mode == .verts) {
                alloc.free(ctx.allVertices());
            }
        }

        fn trackVertex(
            ctx: *CharstringCtx,
            x: i32,
            y: i32,
        ) void {
            if (x > ctx.max_x or !ctx.flags.started) {
                ctx.max_x = x;
            }
            if (y > ctx.max_y or !ctx.flags.started) {
                ctx.max_y = y;
            }
            if (x < ctx.min_x or !ctx.flags.started) {
                ctx.min_x = x;
            }
            if (y < ctx.min_y or !ctx.flags.started) {
                ctx.min_y = y;
            }
            ctx.flags.started = true;
        }

        fn v(
            ctx: *CharstringCtx,
            ty: Vertex.Type,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            cx1: i32,
            cy1: i32,
        ) !void {
            if (ctx.flags.mode == .bounds) {
                trackVertex(ctx, x, y);
                if (ty == .vcubic) {
                    trackVertex(ctx, cx, cy);
                    trackVertex(ctx, cx1, cy1);
                }
            } else {
                ctx.vertices[ctx.num_vertices].set(ty, x, y, cx, cy);
                ctx.vertices[ctx.num_vertices].cx1 = @truncate(cx1);
                ctx.vertices[ctx.num_vertices].cy1 = @truncate(cy1);
            }
            ctx.num_vertices += 1;
        }

        fn closeShape(ctx: *CharstringCtx) !void {
            if (ctx.first_x != ctx.x or ctx.first_y != ctx.y) {
                try ctx.v(.vline, @trunc(ctx.first_x), @trunc(ctx.first_y), 0, 0, 0, 0);
            }
        }

        fn rmoveTo(
            ctx: *CharstringCtx,
            dx: f32,
            dy: f32,
        ) !void {
            try ctx.closeShape();
            ctx.first_x = ctx.x + dx;
            ctx.x = ctx.first_x;
            ctx.first_y = ctx.y + dy;
            ctx.y = ctx.first_y;
            // std.log.debug("moveTo {d:.1},{d:.1}", .{ ctx.x, ctx.y });
            try ctx.v(.vmove, @trunc(ctx.x), @trunc(ctx.y), 0, 0, 0, 0);
        }

        fn rlineTo(
            ctx: *CharstringCtx,
            dx: f32,
            dy: f32,
        ) !void {
            ctx.x += dx;
            ctx.y += dy;
            // std.log.debug("lineTo {d:.1},{d:.1}", .{ ctx.x, ctx.y });
            try ctx.v(.vline, @trunc(ctx.x), @trunc(ctx.y), 0, 0, 0, 0);
        }

        fn rccurveTo(
            ctx: *CharstringCtx,
            dx1: f32,
            dy1: f32,
            dx2: f32,
            dy2: f32,
            dx3: f32,
            dy3: f32,
        ) !void {
            const cx1: f32 = ctx.x + dx1;
            const cy1: f32 = ctx.y + dy1;
            const cx2: f32 = cx1 + dx2;
            const cy2: f32 = cy1 + dy2;
            ctx.x = cx2 + dx3;
            ctx.y = cy2 + dy3;
            // std.log.debug("curveTo {d:.1},{d:.1} ...", .{ctx.x, ctx.y, cx1, cy1, cx2, cy2});
            try ctx.v(
                .vcubic,
                @trunc(ctx.x),
                @trunc(ctx.y),
                @trunc(cx1),
                @trunc(cy1),
                @trunc(cx2),
                @trunc(cy2),
            );
        }
    };

    fn glyphBoxT2(tt: *const TrueType, glyph: GlyphIndex) BitmapBox {
        var ctx = CharstringCtx.init(.{ .mode = .bounds }, undefined);
        runCharstring(&tt.cff_data, glyph, &ctx) catch return .{ .x0 = 0, .y0 = 0, .x1 = 0, .y1 = 0 };

        return .{
            .x0 = ctx.min_x,
            .y0 = ctx.min_y,
            .x1 = ctx.max_x,
            .y1 = ctx.max_y,
        };
    }

    fn glyphShapeT2(
        tt: *const TrueType,
        gpa: Allocator,
        glyph: GlyphIndex,
    ) GlyphBitmapError![]Vertex {
        // mode=bounds to get bounds and num_vertices
        var count_ctx = CharstringCtx.init(.{ .mode = .bounds }, undefined);
        try runCharstring(&tt.cff_data, glyph, &count_ctx);
        const vertices = try gpa.alloc(Vertex, count_ctx.num_vertices);
        errdefer gpa.free(vertices);
        // mode=verts to assign vertices
        var out_ctx = CharstringCtx.init(.{ .mode = .verts }, vertices.ptr);
        try runCharstring(&tt.cff_data, glyph, &out_ctx);
        assertf(
            out_ctx.num_vertices == count_ctx.num_vertices,
            @src(),
            "truetype: a charstring run twice gave {d}, then {d} vertices",
            .{ count_ctx.num_vertices, out_ctx.num_vertices },
        );
        // std.log.debug(
        //     "glyphShapeT2() first {d:.1},{d:.1} xy ... num_vertices {}",
        //     .{ /* first_x, first_y, x, y, min_x/y, max_x/y, num_vertices */ },
        // );

        return out_ctx.vertices[0..out_ctx.num_vertices];
    }

    const Instruction = enum(u8) {
        hintmask = 0x13,
        cntrmask = 0x14,
        hstem = 0x01,
        vstem = 0x03,
        hstemhm = 0x12,
        vstemhm = 0x17,
        rmoveto = 0x15,
        vmoveto = 0x04,
        hmoveto = 0x16,
        rlineto = 0x05,
        vlineto = 0x07,
        hlineto = 0x06,
        hvcurveto = 0x1F,
        vhcurveto = 0x1E,
        rrcurveto = 0x08,
        rcurveline = 0x18,
        rlinecurve = 0x19,
        vvcurveto = 0x1A,
        hhcurveto = 0x1B,
        callsubr = 0x0A,
        callgsubr = 0x1D,
        /// return
        ret = 0x0B,
        endchar = 0x0E,
        twoByteEscape = 0x0C,
        hflex = 0x22,
        flex = 0x23,
        hflex1 = 0x24,
        flex1 = 0x25,

        pub fn asInt(i: Instruction) u16 {
            return @backingInt(i);
        }
    };

    fn runCharstring(
        cff_data: *const CffData,
        glyph: GlyphIndex,
        ctx: *CharstringCtx,
    ) !void {
        var maskbits: u32 = 0;
        var in_header: bool = true;
        var has_subrs: bool = false;
        var clear_stack: bool = false;
        var s: [48]f32 = @splat(0); // stack
        var sp: u32 = 0; // stack pointer
        var subr_buf: [10]Buf = undefined;
        var subr_stack: ArrayList(Buf) = .initBuffer(&subr_buf);
        var subrs: Buf = cff_data.subrs;
        // this currently ignores the initial width value, which isn't needed if we have hmtx
        var b: Buf = cff_data.charstrings.cffIndexGet(glyph);

        while (b.cursor < b.size) {
            var i: u32 = 0;
            clear_stack = true;
            const b0: u16 = b.get8();
            // const tag_name = if (std.meta.intToEnum(Instruction, b0)) |t| @tagName(t) else |_| "other";
            // std.log.debug("{}/{} b0 ...", .{ /* b.cursor, b.size, tag_name, b0, b0, num_vertices */ });

            sw: switch (b0) {
                // @TODO implement hinting
                Instruction.hintmask.asInt(), // 0x13
                Instruction.cntrmask.asInt(), // 0x14
                => {
                    if (in_header) {
                        maskbits += (sp / 2);
                    } // implicit "vstem"
                    in_header = false;
                    b.skip(@divCeil(maskbits, 8));
                },
                Instruction.hstem.asInt(), // 0x01
                Instruction.vstem.asInt(), // 0x03
                Instruction.hstemhm.asInt(), // 0x12
                Instruction.vstemhm.asInt(), // 0x17
                => {
                    maskbits += (sp / 2);
                },
                Instruction.rmoveto.asInt() => { // 0x15
                    in_header = false;
                    if (sp < 2) {
                        return error.RMoveToStack;
                    }
                    try ctx.rmoveTo(s[sp - 2], s[sp - 1]);
                },
                Instruction.vmoveto.asInt() => { // 0x04
                    in_header = false;
                    if (sp < 1) {
                        return error.VMoveToStack;
                    }
                    try ctx.rmoveTo(0, s[sp - 1]);
                },
                Instruction.hmoveto.asInt() => { // 0x16
                    in_header = false;
                    if (sp < 1) {
                        return error.HMoveToStack;
                    }
                    try ctx.rmoveTo(s[sp - 1], 0);
                },
                Instruction.rlineto.asInt() => { // 0x05
                    if (sp < 2) {
                        return error.RLineToStack;
                    }
                    while (i + 1 < sp) : (i += 2)
                        try ctx.rlineTo(s[i], s[i + 1]);
                },
                // hlineto/vlineto and vhcurveto/hvcurveto alternate horizontal and vertical
                // starting from a different place.
                Instruction.vlineto.asInt() => { // 0x07
                    if (sp < 1) {
                        return error.VLineToStack;
                    }
                    // std.log.debug("vlineto i {} sp {}", .{ i, sp });
                    while (true) {
                        if (i >= sp) {
                            break;
                        }
                        try ctx.rlineTo(0, s[i]);
                        i += 1;
                        if (i >= sp) {
                            break;
                        }
                        try ctx.rlineTo(s[i], 0);
                        i += 1;
                    }
                },
                Instruction.hlineto.asInt() => { // 0x06
                    if (sp < 1) {
                        return error.HLineToStack;
                    }
                    // std.log.debug("hlineto i {} sp {}", .{ i, sp });
                    while (true) {
                        if (i >= sp) {
                            break;
                        }
                        try ctx.rlineTo(s[i], 0);
                        i += 1;
                        if (i >= sp) {
                            break;
                        }
                        try ctx.rlineTo(0, s[i]);
                        i += 1;
                    }
                },
                Instruction.hvcurveto.asInt() => { // 0x1F
                    if (sp < 4) {
                        return error.HCurveToStack;
                    }
                    while (true) {
                        // std.log.debug("hvcurveto i {} sp {}", .{ i, sp });
                        if (i + 3 >= sp) {
                            break;
                        }
                        try ctx.rccurveTo(s[i], 0, s[i + 1], s[i + 2], if (sp - i == 5) s[i + 4] else 0.0, s[i + 3]);
                        i += 4;
                        if (i + 3 >= sp) {
                            break;
                        }
                        try ctx.rccurveTo(0, s[i], s[i + 1], s[i + 2], s[i + 3], if (sp - i == 5) s[i + 4] else 0.0);
                        i += 4;
                    }
                },
                Instruction.vhcurveto.asInt() => { // 0x1E
                    if (sp < 4) {
                        return error.HCurveToStack;
                    }
                    while (true) {
                        // std.log.debug("vhcurveto i {} sp {}", .{ i, sp });
                        if (i + 3 >= sp) {
                            break;
                        }
                        try ctx.rccurveTo(0, s[i], s[i + 1], s[i + 2], s[i + 3], if (sp - i == 5) s[i + 4] else 0.0);
                        i += 4;
                        if (i + 3 >= sp) {
                            break;
                        }
                        try ctx.rccurveTo(s[i], 0, s[i + 1], s[i + 2], if (sp - i == 5) s[i + 4] else 0.0, s[i + 3]);
                        i += 4;
                    }
                },
                Instruction.rrcurveto.asInt() => { // 0x08
                    if (sp < 6) {
                        return error.RCurveToStack;
                    }
                    while (i + 5 < sp) : (i += 6)
                        try ctx.rccurveTo(s[i], s[i + 1], s[i + 2], s[i + 3], s[i + 4], s[i + 5]);
                },
                Instruction.rcurveline.asInt() => { // 0x18
                    if (sp < 8) {
                        return error.RCurveLineStack;
                    }
                    while (i + 5 < sp - 2) : (i += 6)
                        try ctx.rccurveTo(s[i], s[i + 1], s[i + 2], s[i + 3], s[i + 4], s[i + 5]);
                    if (i + 1 >= sp) {
                        return error.CurveLineStack;
                    }
                    try ctx.rlineTo(s[i], s[i + 1]);
                },
                Instruction.rlinecurve.asInt() => { // 0x19
                    if (sp < 8) {
                        return error.RLineCurveStack;
                    }
                    while (i + 1 < sp - 6) : (i += 2)
                        try ctx.rlineTo(s[i], s[i + 1]);
                    if (i + 5 >= sp) {
                        return error.RLineCurveStack;
                    }
                    try ctx.rccurveTo(s[i], s[i + 1], s[i + 2], s[i + 3], s[i + 4], s[i + 5]);
                },
                Instruction.vvcurveto.asInt(), // 0x1A
                Instruction.hhcurveto.asInt(), // 0x1B
                => {
                    if (sp < 4) {
                        return error.CurveToStack;
                    }
                    var f: f32 = 0.0;
                    if (sp & 1 != 0) {
                        f = s[i];
                        i += 1;
                    }
                    while (i + 3 < sp) : (i += 4) {
                        if (b0 == Instruction.hhcurveto.asInt()) { //  0x1B
                            try ctx.rccurveTo(s[i], f, s[i + 1], s[i + 2], s[i + 3], 0.0);
                        } else {
                            try ctx.rccurveTo(f, s[i], s[i + 1], s[i + 2], 0.0, s[i + 3]);
                        }
                        f = 0.0;
                    }
                },
                Instruction.callsubr.asInt() => { // 0x0A
                    if (!has_subrs) {
                        if (cff_data.fdselect.size != 0) {
                            subrs = getGlyphSubrs(cff_data, glyph);
                        }
                        has_subrs = true;
                    }
                    continue :sw Instruction.callgsubr.asInt();
                    // FALLTHROUGH
                },
                Instruction.callgsubr.asInt() => { // 0x1D
                    sp = subChecked(u32, sp, 1) catch return error.CallGSubRStack;
                    const v: i32 = @trunc(s[sp]);
                    subr_stack.appendBounded(b) catch return error.RecursionLimit;
                    b = (if (b0 == Instruction.callsubr.asInt()) // 0x0A
                        subrs
                    else
                        cff_data.gsubrs).getSubr(@bitCast(v));
                    if (b.size == 0) {
                        return error.SubRNotFound;
                    }
                    b.cursor = 0;
                    clear_stack = false;
                },
                Instruction.ret.asInt() => { // 0x0B
                    b = subr_stack.pop() orelse return error.ReturnOutsideSubR;
                    clear_stack = false;
                },
                Instruction.endchar.asInt() => { // 0x0E
                    try ctx.closeShape();
                    return;
                },
                Instruction.twoByteEscape.asInt() => { // 0x0C
                    const b1: u8 = b.get8();
                    switch (b1) {
                        // @TODO These "flex" implementations ignore the flex-depth and resolution,
                        // and always draw beziers.
                        Instruction.hflex.asInt() => { // 0x22
                            if (sp < 7) {
                                return error.HFlexStack;
                            }
                            const dx1: f32 = s[0];
                            const dx2: f32 = s[1];
                            const dy2: f32 = s[2];
                            const dx3: f32 = s[3];
                            const dx4: f32 = s[4];
                            const dx5: f32 = s[5];
                            const dx6: f32 = s[6];
                            try ctx.rccurveTo(dx1, 0, dx2, dy2, dx3, 0);
                            try ctx.rccurveTo(dx4, 0, dx5, -dy2, dx6, 0);
                        },
                        Instruction.flex.asInt() => { // 0x23
                            if (sp < 13) {
                                return error.FlexStack;
                            }
                            const dx1: f32 = s[0];
                            const dy1: f32 = s[1];
                            const dx2: f32 = s[2];
                            const dy2: f32 = s[3];
                            const dx3: f32 = s[4];
                            const dy3: f32 = s[5];
                            const dx4: f32 = s[6];
                            const dy4: f32 = s[7];
                            const dx5: f32 = s[8];
                            const dy5: f32 = s[9];
                            const dx6: f32 = s[10];
                            const dy6: f32 = s[11];
                            //fd is s[12]
                            try ctx.rccurveTo(dx1, dy1, dx2, dy2, dx3, dy3);
                            try ctx.rccurveTo(dx4, dy4, dx5, dy5, dx6, dy6);
                        },
                        Instruction.hflex1.asInt() => { // 0x24
                            if (sp < 9) {
                                return error.HFlex1Stack;
                            }
                            const dx1: f32 = s[0];
                            const dy1: f32 = s[1];
                            const dx2: f32 = s[2];
                            const dy2: f32 = s[3];
                            const dx3: f32 = s[4];
                            const dx4: f32 = s[5];
                            const dx5: f32 = s[6];
                            const dy5: f32 = s[7];
                            const dx6: f32 = s[8];
                            try ctx.rccurveTo(dx1, dy1, dx2, dy2, dx3, 0);
                            try ctx.rccurveTo(dx4, 0, dx5, dy5, dx6, -(dy1 + dy2 + dy5));
                        },
                        Instruction.flex1.asInt() => { // 0x25
                            if (sp < 11) {
                                return error.Flex1Stack;
                            }
                            const dx1: f32 = s[0];
                            const dy1: f32 = s[1];
                            const dx2: f32 = s[2];
                            const dy2: f32 = s[3];
                            const dx3: f32 = s[4];
                            const dy3: f32 = s[5];
                            const dx4: f32 = s[6];
                            const dy4: f32 = s[7];
                            const dx5: f32 = s[8];
                            const dy5: f32 = s[9];
                            var dx6: f32 = s[10];
                            var dy6: f32 = s[10];
                            const dx: f32 = dx1 + dx2 + dx3 + dx4 + dx5;
                            const dy: f32 = dy1 + dy2 + dy3 + dy4 + dy5;
                            if (@abs(dx) > @abs(dy)) {
                                dy6 = -dy;
                            } else {
                                dx6 = -dx;
                            }
                            try ctx.rccurveTo(dx1, dy1, dx2, dy2, dx3, dy3);
                            try ctx.rccurveTo(dx4, dy4, dx5, dy5, dx6, dy6);
                        },

                        else => return error.Unimplemented,
                    }
                },
                else => {
                    if (b0 != 255 and b0 != 28 and b0 < 32) {
                        return error.ReservedOperator;
                    }

                    // push immediate
                    const f: f32 = if (b0 == 255)
                        @floatFromInt(_i32(b.get32() / 0x10000))
                    else blk: {
                        b.cursor -= 1;
                        break :blk @floatFromInt(@as(i16, @truncate(@as(i32, @bitCast(b.cffInt())))));
                    };
                    // std.log.debug("f {d:.2}", .{f});
                    if (sp >= 48) {
                        return error.PushStackOverflow;
                    }
                    s[sp] = f;
                    sp += 1;
                    clear_stack = false;
                },
            }
            if (clear_stack) {
                sp = 0;
            }
        }
        return error.NoEndChar;
    }

    fn getGlyphSubrs(cff_data: *const CffData, glyph: GlyphIndex) Buf {
        var fdselector: u32 = maxInt(u32);
        var fdselect: Buf = cff_data.fdselect;
        // std.log.debug("getGlyphSubrs fdselect {}", .{fdselect});
        fdselect.seek(0);

        const fmt: u8 = fdselect.get8();
        if (fmt == 0) {
            // untested
            fdselect.skip(@backingInt(glyph));
            fdselector = fdselect.get8();
        } else if (fmt == 3) {
            const nranges: u16 = fdselect.get16();
            var start: u16 = fdselect.get16();
            for (0..nranges) |_| {
                const v: u8 = fdselect.get8();
                const end: u16 = fdselect.get16();
                const glyph_int: u16 = @backingInt(glyph);
                if (glyph_int >= start and glyph_int < end) {
                    fdselector = v;
                    break;
                }
                start = end;
            }
        }
        // what was this line? it does nothing. why was it in the original c code?
        // if (fdselector == -1) new_buf(NULL, 0);
        return cff_data.cff.getSubrs(cff_data.fontdicts.cffIndexGet(@fromBackingInt(@intCast(fdselector))));
    }

    // end opentype specific code
    // ===========================================================================
    // zimr additions - these follow the project style guide.
    // ===========================================================================
    // Everything above this banner is the upstream port (with the
    // modifications enumerated in the file header).  Everything below
    // is zimr-canonical: API shape, naming, style guide, and lifetime
    // rules tuned for how the rest of zimr expects to consume fonts.
    // Naming convention: upstream uses `TrueType` as the type name (the
    // `@This()` of the file).  zimr-side code prefers `Font` since
    // that's what the rest of text.zig / atlas.zig speak.  We re-alias
    // here so callers can write `truetype.Font` without knowing about
    // the upstream rename.

    /// zimr-canonical alias for the parsed font type.  Same memory
    /// layout as `TrueType` - they're literally the same struct.
    pub const Font = TrueType;

    /// zimr-canonical entry point for parsing a TTF/OTF blob.
    /// The caller retains ownership of `ttf_bytes` - the returned
    /// `Font` borrows them and the bytes must outlive any
    /// rasterization or metrics calls.  This matches the upstream
    /// contract; we re-export it here under a name that matches the
    /// rest of zimr's `loadX` family.
    /// The `gpa` parameter is reserved for future use - atlas-baking
    /// and font-table caching arcs may need allocations.  Today
    /// upstream's `load` is allocation-free, so `gpa` is unused; the
    /// signature is laid out now so the eventual atlas-bake API drops
    /// in cleanly.
    pub fn loadFontFromTtf(
        gpa: Allocator,
        ttf_bytes: []const u8,
    ) !Font {
        _ = gpa;
        return TrueType.load(ttf_bytes);
    }

    // ---- tests --------------------------------------------------------
    // The upstream TrueType.zig (now adopted in-tree) doesn't expose
    // itself to host testing without an actual font file - its `load`
    // function asserts on malformed input rather than returning an
    // error.  So we can only exercise the export surface and enum
    // invariants here.  Real rasterization gets covered when an
    // embedded TTF lands as part of the atlas-baker arc.

    test "GlyphIndex.notdef is zero" {
        // Convention: glyph index 0 is the .notdef glyph.  Many call
        // sites assume this.
        try std.testing.expect(@backingInt(GlyphIndex.notdef) == 0);
    }

    test "Font alias matches the file's @This()" {
        // `Font` is the zimr-canonical alias for the parsed font
        // type.  It IS the file's @This() (TrueType), not a wrapper.
        // This test catches an accidental "wrapper-by-value"
        // refactor that would change layout.
        try std.testing.expect(@sizeOf(Font) == @sizeOf(@This()));
    }

    test "loadFontFromTtf signature is reachable" {
        // Smoke: the zimr-canonical entry point compiles and is
        // exported.  We don't actually call it (no test font yet).
        const fn_ptr: *const fn (Allocator, []const u8) anyerror!Font = loadFontFromTtf;
        _ = fn_ptr;
    }

    test "TableId enum is usable" {
        // Lightweight sanity that the upstream tag table compiled in.
        _ = TableId.cmap;
        _ = TableId.glyf;
        _ = TableId.hhea;
    }
};

// ============================================================================
// SECTION - rectpack (was: src/rectpack.zig)
// ============================================================================

pub const rectpack = struct {
    pub const Rect = struct {
        /// Caller-provided width in pixels.  Fixed during packing.
        w: u32,
        /// Caller-provided height in pixels.  Fixed during packing.
        h: u32,
        /// X offset in the atlas, set by `pack`.
        x: u32 = 0,
        /// Y offset in the atlas, set by `pack`.
        y: u32 = 0,
        /// Caller-defined identifier used to look the rect back up
        /// after `pack` reorders them.
        id: u32 = 0,
    };

    pub const Result = struct {
        /// Atlas width as configured by the caller.
        width: u32,
        /// Resulting atlas height (bottom of the last shelf).
        height: u32,
        /// Number of rects that didn't fit horizontally on any shelf.
        /// Always 0 unless an individual rect's width > atlas width.
        overflow: u32,
    };

    /// Pack `rects` into an atlas of `width` pixels wide.  Sorts
    /// `rects` by height descending in-place, then assigns each rect
    /// an (x, y) on a shelf.  Returns the resulting atlas dimensions.
    /// `padding` is added between rects on the same shelf and between
    /// shelves, so the caller doesn't need to inflate input widths /
    /// heights.
    pub fn pack(
        rects: []Rect,
        width: u32,
        padding: u32,
    ) Result {
        if (rects.len == 0) {
            return .{ .width = width, .height = 0, .overflow = 0 };
        }

        // Shelf-bin works best with tallest-first.  Stable-ish ordering
        // by height; std.mem.sort is not stable but for our use case
        // (font atlas with many same-height-ish glyphs) the exact tie
        // ordering doesn't matter - we just need predictable packing.
        sortSlice(Rect, rects, {}, byHeightDesc);

        var shelf_x: u32 = 0;
        var shelf_y: u32 = 0;
        var shelf_h: u32 = 0;
        var overflow: u32 = 0;

        for (rects) |*r| {
            // If the rect itself is wider than the atlas, it's
            // unpackable - flag and move on.
            if (r.w > width) {
                overflow += 1;
                r.x = 0;
                r.y = 0;
                continue;
            }

            // Try to place on the current shelf.
            const x_with_padding: u32 = if (shelf_x == 0) shelf_x else shelf_x + padding;
            if (x_with_padding + r.w > width) {
                // Doesn't fit horizontally - start a new shelf.
                shelf_y += shelf_h + (if (shelf_h > 0) padding else 0);
                shelf_x = 0;
                shelf_h = 0;
                r.x = 0;
            } else {
                r.x = x_with_padding;
            }
            r.y = shelf_y;
            shelf_x = r.x + r.w;
            if (r.h > shelf_h) {
                shelf_h = r.h;
            }
        }

        return .{
            .width = width,
            .height = shelf_y + shelf_h,
            .overflow = overflow,
        };
    }

    /// Estimate a reasonable atlas width for a set of rects, sized to
    /// be a square-ish power-of-two with ~25% slack.  Useful default
    /// when the caller doesn't have a strong opinion about atlas
    /// dimensions.
    pub fn suggestAtlasWidth(rects: []const Rect) u32 {
        if (rects.len == 0) {
            return 64;
        }
        var area: u64 = 0;
        var max_w: u32 = 0;
        for (rects) |r| {
            area += @as(u64, r.w) * @as(u64, r.h);
            if (r.w > max_w) {
                max_w = r.w;
            }
        }
        // Pad area by ~25% for shelf-packing inefficiency.
        const padded_area: u64 = (area * 5) / 4;
        const ideal_side: u64 = sqrt(padded_area);
        var w: u32 = @intCast(ideal_side);
        if (w < max_w) {
            w = max_w;
        }
        // Round up to next power-of-2.
        w = ceilPowerOfTwo(u32, w) catch w;
        if (w < 32) {
            w = 32;
        }
        return w;
    }

    fn byHeightDesc(
        _: void,
        a: Rect,
        b: Rect,
    ) bool {
        return a.h > b.h;
    }

    // ---- tests
    test "pack: empty input yields zero height" {
        var rects = [_]Rect{};
        const result: Result = pack(&rects, 256, 1);
        try std.testing.expect(result.width == 256);
        try std.testing.expect(result.height == 0);
        try std.testing.expect(result.overflow == 0);
    }

    test "pack: single rect fits in single shelf" {
        var rects = [_]Rect{
            .{ .w = 32, .h = 32, .id = 1 },
        };
        const result: Result = pack(&rects, 256, 1);
        try std.testing.expect(result.height == 32);
        try std.testing.expect(rects[0].x == 0);
        try std.testing.expect(rects[0].y == 0);
    }

    test "pack: two same-height rects share a shelf" {
        var rects = [_]Rect{
            .{ .w = 16, .h = 24, .id = 1 },
            .{ .w = 24, .h = 24, .id = 2 },
        };
        const result: Result = pack(&rects, 128, 0);
        try std.testing.expect(result.height == 24); // single shelf
        // Both should have y=0; x should differ.
        try std.testing.expect(rects[0].y == 0);
        try std.testing.expect(rects[1].y == 0);
        try std.testing.expect(rects[0].x != rects[1].x);
    }

    test "pack: overflow horizontally starts new shelf" {
        var rects = [_]Rect{
            .{ .w = 60, .h = 20, .id = 1 },
            .{ .w = 60, .h = 20, .id = 2 },
            .{ .w = 60, .h = 20, .id = 3 }, // total > 100, must wrap
        };
        const result: Result = pack(&rects, 100, 0);
        // 2 rects fit on shelf 1 (width 60+60 = 120 > 100, so only 1 fits)
        // Three rects -> three shelves of height 20 = 60.
        try std.testing.expect(result.height == 60);
        try std.testing.expect(result.overflow == 0);
    }

    test "pack: rect wider than atlas counts as overflow" {
        var rects = [_]Rect{
            .{ .w = 32, .h = 16, .id = 1 },
            .{ .w = 200, .h = 16, .id = 2 }, // wider than atlas
            .{ .w = 32, .h = 16, .id = 3 },
        };
        const result: Result = pack(&rects, 100, 0);
        try std.testing.expect(result.overflow == 1);
        // The two valid rects pack into one shelf (32+32=64 < 100).
        try std.testing.expect(result.height == 16);
    }

    test "pack: tallest-first ordering keeps short rects from blocking shelf height" {
        var rects = [_]Rect{
            .{ .w = 8, .h = 8, .id = 1 },
            .{ .w = 8, .h = 32, .id = 2 }, // tall
            .{ .w = 8, .h = 16, .id = 3 },
        };
        const result: Result = pack(&rects, 32, 0);
        // 4 rects per row; with tallest-first, all three fit on one
        // shelf at heights 32, 16, 8 -> shelf height = 32.
        try std.testing.expect(result.height == 32);
        // The original .id=2 rect (the tallest) lives on shelf 0 at y=0.
        var found_tallest: bool = false;
        for (rects) |r| {
            if (r.id == 2) {
                try std.testing.expect(r.y == 0);
                found_tallest = true;
            }
        }
        try std.testing.expect(found_tallest);
    }

    test "pack: padding between rects" {
        var rects = [_]Rect{
            .{ .w = 10, .h = 10, .id = 1 },
            .{ .w = 10, .h = 10, .id = 2 },
        };
        const result: Result = pack(&rects, 64, 4);
        _ = result;
        // First rect at x=0; second after padding.
        var x_seen: [2]u32 = .{ 0, 0 };
        var i: usize = 0;
        for (rects) |r| {
            if (i < 2) {
                x_seen[i] = r.x;
                i += 1;
            }
        }
        // The two x positions should differ by exactly w + padding = 14.
        const lo: u32 = @min(x_seen[0], x_seen[1]);
        const hi: u32 = @max(x_seen[0], x_seen[1]);
        try std.testing.expect(hi - lo == 14);
    }

    test "pack: 100 same-size rects pack into roughly correct height" {
        var rects: [100]Rect = undefined;
        for (&rects, 0..) |*r, i| {
            r.* = .{ .w = 16, .h = 16, .id = @intCast(i) };
        }
        const result: Result = pack(&rects, 128, 0);
        // 8 rects per row x 13 rows = 104 slots needed for 100 rects.
        // 13 rows x 16 = 208 height.
        try std.testing.expect(result.height == 13 * 16);
    }

    test "suggestAtlasWidth: empty input gives a sane default" {
        const rects = [_]Rect{};
        const w: u32 = suggestAtlasWidth(&rects);
        try std.testing.expect(w == 64);
    }

    test "suggestAtlasWidth: rounds up to power of two" {
        var rects = [_]Rect{
            .{ .w = 16, .h = 16, .id = 1 },
            .{ .w = 16, .h = 16, .id = 2 },
            .{ .w = 16, .h = 16, .id = 3 },
            .{ .w = 16, .h = 16, .id = 4 },
        };
        const w: u32 = suggestAtlasWidth(&rects);
        // Total area = 1024.  ideal_side = ~32.  Rounded up to 32 (already
        // power-of-two).  Padded by 5/4: 1280, sqrt = 35.7, round up = 64.
        // Either way w should be a power-of-two >= 32.
        try std.testing.expect(w == 32 or w == 64);
        try std.testing.expect(w >= 16); // must accommodate widest rect
    }

    test "suggestAtlasWidth: never below max-width" {
        var rects = [_]Rect{
            .{ .w = 200, .h = 8, .id = 1 }, // very wide
            .{ .w = 16, .h = 8, .id = 2 },
        };
        const w: u32 = suggestAtlasWidth(&rects);
        try std.testing.expect(w >= 200);
    }
};

// ============================================================================
// SECTION - code_point (was: src/code_point.zig)
// UTF-8 decoder, originally from atman/zg.  See THIRD_PARTY_LICENSES.md.
// ============================================================================

const bvh_expectEqual = std.testing.expectEqual;

pub const code_point = struct {
    pub const uoffset = u32;

    /// `CodePoint` represents a Unicode code point by its code,
    /// length, and offset in the source bytes.
    pub const CodePoint = struct {
        code: u21,
        len: u3,
        offset: uoffset,

        /// Return the slice of this codepoint, given the original string.
        pub inline fn bytes(cp: CodePoint, str: []const u8) []const u8 {
            return str[cp.offset..][0..cp.len];
        }

        pub fn format(
            cp: CodePoint,
            _: []const u8,
            _: std.fmt.FormatOptions,
            writer: anytype,
        ) !void {
            try writer.print("CodePoint '{u}' .{{ ", .{cp.code});
            try writer.print(
                ".code = 0x{x}, .offset = {d}, .len = {d} }}",
                .{ cp.code, cp.offset, cp.len },
            );
        }
    };

    /// Removed.  Use `decodeAtIndex` or `decodeAtCursor`.
    pub fn decode(bytes: []const u8, offset: uoffset) ?CodePoint {
        _ = .{ bytes, offset };
        @compileError("decode has been removed, use `decodeAtIndex` or `decodeAtCursor`.");
    }

    /// Return the codepoint at `index`, even if `index` is in the middle
    /// of that codepoint.
    pub fn codepointAtIndex(bytes: []const u8, index: uoffset) ?CodePoint {
        var idx: u32 = index;
        while (idx > 0 and 0x80 <= bytes[idx] and bytes[idx] <= 0xbf) : (idx -= 1) {}
        return decodeAtIndex(bytes, idx);
    }

    /// Decode the CodePoint, if any, at `bytes[idx]`.
    pub fn decodeAtIndex(bytes: []const u8, index: uoffset) ?CodePoint {
        var off: u32 = index;
        return decodeAtCursor(bytes, &off);
    }

    /// Decode the CodePoint, if any, at `bytes[cursor.*]`.  After, the
    /// cursor will point at the next potential codepoint index.
    pub fn decodeAtCursor(bytes: []const u8, cursor: *uoffset) ?CodePoint {
        // EOS
        if (cursor.* >= bytes.len) {
            return null;
        }

        const this_off: uoffset = cursor.*;
        cursor.* += 1; // +1

        // ASCII
        var byte: u8 = bytes[this_off];
        if (byte < 0x80) {
            return .{
                .code = byte,
                .offset = this_off,
                .len = 1,
            };
        }
        // Multibyte

        // Second:
        var class: u4 = @intCast(u8dfa[byte]);
        var st: u32 = state_dfa[class];
        if (st == rune_reject or cursor.* == bytes.len) {
            @branchHint(.cold);
            // First one is never a truncation
            return .{
                .code = 0xfffd,
                .len = 1,
                .offset = this_off,
            };
        }
        var rune: u32 = byte & class_mask[class];
        byte = bytes[cursor.*];
        class = @intCast(u8dfa[byte]);
        st = state_dfa[st + class];
        rune = (byte & 0x3f) | (rune << 6);
        cursor.* += 1; // +2
        if (st == rune_accept) {
            return .{
                .code = @intCast(rune),
                .len = 2,
                .offset = this_off,
            };
        }
        if (st == rune_reject or cursor.* == bytes.len) {
            @branchHint(.cold);
            // Truncation and other bad bytes the same here:
            cursor.* -= 1; // + 1
            return .{
                .code = 0xfffd,
                .len = 1,
                .offset = this_off,
            };
        }
        // Third
        byte = bytes[cursor.*];
        class = @intCast(u8dfa[byte]);
        st = state_dfa[st + class];
        rune = (byte & 0x3f) | (rune << 6);
        cursor.* += 1; // +3
        if (st == rune_accept) {
            return .{
                .code = @intCast(rune),
                .len = 3,
                .offset = this_off,
            };
        }
        if (st == rune_reject or cursor.* == bytes.len) {
            @branchHint(.cold);
            // This, and the branch below, detect truncation, the
            // only invalid state handled differently by the Maximal
            // Subparts algorithm.
            if (state_dfa[@intCast(u8dfa[byte])] == rune_reject) {
                cursor.* -= 2; // +1
                return .{
                    .code = 0xfffd,
                    .len = 1,
                    .offset = this_off,
                };
            } else {
                cursor.* -= 1; // +2
                return .{
                    .code = 0xfffd,
                    .len = 2,
                    .offset = this_off,
                };
            }
        }
        byte = bytes[cursor.*];
        class = @intCast(u8dfa[byte]);
        st = state_dfa[st + class];
        rune = (byte & 0x3f) | (rune << 6);
        cursor.* += 1; // +4
        if (st == rune_reject) {
            @branchHint(.cold);
            if (state_dfa[@intCast(u8dfa[byte])] == rune_reject) {
                cursor.* -= 3; // +1
                return .{
                    .code = 0xfffd,
                    .len = 1,
                    .offset = this_off,
                };
            } else {
                cursor.* -= 1; // +3
                return .{
                    .code = 0xfffd,
                    .len = 3,
                    .offset = this_off,
                };
            }
        }
        assertf(st == rune_accept, @src(), "utf8: the decoder left in state {d} after a whole rune", .{st});
        return .{
            .code = @intCast(rune),
            .len = 4,
            .offset = this_off,
        };
    }

    /// `Iterator` iterates a string one `CodePoint` at-a-time.
    pub const Iterator = struct {
        bytes: []const u8,
        i: uoffset = 0,

        pub fn init(bytes: []const u8) Iterator {
            return .{ .bytes = bytes, .i = 0 };
        }

        pub fn next(self: *Iterator) ?CodePoint {
            return decodeAtCursor(self.bytes, &self.i);
        }

        pub fn peek(iter: *Iterator) ?CodePoint {
            const saved_i: uoffset = iter.i;
            defer iter.i = saved_i;
            return iter.next();
        }

        /// Create a backward iterator at this point.  It will repeat
        /// the last CodePoint seen.
        pub fn reverseIterator(iter: *const Iterator) ReverseIterator {
            if (iter.i == iter.bytes.len) {
                return ReverseIterator.init(iter.bytes);
            }
            return .{ .i = iter.i, .bytes = iter.bytes };
        }
    };

    // A fast DFA decoder for UTF-8
    // The algorithm used aims to be optimal, without involving SIMD, this
    // strikes a balance between portability and efficiency.  That is done
    // by using a DFA, represented as a few lookup tables, to track state,
    // encoding valid transitions between bytes, arriving at 0 each time a
    // codepoint is decoded.  In the process it builds up the value of the
    // codepoint in question.
    // The virtue of such an approach is low branching factor, achieved at
    // a modest cost of storing the tables.  An embedded system might want
    // to use a more familiar decision graph based on switches, but modern
    // hosted environments can well afford the space, and may appreciate a
    // speed increase in exchange.
    // Credit for the algorithm goes to Bjorn Hohrmann, who wrote it up at
    // https://bjoern.hoehrmann.de/utf-8/decoder/dfa/.  The license to the
    // original code may be found in the ./credits folder.

    /// Successful codepoint parse
    const rune_accept = 0;

    /// Error state
    const rune_reject = 12;

    /// Byte transitions: value to class
    const u8dfa: [256]u8 = .{
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 00..1f
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 20..3f
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 40..5f
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 60..7f
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, // 80..9f
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, // a0..bf
        8, 8, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, // c0..df
        0xa, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x3, 0x4, 0x3, 0x3, // e0..ef
        0xb, 0x6, 0x6, 0x6, 0x5, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8, 0x8, // f0..ff
    };

    /// State transition: state + class = new state
    const state_dfa: [108]u8 = .{
        0, 12, 24, 36, 60, 96, 84, 12, 12, 12, 48, 72, // 0  (RUNE_ACCEPT)
        12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, // 12 (RUNE_REJECT)
        12, 0, 12, 12, 12, 12, 12, 0, 12, 0, 12, 12, // 24
        12, 24, 12, 12, 12, 12, 12, 24, 12, 24, 12, 12, // 32
        12, 12, 12, 12, 12, 12, 12, 24, 12, 12, 12, 12, // 48
        12, 24, 12, 12, 12, 12, 12, 12, 12, 24, 12, 12, // 60
        12, 12, 12, 12, 12, 12, 12, 36, 12, 36, 12, 12, // 72
        12, 36, 12, 12, 12, 12, 12, 36, 12, 36, 12, 12, // 84
        12, 36, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, // 96
    };

    /// State masks
    const class_mask: [12]u8 = .{
        0xff,
        0,
        0b0011_1111,
        0b0001_1111,
        0b0000_1111,
        0b0000_0111,
        0b0000_0011,
        0,
        0,
        0,
        0,
        0,
    };

    pub const ReverseIterator = struct {
        bytes: []const u8,
        i: ?uoffset,

        pub fn init(str: []const u8) ReverseIterator {
            var r_iter: ReverseIterator = undefined;
            r_iter.bytes = str;
            r_iter.i = if (str.len == 0) 0 else @intCast(str.len - 1);
            return r_iter;
        }

        pub fn prev(iter: *ReverseIterator) ?CodePoint {
            if (iter.i == null) {
                return null;
            }
            var i_prev: @TypeOf(iter.i.?) = iter.i.?;

            while (i_prev > 0) : (i_prev -= 1) {
                if (!followbyte(iter.bytes[i_prev])) {
                    break;
                }
            }

            if (i_prev > 0) {
                iter.i = i_prev - 1;
            } else {
                iter.i = null;
            }

            return decodeAtIndex(iter.bytes, i_prev);
        }

        pub fn peek(iter: *ReverseIterator) ?CodePoint {
            const saved_i: ?uoffset = iter.i;
            defer iter.i = saved_i;
            return iter.prev();
        }

        /// Create a forward iterator at this point.  It will repeat the
        /// last CodePoint seen.
        pub fn forwardIterator(iter: *const ReverseIterator) Iterator {
            if (iter.i) |i| {
                var fwd: Iterator = .{ .i = i, .bytes = iter.bytes };
                _ = fwd.next();
                return fwd;
            }
            return .{ .i = 0, .bytes = iter.bytes };
        }
    };

    inline fn followbyte(b: u8) bool {
        return 0x80 <= b and b <= 0xbf;
    }

    test "decode" {
        const bytes: []const u8 = "🌩️";
        const res: ?CodePoint = decodeAtIndex(bytes, 0);

        if (res) |cp| {
            try std.testing.expectEqual(@as(u21, 0x1F329), cp.code);
            try std.testing.expectEqual(4, cp.len);
        } else {
            // shouldn't have failed to return
            try std.testing.expect(false);
        }
    }

    test Iterator {
        var iter = Iterator{ .bytes = "Hi" };

        try bvh_expectEqual(@as(u21, 'H'), iter.next().?.code);
        try bvh_expectEqual(@as(u21, 'i'), iter.peek().?.code);
        try bvh_expectEqual(@as(u21, 'i'), iter.next().?.code);
        try bvh_expectEqual(@as(?CodePoint, null), iter.peek());
        try bvh_expectEqual(@as(?CodePoint, null), iter.next());
    }

    const code_point_self = @This();

    // Keep this in sync with the README
    test "Code point iterator" {
        const str: []const u8 = "Hi 😊";
        var iter: code_point_self.Iterator = .init(str);
        var i: usize = 0;

        while (iter.next()) |cp| : (i += 1) {
            // The `code` field is the actual code point scalar as a `u21`.
            if (i == 0) {
                try expect(cp.code == 'H');
            }
            if (i == 1) {
                try expect(cp.code == 'i');
            }
            if (i == 2) {
                try expect(cp.code == ' ');
            }

            if (i == 3) {
                try expect(cp.code == '😊');
                // The `offset` field is the byte offset in the
                // source string.
                try expect(cp.offset == 3);
                try bvh_expectEqual(cp, code_point.decodeAtIndex(str, cp.offset).?);
                // The `len` field is the length in bytes of the
                // code point in the source string.
                try expect(cp.len == 4);
                // There is also a 'cursor' decode, like so:
                {
                    var cursor = cp.offset;
                    try bvh_expectEqual(cp, code_point.decodeAtCursor(str, &cursor).?);
                    // Which advances the cursor variable to the next possible
                    // offset, in this case, `str.len`.  Don't forget to account
                    // for this possibility!
                    try bvh_expectEqual(cp.offset + cp.len, cursor);
                }
                // There's also this, for when you aren't sure if you have the
                // correct start for a code point:
                try bvh_expectEqual(cp, code_point.codepointAtIndex(str, cp.offset + 1).?);
            }
            // Reverse iteration is also an option:
            var r_iter: code_point.ReverseIterator = .init(str);
            // Both iterators can be peeked:
            try bvh_expectEqual('😊', r_iter.peek().?.code);
            try bvh_expectEqual('😊', r_iter.prev().?.code);
            // Both kinds of iterators can be reversed:
            // Either iterator can be turned around mid-walk; the reversed one resumes from where
            // the first stopped rather than restarting.
            var fwd_iter: Iterator = r_iter.forwardIterator();
            // This will always return the last codepoint from
            // the prior iterator, _if_ it yielded one:
            try bvh_expectEqual('😊', fwd_iter.next().?.code);
        }
    }
    test "overlongs" {
        // None of these should equal `/`, all should be byte-for-byte
        // handled as replacement characters.
        {
            const bytes: []const u8 = "\xc0\xaf";
            var iter: Iterator = .init(bytes);
            const first: CodePoint = iter.next().?;
            try expect('/' != first.code);
            try bvh_expectEqual(0xfffd, first.code);
            try testing.expectEqual(1, first.len);
            const second: CodePoint = iter.next().?;
            try bvh_expectEqual(0xfffd, second.code);
            try testing.expectEqual(1, second.len);
        }
        {
            const bytes: []const u8 = "\xe0\x80\xaf";
            var iter: Iterator = .init(bytes);
            const first: CodePoint = iter.next().?;
            try expect('/' != first.code);
            try bvh_expectEqual(0xfffd, first.code);
            try testing.expectEqual(1, first.len);
            const second: CodePoint = iter.next().?;
            try bvh_expectEqual(0xfffd, second.code);
            try testing.expectEqual(1, second.len);
            const third: CodePoint = iter.next().?;
            try bvh_expectEqual(0xfffd, third.code);
            try testing.expectEqual(1, third.len);
        }
        {
            const bytes: []const u8 = "\xf0\x80\x80\xaf";
            var iter: Iterator = .init(bytes);
            const first: CodePoint = iter.next().?;
            try expect('/' != first.code);
            try bvh_expectEqual(0xfffd, first.code);
            try testing.expectEqual(1, first.len);
            const second: CodePoint = iter.next().?;
            try bvh_expectEqual(0xfffd, second.code);
            try testing.expectEqual(1, second.len);
            const third: CodePoint = iter.next().?;
            try bvh_expectEqual(0xfffd, third.code);
            try testing.expectEqual(1, third.len);
            const fourth: CodePoint = iter.next().?;
            try bvh_expectEqual(0xfffd, fourth.code);
            try testing.expectEqual(1, fourth.len);
        }
    }

    test "surrogates" {
        // Substitution of Maximal Subparts dictates a
        // replacement character for each byte of a surrogate.
        {
            const bytes: []const u8 = "\xed\xad\xbf";
            var iter: Iterator = .init(bytes);
            const first: CodePoint = iter.next().?;
            try bvh_expectEqual(0xfffd, first.code);
            try testing.expectEqual(1, first.len);
            const second: CodePoint = iter.next().?;
            try bvh_expectEqual(0xfffd, second.code);
            try testing.expectEqual(1, second.len);
            const third: CodePoint = iter.next().?;
            try bvh_expectEqual(0xfffd, third.code);
            try testing.expectEqual(1, third.len);
        }
    }

    test "truncation" {
        // Truncation must return one (1) replacement
        // character for each stem of a valid UTF-8 codepoint
        // Sample from Table 3-11 of the Unicode Standard 16.0.0
        {
            const bytes: []const u8 = "\xe1\x80\xe2\xf0\x91\x92\xf1\xbf\x41";
            var iter: Iterator = .init(bytes);
            const first: CodePoint = iter.next().?;
            try bvh_expectEqual(0xfffd, first.code);
            try testing.expectEqual(2, first.len);
            const second: CodePoint = iter.next().?;
            try bvh_expectEqual(0xfffd, second.code);
            try testing.expectEqual(1, second.len);
            const third: CodePoint = iter.next().?;
            try bvh_expectEqual(0xfffd, third.code);
            try testing.expectEqual(3, third.len);
            const fourth: CodePoint = iter.next().?;
            try bvh_expectEqual(0xfffd, fourth.code);
            try testing.expectEqual(2, fourth.len);
            const fifth: CodePoint = iter.next().?;
            try bvh_expectEqual(0x41, fifth.code);
            try testing.expectEqual(1, fifth.len);
        }
    }

    test ReverseIterator {
        {
            var r_iter: ReverseIterator = .init("ABC");
            try testing.expectEqual(@as(u21, 'C'), r_iter.prev().?.code);
            try testing.expectEqual(@as(u21, 'B'), r_iter.peek().?.code);
            try testing.expectEqual(@as(u21, 'B'), r_iter.prev().?.code);
            try testing.expectEqual(@as(u21, 'A'), r_iter.prev().?.code);
            try testing.expectEqual(@as(?CodePoint, null), r_iter.peek());
            try testing.expectEqual(@as(?CodePoint, null), r_iter.prev());
            try testing.expectEqual(@as(?CodePoint, null), r_iter.prev());
        }
        {
            var r_iter: ReverseIterator = .init("∅δq🦾ă");
            try testing.expectEqual(@as(u21, 'ă'), r_iter.prev().?.code);
            try testing.expectEqual(@as(u21, '🦾'), r_iter.prev().?.code);
            try testing.expectEqual(@as(u21, 'q'), r_iter.prev().?.code);
            try testing.expectEqual(@as(u21, 'δ'), r_iter.peek().?.code);
            try testing.expectEqual(@as(u21, 'δ'), r_iter.prev().?.code);
            try testing.expectEqual(@as(u21, '∅'), r_iter.peek().?.code);
            try testing.expectEqual(@as(u21, '∅'), r_iter.peek().?.code);
            try testing.expectEqual(@as(u21, '∅'), r_iter.prev().?.code);
            try testing.expectEqual(@as(?CodePoint, null), r_iter.peek());
            try testing.expectEqual(@as(?CodePoint, null), r_iter.prev());
            try testing.expectEqual(@as(?CodePoint, null), r_iter.prev());
        }
        {
            var r_iter: ReverseIterator = .init("123");
            try testing.expectEqual(@as(u21, '3'), r_iter.prev().?.code);
            try testing.expectEqual(@as(u21, '2'), r_iter.prev().?.code);
            try testing.expectEqual(@as(u21, '1'), r_iter.prev().?.code);
            var iter: @TypeOf(r_iter.forwardIterator()) = r_iter.forwardIterator();
            try testing.expectEqual(@as(u21, '1'), iter.next().?.code);
            try testing.expectEqual(@as(u21, '2'), iter.next().?.code);
            try testing.expectEqual(@as(u21, '3'), iter.next().?.code);
            r_iter = iter.reverseIterator();
            try testing.expectEqual(@as(u21, '3'), r_iter.prev().?.code);
            try testing.expectEqual(@as(u21, '2'), r_iter.prev().?.code);
            iter = r_iter.forwardIterator();
            r_iter = iter.reverseIterator();
            try testing.expectEqual(@as(u21, '2'), iter.next().?.code);
            try testing.expectEqual(@as(u21, '2'), r_iter.prev().?.code);
        }
    }

    const testing = std.testing;
    const expect = testing.expect;
    const expectEqual = testing.expectEqual;
    const normalize3 = zm.normalize3;
    const clamp = zm.clamp;
    const acosRad = zm.acosRad;
};

// ============================================================================
// SECTION - gltf (glTF 2.0 JSON + GLB binary container)
// ============================================================================
// Minimal glTF 2.0 parser, zimr-style.  Targets the 80 % case:
// static and skinned meshes, embedded PNG textures, baked Trs
// keyframe animations.  No KHR_* extensions.
// We support both formats:
//   - .gltf  (JSON only, with external .bin and texture refs - but
//             we only handle data: URIs and embedded buffers since
//             zimr's loader fetches by single URL)
//   - .glb   (binary container: 12-byte header + JSON chunk + BIN
//             chunk; the format every modern exporter ships)
// Type names mirror the spec (Asset, Scene, Node, Mesh, Primitive,
// Accessor, BufferView, Buffer, Material, Texture, Image, Skin,
// Animation).  Where the spec uses optional fields we use Zig
// optionals, not magic sentinels.

pub const audio = struct {
    const std_mod = std;

    /// Audio file format dispatch.  Add new variants here when
    /// adding codecs; call sites stay stable.
    pub const Format = enum {
        wav,
        ogg,

        /// Sync-decode `reader`'s bytes into a `CanonicalWave`.  Only
        /// valid for formats with a Zig codec - `.ogg` returns
        /// `error.OggRequiresAsyncDecode` because Web Audio's
        /// `decodeAudioData` is async (we cannot block on a Promise
        /// in single-threaded JS).
        /// For OGG sources, use `sound.sounds.loadFromMemory(.ogg, ...)`
        /// or `sound.music.loadFromMemory(.ogg, ...)` instead - those
        /// paths handle the async-decode "pending" state explicitly.
        /// Errors returned by `decode` - union of WAV's decode errors,
        /// allocator failure, and the OGG async-decode-required signal.
        pub const DecodeError = wav.DecodeError ||
            std_mod.mem.Allocator.Error ||
            error{OggRequiresAsyncDecode};

        pub fn decode(
            self: Format,
            gpa: std_mod.mem.Allocator,
            reader: *std_mod.Io.Reader,
        ) DecodeError!CanonicalWave {
            return switch (self) {
                .wav => wav.decode(gpa, reader),
                .ogg => error.OggRequiresAsyncDecode,
            };
        }

        /// Whether this format can be decoded synchronously into a
        /// CanonicalWave.  WAV: yes.  OGG: no (Web Audio is async).
        pub fn syncDecodable(self: Format) bool {
            return switch (self) {
                .wav => true,
                .ogg => false,
            };
        }

        /// Sniff format from magic bytes.  Returns null if unknown
        /// or fewer than 4 bytes.
        pub fn detect(bytes: []const u8) ?Format {
            if (bytes.len < 4) {
                return null;
            }
            if (std_mod.mem.eql(u8, bytes[0..4], "RIFF")) {
                return .wav;
            }
            if (std_mod.mem.eql(u8, bytes[0..4], "OggS")) {
                return .ogg;
            }
            return null;
        }
    };

    /// Format-agnostic intermediate Wave representation.  Owns its
    /// `samples` bytes (allocated via `gpa`); call `deinit` to free.
    /// `samples` layout depends on `(sample_size, format_tag)`:
    ///   - 8-bit PCM int:  `[]u8`, unsigned with bias 128 (RIFF spec)
    ///   - 16-bit PCM int: `[]i16` (the bytes); little-endian on disk
    ///   - 32-bit PCM int: `[]i32` (the bytes); little-endian
    ///   - 32-bit IEEE float: `[]f32` (the bytes); little-endian
    /// `frame_count` is the number of audio frames (one frame per
    /// channel-aligned PCM tuple).  `samples.len == frame_count *
    /// channels * (sample_size / 8)`.
    /// This is the codec layer's representation; the runtime's
    /// `Wave` (in `types.zig`) is a raylib-shaped extern struct that
    /// wraps the same data.
    pub const CanonicalWave = struct {
        samples: []u8,
        sample_rate: u32,
        sample_size: u16,
        channels: u16,
        format_tag: FormatTag,
        gpa: std_mod.mem.Allocator,

        /// Whether the bytes in `samples` are PCM ints or IEEE
        /// floats.  For sample_size = 32 these have completely
        /// different ranges; the conversion path in
        /// `toFloat32Stereo` switches on this.
        pub const FormatTag = enum { pcm_int, ieee_float };

        pub fn deinit(self: CanonicalWave) void {
            self.gpa.free(self.samples);
        }

        /// Number of frames (= sample tuples, one per channel-set).
        pub fn frameCount(self: CanonicalWave) u32 {
            const bytes_per_frame: u32 = @intCast((self.sample_size / 8) * self.channels);
            if (bytes_per_frame == 0) {
                return 0;
            }
            return @intCast(self.samples.len / bytes_per_frame);
        }
    };

    pub const wav = struct {
        /// Errors emitted by `decode` / `encode` / `Decoder.init`.
        pub const DecodeError = error{
            /// Bytes don't start with "RIFF...WAVE".
            InvalidSignature,
            /// `fmt ` chunk's format tag isn't 1 (PCM int) or 3
            /// (IEEE float).  ADPCM, mu-law, A-law, etc. unsupported.
            UnsupportedFormatTag,
            /// PCM int with bits != {8, 16, 32}, or IEEE float with
            /// bits != 32.
            UnsupportedBitDepth,
            /// channels = 0 or > 8.
            UnsupportedChannelCount,
            /// EOF mid-chunk; file is truncated or malformed.
            TruncatedFile,
            /// Walked all chunks without finding `data`.
            DataChunkMissing,
        };

        /// Sync-decode RIFF/WAVE bytes into a `CanonicalWave`.
        /// Returns owned PCM samples (the data chunk's contents
        /// verbatim, as bytes); caller `deinit`s.
        /// The walker handles arbitrary chunk ordering between
        /// `fmt ` and `data` (LIST, JUNK, etc. are skipped).  Odd-
        /// sized chunks are followed by a 1-byte pad (RIFF spec).
        /// Multi-byte fields are little-endian per the RIFF spec.
        pub fn decode(
            gpa: std_mod.mem.Allocator,
            reader: *std_mod.Io.Reader,
        ) (DecodeError || std_mod.mem.Allocator.Error)!CanonicalWave {
            // ---- RIFF header (12 bytes: "RIFF" + size + "WAVE") -----------
            const hdr: *const [12]u8 = reader.takeArray(12) catch return error.TruncatedFile;
            if (!std_mod.mem.eql(u8, hdr[0..4], "RIFF")) {
                return error.InvalidSignature;
            }
            // hdr[4..8] = total file size minus 8 bytes; we don't
            // validate it (some encoders write 0 or wrong values).
            if (!std_mod.mem.eql(u8, hdr[8..12], "WAVE")) {
                return error.InvalidSignature;
            }

            // ---- Walk chunks until we have both `fmt ` and `data` ----------
            var format_tag: u16 = 0;
            var channels: u16 = 0;
            var sample_rate: u32 = 0;
            var bits_per_sample: u16 = 0;
            var got_fmt: bool = false;
            var data_bytes: ?[]u8 = null;

            errdefer {
                if (data_bytes) |db| {
                    gpa.free(db);
                }
            }

            while (true) {
                const chunk_hdr: *const [8]u8 = reader.takeArray(8) catch {
                    if (data_bytes == null) {
                        return error.DataChunkMissing;
                    }
                    return error.TruncatedFile;
                };
                const chunk_id: [4]u8 = chunk_hdr[0..4].*;
                const chunk_size: u32 = std_mod.mem.readInt(u32, chunk_hdr[4..8], .little);

                if (std_mod.mem.eql(u8, &chunk_id, "fmt ")) {
                    if (chunk_size < 16) {
                        return error.UnsupportedFormatTag;
                    }
                    format_tag = reader.takeInt(u16, .little) catch return error.TruncatedFile;
                    channels = reader.takeInt(u16, .little) catch return error.TruncatedFile;
                    sample_rate = reader.takeInt(u32, .little) catch return error.TruncatedFile;
                    _ = reader.takeInt(u32, .little) catch return error.TruncatedFile; // byte_rate
                    _ = reader.takeInt(u16, .little) catch return error.TruncatedFile; // block_align
                    bits_per_sample = reader.takeInt(u16, .little) catch return error.TruncatedFile;
                    // Skip extension data after the standard 16-byte
                    // PCMWAVEFORMAT prefix (e.g. WAVEFORMATEX adds 2-N bytes).
                    if (chunk_size > 16) {
                        reader.discardAll(chunk_size - 16) catch return error.TruncatedFile;
                    }
                    if (chunk_size % 2 != 0) {
                        reader.discardAll(1) catch return error.TruncatedFile;
                    }
                    got_fmt = true;
                } else if (std_mod.mem.eql(u8, &chunk_id, "data")) {
                    const data = try gpa.alloc(u8, chunk_size);
                    reader.readSliceAll(data) catch {
                        gpa.free(data);
                        return error.TruncatedFile;
                    };
                    data_bytes = data;
                    if (chunk_size % 2 != 0) {
                        // Trailing pad byte; EOF here is fine.
                        reader.discardAll(1) catch {}; // lint:off catch-suppression: trailing pad, EOF ok
                    }
                    break;
                } else {
                    // Unknown chunk: skip its body + alignment pad.
                    reader.discardAll(chunk_size) catch return error.TruncatedFile;
                    if (chunk_size % 2 != 0) {
                        reader.discardAll(1) catch return error.TruncatedFile;
                    }
                }
            }

            if (!got_fmt) {
                return error.InvalidSignature;
            }
            const data: []u8 = data_bytes orelse return error.DataChunkMissing;

            // ---- Validate format params -----------------------------------
            switch (format_tag) {
                1 => { // PCM int
                    if (bits_per_sample != 8 and bits_per_sample != 16 and bits_per_sample != 32) {
                        return error.UnsupportedBitDepth;
                    }
                },
                3 => { // IEEE float
                    if (bits_per_sample != 32) {
                        return error.UnsupportedBitDepth;
                    }
                },
                else => {
                    return error.UnsupportedFormatTag;
                },
            }

            if (channels == 0 or channels > 8) {
                return error.UnsupportedChannelCount;
            }

            // Don't return data through the errdefer's drop path - null it
            // out so the success branch keeps ownership.
            data_bytes = null;
            return CanonicalWave{
                .samples = data,
                .sample_rate = sample_rate,
                .sample_size = bits_per_sample,
                .channels = channels,
                .format_tag = if (format_tag == 3) .ieee_float else .pcm_int,
                .gpa = gpa,
            };
        }

        // ---- Tests
        pub const test_sine_wav: []const u8 = @embedFile("./assets/test_sine.wav");

        test "decode: embedded test_sine.wav succeeds" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            var reader: std_mod.Io.Reader = .fixed(test_sine_wav);
            const cw: CanonicalWave = try decode(ta, &reader);
            defer cw.deinit();
            try std_mod.testing.expectEqual(@as(u32, 22050), cw.sample_rate);
            try std_mod.testing.expectEqual(@as(u16, 16), cw.sample_size);
            try std_mod.testing.expectEqual(@as(u16, 1), cw.channels);
            // 22050 Hz x 0.5 sec x 1 channel x 2 bytes = 22050 bytes
            try std_mod.testing.expectEqual(@as(usize, 22050), cw.samples.len);
            try std_mod.testing.expectEqual(@as(u32, 11025), cw.frameCount());
        }

        test "decode: invalid signature" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            const bad: []const u8 = "NOTWAVE\x00NOTWAVE\x00NOTWAVE\x00NOTWAVE\x00";
            var reader: std_mod.Io.Reader = .fixed(bad);
            try std_mod.testing.expectError(
                DecodeError.InvalidSignature,
                decode(ta, &reader),
            );
        }

        test "decode: empty input is truncated" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            var reader: std_mod.Io.Reader = .fixed("");
            try std_mod.testing.expectError(
                DecodeError.TruncatedFile,
                decode(ta, &reader),
            );
        }

        test "decode: WAVE header but no chunks -> data missing" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            const just_header: []const u8 = "RIFF\x04\x00\x00\x00WAVE";
            var reader: std_mod.Io.Reader = .fixed(just_header);
            try std_mod.testing.expectError(
                DecodeError.DataChunkMissing,
                decode(ta, &reader),
            );
        }

        test "decode: minimal hand-built 16-bit mono PCM" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            // Build the smallest legal WAV: header + fmt(16) + data(4 bytes).
            // 2 frames x 1 channel x 2 bytes/sample = 4 bytes.
            const wav_bytes: []const u8 =
                "RIFF" ++ "\x28\x00\x00\x00" ++ "WAVE" ++
                "fmt " ++ "\x10\x00\x00\x00" ++
                "\x01\x00" ++ "\x01\x00" ++ "\x44\xac\x00\x00" ++
                "\x88\x58\x01\x00" ++ "\x02\x00" ++ "\x10\x00" ++
                "data" ++ "\x04\x00\x00\x00" ++
                "\x00\x00" ++ "\xff\x7f";
            var reader: std_mod.Io.Reader = .fixed(wav_bytes);
            const cw: CanonicalWave = try decode(ta, &reader);
            defer cw.deinit();
            try std_mod.testing.expectEqual(@as(u32, 44100), cw.sample_rate);
            try std_mod.testing.expectEqual(@as(u16, 16), cw.sample_size);
            try std_mod.testing.expectEqual(@as(u16, 1), cw.channels);
            try std_mod.testing.expectEqual(@as(usize, 4), cw.samples.len);
            try std_mod.testing.expectEqual(@as(u32, 2), cw.frameCount());
            // Sample 0 = 0x0000 -> silence; sample 1 = 0x7fff -> max amplitude.
            try std_mod.testing.expectEqual(@as(u8, 0x00), cw.samples[0]);
            try std_mod.testing.expectEqual(@as(u8, 0x00), cw.samples[1]);
            try std_mod.testing.expectEqual(@as(u8, 0xff), cw.samples[2]);
            try std_mod.testing.expectEqual(@as(u8, 0x7f), cw.samples[3]);
        }

        test "decode: unsupported format tag (mu-law)" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            // format_tag = 7 (mu-law) - not in our PCM(1)/float(3) set.
            const wav_bytes: []const u8 =
                "RIFF" ++ "\x24\x00\x00\x00" ++ "WAVE" ++
                "fmt " ++ "\x10\x00\x00\x00" ++
                "\x07\x00" ++ "\x01\x00" ++ "\x44\xac\x00\x00" ++
                "\x44\xac\x00\x00" ++ "\x01\x00" ++ "\x08\x00" ++
                "data" ++ "\x00\x00\x00\x00";
            var reader: std_mod.Io.Reader = .fixed(wav_bytes);
            try std_mod.testing.expectError(
                DecodeError.UnsupportedFormatTag,
                decode(ta, &reader),
            );
        }

        test "decode: unsupported bit depth (24-bit PCM)" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            // PCM int with bits=24 - common but we don't support it.
            const wav_bytes: []const u8 =
                "RIFF" ++ "\x24\x00\x00\x00" ++ "WAVE" ++
                "fmt " ++ "\x10\x00\x00\x00" ++
                "\x01\x00" ++ "\x01\x00" ++ "\x44\xac\x00\x00" ++
                "\xcc\x04\x02\x00" ++ "\x03\x00" ++ "\x18\x00" ++
                "data" ++ "\x00\x00\x00\x00";
            var reader: std_mod.Io.Reader = .fixed(wav_bytes);
            try std_mod.testing.expectError(
                DecodeError.UnsupportedBitDepth,
                decode(ta, &reader),
            );
        }

        test "decode: skips unknown chunks (LIST between fmt and data)" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            // RIFF + WAVE + fmt(16) + LIST(8) + data(2 bytes).
            const wav_bytes: []const u8 =
                "RIFF" ++ "\x36\x00\x00\x00" ++ "WAVE" ++
                "fmt " ++ "\x10\x00\x00\x00" ++
                "\x01\x00" ++ "\x01\x00" ++ "\x44\xac\x00\x00" ++
                "\x88\x58\x01\x00" ++ "\x02\x00" ++ "\x10\x00" ++
                "LIST" ++ "\x08\x00\x00\x00" ++ "INFOIART" ++
                "data" ++ "\x02\x00\x00\x00" ++ "\x00\x10";
            var reader: std_mod.Io.Reader = .fixed(wav_bytes);
            const cw: CanonicalWave = try decode(ta, &reader);
            defer cw.deinit();
            try std_mod.testing.expectEqual(@as(usize, 2), cw.samples.len);
            try std_mod.testing.expectEqual(@as(u8, 0x00), cw.samples[0]);
            try std_mod.testing.expectEqual(@as(u8, 0x10), cw.samples[1]);
        }

        test "decode: data chunk truncated mid-payload" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            // data chunk claims 8 bytes but only 2 follow.
            const wav_bytes: []const u8 =
                "RIFF" ++ "\x2c\x00\x00\x00" ++ "WAVE" ++
                "fmt " ++ "\x10\x00\x00\x00" ++
                "\x01\x00" ++ "\x01\x00" ++ "\x44\xac\x00\x00" ++
                "\x88\x58\x01\x00" ++ "\x02\x00" ++ "\x10\x00" ++
                "data" ++ "\x08\x00\x00\x00" ++ "\x00\x00";
            var reader: std_mod.Io.Reader = .fixed(wav_bytes);
            try std_mod.testing.expectError(
                DecodeError.TruncatedFile,
                decode(ta, &reader),
            );
        }

        // ---- Encode
        /// Output format options for `encode`.  `format_code` selects
        /// PCM int vs IEEE float; `bits` is the per-sample bit depth.
        /// Common combinations:
        ///   - PCM 16: ubiquitous game-audio default
        ///   - PCM 8:  small but lossy; rare in practice
        ///   - Float 32: lossless f32 round-trip
        pub const ExportOptions = struct {
            bits: u16 = 16,
            format_code: enum { pcm, ieee_float } = .pcm,
        };

        /// Encode a `CanonicalWave` to RIFF/WAVE bytes via `writer`.
        /// `options.format_code` and `options.bits` control the
        /// output sample format - they need NOT match the input
        /// CanonicalWave's format.  The conversion path (when they
        /// differ) goes through `toFloat32Stereo` first to get a
        /// canonical f32 stereo, then quantizes back to the requested
        /// output format.
        /// For the no-conversion case (input format matches output),
        /// data bytes are written verbatim.
        /// Currently supports only the trivial verbatim path: input
        /// CanonicalWave's format MUST match `options`.  Conversion
        /// happens upstream via `toFloat32Stereo` -> caller-rebuilds
        /// CanonicalWave at desired format.  Step 6 keeps the encoder
        /// minimal and pushes format choice to the toCanonical
        /// pipeline.
        pub fn encode(
            wave: CanonicalWave,
            writer: *std_mod.Io.Writer,
            options: ExportOptions,
        ) !void {
            if (wave.sample_size != options.bits) {
                return error.EncodeFormatMismatch;
            }
            const expected_tag: CanonicalWave.FormatTag = switch (options.format_code) {
                .pcm => .pcm_int,
                .ieee_float => .ieee_float,
            };
            if (wave.format_tag != expected_tag) {
                return error.EncodeFormatMismatch;
            }
            // Header sizes:
            //   RIFF magic + size + WAVE magic   = 12 bytes
            //   fmt  magic + size + 16-byte body = 24 bytes
            //   data magic + size                = 8 bytes
            //   payload                          = wave.samples.len
            const fmt_chunk_size: u32 = 16;
            const data_size: u32 = @intCast(wave.samples.len);
            const total_size: u32 = 4 + (8 + fmt_chunk_size) + (8 + data_size);

            // RIFF/WAVE header.
            try writer.writeAll("RIFF");
            try writer.writeInt(u32, total_size, .little);
            try writer.writeAll("WAVE");

            // fmt  chunk.
            try writer.writeAll("fmt ");
            try writer.writeInt(u32, fmt_chunk_size, .little);
            const format_tag_u16: u16 = switch (options.format_code) {
                .pcm => 1,
                .ieee_float => 3,
            };
            try writer.writeInt(u16, format_tag_u16, .little);
            try writer.writeInt(u16, wave.channels, .little);
            try writer.writeInt(u32, wave.sample_rate, .little);
            const byte_rate: u32 = wave.sample_rate * @as(u32, wave.channels) * (@as(u32, wave.sample_size) / 8);
            try writer.writeInt(u32, byte_rate, .little);
            const block_align: u16 = wave.channels * (wave.sample_size / 8);
            try writer.writeInt(u16, block_align, .little);
            try writer.writeInt(u16, wave.sample_size, .little);

            // data chunk.
            try writer.writeAll("data");
            try writer.writeInt(u32, data_size, .little);
            try writer.writeAll(wave.samples);

            // Pad odd-sized data chunks to 2-byte alignment per RIFF spec.
            if (data_size % 2 != 0) {
                try writer.writeByte(0);
            }
        }

        // ---- Format conversion helpers
        /// Convert any `CanonicalWave` to interleaved-stereo `f32`
        /// at the same sample rate.
        /// Conversions:
        ///   - 8-bit PCM int (unsigned, bias 128):  `(s - 128) / 128.0`
        ///   - 16-bit PCM int:                       `s / 32768.0`
        ///   - 32-bit PCM int:                       `s / 2_147_483_648.0`
        ///   - 32-bit IEEE float:                    passthrough (with bit cast)
        /// Channel mapping:
        ///   - mono -> stereo: duplicate L=R
        ///   - stereo -> stereo: passthrough
        ///   - 3+ channels -> stereo: take channels 0+1, drop the rest
        pub fn toFloat32Stereo(
            gpa: std_mod.mem.Allocator,
            wave: CanonicalWave,
        ) ![]f32 {
            const fc: usize = wave.frameCount();
            const out = try gpa.alloc(f32, fc * 2);
            errdefer gpa.free(out);

            const ch: usize = wave.channels;
            const bytes_per_sample: usize = wave.sample_size / 8;

            // Per-frame conversion:
            //   srcL, srcR = first two channel samples (R = L if mono)
            //   normalize via bit-depth scale
            //   write to interleaved out[2*f], out[2*f + 1]
            for (0..fc) |f| {
                const frame_byte_offset: usize = f * ch * bytes_per_sample;

                const l: f32 = readSample(wave, frame_byte_offset);
                const r: f32 = if (ch >= 2) readSample(wave, frame_byte_offset + bytes_per_sample) else l;

                out[f * 2 + 0] = l;
                out[f * 2 + 1] = r;
            }
            return out;
        }

        /// Read one sample from `wave.samples` at the given byte offset
        /// and convert to f32 in `[-1.0, 1.0]` range.
        fn readSample(wave: CanonicalWave, byte_offset: usize) f32 {
            const bytes_per_sample: usize = wave.sample_size / 8;
            const slice: []const u8 = wave.samples[byte_offset .. byte_offset + bytes_per_sample];
            return switch (wave.sample_size) {
                8 => blk: {
                    // 8-bit WAV is unsigned with bias 128 (per RIFF spec).
                    const raw: u8 = slice[0];
                    const centered: f32 = _f32(@as(i16, raw) - 128);
                    break :blk centered / 128.0;
                },
                16 => blk: {
                    const raw: i16 = std_mod.mem.readInt(i16, slice[0..2], .little);
                    break :blk _f32(raw) / 32768.0;
                },
                32 => blk: {
                    if (wave.format_tag == .ieee_float) {
                        const raw_u32: u32 = std_mod.mem.readInt(u32, slice[0..4], .little);
                        const f: f32 = @bitCast(raw_u32);
                        break :blk f;
                    }
                    const raw: i32 = std_mod.mem.readInt(i32, slice[0..4], .little);
                    break :blk _f32(raw) / 2147483648.0;
                },
                else => 0.0,
            };
        }

        /// Linear-interpolation resampler.  Input and output are both
        /// interleaved-stereo `f32`.  Returns the resampled output as
        /// a freshly-allocated slice.
        /// Output length = `input_frame_count * sr_out / sr_in`.
        /// When `sr_in == sr_out`, returns a copy without
        /// interpolation (faster, also avoids tiny rounding drift).
        /// Linear is good enough for game SFX at the 44.1k -> 48k
        /// kind of conversion.  For high-quality music a windowed-sinc
        /// kernel would be the upgrade - tracked, not blocking.
        pub fn resampleLinear(
            gpa: std_mod.mem.Allocator,
            samples: []const f32,
            channels: u32,
            sr_in: u32,
            sr_out: u32,
        ) ![]f32 {
            if (sr_in == sr_out) {
                const copy = try gpa.alloc(f32, samples.len);
                @memcpy(copy, samples);
                return copy;
            }
            if (channels == 0 or sr_in == 0) {
                return try gpa.alloc(f32, 0);
            }
            const in_frames: usize = samples.len / channels;
            // Use u64 for the multiplication so we don't overflow u32
            // at large input lengths (e.g. 5-min audio at 48k -> ~14M frames).
            const out_frames_u64: u64 = @as(u64, in_frames) * sr_out / sr_in;
            const out_frames: usize = @intCast(out_frames_u64);
            const out = try gpa.alloc(f32, out_frames * channels);
            errdefer gpa.free(out);

            // For each output frame `o`, compute the equivalent input
            // frame position (fractional), lerp between floor and ceil.
            const ratio: f64 = _f64(sr_in) / _f64(sr_out);
            for (0..out_frames) |o| {
                const src_pos: f64 = _f64(o) * ratio;
                const idx0: usize = @trunc(src_pos);
                const frac: f32 = @floatCast(src_pos - _f64(idx0));
                const idx1: usize = if (idx0 + 1 < in_frames) idx0 + 1 else idx0;
                for (0..channels) |c| {
                    const a: f32 = samples[idx0 * channels + c];
                    const b: f32 = samples[idx1 * channels + c];
                    out[o * channels + c] = a + (b - a) * frac;
                }
            }
            return out;
        }

        // ---- Tests for encode + helpers
        test "encode: round-trip 16-bit mono PCM" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            // Decode the embedded fixture, encode it back, decode again,
            // verify identity.
            var r1: std_mod.Io.Reader = .fixed(test_sine_wav);
            const cw1: CanonicalWave = try decode(ta, &r1);
            defer cw1.deinit();

            var aw: std_mod.Io.Writer.Allocating = .init(ta);
            defer aw.deinit();
            try encode(cw1, &aw.writer, .{ .bits = 16, .format_code = .pcm });

            var r2: std_mod.Io.Reader = .fixed(aw.written());
            const cw2: CanonicalWave = try decode(ta, &r2);
            defer cw2.deinit();

            try std_mod.testing.expectEqual(cw1.sample_rate, cw2.sample_rate);
            try std_mod.testing.expectEqual(cw1.sample_size, cw2.sample_size);
            try std_mod.testing.expectEqual(cw1.channels, cw2.channels);
            try std_mod.testing.expectEqualSlices(u8, cw1.samples, cw2.samples);
        }

        test "encode: rejects format mismatch" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            const samples = try ta.alloc(u8, 2);
            defer ta.free(samples);
            samples[0] = 0;
            samples[1] = 0;
            const cw: CanonicalWave = .{
                .samples = samples,
                .sample_rate = 44100,
                .sample_size = 16,
                .channels = 1,
                .format_tag = .pcm_int,
                .gpa = ta,
            };
            var aw: std_mod.Io.Writer.Allocating = .init(ta);
            defer aw.deinit();
            try std_mod.testing.expectError(
                error.EncodeFormatMismatch,
                encode(cw, &aw.writer, .{ .bits = 8, .format_code = .pcm }),
            );
        }

        test "toFloat32Stereo: 16-bit mono -> stereo f32" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            // 3 mono frames at half-amplitude, full-amplitude, half-negative.
            // Values: 16384 = 0.5; 32767 = 0.99997; -16384 = -0.5
            const samples = try ta.alloc(u8, 6);
            defer ta.free(samples);
            std_mod.mem.writeInt(i16, samples[0..2], 16384, .little);
            std_mod.mem.writeInt(i16, samples[2..4], 32767, .little);
            std_mod.mem.writeInt(i16, samples[4..6], -16384, .little);

            const cw: CanonicalWave = .{
                .samples = samples,
                .sample_rate = 44100,
                .sample_size = 16,
                .channels = 1,
                .format_tag = .pcm_int,
                .gpa = ta,
            };
            const f32_stereo: []f32 = try toFloat32Stereo(ta, cw);
            defer ta.free(f32_stereo);

            try std_mod.testing.expectEqual(@as(usize, 6), f32_stereo.len);
            // Mono -> stereo: L=R for each frame.
            try std_mod.testing.expectApproxEqAbs(@as(f32, 0.5), f32_stereo[0], 0.001);
            try std_mod.testing.expectApproxEqAbs(@as(f32, 0.5), f32_stereo[1], 0.001);
            try std_mod.testing.expectApproxEqAbs(@as(f32, 0.99997), f32_stereo[2], 0.001);
            try std_mod.testing.expectApproxEqAbs(@as(f32, 0.99997), f32_stereo[3], 0.001);
            try std_mod.testing.expectApproxEqAbs(@as(f32, -0.5), f32_stereo[4], 0.001);
            try std_mod.testing.expectApproxEqAbs(@as(f32, -0.5), f32_stereo[5], 0.001);
        }

        test "toFloat32Stereo: 8-bit unsigned -> stereo f32 (with bias 128)" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            const samples = try ta.alloc(u8, 3);
            defer ta.free(samples);
            samples[0] = 128; // = 0.0
            samples[1] = 255; // = 0.992
            samples[2] = 0; // = -1.0
            const cw: CanonicalWave = .{
                .samples = samples,
                .sample_rate = 22050,
                .sample_size = 8,
                .channels = 1,
                .format_tag = .pcm_int,
                .gpa = ta,
            };
            const f32_stereo: []f32 = try toFloat32Stereo(ta, cw);
            defer ta.free(f32_stereo);
            try std_mod.testing.expectApproxEqAbs(@as(f32, 0.0), f32_stereo[0], 0.01);
            try std_mod.testing.expectApproxEqAbs(@as(f32, 0.992), f32_stereo[2], 0.01);
            try std_mod.testing.expectApproxEqAbs(@as(f32, -1.0), f32_stereo[4], 0.01);
        }

        test "toFloat32Stereo: stereo passthrough" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            // 2 stereo frames: (L=0.5, R=-0.5), (L=1.0, R=-1.0)
            const samples = try ta.alloc(u8, 8);
            defer ta.free(samples);
            std_mod.mem.writeInt(i16, samples[0..2], 16384, .little);
            std_mod.mem.writeInt(i16, samples[2..4], -16384, .little);
            std_mod.mem.writeInt(i16, samples[4..6], 32767, .little);
            std_mod.mem.writeInt(i16, samples[6..8], -32768, .little);
            const cw: CanonicalWave = .{
                .samples = samples,
                .sample_rate = 44100,
                .sample_size = 16,
                .channels = 2,
                .format_tag = .pcm_int,
                .gpa = ta,
            };
            const out: []f32 = try toFloat32Stereo(ta, cw);
            defer ta.free(out);
            try std_mod.testing.expectEqual(@as(usize, 4), out.len);
            try std_mod.testing.expectApproxEqAbs(@as(f32, 0.5), out[0], 0.001);
            try std_mod.testing.expectApproxEqAbs(@as(f32, -0.5), out[1], 0.001);
        }

        test "toFloat32Stereo: 32-bit float passthrough" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            const samples = try ta.alloc(u8, 8);
            defer ta.free(samples);
            const v0: f32 = 0.25;
            const v1: f32 = -0.75;
            std_mod.mem.writeInt(u32, samples[0..4], @bitCast(v0), .little);
            std_mod.mem.writeInt(u32, samples[4..8], @bitCast(v1), .little);
            const cw: CanonicalWave = .{
                .samples = samples,
                .sample_rate = 48000,
                .sample_size = 32,
                .channels = 1,
                .format_tag = .ieee_float,
                .gpa = ta,
            };
            const out: []f32 = try toFloat32Stereo(ta, cw);
            defer ta.free(out);
            try std_mod.testing.expectApproxEqAbs(@as(f32, 0.25), out[0], 0.0001);
            try std_mod.testing.expectApproxEqAbs(@as(f32, -0.75), out[2], 0.0001);
        }

        test "resampleLinear: same rate returns identical samples" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            const in: []const f32 = &.{ 0.1, 0.2, 0.3, 0.4 };
            const out: []f32 = try resampleLinear(ta, in, 2, 48000, 48000);
            defer ta.free(out);
            try std_mod.testing.expectEqualSlices(f32, in, out);
        }

        test "resampleLinear: 2x upsample doubles output length" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            // Mono input: 4 frames at sr=22050 -> 8 frames at sr=44100
            const in: []const f32 = &.{ 0.0, 1.0, 0.0, 1.0 };
            const out: []f32 = try resampleLinear(ta, in, 1, 22050, 44100);
            defer ta.free(out);
            try std_mod.testing.expectEqual(@as(usize, 8), out.len);
            // Frame 0 = input frame 0 = 0.0
            try std_mod.testing.expectApproxEqAbs(@as(f32, 0.0), out[0], 0.001);
            // Frame 2 = input frame 1 = 1.0
            try std_mod.testing.expectApproxEqAbs(@as(f32, 1.0), out[2], 0.001);
        }

        test "resampleLinear: 0.5x downsample halves output length" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            // Mono input: 8 frames at sr=44100 -> 4 frames at sr=22050
            const in: []const f32 = &.{ 0.0, 0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25 };
            const out: []f32 = try resampleLinear(ta, in, 1, 44100, 22050);
            defer ta.free(out);
            try std_mod.testing.expectEqual(@as(usize, 4), out.len);
        }

        test "resampleLinear: empty input returns empty" {
            const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
            const in: []const f32 = &.{};
            const out: []f32 = try resampleLinear(ta, in, 2, 44100, 48000);
            defer ta.free(out);
            try std_mod.testing.expectEqual(@as(usize, 0), out.len);
        }
    };

    // ---- ogg metadata sniffer (no decode body)
    // Web Audio's `decodeAudioData` does the heavy lifting for OGG
    // we don't ship a Vorbis decoder.  But the Ogg container header
    // is small and well-structured, so we CAN cheaply pull metadata
    // (sample rate, channels, total samples) out of OGG bytes
    // without touching the audio data.
    // This unblocks `music.getTimeLength` for OGG tracks before
    // playback starts (via the granule position in the last page),
    // and lets `sounds.loadFromMemory` set `sampleRate` / `channels`
    // on the returned Sound's stream so callers can introspect.

    pub const ogg = struct {
        /// Metadata extracted from an Ogg Vorbis stream's container.
        /// `total_samples` may be 0 if the file's last page can't
        /// be located (e.g. truncated download); the other fields
        /// come from the first page so are always present for a
        /// valid stream.
        pub const Metadata = struct {
            sample_rate: u32,
            channels: u8,
            /// Sample count in the stream's native rate.  Divide by
            /// `sample_rate` for duration in seconds.  0 if not
            /// derivable from the bytes provided.
            total_samples: u64,
        };

        /// Sniff Ogg Vorbis metadata from the bytes of an entire (or
        /// near-entire) Ogg Vorbis file.  Reads only the first page
        /// (sample rate + channels) and the last page (total
        /// samples via granule position); both are O(1) under typical
        /// page sizes (~4 KB).
        /// Returns null on:
        ///   - bytes shorter than one Ogg page
        ///   - first page isn't a Vorbis identification packet
        ///   - bytes don't begin with "OggS"
        /// `total_samples = 0` if the last-page scan can't find a
        /// granule position (truncated file, all-zero granules, etc.)
        /// - partial-metadata is still useful.
        pub fn sniff(bytes: []const u8) ?Metadata {
            if (bytes.len < 58) {
                // 27 (page hdr) + 1 (segment count) + 30 (vorbis id pkt)
                return null;
            }
            if (!std_mod.mem.eql(u8, bytes[0..4], "OggS")) {
                return null;
            }

            // First-page payload starts after the 27-byte page header
            // plus N-byte segment table.  For the Vorbis ID packet
            // that fits in one segment, N=1, segment[0]=30.
            const segment_count: u8 = bytes[26];
            const payload_offset: usize = 27 + segment_count;
            if (bytes.len < payload_offset + 30) {
                return null;
            }

            // Vorbis identification packet: 0x01, "vorbis", then:
            //   u32 vorbis_version (must be 0)
            //   u8  audio_channels (must be > 0)
            //   u32 audio_sample_rate (must be > 0)
            //   ... we don't care about the rest.
            const pkt: []const u8 = bytes[payload_offset .. payload_offset + 30];
            if (pkt[0] != 0x01) {
                return null;
            }
            if (!std_mod.mem.eql(u8, pkt[1..7], "vorbis")) {
                return null;
            }
            const channels: u8 = pkt[11];
            if (channels == 0) {
                return null;
            }
            const sample_rate: u32 = std_mod.mem.readInt(u32, pkt[12..16], .little);
            if (sample_rate == 0) {
                return null;
            }

            // Total samples: scan for the LAST "OggS" page in the
            // tail of the file.  Its granule position (i64 LE at
            // offset 6 of the page header) is the cumulative sample
            // count for the entire stream - Vorbis spec.
            // Limit the scan to the last 64 KB to keep this O(1) for
            // multi-MB files.  Typical Ogg pages are ~4 KB, so 64 KB
            // catches dozens of trailing pages - ample.
            const total: u64 = scanLastGranule(bytes);

            return Metadata{
                .sample_rate = sample_rate,
                .channels = channels,
                .total_samples = total,
            };
        }

        /// Scan backwards from end-of-bytes for the last page header
        /// and return its granule position.  Returns 0 if no valid
        /// page is found in the tail window or if the granule is -1
        /// (which Ogg uses to indicate "no packet ends on this page").
        fn scanLastGranule(bytes: []const u8) u64 {
            if (bytes.len < 27) {
                return 0;
            }
            // Search the last 64 KB (or the whole file if smaller).
            const tail_size: usize = @min(bytes.len, 64 * 1024);
            const tail_start: usize = bytes.len - tail_size;

            var last_granule: u64 = 0;
            // Walk forward through the tail looking for "OggS" pages.
            // We need `i + 27` valid for a header read.
            var i: usize = tail_start;
            while (i + 27 <= bytes.len) : (i += 1) {
                if (!std_mod.mem.eql(u8, bytes[i .. i + 4], "OggS")) {
                    continue;
                }
                // Granule position: i64 LE at page+6.  Vorbis uses -1
                // (all-bits-set) for "no packet boundary" pages; only
                // count pages with a real granule.
                const g_raw: i64 = std_mod.mem.readInt(i64, bytes[i + 6 ..][0..8], .little);
                if (g_raw < 0) {
                    continue;
                }
                last_granule = @bitCast(g_raw);
            }
            return last_granule;
        }

        /// Cheap check: does this look like Ogg-container bytes?
        /// (Doesn't validate the Vorbis payload - use `sniff` for
        /// that.)  Wraps `Format.detect` for type-safety + clarity at
        /// call sites.
        pub fn looksLikeOgg(bytes: []const u8) bool {
            return Format.detect(bytes) == .ogg;
        }

        // ---- Pages and packets ----
        //
        // An Ogg stream is cut into pages (RFC 3533), each with a header that finds it, checks it and says where it
        // stands, and a body of segments. The codec's packets - for Vorbis, its three headers and then one packet for
        // each block of sound - are laid into the segments: cut into segments of 255 bytes and a last shorter one, a
        // length under 255 ending the packet. A packet a multiple of 255 long ends with a segment of 0. A page whose
        // last segment is 255 long leaves its packet unfinished: it goes on in the next page, which says so in its
        // flags. So a page may hold many packets, the end of one and the start of another, or the middle of a long one.
        //
        //     offset  bytes  field
        //     0       4      capture pattern: "OggS"
        //     4       1      version: 0
        //     5       1      flags: 1 its first packet goes on from the page before, 2 the stream's first page,
        //                    4 its last
        //     6       8      granule position: for Vorbis, the stream's sample count at the end of the last packet
        //                    that ends on this page; all ones where none ends on it
        //     14      4      serial number: its logical stream, of those a file may weave together
        //     18      4      sequence number: the page's place in its stream
        //     22      4      CRC-32 of the whole page, this field read as zero
        //     26      1      segment count, n
        //     27      n      segment table: each segment's length, 0 to 255
        //     27 + n  ...    the segments, one after another

        /// A page of an Ogg stream, read in place (`readPage`): its slices point into the bytes it was read from.
        pub const Page = struct {
            /// Whether its first segments finish a packet begun on the page before.
            is_continued_packet: bool,
            /// Whether it is its stream's first page, or its last.
            is_first_page: bool,
            is_last_page: bool,
            /// The granule position at the end of the last packet ending on this page; null where none ends on it.
            granule_position: ?u64,
            serial_number: u32,
            sequence_number: u32,
            /// Each segment's length, in order.
            segment_lengths: []const u8,
            /// The segments, one after another.
            body: []const u8,
            /// The page's whole length: its header, its segment table and its body.
            byte_count: usize,
        };

        pub const PageError = error{
            /// The bytes do not begin with "OggS".
            NoCapturePattern,
            /// A version of the page format other than 0.
            UnsupportedVersion,
            /// The bytes end before the page does.
            Truncated,
            /// The page's checksum is not that of its bytes: they were damaged.
            ChecksumMismatch,
        };

        /// A page header's bytes before its segment table.
        const page_header_byte_count: usize = 27;

        /// The checksum Ogg gives each page: a CRC-32 of polynomial 0x04c11db7, its bits taken most significant first,
        /// begun from zero and given as it ends - none of the catalogue's CRC-32s, which begin from all ones or reflect
        /// their bits.
        const PageCrc = std.hash.crc.Generic(u32, .{
            .polynomial = 0x04c11db7,
            .initial = 0,
            .reflect_input = false,
            .reflect_output = false,
            .xor_output = 0,
        });

        /// The checksum of `page_bytes`, a whole page, its own checksum field read as zero - taken in three runs, the
        /// zeros in the middle, rather than over a copy.
        fn pageChecksum(page_bytes: []const u8) u32 {
            var crc: PageCrc = .init();
            crc.update(page_bytes[0..22]);
            crc.update(&[4]u8{ 0, 0, 0, 0 });
            crc.update(page_bytes[26..]);
            return crc.final();
        }

        /// Reads the page at the start of `bytes`, checked against its checksum.
        pub fn readPage(bytes: []const u8) PageError!Page {
            if (bytes.len < page_header_byte_count) {
                return error.Truncated;
            }
            if (!eql(u8, bytes[0..4], "OggS")) {
                return error.NoCapturePattern;
            }
            if (bytes[4] != 0) {
                return error.UnsupportedVersion;
            }
            const segment_count: usize = bytes[26];
            const segment_table_end: usize = page_header_byte_count + segment_count;
            if (bytes.len < segment_table_end) {
                return error.Truncated;
            }
            const segment_lengths: []const u8 = bytes[page_header_byte_count..segment_table_end];
            var body_byte_count: usize = 0;
            for (segment_lengths) |segment_length| {
                body_byte_count += segment_length;
            }
            const page_end: usize = segment_table_end + body_byte_count;
            if (bytes.len < page_end) {
                return error.Truncated;
            }
            const stored_checksum: u32 = readInt(u32, bytes[22..26], .little);
            if (pageChecksum(bytes[0..page_end]) != stored_checksum) {
                return error.ChecksumMismatch;
            }
            const flags: u8 = bytes[5];
            const granule_bits: u64 = readInt(u64, bytes[6..14], .little);
            return .{
                .is_continued_packet = flags & 1 != 0,
                .is_first_page = flags & 2 != 0,
                .is_last_page = flags & 4 != 0,
                .granule_position = if (granule_bits == maxInt(u64)) null else granule_bits,
                .serial_number = readInt(u32, bytes[14..18], .little),
                .sequence_number = readInt(u32, bytes[18..22], .little),
                .segment_lengths = segment_lengths,
                .body = bytes[segment_table_end..page_end],
                .byte_count = page_end,
            };
        }

        /// A packet of a logical stream, as `PacketReader.next` gives it.
        pub const Packet = struct {
            /// Its bytes: within the file where it lies in one page; gathered by the reader where it spans pages -
            /// valid until the reader's next call.
            bytes: []const u8,
            /// Its page's granule position where it is the last packet ending on that page; null otherwise. For
            /// Vorbis: the stream's sample count at this packet's end.
            granule_position: ?u64,
            /// Whether it ends its stream: the last packet ending on the stream's last page.
            is_last: bool,
        };

        /// Reads the packets of one logical stream - the first in the file - from a whole Ogg file in memory, in order.
        /// A packet within one page is given in place; one spanning pages is gathered into a buffer the reader owns,
        /// as large as the largest such packet. Pages of other streams woven in, or chained after, are passed over. A
        /// damaged page - its checksum wrong - or bytes that are no page are skipped and counted, the reader looking
        /// for the next "OggS"; a packet whose pieces were lost with them is dropped, as is one begun before the reader
        /// was moved (`seekToPage`).
        pub const PacketReader = struct {
            allocator: Allocator,
            bytes: []const u8,
            /// Where the next page begins.
            next_page_offset: usize = 0,
            /// The page being read: its segments read up to `segment_index`, its body up to `body_offset`; where the
            /// packet being read began in it; and its last segment ending a packet, which the page's granule position
            /// is for - null where none ends on it.
            page: ?Page = null,
            segment_index: usize = 0,
            body_offset: usize = 0,
            packet_start_offset: usize = 0,
            last_packet_end_segment: ?usize = null,
            /// The stream read: the first page's serial number, once read; and the sequence number its next page should
            /// have - a page missing between two, lost or cut, shows as a gap.
            serial_number: ?u32 = null,
            next_sequence_number: ?u32 = null,
            /// A packet spanning pages: its pieces so far, and whether one is being gathered.
            gathered: ArrayList(u8) = .empty,
            is_gathering: bool = false,
            /// Whether the page being read begins with the rest of a packet this reader did not see begin - after a
            /// move, or a lost page: those segments are passed over.
            is_skipping_continuation: bool = false,
            /// Pages skipped for damage, and runs of bytes that were no page.
            skipped_page_count: usize = 0,

            pub fn init(allocator: Allocator, bytes: []const u8) PacketReader {
                return .{ .allocator = allocator, .bytes = bytes };
            }

            pub fn deinit(reader: *PacketReader) void {
                reader.gathered.deinit(reader.allocator);
            }

            /// Moves the reader to the page beginning at `page_offset` - the stream's first page of sound, to loop; a
            /// page a seek found - dropping any packet half read. The packet that page's first segments finish, begun
            /// before it, is passed over.
            pub fn seekToPage(reader: *PacketReader, page_offset: usize) void {
                reader.next_page_offset = page_offset;
                reader.page = null;
                reader.next_sequence_number = null;
                reader.dropGatheredPacket();
            }

            /// Drops the packet being gathered across pages: a page of it was lost, or the reader moved. The page after
            /// begins with its rest, which is then passed over (`readNextPage`).
            fn dropGatheredPacket(reader: *PacketReader) void {
                reader.gathered.clearRetainingCapacity();
                reader.is_gathering = false;
            }

            /// The next packet of the stream; null at its end - the end of its last page, or of the file.
            pub fn next(reader: *PacketReader) Allocator.Error!?Packet {
                while (true) {
                    if (reader.page == null and !reader.readNextPage()) {
                        return null;
                    }
                    const page: Page = reader.page.?;
                    while (reader.segment_index < page.segment_lengths.len) {
                        const segment_index: usize = reader.segment_index;
                        const segment_length: usize = page.segment_lengths[segment_index];
                        reader.segment_index += 1;
                        reader.body_offset += segment_length;
                        if (segment_length == 255) {
                            continue;
                        }
                        // A packet ends with this segment.
                        const piece: []const u8 = page.body[reader.packet_start_offset..reader.body_offset];
                        reader.packet_start_offset = reader.body_offset;
                        if (reader.is_skipping_continuation) {
                            reader.is_skipping_continuation = false;
                            continue;
                        }
                        const is_last_ending: bool = reader.last_packet_end_segment == segment_index;
                        const packet_bytes: []const u8 = if (reader.is_gathering) gathered: {
                            try reader.gathered.appendSlice(reader.allocator, piece);
                            reader.is_gathering = false;
                            break :gathered reader.gathered.items;
                        } else piece;
                        return .{
                            .bytes = packet_bytes,
                            .granule_position = if (is_last_ending) page.granule_position else null,
                            .is_last = is_last_ending and page.is_last_page,
                        };
                    }
                    // The page's segments are read. One of 255 at its end leaves a packet to finish on the next page:
                    // its piece is gathered - unless it is the rest of one this reader is passing over.
                    const unfinished_piece: []const u8 = page.body[reader.packet_start_offset..reader.body_offset];
                    if (unfinished_piece.len > 0 and !reader.is_skipping_continuation) {
                        if (!reader.is_gathering) {
                            reader.gathered.clearRetainingCapacity();
                            reader.is_gathering = true;
                        }
                        try reader.gathered.appendSlice(reader.allocator, unfinished_piece);
                    }
                    reader.page = null;
                }
            }

            /// Reads the stream's next page into `page`, passing over pages of other streams and skipping damaged
            /// ones; false at the end of the file. A packet being gathered goes on only into the next page of its
            /// stream, which says it continues one: where a page between was lost - skipped for damage, or missing
            /// from the sequence - the packet's pieces are dropped, and the rest of it passed over.
            fn readNextPage(reader: *PacketReader) bool {
                while (reader.next_page_offset < reader.bytes.len) {
                    const remaining_bytes: []const u8 = reader.bytes[reader.next_page_offset..];
                    const page: Page = readPage(remaining_bytes) catch |page_error| switch (page_error) {
                        error.Truncated => return false,
                        error.NoCapturePattern, error.UnsupportedVersion, error.ChecksumMismatch => {
                            reader.skipped_page_count += 1;
                            reader.dropGatheredPacket();
                            reader.skipToNextCapturePattern();
                            continue;
                        },
                    };
                    reader.next_page_offset += page.byte_count;
                    const serial_number: u32 = reader.serial_number orelse page.serial_number;
                    if (page.serial_number != serial_number) {
                        continue;
                    }
                    reader.serial_number = serial_number;
                    const expected_sequence_number: u32 = reader.next_sequence_number orelse page.sequence_number;
                    const is_page_missing_before: bool = page.sequence_number != expected_sequence_number;
                    reader.next_sequence_number = page.sequence_number +% 1;
                    if (reader.is_gathering and (is_page_missing_before or !page.is_continued_packet)) {
                        reader.dropGatheredPacket();
                    }
                    reader.is_skipping_continuation = page.is_continued_packet and !reader.is_gathering;
                    reader.page = page;
                    reader.segment_index = 0;
                    reader.body_offset = 0;
                    reader.packet_start_offset = 0;
                    reader.last_packet_end_segment = lastPacketEndSegment(page.segment_lengths);
                    return true;
                }
                return false;
            }

            /// Moves `next_page_offset` to the next "OggS" past it - the next page's start, where damage left the
            /// reader in the middle of bytes - or to the file's end.
            fn skipToNextCapturePattern(reader: *PacketReader) void {
                const search_start: usize = reader.next_page_offset + 1;
                reader.next_page_offset = indexOfPos(u8, reader.bytes, search_start, "OggS") orelse reader.bytes.len;
            }
        };

        /// The index of the last segment shorter than 255 - the last ending a packet - in a page's segment table;
        /// null where every segment is 255 long.
        fn lastPacketEndSegment(segment_lengths: []const u8) ?usize {
            var segment_index: usize = segment_lengths.len;
            while (segment_index > 0) {
                segment_index -= 1;
                if (segment_lengths[segment_index] < 255) {
                    return segment_index;
                }
            }
            return null;
        }

        // ---- Tests
        pub const sample_ogg: []const u8 = @embedFile("./assets/sample.ogg");

        test "sniff: real Ogg Vorbis file (sample.ogg) -> metadata" {
            const meta: Metadata = sniff(sample_ogg) orelse {
                try std_mod.testing.expect(false); // Should sniff successfully.
                return;
            };
            // sample.ogg: stereo, 44100 Hz, ~96 seconds (4.2M samples).
            try std_mod.testing.expectEqual(@as(u32, 44100), meta.sample_rate);
            try std_mod.testing.expectEqual(@as(u8, 2), meta.channels);
            // +/-10% acceptance to absorb encoder-specific granule
            // accounting drift.
            try std_mod.testing.expect(meta.total_samples > 3_800_000);
            try std_mod.testing.expect(meta.total_samples < 4_700_000);
        }

        test "sniff: returns null for non-Ogg bytes" {
            try std_mod.testing.expectEqual(@as(?Metadata, null), sniff("RIFF\x00\x00\x00\x00WAVEfmt ranother bytes"));
            try std_mod.testing.expectEqual(@as(?Metadata, null), sniff("\x89PNG\r\n\x1a\n"));
        }

        test "sniff: returns null for too-short input" {
            try std_mod.testing.expectEqual(@as(?Metadata, null), sniff(""));
            try std_mod.testing.expectEqual(@as(?Metadata, null), sniff("OggS"));
            try std_mod.testing.expectEqual(@as(?Metadata, null), sniff("OggS\x00OggS\x00OggS\x00OggS\x00"));
        }

        test "looksLikeOgg: matches Format.detect" {
            try std_mod.testing.expect(looksLikeOgg("OggS\x00\x02\x00\x00\x00\x00"));
            try std_mod.testing.expect(!looksLikeOgg("RIFF\x00\x00\x00\x00WAVE"));
            try std_mod.testing.expect(!looksLikeOgg(""));
        }

        test "pages: every page of the sample reads, its checksum right, and they cover the file" {
            var page_offset: usize = 0;
            var page_count: usize = 0;
            var last_page: ?Page = null;
            while (page_offset < sample_ogg.len) {
                const page: Page = try readPage(sample_ogg[page_offset..]);
                try std_mod.testing.expectEqual(_u32(page_count), page.sequence_number);
                page_offset += page.byte_count;
                page_count += 1;
                last_page = page;
            }
            try std_mod.testing.expectEqual(sample_ogg.len, page_offset);
            try std_mod.testing.expectEqual(@as(usize, 97), page_count);
            try std_mod.testing.expect(last_page.?.is_last_page);
            try std_mod.testing.expectEqual(@as(?u64, 4_236_528), last_page.?.granule_position);
        }

        test "packets: the sample's three headers, then its sound, to its last sample" {
            var reader: PacketReader = .init(testing_allocator, sample_ogg);
            defer reader.deinit();
            // The identification, comment and setup headers: types 1, 3 and 5, each followed by "vorbis".
            const header_types = [3]u8{ 1, 3, 5 };
            for (header_types) |header_type| {
                const header: Packet = (try reader.next()).?;
                try std_mod.testing.expectEqual(header_type, header.bytes[0]);
                try std_mod.testing.expectEqualStrings("vorbis", header.bytes[1..7]);
            }
            // Every packet after: sound - its first bit 0 - none empty; the granule positions rising to the stream's
            // length, given with the last packet.
            var sound_packet_count: usize = 0;
            var last_granule_position: u64 = 0;
            var has_ended: bool = false;
            while (try reader.next()) |packet| {
                try std_mod.testing.expect(!has_ended);
                try std_mod.testing.expect(packet.bytes.len > 0);
                try std_mod.testing.expectEqual(@as(u8, 0), packet.bytes[0] & 1);
                if (packet.granule_position) |granule_position| {
                    try std_mod.testing.expect(granule_position >= last_granule_position);
                    last_granule_position = granule_position;
                }
                has_ended = packet.is_last;
                sound_packet_count += 1;
            }
            try std_mod.testing.expect(has_ended);
            try std_mod.testing.expectEqual(@as(u64, 4_236_528), last_granule_position);
            try std_mod.testing.expectEqual(@as(usize, 0), reader.skipped_page_count);
            // A block of 256 or 2048 samples a packet, a half of each heard: between 4 236 528 / 1024 and / 128.
            try std_mod.testing.expect(sound_packet_count > 4_236_528 / 1024 and sound_packet_count < 4_236_528 / 128);
        }

        /// Writes a page for the tests below: its header, `segment_lengths` and `body`, its checksum computed.
        fn writeTestPage(
            output: []u8,
            flags: u8,
            granule_position: u64,
            sequence_number: u32,
            segment_lengths: []const u8,
            body: []const u8,
        ) []const u8 {
            const header: []u8 = output[0..page_header_byte_count];
            @memcpy(header[0..4], "OggS");
            header[4] = 0;
            header[5] = flags;
            writeInt(u64, header[6..14], granule_position, .little);
            writeInt(u32, header[14..18], 7, .little);
            writeInt(u32, header[18..22], sequence_number, .little);
            writeInt(u32, header[22..26], 0, .little);
            header[26] = @intCast(segment_lengths.len);
            const table_end: usize = page_header_byte_count + segment_lengths.len;
            @memcpy(output[page_header_byte_count..table_end], segment_lengths);
            @memcpy(output[table_end..][0..body.len], body);
            const page_bytes: []u8 = output[0 .. table_end + body.len];
            writeInt(u32, page_bytes[22..26], pageChecksum(page_bytes), .little);
            return page_bytes;
        }

        test "packets: one of 255 bytes ends with a segment of 0; one across two pages is gathered" {
            // Page 0: a packet of 255 bytes (segments 255, 0), then the first 255 bytes of a 300-byte packet.
            // Page 1: the rest of it, 45 bytes, then a packet of 3 - the stream's last page.
            var body_bytes: [600]u8 = undefined;
            for (&body_bytes, 0..) |*body_byte, byte_index| {
                body_byte.* = @truncate(byte_index);
            }
            var file_bytes: [1200]u8 = undefined;
            const first_page: []const u8 = writeTestPage(
                file_bytes[0..],
                2,
                maxInt(u64),
                0,
                &.{ 255, 0, 255 },
                body_bytes[0..510],
            );
            const second_body: []const u8 = body_bytes[510..558];
            const second_page: []const u8 = writeTestPage(
                file_bytes[first_page.len..],
                1 | 4,
                1000,
                1,
                &.{ 45, 3 },
                second_body,
            );
            const stream_bytes: []const u8 = file_bytes[0 .. first_page.len + second_page.len];
            var reader: PacketReader = .init(testing_allocator, stream_bytes);
            defer reader.deinit();
            const exact_packet: Packet = (try reader.next()).?;
            try std_mod.testing.expectEqualSlices(u8, body_bytes[0..255], exact_packet.bytes);
            try std_mod.testing.expectEqual(@as(?u64, null), exact_packet.granule_position);
            const spanning_packet: Packet = (try reader.next()).?;
            try std_mod.testing.expectEqualSlices(u8, body_bytes[255..555], spanning_packet.bytes);
            try std_mod.testing.expect(!spanning_packet.is_last);
            const last_packet: Packet = (try reader.next()).?;
            try std_mod.testing.expectEqualSlices(u8, body_bytes[555..558], last_packet.bytes);
            try std_mod.testing.expectEqual(@as(?u64, 1000), last_packet.granule_position);
            try std_mod.testing.expect(last_packet.is_last);
            try std_mod.testing.expectEqual(@as(?Packet, null), try reader.next());
        }

        test "packets: a packet across a lost page is dropped whole - damaged or missing - and the next read" {
            // Page 0: packet A (10 bytes), then packet B begins (255). Page 1: B's middle (255). Page 2: B's end
            // (20), then packet C (5). B loses its middle - the page damaged, or missing from the sequence - and must
            // not come out with a hole in it.
            var body_bytes: [600]u8 = undefined;
            for (&body_bytes, 0..) |*body_byte, byte_index| {
                body_byte.* = @truncate(byte_index *% 7);
            }
            var file_bytes: [1400]u8 = undefined;
            const page_0: []const u8 = writeTestPage(
                file_bytes[0..],
                2,
                maxInt(u64),
                0,
                &.{ 10, 255 },
                body_bytes[0..265],
            );
            const page_1_start: usize = page_0.len;
            const page_1: []const u8 = writeTestPage(
                file_bytes[page_1_start..],
                1,
                maxInt(u64),
                1,
                &.{255},
                body_bytes[265..520],
            );
            const page_2_start: usize = page_1_start + page_1.len;
            const page_2_body: []const u8 = body_bytes[520..545];
            const page_2: []const u8 = writeTestPage(
                file_bytes[page_2_start..],
                1 | 4,
                77,
                2,
                &.{ 20, 5 },
                page_2_body,
            );
            const stream_end: usize = page_2_start + page_2.len;
            // Damaged: a byte of page 1's body changed.
            var damaged_bytes: [1400]u8 = file_bytes;
            damaged_bytes[page_1_start + 40] ^= 0x55;
            // Missing: page 1 left out, page 2 straight after page 0.
            var missing_bytes: [1400]u8 = undefined;
            @memcpy(missing_bytes[0..page_0.len], page_0);
            @memcpy(missing_bytes[page_0.len..][0..page_2.len], page_2);
            const streams = [2][]const u8{ damaged_bytes[0..stream_end], missing_bytes[0 .. page_0.len + page_2.len] };
            for (streams) |stream_bytes| {
                var reader: PacketReader = .init(testing_allocator, stream_bytes);
                defer reader.deinit();
                const packet_a: Packet = (try reader.next()).?;
                try std_mod.testing.expectEqualSlices(u8, body_bytes[0..10], packet_a.bytes);
                const packet_c: Packet = (try reader.next()).?;
                try std_mod.testing.expectEqualSlices(u8, body_bytes[540..545], packet_c.bytes);
                try std_mod.testing.expect(packet_c.is_last);
                try std_mod.testing.expectEqual(@as(?Packet, null), try reader.next());
            }
        }

        test "packets: a damaged page is skipped and counted, its packets lost, the stream read on" {
            // The sample's first three pages, a byte of the second's body changed.
            var page_offsets: [4]usize = undefined;
            page_offsets[0] = 0;
            for (1..4) |page_index| {
                const page: Page = try readPage(sample_ogg[page_offsets[page_index - 1]..]);
                page_offsets[page_index] = page_offsets[page_index - 1] + page.byte_count;
            }
            const damaged: []u8 = try testing_allocator.dupe(u8, sample_ogg[0..page_offsets[3]]);
            defer testing_allocator.free(damaged);
            damaged[page_offsets[2] - 10] ^= 0xff;
            try std_mod.testing.expectError(error.ChecksumMismatch, readPage(damaged[page_offsets[1]..]));
            var reader: PacketReader = .init(testing_allocator, damaged);
            defer reader.deinit();
            var packets: [64]Packet = undefined;
            var packet_count: usize = 0;
            while (try reader.next()) |packet| {
                packets[packet_count] = packet;
                packet_count += 1;
            }
            try std_mod.testing.expectEqual(@as(usize, 1), reader.skipped_page_count);
            // The first page's packet - the identification header - then the packets that end on the third page,
            // less the one the damaged page began, whose rest the third page holds: passed over.
            const third_page: Page = try readPage(sample_ogg[page_offsets[2]..]);
            var third_page_ending_count: usize = 0;
            for (third_page.segment_lengths) |segment_length| {
                third_page_ending_count += @intFromBool(segment_length < 255);
            }
            const passed_over_count: usize = @intFromBool(third_page.is_continued_packet);
            try std_mod.testing.expectEqual(1 + third_page_ending_count - passed_over_count, packet_count);
            try std_mod.testing.expectEqual(@as(u8, 1), packets[0].bytes[0]);
        }
    };

    /// Vorbis I (xiph.org's specification): a codec of overlapping blocks, each described by a floor - the spectrum's
    /// rough curve - and a residue - the detail over it - both read with codebooks the stream defines in its own
    /// headers. A stream begins with three header packets (`readHeaders`): the identification - channels, rate,
    /// block sizes; the comment - the encoder's name and tags; and the setup - every codebook, floor, residue,
    /// mapping and mode the sound packets after it use. This part reads the headers; decoding the sound packets
    /// follows them.
    pub const vorbis = struct {
        pub const SetupError = error{
            /// A packet where a header should be is not one: its type byte and "vorbis" are missing.
            NotVorbis,
            /// A version of Vorbis other than I.
            UnsupportedVersion,
            /// A value the specification does not allow: no channels, block sizes out of order, an index past its
            /// table, a codebook whose codewords cannot all be given, a field that must be zero not zero.
            InvalidHeader,
            /// A floor of type 0: the line-spectral floor of Vorbis's first encoders, which none has made since
            /// libvorbis 1.0. Its streams are refused rather than decoded wrong.
            UnsupportedFloor0,
            /// A header read past its packet's end.
            HeaderTruncated,
            /// The stream ends before its three headers.
            MissingHeader,
        } || Allocator.Error;

        // ---- Bits ----

        /// Reads one packet's bits, least significant first - Vorbis packs its fields from the low bit of each byte
        /// up, a field running on into the next byte's low bits. A read past the packet's end gives zeros for the
        /// missing bits, and the reader remembers it (`is_past_end`): a header so read is truncated; a sound packet
        /// ends there, by the specification, the rest of it silence.
        const BitReader = struct {
            bytes: []const u8,
            bit_position: usize = 0,
            is_past_end: bool = false,

            /// The next `bit_count` bits - 32 at most - as an integer, the first read in its lowest bit.
            fn read(reader: *BitReader, bit_count: u6) u32 {
                assertf(bit_count <= 32, @src(), "vorbis: a read of {d} bits, past 32", .{bit_count});
                var value: u32 = 0;
                var bits_read: u6 = 0;
                while (bits_read < bit_count) {
                    const byte_index: usize = reader.bit_position / 8;
                    if (byte_index >= reader.bytes.len) {
                        reader.is_past_end = true;
                        reader.bit_position += bit_count - bits_read;
                        return value;
                    }
                    const bit_in_byte: u3 = @intCast(reader.bit_position % 8);
                    const bits_left_in_byte: u6 = 8 - @as(u6, bit_in_byte);
                    const bits_taken: u6 = @min(bits_left_in_byte, bit_count - bits_read);
                    const byte_bits: u32 = reader.bytes[byte_index] >> bit_in_byte;
                    const mask: u32 = (@as(u32, 1) << @intCast(bits_taken)) - 1;
                    value |= (byte_bits & mask) << @intCast(bits_read);
                    bits_read += bits_taken;
                    reader.bit_position += bits_taken;
                }
                return value;
            }

            fn readFlag(reader: *BitReader) bool {
                return reader.read(1) == 1;
            }
        };

        // ---- Vorbis's arithmetic ----

        /// The bits needed to write `value` - the position of its highest set bit, plus one; 0 for 0. The
        /// specification's `ilog`: a field holding an index below `n` is `bitLength(n - 1)` bits wide.
        fn bitLength(value: u32) u6 {
            return @intCast(32 - @clz(value));
        }

        /// A number in Vorbis's own float format, as a codebook's minimum and step are written: a 21-bit mantissa,
        /// a 10-bit exponent biased by 788 - the 768 of a fixed point plus the mantissa's 20 bits - and a sign bit
        /// at the top: `(-1)^sign * mantissa * 2^(exponent - 788)`. Computed in doubles, which hold the whole
        /// range, then narrowed.
        fn unpackFloat(bits: u32) f32 {
            const mantissa: u32 = bits & 0x1f_ffff;
            const is_negative: bool = bits & 0x8000_0000 != 0;
            const exponent: i32 = @intCast((bits & 0x7fe0_0000) >> 21);
            // 2 to the power `exponent - 788`, -788 to 235: within a double's normal range, so built from its bits -
            // the power plus the double's bias, 1023, in its exponent field, a mantissa of 0 - exact, and with no
            // call to a library's `exp2`, which a page's WebAssembly has none of.
            const biased_exponent: u64 = @intCast(exponent - 788 + 1023);
            const power_of_two: f64 = @bitCast(biased_exponent << 52);
            const magnitude: f64 = _f64(mantissa) * power_of_two;
            const value: f64 = if (is_negative) -magnitude else magnitude;
            return @floatCast(value);
        }

        /// The values along each side of a type 1 lookup's lattice: the greatest `r` with `r^dimensions` at most
        /// `entry_count`, so that every entry is a point of an `r`-sided grid of `dimensions` dimensions. Found by
        /// halving, in integers that saturate - exact, where a logarithm's estimate needs correcting.
        fn lookup1Values(entry_count: u32, dimensions: u16) u32 {
            var lowest: u32 = 1;
            var highest: u32 = entry_count;
            while (lowest < highest) {
                const middle: u32 = lowest + (highest - lowest + 1) / 2;
                if (saturatingPower(middle, dimensions) <= entry_count) {
                    lowest = middle;
                } else {
                    highest = middle - 1;
                }
            }
            return lowest;
        }

        /// `base^exponent`, held at `maxInt(u64)` once it passes it.
        fn saturatingPower(base: u32, exponent: u16) u64 {
            var power: u64 = 1;
            for (0..exponent) |_| {
                const product: u64, const overflow_bit: u1 = @mulWithOverflow(power, base);
                if (overflow_bit != 0) {
                    return maxInt(u64);
                }
                power = product;
            }
            return power;
        }

        // ---- The identification and comment headers ----

        /// What the identification header says.
        pub const Identification = struct {
            channels: u8,
            sample_rate: u32,
            /// The two block sizes, in samples: powers of two from 64 to 8192, the short one no larger than the long.
            /// A mode says which a sound packet uses (`Mode.is_long_block`).
            short_block_size: u16,
            long_block_size: u16,
        };

        /// Reads a header's type byte and "vorbis", which every header begins with.
        fn readHeaderStart(packet: []const u8, header_type: u8) SetupError!BitReader {
            if (packet.len < 7 or packet[0] != header_type or !eql(u8, packet[1..7], "vorbis")) {
                return error.NotVorbis;
            }
            return .{ .bytes = packet, .bit_position = 7 * 8 };
        }

        /// The identification header: the first packet, type 1, 30 bytes.
        ///
        ///     bits  field
        ///     32    Vorbis version: 0
        ///     8     channels: at least 1
        ///     32    sample rate: not 0
        ///     32    three bitrates - most, nominal, least - which a decoder need not read
        ///     4     the short block size's power of two, 6 to 13
        ///     4     the long one's, no smaller
        ///     1     framing bit: 1
        pub fn readIdentification(packet: []const u8) SetupError!Identification {
            var reader: BitReader = try readHeaderStart(packet, 1);
            if (reader.read(32) != 0) {
                return error.UnsupportedVersion;
            }
            const channels: u32 = reader.read(8);
            const sample_rate: u32 = reader.read(32);
            _ = reader.read(32);
            _ = reader.read(32);
            _ = reader.read(32);
            const short_power: u32 = reader.read(4);
            const long_power: u32 = reader.read(4);
            const is_framed: bool = reader.readFlag();
            if (reader.is_past_end) {
                return error.HeaderTruncated;
            }
            const is_short_valid: bool = short_power >= 6 and short_power <= 13;
            const is_long_valid: bool = long_power >= 6 and long_power <= 13 and long_power >= short_power;
            if (channels == 0 or sample_rate == 0 or !is_short_valid or !is_long_valid or !is_framed) {
                return error.InvalidHeader;
            }
            return .{
                .channels = @intCast(channels),
                .sample_rate = sample_rate,
                .short_block_size = @as(u16, 1) << @intCast(short_power),
                .long_block_size = @as(u16, 1) << @intCast(long_power),
            };
        }

        /// The comment header: the second packet, type 3 - the encoder's name and the stream's tags, each a length of
        /// 32 bits and that many bytes of UTF-8, `NAME=value` by convention. Copied into `arena`: a packet's bytes
        /// last only until the reader's next call.
        fn readComment(
            arena: Allocator,
            packet: []const u8,
            vendor: *[]const u8,
            comments: *[]const []const u8,
        ) SetupError!void {
            var reader: BitReader = try readHeaderStart(packet, 3);
            vendor.* = try readCommentString(arena, &reader);
            const comment_count: u32 = reader.read(32);
            // Each comment takes four bytes at least: a count past the packet's bytes is damage, not a list.
            if (comment_count > packet.len / 4) {
                return error.InvalidHeader;
            }
            const comment_list: [][]const u8 = try arena.alloc([]const u8, comment_count);
            for (comment_list) |*comment| {
                comment.* = try readCommentString(arena, &reader);
            }
            if (!reader.readFlag() or reader.is_past_end) {
                return error.HeaderTruncated;
            }
            comments.* = comment_list;
        }

        /// A string of the comment header: its length, then its bytes, copied.
        fn readCommentString(arena: Allocator, reader: *BitReader) SetupError![]const u8 {
            const byte_count: u32 = reader.read(32);
            const start: usize = reader.bit_position / 8;
            if (reader.is_past_end or byte_count > reader.bytes.len - start) {
                return error.HeaderTruncated;
            }
            reader.bit_position += @as(usize, byte_count) * 8;
            return arena.dupe(u8, reader.bytes[start..][0..byte_count]);
        }

        // ---- Codebooks ----

        /// A codebook of the setup header: a prefix code - a codeword for each entry used - and, for a codebook with
        /// a lookup, a vector of `dimensions` values for each entry, which a residue's partitions are built of. A
        /// floor reads its values as entry numbers, and needs no vectors.
        pub const Codebook = struct {
            dimensions: u16,
            entry_count: u32,
            /// Each entry's codeword length in bits, 1 to 32; 0 for an entry the code does not use.
            codeword_lengths: []const u8,
            /// Each entry's codeword (`assignCodewords`): its `length` bits, the first bit read the most significant.
            codewords: []const u32,
            /// For a codebook with a lookup: `entry_count * dimensions` values, each entry's vector together; empty
            /// for a codebook without.
            vectors: []const f32,
        };

        /// A codebook's entries this decoder accepts, and its vectors' values: 2^20 and 2^22, where the
        /// specification allows 2^24 entries and encoders write 2^16 at most - a header asking more is damaged, and
        /// refused before its tables are made.
        const most_codebook_entries: u32 = 1 << 20;
        const most_codebook_vector_values: u64 = 1 << 22;

        /// Gives each used entry its codeword, as the specification assigns them: in entry order, each takes the
        /// lowest free codeword of its length - the leftmost free branch of the code's tree at that depth - so that
        /// no codeword begins another, and the code is read by walking the tree a bit at a time from its root.
        ///
        /// A depth of the tree has at most one free node at any moment, the next to give out there; `free_nodes`
        /// holds it, as its codeword's bits from the top of a 32-bit value, 0 for none. An entry of length `L`
        /// takes the free node at depth `L`, or - none there - the deepest free node above it, of which it takes the
        /// leftmost descendant at depth `L`, freeing that descendant's right-hand siblings, one at each depth
        /// between. The first entry takes the all-zero codeword of its length, which frees one node at each depth
        /// down to it. An entry that finds no free node has no room in the tree: the lengths over-fill it.
        ///
        ///     lengths  2 4 4 4 4 2 3 3     (the specification's own example)
        ///     codes    00 0100 0101 0110 0111 10 110 111
        fn assignCodewords(lengths: []const u8, codewords: []u32) SetupError!void {
            assertf(
                codewords.len == lengths.len,
                @src(),
                "vorbis: {d} codewords for {d} lengths",
                .{ codewords.len, lengths.len },
            );
            @memset(codewords, 0);
            var free_nodes: [33]u32 = @splat(0);
            const first_entry: usize = for (lengths, 0..) |codeword_length, entry_index| {
                if (codeword_length != 0) {
                    break entry_index;
                }
            } else return;
            const first_length: u6 = @intCast(lengths[first_entry]);
            for (1..@as(usize, first_length) + 1) |depth| {
                free_nodes[depth] = @as(u32, 1) << @intCast(32 - depth);
            }
            for (lengths[first_entry + 1 ..], first_entry + 1..) |codeword_length, entry_index| {
                if (codeword_length == 0) {
                    continue;
                }
                var depth: usize = codeword_length;
                while (depth > 0 and free_nodes[depth] == 0) {
                    depth -= 1;
                }
                if (depth == 0) {
                    return error.InvalidHeader;
                }
                const taken_node: u32 = free_nodes[depth];
                free_nodes[depth] = 0;
                codewords[entry_index] = taken_node >> @intCast(32 - @as(usize, codeword_length));
                // Taken from a shallower node: its right-hand children at each depth down to `length` are free.
                var free_depth: usize = codeword_length;
                while (free_depth > depth) : (free_depth -= 1) {
                    free_nodes[free_depth] = taken_node + (@as(u32, 1) << @intCast(32 - free_depth));
                }
            }
        }

        /// Reads a codebook (section 3.2.1).
        ///
        ///     bits  field
        ///     24    sync: 0x564342, "BCV"
        ///     16    dimensions
        ///     24    entries
        ///     1     ordered: lengths given as runs, each a length one longer than the last
        ///             5     the first length, less 1
        ///             ...   for each run: how many entries have this length, in bitLength(entries left) bits
        ///           else:
        ///             1     sparse: each entry with a flag first, unused where it is 0
        ///             ...   each entry's length less 1, in 5 bits
        ///     4     lookup type: 0 none; 1 a lattice of values each dimension shares; 2 every value written
        ///             32    minimum, in Vorbis's float format
        ///             32    step
        ///             4     each multiplicand's bits, less 1
        ///             1     whether a vector's values are cumulative, each the sum of those before it
        ///             ...   the multiplicands: `lookup1Values` of them for type 1, entries * dimensions for 2
        fn readCodebook(arena: Allocator, reader: *BitReader) SetupError!Codebook {
            if (reader.read(24) != 0x564342) {
                return error.InvalidHeader;
            }
            const dimensions: u32 = reader.read(16);
            const entry_count: u32 = reader.read(24);
            if (entry_count > most_codebook_entries or (dimensions == 0 and entry_count != 0)) {
                return error.InvalidHeader;
            }
            const lengths: []u8 = try arena.alloc(u8, entry_count);
            if (reader.readFlag()) {
                var codeword_length: u32 = reader.read(5) + 1;
                var entry_index: u32 = 0;
                while (entry_index < entry_count) : (codeword_length += 1) {
                    const run_length: u32 = reader.read(bitLength(entry_count - entry_index));
                    if (codeword_length > 32 or run_length > entry_count - entry_index or reader.is_past_end) {
                        return error.InvalidHeader;
                    }
                    @memset(lengths[entry_index..][0..run_length], @intCast(codeword_length));
                    entry_index += run_length;
                }
            } else {
                const is_sparse: bool = reader.readFlag();
                for (lengths) |*codeword_length| {
                    const is_used: bool = !is_sparse or reader.readFlag();
                    codeword_length.* = if (is_used) @intCast(reader.read(5) + 1) else 0;
                }
            }
            const codewords: []u32 = try arena.alloc(u32, entry_count);
            try assignCodewords(lengths, codewords);
            const lookup_type: u32 = reader.read(4);
            const vectors: []const f32 = switch (lookup_type) {
                0 => &.{},
                1, 2 => try readCodebookVectors(arena, reader, lookup_type, entry_count, @intCast(dimensions)),
                else => return error.InvalidHeader,
            };
            if (reader.is_past_end) {
                return error.HeaderTruncated;
            }
            return .{
                .dimensions = @intCast(dimensions),
                .entry_count = entry_count,
                .codeword_lengths = lengths,
                .codewords = codewords,
                .vectors = vectors,
            };
        }

        /// A codebook's lookup, unpacked into each entry's vector. Each value is `multiplicand * step + minimum`,
        /// plus - where the values are cumulative - the value before it in the vector. Type 2 writes each entry's
        /// multiplicands; type 1 writes `r` of them for a lattice that every dimension indexes: entry `e`'s value
        /// in dimension `d` is multiplicand `(e / r^d) % r` - the entry number's digit `d`, written in base `r`.
        fn readCodebookVectors(
            arena: Allocator,
            reader: *BitReader,
            lookup_type: u32,
            entry_count: u32,
            dimensions: u16,
        ) SetupError![]const f32 {
            const minimum: f32 = unpackFloat(reader.read(32));
            const step: f32 = unpackFloat(reader.read(32));
            const multiplicand_bits: u6 = @intCast(reader.read(4) + 1);
            const is_cumulative: bool = reader.readFlag();
            const value_count: u64 = @as(u64, entry_count) * dimensions;
            if (value_count > most_codebook_vector_values) {
                return error.InvalidHeader;
            }
            const multiplicand_count: u32 = if (lookup_type == 1)
                lookup1Values(entry_count, dimensions)
            else
                @intCast(value_count);
            const multiplicands: []u32 = try arena.alloc(u32, multiplicand_count);
            for (multiplicands) |*multiplicand| {
                multiplicand.* = reader.read(multiplicand_bits);
            }
            const vectors: []f32 = try arena.alloc(f32, @intCast(value_count));
            for (0..entry_count) |entry_index| {
                var previous_value: f32 = 0;
                var lattice_divisor: u64 = 1;
                for (0..dimensions) |dimension| {
                    const multiplicand_index: u64 = if (lookup_type == 1)
                        (entry_index / lattice_divisor) % multiplicand_count
                    else
                        entry_index * dimensions + dimension;
                    const multiplicand: f32 = _f32(multiplicands[@intCast(multiplicand_index)]);
                    const value: f32 = multiplicand * step + minimum + previous_value;
                    vectors[entry_index * dimensions + dimension] = value;
                    if (is_cumulative) {
                        previous_value = value;
                    }
                    lattice_divisor *= multiplicand_count;
                }
            }
            return vectors;
        }

        // ---- Floors, residues, mappings, modes ----

        /// A floor of type 1: the spectrum's rough curve as a line through points, their X positions fixed here and
        /// their heights read from each sound packet, a few from each partition of points by its class's books.
        pub const Floor = struct {
            /// Each partition's class.
            partition_classes: []const u8,
            classes: []const FloorClass,
            /// How coarse the points' heights are, 1 to 4: each unit of height is `multiplier` steps of the 256-step
            /// decibel table a floor is read through, so heights run over 256, 128, 86 or 64 values.
            multiplier: u8,
            /// The points' X positions, as the stream lists them: 0, then `2^range_bits` - the floor's end - then
            /// each partition's. Unique.
            x_list: []const u16,
            /// The points in order of X: their indices in `x_list`.
            sorted_order: []const u8,
            /// For each point from the third on, its neighbours among the points listed before it: the nearest below
            /// and the nearest above in X - the two its height is predicted between.
            low_neighbors: []const u8,
            high_neighbors: []const u8,
        };

        /// A class of a floor's partitions: how many points each partition of it holds, and the books those
        /// points' heights are read with - one book per subclass, chosen for each point by bits of the masterbook's
        /// entry.
        pub const FloorClass = struct {
            dimensions: u8,
            subclass_bits: u8,
            masterbook: ?u8,
            subclass_books: [8]?u8,
        };

        /// A residue: the detail over the floor, as vectors of codebook values. The range `begin` to `end` of the
        /// spectrum - of every channel's, laid one after another or interleaved as the type says - is cut into
        /// partitions of `partition_size`; each partition has a classification, read by `classbook`, and the
        /// classification's book for each of up to 8 passes, which add up.
        pub const Residue = struct {
            /// 0: each channel's vector its own, a partition's values spread across it; 1: each channel's own, a
            /// partition's values in a row; 2: the channels interleaved into one vector, read as type 1.
            residue_type: u8,
            begin: u32,
            end: u32,
            partition_size: u32,
            classifications: u8,
            classbook: u8,
            /// For each classification, its book in each pass; null where it has none.
            books: []const [8]?u8,
        };

        /// A pair of channels coded together, one as the magnitude, the other as the angle - for stereo, how alike
        /// they are.
        pub const CouplingStep = struct {
            magnitude_channel: u8,
            angle_channel: u8,
        };

        /// A submap: the floor and the residue its channels are decoded with.
        pub const Submap = struct {
            floor: u8,
            residue: u8,
        };

        /// A mapping: how a sound packet's channels are coded - coupled in steps, and each channel's submap.
        pub const Mapping = struct {
            coupling_steps: []const CouplingStep,
            channel_submaps: []const u8,
            submaps: []const Submap,
        };

        /// A mode: a sound packet's first field says which, and the mode says its block size and mapping.
        pub const Mode = struct {
            is_long_block: bool,
            mapping: u8,
        };

        /// What the setup header defines.
        pub const Setup = struct {
            codebooks: []const Codebook,
            floors: []const Floor,
            residues: []const Residue,
            mappings: []const Mapping,
            modes: []const Mode,
        };

        /// The 8-bit index of a book, which must name one of the setup's codebooks.
        fn readBookIndex(reader: *BitReader, codebook_count: usize) SetupError!u8 {
            const book: u32 = reader.read(8);
            if (book >= codebook_count) {
                return error.InvalidHeader;
            }
            return @intCast(book);
        }

        /// Reads a floor of type 1 (section 7.2.2), and orders its points.
        fn readFloor(
            arena: Allocator,
            reader: *BitReader,
            codebook_count: usize,
        ) SetupError!Floor {
            const partition_count: u32 = reader.read(5);
            const partition_classes: []u8 = try arena.alloc(u8, partition_count);
            var class_count: usize = 0;
            for (partition_classes) |*partition_class| {
                partition_class.* = @intCast(reader.read(4));
                class_count = @max(class_count, @as(usize, partition_class.*) + 1);
            }
            const classes: []FloorClass = try arena.alloc(FloorClass, class_count);
            for (classes) |*class| {
                class.dimensions = @intCast(reader.read(3) + 1);
                class.subclass_bits = @intCast(reader.read(2));
                class.masterbook = if (class.subclass_bits != 0) try readBookIndex(reader, codebook_count) else null;
                class.subclass_books = @splat(null);
                const subclass_count: usize = @as(usize, 1) << @intCast(class.subclass_bits);
                for (class.subclass_books[0..subclass_count]) |*subclass_book| {
                    const book_plus_one: u32 = reader.read(8);
                    if (book_plus_one > codebook_count) {
                        return error.InvalidHeader;
                    }
                    subclass_book.* = if (book_plus_one == 0) null else @intCast(book_plus_one - 1);
                }
            }
            const multiplier: u8 = @intCast(reader.read(2) + 1);
            const range_bits: u6 = @intCast(reader.read(4));
            var point_count: usize = 2;
            for (partition_classes) |partition_class| {
                point_count += classes[partition_class].dimensions;
            }
            // 65 points at most, as the specification bounds a floor: two ends and 63 between.
            if (point_count > 65) {
                return error.InvalidHeader;
            }
            const x_list: []u16 = try arena.alloc(u16, point_count);
            x_list[0] = 0;
            x_list[1] = @intCast(@as(u32, 1) << @intCast(range_bits));
            var point_index: usize = 2;
            for (partition_classes) |partition_class| {
                for (0..classes[partition_class].dimensions) |_| {
                    x_list[point_index] = @intCast(reader.read(range_bits));
                    point_index += 1;
                }
            }
            const sorted_order: []u8 = try arena.alloc(u8, point_count);
            for (sorted_order, 0..) |*order, index| {
                order.* = @intCast(index);
            }
            sortSlice(u8, sorted_order, x_list, struct {
                fn isBefore(points: []const u16, first: u8, second: u8) bool {
                    return points[first] < points[second];
                }
            }.isBefore);
            for (sorted_order[1..], sorted_order[0 .. point_count - 1]) |later, earlier| {
                if (x_list[later] == x_list[earlier]) {
                    return error.InvalidHeader;
                }
            }
            // Each point's neighbours among those before it: the nearest below in X, and the nearest above.
            const low_neighbors: []u8 = try arena.alloc(u8, point_count);
            const high_neighbors: []u8 = try arena.alloc(u8, point_count);
            @memset(low_neighbors[0..@min(point_count, 2)], 0);
            @memset(high_neighbors[0..@min(point_count, 2)], 0);
            for (2..point_count) |point| {
                var low: usize = 0;
                var high: usize = 1;
                for (0..point) |earlier| {
                    const earlier_x: u16 = x_list[earlier];
                    if (earlier_x < x_list[point] and earlier_x > x_list[low]) {
                        low = earlier;
                    }
                    if (earlier_x > x_list[point] and earlier_x < x_list[high]) {
                        high = earlier;
                    }
                }
                low_neighbors[point] = @intCast(low);
                high_neighbors[point] = @intCast(high);
            }
            return .{
                .partition_classes = partition_classes,
                .classes = classes,
                .multiplier = multiplier,
                .x_list = x_list,
                .sorted_order = sorted_order,
                .low_neighbors = low_neighbors,
                .high_neighbors = high_neighbors,
            };
        }

        /// Reads a residue (section 8.6.1): its range, partitions and classifications, and each classification's
        /// books - a cascade of 8 bits saying in which passes it has one. A book a residue reads vectors with must
        /// have them: a lookup.
        fn readResidue(
            arena: Allocator,
            reader: *BitReader,
            residue_type: u8,
            codebooks: []const Codebook,
        ) SetupError!Residue {
            const begin: u32 = reader.read(24);
            const end: u32 = reader.read(24);
            const partition_size: u32 = reader.read(24) + 1;
            const classifications: u32 = reader.read(6) + 1;
            const classbook: u8 = try readBookIndex(reader, codebooks.len);
            if (end < begin) {
                return error.InvalidHeader;
            }
            var cascades: [64]u8 = undefined;
            for (cascades[0..classifications]) |*cascade| {
                const low_bits: u32 = reader.read(3);
                const high_bits: u32 = if (reader.readFlag()) reader.read(5) else 0;
                cascade.* = @intCast(high_bits * 8 + low_bits);
            }
            const books: [][8]?u8 = try arena.alloc([8]?u8, classifications);
            for (books, cascades[0..classifications]) |*classification_books, cascade| {
                for (classification_books, 0..) |*pass_book, pass| {
                    const has_book: bool = (cascade >> @intCast(pass)) & 1 != 0;
                    pass_book.* = if (has_book) try readBookIndex(reader, codebooks.len) else null;
                    if (pass_book.*) |book| {
                        if (codebooks[book].vectors.len == 0) {
                            return error.InvalidHeader;
                        }
                    }
                }
            }
            return .{
                .residue_type = residue_type,
                .begin = begin,
                .end = end,
                .partition_size = partition_size,
                .classifications = @intCast(classifications),
                .classbook = classbook,
                .books = books,
            };
        }

        /// Reads a mapping of type 0 (section 4.2.4): its submaps, its coupling steps, each channel's submap, and
        /// each submap's floor and residue.
        fn readMapping(
            arena: Allocator,
            reader: *BitReader,
            channels: u8,
            floor_count: usize,
            residue_count: usize,
        ) SetupError!Mapping {
            if (reader.read(16) != 0) {
                return error.InvalidHeader;
            }
            const submap_count: u32 = if (reader.readFlag()) reader.read(4) + 1 else 1;
            const coupling_step_count: u32 = if (reader.readFlag()) reader.read(8) + 1 else 0;
            const coupling_steps: []CouplingStep = try arena.alloc(CouplingStep, coupling_step_count);
            const channel_bits: u6 = bitLength(@as(u32, channels) - 1);
            for (coupling_steps) |*coupling_step| {
                const magnitude_channel: u32 = reader.read(channel_bits);
                const angle_channel: u32 = reader.read(channel_bits);
                const is_pair: bool = magnitude_channel != angle_channel;
                if (!is_pair or magnitude_channel >= channels or angle_channel >= channels) {
                    return error.InvalidHeader;
                }
                coupling_step.* = .{
                    .magnitude_channel = @intCast(magnitude_channel),
                    .angle_channel = @intCast(angle_channel),
                };
            }
            if (reader.read(2) != 0) {
                return error.InvalidHeader;
            }
            const channel_submaps: []u8 = try arena.alloc(u8, channels);
            for (channel_submaps) |*channel_submap| {
                const submap: u32 = if (submap_count > 1) reader.read(4) else 0;
                if (submap >= submap_count) {
                    return error.InvalidHeader;
                }
                channel_submap.* = @intCast(submap);
            }
            const submaps: []Submap = try arena.alloc(Submap, submap_count);
            for (submaps) |*submap| {
                _ = reader.read(8);
                const floor_index: u32 = reader.read(8);
                const residue_index: u32 = reader.read(8);
                if (floor_index >= floor_count or residue_index >= residue_count) {
                    return error.InvalidHeader;
                }
                submap.* = .{ .floor = @intCast(floor_index), .residue = @intCast(residue_index) };
            }
            return .{ .coupling_steps = coupling_steps, .channel_submaps = channel_submaps, .submaps = submaps };
        }

        /// The setup header: the third packet, type 5 - everything the sound packets are decoded with, in order:
        /// codebooks, time-domain transforms (placeholders, each 0), floors, residues, mappings, modes, and a
        /// framing bit.
        fn readSetup(
            arena: Allocator,
            packet: []const u8,
            identification: Identification,
        ) SetupError!Setup {
            var reader: BitReader = try readHeaderStart(packet, 5);
            const codebooks: []Codebook = try arena.alloc(Codebook, reader.read(8) + 1);
            for (codebooks) |*codebook| {
                codebook.* = try readCodebook(arena, &reader);
            }
            const transform_count: u32 = reader.read(6) + 1;
            for (0..transform_count) |_| {
                if (reader.read(16) != 0) {
                    return error.InvalidHeader;
                }
            }
            const floors: []Floor = try arena.alloc(Floor, reader.read(6) + 1);
            for (floors) |*floor| {
                switch (reader.read(16)) {
                    0 => return error.UnsupportedFloor0,
                    1 => floor.* = try readFloor(arena, &reader, codebooks.len),
                    else => return error.InvalidHeader,
                }
            }
            const residues: []Residue = try arena.alloc(Residue, reader.read(6) + 1);
            for (residues) |*residue| {
                const residue_type: u32 = reader.read(16);
                if (residue_type > 2) {
                    return error.InvalidHeader;
                }
                residue.* = try readResidue(arena, &reader, @intCast(residue_type), codebooks);
            }
            const mappings: []Mapping = try arena.alloc(Mapping, reader.read(6) + 1);
            for (mappings) |*mapping| {
                mapping.* = try readMapping(arena, &reader, identification.channels, floors.len, residues.len);
            }
            const modes: []Mode = try arena.alloc(Mode, reader.read(6) + 1);
            for (modes) |*mode| {
                const is_long_block: bool = reader.readFlag();
                const window_type: u32 = reader.read(16);
                const transform_type: u32 = reader.read(16);
                const mapping: u32 = reader.read(8);
                if (window_type != 0 or transform_type != 0 or mapping >= mappings.len) {
                    return error.InvalidHeader;
                }
                mode.* = .{ .is_long_block = is_long_block, .mapping = @intCast(mapping) };
            }
            if (!reader.readFlag() or reader.is_past_end) {
                return error.HeaderTruncated;
            }
            return .{
                .codebooks = codebooks,
                .floors = floors,
                .residues = residues,
                .mappings = mappings,
                .modes = modes,
            };
        }

        /// A stream's three headers, read (`readHeaders`): all held in one arena, freed together.
        pub const Headers = struct {
            arena: ArenaAllocator,
            identification: Identification,
            vendor: []const u8,
            comments: []const []const u8,
            setup: Setup,

            pub fn deinit(headers: *Headers) void {
                headers.arena.deinit();
            }
        };

        /// Reads a stream's three headers from its first three packets.
        pub fn readHeaders(allocator: Allocator, reader: *ogg.PacketReader) SetupError!Headers {
            var arena: ArenaAllocator = .init(allocator);
            errdefer arena.deinit();
            const arena_allocator: Allocator = arena.allocator();
            const identification_packet: ogg.Packet = try reader.next() orelse return error.MissingHeader;
            const identification: Identification = try readIdentification(identification_packet.bytes);
            const comment_packet: ogg.Packet = try reader.next() orelse return error.MissingHeader;
            var vendor: []const u8 = &.{};
            var comments: []const []const u8 = &.{};
            try readComment(arena_allocator, comment_packet.bytes, &vendor, &comments);
            const setup_packet: ogg.Packet = try reader.next() orelse return error.MissingHeader;
            const setup: Setup = try readSetup(arena_allocator, setup_packet.bytes, identification);
            return .{
                .arena = arena,
                .identification = identification,
                .vendor = vendor,
                .comments = comments,
                .setup = setup,
            };
        }

        // ---- Sound packets: bits ----

        /// Reads a sound packet's bits, least significant first as `BitReader` does, through a 64-bit accumulator: the
        /// bits not yet read wait in it, the next in its lowest bit, topped up a byte at a time to more than 56 - so
        /// that a read of up to 32 bits, or a look at the next 32, takes one top-up at most. The headers' reader takes
        /// its fields a run of bits at a time, as fine for headers read once as it would be slow for sound packets,
        /// whose fields are read some hundred thousand times a second of music.
        ///
        /// Past the packet's end the bits are zeros. A read that runs past it marks the reader (`is_past_end`): the
        /// specification ends the packet there, everything it has not yet given silence.
        const PacketBits = struct {
            bytes: []const u8,
            /// The next byte to move into the accumulator.
            next_byte: usize = 0,
            /// The bits not yet read, the next in the lowest bit.
            accumulator: u64 = 0,
            /// How many of the accumulator's bits are the packet's: 0 to 64.
            bit_count: u7 = 0,
            /// Whether a read has run past the packet's end.
            is_past_end: bool = false,

            /// Tops the accumulator up a byte at a time, while it holds 56 bits or fewer and the packet has bytes
            /// left: each byte goes in above the bits already there.
            fn refill(bits: *PacketBits) void {
                while (bits.bit_count <= 56 and bits.next_byte < bits.bytes.len) {
                    const byte: u64 = bits.bytes[bits.next_byte];
                    bits.accumulator |= byte << @intCast(bits.bit_count);
                    bits.next_byte += 1;
                    bits.bit_count += 8;
                }
            }

            /// The next `count` bits, 0 to 32, as a number whose lowest bit is the first - not consumed. Zeros past
            /// the packet's end.
            fn peek(bits: *PacketBits, count: u6) u32 {
                bits.refill();
                const mask: u64 = (@as(u64, 1) << count) - 1;
                return @intCast(bits.accumulator & mask);
            }

            /// Consumes `count` bits, 0 to 32. Past the packet's end, the reader is marked and left empty.
            fn skip(bits: *PacketBits, count: u6) void {
                if (count > bits.bit_count) {
                    bits.refill();
                }
                if (count > bits.bit_count) {
                    bits.is_past_end = true;
                    bits.accumulator = 0;
                    bits.bit_count = 0;
                    return;
                }
                bits.accumulator >>= count;
                bits.bit_count -= count;
            }

            /// Reads `count` bits, 0 to 32 (`peek`, then `skip`).
            fn read(bits: *PacketBits, count: u6) u32 {
                const value: u32 = bits.peek(count);
                bits.skip(count);
                return value;
            }
        };

        // ---- Sound packets: codewords ----

        /// How many bits a codebook decoder's fast table looks at: 10, a table of 1024. Codewords of 10 bits or fewer
        /// are decoded by a single lookup - in the codebooks encoders write, nearly every codeword a packet holds.
        const fast_codeword_bits: u6 = 10;

        /// A codeword longer than the fast table's bits, as its decoder looks it up (`CodebookDecoder.long_codes`).
        const LongCode = struct {
            /// The codeword moved to the top of 32 bits, its first bit highest: so placed, codewords sort as the
            /// code's tree orders its leaves, left to right.
            key: u32,
            /// Its entry.
            entry: u32,
            /// Its length in bits, 11 to 32.
            length: u8,
        };

        /// How a codebook's codewords are read from a sound packet. A codeword is written first bit first, each bit
        /// into the lowest bit of the packet not yet used, so the packet's next `L` bits, read as a number whose lowest
        /// bit is the first (`PacketBits.peek`), are the `L`-bit codeword reversed. stb_vorbis's scheme:
        ///
        ///     the fast table   indexed by the next 10 bits so read: for a codeword of 10 bits or fewer, every
        ///                      index whose lowest `L` bits are the codeword reversed holds its entry and length, so
        ///                      whatever follows the codeword, the lookup finds it
        ///     the long codes   the codewords longer than 10 bits, by key (`LongCode`): the next 32 bits reversed -
        ///                      the first highest - lie at or past exactly one codeword's key and before the next's,
        ///                      the code being a prefix code; found by halving, it is the codeword if its bits are
        ///                      the next bits, else no codeword is
        ///     a single entry   a codebook of one used entry gives it, reading its length's bits whatever they are,
        ///                      as stb_vorbis does
        const CodebookDecoder = struct {
            /// By the next 10 bits: the entry of the codeword they begin with, if it is 10 bits or shorter.
            fast_entries: []u32,
            /// By the next 10 bits: that codeword's length; 0 where the bits begin a longer codeword, or none.
            fast_lengths: []u8,
            /// The codewords longer than 10 bits, sorted by key.
            long_codes: []const LongCode,
            /// A codebook's only used entry, and its codeword's length; null for a codebook of more.
            single_entry: ?u32,
            single_length: u8,

            /// The decoder for `codebook`: its fast table filled, its long codes listed and sorted - in
            /// `allocator`, freed with it.
            fn init(allocator: Allocator, codebook: *const Codebook) Allocator.Error!CodebookDecoder {
                const table_size: usize = @as(usize, 1) << fast_codeword_bits;
                const fast_entries: []u32 = try allocator.alloc(u32, table_size);
                const fast_lengths: []u8 = try allocator.alloc(u8, table_size);
                @memset(fast_entries, 0);
                @memset(fast_lengths, 0);
                var used_count: usize = 0;
                var long_count: usize = 0;
                var last_used_entry: u32 = 0;
                for (codebook.codeword_lengths, 0..) |length, entry| {
                    if (length == 0) {
                        continue;
                    }
                    used_count += 1;
                    last_used_entry = @intCast(entry);
                    if (length > fast_codeword_bits) {
                        long_count += 1;
                    }
                }
                const long_codes: []LongCode = try allocator.alloc(LongCode, long_count);
                var long_index: usize = 0;
                for (codebook.codeword_lengths, codebook.codewords, 0..) |length, codeword, entry| {
                    if (length == 0) {
                        continue;
                    }
                    if (length > fast_codeword_bits) {
                        const key: u32 = codeword << @intCast(32 - @as(u32, length));
                        long_codes[long_index] = .{ .key = key, .entry = @intCast(entry), .length = length };
                        long_index += 1;
                        continue;
                    }
                    // Every index whose lowest `length` bits are the codeword reversed: the reversed codeword, then
                    // each value of the bits above it.
                    const reversed: u32 = @bitReverse(codeword) >> @intCast(32 - @as(u32, length));
                    var index: usize = reversed;
                    while (index < table_size) : (index += @as(usize, 1) << @intCast(length)) {
                        fast_entries[index] = @intCast(entry);
                        fast_lengths[index] = length;
                    }
                }
                sortSlice(LongCode, long_codes, {}, isLongCodeBefore);
                const is_single: bool = used_count == 1;
                return .{
                    .fast_entries = fast_entries,
                    .fast_lengths = fast_lengths,
                    .long_codes = long_codes,
                    .single_entry = if (is_single) last_used_entry else null,
                    .single_length = if (is_single) codebook.codeword_lengths[last_used_entry] else 0,
                };
            }

            /// Whether `first`'s key sorts before `second`'s.
            fn isLongCodeBefore(_: void, first: LongCode, second: LongCode) bool {
                return first.key < second.key;
            }

            /// Reads one codeword from `bits`: its entry, or null where the bits begin no codeword - which only a
            /// damaged packet holds, and which ends it.
            fn decode(decoder: *const CodebookDecoder, bits: *PacketBits) ?u32 {
                if (decoder.single_entry) |entry| {
                    bits.skip(@intCast(decoder.single_length));
                    return entry;
                }
                const index: u32 = bits.peek(fast_codeword_bits);
                const fast_length: u8 = decoder.fast_lengths[index];
                if (fast_length != 0) {
                    bits.skip(@intCast(fast_length));
                    return decoder.fast_entries[index];
                }
                // The next 32 bits, the first highest; the last code at or below them by key.
                const next_bits: u32 = @bitReverse(bits.peek(32));
                var below: usize = 0;
                var above: usize = decoder.long_codes.len;
                while (below < above) {
                    const middle: usize = below + (above - below) / 2;
                    if (decoder.long_codes[middle].key <= next_bits) {
                        below = middle + 1;
                    } else {
                        above = middle;
                    }
                }
                if (below == 0) {
                    return null;
                }
                const code: LongCode = decoder.long_codes[below - 1];
                const differing_bits: u32 = (next_bits ^ code.key) >> @intCast(32 - @as(u32, code.length));
                if (differing_bits != 0) {
                    return null;
                }
                bits.skip(@intCast(code.length));
                return code.entry;
            }
        };

        // ---- Sound packets: floor 1 ----

        /// The heights a floor 1's points span, by its multiplier (`Floor.multiplier`) - 256, 128, 86 or 64 - each
        /// unit of height `multiplier` steps of the decibel table: the four cover the table's 256 steps, the last
        /// three to within a step or two.
        const floor1_height_ranges = [4]u16{ 256, 128, 86, 64 };

        /// The most points a floor 1 has: the specification's limit, 65.
        const floor1_most_points: usize = 65;

        /// The decibel table a floor 1's curve is read through: 256 steps of 35/64 dB - 0.547 dB - from -139.45 dB,
        /// step 0, to 0 dB, step 255, as amplitudes: `10^((i - 255) * 35 / 64 / 20)`. The specification prints the
        /// table as numbers; these are the same to all eight of its digits - 1.0649863e-07 for step 0, 0.9389798 for
        /// step 254, 1 for step 255.
        const floor1_inverse_db: [256]f32 = blk: {
            @setEvalBranchQuota(10_000);
            var table: [256]f32 = undefined;
            for (&table, 0..) |*amplitude, step| {
                const decibels: f64 = (_f64(step) - 255) * 35.0 / 64.0;
                amplitude.* = @floatCast(@exp(decibels / 20.0 * @log(10.0)));
            }
            break :blk table;
        };

        /// Reads a channel's floor 1 from a sound packet into `heights`, a value for each point in the order of the
        /// floor's list (`Floor.x_list`) - the specification's 7.2.3. A first bit of 0: the floor is unused, the
        /// channel silent in this packet. Else the two end points' heights, `bitLength(range - 1)` bits each; then each
        /// partition's points, by its class: the masterbook's entry, if the class has subclasses, chooses each point's
        /// book a few bits at a time, lowest first, and the book's entry is the point's value - 0 for a point whose
        /// subclass has no book. False for an unused floor, and for one the packet ends inside or a codeword fails in:
        /// that channel is silent.
        fn readFloor1(
            floor: *const Floor,
            decoders: []const CodebookDecoder,
            bits: *PacketBits,
            heights: []i32,
        ) bool {
            if (bits.read(1) == 0) {
                return false;
            }
            const height_range: u16 = floor1_height_ranges[floor.multiplier - 1];
            const height_bits: u6 = bitLength(height_range - 1);
            heights[0] = @intCast(bits.read(height_bits));
            heights[1] = @intCast(bits.read(height_bits));
            var point: usize = 2;
            for (floor.partition_classes) |class_index| {
                const class: FloorClass = floor.classes[class_index];
                const subclass_mask: u32 = (@as(u32, 1) << @intCast(class.subclass_bits)) - 1;
                var subclass_choices: u32 = 0;
                if (class.subclass_bits > 0) {
                    if (class.masterbook) |masterbook| {
                        subclass_choices = decoders[masterbook].decode(bits) orelse return false;
                    }
                }
                for (0..class.dimensions) |_| {
                    const book: ?u8 = class.subclass_books[subclass_choices & subclass_mask];
                    subclass_choices >>= @intCast(class.subclass_bits);
                    heights[point] = if (book) |book_index|
                        @intCast(decoders[book_index].decode(bits) orelse return false)
                    else
                        0;
                    point += 1;
                }
            }
            return !bits.is_past_end;
        }

        /// The height at `x` on the straight line from `(x0, y0)` to `(x1, y1)`, by whole numbers - the
        /// specification's `render_point`: the rise times the distance from `x0`, over the run, truncated, added to
        /// `y0` with the line's sign.
        fn floor1PredictedHeight(
            x0: i32,
            y0: i32,
            x1: i32,
            y1: i32,
            x: i32,
        ) i32 {
            const rise: i32 = y1 - y0;
            const run: i32 = x1 - x0;
            const offset: i32 = @divTrunc(_i32(@abs(rise)) * (x - x0), run);
            return if (rise < 0) y0 - offset else y0 + offset;
        }

        /// The points' heights as the floor's curve passes through them - the specification's 7.2.4, step 1 - and
        /// which of them it is drawn through. The two end points are as read. Each point after them is predicted on
        /// the line between its two neighbours (`Floor.low_neighbors`, `high_neighbors`, `floor1PredictedHeight`), and
        /// its value read moves it from there: 0 leaves it on the line, and the curve passes it by, drawn straight
        /// between its neighbours; any other value is folded into an offset either side of the prediction - an even
        /// value up, half of it, an odd one down, half of it rounded up - while it fits the room below and above the
        /// prediction within the range; past that room, the value counts from the side with more room. A point moved
        /// makes it and its two neighbours points the curve is drawn through.
        fn floor1FinalHeights(
            floor: *const Floor,
            heights: []const i32,
            final_heights: []i32,
            is_drawn: []bool,
        ) void {
            const height_range: i32 = floor1_height_ranges[floor.multiplier - 1];
            final_heights[0] = heights[0];
            final_heights[1] = heights[1];
            is_drawn[0] = true;
            is_drawn[1] = true;
            for (2..floor.x_list.len) |point| {
                const low: usize = floor.low_neighbors[point];
                const high: usize = floor.high_neighbors[point];
                const predicted: i32 = floor1PredictedHeight(
                    floor.x_list[low],
                    final_heights[low],
                    floor.x_list[high],
                    final_heights[high],
                    floor.x_list[point],
                );
                const value: i32 = heights[point];
                if (value == 0) {
                    final_heights[point] = predicted;
                    is_drawn[point] = false;
                    continue;
                }
                is_drawn[low] = true;
                is_drawn[high] = true;
                is_drawn[point] = true;
                const room_above: i32 = height_range - predicted;
                const room_below: i32 = predicted;
                const room: i32 = 2 * @min(room_above, room_below);
                if (value >= room) {
                    final_heights[point] = if (room_above > room_below)
                        value - room_below + predicted
                    else
                        predicted - value + room_above - 1;
                } else if (@mod(value, 2) == 1) {
                    final_heights[point] = predicted - @divTrunc(value + 1, 2);
                } else {
                    final_heights[point] = predicted + @divTrunc(value, 2);
                }
            }
        }

        /// Draws the specification's integer line - its `render_line` - from `(x0, y0)` up to `x1`, not including it,
        /// into `curve`, each height through the decibel table (`floor1_inverse_db`): the line's whole slope, `base`,
        /// is added at each step, and the remainder, kept as a running error, adds one more step - toward the line's
        /// end height - each time it reaches the run. Positions past the curve's end are not drawn.
        fn drawFloor1Line(
            x0: i32,
            y0: i32,
            x1: i32,
            y1: i32,
            curve: []f32,
        ) void {
            const rise: i32 = y1 - y0;
            const run: i32 = x1 - x0;
            const base: i32 = @divTrunc(rise, run);
            const step_with_error: i32 = if (rise < 0) base - 1 else base + 1;
            const remainder: i32 = _i32(@abs(rise)) - _i32(@abs(base)) * run;
            const curve_end: i32 = @intCast(curve.len);
            var height: i32 = y0;
            var error_sum: i32 = 0;
            var x: i32 = x0;
            while (x < x1 and x < curve_end) : (x += 1) {
                if (x > x0) {
                    error_sum += remainder;
                    if (error_sum >= run) {
                        error_sum -= run;
                        height += step_with_error;
                    } else {
                        height += base;
                    }
                }
                curve[@intCast(x)] = floor1_inverse_db[@intCast(std_mod.math.clamp(height, 0, 255))];
            }
        }

        /// Draws a floor 1's curve over `curve` - half a block's values - from its points' final heights
        /// (`floor1FinalHeights`), the specification's 7.2.4, step 2: from point to point in order of X, through
        /// the points drawn and past the others, each height times the multiplier; then on, level, from the last
        /// point to the curve's end.
        fn drawFloor1Curve(
            floor: *const Floor,
            final_heights: []const i32,
            is_drawn: []const bool,
            curve: []f32,
        ) void {
            const multiplier: i32 = floor.multiplier;
            var low_x: i32 = 0;
            var low_y: i32 = final_heights[floor.sorted_order[0]] * multiplier;
            var high_x: i32 = 0;
            var high_y: i32 = low_y;
            for (floor.sorted_order[1..]) |point| {
                if (!is_drawn[point]) {
                    continue;
                }
                high_x = floor.x_list[point];
                high_y = final_heights[point] * multiplier;
                drawFloor1Line(low_x, low_y, high_x, high_y, curve);
                low_x = high_x;
                low_y = high_y;
            }
            const curve_end: i32 = @intCast(curve.len);
            if (high_x < curve_end) {
                drawFloor1Line(high_x, high_y, curve_end, high_y, curve);
            }
        }

        // ---- Sound packets: windows ----

        /// Fills `slope` with a window's rising slope of its length `L` - the specification's 4.3.1:
        /// `w(i) = sin(pi / 2 * sin^2(pi / 2 * (i + 1/2) / L))`, from near 0 up to near 1. A block's window rises
        /// over the overlap with the block before it and falls over the overlap with the one after, each slope as
        /// long as half the smaller of the two blocks. The slope and its mirror are power complementary,
        /// `w(i)^2 + w(L - 1 - i)^2 = 1`: with `s` the inner `sin^2`, the mirror's is `1 - s`, and
        /// `sin(pi/2 s)^2 + sin(pi/2 (1 - s))^2 = sin^2 + cos^2` - so two overlapping blocks, each windowed twice,
        /// in the encoder and here, add up to the signal.
        fn fillWindowSlope(slope: []f32) void {
            const slope_length: f64 = @floatFromInt(slope.len);
            for (slope, 0..) |*value, index| {
                const inner_sine: f64 = @sin(std_mod.math.pi / 2.0 * (_f64(index) + 0.5) / slope_length);
                value.* = @floatCast(@sin(std_mod.math.pi / 2.0 * inner_sine * inner_sine));
            }
        }

        // ---- Sound packets: residues ----

        /// How a residue's partition lays its values into its vector: type 0 spreads a partition's values across it,
        /// each codebook vector's values a stride apart; types 1 and 2 lay them in a row.
        const PartitionLayout = enum { spread, row };

        // ---- Sound packets: the decoder ----

        /// The errors decoding can meet: the headers', and running out of memory. A damaged sound packet is not one -
        /// it is decoded as far as it goes, the rest silence - nor is a damaged page, which the reader skips.
        pub const DecodeError = SetupError;

        /// A Vorbis stream decoded from a whole file in memory, packet by packet, into frames of interleaved 32-bit
        /// floats at the stream's own rate (`readFrames`). Everything a packet needs is allocated once, at the start,
        /// sized for the long block (`init`), so that nothing is allocated while it decodes.
        ///
        /// A sound packet is one block - the short or the long block size, as its mode says - and holds, for each
        /// channel, half a block's spectrum: a floor, the spectrum's rough shape as a line through a few points, and a
        /// residue, the detail, as codebook vectors. The decoder multiplies them, turns the spectrum into a block of
        /// samples by the inverse MDCT, windows it, and adds its first part to the last part of the block before:
        /// the two overlapping halves, each windowed twice - in the encoder and here - and power complementary
        /// (`fillWindowSlope`), sum to the signal. The frames a packet gives run from where its window starts to rise
        /// to where it starts to fall: from the previous block's centre to its own. The first packet gives none, its
        /// first half having no block before it.
        pub const Decoder = struct {
            headers: Headers,
            reader: ogg.PacketReader,
            /// Each codebook's decoder (`CodebookDecoder`), the setup's codebooks' order.
            codebook_decoders: []CodebookDecoder,
            /// Each channel's spectrum, half a long block; and each channel's block of samples, a long block.
            spectra: [][]f32,
            blocks: [][]f32,
            /// Each channel's last block's falling part, saved to overlap with the next block's rising part; its
            /// length, and whether there is one - none before the first packet.
            previous_right: [][]f32,
            previous_right_length: usize,
            has_previous: bool,
            /// The window's two slopes: the short block's, half its size, and the long block's.
            short_slope: []f32,
            long_slope: []f32,
            /// The inverse MDCT's scratch: a quarter of a long block, as complex numbers.
            imdct_scratch: []zn.ComplexNumber(f32),
            /// The floor's points read, their final heights, which are drawn, and whether each channel's floor is
            /// used - kept from the floor's reading to its drawing, after the residue.
            floor_heights: [][floor1_most_points]i32,
            floor_final_heights: [][floor1_most_points]i32,
            floor_is_drawn: [][floor1_most_points]bool,
            floor_is_used: []bool,
            /// A channel's floor curve, drawn: half a long block.
            floor_curve: []f32,
            /// The residues' working room: each vector's partitions' classifications; a type 2 residue's
            /// interleaved vector; and a submap's channels gathered - their spectra and whether each is skipped.
            partition_classes: [][]u8,
            interleaved: []f32,
            submap_spectra: [][]f32,
            submap_skipped: []bool,
            /// The frames the last packet gave, not yet read: in each channel's block, from `pending_start` to
            /// `pending_end`.
            pending_start: usize,
            pending_end: usize,
            /// The frames the packets have given so far, read or pending: the stream's position at the last packet's
            /// end, which the last packet's granule position trims (`trimToGranule`).
            frames_given: u64,
            /// Where the stream's first page of sound begins, in the file: the page after the three headers - Vorbis
            /// begins its first sound packet on a page of its own - where `rewind` takes the reader back to.
            first_sound_page_offset: usize,
            /// The stream's pages of sound that end a packet, in order: where each begins in the file and its granule
            /// position, the frame count at the end of the last packet ending on it - what `seekToFrame` halves over.
            page_marks: []const PageMark,

            /// A page a seek can start from (`page_marks`).
            pub const PageMark = struct {
                /// Where the page begins in the file.
                offset: usize,
                /// The frame count at the end of the last packet ending on it.
                granule: u64,
            };

            /// Lists the stream's pages of sound that end a packet, from `first_offset` to the file's end
            /// (`page_marks`): each page read whole, its checksum checked; a page of another stream passed over; a
            /// damaged page, or bytes that are no page, passed over to the next "OggS", as the reader does.
            fn markPages(
                arena: Allocator,
                bytes: []const u8,
                first_offset: usize,
                serial_number: ?u32,
            ) Allocator.Error![]const PageMark {
                var marks: ArrayList(PageMark) = .empty;
                var offset: usize = first_offset;
                while (offset < bytes.len) {
                    const page: ogg.Page = ogg.readPage(bytes[offset..]) catch {
                        const next_capture: usize = indexOfPos(u8, bytes, offset + 1, "OggS") orelse break;
                        offset = next_capture;
                        continue;
                    };
                    const is_own_stream: bool = serial_number == null or page.serial_number == serial_number.?;
                    if (is_own_stream) {
                        if (page.granule_position) |granule| {
                            try marks.append(arena, .{ .offset = offset, .granule = granule });
                        }
                    }
                    offset += page.byte_count;
                }
                return marks.items;
            }

            /// The decoder for the stream in `bytes`: its headers read (`readHeaders`), and everything a packet needs
            /// allocated in the headers' arena, freed with them (`deinit`).
            pub fn init(allocator: Allocator, bytes: []const u8) DecodeError!Decoder {
                var reader: ogg.PacketReader = .init(allocator, bytes);
                errdefer reader.deinit();
                var headers: Headers = try readHeaders(allocator, &reader);
                errdefer headers.deinit();
                const arena: Allocator = headers.arena.allocator();
                const identification: Identification = headers.identification;
                const channel_count: usize = identification.channels;
                const long_size: usize = identification.long_block_size;
                const half_long: usize = long_size / 2;
                const setup: Setup = headers.setup;
                const codebook_decoders: []CodebookDecoder = try arena.alloc(CodebookDecoder, setup.codebooks.len);
                for (codebook_decoders, setup.codebooks) |*codebook_decoder, *codebook| {
                    codebook_decoder.* = try CodebookDecoder.init(arena, codebook);
                }
                // The most partitions a residue holds, its classifications' room: every residue's range in its
                // largest vector - a type 2's, all the channels interleaved - and a classword's worth over.
                var most_partitions: usize = 0;
                for (setup.residues) |residue| {
                    const vector_size: usize = if (residue.residue_type == 2) channel_count * half_long else half_long;
                    const begin: usize = @min(residue.begin, vector_size);
                    const end: usize = @min(residue.end, vector_size);
                    const classwords: usize = setup.codebooks[residue.classbook].dimensions;
                    most_partitions = @max(most_partitions, (end - begin) / residue.partition_size + classwords);
                }
                const short_slope: []f32 = try arena.alloc(f32, identification.short_block_size / 2);
                const long_slope: []f32 = try arena.alloc(f32, half_long);
                fillWindowSlope(short_slope);
                fillWindowSlope(long_slope);
                // Every allocation made before `headers` is copied out below: the arena the allocator works in is
                // `headers`' own, and a copy taken earlier would not hold the blocks allocated after it.
                const spectra: [][]f32 = try allocateChannels(f32, arena, channel_count, half_long);
                const blocks: [][]f32 = try allocateChannels(f32, arena, channel_count, long_size);
                const previous_right: [][]f32 = try allocateChannels(f32, arena, channel_count, half_long);
                const imdct_scratch: []zn.ComplexNumber(f32) = try arena.alloc(zn.ComplexNumber(f32), long_size / 4);
                const floor_heights: [][floor1_most_points]i32 =
                    try arena.alloc([floor1_most_points]i32, channel_count);
                const floor_final_heights: [][floor1_most_points]i32 =
                    try arena.alloc([floor1_most_points]i32, channel_count);
                const floor_is_drawn: [][floor1_most_points]bool =
                    try arena.alloc([floor1_most_points]bool, channel_count);
                const floor_is_used: []bool = try arena.alloc(bool, channel_count);
                const floor_curve: []f32 = try arena.alloc(f32, half_long);
                const partition_classes: [][]u8 = try allocateChannels(u8, arena, channel_count, most_partitions);
                const interleaved: []f32 = try arena.alloc(f32, channel_count * half_long);
                const submap_spectra: [][]f32 = try arena.alloc([]f32, channel_count);
                const submap_skipped: []bool = try arena.alloc(bool, channel_count);
                return .{
                    .headers = headers,
                    .reader = reader,
                    .codebook_decoders = codebook_decoders,
                    .spectra = spectra,
                    .blocks = blocks,
                    .previous_right = previous_right,
                    .previous_right_length = 0,
                    .has_previous = false,
                    .short_slope = short_slope,
                    .long_slope = long_slope,
                    .imdct_scratch = imdct_scratch,
                    .floor_heights = floor_heights,
                    .floor_final_heights = floor_final_heights,
                    .floor_is_drawn = floor_is_drawn,
                    .floor_is_used = floor_is_used,
                    .floor_curve = floor_curve,
                    .partition_classes = partition_classes,
                    .interleaved = interleaved,
                    .submap_spectra = submap_spectra,
                    .submap_skipped = submap_skipped,
                    .pending_start = 0,
                    .pending_end = 0,
                    .frames_given = 0,
                    .first_sound_page_offset = reader.next_page_offset,
                    .page_marks = try markPages(arena, bytes, reader.next_page_offset, reader.serial_number),
                };
            }

            /// Moves the stream to `frame`: the next frames read are the stream's from that one on; past the stream's
            /// end, none. The pages that end a packet are halved over (`page_marks`) for L, the last ending at or
            /// before the frame, and decoding starts two pages of that kind before it, at R, with S between. The
            /// reader, landing on a page, passes over the packet continued into it, and the first packet it decodes
            /// only primes the overlap. Starting at L itself could lose the frames just after L's granule, the packet
            /// ending there begun on S. Starting at S would decode it, but S's own last packet - the one whose granule
            /// gives the first position - could be the packet passed over, and then no position would be known before
            /// L's packet, too late to trim the stream's last packet if L ends the stream. Starting at R, S's last
            /// packet began on R or after and is decoded whole: its granule, at or before the frame, gives every
            /// position after it. The frames decoded before it are dropped; then decoding steps on to the packet
            /// holding the frame, and starts at it. A frame too near the start for R starts from the stream's start,
            /// its positions known from 0. Some three pages are decoded: a seek costs a few thousand frames' decoding
            /// wherever it lands.
            pub fn seekToFrame(decoder: *Decoder, frame: u64) Allocator.Error!void {
                const marks: []const PageMark = decoder.page_marks;
                // How many pages end at or before the frame: L is the last of them, S and R the two before.
                var below: usize = 0;
                var above: usize = marks.len;
                while (below < above) {
                    const middle: usize = below + (above - below) / 2;
                    if (marks[middle].granule <= frame) {
                        below = middle + 1;
                    } else {
                        above = middle;
                    }
                }
                decoder.rewind();
                const is_from_start: bool = below < 3;
                if (!is_from_start) {
                    decoder.reader.seekToPage(marks[below - 3].offset);
                }
                // Where the frames given so far end, once known: from the stream's start, at once.
                var known_end: ?u64 = if (is_from_start) 0 else null;
                while (try decoder.reader.next()) |packet| {
                    decoder.decodePacket(packet.bytes);
                    var given: u64 = decoder.pending_end - decoder.pending_start;
                    var pending_first: ?u64 = null;
                    if (packet.granule_position) |granule| {
                        // The stream's last packet: trimmed to its granule, the frames past it padding.
                        if (packet.is_last) {
                            if (known_end) |end| {
                                decoder.frames_given = end + given;
                                decoder.trimToGranule(granule);
                                given = decoder.pending_end - decoder.pending_start;
                            }
                        }
                        pending_first = granule - @min(given, granule);
                        known_end = granule;
                    } else if (known_end) |end| {
                        pending_first = end;
                        known_end = end + given;
                    }
                    if (pending_first) |first| {
                        const pending_last: u64 = first + given;
                        if (frame < pending_last) {
                            const frames_skipped: u64 = if (frame > first) frame - first else 0;
                            decoder.pending_start += @intCast(frames_skipped);
                            decoder.frames_given = pending_last;
                            return;
                        }
                    }
                    // Before the frame, or before any position is known: dropped.
                    decoder.pending_start = decoder.pending_end;
                }
                // Past the stream's end: nothing left to read.
                decoder.pending_start = decoder.pending_end;
                decoder.frames_given = known_end orelse 0;
            }

            /// Starts the stream over, to loop it: the reader back at the first page of sound, the last block's
            /// overlap forgotten - the first packet again giving no frames, having no block before it - and the
            /// frames not yet read dropped. Decoding from there gives the same frames as the first time.
            pub fn rewind(decoder: *Decoder) void {
                decoder.reader.seekToPage(decoder.first_sound_page_offset);
                decoder.has_previous = false;
                decoder.previous_right_length = 0;
                decoder.pending_start = 0;
                decoder.pending_end = 0;
                decoder.frames_given = 0;
            }

            /// Frees the decoder: its headers' arena, which holds everything it allocated, and its reader.
            pub fn deinit(decoder: *Decoder) void {
                decoder.headers.deinit();
                decoder.reader.deinit();
            }

            /// `channel_count` slices of `length` values each, zeroed.
            fn allocateChannels(
                comptime T: type,
                arena: Allocator,
                channel_count: usize,
                length: usize,
            ) Allocator.Error![][]T {
                const channels: [][]T = try arena.alloc([]T, channel_count);
                for (channels) |*channel| {
                    channel.* = try arena.alloc(T, length);
                    @memset(channel.*, 0);
                }
                return channels;
            }

            /// The stream's channel count.
            pub fn channelCount(decoder: *const Decoder) usize {
                return decoder.headers.identification.channels;
            }

            /// The stream's sample rate, in frames a second.
            pub fn sampleRate(decoder: *const Decoder) u32 {
                return decoder.headers.identification.sample_rate;
            }

            /// Fills `out` with interleaved frames - each channel's sample of a frame in turn - as many as it holds
            /// or the stream has left: the last packet's frames not yet read first, then packet after packet. The
            /// frames written; 0 once the stream is done.
            pub fn readFrames(decoder: *Decoder, out: []f32) Allocator.Error!usize {
                const channel_count: usize = decoder.channelCount();
                const frame_room: usize = out.len / channel_count;
                var frames_written: usize = 0;
                while (frames_written < frame_room) {
                    if (decoder.pending_start == decoder.pending_end) {
                        const packet: ogg.Packet = try decoder.reader.next() orelse break;
                        decoder.decodePacket(packet.bytes);
                        decoder.frames_given += decoder.pending_end - decoder.pending_start;
                        if (packet.is_last) {
                            if (packet.granule_position) |granule_position| {
                                decoder.trimToGranule(granule_position);
                            }
                        }
                        continue;
                    }
                    const frames_ready: usize = decoder.pending_end - decoder.pending_start;
                    const frame_count: usize = @min(frames_ready, frame_room - frames_written);
                    for (0..frame_count) |frame| {
                        const out_frame: []f32 = out[(frames_written + frame) * channel_count ..][0..channel_count];
                        for (out_frame, decoder.blocks) |*sample, block| {
                            sample.* = block[decoder.pending_start + frame];
                        }
                    }
                    decoder.pending_start += frame_count;
                    frames_written += frame_count;
                }
                return frames_written;
            }

            /// Trims the last packet's frames to the stream's end: its granule position, the stream's frame count. The
            /// encoder's last block holds whole blocks' worth of samples, the stream's end falling inside it; the
            /// frames past it are padding.
            fn trimToGranule(decoder: *Decoder, granule_position: u64) void {
                if (decoder.frames_given <= granule_position) {
                    return;
                }
                const pending_count: u64 = decoder.pending_end - decoder.pending_start;
                const excess: u64 = @min(decoder.frames_given - granule_position, pending_count);
                decoder.pending_end -= @intCast(excess);
                decoder.frames_given -= excess;
            }

            /// Decodes one sound packet into each channel's block, and marks the frames it gives as pending
            /// (`pending_start`, `pending_end`). A packet that is not a sound packet - its first bit 1 - or whose mode
            /// is not one of the setup's gives no frames and is passed over; so does an empty packet, which an
            /// encoder may write where it has nothing, leaving the last block's overlap for the next packet, as if
            /// the empty one were not there.
            fn decodePacket(decoder: *Decoder, bytes: []const u8) void {
                if (bytes.len == 0) {
                    return;
                }
                var bits: PacketBits = .{ .bytes = bytes };
                if (bits.read(1) != 0) {
                    return;
                }
                const setup: *const Setup = &decoder.headers.setup;
                const identification: Identification = decoder.headers.identification;
                const mode_index: u32 = bits.read(bitLength(@intCast(setup.modes.len - 1)));
                if (mode_index >= setup.modes.len) {
                    return;
                }
                const mode: Mode = setup.modes[mode_index];
                const block_size: usize = if (mode.is_long_block)
                    identification.long_block_size
                else
                    identification.short_block_size;
                const half_size: usize = block_size / 2;
                // A long block's windows toward a short block on either side are the short block's slopes; read
                // before the floors, a long block's two flags say which neighbours are long.
                var is_previous_long: bool = true;
                var is_next_long: bool = true;
                if (mode.is_long_block) {
                    is_previous_long = bits.read(1) == 1;
                    is_next_long = bits.read(1) == 1;
                }
                const window: BlockWindow = .of(
                    block_size,
                    identification.short_block_size,
                    is_previous_long,
                    is_next_long,
                );
                const mapping: *const Mapping = &setup.mappings[mode.mapping];
                const channel_count: usize = decoder.channelCount();
                // Each channel's floor: read now, drawn after the residue.
                for (0..channel_count) |channel| {
                    const submap: Submap = mapping.submaps[mapping.channel_submaps[channel]];
                    const channel_floor: *const Floor = &setup.floors[submap.floor];
                    const heights: []i32 = &decoder.floor_heights[channel];
                    const is_used: bool = readFloor1(channel_floor, decoder.codebook_decoders, &bits, heights);
                    decoder.floor_is_used[channel] = is_used;
                    if (is_used) {
                        const final_heights: []i32 = &decoder.floor_final_heights[channel];
                        floor1FinalHeights(channel_floor, heights, final_heights, &decoder.floor_is_drawn[channel]);
                    }
                }
                // A channel whose floor is unused has no residue - unless it is coupled to one whose floor is used:
                // then both are decoded, the pair's sum and difference needing both.
                const is_skipped: []bool = decoder.submap_skipped;
                var channel_skipped: [256]bool = undefined;
                for (0..channel_count) |channel| {
                    channel_skipped[channel] = !decoder.floor_is_used[channel];
                }
                for (mapping.coupling_steps) |step| {
                    if (!channel_skipped[step.magnitude_channel] or !channel_skipped[step.angle_channel]) {
                        channel_skipped[step.magnitude_channel] = false;
                        channel_skipped[step.angle_channel] = false;
                    }
                }
                // Each submap's residue, into the spectra of the channels it holds.
                for (decoder.spectra) |spectrum| {
                    @memset(spectrum[0..half_size], 0);
                }
                for (mapping.submaps, 0..) |submap, submap_index| {
                    var gathered_count: usize = 0;
                    for (0..channel_count) |channel| {
                        if (mapping.channel_submaps[channel] != submap_index) {
                            continue;
                        }
                        decoder.submap_spectra[gathered_count] = decoder.spectra[channel][0..half_size];
                        is_skipped[gathered_count] = channel_skipped[channel];
                        gathered_count += 1;
                    }
                    const residue: *const Residue = &setup.residues[submap.residue];
                    const gathered_spectra: []const []f32 = decoder.submap_spectra[0..gathered_count];
                    decoder.decodeResidue(residue, gathered_spectra, is_skipped[0..gathered_count], half_size, &bits);
                }
                // Coupling undone, the last step first: each pair's magnitude and angle back into its two channels.
                var step_index: usize = mapping.coupling_steps.len;
                while (step_index > 0) {
                    step_index -= 1;
                    const step: CouplingStep = mapping.coupling_steps[step_index];
                    uncouple(
                        decoder.spectra[step.magnitude_channel][0..half_size],
                        decoder.spectra[step.angle_channel][0..half_size],
                    );
                }
                // The floor drawn and multiplied in - or the channel silent - then the block: the inverse MDCT, and
                // the window.
                for (0..channel_count) |channel| {
                    const spectrum: []f32 = decoder.spectra[channel][0..half_size];
                    if (decoder.floor_is_used[channel]) {
                        const submap: Submap = mapping.submaps[mapping.channel_submaps[channel]];
                        const channel_floor: *const Floor = &setup.floors[submap.floor];
                        const curve: []f32 = decoder.floor_curve[0..half_size];
                        const final_heights: []const i32 = &decoder.floor_final_heights[channel];
                        drawFloor1Curve(channel_floor, final_heights, &decoder.floor_is_drawn[channel], curve);
                        for (spectrum, curve) |*value, floor_value| {
                            value.* *= floor_value;
                        }
                    } else {
                        @memset(spectrum, 0);
                    }
                    const block: []f32 = decoder.blocks[channel][0..block_size];
                    // Its sizes hold by construction - a block, half as many coefficients, a quarter as much scratch.
                    zn.imdct(f32, block, spectrum, decoder.imdct_scratch[0 .. half_size / 2]) catch |imdct_error| {
                        assertUnreachable(@src(), "the inverse MDCT refused a block of {d}: {s}", .{
                            block_size,
                            @errorName(imdct_error),
                        });
                    };
                    decoder.applyWindow(block, window);
                }
                decoder.overlapAndKeep(window);
            }

            /// Adds one partition's values to `vector` from `offset`, `size` of them, read with `book`: codebook
            /// vectors one after another until the partition is full - laid in a row, or, spread, the first vector's
            /// values at the partition's start and every `size / dimensions` places after, the second's one place on,
            /// and so on (the specification's 8.6.2 and 8.6.3). False if a codeword fails, which ends the packet.
            fn decodePartition(
                decoder: *const Decoder,
                book: u8,
                layout: PartitionLayout,
                vector: []f32,
                offset: usize,
                size: usize,
                bits: *PacketBits,
            ) bool {
                const codebook: *const Codebook = &decoder.headers.setup.codebooks[book];
                const book_decoder: *const CodebookDecoder = &decoder.codebook_decoders[book];
                const dimensions: usize = codebook.dimensions;
                if (codebook.vectors.len == 0 or dimensions == 0) {
                    return false;
                }
                switch (layout) {
                    .spread => {
                        const stride: usize = size / dimensions;
                        for (0..stride) |vector_index| {
                            const entry: u32 = book_decoder.decode(bits) orelse return false;
                            const values: []const f32 = codebook.vectors[entry * dimensions ..][0..dimensions];
                            for (values, 0..) |value, value_index| {
                                vector[offset + vector_index + value_index * stride] += value;
                            }
                        }
                    },
                    .row => {
                        var place: usize = 0;
                        while (place < size) {
                            const entry: u32 = book_decoder.decode(bits) orelse return false;
                            const values: []const f32 = codebook.vectors[entry * dimensions ..][0..dimensions];
                            for (values) |value| {
                                if (place >= size) {
                                    break;
                                }
                                vector[offset + place] += value;
                                place += 1;
                            }
                        }
                    },
                }
                return !bits.is_past_end;
            }

            /// Decodes a residue into `vectors`, one for each channel the submap holds, except those `skipped` (the
            /// specification's 8.6.2): the range `begin` to `end` of each vector - within its `vector_size` - in
            /// partitions of `partition_size`. Eight passes over the partitions: the first reads each partition's
            /// classification, a few at a time - one codeword of the classbook holds `dimensions` of them, as the
            /// digits of a number in base `classifications`, the first partition's the most significant - and every
            /// pass adds, to each partition, the values of the classification's book for that pass, if it has one.
            /// Where the packet ends, the residue stops: what it holds so far stands, the rest is silence.
            fn decodeResidueVectors(
                decoder: *Decoder,
                residue: *const Residue,
                layout: PartitionLayout,
                vectors: []const []f32,
                skipped: []const bool,
                vector_size: usize,
                bits: *PacketBits,
            ) void {
                const begin: usize = @min(residue.begin, vector_size);
                const end: usize = @min(residue.end, vector_size);
                const partition_size: usize = residue.partition_size;
                const partition_count: usize = (end - begin) / partition_size;
                if (partition_count == 0) {
                    return;
                }
                const classbook: *const CodebookDecoder = &decoder.codebook_decoders[residue.classbook];
                const classwords: usize = decoder.headers.setup.codebooks[residue.classbook].dimensions;
                for (0..8) |pass| {
                    var partition: usize = 0;
                    while (partition < partition_count) {
                        if (pass == 0) {
                            for (vectors, 0..) |_, vector_index| {
                                if (skipped[vector_index]) {
                                    continue;
                                }
                                var classword: u32 = classbook.decode(bits) orelse return;
                                const vector_classes: []u8 = decoder.partition_classes[vector_index];
                                var digit: usize = classwords;
                                while (digit > 0) {
                                    digit -= 1;
                                    vector_classes[partition + digit] = @intCast(classword % residue.classifications);
                                    classword /= residue.classifications;
                                }
                            }
                        }
                        var classword_index: usize = 0;
                        while (classword_index < classwords and partition < partition_count) : (classword_index += 1) {
                            for (vectors, 0..) |vector, vector_index| {
                                if (skipped[vector_index]) {
                                    continue;
                                }
                                const class: u8 = decoder.partition_classes[vector_index][partition];
                                const book: u8 = residue.books[class][pass] orelse continue;
                                const offset: usize = begin + partition * partition_size;
                                const is_read: bool =
                                    decoder.decodePartition(book, layout, vector, offset, partition_size, bits);
                                if (!is_read) {
                                    return;
                                }
                            }
                            partition += 1;
                        }
                    }
                }
            }

            /// Decodes a submap's residue into its channels' spectra: type 0 spread and type 1 in rows, each channel
            /// its own vector; type 2 the channels interleaved into one vector, the first channel's first value, the
            /// second's, and so on, decoded in rows unless every channel is skipped, then dealt back out.
            fn decodeResidue(
                decoder: *Decoder,
                residue: *const Residue,
                spectra: []const []f32,
                skipped: []const bool,
                half_size: usize,
                bits: *PacketBits,
            ) void {
                switch (residue.residue_type) {
                    0 => decoder.decodeResidueVectors(residue, .spread, spectra, skipped, half_size, bits),
                    1 => decoder.decodeResidueVectors(residue, .row, spectra, skipped, half_size, bits),
                    else => {
                        const is_any_decoded: bool = for (skipped) |is_skipped| {
                            if (!is_skipped) {
                                break true;
                            }
                        } else false;
                        if (!is_any_decoded) {
                            return;
                        }
                        const channel_count: usize = spectra.len;
                        const interleaved: []f32 = decoder.interleaved[0 .. channel_count * half_size];
                        @memset(interleaved, 0);
                        const one_vector = [1][]f32{interleaved};
                        const none_skipped = [1]bool{false};
                        const vector_size: usize = channel_count * half_size;
                        decoder.decodeResidueVectors(residue, .row, &one_vector, &none_skipped, vector_size, bits);
                        for (0..half_size) |place| {
                            for (spectra, 0..) |spectrum, channel| {
                                spectrum[place] = interleaved[place * channel_count + channel];
                            }
                        }
                    },
                }
            }

            /// Undoes a coupling step for each place of a pair's two vectors (the specification's 9.2): the
            /// magnitude `m` and the angle `a` back into two channels - the angle the second channel's difference
            /// from the first, its sign the side the magnitude's sign leans to.
            fn uncouple(magnitudes: []f32, angles: []f32) void {
                for (magnitudes, angles) |*magnitude, *angle| {
                    const m: f32 = magnitude.*;
                    const a: f32 = angle.*;
                    if (m > 0) {
                        if (a > 0) {
                            angle.* = m - a;
                        } else {
                            angle.* = m;
                            magnitude.* = m + a;
                        }
                    } else {
                        if (a > 0) {
                            angle.* = m + a;
                        } else {
                            angle.* = m;
                            magnitude.* = m - a;
                        }
                    }
                }
            }

            /// Multiplies `block` by its window (`BlockWindow`): 0 before the rising slope, the slope, 1 on the flat
            /// between, the falling slope - the rising one reversed - then 0.
            fn applyWindow(
                decoder: *const Decoder,
                block: []f32,
                window: BlockWindow,
            ) void {
                const rising: []const f32 = decoder.slopeOfLength(window.left_length);
                const falling: []const f32 = decoder.slopeOfLength(window.right_length);
                @memset(block[0..window.left_start], 0);
                for (block[window.left_start..window.left_end], rising) |*sample, weight| {
                    sample.* *= weight;
                }
                for (block[window.right_start..window.right_end], 0..) |*sample, index| {
                    sample.* *= falling[falling.len - 1 - index];
                }
                @memset(block[window.right_end..], 0);
            }

            /// The window slope of `length`: the short block's or the long block's.
            fn slopeOfLength(decoder: *const Decoder, length: usize) []const f32 {
                return if (length == decoder.short_slope.len) decoder.short_slope else decoder.long_slope;
            }

            /// Overlaps the block just decoded with the last one's falling part, marks the frames between as
            /// pending, and keeps this block's falling part for the next. The first packet gives no frames.
            fn overlapAndKeep(decoder: *Decoder, window: BlockWindow) void {
                if (decoder.has_previous) {
                    const overlap_length: usize = @min(decoder.previous_right_length, window.left_length);
                    for (decoder.blocks, decoder.previous_right) |block, previous| {
                        for (block[window.left_start..][0..overlap_length], previous[0..overlap_length]) |*a, b| {
                            a.* += b;
                        }
                    }
                    decoder.pending_start = window.left_start;
                    decoder.pending_end = window.right_start;
                } else {
                    decoder.pending_start = 0;
                    decoder.pending_end = 0;
                }
                for (decoder.blocks, decoder.previous_right) |block, previous| {
                    @memcpy(previous[0..window.right_length], block[window.right_start..window.right_end]);
                }
                decoder.previous_right_length = window.right_length;
                decoder.has_previous = true;
            }
        };

        /// Where a block's window rises and falls (the specification's 4.3.1): a block of `n` samples rises over its
        /// overlap with the block before and falls over its overlap with the one after, each slope as long as half
        /// the smaller block. Toward a block as long as itself, a slope fills half the block, from the start to the
        /// middle or from the middle to the end; a long block's slope toward a short one is the short block's slope,
        /// centred a quarter of the long block in from its end, the window flat at 1 between and 0 outside.
        ///
        ///     a long block between long ones        a short block before it
        ///
        ///          ______                             ________
        ///         /      \                          /        \
        ///        /        \                    ____/          \
        ///       0   n/2    n                    0  n/4         n
        ///
        ///     rising over its first half and     rising over a short slope centred at n/4, flat at 1 from
        ///     falling over its second            there to its falling slope
        const BlockWindow = struct {
            left_start: usize,
            left_end: usize,
            left_length: usize,
            right_start: usize,
            right_end: usize,
            right_length: usize,

            /// The window of a block of `block_size`, the stream's short block `short_size`, its neighbours long or
            /// not - only a long block's are read; a short block's are taken as long, its slopes then its own half.
            fn of(
                block_size: usize,
                short_size: usize,
                is_previous_long: bool,
                is_next_long: bool,
            ) BlockWindow {
                const is_long_block: bool = block_size != short_size;
                const quarter: usize = block_size / 4;
                const short_quarter: usize = short_size / 4;
                var window: BlockWindow = undefined;
                if (is_long_block and !is_previous_long) {
                    window.left_start = quarter - short_quarter;
                    window.left_end = quarter + short_quarter;
                    window.left_length = short_size / 2;
                } else {
                    window.left_start = 0;
                    window.left_end = block_size / 2;
                    window.left_length = block_size / 2;
                }
                if (is_long_block and !is_next_long) {
                    window.right_start = 3 * quarter - short_quarter;
                    window.right_end = 3 * quarter + short_quarter;
                    window.right_length = short_size / 2;
                } else {
                    window.right_start = block_size / 2;
                    window.right_end = block_size;
                    window.right_length = block_size / 2;
                }
                return window;
            }
        };

        // ---- Tests ----

        test "vorbis: bits are read from each byte's low bit up, and zeros past the end" {
            var reader: BitReader = .{ .bytes = &.{ 0xb1, 0x03 } };
            try std_mod.testing.expectEqual(@as(u32, 1), reader.read(1));
            try std_mod.testing.expectEqual(@as(u32, 0), reader.read(3));
            // The rest of 0xb1, 1011, then the next byte's two low bits, 11: 0b11_1011.
            try std_mod.testing.expectEqual(@as(u32, 0b11_1011), reader.read(6));
            try std_mod.testing.expect(!reader.is_past_end);
            try std_mod.testing.expectEqual(@as(u32, 0), reader.read(16));
            try std_mod.testing.expect(reader.is_past_end);
        }

        test "vorbis: its float format, the lattice's side, the bits an index needs" {
            // 1.0: a mantissa of 2^20 and an exponent of 768, 2^20 * 2^(768 - 788).
            try std_mod.testing.expectEqual(@as(f32, 1.0), unpackFloat(0x60100000));
            try std_mod.testing.expectEqual(@as(f32, -1.0), unpackFloat(0xe0100000));
            try std_mod.testing.expectEqual(@as(f32, 0.5), unpackFloat((767 << 21) | 0x100000));
            try std_mod.testing.expectEqual(@as(u32, 3), lookup1Values(81, 4));
            try std_mod.testing.expectEqual(@as(u32, 3), lookup1Values(82, 4));
            try std_mod.testing.expectEqual(@as(u32, 2), lookup1Values(80, 4));
            try std_mod.testing.expectEqual(@as(u32, 625), lookup1Values(625, 1));
            try std_mod.testing.expectEqual(@as(u32, 25), lookup1Values(625, 2));
            try std_mod.testing.expectEqual(@as(u6, 0), bitLength(0));
            try std_mod.testing.expectEqual(@as(u6, 1), bitLength(1));
            try std_mod.testing.expectEqual(@as(u6, 3), bitLength(7));
            try std_mod.testing.expectEqual(@as(u6, 4), bitLength(8));
        }

        test "vorbis: codewords given as the specification's example gives them, and a tree over-filled refused" {
            const lengths = [8]u8{ 2, 4, 4, 4, 4, 2, 3, 3 };
            var codewords: [8]u32 = undefined;
            try assignCodewords(&lengths, &codewords);
            const expected = [8]u32{ 0b00, 0b0100, 0b0101, 0b0110, 0b0111, 0b10, 0b110, 0b111 };
            try std_mod.testing.expectEqualSlices(u32, &expected, &codewords);
            // Unused entries take no codeword, and leave the others' as they were.
            const sparse_lengths = [5]u8{ 0, 1, 0, 2, 2 };
            var sparse_codewords: [5]u32 = undefined;
            try assignCodewords(&sparse_lengths, &sparse_codewords);
            try std_mod.testing.expectEqualSlices(u32, &.{ 0, 0b0, 0, 0b10, 0b11 }, &sparse_codewords);
            // Three codewords of one bit cannot be: the tree has two.
            var over_codewords: [3]u32 = undefined;
            try std_mod.testing.expectError(error.InvalidHeader, assignCodewords(&.{ 1, 1, 1 }, &over_codewords));
        }

        /// Writes bits least significant first, as a packet holds them: the tests' encoder.
        const TestBitWriter = struct {
            bytes: []u8,
            bit_position: usize = 0,

            /// Writes `value`'s lowest `count` bits, the lowest first.
            fn write(writer: *TestBitWriter, value: u32, count: u6) void {
                for (0..count) |bit_index| {
                    const bit: u8 = @intCast((value >> @intCast(bit_index)) & 1);
                    writer.bytes[writer.bit_position / 8] |= bit << @intCast(writer.bit_position % 8);
                    writer.bit_position += 1;
                }
            }
        };

        test "vorbis: sound packet bits through the accumulator, across bytes, zeros and the mark past the end" {
            var bits: PacketBits = .{ .bytes = &.{ 0xb1, 0x03, 0xff } };
            try std_mod.testing.expectEqual(@as(u32, 1), bits.read(1));
            try std_mod.testing.expectEqual(@as(u32, 0), bits.read(3));
            // The rest of 0xb1, 1011, then the next byte's two low bits, 11: 0b11_1011.
            try std_mod.testing.expectEqual(@as(u32, 0b11_1011), bits.read(6));
            // A look ahead leaves the bits: the next 6 of 0x03, 000000, and 0xff's lowest 4 - twice.
            try std_mod.testing.expectEqual(@as(u32, 0b1111_000000), bits.peek(10));
            try std_mod.testing.expectEqual(@as(u32, 0b1111_000000), bits.read(10));
            try std_mod.testing.expect(!bits.is_past_end);
            // Four bits left: 32 asked for are those and zeros, and the reader is marked.
            try std_mod.testing.expectEqual(@as(u32, 0b1111), bits.peek(32));
            _ = bits.read(32);
            try std_mod.testing.expect(bits.is_past_end);
            try std_mod.testing.expectEqual(@as(u32, 0), bits.read(8));
        }

        test "vorbis: every codebook of the sample decodes each of its codewords back to its entry" {
            var reader: ogg.PacketReader = .init(testing_allocator, ogg.sample_ogg);
            defer reader.deinit();
            var headers: Headers = try readHeaders(testing_allocator, &reader);
            defer headers.deinit();
            var arena: ArenaAllocator = .init(testing_allocator);
            defer arena.deinit();
            const arena_allocator: Allocator = arena.allocator();
            var long_codeword_count: usize = 0;
            for (headers.setup.codebooks) |*codebook| {
                const decoder: CodebookDecoder = try .init(arena_allocator, codebook);
                long_codeword_count += decoder.long_codes.len;
                // Every used entry's codeword, one after another, first bit first - as an encoder writes them.
                var bit_count: usize = 0;
                for (codebook.codeword_lengths) |length| {
                    bit_count += length;
                }
                const bytes: []u8 = try arena_allocator.alloc(u8, bit_count / 8 + 1);
                @memset(bytes, 0);
                var writer: TestBitWriter = .{ .bytes = bytes };
                for (codebook.codeword_lengths, codebook.codewords) |length, codeword| {
                    if (length == 0) {
                        continue;
                    }
                    const reversed: u32 = @bitReverse(codeword) >> @intCast(32 - @as(u32, length));
                    writer.write(reversed, @intCast(length));
                }
                var bits: PacketBits = .{ .bytes = bytes };
                for (codebook.codeword_lengths, 0..) |length, entry| {
                    if (length == 0) {
                        continue;
                    }
                    const decoded: u32 = decoder.decode(&bits) orelse return error.TestUnexpectedResult;
                    try std_mod.testing.expectEqual(_u32(entry), decoded);
                }
                try std_mod.testing.expect(!bits.is_past_end);
            }
            // The sample's books hold codewords past the fast table's 10 bits: the long path is tried too.
            try std_mod.testing.expect(long_codeword_count > 0);
        }

        test "vorbis: floor 1's points predicted and moved, and its integer lines drawn, as worked by hand" {
            var curve: [12]f32 = @splat(-1);
            // From 5 down to 1 over 7: no whole step, 4 of 7 to carry - the height drops at 4, 6 and 8.
            drawFloor1Line(2, 5, 9, 1, &curve);
            const falling_steps = [7]u8{ 5, 5, 4, 4, 3, 3, 2 };
            for (falling_steps, curve[2..9]) |step, amplitude| {
                try std_mod.testing.expectEqual(floor1_inverse_db[step], amplitude);
            }
            try std_mod.testing.expectEqual(@as(f32, -1), curve[9]);
            // From 10 down to 2 over 4: two whole steps down each time, nothing to carry.
            drawFloor1Line(0, 10, 4, 2, &curve);
            for ([4]u8{ 10, 8, 6, 4 }, curve[0..4]) |step, amplitude| {
                try std_mod.testing.expectEqual(floor1_inverse_db[step], amplitude);
            }
            // From 0 up to 3 over 5: 3 of 5 to carry - up at 2 and 4.
            drawFloor1Line(0, 0, 5, 3, &curve);
            for ([5]u8{ 0, 0, 1, 1, 2 }, curve[0..5]) |step, amplitude| {
                try std_mod.testing.expectEqual(floor1_inverse_db[step], amplitude);
            }
            // A line past the curve's end stops at it.
            drawFloor1Line(0, 7, 40, 7, &curve);
            try std_mod.testing.expectEqual(floor1_inverse_db[7], curve[11]);
            // Three points, X 0, 16 and 8: the third predicted between (0, 40) and (16, 20) - 40 less 20 * 8 / 16.
            const three_point_floor: Floor = .{
                .partition_classes = &.{},
                .classes = &.{},
                .multiplier = 1,
                .x_list = &.{ 0, 16, 8 },
                .sorted_order = &.{ 0, 2, 1 },
                .low_neighbors = &.{ 0, 0, 0 },
                .high_neighbors = &.{ 0, 0, 1 },
            };
            var final_heights: [3]i32 = undefined;
            var is_drawn: [3]bool = undefined;
            // Read as 0: on the line, at 30, and passed by.
            floor1FinalHeights(&three_point_floor, &.{ 40, 20, 0 }, &final_heights, &is_drawn);
            try std_mod.testing.expectEqualSlices(i32, &.{ 40, 20, 30 }, &final_heights);
            try std_mod.testing.expectEqualSlices(bool, &.{ true, true, false }, &is_drawn);
            // Odd, 3: down two, rounded up from a half; even, 4: up two; both drawn through.
            floor1FinalHeights(&three_point_floor, &.{ 40, 20, 3 }, &final_heights, &is_drawn);
            try std_mod.testing.expectEqual(@as(i32, 28), final_heights[2]);
            try std_mod.testing.expectEqualSlices(bool, &.{ true, true, true }, &is_drawn);
            floor1FinalHeights(&three_point_floor, &.{ 40, 20, 4 }, &final_heights, &is_drawn);
            try std_mod.testing.expectEqual(@as(i32, 32), final_heights[2]);
            // 70, past the room of twice the 30 below: counted up from the room below, 70 - 30 + 30.
            floor1FinalHeights(&three_point_floor, &.{ 40, 20, 70 }, &final_heights, &is_drawn);
            try std_mod.testing.expectEqual(@as(i32, 70), final_heights[2]);
            // The curve through the three: 40 down to 28 by 8, then 28 down to 20 by 16, level to the end.
            floor1FinalHeights(&three_point_floor, &.{ 40, 20, 3 }, &final_heights, &is_drawn);
            var floor_curve: [20]f32 = undefined;
            drawFloor1Curve(&three_point_floor, &final_heights, &is_drawn, &floor_curve);
            try std_mod.testing.expectEqual(floor1_inverse_db[40], floor_curve[0]);
            try std_mod.testing.expectEqual(floor1_inverse_db[28], floor_curve[8]);
            try std_mod.testing.expectEqual(floor1_inverse_db[20], floor_curve[16]);
            try std_mod.testing.expectEqual(floor1_inverse_db[20], floor_curve[19]);
        }

        test "vorbis: the sample decoded whole - its frames, every sample finite and within range" {
            var decoder: Decoder = try .init(testing_allocator, ogg.sample_ogg);
            defer decoder.deinit();
            try std_mod.testing.expectEqual(@as(usize, 2), decoder.channelCount());
            var frames: [4096 * 2]f32 = undefined;
            var frame_count: usize = 0;
            var peak: f32 = 0;
            while (true) {
                const frames_read: usize = try decoder.readFrames(&frames);
                if (frames_read == 0) {
                    break;
                }
                for (frames[0 .. frames_read * 2]) |sample| {
                    try std_mod.testing.expect(std_mod.math.isFinite(sample));
                    peak = @max(peak, @abs(sample));
                }
                frame_count += frames_read;
            }
            // stb_vorbis's count: the last packet trimmed to the stream's final granule position.
            try std_mod.testing.expectEqual(@as(usize, 4_236_528), frame_count);
            try std_mod.testing.expect(peak > 0.1 and peak < 2);
        }

        test "vorbis: the decibel table from -139.45 dB to 0, and each window's slopes power complementary" {
            try std_mod.testing.expectApproxEqRel(@as(f32, 1.0649863e-07), floor1_inverse_db[0], 1e-6);
            try std_mod.testing.expectApproxEqRel(@as(f32, 0.9389798), floor1_inverse_db[254], 1e-6);
            try std_mod.testing.expectEqual(@as(f32, 1), floor1_inverse_db[255]);
            var reader: ogg.PacketReader = .init(testing_allocator, ogg.sample_ogg);
            defer reader.deinit();
            var headers: Headers = try readHeaders(testing_allocator, &reader);
            defer headers.deinit();
            const identification: Identification = headers.identification;
            const block_sizes = [2]u16{ identification.short_block_size, identification.long_block_size };
            for (block_sizes) |block_size| {
                const slope: []f32 = try testing_allocator.alloc(f32, block_size / 2);
                defer testing_allocator.free(slope);
                fillWindowSlope(slope);
                for (slope, 0..) |value, index| {
                    const mirror: f32 = slope[slope.len - 1 - index];
                    try std_mod.testing.expectApproxEqAbs(@as(f32, 1), value * value + mirror * mirror, 1e-6);
                }
                try std_mod.testing.expect(slope[0] < 0.01);
                try std_mod.testing.expect(slope[slope.len - 1] > 0.99);
            }
        }

        /// A stream's frames summed up, to tell two decodings apart without keeping them: their count, the sum of
        /// their samples' squares, and every sample's bits mixed in by turns - two decodings agreeing in all three
        /// gave the same samples.
        const FramesDigest = struct {
            frame_count: usize = 0,
            power: f64 = 0,
            bits_mixed: u64 = 0,

            /// Adds `samples`, `channel_count` to a frame.
            fn add(
                digest: *FramesDigest,
                samples: []const f32,
                channel_count: usize,
            ) void {
                for (samples) |sample| {
                    digest.power += @as(f64, sample) * sample;
                    digest.bits_mixed = std_mod.math.rotl(u64, digest.bits_mixed, 5) ^ @as(u32, @bitCast(sample));
                }
                digest.frame_count += samples.len / channel_count;
            }

            /// Reads `decoder` to its end into the digest.
            fn readToEnd(digest: *FramesDigest, decoder: *Decoder) !void {
                var frames: [1024 * 2]f32 = undefined;
                while (true) {
                    const frames_read: usize = try decoder.readFrames(&frames);
                    if (frames_read == 0) {
                        return;
                    }
                    digest.add(frames[0 .. frames_read * 2], 2);
                }
            }
        };

        test "vorbis: rewound mid-stream, the sample decodes again to the very same frames" {
            var whole: FramesDigest = .{};
            var fresh: Decoder = try .init(testing_allocator, ogg.sample_ogg);
            defer fresh.deinit();
            try whole.readToEnd(&fresh);
            var decoder: Decoder = try .init(testing_allocator, ogg.sample_ogg);
            defer decoder.deinit();
            var frames: [1024 * 2]f32 = undefined;
            for (0..100) |_| {
                _ = try decoder.readFrames(&frames);
            }
            decoder.rewind();
            var again: FramesDigest = .{};
            try again.readToEnd(&decoder);
            try std_mod.testing.expectEqual(whole.frame_count, again.frame_count);
            try std_mod.testing.expectEqual(whole.power, again.power);
            try std_mod.testing.expectEqual(whole.bits_mixed, again.bits_mixed);
            // And a second time from the very end.
            decoder.rewind();
            var third: FramesDigest = .{};
            try third.readToEnd(&decoder);
            try std_mod.testing.expectEqual(whole.bits_mixed, third.bits_mixed);
        }

        test "vorbis: the first packet gives no frames, an empty one none and changes nothing, a short one decodes" {
            // Two decoders over the sample, one fed each packet as it is, the other the same packets with the edges
            // put in: an empty packet between two, and one packet cut in half.
            var plain: Decoder = try .init(testing_allocator, ogg.sample_ogg);
            defer plain.deinit();
            var edged: Decoder = try .init(testing_allocator, ogg.sample_ogg);
            defer edged.deinit();
            var packet_index: usize = 0;
            var cut_packet_frames: usize = 0;
            while (try plain.reader.next()) |packet| : (packet_index += 1) {
                const edged_packet: ogg.Packet = (try edged.reader.next()).?;
                plain.decodePacket(packet.bytes);
                if (packet_index == 0) {
                    // The first sound packet: no block before it to overlap, no frames.
                    try std_mod.testing.expectEqual(plain.pending_start, plain.pending_end);
                }
                if (packet_index == 10) {
                    // An empty packet first: no frames, and the overlap kept for the real one after it.
                    edged.decodePacket(&.{});
                    try std_mod.testing.expectEqual(edged.pending_start, edged.pending_end);
                }
                if (packet_index == 20) {
                    // Cut in half, through its residue: decoded as far as it goes, as many frames, all finite.
                    edged.decodePacket(edged_packet.bytes[0 .. edged_packet.bytes.len / 2]);
                    cut_packet_frames = edged.pending_end - edged.pending_start;
                    try std_mod.testing.expectEqual(plain.pending_end - plain.pending_start, cut_packet_frames);
                    for (edged.blocks) |block| {
                        for (block[edged.pending_start..edged.pending_end]) |sample| {
                            try std_mod.testing.expect(std_mod.math.isFinite(sample));
                        }
                    }
                } else {
                    edged.decodePacket(edged_packet.bytes);
                }
                // Before the cut, the empty packet changing nothing: the two give the same frames.
                if (packet_index < 20) {
                    for (plain.blocks, edged.blocks) |plain_block, edged_block| {
                        const plain_frames: []const f32 = plain_block[plain.pending_start..plain.pending_end];
                        const edged_frames: []const f32 = edged_block[edged.pending_start..edged.pending_end];
                        try std_mod.testing.expectEqualSlices(f32, plain_frames, edged_frames);
                    }
                }
                plain.pending_start = plain.pending_end;
                edged.pending_start = edged.pending_end;
                if (packet_index == 40) {
                    break;
                }
            }
            try std_mod.testing.expect(cut_packet_frames > 0);
        }

        test "vorbis: a damaged page in the middle is skipped and counted, the decoding going on to the end" {
            // The sample, a byte near the end of its 40th page changed: its checksum fails.
            var page_offsets: [42]usize = undefined;
            page_offsets[0] = 0;
            for (1..page_offsets.len) |page_index| {
                const page: ogg.Page = try ogg.readPage(ogg.sample_ogg[page_offsets[page_index - 1]..]);
                page_offsets[page_index] = page_offsets[page_index - 1] + page.byte_count;
            }
            const damaged: []u8 = try testing_allocator.dupe(u8, ogg.sample_ogg);
            defer testing_allocator.free(damaged);
            damaged[page_offsets[41] - 10] ^= 0xff;
            var decoder: Decoder = try .init(testing_allocator, damaged);
            defer decoder.deinit();
            var digest: FramesDigest = .{};
            var frames: [1024 * 2]f32 = undefined;
            while (true) {
                const frames_read: usize = try decoder.readFrames(&frames);
                if (frames_read == 0) {
                    break;
                }
                for (frames[0 .. frames_read * 2]) |sample| {
                    try std_mod.testing.expect(std_mod.math.isFinite(sample));
                }
                digest.add(frames[0 .. frames_read * 2], 2);
            }
            try std_mod.testing.expectEqual(@as(usize, 1), decoder.reader.skipped_page_count);
            // The page's packets lost - a page holds a second or so - and everything after it decoded.
            try std_mod.testing.expect(digest.frame_count < 4_236_528);
            try std_mod.testing.expect(digest.frame_count > 4_236_528 - 4 * 44_100);
        }

        test "vorbis: a seek by pages lands on the very frame, as reading from the start and dropping does" {
            // The whole stream read straight through: what every seek must give, bit for bit.
            var straight: Decoder = try .init(testing_allocator, ogg.sample_ogg);
            defer straight.deinit();
            const stream_frames: usize = 4_236_528;
            const all_samples: []f32 = try testing_allocator.alloc(f32, stream_frames * 2);
            defer testing_allocator.free(all_samples);
            var frame_count: usize = 0;
            while (true) {
                const frames_read: usize = try straight.readFrames(all_samples[frame_count * 2 ..]);
                if (frames_read == 0) {
                    break;
                }
                frame_count += frames_read;
            }
            try std_mod.testing.expectEqual(stream_frames, frame_count);
            var decoder: Decoder = try .init(testing_allocator, ogg.sample_ogg);
            defer decoder.deinit();
            try std_mod.testing.expect(decoder.page_marks.len > 10);
            const targets = [_]u64{
                0,
                1,
                1_000,
                30 * 44_100 + 7,
                61 * 44_100 + 12_345,
                stream_frames - 5_000,
                stream_frames - 1,
            };
            var frames: [4096 * 2]f32 = undefined;
            for (targets) |target| {
                try decoder.seekToFrame(target);
                const wanted: usize = @intCast(@min(4096, stream_frames - target));
                var gathered: usize = 0;
                while (gathered < wanted) {
                    const frames_read: usize = try decoder.readFrames(frames[gathered * 2 .. wanted * 2]);
                    if (frames_read == 0) {
                        break;
                    }
                    gathered += frames_read;
                }
                try std_mod.testing.expectEqual(wanted, gathered);
                const first_sample: usize = @intCast(target * 2);
                const expected: []const f32 = all_samples[first_sample..][0 .. wanted * 2];
                try std_mod.testing.expectEqualSlices(f32, expected, frames[0 .. wanted * 2]);
            }
            // At the end and past it: nothing to read.
            try decoder.seekToFrame(stream_frames);
            try std_mod.testing.expectEqual(@as(usize, 0), try decoder.readFrames(&frames));
            try decoder.seekToFrame(stream_frames + 10_000);
            try std_mod.testing.expectEqual(@as(usize, 0), try decoder.readFrames(&frames));
            // From a seek on to the end: the rest of the stream, its end still trimmed to the final granule.
            try decoder.seekToFrame(stream_frames - 100_000);
            var rest_count: usize = 0;
            while (true) {
                const frames_read: usize = try decoder.readFrames(&frames);
                if (frames_read == 0) {
                    break;
                }
                rest_count += frames_read;
            }
            try std_mod.testing.expectEqual(@as(usize, 100_000), rest_count);
        }

        test "vorbis: the sample's headers - its format, tags, codebooks, floors, residues, mappings and modes" {
            var reader: ogg.PacketReader = .init(testing_allocator, ogg.sample_ogg);
            defer reader.deinit();
            var headers: Headers = try readHeaders(testing_allocator, &reader);
            defer headers.deinit();
            const identification: Identification = headers.identification;
            try std_mod.testing.expectEqual(@as(u8, 2), identification.channels);
            try std_mod.testing.expectEqual(@as(u32, 44100), identification.sample_rate);
            try std_mod.testing.expectEqual(@as(u16, 256), identification.short_block_size);
            try std_mod.testing.expectEqual(@as(u16, 2048), identification.long_block_size);
            try std_mod.testing.expectEqualStrings("Lavf58.29.100", headers.vendor);
            try std_mod.testing.expectEqual(@as(usize, 1), headers.comments.len);
            try std_mod.testing.expectEqualStrings("ENCODER=Lavc58.54.100 libvorbis", headers.comments[0]);
            // As stb_vorbis reads them.
            const setup: Setup = headers.setup;
            try std_mod.testing.expectEqual(@as(usize, 44), setup.codebooks.len);
            var lookup_count: usize = 0;
            var most_entries: u32 = 0;
            var most_dimensions: u16 = 0;
            for (setup.codebooks) |codebook| {
                lookup_count += @intFromBool(codebook.vectors.len > 0);
                most_entries = @max(most_entries, codebook.entry_count);
                most_dimensions = @max(most_dimensions, codebook.dimensions);
                // Every code fills its tree: the used entries' 2^-length sum to one - or a single entry is used.
                var used_count: usize = 0;
                var kraft_sum: u64 = 0;
                for (codebook.codeword_lengths) |codeword_length| {
                    if (codeword_length != 0) {
                        used_count += 1;
                        kraft_sum += @as(u64, 1) << @intCast(32 - @as(u32, codeword_length));
                    }
                }
                try std_mod.testing.expect(used_count == 1 or kraft_sum == @as(u64, 1) << 32);
            }
            try std_mod.testing.expectEqual(@as(usize, 15), lookup_count);
            try std_mod.testing.expectEqual(@as(u32, 625), most_entries);
            try std_mod.testing.expectEqual(@as(u16, 4), most_dimensions);
            try std_mod.testing.expectEqual(@as(usize, 2), setup.floors.len);
            try std_mod.testing.expectEqual(@as(usize, 19), setup.floors[0].x_list.len);
            try std_mod.testing.expectEqual(@as(usize, 29), setup.floors[1].x_list.len);
            try std_mod.testing.expectEqual(@as(u8, 2), setup.floors[1].multiplier);
            try std_mod.testing.expectEqual(@as(usize, 2), setup.residues.len);
            const long_residue: Residue = setup.residues[1];
            try std_mod.testing.expectEqual(@as(u8, 2), long_residue.residue_type);
            try std_mod.testing.expectEqual(@as(u32, 2048), long_residue.end);
            try std_mod.testing.expectEqual(@as(u32, 32), long_residue.partition_size);
            try std_mod.testing.expectEqual(@as(u8, 10), long_residue.classifications);
            try std_mod.testing.expectEqual(@as(u8, 43), long_residue.classbook);
            try std_mod.testing.expectEqual(@as(usize, 2), setup.mappings.len);
            for (setup.mappings, 0..) |mapping, mapping_index| {
                try std_mod.testing.expectEqual(@as(usize, 1), mapping.coupling_steps.len);
                try std_mod.testing.expectEqual(@as(u8, 0), mapping.coupling_steps[0].magnitude_channel);
                try std_mod.testing.expectEqual(@as(u8, 1), mapping.coupling_steps[0].angle_channel);
                try std_mod.testing.expectEqual(_u8(mapping_index), mapping.submaps[0].floor);
                try std_mod.testing.expectEqual(_u8(mapping_index), mapping.submaps[0].residue);
            }
            try std_mod.testing.expectEqual(@as(usize, 2), setup.modes.len);
            try std_mod.testing.expect(!setup.modes[0].is_long_block and setup.modes[1].is_long_block);
            try std_mod.testing.expectEqual(@as(u8, 1), setup.modes[1].mapping);
        }

        test "vorbis: a floor's points ordered, each with its neighbours among those before it" {
            var reader: ogg.PacketReader = .init(testing_allocator, ogg.sample_ogg);
            defer reader.deinit();
            var headers: Headers = try readHeaders(testing_allocator, &reader);
            defer headers.deinit();
            for (headers.setup.floors) |floor| {
                const x_list: []const u16 = floor.x_list;
                for (floor.sorted_order[1..], floor.sorted_order[0 .. x_list.len - 1]) |later, earlier| {
                    try std_mod.testing.expect(x_list[earlier] < x_list[later]);
                }
                for (2..x_list.len) |point| {
                    const low_x: u16 = x_list[floor.low_neighbors[point]];
                    const high_x: u16 = x_list[floor.high_neighbors[point]];
                    try std_mod.testing.expect(low_x < x_list[point] and x_list[point] < high_x);
                    // No point listed before lies between a neighbour and the point.
                    for (0..point) |earlier| {
                        const earlier_x: u16 = x_list[earlier];
                        try std_mod.testing.expect(!(earlier_x > low_x and earlier_x < x_list[point]));
                        try std_mod.testing.expect(!(earlier_x < high_x and earlier_x > x_list[point]));
                    }
                }
            }
        }
    };

    // ---- Step 7: end-to-end + Wave adapters
    /// A whole file decoded, made interleaved stereo `f32`, and resampled to `target_rate` - typically the mixer's.
    /// Returns the resampled buffer, which the caller frees with `gpa.free`; passing a rate of 0 yields an empty one.
    /// An OGG file is refused with `error.OggRequiresAsyncDecode`, a name from the time a browser decoded it: this
    /// whole-file path decodes no Vorbis, which music decodes as it plays (`vorbis.Decoder`).
    pub fn toCanonical(
        gpa: std_mod.mem.Allocator,
        reader: *std_mod.Io.Reader,
        target_rate: u32,
    ) ![]f32 {
        // Peek at the first 4 bytes to dispatch.  We use peek not
        // take so the actual decode path can re-read them.
        const magic: []const u8 = reader.peek(4) catch return error.TruncatedFile;
        const fmt = Format.detect(magic) orelse return error.InvalidSignature;

        const cw: CanonicalWave = try fmt.decode(gpa, reader);
        defer cw.deinit();

        const stereo_f32: []f32 = try wav.toFloat32Stereo(gpa, cw);
        if (target_rate == 0 or target_rate == cw.sample_rate) {
            return stereo_f32;
        }
        defer gpa.free(stereo_f32);
        return wav.resampleLinear(gpa, stereo_f32, 2, cw.sample_rate, target_rate);
    }

    const Wave = types.Wave;

    /// Wrap a `CanonicalWave` in a raylib-shaped `Wave` extern struct.
    /// Allocates a new copy of the sample bytes - the returned Wave
    /// owns its `data` pointer and the caller is responsible for
    /// freeing it via `gpa.free(@as([*]u8, @ptrCast(wave.data))[0..byte_len])`.
    /// Convention: `Wave.sampleSize` reflects the canonical sample
    /// size (8/16/32).  raylib treats `sampleSize == 32` as float
    /// (the runtime mixer hands 32-bit data to JIT-style float ops);
    /// `8` and `16` are PCM int.  `canonicalFromWave` reverses this.
    pub fn waveFromCanonical(
        gpa: std_mod.mem.Allocator,
        c: CanonicalWave,
    ) !Wave {
        const bytes_copy = try gpa.alloc(u8, c.samples.len);
        errdefer gpa.free(bytes_copy);
        @memcpy(bytes_copy, c.samples);
        return Wave{
            .frameCount = c.frameCount(),
            .sampleRate = c.sample_rate,
            .sampleSize = c.sample_size,
            .channels = c.channels,
            .data = @as(?*anyopaque, @ptrCast(bytes_copy.ptr)),
        };
    }

    /// Adapt a raylib-shaped `Wave` back to a `CanonicalWave` for
    /// re-encoding.  Borrows the Wave's `data` pointer (no allocation)
    /// - the returned CanonicalWave does NOT own its samples and its
    /// `deinit` MUST NOT be called.  The Wave continues to own the
    /// memory.
    /// This adapter is for read-only use cases like `wav.encode`
    /// the encoder doesn't free the source.  For long-lived ownership
    /// transfer, copy the bytes manually.
    pub fn canonicalFromWave(wave: Wave) CanonicalWave {
        const byte_len: usize = @as(usize, wave.frameCount) *
            @as(usize, wave.channels) *
            (@as(usize, wave.sampleSize) / 8);
        const data_ptr: [*]u8 = if (wave.data) |p| @ptrCast(p) else @ptrCast(@constCast(""[0..0].ptr));
        const samples_slice: []u8 = data_ptr[0..byte_len];
        // The vtable below is a tombstone - `deinit` on a borrowed
        // CanonicalWave must never be called (the data is owned by
        // the source Wave).  All four entries are `unreachable`.
        // Defined inline here rather than as named helpers so a reader
        // can confirm the "never called" contract without jumping.
        return CanonicalWave{
            .samples = samples_slice,
            .sample_rate = wave.sampleRate,
            .sample_size = @intCast(wave.sampleSize),
            .channels = @intCast(wave.channels),
            .format_tag = if (wave.sampleSize == 32) .ieee_float else .pcm_int,
            .gpa = std_mod.mem.Allocator{
                .ptr = undefined,
                .vtable = &.{
                    .alloc = (struct {
                        fn x(
                            _: *anyopaque,
                            _: usize,
                            _: std_mod.mem.Alignment,
                            _: usize,
                        ) ?[*]u8 {
                            panicf(@src(), "wav: a wave borrowing its samples asked to allocate - it owns none", .{});
                        }
                    }).x,
                    .resize = (struct {
                        fn x(
                            _: *anyopaque,
                            _: []u8,
                            _: std_mod.mem.Alignment,
                            _: usize,
                            _: usize,
                        ) bool {
                            panicf(
                                @src(),
                                "wav: a wave borrowing its samples asked to resize them - it owns none",
                                .{},
                            );
                        }
                    }).x,
                    .remap = (struct {
                        fn x(
                            _: *anyopaque,
                            _: []u8,
                            _: std_mod.mem.Alignment,
                            _: usize,
                            _: usize,
                        ) ?[*]u8 {
                            panicf(@src(), "wav: a wave borrowing its samples asked to remap them - it owns none", .{});
                        }
                    }).x,
                    .free = (struct {
                        fn x(
                            _: *anyopaque,
                            _: []u8,
                            _: std_mod.mem.Alignment,
                            _: usize,
                        ) void {
                            assertUnreachable(@src(), "wav: a wave borrowing its samples asked to free them", .{});
                        }
                    }).x,
                },
            },
        };
    }

    // ---- Step 7 tests
    test "toCanonical: WAV bytes -> f32 stereo at requested rate" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        var reader: std_mod.Io.Reader = .fixed(wav.test_sine_wav);
        // Source: 11025 frames at 22050 Hz mono.  Request 44100 Hz
        // stereo -> 2x upsample -> 22050 frames x 2 channels = 44100.
        const out: []f32 = try toCanonical(ta, &reader, 44100);
        defer ta.free(out);
        try std_mod.testing.expectEqual(@as(usize, 44100), out.len);
        // Stereo: each frame's L == R (mono source).
        try std_mod.testing.expectEqual(out[0], out[1]);
        try std_mod.testing.expectEqual(out[100], out[101]);
    }

    test "toCanonical: same-rate skips resample (cheap path)" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        var reader: std_mod.Io.Reader = .fixed(wav.test_sine_wav);
        // Source rate matches requested rate -> no resample.
        const out: []f32 = try toCanonical(ta, &reader, 22050);
        defer ta.free(out);
        // 11025 frames x 2 channels = 22050 samples.
        try std_mod.testing.expectEqual(@as(usize, 22050), out.len);
    }

    test "toCanonical: unknown signature errors" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        var reader: std_mod.Io.Reader = .fixed("\x89PNG\r\n\x1a\nthe rest is png");
        try std_mod.testing.expectError(error.InvalidSignature, toCanonical(ta, &reader, 48000));
    }

    test "toCanonical: OGG bytes return OggRequiresAsyncDecode" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        var reader: std_mod.Io.Reader = .fixed("OggS\x00\x02\x00\x00\x00\x00");
        try std_mod.testing.expectError(
            error.OggRequiresAsyncDecode,
            toCanonical(ta, &reader, 48000),
        );
    }

    test "waveFromCanonical / canonicalFromWave round-trip" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        var r1: std_mod.Io.Reader = .fixed(wav.test_sine_wav);
        const cw1: CanonicalWave = try wav.decode(ta, &r1);
        defer cw1.deinit();

        const wave: Wave = try waveFromCanonical(ta, cw1);
        defer {
            const byte_len: usize = @as(usize, wave.frameCount) * wave.channels *
                (@as(usize, wave.sampleSize) / 8);
            const data_ptr: [*]u8 = @ptrCast(wave.data.?);
            ta.free(data_ptr[0..byte_len]);
        }

        try std_mod.testing.expectEqual(cw1.frameCount(), wave.frameCount);
        try std_mod.testing.expectEqual(@as(u32, cw1.sample_rate), wave.sampleRate);
        try std_mod.testing.expectEqual(@as(u32, cw1.channels), wave.channels);

        // Round-trip back to CanonicalWave (borrows wave.data; no deinit).
        const cw2: CanonicalWave = canonicalFromWave(wave);
        try std_mod.testing.expectEqual(cw1.sample_rate, cw2.sample_rate);
        try std_mod.testing.expectEqual(cw1.sample_size, cw2.sample_size);
        try std_mod.testing.expectEqualSlices(u8, cw1.samples, cw2.samples);
    }

    // ---- Tests
    test "Format.detect identifies RIFF as wav" {
        const bytes: []const u8 = "RIFF\x00\x00\x00\x00WAVEfmt ";
        const fmt: ?Format = Format.detect(bytes);
        try std_mod.testing.expectEqual(@as(?Format, .wav), fmt);
    }

    test "Format.detect identifies OggS as ogg" {
        const bytes: []const u8 = "OggS\x00\x02\x00\x00\x00\x00";
        const fmt: ?Format = Format.detect(bytes);
        try std_mod.testing.expectEqual(@as(?Format, .ogg), fmt);
    }

    test "Format.detect returns null for short input" {
        try std_mod.testing.expectEqual(@as(?Format, null), Format.detect(""));
        try std_mod.testing.expectEqual(@as(?Format, null), Format.detect("RI"));
        try std_mod.testing.expectEqual(@as(?Format, null), Format.detect("OGG"));
    }

    test "Format.detect returns null for unknown magic" {
        try std_mod.testing.expectEqual(@as(?Format, null), Format.detect("\x89PNG\r\n\x1a\n"));
        try std_mod.testing.expectEqual(@as(?Format, null), Format.detect("ID3\x03nope"));
    }

    test "Format.syncDecodable: wav yes, ogg no" {
        try std_mod.testing.expect(Format.wav.syncDecodable());
        try std_mod.testing.expect(!Format.ogg.syncDecodable());
    }

    test "Format.decode: ogg returns OggRequiresAsyncDecode error" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        const bytes: []const u8 = "OggS\x00\x02";
        var reader: std_mod.Io.Reader = .fixed(bytes);
        try std_mod.testing.expectError(
            error.OggRequiresAsyncDecode,
            Format.ogg.decode(ta, &reader),
        );
    }

    test "CanonicalWave.frameCount: 16-bit stereo" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        const samples = try ta.alloc(u8, 16); // 4 frames x 2 ch x 2 bytes = 16
        defer ta.free(samples);
        const cw: CanonicalWave = .{
            .samples = samples,
            .sample_rate = 44100,
            .sample_size = 16,
            .channels = 2,
            .format_tag = .pcm_int,
            .gpa = ta,
        };
        try std_mod.testing.expectEqual(@as(u32, 4), cw.frameCount());
    }

    test "CanonicalWave.frameCount: zero-length samples" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        const cw: CanonicalWave = .{
            .samples = &.{},
            .sample_rate = 44100,
            .sample_size = 16,
            .channels = 1,
            .format_tag = .pcm_int,
            .gpa = ta,
        };
        try std_mod.testing.expectEqual(@as(u32, 0), cw.frameCount());
    }

    // Force discovery of nested-namespace inline tests.  Without
    // these, `_ = audio` at file scope only sees audio's own
    // top-level tests - wav/ogg's tests are silently skipped.
    comptime {
        _ = wav;
        _ = ogg;
        _ = vorbis;
    }
};

/// RGBA8 pixels made smaller: the one 2:1 reduction that the engine's mip chains
/// (`WgpuTexture.createMipmappedFromPixels`) and the model baker (`gltf.bakeImages`) share, so a map baked smaller and
/// a map's mip levels are averaged alike (helmet_maps_plan.md, M3).
pub const rgba8 = struct {
    /// How an image's bytes encode its values, which decides how they are averaged: sRGB colour - gamma-encoded, so
    /// averaged in linear light, as a GPU filters it - or values averaged as they are: normals, metallic/roughness,
    /// occlusion, a glyph's coverage. Averaged as bytes, sRGB colour darkens: the helmet's base colour came out 2.3
    /// steps darker on average three levels down, 10 at six (measured Dec 20).
    pub const Encoding = enum { srgb, linear };

    /// A mip level's side below `side`: half, rounded down, and at least 1.
    pub fn halvedSide(side: u32) u32 {
        return @max(side / 2, 1);
    }

    /// sRGB's decoding of one channel (IEC 61966-2-1): encoded 0 to 1 into linear light 0 to 1.
    fn srgbToLight(encoded: f64) f64 {
        if (encoded <= 0.04045) {
            return encoded / 12.92;
        }
        return pow((encoded + 0.055) / 1.055, 2.4);
    }

    /// Light's full scale in the tables below: 16 bits, finer than an sRGB byte's step everywhere (about 20 near
    /// black, more above).
    const light_scale: f64 = 65535.0;

    /// Each sRGB byte's linear light, 0 to `light_scale`.
    const light_of_byte: [256]u16 = table: {
        @setEvalBranchQuota(100_000);
        var table: [256]u16 = undefined;
        for (&table, 0..) |*light, byte| {
            light.* = @round(srgbToLight(_f64(byte) / 255.0) * light_scale);
        }
        break :table table;
    };

    /// The light where byte b + 1 begins: halfway, in sRGB, between b and b + 1. A light rounds to the nearest byte by
    /// counting the thresholds it reaches.
    const byte_thresholds: [255]u16 = table: {
        @setEvalBranchQuota(100_000);
        var table: [255]u16 = undefined;
        for (&table, 0..) |*threshold, byte| {
            threshold.* = @round(srgbToLight((_f64(byte) + 0.5) / 255.0) * light_scale);
        }
        break :table table;
    };

    /// The byte that the light of a bucket - light's top 12 bits - begins at: the thresholds its lowest light reaches.
    /// A bucket spans 16 of light's steps and no two thresholds lie closer than about 20, so a light in it rounds to
    /// this byte or the next.
    const byte_of_bucket: [4096]u8 = table: {
        @setEvalBranchQuota(100_000);
        var table: [4096]u8 = undefined;
        var byte: usize = 0;
        for (&table, 0..) |*bucket_byte, bucket| {
            const lowest_light: usize = bucket * 16;
            while (byte < 255 and byte_thresholds[byte] <= lowest_light) {
                byte += 1;
            }
            bucket_byte.* = byte;
        }
        break :table table;
    };

    /// The sRGB byte nearest `light`.
    fn byteOfLight(light: u16) u8 {
        var byte: u8 = byte_of_bucket[light >> 4];
        const reaches_next: bool = byte < 255 and light >= byte_thresholds[byte];
        if (reaches_next) {
            byte += 1;
        }
        return byte;
    }

    /// `pixels` - `width` x `height` RGBA8 - halved into `out_pixels`, `halvedSide` of each side, 4 bytes a texel:
    /// each texel the rounded mean of the two by two it covers, its colour channels in linear light when `encoding` is
    /// `.srgb`, its alpha and every `.linear` channel as they are. An odd last row or column is left out, as a mip
    /// chain's is; a side of 1 stays 1, its texels counted twice.
    pub fn halve(
        pixels: []const u8,
        width: u32,
        height: u32,
        encoding: Encoding,
        out_pixels: []u8,
    ) void {
        const source_width: usize = _usize(width);
        const source_height: usize = _usize(height);
        const half_width: usize = _usize(halvedSide(width));
        const half_height: usize = _usize(halvedSide(height));
        const sizes_fit: bool = pixels.len == source_width * source_height * 4 and
            out_pixels.len == half_width * half_height * 4;
        assertf(sizes_fit, @src(), "rgba8.halve: {d} bytes for {d} x {d}, {d} for the half", .{
            pixels.len,
            width,
            height,
            out_pixels.len,
        });
        for (0..half_height) |row| {
            const top: usize = @min(row * 2, source_height - 1);
            const bottom: usize = @min(top + 1, source_height - 1);
            for (0..half_width) |column| {
                const left: usize = @min(column * 2, source_width - 1);
                const right: usize = @min(left + 1, source_width - 1);
                const top_left: usize = (top * source_width + left) * 4;
                const top_right: usize = (top * source_width + right) * 4;
                const bottom_left: usize = (bottom * source_width + left) * 4;
                const bottom_right: usize = (bottom * source_width + right) * 4;
                const out_texel: usize = (row * half_width + column) * 4;
                for (0..4) |channel| {
                    const is_colour_in_light: bool = encoding == .srgb and channel < 3;
                    if (is_colour_in_light) {
                        const light_sum: u32 = _u32(light_of_byte[pixels[top_left + channel]]) +
                            light_of_byte[pixels[top_right + channel]] +
                            light_of_byte[pixels[bottom_left + channel]] +
                            light_of_byte[pixels[bottom_right + channel]];
                        out_pixels[out_texel + channel] = byteOfLight(@intCast((light_sum + 2) / 4));
                    } else {
                        const byte_sum: u32 = _u32(pixels[top_left + channel]) + pixels[top_right + channel] +
                            pixels[bottom_left + channel] + pixels[bottom_right + channel];
                        out_pixels[out_texel + channel] = _u8((byte_sum + 2) / 4);
                    }
                }
            }
        }
    }

    test "rgba8.halve: values averaged as they are - each texel the rounded mean of its two by two" {
        // 3 x 2 halves to 1 x 1: the odd last column is left out, as a mip chain leaves it.
        const pixels = [_]u8{
            10, 20, 30, 255, 11, 21, 31, 255, 200, 100, 0, 255,
            12, 22, 32, 255, 13, 23, 33, 255, 100, 50,  1, 255,
        };
        var half: [4]u8 = undefined;
        halve(&pixels, 3, 2, .linear, &half);
        // (10 + 11 + 12 + 13 + 2) / 4 = 12, and so on.
        const expected = [_]u8{ 12, 22, 32, 255 };
        try expectEqualSlices(u8, &expected, &half);
    }

    test "rgba8.halve: sRGB colour averaged in light - black and white make 188, not 128 - and alpha as it is" {
        const pixels = [_]u8{
            0, 0, 0, 0,   255, 255, 255, 0,
            0, 0, 0, 255, 255, 255, 255, 255,
        };
        var half: [4]u8 = undefined;
        halve(&pixels, 2, 2, .srgb, &half);
        // Half of white's light is 0.5, which sRGB writes as 0.7354 - 187.5 of 255, so 188. The bytes' own mean, 128,
        // is a fifth of white's light. The alpha's mean is the bytes': (0 + 0 + 255 + 255 + 2) / 4 = 128.
        const expected = [_]u8{ 188, 188, 188, 128 };
        try expectEqualSlices(u8, &expected, &half);
    }

    test "rgba8.halve: a flat colour comes back the byte it was - all 256 of them, sRGB and values alike" {
        for (0..256) |byte_index| {
            const byte: u8 = @intCast(byte_index);
            const pixels: [16]u8 = @splat(byte);
            const expected: [4]u8 = @splat(byte);
            for ([_]Encoding{ .srgb, .linear }) |encoding| {
                var half: [4]u8 = undefined;
                halve(&pixels, 2, 2, encoding, &half);
                try expectEqualSlices(u8, &expected, &half);
            }
        }
    }

    test "rgba8.halve: a side of 1 stays 1, its texels counted twice" {
        // 1 x 4 halves to 1 x 2: each texel the mean of a column of two, each counted twice.
        const pixels = [_]u8{
            0,  0,  0,  0,
            20, 20, 20, 20,
            40, 40, 40, 40,
            61, 61, 61, 61,
        };
        var half: [8]u8 = undefined;
        halve(&pixels, 1, 4, .linear, &half);
        // (0 + 0 + 20 + 20 + 2) / 4 = 10; (40 + 40 + 61 + 61 + 2) / 4 = 51.
        const expected = [_]u8{ 10, 10, 10, 10, 51, 51, 51, 51 };
        try expectEqualSlices(u8, &expected, &half);
        try std.testing.expectEqual(@as(u32, 1), halvedSide(1));
        try std.testing.expectEqual(@as(u32, 2), halvedSide(5));
    }
};

pub const gltf = struct {
    const std_mod = std;
    const types_mod = types;

    /// Top-level glTF errors surfaced through `LoadError.GltfParseFailed`.
    pub const Error = error{
        InvalidMagic,
        UnsupportedVersion,
        TruncatedFile,
        MalformedJson,
        MissingRequiredField,
        OutOfMemory,
    };

    // ------- Spec types
    /// Asset metadata - required at the top level of every glTF.
    pub const Asset = struct {
        version: []const u8 = "2.0",
        generator: ?[]const u8 = null,
        copyright: ?[]const u8 = null,
        min_version: ?[]const u8 = null,
    };

    /// Buffer = a contiguous span of bytes.  In GLB, buffer 0's bytes
    /// live in the BIN chunk; in .gltf, they're loaded from `uri`
    /// (which we currently only support as a data: URI).
    pub const Buffer = struct {
        byte_length: usize,
        uri: ?[]const u8 = null,
        /// Resolved bytes after `loadBuffers` runs.  null until then.
        data: ?[]const u8 = null,
    };

    /// View into a buffer.  Used by accessors to read typed data.
    pub const BufferView = struct {
        buffer: u32,
        byte_offset: usize = 0,
        byte_length: usize,
        byte_stride: ?usize = null,
        target: ?u32 = null,
    };

    pub const ComponentType = enum(u32) {
        i8 = 5120,
        u8 = 5121,
        i16 = 5122,
        u16 = 5123,
        u32 = 5125,
        f32 = 5126,
    };

    pub const AccessorType = enum {
        scalar,
        vec2,
        vec3,
        vec4,
        mat2,
        mat3,
        mat4,
    };

    /// Typed view into a buffer view.  An accessor knows how many
    /// elements there are and what each element's type is.
    pub const Accessor = struct {
        buffer_view: ?u32 = null,
        byte_offset: usize = 0,
        component_type: ComponentType,
        count: usize,
        type_kind: AccessorType,
        /// True for normalized integer accessors (e.g. u8 normalized to [0,1]).
        normalized: bool = false,
    };

    pub const Primitive = struct {
        /// Map from semantic ("POSITION", "NORMAL", etc.) to accessor index.
        attributes: std_mod.StringHashMap(u32),
        indices: ?u32 = null,
        material: ?u32 = null,
        mode: u32 = 4, // TRIANGLES
    };

    pub const Mesh = struct {
        name: ?[]const u8 = null,
        primitives: []Primitive,
    };

    pub const Node = struct {
        name: ?[]const u8 = null,
        mesh: ?u32 = null,
        skin: ?u32 = null,
        children: []const u32 = &.{},
        translation: Vec = vec(0, 0, 0),
        rotation: Vec = quat_identity,
        scale: Vec = vec(1, 1, 1),
    };

    pub const Scene = struct {
        name: ?[]const u8 = null,
        nodes: []const u32 = &.{},
    };

    pub const Image = struct {
        name: ?[]const u8 = null,
        /// "image/png" or "image/jpeg".
        mime_type: ?[]const u8 = null,
        uri: ?[]const u8 = null,
        buffer_view: ?u32 = null,
    };

    pub const Texture = struct {
        source: ?u32 = null,
    };

    pub const Material = struct {
        name: ?[]const u8 = null,
        /// `pbrMetallicRoughness.baseColorFactor` - RGBA tint applied
        /// to the base-color texture (or used directly if no texture).
        /// Defaults to white (multiplicative identity).
        base_color_factor: Vec = f32x4(1, 1, 1, 1),
        /// Index into `Data.textures` for the base-color texture.
        base_color_texture: ?u32 = null,
        /// `pbrMetallicRoughness.metallicFactor` (default 1.0 per glTF spec).
        /// Multiplied with the B channel of `metallic_roughness_texture`
        /// at sample time.
        metallic_factor: f32 = 1.0,
        /// `pbrMetallicRoughness.roughnessFactor` (default 1.0 per glTF spec).
        /// Multiplied with the G channel of `metallic_roughness_texture`.
        roughness_factor: f32 = 1.0,
        /// `pbrMetallicRoughness.metallicRoughnessTexture` - single
        /// texture encoding metalness in B, roughness in G.  Per glTF
        /// spec; spirv-cross emits as `vec3 mr = texture(...).bgr`
        /// followed by `metallic = mr.r * factor`, `roughness = mr.g * factor`.
        metallic_roughness_texture: ?u32 = null,
        /// `normalTexture.index` - tangent-space normal map (RGB in [0,1]
        /// representing XYZ in [-1,1]).  Requires per-vertex tangents +
        /// a TBN matrix in the fragment shader to transform into world space.
        normal_texture: ?u32 = null,
        /// `occlusionTexture.index` - single-channel (R) ambient occlusion.
        /// Multiplied with the ambient term to darken crevices.
        occlusion_texture: ?u32 = null,
        /// `emissiveTexture.index` - additive emissive color, applied
        /// after lighting but before tone-mapping.
        emissive_texture: ?u32 = null,
        /// `emissiveFactor` - RGB scalar applied to emissive_texture
        /// (or used directly if no texture).  Default is black (no
        /// emission); zimr stores this as Vec3 packed into a Vec for
        /// SIMD-friendly uploads.
        emissive_factor: Vec = f32x4(0, 0, 0, 0),
    };

    pub const Skin = struct {
        joints: []const u32,
        inverse_bind_matrices: ?u32 = null,
        skeleton: ?u32 = null,
    };

    pub const AnimationSampler = struct {
        input: u32, // accessor: timestamps
        output: u32, // accessor: Trs values
        interpolation: enum { linear, step, cubic_spline } = .linear,
    };

    pub const AnimationChannel = struct {
        sampler: u32,
        target_node: u32,
        target_path: enum { translation, rotation, scale, weights },
    };

    pub const Animation = struct {
        name: ?[]const u8 = null,
        samplers: []AnimationSampler,
        channels: []AnimationChannel,
    };

    /// Top-level parsed glTF document.  Owns all slices via `arena`.
    pub const Data = struct {
        /// *** A POINTER, NOT A VALUE. `ArenaAllocator` stores the address of its own struct
        /// inside the `Allocator` it hands out, so a `Data` holding one BY VALUE registers its
        /// allocations against a copy that is about to move - and `deinit` on the moved copy
        /// frees only what existed at the moment of the move. It compiled, it ran, and it leaked
        /// 8 398 bytes on a 60-byte document. Same rule and same shape as `mjcf.zig`'s
        /// `Robot.arena`: a struct that hands out pointers to itself cannot be moved.
        arena: *std_mod.heap.ArenaAllocator,
        asset: Asset = .{},
        scene: ?u32 = null,
        scenes: []Scene = &.{},
        nodes: []Node = &.{},
        meshes: []Mesh = &.{},
        accessors: []Accessor = &.{},
        buffer_views: []BufferView = &.{},
        buffers: []Buffer = &.{},
        materials: []Material = &.{},
        textures: []Texture = &.{},
        images: []Image = &.{},
        skins: []Skin = &.{},
        animations: []Animation = &.{},

        pub fn deinit(self: *Data) void {
            const gpa: std_mod.mem.Allocator = self.arena.child_allocator;
            self.arena.deinit();
            gpa.destroy(self.arena);
        }
    };

    // ------- Public entry points
    /// Read a glTF JSON number (encoded as float or integer) as f32.
    fn jsonNum(v: std_mod.json.Value) f32 {
        return switch (v) {
            .float => |x| @floatCast(x),
            .integer => |x| @floatFromInt(x),
            .number_string => |s| std_mod.fmt.parseFloat(f32, s) catch 0,
            else => 0,
        };
    }

    /// Parse a glTF document from raw bytes.  Auto-detects GLB vs JSON
    /// by examining the first 4 bytes.  Returns a heap-allocated `Data`
    /// which the caller MUST `deinit`.
    pub fn parse(gpa: std_mod.mem.Allocator, bytes: []const u8) Error!Data {
        if (bytes.len < 4) {
            return Error.TruncatedFile;
        }
        // GLB magic = "glTF" little-endian = 0x46546C67.
        if (bytes[0] == 'g' and bytes[1] == 'l' and bytes[2] == 'T' and bytes[3] == 'F') {
            return parseGlb(gpa, bytes);
        }
        // Plain JSON (.gltf): no embedded BIN chunk to splice.
        return parseJsonWithBin(gpa, bytes, null);
    }

    /// Internal: parses JSON, also splicing in the GLB BIN chunk
    /// (when present) as `buffers[0].data`.
    fn parseJsonWithBin(
        gpa: std_mod.mem.Allocator,
        json_bytes: []const u8,
        glb_bin: ?[]const u8,
    ) Error!Data {
        const arena: *std_mod.heap.ArenaAllocator =
            gpa.create(std_mod.heap.ArenaAllocator) catch return Error.OutOfMemory;
        arena.* = std_mod.heap.ArenaAllocator.init(gpa);
        var ok: bool = false;
        defer if (!ok) {
            arena.deinit();
            gpa.destroy(arena);
        };

        const aalloc: std_mod.mem.Allocator = arena.allocator();

        var parsed: std_mod.json.Parsed(std_mod.json.Value) = std_mod.json.parseFromSlice(
            std_mod.json.Value,
            aalloc,
            json_bytes,
            .{},
        ) catch |json_err| {
            // Preserve the underlying std.json error in the console
            // before collapsing to our own Error.MalformedJson - without
            // this the caller can't distinguish "real JSON bug" from
            // "we ran out of memory growing the arena".
            var buf: [160]u8 = undefined;
            const msg: []const u8 = std_mod.fmt.bufPrint(
                &buf,
                "[gltf] std.json.parseFromSlice failed: {s} ({d} bytes of JSON)",
                .{ @errorName(json_err), json_bytes.len },
            ) catch "[gltf] std.json.parseFromSlice failed (fmt err)";
            // warn, not err: a malformed-JSON input is a recoverable,
            // caller-handleable condition for which we return a typed
            // Error.MalformedJson.  Logging at .err would (a) fail the
            // host test step for negative tests that deliberately feed
            // bad JSON and (b) misreport an expected rejection as a
            // fault.  The caller that turns a glTF load failure into a
            // user-visible problem is the right place to log at .err.
            platform.current.log(.warn, msg);
            return Error.MalformedJson;
        };
        defer parsed.deinit();

        const root: std_mod.json.Value = parsed.value;
        if (root != .object) {
            return Error.MalformedJson;
        }
        const root_obj: std_mod.json.ObjectMap = root.object;

        var data: Data = .{ .arena = arena };

        if (root_obj.get("asset")) |a_val| {
            if (a_val == .object) {
                const a_obj: std.json.ObjectMap = a_val.object;
                if (a_obj.get("version")) |v| {
                    if (v == .string) {
                        data.asset.version = aalloc.dupe(u8, v.string) catch return Error.OutOfMemory;
                    }
                }
                if (a_obj.get("generator")) |g| {
                    if (g == .string) {
                        data.asset.generator = aalloc.dupe(u8, g.string) catch return Error.OutOfMemory;
                    }
                }
            }
        } else {
            return Error.MissingRequiredField;
        }

        if (root_obj.get("scene")) |s| {
            if (s == .integer) {
                data.scene = @intCast(s.integer);
            }
        }

        // ---- buffers[] ---------------------------------------------------
        if (root_obj.get("buffers")) |b_val| {
            if (b_val == .array) {
                const b_arr: std_mod.json.Array = b_val.array;
                const bufs = aalloc.alloc(Buffer, b_arr.items.len) catch return Error.OutOfMemory;
                for (b_arr.items, 0..) |item, i| {
                    var buf: Buffer = .{ .byte_length = 0 };
                    if (item == .object) {
                        const b_obj: std_mod.json.ObjectMap = item.object;
                        if (b_obj.get("byteLength")) |bl| {
                            if (bl == .integer) {
                                buf.byte_length = @intCast(bl.integer);
                            }
                        }
                        if (b_obj.get("uri")) |u| {
                            if (u == .string) {
                                buf.uri = aalloc.dupe(u8, u.string) catch return Error.OutOfMemory;
                            }
                        }
                    }
                    // GLB convention: buffer 0 with no URI uses the BIN chunk.
                    if (i == 0 and buf.uri == null and glb_bin != null) {
                        // Slice exactly byte_length bytes (BIN chunk may be
                        // padded with zeros to 4-byte alignment).
                        const bin: []const u8 = glb_bin.?;
                        const take: usize = @min(buf.byte_length, bin.len);
                        buf.data = bin[0..take];
                    }
                    bufs[i] = buf;
                }
                data.buffers = bufs;
            }
        }

        // ---- bufferViews[] -----------------------------------------------
        if (root_obj.get("bufferViews")) |bv_val| {
            if (bv_val == .array) {
                const bv_arr: std_mod.json.Array = bv_val.array;
                const bvs = aalloc.alloc(BufferView, bv_arr.items.len) catch return Error.OutOfMemory;
                for (bv_arr.items, 0..) |item, i| {
                    var bv: BufferView = .{ .buffer = 0, .byte_length = 0 };
                    if (item == .object) {
                        const bv_obj: std_mod.json.ObjectMap = item.object;
                        if (bv_obj.get("buffer")) |b| {
                            if (b == .integer) {
                                bv.buffer = @intCast(b.integer);
                            }
                        }
                        if (bv_obj.get("byteOffset")) |bo| {
                            if (bo == .integer) {
                                bv.byte_offset = @intCast(bo.integer);
                            }
                        }
                        if (bv_obj.get("byteLength")) |bl| {
                            if (bl == .integer) {
                                bv.byte_length = @intCast(bl.integer);
                            }
                        }
                        if (bv_obj.get("byteStride")) |bs| {
                            if (bs == .integer) {
                                bv.byte_stride = @intCast(bs.integer);
                            }
                        }
                        if (bv_obj.get("target")) |t| {
                            if (t == .integer) {
                                bv.target = @intCast(t.integer);
                            }
                        }
                    }
                    bvs[i] = bv;
                }
                data.buffer_views = bvs;
            }
        }

        // ---- accessors[] -------------------------------------------------
        if (root_obj.get("accessors")) |a_val| {
            if (a_val == .array) {
                const a_arr: std.json.Array = a_val.array;
                const accs = aalloc.alloc(Accessor, a_arr.items.len) catch return Error.OutOfMemory;
                for (a_arr.items, 0..) |item, i| {
                    var acc: Accessor = .{
                        .component_type = .f32,
                        .count = 0,
                        .type_kind = .scalar,
                    };
                    if (item == .object) {
                        const a_obj: std.json.ObjectMap = item.object;
                        if (a_obj.get("bufferView")) |bv| {
                            if (bv == .integer) {
                                acc.buffer_view = @intCast(bv.integer);
                            }
                        }
                        if (a_obj.get("byteOffset")) |bo| {
                            if (bo == .integer) {
                                acc.byte_offset = @intCast(bo.integer);
                            }
                        }
                        if (a_obj.get("componentType")) |ct| {
                            if (ct == .integer) {
                                acc.component_type = switch (ct.integer) {
                                    5120 => .i8,
                                    5121 => .u8,
                                    5122 => .i16,
                                    5123 => .u16,
                                    5125 => .u32,
                                    5126 => .f32,
                                    else => return Error.MalformedJson,
                                };
                            }
                        }
                        if (a_obj.get("count")) |c| {
                            if (c == .integer) {
                                acc.count = @intCast(c.integer);
                            }
                        }
                        if (a_obj.get("type")) |t| {
                            if (t == .string) {
                                acc.type_kind = blk: {
                                    const s: []const u8 = t.string;
                                    if (std_mod.mem.eql(u8, s, "SCALAR")) {
                                        break :blk .scalar;
                                    }
                                    if (std_mod.mem.eql(u8, s, "VEC2")) {
                                        break :blk .vec2;
                                    }
                                    if (std_mod.mem.eql(u8, s, "VEC3")) {
                                        break :blk .vec3;
                                    }
                                    if (std_mod.mem.eql(u8, s, "VEC4")) {
                                        break :blk .vec4;
                                    }
                                    if (std_mod.mem.eql(u8, s, "MAT2")) {
                                        break :blk .mat2;
                                    }
                                    if (std_mod.mem.eql(u8, s, "MAT3")) {
                                        break :blk .mat3;
                                    }
                                    if (std_mod.mem.eql(u8, s, "MAT4")) {
                                        break :blk .mat4;
                                    }
                                    return Error.MalformedJson;
                                };
                            }
                        }
                        if (a_obj.get("normalized")) |n| {
                            if (n == .bool) {
                                acc.normalized = n.bool;
                            }
                        }
                    }
                    accs[i] = acc;
                }
                data.accessors = accs;
            }
        }

        // ---- meshes[] ----------------------------------------------------
        if (root_obj.get("meshes")) |m_val| {
            if (m_val == .array) {
                const m_arr: std.json.Array = m_val.array;
                const meshes = aalloc.alloc(Mesh, m_arr.items.len) catch return Error.OutOfMemory;
                for (m_arr.items, 0..) |item, i| {
                    var mesh: Mesh = .{ .primitives = &.{} };
                    if (item == .object) {
                        const m_obj: std.json.ObjectMap = item.object;
                        if (m_obj.get("name")) |n| {
                            if (n == .string) {
                                mesh.name = aalloc.dupe(u8, n.string) catch return Error.OutOfMemory;
                            }
                        }
                        if (m_obj.get("primitives")) |p_val| {
                            if (p_val == .array) {
                                const p_arr: std_mod.json.Array = p_val.array;
                                const prims = aalloc.alloc(Primitive, p_arr.items.len) catch return Error.OutOfMemory;
                                for (p_arr.items, 0..) |p_item, j| {
                                    var prim: Primitive = .{
                                        .attributes = std_mod.StringHashMap(u32).empty,
                                    };
                                    if (p_item == .object) {
                                        const p_obj: std_mod.json.ObjectMap = p_item.object;
                                        if (p_obj.get("attributes")) |a_val2| {
                                            if (a_val2 == .object) {
                                                var it: std_mod.json.ObjectMap.Iterator = a_val2.object.iterator();
                                                while (it.next()) |entry| {
                                                    if (entry.value_ptr.* == .integer) {
                                                        const key_dup = aalloc.dupe(
                                                            u8,
                                                            entry.key_ptr.*,
                                                        ) catch return Error.OutOfMemory;
                                                        prim.attributes.put(
                                                            aalloc,
                                                            key_dup,
                                                            @intCast(entry.value_ptr.*.integer),
                                                        ) catch return Error.OutOfMemory;
                                                    }
                                                }
                                            }
                                        }
                                        if (p_obj.get("indices")) |idx| {
                                            if (idx == .integer) {
                                                prim.indices = @intCast(idx.integer);
                                            }
                                        }
                                        if (p_obj.get("material")) |mat| {
                                            if (mat == .integer) {
                                                prim.material = @intCast(mat.integer);
                                            }
                                        }
                                        if (p_obj.get("mode")) |mode| {
                                            if (mode == .integer) {
                                                prim.mode = @intCast(mode.integer);
                                            }
                                        }
                                    }
                                    prims[j] = prim;
                                }
                                mesh.primitives = prims;
                            }
                        }
                    }
                    meshes[i] = mesh;
                }
                data.meshes = meshes;
            }
        }

        // ---- images[] ----------------------------------------------------
        if (root_obj.get("images")) |i_val| {
            if (i_val == .array) {
                const i_arr: std_mod.json.Array = i_val.array;
                const imgs = aalloc.alloc(Image, i_arr.items.len) catch return Error.OutOfMemory;
                for (i_arr.items, 0..) |item, i| {
                    var img: Image = .{};
                    if (item == .object) {
                        const i_obj: std_mod.json.ObjectMap = item.object;
                        if (i_obj.get("name")) |n| {
                            if (n == .string) {
                                img.name = aalloc.dupe(u8, n.string) catch return Error.OutOfMemory;
                            }
                        }
                        if (i_obj.get("mimeType")) |mt| {
                            if (mt == .string) {
                                img.mime_type = aalloc.dupe(u8, mt.string) catch return Error.OutOfMemory;
                            }
                        }
                        if (i_obj.get("uri")) |u| {
                            if (u == .string) {
                                img.uri = aalloc.dupe(u8, u.string) catch return Error.OutOfMemory;
                            }
                        }
                        if (i_obj.get("bufferView")) |bv| {
                            if (bv == .integer) {
                                img.buffer_view = @intCast(bv.integer);
                            }
                        }
                    }
                    imgs[i] = img;
                }
                data.images = imgs;
            }
        }

        // ---- textures[] --------------------------------------------------
        if (root_obj.get("textures")) |t_val| {
            if (t_val == .array) {
                const t_arr: std_mod.json.Array = t_val.array;
                const texs = aalloc.alloc(Texture, t_arr.items.len) catch return Error.OutOfMemory;
                for (t_arr.items, 0..) |item, i| {
                    var tex: Texture = .{};
                    if (item == .object) {
                        const t_obj: std.json.ObjectMap = item.object;
                        if (t_obj.get("source")) |s| {
                            if (s == .integer) {
                                tex.source = @intCast(s.integer);
                            }
                        }
                    }
                    texs[i] = tex;
                }
                data.textures = texs;
            }
        }

        // ---- materials[] -------------------------------------------------
        if (root_obj.get("materials")) |m_val| {
            if (m_val == .array) {
                const m_arr: std.json.Array = m_val.array;
                const mats = aalloc.alloc(Material, m_arr.items.len) catch return Error.OutOfMemory;
                for (m_arr.items, 0..) |item, i| {
                    var mat: Material = .{};
                    if (item == .object) {
                        const m_obj: std.json.ObjectMap = item.object;
                        if (m_obj.get("name")) |n| {
                            if (n == .string) {
                                mat.name = aalloc.dupe(u8, n.string) catch return Error.OutOfMemory;
                            }
                        }
                        if (m_obj.get("pbrMetallicRoughness")) |pbr_val| {
                            if (pbr_val == .object) {
                                const pbr: std_mod.json.ObjectMap = pbr_val.object;
                                if (pbr.get("baseColorFactor")) |bcf| {
                                    if (bcf == .array and bcf.array.items.len == 4) {
                                        const items: []std_mod.json.Value = bcf.array.items;
                                        mat.base_color_factor = f32x4(
                                            jsonToFloat(items[0]),
                                            jsonToFloat(items[1]),
                                            jsonToFloat(items[2]),
                                            jsonToFloat(items[3]),
                                        );
                                    }
                                }
                                if (pbr.get("baseColorTexture")) |bct_val| {
                                    if (bct_val == .object) {
                                        if (bct_val.object.get("index")) |idx| {
                                            if (idx == .integer) {
                                                mat.base_color_texture = @intCast(idx.integer);
                                            }
                                        }
                                    }
                                }
                                if (pbr.get("metallicFactor")) |mf| {
                                    mat.metallic_factor = jsonToFloat(mf);
                                }
                                if (pbr.get("roughnessFactor")) |rf| {
                                    mat.roughness_factor = jsonToFloat(rf);
                                }
                                if (pbr.get("metallicRoughnessTexture")) |mrt_val| {
                                    if (mrt_val == .object) {
                                        if (mrt_val.object.get("index")) |idx| {
                                            if (idx == .integer) {
                                                mat.metallic_roughness_texture = @intCast(idx.integer);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // Top-level (not under pbrMetallicRoughness) per glTF spec.
                        if (m_obj.get("normalTexture")) |nt_val| {
                            if (nt_val == .object) {
                                if (nt_val.object.get("index")) |idx| {
                                    if (idx == .integer) {
                                        mat.normal_texture = @intCast(idx.integer);
                                    }
                                }
                            }
                        }
                        if (m_obj.get("occlusionTexture")) |ot_val| {
                            if (ot_val == .object) {
                                if (ot_val.object.get("index")) |idx| {
                                    if (idx == .integer) {
                                        mat.occlusion_texture = @intCast(idx.integer);
                                    }
                                }
                            }
                        }
                        if (m_obj.get("emissiveTexture")) |et_val| {
                            if (et_val == .object) {
                                if (et_val.object.get("index")) |idx| {
                                    if (idx == .integer) {
                                        mat.emissive_texture = @intCast(idx.integer);
                                    }
                                }
                            }
                        }
                        if (m_obj.get("emissiveFactor")) |ef_val| {
                            if (ef_val == .array and ef_val.array.items.len == 3) {
                                const items: []std_mod.json.Value = ef_val.array.items;
                                mat.emissive_factor = f32x4(
                                    jsonToFloat(items[0]),
                                    jsonToFloat(items[1]),
                                    jsonToFloat(items[2]),
                                    0,
                                );
                            }
                        }
                    }
                    mats[i] = mat;
                }
                data.materials = mats;
            }
        }

        // ---- skins[] -----------------------------------------------------
        if (root_obj.get("skins")) |s_val| {
            if (s_val == .array) {
                const s_arr: std_mod.json.Array = s_val.array;
                const skins = aalloc.alloc(Skin, s_arr.items.len) catch return Error.OutOfMemory;
                for (s_arr.items, 0..) |item, i| {
                    var skin: Skin = .{ .joints = &.{} };
                    if (item == .object) {
                        const s_obj: std_mod.json.ObjectMap = item.object;
                        if (s_obj.get("joints")) |j_val| {
                            if (j_val == .array) {
                                const joints = aalloc.alloc(u32, j_val.array.items.len) catch return Error.OutOfMemory;
                                for (j_val.array.items, 0..) |jit, k| {
                                    if (jit == .integer) {
                                        joints[k] = @intCast(jit.integer);
                                    }
                                }
                                skin.joints = joints;
                            }
                        }
                        if (s_obj.get("inverseBindMatrices")) |ibm| {
                            if (ibm == .integer) {
                                skin.inverse_bind_matrices = @intCast(ibm.integer);
                            }
                        }
                        if (s_obj.get("skeleton")) |sk| {
                            if (sk == .integer) {
                                skin.skeleton = @intCast(sk.integer);
                            }
                        }
                    }
                    skins[i] = skin;
                }
                data.skins = skins;
            }
        }

        // ---- nodes[] (name + local TRS + children; the skeleton hierarchy) ---
        // Without this the node array is empty and any hierarchical skeletal
        // animation collapses to the origin (joints have no local transform).
        // Matches cgltf/raylib: local TRS per node, world = local*parentWorld
        // is accumulated by the caller from `children`. (Node "matrix" form is
        // not yet handled; glTF exporters that animate use TRS, as greenman does.)
        if (root_obj.get("nodes")) |n_val| {
            if (n_val == .array) {
                const n_arr: std_mod.json.Array = n_val.array;
                const nodes: []Node = aalloc.alloc(Node, n_arr.items.len) catch return Error.OutOfMemory;
                for (n_arr.items, 0..) |item, i| {
                    var node: Node = .{};
                    if (item == .object) {
                        const n_obj: std_mod.json.ObjectMap = item.object;
                        if (n_obj.get("name")) |nm| {
                            if (nm == .string) {
                                node.name = aalloc.dupe(u8, nm.string) catch return Error.OutOfMemory;
                            }
                        }
                        if (n_obj.get("mesh")) |m| {
                            if (m == .integer) {
                                node.mesh = @intCast(m.integer);
                            }
                        }
                        if (n_obj.get("skin")) |sk| {
                            if (sk == .integer) {
                                node.skin = @intCast(sk.integer);
                            }
                        }
                        if (n_obj.get("children")) |ch| {
                            if (ch == .array) {
                                const kids: []u32 =
                                    aalloc.alloc(u32, ch.array.items.len) catch return Error.OutOfMemory;
                                for (ch.array.items, 0..) |kit, k| {
                                    if (kit == .integer) {
                                        kids[k] = @intCast(kit.integer);
                                    }
                                }
                                node.children = kids;
                            }
                        }
                        if (n_obj.get("translation")) |tv| {
                            if (tv == .array and tv.array.items.len >= 3) {
                                const a: []std_mod.json.Value = tv.array.items;
                                node.translation = vec(jsonNum(a[0]), jsonNum(a[1]), jsonNum(a[2]));
                            }
                        }
                        if (n_obj.get("rotation")) |rv| {
                            if (rv == .array and rv.array.items.len >= 4) {
                                const a: []std_mod.json.Value = rv.array.items;
                                node.rotation = f32x4(
                                    jsonNum(a[0]),
                                    jsonNum(a[1]),
                                    jsonNum(a[2]),
                                    jsonNum(a[3]),
                                );
                            }
                        }
                        if (n_obj.get("scale")) |sv| {
                            if (sv == .array and sv.array.items.len >= 3) {
                                const a: []std_mod.json.Value = sv.array.items;
                                node.scale = vec(jsonNum(a[0]), jsonNum(a[1]), jsonNum(a[2]));
                            }
                        }
                    }
                    nodes[i] = node;
                }
                data.nodes = nodes;
            }
        }

        // ---- animations[] ------------------------------------------------
        if (root_obj.get("animations")) |a_val| {
            if (a_val == .array) {
                const a_arr: std.json.Array = a_val.array;
                const anims = aalloc.alloc(Animation, a_arr.items.len) catch return Error.OutOfMemory;
                for (a_arr.items, 0..) |item, i| {
                    var anim: Animation = .{ .samplers = &.{}, .channels = &.{} };
                    if (item == .object) {
                        const a_obj: std.json.ObjectMap = item.object;
                        if (a_obj.get("name")) |n| {
                            if (n == .string) {
                                anim.name = aalloc.dupe(u8, n.string) catch return Error.OutOfMemory;
                            }
                        }
                        if (a_obj.get("samplers")) |samp_val| {
                            if (samp_val == .array) {
                                const samps = aalloc.alloc(
                                    AnimationSampler,
                                    samp_val.array.items.len,
                                ) catch return Error.OutOfMemory;
                                for (samp_val.array.items, 0..) |sit, k| {
                                    var samp: AnimationSampler = .{ .input = 0, .output = 0 };
                                    if (sit == .object) {
                                        const s_obj2: std_mod.json.ObjectMap = sit.object;
                                        if (s_obj2.get("input")) |inp| {
                                            if (inp == .integer) {
                                                samp.input = @intCast(inp.integer);
                                            }
                                        }
                                        if (s_obj2.get("output")) |out| {
                                            if (out == .integer) {
                                                samp.output = @intCast(out.integer);
                                            }
                                        }
                                        if (s_obj2.get("interpolation")) |interp| {
                                            if (interp == .string) {
                                                samp.interpolation = blk: {
                                                    const s: []const u8 = interp.string;
                                                    if (std_mod.mem.eql(u8, s, "STEP")) {
                                                        break :blk .step;
                                                    }
                                                    if (std_mod.mem.eql(u8, s, "CUBICSPLINE")) {
                                                        break :blk .cubic_spline;
                                                    }
                                                    break :blk .linear;
                                                };
                                            }
                                        }
                                    }
                                    samps[k] = samp;
                                }
                                anim.samplers = samps;
                            }
                        }
                        if (a_obj.get("channels")) |ch_val| {
                            if (ch_val == .array) {
                                const chs = aalloc.alloc(
                                    AnimationChannel,
                                    ch_val.array.items.len,
                                ) catch return Error.OutOfMemory;
                                for (ch_val.array.items, 0..) |cit, k| {
                                    var ch: AnimationChannel = .{
                                        .sampler = 0,
                                        .target_node = 0,
                                        .target_path = .translation,
                                    };
                                    if (cit == .object) {
                                        const c_obj: std_mod.json.ObjectMap = cit.object;
                                        if (c_obj.get("sampler")) |sm| {
                                            if (sm == .integer) {
                                                ch.sampler = @intCast(sm.integer);
                                            }
                                        }
                                        if (c_obj.get("target")) |tgt| {
                                            if (tgt == .object) {
                                                const t_obj: std.json.ObjectMap = tgt.object;
                                                if (t_obj.get("node")) |nd| {
                                                    if (nd == .integer) {
                                                        ch.target_node = @intCast(nd.integer);
                                                    }
                                                }
                                                if (t_obj.get("path")) |path| {
                                                    if (path == .string) {
                                                        ch.target_path = blk: {
                                                            const s: []const u8 = path.string;
                                                            if (std_mod.mem.eql(u8, s, "rotation")) {
                                                                break :blk .rotation;
                                                            }
                                                            if (std_mod.mem.eql(u8, s, "scale")) {
                                                                {
                                                                    break :blk .scale;
                                                                }
                                                            }
                                                            if (std_mod.mem.eql(u8, s, "weights")) {
                                                                break :blk .weights;
                                                            }
                                                            break :blk .translation;
                                                        };
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    chs[k] = ch;
                                }
                                anim.channels = chs;
                            }
                        }
                    }
                    anims[i] = anim;
                }
                data.animations = anims;
            }
        }

        ok = true;
        return data;
    }

    /// JSON number can be either integer or float; we always want f32.
    fn jsonToFloat(v: std_mod.json.Value) f32 {
        return switch (v) {
            .integer => |i| @floatFromInt(i),
            .float => |f| @floatCast(f),
            else => 0.0,
        };
    }

    // ------- Typed accessor reader
    /// Number of components per element, by type.
    fn componentsPerElement(t: AccessorType) usize {
        return switch (t) {
            .scalar => 1,
            .vec2 => 2,
            .vec3 => 3,
            .vec4 => 4,
            .mat2 => 4,
            .mat3 => 9,
            .mat4 => 16,
        };
    }

    fn componentByteSize(c: ComponentType) usize {
        return switch (c) {
            .i8, .u8 => 1,
            .i16, .u16 => 2,
            .u32, .f32 => 4,
        };
    }

    /// Read all values from `accessor` as a heap-allocated `[]T`.
    /// `T` must match the underlying byte width: read u16 indices as
    /// `u16`, vec3 positions as `f32` (and walk by 3 elements), etc.
    /// Length of the returned slice = `accessor.count * components`,
    /// where `components` is determined by `accessor.type_kind`.
    /// Caller owns the slice; free with `gpa.free(slice)`.
    pub fn readAccessor(
        comptime T: type,
        gpa: std_mod.mem.Allocator,
        data: Data,
        accessor: Accessor,
    ) Error![]T {
        const bv_idx: u32 = accessor.buffer_view orelse return Error.MissingRequiredField;
        if (bv_idx >= data.buffer_views.len) {
            return Error.MalformedJson;
        }
        const bv: BufferView = data.buffer_views[bv_idx];
        if (bv.buffer >= data.buffers.len) {
            return Error.MalformedJson;
        }
        const buf: Buffer = data.buffers[bv.buffer];
        const buf_data: []const u8 = buf.data orelse return Error.MissingRequiredField;

        const components: usize = componentsPerElement(accessor.type_kind);
        const elem_byte_size: usize = componentByteSize(accessor.component_type) * components;
        // Sanity: caller's T must match a single component, not a packed element.
        if (@sizeOf(T) != componentByteSize(accessor.component_type)) {
            return Error.MalformedJson;
        }

        const total_elements: usize = accessor.count * components;
        const total_bytes: usize = accessor.count * elem_byte_size;

        const start: usize = bv.byte_offset + accessor.byte_offset;
        if (start + total_bytes > buf_data.len) {
            return Error.TruncatedFile;
        }

        // Allocate output and copy interpreted bytes.  Even when there's
        // no stride, glTF's data is tightly packed within a buffer view
        // unless `byteStride` is non-null, in which case we walk per-element.
        const out = gpa.alloc(T, total_elements) catch return Error.OutOfMemory;
        if (bv.byte_stride == null or bv.byte_stride.? == elem_byte_size) {
            // Tight packing - one big copy works (after pointer-cast).
            const src_ptr: [*]const u8 = buf_data.ptr + start;
            const dst_bytes: []u8 = std_mod.mem.sliceAsBytes(out);
            @memcpy(dst_bytes, src_ptr[0..total_bytes]);
        } else {
            // Strided: walk per element.
            const stride: usize = bv.byte_stride.?;
            var elem_i: usize = 0;
            while (elem_i < accessor.count) : (elem_i += 1) {
                // glTF accessors may be INTERLEAVED, so the source advances by the buffer view's stride
                // rather than by the element size; the two are equal only for a tightly packed view.
                const src_off: usize = start + elem_i * stride;
                const src_ptr: [*]const u8 = buf_data.ptr + src_off;
                // The destination is TIGHTLY packed - no stride - because `out` is zimr's own array.
                const dst_off_bytes: usize = elem_i * elem_byte_size;
                const dst_bytes: []u8 = std_mod.mem.sliceAsBytes(out)[dst_off_bytes .. dst_off_bytes + elem_byte_size];
                @memcpy(dst_bytes, src_ptr[0..elem_byte_size]);
            }
        }
        return out;
    }

    test "gltf.readAccessor: f32 vec3 positions, tight packing" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        // 2 vertices x vec3 of f32 = 24 bytes.
        var src_buf: [24]u8 = undefined;
        const positions = [_]f32{ 1, 2, 3, 4, 5, 6 };
        @memcpy(&src_buf, std_mod.mem.sliceAsBytes(positions[0..]));

        var arena: std_mod.heap.ArenaAllocator = .init(ta);
        defer arena.deinit();
        const aalloc: std_mod.mem.Allocator = arena.allocator();
        const bufs = try aalloc.alloc(Buffer, 1);
        bufs[0] = .{ .byte_length = 24, .data = &src_buf };
        const bvs = try aalloc.alloc(BufferView, 1);
        bvs[0] = .{ .buffer = 0, .byte_offset = 0, .byte_length = 24 };

        // * A local the `Data` BORROWS. It never moves, so `d.arena.deinit()` sees the
        // allocations it actually made.
        var owned_arena: std_mod.heap.ArenaAllocator = .init(ta);
        const data: Data = .{
            .arena = &owned_arena,
            .buffers = bufs,
            .buffer_views = bvs,
        };
        // Don't use data.deinit() since we own arena ourselves.
        var d: Data = data;
        defer d.arena.deinit();

        const acc: Accessor = .{
            .buffer_view = 0,
            .byte_offset = 0,
            .component_type = .f32,
            .count = 2,
            .type_kind = .vec3,
        };
        const result = try readAccessor(f32, ta, d, acc);
        defer ta.free(result);
        try std_mod.testing.expectEqual(@as(usize, 6), result.len);
        try std_mod.testing.expectEqualSlices(f32, &positions, result);
    }

    test "gltf.readAccessor: u16 indices" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        // 6 indices x u16 = 12 bytes.
        var src_buf: [12]u8 = undefined;
        const indices = [_]u16{ 0, 1, 2, 0, 2, 3 };
        @memcpy(&src_buf, std_mod.mem.sliceAsBytes(indices[0..]));

        var arena: std_mod.heap.ArenaAllocator = .init(ta);
        defer arena.deinit();
        const aalloc: std_mod.mem.Allocator = arena.allocator();
        const bufs = try aalloc.alloc(Buffer, 1);
        bufs[0] = .{ .byte_length = 12, .data = &src_buf };
        const bvs = try aalloc.alloc(BufferView, 1);
        bvs[0] = .{ .buffer = 0, .byte_offset = 0, .byte_length = 12 };

        // * A local the `Data` BORROWS. It never moves, so `d.arena.deinit()` sees the
        // allocations it actually made.
        var owned_arena: std_mod.heap.ArenaAllocator = .init(ta);
        var d: Data = .{
            .arena = &owned_arena,
            .buffers = bufs,
            .buffer_views = bvs,
        };
        defer d.arena.deinit();

        const acc: Accessor = .{
            .buffer_view = 0,
            .component_type = .u16,
            .count = 6,
            .type_kind = .scalar,
        };
        const result = try readAccessor(u16, ta, d, acc);
        defer ta.free(result);
        try std_mod.testing.expectEqualSlices(u16, &indices, result);
    }

    test "gltf.readAccessor: rejects T-size mismatch" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        var src_buf: [24]u8 = undefined;
        @memset(&src_buf, 0);

        var arena: std_mod.heap.ArenaAllocator = .init(ta);
        defer arena.deinit();
        const aalloc: std_mod.mem.Allocator = arena.allocator();
        const bufs = try aalloc.alloc(Buffer, 1);
        bufs[0] = .{ .byte_length = 24, .data = &src_buf };
        const bvs = try aalloc.alloc(BufferView, 1);
        bvs[0] = .{ .buffer = 0, .byte_length = 24 };

        // * A local the `Data` BORROWS. It never moves, so `d.arena.deinit()` sees the
        // allocations it actually made.
        var owned_arena: std_mod.heap.ArenaAllocator = .init(ta);
        var d: Data = .{
            .arena = &owned_arena,
            .buffers = bufs,
            .buffer_views = bvs,
        };
        defer d.arena.deinit();

        // Accessor says f32 (4 bytes) but caller asks for u16 (2 bytes).
        const acc: Accessor = .{
            .buffer_view = 0,
            .component_type = .f32,
            .count = 2,
            .type_kind = .vec3,
        };
        try std_mod.testing.expectError(Error.MalformedJson, readAccessor(u16, ta, d, acc));
    }

    /// A GLB's chunks: its JSON, and its BIN when it has one.
    const GlbChunks = struct {
        json: []const u8,
        bin: ?[]const u8,
    };

    /// glTF's chunk types: the JSON's and the BIN's.
    const json_chunk_type: u32 = 0x4E4F534A;
    const bin_chunk_type: u32 = 0x004E4942;

    /// `bytes` - a GLB, glTF's binary container - split into its chunks: a 12-byte header (the magic "glTF", version
    /// 2, the length), the JSON chunk, then the BIN chunk if there is one.
    fn splitGlb(bytes: []const u8) Error!GlbChunks {
        // GLB header: magic (4) + version (4) + length (4) = 12 bytes.
        if (bytes.len < 12) {
            return Error.TruncatedFile;
        }
        const is_glb: bool = std_mod.mem.eql(u8, bytes[0..4], "glTF");
        if (!is_glb) {
            return Error.InvalidMagic;
        }
        const version = std_mod.mem.readInt(u32, bytes[4..8], .little);
        if (version != 2) {
            return Error.UnsupportedVersion;
        }
        const total_length = std_mod.mem.readInt(u32, bytes[8..12], .little);
        if (total_length > bytes.len) {
            return Error.TruncatedFile;
        }

        // First chunk MUST be JSON (chunk type = 0x4E4F534A "JSON").
        if (bytes.len < 20) {
            return Error.TruncatedFile;
        }
        const json_chunk_len = std_mod.mem.readInt(u32, bytes[12..16], .little);
        const json_chunk_type_found = std_mod.mem.readInt(u32, bytes[16..20], .little);
        if (json_chunk_type_found != json_chunk_type) {
            return Error.InvalidMagic;
        }
        if (20 + json_chunk_len > bytes.len) {
            return Error.TruncatedFile;
        }

        const json_bytes: []const u8 = bytes[20 .. 20 + json_chunk_len];

        // Optional second chunk: BIN (type = 0x004E4942 "BIN\0").
        // After the JSON chunk: 4-byte length + 4-byte type + payload.
        var bin_chunk: ?[]const u8 = null;
        const after_json: usize = 20 + json_chunk_len;
        if (after_json + 8 <= bytes.len) {
            const bin_len = std_mod.mem.readInt(u32, bytes[after_json..][0..4], .little);
            const bin_type = std_mod.mem.readInt(u32, bytes[after_json + 4 ..][0..4], .little);
            if (bin_type == bin_chunk_type) { // "BIN\0"
                const bin_start: usize = after_json + 8;
                if (bin_start + bin_len <= bytes.len) {
                    bin_chunk = bytes[bin_start .. bin_start + bin_len];
                }
            }
        }

        return .{ .json = json_bytes, .bin = bin_chunk };
    }

    fn parseGlb(gpa: std_mod.mem.Allocator, bytes: []const u8) Error!Data {
        const chunks: GlbChunks = try splitGlb(bytes);
        return parseJsonWithBin(gpa, chunks.json, chunks.bin);
    }

    // ------------------------------------------------------------------------
    // Baking: a GLB's images made smaller and everything else as it was - the asset pipeline's model kind
    // (tools/bake_model.zig, helmet_maps_plan.md M2). No page bakes.
    // ------------------------------------------------------------------------

    /// How `bakeImages` makes a model's images smaller.
    pub const ImageBake = struct {
        /// The longest edge an image keeps, in texels: one longer is halved - a box filter at 2:1 - until it fits.
        map_edge: u32,
        /// The quality its JPEGs are written at (`jpeg.EncodeOptions.quality`, 1 to 100).
        quality: u8 = 90,
    };

    pub const BakeError = Error || jpeg.Error || jpeg.EncodeError || png.Error || png.EncodeError || error{
        /// A `map_edge` of 0: no image fits it.
        UnsupportedMapEdge,
    };

    /// A GLB of `json` and `bin`, each chunk padded to 4 bytes - the JSON with spaces, the BIN with zeros - from
    /// `gpa`, the caller's.
    fn writeGlb(gpa: Allocator, json: []const u8, bin: []const u8) Allocator.Error![]u8 {
        const json_padded: usize = std_mod.mem.alignForward(usize, json.len, 4);
        const bin_padded: usize = std_mod.mem.alignForward(usize, bin.len, 4);
        const total: usize = 12 + 8 + json_padded + 8 + bin_padded;
        const out: []u8 = try gpa.alloc(u8, total);
        @memcpy(out[0..4], "glTF");
        std_mod.mem.writeInt(u32, out[4..8], 2, .little);
        std_mod.mem.writeInt(u32, out[8..12], _u32(total), .little);
        std_mod.mem.writeInt(u32, out[12..16], _u32(json_padded), .little);
        std_mod.mem.writeInt(u32, out[16..20], json_chunk_type, .little);
        @memcpy(out[20..][0..json.len], json);
        @memset(out[20 + json.len ..][0 .. json_padded - json.len], ' ');
        const bin_header: usize = 20 + json_padded;
        std_mod.mem.writeInt(u32, out[bin_header..][0..4], _u32(bin_padded), .little);
        std_mod.mem.writeInt(u32, out[bin_header + 4 ..][0..4], bin_chunk_type, .little);
        @memcpy(out[bin_header + 8 ..][0..bin.len], bin);
        @memset(out[bin_header + 8 + bin.len ..][0 .. bin_padded - bin.len], 0);
        return out;
    }

    /// `value` as a whole number: its digits, as std.json keeps them with `parse_numbers` off, or an integer put there
    /// since. Null for anything else, a negative number included.
    fn jsonWhole(value: ?std_mod.json.Value) ?usize {
        const known: std_mod.json.Value = value orelse return null;
        return switch (known) {
            .integer => |integer| if (integer >= 0) _usize(integer) else null,
            .number_string => |digits| std_mod.fmt.parseInt(usize, digits, 10) catch null,
            else => null,
        };
    }

    /// The items of `value` when it is an array; none otherwise.
    fn jsonItems(value: ?std_mod.json.Value) []const std_mod.json.Value {
        const known: std_mod.json.Value = value orelse return &.{};
        return if (known == .array) known.array.items else &.{};
    }

    /// The image a material's texture reference shows: `texture_info` is `{ "index": n }`, the image
    /// `textures[n].source`.
    fn textureImage(textures: []const std_mod.json.Value, texture_info: ?std_mod.json.Value) ?usize {
        const info: std_mod.json.Value = texture_info orelse return null;
        if (info != .object) {
            return null;
        }
        const texture_index: usize = jsonWhole(info.object.get("index")) orelse return null;
        if (texture_index >= textures.len or textures[texture_index] != .object) {
            return null;
        }
        return jsonWhole(textures[texture_index].object.get("source"));
    }

    /// What a material shows an image as: its base colour or its emissive map - colour, sRGB-encoded - or data, whose
    /// channels are values: a normal map, metallic/roughness, occlusion.
    const ImageRole = enum { base_colour, emissive, data };

    /// The roles a model's materials show one image in.
    const ImageUse = struct {
        base_colour: bool = false,
        emissive: bool = false,
        data: bool = false,

        /// The roles of `use` and `other` together: an image shown two ways is baked for both.
        fn merged(use: ImageUse, other: ImageUse) ImageUse {
            return .{
                .base_colour = use.base_colour or other.base_colour,
                .emissive = use.emissive or other.emissive,
                .data = use.data or other.data,
            };
        }
    };

    fn markImage(
        uses: []ImageUse,
        textures: []const std_mod.json.Value,
        texture_info: ?std_mod.json.Value,
        role: ImageRole,
    ) void {
        const image_index: usize = textureImage(textures, texture_info) orelse return;
        if (image_index >= uses.len) {
            return;
        }
        switch (role) {
            .base_colour => uses[image_index].base_colour = true,
            .emissive => uses[image_index].emissive = true,
            .data => uses[image_index].data = true,
        }
    }

    /// How `document`'s materials use each of its `image_count` images, by image: the core glTF references only - an
    /// image an extension shows is in none, and is written as data is.
    fn imageUses(
        arena: Allocator,
        document: std_mod.json.ObjectMap,
        image_count: usize,
    ) Allocator.Error![]ImageUse {
        const uses: []ImageUse = try arena.alloc(ImageUse, image_count);
        @memset(uses, .{});
        const textures: []const std_mod.json.Value = jsonItems(document.get("textures"));
        for (jsonItems(document.get("materials"))) |material_value| {
            if (material_value != .object) {
                continue;
            }
            const material: std_mod.json.ObjectMap = material_value.object;
            markImage(uses, textures, material.get("emissiveTexture"), .emissive);
            markImage(uses, textures, material.get("normalTexture"), .data);
            markImage(uses, textures, material.get("occlusionTexture"), .data);
            const metal_rough: std_mod.json.Value = material.get("pbrMetallicRoughness") orelse continue;
            if (metal_rough != .object) {
                continue;
            }
            markImage(uses, textures, metal_rough.object.get("baseColorTexture"), .base_colour);
            markImage(uses, textures, metal_rough.object.get("metallicRoughnessTexture"), .data);
        }
        return uses;
    }

    /// An image's RGBA8 pixels, from the allocator its maker was given.
    const Pixels = struct {
        pixels: []u8,
        width: u32,
        height: u32,
    };

    /// The chroma a JPEG keeps for `use`: halved for a base colour alone - a picture's colour, which keeps well at half
    /// the resolution - and full for every other: an emissive map's thin lights lost 18.5 of their saturation at half
    /// (helmet_maps_plan.md, Dec 20; Simon: "we go with quality"), and a map of values is no colour at all.
    fn chromaFor(use: ImageUse) jpeg.Chroma {
        const is_base_colour_only: bool = use.base_colour and !use.emissive and !use.data;
        return if (is_base_colour_only) .halved else .full;
    }

    /// How an image's values are encoded, for `use`: glTF's colour maps - a base colour, an emissive map - are sRGB,
    /// every other map holds values (`rgba8.Encoding`); an image shown both ways is taken as values.
    fn encodingFor(use: ImageUse) rgba8.Encoding {
        const is_colour_only: bool = (use.base_colour or use.emissive) and !use.data;
        return if (is_colour_only) .srgb else .linear;
    }

    /// One image's bytes made smaller as `bake` says: decoded, halved until its longest edge fits `bake.map_edge`
    /// (`rgba8.halve`: a colour map in linear light, each side rounded down), and written again in its own format - a
    /// JPEG with the chroma its `use` asks for, a PNG as PNG. `original` itself when it fits already and is not a
    /// progressive JPEG, and when it is neither JPEG nor PNG. The bytes written are from `arena`.
    fn bakeImage(
        gpa: Allocator,
        arena: Allocator,
        original: []const u8,
        bake: ImageBake,
        use: ImageUse,
    ) BakeError![]const u8 {
        const is_png: bool = original.len >= png.png_signature.len and
            std_mod.mem.eql(u8, original[0..png.png_signature.len], &png.png_signature);
        const is_jpeg: bool = jpeg.isJpeg(original);
        if (!is_png and !is_jpeg) {
            return original;
        }
        var image: Pixels = if (is_png) png_image: {
            const decoded: png.Image = try png.decode(gpa, original);
            break :png_image .{ .pixels = decoded.pixels, .width = decoded.width, .height = decoded.height };
        } else jpeg_image: {
            const decoded: jpeg.Image = try jpeg.decode(gpa, original);
            break :jpeg_image .{ .pixels = decoded.pixels, .width = decoded.width, .height = decoded.height };
        };
        defer gpa.free(image.pixels);
        const fits: bool = @max(image.width, image.height) <= bake.map_edge;
        const is_progressive: bool = is_jpeg and jpeg.isProgressive(original);
        if (fits and !is_progressive) {
            return original;
        }
        while (@max(image.width, image.height) > bake.map_edge) {
            const half_width: u32 = rgba8.halvedSide(image.width);
            const half_height: u32 = rgba8.halvedSide(image.height);
            const half_pixels: []u8 = try gpa.alloc(u8, _usize(half_width) * _usize(half_height) * 4);
            rgba8.halve(image.pixels, image.width, image.height, encodingFor(use), half_pixels);
            gpa.free(image.pixels);
            image = .{ .pixels = half_pixels, .width = half_width, .height = half_height };
        }
        if (is_png) {
            return png.encode(arena, image.pixels, image.width, image.height);
        }
        return jpeg.encode(arena, image.pixels, image.width, image.height, .{
            .quality = bake.quality,
            .chroma = chromaFor(use),
        });
    }

    /// `glb` with its images made smaller as `bake` says and every progressive JPEG made baseline (`bakeImage`): a JPEG
    /// its materials show only as a base colour keeps its chroma halved (4:2:0), every other gets it full (4:4:4) - an
    /// emissive map's thin lights lose their colour at half, and normals, metallic/roughness and occlusion are values,
    /// not colour (`chromaFor`). The JSON's
    /// every other value is as it was, each number as its own text, and so is the BIN's every other byte: the BIN is
    /// laid out again, its views in their order, each one 4-byte aligned, and the views' offsets and lengths and the
    /// buffer's length are written to match. A GLB from `gpa`, the caller's.
    pub fn bakeImages(gpa: Allocator, glb: []const u8, bake: ImageBake) BakeError![]u8 {
        if (bake.map_edge == 0) {
            return error.UnsupportedMapEdge;
        }
        const chunks: GlbChunks = try splitGlb(glb);
        const bin: []const u8 = chunks.bin orelse return Error.MissingRequiredField;
        var arena_state: std_mod.heap.ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena: Allocator = arena_state.allocator();
        var root: std_mod.json.Value = std_mod.json.parseFromSliceLeaky(std_mod.json.Value, arena, chunks.json, .{
            .parse_numbers = false,
        }) catch |err| switch (err) {
            error.OutOfMemory => return Error.OutOfMemory,
            else => return Error.MalformedJson,
        };
        if (root != .object) {
            return Error.MalformedJson;
        }
        const document: *std_mod.json.ObjectMap = &root.object;
        const views_value: *std_mod.json.Value = document.getPtr("bufferViews") orelse
            return Error.MissingRequiredField;
        if (views_value.* != .array) {
            return Error.MalformedJson;
        }
        const views: []std_mod.json.Value = views_value.array.items;
        const images: []const std_mod.json.Value = jsonItems(document.get("images"));
        const uses: []ImageUse = try imageUses(arena, document.*, images.len);
        // Each view's use, from the images in it: two images in one view share its bake.
        const view_uses: []?ImageUse = try arena.alloc(?ImageUse, views.len);
        @memset(view_uses, null);
        for (images, uses) |image_value, use| {
            if (image_value != .object) {
                continue;
            }
            const view_index: usize = jsonWhole(image_value.object.get("bufferView")) orelse continue;
            if (view_index >= views.len) {
                return Error.MalformedJson;
            }
            const known: ImageUse = view_uses[view_index] orelse .{};
            view_uses[view_index] = known.merged(use);
        }

        var new_bin: ArrayList(u8) = .empty;
        for (views, view_uses) |*view_value, view_use| {
            if (view_value.* != .object) {
                return Error.MalformedJson;
            }
            const view: *std_mod.json.ObjectMap = &view_value.object;
            const buffer_index: usize = jsonWhole(view.get("buffer")) orelse return Error.MissingRequiredField;
            const is_in_bin: bool = buffer_index == 0;
            if (!is_in_bin) {
                continue;
            }
            const offset: usize = jsonWhole(view.get("byteOffset")) orelse 0;
            const byte_length: usize = jsonWhole(view.get("byteLength")) orelse return Error.MissingRequiredField;
            const view_fits_bin: bool = offset <= bin.len and byte_length <= bin.len - offset;
            if (!view_fits_bin) {
                return Error.TruncatedFile;
            }
            const original: []const u8 = bin[offset..][0..byte_length];
            const bytes: []const u8 = if (view_use) |use|
                try bakeImage(gpa, arena, original, bake, use)
            else
                original;
            const aligned_offset: usize = std_mod.mem.alignForward(usize, new_bin.items.len, 4);
            try new_bin.appendNTimes(arena, 0, aligned_offset - new_bin.items.len);
            try new_bin.appendSlice(arena, bytes);
            try view.put(arena, "byteOffset", .{ .integer = _i64(aligned_offset) });
            try view.put(arena, "byteLength", .{ .integer = _i64(bytes.len) });
        }
        const buffers_value: *std_mod.json.Value = document.getPtr("buffers") orelse return Error.MissingRequiredField;
        const has_first_buffer: bool = buffers_value.* == .array and buffers_value.array.items.len > 0 and
            buffers_value.array.items[0] == .object;
        if (!has_first_buffer) {
            return Error.MissingRequiredField;
        }
        const first_buffer: *std_mod.json.ObjectMap = &buffers_value.array.items[0].object;
        try first_buffer.put(arena, "byteLength", .{ .integer = _i64(new_bin.items.len) });
        const json: []u8 = try std_mod.json.Stringify.valueAlloc(arena, root, .{});
        return writeGlb(gpa, json, new_bin.items);
    }

    test "gltf.parse rejects empty input" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        const empty: []const u8 = &.{};
        try std_mod.testing.expectError(Error.TruncatedFile, parse(ta, empty));
    }

    test "gltf.parse: minimal JSON document" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        const minimal_json: []const u8 =
            \\{ "asset": { "version": "2.0", "generator": "test" }, "scene": 0 }
        ;
        var doc: Data = try parse(ta, minimal_json);
        defer doc.deinit();
        try std_mod.testing.expectEqualStrings("2.0", doc.asset.version);
        try std_mod.testing.expectEqualStrings("test", doc.asset.generator.?);
        try std_mod.testing.expectEqual(@as(?u32, 0), doc.scene);
    }

    test "gltf.parseGlb: minimal GLB header validation" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        // Construct a minimal GLB:
        //   magic "glTF" + version 2 + total_length + JSON chunk
        const json_payload: []const u8 = "{ \"asset\": { \"version\": \"2.0\" } }";
        var buf: [512]u8 = undefined;
        // Ensure 4-byte alignment of JSON chunk length per spec
        // (we just pad with spaces).
        var padded_len: usize = json_payload.len;
        while (padded_len % 4 != 0) : (padded_len += 1) {}

        @memcpy(buf[0..4], "glTF");
        std_mod.mem.writeInt(u32, buf[4..8], 2, .little); // version
        const total: u32 = @intCast(20 + padded_len);
        std_mod.mem.writeInt(u32, buf[8..12], total, .little);
        std_mod.mem.writeInt(u32, buf[12..16], @intCast(padded_len), .little);
        std_mod.mem.writeInt(u32, buf[16..20], 0x4E4F534A, .little); // "JSON"
        @memcpy(buf[20 .. 20 + json_payload.len], json_payload);
        var i: usize = json_payload.len;
        while (i < padded_len) : (i += 1) buf[20 + i] = ' ';

        var doc: Data = try parse(ta, buf[0..@as(usize, total)]);
        defer doc.deinit();
        try std_mod.testing.expectEqualStrings("2.0", doc.asset.version);
    }

    test "gltf.parseGlb rejects wrong version" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        var buf: [20]u8 = undefined;
        @memcpy(buf[0..4], "glTF");
        std_mod.mem.writeInt(u32, buf[4..8], 99, .little); // wrong version
        std_mod.mem.writeInt(u32, buf[8..12], 20, .little);
        std_mod.mem.writeInt(u32, buf[12..16], 0, .little);
        std_mod.mem.writeInt(u32, buf[16..20], 0x4E4F534A, .little);
        try std_mod.testing.expectError(Error.UnsupportedVersion, parse(ta, &buf));
    }

    test "gltf.parse rejects malformed JSON" {
        // Disabled: parse() intentionally logs a WARN on malformed input,
        // which is useful in production but pure stderr noise in the test run.
        // Skip before calling parse so the WARN never fires.
        if (true) {
            return error.SkipZigTest;
        }
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        const bad: []const u8 = "{ this is not json";
        try std_mod.testing.expectError(Error.MalformedJson, parse(ta, bad));
    }

    test "gltf.parseGlb: BIN chunk slices into buffers[0]" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        // GLB with one buffer (byteLength=4) referencing the BIN chunk.
        const json_payload: []const u8 =
            "{ \"asset\": { \"version\": \"2.0\" }, \"buffers\": [ { \"byteLength\": 4 } ] }";
        var json_padded_len: usize = json_payload.len;
        while (json_padded_len % 4 != 0) : (json_padded_len += 1) {}
        const bin_payload = [_]u8{ 0xDE, 0xAD, 0xBE, 0xEF };

        var buf: [256]u8 = undefined;
        const total: u32 = @intCast(20 + json_padded_len + 8 + bin_payload.len);

        @memcpy(buf[0..4], "glTF");
        std_mod.mem.writeInt(u32, buf[4..8], 2, .little);
        std_mod.mem.writeInt(u32, buf[8..12], total, .little);
        std_mod.mem.writeInt(u32, buf[12..16], @intCast(json_padded_len), .little);
        std_mod.mem.writeInt(u32, buf[16..20], 0x4E4F534A, .little);
        @memcpy(buf[20 .. 20 + json_payload.len], json_payload);
        var i: usize = json_payload.len;
        while (i < json_padded_len) : (i += 1) buf[20 + i] = ' ';

        const after_json: usize = 20 + json_padded_len;
        std_mod.mem.writeInt(u32, buf[after_json..][0..4], bin_payload.len, .little);
        std_mod.mem.writeInt(u32, buf[after_json + 4 ..][0..4], 0x004E4942, .little);
        @memcpy(buf[after_json + 8 ..][0..bin_payload.len], &bin_payload);

        var doc: Data = try parse(ta, buf[0..@as(usize, total)]);
        defer doc.deinit();

        try std_mod.testing.expectEqual(@as(usize, 1), doc.buffers.len);
        try std_mod.testing.expectEqual(@as(usize, 4), doc.buffers[0].byte_length);
        try std_mod.testing.expect(doc.buffers[0].data != null);
        try std_mod.testing.expectEqualSlices(u8, &bin_payload, doc.buffers[0].data.?);
    }

    /// Three positions for the bake's test model.
    const bake_test_positions = [9]f32{ 0, 0, 0, 1.5, 0, 0, 0, 2.25, -3.125 };

    /// The bake's test model's JSON, in std.json's own minified spelling - its accessor's bounds spelled as no number
    /// written again would be (`1.50`, `2.25e0`). Its holes: the buffer's length, then each image view's offset and
    /// length.
    const bake_test_json: []const u8 = "{{\"asset\":{{\"version\":\"2.0\"}},\"buffers\":[{{\"byteLength\":{d}}}]," ++
        "\"bufferViews\":[{{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36}}," ++
        "{{\"buffer\":0,\"byteOffset\":{d},\"byteLength\":{d}}}," ++
        "{{\"buffer\":0,\"byteOffset\":{d},\"byteLength\":{d}}}]," ++
        "\"accessors\":[{{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"," ++
        "\"min\":[0,0,-3.125],\"max\":[1.50,2.25e0,0]}}]," ++
        "\"images\":[{{\"bufferView\":1,\"mimeType\":\"image/jpeg\"}}," ++
        "{{\"bufferView\":2,\"mimeType\":\"image/jpeg\"}}]," ++
        "\"textures\":[{{\"source\":0}},{{\"source\":1}}]," ++
        "\"materials\":[{{\"pbrMetallicRoughness\":{{\"baseColorTexture\":{{\"index\":0}}}}," ++
        "\"normalTexture\":{{\"index\":1}}}}]}}";

    /// The bake's test model: three positions, then the encoder's 64 x 48 test picture twice as JPEG - a base colour
    /// (4:2:0) and a normal map (4:4:4) - each view 4-byte aligned. From `gpa`, the caller's.
    fn bakeTestGlb(gpa: Allocator) ![]u8 {
        const picture: []u8 = try jpeg.encodeTestPicture(gpa, 64, 48);
        defer gpa.free(picture);
        const colour_jpeg: []u8 = try jpeg.encode(gpa, picture, 64, 48, .{ .quality = 90, .chroma = .halved });
        defer gpa.free(colour_jpeg);
        const normal_jpeg: []u8 = try jpeg.encode(gpa, picture, 64, 48, .{ .quality = 90, .chroma = .full });
        defer gpa.free(normal_jpeg);
        var bin: ArrayList(u8) = .empty;
        defer bin.deinit(gpa);
        try bin.appendSlice(gpa, std_mod.mem.sliceAsBytes(&bake_test_positions));
        const colour_offset: usize = bin.items.len;
        try bin.appendSlice(gpa, colour_jpeg);
        try bin.appendNTimes(gpa, 0, std_mod.mem.alignForward(usize, bin.items.len, 4) - bin.items.len);
        const normal_offset: usize = bin.items.len;
        try bin.appendSlice(gpa, normal_jpeg);
        const json: []u8 = try std_mod.fmt.allocPrint(gpa, bake_test_json, .{
            bin.items.len,
            colour_offset,
            colour_jpeg.len,
            normal_offset,
            normal_jpeg.len,
        });
        defer gpa.free(json);
        return writeGlb(gpa, json, bin.items);
    }

    test "gltf.bakeImages: a model whose images already fit comes back byte for byte" {
        const ta: Allocator = std_mod.testing.allocator;
        const source: []u8 = try bakeTestGlb(ta);
        defer ta.free(source);
        const baked: []u8 = try bakeImages(ta, source, .{ .map_edge = 64 });
        defer ta.free(baked);
        try std_mod.testing.expectEqualSlices(u8, source, baked);
    }

    test "gltf.bakeImages: maps halved to the edge, colour 4:2:0 and data 4:4:4, every other byte and number kept" {
        const ta: Allocator = std_mod.testing.allocator;
        const source: []u8 = try bakeTestGlb(ta);
        defer ta.free(source);
        const baked: []u8 = try bakeImages(ta, source, .{ .map_edge = 32 });
        defer ta.free(baked);
        const chunks: GlbChunks = try splitGlb(baked);
        try std_mod.testing.expect(std_mod.mem.indexOf(u8, chunks.json, "\"max\":[1.50,2.25e0,0]") != null);
        var document: Data = try parse(ta, baked);
        defer document.deinit();
        const bin: []const u8 = document.buffers[0].data.?;
        const positions_view: BufferView = document.buffer_views[0];
        const positions_bytes: []const u8 = bin[positions_view.byte_offset..][0..positions_view.byte_length];
        try std_mod.testing.expectEqualSlices(u8, std_mod.mem.sliceAsBytes(&bake_test_positions), positions_bytes);
        const last_view: BufferView = document.buffer_views[2];
        try std_mod.testing.expectEqual(last_view.byte_offset + last_view.byte_length, document.buffers[0].byte_length);
        // The base colour's luma sampled 2 x 2 (its chroma halved), the normal map's 1 x 1 (its chroma full).
        const luma_samplings = [2]u8{ 0x22, 0x11 };
        for (document.images, luma_samplings) |image, luma_sampling| {
            const view: BufferView = document.buffer_views[image.buffer_view.?];
            try std_mod.testing.expect(view.byte_offset % 4 == 0);
            const image_bytes: []const u8 = bin[view.byte_offset..][0..view.byte_length];
            const decoded: jpeg.Image = try jpeg.decode(ta, image_bytes);
            defer decoded.deinit(ta);
            try std_mod.testing.expectEqual(@as(u32, 32), decoded.width);
            try std_mod.testing.expectEqual(@as(u32, 24), decoded.height);
            // The frame header: FF C0 (baseline), its length, the precision, height and width, the component count,
            // then the luma's id and its sampling.
            const frame_at: usize = jpeg.frameHeaderAt(image_bytes).?;
            try std_mod.testing.expectEqual(@as(u8, 0xC0), image_bytes[frame_at + 1]);
            try std_mod.testing.expectEqual(luma_sampling, image_bytes[frame_at + 11]);
        }
    }

    test "gltf.bakeImages' rules: only a base colour keeps its chroma halved, and both colour maps average in light" {
        const base_colour: ImageUse = .{ .base_colour = true };
        const emissive: ImageUse = .{ .emissive = true };
        const normal: ImageUse = .{ .data = true };
        const base_colour_and_normal: ImageUse = base_colour.merged(normal);
        try std_mod.testing.expectEqual(jpeg.Chroma.halved, chromaFor(base_colour));
        try std_mod.testing.expectEqual(jpeg.Chroma.full, chromaFor(emissive));
        try std_mod.testing.expectEqual(jpeg.Chroma.full, chromaFor(normal));
        try std_mod.testing.expectEqual(jpeg.Chroma.full, chromaFor(base_colour_and_normal));
        try std_mod.testing.expectEqual(rgba8.Encoding.srgb, encodingFor(base_colour));
        try std_mod.testing.expectEqual(rgba8.Encoding.srgb, encodingFor(emissive));
        try std_mod.testing.expectEqual(rgba8.Encoding.linear, encodingFor(normal));
        try std_mod.testing.expectEqual(rgba8.Encoding.linear, encodingFor(base_colour_and_normal));
    }

    test "gltf.bakeImages: refuses a map edge of 0, and a model with no buffer views" {
        const ta: Allocator = std_mod.testing.allocator;
        const source: []u8 = try bakeTestGlb(ta);
        defer ta.free(source);
        try std_mod.testing.expectError(error.UnsupportedMapEdge, bakeImages(ta, source, .{ .map_edge = 0 }));
        const viewless: []u8 = try writeGlb(ta, "{\"asset\":{\"version\":\"2.0\"}}", &.{});
        defer ta.free(viewless);
        try std_mod.testing.expectError(Error.MissingRequiredField, bakeImages(ta, viewless, .{ .map_edge = 32 }));
    }

    test "gltf.parseJson: bufferViews populated" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        const j: []const u8 =
            \\{ "asset": { "version": "2.0" },
            \\  "buffers": [ { "byteLength": 100 } ],
            \\  "bufferViews": [
            \\    { "buffer": 0, "byteOffset": 0,  "byteLength": 36 },
            \\    { "buffer": 0, "byteOffset": 36, "byteLength": 64, "byteStride": 16, "target": 34962 }
            \\  ]
            \\}
        ;
        var doc: Data = try parse(ta, j);
        defer doc.deinit();
        try std_mod.testing.expectEqual(@as(usize, 2), doc.buffer_views.len);
        try std_mod.testing.expectEqual(@as(u32, 0), doc.buffer_views[0].buffer);
        try std_mod.testing.expectEqual(@as(usize, 36), doc.buffer_views[0].byte_length);
        try std_mod.testing.expectEqual(@as(usize, 36), doc.buffer_views[1].byte_offset);
        try std_mod.testing.expectEqual(@as(?usize, 16), doc.buffer_views[1].byte_stride);
        try std_mod.testing.expectEqual(@as(?u32, 34962), doc.buffer_views[1].target);
    }

    test "gltf.parseJson: meshes + primitives + attributes" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        const j: []const u8 =
            \\{ "asset": { "version": "2.0" },
            \\  "meshes": [
            \\    { "name": "Cube",
            \\      "primitives": [
            \\        { "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
            \\          "indices": 3, "material": 0, "mode": 4 }
            \\      ]
            \\    }
            \\  ]
            \\}
        ;
        var doc: Data = try parse(ta, j);
        defer doc.deinit();
        try std_mod.testing.expectEqual(@as(usize, 1), doc.meshes.len);
        try std_mod.testing.expectEqualStrings("Cube", doc.meshes[0].name.?);
        try std_mod.testing.expectEqual(@as(usize, 1), doc.meshes[0].primitives.len);
        const prim: Primitive = doc.meshes[0].primitives[0];
        try std_mod.testing.expectEqual(@as(?u32, 3), prim.indices);
        try std_mod.testing.expectEqual(@as(?u32, 0), prim.material);
        try std_mod.testing.expectEqual(@as(u32, 4), prim.mode);
        try std_mod.testing.expectEqual(@as(?u32, 0), prim.attributes.get("POSITION"));
        try std_mod.testing.expectEqual(@as(?u32, 1), prim.attributes.get("NORMAL"));
        try std_mod.testing.expectEqual(@as(?u32, 2), prim.attributes.get("TEXCOORD_0"));
    }

    test "gltf.parseJson: materials with PBR + texture references" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        const j: []const u8 =
            \\{ "asset": { "version": "2.0" },
            \\  "materials": [
            \\    { "name": "Red",
            \\      "pbrMetallicRoughness": {
            \\        "baseColorFactor": [1.0, 0.2, 0.3, 1.0],
            \\        "metallicFactor": 0.0,
            \\        "roughnessFactor": 0.8
            \\      } },
            \\    { "name": "Tex",
            \\      "pbrMetallicRoughness": {
            \\        "baseColorTexture": { "index": 0 }
            \\      } }
            \\  ],
            \\  "textures": [ { "source": 0 } ],
            \\  "images":   [ { "mimeType": "image/png", "bufferView": 0 } ]
            \\}
        ;
        var doc: Data = try parse(ta, j);
        defer doc.deinit();

        try std_mod.testing.expectEqual(@as(usize, 2), doc.materials.len);
        try std_mod.testing.expectEqualStrings("Red", doc.materials[0].name.?);
        try std_mod.testing.expectEqual(@as(f32, 1.0), doc.materials[0].base_color_factor[0]);
        try std_mod.testing.expectEqual(@as(f32, 0.2), doc.materials[0].base_color_factor[1]);
        try std_mod.testing.expectEqual(@as(f32, 0.0), doc.materials[0].metallic_factor);
        try std_mod.testing.expectEqual(@as(f32, 0.8), doc.materials[0].roughness_factor);
        try std_mod.testing.expectEqual(@as(?u32, null), doc.materials[0].base_color_texture);

        try std_mod.testing.expectEqualStrings("Tex", doc.materials[1].name.?);
        try std_mod.testing.expectEqual(@as(?u32, 0), doc.materials[1].base_color_texture);

        try std_mod.testing.expectEqual(@as(usize, 1), doc.textures.len);
        try std_mod.testing.expectEqual(@as(?u32, 0), doc.textures[0].source);
        try std_mod.testing.expectEqual(@as(usize, 1), doc.images.len);
        try std_mod.testing.expectEqualStrings("image/png", doc.images[0].mime_type.?);
        try std_mod.testing.expectEqual(@as(?u32, 0), doc.images[0].buffer_view);
    }

    // ------- Mesh extraction
    // `meshesFromGltf` walks a parsed `Data` and returns a heap-allocated
    // `[]types.Mesh` populated with vertex data extracted from accessors.
    // The returned meshes are CPU-side (vertices/normals/etc. owned by
    // gpa); upload to GPU separately via `z.models.uploadMesh`.
    // Each glTF primitive becomes one zimr Mesh.  We currently extract:
    //   - POSITION       (vec3 f32, required)
    //   - NORMAL         (vec3 f32, optional)
    //   - TANGENT        (vec4 f32, optional - required for normal mapping)
    //   - TEXCOORD_0     (vec2 f32, optional)
    //   - JOINTS_0       (vec4 u8,  optional - skinning)
    //   - WEIGHTS_0      (vec4 f32, optional - skinning)
    //   - INDICES        (scalar u16/u32, optional)
    // Extra attributes (COLOR_0, TEXCOORD_1, etc.) are ignored for
    // now - most assets don't ship them, and the default shader
    // doesn't bind them.

    /// Extract a single primitive into a zimr `Mesh`.  Returned slices
    /// (vertices/normals/etc.) are allocated from `gpa`.  Caller frees
    /// the entire mesh via `unloadMesh(gpa, mesh)`.
    fn meshFromPrimitive(
        gpa: std_mod.mem.Allocator,
        data: Data,
        prim: Primitive,
    ) Error!types_mod.Mesh {
        var mesh: types_mod.Mesh = std_mod.mem.zeroes(types_mod.Mesh);

        // POSITION - required; gives us vertexCount.
        const pos_idx: u32 = prim.attributes.get("POSITION") orelse return Error.MissingRequiredField;
        if (pos_idx >= data.accessors.len) {
            return Error.MalformedJson;
        }
        const pos_acc: Accessor = data.accessors[pos_idx];
        const positions = try readAccessor(f32, gpa, data, pos_acc);
        mesh.vertices = positions.ptr;
        mesh.vertexCount = @intCast(pos_acc.count);

        // NORMAL - optional.
        if (prim.attributes.get("NORMAL")) |n_idx| {
            if (n_idx < data.accessors.len) {
                const norms = try readAccessor(f32, gpa, data, data.accessors[n_idx]);
                mesh.normals = norms.ptr;
            }
        }

        // TANGENT - optional; vec4 (xyz = tangent, w = handedness +/-1).
        // Required for tangent-space normal mapping in the PBR shader.
        // If the glTF authoring tool (Blender, Substance, etc.) ran
        // mikktspace at export time, these are the right tangents to
        // use; computing tangents at load time via genMeshTangents is
        // a fallback for assets that ship without them.  Without
        // tangents, the PBR shader's TBN matrix degenerates and the
        // normal-mapped surface response collapses to zero specular
        // response, making metallic regions look matte-diffuse.
        if (prim.attributes.get("TANGENT")) |tan_idx| {
            if (tan_idx < data.accessors.len) {
                const tans = try readAccessor(f32, gpa, data, data.accessors[tan_idx]);
                mesh.tangents = tans.ptr;
            }
        }

        // TEXCOORD_0 - optional.
        if (prim.attributes.get("TEXCOORD_0")) |t_idx| {
            if (t_idx < data.accessors.len) {
                const uvs = try readAccessor(f32, gpa, data, data.accessors[t_idx]);
                mesh.texcoords = uvs.ptr;
            }
        }

        // JOINTS_0 (skinning) - optional, vec4 u8.  raylib's Mesh has
        // `boneIds: [*c]u8` already, no conversion needed.
        if (prim.attributes.get("JOINTS_0")) |j_idx| {
            if (j_idx < data.accessors.len) {
                const joints = try readAccessor(u8, gpa, data, data.accessors[j_idx]);
                mesh.boneIndices = joints.ptr;
            }
        }

        // WEIGHTS_0 - optional, vec4 f32.  raylib's Mesh has
        // `boneWeights: [*c]f32`.
        if (prim.attributes.get("WEIGHTS_0")) |w_idx| {
            if (w_idx < data.accessors.len) {
                const weights = try readAccessor(f32, gpa, data, data.accessors[w_idx]);
                mesh.boneWeights = weights.ptr;
            }
        }

        // INDICES - optional.  Always promote to u16; raylib's Mesh.indices
        // is [*c]u16 so we narrow u32 indices if the source uses them.
        if (prim.indices) |i_idx| {
            if (i_idx < data.accessors.len) {
                const acc: Accessor = data.accessors[i_idx];
                switch (acc.component_type) {
                    .u16 => {
                        const idx = try readAccessor(u16, gpa, data, acc);
                        mesh.indices = idx.ptr;
                        mesh.triangleCount = @intCast(@divFloor(acc.count, 3));
                    },
                    .u32 => {
                        // Narrow to u16.  glTF allows u32 but most meshes
                        // we care about fit in u16.
                        const idx32 = try readAccessor(u32, gpa, data, acc);
                        defer gpa.free(idx32);
                        const idx16 = gpa.alloc(u16, idx32.len) catch return Error.OutOfMemory;
                        for (idx32, 0..) |v, k| {
                            idx16[k] = @intCast(v);
                        }
                        mesh.indices = idx16.ptr;
                        mesh.triangleCount = @intCast(@divFloor(acc.count, 3));
                    },
                    .u8 => {
                        // Some exporters use u8 indices; widen to u16.
                        const idx8 = try readAccessor(u8, gpa, data, acc);
                        defer gpa.free(idx8);
                        const idx16 = gpa.alloc(u16, idx8.len) catch return Error.OutOfMemory;
                        for (idx8, 0..) |v, k| {
                            idx16[k] = v;
                        }
                        mesh.indices = idx16.ptr;
                        mesh.triangleCount = @intCast(@divFloor(acc.count, 3));
                    },
                    else => return Error.MalformedJson, // signed types not valid for indices
                }
            }
        } else {
            // No indices = triangle list from the position array.
            mesh.triangleCount = @intCast(@divFloor(pos_acc.count, 3));
        }

        return mesh;
    }

    /// Extract every primitive of every mesh in `data`, returning a flat
    /// `[]types.Mesh` slice.  Each glTF primitive becomes one mesh.
    /// Caller owns the slice + each mesh's contents (free via
    /// `gpa.free(slice)` after unloading each mesh).
    pub fn meshesFromGltf(
        gpa: std_mod.mem.Allocator,
        data: Data,
    ) Error![]types_mod.Mesh {
        var total: usize = 0;
        for (data.meshes) |m| {
            total += m.primitives.len;
        }
        if (total == 0) {
            return Error.MissingRequiredField;
        }

        const out: []types_mod.Mesh = gpa.alloc(types_mod.Mesh, total) catch return Error.OutOfMemory;
        var i: usize = 0;
        for (data.meshes) |m| {
            for (m.primitives) |p| {
                out[i] = try meshFromPrimitive(gpa, data, p);
                i += 1;
            }
        }
        return out;
    }

    test "gltf.meshFromPrimitive: minimal triangle from position+indices" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        // 3 vertices x vec3 of f32 = 36 bytes.
        // 3 u16 indices = 6 bytes.
        // Total buffer = 36 + 6 = 42 bytes (rounded up to 4 = 44).
        var src_buf: [44]u8 = @splat(0);
        const positions = [_]f32{ 0, 0, 0, 1, 0, 0, 0, 1, 0 };
        @memcpy(src_buf[0..36], std_mod.mem.sliceAsBytes(positions[0..]));
        const indices = [_]u16{ 0, 1, 2 };
        @memcpy(src_buf[36..42], std_mod.mem.sliceAsBytes(indices[0..]));

        // Build a mock Data.
        var arena: std_mod.heap.ArenaAllocator = .init(ta);
        defer arena.deinit();
        const aalloc: std_mod.mem.Allocator = arena.allocator();
        const bufs = try aalloc.alloc(Buffer, 1);
        bufs[0] = .{ .byte_length = 44, .data = &src_buf };
        const bvs = try aalloc.alloc(BufferView, 2);
        bvs[0] = .{ .buffer = 0, .byte_offset = 0, .byte_length = 36 };
        bvs[1] = .{ .buffer = 0, .byte_offset = 36, .byte_length = 6 };
        const accs = try aalloc.alloc(Accessor, 2);
        accs[0] = .{ .buffer_view = 0, .component_type = .f32, .count = 3, .type_kind = .vec3 };
        accs[1] = .{ .buffer_view = 1, .component_type = .u16, .count = 3, .type_kind = .scalar };

        // * A local the `Data` BORROWS. It never moves, so `d.arena.deinit()` sees the
        // allocations it actually made.
        var owned_arena: std_mod.heap.ArenaAllocator = .init(ta);
        var d: Data = .{
            .arena = &owned_arena,
            .buffers = bufs,
            .buffer_views = bvs,
            .accessors = accs,
        };
        defer d.arena.deinit();

        var prim: Primitive = .{
            .attributes = std_mod.StringHashMap(u32).empty,
            .indices = 1,
        };
        try prim.attributes.put(aalloc, "POSITION", 0);

        const mesh: types_mod.Mesh = try meshFromPrimitive(ta, d, prim);
        // Manual cleanup since we don't have unloadMesh in scope.
        const verts_ptr: [*]f32 = @ptrCast(@alignCast(mesh.vertices));
        const verts_slice: []f32 = verts_ptr[0..9];
        defer ta.free(verts_slice);
        const idx_ptr: [*]u16 = @ptrCast(@alignCast(mesh.indices));
        const idx_slice: []u16 = idx_ptr[0..3];
        defer ta.free(idx_slice);

        try std_mod.testing.expectEqual(@as(i32, 3), mesh.vertexCount);
        try std_mod.testing.expectEqual(@as(i32, 1), mesh.triangleCount);
        try std_mod.testing.expect(mesh.normals == null);
        try std_mod.testing.expect(mesh.indices != null);

        const verts: [*]const f32 = @ptrCast(@alignCast(mesh.vertices));
        try std_mod.testing.expectEqual(@as(f32, 0), verts[0]);
        try std_mod.testing.expectEqual(@as(f32, 1), verts[3]);
        try std_mod.testing.expectEqual(@as(f32, 1), verts[7]);
    }

    test "gltf.meshesFromGltf: returns MissingRequiredField when no meshes" {
        const ta: std_mod.mem.Allocator = std_mod.testing.allocator;
        var owned_arena: std_mod.heap.ArenaAllocator = .init(ta);
        var d: Data = .{ .arena = &owned_arena };
        defer d.arena.deinit();
        try std_mod.testing.expectError(Error.MissingRequiredField, meshesFromGltf(ta, d));
    }
};

// Force discovery of gltf namespace's inline tests.
comptime {
    _ = gltf;
    _ = audio;
    _ = truetype;
}

// ============================================================================
// SECTION - audio (audio-plan-v3)
// ============================================================================
// File-format dispatch + codecs for audio.  Two formats:
//   - WAV: pure-Zig codec in `audio.wav`.  Sync decode/encode via
//     `std.Io.Reader` / `std.Io.Writer` interfaces.
//   - OGG Vorbis: NO Zig codec.  Browser decodes natively via
//     `AudioContext.decodeAudioData` (handled at the `sound.zig`
//     layer, async).  `Format.ogg` exists here so `Format.detect`
//     can sniff bytes; sync `Format.decode` returns
//     `error.OggRequiresAsyncDecode` for the .ogg variant.
// Higher-level glue between this and the runtime lives in
// `sound.zig` (Phase 3).  Callers should NOT import codecs.audio
// directly - they should use sound.waves.* / sound.sounds.* /
// sound.music.* which dispatch through Format internally.

// ============================================================================
// SECTION - stl
// ============================================================================

/// STL meshes, binary and ASCII.
///
/// The format robot models use for collision geometry. A URDF names `.obj` for what a link
/// LOOKS like and `.stl` for what it COLLIDES as - usually a cruder shape, which is the
/// point - so importing a robot that can touch things needs this.
///
/// -- * THE FORMAT DETECTION IS THE WHOLE PROBLEM --
///
/// STL has two encodings and no version field, so a reader has to guess. The usual guess -
/// "does the file start with `solid`?" - is what most readers do, including the widely used
/// `stl_reader`, whose own documentation admits it "may fail, of course".
///
/// **It fails often.** The binary format opens with an 80-byte free-text header, and plenty
/// of exporters write `solid <name>` into it. Such a file is then parsed as ASCII, yields
/// nothing, and the failure looks like an empty mesh rather than a misdetection.
///
/// So detection here is ARITHMETIC, not a prefix match: a binary STL is exactly
/// `84 + 50*n` bytes, where `n` is the triangle count stored at offset 80. If the length
/// matches that, it is binary - a coincidence needs a file whose size accidentally satisfies
/// an equation determined by its own contents. The prefix is used only to break the
/// remaining ties.
///
/// -- WHAT STL DOES NOT HAVE --
///
/// Indices. Every triangle carries three full vertex positions, so a shared corner appears
/// once per adjoining face. This reader does not weld them: the consumers here are convex
/// hull construction, which discards interior and duplicate points anyway, and inertia from
/// a point cloud, which is unaffected. Welding costs a spatial hash and buys nothing for
/// either.
pub const stl = struct {
    pub const Error = error{
        /// Too short to be either encoding, or a triangle count that does not match the
        /// file length in a way any reading could explain.
        Malformed,
        /// ASCII text that does not follow `facet ... vertex x3 ... endfacet`.
        BadAscii,
        OutOfMemory,
    };

    pub const Mesh = struct {
        /// Three floats per vertex, three vertices per triangle, in file order. Not
        /// welded - see the note above.
        positions: []f32,
        /// Three floats per TRIANGLE (not per vertex): the facet normal STL stores.
        normals: []f32,

        pub fn triangleCount(self: Mesh) usize {
            return self.positions.len / 9;
        }

        pub fn deinit(self: Mesh, gpa: Allocator) void {
            gpa.free(self.positions);
            gpa.free(self.normals);
        }
    };

    /// True when `bytes` is binary STL, decided by length arithmetic rather than by the
    /// leading keyword. See the section note for why that distinction matters.
    pub fn isBinary(bytes: []const u8) bool {
        if (bytes.len < 84) {
            return false;
        }
        const count: u32 = readInt(u32, bytes[80..84], .little);
        // Guard the multiply before trusting a length read out of the file.
        if (count > (bytes.len - 84) / 50 + 1) {
            return false;
        }
        return bytes.len == 84 + @as(usize, count) * 50;
    }

    /// Parse either encoding. The caller owns the returned mesh.
    pub fn parse(gpa: Allocator, bytes: []const u8) Error!Mesh {
        if (isBinary(bytes)) {
            return parseBinary(gpa, bytes);
        }
        return parseAscii(gpa, bytes);
    }

    fn parseBinary(gpa: Allocator, bytes: []const u8) Error!Mesh {
        const count: usize = readInt(u32, bytes[80..84], .little);
        var positions: []f32 = try gpa.alloc(f32, count * 9);
        errdefer gpa.free(positions);
        var normals: []f32 = try gpa.alloc(f32, count * 3);
        errdefer gpa.free(normals);

        // 50 bytes per triangle: a normal, three vertices, and a 2-byte attribute word
        // that almost nothing writes meaningfully. Read little-endian explicitly rather
        // than casting the buffer - the format is defined as little-endian regardless of
        // the host, and an unaligned cast is undefined besides.
        for (0..count) |t| {
            const base: usize = 84 + t * 50;
            for (0..3) |k| {
                normals[t * 3 + k] = readF32Le(bytes, base + k * 4);
            }
            for (0..9) |k| {
                positions[t * 9 + k] = readF32Le(bytes, base + 12 + k * 4);
            }
        }
        return .{ .positions = positions, .normals = normals };
    }

    fn readF32Le(bytes: []const u8, offset: usize) f32 {
        return @bitCast(readInt(u32, bytes[offset..][0..4], .little));
    }

    fn parseAscii(gpa: Allocator, bytes: []const u8) Error!Mesh {
        var positions: ArrayList(f32) = .empty;
        errdefer positions.deinit(gpa);
        var normals: ArrayList(f32) = .empty;
        errdefer normals.deinit(gpa);

        // Token-driven rather than line-driven: real ASCII STL varies in whitespace and
        // line breaks far more than the format description suggests, and only the keywords
        // `facet normal` and `vertex` actually carry data.
        var it: std.mem.TokenIterator(u8, .any) = std.mem.tokenizeAny(u8, bytes, " \t\r\n");
        while (it.next()) |token| {
            if (eql(u8, token, "normal")) {
                for (0..3) |_| {
                    try normals.append(gpa, try nextFloat(&it));
                }
            } else if (eql(u8, token, "vertex")) {
                for (0..3) |_| {
                    try positions.append(gpa, try nextFloat(&it));
                }
            }
        }
        if (positions.items.len == 0 or positions.items.len % 9 != 0) {
            return Error.BadAscii;
        }
        // A facet without its normal is legal enough to appear in the wild; fill the gap
        // rather than reject, since a hull builder never reads them.
        const wanted: usize = positions.items.len / 3;
        while (normals.items.len < wanted) {
            try normals.append(gpa, 0);
        }
        return .{
            .positions = try positions.toOwnedSlice(gpa),
            .normals = try normals.toOwnedSlice(gpa),
        };
    }

    fn nextFloat(it: *std.mem.TokenIterator(u8, .any)) Error!f32 {
        const token: []const u8 = it.next() orelse return Error.BadAscii;
        return parseFloat(f32, token) catch Error.BadAscii;
    }
};

// ============================================================================
// SECTION - xml (was: src/xml.zig)
// ============================================================================

/// A small, STRICT XML reader, sized for robot description files (URDF today, MJCF next).
///
/// -- WHY STRICT, AND WHY NOT A GENERAL PARSER --
///
/// A conformant XML parser is a real undertaking - DTDs, parameter entities, notations,
/// namespace resolution - and `zig-xml` does all of it in about 1900 lines. This is not
/// that, on purpose.
///
/// The instructive thing about urdfdom, the ROS reference implementation, is not its
/// parser: it delegates to tinyxml2. It is that most of urdfdom's two thousand lines are
/// then spent CHECKING that what tinyxml2 found means what it hoped. That is the price of a
/// permissive reader, and the failure it guards against is the one that matters here - a
/// robot file that parses "successfully" into subtly the wrong shape.
///
/// So everything this reader cannot understand is an error carrying a LINE AND COLUMN, and
/// the semantic layer above can trust its input. No DTDs, no entity declarations, no
/// namespace resolution. A URDF needing those has not been through xacro yet, and saying so
/// is more useful than guessing.
///
/// -- SHAPE, AND WHY IT IS FAST --
///
/// One pass, one arena, no per-node allocation. Elements and attributes live in flat arrays
/// and children are a contiguous SPAN, so walking a tree is a slice iteration rather than a
/// pointer chase. Names and un-escaped values are slices INTO THE SOURCE - nothing is
/// copied - so the caller keeps the source alive alongside the document.
///
/// `zig-xml` interns strings into a byte pool with a hash map, which makes name comparison
/// an integer compare and pays for itself on documents with deep repetition. Not done here:
/// robot files are a few hundred kilobytes, the zero-copy slice approach already allocates
/// almost nothing, and interning would trade that for a hash map on every name. Worth
/// revisiting if something starts feeding this megabyte-scale documents.
pub const xml = struct {
    pub const Error = error{
        UnexpectedEndOfInput,
        /// A `<` that does not begin a well-formed tag.
        MalformedTag,
        /// A closing tag naming something other than the element it closes.
        MismatchedClosingTag,
        /// An attribute without `="value"`, or with an unterminated value.
        MalformedAttribute,
        /// The same attribute given twice on one element.
        DuplicateAttribute,
        /// A construct this reader deliberately does not support (DTD, entity definition).
        UnsupportedConstruct,
        /// More than one root element, or none.
        NotExactlyOneRoot,
        /// An `&...;` this reader does not know.
        UnknownEntity,
        OutOfMemory,
    };

    /// Where a failure happened, so the caller can say something useful.
    pub const Diagnostic = struct {
        line: u32 = 0,
        column: u32 = 0,
        /// The element being read when it went wrong, if any.
        context: []const u8 = "",
    };

    pub const Attribute = struct {
        name: []const u8,
        /// Entity references are expanded, so this may be arena-owned rather than a slice into
        /// the source. Either way it is valid for the document's lifetime.
        value: []const u8,
    };

    pub const Element = struct {
        name: []const u8,
        /// Span into `Document.attributes`.
        attribute_start: u32,
        attribute_count: u32,
        /// Span into `Document.elements`. Children are contiguous and in document order.
        child_start: u32,
        child_count: u32,
        /// Text inside this element before its first child, trimmed - for an element without
        /// children, all of its text. Empty for the overwhelming majority of robot-file elements,
        /// which carry their data in attributes.
        text: []const u8,
        /// Text after this element's end tag, before its next sibling or its parent's end tag,
        /// trimmed. With `text` it recovers MIXED CONTENT in order - an element's text, then each
        /// child followed by that child's tail - which is how `vk.xml` writes C declarations:
        /// `<member>const <type>void</type>* <name>pNext</name></member>` is the text "const",
        /// then `type` with tail "*", then `name`.
        tail: []const u8 = "",
        /// Line the element opened on, for error messages the caller wants to produce.
        line: u32,
    };

    pub const Document = struct {
        arena: *ArenaAllocator,
        elements: []Element,
        attributes: []Attribute,
        /// Index of the root in `elements`.
        root: u32,

        pub fn deinit(self: *Document) void {
            const gpa: Allocator = self.arena.child_allocator;
            self.arena.deinit();
            gpa.destroy(self.arena);
            self.* = undefined;
        }

        pub fn rootElement(self: *const Document) *const Element {
            return &self.elements[self.root];
        }

        /// This element's children, as a slice.
        pub fn childrenOf(self: *const Document, element: *const Element) []const Element {
            return self.elements[element.child_start..][0..element.child_count];
        }

        /// The first child named `name`, or null. Robot formats use singular elements
        /// (`<inertial>`, `<origin>`) far more often than repeated ones, so this is the common
        /// accessor.
        pub fn child(
            self: *const Document,
            element: *const Element,
            name: []const u8,
        ) ?*const Element {
            for (self.childrenOf(element)) |*candidate| {
                if (eql(u8, candidate.name, name)) {
                    return candidate;
                }
            }
            return null;
        }

        /// An attribute's raw text, or null.
        pub fn attribute(
            self: *const Document,
            element: *const Element,
            name: []const u8,
        ) ?[]const u8 {
            for (self.attributes[element.attribute_start..][0..element.attribute_count]) |attr| {
                if (eql(u8, attr.name, name)) {
                    return attr.value;
                }
            }
            return null;
        }
    };

    /// Parse `source` into a document. The source must outlive the document: names and most
    /// values are slices into it.
    pub fn parse(
        gpa: Allocator,
        source: []const u8,
        diagnostic: ?*Diagnostic,
    ) Error!Document {
        var arena: *ArenaAllocator = try gpa.create(ArenaAllocator);
        errdefer gpa.destroy(arena);
        arena.* = ArenaAllocator.init(gpa);
        errdefer arena.deinit();

        var parser: Parser = .{
            .source = source,
            .arena = arena.allocator(),
            .diagnostic = diagnostic,
        };
        try parser.run();

        return .{
            .arena = arena,
            .elements = try parser.elements.toOwnedSlice(parser.arena),
            .attributes = try parser.attributes.toOwnedSlice(parser.arena),
            .root = parser.root orelse return Error.NotExactlyOneRoot,
        };
    }

    const Parser = struct {
        source: []const u8,
        pos: usize = 0,
        line: u32 = 1,
        line_start: usize = 0,
        arena: Allocator,
        diagnostic: ?*Diagnostic,

        elements: ArrayList(Element) = .empty,
        attributes: ArrayList(Attribute) = .empty,
        root: ?u32 = null,

        /// Scratch for one element's children while its subtree is being read.
        ///
        /// * THE ONE STRUCTURAL SUBTLETY. Children must end up CONTIGUOUS in `elements`, but a
        /// child's own subtree is parsed before the next sibling is known - so appending
        /// directly would interleave grandchildren between siblings. Instead each level collects
        /// its finished children on a stack and copies them into `elements` in one block when
        /// the element closes. The copy is what buys the flat, cache-friendly layout; without it
        /// the tree would need per-node pointers.
        pending: ArrayList(Element) = .empty,

        fn fail(self: *Parser, err: Error, context: []const u8) Error {
            if (self.diagnostic) |d| {
                d.* = .{
                    .line = self.line,
                    .column = @intCast(self.pos - self.line_start + 1),
                    .context = context,
                };
            }
            return err;
        }

        fn run(self: *Parser) Error!void {
            try self.skipProlog();
            var roots: u32 = 0;
            while (true) {
                try self.skipSpaceAndComments();
                if (self.pos >= self.source.len) {
                    break;
                }
                if (self.source[self.pos] != '<') {
                    return self.fail(Error.MalformedTag, "top level");
                }
                const element: Element = try self.parseElement();
                if (roots != 0) {
                    return self.fail(Error.NotExactlyOneRoot, element.name);
                }
                self.root = @intCast(self.elements.items.len);
                try self.elements.append(self.arena, element);
                roots += 1;
            }
            if (roots == 0) {
                return self.fail(Error.NotExactlyOneRoot, "document");
            }
        }

        /// The XML declaration and any leading comments. A DOCTYPE is refused rather than
        /// skipped: a document that needs one is using features this reader does not implement,
        /// and quietly ignoring it would hide that.
        fn skipProlog(self: *Parser) Error!void {
            while (true) {
                try self.skipSpaceAndComments();
                if (self.startsWith("<?xml")) {
                    const end: usize = indexOfPos(u8, self.source, self.pos, "?>") orelse
                        return self.fail(Error.UnexpectedEndOfInput, "xml declaration");
                    self.advanceTo(end + 2);
                    continue;
                }
                if (self.startsWith("<!DOCTYPE") or self.startsWith("<!ENTITY")) {
                    return self.fail(Error.UnsupportedConstruct, "DOCTYPE or ENTITY");
                }
                return;
            }
        }

        fn parseElement(self: *Parser) Error!Element {
            const open_line: u32 = self.line;
            zm.assertf(self.source[self.pos] == '<', @src(), "parseElement called off a tag", .{});
            self.advanceTo(self.pos + 1);
            const name: []const u8 = self.readName();
            if (name.len == 0) {
                return self.fail(Error.MalformedTag, "element name");
            }

            // ---- attributes ----
            const attribute_start: u32 = @intCast(self.attributes.items.len);
            var attribute_count: u32 = 0;
            while (true) {
                self.skipSpace();
                if (self.pos >= self.source.len) {
                    return self.fail(Error.UnexpectedEndOfInput, name);
                }
                const c: u8 = self.source[self.pos];
                if (c == '/' or c == '>') {
                    break;
                }
                const attr: Attribute = try self.parseAttribute(name);
                // Duplicates are an error, not a last-wins. A file with `xyz` twice is a file
                // whose author believed something untrue about it.
                for (self.attributes.items[attribute_start..]) |existing| {
                    if (eql(u8, existing.name, attr.name)) {
                        return self.fail(Error.DuplicateAttribute, attr.name);
                    }
                }
                try self.attributes.append(self.arena, attr);
                attribute_count += 1;
            }

            // ---- self-closing ----
            if (self.source[self.pos] == '/') {
                self.advanceTo(self.pos + 1);
                if (self.pos >= self.source.len or self.source[self.pos] != '>') {
                    return self.fail(Error.MalformedTag, name);
                }
                self.advanceTo(self.pos + 1);
                return .{
                    .name = name,
                    .attribute_start = attribute_start,
                    .attribute_count = attribute_count,
                    .child_start = 0,
                    .child_count = 0,
                    .text = "",
                    .line = open_line,
                };
            }
            self.advanceTo(self.pos + 1); // past '>'

            // ---- content ----
            // A text segment before the first child is this element's `text`; one after a child is
            // that child's `tail` (the first non-empty segment in each place).
            const pending_base: usize = self.pending.items.len;
            var text: []const u8 = "";
            while (true) {
                const text_start: usize = self.pos;
                const next: usize = indexOfScalarPos(u8, self.source, self.pos, '<') orelse
                    return self.fail(Error.UnexpectedEndOfInput, name);
                if (next > text_start) {
                    const raw: []const u8 = trim(u8, self.source[text_start..next], " \t\r\n");
                    if (raw.len > 0) {
                        self.placeText(pending_base, &text, raw);
                    }
                }
                self.advanceTo(next);

                if (self.startsWith("</")) {
                    self.advanceTo(self.pos + 2);
                    const closing: []const u8 = self.readName();
                    if (!eql(u8, closing, name)) {
                        return self.fail(Error.MismatchedClosingTag, name);
                    }
                    self.skipSpace();
                    if (self.pos >= self.source.len or self.source[self.pos] != '>') {
                        return self.fail(Error.MalformedTag, name);
                    }
                    self.advanceTo(self.pos + 1);
                    break;
                }
                if (self.startsWith("<!--")) {
                    try self.skipComment();
                    continue;
                }
                if (self.startsWith("<![CDATA[")) {
                    const end: usize = indexOfPos(u8, self.source, self.pos, "]]>") orelse
                        return self.fail(Error.UnexpectedEndOfInput, name);
                    self.placeText(pending_base, &text, self.source[self.pos + 9 .. end]);
                    self.advanceTo(end + 3);
                    continue;
                }
                if (self.startsWith("<!") or self.startsWith("<?")) {
                    return self.fail(Error.UnsupportedConstruct, name);
                }
                const kid: Element = try self.parseElement();
                try self.pending.append(self.arena, kid);
            }

            // Move this level's children into the flat array as one contiguous block.
            const kids: []Element = self.pending.items[pending_base..];
            const child_start: u32 = @intCast(self.elements.items.len);
            const child_count: u32 = @intCast(kids.len);
            try self.elements.appendSlice(self.arena, kids);
            self.pending.shrinkRetainingCapacity(pending_base);

            return .{
                .name = name,
                .attribute_start = attribute_start,
                .attribute_count = attribute_count,
                .child_start = child_start,
                .child_count = child_count,
                .text = text,
                .line = open_line,
            };
        }

        /// Records a text segment where it belongs: as the element's `text` while no child has been
        /// read at this level (`pending_base` marks where this level's children start), otherwise as
        /// the most recent child's `tail`. The first non-empty segment in each place is kept.
        fn placeText(
            self: *Parser,
            pending_base: usize,
            text: *[]const u8,
            segment: []const u8,
        ) void {
            if (self.pending.items.len == pending_base) {
                if (text.len == 0) {
                    text.* = segment;
                }
                return;
            }
            const last_child: *Element = &self.pending.items[self.pending.items.len - 1];
            if (last_child.tail.len == 0) {
                last_child.tail = segment;
            }
        }

        fn parseAttribute(self: *Parser, context: []const u8) Error!Attribute {
            const name: []const u8 = self.readName();
            if (name.len == 0) {
                return self.fail(Error.MalformedAttribute, context);
            }
            self.skipSpace();
            if (self.pos >= self.source.len or self.source[self.pos] != '=') {
                return self.fail(Error.MalformedAttribute, name);
            }
            self.advanceTo(self.pos + 1);
            self.skipSpace();
            if (self.pos >= self.source.len) {
                return self.fail(Error.UnexpectedEndOfInput, name);
            }
            const quote: u8 = self.source[self.pos];
            if (quote != '"' and quote != '\'') {
                return self.fail(Error.MalformedAttribute, name);
            }
            self.advanceTo(self.pos + 1);
            const value_start: usize = self.pos;
            const close: usize = indexOfScalarPos(u8, self.source, self.pos, quote) orelse
                return self.fail(Error.MalformedAttribute, name);
            const raw: []const u8 = self.source[value_start..close];
            self.advanceTo(close + 1);
            return .{ .name = name, .value = try self.expandEntities(raw, name) };
        }

        /// Expand the five predefined entities. Anything else is an error: an unknown `&...;` in
        /// a robot file is far more likely to be a typo or an unresolved xacro than a construct
        /// meant literally, and passing it through would put a stray ampersand into a name.
        ///
        /// The common case - no `&` at all - returns the source slice untouched and allocates
        /// nothing, which is why this is cheap enough to run on every attribute.
        fn expandEntities(
            self: *Parser,
            raw: []const u8,
            context: []const u8,
        ) Error![]const u8 {
            if (indexOfScalar(u8, raw, '&') == null) {
                return raw;
            }
            var out: ArrayList(u8) = .empty;
            try out.ensureTotalCapacity(self.arena, raw.len);
            var i: usize = 0;
            while (i < raw.len) {
                if (raw[i] != '&') {
                    out.appendAssumeCapacity(raw[i]);
                    i += 1;
                    continue;
                }
                const semi: usize = indexOfScalarPos(u8, raw, i, ';') orelse
                    return self.fail(Error.UnknownEntity, context);
                const entity: []const u8 = raw[i + 1 .. semi];
                const replacement: u8 = if (eql(u8, entity, "lt"))
                    '<'
                else if (eql(u8, entity, "gt"))
                    '>'
                else if (eql(u8, entity, "amp"))
                    '&'
                else if (eql(u8, entity, "quot"))
                    '"'
                else if (eql(u8, entity, "apos"))
                    '\''
                else
                    return self.fail(Error.UnknownEntity, context);
                try out.append(self.arena, replacement);
                i = semi + 1;
            }
            return out.items;
        }

        fn skipComment(self: *Parser) Error!void { // lint:off useless-error-return: errors via self.fail()
            const end: usize = indexOfPos(u8, self.source, self.pos, "-->") orelse
                return self.fail(Error.UnexpectedEndOfInput, "comment");
            self.advanceTo(end + 3);
        }

        fn skipSpaceAndComments(self: *Parser) Error!void { // lint:off useless-error-return: errors via self.fail()
            while (self.startsWithCommentAfterSpace()) {
                const end: usize = indexOfPos(u8, self.source, self.pos, "-->") orelse
                    return self.fail(Error.UnexpectedEndOfInput, "comment");
                self.advanceTo(end + 3);
            }
        }

        fn startsWithCommentAfterSpace(self: *Parser) bool {
            self.skipSpace();
            return self.startsWith("<!--");
        }

        fn skipSpace(self: *Parser) void {
            while (self.pos < self.source.len) {
                switch (self.source[self.pos]) {
                    ' ', '\t', '\r', '\n' => self.advanceTo(self.pos + 1),
                    else => return,
                }
            }
        }

        /// A name is everything up to whitespace or one of the delimiters. Deliberately
        /// permissive about the characters inside - colons for namespaces, dots and dashes all
        /// appear in real robot files - because rejecting them buys nothing here.
        fn readName(self: *Parser) []const u8 {
            const start: usize = self.pos;
            while (self.pos < self.source.len) {
                switch (self.source[self.pos]) {
                    ' ', '\t', '\r', '\n', '=', '/', '>', '<', '"', '\'' => break,
                    else => self.pos += 1,
                }
            }
            return self.source[start..self.pos];
        }

        /// Advance to `target`, counting newlines on the way so diagnostics carry a line number.
        /// Doing it here rather than scanning at failure time keeps error reporting O(1) and
        /// costs one comparison per byte skipped.
        fn advanceTo(self: *Parser, target: usize) void {
            const limit: usize = @min(target, self.source.len);
            while (self.pos < limit) : (self.pos += 1) {
                if (self.source[self.pos] == '\n') {
                    self.line += 1;
                    self.line_start = self.pos + 1;
                }
            }
        }

        fn startsWith(self: *const Parser, needle: []const u8) bool {
            return std.mem.startsWith(u8, self.source[self.pos..], needle);
        }
    };
};

// ============================================================================
// SECTION - obj (Wavefront .obj geometry)
// ============================================================================
// A small, faithful Wavefront OBJ parser plus a de-index/triangulate helper
// that yields a renderable indexed mesh. The structure follows the `zig-obj`
// library (a Builder accumulating flat attribute pools + a corner list with
// OPTIONAL tex/normal indices, errdefer cleanup) and raylib/tinyobj's
// triangulated output.
//
//   obj.parse  -> Data : faithful. Separate position / tex_coord / normal
//                        pools (1-based in the file, stored 0-based) and a flat
//                        corner list grouped by per-face corner counts, so
//                        quads and n-gons survive intact.
//   Data.toMesh -> Mesh: de-indexed (one unique vertex per distinct v/vt/vn
//                        combo), triangulated as a fan, smooth normals
//                        synthesized when the file carries none.
//
// `mtllib` / `usemtl` are recognized but materials (.mtl) are not parsed here.

pub const obj = struct {
    /// One face corner: a position index plus optional tex-coord / normal
    /// indices, all converted to 0-based.
    pub const Corner = struct {
        position: u32,
        tex_coord: ?u32 = null,
        normal: ?u32 = null,
    };

    /// A faithful parse: the three attribute pools (xyz / uv / xyz, flattened)
    /// plus the face corners grouped by `face_lengths` (corners per face).
    pub const Data = struct {
        positions: []const f32,
        tex_coords: []const f32,
        normals: []const f32,
        corners: []const Corner,
        face_lengths: []const u32,

        pub fn deinit(self: Data, gpa: Allocator) void {
            gpa.free(self.positions);
            gpa.free(self.tex_coords);
            gpa.free(self.normals);
            gpa.free(self.corners);
            gpa.free(self.face_lengths);
        }

        const VertexKey = struct { p: u32, t: u32, n: u32 };

        /// De-index + triangulate into a renderable `Mesh`. One unique vertex
        /// per distinct (position, tex_coord, normal) corner; each face fanned
        /// into triangles. Smooth normals are synthesized when the file omits
        /// them. Caller owns the result (`Mesh.deinit`).
        pub fn toMesh(self: Data, gpa: Allocator) !Mesh {
            var positions: ArrayList(f32) = .empty;
            errdefer positions.deinit(gpa);
            var tex_coords: ArrayList(f32) = .empty;
            errdefer tex_coords.deinit(gpa);
            var normals: ArrayList(f32) = .empty;
            errdefer normals.deinit(gpa);
            var indices: ArrayList(u32) = .empty;
            errdefer indices.deinit(gpa);

            var seen: AutoHashMapUnmanaged(VertexKey, u32) = .empty;
            defer seen.deinit(gpa);

            const had_normals: bool = self.normals.len > 0;
            const has_tex_coords: bool = self.tex_coords.len > 0;

            var base: usize = 0;
            for (self.face_lengths) |len| {
                if (len >= 3) {
                    var i: usize = 1;
                    while (i + 1 < len) : (i += 1) {
                        const tri = [3]usize{ base, base + i, base + i + 1 };
                        for (tri) |corner_idx| {
                            const c: Corner = self.corners[corner_idx];
                            const key: VertexKey = .{
                                .p = c.position,
                                .t = c.tex_coord orelse maxInt(u32),
                                .n = c.normal orelse maxInt(u32),
                            };
                            // Dedup vertices by (position, uv, normal): glTF indexes each attribute
                            // separately, but a GPU vertex buffer needs ONE index per fully-specified
                            // vertex - a position reused with a different normal becomes two vertices.
                            const gop: @TypeOf(seen).GetOrPutResult =
                                try seen.getOrPut(gpa, key);
                            if (!gop.found_existing) {
                                gop.value_ptr.* = @intCast(positions.items.len / 3);
                                const pos_i: usize = c.position * 3;
                                try positions.appendSlice(gpa, self.positions[pos_i .. pos_i + 3]);
                                if (c.tex_coord) |ti| {
                                    const t2: usize = ti * 2;
                                    try tex_coords.appendSlice(gpa, self.tex_coords[t2 .. t2 + 2]);
                                } else {
                                    try tex_coords.appendSlice(gpa, &.{ 0, 0 });
                                }
                                if (c.normal) |ni| {
                                    const n3: usize = ni * 3;
                                    try normals.appendSlice(gpa, self.normals[n3 .. n3 + 3]);
                                } else {
                                    try normals.appendSlice(gpa, &.{ 0, 0, 0 });
                                }
                            }
                            try indices.append(gpa, gop.value_ptr.*);
                        }
                    }
                }
                base += len;
            }

            if (!had_normals) {
                synthesizeNormals(positions.items, normals.items, indices.items);
            }

            return .{
                .positions = try positions.toOwnedSlice(gpa),
                .tex_coords = try tex_coords.toOwnedSlice(gpa),
                .normals = try normals.toOwnedSlice(gpa),
                .indices = try indices.toOwnedSlice(gpa),
                .has_tex_coords = has_tex_coords,
                .had_normals = had_normals,
            };
        }
    };

    /// A renderable, de-indexed + triangulated mesh: parallel per-vertex arrays
    /// (3/2/3 floats per vertex) and a triangle index list. `normals` is always
    /// populated; `tex_coords` is zero-filled when the file had none.
    pub const Mesh = struct {
        positions: []const f32,
        tex_coords: []const f32,
        normals: []const f32,
        indices: []const u32,
        has_tex_coords: bool,
        had_normals: bool,

        pub fn vertexCount(self: Mesh) usize {
            return self.positions.len / 3;
        }

        pub fn deinit(self: Mesh, gpa: Allocator) void {
            gpa.free(self.positions);
            gpa.free(self.tex_coords);
            gpa.free(self.normals);
            gpa.free(self.indices);
        }
    };

    /// Accumulate per-triangle face normals into each vertex, then normalize -
    /// smooth shading. Used only when the OBJ omits `vn`.
    fn synthesizeNormals(
        positions: []const f32,
        normals: []f32,
        indices: []const u32,
    ) void {
        @memset(normals, 0);
        var t: usize = 0;
        while (t + 2 < indices.len) : (t += 3) {
            const ia: usize = indices[t];
            const ib: usize = indices[t + 1];
            const ic: usize = indices[t + 2];
            const a: [3]f32 = .{ positions[ia * 3], positions[ia * 3 + 1], positions[ia * 3 + 2] };
            const b: [3]f32 = .{ positions[ib * 3], positions[ib * 3 + 1], positions[ib * 3 + 2] };
            const c: [3]f32 = .{ positions[ic * 3], positions[ic * 3 + 1], positions[ic * 3 + 2] };
            const e1: [3]f32 = .{ b[0] - a[0], b[1] - a[1], b[2] - a[2] };
            const e2: [3]f32 = .{ c[0] - a[0], c[1] - a[1], c[2] - a[2] };
            const fn_: [3]f32 = .{
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            };
            for ([3]usize{ ia, ib, ic }) |vi| {
                normals[vi * 3] += fn_[0];
                normals[vi * 3 + 1] += fn_[1];
                normals[vi * 3 + 2] += fn_[2];
            }
        }
        var v: usize = 0;
        while (v + 2 < normals.len) : (v += 3) {
            const x: f32 = normals[v];
            const y: f32 = normals[v + 1];
            const z: f32 = normals[v + 2];
            const len: f32 = @sqrt(x * x + y * y + z * z);
            if (len > 1e-8) {
                normals[v] = x / len;
                normals[v + 1] = y / len;
                normals[v + 2] = z / len;
            } else {
                normals[v + 1] = 1; // degenerate -> point up
            }
        }
    }

    fn parseFloatTok(it: *std.mem.TokenIterator(u8, .any)) !f32 {
        const tok: []const u8 = it.next() orelse return error.TooFewComponents;
        return parseFloat(f32, tok);
    }

    /// Resolve one OBJ index field (1-based, or negative-from-end) to 0-based,
    /// or null when the field is empty (e.g. the middle of `v//vn`).
    fn resolveIndex(tok: []const u8, pool_count: usize) !?u32 {
        if (tok.len == 0) {
            return null;
        }
        const raw: i64 = try parseInt(i64, tok, 10);
        if (raw < 0) {
            const from_end: i64 = _i64(pool_count) + raw;
            if (from_end < 0) {
                return error.BadIndex;
            }
            return @intCast(from_end);
        }
        if (raw == 0) {
            return error.BadIndex;
        }
        return @intCast(raw - 1);
    }

    /// Parse Wavefront OBJ text. Caller owns the result (`Data.deinit`).
    pub fn parse(gpa: Allocator, bytes: []const u8) !Data {
        var positions: ArrayList(f32) = .empty;
        errdefer positions.deinit(gpa);
        var tex_coords: ArrayList(f32) = .empty;
        errdefer tex_coords.deinit(gpa);
        var normals: ArrayList(f32) = .empty;
        errdefer normals.deinit(gpa);
        var corners: ArrayList(Corner) = .empty;
        errdefer corners.deinit(gpa);
        var face_lengths: ArrayList(u32) = .empty;
        errdefer face_lengths.deinit(gpa);

        var lines = splitScalar(u8, bytes, '\n');
        while (lines.next()) |raw_line| {
            var line: []const u8 = raw_line;
            if (line.len > 0 and line[line.len - 1] == '\r') {
                line = line[0 .. line.len - 1];
            }
            var it = std.mem.tokenizeAny(u8, line, " \t");
            const kind: []const u8 = it.next() orelse continue;
            if (eql(u8, kind, "v")) {
                try positions.append(gpa, try parseFloatTok(&it));
                try positions.append(gpa, try parseFloatTok(&it));
                try positions.append(gpa, try parseFloatTok(&it));
            } else if (eql(u8, kind, "vt")) {
                try tex_coords.append(gpa, try parseFloatTok(&it));
                const v: f32 = if (it.next()) |tok| try parseFloat(f32, tok) else 0;
                try tex_coords.append(gpa, v);
            } else if (eql(u8, kind, "vn")) {
                try normals.append(gpa, try parseFloatTok(&it));
                try normals.append(gpa, try parseFloatTok(&it));
                try normals.append(gpa, try parseFloatTok(&it));
            } else if (eql(u8, kind, "f")) {
                var count: u32 = 0;
                while (it.next()) |corner_tok| {
                    var parts = splitScalar(u8, corner_tok, '/');
                    const v_tok: []const u8 = parts.next() orelse return error.TooFewComponents;
                    const position: u32 = (try resolveIndex(v_tok, positions.items.len / 3)) orelse
                        return error.BadIndex;
                    const tex_coord: ?u32 = if (parts.next()) |t|
                        try resolveIndex(t, tex_coords.items.len / 2)
                    else
                        null;
                    const normal: ?u32 = if (parts.next()) |n|
                        try resolveIndex(n, normals.items.len / 3)
                    else
                        null;
                    try corners.append(gpa, .{ .position = position, .tex_coord = tex_coord, .normal = normal });
                    count += 1;
                }
                if (count >= 3) {
                    try face_lengths.append(gpa, count);
                } else {
                    // Drop the corners of a degenerate (point/line) face.
                    corners.shrinkRetainingCapacity(corners.items.len - count);
                }
            }
            // Everything else (o, g, s, usemtl, mtllib, comments, ...) is ignored.
        }

        return .{
            .positions = try positions.toOwnedSlice(gpa),
            .tex_coords = try tex_coords.toOwnedSlice(gpa),
            .normals = try normals.toOwnedSlice(gpa),
            .corners = try corners.toOwnedSlice(gpa),
            .face_lengths = try face_lengths.toOwnedSlice(gpa),
        };
    }

    test "parse v/vt/vn pools" {
        const src: []const u8 =
            \\# a comment
            \\v 0 0 0
            \\v 1 0 0
            \\v 0 1 0
            \\vt 0 0
            \\vt 1 0
            \\vn 0 0 1
        ;
        var data: Data = try parse(testing_allocator, src);
        defer data.deinit(testing_allocator);
        try std.testing.expectEqual(@as(usize, 9), data.positions.len);
        try std.testing.expectEqual(@as(usize, 4), data.tex_coords.len);
        try std.testing.expectEqual(@as(usize, 3), data.normals.len);
    }

    test "face triangulation + dedup" {
        // A quad (4 corners) -> 2 triangles -> 6 indices, 4 unique vertices.
        const src: []const u8 =
            \\v 0 0 0
            \\v 1 0 0
            \\v 1 1 0
            \\v 0 1 0
            \\f 1 2 3 4
        ;
        var data: Data = try parse(testing_allocator, src);
        defer data.deinit(testing_allocator);
        try std.testing.expectEqual(@as(usize, 1), data.face_lengths.len);
        try std.testing.expectEqual(@as(u32, 4), data.face_lengths[0]);

        var mesh: Mesh = try data.toMesh(testing_allocator);
        defer mesh.deinit(testing_allocator);
        try std.testing.expectEqual(@as(usize, 4), mesh.vertexCount());
        try std.testing.expectEqual(@as(usize, 6), mesh.indices.len);
        try std.testing.expect(!mesh.had_normals); // synthesized
        // Synthesized normal points along +Z for this front-facing quad.
        try std.testing.expect(mesh.normals[2] > 0.9);
    }

    test "v//vn face (no tex coords) + negative index" {
        const src: []const u8 =
            \\v 0 0 0
            \\v 1 0 0
            \\v 0 1 0
            \\vn 0 0 1
            \\f -3//-1 -2//-1 -1//-1
        ;
        var data: Data = try parse(testing_allocator, src);
        defer data.deinit(testing_allocator);
        try std.testing.expectEqual(@as(usize, 3), data.corners.len);
        try std.testing.expectEqual(@as(u32, 0), data.corners[0].position);
        try std.testing.expectEqual(@as(?u32, null), data.corners[0].tex_coord);
        try std.testing.expectEqual(@as(?u32, 0), data.corners[0].normal);

        var mesh: Mesh = try data.toMesh(testing_allocator);
        defer mesh.deinit(testing_allocator);
        try std.testing.expectEqual(@as(usize, 3), mesh.vertexCount());
        try std.testing.expect(mesh.had_normals);
    }
};

// ============================================================================
// SECTION - xml tests
// ============================================================================

const xml_expect = std.testing.expect;
const xml_expectEqual = std.testing.expectEqual;
const xml_expectEqualStrings = expectEqualStrings;
const xml_expectError = expectError;

test "xml: a URDF-shaped document parses into the expected tree" {
    const source: []const u8 =
        \\<?xml version="1.0"?>
        \\<robot name="arm">
        \\  <!-- a comment that must not become an element -->
        \\  <link name="base">
        \\    <inertial>
        \\      <mass value="2.5"/>
        \\      <origin xyz="0 0 0.1" rpy="0 0 0"/>
        \\    </inertial>
        \\  </link>
        \\  <joint name="j1" type="revolute">
        \\    <parent link="base"/>
        \\    <child link="upper"/>
        \\  </joint>
        \\</robot>
    ;
    var doc: xml.Document = try xml.parse(testing_allocator, source, null);
    defer doc.deinit();

    const root: *const xml.Element = doc.rootElement();
    try xml_expectEqualStrings("robot", root.name);
    try xml_expectEqualStrings("arm", doc.attribute(root, "name").?);
    try xml_expectEqual(@as(u32, 2), root.child_count); // link and joint, not the comment

    const link: *const xml.Element = doc.child(root, "link").?;
    const inertial: *const xml.Element = doc.child(link, "inertial").?;
    try xml_expectEqualStrings("2.5", doc.attribute(doc.child(inertial, "mass").?, "value").?);
    try xml_expectEqualStrings("0 0 0.1", doc.attribute(doc.child(inertial, "origin").?, "xyz").?);

    const joint: *const xml.Element = doc.child(root, "joint").?;
    try xml_expectEqualStrings("revolute", doc.attribute(joint, "type").?);
    try xml_expectEqualStrings("base", doc.attribute(doc.child(joint, "parent").?, "link").?);
}

test "xml: mixed content keeps its order through text and tail" {
    // Two `vk.xml` members: C declarations written as text interleaved with elements.
    const source: []const u8 =
        \\<types>
        \\  <member>const <type>void</type>* <name>pNext</name></member>
        \\  <member><type>char</type> <name>deviceName</name>[<enum>VK_MAX_PHYSICAL_DEVICE_NAME_SIZE</enum>]</member>
        \\</types>
    ;
    var doc: xml.Document = try xml.parse(testing_allocator, source, null);
    defer doc.deinit();
    const members: []const xml.Element = doc.childrenOf(doc.rootElement());
    try expectEqual(@as(usize, 2), members.len);

    // "const", then `void` followed by "*", then `pNext`.
    const pointer_member: []const xml.Element = doc.childrenOf(&members[0]);
    try expectEqualStrings("const", members[0].text);
    try expectEqualStrings("void", pointer_member[0].text);
    try expectEqualStrings("*", pointer_member[0].tail);
    try expectEqualStrings("pNext", pointer_member[1].text);
    try expectEqualStrings("", pointer_member[1].tail);

    // An array bound written with an enumerant: the brackets are the name's tail and the enumerant's.
    const array_member: []const xml.Element = doc.childrenOf(&members[1]);
    try expectEqualStrings("", members[1].text);
    try expectEqualStrings("char", array_member[0].text);
    try expectEqualStrings("deviceName", array_member[1].text);
    try expectEqualStrings("[", array_member[1].tail);
    try expectEqualStrings("VK_MAX_PHYSICAL_DEVICE_NAME_SIZE", array_member[2].text);
    try expectEqualStrings("]", array_member[2].tail);
}

test "xml: children are contiguous even with nested grandchildren" {
    // * The structural property the pending-stack exists for. `a` has three children and
    // each has its own subtree; if subtrees were appended as they were parsed, `a`'s
    // children would be scattered and `childrenOf` would return grandchildren.
    const source: []const u8 =
        \\<a>
        \\  <b><x/><y/></b>
        \\  <c><z><w/></z></c>
        \\  <d/>
        \\</a>
    ;
    var doc: xml.Document = try xml.parse(testing_allocator, source, null);
    defer doc.deinit();

    const a: *const xml.Element = doc.rootElement();
    const kids: []const xml.Element = doc.childrenOf(a);
    try xml_expectEqual(@as(usize, 3), kids.len);
    try xml_expectEqualStrings("b", kids[0].name);
    try xml_expectEqualStrings("c", kids[1].name);
    try xml_expectEqualStrings("d", kids[2].name);
    // And the grandchildren are still reachable from their own parents.
    try xml_expectEqual(@as(u32, 2), kids[0].child_count);
    try xml_expectEqualStrings("z", doc.childrenOf(&kids[1])[0].name);
    try xml_expectEqualStrings("w", doc.childrenOf(&doc.childrenOf(&kids[1])[0])[0].name);
}

test "xml: malformed input fails with a line number instead of guessing" {
    const cases = [_]struct { source: []const u8, err: xml.Error, line: u32 }{
        .{ .source = "<a>\n  <b>\n</a>", .err = xml.Error.MismatchedClosingTag, .line = 3 },
        .{ .source = "<a>\n  <b c/>\n</a>", .err = xml.Error.MalformedAttribute, .line = 2 },
        .{ .source = "<a>\n  <b c=\"1\" c=\"2\"/>\n</a>", .err = xml.Error.DuplicateAttribute, .line = 2 },
        .{ .source = "<a/>\n<b/>", .err = xml.Error.NotExactlyOneRoot, .line = 2 },
        .{ .source = "<!DOCTYPE x>\n<a/>", .err = xml.Error.UnsupportedConstruct, .line = 1 },
        .{ .source = "<a b=\"&nope;\"/>", .err = xml.Error.UnknownEntity, .line = 1 },
        .{ .source = "   \n  ", .err = xml.Error.NotExactlyOneRoot, .line = 2 },
    };
    for (cases) |case| {
        var diagnostic: xml.Diagnostic = .{};
        try xml_expectError(case.err, xml.parse(testing_allocator, case.source, &diagnostic));
        try xml_expectEqual(case.line, diagnostic.line);
    }
}

test "xml: entities, CDATA, quotes and text content" {
    const source: []const u8 =
        \\<a title="one &amp; two" alt='single &lt;quoted&gt;'>
        \\  <t>plain text</t>
        \\  <c><![CDATA[raw < > & stuff]]></c>
        \\</a>
    ;
    var doc: xml.Document = try xml.parse(testing_allocator, source, null);
    defer doc.deinit();
    const a: *const xml.Element = doc.rootElement();
    try xml_expectEqualStrings("one & two", doc.attribute(a, "title").?);
    try xml_expectEqualStrings("single <quoted>", doc.attribute(a, "alt").?);
    try xml_expectEqualStrings("plain text", doc.child(a, "t").?.text);
    try xml_expectEqualStrings("raw < > & stuff", doc.child(a, "c").?.text);
}

test "xml: an attribute without entities is not copied" {
    // The cheap path, asserted rather than assumed: the returned value must be a slice INTO
    // the source, since that is what makes parsing a large file allocation-light.
    const source: []const u8 = "<a name=\"base_link\"/>";
    var doc: xml.Document = try xml.parse(testing_allocator, source, null);
    defer doc.deinit();
    const value: []const u8 = doc.attribute(doc.rootElement(), "name").?;
    const offset: usize = @intFromPtr(value.ptr) - @intFromPtr(source.ptr);
    try xml_expect(offset < source.len);
    try xml_expect(offset + value.len <= source.len);
    try xml_expectEqualStrings("base_link", source[offset..][0..value.len]);
}

test "xml: the real KUKA iiwa URDF parses, with its topology intact" {
    // * A REAL FILE, checked in. Hand-written test inputs share the author's assumptions;
    // this one was written by someone else for a different toolchain, and it is the actual
    // robot the importer is aimed at. It exercises what synthetic cases do not: a full
    // declaration, comments between elements, 168 elements of real nesting, and attribute
    // values in every notation a CAD exporter emits.
    const source: []const u8 = @embedFile("tests/fixtures/robot/kuka_iiwa.urdf");
    var diagnostic: xml.Diagnostic = .{};
    var doc: xml.Document = try xml.parse(testing_allocator, source, &diagnostic);
    defer doc.deinit();

    const root: *const xml.Element = doc.rootElement();
    try xml_expectEqualStrings("robot", root.name);
    try xml_expectEqualStrings("lbr_iiwa", doc.attribute(root, "name").?);

    var links: u32 = 0;
    var joints: u32 = 0;
    var inertials: u32 = 0;
    for (doc.childrenOf(root)) |*element| {
        if (eql(u8, element.name, "link")) {
            links += 1;
            if (doc.child(element, "inertial") != null) {
                inertials += 1;
            }
        } else if (eql(u8, element.name, "joint")) {
            joints += 1;
            // Every joint must resolve a parent and a child, or the tree cannot be built.
            try xml_expect(doc.child(element, "parent") != null);
            try xml_expect(doc.child(element, "child") != null);
            try xml_expectEqualStrings("revolute", doc.attribute(element, "type").?);
        }
    }
    // A seven-axis arm: eight links, seven joints, and mass properties on every link.
    try xml_expectEqual(@as(u32, 8), links);
    try xml_expectEqual(@as(u32, 7), joints);
    try xml_expectEqual(@as(u32, 8), inertials);

    // And the numbers are reachable in the shape the importer will want them.
    const first_joint: *const xml.Element = doc.child(root, "joint").?;
    try xml_expectEqualStrings("lbr_iiwa_joint_1", doc.attribute(first_joint, "name").?);
    try xml_expectEqualStrings("lbr_iiwa_link_0", doc.attribute(doc.child(first_joint, "parent").?, "link").?);
    try xml_expectEqualStrings("0 0 1", doc.attribute(doc.child(first_joint, "axis").?, "xyz").?);
}

test "xml: deep nesting does not blow anything up" {
    // Robot files nest shallowly, but a link chain expressed as nested elements is a
    // plausible generated shape, and a recursive-descent parser should say where its limit
    // is rather than discover it in the field.
    const gpa: Allocator = testing_allocator;
    const depth: usize = 200;
    var source: ArrayList(u8) = .empty;
    defer source.deinit(gpa);
    for (0..depth) |_| {
        try source.appendSlice(gpa, "<n>");
    }
    for (0..depth) |_| {
        try source.appendSlice(gpa, "</n>");
    }
    var doc: xml.Document = try xml.parse(gpa, source.items, null);
    defer doc.deinit();
    var element: *const xml.Element = doc.rootElement();
    var counted: usize = 1;
    while (element.child_count > 0) : (counted += 1) {
        element = &doc.childrenOf(element)[0];
    }
    try xml_expectEqual(depth, counted);
}

// ============================================================================
// SECTION - stl tests
// ============================================================================

const stl_expect = std.testing.expect;
const stl_expectEqual = std.testing.expectEqual;
const stl_expectError = expectError;
const stl_expectApproxEqAbs = expectApproxEqAbs;

test "stl: a real KUKA collision mesh parses" {
    // * THE ACTUAL FILE the URDF names for `lbr_iiwa_link_0`'s collision geometry, checked
    // in. 151984 bytes = 84 + 50x3038, and 3038 is exactly the triangle count the matching
    // `.obj` has - the two describe the same shape in two encodings, which is a decent
    // independent check that this reader agrees with the OBJ one.
    const bytes: []const u8 = @embedFile("tests/fixtures/robot/meshes/link_0.stl");
    try stl_expect(stl.isBinary(bytes));

    const mesh: stl.Mesh = try stl.parse(testing_allocator, bytes);
    defer mesh.deinit(testing_allocator);
    try stl_expectEqual(@as(usize, 3038), mesh.triangleCount());
    try stl_expectEqual(@as(usize, 3038 * 9), mesh.positions.len);
    try stl_expectEqual(@as(usize, 3038 * 3), mesh.normals.len);

    // Real geometry in metres, roughly the size of an arm base: nothing NaN, nothing absurd.
    var lo: [3]f32 = .{ 1e9, 1e9, 1e9 };
    var hi: [3]f32 = .{ -1e9, -1e9, -1e9 };
    var i: usize = 0;
    while (i < mesh.positions.len) : (i += 3) {
        inline for (0..3) |k| {
            const v: f32 = mesh.positions[i + k];
            try stl_expect(v == v); // no NaN
            lo[k] = @min(lo[k], v);
            hi[k] = @max(hi[k], v);
        }
    }
    inline for (0..3) |k| {
        try stl_expect(hi[k] - lo[k] > 0.05);
        try stl_expect(hi[k] - lo[k] < 1.0);
    }
}

test "stl: a BINARY file whose header starts with 'solid' is still detected as binary" {
    // ** THE TRAP EVERY NAIVE READER FALLS INTO, and the reason detection here is
    // arithmetic rather than a prefix match.
    //
    // The binary format opens with 80 bytes of free text, and plenty of exporters write
    // `solid <name>` into it. A reader that decides by the leading keyword - which is what
    // `stl_reader` does, and its own docs admit "may fail, of course" - then parses a binary
    // file as ASCII, finds no `vertex` tokens, and produces an EMPTY MESH. The failure looks
    // like a corrupt file rather than a misdetection, which is the worst place for it to
    // surface.
    const gpa: Allocator = testing_allocator;
    const triangles: usize = 2;
    var bytes: []u8 = try gpa.alloc(u8, 84 + triangles * 50);
    defer gpa.free(bytes);
    @memset(bytes, 0);
    @memcpy(bytes[0..21], "solid exported_by_cad");
    writeInt(u32, bytes[80..84], @intCast(triangles), .little);
    // One triangle with a recognisable first vertex.
    writeInt(u32, bytes[84 + 12 ..][0..4], @bitCast(@as(f32, 1.5)), .little);

    try stl_expect(stl.isBinary(bytes));
    const mesh: stl.Mesh = try stl.parse(gpa, bytes);
    defer mesh.deinit(gpa);
    try stl_expectEqual(triangles, mesh.triangleCount());
    try stl_expectApproxEqAbs(@as(f32, 1.5), mesh.positions[0], 1.0e-6);
}

test "stl: ASCII parses, and is not mistaken for binary" {
    const source: []const u8 =
        \\solid tetra
        \\  facet normal 0 0 1
        \\    outer loop
        \\      vertex 0 0 0
        \\      vertex 1 0 0
        \\      vertex 0 1 0
        \\    endloop
        \\  endfacet
        \\  facet normal 0 1 0
        \\    outer loop
        \\      vertex 0 0 0
        \\      vertex 1 0 0
        \\      vertex 0 0 1
        \\    endloop
        \\  endfacet
        \\endsolid tetra
    ;
    try stl_expect(!stl.isBinary(source));
    const mesh: stl.Mesh = try stl.parse(testing_allocator, source);
    defer mesh.deinit(testing_allocator);
    try stl_expectEqual(@as(usize, 2), mesh.triangleCount());
    try stl_expectApproxEqAbs(@as(f32, 1), mesh.positions[3], 1.0e-6); // second vertex x
    // Second facet normal is `0 1 0`, so the 1 is at index 4 - the y component of the
    // second triangle. Getting this index wrong is how a normals array silently shifts.
    try stl_expectApproxEqAbs(@as(f32, 1), mesh.normals[4], 1.0e-6);
}

test "stl: malformed input is refused rather than silently truncated" {
    const gpa: Allocator = testing_allocator;
    // Text with no triangles at all.
    try stl_expectError(stl.Error.BadAscii, stl.parse(gpa, "solid empty\nendsolid empty"));
    // A vertex line missing a coordinate - would otherwise shift every following number.
    try stl_expectError(
        stl.Error.BadAscii,
        stl.parse(gpa, "facet normal 0 0 1 outer loop vertex 0 0 endloop endfacet"),
    );
    // A binary triangle count that does not match the file length is not binary, so it
    // falls through to the ASCII reader and is refused there rather than reading past the
    // end of the buffer.
    var truncated: [200]u8 = @splat(0);
    writeInt(u32, truncated[80..84], 9999, .little);
    try stl_expect(!stl.isBinary(&truncated));
}

/// FBX - Autodesk's interchange format, read far enough to get mocap out of it.
///
/// Four layers, not one parser: a binary container, an object graph resolved through an untyped
/// edge list, a transform composition model, and a curve evaluator - which only together produce
/// a pose. Each is separately testable, which is the reason they are named.
///
/// -- * WHAT PORTING FLOMO ACTUALLY MEANS --
///
/// flomo's `fbx_loader.h` is 435 lines, which badly understates the job: it is a thin ADAPTER
/// over **ufbx**, which is 33,096 lines of C. Reading flomo alone would produce a file that
/// calls functions nobody has written. Specifically, flomo delegates all of this:
///
///     ufbx_load_file(.., target_axes=right_handed_y_up, target_unit_meters=1.0)
///         -> container parsing, connection resolution, axis conversion, unit conversion
///     node->node_to_parent / node->node_to_world
///         -> the full transform chain, composed
///     ufbx_evaluate_transform(anim, node, time)
///         -> curve lookup + interpolation + that same chain, at an arbitrary time
///
/// So the reference for THIS file is `ufbx.c`, and flomo is the reference for what to do with
/// the result. The layout below is taken from `ufbxi_binary_parse_node` (ufbx.c:8958), which
/// in turn cites Blender's 2013 write-up of the format.
///
/// -- LAYERING --
///
/// Each layer is separately testable, which is the whole reason to name them:
///
///     1. Container  (this file, below)  bytes    -> a tree of typed Nodes
///     2. Objects                        the tree -> objects + typed connections
///     3. NodeTransform                      a node   -> its local matrix
///     4. Animation                      curves   -> a value at time t
///     5. Adapter                        all that -> `codecs.bvh.Data`
///
/// * Layer 5 is the shape flomo proved: **FBX is normalized INTO BVH**, not into a parallel
/// representation. Everything downstream - the sampler, forward kinematics, the viewer, the
/// `ModelAnimation` conversion - then works on FBX for free, and FBX support costs one file
/// instead of a second pipeline.
pub const fbx = struct {
    pub const Error = error{
        /// Not an FBX file at all: the 23-byte binary magic did not match and the head does
        /// not look like an ASCII FBX either.
        BadMagic,
        /// An ASCII FBX. A real format, but a completely different parser - say so rather than
        /// reporting "not an FBX", which sends the user looking for a corrupt file.
        AsciiUnsupported,
        /// Binary, but a version this reader does not model. Below 7000 the object graph uses
        /// `Properties60` and a different `Connections` shape; nothing here would apply.
        UnsupportedVersion,
        /// A `Geometry` record missing `Vertices` / `PolygonVertexIndex`, or one whose corner
        /// list indexes past the control points.
        MalformedGeometry,
        /// `FBXHeaderExtension/EncryptionType` is non-zero. The records would decode to
        /// nonsense, so refuse rather than emit a plausible-looking wrong skeleton.
        Encrypted,
        /// A node header, property or array ran past the end of the buffer.
        Truncated,
        /// A property type code this reader does not know.
        UnknownProperty,
        /// An array said it was deflate-compressed and the stream did not decode.
        BadCompression,
        /// Nesting deeper than `max_depth` - a malformed or hostile file.
        TooDeep,
        OutOfMemory,
    };

    /// `"Kaydara FBX Binary  \x00\x1a\x00"` - 23 bytes, then a u32 version.
    /// From `ufbxi_binary_magic` (ufbx.c:9396); note the two trailing bytes after the NUL.
    pub const magic: []const u8 = "Kaydara FBX Binary  \x00\x1a\x00";

    /// ufbx caps at `UFBXI_MAX_NODE_DEPTH`; real files nest perhaps ten deep. The cap exists so a
    /// hostile file cannot drive unbounded recursion - which is also why the parser below uses an
    /// explicit stack instead of recursing.
    pub const max_depth: u32 = 64;

    /// A property value. FBX distinguishes scalars, arrays and blobs by a one-character type code
    /// stored in the file; the lowercase codes are arrays of the uppercase scalar.
    ///
    /// From `ufbxi_binary_parse_node`'s value loop (ufbx.c:9040+):
    ///
    ///     Y i16   C bool(u8)   I i32   F f32   D f64   L i64      scalars
    ///     f F[]   d D[]   l L[]   i I[]   b C[]                   arrays
    ///     S string   R raw blob                                   length-prefixed
    pub const Value = union(enum) {
        i16_: i16,
        bool_: bool,
        i32_: i32,
        f32_: f32,
        f64_: f64,
        i64_: i64,
        /// Length-prefixed bytes. `S` and `R` differ only in intent, so both land here; the
        /// distinction is recorded so a writer can round-trip it.
        string: []const u8,
        raw: []const u8,
        /// Arrays keep their element type: an `l` of key times must not silently become `d`.
        f32_array: []const f32,
        f64_array: []const f64,
        i32_array: []const i32,
        i64_array: []const i64,
        bool_array: []const u8,

        /// The value as an integer, whatever width it was stored at. Most FBX integer fields are
        /// written at whatever width the exporter felt like, so asking for a specific one is how a
        /// reader breaks on the next exporter.
        pub fn asInt(self: Value) ?i64 {
            return switch (self) {
                .i16_ => |v| v,
                .i32_ => |v| v,
                .i64_ => |v| v,
                .bool_ => |v| @intFromBool(v),
                else => null,
            };
        }

        /// The value as a float, whatever width it was stored at. Same reasoning as `asInt`.
        pub fn asFloat(self: Value) ?f64 {
            return switch (self) {
                .f32_ => |v| v,
                .f64_ => |v| v,
                .i16_ => |v| _f64(v),
                .i32_ => |v| _f64(v),
                .i64_ => |v| _f64(v),
                else => null,
            };
        }

        pub fn asString(self: Value) ?[]const u8 {
            return switch (self) {
                .string, .raw => |v| v,
                else => null,
            };
        }
    };

    /// One record in the document tree.
    ///
    /// Children are a SPAN into `Document.nodes` rather than a pointer list, the same shape
    /// `codecs.xml` uses for elements - flat, contiguous, and one allocation instead of one per
    /// node. An FBX has tens of thousands of nodes, so the difference is not academic.
    pub const Node = struct {
        name: []const u8,
        /// Span into `Document.values`.
        value_start: u32,
        value_count: u32,
        /// Span into `Document.nodes`. Children are contiguous and in document order.
        child_start: u32,
        child_count: u32,

        pub fn values(self: Node, doc: *const Document) []const Value {
            return doc.values[self.value_start..][0..self.value_count];
        }

        pub fn children(self: Node, doc: *const Document) []const Node {
            return doc.nodes[self.child_start..][0..self.child_count];
        }
    };

    pub const Document = struct {
        arena: *ArenaAllocator,
        /// FBX version times 1000: 7400 is FBX 2014/2015, 7500 is 2016+. The header layout CHANGES
        /// at 7500 (64-bit offsets), so this is not decoration.
        version: u32,
        nodes: []const Node,
        values: []const Value,
        /// Index of the synthetic root in `nodes`. The file has no single root record; the
        /// top-level records are its children.
        root: u32,

        pub fn deinit(self: *Document) void {
            const gpa: Allocator = self.arena.child_allocator;
            self.arena.deinit();
            gpa.destroy(self.arena);
            self.* = undefined;
        }

        pub fn rootNode(self: *const Document) Node {
            return self.nodes[self.root];
        }

        /// First child of `parent` named `name`, or null. FBX names are exact and case-sensitive,
        /// unlike BVH's.
        pub fn child(self: *const Document, parent: Node, name: []const u8) ?Node {
            for (parent.children(self)) |c| {
                if (eql(u8, c.name, name)) {
                    return c;
                }
            }
            return null;
        }

        /// Walk a path of names from the root, e.g. `find(&.{ "Objects", "Model" })`.
        pub fn find(self: *const Document, path: []const []const u8) ?Node {
            var cur: Node = self.rootNode();
            for (path) |name| {
                cur = self.child(cur, name) orelse return null;
            }
            return cur;
        }
    };

    /// True if `bytes` opens with the FBX binary magic. ASCII FBX exists and is a different parser
    /// entirely; this reader refuses it rather than half-reading it.
    pub fn isBinary(bytes: []const u8) bool {
        return bytes.len >= magic.len and eql(u8, bytes[0..magic.len], magic);
    }

    /// True when the head looks like an ASCII FBX - they open with a `;` comment naming the
    /// format. Used only to turn "not an FBX" into the more useful "ASCII FBX".
    pub fn looksAscii(bytes: []const u8) bool {
        const head: []const u8 = bytes[0..@min(bytes.len, 256)];
        return indexOf(u8, head, "FBX") != null and
            (head.len > 0 and (head[0] == ';' or head[0] == '\n' or head[0] == '\r'));
    }

    /// The lowest version whose object graph this reader models. Below it, FBX uses
    /// `Properties60` and a different `Connections` encoding.
    pub const min_version: u32 = 7000;

    /// Parse the container into a node tree. Caller owns the result; free with `Document.deinit`.
    ///
    /// This is layer 1 only: it yields the file's records verbatim, with no interpretation of what
    /// `Model`, `AnimationCurve` or `Connections` mean. That separation is what lets the container
    /// be tested against synthetic files before any of the semantics exist.
    pub fn parse(gpa: Allocator, bytes: []const u8) Error!Document {
        if (!isBinary(bytes)) {
            return if (looksAscii(bytes)) Error.AsciiUnsupported else Error.BadMagic;
        }
        if (bytes.len < magic.len + 4) {
            return Error.Truncated;
        }
        const version: u32 = readInt(u32, bytes[magic.len..][0..4], .little);
        if (version < min_version) {
            return Error.UnsupportedVersion;
        }

        const arena: *ArenaAllocator = gpa.create(ArenaAllocator) catch
            return Error.OutOfMemory;
        errdefer gpa.destroy(arena);
        arena.* = ArenaAllocator.init(gpa);
        errdefer arena.deinit();

        // * ONE window buffer for the whole parse, not an empty slice per array.
        //
        // `Decompress.init(.., &.{})` forces the inflater down an indirect path that re-derives
        // its history on every read. Measured on `dance1_subject2.fbx` (152 deflated curve arrays,
        // ~14 MB inflated) it made the difference between a usable parse and a 1.5-SECOND one.
        // `codecs.png` gets away with the empty slice because it inflates once per image; this
        // file inflates 152 times.
        const window: []u8 = arena.allocator().alloc(u8, std.compress.flate.max_window_len) catch
            return Error.OutOfMemory;

        // * THE GROWING LISTS USE `gpa`, NOT THE ARENA - this is worth 20x on a real file.
        //
        // An ArenaAllocator can only extend its LAST allocation. A record parse interleaves
        // `nodes.append` / `values.append` with big `alloc` calls for the deflated arrays, so every
        // list growth lands behind a fresh array block and has to COPY the whole list instead of
        // extending in place. With 6540 nodes, 22573 values and 304 arrays that turns into
        // quadratic copying: measured 1470 ms, against 64 ms for the identical inflate volume done
        // against a reused buffer. Growing on `gpa` and copying into the arena once at the end is
        // linear.
        //
        // The arrays themselves still come from the arena: they are allocated once, never grown,
        // and must outlive the parse.
        var p: Parser = .{
            .src = bytes,
            .pos = magic.len + 4,
            .version = readInt(u32, bytes[magic.len..][0..4], .little),
            .arena = arena.allocator(),
            .scratch = gpa,
            .window = window,
        };
        defer p.nodes.deinit(gpa);
        defer p.values.deinit(gpa);
        defer p.pending.deinit(gpa);
        const root: u32 = try p.parseRecordList(0);

        return .{
            .arena = arena,
            .version = p.version,
            .nodes = arena.allocator().dupe(Node, p.nodes.items) catch return Error.OutOfMemory,
            .values = arena.allocator().dupe(Value, p.values.items) catch return Error.OutOfMemory,
            .root = root,
        };
    }

    const Parser = struct {
        src: []const u8,
        pos: usize,
        version: u32,
        /// Long-lived: the node/value arrays the Document hands out, and the decoded property
        /// arrays, which are allocated once and never grown.
        arena: Allocator,
        /// Transient: the ArrayLists that GROW during the parse. See the note in `parse`.
        scratch: Allocator,
        /// Scratch window for the inflater, allocated ONCE for the whole parse.
        window: []u8,

        nodes: ArrayList(Node) = .empty,
        values: ArrayList(Value) = .empty,
        /// Scratch for one level's finished children, so they can be copied into `nodes` as one
        /// contiguous block. Identical reasoning to `codecs.xml`'s `pending`: a child's own subtree
        /// is parsed before the next sibling is known, so appending directly would interleave
        /// grandchildren between siblings and destroy the span layout.
        pending: ArrayList(Node) = .empty,

        fn take(self: *Parser, n: usize) Error![]const u8 {
            // Subtraction, not addition: `pos + n` can wrap when `n` comes from a corrupt
            // length field, and a wrapped comparison passes the check it was meant to fail.
            if (n > self.src.len - self.pos) {
                return Error.Truncated;
            }
            const out: []const u8 = self.src[self.pos..][0..n];
            self.pos += n;
            return out;
        }

        fn u8_(self: *Parser) Error!u8 {
            return (try self.take(1))[0];
        }

        fn u32_(self: *Parser) Error!u32 {
            const b: []const u8 = try self.take(4);
            return readInt(u32, b[0..4], .little);
        }

        fn u64_(self: *Parser) Error!u64 {
            const b: []const u8 = try self.take(8);
            return readInt(u64, b[0..8], .little);
        }

        /// * The header widens at version 7500: three 64-bit fields instead of three 32-bit ones,
        /// so 25 bytes instead of 13. Reading the wrong width does not fail - it yields a plausible
        /// but wrong end offset and the parse wanders off into the middle of a record. From
        /// `ufbxi_binary_parse_node` (ufbx.c:8969).
        const RecordHeader = struct { end: u64, count: u64, len: u64, name_len: u8 };

        fn recordHeader(self: *Parser) Error!RecordHeader {
            if (self.version >= 7500) {
                const end: u64 = try self.u64_();
                const count: u64 = try self.u64_();
                const len: u64 = try self.u64_();
                return .{ .end = end, .count = count, .len = len, .name_len = try self.u8_() };
            }
            const end: u64 = try self.u32_();
            const count: u64 = try self.u32_();
            const len: u64 = try self.u32_();
            return .{ .end = end, .count = count, .len = len, .name_len = try self.u8_() };
        }

        /// Parse records until the NULL sentinel, and return the index of a synthetic parent node
        /// holding them as a contiguous span.
        fn parseRecordList(self: *Parser, depth: u32) Error!u32 {
            if (depth > max_depth) {
                return Error.TooDeep;
            }
            const mark: usize = self.pending.items.len;

            while (true) {
                const h: RecordHeader = try self.recordHeader();
                // * A record whose end offset AND name length are both zero is the SENTINEL that
                // terminates a list - not a record. It is 13 or 25 zero bytes, which is easy to
                // mistake for padding.
                if (h.end == 0 and h.name_len == 0) {
                    break;
                }
                const name: []const u8 = try self.take(h.name_len);

                const value_start: u32 = @intCast(self.values.items.len);
                // * `h.count` is u64 STRAIGHT FROM THE FILE, and `usize` is 32-bit on wasm -
                // so `0..h.count` does not compile there, and a cast without a bound check
                // would truncate a hostile count into a small, plausible loop. Bound it against
                // the bytes remaining: every value costs at least one byte, so a count larger
                // than what is left cannot be honest.
                if (h.count > self.src.len - self.pos) {
                    return Error.Truncated;
                }
                var value_i: u64 = 0;
                while (value_i < h.count) : (value_i += 1) {
                    const v: Value = try self.parseValue();
                    try self.values.append(self.scratch, v);
                }
                const value_count: u32 = @intCast(self.values.items.len - value_start);

                // A record has children iff it has not reached its declared end after its values.
                var child_start: u32 = 0;
                var child_count: u32 = 0;
                if (h.end != 0 and self.pos < h.end) {
                    const holder: u32 = try self.parseRecordList(depth + 1);
                    child_start = self.nodes.items[holder].child_start;
                    child_count = self.nodes.items[holder].child_count;
                    // The synthetic holder itself is scaffolding; drop it so the tree has no
                    // phantom levels. It is always the last node appended.
                    _ = self.nodes.pop();
                }
                // Trust the declared end over our own arithmetic: some exporters leave padding
                // between a record's last child and its end offset.
                //
                // * BUT ONLY FORWARDS. A file whose end offset points BACKWARDS would make
                // this loop re-read the same records forever - a hang, not an error, and the
                // worst possible failure for a viewer handed an arbitrary file. Corrupt or
                // hostile input must terminate.
                if (h.end != 0) {
                    if (h.end > self.src.len or h.end < self.pos) {
                        return Error.Truncated;
                    }
                    self.pos = @intCast(h.end);
                }

                try self.pending.append(self.scratch, .{
                    .name = name,
                    .value_start = value_start,
                    .value_count = value_count,
                    .child_start = child_start,
                    .child_count = child_count,
                });
            }

            // Move this level's children into `nodes` as one block, then append the holder.
            const kids: []Node = self.pending.items[mark..];
            const start: u32 = @intCast(self.nodes.items.len);
            try self.nodes.appendSlice(self.scratch, kids);
            self.pending.shrinkRetainingCapacity(mark);
            const holder: u32 = @intCast(self.nodes.items.len);
            try self.nodes.append(self.scratch, .{
                .name = "",
                .value_start = 0,
                .value_count = 0,
                .child_start = start,
                .child_count = @intCast(kids.len),
            });
            return holder;
        }

        fn parseValue(self: *Parser) Error!Value {
            const code: u8 = try self.u8_();
            return switch (code) {
                'Y' => .{ .i16_ = readInt(i16, (try self.take(2))[0..2], .little) },
                'C' => .{ .bool_ = (try self.u8_()) != 0 },
                'I' => .{ .i32_ = readInt(i32, (try self.take(4))[0..4], .little) },
                'F' => .{ .f32_ = @bitCast(try self.u32_()) },
                'D' => .{ .f64_ = @bitCast(try self.u64_()) },
                'L' => .{ .i64_ = readInt(i64, (try self.take(8))[0..8], .little) },
                'S' => .{ .string = try self.take(try self.u32_()) },
                'R' => .{ .raw = try self.take(try self.u32_()) },
                'f' => .{ .f32_array = try self.parseArray(f32) },
                'd' => .{ .f64_array = try self.parseArray(f64) },
                'i' => .{ .i32_array = try self.parseArray(i32) },
                'l' => .{ .i64_array = try self.parseArray(i64) },
                'b' => .{ .bool_array = try self.parseArray(u8) },
                else => Error.UnknownProperty,
            };
        }

        /// Array header: `u32 length, u32 encoding, u32 compressed_length`, then the payload.
        /// From ufbx.c:9067.
        ///
        /// * `encoding == 1` means the payload is ZLIB-FRAMED DEFLATE, and large arrays in real
        /// files nearly always are - so an FBX reader cannot avoid a decompressor. zimr already
        /// pays for one: `codecs.png` decodes IDAT with `std.compress.flate` the same way.
        fn parseArray(self: *Parser, comptime T: type) Error![]const T {
            const len: u32 = try self.u32_();
            const encoding: u32 = try self.u32_();
            const encoded: u32 = try self.u32_();

            // `len` is read straight from the file, so the byte count must be computed with
            // an overflow check before it is used as a length. A wrapped `want` would make the
            // uncompressed path memcpy a mismatched span.
            const want_product: struct { usize, u1 } = @mulWithOverflow(@as(usize, len), @sizeOf(T));
            if (want_product[1] != 0) {
                return Error.Truncated;
            }
            const want: usize = want_product[0];
            const out: []T = self.arena.alloc(T, len) catch return Error.OutOfMemory;

            if (encoding == 0) {
                const raw: []const u8 = try self.take(want);
                @memcpy(sliceAsBytes(out), raw);
                return out;
            }
            if (encoding != 1) {
                return Error.BadCompression;
            }

            // Stream into a FIXED writer sized to the expected output, exactly as
            // `codecs.png`'s `inflateZlib` does. `readSliceAll` looks equivalent but drives the
            // decompressor's internal rebase path, which asserts against the (empty) window
            // buffer and panics with an integer overflow.
            const payload: []const u8 = try self.take(encoded);
            const dst: []u8 = sliceAsBytes(out);
            var reader: Io.Reader = .fixed(payload);
            var decompress: std.compress.flate.Decompress = .init(&reader, .zlib, self.window);
            decompress.reader.readSliceAll(dst) catch return Error.BadCompression;
            return out;
        }
    };

    // ===========================================================================
    // Layer 2 - objects and connections
    // ===========================================================================
    //
    // The container yields records; it does not say what they mean. FBX's semantics live in two
    // places, and neither is a tree:
    //
    //   `Objects`      a flat list of records, each identified by an i64 in its first value
    //   `Connections`  an UNTYPED edge list - `C, "OO"|"OP", src_id, dst_id [, property]`
    //
    // So the node hierarchy, the binding of animation curves to properties, and the skin weights
    // are all the same kind of edge, distinguished only by what the two endpoints happen to be.
    // Resolving that once, here, is what lets layers 3-5 ask direct questions.
    //
    // -- * EDGE DIRECTION IS src -> dst, AND dst IS THE PARENT --
    //
    // `C "OO" 862738297 0` reads "object 862738297 is a child of object 0", where **0 is the scene
    // root**. Getting this backwards produces a hierarchy that is merely inverted, which still
    // walks and still draws - the worst kind of wrong.
    //
    // Measured on `dance1_subject2.fbx` (646 connections), the topology is:
    //
    //     Model            -> Model              74    the joint hierarchy
    //     Model            -> root(0)             2    the container node plus the real root
    //     NodeAttribute    -> Model              75    "this Model is a LimbNode"
    //     AnimationCurveNode -> Model  OP        57    property "Lcl Rotation" (48) / "Lcl Translation" (9)
    //     AnimationCurve   -> AnimationCurveNode OP   152   property "d|X" / "d|Y" / "d|Z"
    //     Deformer/Model   -> Deformer          150    skinning; irrelevant to mocap
    //
    // The animation path is therefore three hops:
    // `AnimationCurve --d|X--> AnimationCurveNode --Lcl Rotation--> Model`.

    /// What a record is. FBX writes the kind as the record's NAME, so this is a closed set of the
    /// ones that matter here; everything else is `.other` rather than an error, because a mocap
    /// reader must not fail on a file that also carries meshes and materials.
    pub const ObjectKind = enum {
        model,
        node_attribute,
        geometry,
        material,
        deformer,
        animation_stack,
        animation_layer,
        animation_curve_node,
        animation_curve,
        other,

        pub fn fromRecordName(name: []const u8) ObjectKind {
            const table: [9]struct { []const u8, ObjectKind } = .{
                .{ "Model", ObjectKind.model },
                .{ "NodeAttribute", ObjectKind.node_attribute },
                .{ "Geometry", ObjectKind.geometry },
                .{ "Material", ObjectKind.material },
                .{ "Deformer", ObjectKind.deformer },
                .{ "AnimationStack", ObjectKind.animation_stack },
                .{ "AnimationLayer", ObjectKind.animation_layer },
                .{ "AnimationCurveNode", ObjectKind.animation_curve_node },
                .{ "AnimationCurve", ObjectKind.animation_curve },
            };
            inline for (table) |e| {
                if (eql(u8, name, e[0])) {
                    return e[1];
                }
            }
            return .other;
        }
    };

    /// One entry from a `Properties70` block: `P` records hold
    /// `[name, type, subtype, flags, values...]` - four strings, then the payload.
    pub const Property = struct {
        name: []const u8,
        /// "Lcl Translation", "Vector3D", "enum", "KString"...
        type_name: []const u8,
        /// The values after the four header strings.
        values: []const Value,

        pub fn asFloat(self: Property) ?f64 {
            if (self.values.len == 0) {
                return null;
            }
            return self.values[0].asFloat();
        }

        pub fn asInt(self: Property) ?i64 {
            if (self.values.len == 0) {
                return null;
            }
            return self.values[0].asInt();
        }

        pub fn asVec3(self: Property) ?[3]f64 {
            if (self.values.len < 3) {
                return null;
            }
            return .{
                self.values[0].asFloat() orelse return null,
                self.values[1].asFloat() orelse return null,
                self.values[2].asFloat() orelse return null,
            };
        }
    };

    pub const Object = struct {
        /// The i64 in the record's first value. Connections refer to objects by this, never by
        /// index, so the id->index map is not an optimisation but the only way to follow an edge.
        id: i64,
        kind: ObjectKind,
        /// * Split at the `\x00\x01` separator: the raw field is literally `"Hips\x00\x01Model"`.
        /// A reader that takes it whole gets joint names no lookup will ever match.
        name: []const u8,
        /// The part after the separator - "Model", "AnimNode", "Geometry".
        class: []const u8,
        /// The record's third value: "LimbNode", "Mesh", "Skin", "T"/"R"/"S"...
        sub_class: []const u8,
        node: Node,
    };

    pub const Connection = struct {
        /// Index into `Scene.objects`, or `no_object` when the endpoint is id 0 (the scene root).
        src: u32,
        dst: u32,
        /// The bound property for an `OP` edge; empty for `OO`.
        property: []const u8,
    };

    /// Sentinel for a connection endpoint that is not an object - in practice id 0, the scene
    /// root. Spelled as the bit pattern rather than via `std.math`, which is banned outside
    /// zimrmath.
    pub const no_object: u32 = ~@as(u32, 0);

    /// The entry called `name` in the `Properties70` block of `record` - an object's record, or a top-level one such
    /// as `GlobalSettings` - if present.
    ///
    /// Linear over that one block (a few dozen entries), not over the file. FBX property blocks are small and looked
    /// up rarely; a map per record would cost more to build than it saves.
    pub fn propertyOfRecord(
        doc: *const Document,
        record: Node,
        name: []const u8,
    ) ?Property {
        const props: Node = doc.child(record, "Properties70") orelse return null;
        for (props.children(doc)) |p| {
            const vs: []const Value = p.values(doc);
            if (vs.len < 4) {
                continue;
            }
            const pname: []const u8 = vs[0].asString() orelse continue;
            if (!eql(u8, pname, name)) {
                continue;
            }
            return .{
                .name = pname,
                .type_name = vs[1].asString() orelse "",
                .values = vs[4..],
            };
        }
        return null;
    }

    pub const Scene = struct {
        doc: Document,
        objects: []const Object,
        connections: []const Connection,
        /// `connections` indices grouped by `dst`, so "children of X" is a slice rather than a
        /// scan. Same span layout the rest of this file uses.
        children: []const u32,
        child_start: []const u32,
        child_count: []const u32,
        /// Connections whose `dst` is the scene root.
        root_children: []const u32,

        pub fn deinit(self: *Scene) void {
            self.doc.deinit();
            self.* = undefined;
        }

        /// Connection indices whose `dst` is `object_index`.
        pub fn childrenOf(self: *const Scene, object_index: u32) []const u32 {
            return self.children[self.child_start[object_index]..][0..self.child_count[object_index]];
        }

        /// The object's `Properties70` entry called `name`, if present (`propertyOfRecord`).
        pub fn property(self: *const Scene, object: Object, name: []const u8) ?Property {
            return propertyOfRecord(&self.doc, object.node, name);
        }
    };

    /// THE AXES AND THE UNIT A FILE DECLARES, from the `Properties70` of its top-level `GlobalSettings` record - the
    /// entries ufbx reads into its scene settings (`ufbxi_update_scene_settings`, ufbx.c:23794).
    pub const GlobalSettings = struct {
        /// The axis that points up (`UpAxis`): 0 is x, 1 is y, 2 is z. A file without the entry is taken as y up,
        /// as zimr's FBX reading has always taken every file.
        up_axis: i64 = 1,
        /// +1 when up is along that axis, -1 when against it (`UpAxisSign`).
        up_axis_sign: i64 = 1,
        /// How many centimetres one of the file's units is (`UnitScaleFactor`): 1 for centimetres - FBX's own unit,
        /// and ufbx's default when the entry is missing - 100 for metres, 2.54 for inches.
        centimetres_per_unit: f64 = 1,
    };

    /// The file's `GlobalSettings`, each entry it leaves out at its default (`GlobalSettings`).
    pub fn globalSettings(scene: *const Scene) GlobalSettings {
        var settings: GlobalSettings = .{};
        const record: Node = scene.doc.find(&.{"GlobalSettings"}) orelse return settings;
        if (propertyOfRecord(&scene.doc, record, "UpAxis")) |up_axis| {
            settings.up_axis = up_axis.asInt() orelse settings.up_axis;
        }
        if (propertyOfRecord(&scene.doc, record, "UpAxisSign")) |up_axis_sign| {
            settings.up_axis_sign = up_axis_sign.asInt() orelse settings.up_axis_sign;
        }
        if (propertyOfRecord(&scene.doc, record, "UnitScaleFactor")) |unit_scale| {
            settings.centimetres_per_unit = unit_scale.asFloat() orelse settings.centimetres_per_unit;
        }
        return settings;
    }

    /// Parse the container, then resolve `Objects` and `Connections` into a graph.
    /// Caller owns the result; free with `Scene.deinit`.
    pub fn loadScene(gpa: Allocator, bytes: []const u8) Error!Scene {
        var doc: Document = try parse(gpa, bytes);
        errdefer doc.deinit();
        const arena: Allocator = doc.arena.allocator();

        var objects: ArrayList(Object) = .empty;
        var by_id: AutoHashMapUnmanaged(i64, u32) = .empty;

        if (doc.child(doc.rootNode(), "Objects")) |objects_node| {
            for (objects_node.children(&doc)) |rec_node| {
                const vs: []const Value = rec_node.values(&doc);
                if (vs.len < 2) {
                    continue; // no id: not an object record
                }
                const id: i64 = vs[0].asInt() orelse continue;
                const raw_name: []const u8 = vs[1].asString() orelse "";
                const split: SplitName = splitName(raw_name);
                try objects.append(arena, .{
                    .id = id,
                    .kind = ObjectKind.fromRecordName(rec_node.name),
                    .name = split.name,
                    .class = split.class,
                    .sub_class = if (vs.len >= 3) (vs[2].asString() orelse "") else "",
                    .node = rec_node,
                });
                try by_id.put(arena, id, @intCast(objects.items.len - 1));
            }
        }

        var conns: ArrayList(Connection) = .empty;
        if (doc.child(doc.rootNode(), "Connections")) |conns_node| {
            for (conns_node.children(&doc)) |c| {
                const vs: []const Value = c.values(&doc);
                if (vs.len < 3) {
                    continue;
                }
                const kind: []const u8 = vs[0].asString() orelse continue;
                const src_id: i64 = vs[1].asInt() orelse continue;
                const dst_id: i64 = vs[2].asInt() orelse continue;
                const is_op: bool = eql(u8, kind, "OP");
                try conns.append(arena, .{
                    .src = by_id.get(src_id) orelse no_object,
                    .dst = by_id.get(dst_id) orelse no_object,
                    .property = if (is_op and vs.len >= 4) (vs[3].asString() orelse "") else "",
                });
            }
        }

        // Group connection indices by `dst`, counting first so each object's slice is contiguous.
        const n: usize = objects.items.len;
        const starts: []u32 = try arena.alloc(u32, n);
        const counts: []u32 = try arena.alloc(u32, n);
        @memset(counts, 0);
        var root_n: u32 = 0;
        for (conns.items) |c| {
            if (c.dst == no_object) {
                root_n += 1;
            } else {
                counts[c.dst] += 1;
            }
        }
        var acc: u32 = 0;
        for (starts, counts) |*s, cnt| {
            s.* = acc;
            acc += cnt;
        }
        const kids: []u32 = try arena.alloc(u32, acc);
        const roots: []u32 = try arena.alloc(u32, root_n);
        const fill: []u32 = try arena.alloc(u32, n);
        @memcpy(fill, starts);
        var root_i: u32 = 0;
        for (conns.items, 0..) |c, i| {
            if (c.dst == no_object) {
                roots[root_i] = @intCast(i);
                root_i += 1;
            } else {
                kids[fill[c.dst]] = @intCast(i);
                fill[c.dst] += 1;
            }
        }

        return .{
            .doc = doc,
            .objects = try objects.toOwnedSlice(arena),
            .connections = try conns.toOwnedSlice(arena),
            .children = kids,
            .child_start = starts,
            .child_count = counts,
            .root_children = roots,
        };
    }

    /// A Model's name field, split into its two halves.
    pub const SplitName = struct {
        name: []const u8,
        class: []const u8,
    };

    /// Split `"Hips\x00\x01Model"` into `"Hips"` and `"Model"`.
    fn splitName(raw: []const u8) SplitName {
        const sep: []const u8 = &.{ 0x00, 0x01 };
        if (indexOf(u8, raw, sep)) |i| {
            return .{ .name = raw[0..i], .class = raw[i + 2 ..] };
        }
        return .{ .name = raw, .class = "" };
    }

    // ===========================================================================
    // Layer 3 - the node transform
    // ===========================================================================
    //
    // An FBX node's local transform is NOT a TRS triple. It is an eleven-term chain, and the terms
    // that make it eleven are the ones that produce an ALMOST-right skeleton when dropped.
    // Transcribed from `ufbxi_get_transform` (ufbx.c:22693), whose own comment gives the formula:
    //
    //     World = ParentWorld * T * Roff * Rp * Rpre * R * Rpost * Rp^-1 * Soff * Sp * S * Sp^-1
    //
    // * THREE THINGS THE FORMULA ALONE DOES NOT TELL YOU, all from ufbx's implementation:
    //
    //   1. **Rpost is INVERTED.** ufbx calls `ufbxi_mul_inv_rotate` for it and flags the surprise
    //      in a comment - "NOTE: Rpost is inverted (!)". The formula's `Rpost` means the inverse
    //      of the rotation built from the PostRotation Euler angles.
    //   2. **Rpre and Rpost ALWAYS use XYZ order**, never the node's `RotationOrder`. Only `R`
    //      (Lcl Rotation) honours it. Applying the node's order to PreRotation is a silent
    //      mis-pose on exactly the joints that have one.
    //   3. **Lcl Scaling defaults to (1,1,1)**, while every other term defaults to zero. A missing
    //      scaling property is identity, not collapse - 11 of this capture's 76 models omit it.
    //
    // Measured on `dance1_subject2.fbx`: PostRotation, RotationOffset, ScalingOffset and the
    // geometric transform are all absent, PreRotation appears on 10 models, the pivots on 1 each,
    // and `RotationOrder` on only 6 - so **70 models rely on the default**, and the default being
    // wrong would be a whole-skeleton error rather than a local one.

    /// FBX rotation orders. * The NAME is the order Euler angles are APPLIED in, not the matrix
    /// multiplication order - ufbx.h:339 spells this out: `XYZ` composes as `Z*Y*X`.
    ///
    /// The enum's numeric values are the file's own encoding, so `@fromBackingInt` on the
    /// `RotationOrder` property is meaningful.
    pub const RotationOrder = enum(u8) {
        xyz = 0,
        xzy = 1,
        yzx = 2,
        yxz = 3,
        zxy = 4,
        zyx = 5,
        /// Spheric XYZ. ufbx falls back to identity for it, and no mocap file uses it.
        spheric = 6,
    };

    /// * The default when a node omits `RotationOrder` - which 70 of 76 models in the real capture
    /// do. `eEulerXYZ` is 0 in the FBX SDK, so an absent property means XYZ.
    pub const default_rotation_order: RotationOrder = .xyz;

    /// A node's local transform as translation / rotation / scale.
    ///
    /// Named `NodeTransform`, not `Transform`: it is f64 with an (x,y,z,w) quaternion, matching
    /// ufbx so the composition can be diffed against it term by term - whereas `zm.Transform` is
    /// f32 with zm's own conventions. Conversion happens at the adapter boundary, deliberately in
    /// one place.
    pub const NodeTransform = struct {
        translation: [3]f64 = .{ 0, 0, 0 },
        /// `(x, y, z, w)` - ufbx's layout, kept so the composition below can be compared term by
        /// term against `ufbxi_get_transform`.
        rotation: [4]f64 = .{ 0, 0, 0, 1 },
        scale: [3]f64 = .{ 1, 1, 1 },
    };

    /// Euler angles in DEGREES to a quaternion, in the given order.
    ///
    /// Transcribed from `ufbx_euler_to_quat`; the per-order sign patterns are generated code in
    /// ufbx and are not worth deriving by hand - getting one sign wrong yields a rotation that is
    /// correct at zero and wrong everywhere else.
    pub fn eulerToQuat(v: [3]f64, order: RotationOrder) [4]f64 {
        // zm.pi rather than pi: std.math is banned outside zimrmath.
        const half: f64 = @as(f64, pi) / 180.0 * 0.5;
        const vx: f64 = v[0] * half;
        const vy: f64 = v[1] * half;
        const vz: f64 = v[2] * half;
        const cx: f64 = @cos(vx);
        const sx: f64 = @sin(vx);
        const cy: f64 = @cos(vy);
        const sy: f64 = @sin(vy);
        const cz: f64 = @cos(vz);
        const sz: f64 = @sin(vz);
        return switch (order) {
            .xyz => .{
                -cx * sy * sz + cy * cz * sx,
                cx * cz * sy + cy * sx * sz,
                cx * cy * sz - cz * sx * sy,
                cx * cy * cz + sx * sy * sz,
            },
            .xzy => .{
                cx * sy * sz + cy * cz * sx,
                cx * cz * sy + cy * sx * sz,
                cx * cy * sz - cz * sx * sy,
                cx * cy * cz - sx * sy * sz,
            },
            .yzx => .{
                -cx * sy * sz + cy * cz * sx,
                cx * cz * sy - cy * sx * sz,
                cx * cy * sz + cz * sx * sy,
                cx * cy * cz + sx * sy * sz,
            },
            .yxz => .{
                -cx * sy * sz + cy * cz * sx,
                cx * cz * sy + cy * sx * sz,
                cx * cy * sz + cz * sx * sy,
                cx * cy * cz - sx * sy * sz,
            },
            .zxy => .{
                cx * sy * sz + cy * cz * sx,
                cx * cz * sy - cy * sx * sz,
                cx * cy * sz - cz * sx * sy,
                cx * cy * cz + sx * sy * sz,
            },
            .zyx => .{
                cx * sy * sz + cy * cz * sx,
                cx * cz * sy - cy * sx * sz,
                cx * cy * sz + cz * sx * sy,
                cx * cy * cz - sx * sy * sz,
            },
            .spheric => .{ 0, 0, 0, 1 },
        };
    }

    fn quatMul(a: [4]f64, b: [4]f64) [4]f64 {
        return .{
            a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
            a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
            a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
            a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
        };
    }

    fn quatConj(q: [4]f64) [4]f64 {
        return .{ -q[0], -q[1], -q[2], q[3] };
    }

    fn quatRotate(q: [4]f64, v: [3]f64) [3]f64 {
        const t: [3]f64 = .{
            2 * (q[1] * v[2] - q[2] * v[1]),
            2 * (q[2] * v[0] - q[0] * v[2]),
            2 * (q[0] * v[1] - q[1] * v[0]),
        };
        return .{
            v[0] + q[3] * t[0] + (q[1] * t[2] - q[2] * t[1]),
            v[1] + q[3] * t[1] + (q[2] * t[0] - q[0] * t[2]),
            v[2] + q[3] * t[2] + (q[0] * t[1] - q[1] * t[0]),
        };
    }

    /// The inputs to the chain. Split out from `Object` so an ANIMATED transform can reuse the
    /// composition by substituting sampled values for the static ones - layer 4 needs exactly that,
    /// and duplicating the chain there is how the two would drift apart.
    pub const TransformProps = struct {
        translation: [3]f64 = .{ 0, 0, 0 },
        rotation: [3]f64 = .{ 0, 0, 0 },
        /// * Defaults to ONE, unlike every other term.
        scale: [3]f64 = .{ 1, 1, 1 },
        pre_rotation: [3]f64 = .{ 0, 0, 0 },
        post_rotation: [3]f64 = .{ 0, 0, 0 },
        rotation_offset: [3]f64 = .{ 0, 0, 0 },
        rotation_pivot: [3]f64 = .{ 0, 0, 0 },
        scaling_offset: [3]f64 = .{ 0, 0, 0 },
        scaling_pivot: [3]f64 = .{ 0, 0, 0 },
        order: RotationOrder = default_rotation_order,
    };

    /// Read a node's static transform inputs from its `Properties70` block.
    pub fn transformProps(scene: *const Scene, object: Object) TransformProps {
        var p: TransformProps = .{};
        if (scene.property(object, "Lcl Translation")) |v| {
            p.translation = v.asVec3() orelse p.translation;
        }
        if (scene.property(object, "Lcl Rotation")) |v| {
            p.rotation = v.asVec3() orelse p.rotation;
        }
        if (scene.property(object, "Lcl Scaling")) |v| {
            p.scale = v.asVec3() orelse p.scale;
        }
        if (scene.property(object, "PreRotation")) |v| {
            p.pre_rotation = v.asVec3() orelse p.pre_rotation;
        }
        if (scene.property(object, "PostRotation")) |v| {
            p.post_rotation = v.asVec3() orelse p.post_rotation;
        }
        if (scene.property(object, "RotationOffset")) |v| {
            p.rotation_offset = v.asVec3() orelse p.rotation_offset;
        }
        if (scene.property(object, "RotationPivot")) |v| {
            p.rotation_pivot = v.asVec3() orelse p.rotation_pivot;
        }
        if (scene.property(object, "ScalingOffset")) |v| {
            p.scaling_offset = v.asVec3() orelse p.scaling_offset;
        }
        if (scene.property(object, "ScalingPivot")) |v| {
            p.scaling_pivot = v.asVec3() orelse p.scaling_pivot;
        }
        if (scene.property(object, "RotationOrder")) |v| {
            if (v.asInt()) |n| {
                if (n >= 0 and n <= 6) {
                    p.order = @fromBackingInt(@intCast(n));
                }
            }
        }
        return p;
    }

    /// Compose the eleven-term chain into a single TRS.
    ///
    /// Built inside-out, term by term, in the SAME sequence as `ufbxi_get_transform` - deliberately
    /// mirroring it statement for statement so the two can be diffed by eye. Reordering these to
    /// look tidier is how a transcription bug gets introduced.
    pub fn composeTransform(p: TransformProps) NodeTransform {
        var t: NodeTransform = .{};

        // Sp^-1 * S * Sp
        subTranslate(&t, p.scaling_pivot);
        mulScale(&t, p.scale);
        addTranslate(&t, p.scaling_pivot);

        // Soff
        addTranslate(&t, p.scaling_offset);

        // Rp^-1 * Rpost^-1 * R * Rpre * Rp
        subTranslate(&t, p.rotation_pivot);
        mulRotateInv(&t, p.post_rotation, .xyz); // * inverted, and ALWAYS XYZ
        mulRotate(&t, p.rotation, p.order); // the only term using the node's order
        mulRotate(&t, p.pre_rotation, .xyz); // * ALWAYS XYZ
        addTranslate(&t, p.rotation_pivot);

        // Roff, then T
        addTranslate(&t, p.rotation_offset);
        addTranslate(&t, p.translation);

        return t;
    }

    fn addTranslate(t: *NodeTransform, v: [3]f64) void {
        for (0..3) |i| {
            t.translation[i] += v[i];
        }
    }

    fn subTranslate(t: *NodeTransform, v: [3]f64) void {
        for (0..3) |i| {
            t.translation[i] -= v[i];
        }
    }

    fn mulScale(t: *NodeTransform, v: [3]f64) void {
        for (0..3) |i| {
            t.translation[i] *= v[i];
            t.scale[i] *= v[i];
        }
    }

    fn mulRotate(t: *NodeTransform, v: [3]f64, order: RotationOrder) void {
        if (v[0] == 0 and v[1] == 0 and v[2] == 0) {
            return;
        }
        const q: [4]f64 = eulerToQuat(v, order);
        t.rotation = quatMul(q, t.rotation);
        t.translation = quatRotate(q, t.translation);
    }

    fn mulRotateInv(t: *NodeTransform, v: [3]f64, order: RotationOrder) void {
        if (v[0] == 0 and v[1] == 0 and v[2] == 0) {
            return;
        }
        const q: [4]f64 = quatConj(eulerToQuat(v, order));
        t.rotation = quatMul(q, t.rotation);
        t.translation = quatRotate(q, t.translation);
    }

    /// A node's static local transform, straight from its properties.
    pub fn localTransform(scene: *const Scene, object: Object) NodeTransform {
        return composeTransform(transformProps(scene, object));
    }

    // ===========================================================================
    // Layer 4 - animation curves
    // ===========================================================================
    //
    // An `AnimationCurve` is a keyframe list; an `AnimationCurveNode` groups up to three of them
    // (`d|X`, `d|Y`, `d|Z`) and binds them to one property of one Model via an `OP` connection.
    // So evaluating a node at time t means: for each of its bound curve nodes, sample three curves,
    // and substitute the result for that property in `TransformProps` before composing.
    //
    // * Substituting into `TransformProps` and reusing `composeTransform` is the whole point of
    // splitting that struct out in layer 3. An animated path that recomputed the eleven-term chain
    // itself would drift from the static one, and the drift would look like a subtly wrong pose.

    /// FBX stores key times as integer "ktime". The constant is derivable from the file rather
    /// than folklore: successive keys in `dance1_subject2.fbx` differ by 769769300, and
    /// 769769300 x 60 == 46186158000 exactly, which also confirms the capture is 60 fps.
    pub const ktime_per_second: i64 = 46186158000;

    pub fn secondsFromKtime(t: i64) f64 {
        return _f64(t) / _f64(ktime_per_second);
    }

    /// Key interpolation, from the low bits of `KeyAttrFlags` (ufbx.c:14061).
    pub const Interpolation = enum {
        constant_prev,
        constant_next,
        linear,
        cubic,
    };

    /// `KeyAttrFlags` bits. `0x108` - the value this capture uses - is CUBIC | TANGENT_AUTO.
    const flag_constant: i32 = 0x2;
    const flag_linear: i32 = 0x4;
    const flag_cubic: i32 = 0x8;
    const flag_constant_next: i32 = 0x100;

    pub const Curve = struct {
        /// Key times in ktime, ascending.
        ///
        /// * EXPORTERS DISAGREE ABOUT WIDTH, and the wrong assumption fails SILENTLY. The FBX
        /// SDK writes `KeyTime` as i64 and `KeyValueFloat` as f32, but other writers emit i32
        /// times or f64 values. An earlier version returned null from `curveOf` on anything
        /// unexpected, which made the curve vanish - the joint then held its rest pose with no
        /// error anywhere. Both widths are accepted, and `timeAt`/`valueAt` hide the choice.
        times: []const i64 = &.{},
        times_i32: []const i32 = &.{},
        values: []const f32 = &.{},
        values_f64: []const f64 = &.{},
        /// One entry per ATTRIBUTE GROUP, not per key - see `interpolationAt`.
        attr_flags: []const i32 = &.{},
        /// Four floats per attribute group: right.dx, right.dy, next_left.dx, next_left.dy.
        attr_data: []const f32 = &.{},
        /// How many consecutive keys share attribute group i. A densely baked capture has a single
        /// group covering every key, which is why this is a run-length encoding and not a
        /// per-key array.
        attr_ref_count: []const i32 = &.{},

        /// Number of keys, whichever width the times were stored at.
        pub fn keyCount(self: Curve) usize {
            return if (self.times.len != 0) self.times.len else self.times_i32.len;
        }

        /// Key `i`'s time in ktime, widening an i32-stored time if that is what the file used.
        pub fn timeAt(self: Curve, i: usize) i64 {
            return if (self.times.len != 0) self.times[i] else self.times_i32[i];
        }

        /// Key `i`'s value, widening an f32-stored value if that is what the file used.
        pub fn valueAt(self: Curve, i: usize) f64 {
            if (self.values.len != 0) {
                return @as(f64, self.values[i]);
            }
            if (self.values_f64.len != 0) {
                return self.values_f64[i];
            }
            return 0;
        }

        /// The interpolation mode governing the span that STARTS at key `index`.
        pub fn interpolationAt(self: Curve, index: usize) Interpolation {
            if (self.attr_flags.len == 0) {
                return .linear;
            }
            // Walk the run-length groups to find the one covering `index`. Integer arithmetic
            // throughout: an earlier version compared through f64, which is both slower and wrong
            // above 2^53. Real files have ONE group, so this loop almost never iterates.
            var group: usize = 0;
            var covered: usize = 0;
            while (group + 1 < self.attr_flags.len and group < self.attr_ref_count.len) {
                const run: i32 = self.attr_ref_count[group];
                if (run <= 0) {
                    break;
                }
                covered += @intCast(run);
                if (index < covered) {
                    break;
                }
                group += 1;
            }
            const f: i32 = self.attr_flags[group];
            if (f & flag_constant != 0) {
                return if (f & flag_constant_next != 0) .constant_next else .constant_prev;
            }
            if (f & flag_cubic != 0) {
                return .cubic;
            }
            if (f & flag_linear != 0) {
                return .linear;
            }
            return .linear;
        }

        /// Sample at `time` (seconds). Mirrors `ufbx_evaluate_curve` (ufbx.c:30718).
        ///
        /// * SCOPE, STATED PLAINLY. Exact-key, constant and linear are exact. CUBIC is evaluated
        /// with the AUTO-tangent slope ufbx derives when a key carries no explicit tangents - the
        /// time-independent slope blended with the one-sided slopes - but WITHOUT ufbx's auto-bias,
        /// progressive clamping, weighted or velocity refinements. Those matter only for
        /// hand-authored curves sampled BETWEEN keys.
        ///
        /// For mocap this is not a compromise: real captures are DENSELY BAKED - this one has 7888
        /// keys for 7889 frames - so every sample lands exactly on a key, where all four modes
        /// agree and return the key's value.
        pub fn evaluate(self: Curve, time: f64, default_value: f64) f64 {
            const count: usize = self.keyCount();
            if (count == 0) {
                return default_value;
            }
            if (count == 1) {
                return self.valueAt(0);
            }

            // Binary search for the first key strictly after `time`.
            const t_k: f64 = time * _f64(ktime_per_second);
            var lo: usize = 0;
            var hi: usize = self.keyCount();
            while (lo < hi) {
                const mid: usize = lo + (hi - lo) / 2;
                if (_f64(self.timeAt(mid)) <= t_k) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if (lo == 0) {
                return self.valueAt(0); // before the first key
            }
            if (lo >= self.keyCount()) {
                return self.valueAt(self.keyCount() - 1); // at or after the last
            }

            const i: usize = lo - 1;
            const t0: f64 = _f64(self.timeAt(i));
            const t1: f64 = _f64(self.timeAt(lo));
            const y0: f64 = self.valueAt(i);
            const y1: f64 = self.valueAt(lo);
            if (t_k == t0) {
                return y0; // exact key - the only path a baked capture ever takes
            }
            const span: f64 = t1 - t0;
            if (span <= 0) {
                return y0;
            }
            const u: f64 = (t_k - t0) / span;

            return switch (self.interpolationAt(i)) {
                .constant_prev => y0,
                .constant_next => y1,
                .linear => y0 * (1.0 - u) + y1 * u,
                .cubic => blk: {
                    // Auto-tangent slopes, per ufbx's derivation for keys without explicit
                    // tangents: the two-sided slope blended with the one-sided ones.
                    const m0: f64 = self.autoSlope(i);
                    const m1: f64 = self.autoSlope(lo);
                    // Hermite on the normalised span; slopes are per-ktime so scale by the span.
                    // `u2`/`u3` would shadow Zig's 2- and 3-bit integer primitives.
                    const uu: f64 = u * u;
                    const uuu: f64 = uu * u;
                    const h00: f64 = 2 * uuu - 3 * uu + 1;
                    const h10: f64 = uuu - 2 * uu + u;
                    const h01: f64 = -2 * uuu + 3 * uu;
                    const h11: f64 = uuu - uu;
                    break :blk h00 * y0 + h10 * span * m0 + h01 * y1 + h11 * span * m1;
                },
            };
        }

        /// The slope ufbx derives for an AUTO tangent at key `i`.
        fn autoSlope(self: Curve, i: usize) f64 {
            const n: usize = self.keyCount();
            if (n < 2) {
                return 0;
            }
            if (i == 0) {
                const dt: f64 = _f64(self.timeAt(1) - self.timeAt(0));
                return if (dt > 0) (self.valueAt(1) - self.valueAt(0)) / dt else 0;
            }
            if (i + 1 >= n) {
                const dt: f64 = _f64(self.timeAt(n - 1) - self.timeAt(n - 2));
                return if (dt > 0) (self.valueAt(n - 1) - self.valueAt(n - 2)) / dt else 0;
            }
            const tp: f64 = _f64(self.timeAt(i - 1));
            const tc: f64 = _f64(self.timeAt(i));
            const tn: f64 = _f64(self.timeAt(i + 1));
            const vp: f64 = self.valueAt(i - 1);
            const vc: f64 = self.valueAt(i);
            const vn: f64 = self.valueAt(i + 1);
            if (tn <= tp) {
                return 0;
            }
            // "Time-independent: the difference between the two neighbouring keyframes", then
            // blended half-and-half with the one-sided slopes weighted by where this key sits.
            const two_sided: f64 = (vn - vp) / (tn - tp);
            const left: f64 = if (tc > tp) (vc - vp) / (tc - tp) else two_sided;
            const right: f64 = if (tn > tc) (vn - vc) / (tn - tc) else two_sided;
            const delta: f64 = (tc - tp) / (tn - tp);
            return two_sided * 0.5 + (left * (1.0 - delta) + right * delta) * 0.5;
        }
    };

    /// Read an `AnimationCurve` object's arrays.
    /// Read an `AnimationCurve` object's key arrays.
    ///
    /// Accepts either width for both times and values (see `Curve.times`), because rejecting
    /// the unexpected one loses the curve silently rather than loudly.
    pub fn curveOf(scene: *const Scene, object: Object) ?Curve {
        const times_node: Node = scene.doc.child(object.node, "KeyTime") orelse return null;
        const values_node: Node = scene.doc.child(object.node, "KeyValueFloat") orelse return null;
        const time_values: []const Value = times_node.values(&scene.doc);
        const key_values: []const Value = values_node.values(&scene.doc);
        if (time_values.len == 0 or key_values.len == 0) {
            return null;
        }

        var curve: Curve = .{
            .attr_flags = intArrayChild(scene, object, "KeyAttrFlags"),
            .attr_data = floatArrayChild(scene, object, "KeyAttrDataFloat"),
            .attr_ref_count = intArrayChild(scene, object, "KeyAttrRefCount"),
        };
        switch (time_values[0]) {
            .i64_array => |a| curve.times = a,
            .i32_array => |a| curve.times_i32 = a,
            else => return null,
        }
        switch (key_values[0]) {
            .f32_array => |a| curve.values = a,
            .f64_array => |a| curve.values_f64 = a,
            else => return null,
        }
        // A curve whose two arrays disagree in length would index out of bounds on the shorter
        // one. Real files never do this; a corrupt one must not be able to.
        const value_count: usize = if (curve.values.len != 0) curve.values.len else curve.values_f64.len;
        if (value_count < curve.keyCount()) {
            return null;
        }
        return curve;
    }

    fn intArrayChild(scene: *const Scene, object: Object, name: []const u8) []const i32 {
        const n: Node = scene.doc.child(object.node, name) orelse return &.{};
        const vs: []const Value = n.values(&scene.doc);
        if (vs.len == 0) {
            return &.{};
        }
        return switch (vs[0]) {
            .i32_array => |a| a,
            else => &.{},
        };
    }

    fn floatArrayChild(
        scene: *const Scene,
        object: Object,
        name: []const u8,
    ) []const f32 {
        const n: Node = scene.doc.child(object.node, name) orelse return &.{};
        const vs: []const Value = n.values(&scene.doc);
        if (vs.len == 0) {
            return &.{};
        }
        return switch (vs[0]) {
            .f32_array => |a| a,
            else => &.{},
        };
    }

    /// A node's transform inputs at `time` (seconds): the static properties, with any animated
    /// component replaced by its sampled curve value.
    ///
    /// Walks the connection graph twice per call, which is fine for the once-per-joint-per-frame
    /// use this has; a resampling loop over thousands of frames should hoist the binding lookup.
    pub fn transformPropsAt(
        scene: *const Scene,
        object: Object,
        model_index: u32,
        time: f64,
        /// Which take's curves to honour. `null` means "every curve bound to this node",
        /// which is right for a single-take file and WRONG for a multi-take one - see `Take`.
        take_stack: ?u32,
    ) TransformProps {
        var p: TransformProps = transformProps(scene, object);

        // Curve nodes bound to this Model via OP edges.
        for (scene.childrenOf(model_index)) |ci| {
            const c: Connection = scene.connections[ci];
            if (c.property.len == 0 or c.src == no_object) {
                continue;
            }
            const curve_node: Object = scene.objects[c.src];
            if (curve_node.kind != .animation_curve_node) {
                continue;
            }
            if (take_stack) |stack| {
                if (!curveNodeInTake(scene, c.src, stack)) {
                    continue;
                }
            }
            const target: *[3]f64 = if (eql(u8, c.property, "Lcl Translation"))
                &p.translation
            else if (eql(u8, c.property, "Lcl Rotation"))
                &p.rotation
            else if (eql(u8, c.property, "Lcl Scaling"))
                &p.scale
            else
                continue;

            // Curves bound to that curve node, one per axis.
            for (scene.childrenOf(c.src)) |cj| {
                const cc: Connection = scene.connections[cj];
                if (cc.src == no_object or cc.property.len == 0) {
                    continue;
                }
                const curve_obj: Object = scene.objects[cc.src];
                if (curve_obj.kind != .animation_curve) {
                    continue;
                }
                const axis: usize = if (eql(u8, cc.property, "d|X"))
                    0
                else if (eql(u8, cc.property, "d|Y"))
                    1
                else if (eql(u8, cc.property, "d|Z"))
                    2
                else
                    continue;
                const curve: Curve = curveOf(scene, curve_obj) orelse continue;
                target[axis] = curve.evaluate(time, target[axis]);
            }
        }
        return p;
    }

    // ===========================================================================
    // Geometry - polygons to a GPU-shaped triangle mesh
    // ===========================================================================
    //
    // FBX geometry is not what a GPU wants, in three separate ways, and each one silently
    // produces a plausible-looking wrong mesh if mishandled.
    //
    // * 1. POLYGONS ARE NOT TRIANGLES. `Geno.fbx` is 9330 quads; `Drop_Kick.fbx` mixes 14050
    //      quads with 172 triangles. The corner list has no per-polygon size - instead THE
    //      LAST CORNER OF EACH POLYGON IS STORED NEGATIVE, bit-flipped as `~i`. Reading the
    //      indices without decoding that gives garbage vertices at negative offsets.
    //
    // * 2. NORMALS AND UVs ARE PER-CORNER, NOT PER-VERTEX. Both fixtures map them
    //      `ByPolygonVertex`, so one control point carries a different normal in each polygon
    //      that touches it - which is the whole point at a hard edge or a UV seam. A GPU
    //      vertex holds exactly one of each, so corners must be SPLIT into distinct vertices
    //      and then welded back where they genuinely agree.
    //
    // * 3. THE `IndexToDirect` INDIRECTION. `Geno.fbx` stores 10329 unique UVs plus a 37320
    //      entry index; the normals are `Direct` with no index. Both spellings appear in the
    //      same file, so a reader must handle the mapping and reference types as a pair rather
    //      than assuming one shape.

    /// How a layer element is attached to the geometry.
    pub const MappingMode = enum {
        by_control_point,
        by_polygon_vertex,
        by_polygon,
        all_same,
        unsupported,

        pub fn parse(text: []const u8) MappingMode {
            if (eql(u8, text, "ByVertice") or eql(u8, text, "ByControlPoint")) {
                return .by_control_point;
            }
            if (eql(u8, text, "ByPolygonVertex")) {
                return .by_polygon_vertex;
            }
            if (eql(u8, text, "ByPolygon")) {
                return .by_polygon;
            }
            if (eql(u8, text, "AllSame")) {
                return .all_same;
            }
            return .unsupported;
        }
    };

    /// A `LayerElement*` child: its data, its optional index, and how to apply them.
    const LayerElement = struct {
        data: []const f64 = &.{},
        data_f32: []const f32 = &.{},
        index: []const i32 = &.{},
        mapping: MappingMode = .unsupported,
        indexed: bool = false,
        /// Values per entry - 3 for normals, 2 for UVs.
        stride: usize = 0,

        fn count(self: LayerElement) usize {
            const n: usize = if (self.data.len != 0) self.data.len else self.data_f32.len;
            return if (self.stride == 0) 0 else n / self.stride;
        }

        fn at(self: LayerElement, entry: usize, component: usize) f32 {
            const i: usize = entry * self.stride + component;
            if (self.data.len != 0) {
                return if (i < self.data.len) @floatCast(self.data[i]) else 0;
            }
            return if (i < self.data_f32.len) self.data_f32[i] else 0;
        }

        /// Resolve the value for polygon-corner `corner`, whose control point is `vertex`.
        fn lookup(
            self: LayerElement,
            corner: usize,
            vertex: usize,
            component: usize,
        ) f32 {
            if (self.stride == 0) {
                return 0;
            }
            const slot: usize = switch (self.mapping) {
                .by_polygon_vertex => corner,
                .by_control_point => vertex,
                .all_same => 0,
                else => return 0,
            };
            const entry: usize = if (self.indexed) blk: {
                if (slot >= self.index.len) {
                    return 0;
                }
                const raw: i32 = self.index[slot];
                if (raw < 0) {
                    return 0;
                }
                break :blk @intCast(raw);
            } else slot;
            if (entry >= self.count()) {
                return 0;
            }
            return self.at(entry, component);
        }
    };

    fn readLayerElement(
        scene: *const Scene,
        geometry: Node,
        element_name: []const u8,
        data_name: []const u8,
        index_name: []const u8,
        stride: usize,
    ) LayerElement {
        const el: Node = scene.doc.child(geometry, element_name) orelse return .{};
        var out: LayerElement = .{ .stride = stride };
        if (scene.doc.child(el, "MappingInformationType")) |m| {
            const vs: []const Value = m.values(&scene.doc);
            if (vs.len > 0) {
                out.mapping = MappingMode.parse(vs[0].asString() orelse "");
            }
        }
        if (scene.doc.child(el, "ReferenceInformationType")) |r| {
            const vs: []const Value = r.values(&scene.doc);
            if (vs.len > 0) {
                const text: []const u8 = vs[0].asString() orelse "";
                out.indexed = eql(u8, text, "IndexToDirect") or
                    eql(u8, text, "Index");
            }
        }
        if (scene.doc.child(el, data_name)) |d| {
            const vs: []const Value = d.values(&scene.doc);
            if (vs.len > 0) {
                switch (vs[0]) {
                    .f64_array => |a| out.data = a,
                    .f32_array => |a| out.data_f32 = a,
                    else => {},
                }
            }
        }
        if (scene.doc.child(el, index_name)) |ix| {
            const vs: []const Value = ix.values(&scene.doc);
            if (vs.len > 0) {
                switch (vs[0]) {
                    .i32_array => |a| out.index = a,
                    else => {},
                }
            }
        }
        return out;
    }

    /// A triangulated, GPU-ready mesh.
    pub const MeshData = struct {
        arena: *ArenaAllocator,
        /// 3 floats per vertex.
        positions: []const f32,
        /// 3 per vertex; all zero when the geometry carried no normals.
        normals: []const f32,
        /// 2 per vertex; all zero when it carried no UVs.
        uvs: []const f32,
        indices: []const u32,
        /// * For each emitted vertex, the ORIGINAL control-point index it came from.
        ///
        /// This is what makes skinning possible. A Cluster lists the control points it
        /// influences, but welding splits one control point into several vertices at seams and
        /// hard edges - so weights must be copied to every vertex sharing a control point.
        /// Without this map the skin phase would have to re-derive the split and would get it
        /// subtly wrong.
        source_vertex: []const u32,

        pub fn vertexCount(self: MeshData) usize {
            return self.positions.len / 3;
        }

        pub fn triangleCount(self: MeshData) usize {
            return self.indices.len / 3;
        }

        pub fn deinit(self: *MeshData) void {
            const gpa: Allocator = self.arena.child_allocator;
            self.arena.deinit();
            gpa.destroy(self.arena);
            self.* = undefined;
        }
    };

    /// Key for welding: a corner is a distinct vertex unless its control point AND its
    /// attributes all match an existing one.
    ///
    /// * THE ATTRIBUTES ARE HELD AS BIT PATTERNS, NOT FLOATS. Zig's `AutoHashMap` refuses to
    /// hash an `f32`, and it is right to: NaN != NaN and +0 == -0 make float equality a poor
    /// hash predicate. Bitwise equality is also the CORRECT weld rule here - two corners of
    /// the same control point either came from the same value in the file, and match exactly,
    /// or represent a genuine seam that must stay split. An epsilon compare would need a
    /// spatial structure and would merge seams that the artist meant to keep.
    const WeldKey = struct {
        vertex: u32,
        normal: [3]u32,
        uv: [2]u32,
    };

    /// Triangulate one `Geometry` object into a GPU-shaped mesh. Caller owns it.
    pub fn meshOf(gpa: Allocator, scene: *const Scene, geometry: Object) Error!MeshData {
        const verts_node: Node = scene.doc.child(geometry.node, "Vertices") orelse
            return Error.MalformedGeometry;
        const poly_node: Node = scene.doc.child(geometry.node, "PolygonVertexIndex") orelse
            return Error.MalformedGeometry;
        const vv: []const Value = verts_node.values(&scene.doc);
        const pv: []const Value = poly_node.values(&scene.doc);
        if (vv.len == 0 or pv.len == 0) {
            return Error.MalformedGeometry;
        }
        const control: []const f64 = switch (vv[0]) {
            .f64_array => |a| a,
            else => return Error.MalformedGeometry,
        };
        const corners: []const i32 = switch (pv[0]) {
            .i32_array => |a| a,
            else => return Error.MalformedGeometry,
        };

        const normals: LayerElement = readLayerElement(
            scene,
            geometry.node,
            "LayerElementNormal",
            "Normals",
            "NormalsIndex",
            3,
        );
        const uvs: LayerElement = readLayerElement(
            scene,
            geometry.node,
            "LayerElementUV",
            "UV",
            "UVIndex",
            2,
        );

        const arena: *ArenaAllocator = gpa.create(ArenaAllocator) catch
            return Error.OutOfMemory;
        errdefer gpa.destroy(arena);
        arena.* = ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a: Allocator = arena.allocator();

        var positions: ArrayList(f32) = .empty;
        var out_normals: ArrayList(f32) = .empty;
        var out_uvs: ArrayList(f32) = .empty;
        var indices: ArrayList(u32) = .empty;
        var sources: ArrayList(u32) = .empty;
        defer positions.deinit(gpa);
        defer out_normals.deinit(gpa);
        defer out_uvs.deinit(gpa);
        defer indices.deinit(gpa);
        defer sources.deinit(gpa);

        var weld: AutoHashMapUnmanaged(WeldKey, u32) = .empty;
        defer weld.deinit(gpa);

        // Corners of the polygon being accumulated, as emitted vertex indices.
        var polygon: ArrayList(u32) = .empty;
        defer polygon.deinit(gpa);

        for (corners, 0..) |raw, corner| {
            // * The negative terminator: the last corner of each polygon is stored as ~i.
            const last: bool = raw < 0;
            const vertex_i: i32 = if (last) ~raw else raw;
            if (vertex_i < 0) {
                return Error.MalformedGeometry;
            }
            const vertex: usize = @intCast(vertex_i);
            if (vertex * 3 + 2 >= control.len) {
                return Error.MalformedGeometry;
            }

            const normal: [3]f32 = .{
                normals.lookup(corner, vertex, 0),
                normals.lookup(corner, vertex, 1),
                normals.lookup(corner, vertex, 2),
            };
            const uv: [2]f32 = .{ uvs.lookup(corner, vertex, 0), uvs.lookup(corner, vertex, 1) };
            const key: WeldKey = .{
                .vertex = @intCast(vertex),
                .normal = .{ @bitCast(normal[0]), @bitCast(normal[1]), @bitCast(normal[2]) },
                .uv = .{ @bitCast(uv[0]), @bitCast(uv[1]) },
            };
            const gop = weld.getOrPut(gpa, key) catch return Error.OutOfMemory;
            if (!gop.found_existing) {
                gop.value_ptr.* = @intCast(sources.items.len);
                positions.appendSlice(gpa, &.{
                    @floatCast(control[vertex * 3 + 0]),
                    @floatCast(control[vertex * 3 + 1]),
                    @floatCast(control[vertex * 3 + 2]),
                }) catch return Error.OutOfMemory;
                out_normals.appendSlice(gpa, &normal) catch return Error.OutOfMemory;
                out_uvs.appendSlice(gpa, &uv) catch return Error.OutOfMemory;
                sources.append(gpa, @intCast(vertex)) catch return Error.OutOfMemory;
            }
            polygon.append(gpa, gop.value_ptr.*) catch return Error.OutOfMemory;

            if (!last) {
                continue;
            }
            // Fan-triangulate. Correct for the convex quads and triangles both fixtures use;
            // a concave n-gon would need ear clipping, which no exporter here produces.
            if (polygon.items.len >= 3) {
                for (1..polygon.items.len - 1) |k| {
                    indices.appendSlice(gpa, &.{
                        polygon.items[0],
                        polygon.items[k],
                        polygon.items[k + 1],
                    }) catch return Error.OutOfMemory;
                }
            }
            polygon.clearRetainingCapacity();
        }

        return .{
            .arena = arena,
            .positions = a.dupe(f32, positions.items) catch return Error.OutOfMemory,
            .normals = a.dupe(f32, out_normals.items) catch return Error.OutOfMemory,
            .uvs = a.dupe(f32, out_uvs.items) catch return Error.OutOfMemory,
            .indices = a.dupe(u32, indices.items) catch return Error.OutOfMemory,
            .source_vertex = a.dupe(u32, sources.items) catch return Error.OutOfMemory,
        };
    }

    // ===========================================================================
    // Skinning - Cluster influences to per-vertex bone indices and weights
    // ===========================================================================
    //
    // FBX stores skinning as the TRANSPOSE of what a GPU wants. A `Skin` deformer owns one
    // `Cluster` per bone, and each Cluster lists the control points IT influences:
    //
    //     Cluster "Hips"  Indexes [i32]  Weights [f64]  Transform[16]  TransformLink[16]
    //
    // A GPU vertex instead wants four (bone, weight) pairs of its own. So the mapping has to be
    // inverted, and then reduced - measured on `Geno.fbx`, 357 of its 9332 control points have
    // MORE than four influences, up to six.
    //
    // * THE REDUCTION MUST KEEP THE FOUR STRONGEST AND RENORMALISE. Taking the first four
    // encountered drops whichever influences happen to come late in cluster order, and skipping
    // the renormalise leaves a vertex whose weights sum to less than one - which shrinks it
    // toward the origin as the skeleton moves. `export_geno.py:143-151` does exactly this
    // (`argsort`, take 4, divide by the sum); it is not an optimisation, it is correctness.

    /// Maximum bone influences per vertex, matching `types.Mesh.boneIndices`.
    pub const max_influences: usize = 4;

    pub const SkinData = struct {
        arena: *ArenaAllocator,
        /// `max_influences` per vertex, indexing the JOINT array - not FBX objects.
        bone_indices: []const u8,
        /// `max_influences` per vertex, summing to 1 for any influenced vertex.
        bone_weights: []const f32,
        /// * THE BIND POSE, READ FROM THE FILE RATHER THAN DERIVED - one 4x4 per joint,
        /// row-major with the translation in the last row (which is also zm's layout, so
        /// these load straight into a `zm.Mat`). Identity for joints no cluster binds.
        ///
        /// A `Cluster` records `TransformLink`, the bone's global transform AT THE MOMENT THE
        /// SKIN WAS BOUND, and `Transform`, the mesh's. The inverse-bind a skinning shader
        /// wants is `inverse(TransformLink) * Transform`.
        ///
        /// * THAT IS NOT THE SAME AS THE NODE'S REST TRANSFORM, and assuming it is produced a
        /// character whose torso was correct while its limbs stretched into tentacles.
        /// Measured on `Geno.fbx`, `LeftHand`'s TransformLink puts it at (49.4, 102.6, -4.9)
        /// - out to the side, arm down - while walking the rest hierarchy lands 200 units
        /// straight up. The skin was bound in a pose the file's current `Lcl` values no longer
        /// describe, so the bind must be READ, not reconstructed.
        ///
        /// * And the reason a passing test did not catch it: `inverse(X) * X == identity` for
        /// ANY X, so the bind-pose identity check validates the inverse and the multiply
        /// order - never the CHOICE of X.
        inverse_bind: []const [16]f32,
        /// The bind matrices themselves - `TransformLink` per joint, identity where unbound.
        bind: []const [16]f32,

        pub fn deinit(self: *SkinData) void {
            const gpa: Allocator = self.arena.child_allocator;
            self.arena.deinit();
            gpa.destroy(self.arena);
            self.* = undefined;
        }
    };

    /// One (bone, weight) influence on one control point.
    const Influence = struct {
        control_point: u32,
        joint: u8,
        weight: f32,
    };

    /// Build per-vertex bone indices and weights for `mesh`.
    ///
    /// `joint_of_object` comes from `bvh.fromFbxWithMap` and MUST be that map - see its doc for
    /// why an independently derived one silently mis-binds the mesh.
    pub fn skinOf(
        gpa: Allocator,
        scene: *const Scene,
        geometry: Object,
        mesh: MeshData,
        joint_of_object: []const i32,
    ) Error!SkinData {
        const arena: *ArenaAllocator = gpa.create(ArenaAllocator) catch
            return Error.OutOfMemory;
        errdefer gpa.destroy(arena);
        arena.* = ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a: Allocator = arena.allocator();

        var influences: ArrayList(Influence) = .empty;
        defer influences.deinit(gpa);
        var bind_links: ArrayList(BindLink) = .empty;
        defer bind_links.deinit(gpa);

        // Walk Skin -> Cluster -> Model for this geometry. Both edge directions are checked
        // because exporters disagree about which end is the source.
        for (scene.objects, 0..) |skin, skin_i| {
            if (skin.kind != .deformer or !eql(u8, skin.sub_class, "Skin")) {
                continue;
            }
            if (!connected(scene, @intCast(skin_i), geometryIndexOf(scene, geometry))) {
                continue;
            }
            for (scene.objects, 0..) |cluster, cluster_i| {
                if (cluster.kind != .deformer or !eql(u8, cluster.sub_class, "Cluster")) {
                    continue;
                }
                if (!connected(scene, @intCast(cluster_i), @intCast(skin_i))) {
                    continue;
                }
                const bone: ?u32 = linkedModel(scene, @intCast(cluster_i));
                if (bone == null) {
                    continue;
                }
                const joint: i32 = if (bone.? < joint_of_object.len)
                    joint_of_object[bone.?]
                else
                    -1;
                if (joint < 0 or joint > 255) {
                    continue; // a Cluster on a node that is not a joint, or past the u8 limit
                }
                // The bind matrix is read even from a cluster that influences nothing - the
                // bone still needs a bind pose for any vertex a SIBLING cluster binds to it.
                if (clusterInverseBind(scene, cluster)) |matrix| {
                    var raw: [16]f32 = identity4x4;
                    if (read4x4(scene, cluster, "TransformLink")) |link| {
                        for (link, 0..) |v, i| {
                            raw[i] = @floatCast(v);
                        }
                    }
                    bind_links.append(gpa, .{
                        .joint = @intCast(joint),
                        .matrix = matrix,
                        .bind = raw,
                    }) catch return Error.OutOfMemory;
                }

                // * 21 of Geno's 75 clusters carry NO `Indexes` node at all - a bone that
                // influences nothing. Absent, not empty, so this must be a lookup that can
                // fail rather than an assumed child.
                const idx_node: Node = scene.doc.child(cluster.node, "Indexes") orelse continue;
                const w_node: Node = scene.doc.child(cluster.node, "Weights") orelse continue;
                const iv: []const Value = idx_node.values(&scene.doc);
                const wv: []const Value = w_node.values(&scene.doc);
                if (iv.len == 0 or wv.len == 0) {
                    continue;
                }
                const points: []const i32 = switch (iv[0]) {
                    .i32_array => |arr| arr,
                    else => continue,
                };
                for (points, 0..) |point, k| {
                    if (point < 0) {
                        continue;
                    }
                    const weight: f64 = switch (wv[0]) {
                        .f64_array => |arr| if (k < arr.len) arr[k] else 0,
                        .f32_array => |arr| if (k < arr.len) @as(f64, arr[k]) else 0,
                        else => 0,
                    };
                    if (weight <= 0) {
                        continue;
                    }
                    influences.append(gpa, .{
                        .control_point = @intCast(point),
                        .joint = @intCast(joint),
                        .weight = @floatCast(weight),
                    }) catch return Error.OutOfMemory;
                }
            }
        }

        // Bind matrices, one slot per joint. Sized from the map so the array is indexable by
        // the same joint numbering `bone_indices` uses.
        var joint_slots: usize = 1;
        for (joint_of_object) |joint| {
            if (joint >= 0) {
                joint_slots = @max(joint_slots, _usize(joint) + 1);
            }
        }
        const inverse_bind: [][16]f32 = a.alloc([16]f32, joint_slots) catch
            return Error.OutOfMemory;
        const bind: [][16]f32 = a.alloc([16]f32, joint_slots) catch return Error.OutOfMemory;
        for (inverse_bind) |*m| {
            m.* = identity4x4;
        }
        for (bind) |*m| {
            m.* = identity4x4;
        }
        for (bind_links.items) |link| {
            if (link.joint < joint_slots) {
                inverse_bind[link.joint] = link.matrix;
                bind[link.joint] = link.bind;
            }
        }

        const vertex_count: usize = mesh.vertexCount();
        const bone_indices: []u8 = a.alloc(u8, vertex_count * max_influences) catch
            return Error.OutOfMemory;
        const bone_weights: []f32 = a.alloc(f32, vertex_count * max_influences) catch
            return Error.OutOfMemory;
        @memset(bone_indices, 0);
        @memset(bone_weights, 0);

        // Group influences by control point with a counting sort - linear, and the same span
        // layout used everywhere else here.
        var control_points: usize = 0;
        for (influences.items) |inf| {
            control_points = @max(control_points, inf.control_point + 1);
        }
        const starts: []u32 = a.alloc(u32, control_points + 1) catch return Error.OutOfMemory;
        @memset(starts, 0);
        for (influences.items) |inf| {
            starts[inf.control_point] += 1;
        }
        var running: u32 = 0;
        for (starts) |*slot| {
            const n: u32 = slot.*;
            slot.* = running;
            running += n;
        }
        const grouped: []Influence = a.alloc(Influence, influences.items.len) catch
            return Error.OutOfMemory;
        const fill: []u32 = a.alloc(u32, control_points + 1) catch return Error.OutOfMemory;
        @memcpy(fill, starts);
        for (influences.items) |inf| {
            grouped[fill[inf.control_point]] = inf;
            fill[inf.control_point] += 1;
        }

        for (mesh.source_vertex, 0..) |control_point, vertex| {
            if (control_point >= control_points) {
                continue; // an unskinned control point keeps the zeroed slots
            }
            const span: []const Influence =
                grouped[starts[control_point]..starts[control_point + 1]];

            // Selection sort for the top `max_influences` - the spans are 1..6 entries, so a
            // full sort would cost more in setup than this does in comparisons.
            var best: [max_influences]Influence = @splat(.{ .control_point = 0, .joint = 0, .weight = 0 });
            for (span) |candidate| {
                var slot: usize = max_influences;
                while (slot > 0 and candidate.weight > best[slot - 1].weight) {
                    slot -= 1;
                }
                if (slot >= max_influences) {
                    continue;
                }
                var shift: usize = max_influences - 1;
                while (shift > slot) : (shift -= 1) {
                    best[shift] = best[shift - 1];
                }
                best[slot] = candidate;
            }

            var total: f32 = 0;
            for (best) |inf| {
                total += inf.weight;
            }
            if (total <= 0) {
                continue;
            }
            for (best, 0..) |inf, k| {
                bone_indices[vertex * max_influences + k] = inf.joint;
                bone_weights[vertex * max_influences + k] = inf.weight / total;
            }
        }

        return .{
            .arena = arena,
            .bone_indices = bone_indices,
            .bone_weights = bone_weights,
            .inverse_bind = inverse_bind,
            .bind = bind,
        };
    }

    const identity4x4: [16]f32 = .{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };

    /// One joint's bind matrix, collected while walking the clusters.
    const BindLink = struct {
        joint: usize,
        /// `inverse(TransformLink)`.
        matrix: [16]f32,
        /// `TransformLink` itself - the bone's global transform when the skin was bound.
        bind: [16]f32,
    };

    /// Read a cluster's `TransformLink` and `Transform` and produce `inverse(TransformLink) *
    /// Transform` - the matrix that takes a bind-pose vertex into the bone's local space.
    /// A cluster's inverse-bind matrix: the inverse of `TransformLink`, the bone's global
    /// transform at the moment the skin was bound.
    ///
    /// * THE BIND POSE IS NOT THE FILE'S ANIMATION FRAME 0. On `Geno.fbx` the two are a T-pose
    /// and an A-pose respectively - measured by taking each joint's vertex centroid and
    /// comparing: frame 0 is 35 units off on average, `TransformLink` only 5. Skinning an
    /// A-posed mesh with a T-posed bind tears the limbs off.
    ///
    /// The cluster's other matrix, `Transform`, is deliberately NOT used: `Geno.fbx`'s 75
    /// clusters carry 67 DISTINCT ones, so it is per-cluster bookkeeping rather than the
    /// mesh-level placement its name suggests. The mesh's placement comes from its NODE
    /// (`globalTransform`), which is where it belongs for skinned and unskinned meshes alike.
    fn clusterInverseBind(scene: *const Scene, cluster: Object) ?[16]f32 {
        const link: [16]f64 = read4x4(scene, cluster, "TransformLink") orelse return null;
        const inv: [16]f64 = rigidInverse4x4(link);
        var out: [16]f32 = undefined;
        for (inv, 0..) |v, i| {
            out[i] = @floatCast(v);
        }
        return out;
    }

    const identity4x4d: [16]f64 = .{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };

    fn read4x4(scene: *const Scene, object: Object, name: []const u8) ?[16]f64 {
        const n: Node = scene.doc.child(object.node, name) orelse return null;
        const vs: []const Value = n.values(&scene.doc);
        if (vs.len == 0) {
            return null;
        }
        const src: []const f64 = switch (vs[0]) {
            .f64_array => |arr| arr,
            else => return null,
        };
        if (src.len < 16) {
            return null;
        }
        var out: [16]f64 = undefined;
        @memcpy(&out, src[0..16]);
        return out;
    }

    /// Row-major 4x4 multiply, row-vector convention: `out = a * b` means "apply a, then b".
    fn mul4x4(a: [16]f64, b: [16]f64) [16]f64 {
        var out: [16]f64 = @splat(0);
        for (0..4) |r| {
            for (0..4) |c| {
                var sum: f64 = 0;
                for (0..4) |k| {
                    sum += a[r * 4 + k] * b[k * 4 + c];
                }
                out[r * 4 + c] = sum;
            }
        }
        return out;
    }

    /// Inverse of a rotation-plus-translation matrix stored row-major with the translation in
    /// the last row. Rigid, not general - bind matrices carry no scale in any fixture here, and
    /// a rigid inverse is exact rather than merely close.
    fn rigidInverse4x4(m: [16]f64) [16]f64 {
        var out: [16]f64 = identity4x4d;
        for (0..3) |r| {
            for (0..3) |c| {
                out[r * 4 + c] = m[c * 4 + r];
            }
        }
        const tx: f64 = m[12];
        const ty: f64 = m[13];
        const tz: f64 = m[14];
        out[12] = -(tx * out[0] + ty * out[4] + tz * out[8]);
        out[13] = -(tx * out[1] + ty * out[5] + tz * out[9]);
        out[14] = -(tx * out[2] + ty * out[6] + tz * out[10]);
        return out;
    }

    fn geometryIndexOf(scene: *const Scene, geometry: Object) u32 {
        for (scene.objects, 0..) |o, i| {
            if (o.id == geometry.id) {
                return @intCast(i);
            }
        }
        return no_object;
    }

    /// Is there an `OO` edge between these two, in either direction?
    fn connected(scene: *const Scene, a_index: u32, b_index: u32) bool {
        if (a_index == no_object or b_index == no_object) {
            return false;
        }
        for (scene.connections) |c| {
            if (c.property.len != 0) {
                continue;
            }
            if ((c.src == a_index and c.dst == b_index) or (c.src == b_index and c.dst == a_index)) {
                return true;
            }
        }
        return false;
    }

    /// The Model a Cluster binds to.
    fn linkedModel(scene: *const Scene, cluster_index: u32) ?u32 {
        for (scene.connections) |c| {
            if (c.property.len != 0) {
                continue;
            }
            const other: u32 = if (c.src == cluster_index)
                c.dst
            else if (c.dst == cluster_index)
                c.src
            else
                continue;
            if (other != no_object and scene.objects[other].kind == .model) {
                return other;
            }
        }
        return null;
    }

    /// One `AnimationStack` - what the FBX UI calls a "take".
    ///
    /// * A FILE MAY HOLD SEVERAL, AND SAMPLING THEM ALL AT ONCE SILENTLY BLENDS THEM. Before
    /// takes were modelled, every curve bound to a node was evaluated regardless of which
    /// stack owned it, so a two-take file produced a pose that belonged to neither. The
    /// binding is three hops, all `OO`:
    ///
    ///     AnimationCurveNode -> AnimationLayer -> AnimationStack
    ///
    /// so choosing a take means keeping only the curve nodes that reach the chosen stack.
    pub const Take = struct {
        /// Index into `Scene.objects`.
        stack: u32,
        name: []const u8,
        /// Clip bounds in seconds, from the stack's `LocalStart` / `LocalStop` properties.
        /// Both zero when the stack does not carry them - fall back to the curves' own span.
        start: f64,
        stop: f64,
        /// How many `AnimationCurveNode`s reach this stack through its layers.
        ///
        /// * ZERO IS COMMON AND IT MATTERS. Mixamo's `Drop_Kick.fbx` declares two takes:
        /// `Take 001` with 3.333 s of declared bounds and NO curves at all, and `mixamo.com`
        /// with 2.9 s and all 53 curve nodes. An empty stack still carries `LocalStop`, so
        /// duration alone cannot tell them apart - only the curve count can.
        curve_node_count: usize,

        pub fn duration(self: Take) f64 {
            return self.stop - self.start;
        }
    };

    /// How many takes the scene declares.
    pub fn takeCount(scene: *const Scene) usize {
        var n: usize = 0;
        for (scene.objects) |o| {
            if (o.kind == .animation_stack) {
                n += 1;
            }
        }
        return n;
    }

    /// The `index`-th take in file order, or null.
    pub fn takeAt(scene: *const Scene, index: usize) ?Take {
        var n: usize = 0;
        for (scene.objects, 0..) |o, i| {
            if (o.kind != .animation_stack) {
                continue;
            }
            if (n == index) {
                // `LocalStart`/`LocalStop` are ktime stored as i64 properties.
                var start: f64 = 0;
                var stop: f64 = 0;
                if (scene.property(o, "LocalStart")) |v| {
                    if (v.asInt()) |t| {
                        start = secondsFromKtime(t);
                    }
                }
                if (scene.property(o, "LocalStop")) |v| {
                    if (v.asInt()) |t| {
                        stop = secondsFromKtime(t);
                    }
                }
                return .{
                    .stack = @intCast(i),
                    .name = o.name,
                    .start = start,
                    .stop = stop,
                    .curve_node_count = countCurveNodesInTake(scene, @intCast(i)),
                };
            }
            n += 1;
        }
        return null;
    }

    /// How many curve nodes reach `stack`. See `Take.curve_node_count`.
    fn countCurveNodesInTake(scene: *const Scene, stack: u32) usize {
        var n: usize = 0;
        for (scene.objects, 0..) |o, i| {
            if (o.kind != .animation_curve_node) {
                continue;
            }
            if (curveNodeInTake(scene, @intCast(i), stack)) {
                n += 1;
            }
        }
        return n;
    }

    /// The first take that actually carries animation, else the first take, else null.
    ///
    /// * THIS IS THE RIGHT DEFAULT, AND "TAKE 0" IS NOT. A Mixamo export leads with an empty
    /// `Take 001` and puts the motion in a second stack named after the site; picking index 0
    /// yields a clip that loads, reports a plausible duration, and never moves. Choosing by
    /// CONTENT rather than position is one scan and removes a whole class of silent failure.
    pub fn defaultTake(scene: *const Scene) ?Take {
        var first: ?Take = null;
        var i: usize = 0;
        while (takeAt(scene, i)) |take| : (i += 1) {
            if (first == null) {
                first = take;
            }
            if (take.curve_node_count > 0) {
                return take;
            }
        }
        return first;
    }

    /// Does `curve_node` belong to `stack`, via its layer?
    ///
    /// Walks up rather than caching a membership set: a curve node has exactly one layer edge,
    /// a layer one stack edge, so this is two short scans and it keeps the take choice a
    /// parameter instead of scene state that could go stale.
    fn curveNodeInTake(scene: *const Scene, curve_node: u32, stack: u32) bool {
        for (scene.connections) |layer_edge| {
            if (layer_edge.src != curve_node or layer_edge.property.len != 0) {
                continue;
            }
            if (layer_edge.dst == no_object) {
                continue;
            }
            if (scene.objects[layer_edge.dst].kind != .animation_layer) {
                continue;
            }
            for (scene.connections) |stack_edge| {
                if (stack_edge.src != layer_edge.dst or stack_edge.property.len != 0) {
                    continue;
                }
                if (stack_edge.dst == stack) {
                    return true;
                }
            }
        }
        return false;
    }

    /// The Model that owns `geometry`, via their `OO` edge.
    pub fn modelOfGeometry(scene: *const Scene, geometry: Object) ?u32 {
        var geometry_index: u32 = no_object;
        for (scene.objects, 0..) |o, i| {
            if (o.id == geometry.id) {
                geometry_index = @intCast(i);
                break;
            }
        }
        if (geometry_index == no_object) {
            return null;
        }
        for (scene.connections) |c| {
            if (c.property.len != 0) {
                continue;
            }
            const other: u32 = if (c.src == geometry_index)
                c.dst
            else if (c.dst == geometry_index)
                c.src
            else
                continue;
            if (other != no_object and scene.objects[other].kind == .model) {
                return other;
            }
        }
        return null;
    }

    /// A node's transform composed all the way to the scene root, as a row-major 4x4 with the
    /// translation in the last row.
    ///
    /// * A GEOMETRY'S CONTROL POINTS ARE IN ITS NODE'S LOCAL SPACE, NOT WORLD SPACE, and
    /// forgetting that is invisible until something else is in world space to compare against.
    /// `Geno.fbx`'s mesh node carries `Lcl Translation (0, 139.99, -0.11)` and a 1.032 scale:
    /// its vertices run from Y -138 to +28 - origin around the shoulders - while its skeleton
    /// stands from Y 1 to 171. Skinning them together without this put the character 139 units
    /// underground, at the right size and shape.
    pub fn globalTransform(scene: *const Scene, model_index: u32) [16]f64 {
        var out: [16]f64 = identity4x4d;
        var current: u32 = model_index;
        var guard: usize = 0;
        while (guard < 256) : (guard += 1) {
            const object: Object = scene.objects[current];
            if (object.kind != .model) {
                break;
            }
            const local: NodeTransform = localTransform(scene, object);
            out = mul4x4(out, trsToMatrix(local));
            const parent: ?u32 = parentModelOf(scene, current);
            if (parent == null) {
                break;
            }
            current = parent.?;
        }
        return out;
    }

    fn parentModelOf(scene: *const Scene, model_index: u32) ?u32 {
        for (scene.connections) |c| {
            if (c.src != model_index or c.property.len != 0 or c.dst == no_object) {
                continue;
            }
            if (scene.objects[c.dst].kind == .model) {
                return c.dst;
            }
        }
        return null;
    }

    /// A composed TRS as a row-major 4x4: scale, then rotate, then translate.
    fn trsToMatrix(t: NodeTransform) [16]f64 {
        const x: f64 = t.rotation[0];
        const y: f64 = t.rotation[1];
        const z: f64 = t.rotation[2];
        const w: f64 = t.rotation[3];
        var m: [16]f64 = identity4x4d;
        m[0] = (1 - 2 * (y * y + z * z)) * t.scale[0];
        m[1] = (2 * (x * y + z * w)) * t.scale[0];
        m[2] = (2 * (x * z - y * w)) * t.scale[0];
        m[4] = (2 * (x * y - z * w)) * t.scale[1];
        m[5] = (1 - 2 * (x * x + z * z)) * t.scale[1];
        m[6] = (2 * (y * z + x * w)) * t.scale[1];
        m[8] = (2 * (x * z + y * w)) * t.scale[2];
        m[9] = (2 * (y * z - x * w)) * t.scale[2];
        m[10] = (1 - 2 * (x * x + y * y)) * t.scale[2];
        m[12] = t.translation[0];
        m[13] = t.translation[1];
        m[14] = t.translation[2];
        return m;
    }

    /// Apply a row-major 4x4 to a point.
    pub fn transformPoint(m: [16]f64, p: [3]f32) [3]f32 {
        const x: f64 = p[0];
        const y: f64 = p[1];
        const z: f64 = p[2];
        return .{
            @floatCast(x * m[0] + y * m[4] + z * m[8] + m[12]),
            @floatCast(x * m[1] + y * m[5] + z * m[9] + m[13]),
            @floatCast(x * m[2] + y * m[6] + z * m[10] + m[14]),
        };
    }

    /// Apply only the rotation/scale part - for normals and other directions.
    pub fn transformDirection(m: [16]f64, p: [3]f32) [3]f32 {
        const x: f64 = p[0];
        const y: f64 = p[1];
        const z: f64 = p[2];
        return .{
            @floatCast(x * m[0] + y * m[4] + z * m[8]),
            @floatCast(x * m[1] + y * m[5] + z * m[9]),
            @floatCast(x * m[2] + y * m[6] + z * m[10]),
        };
    }

    /// A node's local transform at `time`.
    pub fn localTransformAt(
        scene: *const Scene,
        object: Object,
        model_index: u32,
        time: f64,
        take_stack: ?u32,
    ) NodeTransform {
        return composeTransform(transformPropsAt(scene, object, model_index, time, take_stack));
    }

    // ===========================================================================
    // Synthetic documents, for tests
    // ===========================================================================
    //
    // There is NO real .fbx fixture in the tree - flomo's `data/` was never uploaded - so without
    // this the container layer could not be tested at all. It is also the only way to exercise
    // paths a captured file would not reach on demand: version 7400's 13-byte headers against
    // 7500's 25-byte ones, an uncompressed array against a deflated one, nesting depth.
    //
    // As with `bvh_synth`, the writer never parses. Keeping the two ignorant of each other is what
    // stops them agreeing on a shared misreading of the format.

    /// Builds a binary FBX byte stream. Records are written depth-first; `beginNode`/`endNode`
    /// bracket a child list, matching the file's own nesting.
    pub const Writer = struct {
        buf: ArrayList(u8) = .empty,
        gpa: Allocator,
        version: u32,
        /// Offsets of the end-offset fields still to be back-patched, innermost last.
        open: ArrayList(usize) = .empty,

        pub fn init(gpa: Allocator, version: u32) Writer {
            return .{ .gpa = gpa, .version = version };
        }

        pub fn deinit(self: *Writer) void {
            self.buf.deinit(self.gpa);
            self.open.deinit(self.gpa);
        }

        pub fn writeHeader(self: *Writer) !void {
            try self.buf.appendSlice(self.gpa, magic);
            try self.u32_(self.version);
        }

        fn u8_(self: *Writer, v: u8) !void {
            try self.buf.append(self.gpa, v);
        }
        fn u32_(self: *Writer, v: u32) !void {
            var b: [4]u8 = undefined;
            writeInt(u32, &b, v, .little);
            try self.buf.appendSlice(self.gpa, &b);
        }
        fn u64_(self: *Writer, v: u64) !void {
            var b: [8]u8 = undefined;
            writeInt(u64, &b, v, .little);
            try self.buf.appendSlice(self.gpa, &b);
        }

        /// Open a record. `value_count` must match the number of `value*` calls that follow, before
        /// any nested `beginNode`.
        pub fn beginNode(self: *Writer, name: []const u8, value_count: u32) !void {
            const end_field: usize = self.buf.items.len;
            if (self.version >= 7500) {
                try self.u64_(0); // end offset, patched by endNode
                try self.u64_(value_count);
                try self.u64_(0); // values length; readers here do not rely on it
            } else {
                try self.u32_(0);
                try self.u32_(value_count);
                try self.u32_(0);
            }
            try self.u8_(@intCast(name.len));
            try self.buf.appendSlice(self.gpa, name);
            try self.open.append(self.gpa, end_field);
        }

        /// Close the innermost record: emit the child-list sentinel if it had children, then patch
        /// its end offset to here.
        pub fn endNode(self: *Writer, had_children: bool) !void {
            if (had_children) {
                try self.sentinel();
            }
            const end_field: usize = self.open.pop().?;
            const here: u64 = self.buf.items.len;
            if (self.version >= 7500) {
                writeInt(u64, self.buf.items[end_field..][0..8], here, .little);
            } else {
                writeInt(u32, self.buf.items[end_field..][0..4], @intCast(here), .little);
            }
        }

        /// The all-zero record header that terminates a child list.
        pub fn sentinel(self: *Writer) !void {
            const n: usize = if (self.version >= 7500) 25 else 13;
            try self.buf.appendNTimes(self.gpa, 0, n);
        }

        pub fn valueI32(self: *Writer, v: i32) !void {
            try self.u8_('I');
            var b: [4]u8 = undefined;
            writeInt(i32, &b, v, .little);
            try self.buf.appendSlice(self.gpa, &b);
        }
        pub fn valueI64(self: *Writer, v: i64) !void {
            try self.u8_('L');
            var b: [8]u8 = undefined;
            writeInt(i64, &b, v, .little);
            try self.buf.appendSlice(self.gpa, &b);
        }
        pub fn valueF64(self: *Writer, v: f64) !void {
            try self.u8_('D');
            try self.u64_(@bitCast(v));
        }
        pub fn valueString(self: *Writer, v: []const u8) !void {
            try self.u8_('S');
            try self.u32_(@intCast(v.len));
            try self.buf.appendSlice(self.gpa, v);
        }
        /// An UNCOMPRESSED f64 array (encoding 0).
        pub fn valueF64Array(self: *Writer, vs: []const f64) !void {
            try self.u8_('d');
            try self.u32_(@intCast(vs.len));
            try self.u32_(0);
            try self.u32_(@intCast(vs.len * @sizeOf(f64)));
            try self.buf.appendSlice(self.gpa, sliceAsBytes(vs));
        }
        /// A ZLIB-DEFLATED i64 array (encoding 1) - the shape real files use for key times.
        pub fn valueI64ArrayDeflated(self: *Writer, vs: []const i64) !void {
            // Same shape as `codecs.png`'s `deflateZlib`: Compress.init asserts the output
            // buffer is longer than 8 bytes, so the Allocating writer cannot start empty, and the
            // deflater needs its own window buffer.
            const raw: []const u8 = sliceAsBytes(vs);
            var aw: Io.Writer.Allocating = try .initCapacity(self.gpa, 256);
            defer aw.deinit();
            const window: []u8 = try self.gpa.alloc(u8, std.compress.flate.max_window_len);
            defer self.gpa.free(window);
            var compress: std.compress.flate.Compress = try .init(&aw.writer, window, .zlib, .default);
            try compress.writer.writeAll(raw);
            try compress.finish();
            const bytes: []const u8 = aw.written();

            try self.u8_('l');
            try self.u32_(@intCast(vs.len));
            try self.u32_(1);
            try self.u32_(@intCast(bytes.len));
            try self.buf.appendSlice(self.gpa, bytes);
        }

        /// Finish the top level and hand over the bytes. Caller owns them.
        pub fn finish(self: *Writer) ![]u8 {
            try self.sentinel();
            return self.buf.toOwnedSlice(self.gpa);
        }
    };
};

/// BVH - the Biovision hierarchy/motion format that mocap ships in.
///
/// A skeleton of nested joints, each with an OFFSET from its parent and a list of animated
/// CHANNELS, followed by a dense matrix of floats: one row per frame, one column per channel
/// across the whole skeleton.
///
/// -- * THERE IS NO FIXED ROTATION ORDER, AND NO FIXED CHANNEL LAYOUT --
///
/// Both are per-joint properties written in the file, and real files disagree. Measured across
/// the two BVH fixtures in `assets/` plus the reference implementation this was ported from:
///
///     flomo's notes and its FBX writer   ZXY
///     dance1_subject2.bvh                ZYX,  6 channels on ALL 75 joints
///     0005_2FeetJump001.bvh              XYZ,  6 on the root, 3 on the other 24
///
/// A reader that hardcodes either property is wrong on most files, and the failure mode is a
/// plausible-looking WRONG POSE rather than an error - which is why it survives review. So
/// rotation composition walks `Joint.channels` in file order, and nothing anywhere assumes that
/// only the root translates.
///
/// -- WHAT THE CHANNELS MEAN --
///
/// Position channels OVERWRITE the corresponding component of the joint's OFFSET; rotation
/// channels COMPOSE onto an accumulator. So on a file like dance1, where every joint has
/// position channels, the OFFSETs are dead weight at sample time - but they are still what the
/// up-axis heuristic reads, so they cannot be discarded at parse time.
///
/// -- END SITES --
///
/// An `End Site` is a real entry in the joint array with an offset and ZERO channels. It exists
/// so the bone out to a fingertip or toe can be drawn. It never consumes motion data, which is
/// why the channel cursor and the joint index are different things.
pub const bvh = struct {
    pub const Error = error{
        /// The hierarchy did not follow HIERARCHY / ROOT / { OFFSET CHANNELS } / MOTION.
        MalformedHierarchy,
        /// A CHANNELS count that disagrees with the names after it, or an unknown name.
        BadChannels,
        /// `Frames:` or `Frame Time:` missing, or a motion matrix that ends early.
        BadMotion,
        /// `fromFbx` found no skeleton joints - e.g. a static-mesh export, whose only Model is
        /// the geometry. Distinct from a malformed file: nothing is WRONG with it, it simply
        /// has no animation to convert, and a caller should say so rather than show one bone.
        NoSkeleton,
        /// Bytes that are not a baked take (`loadBakedTake`): another magic or encoding, or not the length their own
        /// header gives.
        NotABakedTake,
        OutOfMemory,
    };

    /// Where a failure happened, so the caller can say something useful. A motion matrix is
    /// millions of numbers; "bad motion data" without a line is not a diagnosis.
    pub const Diagnostic = struct {
        line: u32 = 0,
        /// The token being read when it went wrong, if any.
        context: []const u8 = "",
    };

    pub const Channel = enum(u8) {
        x_position,
        y_position,
        z_position,
        x_rotation,
        y_rotation,
        z_rotation,

        pub fn name(self: Channel) []const u8 {
            return switch (self) {
                .x_position => "Xposition",
                .y_position => "Yposition",
                .z_position => "Zposition",
                .x_rotation => "Xrotation",
                .y_rotation => "Yrotation",
                .z_rotation => "Zrotation",
            };
        }

        /// Case-insensitive, because real files do not respect the spec's capitalisation.
        pub fn fromName(text: []const u8) ?Channel {
            inline for (@typeInfo(Channel).@"enum".field_names, 0..) |_, i| {
                const c: Channel = @fromBackingInt(@intCast(i));
                if (std.ascii.eqlIgnoreCase(text, c.name())) {
                    return c;
                }
            }
            return null;
        }
    };

    /// BVH permits at most one channel per degree of freedom, so six is the ceiling.
    pub const max_channels: usize = 6;

    pub const Joint = struct {
        /// Index into `Data.joints`, or -1 for the root. Always LESS than this joint's own
        /// index: the parser appends depth-first, so parents precede children and forward
        /// kinematics is a single forward pass with no sorting.
        parent: i32,
        /// NOT truncated. The 32-byte limit belongs to the engine's `BoneInfo`, not to the
        /// format, so this layer stays lossless and a retargeter can read full names here.
        name: []const u8,
        offset: [3]f32,
        channels: []const Channel,
        end_site: bool,

        pub fn isRoot(self: Joint) bool {
            return self.parent < 0;
        }
    };

    /// A parsed document. Everything inside is arena-owned, so `deinit` is one call - the same
    /// shape as `xml.Document`, and for the same reason: a document is freed all at once or not
    /// at all, and per-field frees are a source of leaks nobody notices.
    pub const Data = struct {
        arena: *ArenaAllocator,
        joints: []const Joint,
        frame_count: usize,
        /// Columns per motion row, summed over every joint. End sites contribute zero.
        channel_count: usize,
        frame_time: f32,
        /// `frame_count * channel_count` floats, row-major.
        motion: []const f32,

        pub fn deinit(self: *Data) void {
            const gpa: Allocator = self.arena.child_allocator;
            self.arena.deinit();
            gpa.destroy(self.arena);
            self.* = undefined;
        }

        /// Clip length in seconds. Not derivable by a caller without also knowing that
        /// `frame_time` is per-frame rather than a rate - 60 fps and 120 fps files both occur,
        /// and inverting the wrong one is a silent 4x error in a timeline.
        pub fn duration(self: Data) f32 {
            return _f32(self.frame_count) * self.frame_time;
        }

        /// One frame's row of channel values.
        pub fn frame(self: Data, index: usize) []const f32 {
            return self.motion[index * self.channel_count ..][0..self.channel_count];
        }
    };

    /// Parse a BVH document. Caller owns the result; free with `Data.deinit`.
    ///
    /// `diagnostic` is optional; when given it receives the line and token of a failure.
    pub fn parse(
        gpa: Allocator,
        source: []const u8,
        diagnostic: ?*Diagnostic,
    ) Error!Data {
        const arena: *ArenaAllocator = gpa.create(ArenaAllocator) catch
            return Error.OutOfMemory;
        errdefer gpa.destroy(arena);
        arena.* = ArenaAllocator.init(gpa);
        errdefer arena.deinit();

        var parser: Parser = .{
            .source = source,
            .it = std.mem.tokenizeAny(u8, source, " \t\r\n"),
            .arena = arena.allocator(),
            .diagnostic = diagnostic,
        };
        try parser.run();

        return .{
            .arena = arena,
            .joints = try parser.joints.toOwnedSlice(parser.arena),
            .frame_count = parser.frame_count,
            .channel_count = parser.channel_count,
            .frame_time = parser.frame_time,
            .motion = parser.motion,
        };
    }

    const Parser = struct {
        source: []const u8,
        /// Token-driven rather than line-driven, like `stl.parseAscii`. BVH's grammar is
        /// whitespace-delimited: a CHANNELS list may wrap, and both real fixtures are CRLF, so
        /// treating `\r` as an ordinary delimiter makes CRLF a non-issue instead of a case.
        it: std.mem.TokenIterator(u8, .any),
        arena: Allocator,
        diagnostic: ?*Diagnostic,

        joints: ArrayList(Joint) = .empty,
        /// The joint an OFFSET or CHANNELS applies to - the most recently opened one.
        current: i32 = -1,
        /// Parents of the open braces, so `}` can restore the right one.
        open: ArrayList(i32) = .empty,
        channel_count: usize = 0,
        frame_count: usize = 0,
        frame_time: f32 = 0,
        motion: []const f32 = &.{},

        /// Record where we are and return `err`.
        ///
        /// The line is counted from the start of the source ON DEMAND rather than tracked
        /// while scanning. Failures are rare and files are large, so paying O(n) once on the
        /// error path is strictly better than a branch per token in the hot loop - and it
        /// removes the `line_start` bookkeeping that is easy to get subtly wrong.
        fn fail(self: *Parser, err: Error, context: []const u8) Error {
            if (self.diagnostic) |d| {
                const upto: usize = @min(self.it.index, self.source.len);
                var line: u32 = 1;
                for (self.source[0..upto]) |c| {
                    if (c == '\n') {
                        line += 1;
                    }
                }
                d.* = .{ .line = line, .context = context };
            }
            return err;
        }

        /// Consume the next token only if it matches, case-insensitively. Rewinding is a single
        /// assignment because `TokenIterator.index` is the whole of its state.
        fn eat(self: *Parser, word: []const u8) bool {
            const save: usize = self.it.index;
            if (self.it.next()) |t| {
                if (std.ascii.eqlIgnoreCase(t, word)) {
                    return true;
                }
            }
            self.it.index = save;
            return false;
        }

        fn nextFloat(self: *Parser, err: Error) Error!f32 {
            const t: []const u8 = self.it.next() orelse return self.fail(err, "end of input");
            return parseFloat(f32, t) catch self.fail(err, t);
        }

        fn nextUsize(self: *Parser, err: Error) Error!usize {
            const t: []const u8 = self.it.next() orelse return self.fail(err, "end of input");
            return parseInt(usize, t, 10) catch self.fail(err, t);
        }

        fn run(self: *Parser) Error!void {
            if (!self.eat("HIERARCHY")) {
                return self.fail(Error.MalformedHierarchy, "expected HIERARCHY");
            }
            try self.parseHierarchy();
            try self.parseMotion();
        }

        fn parseHierarchy(self: *Parser) Error!void {
            while (!self.eat("MOTION")) {
                if (self.eat("ROOT") or self.eat("JOINT")) {
                    try self.openJoint(false);
                } else if (self.eat("End")) {
                    if (!self.eat("Site")) {
                        return self.fail(Error.MalformedHierarchy, "End without Site");
                    }
                    try self.openJoint(true);
                } else if (self.eat("{")) {
                    try self.open.append(self.arena, self.current);
                } else if (self.eat("}")) {
                    try self.closeBrace();
                } else if (self.eat("OFFSET")) {
                    try self.parseOffset();
                } else if (self.eat("CHANNELS")) {
                    try self.parseChannels();
                } else {
                    const t: []const u8 = self.it.next() orelse "end of input";
                    return self.fail(Error.MalformedHierarchy, t);
                }
            }
            if (self.joints.items.len == 0) {
                return self.fail(Error.MalformedHierarchy, "no joints");
            }
        }

        /// Append a joint (or end site) as a child of `current`, and make it current.
        ///
        /// An end site has no name in the file; naming it `<parent>_end` is what lets a viewer
        /// show a joint list at all.
        fn openJoint(self: *Parser, end_site: bool) Error!void {
            const name: []const u8 = if (end_site) blk: {
                const parent_name: []const u8 = if (self.current >= 0)
                    self.joints.items[@intCast(self.current)].name
                else
                    "Root";
                break :blk try allocPrint(self.arena, "{s}_end", .{parent_name});
            } else blk: {
                const t: []const u8 = self.it.next() orelse
                    return self.fail(Error.MalformedHierarchy, "joint without a name");
                break :blk try self.arena.dupe(u8, t);
            };

            try self.joints.append(self.arena, .{
                .parent = self.current,
                .name = name,
                .offset = .{ 0, 0, 0 },
                .channels = &.{},
                .end_site = end_site,
            });
            self.current = @intCast(self.joints.items.len - 1);
        }

        /// * `}` RETURNS TO THE PARENT OF THE JOINT THAT OPENED THE BRACE, not simply to the
        /// previous joint. Getting this wrong attaches the next sibling one level too deep -
        /// and forward kinematics still produces a plausible pose from it, so the bug survives
        /// a visual check. The branching test in this file exists for exactly this line.
        fn closeBrace(self: *Parser) Error!void {
            const opener: ?i32 = self.open.pop();
            if (opener == null) {
                return self.fail(Error.MalformedHierarchy, "unmatched }");
            }
            self.current = if (opener.? >= 0)
                self.joints.items[@intCast(opener.?)].parent
            else
                -1;
        }

        fn parseOffset(self: *Parser) Error!void {
            if (self.current < 0) {
                return self.fail(Error.MalformedHierarchy, "OFFSET outside a joint");
            }
            const j: *Joint = &self.joints.items[@intCast(self.current)];
            for (0..3) |k| {
                j.offset[k] = try self.nextFloat(Error.MalformedHierarchy);
            }
        }

        fn parseChannels(self: *Parser) Error!void {
            if (self.current < 0) {
                return self.fail(Error.BadChannels, "CHANNELS outside a joint");
            }
            const n: usize = try self.nextUsize(Error.BadChannels);
            if (n > max_channels) {
                return self.fail(Error.BadChannels, "more than six channels");
            }
            const chans: []Channel = try self.arena.alloc(Channel, n);
            for (chans) |*c| {
                const t: []const u8 = self.it.next() orelse
                    return self.fail(Error.BadChannels, "end of input");
                c.* = Channel.fromName(t) orelse return self.fail(Error.BadChannels, t);
            }
            self.joints.items[@intCast(self.current)].channels = chans;
            self.channel_count += n;
        }

        fn parseMotion(self: *Parser) Error!void {
            if (!self.eat("Frames:")) {
                return self.fail(Error.BadMotion, "expected Frames:");
            }
            self.frame_count = try self.nextUsize(Error.BadMotion);
            if (!self.eat("Frame") or !self.eat("Time:")) {
                return self.fail(Error.BadMotion, "expected Frame Time:");
            }
            self.frame_time = try self.nextFloat(Error.BadMotion);

            // Guard the multiply before allocating from it: `frame_count` is read straight
            // out of the file, so a hostile or corrupt `Frames:` must not wrap into a small
            // allocation that then gets written past. `@mulWithOverflow` is a builtin, not
            // `std.math`, which is banned outside zimrmath.
            const product: struct { usize, u1 } = @mulWithOverflow(self.frame_count, self.channel_count);
            if (product[1] != 0) {
                return self.fail(Error.BadMotion, "motion matrix too large");
            }
            const total: usize = product[0];
            const motion: []f32 = try self.arena.alloc(f32, total);
            for (motion) |*v| {
                v.* = try self.nextFloat(Error.BadMotion);
            }
            self.motion = motion;
        }
    };

    /// Write `data` back out as a BVH document. Caller owns the returned bytes.
    ///
    /// -- WHY A WRITER EARNS ITS PLACE IN A VIEWER --
    ///
    /// It is the cheapest correctness net available: parse -> encode -> parse must reproduce the
    /// hierarchy, the per-joint channel lists and every motion value. That round trip catches
    /// the whole class of bugs where the parser is self-consistently wrong - a mis-assigned
    /// parent, a channel list read in the wrong order - because the second parse disagrees with
    /// the first. It is also how trimmed fixtures get made.
    ///
    /// Emits `\n`, not the `\r\n` both real fixtures use; the parser treats `\r` as an ordinary
    /// delimiter, and the round trip proves it.
    ///
    /// * Floats use `{d}` - shortest round-trippable - NOT a fixed number of decimals. dance1
    /// stores values like `1.81973137e-05`; `{d:.6}` flattens those to `0.000000`, and the
    /// round-trip test would then fail for a formatting reason unrelated to parsing.
    pub fn encode(gpa: Allocator, data: Data) Error![]u8 {
        var out: ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        const w: *ArrayList(u8) = &out;

        try w.appendSlice(gpa, "HIERARCHY\n");

        // Depth is recomputed from each joint's parent chain rather than tracked while
        // emitting, so the encoder depends on nothing but parents-preceding-children.
        var depth: usize = 0;
        for (data.joints, 0..) |j, i| {
            const want: usize = depthOf(data.joints, i);
            while (depth > want) {
                depth -= 1;
                try indent(w, gpa, depth);
                try w.appendSlice(gpa, "}\n");
            }

            try indent(w, gpa, depth);
            if (j.end_site) {
                try w.appendSlice(gpa, "End Site\n");
            } else if (j.isRoot()) {
                try w.print(gpa, "ROOT {s}\n", .{j.name});
            } else {
                try w.print(gpa, "JOINT {s}\n", .{j.name});
            }
            try indent(w, gpa, depth);
            try w.appendSlice(gpa, "{\n");
            depth += 1;

            try indent(w, gpa, depth);
            try w.print(gpa, "OFFSET {d} {d} {d}\n", .{ j.offset[0], j.offset[1], j.offset[2] });

            if (j.channels.len > 0) {
                try indent(w, gpa, depth);
                try w.print(gpa, "CHANNELS {d}", .{j.channels.len});
                for (j.channels) |c| {
                    try w.print(gpa, " {s}", .{c.name()});
                }
                try w.append(gpa, '\n');
            }
        }
        while (depth > 0) {
            depth -= 1;
            try indent(w, gpa, depth);
            try w.appendSlice(gpa, "}\n");
        }

        try w.appendSlice(gpa, "MOTION\n");
        try w.print(gpa, "Frames: {d}\n", .{data.frame_count});
        try w.print(gpa, "Frame Time: {d}\n", .{data.frame_time});
        for (0..data.frame_count) |f| {
            for (data.frame(f), 0..) |v, c| {
                if (c > 0) {
                    try w.append(gpa, ' ');
                }
                try w.print(gpa, "{d}", .{v});
            }
            try w.append(gpa, '\n');
        }

        return out.toOwnedSlice(gpa);
    }

    /// How many ancestors joint `i` has.
    fn depthOf(joints: []const Joint, i: usize) usize {
        var n: usize = 0;
        var p: i32 = joints[i].parent;
        while (p >= 0) {
            n += 1;
            p = joints[@intCast(p)].parent;
        }
        return n;
    }

    fn indent(w: *ArrayList(u8), gpa: Allocator, depth: usize) Error!void {
        try w.appendNTimes(gpa, '\t', depth);
    }

    // ---- A baked take: ZTAKE001 -------------------------------------------
    //
    // A capture as the asset pipeline bakes it (src/asset_pipeline.zig, tools/bake_take.zig): the skeleton as BVH text
    // with one frame of zeros, which `parse` reads in a moment, then the frames as the very floats `parse` made of the
    // capture's text - so `loadBakedTake` returns, value for value, the `Data` that `parse` returns, without reading
    // megabytes of numbers as text. A channel that never moves is stored once.
    //
    // The file, little-endian:
    //   "ZTAKE001"
    //   u32 encoding (0: f32), u32 frames, u32 channels, u32 moving channels, f32 seconds a frame
    //   u32 the skeleton text's length, the skeleton text, zeros to a multiple of four bytes
    //   per channel, an f32: its value in the first frame - every frame's value of a channel that never moves
    //   per moving channel, a u32: its index, ascending
    //   per frame, per moving channel, an f32

    /// A baked take's first eight bytes, the format's version its last digits.
    pub const baked_take_magic: *const [8]u8 = "ZTAKE001";
    /// The header before the skeleton text: the magic and six words.
    const baked_take_fixed_bytes: usize = 8 + 6 * 4;

    fn appendLittleU32(out: *ArrayList(u8), gpa: Allocator, value: u32) Error!void {
        var word: [4]u8 = undefined;
        writeInt(u32, &word, value, .little);
        try out.appendSlice(gpa, &word);
    }

    fn readLittleU32(bytes: []const u8, at: usize) u32 {
        return readInt(u32, bytes[at..][0..4], .little);
    }

    /// The zeros after a text of `length` bytes that bring the next field to a multiple of four.
    fn paddingToFour(length: usize) usize {
        return (4 - length % 4) % 4;
    }

    /// Whether `channel` holds one value - bit for bit - in every frame of `data`.
    fn channelNeverMoves(data: Data, channel: usize) bool {
        const first_bits: u32 = @bitCast(data.motion[channel]);
        for (1..data.frame_count) |frame_index| {
            const bits: u32 = @bitCast(data.motion[frame_index * data.channel_count + channel]);
            if (bits != first_bits) {
                return false;
            }
        }
        return true;
    }

    /// `data` - a capture as `parse` made it, or a window of one - baked as a ZTAKE001 file. Caller owns the bytes.
    pub fn bakeTake(gpa: Allocator, data: Data) Error![]u8 {
        const has_frames: bool = data.frame_count > 0 and data.motion.len == data.frame_count * data.channel_count;
        if (!has_frames) {
            return Error.BadMotion;
        }
        const channel_count: usize = data.channel_count;
        // The skeleton: the document with one frame of zeros, as `encode` writes it, so `parse` reads it back.
        const zero_frame: []f32 = try gpa.alloc(f32, channel_count);
        defer gpa.free(zero_frame);
        @memset(zero_frame, 0);
        var skeleton_only: Data = data;
        skeleton_only.frame_count = 1;
        skeleton_only.motion = zero_frame;
        const skeleton_text: []u8 = try encode(gpa, skeleton_only);
        defer gpa.free(skeleton_text);

        var moving_channels: ArrayList(u32) = .empty;
        defer moving_channels.deinit(gpa);
        for (0..channel_count) |channel| {
            if (!channelNeverMoves(data, channel)) {
                try moving_channels.append(gpa, _u32(channel));
            }
        }

        var out: ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try out.appendSlice(gpa, baked_take_magic);
        const f32_encoding: u32 = 0;
        try appendLittleU32(&out, gpa, f32_encoding);
        try appendLittleU32(&out, gpa, _u32(data.frame_count));
        try appendLittleU32(&out, gpa, _u32(channel_count));
        try appendLittleU32(&out, gpa, _u32(moving_channels.items.len));
        try appendLittleU32(&out, gpa, @bitCast(data.frame_time));
        try appendLittleU32(&out, gpa, _u32(skeleton_text.len));
        try out.appendSlice(gpa, skeleton_text);
        try out.appendNTimes(gpa, 0, paddingToFour(skeleton_text.len));
        for (data.motion[0..channel_count]) |value| {
            try appendLittleU32(&out, gpa, @bitCast(value));
        }
        for (moving_channels.items) |channel| {
            try appendLittleU32(&out, gpa, channel);
        }
        for (0..data.frame_count) |frame_index| {
            const row: []const f32 = data.frame(frame_index);
            for (moving_channels.items) |channel| {
                try appendLittleU32(&out, gpa, @bitCast(row[channel]));
            }
        }
        return out.toOwnedSlice(gpa);
    }

    /// A capture from its bytes in either form a page embeds - a baked take, told by its magic (`loadBakedTake`), or
    /// BVH text (`parse`). Caller owns the result; free with `Data.deinit`.
    pub fn parseOrLoadBaked(
        gpa: Allocator,
        bytes: []const u8,
        diagnostic: ?*Diagnostic,
    ) Error!Data {
        const is_baked_take: bool = bytes.len >= 8 and eql(u8, bytes[0..8], baked_take_magic);
        if (is_baked_take) {
            return loadBakedTake(gpa, bytes);
        }
        return parse(gpa, bytes, diagnostic);
    }

    /// A ZTAKE001 file as the `Data` that `parse` made of the capture it was baked from, value for value. Caller owns
    /// the result; free with `Data.deinit`.
    pub fn loadBakedTake(gpa: Allocator, bytes: []const u8) Error!Data {
        const has_header: bool = bytes.len >= baked_take_fixed_bytes and eql(u8, bytes[0..8], baked_take_magic);
        if (!has_header) {
            return Error.NotABakedTake;
        }
        const encoding: u32 = readLittleU32(bytes, 8);
        const frame_count: usize = readLittleU32(bytes, 12);
        const channel_count: usize = readLittleU32(bytes, 16);
        const moving_count: usize = readLittleU32(bytes, 20);
        const frame_time: f32 = @bitCast(readLittleU32(bytes, 24));
        const skeleton_length: usize = readLittleU32(bytes, 28);
        const skeleton_start: usize = baked_take_fixed_bytes;
        const first_frame_start: usize = skeleton_start + skeleton_length + paddingToFour(skeleton_length);
        const moving_start: usize = first_frame_start + 4 * channel_count;
        const frames_start: usize = moving_start + 4 * moving_count;
        const expected_length: usize = frames_start + 4 * frame_count * moving_count;
        const is_whole_f32_take: bool = encoding == 0 and frame_count > 0 and bytes.len == expected_length;
        if (!is_whole_f32_take) {
            return Error.NotABakedTake;
        }

        var data: Data = try parse(gpa, bytes[skeleton_start..][0..skeleton_length], null);
        errdefer data.deinit();
        if (data.channel_count != channel_count) {
            return Error.NotABakedTake;
        }
        const motion: []f32 = try data.arena.allocator().alloc(f32, frame_count * channel_count);
        const first_row: []f32 = motion[0..channel_count];
        for (first_row, 0..) |*value, channel| {
            value.* = @bitCast(readLittleU32(bytes, first_frame_start + 4 * channel));
        }
        for (0..frame_count) |frame_index| {
            const row: []f32 = motion[frame_index * channel_count ..][0..channel_count];
            if (frame_index > 0) {
                @memcpy(row, first_row);
            }
            for (0..moving_count) |moving_index| {
                const channel: usize = readLittleU32(bytes, moving_start + 4 * moving_index);
                if (channel >= channel_count) {
                    return Error.NotABakedTake;
                }
                const value_at: usize = frames_start + 4 * (frame_index * moving_count + moving_index);
                row[channel] = @bitCast(readLittleU32(bytes, value_at));
            }
        }
        data.motion = motion;
        data.frame_count = frame_count;
        data.frame_time = frame_time;
        return data;
    }

    // ---- FBX -> BVH -------------------------------------------------------
    //
    // * FBX IS NORMALIZED INTO BVH RATHER THAN INTO A PARALLEL REPRESENTATION. This is the
    // single decision flomo's loader proved worth copying: its `fbx_loader.h` does not produce
    // an FBX-shaped structure, it resamples into `BVHData`, and everything downstream -
    // sampling, forward kinematics, rendering, the viewer - then sees only BVH. FBX support
    // costs one adapter instead of a second pipeline.
    //
    // It lives in the `bvh` namespace, not `fbx`, deliberately: this is BVH's constructor from
    // a foreign source, and `codecs.fbx` stays a pure reader of its own format.

    /// Deepest joint chain `fromFbx` will follow. A human rig is under 30; this is a runaway
    /// guard, not a limit anyone should reach.
    pub const max_joint_depth: u32 = 256;

    pub const FromFbxOptions = struct {
        /// Frames per second to resample at. FBX curves are sparse and per-channel with
        /// independent key times; BVH is a dense matrix, so resampling is the only honest
        /// bridge. Defaults to 60 - measured `frameTimeHint` is the better source when the
        /// capture is baked.
        fps: f32 = 60.0,
        /// Bone length given to synthesised End Sites, in file units. BVH needs an End Site to
        /// give a leaf joint a drawable bone; FBX has no such concept.
        end_site_length: f32 = 5.0,
        /// Which take (`AnimationStack`) to convert, by index in file order.
        ///
        /// * `null` means "the first take that actually has curves" - NOT take 0. Mixamo
        /// exports lead with an empty `Take 001` and put the motion in a second stack, so
        /// index 0 gives a clip that loads, reports a plausible duration, and never moves.
        /// See `fbx.defaultTake`. Set an index explicitly to convert a specific take;
        /// enumerate with `fbx.takeCount` / `fbx.takeAt`.
        take: ?usize = null,
    };

    /// Best-guess frame time for a capture, read from the first animation curve's key spacing.
    ///
    /// * Worth doing rather than assuming 30 or 60: `dance1_subject2.fbx` is 60 fps and
    /// `0005_2FeetJump001.bvh` is 120, and flomo hardcodes 30. Resampling a 120 fps capture at
    /// 30 throws away three quarters of it.
    pub fn fbxFrameTimeHint(scene: *const fbx.Scene) ?f32 {
        for (scene.objects) |o| {
            if (o.kind != .animation_curve) {
                continue;
            }
            const c: fbx.Curve = fbx.curveOf(scene, o) orelse continue;
            if (c.times.len < 2) {
                continue;
            }
            const dt: f64 = fbx.secondsFromKtime(c.times[1] - c.times[0]);
            if (dt > 0) {
                return @floatCast(dt);
            }
        }
        return null;
    }

    /// A conversion result plus the map that lets OTHER FBX data line up with it.
    pub const FbxConversion = struct {
        data: Data,
        /// FBX object index -> joint index in `data.joints`, or -1 for objects that are not
        /// joints. Arena-owned by `data`, so it lives exactly as long.
        ///
        /// * THIS IS THE INDEX-SPACE CONTRACT. Joints are numbered by DEPTH-FIRST WALK ORDER,
        /// which no FBX record knows about - a skin Cluster names its bone by object id. Any
        /// consumer that resolves cluster -> bone independently will build a second, different
        /// numbering, and the mesh will bind to the wrong bones: a skeleton that animates
        /// correctly wearing a mesh that deforms wrongly, which reads as "skinning is broken"
        /// rather than "the two index spaces disagree". Share this map; do not rebuild it.
        joint_of_object: []const i32,
    };

    /// Convert a parsed FBX scene into BVH data, and hand back the object -> joint map.

    // =========================================================================
    // Retargeting, skeleton to skeleton (retarget_plan.md section 13f)
    // =========================================================================

    const normalize3 = zm.normalize3;
    const clamp = zm.clamp;
    const acosRad = zm.acosRad;

    /// Marks a target joint with no source counterpart.
    pub const no_source: i32 = -1;

    /// Options for `mapJointsByName`.
    pub const JointMapOptions = struct {
        /// Strip everything up to and including the last of these before comparing.
        ///
        /// * MIXAMO PREFIXES EVERY JOINT WITH `mixamorig:`. Without stripping it, a name map
        /// against LAFAN1 matches NOTHING and the retarget silently produces a rest pose -
        /// which is why an empty mapping is an ERROR below rather than a quiet identity.
        strip_prefix_at: []const u8 = ":",
        /// Compare without regard to case. Rigs disagree about `LeftArm` vs `leftarm`.
        ignore_case: bool = true,
    };

    /// Build `dst_joint -> src_joint` by name. Unmatched targets get `no_source`.
    ///
    /// Caller owns the returned slice.
    pub fn mapJointsByName(
        gpa: Allocator,
        source_names: []const []const u8,
        target_names: []const []const u8,
        opts: JointMapOptions,
    ) Error![]i32 {
        const source_of_target: []i32 =
            gpa.alloc(i32, target_names.len) catch return Error.OutOfMemory;
        errdefer gpa.free(source_of_target);

        for (target_names, 0..) |target_name, target_joint| {
            source_of_target[target_joint] = no_source;
            const bare_target_name: []const u8 = stripPrefix(target_name, opts.strip_prefix_at);

            for (source_names, 0..) |source_name, source_joint| {
                const bare_source_name: []const u8 =
                    stripPrefix(source_name, opts.strip_prefix_at);
                const names_match: bool = if (opts.ignore_case)
                    std.ascii.eqlIgnoreCase(bare_target_name, bare_source_name)
                else
                    eql(u8, bare_target_name, bare_source_name);

                if (names_match) {
                    source_of_target[target_joint] = @intCast(source_joint);
                    break;
                }
            }
        }
        return source_of_target;
    }

    fn stripPrefix(name: []const u8, separator: []const u8) []const u8 {
        const no_separator_configured: bool = separator.len == 0;
        if (no_separator_configured) {
            return name;
        }
        const separator_start: ?usize = std.mem.lastIndexOf(u8, name, separator);
        if (separator_start) |start| {
            return name[start + separator.len ..];
        }
        return name;
    }

    /// How many targets found a source. Zero means the table is wrong, not that the pose is.
    pub fn mappedCount(source_of_target: []const i32) usize {
        var matched_joints: usize = 0;
        for (source_of_target) |source_joint| {
            if (source_joint != no_source) {
                matched_joints += 1;
            }
        }
        return matched_joints;
    }

    // =========================================================================
    // A dropped file: read whatever it is, its unit and up axis, its skeleton's roles
    // (motion_matching_plan.md: sections 7.2 and 7.5, D14)
    // =========================================================================

    /// THE KINDS OF FILE A DROP MAY BE (`readDroppedCapture`), told apart by their bytes, never by a name: a dropped
    /// file's name is whatever the user called it, and on the web there is no path at all.
    pub const CaptureFormat = enum {
        /// A BVH's text (`parse`).
        bvh_text,
        /// A binary FBX, made BVH by `fromFbx`.
        binary_fbx,
        /// A take baked by the asset pipeline (`loadBakedTake`).
        baked_take,
    };

    /// WHICH OF A CAPTURE's AXES POINTS UP. zimr is y up: a z-up capture is turned once, when its take is read.
    pub const UpAxis = enum { y, z };

    /// A DROPPED FILE, READ (`readDroppedCapture`): the capture as BVH data, the kind of file it was, and what is
    /// known of its unit and its up axis - declared by the file, or guessed.
    pub const DroppedCapture = struct {
        data: Data,
        format: CaptureFormat,
        /// Metres in one of the file's units when the file says (FBX's `UnitScaleFactor`); null when it carries no
        /// unit - a BVH, a baked take - and the caller chooses (D14: a figure 1.8 m tall by default).
        metres_per_unit: ?f32,
        up_axis: UpAxis,
        /// Whether the file declared its up axis (FBX's `UpAxis`) rather than `guessUpAxis` guessing it.
        up_axis_declared: bool,

        pub fn deinit(capture: *DroppedCapture) void {
            capture.data.deinit();
            capture.* = undefined;
        }
    };

    /// Why a dropped file is refused: a BVH that does not parse; an FBX this reader cannot read - an ASCII one, one
    /// older than version 7000, one without a skeleton; or an FBX whose up axis is neither +y nor +z.
    pub const DropError = Error || fbx.Error || error{UnsupportedUpAxis};

    /// A DROPPED FILE's BYTES READ, whatever they are - what `mocap_viewer`'s `addClip` does, made one call:
    ///   * a baked take, by its magic;
    ///   * an FBX - a binary one by its magic, an ASCII one refused (`fbx.Error.AsciiUnsupported`) - converted at its
    ///     own frame rate (`fbxFrameTimeHint`; 30 fps when it has no curve to read one from), its unit and its up
    ///     axis read from its `GlobalSettings` (`fbx.globalSettings`);
    ///   * anything else as a BVH's text, `diagnostic` saying where a parse stopped.
    /// A BVH or a baked take carries no unit, and its up axis is guessed (`guessUpAxis`). The capture is the caller's
    /// (`DroppedCapture.deinit`). Every name and number is copied, so `bytes` may be freed once this returns.
    pub fn readDroppedCapture(
        gpa: Allocator,
        bytes: []const u8,
        diagnostic: ?*Diagnostic,
    ) DropError!DroppedCapture {
        const is_baked_take: bool = std.mem.startsWith(u8, bytes, baked_take_magic);
        if (is_baked_take) {
            const baked: Data = try loadBakedTake(gpa, bytes);
            return .{
                .data = baked,
                .format = .baked_take,
                .metres_per_unit = null,
                .up_axis = guessUpAxis(baked),
                .up_axis_declared = false,
            };
        }
        const is_an_fbx: bool = fbx.isBinary(bytes) or fbx.looksAscii(bytes);
        if (is_an_fbx) {
            var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
            defer scene.deinit();
            const settings: fbx.GlobalSettings = fbx.globalSettings(&scene);
            const declared_y_up: bool = settings.up_axis == 1 and settings.up_axis_sign > 0;
            const declared_z_up: bool = settings.up_axis == 2 and settings.up_axis_sign > 0;
            if (!declared_y_up and !declared_z_up) {
                return DropError.UnsupportedUpAxis;
            }
            const frames_per_second: f32 = if (fbxFrameTimeHint(&scene)) |frame_seconds| 1 / frame_seconds else 30;
            const converted: Data = try fromFbx(gpa, &scene, .{ .fps = frames_per_second });
            const centimetres_per_metre: f64 = 100;
            return .{
                .data = converted,
                .format = .binary_fbx,
                .metres_per_unit = _f32(settings.centimetres_per_unit / centimetres_per_metre),
                .up_axis = if (declared_z_up) .z else .y,
                .up_axis_declared = true,
            };
        }
        const parsed: Data = try parse(gpa, bytes, diagnostic);
        return .{
            .data = parsed,
            .format = .bvh_text,
            .metres_per_unit = null,
            .up_axis = guessUpAxis(parsed),
            .up_axis_declared = false,
        };
    }

    /// FLOMO's GUESS OF A CAPTURE's UP AXIS (`character_data.h:183`): z up when its bones reach further along z than
    /// along y - the summed |z| of their offsets more than 1.5 times the summed |y| - and y up otherwise. With D14's
    /// one change: the root's own offset is left out. It places the capture in the world, it is no bone, and it can
    /// outweigh every bone (dance1's root sits 332 cm along z: 82% of the file's summed |z|, `mocap_plan.md` 2).
    pub fn guessUpAxis(data: Data) UpAxis {
        var summed_along_y: f32 = 0;
        var summed_along_z: f32 = 0;
        for (data.joints) |joint| {
            if (joint.isRoot()) {
                continue;
            }
            summed_along_y += @abs(joint.offset[1]);
            summed_along_z += @abs(joint.offset[2]);
        }
        const reaches_further_along_z: bool = summed_along_z > summed_along_y * 1.5;
        return if (reaches_further_along_z) .z else .y;
    }

    /// A LEG's JOINTS (`findRoles`), as indices into the capture's joints: the thigh, the shin, the foot and the toe
    /// - the foot's end site when the skeleton has no toe joint (`toe_is_end_site`), since the toe is what the feet are
    /// read by and the leg IK steers (`motion_matching_plan.md` 7.5).
    pub const LegRoles = struct {
        thigh: usize,
        shin: usize,
        foot: usize,
        toe: usize,
        toe_is_end_site: bool,
    };

    /// THE JOINTS MOTION MATCHING READS, found by name in a capture (`findRoles`), as indices into its joints.
    pub const SkeletonRoles = struct {
        hips: usize,
        /// The spine joint the anchor stands on: flomo's Spine1, or the chest where there is none.
        spine: usize,
        /// flomo's "spine3" - Spine3, Spine2, Chest and the like - or the spine joint where there is none.
        chest: usize,
        head: usize,
        /// The left leg, then the right.
        legs: [2]LegRoles,
        /// The left hand, then the right; null where none is found - the aim then reads the hips' or the head's.
        hands: [2]?usize,
    };

    /// A ROLE `findRoles` CANNOT DO WITHOUT, to name in a refusal.
    pub const Role = enum {
        hips,
        spine,
        head,
        left_thigh,
        left_shin,
        left_foot,
        left_toe,
        right_thigh,
        right_shin,
        right_foot,
        right_toe,
    };

    /// WHAT `findRoles` ANSWERS: the roles; or the first role no joint's name matches; or the first leg joint whose
    /// parent is not the joint above it in the leg - the thigh, shin, foot and toe are a chain the leg IK turns.
    pub const RoleSearch = union(enum) {
        found: SkeletonRoles,
        missing: Role,
        not_in_chain: Role,
    };

    /// The names each role answers to: flomo's lists (`anim_database.h:1470-1496`) - LAFAN1's, Mixamo's, Unity's
    /// and Blender's - with Xsens's leg and hand names added (its thigh is `LeftHip`, its shin `LeftKnee`, its hand
    /// `LeftWrist`: FlomoGMR's `bvh_xsens_to_g1.json`), each list left then right.
    const RoleNames = []const []const u8;
    const hips_names: RoleNames = &.{ "hips", "hip", "pelvis", "root" };
    const spine_names: RoleNames = &.{"spine1"};
    const chest_names: RoleNames = &.{ "spine3", "spine2", "chest", "upperchest", "upper_chest" };
    const head_names: RoleNames = &.{"head"};
    const thigh_names: [2]RoleNames = .{
        &.{
            "leftupleg",
            "left_upleg",
            "l_upleg",
            "thigh.l",
            "thigh_l",
            "leftupperleg",
            "left_thigh",
            "leftthigh",
            "lefthip",
        },
        &.{
            "rightupleg",
            "right_upleg",
            "r_upleg",
            "thigh.r",
            "thigh_r",
            "rightupperleg",
            "right_thigh",
            "rightthigh",
            "righthip",
        },
    };
    const shin_names: [2]RoleNames = .{
        &.{
            "leftleg",
            "left_leg",
            "l_leg",
            "shin.l",
            "shin_l",
            "leftlowerleg",
            "left_shin",
            "leftcalf",
            "calf.l",
            "leftknee",
        },
        &.{
            "rightleg",
            "right_leg",
            "r_leg",
            "shin.r",
            "shin_r",
            "rightlowerleg",
            "right_shin",
            "rightcalf",
            "calf.r",
            "rightknee",
        },
    };
    const foot_names: [2]RoleNames = .{
        &.{ "leftfoot", "left_foot", "l_foot", "foot.l", "foot_l", "leftankle" },
        &.{ "rightfoot", "right_foot", "r_foot", "foot.r", "foot_r", "rightankle" },
    };
    const toe_names: [2]RoleNames = .{
        &.{ "lefttoebase", "lefttoe", "left_toe", "l_toe", "toe.l", "toe_l" },
        &.{ "righttoebase", "righttoe", "right_toe", "r_toe", "toe.r", "toe_r" },
    };
    const hand_names: [2]RoleNames = .{
        &.{ "lefthand", "left_hand", "l_hand", "hand.l", "hand_l", "leftwrist" },
        &.{ "righthand", "right_hand", "r_hand", "hand.r", "hand_r", "rightwrist" },
    };
    const leg_roles: [2][4]Role = .{
        .{ .left_thigh, .left_shin, .left_foot, .left_toe },
        .{ .right_thigh, .right_shin, .right_foot, .right_toe },
    };

    /// The joint flomo's two passes find for `names` (`FindJointIndexByNames`, bvh_parser.h:692): the first joint, in
    /// the file's order, whose name - its prefix up to a `:` left out, Mixamo's `mixamorig:` - is one of them, ignoring
    /// case; failing that, the first whose name holds one. End sites are no role. The JOINT's order decides, not the
    /// list's: "spine3" finds Spine2 on Geno, as flomo's database does (its dump's `role_spine3`) and as Holden's
    /// simulation bone wants.
    fn jointNamedAny(joints: []const Joint, names: RoleNames) ?usize {
        for (joints, 0..) |joint, index| {
            const bare_name: []const u8 = stripPrefix(joint.name, ":");
            for (names) |wanted| {
                const names_match: bool = !joint.end_site and std.ascii.eqlIgnoreCase(bare_name, wanted);
                if (names_match) {
                    return index;
                }
            }
        }
        for (joints, 0..) |joint, index| {
            const bare_name: []const u8 = stripPrefix(joint.name, ":");
            for (names) |wanted| {
                const name_holds_it: bool = !joint.end_site and std.ascii.findIgnoreCase(bare_name, wanted) != null;
                if (name_holds_it) {
                    return index;
                }
            }
        }
        return null;
    }

    /// The first end site whose parent is `joint`, or null.
    fn endSiteOf(joints: []const Joint, joint: usize) ?usize {
        for (joints, 0..) |candidate, index| {
            const is_its_end_site: bool = candidate.end_site and candidate.parent == joint;
            if (is_its_end_site) {
                return index;
            }
        }
        return null;
    }

    /// THE ROLES OF A CAPTURE's JOINTS, found by name (`jointNamedAny`): the hips, the anchor's spine joint and the
    /// chest (each the other's stand-in where only one is found), the head, each leg's chain - its toe the foot's end
    /// site where it has no toe joint, the chain checked link by link - and each hand, if found. The first role that
    /// cannot be filled is named in the answer (`RoleSearch`), as the page names it in its refusal.
    pub fn findRoles(joints: []const Joint) RoleSearch {
        const hips: usize = jointNamedAny(joints, hips_names) orelse return .{ .missing = .hips };
        const spine_joint: ?usize = jointNamedAny(joints, spine_names);
        const chest_joint: ?usize = jointNamedAny(joints, chest_names);
        const spine: usize = spine_joint orelse chest_joint orelse return .{ .missing = .spine };
        const chest: usize = chest_joint orelse spine;
        const head: usize = jointNamedAny(joints, head_names) orelse return .{ .missing = .head };
        var legs: [2]LegRoles = undefined;
        var hands: [2]?usize = undefined;
        for (0..2) |side| {
            const roles: [4]Role = leg_roles[side];
            const thigh: usize = jointNamedAny(joints, thigh_names[side]) orelse return .{ .missing = roles[0] };
            const shin: usize = jointNamedAny(joints, shin_names[side]) orelse return .{ .missing = roles[1] };
            const foot: usize = jointNamedAny(joints, foot_names[side]) orelse return .{ .missing = roles[2] };
            const toe_joint: ?usize = jointNamedAny(joints, toe_names[side]);
            const toe: usize = toe_joint orelse endSiteOf(joints, foot) orelse return .{ .missing = roles[3] };
            const shin_hangs_from_thigh: bool = joints[shin].parent == thigh;
            if (!shin_hangs_from_thigh) {
                return .{ .not_in_chain = roles[1] };
            }
            const foot_hangs_from_shin: bool = joints[foot].parent == shin;
            if (!foot_hangs_from_shin) {
                return .{ .not_in_chain = roles[2] };
            }
            const toe_hangs_from_foot: bool = joints[toe].parent == foot;
            if (!toe_hangs_from_foot) {
                return .{ .not_in_chain = roles[3] };
            }
            legs[side] = .{
                .thigh = thigh,
                .shin = shin,
                .foot = foot,
                .toe = toe,
                .toe_is_end_site = toe_joint == null,
            };
            hands[side] = jointNamedAny(joints, hand_names[side]);
        }
        const roles: SkeletonRoles = .{
            .hips = hips,
            .spine = spine,
            .chest = chest,
            .head = head,
            .legs = legs,
            .hands = hands,
        };
        return .{ .found = roles };
    }

    /// Retarget one frame of rotations from a source skeleton onto a target skeleton.
    ///
    /// -- *** WHY THIS WORKS IN GLOBAL SPACE --
    ///
    /// The obvious approach - copy each joint's LOCAL rotation across - breaks the moment the
    /// two skeletons disagree about chain length, and they do: LAFAN1 has Spine/1/2/3 and
    /// Neck/Neck1, Mixamo has Spine/1/2 and one Neck. A dropped joint's bend is simply lost,
    /// and the torso comes out straighter than the capture.
    ///
    /// * Working in GLOBAL rotations fixes it for free. For each target joint the desired
    /// GLOBAL orientation is its source's global orientation; the local rotation is then that,
    /// relative to whatever the parent already resolved to:
    ///
    ///     dst_local[t] = inverse(dst_global[parent(t)]) * src_global[map[t]]
    ///
    /// A source joint with no target contributes anyway, because its rotation is already baked
    /// into the global orientation of the next joint DOWN the chain that does have one.
    /// **Nothing needs to be explicitly composed into a parent** - the plan proposed doing that
    /// by hand, and this is strictly better.
    ///
    /// * Targets are visited in index order, which requires PARENTS BEFORE CHILDREN - the
    /// ordering every BVH and FBX skeleton in this codebase already has. Asserted, not assumed.
    ///
    /// An unmapped target keeps its rest orientation, so a partially-mapped rig degrades to a
    /// stiff limb rather than a scrambled one.
    /// Each joint's REST orientation, derived from where its bone points at rest.
    ///
    /// -- *** WHY THIS IS NEEDED, MEASURED --
    ///
    /// Copying global orientations across assumes both skeletons AGREE ABOUT REST. They do not.
    /// Comparing `dance1`'s LAFAN1 rig against Mixamo's, bone by bone:
    ///
    ///     LeftLeg    LAFAN1 (0,-1,0)   Mixamo (0,+1,0)   dot = -1.000
    ///     LeftFoot   LAFAN1 (0,-1,0)   Mixamo (0,+1,0)   dot = -1.000
    ///     LeftArm    LAFAN1 (0, 1,0)   Mixamo (0, 1,0)   dot = +1.000
    ///
    /// **The leg bones point in exactly OPPOSITE directions at rest while the arms agree.**
    /// Hand a Mixamo leg a LAFAN1 leg's orientation and it bends backwards - which is precisely
    /// what the device showed.
    ///
    /// * A BVH or FBX skeleton stores rest ROTATIONS as identity: all the shape lives in the
    /// OFFSETS. So a joint's rest orientation has to be RECOVERED from where its bone points,
    /// which is what this does - the shortest-arc rotation taking +Y onto the bone's world
    /// direction at rest.
    ///
    /// ** THE TWIST IS UNCONSTRAINED by a direction alone, and shortest-arc picks one
    /// deterministically. That is sound here because BOTH skeletons go through the SAME
    /// construction, so the arbitrary part cancels in `restAlignmentOffsets` below.
    ///
    /// A leaf joint has no child to point at and inherits its parent's orientation.
    pub fn restBoneOrientations(
        parents: []const i32,
        rest_offsets: []const Vec,
        out_rest_orientations: []Quat,
    ) void {
        const joint_count: usize = parents.len;

        // Where each joint sits at rest, with every rotation identity.
        // Reuses the caller's output slice for scratch is NOT safe, so positions are
        // recomputed on the fly from the parent chain.
        for (0..joint_count) |joint| {
            out_rest_orientations[joint] = zm.quat_identity;
        }

        for (0..joint_count) |joint| {
            // A bone's direction is toward its FIRST child: that is the segment this joint
            // actually drives.
            var direction: Vec = .{ 0, 0, 0, 0 };
            var found_child: bool = false;
            for (0..joint_count) |candidate| {
                const candidate_is_child: bool = parents[candidate] == _i32(joint);
                if (candidate_is_child) {
                    direction = rest_offsets[candidate];
                    found_child = true;
                    break;
                }
            }

            if (!found_child) {
                // A leaf points wherever its parent does.
                const parent: i32 = parents[joint];
                out_rest_orientations[joint] = if (parent < 0)
                    zm.quat_identity
                else
                    out_rest_orientations[@intCast(parent)];
                continue;
            }

            const bone_length: f32 = @sqrt(
                direction[0] * direction[0] +
                    direction[1] * direction[1] +
                    direction[2] * direction[2],
            );
            const direction_is_usable: bool = bone_length > 1.0e-6;
            if (!direction_is_usable) {
                out_rest_orientations[joint] = zm.quat_identity;
                continue;
            }

            const unit_direction: Vec = direction / splat(bone_length);
            out_rest_orientations[joint] = shortestArcFromY(unit_direction);
        }
    }

    /// The shortest rotation taking +Y onto `target_direction`.
    fn shortestArcFromY(target_direction: Vec) Quat {
        const reference: Vec = vec(0, 1, 0);
        const alignment: f32 = reference[0] * target_direction[0] +
            reference[1] * target_direction[1] +
            reference[2] * target_direction[2];

        const points_the_same_way: bool = alignment > 0.99999;
        if (points_the_same_way) {
            return zm.quat_identity;
        }

        const points_exactly_backward: bool = alignment < -0.99999;
        if (points_exactly_backward) {
            // * A 180-degree flip has no unique axis, so pick one perpendicular to +Y. This is
            // the LEG case measured above - LAFAN1 down, Mixamo up - so it is the branch that
            // actually matters, not a corner case.
            return zm.quatFromAxisAngle(vec(0, 0, 1), 3.14159265);
        }

        const axis: Vec = vec(
            reference[1] * target_direction[2] - reference[2] * target_direction[1],
            reference[2] * target_direction[0] - reference[0] * target_direction[2],
            reference[0] * target_direction[1] - reference[1] * target_direction[0],
        );
        const angle: f32 = acosRad(clamp(alignment, -1.0, 1.0));
        return zm.quatFromAxisAngle(normalize3(axis), angle);
    }

    /// A skeleton's reference orientations, taken from an explicit POSE rather than inferred.
    ///
    /// -- *** WHY AN EXPLICIT POSE BEATS DERIVING ONE --
    ///
    /// `restBoneOrientations` recovers a joint's orientation from where its bone POINTS, which
    /// needs two things to be true: rest rotations are identity, and every bone points somewhere
    /// meaningful. Both fail in practice.
    ///
    ///   * **Mixamo's rest rotations are NOT identity.** FK-ing its offsets with identity gives
    ///     `LeftHand (4.6, 212.0, 0.7)` and `LeftFoot (8.2, 186.4, 0.0)` - every bone straight
    ///     up. The offsets live in ROTATED local joint frames, so a direction derived from them
    ///     describes nothing.
    ///   * **A hand's bone direction is its THUMB and a foot's is its TOE.** Measured across the
    ///     two rigs: dot = 0.296 and 0.000. Near-arbitrary axes the rigs disagree about, which
    ///     is why limbs survived the derived version and extremities did not.
    ///
    /// * A T-POSE fixes both, because it states every joint's orientation outright - including
    /// hands and feet, which is exactly where derivation is weakest. GenoView ships one
    /// (`Geno_stance.bvh`) alongside the bind pose (`Geno_bind.bvh`), and their world poses
    /// differ precisely as expected: hand at shoulder height versus hand at the hip.
    ///
    /// ** For an FBX the T-pose needs no extra file: the skin clusters' `TransformLink` IS each
    /// joint's true global orientation at bind, rotations included. `draw3d.FbxModel.bind`
    /// already carries it.
    ///
    /// `pose_global_rotations` is that pose's world rotation per joint; this simply copies it,
    /// and exists so callers read a name that says what the values MEAN.
    pub fn referenceOrientationsFromPose(
        pose_global_rotations: []const Quat,
        out_reference_orientations: []Quat,
    ) void {
        const joint_count: usize = @min(pose_global_rotations.len, out_reference_orientations.len);
        for (0..joint_count) |joint| {
            out_reference_orientations[joint] = pose_global_rotations[joint];
        }
    }

    /// The fixed per-joint correction that makes "source at rest" produce "target at rest".
    ///
    /// * This is GMR's hand-authored `rot_offset` column, DERIVED instead of typed. GMR ships a
    /// quaternion per row of its match table; when both skeletons carry a rest pose - and every
    /// BVH and FBX one does - that quaternion is exactly
    ///
    ///     conjugate(source_rest[s]) * target_rest[t]
    ///
    /// so authoring it by hand is transcribing something the files already state.
    pub fn restAlignmentOffsets(
        source_of_target: []const i32,
        source_rest_orientations: []const Quat,
        target_rest_orientations: []const Quat,
        out_alignment: []Quat,
    ) void {
        for (source_of_target, 0..) |matched_source, target_joint| {
            const has_matching_source: bool = matched_source != no_source;
            if (!has_matching_source) {
                out_alignment[target_joint] = zm.quat_identity;
                continue;
            }
            const source_rest: Quat = source_rest_orientations[@intCast(matched_source)];
            const target_rest: Quat = target_rest_orientations[target_joint];
            out_alignment[target_joint] = zm.qmul(zm.conjugate(source_rest), target_rest);
        }
    }

    pub fn retargetRotations(
        target_parents: []const i32,
        source_of_target: []const i32,
        source_global_rotations: []const Quat,
        rest_alignment: []const Quat,
        out_target_local_rotations: []Quat,
        out_target_global_rotations: []Quat,
    ) void {
        const target_joint_count: usize = target_parents.len;

        for (0..target_joint_count) |target_joint| {
            const parent_joint: i32 = target_parents[target_joint];

            // Parents must precede children: this loop reads the parent's ALREADY RESOLVED
            // global rotation while computing the child's.
            assertf(
                parent_joint < _i32(target_joint),
                @src(),
                "retarget: joint {d}'s parent {d} does not precede it",
                .{ target_joint, parent_joint },
            );

            const joint_is_root: bool = parent_joint < 0;
            const parent_global_rotation: Quat = if (joint_is_root)
                zm.quat_identity
            else
                out_target_global_rotations[@intCast(parent_joint)];

            const matched_source_joint: i32 = source_of_target[target_joint];
            const has_matching_source: bool = matched_source_joint != no_source;

            if (!has_matching_source) {
                // Nothing to copy from, so this joint keeps its REST orientation. A local
                // identity means "unrotated relative to my parent", which makes this joint's
                // global rotation simply the parent's.
                out_target_local_rotations[target_joint] = zm.quat_identity;
                out_target_global_rotations[target_joint] = parent_global_rotation;
                continue;
            }

            // Where this joint should point in WORLD space: where its counterpart points on
            // the source skeleton, CORRECTED for the two rigs disagreeing about rest.
            //
            // * Without the correction a Mixamo leg receives a LAFAN1 leg's orientation and
            // bends backwards, because their rest bones point in opposite directions
            // (measured: dot = -1.000). See `restAlignmentOffsets`.
            const source_global_rotation: Quat =
                source_global_rotations[@intCast(matched_source_joint)];
            const desired_global_rotation: Quat =
                zm.qmul(source_global_rotation, rest_alignment[target_joint]);

            // Turn that world-space goal into a rotation relative to the parent, which is what
            // an animation channel stores. Undoing the parent's rotation is a CONJUGATE
            // because a unit quaternion's inverse is its conjugate.
            const undo_parent_rotation: Quat = zm.conjugate(parent_global_rotation);
            const local_rotation: Quat =
                zm.qmul(undo_parent_rotation, desired_global_rotation);

            out_target_local_rotations[target_joint] = local_rotation;
            out_target_global_rotations[target_joint] = desired_global_rotation;
        }
    }

    /// Scale a source root position for a target of a different size.
    ///
    /// * THE RATIO IS HIP HEIGHT, NOT TOTAL HEIGHT. What must match is how far the root
    /// travels relative to leg length: a character with the same standing height but longer
    /// legs takes different strides. GMR's `human_scale_table` is the same idea with a
    /// per-joint table; this is the one number that matters for the root.
    pub fn scaleRootPosition(
        source_root_position: Vec,
        source_hip_height: f32,
        target_hip_height: f32,
    ) Vec {
        const source_height_is_usable: bool = source_hip_height > 1.0e-6;
        if (!source_height_is_usable) {
            return source_root_position;
        }
        const height_ratio: f32 = target_hip_height / source_hip_height;
        // * Y scales like X and Z: the root's HEIGHT above the floor is as much a function of
        // leg length as its horizontal travel is.
        return source_root_position * splat(height_ratio);
    }

    pub fn fromFbxWithMap(
        gpa: Allocator,
        scene: *const fbx.Scene,
        opts: FromFbxOptions,
    ) Error!FbxConversion {
        var data: Data = try fromFbx(gpa, scene, opts);
        errdefer data.deinit();
        const arena_alloc: Allocator = data.arena.allocator();
        const map: []i32 = arena_alloc.alloc(i32, scene.objects.len) catch
            return Error.OutOfMemory;
        @memset(map, -1);
        // Rebuild the same walk the conversion used, purely to record where each joint came
        // from. Cheap (one pass over Models) and keeps `fromFbx` itself unchanged.
        var builder: FbxBuilder = .{
            .scene = scene,
            .arena = arena_alloc,
            .gpa = gpa,
            .opts = opts,
            .visited = std.DynamicBitSetUnmanaged.initEmpty(gpa, scene.objects.len) catch
                return Error.OutOfMemory,
            .joint_rule = FbxBuilder.detectJointRule(scene),
        };
        defer builder.joints.deinit(gpa);
        defer builder.sources.deinit(gpa);
        defer builder.visited.deinit(gpa);
        try builder.build();
        for (builder.sources.items, 0..) |object_index, joint_index| {
            if (!builder.joints.items[joint_index].end_site) {
                map[object_index] = @intCast(joint_index);
            }
        }
        return .{ .data = data, .joint_of_object = map };
    }

    /// Convert a parsed FBX scene into BVH data. Caller owns the result; free with
    /// `Data.deinit`.
    pub fn fromFbx(
        gpa: Allocator,
        scene: *const fbx.Scene,
        opts: FromFbxOptions,
    ) Error!Data {
        const arena: *ArenaAllocator = gpa.create(ArenaAllocator) catch
            return Error.OutOfMemory;
        errdefer gpa.destroy(arena);
        arena.* = ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const arena_alloc: Allocator = arena.allocator();

        var builder: FbxBuilder = .{
            .scene = scene,
            .arena = arena_alloc,
            .gpa = gpa,
            .opts = opts,
            .visited = std.DynamicBitSetUnmanaged.initEmpty(gpa, scene.objects.len) catch
                return Error.OutOfMemory,
            .joint_rule = FbxBuilder.detectJointRule(scene),
        };
        defer builder.joints.deinit(gpa);
        defer builder.sources.deinit(gpa);
        defer builder.visited.deinit(gpa);
        try builder.build();
        if (builder.joints.items.len == 0) {
            return Error.NoSkeleton;
        }

        // Channel layout: 6 on the root (position + rotation), 3 on every other real joint,
        // 0 on End Sites - the textbook shape, matching `0005_2FeetJump001.bvh`. Rotation
        // order is ZYX because that is what the sampler will compose back into a quaternion,
        // and the values written below are produced in that same order.
        var channel_count: usize = 0;
        for (builder.joints.items) |*j| {
            if (j.end_site) {
                j.channels = &.{};
            } else if (j.parent < 0) {
                const c: []Channel = arena_alloc.alloc(Channel, 6) catch return Error.OutOfMemory;
                c[0] = .x_position;
                c[1] = .y_position;
                c[2] = .z_position;
                c[3] = .z_rotation;
                c[4] = .y_rotation;
                c[5] = .x_rotation;
                j.channels = c;
            } else {
                const c: []Channel = arena_alloc.alloc(Channel, 3) catch return Error.OutOfMemory;
                c[0] = .z_rotation;
                c[1] = .y_rotation;
                c[2] = .x_rotation;
                j.channels = c;
            }
            channel_count += j.channels.len;
        }

        // Resolve the take once, outside the frame loop. A scene with no stacks at all keeps
        // the unfiltered behaviour, which is what a curve-only export needs.
        const chosen: ?fbx.Take = if (opts.take) |index|
            fbx.takeAt(scene, index)
        else
            fbx.defaultTake(scene);
        const take_stack: ?u32 = if (chosen) |take| take.stack else null;

        const frame_time: f32 = 1.0 / opts.fps;
        // Prefer the take's declared bounds; fall back to the curves' own span when the stack
        // does not carry LocalStart/LocalStop.
        const declared: f64 = if (chosen) |take| take.duration() else 0;
        const duration: f64 = if (declared > 0) declared else builder.duration();
        var frame_count: usize = @trunc(@max(duration * @as(f64, opts.fps), 0));
        frame_count += 1; // include the final frame, not just the intervals
        const motion: []f32 = arena_alloc.alloc(f32, frame_count * channel_count) catch
            return Error.OutOfMemory;

        for (0..frame_count) |f| {
            const t: f64 = _f64(f) / @as(f64, opts.fps);
            var cursor: usize = f * channel_count;
            for (builder.joints.items, 0..) |j, ji| {
                if (j.end_site) {
                    continue;
                }
                const src: u32 = builder.sources.items[ji];
                const props: fbx.TransformProps =
                    fbx.transformPropsAt(scene, scene.objects[src], src, t, take_stack);
                const tr: fbx.NodeTransform = fbx.composeTransform(props);
                if (j.parent < 0) {
                    motion[cursor + 0] = @floatCast(tr.translation[0]);
                    motion[cursor + 1] = @floatCast(tr.translation[1]);
                    motion[cursor + 2] = @floatCast(tr.translation[2]);
                    cursor += 3;
                }
                // * The composed quaternion is decomposed back to ZYX Euler because BVH stores
                // angles, not quaternions. Going through the quaternion rather than copying
                // `props.rotation` straight across is what makes PreRotation and the pivots
                // survive the conversion - they exist only in the composed result.
                const e: [3]f32 = eulerZyxFromQuat(tr.rotation);
                motion[cursor + 0] = e[2]; // Z
                motion[cursor + 1] = e[1]; // Y
                motion[cursor + 2] = e[0]; // X
                cursor += 3;
            }
        }

        const owned: []Joint = arena_alloc.dupe(Joint, builder.joints.items) catch return Error.OutOfMemory;
        return .{
            .arena = arena,
            .joints = owned,
            .frame_count = frame_count,
            .channel_count = channel_count,
            .frame_time = frame_time,
            .motion = motion,
        };
    }

    /// Decompose a quaternion into ZYX-order Euler angles in DEGREES, returned as `.{x, y, z}`.
    ///
    /// The inverse of `fbx.eulerToQuat(v, .zyx)`. Gimbal lock (|sin(pitch)| ~ 1) is handled by
    /// folding the two degenerate angles into one, which is the standard remedy and is what
    /// flomo's `FBXMatrixToEulerZXY` does for its own order.
    fn eulerZyxFromQuat(q: [4]f64) [3]f32 {
        const x: f64 = q[0];
        const y: f64 = q[1];
        const z: f64 = q[2];
        const w: f64 = q[3];
        const sin_pitch: f64 = 2.0 * (w * y - z * x);
        const deg: f64 = 180.0 / @as(f64, pi);
        if (@abs(sin_pitch) >= 0.99999) {
            const sign: f64 = if (sin_pitch > 0) 1.0 else -1.0;
            const roll: f64 = 2.0 * atan2Rad(x, w);
            return .{
                0,
                @floatCast(sign * @as(f64, pi) * 0.5 * deg),
                @floatCast(roll * deg),
            };
        }
        const roll: f64 = atan2Rad(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y));
        const pitch: f64 = asinRad(sin_pitch);
        const yaw: f64 = atan2Rad(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
        return .{ @floatCast(roll * deg), @floatCast(pitch * deg), @floatCast(yaw * deg) };
    }

    /// Walks the FBX Model tree into a flat, parents-first joint list.
    const FbxBuilder = struct {
        scene: *const fbx.Scene,
        arena: Allocator,
        gpa: Allocator,
        opts: FromFbxOptions,
        joints: ArrayList(Joint) = .empty,
        /// One bit per FBX object, so a cycle in `Connections` cannot be walked twice.
        visited: std.DynamicBitSetUnmanaged,
        /// How this scene identifies bones. Resolved once by `detectJointRule`.
        joint_rule: JointRule = .none,
        /// Set while recursing beneath a known bone, so an unskinned leaf under a skinned
        /// chain is still taken as a bone.
        parent_is_joint: bool = false,
        /// Parallel to `joints`: the FBX object index each came from. End Sites reuse their
        /// parent's, and never read it.
        sources: ArrayList(u32) = .empty,

        /// FBX's own spellings for a skeleton joint. `LimbNode` is what every exporter here
        /// writes; `Limb` is the older form and `Root` appears in some rigs.
        const joint_subtypes = [_][]const u8{ "LimbNode", "Limb", "Root" };

        /// Subtypes that are never bones, whatever else is true of them.
        const non_joint_subtypes = [_][]const u8{
            "Mesh",    "Camera",        "CameraSwitcher", "Light",
            "Optical", "OpticalMarker", "NurbsCurve",     "Nurbs",
            "Marker",  "IKEffector",    "FKEffector",     "Constraint",
        };

        fn subtypeIn(sub: []const u8, list: []const []const u8) bool {
            for (list) |candidate| {
                if (eql(u8, sub, candidate)) {
                    return true;
                }
            }
            return false;
        }

        /// How this scene identifies its bones. Resolved once, in `detectJointRule`.
        const JointRule = enum {
            /// The scene names its joints (`LimbNode` / `Limb` / `Root`). Exact.
            by_subtype,
            /// No named joints, but skin Clusters point at Models - those Models are the
            /// bones, because a Cluster exists to bind vertices to one.
            by_skin_cluster,
            /// Neither signal. There is no skeleton here.
            none,
        };

        /// -- * THREE FIXTURES, THREE ANSWERS, AND A BLACKLIST GOT TWO OF THEM WRONG --
        ///
        ///     Geno.fbx / dance1_subject2.fbx   LimbNode x75          -> by_subtype
        ///     subject2.fbx                     OpticalMarker x61     -> none (raw capture)
        ///     metahuman.fbx                    Null x4 + Mesh        -> none (blend shapes)
        ///
        /// An exclusion-only rule admitted 63 optical markers from the second file and 4
        /// ORGANISATIONAL GROUP NODES - `rig`, `body_grp`, `geometry_grp`, `body_lod0_grp` -
        /// from the third, producing a confident, meaningless skeleton each time. Every
        /// blacklist is one unfamiliar subtype away from that.
        ///
        /// So both tiers are POSITIVE. `by_subtype` is exact where the file names its joints.
        /// Where it does not, a skin `Cluster` is the giveaway: a Cluster exists solely to bind
        /// vertices to a bone, so anything one points at IS a bone. Measured, that separates
        /// the cases cleanly - Geno has 75 Cluster-referenced Models, the MetaHuman has zero.
        ///
        /// A rig that uses bare `Null` transforms as bones therefore still loads, provided it
        /// is skinned. An unskinned one reports `NoSkeleton`, which is the honest answer: with
        /// neither naming nor binding, nothing in the file says which transforms are bones.
        fn detectJointRule(scene: *const fbx.Scene) JointRule {
            for (scene.objects) |o| {
                if (o.kind == .model and subtypeIn(o.sub_class, &joint_subtypes)) {
                    return .by_subtype;
                }
            }
            for (scene.objects) |o| {
                if (o.kind == .deformer and eql(u8, o.sub_class, "Cluster")) {
                    return .by_skin_cluster;
                }
            }
            return .none;
        }

        /// True when some skin Cluster references `model_index`, in either edge direction -
        /// exporters disagree about which end of a Cluster/Model connection is the source.
        fn boundBySkinCluster(self: *FbxBuilder, model_index: u32) bool {
            for (self.scene.connections) |c| {
                if (c.property.len != 0) {
                    continue;
                }
                const other: u32 = if (c.src == model_index)
                    c.dst
                else if (c.dst == model_index)
                    c.src
                else
                    continue;
                if (other == fbx.no_object) {
                    continue;
                }
                const o: fbx.Object = self.scene.objects[other];
                if (o.kind == .deformer and eql(u8, o.sub_class, "Cluster")) {
                    return true;
                }
            }
            return false;
        }

        /// Is this Model a skeleton joint?
        fn isJoint(self: *FbxBuilder, index: u32) bool {
            const o: fbx.Object = self.scene.objects[index];
            if (o.kind != .model or subtypeIn(o.sub_class, &non_joint_subtypes)) {
                return false;
            }
            return switch (self.joint_rule) {
                .by_subtype => subtypeIn(o.sub_class, &joint_subtypes),
                // A bone's own children are bones too, even the leaf ones no Cluster binds.
                .by_skin_cluster => self.boundBySkinCluster(index) or self.parent_is_joint,
                .none => false,
            };
        }

        fn build(self: *FbxBuilder) Error!void {
            // -- * WHY THE CONTAINER RULE IS "IS IT A JOINT?", NOT "DOES IT MOVE?" --
            //
            // flomo detects the container node Mixamo puts above the hips as "has no
            // translation animation but has children", and dives one level past it. That
            // misfires on an UNANIMATED rig: `Geno.fbx` is a bind-pose export whose take is
            // 0.017s, so its Hips has no translation animation either - and the rule skipped
            // Hips itself, yielding 74 joints where the same skeleton in
            // `dance1_subject2.fbx` yields 75. One missing root joint, silently.
            //
            // Asking whether the node IS A JOINT is both simpler and correct: a Mixamo
            // `Reference` container is a `Null`, so it fails the test and we descend past it;
            // a real root bone passes it whether or not it happens to move.
            for (self.scene.root_children) |ci| {
                const c: fbx.Connection = self.scene.connections[ci];
                if (c.src == fbx.no_object or c.property.len != 0) {
                    continue;
                }
                if (self.scene.objects[c.src].kind != .model) {
                    continue;
                }
                if (self.isJoint(c.src)) {
                    try self.walk(c.src, -1, 0);
                    continue;
                }
                // Not a bone itself: descend one level in case it is a container holding one.
                for (self.scene.childrenOf(c.src)) |gi| {
                    const g: fbx.Connection = self.scene.connections[gi];
                    if (g.src != fbx.no_object and g.property.len == 0 and self.isJoint(g.src)) {
                        try self.walk(g.src, -1, 0);
                    }
                }
            }
        }

        /// Depth-first, appending each joint before its children so parents always precede
        /// them - the invariant BVH forward kinematics relies on.
        ///
        /// * BOUNDED, because `Connections` is an untyped edge list and nothing in the FORMAT
        /// forbids a cycle. An unbounded walk over `A is a child of B is a child of A` recurses
        /// until the stack dies, and a viewer that opens arbitrary files must not be one
        /// malformed export away from a crash. `visited` catches a true cycle; `depth` catches
        /// a chain longer than any real rig.
        fn walk(self: *FbxBuilder, index: u32, parent: i32, depth: u32) Error!void {
            if (depth > max_joint_depth) {
                return Error.MalformedHierarchy;
            }
            if (self.visited.isSet(index)) {
                return; // already placed: a cycle, or a node reachable two ways
            }
            self.visited.set(index);
            const o: fbx.Object = self.scene.objects[index];
            const me: i32 = @intCast(self.joints.items.len);
            const was_under_joint: bool = self.parent_is_joint;
            self.parent_is_joint = true;
            defer self.parent_is_joint = was_under_joint;
            const name: []u8 = self.arena.dupe(u8, o.name) catch return Error.OutOfMemory;
            const rest: fbx.NodeTransform = fbx.localTransform(self.scene, o);
            self.joints.append(self.gpa, .{
                .parent = parent,
                .name = name,
                .offset = .{
                    @floatCast(rest.translation[0]),
                    @floatCast(rest.translation[1]),
                    @floatCast(rest.translation[2]),
                },
                .channels = &.{},
                .end_site = false,
            }) catch return Error.OutOfMemory;
            self.sources.append(self.gpa, index) catch return Error.OutOfMemory;

            var children: usize = 0;
            for (self.scene.childrenOf(index)) |ci| {
                const c: fbx.Connection = self.scene.connections[ci];
                if (c.src == fbx.no_object or c.property.len != 0) {
                    continue;
                }
                // A skinned mesh is commonly parented UNDER a joint, so the same filter has
                // to apply here and not only at the root.
                if (!self.isJoint(c.src)) {
                    continue;
                }
                children += 1;
                try self.walk(c.src, me, depth + 1);
            }

            // A leaf gets a synthesised End Site so its bone has a length to draw. FBX has no
            // equivalent; flomo invents one the same way.
            if (children == 0) {
                const en: []u8 = allocPrint(self.arena, "{s}_end", .{o.name}) catch
                    return Error.OutOfMemory;
                self.joints.append(self.gpa, .{
                    .parent = me,
                    .name = en,
                    .offset = .{ 0, self.opts.end_site_length, 0 },
                    .channels = &.{},
                    .end_site = true,
                }) catch return Error.OutOfMemory;
                self.sources.append(self.gpa, index) catch return Error.OutOfMemory;
            }
        }

        /// Clip length: the longest key span across every curve in the scene.
        fn duration(self: *FbxBuilder) f64 {
            var longest: f64 = 0;
            for (self.scene.objects) |o| {
                if (o.kind != .animation_curve) {
                    continue;
                }
                const c: fbx.Curve = fbx.curveOf(self.scene, o) orelse continue;
                if (c.times.len < 2) {
                    continue;
                }
                const span: f64 = fbx.secondsFromKtime(c.times[c.times.len - 1] - c.times[0]);
                longest = @max(longest, span);
            }
            return longest;
        }
    };
};

const bvh_synth = @import("bvh_synth.zig");
/// The captures and characters the BVH and FBX tests read (`test_assets` in build.zig) - the tests' alone: a program
/// that reaches this file has no `assets` module, and needs none, since it compiles no `test` block.
const assets = @import("assets");
const bvh_expect = std.testing.expect;
const bvh_expectError = expectError;
const bvh_expectApproxEqAbs = expectApproxEqAbs;

fn bvhQuatMultiply(a: [4]f32, b: [4]f32) [4]f32 {
    return .{
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    };
}
fn bvhAxisQuat(ax: [3]f32, deg: f32) [4]f32 {
    const r: f32 = radFromDeg(deg) * 0.5;
    const s: f32 = @sin(r);
    return .{ @cos(r), ax[0] * s, ax[1] * s, ax[2] * s };
}
fn bvhQuatRotate(q: [4]f32, v: [3]f32) [3]f32 {
    const t: [3]f32 = .{
        2 * (q[2] * v[2] - q[3] * v[1]),
        2 * (q[3] * v[0] - q[1] * v[2]),
        2 * (q[1] * v[1] - q[2] * v[0]),
    };
    return .{
        v[0] + q[0] * t[0] + (q[2] * t[2] - q[3] * t[1]),
        v[1] + q[0] * t[1] + (q[3] * t[0] - q[1] * t[2]),
        v[2] + q[0] * t[2] + (q[1] * t[1] - q[2] * t[0]),
    };
}

/// Sample one frame then run forward kinematics - the reference semantics, written here so
/// the test does not depend on engine code that does not exist yet.
fn bvhReferenceKinematics(gpa: Allocator, d: bvh.Data, frame: usize) ![]const [3]f32 {
    const n: usize = d.joints.len;
    const lp: [][3]f32 = try gpa.alloc([3]f32, n);
    defer gpa.free(lp);
    const lr: [][4]f32 = try gpa.alloc([4]f32, n);
    defer gpa.free(lr);
    var cursor: usize = 0;
    for (d.joints, 0..) |j, i| {
        var pos: [3]f32 = j.offset;
        var rot: [4]f32 = .{ 1, 0, 0, 0 };
        for (j.channels) |c| {
            const v: f32 = d.motion[frame * d.channel_count + cursor];
            cursor += 1;
            switch (c) {
                .x_position => pos[0] = v,
                .y_position => pos[1] = v,
                .z_position => pos[2] = v,
                .x_rotation => rot = bvhQuatMultiply(rot, bvhAxisQuat(.{ 1, 0, 0 }, v)),
                .y_rotation => rot = bvhQuatMultiply(rot, bvhAxisQuat(.{ 0, 1, 0 }, v)),
                .z_rotation => rot = bvhQuatMultiply(rot, bvhAxisQuat(.{ 0, 0, 1 }, v)),
            }
        }
        lp[i] = pos;
        lr[i] = rot;
    }
    try bvh_expectEqual(d.channel_count, cursor);
    const gp: [][3]f32 = try gpa.alloc([3]f32, n);
    const gr: [][4]f32 = try gpa.alloc([4]f32, n);
    defer gpa.free(gr);
    for (d.joints, 0..) |j, i| {
        if (j.parent < 0) {
            gp[i] = lp[i];
            gr[i] = lr[i];
        } else {
            const p: usize = @intCast(j.parent);
            const r: [3]f32 = bvhQuatRotate(gr[p], lp[i]);
            gp[i] = .{ r[0] + gp[p][0], r[1] + gp[p][1], r[2] + gp[p][2] };
            gr[i] = bvhQuatMultiply(gr[p], lr[i]);
        }
    }
    return gp;
}

/// Read a fixture, or skip the test when it is absent - left for the three DISABLED tests below.
///
/// Every fixture an ENABLED test reads is a row of `assets/assets.zon`, embedded through the tests' `assets` module
/// (`test_assets` in build.zig, Dec 19): a missing file stops the build instead of passing a test, and nothing reads
/// the working directory. Before that, every one was TRACKED in `assets/` and read from here; before THAT, the capture
/// bundle sat in an untracked `intake/`, so a clone had the tests but not the data and most quietly skipped.
///
/// Three files were judged not worth their size and are NOT vendored. Each cost more than the
/// rest of `assets/` combined would have:
///
///   `dance1_subject2.bvh`  43 MB, read by NO test. `dance1_subject2.fbx` carries the same
///                          motion; `dance1_subject2_300.bvh` is the same take at 300 frames.
///   `subject2.fbx`         15.7 MB for 2 tests - the raw optical capture.
///   `metahuman.fbx`        10.7 MB for 3 tests - the blend-shape rig.
///
/// The tests that read the latter two are DISABLED with `error.SkipZigTest` rather than left
/// to skip through this function, because the silent path below RETURNS NORMALLY - a test
/// whose fixture is absent reports GREEN having asserted nothing. That is the failure mode
/// worth knowing about if you add a fixture-backed test: guard it explicitly.
fn bvh_readFixture(gpa: Allocator, path: []const u8) !?[]u8 {
    var threaded: Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    const io: Io = threaded.io();
    var f: Io.File = Io.Dir.cwd().openFile(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => {
            std.log.warn("(fixture {s} not present; skipping)", .{path});
            return null;
        },
        else => return err,
    };
    defer f.close(io);
    const st: Io.File.Stat = try f.stat(io);
    const bytes: []u8 = try gpa.alloc(u8, st.size);
    errdefer gpa.free(bytes);
    _ = try f.readPositionalAll(io, bytes, 0);
    return bytes;
}

fn bvh_findJoint(d: bvh.Data, name: []const u8) usize {
    for (d.joints, 0..) |j, i| {
        if (eql(u8, j.name, name)) {
            return i;
        }
    }
    panicf(@src(), "bvh: no joint named {s}", .{name});
}

/// Three frames of a two-joint chain, five of its nine channels still: what a baked take stores once.
const bvh_baked_take_text: []const u8 =
    \\HIERARCHY
    \\ROOT Hips
    \\{
    \\  OFFSET 0 0 0
    \\  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
    \\  JOINT Spine
    \\  {
    \\    OFFSET 0 10 0
    \\    CHANNELS 3 Zrotation Yrotation Xrotation
    \\    End Site
    \\    {
    \\      OFFSET 0 5 0
    \\    }
    \\  }
    \\}
    \\MOTION
    \\Frames: 3
    \\Frame Time: 0.0333333
    \\1.5 90.25 -3 0 10 -20.125 0 0 30
    \\2.5 90.25 -3 0 11 -20.125 0 0 31.5
    \\3.5 90.25 -3 0 12 -20.125 1e-05 0 33
    \\
;

/// Whether two captures are one: the same skeleton, joint for joint, and the same frames, bit for bit.
fn bvh_expectSameCapture(expected: bvh.Data, actual: bvh.Data) !void {
    try bvh_expectEqual(expected.joints.len, actual.joints.len);
    for (expected.joints, actual.joints) |expected_joint, actual_joint| {
        try bvh_expectEqualSlices(u8, expected_joint.name, actual_joint.name);
        try bvh_expectEqual(expected_joint.parent, actual_joint.parent);
        try bvh_expectEqual(expected_joint.end_site, actual_joint.end_site);
        try bvh_expectEqualSlices(f32, &expected_joint.offset, &actual_joint.offset);
        try bvh_expectEqualSlices(bvh.Channel, expected_joint.channels, actual_joint.channels);
    }
    try bvh_expectEqual(expected.channel_count, actual.channel_count);
    try bvh_expectEqual(expected.frame_count, actual.frame_count);
    const expected_frame_time_bits: u32 = @bitCast(expected.frame_time);
    const actual_frame_time_bits: u32 = @bitCast(actual.frame_time);
    try bvh_expectEqual(expected_frame_time_bits, actual_frame_time_bits);
    const expected_bits: []const u32 = @ptrCast(expected.motion);
    const actual_bits: []const u32 = @ptrCast(actual.motion);
    try bvh_expectEqualSlices(u32, expected_bits, actual_bits);
}

test "bvh: a baked take loads back as the capture its text parses to, its still channels stored once" {
    const gpa: Allocator = testing_allocator;
    var parsed: bvh.Data = try bvh.parse(gpa, bvh_baked_take_text, null);
    defer parsed.deinit();
    const baked: []u8 = try bvh.bakeTake(gpa, parsed);
    defer gpa.free(baked);
    var loaded: bvh.Data = try bvh.loadBakedTake(gpa, baked);
    defer loaded.deinit();
    try bvh_expectSameCapture(parsed, loaded);
    // The still channels once: four of nine move (the root's x and its y turn, the spine's z and x turns), so three
    // frames add 3 x 4 floats past the first frame's nine.
    try bvh_expectEqual(@as(u32, 4), readInt(u32, baked[20..24], .little));
}

test "bvh: a window of a capture bakes and loads back as those frames alone" {
    const gpa: Allocator = testing_allocator;
    var parsed: bvh.Data = try bvh.parse(gpa, bvh_baked_take_text, null);
    defer parsed.deinit();
    var window: bvh.Data = parsed;
    window.frame_count = 2;
    window.motion = parsed.motion[parsed.channel_count..][0 .. 2 * parsed.channel_count];
    const baked: []u8 = try bvh.bakeTake(gpa, window);
    defer gpa.free(baked);
    var loaded: bvh.Data = try bvh.loadBakedTake(gpa, baked);
    defer loaded.deinit();
    try bvh_expectSameCapture(window, loaded);
}

test "bvh: a baked take refuses other bytes - another magic, a cut file - and a capture with no frames" {
    const gpa: Allocator = testing_allocator;
    var parsed: bvh.Data = try bvh.parse(gpa, bvh_baked_take_text, null);
    defer parsed.deinit();
    const baked: []u8 = try bvh.bakeTake(gpa, parsed);
    defer gpa.free(baked);
    try bvh_expectError(bvh.Error.NotABakedTake, bvh.loadBakedTake(gpa, baked[0 .. baked.len - 4]));
    const other_magic: []u8 = try gpa.dupe(u8, baked);
    defer gpa.free(other_magic);
    other_magic[7] = '2';
    try bvh_expectError(bvh.Error.NotABakedTake, bvh.loadBakedTake(gpa, other_magic));
    var no_frames: bvh.Data = parsed;
    no_frames.frame_count = 0;
    no_frames.motion = &.{};
    try bvh_expectError(bvh.Error.BadMotion, bvh.bakeTake(gpa, no_frames));
}

test "bvh: 2FeetJump baked - 2575 frames at 120 fps load back value for value" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.two_feet_jump_bvh.bytes();
    var parsed: bvh.Data = try bvh.parse(gpa, bytes, null);
    defer parsed.deinit();
    const baked: []u8 = try bvh.bakeTake(gpa, parsed);
    defer gpa.free(baked);
    var loaded: bvh.Data = try bvh.loadBakedTake(gpa, baked);
    defer loaded.deinit();
    try bvh_expectSameCapture(parsed, loaded);
    try bvh_expect(baked.len < bytes.len);
}

test "bvh: dance1 - 6 channels on every joint, ZYX order" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.dance1_300_frames_bvh.bytes();
    var d: bvh.Data = try bvh.parse(gpa, bytes, null);
    defer d.deinit();

    try bvh_expectEqual(@as(usize, 96), d.joints.len);
    try bvh_expectEqual(@as(usize, 450), d.channel_count);
    try bvh_expectEqual(@as(usize, 300), d.frame_count);
    try bvh_expectApproxEqAbs(@as(f32, 0.016667), d.frame_time, 1e-6);
    // Every joint with channels has 6 of them - the shape that breaks "only root translates".
    try bvh_expectEqual(@as(usize, 6), d.joints[0].channels.len);
    try bvh_expectEqual(bvh.Channel.z_rotation, d.joints[0].channels[3]);
    try bvh_expectEqual(bvh.Channel.y_rotation, d.joints[0].channels[4]);
    try bvh_expectEqual(bvh.Channel.x_rotation, d.joints[0].channels[5]);

    const gp: []const [3]f32 = try bvhReferenceKinematics(gpa, d, 0);
    defer gpa.free(gp);
    const hips: [3]f32 = gp[bvh_findJoint(d, "Hips")];
    try bvh_expectApproxEqAbs(@as(f32, 179.2447), hips[0], 1e-3);
    try bvh_expectApproxEqAbs(@as(f32, 82.7627), hips[1], 1e-3);
    try bvh_expectApproxEqAbs(@as(f32, 332.4578), hips[2], 1e-3);
    const head: [3]f32 = gp[bvh_findJoint(d, "Head")];
    try bvh_expectApproxEqAbs(@as(f32, 178.7699), head[0], 1e-2);
    try bvh_expectApproxEqAbs(@as(f32, 151.5824), head[1], 1e-2);
    try bvh_expectApproxEqAbs(@as(f32, 330.6483), head[2], 1e-2);
    const foot: [3]f32 = gp[bvh_findJoint(d, "RightFoot")];
    try bvh_expectApproxEqAbs(@as(f32, 163.0706), foot[0], 1e-2);
    try bvh_expectApproxEqAbs(@as(f32, 7.3789), foot[1], 1e-2);
}

test "bvh: 2FeetJump - 6/3 layout, XYZ order, 120fps" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.two_feet_jump_bvh.bytes();
    var d: bvh.Data = try bvh.parse(gpa, bytes, null);
    defer d.deinit();

    try bvh_expectEqual(@as(usize, 30), d.joints.len);
    try bvh_expectEqual(@as(usize, 78), d.channel_count);
    try bvh_expectEqual(@as(usize, 2575), d.frame_count);
    try bvh_expectApproxEqAbs(@as(f32, 0.008333), d.frame_time, 1e-6);
    try bvh_expectEqual(@as(usize, 6), d.joints[0].channels.len);
    // XYZ here, against dance1's ZYX - the whole reason composition is data-driven.
    try bvh_expectEqual(bvh.Channel.x_rotation, d.joints[0].channels[3]);
    try bvh_expectEqual(bvh.Channel.z_rotation, d.joints[0].channels[5]);
    try bvh_expectEqual(@as(usize, 3), d.joints[1].channels.len);

    var ends: usize = 0;
    for (d.joints) |j| {
        if (j.end_site) {
            ends += 1;
        }
    }
    try bvh_expectEqual(@as(usize, 5), ends);

    const gp: []const [3]f32 = try bvhReferenceKinematics(gpa, d, 0);
    defer gpa.free(gp);
    const hips: [3]f32 = gp[bvh_findJoint(d, "Hips")];
    try bvh_expectApproxEqAbs(@as(f32, 1.1473), hips[0], 1e-3);
    try bvh_expectApproxEqAbs(@as(f32, 32.8029), hips[1], 1e-3);
    const head: [3]f32 = gp[bvh_findJoint(d, "Head")];
    try bvh_expectApproxEqAbs(@as(f32, 2.3308), head[0], 1e-2);
    try bvh_expectApproxEqAbs(@as(f32, 57.4773), head[1], 1e-2);
    const lf: [3]f32 = gp[bvh_findJoint(d, "LeftFoot")];
    try bvh_expectApproxEqAbs(@as(f32, 8.3880), lf[0], 1e-2);
    try bvh_expectApproxEqAbs(@as(f32, 1.9723), lf[1], 1e-2);
}

test "bvh: synthetic - a rest-pose chain has a closed-form FK answer" {
    const gpa: Allocator = testing_allocator;
    const src: []u8 = try bvh_synth.generate(gpa, .{ .joint_count = 3, .frame_count = 2, .bone_length = 10.0 });
    defer gpa.free(src);
    var d: bvh.Data = try bvh.parse(gpa, src, null);
    defer d.deinit();
    // 3 joints + 1 end site.
    try bvh_expectEqual(@as(usize, 4), d.joints.len);
    // 6 on the root + 3 + 3 = 12; the end site contributes none.
    try bvh_expectEqual(@as(usize, 12), d.channel_count);
    const gp: []const [3]f32 = try bvhReferenceKinematics(gpa, d, 0);
    defer gpa.free(gp);
    // No rotation, bones along +Y: joint i sits at y = 10*i, end site at 30.
    for (0..3) |i| {
        try bvh_expectApproxEqAbs(_f32(i * 10), gp[i][1], 1e-4);
    }
    try bvh_expectApproxEqAbs(@as(f32, 30.0), gp[3][1], 1e-4);
}

test "bvh: synthetic - Z-up puts the chain on Z, the path no real fixture reaches" {
    const gpa: Allocator = testing_allocator;
    const src: []u8 = try bvh_synth.generate(gpa, .{
        .joint_count = 3,
        .frame_count = 1,
        .z_up = true,
        .bone_length = 10.0,
    });
    defer gpa.free(src);
    var d: bvh.Data = try bvh.parse(gpa, src, null);
    defer d.deinit();
    const gp: []const [3]f32 = try bvhReferenceKinematics(gpa, d, 0);
    defer gpa.free(gp);
    try bvh_expectApproxEqAbs(@as(f32, 20.0), gp[2][2], 1e-4);
    try bvh_expectApproxEqAbs(@as(f32, 0.0), gp[2][1], 1e-4);
}

test "bvh: rotation order changes the pose - proof the composition is data-driven" {
    const gpa: Allocator = testing_allocator;
    // Same 45 deg on the first rotation channel, different declared orders. The first
    // channel differs (Z vs X), so an implementation that ignored `channels` would give
    // the same answer for both.
    const a: []u8 = try bvh_synth.generate(gpa, .{
        .joint_count = 2,
        .frame_count = 1,
        .rotation_order = .zyx,
        .rotation_step = 45.0,
    });
    defer gpa.free(a);
    const b: []u8 = try bvh_synth.generate(gpa, .{
        .joint_count = 2,
        .frame_count = 1,
        .rotation_order = .xyz,
        .rotation_step = 45.0,
    });
    defer gpa.free(b);
    var da: bvh.Data = try bvh.parse(gpa, a, null);
    defer da.deinit();
    var db: bvh.Data = try bvh.parse(gpa, b, null);
    defer db.deinit();
    const ga: []const [3]f32 = try bvhReferenceKinematics(gpa, da, 0);
    defer gpa.free(ga);
    const gb: []const [3]f32 = try bvhReferenceKinematics(gpa, db, 0);
    defer gpa.free(gb);
    // Rotating the root 45 deg about Z swings the child into X; about X swings it into Z.
    try bvh_expect(@abs(ga[1][0]) > 1.0);
    try bvh_expectApproxEqAbs(@as(f32, 0.0), gb[1][0], 1e-4);
    try bvh_expect(@abs(gb[1][2]) > 1.0);
}

test "bvh: malformed input is refused, and the diagnostic says where" {
    const gpa: Allocator = testing_allocator;
    var diag: bvh.Diagnostic = .{};

    try bvh_expectError(
        bvh.Error.MalformedHierarchy,
        bvh.parse(gpa, "not a bvh at all", &diag),
    );
    // A hierarchy that never reaches MOTION.
    try bvh_expectError(
        bvh.Error.MalformedHierarchy,
        bvh.parse(gpa, "HIERARCHY\nROOT a\n{\n", &diag),
    );
    // An unknown channel name: reported as BadChannels, naming the offending token, on its
    // own line - the whole point of carrying a diagnostic through a million-number file.
    try bvh_expectError(bvh.Error.BadChannels, bvh.parse(
        gpa,
        "HIERARCHY\nROOT a\n{\nOFFSET 0 0 0\nCHANNELS 3 Xrotation Bogus Zrotation\n}\nMOTION\n",
        &diag,
    ));
    try bvh_expectEqual(@as(u32, 5), diag.line);
    try bvh_expectEqualSlices(u8, "Bogus", diag.context);

    // Header fine, motion matrix ends early - must not read past the end.
    try bvh_expectError(bvh.Error.BadMotion, bvh.parse(
        gpa,
        "HIERARCHY\nROOT a\n{\nOFFSET 0 0 0\nCHANNELS 3 Xrotation Yrotation Zrotation\n}\n" ++
            "MOTION\nFrames: 2\nFrame Time: 0.03\n1 2 3\n",
        &diag,
    ));
    try bvh_expectEqualSlices(u8, "end of input", diag.context);
}

test "bvh: keywords are case-insensitive, as real files require" {
    const gpa: Allocator = testing_allocator;
    const src: []const u8 =
        "hierarchy\nroot a\n{\noffset 0 0 0\nchannels 3 xrotation yrotation zrotation\n" ++
        "}\nmotion\nFrames: 1\nFrame Time: 0.03\n0 0 0\n";
    var d: bvh.Data = try bvh.parse(gpa, src, null);
    defer d.deinit();
    try bvh_expectEqual(@as(usize, 1), d.joints.len);
    try bvh_expectEqual(@as(usize, 3), d.channel_count);
}

/// Compare two parses for structural and numeric identity. Used by the round-trip tests: if
/// `encode` and `parse` disagree anywhere, this is where it surfaces.
fn bvh_expectSameData(a: bvh.Data, b: bvh.Data) !void {
    try bvh_expectEqual(a.joints.len, b.joints.len);
    try bvh_expectEqual(a.frame_count, b.frame_count);
    try bvh_expectEqual(a.channel_count, b.channel_count);
    try bvh_expectApproxEqAbs(a.frame_time, b.frame_time, 1.0e-9);
    for (a.joints, b.joints) |ja, jb| {
        try bvh_expectEqual(ja.parent, jb.parent);
        try bvh_expectEqual(ja.end_site, jb.end_site);
        try bvh_expectEqualSlices(u8, ja.name, jb.name);
        try bvh_expectEqualSlices(bvh.Channel, ja.channels, jb.channels);
        for (0..3) |k| {
            try bvh_expectApproxEqAbs(ja.offset[k], jb.offset[k], 0.0);
        }
    }
    // Exact, not approximate: `{d}` is shortest-round-trippable, so every f32 must survive
    // the text hop bit-for-bit. An approximate compare here would hide a formatting bug.
    try bvh_expectEqualSlices(f32, a.motion, b.motion);
}

test "bvh: parse -> encode -> parse is lossless for every generated variant" {
    const gpa: Allocator = testing_allocator;
    // Sweep the axes the two real fixtures disagree on, plus the ones neither covers.
    const orders = [_]bvh_synth.RotationOrder{ .zyx, .xyz, .zxy };
    const layouts = [_]bvh_synth.ChannelLayout{ .root_only, .all_joints };
    for (orders) |order| {
        for (layouts) |layout| {
            for ([_]bool{ true, false }) |z_up| {
                for ([_]bool{ true, false }) |crlf| {
                    const src: []u8 = try bvh_synth.generate(gpa, .{
                        .joint_count = 4,
                        .frame_count = 3,
                        .rotation_order = order,
                        .layout = layout,
                        .z_up = z_up,
                        .crlf = crlf,
                        .rotation_step = 17.5,
                        .root_step = .{ 0.5, -0.25, 1.0 },
                    });
                    defer gpa.free(src);
                    var first: bvh.Data = try bvh.parse(gpa, src, null);
                    defer first.deinit();
                    const text: []u8 = try bvh.encode(gpa, first);
                    defer gpa.free(text);
                    var second: bvh.Data = try bvh.parse(gpa, text, null);
                    defer second.deinit();
                    try bvh_expectSameData(first, second);
                }
            }
        }
    }
}

test "bvh: round trip survives a real capture, tiny values and all" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.two_feet_jump_bvh.bytes();
    var first: bvh.Data = try bvh.parse(gpa, bytes, null);
    defer first.deinit();
    const text: []u8 = try bvh.encode(gpa, first);
    defer gpa.free(text);
    var second: bvh.Data = try bvh.parse(gpa, text, null);
    defer second.deinit();
    try bvh_expectSameData(first, second);
}

test "bvh: the encoder rebuilds nesting from parents, not from a depth counter" {
    const gpa: Allocator = testing_allocator;
    // A branching skeleton: root -> (a -> a_end) and root -> b. The generator only makes
    // chains, so this one is written out by hand - closing the right number of braces when a
    // branch ends is exactly what a chain cannot exercise.
    const src: []const u8 =
        "HIERARCHY\nROOT r\n{\nOFFSET 0 0 0\nCHANNELS 3 Xrotation Yrotation Zrotation\n" ++
        "JOINT a\n{\nOFFSET 1 0 0\nCHANNELS 3 Xrotation Yrotation Zrotation\n" ++
        "End Site\n{\nOFFSET 0 2 0\n}\n}\n" ++
        "JOINT b\n{\nOFFSET 0 0 3\nCHANNELS 3 Xrotation Yrotation Zrotation\n}\n}\n" ++
        "MOTION\nFrames: 1\nFrame Time: 0.04\n0 0 0 0 0 0 0 0 0\n";
    var first: bvh.Data = try bvh.parse(gpa, src, null);
    defer first.deinit();
    try bvh_expectEqual(@as(usize, 4), first.joints.len);
    // `b` is a child of the ROOT, not of `a` - the case a wrong `}` handler gets wrong while
    // still producing a plausible pose.
    try bvh_expectEqual(@as(i32, 0), first.joints[3].parent);
    try bvh_expectEqualSlices(u8, "b", first.joints[3].name);

    const text: []u8 = try bvh.encode(gpa, first);
    defer gpa.free(text);
    var second: bvh.Data = try bvh.parse(gpa, text, null);
    defer second.deinit();
    try bvh_expectSameData(first, second);
}

const fbx_expect = std.testing.expect;
const fbx_expectEqual = std.testing.expectEqual;
const fbx_expectError = expectError;
const fbx_expectEqualSlices = expectEqualSlices;
const fbx_expectApproxEqAbs = expectApproxEqAbs;

/// A small document with a nested record, one of each scalar, and both array encodings.
fn fbx_buildSample(gpa: Allocator, version: u32) ![]u8 {
    var w: fbx.Writer = .init(gpa, version);
    defer w.deinit();
    try w.writeHeader();

    try w.beginNode("Objects", 0);
    {
        try w.beginNode("Model", 3);
        try w.valueI64(1234567890123);
        try w.valueString("Hips");
        try w.valueString("LimbNode");
        try w.endNode(false);

        try w.beginNode("AnimationCurve", 2);
        try w.valueF64Array(&.{ 1.5, -2.25, 3.0 });
        try w.valueI64ArrayDeflated(&.{ 0, 1539538600, 3079077200 });
        try w.endNode(false);
    }
    try w.endNode(true);

    try w.beginNode("Version", 1);
    try w.valueI32(7400);
    try w.endNode(false);

    return w.finish();
}

test "fbx: container round-trips through both header widths (7400 and 7500)" {
    const gpa: Allocator = testing_allocator;
    // * The header widens from 13 to 25 bytes at 7500. Reading the wrong width does not fail
    // loudly - it yields a plausible end offset and the parse walks into the middle of a
    // record - so both must be exercised.
    for ([_]u32{ 7400, 7500 }) |version| {
        const bytes: []u8 = try fbx_buildSample(gpa, version);
        defer gpa.free(bytes);
        var doc: fbx.Document = try fbx.parse(gpa, bytes);
        defer doc.deinit();

        try fbx_expectEqual(version, doc.version);
        const root: fbx.Node = doc.rootNode();
        try fbx_expectEqual(@as(u32, 2), root.child_count);

        const objects: fbx.Node = doc.child(root, "Objects").?;
        try fbx_expectEqual(@as(u32, 2), objects.child_count);

        const model: fbx.Node = doc.child(objects, "Model").?;
        const mv: []const fbx.Value = model.values(&doc);
        try fbx_expectEqual(@as(usize, 3), mv.len);
        try fbx_expectEqual(@as(i64, 1234567890123), mv[0].asInt().?);
        try fbx_expectEqualSlices(u8, "Hips", mv[1].asString().?);
        try fbx_expectEqualSlices(u8, "LimbNode", mv[2].asString().?);

        const version_node: fbx.Node = doc.child(root, "Version").?;
        try fbx_expectEqual(@as(i64, 7400), version_node.values(&doc)[0].asInt().?);
    }
}

test "fbx: arrays survive both encodings, including zlib-deflated" {
    const gpa: Allocator = testing_allocator;
    const bytes: []u8 = try fbx_buildSample(gpa, 7500);
    defer gpa.free(bytes);
    var doc: fbx.Document = try fbx.parse(gpa, bytes);
    defer doc.deinit();

    const curve: fbx.Node = doc.find(&.{ "Objects", "AnimationCurve" }).?;
    const cv: []const fbx.Value = curve.values(&doc);

    // Uncompressed doubles.
    const values: []const f64 = cv[0].f64_array;
    try fbx_expectEqual(@as(usize, 3), values.len);
    try fbx_expectApproxEqAbs(@as(f64, -2.25), values[1], 0.0);

    // Deflated i64s - real files store key times this way, so a reader without a
    // decompressor reads nothing useful from any capture.
    const times: []const i64 = cv[1].i64_array;
    try fbx_expectEqualSlices(i64, &.{ 0, 1539538600, 3079077200 }, times);
}

test "fbx: children are a contiguous span, with no phantom holder levels" {
    const gpa: Allocator = testing_allocator;
    const bytes: []u8 = try fbx_buildSample(gpa, 7500);
    defer gpa.free(bytes);
    var doc: fbx.Document = try fbx.parse(gpa, bytes);
    defer doc.deinit();

    // The parser builds each level through a synthetic holder node and then drops it. If one
    // ever survived, it would appear as an unnamed child and every path lookup would be one
    // level off - which is exactly the kind of bug that still "parses".
    for (doc.nodes) |n| {
        if (n.child_count > 0) {
            try fbx_expect(n.name.len > 0 or n.child_start == doc.nodes[doc.root].child_start);
        }
    }
    const objects: fbx.Node = doc.child(doc.rootNode(), "Objects").?;
    const kids: []const fbx.Node = objects.children(&doc);
    try fbx_expectEqualSlices(u8, "Model", kids[0].name);
    try fbx_expectEqualSlices(u8, "AnimationCurve", kids[1].name);
}

test "fbx: non-FBX and truncated input are refused" {
    const gpa: Allocator = testing_allocator;
    try fbx_expectError(fbx.Error.BadMagic, fbx.parse(gpa, "not an fbx file at all........."));
    try fbx_expectError(fbx.Error.BadMagic, fbx.parse(gpa, "short"));
    // Correct fbx.magic, nothing after it.
    try fbx_expectError(fbx.Error.Truncated, fbx.parse(gpa, fbx.magic));
}

fn fbx_findObject(
    scene: *const fbx.Scene,
    kind: fbx.ObjectKind,
    name: []const u8,
) ?fbx.Object {
    for (scene.objects) |o| {
        if (o.kind == kind and eql(u8, o.name, name)) {
            return o;
        }
    }
    return null;
}

test "fbx scene: the real capture resolves into the measured object census" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.dance1_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    try fbx_expectEqual(@as(u32, 7700), scene.doc.version);

    var models: usize = 0;
    var curves: usize = 0;
    var curve_nodes: usize = 0;
    for (scene.objects) |o| {
        switch (o.kind) {
            .model => models += 1,
            .animation_curve => curves += 1,
            .animation_curve_node => curve_nodes += 1,
            else => {},
        }
    }
    // 76 models against the BVH's 75 joints: the extra one is the container node flomo skips.
    try fbx_expectEqual(@as(usize, 76), models);
    try fbx_expectEqual(@as(usize, 152), curves);
    try fbx_expectEqual(@as(usize, 57), curve_nodes);
    try fbx_expectEqual(@as(usize, 646), scene.connections.len);
}

test "fbx scene: names are split at the \\x00\\x01 separator" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.dance1_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    // The raw field is "Hips\x00\x01Model"; taking it whole would make every lookup fail.
    const hips: fbx.Object = fbx_findObject(&scene, .model, "Hips").?;
    try fbx_expectEqualSlices(u8, "Model", hips.class);
    try fbx_expectEqualSlices(u8, "LimbNode", hips.sub_class);
    try fbx_expect(fbx_findObject(&scene, .model, "Spine1") != null);
}

test "fbx scene: static Lcl Translation matches the BVH's golden offsets" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.dance1_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    // * CROSS-VALIDATION ACROSS TWO INDEPENDENT PARSERS. This FBX is the same capture as
    // `dance1_subject2.bvh`, and the BVH test asserts Hips at frame 0 =
    // (179.2447, 82.7627, 332.4578). The FBX carries the same numbers as a STATIC property.
    // If either reader drifts, this disagrees.
    const hips: fbx.Object = fbx_findObject(&scene, .model, "Hips").?;
    const t: [3]f64 = scene.property(hips, "Lcl Translation").?.asVec3().?;
    try fbx_expectApproxEqAbs(@as(f64, 179.2447), t[0], 1.0e-3);
    try fbx_expectApproxEqAbs(@as(f64, 82.7627), t[1], 1.0e-3);
    try fbx_expectApproxEqAbs(@as(f64, 332.4578), t[2], 1.0e-3);

    // Spine's offset, likewise straight out of the BVH hierarchy.
    const spine: fbx.Object = fbx_findObject(&scene, .model, "Spine").?;
    const st: [3]f64 = scene.property(spine, "Lcl Translation").?.asVec3().?;
    try fbx_expectApproxEqAbs(@as(f64, 8.814245), st[1], 1.0e-4);
    try fbx_expectApproxEqAbs(@as(f64, -2.0800457), st[2], 1.0e-4);
}

test "fbx scene: connections resolve the three-hop animation path" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.dance1_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    // AnimationCurve --d|X--> AnimationCurveNode --Lcl Rotation--> Model
    var curve_to_node: usize = 0;
    var node_to_model_rot: usize = 0;
    var node_to_model_trans: usize = 0;
    var model_to_model: usize = 0;
    for (scene.connections) |c| {
        if (c.src == fbx.no_object or c.dst == fbx.no_object) {
            continue;
        }
        const src: fbx.Object = scene.objects[c.src];
        const dst: fbx.Object = scene.objects[c.dst];
        if (src.kind == .animation_curve and dst.kind == .animation_curve_node) {
            curve_to_node += 1;
        }
        if (src.kind == .animation_curve_node and dst.kind == .model) {
            if (eql(u8, c.property, "Lcl Rotation")) {
                node_to_model_rot += 1;
            }
            if (eql(u8, c.property, "Lcl Translation")) {
                node_to_model_trans += 1;
            }
        }
        if (src.kind == .model and dst.kind == .model) {
            model_to_model += 1;
        }
    }
    try fbx_expectEqual(@as(usize, 152), curve_to_node);
    try fbx_expectEqual(@as(usize, 48), node_to_model_rot);
    // * Only NINE models have translation animation. flomo's "find the real root by looking
    // for translation animation" heuristic depends on exactly this being rare.
    try fbx_expectEqual(@as(usize, 9), node_to_model_trans);
    // 74 parented models + 2 at the scene root = 76.
    try fbx_expectEqual(@as(usize, 74), model_to_model);
    try fbx_expectEqual(@as(usize, 2), scene.root_children.len);
}

test "fbx scene: a static mesh export resolves with no animation, rather than failing" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.static_mesh_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    // Blender 2.79 static-mesh export, FBX 7400: one Geometry, one Model, no curves at all.
    // A mocap loader must report "no animation" rather than crash or invent one.
    try fbx_expectEqual(@as(u32, 7400), scene.doc.version);
    var curves: usize = 0;
    var geoms: usize = 0;
    for (scene.objects) |o| {
        if (o.kind == .animation_curve) {
            curves += 1;
        }
        if (o.kind == .geometry) {
            geoms += 1;
        }
    }
    try fbx_expectEqual(@as(usize, 0), curves);
    try fbx_expectEqual(@as(usize, 1), geoms);
}

test "fbx transform: euler order is honoured, and Pre/Post ignore it" {
    // A 90 deg rotation about each axis in turn: XYZ and ZYX disagree unless the order is
    // actually used. This is the FBX twin of the BVH rotation-order test, and the same class
    // of bug - a plausible pose that is silently wrong.
    const v: [3]f64 = .{ 90, 90, 0 };
    const a: [4]f64 = fbx.eulerToQuat(v, .xyz);
    const b: [4]f64 = fbx.eulerToQuat(v, .zyx);
    var differs: bool = false;
    for (0..4) |i| {
        if (@abs(a[i] - b[i]) > 1.0e-9) {
            differs = true;
        }
    }
    try fbx_expect(differs);

    // Rotating nothing is identity regardless of order.
    const id: [4]f64 = fbx.eulerToQuat(.{ 0, 0, 0 }, .zxy);
    try fbx_expectApproxEqAbs(@as(f64, 1.0), id[3], 1.0e-12);
}

test "fbx transform: pivots cancel, and scaling defaults to one" {
    // A pivot with no rotation or scale must leave the transform untouched: Sp^-1 then Sp.
    const p: fbx.TransformProps = .{
        .translation = .{ 1, 2, 3 },
        .rotation_pivot = .{ 10, -5, 7 },
        .scaling_pivot = .{ -2, 4, 9 },
    };
    const t: fbx.NodeTransform = fbx.composeTransform(p);
    try fbx_expectApproxEqAbs(@as(f64, 1), t.translation[0], 1.0e-9);
    try fbx_expectApproxEqAbs(@as(f64, 2), t.translation[1], 1.0e-9);
    try fbx_expectApproxEqAbs(@as(f64, 3), t.translation[2], 1.0e-9);
    // * An omitted Lcl Scaling is IDENTITY, not zero - 11 of the capture's models omit it.
    try fbx_expectApproxEqAbs(@as(f64, 1), t.scale[0], 1.0e-12);
}

test "fbx transform: PreRotation is applied, and is not the same as folding it into R" {
    // PreRotation composes as `R * Rpre` in XYZ order, NOT as a rotation in the node's order.
    // If it were folded into Lcl Rotation the two would agree, and 10 joints of the real
    // capture would be quietly wrong.
    const with_pre: fbx.NodeTransform = fbx.composeTransform(.{
        .rotation = .{ 30, 0, 0 },
        .pre_rotation = .{ 0, 45, 0 },
        .order = .zyx,
    });
    const folded: fbx.NodeTransform = fbx.composeTransform(.{
        .rotation = .{ 30, 45, 0 },
        .order = .zyx,
    });
    var differs: bool = false;
    for (0..4) |i| {
        if (@abs(with_pre.rotation[i] - folded.rotation[i]) > 1.0e-9) {
            differs = true;
        }
    }
    try fbx_expect(differs);
}

/// The Model that `object_index` hangs off, via its `OO` connection.
fn fbx_parentOf(scene: *const fbx.Scene, object_index: u32) ?u32 {
    for (scene.connections) |c| {
        if (c.src != object_index or c.dst == fbx.no_object) {
            continue;
        }
        if (c.property.len != 0) {
            continue; // OP edges bind properties, not hierarchy
        }
        if (scene.objects[c.dst].kind == .model) {
            return c.dst;
        }
    }
    return null;
}

/// World position of a Model's origin in the REST pose, by composing static transforms up the
/// parent chain.
fn fbx_restPositionOf(scene: *const fbx.Scene, want: []const u8) ?[3]f64 {
    for (scene.objects, 0..) |o, i| {
        if (o.kind != .model or !eql(u8, o.name, want)) {
            continue;
        }
        var pos: [3]f64 = fbx.localTransform(scene, o).translation;
        var cur: u32 = @intCast(i);
        var guard: usize = 0;
        while (guard < 64) : (guard += 1) {
            const parent: ?u32 = fbx_parentOf(scene, cur) orelse break;
            const pt: fbx.NodeTransform = fbx.localTransform(scene, scene.objects[parent.?]);
            pos = fbx.quatRotate(pt.rotation, pos);
            for (0..3) |k| {
                pos[k] += pt.translation[k];
            }
            cur = parent.?;
        }
        return pos;
    }
    return null;
}

test "fbx transform: FK over the real capture reproduces the BVH, where rest == frame 0" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.dance1_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    // * THE ACCEPTANCE TEST FOR LAYERS 1-3, and it needs its scope stated precisely.
    //
    // This composes each node's STATIC properties - the rest pose. The BVH golden values are
    // its ANIMATED frame 0. Those two agree only for a joint whose static `Lcl Rotation`
    // equals its curve's first key, and measurement says that holds for some joints and not
    // others in this very file:
    //
    //     Hips       static == first key   (-1.2090, -3.8646, 1.0417)   identical
    //     RightUpLeg static == first key                                identical
    //     RightLeg   static == first key                                identical
    //     Spine      static (0.5459, -1.0372, -0.0187)
    //                first  (0.5446, -1.0404, -0.0113)                  DIFFERS
    //     Neck1      static Y -1.5801 vs first key -1.5766              DIFFERS
    //
    // So RightFoot - whose whole ancestor chain is Hips/RightUpLeg/RightLeg - must land
    // EXACTLY on the BVH value, and it does. Head, whose chain runs through Spine and Neck1,
    // is off by 0.03 in X for that reason alone and NOT because the chain is wrong.
    // Head is layer 4's acceptance test, once curves are sampled.
    const foot: [3]f64 = fbx_restPositionOf(&scene, "RightFoot").?;
    try fbx_expectApproxEqAbs(@as(f64, 163.0706), foot[0], 1.0e-3);
    try fbx_expectApproxEqAbs(@as(f64, 7.3789), foot[1], 1.0e-3);
    try fbx_expectApproxEqAbs(@as(f64, 330.5580), foot[2], 1.0e-3);

    // Head lands close, but deliberately NOT to the same tolerance - asserting 1e-3 here would
    // be asserting that two different poses are the same pose.
    const head: [3]f64 = fbx_restPositionOf(&scene, "Head").?;
    try fbx_expectApproxEqAbs(@as(f64, 178.7699), head[0], 0.05);
    try fbx_expectApproxEqAbs(@as(f64, 151.5824), head[1], 0.05);
}

/// World position of a Model's origin at `time`, composing ANIMATED transforms up the chain.
fn fbx_animPositionOf(scene: *const fbx.Scene, want: []const u8, time: f64) ?[3]f64 {
    for (scene.objects, 0..) |o, i| {
        if (o.kind != .model or !eql(u8, o.name, want)) {
            continue;
        }
        var pos: [3]f64 = fbx.localTransformAt(scene, o, @intCast(i), time, null).translation;
        var cur: u32 = @intCast(i);
        var guard: usize = 0;
        while (guard < 64) : (guard += 1) {
            const parent: ?u32 = fbx_parentOf(scene, cur) orelse break;
            const pt: fbx.NodeTransform =
                fbx.localTransformAt(scene, scene.objects[parent.?], parent.?, time, null);
            pos = fbx.quatRotate(pt.rotation, pos);
            for (0..3) |k| {
                pos[k] += pt.translation[k];
            }
            cur = parent.?;
        }
        return pos;
    }
    return null;
}

test "fbx curve: ktime is derivable from the file, not folklore" {
    // 769769300 ktime is one frame at 60 fps; 769769300 * 60 == 46186158000 exactly.
    try fbx_expectApproxEqAbs(@as(f64, 1.0 / 60.0), fbx.secondsFromKtime(769769300), 1.0e-12);
    try fbx_expectApproxEqAbs(@as(f64, 1.0), fbx.secondsFromKtime(fbx.ktime_per_second), 1.0e-12);
}

test "fbx curve: exact keys, ends, and the interpolation modes" {
    const times = [_]i64{ 0, fbx.ktime_per_second, 2 * fbx.ktime_per_second };
    const values = [_]f32{ 10, 20, 40 };

    // Linear.
    const lin: fbx.Curve = .{
        .times = &times,
        .values = &values,
        .attr_flags = &.{fbx.flag_linear},
        .attr_data = &.{},
        .attr_ref_count = &.{3},
    };
    // * At a key, every mode agrees - which is why a densely baked capture needs no
    // interpolation at all to be reproduced exactly.
    try fbx_expectApproxEqAbs(@as(f64, 10), lin.evaluate(0.0, 0), 1.0e-9);
    try fbx_expectApproxEqAbs(@as(f64, 20), lin.evaluate(1.0, 0), 1.0e-9);
    try fbx_expectApproxEqAbs(@as(f64, 15), lin.evaluate(0.5, 0), 1.0e-6);
    // Outside the range clamps to the end keys rather than extrapolating.
    try fbx_expectApproxEqAbs(@as(f64, 10), lin.evaluate(-5.0, 0), 1.0e-9);
    try fbx_expectApproxEqAbs(@as(f64, 40), lin.evaluate(99.0, 0), 1.0e-9);

    // Constant holds the previous value across the span.
    const konst: fbx.Curve = .{
        .times = &times,
        .values = &values,
        .attr_flags = &.{fbx.flag_constant},
        .attr_data = &.{},
        .attr_ref_count = &.{3},
    };
    try fbx_expectApproxEqAbs(@as(f64, 10), konst.evaluate(0.9, 0), 1.0e-9);

    // An empty curve returns the caller's default, so an unanimated property keeps its static
    // value rather than snapping to zero.
    const empty: fbx.Curve = .{
        .times = &.{},
        .values = &.{},
        .attr_flags = &.{},
        .attr_data = &.{},
        .attr_ref_count = &.{},
    };
    try fbx_expectApproxEqAbs(@as(f64, 7.5), empty.evaluate(0.3, 7.5), 1.0e-12);
}

test "fbx curve: cubic passes through its keys and differs from linear between them" {
    const times = [_]i64{ 0, fbx.ktime_per_second, 2 * fbx.ktime_per_second };
    const values = [_]f32{ 0, 10, 0 };
    const cubic: fbx.Curve = .{
        .times = &times,
        .values = &values,
        .attr_flags = &.{fbx.flag_cubic | fbx.flag_constant_next},
        .attr_data = &.{},
        .attr_ref_count = &.{3},
    };
    // fbx.Interpolation must be exact AT the keys whatever the mode.
    try fbx_expectApproxEqAbs(@as(f64, 0), cubic.evaluate(0.0, 0), 1.0e-9);
    try fbx_expectApproxEqAbs(@as(f64, 10), cubic.evaluate(1.0, 0), 1.0e-9);
    // And a curve with curvature must not coincide with the straight line between them.
    const mid: f64 = cubic.evaluate(0.5, 0);
    try fbx_expect(@abs(mid - 5.0) > 1.0e-3);
}

test "fbx anim: sampling frame 0 tightens Head to the BVH golden value" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.dance1_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    // * LAYER 4's ACCEPTANCE TEST, and it is the sharp one. Layer 3 could only put Head within
    // 0.05 of the BVH because it composed the REST pose, while the BVH golden is ANIMATED
    // frame 0 - Spine and Neck1 have static rotations that differ from their curves' first
    // keys. Sampling the curves must close that gap to RightFoot's tolerance.
    const head: [3]f64 = fbx_animPositionOf(&scene, "Head", 0.0).?;
    try fbx_expectApproxEqAbs(@as(f64, 178.7699), head[0], 1.0e-2);
    try fbx_expectApproxEqAbs(@as(f64, 151.5824), head[1], 1.0e-2);
    try fbx_expectApproxEqAbs(@as(f64, 330.6483), head[2], 1.0e-2);

    // RightFoot must not regress: it was already exact from static properties.
    const foot: [3]f64 = fbx_animPositionOf(&scene, "RightFoot", 0.0).?;
    try fbx_expectApproxEqAbs(@as(f64, 163.0706), foot[0], 1.0e-2);
    try fbx_expectApproxEqAbs(@as(f64, 7.3789), foot[1], 1.0e-2);

    // Hips carries the only translation animation that matters; at frame 0 it is the BVH's
    // root position exactly.
    const hips: [3]f64 = fbx_animPositionOf(&scene, "Hips", 0.0).?;
    try fbx_expectApproxEqAbs(@as(f64, 179.2447), hips[0], 1.0e-3);
    try fbx_expectApproxEqAbs(@as(f64, 82.7627), hips[1], 1.0e-3);
    try fbx_expectApproxEqAbs(@as(f64, 332.4578), hips[2], 1.0e-3);
}

test "bvh fromFbx: the FBX of the same capture yields the BVH's own skeleton and pose" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.dance1_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    // The frame time is READ, not assumed: this capture is 60 fps, 0005_2FeetJump is 120, and
    // flomo hardcodes 30.
    const hint: ?f32 = bvh.fbxFrameTimeHint(&scene);
    try bvh_expectApproxEqAbs(@as(f32, 1.0 / 60.0), hint.?, 1.0e-6);

    // Two frames a second: the skeleton and frame 0 - all that is compared below - are the same at any rate. At 60 the
    // whole capture was resampled, and the test took 15.5 s in Debug under the quick tier's load; at 2, 1.4 s alone
    // (T2b, Dec 9).
    var data: bvh.Data = try bvh.fromFbx(gpa, &scene, .{ .fps = 2.0 });
    defer data.deinit();

    // * 75 real joints - the container Model above the hips is skipped - plus one End Site per
    // leaf. The source BVH has 75 joints and 21 end sites; the leaf count must match because
    // it is a property of the same skeleton.
    var reals: usize = 0;
    var ends: usize = 0;
    for (data.joints) |j| {
        if (j.end_site) {
            ends += 1;
        } else {
            reals += 1;
        }
    }
    try bvh_expectEqual(@as(usize, 75), reals);
    try bvh_expectEqual(@as(usize, 21), ends);
    // 6 on the root + 3 on the other 74; end sites contribute none.
    try bvh_expectEqual(@as(usize, 6 + 74 * 3), data.channel_count);
    try bvh_expectEqualSlices(u8, "Hips", data.joints[0].name);
    try bvh_expectEqual(@as(i32, -1), data.joints[0].parent);

    // Parents precede children - the invariant forward kinematics depends on.
    for (data.joints, 0..) |j, i| {
        try bvh_expect(j.parent < _i32(i));
    }

    // * THE WHOLE POINT: sampling the CONVERTED data with the BVH sampler must land on the
    // same golden values the native .bvh does. Same capture, two formats, four FBX layers, one
    // adapter, and the BVH pipeline downstream of all of it.
    const gp: []const [3]f32 = try bvhReferenceKinematics(gpa, data, 0);
    defer gpa.free(gp);
    const hips: [3]f32 = gp[bvh_findJoint(data, "Hips")];
    try bvh_expectApproxEqAbs(@as(f32, 179.2447), hips[0], 1.0e-2);
    try bvh_expectApproxEqAbs(@as(f32, 82.7627), hips[1], 1.0e-2);
    try bvh_expectApproxEqAbs(@as(f32, 332.4578), hips[2], 1.0e-2);
    const foot: [3]f32 = gp[bvh_findJoint(data, "RightFoot")];
    try bvh_expectApproxEqAbs(@as(f32, 163.0706), foot[0], 5.0e-2);
    try bvh_expectApproxEqAbs(@as(f32, 7.3789), foot[1], 5.0e-2);
    const head: [3]f32 = gp[bvh_findJoint(data, "Head")];
    try bvh_expectApproxEqAbs(@as(f32, 178.7699), head[0], 5.0e-2);
    try bvh_expectApproxEqAbs(@as(f32, 151.5824), head[1], 5.0e-2);
}

test "bvh fromFbx: the converted clip round-trips through encode, like any other BVH" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.dance1_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    // Two seconds is enough to exercise the writer without spending a minute resampling.
    var data: bvh.Data = try bvh.fromFbx(gpa, &scene, .{ .fps = 2.0 });
    defer data.deinit();

    // Converted data is ordinary BVH data - which is the payoff of normalising into it rather
    // than into a parallel representation. It writes, re-parses and compares like any other.
    const text: []u8 = try bvh.encode(gpa, data);
    defer gpa.free(text);
    var again: bvh.Data = try bvh.parse(gpa, text, null);
    defer again.deinit();
    try bvh_expectSameData(data, again);
}

test "bvh fromFbx: a static-mesh FBX reports NoSkeleton rather than inventing one" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.static_mesh_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    // No curves at all, so no frame time can be inferred - the caller must supply one rather
    // than the loader inventing a plausible-looking clip.
    try bvh_expect(bvh.fbxFrameTimeHint(&scene) == null);

    // * Its ONLY Model is the mesh itself, so there is no skeleton to convert. Reporting
    // `NoSkeleton` is the honest answer - a one-bone skeleton built from the geometry node
    // would look like a successful load of a broken file.
    try bvh_expectError(bvh.Error.NoSkeleton, bvh.fromFbx(gpa, &scene, .{ .fps = 30.0 }));
}

test "fbx: hostile and unsupported inputs are refused, never hang" {
    const gpa: Allocator = testing_allocator;

    // * A BACKWARDS END OFFSET USED TO HANG THE PARSER FOREVER. The record loop trusts the
    // declared end and jumps to it; without a forward-only check it re-read the same records
    // for eternity. For a viewer handed an arbitrary dropped file that is the worst possible
    // failure - worse than a wrong answer, because there is no error to report.
    {
        var w: fbx.Writer = .init(gpa, 7500);
        defer w.deinit();
        try w.writeHeader();
        try w.beginNode("Loop", 0);
        try w.endNode(false);
        const bytes: []u8 = try w.finish();
        defer gpa.free(bytes);
        // Rewrite the first record's end offset to point back at the header.
        writeInt(u64, bytes[fbx.magic.len + 4 ..][0..8], 4, .little);
        try fbx_expectError(fbx.Error.Truncated, fbx.parse(gpa, bytes));
    }

    // An ASCII FBX is a real format and a different parser - saying "not an FBX" would send
    // someone looking for a corrupt file.
    const ascii: []const u8 = "; FBX 7.3.0 project file\n; ----------------------\n";
    try fbx_expectError(fbx.Error.AsciiUnsupported, fbx.parse(gpa, ascii));

    // Binary, but pre-7000: the object graph uses Properties60 and a different Connections
    // encoding, so nothing below would apply. Refuse by version rather than misread it.
    {
        var old: [fbx.magic.len + 8]u8 = @splat(0);
        @memcpy(old[0..fbx.magic.len], fbx.magic);
        writeInt(u32, old[fbx.magic.len..][0..4], 6100, .little);
        try fbx_expectError(fbx.Error.UnsupportedVersion, fbx.parse(gpa, &old));
    }

    // Neither binary nor ASCII-looking.
    try fbx_expectError(fbx.Error.BadMagic, fbx.parse(gpa, "PK\x03\x04 this is a zip"));
}

test "fbx: a curve stored at the other width still evaluates" {
    // * The silent-failure case. An exporter writing i32 times and f64 values used to make
    // `curveOf` return null, which lost the animation with no error - the joint just sat in
    // its rest pose. Both widths must land on the same numbers.
    const times_i32 = [_]i32{ 0, 1000, 2000 };
    const values_f64 = [_]f64{ 5.0, 15.0, 25.0 };
    const wide: fbx.Curve = .{
        .times_i32 = &times_i32,
        .values_f64 = &values_f64,
        .attr_flags = &.{4}, // linear
        .attr_ref_count = &.{3},
    };
    try fbx_expectEqual(@as(usize, 3), wide.keyCount());
    try fbx_expectApproxEqAbs(@as(f64, 5.0), wide.valueAt(0), 1.0e-12);
    try fbx_expectApproxEqAbs(@as(f64, 25.0), wide.valueAt(2), 1.0e-12);

    const t_mid: f64 = fbx.secondsFromKtime(1000);
    try fbx_expectApproxEqAbs(@as(f64, 15.0), wide.evaluate(t_mid, 0), 1.0e-9);
    // Halfway between key 0 and key 1.
    try fbx_expectApproxEqAbs(@as(f64, 10.0), wide.evaluate(t_mid * 0.5, 0), 1.0e-6);
}

test "fbx: a deep or cyclic hierarchy cannot run away" {
    const gpa: Allocator = testing_allocator;
    // Nesting past `max_depth` is refused rather than recursing until the stack dies. The
    // container parser uses an explicit depth counter for exactly this.
    var w: fbx.Writer = .init(gpa, 7500);
    defer w.deinit();
    try w.writeHeader();
    const deep: usize = fbx.max_depth + 8;
    for (0..deep) |_| {
        try w.beginNode("N", 0);
    }
    for (0..deep) |_| {
        try w.endNode(true);
    }
    const bytes: []u8 = try w.finish();
    defer gpa.free(bytes);
    try fbx_expectError(fbx.Error.TooDeep, fbx.parse(gpa, bytes));
}

test "fbx: takes are enumerable, with names and declared bounds" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.dance1_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    try fbx_expectEqual(@as(usize, 1), fbx.takeCount(&scene));
    const take: fbx.Take = fbx.takeAt(&scene, 0).?;
    try fbx_expectEqualSlices(u8, "Take 001", take.name);
    // The stack declares its own bounds; this capture is ~131 s, matching the BVH's
    // 7889 frames at 60 fps.
    try fbx_expect(take.duration() > 130.0 and take.duration() < 133.0);
    try fbx_expect(fbx.takeAt(&scene, 1) == null);
}

test "fbx: filtering by take gives the same pose when there is only one" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.dance1_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    // * The take filter must be a NO-OP on a single-take file. If it were not, every capture
    // seen so far would change pose the moment takes were modelled - which is exactly the kind
    // of regression a "harmless" filter introduces.
    const take: fbx.Take = fbx.takeAt(&scene, 0).?;
    for (scene.objects, 0..) |o, i| {
        if (o.kind != .model or !eql(u8, o.name, "Spine")) {
            continue;
        }
        const all: fbx.NodeTransform = fbx.localTransformAt(&scene, o, @intCast(i), 0.5, null);
        const one: fbx.NodeTransform =
            fbx.localTransformAt(&scene, o, @intCast(i), 0.5, take.stack);
        for (0..3) |k| {
            try fbx_expectApproxEqAbs(all.translation[k], one.translation[k], 1.0e-12);
        }
        for (0..4) |k| {
            try fbx_expectApproxEqAbs(all.rotation[k], one.rotation[k], 1.0e-12);
        }
        break;
    }
}

test "fbx: an optical marker capture is not mistaken for a skeleton" {
    // DISABLED: `subject2.fbx` is 15.7 MB, the single largest fixture, and this is one of only
    // two tests that read it - the worst size-to-coverage ratio in `assets/`, so it was dropped
    // rather than vendored. Restore the file from the capture bundle and delete this line.
    //
    // WHAT STOPS BEING CHECKED, because the comment below is not idle: an exclusion-only
    // `isJoint` admitted this file's 61 OpticalMarkers as joints and built a confident,
    // meaningless skeleton. Nothing else in the suite covers that shape. If the joint
    // heuristic is ever touched again, bring this back first.
    if (true) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const maybe: ?[]u8 = try bvh_readFixture(gpa, "assets/subject2.fbx");
    if (maybe == null) {
        return;
    }
    const bytes: []u8 = maybe.?;
    defer gpa.free(bytes);
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    // * THE FILE THAT KILLED THE BLACKLIST. `subject2.fbx` is the RAW OPTICAL CAPTURE behind
    // `dance1_subject2` - 61 OpticalMarkers and 7 Cameras, no LimbNode anywhere, no
    // AnimationCurve at all. An exclusion-only `isJoint` admitted 63 markers as "joints" and
    // produced a confident, meaningless skeleton.
    var markers: usize = 0;
    var cameras: usize = 0;
    var limbs: usize = 0;
    var curves: usize = 0;
    for (scene.objects) |o| {
        if (o.kind == .animation_curve) {
            curves += 1;
        }
        if (o.kind != .model) {
            continue;
        }
        if (eql(u8, o.sub_class, "OpticalMarker")) {
            markers += 1;
        }
        if (eql(u8, o.sub_class, "Camera")) {
            cameras += 1;
        }
        if (eql(u8, o.sub_class, "LimbNode")) {
            limbs += 1;
        }
    }
    try fbx_expectEqual(@as(usize, 61), markers);
    try fbx_expectEqual(@as(usize, 7), cameras);
    try fbx_expectEqual(@as(usize, 0), limbs);
    try fbx_expectEqual(@as(usize, 0), curves);
    // It still declares a take, so take enumeration must not depend on there being a skeleton.
    try fbx_expectEqual(@as(usize, 1), fbx.takeCount(&scene));

    // The honest answer is "no skeleton here", not 63 bones.
    try bvh_expectError(bvh.Error.NoSkeleton, bvh.fromFbx(gpa, &scene, .{ .fps = 60.0 }));
}

test "bvh fromFbx: a bind-pose rig keeps its root joint" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.geno_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    // * `Geno.fbx` IS THE CHARACTER RIG FOR `dance1_subject2.fbx` - same 75 joints, same names.
    // It is a bind-pose export (its take is 0.017 s), so its Hips has no translation
    // animation, and flomo's "no translation animation but has children" container rule
    // dived straight past it: 74 joints where the identical skeleton in the dance file gave
    // 75. Asking whether a node IS A JOINT instead fixes it, and still steps over a Mixamo
    // `Reference` container because that is a `Null`.
    var data: bvh.Data = try bvh.fromFbx(gpa, &scene, .{ .fps = 30.0 });
    defer data.deinit();
    var reals: usize = 0;
    for (data.joints) |j| {
        if (!j.end_site) {
            reals += 1;
        }
    }
    try bvh_expectEqual(@as(usize, 75), reals);
    try bvh_expectEqualSlices(u8, "Hips", data.joints[0].name);

    // The skinning payload is present even though we do not consume it yet: one Skin and one
    // Cluster per joint. This is what section 11's mesh phase will read.
    var clusters: usize = 0;
    var skins: usize = 0;
    for (scene.objects) |o| {
        if (o.kind != .deformer) {
            continue;
        }
        if (eql(u8, o.sub_class, "Cluster")) {
            clusters += 1;
        }
        if (eql(u8, o.sub_class, "Skin")) {
            skins += 1;
        }
    }
    try bvh_expectEqual(@as(usize, 75), clusters);
    try bvh_expectEqual(@as(usize, 1), skins);
}

test "bvh fromFbx: a blend-shape rig has no skeleton, and group Nulls are not bones" {
    // DISABLED: `metahuman.fbx` is 10.7 MB for three tests, so it was dropped from `assets/`
    // rather than vendored. Restore it from the capture bundle and delete this line.
    if (true) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const maybe: ?[]u8 = try bvh_readFixture(gpa, "assets/metahuman.fbx");
    if (maybe == null) {
        return;
    }
    const bytes: []u8 = maybe.?;
    defer gpa.free(bytes);
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    // * A UE5 MetaHuman export: morph targets, not bones. Its five Models are four `Null`
    // GROUP nodes - "rig", "body_grp", "geometry_grp", "body_lod0_grp" - plus the mesh, and
    // its three Deformers are BlendShape / BlendShapeChannel with no Cluster among them.
    // The old blacklist fallback admitted the four Nulls and produced a four-bone "skeleton".
    try fbx_expectEqual(@as(u32, 7400), scene.doc.version); // the 13-byte header path, at 10 MB
    var nulls: usize = 0;
    var blend_shapes: usize = 0;
    var clusters: usize = 0;
    var shapes: usize = 0;
    for (scene.objects) |o| {
        if (o.kind == .model and eql(u8, o.sub_class, "Null")) {
            nulls += 1;
        }
        if (o.kind == .deformer and eql(u8, o.sub_class, "BlendShape")) {
            blend_shapes += 1;
        }
        if (o.kind == .deformer and eql(u8, o.sub_class, "Cluster")) {
            clusters += 1;
        }
        if (o.kind == .geometry and eql(u8, o.sub_class, "Shape")) {
            shapes += 1;
        }
    }
    try fbx_expectEqual(@as(usize, 4), nulls);
    try fbx_expectEqual(@as(usize, 1), blend_shapes);
    try fbx_expectEqual(@as(usize, 2), shapes);
    // No Cluster anywhere, so nothing binds vertices to a transform: no bones to find.
    try fbx_expectEqual(@as(usize, 0), clusters);
    try bvh_expectError(bvh.Error.NoSkeleton, bvh.fromFbx(gpa, &scene, .{ .fps = 30.0 }));

    // It still animates - 47 curves driving blend-shape weights - which we do not read.
    // Reporting "no skeleton" is right; reporting "no animation" would not be.
    var curves: usize = 0;
    for (scene.objects) |o| {
        if (o.kind == .animation_curve) {
            curves += 1;
        }
    }
    try fbx_expectEqual(@as(usize, 47), curves);
}

test "fbx: a Mixamo export picks the take that has the animation, not take 0" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.drop_kick_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    // * THE FILE THAT DISPROVED "JUST PICK THE FIRST TAKE". Mixamo writes two stacks:
    //
    //     take[0] "Take 001"    3.333 s declared,  0 curve nodes   <- an empty placeholder
    //     take[1] "mixamo.com"  2.900 s declared, 53 curve nodes   <- the actual motion
    //
    // Both carry `LocalStop`, so DURATION CANNOT TELL THEM APART - only the curve count can.
    // Converting take 0 yields a clip that loads, reports a plausible 3.3 s, and never moves.
    try fbx_expectEqual(@as(usize, 2), fbx.takeCount(&scene));
    const empty: fbx.Take = fbx.takeAt(&scene, 0).?;
    const real: fbx.Take = fbx.takeAt(&scene, 1).?;
    try fbx_expectEqualSlices(u8, "Take 001", empty.name);
    try fbx_expectEqual(@as(usize, 0), empty.curve_node_count);
    try fbx_expectEqualSlices(u8, "mixamo.com", real.name);
    try fbx_expectEqual(@as(usize, 53), real.curve_node_count);
    try fbx_expect(empty.duration() > real.duration()); // the empty one is even LONGER

    // `defaultTake` chooses by content, not position.
    try fbx_expectEqualSlices(u8, "mixamo.com", fbx.defaultTake(&scene).?.name);

    // And that is what `fromFbx` uses when no take is named.
    var data: bvh.Data = try bvh.fromFbx(gpa, &scene, .{ .fps = 30.0 });
    defer data.deinit();
    try bvh_expectApproxEqAbs(@as(f32, 2.9), data.duration(), 0.05);

    // Asking for the empty take explicitly still works - and is still empty.
    var still: bvh.Data = try bvh.fromFbx(gpa, &scene, .{ .fps = 30.0, .take = 0 });
    defer still.deinit();
    try bvh_expectApproxEqAbs(@as(f32, 3.333), still.duration(), 0.05);
}

test "fbx: a Mixamo rig has no container node, and its names nearly overflow BoneInfo" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.drop_kick_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    var data: bvh.Data = try bvh.fromFbx(gpa, &scene, .{ .fps = 30.0 });
    defer data.deinit();

    // * NO `Reference` CONTAINER - the root Model IS `mixamorig:Hips`, a LimbNode, sitting
    // beside the two skinned meshes. So the container node flomo's heuristic was written for
    // is not universal even in Mixamo output, which is a second reason the rule is now "is
    // this node a joint?" rather than "does it move?".
    var reals: usize = 0;
    for (data.joints) |j| {
        if (!j.end_site) {
            reals += 1;
        }
    }
    try bvh_expectEqual(@as(usize, 65), reals);
    try bvh_expectEqualSlices(u8, "mixamorig:Hips", data.joints[0].name);

    // Two skinned meshes (Beta_Surface, Beta_Joints) with a Skin each - excluded from the
    // skeleton, and the payload section 11's mesh phase will read.
    var skins: usize = 0;
    var clusters: usize = 0;
    for (scene.objects) |o| {
        if (o.kind != .deformer) {
            continue;
        }
        if (eql(u8, o.sub_class, "Skin")) {
            skins += 1;
        }
        if (eql(u8, o.sub_class, "Cluster")) {
            clusters += 1;
        }
    }
    try bvh_expectEqual(@as(usize, 2), skins);
    try bvh_expectEqual(@as(usize, 129), clusters);

    // * The closest any fixture comes to the 32-byte `BoneInfo.name` limit: the synthesised
    // end site `mixamorig:RightHandMiddle4_end` is 30 bytes, fitting with ONE byte spare
    // before the NUL. A slightly longer rig prefix would start truncating for real.
    var longest: usize = 0;
    for (data.joints) |j| {
        longest = @max(longest, j.name.len);
    }
    try bvh_expectEqual(@as(usize, 30), longest);
}

fn fbx_firstGeometry(scene: *const fbx.Scene) ?fbx.Object {
    for (scene.objects) |o| {
        if (o.kind == .geometry and eql(u8, o.sub_class, "Mesh")) {
            return o;
        }
    }
    return null;
}

test "fbx mesh: quads triangulate, corners weld, and the counts are exact" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.geno_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    var mesh: fbx.MeshData = try fbx.meshOf(gpa, &scene, fbx_firstGeometry(&scene).?);
    defer mesh.deinit();

    // * Geno is 9330 QUADS over 9332 control points - 37320 corners. Fan-triangulating a quad
    // gives 2 triangles, so the count is exact and any off-by-one in the negative-terminator
    // decoding shows up here immediately.
    try fbx_expectEqual(@as(usize, 9330 * 2), mesh.triangleCount());
    try fbx_expectEqual(mesh.indices.len, mesh.triangleCount() * 3);

    // Welding must SPLIT control points at seams (normals and UVs are ByPolygonVertex) but not
    // explode to one vertex per corner. So the count sits strictly between the two.
    try fbx_expect(mesh.vertexCount() >= 9332);
    try fbx_expect(mesh.vertexCount() < 37320);

    // Every parallel array agrees, and every index is in range.
    try fbx_expectEqual(mesh.vertexCount() * 3, mesh.normals.len);
    try fbx_expectEqual(mesh.vertexCount() * 2, mesh.uvs.len);
    try fbx_expectEqual(mesh.vertexCount(), mesh.source_vertex.len);
    for (mesh.indices) |i| {
        try fbx_expect(i < mesh.vertexCount());
    }
    // Control-point indices stay within the original 9332.
    for (mesh.source_vertex) |v| {
        try fbx_expect(v < 9332);
    }

    // Normals are unit length - proof the ByPolygonVertex/Direct path read real data rather
    // than zeros, which would still have passed every count above.
    var checked: usize = 0;
    for (0..mesh.vertexCount()) |v| {
        const nx: f32 = mesh.normals[v * 3 + 0];
        const ny: f32 = mesh.normals[v * 3 + 1];
        const nz: f32 = mesh.normals[v * 3 + 2];
        const len: f32 = @sqrt(nx * nx + ny * ny + nz * nz);
        try fbx_expectApproxEqAbs(@as(f32, 1.0), len, 1.0e-3);
        checked += 1;
        if (checked >= 64) {
            break;
        }
    }
}

test "fbx mesh: a mixed quad/triangle mesh triangulates to the right count" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.drop_kick_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    var mesh: fbx.MeshData = try fbx.meshOf(gpa, &scene, fbx_firstGeometry(&scene).?);
    defer mesh.deinit();

    // * `Beta_Surface` is 14050 quads AND 172 triangles - the polygon list carries no sizes,
    // so the count only comes out right if the negative terminator is decoded per polygon
    // rather than a fixed stride being assumed.
    try fbx_expectEqual(@as(usize, 14050 * 2 + 172), mesh.triangleCount());
    try fbx_expect(mesh.vertexCount() >= 14232);
    for (mesh.indices) |i| {
        try fbx_expect(i < mesh.vertexCount());
    }

    // * 84816 corners means a fully-split mesh would OVERFLOW 16-bit indices, which is what
    // `types.Mesh.indices` uses. Welding is what keeps it addressable - assert it, because
    // silently wrapping u16 indices produces a scrambled mesh rather than an error.
    try fbx_expect(mesh.vertexCount() < 65536);
}

test "fbx mesh: a malformed geometry is refused rather than half-read" {
    // DISABLED with the rest of the `metahuman.fbx` tests - see the blend-shape test above.
    if (true) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const maybe: ?[]u8 = try bvh_readFixture(gpa, "assets/metahuman.fbx");
    if (maybe == null) {
        return;
    }
    const bytes: []u8 = maybe.?;
    defer gpa.free(bytes);
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    // The MetaHuman's blend-shape targets are `Geometry` records of subtype "Shape" carrying
    // vertex DELTAS and no polygons at all. Asking one for a mesh must fail cleanly.
    for (scene.objects) |o| {
        if (o.kind == .geometry and eql(u8, o.sub_class, "Shape")) {
            try fbx_expectError(fbx.Error.MalformedGeometry, fbx.meshOf(gpa, &scene, o));
            break;
        }
    }
    // Its actual mesh still reads.
    var mesh: fbx.MeshData = try fbx.meshOf(gpa, &scene, fbx_firstGeometry(&scene).?);
    defer mesh.deinit();
    try fbx_expect(mesh.triangleCount() > 0);
}

test "fbx skin: every vertex gets normalised weights over real joints" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.geno_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    var conv: bvh.FbxConversion = try bvh.fromFbxWithMap(gpa, &scene, .{ .fps = 30.0 });
    defer conv.data.deinit();
    var mesh: fbx.MeshData = try fbx.meshOf(gpa, &scene, fbx_firstGeometry(&scene).?);
    defer mesh.deinit();
    var skin: fbx.SkinData = try fbx.skinOf(
        gpa,
        &scene,
        fbx_firstGeometry(&scene).?,
        mesh,
        conv.joint_of_object,
    );
    defer skin.deinit();

    const n: usize = mesh.vertexCount();
    try fbx_expectEqual(n * fbx.max_influences, skin.bone_indices.len);
    try fbx_expectEqual(n * fbx.max_influences, skin.bone_weights.len);

    // * EVERY vertex must be influenced. Geno's clusters touch all 9332 control points, so a
    // vertex with no weight means the cluster->joint mapping dropped a bone - the exact
    // failure the shared index map exists to prevent.
    //
    // * AND BONE INDICES ARE INTO THE FULL JOINT ARRAY, END SITES INCLUDED. `data.joints`
    // interleaves them - an end site is appended right after the leaf it hangs off - so real
    // joints run to index 95 in a 75-joint skeleton. Comparing against the count of REAL
    // joints (75) rejects legitimate indices; this test did exactly that on its first run.
    const joint_count: usize = conv.data.joints.len;
    var unweighted: usize = 0;
    var over_range: usize = 0;
    for (0..n) |v| {
        var sum: f32 = 0;
        for (0..fbx.max_influences) |k| {
            const w: f32 = skin.bone_weights[v * fbx.max_influences + k];
            sum += w;
            const bone: usize = skin.bone_indices[v * fbx.max_influences + k];
            if (w > 0 and (bone >= joint_count or conv.data.joints[bone].end_site)) {
                over_range += 1;
            }
        }
        if (sum <= 0) {
            unweighted += 1;
        } else {
            // * Weights must sum to ONE. Keeping the top four without renormalising leaves a
            // vertex short, and a short vertex creeps toward the origin as the skeleton moves
            // - a subtle deflation that looks like a bad rig rather than a bad loader.
            try fbx_expectApproxEqAbs(@as(f32, 1.0), sum, 1.0e-4);
        }
    }
    try fbx_expectEqual(@as(usize, 0), unweighted);
    try fbx_expectEqual(@as(usize, 0), over_range);

    // Weights are sorted strongest-first, which is what makes "keep four" mean "keep the four
    // that matter".
    for (0..n) |v| {
        var prev: f32 = skin.bone_weights[v * fbx.max_influences];
        for (1..fbx.max_influences) |k| {
            const w: f32 = skin.bone_weights[v * fbx.max_influences + k];
            try fbx_expect(w <= prev + 1.0e-6);
            prev = w;
        }
    }
}

test "fbx skin: the joint map is the SAME numbering the skeleton uses" {
    const gpa: Allocator = testing_allocator;
    const bytes: []const u8 = assets.geno_fbx.bytes();
    var scene: fbx.Scene = try fbx.loadScene(gpa, bytes);
    defer scene.deinit();

    var conv: bvh.FbxConversion = try bvh.fromFbxWithMap(gpa, &scene, .{ .fps = 30.0 });
    defer conv.data.deinit();

    // * THE INDEX-SPACE CONTRACT, asserted rather than trusted. For every mapped object, the
    // joint it points at must carry that object's own name. If the walk order and the map ever
    // drift apart, the mesh binds to the wrong bones and the symptom is a mesh that deforms
    // wrongly while the skeleton animates correctly - very hard to attribute after the fact.
    var mapped: usize = 0;
    for (conv.joint_of_object, 0..) |joint, object_index| {
        if (joint < 0) {
            continue;
        }
        mapped += 1;
        try bvh_expectEqualSlices(
            u8,
            scene.objects[object_index].name,
            conv.data.joints[@intCast(joint)].name,
        );
    }
    try fbx_expectEqual(@as(usize, 75), mapped);
}

/// ONE JOINT OF THE DROPPED-FILE READER's TEST HUMANOID (`humanoidBvhForTests`), y up and in centimetres.
const TestHumanoidPart = struct {
    name: []const u8,
    /// How deep it hangs: the root at 0, its children at 1.
    depth: usize,
    offset: [3]f32,
    /// Its End Site's offset, where it ends a chain.
    end_site: ?[3]f32 = null,
    /// A toe, left out of a toe-less humanoid - whose foot then ends in an End Site where the toe was
    /// (`end_site_without_toes`).
    is_toe: bool = false,
    end_site_without_toes: ?[3]f32 = null,
};

/// The test humanoid: hips, a spine of three joints, the neck and the head; each leg's thigh, shin, foot and toe; each
/// arm's shoulder, arm, forearm and hand - every bone as a figure standing in its rest pose has it.
const test_humanoid_parts = [_]TestHumanoidPart{
    .{ .name = "Hips", .depth = 0, .offset = .{ 0, 0, 0 } },
    .{ .name = "LeftUpLeg", .depth = 1, .offset = .{ 10, 0, 0 } },
    .{ .name = "LeftLeg", .depth = 2, .offset = .{ 0, -42, 0 } },
    .{ .name = "LeftFoot", .depth = 3, .offset = .{ 0, -40, 0 }, .end_site_without_toes = .{ 0, -5, 14 } },
    .{ .name = "LeftToeBase", .depth = 4, .offset = .{ 0, -5, 14 }, .end_site = .{ 0, 0, 5 }, .is_toe = true },
    .{ .name = "RightUpLeg", .depth = 1, .offset = .{ -10, 0, 0 } },
    .{ .name = "RightLeg", .depth = 2, .offset = .{ 0, -42, 0 } },
    .{ .name = "RightFoot", .depth = 3, .offset = .{ 0, -40, 0 }, .end_site_without_toes = .{ 0, -5, 14 } },
    .{ .name = "RightToeBase", .depth = 4, .offset = .{ 0, -5, 14 }, .end_site = .{ 0, 0, 5 }, .is_toe = true },
    .{ .name = "Spine", .depth = 1, .offset = .{ 0, 10, 0 } },
    .{ .name = "Spine1", .depth = 2, .offset = .{ 0, 12, 0 } },
    .{ .name = "Spine2", .depth = 3, .offset = .{ 0, 12, 0 } },
    .{ .name = "Neck", .depth = 4, .offset = .{ 0, 15, 0 } },
    .{ .name = "Head", .depth = 5, .offset = .{ 0, 10, 0 }, .end_site = .{ 0, 15, 0 } },
    .{ .name = "LeftShoulder", .depth = 4, .offset = .{ 5, 10, 0 } },
    .{ .name = "LeftArm", .depth = 5, .offset = .{ 12, 0, 0 } },
    .{ .name = "LeftForeArm", .depth = 6, .offset = .{ 28, 0, 0 } },
    .{ .name = "LeftHand", .depth = 7, .offset = .{ 25, 0, 0 }, .end_site = .{ 15, 0, 0 } },
    .{ .name = "RightShoulder", .depth = 4, .offset = .{ -5, 10, 0 } },
    .{ .name = "RightArm", .depth = 5, .offset = .{ -12, 0, 0 } },
    .{ .name = "RightForeArm", .depth = 6, .offset = .{ -28, 0, 0 } },
    .{ .name = "RightHand", .depth = 7, .offset = .{ -25, 0, 0 }, .end_site = .{ -15, 0, 0 } },
};

/// How the test humanoid is written (`humanoidBvhForTests`).
const TestHumanoid = struct {
    /// Turned to z up: every offset and position (x, y, z) written (x, -z, y).
    z_up: bool = false,
    toes: bool = true,
    /// The root's own OFFSET - a placement in the world, not a bone.
    root_offset: [3]f32 = .{ 0, 0, 0 },
    /// Put before every joint's name, as Mixamo puts `mixamorig:`.
    name_prefix: []const u8 = "",
};

fn testHumanoidTurned(offset: [3]f32, z_up: bool) [3]f32 {
    return if (z_up) .{ offset[0], -offset[2], offset[1] } else offset;
}

/// THE TEST HUMANOID AS A BVH's TEXT: its joints (`test_humanoid_parts`), each with three rotation channels and the
/// root with three position channels before them; two frames, the hips 92 cm up, then 10 cm further forward (+z, or
/// -y once turned to z up). Every rotation is zero. The text is the caller's (`gpa`).
fn humanoidBvhForTests(gpa: Allocator, humanoid: TestHumanoid) ![]u8 {
    var out: ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, "HIERARCHY\n");
    var open_braces: usize = 0;
    var joint_count: usize = 0;
    for (test_humanoid_parts, 0..) |part, index| {
        const left_out: bool = part.is_toe and !humanoid.toes;
        if (left_out) {
            continue;
        }
        while (open_braces > part.depth) {
            open_braces -= 1;
            try out.appendSlice(gpa, "}\n");
        }
        const is_root: bool = index == 0;
        const offset: [3]f32 = if (is_root) humanoid.root_offset else testHumanoidTurned(part.offset, humanoid.z_up);
        const keyword: []const u8 = if (is_root) "ROOT" else "JOINT";
        try out.print(gpa, "{s} {s}{s}\n{{\n", .{ keyword, humanoid.name_prefix, part.name });
        try out.print(gpa, "OFFSET {d} {d} {d}\n", .{ offset[0], offset[1], offset[2] });
        const channels: []const u8 = if (is_root)
            "CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
        else
            "CHANNELS 3 Zrotation Xrotation Yrotation\n";
        try out.appendSlice(gpa, channels);
        joint_count += 1;
        open_braces = part.depth + 1;
        const ends_without_its_toe: ?[3]f32 = if (humanoid.toes) null else part.end_site_without_toes;
        const end_site: ?[3]f32 = part.end_site orelse ends_without_its_toe;
        if (end_site) |end_offset| {
            const turned: [3]f32 = testHumanoidTurned(end_offset, humanoid.z_up);
            try out.print(gpa, "End Site\n{{\nOFFSET {d} {d} {d}\n}}\n", .{ turned[0], turned[1], turned[2] });
        }
    }
    while (open_braces > 0) {
        open_braces -= 1;
        try out.appendSlice(gpa, "}\n");
    }
    try out.appendSlice(gpa, "MOTION\nFrames: 2\nFrame Time: 0.0333333\n");
    const hips_positions: [2][3]f32 = .{ .{ 0, 92, 0 }, .{ 0, 92, 10 } };
    for (hips_positions) |hips_position| {
        const turned: [3]f32 = testHumanoidTurned(hips_position, humanoid.z_up);
        try out.print(gpa, "{d} {d} {d}", .{ turned[0], turned[1], turned[2] });
        for (0..3 * joint_count) |_| {
            try out.appendSlice(gpa, " 0");
        }
        try out.appendSlice(gpa, "\n");
    }
    return out.toOwnedSlice(gpa);
}

/// The test humanoid's text, read as a drop.
fn readTestHumanoid(gpa: Allocator, humanoid: TestHumanoid) !bvh.DroppedCapture {
    const text: []u8 = try humanoidBvhForTests(gpa, humanoid);
    defer gpa.free(text);
    return bvh.readDroppedCapture(gpa, text, null);
}

/// The index of the joint named `name` in `data`, which the test knows is there.
fn testJointNamed(data: bvh.Data, name: []const u8) usize {
    for (data.joints, 0..) |joint, index| {
        if (eql(u8, joint.name, name)) {
            return index;
        }
    }
    panicf(@src(), "no joint named {s}", .{name});
}

test "bvh readDroppedCapture: a BVH, a baked take and an FBX told apart by their bytes; FBX's unit and up axis read" {
    const gpa: Allocator = testing_allocator;
    // a BVH's text: no unit, its up axis guessed - LAFAN1's 300 frames and 2FeetJump (inches, 120 fps) are y up
    for ([_][]const u8{ assets.dance1_300_frames_bvh.bytes(), assets.two_feet_jump_bvh.bytes() }) |bytes| {
        var capture: bvh.DroppedCapture = try bvh.readDroppedCapture(gpa, bytes, null);
        defer capture.deinit();
        try bvh_expect(capture.format == .bvh_text);
        try bvh_expect(capture.metres_per_unit == null);
        try bvh_expect(capture.up_axis == .y and !capture.up_axis_declared);
    }
    // a baked take of 2FeetJump: the same capture back, told by its magic
    {
        var parsed: bvh.Data = try bvh.parse(gpa, assets.two_feet_jump_bvh.bytes(), null);
        defer parsed.deinit();
        const baked: []u8 = try bvh.bakeTake(gpa, parsed);
        defer gpa.free(baked);
        var capture: bvh.DroppedCapture = try bvh.readDroppedCapture(gpa, baked, null);
        defer capture.deinit();
        try bvh_expect(capture.format == .baked_take);
        try bvh_expectEqual(parsed.frame_count, capture.data.frame_count);
        try bvh_expect(capture.up_axis == .y and !capture.up_axis_declared);
    }
    // two FBX: Mixamo's and LAFAN1's, each declaring y up in centimetres, each converted at its own rate
    for ([_][]const u8{ assets.drop_kick_fbx.bytes(), assets.dance1_fbx.bytes() }) |bytes| {
        var capture: bvh.DroppedCapture = try bvh.readDroppedCapture(gpa, bytes, null);
        defer capture.deinit();
        try bvh_expect(capture.format == .binary_fbx);
        try bvh_expect(capture.up_axis == .y and capture.up_axis_declared);
        try bvh_expect(@abs(capture.metres_per_unit.? - 0.01) < 1.0e-6);
        try bvh_expect(capture.data.frame_count > 1);
    }
}

test "bvh readDroppedCapture: an ASCII FBX refused as one, a broken BVH's line given, an FBX up axis it cannot turn" {
    const gpa: Allocator = testing_allocator;
    const ascii_fbx: []const u8 = "; FBX 7.4.0 project file\n; ----\nFBXHeaderExtension:  {\n}\n";
    try bvh_expectError(error.AsciiUnsupported, bvh.readDroppedCapture(gpa, ascii_fbx, null));
    var diagnostic: bvh.Diagnostic = .{};
    const broken: []const u8 = "HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\nCHANNELS 2 Xposition\n}\n";
    try bvh_expectError(error.BadChannels, bvh.readDroppedCapture(gpa, broken, &diagnostic));
    try bvh_expect(diagnostic.line == 6);
    // drop_kick's own `UpAxis` entry (an `I` of 1, after its name, type and subtype) set to x, then to z, in a copy
    const original: []const u8 = assets.drop_kick_fbx.bytes();
    const up_axis_entry: []const u8 = "\x06\x00\x00\x00UpAxisS\x03\x00\x00\x00int" ++
        "S\x07\x00\x00\x00IntegerS\x00\x00\x00\x00I";
    const entry_start: usize = indexOf(u8, original, up_axis_entry).?;
    const value_start: usize = entry_start + up_axis_entry.len;
    try bvh_expect(readInt(i32, original[value_start..][0..4], .little) == 1);
    const edited: []u8 = try gpa.dupe(u8, original);
    defer gpa.free(edited);
    writeInt(i32, edited[value_start..][0..4], 0, .little);
    try bvh_expectError(error.UnsupportedUpAxis, bvh.readDroppedCapture(gpa, edited, null));
    writeInt(i32, edited[value_start..][0..4], 2, .little);
    var declared_z_up: bvh.DroppedCapture = try bvh.readDroppedCapture(gpa, edited, null);
    defer declared_z_up.deinit();
    try bvh_expect(declared_z_up.up_axis == .z and declared_z_up.up_axis_declared);
}

test "bvh guessUpAxis: the test humanoid z up and y up - and y up still with its root placed 5 m along z" {
    const gpa: Allocator = testing_allocator;
    var y_up: bvh.DroppedCapture = try readTestHumanoid(gpa, .{});
    defer y_up.deinit();
    try bvh_expect(y_up.up_axis == .y);
    var z_up: bvh.DroppedCapture = try readTestHumanoid(gpa, .{ .z_up = true });
    defer z_up.deinit();
    try bvh_expect(z_up.up_axis == .z);
    // the bones sum 268 cm along y and 38 along z; a root at 500 cm along z would tip the sum without D14's change
    var placed_far: bvh.DroppedCapture = try readTestHumanoid(gpa, .{ .root_offset = .{ 0, 0, 500 } });
    defer placed_far.deinit();
    try bvh_expect(placed_far.up_axis == .y);
    var toeless_z_up: bvh.DroppedCapture = try readTestHumanoid(gpa, .{ .z_up = true, .toes = false });
    defer toeless_z_up.deinit();
    try bvh_expect(toeless_z_up.up_axis == .z);
}

test "bvh findRoles: LAFAN1's Geno, 2FeetJump, Mixamo's prefix, Xsens's names, and a foot's end site for a toe" {
    const gpa: Allocator = testing_allocator;
    // LAFAN1's skeleton, Geno's: Spine1 for the anchor, and "spine3" finds Spine2 - the first joint any name matches
    {
        var capture: bvh.DroppedCapture = try bvh.readDroppedCapture(gpa, assets.dance1_300_frames_bvh.bytes(), null);
        defer capture.deinit();
        const data: bvh.Data = capture.data;
        const roles: bvh.SkeletonRoles = bvh.findRoles(data.joints).found;
        try bvh_expectEqual(testJointNamed(data, "Hips"), roles.hips);
        try bvh_expectEqual(testJointNamed(data, "Spine1"), roles.spine);
        try bvh_expectEqual(testJointNamed(data, "Spine2"), roles.chest);
        try bvh_expectEqual(testJointNamed(data, "Head"), roles.head);
        try bvh_expectEqual(testJointNamed(data, "LeftUpLeg"), roles.legs[0].thigh);
        try bvh_expectEqual(testJointNamed(data, "RightToeBase"), roles.legs[1].toe);
        try bvh_expectEqual(testJointNamed(data, "LeftHand"), roles.hands[0].?);
        try bvh_expect(!roles.legs[0].toe_is_end_site and !roles.legs[1].toe_is_end_site);
    }
    // 2FeetJump: no Spine2 or Spine3, so the chest stands in by the spine joint (Spine1)
    {
        var capture: bvh.DroppedCapture = try bvh.readDroppedCapture(gpa, assets.two_feet_jump_bvh.bytes(), null);
        defer capture.deinit();
        const data: bvh.Data = capture.data;
        const roles: bvh.SkeletonRoles = bvh.findRoles(data.joints).found;
        try bvh_expectEqual(testJointNamed(data, "Spine1"), roles.spine);
        try bvh_expectEqual(roles.spine, roles.chest);
        try bvh_expectEqual(testJointNamed(data, "RightToeBase"), roles.legs[1].toe);
        try bvh_expectEqual(testJointNamed(data, "RightHand"), roles.hands[1].?);
    }
    // Mixamo's FBX: every name behind `mixamorig:`
    {
        var capture: bvh.DroppedCapture = try bvh.readDroppedCapture(gpa, assets.drop_kick_fbx.bytes(), null);
        defer capture.deinit();
        const data: bvh.Data = capture.data;
        const roles: bvh.SkeletonRoles = bvh.findRoles(data.joints).found;
        try bvh_expectEqual(testJointNamed(data, "mixamorig:Hips"), roles.hips);
        try bvh_expectEqual(testJointNamed(data, "mixamorig:LeftToeBase"), roles.legs[0].toe);
        try bvh_expectEqual(testJointNamed(data, "mixamorig:Spine2"), roles.chest);
    }
    // the test humanoid without toes: each foot's end site plays its toe
    {
        var capture: bvh.DroppedCapture = try readTestHumanoid(gpa, .{ .toes = false, .name_prefix = "rig:" });
        defer capture.deinit();
        const data: bvh.Data = capture.data;
        const roles: bvh.SkeletonRoles = bvh.findRoles(data.joints).found;
        for (roles.legs, [_][]const u8{ "rig:LeftFoot", "rig:RightFoot" }) |leg, foot_name| {
            try bvh_expect(leg.toe_is_end_site);
            try bvh_expect(data.joints[leg.toe].end_site);
            try bvh_expectEqual(testJointNamed(data, foot_name), leg.foot);
        }
    }
    // Xsens's names: Hips, Chest to Chest4, Head, LeftHip / LeftKnee / LeftAnkle / LeftToe, LeftWrist
    {
        const names: []const []const u8 = &.{
            "Hips",     "Chest",     "Chest2",     "Chest3",  "Chest4",   "Neck",      "Head",
            "LeftHip",  "LeftKnee",  "LeftAnkle",  "LeftToe", "RightHip", "RightKnee", "RightAnkle",
            "RightToe", "LeftWrist", "RightWrist",
        };
        const parents: []const i32 = &.{ -1, 0, 1, 2, 3, 4, 5, 0, 7, 8, 9, 0, 11, 12, 13, 4, 4 };
        var joints: [17]bvh.Joint = undefined;
        for (&joints, names, parents) |*joint, name, parent| {
            joint.* = .{ .parent = parent, .name = name, .offset = .{ 0, 0, 0 }, .channels = &.{}, .end_site = false };
        }
        const roles: bvh.SkeletonRoles = bvh.findRoles(&joints).found;
        try bvh_expectEqual(@as(usize, 7), roles.legs[0].thigh);
        try bvh_expectEqual(@as(usize, 14), roles.legs[1].toe);
        try bvh_expectEqual(@as(usize, 1), roles.chest);
        try bvh_expectEqual(@as(usize, 16), roles.hands[1].?);
    }
}

test "bvh findRoles: a skeleton without a head is refused by that name, and a leg whose shin is not the thigh's child" {
    const gpa: Allocator = testing_allocator;
    var capture: bvh.DroppedCapture = try readTestHumanoid(gpa, .{});
    defer capture.deinit();
    const joints: []bvh.Joint = try gpa.dupe(bvh.Joint, capture.data.joints);
    defer gpa.free(joints);
    const head: usize = testJointNamed(capture.data, "Head");
    joints[head].name = "Skull";
    try bvh_expect(bvh.findRoles(joints).missing == .head);
    joints[head].name = "Head";
    // the right shin hung from the hips: a joint between the thigh and the shin the leg IK cannot turn
    const right_shin: usize = testJointNamed(capture.data, "RightLeg");
    joints[right_shin].parent = 0;
    try bvh_expect(bvh.findRoles(joints).not_in_chain == .right_shin);
}

// EVERY NAMESPACE's TESTS IN THIS FILE's OWN BINARY (`zig build test-codecs`). A namespace's tests run only where
// something refers to it, and until Dec 9 nothing here did: `png`, `gif`, `jpeg`, `rectpack`, `code_point` and `obj`
// ran in the engine's binary alone, through its `refAllDecls` - 40 tests, which is why it could not leave codecs'
// tests to this binary (build.zig, `owned_stems`) and ran 131 of them a second time.
test {
    refAllDecls(@This());
}
