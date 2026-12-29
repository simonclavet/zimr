//! lint:alias system_font
//! src/system_font.zig - lazy native OS system font fallback loader and rasterizer for glyphs absent from
//! embedded TTFs (Simplified Chinese, Traditional Chinese TW/HK, Japanese, Korean, and extra Unicode symbols).
//!
//! Pure Zig with zero external dependencies: reads regional system TTF/TTC/OTF files on demand (never touched
//! for scripts already covered by the app's embedded TTFs), shares one `.ttc` buffer across regional subfaces,
//! and rasterizes through `codecs.truetype` into `GlyphAtlas`. On Web targets (`host.is_web`), every entry point
//! compiles away to null because the browser platform handles fallback glyphs via 2D `<canvas>`.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const bufPrint = std.fmt.bufPrint;
const eql = std.mem.eql;
const expect = std.testing.expect;
const readInt = std.mem.readInt;
const testing_allocator = std.testing.allocator;
const codecs = @import("codecs.zig");
const contract = @import("platform/contract.zig");
const host = @import("host.zig");
const native_os = @import("native_os.zig");
const zm = @import("zm");
const _f32 = zm._f32;

const truetype = codecs.truetype;
pub const ScriptHint = contract.ScriptHint;

const script_count: usize = @typeInfo(ScriptHint).@"enum".field_names.len;
const max_cached_files: usize = 8;
const max_faces_per_script: usize = 3;
const max_font_file_bytes: usize = 64 * 1024 * 1024;

/// A resolved glyph from a native OS fallback font face.
pub const ResolvedGlyph = struct {
    tt: *const truetype.Font,
    glyph_id: truetype.GlyphIndex,
    advance_units: i16,
    height_units: f32,

    /// Pen advance in pixels when drawn at `size_px`.
    pub fn advancePx(self: ResolvedGlyph, size_px: f32) f32 {
        return _f32(self.advance_units) * (size_px / self.height_units);
    }
};

const LoadedFile = struct {
    path_buf: [256]u8 = @splat(0),
    path_len: usize = 0,
    bytes: []u8 = &.{},

    fn path(self: *const LoadedFile) []const u8 {
        return self.path_buf[0..self.path_len];
    }
};

const ParsedFace = struct {
    tt: truetype.Font,
    height_units: f32,
};

const ScriptSlot = struct {
    loaded: bool = false,
    faces: [max_faces_per_script]ParsedFace = undefined,
    face_len: usize = 0,
};

const Candidate = struct {
    path: []const u8,
    ttc_name_needle: []const u8 = "",
    default_face_index: u32 = 0,
};

/// Return true if UTF-16BE string `utf16_bytes` contains ASCII substring `needle`.
fn utf16BeContainsAscii(utf16_bytes: []const u8, needle: []const u8) bool {
    if (needle.len == 0) {
        return true;
    }
    const char_count: usize = utf16_bytes.len / 2;
    if (char_count < needle.len) {
        return false;
    }
    var start: usize = 0;
    while (start + needle.len <= char_count) : (start += 1) {
        var matched: bool = true;
        for (needle, 0..) |ch, k| {
            const pos: usize = (start + k) * 2;
            if (utf16_bytes[pos] != 0 or utf16_bytes[pos + 1] != ch) {
                matched = false;
                break;
            }
        }
        if (matched) {
            return true;
        }
    }
    return false;
}

/// Inspect the OpenType `name` table of face `face_index` inside `bytes` to see whether its full font name
/// (nameID 4, Microsoft platform 3, UTF-16BE) contains ASCII substring `needle`.
fn faceNameContains(bytes: []const u8, face_index: u32, needle: []const u8) bool {
    if (bytes.len < 12) {
        return false;
    }
    const sfnt_off: usize = blk: {
        if (eql(u8, bytes[0..4], "ttcf")) {
            const num_fonts: u32 = readInt(u32, bytes[8..12], .big);
            if (face_index >= num_fonts) {
                return false;
            }
            const entry_off: usize = 12 + @as(usize, face_index) * 4;
            if (entry_off + 4 > bytes.len) {
                return false;
            }
            break :blk readInt(u32, bytes[entry_off..][0..4], .big);
        }
        if (face_index != 0) {
            return false;
        }
        break :blk 0;
    };
    if (sfnt_off + 12 > bytes.len) {
        return false;
    }
    const tables_len: u16 = readInt(u16, bytes[sfnt_off + 4 ..][0..2], .big);
    if (sfnt_off + 12 + @as(usize, tables_len) * 16 > bytes.len) {
        return false;
    }
    var name_off: usize = 0;
    var name_len: usize = 0;
    for (0..tables_len) |i| {
        const loc: usize = sfnt_off + 12 + 16 * i;
        if (eql(u8, bytes[loc..][0..4], "name")) {
            name_off = readInt(u32, bytes[loc + 8 ..][0..4], .big);
            name_len = readInt(u32, bytes[loc + 12 ..][0..4], .big);
            break;
        }
    }
    if (name_off == 0 or name_off + 6 > bytes.len or name_off + name_len > bytes.len) {
        return false;
    }
    const count: u16 = readInt(u16, bytes[name_off + 2 ..][0..2], .big);
    const storage_off: usize = name_off + readInt(u16, bytes[name_off + 4 ..][0..2], .big);
    if (name_off + 6 + @as(usize, count) * 12 > bytes.len) {
        return false;
    }
    for (0..count) |j| {
        const rec: usize = name_off + 6 + j * 12;
        const pid: u16 = readInt(u16, bytes[rec..][0..2], .big);
        const nid: u16 = readInt(u16, bytes[rec + 6 ..][0..2], .big);
        if (pid != 3 or (nid != 4 and nid != 1)) {
            continue;
        }
        const rec_len: usize = readInt(u16, bytes[rec + 8 ..][0..2], .big);
        const rec_off: usize = storage_off + readInt(u16, bytes[rec + 10 ..][0..2], .big);
        if (rec_off + rec_len > bytes.len) {
            continue;
        }
        if (utf16BeContainsAscii(bytes[rec_off .. rec_off + rec_len], needle)) {
            return true;
        }
    }
    return false;
}

/// Find the best face index in `bytes` matching `needle` (if non-empty), otherwise `fallback_index`.
fn chooseTtcFaceIndex(bytes: []const u8, needle: []const u8, fallback_index: u32) u32 {
    const count: u32 = truetype.fontCount(bytes);
    if (count <= 1) {
        return 0;
    }
    if (needle.len > 0) {
        var idx: u32 = 0;
        while (idx < count) : (idx += 1) {
            if (faceNameContains(bytes, idx, needle)) {
                return idx;
            }
        }
    }
    return if (fallback_index < count) fallback_index else 0;
}

const noto_debian: []const u8 = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc";
const noto_arch: []const u8 = "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc";
const noto_fedora: []const u8 = "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc";
const wqy_path: []const u8 = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc";
const ipag_path: []const u8 = "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf";
const dejavu_path: []const u8 = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf";

fn linuxCandidates(script: ScriptHint) []const Candidate {
    return switch (script) {
        .zh_hans => &.{
            .{ .path = noto_debian, .ttc_name_needle = "CJK SC", .default_face_index = 2 },
            .{ .path = noto_arch, .ttc_name_needle = "CJK SC", .default_face_index = 2 },
            .{ .path = noto_fedora, .ttc_name_needle = "CJK SC", .default_face_index = 2 },
            .{ .path = wqy_path, .default_face_index = 0 },
            .{ .path = ipag_path, .default_face_index = 0 },
        },
        .zh_hant_tw => &.{
            .{ .path = noto_debian, .ttc_name_needle = "CJK TC", .default_face_index = 3 },
            .{ .path = noto_arch, .ttc_name_needle = "CJK TC", .default_face_index = 3 },
            .{ .path = noto_fedora, .ttc_name_needle = "CJK TC", .default_face_index = 3 },
            .{ .path = wqy_path, .default_face_index = 0 },
            .{ .path = ipag_path, .default_face_index = 0 },
        },
        .zh_hant_hk => &.{
            .{ .path = noto_debian, .ttc_name_needle = "CJK HK", .default_face_index = 4 },
            .{ .path = noto_arch, .ttc_name_needle = "CJK HK", .default_face_index = 4 },
            .{ .path = noto_fedora, .ttc_name_needle = "CJK HK", .default_face_index = 4 },
            .{ .path = wqy_path, .default_face_index = 0 },
            .{ .path = ipag_path, .default_face_index = 0 },
        },
        .ja => &.{
            .{ .path = noto_debian, .ttc_name_needle = "CJK JP", .default_face_index = 0 },
            .{ .path = noto_arch, .ttc_name_needle = "CJK JP", .default_face_index = 0 },
            .{ .path = noto_fedora, .ttc_name_needle = "CJK JP", .default_face_index = 0 },
            .{ .path = ipag_path, .default_face_index = 0 },
            .{ .path = wqy_path, .default_face_index = 0 },
        },
        .ko => &.{
            .{ .path = noto_debian, .ttc_name_needle = "CJK KR", .default_face_index = 1 },
            .{ .path = noto_arch, .ttc_name_needle = "CJK KR", .default_face_index = 1 },
            .{ .path = noto_fedora, .ttc_name_needle = "CJK KR", .default_face_index = 1 },
            .{ .path = wqy_path, .default_face_index = 0 },
        },
        .default => &.{
            .{ .path = noto_debian, .ttc_name_needle = "CJK SC", .default_face_index = 2 },
            .{ .path = noto_arch, .ttc_name_needle = "CJK SC", .default_face_index = 2 },
            .{ .path = wqy_path, .default_face_index = 0 },
            .{ .path = dejavu_path, .default_face_index = 0 },
        },
    };
}

fn windowsFontFilenames(script: ScriptHint) []const []const u8 {
    return switch (script) {
        .zh_hans => &.{ "msyh.ttc", "simhei.ttf", "simsun.ttc", "segoeui.ttf" },
        .zh_hant_tw => &.{ "msjh.ttc", "mingliu.ttc", "msyh.ttc", "segoeui.ttf" },
        .zh_hant_hk => &.{ "msjh.ttc", "mingliub.ttc", "msyh.ttc", "segoeui.ttf" },
        .ja => &.{ "YuGothR.ttc", "meiryo.ttc", "msgothic.ttc", "msyh.ttc", "segoeui.ttf" },
        .ko => &.{ "malgun.ttf", "gulim.ttc", "msyh.ttc", "segoeui.ttf" },
        .default => &.{ "msyh.ttc", "malgun.ttf", "YuGothR.ttc", "segoeui.ttf" },
    };
}

/// Process-lifetime (or test-scoped) cache of lazily loaded native OS fallback fonts.
pub const SystemFontCache = struct {
    files: [max_cached_files]LoadedFile = @splat(.{}),
    file_len: usize = 0,
    slots: [script_count]ScriptSlot = @splat(.{}),

    pub fn deinit(self: *SystemFontCache, gpa: Allocator) void {
        for (self.files[0..self.file_len]) |file| {
            if (file.bytes.len > 0) {
                gpa.free(file.bytes);
            }
        }
        self.* = .{};
    }

    fn loadOrGetFile(
        self: *SystemFontCache,
        gpa: Allocator,
        path: []const u8,
    ) ?[]const u8 {
        for (self.files[0..self.file_len]) |*file| {
            if (eql(u8, file.path(), path)) {
                return if (file.bytes.len > 0) file.bytes else null;
            }
        }
        if (self.file_len >= max_cached_files or path.len > self.files[0].path_buf.len) {
            return null;
        }
        const bytes_opt: ?[]u8 = native_os.readWhole(
            gpa,
            native_os.servicesIo(),
            path,
            max_font_file_bytes,
        ) catch null;
        const bytes: []u8 = bytes_opt orelse return null;
        var entry: LoadedFile = .{};
        @memcpy(entry.path_buf[0..path.len], path);
        entry.path_len = path.len;
        entry.bytes = bytes;
        self.files[self.file_len] = entry;
        self.file_len += 1;
        return bytes;
    }

    fn appendParsedFace(
        slot: *ScriptSlot,
        bytes: []const u8,
        needle: []const u8,
        default_face_index: u32,
    ) bool {
        if (slot.face_len >= max_faces_per_script) {
            return false;
        }
        const face_index: u32 = chooseTtcFaceIndex(bytes, needle, default_face_index);
        const tt: truetype.Font = truetype.loadFace(bytes, face_index) catch return false;
        const vm: truetype.VerticalMetrics = tt.verticalMetrics();
        const height_units: f32 = _f32(@as(i32, vm.ascent) - @as(i32, vm.descent));
        if (height_units <= 0.0) {
            return false;
        }
        slot.faces[slot.face_len] = .{
            .tt = tt,
            .height_units = height_units,
        };
        slot.face_len += 1;
        return true;
    }

    fn ensureScriptLoaded(
        self: *SystemFontCache,
        gpa: Allocator,
        script: ScriptHint,
    ) void {
        const slot: *ScriptSlot = &self.slots[@backingInt(script)];
        if (slot.loaded) {
            return;
        }
        slot.loaded = true;
        if (comptime host.kind == .web) {
            return;
        }
        if (comptime builtin.os.tag == .windows) {
            var win_dir_buf: [160]u8 = undefined;
            const win_dir: []const u8 = native_os.environmentVariable("WINDIR", &win_dir_buf) orelse "C:\\Windows";
            for (windowsFontFilenames(script)) |filename| {
                var path_buf: [256]u8 = undefined;
                const full_path: []const u8 = bufPrint(
                    &path_buf,
                    "{s}\\Fonts\\{s}",
                    .{ win_dir, filename },
                ) catch continue;
                const bytes: []const u8 = self.loadOrGetFile(gpa, full_path) orelse continue;
                _ = appendParsedFace(slot, bytes, "", 0);
                if (slot.face_len >= 2) {
                    break;
                }
            }
            return;
        }
        if (comptime builtin.os.tag == .linux) {
            for (linuxCandidates(script)) |cand| {
                const bytes: []const u8 = self.loadOrGetFile(gpa, cand.path) orelse continue;
                if (appendParsedFace(slot, bytes, cand.ttc_name_needle, cand.default_face_index)) {
                    // One primary CJK face + optional secondary fallback for full coverage.
                    if (slot.face_len >= 2) {
                        break;
                    }
                }
            }
            if (slot.face_len < max_faces_per_script) {
                if (self.loadOrGetFile(gpa, dejavu_path)) |dejavu| {
                    _ = appendParsedFace(slot, dejavu, "", 0);
                }
            }
        }
    }

    /// Resolve `codepoint` against the native OS fallback font chain for `script`.
    pub fn resolve(
        self: *SystemFontCache,
        gpa: Allocator,
        codepoint: u21,
        script: ScriptHint,
    ) ?ResolvedGlyph {
        if (comptime host.kind == .web) {
            return null;
        }
        self.ensureScriptLoaded(gpa, script);
        const slot: *const ScriptSlot = &self.slots[@backingInt(script)];
        for (slot.faces[0..slot.face_len]) |*parsed| {
            const gid: truetype.GlyphIndex = parsed.tt.codepointGlyphIndex(codepoint);
            if (gid != .notdef) {
                return .{
                    .tt = &parsed.tt,
                    .glyph_id = gid,
                    .advance_units = parsed.tt.glyphHMetrics(gid).advance_width,
                    .height_units = parsed.height_units,
                };
            }
        }
        return null;
    }

    /// Rasterize `codepoint` from the native OS fallback font for `script` into `coverage` at `size_px`.
    pub fn rasterize(
        self: *SystemFontCache,
        font_gpa: Allocator,
        scratch_gpa: Allocator,
        coverage: *ArrayList(u8),
        codepoint: u21,
        size_px: f32,
        script: ScriptHint,
    ) ?truetype.GlyphBitmap {
        if (size_px <= 0.0) {
            return null;
        }
        const resolved: ResolvedGlyph = self.resolve(font_gpa, codepoint, script) orelse return null;
        const scale: f32 = size_px / resolved.height_units;
        coverage.clearRetainingCapacity();
        return resolved.tt.glyphBitmapSubpixel(
            scratch_gpa,
            coverage,
            resolved.glyph_id,
            scale,
            scale,
            0.0,
            0.0,
        ) catch null;
    }
};

// lint:off module-var: process-lifetime OS font cache; lazily populated on page_allocator on TTF glyph miss
var global_cache: SystemFontCache = .{};

/// Resolve `codepoint` using the native OS fallback font cache (null on Web or if no OS font carries it).
pub fn resolveGlobal(codepoint: u21, script: ScriptHint) ?ResolvedGlyph {
    if (comptime host.kind == .web) {
        return null;
    }
    return global_cache.resolve(std.heap.page_allocator, codepoint, script);
}

/// Rasterize `codepoint` using the native OS fallback font cache into `coverage` (null on Web or if unsupported).
pub fn rasterizeGlobal(
    scratch_gpa: Allocator,
    coverage: *ArrayList(u8),
    codepoint: u21,
    size_px: f32,
    script: ScriptHint,
) ?truetype.GlyphBitmap {
    if (comptime host.kind == .web) {
        return null;
    }
    return global_cache.rasterize(std.heap.page_allocator, scratch_gpa, coverage, codepoint, size_px, script);
}

test "system_font: Linux NotoSansCJK renders SC, TC, HK, JP, and KR glyphs with distinct regional forms" {
    if (comptime builtin.os.tag != .linux) {
        return error.SkipZigTest;
    }
    var cache: SystemFontCache = .{};
    defer cache.deinit(testing_allocator);

    var cov: ArrayList(u8) = .empty;
    defer cov.deinit(testing_allocator);

    // Simplified Chinese, Traditional Chinese, Japanese Hiragana/Kanji, Korean Hangul.
    const samples = [_]struct { cp: u21, script: ScriptHint }{
        .{ .cp = 0x7B80, .script = .zh_hans }, // SC
        .{ .cp = 0x7E41, .script = .zh_hant_tw }, // TC TW
        .{ .cp = 0x9580, .script = .zh_hant_hk }, // TC HK
        .{ .cp = 0x3042, .script = .ja }, // Hiragana 'a'
        .{ .cp = 0xD55C, .script = .ko }, // Hangul 'han'
    };
    const first: ?ResolvedGlyph = cache.resolve(testing_allocator, samples[0].cp, samples[0].script);
    if (first == null) {
        // Minimal container without any CJK fonts installed.
        return error.SkipZigTest;
    }
    for (samples) |sample| {
        const resolved: ResolvedGlyph = cache.resolve(testing_allocator, sample.cp, sample.script) orelse {
            return error.TestUnexpectedResult;
        };
        try expect(resolved.advancePx(20.0) > 4.0);
        const bmp: truetype.GlyphBitmap = cache.rasterize(
            testing_allocator,
            testing_allocator,
            &cov,
            sample.cp,
            20.0,
            sample.script,
        ) orelse {
            return error.TestUnexpectedResult;
        };
        try expect(bmp.width > 0 and bmp.height > 0);
        var lit_pixels: usize = 0;
        for (cov.items) |alpha| {
            if (alpha > 0) {
                lit_pixels += 1;
            }
        }
        try expect(lit_pixels > 10);
    }

    // Han-unified U+76F4 differs regionally between Mainland SC (zh_hans) and Japanese (ja) in Noto Sans CJK.
    const zh_sc: ResolvedGlyph = cache.resolve(testing_allocator, 0x76F4, .zh_hans) orelse {
        return error.TestUnexpectedResult;
    };
    const jp: ResolvedGlyph = cache.resolve(testing_allocator, 0x76F4, .ja) orelse {
        return error.TestUnexpectedResult;
    };
    try expect(zh_sc.glyph_id != jp.glyph_id);
}
