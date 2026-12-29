//! lint:alias i18n
//! src/i18n.zig - compile-time verified translation catalogs, zero-allocation named-placeholder formatting,
//! CLDR cardinal plural categories, Dear ImGui stable widget labels, and BCP-47 locale matching.
//!
//! Design: one key-centric table holds every language side-by-side inside each `Entry` struct so adding a string
//! happens in one edit and omitting any language is a hard compile error. `Catalog(Entry, entries)` derives both
//! `Lang` and `Key` from the table and flattens it at compile time into `[lang_count][key_count][]const u8` in
//! read-only data: zero load time, zero heap allocations, O(1) lookup, and works identically in native programs
//! and single-file standalone HTML pages.

const std = @import("std");
const FieldEnum = std.meta.FieldEnum;
const ascii = std.ascii;
const bufPrint = std.fmt.bufPrint;
const eql = std.mem.eql;
const eqlIgnoreCase = std.ascii.eqlIgnoreCase;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectError = std.testing.expectError;
const indexOf = std.mem.indexOf;
const indexOfScalar = std.mem.indexOfScalar;
const utf8ByteSequenceLength = std.unicode.utf8ByteSequenceLength;
const utf8Decode = std.unicode.utf8Decode;
const utf8ValidateSlice = std.unicode.utf8ValidateSlice;

/// CLDR cardinal plural category for selecting grammatically natural count strings.
pub const Plural = enum(u8) {
    one,
    few,
    many,
    other,
};

/// Errors reported by `Catalog.verify()` when a table entry fails UTF-8 or placeholder validation.
pub const VerifyError = error{
    EmptyString,
    InvalidUtf8,
    MalformedPlaceholder,
    PlaceholderMismatch,
    TooManyPlaceholders,
};

/// Return the primary language subtag (before the first `-`, `_`, `.`, or `@`) from a BCP-47 / POSIX locale tag.
fn primarySubtag(tag: []const u8) []const u8 {
    for (tag, 0..) |ch, idx| {
        if (ch == '-' or ch == '_' or ch == '.' or ch == '@') {
            return tag[0..idx];
        }
    }
    return tag;
}

/// CLDR cardinal plural category for `count` under language tag `lang_tag` (e.g. `"en"`, `"fr"`, `"ru"`, `"pl"`,
/// `"cs"`, `"zh_hans"`, `"ja"`, `"ko"`).
pub fn pluralCategory(lang_tag: []const u8, count: i64) Plural {
    const primary: []const u8 = primarySubtag(lang_tag);
    const abs_n: u64 = @abs(count);
    // Languages without grammatical plural inflection.
    if (eqlIgnoreCase(primary, "zh") or
        eqlIgnoreCase(primary, "ja") or
        eqlIgnoreCase(primary, "ko") or
        eqlIgnoreCase(primary, "vi") or
        eqlIgnoreCase(primary, "id") or
        eqlIgnoreCase(primary, "tr") or
        eqlIgnoreCase(primary, "th"))
    {
        return .other;
    }
    // French and Brazilian Portuguese treat 0 and 1 as singular.
    if (eqlIgnoreCase(primary, "fr") or eqlIgnoreCase(primary, "pt")) {
        return if (abs_n <= 1) .one else .other;
    }
    // East Slavic (Russian, Ukrainian): 1 -> one, 2..4 -> few (excluding 11..14), else -> many.
    if (eqlIgnoreCase(primary, "ru") or eqlIgnoreCase(primary, "uk")) {
        const mod10: u64 = abs_n % 10;
        const mod100: u64 = abs_n % 100;
        if (mod10 == 1 and mod100 != 11) {
            return .one;
        }
        if (mod10 >= 2 and mod10 <= 4 and (mod100 < 12 or mod100 > 14)) {
            return .few;
        }
        return .many;
    }
    // Polish: 1 -> one, 2..4 -> few (excluding 12..14), else -> many.
    if (eqlIgnoreCase(primary, "pl")) {
        if (abs_n == 1) {
            return .one;
        }
        const mod10: u64 = abs_n % 10;
        const mod100: u64 = abs_n % 100;
        if (mod10 >= 2 and mod10 <= 4 and (mod100 < 12 or mod100 > 14)) {
            return .few;
        }
        return .many;
    }
    // Czech and Slovak: 1 -> one, 2..4 -> few, else -> other.
    if (eqlIgnoreCase(primary, "cs") or eqlIgnoreCase(primary, "sk")) {
        if (abs_n == 1) {
            return .one;
        }
        if (abs_n >= 2 and abs_n <= 4) {
            return .few;
        }
        return .other;
    }
    // Default Germanic / Romance / Greek rule: 1 -> one, else -> other.
    return if (abs_n == 1) .one else .other;
}

/// Append as many complete UTF-8 codepoints from `text` into `buffer[pos..]` as fit, returning the new cursor.
fn appendUtf8Clamped(
    buffer: []u8,
    pos: usize,
    text: []const u8,
) usize {
    var out: usize = pos;
    var i: usize = 0;
    while (i < text.len) {
        const step: usize = utf8ByteSequenceLength(text[i]) catch 1;
        const end: usize = @min(i + step, text.len);
        const chunk_len: usize = end - i;
        if (out + chunk_len > buffer.len) {
            break;
        }
        @memcpy(buffer[out .. out + chunk_len], text[i..end]);
        out += chunk_len;
        i = end;
    }
    return out;
}

/// Format one typed value into `scratch` according to an optional `.N` decimal precision spec.
fn formatArgValue(
    scratch: []u8,
    value: anytype,
    precision: ?u8,
) []const u8 {
    const T: type = @TypeOf(value);
    const info = @typeInfo(T);
    if (T == []const u8 or T == []u8 or T == [:0]const u8 or T == [:0]u8) {
        return value;
    }
    if (info == .pointer) {
        const child_info: std.builtin.Type = @typeInfo(info.pointer.child);
        if (info.pointer.size == .one and child_info == .array and child_info.array.child == u8) {
            return value[0..];
        }
    }
    switch (info) {
        .int, .comptime_int => {
            return bufPrint(scratch, "{d}", .{value}) catch scratch[0..0];
        },
        .float, .comptime_float => {
            const val_f64: f64 = @floatCast(value);
            return switch (precision orelse 255) {
                0 => bufPrint(scratch, "{d:.0}", .{val_f64}) catch scratch[0..0],
                1 => bufPrint(scratch, "{d:.1}", .{val_f64}) catch scratch[0..0],
                2 => bufPrint(scratch, "{d:.2}", .{val_f64}) catch scratch[0..0],
                3 => bufPrint(scratch, "{d:.3}", .{val_f64}) catch scratch[0..0],
                else => bufPrint(scratch, "{d}", .{val_f64}) catch scratch[0..0],
            };
        },
        .bool => {
            return if (value) "true" else "false";
        },
        else => @compileError("i18n.formatTemplate: unsupported argument type " ++ @typeName(T)),
    }
}

/// Parse an optional `:.N` precision suffix inside a placeholder token (`"dist:.1"` -> name `"dist"`, precision `1`).
const PlaceholderSpec = struct {
    name: []const u8,
    precision: ?u8,
};

fn parsePlaceholderSpec(token: []const u8) PlaceholderSpec {
    const colon: usize = indexOfScalar(u8, token, ':') orelse {
        return .{ .name = token, .precision = null };
    };
    const name: []const u8 = token[0..colon];
    const rest: []const u8 = token[colon + 1 ..];
    if (rest.len == 2 and rest[0] == '.' and rest[1] >= '0' and rest[1] <= '3') {
        return .{ .name = name, .precision = rest[1] - '0' };
    }
    return .{ .name = name, .precision = null };
}

/// Format a runtime translated `template` into `buffer` using named placeholders from struct `args`.
/// Placeholders may appear in any order (for language-specific grammar) and repeat freely:
///   English:  `"[Hold {key}] Eat {item}"`
///   Japanese: `"[{key}...] {item}..."`
/// Escaped `{{` and `}}` render literal `{` and `}`. Floats accept optional precision `{val:.0}`..`{val:.3}`.
/// Never allocates and never fails: if `buffer` fills up, output stops cleanly on a UTF-8 codepoint boundary.
pub fn formatTemplate(
    buffer: []u8,
    template: []const u8,
    args: anytype,
) []const u8 {
    const ArgsType: type = @TypeOf(args);
    const args_names: []const [:0]const u8 = @typeInfo(ArgsType).@"struct".field_names;
    var out: usize = 0;
    var i: usize = 0;
    while (i < template.len) {
        if (template[i] == '{') {
            if (i + 1 < template.len and template[i + 1] == '{') {
                out = appendUtf8Clamped(buffer, out, "{");
                i += 2;
                continue;
            }
            const rel_close: ?usize = indexOfScalar(u8, template[i + 1 ..], '}');
            if (rel_close) |offset| {
                const close_idx: usize = i + 1 + offset;
                const spec: PlaceholderSpec = parsePlaceholderSpec(template[i + 1 .. close_idx]);
                var matched: bool = false;
                var scratch: [64]u8 = undefined;
                inline for (args_names) |field_name| {
                    if (!matched and eql(u8, spec.name, field_name)) {
                        const formatted: []const u8 = formatArgValue(
                            &scratch,
                            @field(args, field_name),
                            spec.precision,
                        );
                        out = appendUtf8Clamped(buffer, out, formatted);
                        matched = true;
                    }
                }
                if (!matched) {
                    out = appendUtf8Clamped(buffer, out, template[i .. close_idx + 1]);
                }
                i = close_idx + 1;
                continue;
            }
        } else if (template[i] == '}' and i + 1 < template.len and template[i + 1] == '}') {
            out = appendUtf8Clamped(buffer, out, "}");
            i += 2;
            continue;
        }
        const step: usize = utf8ByteSequenceLength(template[i]) catch 1;
        const end: usize = @min(i + step, template.len);
        out = appendUtf8Clamped(buffer, out, template[i..end]);
        i = end;
    }
    return buffer[0..out];
}

/// Build a Dear ImGui widget label `"<visible>##<id>"` inside `buffer` so widget identity stays stable across
/// live language switches even when `visible` changes. Preserves the full `##<id>` suffix even if `visible`
/// must be shortened to fit `buffer`.
pub fn widgetLabel(
    buffer: []u8,
    visible: []const u8,
    comptime id: []const u8,
) []const u8 {
    const suffix: []const u8 = "##" ++ id;
    if (buffer.len < suffix.len) {
        return buffer[0..0];
    }
    const max_visible: usize = buffer.len - suffix.len;
    const vis_len: usize = appendUtf8Clamped(buffer[0..max_visible], 0, visible);
    @memcpy(buffer[vis_len .. vis_len + suffix.len], suffix);
    return buffer[0 .. vis_len + suffix.len];
}

/// Map one ASCII letter to an accented twin for pseudo-localization layout stress tests.
fn accentAscii(ch: u8) []const u8 {
    return switch (ch) {
        'a' => "\xc3\xa0", // a grave
        'e' => "\xc3\xa9", // e acute
        'i' => "\xc3\xae", // i circumflex
        'o' => "\xc3\xb6", // o diaeresis
        'u' => "\xc3\xbc", // u diaeresis
        'c' => "\xc3\xa7", // c cedilla
        'n' => "\xc3\xb1", // n tilde
        'A' => "\xc3\x80",
        'E' => "\xc3\x89",
        'I' => "\xc3\x8e",
        'O' => "\xc3\x96",
        'U' => "\xc3\x9c",
        'C' => "\xc3\x87",
        'N' => "\xc3\x91",
        else => "",
    };
}

/// Transform `source` into an expanded, accented pseudo-localized string (`"Host"` -> `"[Host~~]"` with accents)
/// while preserving `{placeholders}` intact. Useful for auditing UI widths (+35% expansion) and hardcoded copy.
pub fn pseudoLocalize(buffer: []u8, source: []const u8) []const u8 {
    var out: usize = 0;
    out = appendUtf8Clamped(buffer, out, "[");
    var i: usize = 0;
    var letter_count: usize = 0;
    while (i < source.len) {
        if (source[i] == '{') {
            if (indexOfScalar(u8, source[i + 1 ..], '}')) |offset| {
                const end_brace: usize = i + 1 + offset + 1;
                out = appendUtf8Clamped(buffer, out, source[i..end_brace]);
                i = end_brace;
                continue;
            }
        }
        const ch: u8 = source[i];
        const accented: []const u8 = accentAscii(ch);
        if (accented.len > 0) {
            out = appendUtf8Clamped(buffer, out, accented);
            letter_count += 1;
            i += 1;
        } else {
            if (ascii.isAlphabetic(ch)) {
                letter_count += 1;
            }
            const step: usize = utf8ByteSequenceLength(ch) catch 1;
            const end: usize = @min(i + step, source.len);
            out = appendUtf8Clamped(buffer, out, source[i..end]);
            i = end;
        }
    }
    const pad_count: usize = @max(@as(usize, 1), (letter_count + 2) / 3);
    for (0..pad_count) |_| {
        out = appendUtf8Clamped(buffer, out, "~");
    }
    out = appendUtf8Clamped(buffer, out, "]");
    return buffer[0..out];
}

/// Normalize a BCP-47 or POSIX locale string (`"fr_CA.UTF-8"` -> `"fr_ca"`, `"zh-Hant-HK"` -> `"zh_hant_hk"`).
fn normalizeLocale(buffer: []u8, raw: []const u8) []const u8 {
    var out: usize = 0;
    for (raw) |ch| {
        if (ch == '.' or ch == '@' or ch == ',' or ch == ';' or ch == ' ') {
            break;
        }
        if (out >= buffer.len) {
            break;
        }
        buffer[out] = if (ch == '-') '_' else ascii.toLower(ch);
        out += 1;
    }
    return buffer[0..out];
}

/// Look up an enum member of `Lang` by exact lowercase field name.
fn enumByName(comptime Lang: type, name: []const u8) ?Lang {
    const enum_info = @typeInfo(Lang).@"enum";
    inline for (enum_info.field_names, enum_info.field_values) |field_name, field_value| {
        if (eql(u8, field_name, name)) {
            return @fromBackingInt(@intCast(field_value));
        }
    }
    return null;
}

/// True when `region` is a Latin American Spanish region tag (mapping `"es_mx"`, `"es_ar"`, etc. to `es_419`).
fn isLatinAmericaRegion(region: []const u8) bool {
    const regions = [_][]const u8{
        "419", "ar", "bo", "cl", "co", "cr", "cu", "do", "ec", "gt",
        "hn",  "mx", "ni", "pa", "pe", "pr", "py", "sv", "uy", "ve",
    };
    for (regions) |code| {
        if (eql(u8, region, code)) {
            return true;
        }
    }
    return false;
}

/// Match an OS/browser BCP-47 or POSIX locale string (`"fr-CA"`, `"zh-TW"`, `"zh-Hant-HK"`, `"ru_RU.UTF-8"`)
/// to the best matching member of `Lang`, or `fallback` when none matches.
pub fn matchLocale(
    comptime Lang: type,
    bcp47: []const u8,
    fallback: Lang,
) Lang {
    var norm_buf: [64]u8 = undefined;
    const norm: []const u8 = normalizeLocale(&norm_buf, bcp47);
    if (norm.len == 0) {
        return fallback;
    }
    // 1. Exact field-name match (e.g. "fr", "pt_br", "zh_hans", "zh_hant_tw", "zh_hant_hk", "es_419").
    if (enumByName(Lang, norm)) |exact| {
        return exact;
    }
    // 2. Split into up to three subtags: language / script-or-region / region.
    var parts: [3][]const u8 = .{ "", "", "" };
    var part_count: usize = 0;
    var start: usize = 0;
    for (norm, 0..) |ch, idx| {
        if (ch == '_') {
            if (part_count < 3) {
                parts[part_count] = norm[start..idx];
                part_count += 1;
            }
            start = idx + 1;
        }
    }
    if (start <= norm.len and part_count < 3) {
        parts[part_count] = norm[start..];
        part_count += 1;
    }
    const lang_code: []const u8 = parts[0];
    const sub1: []const u8 = if (part_count >= 2) parts[1] else "";
    const sub2: []const u8 = if (part_count >= 3) parts[2] else "";

    // 3. Chinese script/region disambiguation: HK/MO -> zh_hant_hk, TW/Hant -> zh_hant_tw, CN/SG/Hans -> zh_hans.
    if (eql(u8, lang_code, "zh")) {
        const is_hk: bool = eql(u8, sub1, "hk") or eql(u8, sub2, "hk") or
            eql(u8, sub1, "mo") or eql(u8, sub2, "mo");
        const is_hant: bool = eql(u8, sub1, "hant") or eql(u8, sub1, "tw") or eql(u8, sub2, "tw");
        if (is_hk) {
            if (enumByName(Lang, "zh_hant_hk")) |found| {
                return found;
            }
        }
        if (is_hk or is_hant) {
            if (enumByName(Lang, "zh_hant_tw")) |found| {
                return found;
            }
            if (enumByName(Lang, "zh_hant")) |found| {
                return found;
            }
        }
        if (enumByName(Lang, "zh_hans")) |found| {
            return found;
        }
    }

    // 4. Latin American Spanish ("es-MX", "es-AR", ...) -> es_419 when present, else es.
    if (eql(u8, lang_code, "es") and sub1.len > 0 and isLatinAmericaRegion(sub1)) {
        if (enumByName(Lang, "es_419")) |found| {
            return found;
        }
    }

    // 5. Portuguese ("pt", "pt-PT", "pt-BR") -> exact or pt_br fallback.
    if (eql(u8, lang_code, "pt")) {
        if (enumByName(Lang, "pt")) |found| {
            return found;
        }
        if (enumByName(Lang, "pt_br")) |found| {
            return found;
        }
    }

    // 6. Primary language subtag match ("fr_ca" -> "fr", "en_us" -> "en", "ru_ru" -> "ru").
    if (enumByName(Lang, lang_code)) |primary| {
        return primary;
    }
    return fallback;
}

/// Extract the unique placeholder names from a template string into `out_names`, checking brace balance.
fn collectPlaceholders(
    template: []const u8,
    out_names: [][]const u8,
) VerifyError!usize {
    var count: usize = 0;
    var i: usize = 0;
    while (i < template.len) {
        if (template[i] == '{') {
            if (i + 1 < template.len and template[i + 1] == '{') {
                i += 2;
                continue;
            }
            const rel_close: usize = indexOfScalar(u8, template[i + 1 ..], '}') orelse {
                return error.MalformedPlaceholder;
            };
            const close_idx: usize = i + 1 + rel_close;
            const raw_token: []const u8 = template[i + 1 .. close_idx];
            if (raw_token.len == 0 or indexOfScalar(u8, raw_token, '{') != null) {
                return error.MalformedPlaceholder;
            }
            const spec: PlaceholderSpec = parsePlaceholderSpec(raw_token);
            if (spec.name.len == 0) {
                return error.MalformedPlaceholder;
            }
            var seen: bool = false;
            for (out_names[0..count]) |existing| {
                if (eql(u8, existing, spec.name)) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                if (count >= out_names.len) {
                    return error.TooManyPlaceholders;
                }
                out_names[count] = spec.name;
                count += 1;
            }
            i = close_idx + 1;
            continue;
        }
        if (template[i] == '}') {
            if (i + 1 < template.len and template[i + 1] == '}') {
                i += 2;
                continue;
            }
            return error.MalformedPlaceholder;
        }
        i += 1;
    }
    return count;
}

/// True when two deduplicated slices of placeholder names contain the exact same set (in any order).
fn placeholderSetsEqual(a: []const []const u8, b: []const []const u8) bool {
    if (a.len != b.len) {
        return false;
    }
    for (a) |name_a| {
        var found: bool = false;
        for (b) |name_b| {
            if (eql(u8, name_a, name_b)) {
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

/// Build a compile-time verified translation catalog from a key-centric table.
///
/// `Entry` is a struct with one required `[]const u8` field per language (e.g. `en` and `fr`).
/// `entries` is a struct literal mapping each string key to an `Entry` (missing any language is a compile error).
/// `Lang` and `Key` are derived automatically without duplication.
pub fn Catalog(comptime Entry: type, comptime entries: anytype) type {
    const entry_info: std.builtin.Type = @typeInfo(Entry);
    if (entry_info != .@"struct") {
        @compileError("i18n.Catalog: Entry must be a struct with one []const u8 field per language");
    }
    const lang_names: []const [:0]const u8 = entry_info.@"struct".field_names;
    const lang_types: []const type = entry_info.@"struct".field_types;
    const lang_attrs: []const std.builtin.Type.Struct.FieldAttributes = entry_info.@"struct".field_attrs;
    if (lang_names.len == 0) {
        @compileError("i18n.Catalog: Entry must declare at least one language field");
    }
    inline for (lang_names, lang_types, lang_attrs) |lang_name, lang_type, lang_attr| {
        if (lang_type != []const u8) {
            @compileError("i18n.Catalog: language field '" ++ lang_name ++ "' must have type []const u8");
        }
        if (lang_attr.default_value_ptr != null) {
            @compileError("i18n.Catalog: language field '" ++ lang_name ++ "' must not have a default value");
        }
    }

    const EntriesType: type = @TypeOf(entries);
    const entries_info: std.builtin.Type = @typeInfo(EntriesType);
    if (entries_info != .@"struct") {
        @compileError("i18n.Catalog: entries must be a struct literal mapping keys to Entry values");
    }
    const key_names: []const [:0]const u8 = entries_info.@"struct".field_names;

    return struct {
        pub const Lang = FieldEnum(Entry);
        pub const Key = FieldEnum(EntriesType);
        pub const lang_count: usize = lang_names.len;
        pub const key_count: usize = key_names.len;

        /// Flat read-only lookup table `[lang][key]`, resolved completely at compile time.
        pub const table: [lang_count][key_count][]const u8 = blk: {
            @setEvalBranchQuota(lang_count * key_count * 16 + 1000);
            var out: [lang_count][key_count][]const u8 = undefined;
            for (key_names, 0..) |key_name, key_idx| {
                const entry: Entry = @field(entries, key_name);
                for (lang_names, 0..) |lang_name, lang_idx| {
                    out[lang_idx][key_idx] = @field(entry, lang_name);
                }
            }
            break :blk out;
        };

        /// Language field names in enum order (`"en"`, `"fr"`, `"zh_hans"`, ...).
        pub const lang_tags: [lang_count][]const u8 = blk: {
            var tags: [lang_count][]const u8 = undefined;
            for (lang_names, 0..) |lang_name, lang_idx| {
                tags[lang_idx] = lang_name;
            }
            break :blk tags;
        };

        /// All `Lang` values in declaration order.
        pub const all_langs: [lang_count]Lang = blk: {
            var langs: [lang_count]Lang = undefined;
            for (0..lang_count) |idx| {
                langs[idx] = @fromBackingInt(@intCast(idx));
            }
            break :blk langs;
        };

        /// O(1) read-only string lookup. Zero allocations, zero branching.
        pub inline fn get(lang: Lang, key: Key) []const u8 {
            return table[@backingInt(lang)][@backingInt(key)];
        }

        /// Format the translated template for `(lang, key)` with named placeholders from `args` into `buffer`.
        pub fn fmt(
            buffer: []u8,
            lang: Lang,
            key: Key,
            args: anytype,
        ) []const u8 {
            return formatTemplate(buffer, get(lang, key), args);
        }

        /// Build a Dear ImGui widget label `"<translated>##<id>"` with a stable ID across language switches.
        pub fn label(
            buffer: []u8,
            lang: Lang,
            key: Key,
            comptime id: []const u8,
        ) []const u8 {
            return widgetLabel(buffer, get(lang, key), id);
        }

        /// CLDR cardinal plural category for `count` in `lang`.
        pub fn plural(lang: Lang, count: i64) Plural {
            return pluralCategory(tagOf(lang), count);
        }

        /// Language tag string (`"en"`, `"fr"`, `"zh_hans"`, ...) for persistence and diagnostics.
        pub fn tagOf(lang: Lang) []const u8 {
            return lang_tags[@backingInt(lang)];
        }

        /// Exact tag lookup for deserializing a saved language preference (`"fr"` -> `.fr`).
        pub fn langFromTag(tag: []const u8) ?Lang {
            return enumByName(Lang, tag);
        }

        /// Match an OS/browser BCP-47 or POSIX locale tag to the best language in `Lang`.
        pub fn match(bcp47: []const u8, fallback: Lang) Lang {
            return matchLocale(Lang, bcp47, fallback);
        }

        /// Verify every entry across every language: non-empty, valid UTF-8, well-formed braces, and identical
        /// `{placeholder}` sets compared against the first (master) language. Call from a unit test.
        pub fn verify() VerifyError!void {
            var base_names: [16][]const u8 = undefined;
            var other_names: [16][]const u8 = undefined;
            for (0..key_count) |key_idx| {
                const master: []const u8 = table[0][key_idx];
                if (master.len == 0) {
                    return error.EmptyString;
                }
                if (!utf8ValidateSlice(master)) {
                    return error.InvalidUtf8;
                }
                const base_count: usize = try collectPlaceholders(master, &base_names);
                for (1..lang_count) |lang_idx| {
                    const text: []const u8 = table[lang_idx][key_idx];
                    if (text.len == 0) {
                        return error.EmptyString;
                    }
                    if (!utf8ValidateSlice(text)) {
                        return error.InvalidUtf8;
                    }
                    const other_count: usize = try collectPlaceholders(text, &other_names);
                    if (!placeholderSetsEqual(base_names[0..base_count], other_names[0..other_count])) {
                        return error.PlaceholderMismatch;
                    }
                }
            }
        }
    };
}

// ===========================================================================
// Unicode CJK Width & Kinsoku Line-Breaking Helpers
// ===========================================================================

const DecodedCp = struct {
    cp: u21,
    len: usize,
};

fn decodeCodepointAt(text: []const u8, idx: usize) DecodedCp {
    if (idx >= text.len) {
        return .{ .cp = 0, .len = 0 };
    }
    const seq_len: usize = utf8ByteSequenceLength(text[idx]) catch {
        return .{ .cp = text[idx], .len = 1 };
    };
    if (idx + seq_len > text.len) {
        return .{ .cp = text[idx], .len = 1 };
    }
    const cp: u21 = utf8Decode(text[idx .. idx + seq_len]) catch {
        return .{ .cp = text[idx], .len = 1 };
    };
    return .{ .cp = cp, .len = seq_len };
}

/// True for East Asian wide / full-width codepoints (CJK ideographs, Hiragana, Katakana, Hangul, fullwidth forms).
pub fn isWideCodepoint(cp: u21) bool {
    return (cp >= 0x1100 and cp <= 0x115F) or
        (cp >= 0x2E80 and cp <= 0x33FF) or
        (cp >= 0x3400 and cp <= 0x4DBF) or
        (cp >= 0x4E00 and cp <= 0x9FFF) or
        (cp >= 0xAC00 and cp <= 0xD7AF) or
        (cp >= 0xF900 and cp <= 0xFAFF) or
        (cp >= 0xFE10 and cp <= 0xFE6F) or
        (cp >= 0xFF01 and cp <= 0xFF60) or
        (cp >= 0xFFE0 and cp <= 0xFFE6) or
        (cp >= 0x20000 and cp <= 0x2FA1F);
}

/// True for punctuation / closing brackets / small Japanese kana forbidden from starting a wrapped line (kinsoku).
pub fn isKinsokuNoStart(cp: u21) bool {
    return switch (cp) {
        ',',
        '.',
        ':',
        ';',
        '!',
        '?',
        ')',
        ']',
        '}',
        0x3001,
        0x3002,
        0x3005,
        0x3009,
        0x300B,
        0x300D,
        0x300F,
        0x3011,
        0x3015,
        0x3041,
        0x3043,
        0x3045,
        0x3047,
        0x3049,
        0x3063,
        0x3083,
        0x3085,
        0x3087,
        0x308E,
        0x30A1,
        0x30A3,
        0x30A5,
        0x30A7,
        0x30A9,
        0x30C3,
        0x30E3,
        0x30E5,
        0x30E7,
        0x30EE,
        0x30FB,
        0x30FC,
        0xFF01,
        0xFF09,
        0xFF0C,
        0xFF0E,
        0xFF1A,
        0xFF1B,
        0xFF1F,
        0xFF3D,
        0xFF5D,
        => true,
        else => false,
    };
}

/// True for opening brackets forbidden from ending a wrapped line (kinsoku).
pub fn isKinsokuNoEnd(cp: u21) bool {
    return switch (cp) {
        '(',
        '[',
        '{',
        0x3008,
        0x300A,
        0x300C,
        0x300E,
        0x3010,
        0x3014,
        0xFF08,
        0xFF3B,
        0xFF5B,
        => true,
        else => false,
    };
}

/// Byte index immediately after the next atomic wrap token starting at `start` (excluding `'\n'`).
/// - Keeps Latin/Cyrillic/Greek/Vietnamese words unbroken up to whitespace or a wide CJK break point.
/// - Allows breaking between CJK ideographs / kana / Hangul while gluing opening brackets (`isKinsokuNoEnd`) to the
///   following glyph and closing punctuation (`isKinsokuNoStart`) to the preceding glyph.
/// - Attaches trailing ASCII spaces so wrapped lines advance cleanly.
pub fn nextWrapTokenEnd(text: []const u8, start: usize) usize {
    if (start >= text.len or text[start] == '\n') {
        return start;
    }
    var idx: usize = start;
    if (text[idx] == ' ') {
        while (idx < text.len and text[idx] == ' ') : (idx += 1) {}
        return idx;
    }

    // Pull any opening brackets onto the same token as the character that follows them.
    var saw_wide_open: bool = false;
    while (idx < text.len and text[idx] != '\n' and text[idx] != ' ') {
        const d: DecodedCp = decodeCodepointAt(text, idx);
        if (!isKinsokuNoEnd(d.cp)) {
            break;
        }
        if (isWideCodepoint(d.cp)) {
            saw_wide_open = true;
        }
        idx += d.len;
    }

    if (idx < text.len and text[idx] != '\n' and text[idx] != ' ') {
        const first: DecodedCp = decodeCodepointAt(text, idx);
        if (isWideCodepoint(first.cp) or saw_wide_open) {
            idx += first.len;
        } else {
            while (idx < text.len and text[idx] != '\n' and text[idx] != ' ') {
                const d: DecodedCp = decodeCodepointAt(text, idx);
                if (isWideCodepoint(d.cp)) {
                    break;
                }
                idx += d.len;
            }
        }
    }

    // Glue any following line-start-forbidden punctuation (e.g. CJK comma/period/closing bracket) onto this token.
    while (idx < text.len and text[idx] != '\n' and text[idx] != ' ') {
        const d: DecodedCp = decodeCodepointAt(text, idx);
        if (!isKinsokuNoStart(d.cp)) {
            break;
        }
        idx += d.len;
    }

    while (idx < text.len and text[idx] == ' ') : (idx += 1) {}
    return if (idx > start) idx else start + 1;
}

// ===========================================================================
// Tests
// ===========================================================================

test "i18n: Catalog derives Lang and Key and resolves O(1) lookups" {
    const Entry = struct {
        en: []const u8,
        fr: []const u8,
    };
    const Strings = Catalog(Entry, .{
        .menu_host = Entry{
            .en = "Host",
            .fr = "H\xc3\xa9berger",
        },
        .prompt_hold_eat = Entry{
            .en = "[Hold {key}] Eat {item}",
            .fr = "[Maintenir {key}] Manger : {item}",
        },
        .distance_m = Entry{
            .en = "{dist:.1} m away",
            .fr = "\xc3\x80 {dist:.1} m",
        },
    });
    try Strings.verify();
    try expectEqualStrings("Host", Strings.get(.en, .menu_host));
    try expectEqualStrings("H\xc3\xa9berger", Strings.get(.fr, .menu_host));
    try expectEqualStrings("fr", Strings.tagOf(.fr));
    try expectEqual(@as(?Strings.Lang, .fr), Strings.langFromTag("fr"));
    try expectEqual(@as(?Strings.Lang, null), Strings.langFromTag("xx"));

    var buf: [128]u8 = undefined;
    const en_prompt: []const u8 = Strings.fmt(&buf, .en, .prompt_hold_eat, .{
        .key = "RMB",
        .item = "Wild Berries",
    });
    try expectEqualStrings("[Hold RMB] Eat Wild Berries", en_prompt);

    const fr_prompt: []const u8 = Strings.fmt(&buf, .fr, .prompt_hold_eat, .{
        .key = "Clic droit",
        .item = "Baies sauvages",
    });
    try expectEqualStrings("[Maintenir Clic droit] Manger : Baies sauvages", fr_prompt);

    const fr_dist: []const u8 = Strings.fmt(&buf, .fr, .distance_m, .{ .dist = @as(f32, 3.25) });
    try expectEqualStrings("\xc3\x80 3.2 m", fr_dist);
}

test "i18n: formatTemplate supports reordered placeholders, escaped braces, and UTF-8 safe truncation" {
    var buf: [64]u8 = undefined;
    const reordered: []const u8 = formatTemplate(
        &buf,
        "{item} x{count} ({{{tag}}})",
        .{ .count = @as(u32, 4), .item = "N\xc5\x93ud", .tag = "ok" },
    );
    try expectEqualStrings("N\xc5\x93ud x4 ({ok})", reordered);

    // Truncation must never split a 2-byte UTF-8 sequence ("e acute" = 0xc3 0xa9).
    var tiny: [4]u8 = undefined;
    const cut: []const u8 = formatTemplate(&tiny, "abc\xc3\xa9", .{});
    try expectEqualStrings("abc", cut);
    try expect(utf8ValidateSlice(cut));
}

test "i18n: widgetLabel keeps stable ImGui suffix across languages and truncation" {
    var buf: [32]u8 = undefined;
    const lbl: []const u8 = widgetLabel(&buf, "Param\xc3\xa8tres", "settings");
    try expectEqualStrings("Param\xc3\xa8tres##settings", lbl);

    var tight: [13]u8 = undefined;
    const tight_lbl: []const u8 = widgetLabel(&tight, "Param\xc3\xa8tres", "set");
    // "##set" is 5 bytes, leaving 8 bytes: "Param" (5) + "e grave" (2) + "t" (1) = 8 bytes.
    try expectEqualStrings("Param\xc3\xa8t##set", tight_lbl);
    try expect(utf8ValidateSlice(tight_lbl));
}

test "i18n: verify catches mismatched placeholders, broken braces, and empty strings" {
    const Entry = struct { en: []const u8, fr: []const u8 };
    const BadPlaceholder = Catalog(Entry, .{
        .eat = Entry{ .en = "Eat {item}", .fr = "Manger {itme}" },
    });
    try expectError(error.PlaceholderMismatch, BadPlaceholder.verify());

    const BrokenBrace = Catalog(Entry, .{
        .eat = Entry{ .en = "Eat {item}", .fr = "Manger {item" },
    });
    try expectError(error.MalformedPlaceholder, BrokenBrace.verify());

    const Empty = Catalog(Entry, .{
        .eat = Entry{ .en = "Eat", .fr = "" },
    });
    try expectError(error.EmptyString, Empty.verify());
}

test "i18n: matchLocale handles BCP-47, POSIX, Chinese scripts, and Latin American Spanish" {
    const FullLang = enum { en, fr, es, es_419, pt_br, ru, zh_hans, zh_hant_tw, zh_hant_hk, ja, ko };
    try expectEqual(FullLang.fr, matchLocale(FullLang, "fr-CA", .en));
    try expectEqual(FullLang.fr, matchLocale(FullLang, "fr_FR.UTF-8", .en));
    try expectEqual(FullLang.zh_hant_hk, matchLocale(FullLang, "zh-Hant-HK", .en));
    try expectEqual(FullLang.zh_hant_hk, matchLocale(FullLang, "zh_HK", .en));
    try expectEqual(FullLang.zh_hant_tw, matchLocale(FullLang, "zh-TW", .en));
    try expectEqual(FullLang.zh_hant_tw, matchLocale(FullLang, "zh-Hant", .en));
    try expectEqual(FullLang.zh_hans, matchLocale(FullLang, "zh-CN", .en));
    try expectEqual(FullLang.zh_hans, matchLocale(FullLang, "zh-SG", .en));
    try expectEqual(FullLang.es_419, matchLocale(FullLang, "es-MX", .en));
    try expectEqual(FullLang.es, matchLocale(FullLang, "es-ES", .en));
    try expectEqual(FullLang.pt_br, matchLocale(FullLang, "pt-BR", .en));
    try expectEqual(FullLang.pt_br, matchLocale(FullLang, "pt", .en));
    try expectEqual(FullLang.ru, matchLocale(FullLang, "ru_RU.UTF-8", .en));
    try expectEqual(FullLang.en, matchLocale(FullLang, "zz-ZZ", .en));
}

test "i18n: pluralCategory follows CLDR rules for English, French, Russian, Polish, Czech, and CJK" {
    try expectEqual(Plural.other, pluralCategory("en", 0));
    try expectEqual(Plural.one, pluralCategory("en", 1));
    try expectEqual(Plural.other, pluralCategory("en", 2));
    try expectEqual(Plural.one, pluralCategory("fr", 0));
    try expectEqual(Plural.one, pluralCategory("fr", 1));
    try expectEqual(Plural.other, pluralCategory("fr", 2));
    try expectEqual(Plural.one, pluralCategory("ru", 1));
    try expectEqual(Plural.few, pluralCategory("ru", 2));
    try expectEqual(Plural.many, pluralCategory("ru", 5));
    try expectEqual(Plural.many, pluralCategory("ru", 11));
    try expectEqual(Plural.one, pluralCategory("ru", 21));
    try expectEqual(Plural.few, pluralCategory("ru", 24));
    try expectEqual(Plural.one, pluralCategory("pl", 1));
    try expectEqual(Plural.few, pluralCategory("pl", 3));
    try expectEqual(Plural.many, pluralCategory("pl", 21));
    try expectEqual(Plural.few, pluralCategory("cs", 4));
    try expectEqual(Plural.other, pluralCategory("cs", 5));
    try expectEqual(Plural.other, pluralCategory("zh_hans", 1));
    try expectEqual(Plural.other, pluralCategory("ja", 1));
}

test "i18n: pseudoLocalize expands ASCII text while leaving placeholders intact" {
    var buf: [64]u8 = undefined;
    const out: []const u8 = pseudoLocalize(&buf, "Eat {item}");
    try expect(utf8ValidateSlice(out));
    try expect(indexOf(u8, out, "{item}") != null);
    try expect(out.len > "Eat {item}".len);
}

test "i18n: nextWrapTokenEnd breaks CJK ideographs with kinsoku rules while keeping Latin words intact" {
    try expect(!isWideCodepoint('A'));
    try expect(isWideCodepoint(0x65E5)); // CJK ideograph
    try expect(isWideCodepoint(0x3042)); // Hiragana
    try expect(isWideCodepoint(0xD55C)); // Hangul
    try expect(isKinsokuNoStart(0x3002)); // CJK period
    try expect(isKinsokuNoEnd(0x300C)); // CJK opening quote

    // Latin words remain grouped with trailing space.
    const latin: []const u8 = "Hello world";
    const e1: usize = nextWrapTokenEnd(latin, 0);
    try expectEqualStrings("Hello ", latin[0..e1]);
    const e2: usize = nextWrapTokenEnd(latin, e1);
    try expectEqualStrings("world", latin[e1..e2]);

    // CJK: opening quote glues to following char; closing quote/period glues to preceding char.
    const jp: []const u8 = "\xe3\x80\x8c\xe8\xa8\xad\xe5\xae\x9a\xe3\x80\x8d\xe3\x80\x82";
    const j1: usize = nextWrapTokenEnd(jp, 0);
    try expectEqualStrings("\xe3\x80\x8c\xe8\xa8\xad", jp[0..j1]);
    const j2: usize = nextWrapTokenEnd(jp, j1);
    try expectEqualStrings("\xe5\xae\x9a\xe3\x80\x8d\xe3\x80\x82", jp[j1..j2]);

    // Mixed control token + CJK breaks cleanly after the Latin token and between ideographs.
    const mixed: []const u8 = "[E] \xe9\x87\x87\xe6\x91\x98";
    const m1: usize = nextWrapTokenEnd(mixed, 0);
    try expectEqualStrings("[E] ", mixed[0..m1]);
    const m2: usize = nextWrapTokenEnd(mixed, m1);
    try expectEqualStrings("\xe9\x87\x87", mixed[m1..m2]);
    const m3: usize = nextWrapTokenEnd(mixed, m2);
    try expectEqualStrings("\xe6\x91\x98", mixed[m2..m3]);
}
