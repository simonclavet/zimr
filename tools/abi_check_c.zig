//! ABI-CHECK-C - the half of `vk_abi_check.zig` and `win32_abi_check.zig` they share: writing the C file that checks
//! a hand-declared C API against the C headers it mirrors.
//!
//! `src/vk.zig` and `src/win32.zig` declare a C API by hand, and a hand-declared structure that is wrong does not fail:
//! the driver or the OS reads plausible garbage. So each tool writes a C file in which every declaration it checks is
//! a few static assertions against its twin in the headers, and the build compiles that file with Zig's own C
//! compiler for each target: compiling it IS the check, and a mismatch is a compile error naming the declaration.
//! Zig's translate-c made the same comparison in Zig until 0.18.0-dev removed it (Dec 6); the C compiler Zig ships
//! is now the only reader of the headers.
//!
//! ONE FILE FOR EVERY TARGET. The tool runs on the build's host, but layouts belong to the target: X11's `Window` is
//! C's `unsigned long`, 4 bytes on Windows and 8 on Linux. So no size is written as a number. Each Zig structure a
//! check needs is first written as a C MIRROR - the same fields in the same order, each in a C type of its size and
//! alignment (`struct zimr_vk_Extent2D`) - and the C compiler lays out both sides for the target it compiles for.
//!
//! The file is compiled twice for each target, with the flags below:
//!
//!     as C     structures, unions   size and alignment; each field's offset and size, by its C name; and for a
//!                                   structure the field count: an initializer with one `{0}` per Zig field, which
//!                                   `-Werror=missing-field-initializers` and `-Werror=excess-initializers` reject
//!                                   when the headers have more fields or fewer
//!              values               each against its C constant or enumerator, its sign included
//!     as C++   functions            parameter count, each parameter's size, the return type's size: C cannot name a
//!                                   function type's parameters, a C++ template can (`zimr_signature`)

const std = @import("std");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const Writer = Io.Writer;
const StringSet = std.hash_map.String(void);
const comptimePrint = std.fmt.comptimePrint;
const isAlphanumeric = std.ascii.isAlphanumeric;
const expectEqualStrings = std.testing.expectEqualStrings;
const Fn = std.lang.Type.Fn;

/// The values a C integer literal holds: a `long long` down to one above its least (whose literal does not exist), an
/// `unsigned long long` up to its greatest.
const smallest_long_long: i128 = -9_223_372_036_854_775_807;
const largest_unsigned_long_long: i128 = 18_446_744_073_709_551_615;

/// What writing a mirror can fail with, spelled out: the mirror writers call each other, and Zig infers no error set
/// through recursion.
const MirrorError = Writer.Error || Allocator.Error;

/// How the build compiles the file as C. A missing field initializer is otherwise silent and an excess one only a
/// warning, so both are errors: they make the field-count initializers a check. Braces around a scalar's `0` keep
/// each initializer to exactly one field, so their warning is off.
pub const c_flags = [_][]const u8{
    "-std=c11",
    "-Werror=missing-field-initializers",
    "-Werror=excess-initializers",
    "-Wno-braced-scalar-init",
};

/// How the build compiles the file as C++, which reads only the mirrors and the function checks.
pub const cpp_flags = [_][]const u8{"-std=c++17"};

/// The file's machinery, after the headers: the assertion, `bool`, and the C++ template that reads a function type.
/// `zimr_size<void>` is 0, so a function returning nothing compares as size 0; a reference is passed as a pointer, so
/// it compares as one (`REFCLSID` is `const IID &` in C++, `const IID *` in C).
const machinery: []const u8 =
    \\
    \\#include <stddef.h>
    \\#include <stdint.h>
    \\#define ZIMR_UNUSED __attribute__((unused))
    \\#ifdef __cplusplus
    \\#define ZIMR_CHECK(condition, message) static_assert(condition, message)
    \\#define ZIMR_BOOL bool
    \\template <typename Type> struct zimr_size { static constexpr unsigned long long value = sizeof(Type); };
    \\template <> struct zimr_size<void> { static constexpr unsigned long long value = 0; };
    \\template <typename Type> struct zimr_size<Type &> { static constexpr unsigned long long value = sizeof(void *); };
    \\template <typename Function> struct zimr_signature;
    \\template <typename Return, typename... Parameters> struct zimr_signature<Return (*)(Parameters...)> {
    \\    static constexpr unsigned long long parameter_count = sizeof...(Parameters);
    \\    static constexpr unsigned long long return_size = zimr_size<Return>::value;
    \\    static constexpr unsigned long long parameter_size(unsigned long long index) {
    \\        constexpr unsigned long long sizes[] = {zimr_size<Parameters>::value..., 0};
    \\        return index < sizeof...(Parameters) ? sizes[index] : 0;
    \\    }
    \\};
    \\template <typename Return, typename... Parameters>
    \\struct zimr_signature<Return (*)(Parameters...) noexcept> : zimr_signature<Return (*)(Parameters...)> {};
    \\#else
    \\#define ZIMR_CHECK(condition, message) _Static_assert(condition, message)
    \\#define ZIMR_BOOL _Bool
    \\#endif
    \\
;

fn alignments(comptime attributes: anytype) []const ?usize {
    comptime {
        var result: [attributes.len]?usize = undefined;
        for (attributes, 0..) |attribute, index| {
            result[index] = attribute.@"align";
        }
        const final: [attributes.len]?usize = result;
        return &final;
    }
}

fn fieldNames(comptime T: type) []const [:0]const u8 {
    return switch (@typeInfo(T)) {
        .@"struct" => |info| info.field_names,
        .@"union" => |info| info.field_names,
        else => @compileError(@typeName(T) ++ " is not a structure or union"),
    };
}

/// A mirror's C name: `zimr_` and the Zig type's full name, each character no C name may hold an underscore
/// (`vk.Extent2D` is `zimr_vk_Extent2D`).
fn mirrorName(comptime T: type) []const u8 {
    comptime {
        const zig_name: []const u8 = @typeName(T);
        var result: [zig_name.len]u8 = undefined;
        for (zig_name, 0..) |character, index| {
            const is_name_character: bool = isAlphanumeric(character) or character == '_';
            result[index] = if (is_name_character) character else '_';
        }
        const final: [zig_name.len]u8 = result;
        return "zimr_" ++ &final;
    }
}

/// A Zig type of C's own integers, which Zig keeps apart from the fixed-size ones, and its C name.
const CInteger = struct {
    zig: type,
    c: []const u8,
};

const c_integers = [_]CInteger{
    .{ .zig = c_char, .c = "char" },
    .{ .zig = c_short, .c = "short" },
    .{ .zig = c_ushort, .c = "unsigned short" },
    .{ .zig = c_int, .c = "int" },
    .{ .zig = c_uint, .c = "unsigned int" },
    .{ .zig = c_long, .c = "long" },
    .{ .zig = c_ulong, .c = "unsigned long" },
    .{ .zig = c_longlong, .c = "long long" },
    .{ .zig = c_ulonglong, .c = "unsigned long long" },
    .{ .zig = usize, .c = "uintptr_t" },
    .{ .zig = isize, .c = "intptr_t" },
};

/// The C spelling of a Zig type that is not an array: one of the same size and alignment, which is all a layout or a
/// call depends on. Every pointer is `void *` (`void (*)(void)` would be the same size here); an enumeration or a
/// bitpack is its integer; a structure or union is its mirror. C's own integer types come first: `c_ulong` is a type
/// of its own in Zig, and `unsigned long` in C - 4 bytes on Windows, 8 on Linux. A type with no C spelling here is a
/// compile error naming it, for a case to be added.
fn cTypeName(comptime T: type) []const u8 {
    for (c_integers) |c_integer| {
        if (T == c_integer.zig) {
            return c_integer.c;
        }
    }
    return switch (@typeInfo(T)) {
        .void => "void",
        .bool => "ZIMR_BOOL",
        .int => |info| switch (info.bits) {
            8, 16, 32, 64 => comptimePrint("{s}{d}_t", .{
                if (info.signedness == .unsigned) "uint" else "int",
                info.bits,
            }),
            else => @compileError("abi_check_c: no C integer has the size of " ++ @typeName(T)),
        },
        .float => |info| switch (info.bits) {
            32 => "float",
            64 => "double",
            else => @compileError("abi_check_c: no C spelling for " ++ @typeName(T)),
        },
        .pointer => |info| if (info.size == .slice)
            @compileError("abi_check_c: a slice has no C spelling: " ++ @typeName(T))
        else
            "void *",
        .optional => |info| if (@typeInfo(info.child) == .pointer)
            "void *"
        else
            @compileError("abi_check_c: no C spelling for " ++ @typeName(T)),
        .@"enum" => |info| cTypeName(info.tag_type),
        .@"struct" => |info| switch (info.layout) {
            .@"extern" => "struct " ++ mirrorName(T),
            .@"bitpack" => cTypeName(info.backing_integer.?),
            .auto => @compileError("abi_check_c: a Zig-layout structure has no C spelling: " ++ @typeName(T)),
        },
        .@"union" => |info| switch (info.layout) {
            .@"extern" => "union " ++ mirrorName(T),
            .@"bitpack" => cTypeName(info.backing_integer.?),
            .auto => @compileError("abi_check_c: a Zig-layout union has no C spelling: " ++ @typeName(T)),
        },
        else => @compileError("abi_check_c: no C spelling for " ++ @typeName(T)),
    };
}

/// A field's C declaration, `name` in a C type of `T`'s size and alignment: an array's lengths follow the name
/// (`float float_32[4]`).
fn cDeclaration(comptime T: type, comptime name: []const u8) []const u8 {
    comptime {
        var Element: type = T;
        var lengths: []const u8 = "";
        while (@typeInfo(Element) == .array) {
            lengths = lengths ++ comptimePrint("[{d}]", .{@typeInfo(Element).array.len});
            Element = @typeInfo(Element).array.child;
        }
        return cTypeName(Element) ++ " " ++ name ++ lengths;
    }
}

/// A Zig field's twin in a C structure.
pub const CField = struct {
    /// Its C name, or a member path into a named member (`data.mouse`).
    name: []const u8,
    /// False for a Zig field that stands for a nameless C member with no name of its size (`DEVMODEW`'s union of the
    /// printer's and the display's fields): only its offset is compared, and the next field's offset or the
    /// structure's size bounds it.
    compares_size: bool = true,
};

/// What `checkLayout` compares a Zig structure or union with.
pub const LayoutTwin = struct {
    /// The C type: `VkInstanceCreateInfo`.
    c_type: []const u8,
    /// Each Zig field's twin, in the Zig order.
    c_fields: []const CField,
    /// Whether to check the field count. Not for a union: an initializer sets its first member only. Not for a
    /// structure whose headers gather some fields into a nameless member, which an initializer counts as one.
    counts_fields: bool,
};

/// One generated file, written in three parts that `finish` joins: the mirrors, which both languages read; the checks
/// only C reads; the checks only C++ reads.
pub const CheckFile = struct {
    gpa: Allocator,
    mirrors: Writer.Allocating,
    c_checks: Writer.Allocating,
    cpp_checks: Writer.Allocating,
    /// The mirrors written so far, by name: each is written once, before the first check that needs it.
    mirrored: StringSet,
    layout_count: usize,
    value_count: usize,
    signature_count: usize,

    pub fn init(gpa: Allocator) CheckFile {
        return .{
            .gpa = gpa,
            .mirrors = Writer.Allocating.init(gpa),
            .c_checks = Writer.Allocating.init(gpa),
            .cpp_checks = Writer.Allocating.init(gpa),
            .mirrored = .empty,
            .layout_count = 0,
            .value_count = 0,
            .signature_count = 0,
        };
    }

    pub fn deinit(self: *CheckFile) void {
        self.mirrors.deinit();
        self.c_checks.deinit();
        self.cpp_checks.deinit();
        self.mirrored.deinit(self.gpa);
    }

    /// Checks the Zig structure or union `T`, named `zig_name` in messages (`vk.InstanceCreateInfo`), against
    /// `twin`: size, alignment, each field's offset and size, and for a structure the field count.
    pub fn checkLayout(
        self: *CheckFile,
        comptime T: type,
        comptime zig_name: []const u8,
        twin: LayoutTwin,
    ) !void {
        try self.writeMirrorsFor(T);
        const mirror: []const u8 = comptime cTypeName(T);
        const field_names: []const [:0]const u8 = comptime fieldNames(T);
        if (field_names.len != twin.c_fields.len) {
            return error.EveryFieldNeedsItsCName;
        }
        const out: *Writer = &self.c_checks.writer;
        try out.print("\n/* {s} <-> {s} */\n", .{ zig_name, twin.c_type });
        try out.print("ZIMR_CHECK(sizeof({s}) == sizeof({s}), \"{s}: size differs from {s}\");\n", .{
            mirror, twin.c_type, zig_name, twin.c_type,
        });
        try out.print("ZIMR_CHECK(_Alignof({s}) == _Alignof({s}), \"{s}: alignment differs from {s}\");\n", .{
            mirror, twin.c_type, zig_name, twin.c_type,
        });
        for (field_names, twin.c_fields, 0..) |field_name, c_field, index| {
            const c_type: []const u8 = twin.c_type;
            const c_field_name: []const u8 = c_field.name;
            try out.print("ZIMR_CHECK(offsetof({s}, {s}) == offsetof({s}, {s}), ", .{
                mirror, field_name, c_type, c_field_name,
            });
            try out.print("\"{s} field {d}, {s}: offset differs from {s}.{s}\");\n", .{
                zig_name, index, field_name, c_type, c_field_name,
            });
            if (!c_field.compares_size) {
                continue;
            }
            try out.print("ZIMR_CHECK(sizeof((({s} *)0)->{s}) == sizeof((({s} *)0)->{s}), ", .{
                mirror, field_name, c_type, c_field_name,
            });
            try out.print("\"{s} field {d}, {s}: size differs from {s}.{s}\");\n", .{
                zig_name, index, field_name, c_type, c_field_name,
            });
        }
        if (twin.counts_fields) {
            // Named after the mirror, so the compiler's snippet of a failing count names the declaration.
            try out.print("static const {s} {s}_field_count ZIMR_UNUSED = {{", .{
                twin.c_type, comptime mirrorName(T),
            });
            for (field_names, 0..) |_, index| {
                const separator: []const u8 = if (index == 0) " " else ", ";
                try out.print("{s}{{0}}", .{separator});
            }
            try out.print(" }}; /* {s}: one initializer per Zig field */\n", .{zig_name});
        }
        self.layout_count += 1;
    }

    /// Checks that the C constant or enumerator `c_name` equals `value`, the Zig declaration `zig_name`'s: the same
    /// number and the same sign - C compares a negative `int` with an `unsigned long long` after converting it.
    pub fn checkValue(
        self: *CheckFile,
        comptime zig_name: []const u8,
        c_name: []const u8,
        value: i128,
    ) !void {
        const is_negative: bool = value < 0;
        const fits_long_long: bool = value >= smallest_long_long and value <= largest_unsigned_long_long;
        if (!fits_long_long) {
            return error.ValueOutsideLongLong;
        }
        const literal_suffix: []const u8 = if (is_negative) "LL" else "ULL";
        try self.c_checks.writer.print(
            "ZIMR_CHECK(({s}) == {d}{s} && (({s}) < 0) == {d}, \"{s} = {d}, but {s} differs\");\n",
            .{ c_name, value, literal_suffix, c_name, @intFromBool(is_negative), zig_name, value, c_name },
        );
        self.value_count += 1;
    }

    /// Checks the Zig function type `Function` against the C function-pointer type `c_function_type`
    /// (`PFN_vkCreateInstance`, `decltype(&GetModuleHandleW)`): parameter count, each parameter's size and the return
    /// type's size.
    pub fn checkSignature(
        self: *CheckFile,
        comptime Function: type,
        comptime zig_name: []const u8,
        c_function_type: []const u8,
    ) !void {
        const info: Fn = @typeInfo(Function).@"fn";
        const out: *Writer = &self.cpp_checks.writer;
        try out.print("\n/* {s} <-> {s} */\n", .{ zig_name, c_function_type });
        const parameter_count: usize = info.param_types.len;
        try out.print("ZIMR_CHECK(zimr_signature<{s}>::parameter_count == {d}, ", .{
            c_function_type, parameter_count,
        });
        try out.print("\"{s}: {d} parameters, but {s} has another count\");\n", .{
            zig_name, parameter_count, c_function_type,
        });
        inline for (info.param_types, 0..) |Parameter, index| {
            try self.writeMirrorsFor(Parameter.?);
            try out.print(
                "ZIMR_CHECK(zimr_signature<{s}>::parameter_size({d}) == sizeof({s}), " ++
                    "\"{s} parameter {d}: size differs from {s}'s\");\n",
                .{ c_function_type, index, comptime cTypeName(Parameter.?), zig_name, index, c_function_type },
            );
        }
        const Return: type = info.return_type.?;
        try self.writeMirrorsFor(Return);
        const return_size: []const u8 = if (Return == void) "0" else "sizeof(" ++ comptime cTypeName(Return) ++ ")";
        try out.print("ZIMR_CHECK(zimr_signature<{s}>::return_size == {s}, ", .{ c_function_type, return_size });
        try out.print("\"{s}: the return type's size differs from {s}'s\");\n", .{ zig_name, c_function_type });
        self.signature_count += 1;
    }

    /// The whole file: `heading` (a C comment, saying what the file checks), `reference` (the headers' `#include`s),
    /// the checks' machinery, the mirrors, then each language's checks. Owned by the caller's allocator.
    pub fn finish(
        self: *CheckFile,
        heading: []const u8,
        reference: []const u8,
    ) ![]const u8 {
        var file: Writer.Allocating = .init(self.gpa);
        const out: *Writer = &file.writer;
        try out.writeAll(heading);
        try out.print(
            "/* {d} structures and unions, {d} values, {d} functions. */\n\n",
            .{ self.layout_count, self.value_count, self.signature_count },
        );
        try out.writeAll(reference);
        try out.writeAll(machinery);
        try out.writeAll("\n/* ---- MIRRORS: the Zig declarations, in C types of the same sizes and alignments */\n");
        try out.writeAll(self.mirrors.written());
        try out.writeAll("\n#ifndef __cplusplus\n/* ---- C: layouts and values */\n");
        try out.writeAll(self.c_checks.written());
        try out.writeAll("\n#else\n/* ---- C++: functions */\n");
        try out.writeAll(self.cpp_checks.written());
        try out.writeAll("\n#endif\n");
        return file.toOwnedSlice();
    }

    /// Writes the mirror of every structure or union `T` holds by value - itself, an array's elements, its fields'
    /// own - each after the mirrors it uses, as C needs.
    fn writeMirrorsFor(self: *CheckFile, comptime T: type) MirrorError!void {
        switch (@typeInfo(T)) {
            .array => |info| try self.writeMirrorsFor(info.child),
            .@"struct" => |info| {
                if (info.layout == .@"extern") {
                    try self.writeMirror(T, "struct", info.field_names, info.field_types, alignments(info.field_attrs));
                }
            },
            .@"union" => |info| {
                if (info.layout == .@"extern") {
                    try self.writeMirror(T, "union", info.field_names, info.field_types, alignments(info.field_attrs));
                }
            },
            else => {},
        }
    }

    fn writeMirror(
        self: *CheckFile,
        comptime T: type,
        comptime keyword: []const u8,
        comptime field_names: []const [:0]const u8,
        comptime field_types: []const type,
        comptime field_alignments: []const ?usize,
    ) MirrorError!void {
        const name: []const u8 = comptime mirrorName(T);
        const is_written: bool = self.mirrored.contains(name);
        if (is_written) {
            return;
        }
        try self.mirrored.put(self.gpa, name, {});
        inline for (field_types) |Field| {
            try self.writeMirrorsFor(Field);
        }
        const out: *Writer = &self.mirrors.writer;
        try out.print("{s} {s} {{\n", .{ keyword, name });
        inline for (field_names, field_types, field_alignments) |field_name, Field, field_alignment| {
            try out.print("    {s}", .{comptime cDeclaration(Field, field_name)});
            // `packed` drops the field's alignment to 1 and `aligned` raises it to the Zig one: together they set it,
            // under or over the natural one (`WAVEFORMATEX`'s fields are `align(1)`).
            if (field_alignment) |alignment| {
                try out.print(" __attribute__((packed, aligned({d})))", .{alignment});
            }
            try out.writeAll(";\n");
        }
        try out.writeAll("};\n");
    }
};

test "abi_check_c: C spellings keep size and alignment, and C's own integers" {
    try expectEqualStrings("uint32_t", comptime cTypeName(u32));
    try expectEqualStrings("unsigned long", comptime cTypeName(c_ulong));
    try expectEqualStrings("void *", comptime cTypeName(?*const anyopaque));
    try expectEqualStrings("int32_t", comptime cTypeName(enum(i32) { a, b }));
    try expectEqualStrings("float float_32[4]", comptime cDeclaration([4]f32, "float_32"));
    try expectEqualStrings("uint8_t name[2][3]", comptime cDeclaration([2][3]u8, "name"));
}
