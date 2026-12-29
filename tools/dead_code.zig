//! dead_code - whole-project reachability analysis for zimrlint (`dead-code` rule).
//!
//! Finds unreachable files, declarations, methods, dead cycles, test-only dead production code,
//! and stale `// lint:off dead-code` directives across every `.zig` file of a run.
//!
//! HOW IT WORKS
//!   1. Parse every source file in parallel (`Io.Group`) and index paths, module aliases
//!      (`//! lint:alias`, `--module`), and root specs (`--entry`, `--api`, `--test-root`).
//!   2. Declare every container (file, `struct`/`enum`/`union`, `if`/`switch` branched
//!      container, generic type-returning function body) and every trackable declaration
//!      (`fn`, `const`, `var`, types, `comptime` blocks, `test` blocks).
//!   3. Walk each declaration's AST to record direct reference edges (same-scope lookup,
//!      `@import` resolution, qualified `a.b` access, typed receiver `x.method()`, decl-literal
//!      `.init(...)` target-type propagation, `@hasDecl`/`@field`/`@typeInfo`) with conservative
//!      name-based fallback on `anytype` / unknown receivers so duck-typed Zig generics stay
//!      false-positive free.
//!   4. Run two-color reachability (`prod_live` without `test` blocks, then `suppressed_live`
//!      from `// lint:off dead-code` roots, then `test_live` from `test` blocks and
//!      `--test-root`s while ignoring `refAllDecls`).
//!   5. Report stale `// lint:off dead-code` directives (already `prod_live` without suppression),
//!      orphan `.zig` files, dead `pub` test-only production declarations, and dead declarations /
//!      Tarjan SCC cycles.

const std = @import("std");
const ast_children = @import("ast_children.zig");
const allChildren = ast_children.allChildren;
const allocPrint = std.fmt.allocPrint;
const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const Ast = std.zig.Ast;
const AutoHashMap = std.AutoHashMap;
const ChildBuffer = ast_children.ChildBuffer;
const ChildIterator = ast_children.ChildIterator;
const endsWith = std.mem.endsWith;
const eql = std.mem.eql;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const Index = Ast.Node.Index;
const indexOf = std.mem.indexOf;
const Io = std.Io;
const Oom = Allocator.Error;
const sortSlice = std.mem.sort;
const splitScalar = std.mem.splitScalar;
const startsWith = std.mem.startsWith;
const StringHashMap = std.StringHashMap;
const testing_allocator = std.testing.allocator;
const trim = std.mem.trim;

/// Kind of root declared by the build or command line.
pub const RootKind = enum {
    /// Compiled program, app, shader, compute kernel, or job kernel entry point.
    entry,
    /// Declared public library surface (`pub` exports stay live without in-repo callers).
    api,
    /// Standalone test root (keeps test-only files alive, never keeps production code alive).
    test_root,
};

/// One root file passed into `check`.
pub const RootSpec = struct {
    path: []const u8,
    kind: RootKind,
    /// Optional comma-separated entry symbol names (for compute kernels, etc.).
    symbols: []const u8 = "",
};

/// Explicit build-wired module name -> source file path mapping (e.g. `zm` -> `src/zimrmath.zig`).
pub const ModuleMap = struct {
    name: []const u8,
    path: []const u8,
};

/// One source file handed to the analyzer.
pub const Source = struct {
    path: []const u8,
    text: [:0]const u8,
    /// Report findings in this file. False for `--reads` and `--used-by` context files.
    is_checked: bool = true,
    /// True when the file carries a file-level `//! lint:off dead-code`.
    file_suppressed: bool = false,
    /// True for `--used-by` external consumer files whose code acts as live callers.
    is_consumer: bool = false,
    /// 1-based lines suppressed by `// lint:off dead-code` (directive line + next line if standalone).
    lines_let_pass: []const u32 = &.{},
    /// 1-based lines where a `// lint:off dead-code` comment stands (for stale-directive locations).
    directive_lines: []const u32 = &.{},
};

/// One finding emitted by `check`.
pub const Finding = struct {
    /// Borrowed from `Source.path`.
    path: []const u8,
    /// 1-based source location.
    line: u32,
    column: u32,
    /// Owned by caller's allocator.
    message: []u8,
};

/// Configuration for `check`.
pub const Options = struct {
    roots: []const RootSpec = &.{},
    modules: []const ModuleMap = &.{},
    /// When true, also flag private declarations inside production files that are ONLY reached
    /// by `test` blocks. Default false: flag `pub` test-only decls in production files while
    /// allowing same-file private test helpers and file-scope `testing` aliases.
    flag_private_test_only: bool = false,
};

/// Summary counts filled when `stats_out` is provided (useful for measurement and tests).
pub const Stats = struct {
    files_total: usize = 0,
    orphan_files: usize = 0,
    dead_decls: usize = 0,
    test_only_pub_decls: usize = 0,
    test_only_private_decls: usize = 0,
    stale_directives: usize = 0,
};

// ---- Internal graph representation ------------------------------------------------------------

const DeclKind = enum {
    fn_decl,
    var_decl,
    type_decl,
    test_decl,
    comptime_decl,
};

const ReachColor = enum {
    prod,
    suppressed,
    test_only,
};

const WildcardKind = enum {
    any,
    fn_only,
};

const WildcardRef = struct {
    name: []const u8,
    kind: WildcardKind,
    /// Same-file private methods may be called through an unresolved receiver inside that file.
    origin_file: *File, // lint:off decl-order: File and WildcardRef refer to each other
};

const Container = struct {
    id: u32,
    name: []const u8,
    file: *File, // lint:off decl-order: File holds containers and each container points to its file
    outer: ?*Container,
    node: Index,
    owner_decl: ?*Decl = null, // lint:off decl-order: Decl owns containers and each container names its owner
    is_file: bool = false,
    is_enum: bool = false,
    is_generic: bool = false,
    members: StringHashMap(*Decl) = .empty, // lint:off decl-order: mutual struct ref
    fields: StringHashMap(?Index) = .empty,
    comptimes: ArrayList(*Decl) = .empty, // lint:off decl-order: mutual struct ref
    api_exposed: bool = false,
    prod_live: bool = false,
    suppressed_live: bool = false,
    test_live: bool = false,

    fn isLiveFor(self: *const Container, color: ReachColor) bool {
        return switch (color) {
            .prod => self.prod_live,
            .suppressed => self.suppressed_live,
            .test_only => self.test_live,
        };
    }

    fn setLiveFor(self: *Container, color: ReachColor) void {
        switch (color) {
            .prod => self.prod_live = true,
            .suppressed => self.suppressed_live = true,
            .test_only => self.test_live = true,
        }
    }
};

const Decl = struct {
    id: u32,
    name: []const u8,
    file: *File, // lint:off decl-order: File owns Decls and each Decl points back to its File
    container: *Container,
    node: Index,
    name_token: u32,
    line: u32,
    column: u32,
    kind: DeclKind,
    is_pub: bool = false,
    is_export: bool = false,
    is_extern: bool = false,
    is_extern_var: bool = false,
    is_suppressed: bool = false,
    suppress_directive_line: u32 = 0,
    /// Containers created directly by this declaration (`struct`/`enum`/`union`, `if`/`switch`
    /// branched containers, or generic type-returning functions).
    owned_containers: ArrayList(*Container) = .empty,
    /// Direct references to other declarations.
    edges: ArrayList(*Decl) = .empty,
    /// Files imported inside this declaration's AST.
    import_edges: ArrayList(*File) = .empty, // lint:off decl-order: mutual struct ref
    /// Unresolved member/decl-literal names referenced from this declaration.
    wildcards: ArrayList(WildcardRef) = .empty,
    /// Concrete containers reflected via `@typeInfo(T)` (`.decls`/`.decl_names`) or dynamic `@hasDecl`/`@field`.
    typeinfo_targets: ArrayList(*Container) = .empty,
    /// Field names from `@typeInfo(Generic.field).@"struct".decl_names` (e.g. `Values.ranges`).
    typeinfo_field_names: ArrayList([]const u8) = .empty,
    /// Cached result of `resolveDeclTarget` (avoids repeated cross-file AST walks).
    resolved_target: ?ExprTarget = null, // lint:off decl-order: mutual struct ref
    /// Reachability flags.
    prod_live: bool = false,
    suppressed_live: bool = false,
    test_live: bool = false,
    api_root: bool = false,
    /// Whether this decl is an automatic root (entry/api/export/contract hook).
    is_root: bool = false,

    fn isLiveFor(self: *const Decl, color: ReachColor) bool {
        return switch (color) {
            .prod => self.prod_live,
            .suppressed => self.suppressed_live,
            .test_only => self.test_live,
        };
    }

    fn setLiveFor(self: *Decl, color: ReachColor) void {
        switch (color) {
            .prod => self.prod_live = true,
            .suppressed => self.suppressed_live = true,
            .test_only => self.test_live = true,
        }
    }

    /// True only when this declaration and every enclosing container owner are `pub`.
    /// Zig requires `pub` on members of private helper structs/functions so same-file tests
    /// can read `Helper.x`, even though nothing outside the file can import them.
    fn isEffectivelyPub(self: *const Decl) bool {
        if (!self.is_pub) {
            return false;
        }
        var cur: ?*const Container = self.container;
        while (cur) |c| {
            if (c.owner_decl) |owner| {
                if (!owner.is_pub) {
                    return false;
                }
            }
            cur = c.outer;
        }
        return true;
    }
};

const File = struct {
    index: u32,
    source: Source,
    canonical_path: []const u8 = "",
    parsed: ?Ast = null,
    ast: *const Ast = undefined,
    has_ast: bool = false,
    line_starts: []u32 = &.{},
    top: *Container = undefined,
    containers: AutoHashMap(Index, *Container) = .empty,
    import_cache: StringHashMap(?*File) = .empty,
    decls: ArrayList(*Decl) = .empty,
    tests: ArrayList(*Decl) = .empty,
    comptimes: ArrayList(*Decl) = .empty,
    is_entry: bool = false,
    is_api: bool = false,
    is_test_root: bool = false,
    is_shader_io: bool = false,
    is_build_zig: bool = false,
    entry_symbols: []const u8 = "",
    prod_imported: bool = false,
    suppressed_imported: bool = false,
    test_imported: bool = false,

    fn isImportedFor(self: *const File, color: ReachColor) bool {
        return switch (color) {
            .prod => self.prod_imported,
            .suppressed => self.suppressed_imported,
            .test_only => self.test_imported,
        };
    }

    fn setImportedFor(self: *File, color: ReachColor) void {
        switch (color) {
            .prod => self.prod_imported = true,
            .suppressed => self.suppressed_imported = true,
            .test_only => self.test_imported = true,
        }
    }
};

/// Inline small set of concrete containers an expression may refer to (handles `platform.current`'s
/// 5-way switch and `ClientApp`'s 2-way `if` with zero heap allocation).
const ContainerSet = struct {
    const cap: usize = 8;

    items: [cap]*Container = undefined,
    len: u8 = 0,
    overflow: bool = false,

    const empty: ContainerSet = .{};

    fn single(container: *Container) ContainerSet {
        var set: ContainerSet = .empty;
        set.items[0] = container;
        set.len = 1;
        return set;
    }

    fn add(self: *ContainerSet, container: *Container) void {
        if (self.overflow) {
            return;
        }
        for (self.items[0..self.len]) |existing| {
            if (existing == container) {
                return;
            }
        }
        if (self.len >= cap) {
            self.overflow = true;
            self.len = 0;
            return;
        }
        self.items[self.len] = container;
        self.len += 1;
    }

    fn merge(self: *ContainerSet, other: ContainerSet) void {
        if (other.overflow) {
            self.overflow = true;
            self.len = 0;
            return;
        }
        for (other.items[0..other.len]) |container| {
            self.add(container);
        }
    }

    fn slice(self: *const ContainerSet) []const *Container {
        return self.items[0..self.len];
    }
};

/// Result of resolving an expression for member access.
const ExprTarget = union(enum) {
    /// Concrete project containers (file, struct, union, enum, or multi-branch set).
    containers: ContainerSet,
    /// `@import("root")` - resolves against entry files.
    root_module,
    /// Known non-project target (`std`, `builtin`, primitives, literals) - never triggers wildcards.
    external,
    /// Unresolved (`anytype`, generic parameter, unknown call) - triggers conservative wildcard lookup.
    unknown,
};

const LocalBinding = struct {
    name: []const u8,
    target: ExprTarget,
};

const LineCol = struct { line: u32, col: u32 };

// ---- Small pure helpers -----------------------------------------------------------------------

fn isContainerTag(tag: Ast.Node.Tag) bool {
    return switch (tag) {
        .container_decl,
        .container_decl_trailing,
        .container_decl_two,
        .container_decl_two_trailing,
        .container_decl_arg,
        .container_decl_arg_trailing,
        .tagged_union,
        .tagged_union_trailing,
        .tagged_union_two,
        .tagged_union_two_trailing,
        .tagged_union_enum_tag,
        .tagged_union_enum_tag_trailing,
        => true,
        else => false,
    };
}

fn isEnumContainer(ast: *const Ast, node: Index) bool {
    const main_tok: u32 = ast.nodeMainToken(node);
    return ast.tokenTag(main_tok) == .keyword_enum;
}

fn buildLineStarts(gpa: Allocator, text: []const u8) Oom![]u32 {
    var starts: ArrayList(u32) = .empty;
    errdefer starts.deinit(gpa);
    try starts.append(gpa, 0);
    for (text, 0..) |c, i| {
        if (c == '\n') {
            try starts.append(gpa, @intCast(i + 1));
        }
    }
    return starts.toOwnedSlice(gpa);
}

fn tokenLineCol(file: *const File, tok: u32) LineCol {
    const off: u32 = file.ast.tokenStart(tok);
    const starts: []const u32 = file.line_starts;
    if (starts.len == 0) {
        const loc: Ast.Location = file.ast.tokenLocation(0, tok);
        return .{ .line = @intCast(loc.line + 1), .col = @intCast(loc.column + 1) };
    }
    var lo: usize = 0;
    var hi: usize = starts.len;
    while (lo + 1 < hi) {
        const mid: usize = lo + (hi - lo) / 2;
        if (starts[mid] <= off) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return .{ .line = @intCast(lo + 1), .col = @intCast(off - starts[lo] + 1) };
}

fn isPrimitiveTypeName(name: []const u8) bool {
    // Note: `"type"` and `"anytype"` are intentionally NOT here - a parameter typed `comptime T: type`
    // or `x: anytype` is a generic placeholder whose `.member` calls must trigger wildcard resolution,
    // not be discarded as an external primitive.
    const prims = [_][]const u8{
        "void",         "bool",           "noreturn",    "anyerror",     "anyopaque",
        "comptime_int", "comptime_float", "u8",          "u16",          "u32",
        "u64",          "u128",           "usize",       "i8",           "i16",
        "i32",          "i64",            "i128",        "isize",        "f16",
        "f32",          "f64",            "f80",         "f128",         "c_char",
        "c_short",      "c_ushort",       "c_int",       "c_uint",       "c_long",
        "c_ulong",      "c_longlong",     "c_ulonglong", "c_longdouble",
    };
    for (prims) |prim| {
        if (eql(u8, name, prim)) {
            return true;
        }
    }
    return false;
}

fn isStdDuckHook(name: []const u8) bool {
    const hooks = [_][]const u8{
        "format",
        "hash",
        "eql",
        "hashAdapted",
        "eqlAdapted",
        "jsonParse",
        "jsonParseFromValue",
        "jsonStringify",
    };
    for (hooks) |hook| {
        if (eql(u8, name, hook)) {
            return true;
        }
    }
    return false;
}

fn isShaderIoSection(name: []const u8) bool {
    const sections = [_][]const u8{
        "Attributes",
        "Builtins",
        "Inputs",
        "Outputs",
        "Ubo",
        "Uniforms",
        "Samplers",
        "Storage",
        "ubo_group",
        "sampler_config",
        "view_dim",
        "sample_kind",
        "Out",
        "Io",
    };
    for (sections) |section| {
        if (eql(u8, name, section)) {
            return true;
        }
    }
    return false;
}

fn isStandardEntryName(name: []const u8) bool {
    const entries = [_][]const u8{
        "main",
        "app",
        "zimr_app",
        "std_options",
        "panic",
        "debug",
        "os",
        "shaderMain",
        "Io",
        "Out",
        "job_kernels",
        "registry",
        "build",
    };
    for (entries) |entry| {
        if (eql(u8, name, entry)) {
            return true;
        }
    }
    return false;
}

fn isComputeContractName(name: []const u8) bool {
    return eql(u8, name, "config") or eql(u8, name, "Buffers") or eql(u8, name, "Params");
}

fn isRefAllDeclsName(name: []const u8) bool {
    return eql(u8, name, "refAllDecls") or eql(u8, name, "refAllDeclsRecursive");
}

fn extractLintAlias(source: []const u8) ?[]const u8 {
    var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, source, '\n');
    var checked: u32 = 0;
    while (lines.next()) |raw| : (checked += 1) {
        if (checked > 16) {
            break;
        }
        const text: []const u8 = trim(u8, raw, " \t\r");
        if (!startsWith(u8, text, "//!")) {
            if (text.len > 0) {
                break;
            }
            continue;
        }
        const marker: []const u8 = "//! lint:alias";
        if (!startsWith(u8, text, marker)) {
            continue;
        }
        const rest: []const u8 = trim(u8, text[marker.len..], " \t");
        var end: usize = 0;
        while (end < rest.len) : (end += 1) {
            const c: u8 = rest[end];
            if (c == ' ' or c == '\t' or c == ':' or c == '\r') {
                break;
            }
        }
        if (end > 0) {
            return rest[0..end];
        }
    }
    return null;
}

fn unquoteStringLiteral(raw: []const u8) ?[]const u8 {
    if (raw.len < 2 or raw[0] != '"' or raw[raw.len - 1] != '"') {
        return null;
    }
    return raw[1 .. raw.len - 1];
}

fn containsLine(lines: []const u32, target: u32) bool {
    for (lines) |line| {
        if (line == target) {
            return true;
        }
    }
    return false;
}

/// Find the 1-based line of the `// lint:off dead-code` comment that covers `line_a` or `line_b`.
fn findDirectiveLine(directive_lines: []const u32, line_a: u32, line_b: u32) u32 {
    for (directive_lines) |dline| {
        if (dline == line_a or dline + 1 == line_a or dline == line_b or dline + 1 == line_b) {
            return dline;
        }
    }
    return line_a;
}

fn isImportCall(ast: *const Ast, node: Index) ?[]const u8 {
    var buf: [2]Index = undefined;
    const params: []const Index = ast.builtinCallParams(&buf, node) orelse return null;
    if (params.len != 1) {
        return null;
    }
    const builtin_name: []const u8 = ast.tokenSlice(ast.nodeMainToken(node));
    if (!eql(u8, builtin_name, "@import")) {
        return null;
    }
    if (ast.nodeTag(params[0]) != .string_literal) {
        return null;
    }
    return unquoteStringLiteral(ast.tokenSlice(ast.nodeMainToken(params[0])));
}

fn isRefAllDeclsCall(ast: *const Ast, buf: *[1]Index, node: Index) ?Ast.full.Call {
    const full_call: Ast.full.Call = ast.fullCall(buf, node) orelse return null;
    const fn_expr: Index = full_call.ast.fn_expr;
    const tag: Ast.Node.Tag = ast.nodeTag(fn_expr);
    if (tag == .identifier) {
        if (isRefAllDeclsName(ast.tokenSlice(ast.nodeMainToken(fn_expr)))) {
            return full_call;
        }
    } else if (tag == .field_access) {
        const field_tok: u32 = ast.nodeData(fn_expr).node_and_token[1];
        if (isRefAllDeclsName(ast.tokenSlice(field_tok))) {
            return full_call;
        }
    }
    return null;
}

fn isThisBuiltinCall(ast: *const Ast, node: Index) bool {
    return switch (ast.nodeTag(node)) {
        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => eql(
            u8,
            ast.tokenSlice(ast.nodeMainToken(node)),
            "@This",
        ),
        else => false,
    };
}

fn parseFile(gpa: Allocator, file: *File) void {
    file.parsed = Ast.parse(gpa, file.source.text, .{ .mode = .zig }) catch null;
    file.line_starts = buildLineStarts(gpa, file.source.text) catch &.{};
}

fn lessFileByPath(_: void, a: *File, b: *File) bool {
    return std.mem.lessThan(u8, a.source.path, b.source.path);
}

fn lessDeclByLoc(_: void, a: *Decl, b: *Decl) bool {
    if (a.line != b.line) {
        return a.line < b.line;
    }
    return a.column < b.column;
}

fn kindLabel(decl: *const Decl) []const u8 {
    return switch (decl.kind) {
        .fn_decl => "fn",
        .type_decl => "type",
        .var_decl => "decl",
        .test_decl => "test",
        .comptime_decl => "comptime",
    };
}

// ---- Whole-program analyzer -------------------------------------------------------------------

const Program = struct {
    arena: Allocator,
    files: []*File = &.{},
    containers: ArrayList(*Container) = .empty,
    decls: ArrayList(*Decl) = .empty,
    file_of_path: StringHashMap(*File) = .empty,
    /// Explicit `--module` and `//! lint:alias` mappings.
    file_of_module: StringHashMap(*File) = .empty,
    /// Unique filename stem among checked files (takes precedence over `--reads` files).
    checked_file_of_stem: StringHashMap(?*File) = .empty,
    /// Unique filename stem across all files (fallback when not found in `checked_file_of_stem`).
    file_of_stem: StringHashMap(?*File) = .empty,
    /// All declarations indexed by name for fast wildcard matching.
    decls_by_name: StringHashMap(ArrayList(*Decl)) = .empty,
    /// Guard set preventing infinite recursion in `resolveDeclTarget`.
    resolving_decls: AutoHashMap(u32, void) = .empty,

    fn createContainer(
        self: *Program,
        file: *File,
        node: Index,
        outer: ?*Container,
        name: []const u8,
        owner_decl: ?*Decl,
    ) Oom!*Container {
        const container: *Container = try self.arena.create(Container);
        container.* = .{
            .id = @intCast(self.containers.items.len),
            .name = name,
            .file = file,
            .outer = outer,
            .node = node,
            .owner_decl = owner_decl,
            .is_file = node == .root,
            .is_enum = if (node == .root) false else isEnumContainer(file.ast, node),
            .is_generic = if (outer) |o| o.is_generic else false,
        };
        try self.containers.append(self.arena, container);
        try file.containers.put(self.arena, node, container);
        return container;
    }

    fn createDecl(
        self: *Program,
        file: *File,
        container: *Container,
        node: Index,
        name: []const u8,
        name_token: u32,
        kind: DeclKind,
    ) Oom!*Decl {
        const lc: LineCol = tokenLineCol(file, name_token);
        const first_lc: LineCol = tokenLineCol(file, file.ast.firstToken(node));
        const suppressed: bool = containsLine(file.source.lines_let_pass, lc.line) or
            containsLine(file.source.lines_let_pass, first_lc.line);
        const directive_line: u32 = if (suppressed)
            findDirectiveLine(file.source.directive_lines, lc.line, first_lc.line)
        else
            0;

        const decl: *Decl = try self.arena.create(Decl);
        decl.* = .{
            .id = @intCast(self.decls.items.len),
            .name = name,
            .file = file,
            .container = container,
            .node = node,
            .name_token = name_token,
            .line = lc.line,
            .column = lc.col,
            .kind = kind,
            .is_suppressed = suppressed,
            .suppress_directive_line = directive_line,
        };
        try self.decls.append(self.arena, decl);
        if (kind == .test_decl) {
            try file.tests.append(self.arena, decl);
        } else if (kind == .comptime_decl) {
            try container.comptimes.append(self.arena, decl);
            try file.comptimes.append(self.arena, decl);
        } else {
            try file.decls.append(self.arena, decl);
            const gop: StringHashMap(ArrayList(*Decl)).GetOrPutResult =
                try self.decls_by_name.getOrPut(self.arena, name);
            if (!gop.found_existing) {
                gop.value_ptr.* = .empty;
            }
            try gop.value_ptr.append(self.arena, decl);
        }
        return decl;
    }

    /// Recursively discover any container nodes constructed inside an expression (direct `struct`,
    /// `if`/`switch` branched containers like `ClientApp`, or `fn(...) type { return struct {}; }`).
    fn collectOwnedContainers(
        self: *Program,
        file: *File,
        parent: *Container,
        owner: *Decl,
        node: Index,
        mark_generic: bool,
    ) Oom!void {
        const ast: *const Ast = file.ast;
        const tag: Ast.Node.Tag = ast.nodeTag(node);
        if (isContainerTag(tag)) {
            const child: *Container = try self.createContainer(file, node, parent, owner.name, owner);
            if (mark_generic) {
                child.is_generic = true;
            }
            try owner.owned_containers.append(self.arena, child);
            try self.populateContainer(child);
            return;
        }
        switch (tag) {
            .grouped_expression => {
                try self.collectOwnedContainers(
                    file,
                    parent,
                    owner,
                    ast.nodeData(node).node_and_token[0],
                    mark_generic,
                );
            },
            .@"comptime" => {
                try self.collectOwnedContainers(file, parent, owner, ast.nodeData(node).node, mark_generic);
            },
            .if_simple, .@"if" => {
                const full_if: Ast.full.If = ast.fullIf(node) orelse return;
                try self.collectOwnedContainers(file, parent, owner, full_if.ast.then_expr, mark_generic);
                if (full_if.ast.else_expr.unwrap()) |else_expr| {
                    try self.collectOwnedContainers(file, parent, owner, else_expr, mark_generic);
                }
            },
            .@"switch", .switch_comma => {
                const full_switch: Ast.full.Switch = ast.fullSwitch(node) orelse return;
                for (full_switch.ast.cases) |case_node| {
                    const full_case: Ast.full.SwitchCase = ast.fullSwitchCase(case_node) orelse continue;
                    try self.collectOwnedContainers(file, parent, owner, full_case.ast.target_expr, mark_generic);
                }
            },
            .block, .block_semicolon, .block_two, .block_two_semicolon => {
                var buf: [2]Index = undefined;
                const stmts: []const Index = ast.blockStatements(&buf, node) orelse return;
                for (stmts) |stmt| {
                    try self.collectOwnedContainers(file, parent, owner, stmt, mark_generic);
                }
            },
            .@"return" => {
                if (ast.nodeData(node).opt_node.unwrap()) |ret_val| {
                    try self.collectOwnedContainers(file, parent, owner, ret_val, mark_generic);
                }
            },
            else => {},
        }
    }

    fn populateContainer(self: *Program, container: *Container) Oom!void {
        const file: *File = container.file;
        const ast: *const Ast = file.ast;
        var member_buf: [2]Index = undefined;
        const members: []const Index = if (container.node == .root)
            ast.rootDecls()
        else if (ast.fullContainerDecl(&member_buf, container.node)) |cd|
            cd.ast.members
        else
            return;

        for (members) |member| {
            const mtag: Ast.Node.Tag = ast.nodeTag(member);
            if (ast.fullContainerField(member)) |field| {
                const fname: []const u8 = ast.tokenSlice(field.ast.main_token);
                const ftype: ?Index = field.ast.type_expr.unwrap();
                try container.fields.put(self.arena, fname, ftype);
                if (ftype) |ft| {
                    if (isContainerTag(ast.nodeTag(ft))) {
                        const anon: *Container = try self.createContainer(
                            file,
                            ft,
                            container,
                            fname,
                            container.owner_decl,
                        );
                        try self.populateContainer(anon);
                    }
                }
            } else if (ast.fullVarDecl(member)) |vd| {
                const name_tok: u32 = vd.ast.mut_token + 1;
                const name: []const u8 = ast.tokenSlice(name_tok);
                if (eql(u8, name, "_")) {
                    continue;
                }
                const init_opt: ?Index = vd.ast.init_node.unwrap();
                const is_type: bool = if (init_opt) |init_node|
                    isContainerTag(ast.nodeTag(init_node))
                else
                    false;
                const decl: *Decl = try self.createDecl(
                    file,
                    container,
                    member,
                    name,
                    name_tok,
                    if (is_type) .type_decl else .var_decl,
                );
                decl.is_pub = vd.visib_token != null;
                if (vd.extern_export_token) |et| {
                    const etag: std.zig.Token.Tag = ast.tokenTag(et);
                    decl.is_export = etag == .keyword_export;
                    decl.is_extern = etag == .keyword_extern;
                    decl.is_extern_var = etag == .keyword_extern and ast.tokenTag(vd.ast.mut_token) == .keyword_var;
                }
                try container.members.put(self.arena, name, decl);
                if (init_opt) |init_node| {
                    try self.collectOwnedContainers(file, container, decl, init_node, false);
                    if (decl.owned_containers.items.len > 0) {
                        decl.kind = .type_decl;
                    }
                }
            } else if (mtag == .fn_decl) {
                const proto_node: Index, const body_node: Index = ast.nodeData(member).node_and_node;
                var proto_buf: [1]Index = undefined;
                const proto: Ast.full.FnProto = ast.fullFnProto(&proto_buf, proto_node) orelse continue;
                const name_tok: u32 = proto.name_token orelse continue;
                const name: []const u8 = ast.tokenSlice(name_tok);
                const decl: *Decl = try self.createDecl(file, container, member, name, name_tok, .fn_decl);
                decl.is_pub = proto.visib_token != null;
                if (proto.extern_export_inline_token) |et| {
                    const etag: std.zig.Token.Tag = ast.tokenTag(et);
                    decl.is_export = etag == .keyword_export;
                    decl.is_extern = etag == .keyword_extern;
                }
                try container.members.put(self.arena, name, decl);
                // Generic type-returning function (`fn Foo(T: type) type { return struct { ... }; }`).
                if (proto.ast.return_type.unwrap()) |rt| {
                    if (ast.nodeTag(rt) == .identifier and eql(u8, ast.tokenSlice(ast.nodeMainToken(rt)), "type")) {
                        try self.collectOwnedContainers(file, container, decl, body_node, true);
                    }
                }
            } else if (mtag == .fn_proto or mtag == .fn_proto_simple or mtag == .fn_proto_one or
                mtag == .fn_proto_multi)
            {
                // Extern fn declaration without body (`extern fn foo() void;`).
                var proto_buf: [1]Index = undefined;
                const proto: Ast.full.FnProto = ast.fullFnProto(&proto_buf, member) orelse continue;
                const name_tok: u32 = proto.name_token orelse continue;
                const name: []const u8 = ast.tokenSlice(name_tok);
                const decl: *Decl = try self.createDecl(file, container, member, name, name_tok, .fn_decl);
                decl.is_pub = proto.visib_token != null;
                if (proto.extern_export_inline_token) |et| {
                    const etag: std.zig.Token.Tag = ast.tokenTag(et);
                    decl.is_export = etag == .keyword_export;
                    decl.is_extern = etag == .keyword_extern;
                }
                try container.members.put(self.arena, name, decl);
            } else if (mtag == .test_decl) {
                const tok: u32 = ast.nodeMainToken(member);
                _ = try self.createDecl(file, container, member, "<test>", tok, .test_decl);
            } else if (mtag == .@"comptime") {
                const tok: u32 = ast.nodeMainToken(member);
                _ = try self.createDecl(file, container, member, "<comptime>", tok, .comptime_decl);
            }
        }
    }

    // ---- Module & lexical lookup --------------------------------------------------------------

    fn resolveImport(
        self: *Program,
        from_file: *File,
        spec: []const u8,
    ) Oom!?*File {
        if (eql(u8, spec, "std") or eql(u8, spec, "builtin") or eql(u8, spec, "root")) {
            return null;
        }
        if (from_file.import_cache.get(spec)) |cached| {
            return cached;
        }
        const resolved: ?*File = blk: {
            if (endsWith(u8, spec, ".zig")) {
                const dir: []const u8 = std.fs.path.dirname(from_file.canonical_path) orelse ".";
                const joined: []const u8 = try std.fs.path.resolveAlloc(self.arena, &.{ dir, spec });
                if (self.file_of_path.get(joined)) |found| {
                    break :blk found;
                }
                const stem: []const u8 = std.fs.path.stem(spec);
                if (self.file_of_module.get(stem)) |found| {
                    break :blk found;
                }
                break :blk null;
            }
            if (self.file_of_module.get(spec)) |found| {
                break :blk found;
            }
            if (self.checked_file_of_stem.get(spec)) |unique_opt| {
                if (unique_opt) |found| {
                    break :blk found;
                }
            }
            if (self.file_of_stem.get(spec)) |unique_opt| {
                if (unique_opt) |found| {
                    break :blk found;
                }
            }
            break :blk null;
        };
        try from_file.import_cache.put(self.arena, spec, resolved);
        return resolved;
    }

    fn lookupContainerDecl(container: *Container, name: []const u8) ?*Decl {
        var cur: ?*Container = container;
        while (cur) |c| : (cur = c.outer) {
            if (c.members.get(name)) |decl| {
                return decl;
            }
        }
        return null;
    }

    fn lookupLocal(locals: []const LocalBinding, name: []const u8) ?ExprTarget {
        var i: usize = locals.len;
        while (i > 0) {
            i -= 1;
            if (eql(u8, locals[i].name, name)) {
                return locals[i].target;
            }
        }
        return null;
    }

    /// Resolve a `Decl` to the `ContainerSet` that its type/value refers to (memoized on `Decl`).
    fn resolveDeclTarget(self: *Program, decl: *Decl) Oom!ExprTarget {
        if (decl.resolved_target) |cached| {
            return cached;
        }
        if (decl.owned_containers.items.len > 0) {
            var set: ContainerSet = .empty;
            for (decl.owned_containers.items) |owned| {
                set.add(owned);
            }
            const res: ExprTarget = if (set.overflow) .unknown else .{ .containers = set };
            decl.resolved_target = res;
            return res;
        }
        if (self.resolving_decls.contains(decl.id)) {
            return .unknown;
        }
        try self.resolving_decls.put(self.arena, decl.id, {});
        defer _ = self.resolving_decls.remove(decl.id);

        const ast: *const Ast = decl.file.ast;
        const result: ExprTarget = blk: {
            if (ast.fullVarDecl(decl.node)) |vd| {
                if (vd.ast.type_node.unwrap()) |tn| {
                    const t_target: ExprTarget = try self.resolveExprTarget(decl.container, &.{}, tn);
                    if (t_target == .containers and t_target.containers.len > 0) {
                        break :blk t_target;
                    }
                }
                if (vd.ast.init_node.unwrap()) |init_node| {
                    break :blk try self.resolveExprTarget(decl.container, &.{}, init_node);
                }
            } else if (ast.nodeTag(decl.node) == .fn_decl) {
                const proto_node: Index = ast.nodeData(decl.node).node_and_node[0];
                var proto_buf: [1]Index = undefined;
                if (ast.fullFnProto(&proto_buf, proto_node)) |proto| {
                    if (proto.ast.return_type.unwrap()) |rt| {
                        break :blk try self.resolveExprTarget(decl.container, &.{}, rt);
                    }
                }
            }
            break :blk .unknown;
        };
        if (result != .unknown or self.resolving_decls.count() == 1) {
            decl.resolved_target = result;
        }
        return result;
    }

    /// Resolve an expression or type expression to its target containers (unwrapping pointers,
    /// slices, optionals, arrays, error unions, `if`/`switch` branches, and simple generic wrappers).
    fn resolveExprTarget(
        self: *Program,
        in: *Container,
        locals: []const LocalBinding,
        node: Index,
    ) Oom!ExprTarget {
        const ast: *const Ast = in.file.ast;
        const tag: Ast.Node.Tag = ast.nodeTag(node);
        const data: Ast.Node.Data = ast.nodeData(node);
        switch (tag) {
            .identifier => {
                const name: []const u8 = ast.tokenSlice(ast.nodeMainToken(node));
                if (isPrimitiveTypeName(name)) {
                    return .external;
                }
                if (lookupLocal(locals, name)) |local_target| {
                    return local_target;
                }
                if (lookupContainerDecl(in, name)) |decl| {
                    return self.resolveDeclTarget(decl);
                }
                return .unknown;
            },
            .number_literal,
            .string_literal,
            .multiline_string_literal,
            .char_literal,
            .unreachable_literal,
            .error_value,
            .error_set_decl,
            => return .external,
            .grouped_expression, .unwrap_optional => {
                return self.resolveExprTarget(in, locals, data.node_and_token[0]);
            },
            .deref, .address_of, .@"try", .@"comptime", .@"nosuspend", .optional_type => {
                return self.resolveExprTarget(in, locals, data.node);
            },
            .ptr_type_aligned, .ptr_type_sentinel, .ptr_type, .ptr_type_bit_range => {
                const pt: Ast.full.PtrType = ast.fullPtrType(node) orelse return .unknown;
                return self.resolveExprTarget(in, locals, pt.ast.child_type);
            },
            .array_type, .array_type_sentinel => {
                const at: Ast.full.ArrayType = ast.fullArrayType(node) orelse return .unknown;
                return self.resolveExprTarget(in, locals, at.ast.elem_type);
            },
            .error_union => {
                return self.resolveExprTarget(in, locals, data.node_and_node[1]);
            },
            .array_access, .@"orelse", .@"catch" => {
                return self.resolveExprTarget(in, locals, data.node_and_node[0]);
            },
            .slice_open, .slice, .slice_sentinel => {
                const sl: Ast.full.Slice = ast.fullSlice(node) orelse return .unknown;
                return self.resolveExprTarget(in, locals, sl.ast.sliced);
            },
            .if_simple, .@"if" => {
                const full_if: Ast.full.If = ast.fullIf(node) orelse return .unknown;
                const t1: ExprTarget = try self.resolveExprTarget(in, locals, full_if.ast.then_expr);
                const else_expr: Index = full_if.ast.else_expr.unwrap() orelse return t1;
                const t2: ExprTarget = try self.resolveExprTarget(in, locals, else_expr);
                return mergeExprTargets(t1, t2);
            },
            .@"switch", .switch_comma => {
                const full_switch: Ast.full.Switch = ast.fullSwitch(node) orelse return .unknown;
                var acc: ContainerSet = .empty;
                var saw_container: bool = false;
                for (full_switch.ast.cases) |case_node| {
                    const full_case: Ast.full.SwitchCase = ast.fullSwitchCase(case_node) orelse continue;
                    const ct: ExprTarget = try self.resolveExprTarget(in, locals, full_case.ast.target_expr);
                    switch (ct) {
                        .containers => |cset| {
                            saw_container = true;
                            acc.merge(cset);
                        },
                        .unknown => return .unknown,
                        .external, .root_module => {},
                    }
                }
                if (acc.overflow) {
                    return .unknown;
                }
                return if (saw_container) .{ .containers = acc } else .unknown;
            },
            .field_access => {
                const lhs: Index, const name_tok: u32 = data.node_and_token;
                const name: []const u8 = ast.tokenSlice(name_tok);
                const lhs_target: ExprTarget = try self.resolveExprTarget(in, locals, lhs);
                switch (lhs_target) {
                    .external => return .external,
                    .unknown => return .unknown,
                    .root_module => return .unknown,
                    .containers => |cset| {
                        var out: ContainerSet = .empty;
                        var saw_any: bool = false;
                        for (cset.slice()) |container| {
                            if (container.members.get(name)) |member_decl| {
                                const mt: ExprTarget = try self.resolveDeclTarget(member_decl);
                                if (mt == .containers) {
                                    out.merge(mt.containers);
                                    saw_any = true;
                                } else if (mt == .external) {
                                    saw_any = true;
                                }
                            } else if (container.fields.get(name)) |ftype_opt| {
                                if (ftype_opt) |ft| {
                                    const ft_target: ExprTarget = try self.resolveExprTarget(container, &.{}, ft);
                                    if (ft_target == .containers) {
                                        out.merge(ft_target.containers);
                                        saw_any = true;
                                    } else if (ft_target == .external) {
                                        saw_any = true;
                                    }
                                }
                            }
                        }
                        if (out.overflow) {
                            return .unknown;
                        }
                        if (out.len > 0) {
                            return .{ .containers = out };
                        }
                        // `.items` on ArrayList(T) where ArrayList already resolved to T.
                        if (eql(u8, name, "items") or eql(u8, name, "ptr")) {
                            return lhs_target;
                        }
                        return if (saw_any) .external else .unknown;
                    },
                }
            },
            .call_one, .call_one_comma, .call, .call_comma => {
                var buf: [1]Index = undefined;
                const call: Ast.full.Call = ast.fullCall(&buf, node) orelse return .unknown;
                const callee_target: ExprTarget = try self.resolveCallReturnTarget(in, locals, call);
                return callee_target;
            },
            .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                var buf: [2]Index = undefined;
                const params: []const Index = ast.builtinCallParams(&buf, node) orelse return .unknown;
                const bname: []const u8 = ast.tokenSlice(ast.nodeMainToken(node));
                if (eql(u8, bname, "@import") and params.len == 1) {
                    const spec: []const u8 = isImportCall(ast, node) orelse return .unknown;
                    if (eql(u8, spec, "root")) {
                        return .root_module;
                    }
                    if (eql(u8, spec, "std") or eql(u8, spec, "builtin")) {
                        return .external;
                    }
                    const imported_file: *File = (try self.resolveImport(in.file, spec)) orelse return .external;
                    if (!imported_file.has_ast) {
                        return .external;
                    }
                    return .{ .containers = ContainerSet.single(imported_file.top) };
                }
                if (eql(u8, bname, "@This")) {
                    return .{ .containers = ContainerSet.single(in) };
                }
                if (eql(u8, bname, "@as") and params.len >= 1) {
                    return self.resolveExprTarget(in, locals, params[0]);
                }
                if (eql(u8, bname, "@TypeOf") and params.len >= 1) {
                    return self.resolveExprTarget(in, locals, params[0]);
                }
                const keeps_type: bool = eql(u8, bname, "@constCast") or
                    eql(u8, bname, "@alignCast") or eql(u8, bname, "@volatileCast");
                if (keeps_type and params.len >= 1) {
                    return self.resolveExprTarget(in, locals, params[0]);
                }
                if (eql(u8, bname, "@ptrCast") or eql(u8, bname, "@intCast") or eql(u8, bname, "@floatFromInt") or
                    eql(u8, bname, "@intFromFloat") or eql(u8, bname, "@embedFile"))
                {
                    return .external;
                }
                return .unknown;
            },
            .struct_init,
            .struct_init_comma,
            .struct_init_one,
            .struct_init_one_comma,
            => {
                var buf: [2]Index = undefined;
                const si: Ast.full.StructInit = ast.fullStructInit(&buf, node) orelse return .unknown;
                if (si.ast.type_expr.unwrap()) |te| {
                    return self.resolveExprTarget(in, locals, te);
                }
                return .unknown;
            },
            else => {
                if (isContainerTag(tag)) {
                    if (in.file.containers.get(node)) |c| {
                        return .{ .containers = ContainerSet.single(c) };
                    }
                }
                return .unknown;
            },
        }
    }

    fn mergeExprTargets(a: ExprTarget, b: ExprTarget) ExprTarget {
        if (a == .containers and b == .containers) {
            var set: ContainerSet = a.containers;
            set.merge(b.containers);
            return if (set.overflow) .unknown else .{ .containers = set };
        }
        if (a == .containers and b == .external) {
            return a;
        }
        if (b == .containers and a == .external) {
            return b;
        }
        if (a == .external and b == .external) {
            return .external;
        }
        return .unknown;
    }

    fn resolveCallReturnTarget(
        self: *Program,
        in: *Container,
        locals: []const LocalBinding,
        call: Ast.full.Call,
    ) Oom!ExprTarget {
        const ast: *const Ast = in.file.ast;
        const fn_expr: Index = call.ast.fn_expr;
        // Recognize `ArrayList(T)` / `AutoHashMap(K, V)` / `StringHashMap(V)` type constructors so
        // `list.items[i].method()` and `map.getPtr(k).?.method()` resolve cleanly to `T` / `V`.
        const callee_name: ?[]const u8 = switch (ast.nodeTag(fn_expr)) {
            .identifier => ast.tokenSlice(ast.nodeMainToken(fn_expr)),
            .field_access => ast.tokenSlice(ast.nodeData(fn_expr).node_and_token[1]),
            else => null,
        };
        if (callee_name) |cname| {
            const is_list_ctor: bool = eql(u8, cname, "ArrayList") or
                eql(u8, cname, "ArrayListUnmanaged") or eql(u8, cname, "MultiArrayList") or
                eql(u8, cname, "SegmentedList") or eql(u8, cname, "BoundedArray");
            if (is_list_ctor and call.ast.params.len >= 1) {
                return self.resolveExprTarget(in, locals, call.ast.params[0]);
            }
            const is_map_ctor: bool = eql(u8, cname, "StringHashMap") or
                eql(u8, cname, "StringHashMapUnmanaged") or eql(u8, cname, "StringArrayHashMap");
            if (is_map_ctor and call.ast.params.len >= 1) {
                return self.resolveExprTarget(in, locals, call.ast.params[0]);
            }
            const is_kv_map: bool = eql(u8, cname, "AutoHashMap") or
                eql(u8, cname, "AutoHashMapUnmanaged") or eql(u8, cname, "AutoArrayHashMap") or
                eql(u8, cname, "HashMap") or eql(u8, cname, "HashMapUnmanaged");
            if (is_kv_map and call.ast.params.len >= 2) {
                return self.resolveExprTarget(in, locals, call.ast.params[1]);
            }
            const is_first_type_arg: bool = eql(u8, cname, "values") or
                eql(u8, cname, "tags") or eql(u8, cname, "stringToEnum") or
                eql(u8, cname, "zeroes") or eql(u8, cname, "zeroInit") or
                eql(u8, cname, "create") or eql(u8, cname, "alloc") or
                eql(u8, cname, "dupe") or eql(u8, cname, "dupeZ") or
                eql(u8, cname, "bytesAsValue") or eql(u8, cname, "bytesAsSlice");
            if (is_first_type_arg and call.ast.params.len >= 1) {
                const arg_res: ExprTarget = try self.resolveExprTarget(in, locals, call.ast.params[0]);
                if (arg_res == .containers) {
                    return arg_res;
                }
            }
        }
        const fn_res: ExprTarget = try self.resolveExprTarget(in, locals, fn_expr);
        // An arbitrary external call (`std.foo(...)`) may still return a project type (or slice of
        // one), so never poison its result with `.external` - keep `.external` only for namespace
        // chains (`std.mem.eql`) and literals.
        return if (fn_res == .external) .unknown else fn_res;
    }

    // ---- Reference walking for one Decl -------------------------------------------------------

    fn addEdge(self: *Program, from: *Decl, to: *Decl) Oom!void {
        for (from.edges.items) |existing| {
            if (existing == to) {
                return;
            }
        }
        try from.edges.append(self.arena, to);
    }

    fn addImportEdge(self: *Program, from: *Decl, target_file: *File) Oom!void {
        for (from.import_edges.items) |existing| {
            if (existing == target_file) {
                return;
            }
        }
        try from.import_edges.append(self.arena, target_file);
    }

    fn addWildcard(
        self: *Program,
        from: *Decl,
        name: []const u8,
        kind: WildcardKind,
    ) Oom!void {
        for (from.wildcards.items) |existing| {
            if (eql(u8, existing.name, name) and existing.kind == kind) {
                return;
            }
        }
        try from.wildcards.append(self.arena, .{
            .name = name,
            .kind = kind,
            .origin_file = from.file,
        });
    }

    fn analyzeDecl(self: *Program, decl: *Decl) Oom!void {
        const ast: *const Ast = decl.file.ast;
        var locals: ArrayList(LocalBinding) = .empty;
        const tag: Ast.Node.Tag = ast.nodeTag(decl.node);
        switch (decl.kind) {
            .fn_decl => {
                if (tag == .fn_decl) {
                    const proto_node: Index, const body_node: Index = ast.nodeData(decl.node).node_and_node;
                    const ret_target: ExprTarget = try self.analyzeFnProto(decl, proto_node, &locals);
                    try self.walkExpr(decl, decl.container, &locals, body_node, .empty, ret_target, false);
                } else {
                    _ = try self.analyzeFnProto(decl, decl.node, &locals);
                }
            },
            .var_decl, .type_decl => {
                const vd: Ast.full.VarDecl = ast.fullVarDecl(decl.node) orelse return;
                var expected: ContainerSet = .empty;
                if (vd.ast.type_node.unwrap()) |tn| {
                    try self.walkExpr(decl, decl.container, &locals, tn, .empty, .unknown, false);
                    const t_res: ExprTarget = try self.resolveExprTarget(decl.container, locals.items, tn);
                    if (t_res == .containers) {
                        expected = t_res.containers;
                    }
                }
                if (vd.ast.init_node.unwrap()) |init_node| {
                    try self.walkExpr(decl, decl.container, &locals, init_node, expected, .unknown, false);
                }
            },
            .test_decl => {
                const body_node: Index = ast.nodeData(decl.node).opt_token_and_node[1];
                try self.walkExpr(decl, decl.container, &locals, body_node, .empty, .unknown, false);
            },
            .comptime_decl => {
                const body_node: Index = ast.nodeData(decl.node).node;
                try self.walkExpr(decl, decl.container, &locals, body_node, .empty, .unknown, false);
            },
        }
    }

    fn analyzeFnProto(
        self: *Program,
        decl: *Decl,
        proto_node: Index,
        locals: *ArrayList(LocalBinding),
    ) Oom!ExprTarget {
        const ast: *const Ast = decl.file.ast;
        var proto_buf: [1]Index = undefined;
        const proto: Ast.full.FnProto = ast.fullFnProto(&proto_buf, proto_node) orelse return .unknown;
        var param_it: Ast.full.FnProto.Iterator = proto.iterate(ast);
        while (param_it.next()) |param| {
            var ptarget: ExprTarget = .unknown;
            if (param.type_expr) |te| {
                try self.walkExpr(decl, decl.container, locals, te, .empty, .unknown, false);
                ptarget = try self.resolveExprTarget(decl.container, locals.items, te);
            }
            if (param.name_token) |nt| {
                try locals.append(self.arena, .{ .name = ast.tokenSlice(nt), .target = ptarget });
            }
        }
        var ret_target: ExprTarget = .unknown;
        if (proto.ast.return_type.unwrap()) |rt| {
            try self.walkExpr(decl, decl.container, locals, rt, .empty, .unknown, false);
            ret_target = try self.resolveExprTarget(decl.container, locals.items, rt);
        }
        if (proto.ast.align_expr.unwrap()) |ae| {
            try self.walkExpr(decl, decl.container, locals, ae, .empty, .unknown, false);
        }
        if (proto.ast.addrspace_expr.unwrap()) |ase| {
            try self.walkExpr(decl, decl.container, locals, ase, .empty, .unknown, false);
        }
        if (proto.ast.section_expr.unwrap()) |se| {
            try self.walkExpr(decl, decl.container, locals, se, .empty, .unknown, false);
        }
        if (proto.ast.callconv_expr.unwrap()) |ce| {
            try self.walkExpr(decl, decl.container, locals, ce, .empty, .unknown, false);
        }
        return ret_target;
    }

    /// Walk only the `@import("...")` expressions inside a `refAllDecls(...)` argument so test
    /// aggregators still register imported files without marking every decl inside them live.
    fn collectImportsOnly(self: *Program, decl: *Decl, node: Index) Oom!void {
        const ast: *const Ast = decl.file.ast;
        if (isImportCall(ast, node)) |spec| {
            if (try self.resolveImport(decl.file, spec)) |target_file| {
                try self.addImportEdge(decl, target_file);
            }
            return;
        }
        var buf: ChildBuffer = .{};
        var it: ChildIterator = allChildren(ast, node, &buf);
        while (it.next()) |child| {
            try self.collectImportsOnly(decl, child);
        }
    }

    /// Recognise `kompute` kernel registration calls (`k.installKernel(@This(), "name")`,
    /// `k.installKernelLean(@This(), name)`, `k.installKernels(@This())`) and wire edges to the
    /// named kernel functions plus the compute contract (`config`, `Buffers`, `Params`).
    fn maybeHandleKomputeInstall(
        self: *Program,
        decl: *Decl,
        in: *Container,
        locals: []const LocalBinding,
        call: Ast.full.Call,
    ) Oom!void {
        const ast: *const Ast = in.file.ast;
        const fn_expr: Index = call.ast.fn_expr;
        const callee_name: []const u8 = switch (ast.nodeTag(fn_expr)) {
            .identifier => ast.tokenSlice(ast.nodeMainToken(fn_expr)),
            .field_access => ast.tokenSlice(ast.nodeData(fn_expr).node_and_token[1]),
            else => return,
        };
        const is_single: bool = eql(u8, callee_name, "installKernel") or eql(u8, callee_name, "installKernelLean");
        const is_multi: bool = eql(u8, callee_name, "installKernels");
        if (!is_single and !is_multi) {
            return;
        }
        if (call.ast.params.len == 0) {
            return;
        }
        const mod_res: ExprTarget = try self.resolveExprTarget(in, locals, call.ast.params[0]);
        if (mod_res != .containers or mod_res.containers.len == 0) {
            return;
        }
        for (mod_res.containers.slice()) |mod_c| {
            var mit: StringHashMap(*Decl).ValueIterator = mod_c.members.valueIterator();
            while (mit.next()) |mp| {
                const m: *Decl = mp.*;
                if (m.is_pub and isComputeContractName(m.name)) {
                    try self.addEdge(decl, m);
                }
            }
            if (is_single and call.ast.params.len >= 2) {
                const name_arg: Index = call.ast.params[1];
                if (ast.nodeTag(name_arg) == .string_literal) {
                    if (unquoteStringLiteral(ast.tokenSlice(ast.nodeMainToken(name_arg)))) |kname| {
                        if (mod_c.members.get(kname)) |target| {
                            try self.addEdge(decl, target);
                        }
                    }
                    continue;
                }
            }
            // `installKernels(M)` or `for (kernels) |name| k.installKernelLean(M, name)`.
            for ([_][]const u8{ "kernels", "native_kernels", "exported" }) |list_name| {
                if (mod_c.members.get(list_name)) |list_decl| {
                    try self.addEdge(decl, list_decl);
                    try self.installKernelNamesFromDecl(decl, mod_c, list_decl, 0);
                }
            }
        }
    }

    fn installKernelNamesFromDecl(
        self: *Program,
        origin_decl: *Decl,
        mod_c: *Container,
        list_decl: *Decl,
        depth: u8,
    ) Oom!void {
        if (depth >= 4 or !list_decl.file.has_ast) {
            return;
        }
        const vd: Ast.full.VarDecl = list_decl.file.ast.fullVarDecl(list_decl.node) orelse return;
        const init_node: Index = vd.ast.init_node.unwrap() orelse return;
        try self.installKernelNamesFromNode(origin_decl, mod_c, list_decl.container, init_node, depth);
    }

    fn installKernelNamesFromNode(
        self: *Program,
        origin_decl: *Decl,
        mod_c: *Container,
        in: *Container,
        node: Index,
        depth: u8,
    ) Oom!void {
        if (depth >= 4 or !in.file.has_ast) {
            return;
        }
        const ast: *const Ast = in.file.ast;
        switch (ast.nodeTag(node)) {
            .string_literal => {
                if (unquoteStringLiteral(ast.tokenSlice(ast.nodeMainToken(node)))) |kname| {
                    if (mod_c.members.get(kname)) |target| {
                        try self.addEdge(origin_decl, target);
                    }
                }
            },
            .identifier => {
                const name: []const u8 = ast.tokenSlice(ast.nodeMainToken(node));
                if (lookupContainerDecl(in, name)) |ref_decl| {
                    try self.installKernelNamesFromDecl(origin_decl, mod_c, ref_decl, depth + 1);
                }
            },
            .field_access => {
                const lhs: Index, const name_tok: u32 = ast.nodeData(node).node_and_token;
                const name: []const u8 = ast.tokenSlice(name_tok);
                const lhs_res: ExprTarget = try self.resolveExprTarget(in, &.{}, lhs);
                if (lhs_res == .containers) {
                    for (lhs_res.containers.slice()) |c| {
                        if (c.members.get(name)) |ref_decl| {
                            try self.installKernelNamesFromDecl(origin_decl, mod_c, ref_decl, depth + 1);
                        }
                    }
                }
            },
            else => {
                var buf: ChildBuffer = .{};
                var it: ChildIterator = allChildren(ast, node, &buf);
                while (it.next()) |child| {
                    try self.installKernelNamesFromNode(origin_decl, mod_c, in, child, depth);
                }
            },
        }
    }

    fn resolveExpectedForCallArg(
        self: *Program,
        in: *Container,
        locals: []const LocalBinding,
        call: Ast.full.Call,
        arg_index: usize,
    ) Oom!ContainerSet {
        const ast: *const Ast = in.file.ast;
        const fn_expr: Index = call.ast.fn_expr;
        var callee_decl: ?*Decl = null;
        var is_method_call: bool = false;
        if (ast.nodeTag(fn_expr) == .identifier) {
            const name: []const u8 = ast.tokenSlice(ast.nodeMainToken(fn_expr));
            callee_decl = lookupContainerDecl(in, name);
        } else if (ast.nodeTag(fn_expr) == .field_access) {
            const lhs: Index, const name_tok: u32 = ast.nodeData(fn_expr).node_and_token;
            const name: []const u8 = ast.tokenSlice(name_tok);
            const lhs_target: ExprTarget = try self.resolveExprTarget(in, locals, lhs);
            if (lhs_target == .containers and lhs_target.containers.len == 1) {
                const c: *Container = lhs_target.containers.items[0];
                if (c.members.get(name)) |member_decl| {
                    callee_decl = member_decl;
                    // Heuristic: if LHS is a value (local or field) rather than a type/module, skip `self`.
                    const lhs_tag: Ast.Node.Tag = ast.nodeTag(lhs);
                    if (lhs_tag == .identifier) {
                        is_method_call = lookupLocal(locals, ast.tokenSlice(ast.nodeMainToken(lhs))) != null;
                    } else if (lhs_tag == .field_access) {
                        is_method_call = !c.is_file;
                    }
                }
            }
        }
        const target_decl: *Decl = callee_decl orelse return .empty;
        if (target_decl.kind != .fn_decl or target_decl.file.ast.nodeTag(target_decl.node) != .fn_decl) {
            return .empty;
        }
        const callee_ast: *const Ast = target_decl.file.ast;
        const proto_node: Index = callee_ast.nodeData(target_decl.node).node_and_node[0];
        var proto_buf: [1]Index = undefined;
        const proto: Ast.full.FnProto = callee_ast.fullFnProto(&proto_buf, proto_node) orelse return .empty;
        const wanted_idx: usize = arg_index + (if (is_method_call) @as(usize, 1) else 0);
        var idx: usize = 0;
        var pit: Ast.full.FnProto.Iterator = proto.iterate(callee_ast);
        while (pit.next()) |param| : (idx += 1) {
            if (idx != wanted_idx) {
                continue;
            }
            const te: Index = param.type_expr orelse return .empty;
            const pt: ExprTarget = try self.resolveExprTarget(target_decl.container, &.{}, te);
            return if (pt == .containers) pt.containers else .empty;
        }
        return .empty;
    }

    fn walkExpr(
        self: *Program,
        decl: *Decl,
        in: *Container,
        locals: *ArrayList(LocalBinding),
        node: Index,
        expected: ContainerSet,
        fn_return: ExprTarget,
        is_enum_tag_context: bool,
    ) Oom!void {
        const ast: *const Ast = decl.file.ast;
        const tag: Ast.Node.Tag = ast.nodeTag(node);
        const data: Ast.Node.Data = ast.nodeData(node);

        // For containers already declared by `populateContainer`, each member is its own `Decl` -
        // walk only field types & default values so referencing a type does not mark unused methods.
        // For local/inline structs inside a function body (NOT in `file.containers`), walk every
        // child so outer decls referenced by local struct methods (`sortSlice` comparators, `Eval`,
        // `CaveQuery`, `struct { fn apply(...) ... }.apply`) are all captured.
        if (isContainerTag(tag)) {
            if (decl.file.containers.get(node)) |child_container| {
                var member_buf: [2]Index = undefined;
                const cd: Ast.full.ContainerDecl = ast.fullContainerDecl(&member_buf, node) orelse return;
                if (cd.ast.arg.unwrap()) |arg_node| {
                    try self.walkExpr(decl, child_container, locals, arg_node, .empty, fn_return, false);
                }
                for (cd.ast.members) |member| {
                    if (ast.fullContainerField(member)) |field| {
                        var field_expected: ContainerSet = .empty;
                        if (field.ast.type_expr.unwrap()) |te| {
                            try self.walkExpr(decl, child_container, locals, te, .empty, fn_return, false);
                            const ft: ExprTarget = try self.resolveExprTarget(child_container, locals.items, te);
                            if (ft == .containers) {
                                field_expected = ft.containers;
                            }
                        }
                        if (field.ast.align_expr.unwrap()) |ae| {
                            try self.walkExpr(decl, child_container, locals, ae, .empty, fn_return, false);
                        }
                        if (field.ast.value_expr.unwrap()) |ve| {
                            try self.walkExpr(decl, child_container, locals, ve, field_expected, fn_return, false);
                        }
                    }
                }
                return;
            }
        }

        switch (tag) {
            .identifier => {
                const name: []const u8 = ast.tokenSlice(ast.nodeMainToken(node));
                if (lookupLocal(locals.items, name) != null) {
                    return;
                }
                if (lookupContainerDecl(in, name)) |target| {
                    try self.addEdge(decl, target);
                }
            },
            .enum_literal => {
                const name: []const u8 = ast.tokenSlice(ast.nodeMainToken(node));
                if (expected.len > 0) {
                    for (expected.slice()) |container| {
                        if (container.members.get(name)) |target| {
                            try self.addEdge(decl, target);
                        }
                    }
                } else if (!is_enum_tag_context) {
                    // Could be a decl-literal constant (e.g. `.empty`, `.zero`) with unknown expected type.
                    try self.addWildcard(decl, name, .any);
                }
            },
            .field_access => {
                const lhs: Index, const name_tok: u32 = data.node_and_token;
                const name: []const u8 = ast.tokenSlice(name_tok);
                try self.walkExpr(decl, in, locals, lhs, .empty, fn_return, false);

                // Detect `@typeInfo(T).@"struct".decls` / `.decl_names` reflection in production code.
                if ((eql(u8, name, "decls") or eql(u8, name, "decl_names")) and decl.kind != .test_decl) {
                    if (self.findTypeInfoArg(ast, lhs)) |ti_arg| {
                        const ti_target: ExprTarget = try self.resolveExprTarget(in, locals.items, ti_arg);
                        if (ti_target == .containers and ti_target.containers.len > 0) {
                            for (ti_target.containers.slice()) |c| {
                                try decl.typeinfo_targets.append(self.arena, c);
                            }
                        } else if (ti_target == .unknown and ast.nodeTag(ti_arg) == .field_access) {
                            const field_tok: u32 = ast.nodeData(ti_arg).node_and_token[1];
                            try decl.typeinfo_field_names.append(self.arena, ast.tokenSlice(field_tok));
                        }
                    }
                }

                const lhs_target: ExprTarget = try self.resolveExprTarget(in, locals.items, lhs);
                switch (lhs_target) {
                    .containers => |cset| {
                        var matched: bool = false;
                        for (cset.slice()) |container| {
                            if (container.members.get(name)) |target| {
                                try self.addEdge(decl, target);
                                matched = true;
                            } else if (container.fields.contains(name)) {
                                matched = true;
                            }
                        }
                        if (!matched and cset.len > 0) {
                            // e.g. `container` was a generic wrapper whose resolved method lives elsewhere.
                            const is_std_slice_prop: bool = eql(u8, name, "len") or eql(u8, name, "ptr") or
                                eql(u8, name, "items");
                            if (!is_std_slice_prop) {
                                try self.addWildcard(decl, name, .any);
                            }
                        }
                    },
                    .root_module => {
                        for (self.files) |f| {
                            if (!f.has_ast or !f.is_entry) {
                                continue;
                            }
                            if (f.top.members.get(name)) |target| {
                                try self.addEdge(decl, target);
                            }
                        }
                    },
                    .external => {},
                    .unknown => {
                        try self.addWildcard(decl, name, .any);
                    },
                }
            },
            .call_one, .call_one_comma, .call, .call_comma => {
                // Skip `refAllDecls(...)` / `refAllDeclsRecursive(...)` (keep callee aliases & `@import`s).
                var ref_buf: [1]Index = undefined;
                if (isRefAllDeclsCall(ast, &ref_buf, node)) |ref_call| {
                    try self.walkExpr(decl, in, locals, ref_call.ast.fn_expr, .empty, fn_return, false);
                    for (ref_call.ast.params) |param| {
                        // In a `--test-root` aggregator (e.g. `robot_tests.zig`), `test { refAllDecls(@This()); }`
                        // pulls in the file's `pub const foo = @import("foo.zig");` bindings so their tests run.
                        if (decl.file.is_test_root and isThisBuiltinCall(ast, param)) {
                            var mit: StringHashMap(*Decl).ValueIterator = decl.file.top.members.valueIterator();
                            while (mit.next()) |mp| {
                                const m: *Decl = mp.*;
                                if (!m.is_pub or m.kind != .var_decl) {
                                    continue;
                                }
                                if (m.file.ast.fullVarDecl(m.node)) |mvd| {
                                    if (mvd.ast.init_node.unwrap()) |minit| {
                                        if (isImportCall(m.file.ast, minit) != null) {
                                            try self.addEdge(decl, m);
                                        }
                                    }
                                }
                            }
                        } else if (ast.nodeTag(param) == .identifier) {
                            const pname: []const u8 = ast.tokenSlice(ast.nodeMainToken(param));
                            if (lookupContainerDecl(in, pname)) |alias_decl| {
                                if (alias_decl.file.ast.fullVarDecl(alias_decl.node)) |avd| {
                                    if (avd.ast.init_node.unwrap()) |ainit| {
                                        if (isImportCall(alias_decl.file.ast, ainit) != null) {
                                            try self.addEdge(decl, alias_decl);
                                        }
                                    }
                                }
                            }
                        }
                        try self.collectImportsOnly(decl, param);
                    }
                    return;
                }
                var call_buf: [1]Index = undefined;
                const call: Ast.full.Call = ast.fullCall(&call_buf, node) orelse return;
                // Recognise `kompute` kernel registration (`installKernel`, `installKernelLean`, `installKernels`).
                try self.maybeHandleKomputeInstall(decl, in, locals.items, call);
                // Decl-literal call `.init(...)` / `.make(...)`!
                if (ast.nodeTag(call.ast.fn_expr) == .enum_literal) {
                    const name: []const u8 = ast.tokenSlice(ast.nodeMainToken(call.ast.fn_expr));
                    var matched: bool = false;
                    if (expected.len > 0) {
                        for (expected.slice()) |container| {
                            if (container.members.get(name)) |target| {
                                try self.addEdge(decl, target);
                                matched = true;
                            }
                        }
                    }
                    if (!matched) {
                        try self.addWildcard(decl, name, .fn_only);
                    }
                } else {
                    try self.walkExpr(decl, in, locals, call.ast.fn_expr, .empty, fn_return, false);
                }
                for (call.ast.params, 0..) |arg, idx| {
                    const arg_expected: ContainerSet =
                        try self.resolveExpectedForCallArg(in, locals.items, call, idx);
                    try self.walkExpr(decl, in, locals, arg, arg_expected, fn_return, false);
                }
            },
            .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                var buf: [2]Index = undefined;
                const params: []const Index = ast.builtinCallParams(&buf, node) orelse return;
                const bname: []const u8 = ast.tokenSlice(ast.nodeMainToken(node));
                if (eql(u8, bname, "@import")) {
                    if (isImportCall(ast, node)) |spec| {
                        if (try self.resolveImport(decl.file, spec)) |target_file| {
                            try self.addImportEdge(decl, target_file);
                        }
                    }
                    return;
                }
                if (eql(u8, bname, "@embedFile") and params.len == 1 and ast.nodeTag(params[0]) == .string_literal) {
                    if (unquoteStringLiteral(ast.tokenSlice(ast.nodeMainToken(params[0])))) |embedded| {
                        if (endsWith(u8, embedded, ".wgsl")) {
                            const stem: []const u8 = embedded[0 .. embedded.len - ".wgsl".len];
                            if (try self.resolveImport(decl.file, stem)) |shader_file| {
                                try self.addImportEdge(decl, shader_file);
                                if (shader_file.has_ast) {
                                    for ([_][]const u8{ "shaderMain", "Io", "Out", "TextureRef" }) |sname| {
                                        if (shader_file.top.members.get(sname)) |sdecl| {
                                            try self.addEdge(decl, sdecl);
                                        }
                                    }
                                }
                            }
                            const io_stem: []const u8 = try allocPrint(self.arena, "{s}_io", .{stem});
                            if (try self.resolveImport(decl.file, io_stem)) |io_file| {
                                io_file.is_shader_io = true;
                                try self.addImportEdge(decl, io_file);
                            }
                        }
                    }
                    return;
                }
                if ((eql(u8, bname, "@hasDecl") or eql(u8, bname, "@field")) and params.len == 2) {
                    try self.walkExpr(decl, in, locals, params[0], .empty, fn_return, false);
                    try self.walkExpr(decl, in, locals, params[1], .empty, fn_return, false);
                    const t_res: ExprTarget = try self.resolveExprTarget(in, locals.items, params[0]);
                    if (ast.nodeTag(params[1]) == .string_literal) {
                        if (unquoteStringLiteral(ast.tokenSlice(ast.nodeMainToken(params[1])))) |member_name| {
                            if (t_res == .containers and t_res.containers.len > 0) {
                                for (t_res.containers.slice()) |container| {
                                    if (container.members.get(member_name)) |target| {
                                        try self.addEdge(decl, target);
                                    }
                                }
                            } else if (t_res == .unknown) {
                                try self.addWildcard(decl, member_name, .any);
                            }
                        }
                    } else if (t_res == .containers and t_res.containers.len > 0) {
                        // Dynamic reflection on a concrete namespace (`@hasDecl(set, name)` / `@field(T, name)`).
                        for (t_res.containers.slice()) |container| {
                            try decl.typeinfo_targets.append(self.arena, container);
                        }
                    }
                    return;
                }
                if (eql(u8, bname, "@as") and params.len == 2) {
                    try self.walkExpr(decl, in, locals, params[0], .empty, fn_return, false);
                    const as_target: ExprTarget = try self.resolveExprTarget(in, locals.items, params[0]);
                    const as_exp: ContainerSet = if (as_target == .containers) as_target.containers else .empty;
                    try self.walkExpr(decl, in, locals, params[1], as_exp, fn_return, false);
                    return;
                }
                for (params) |param| {
                    try self.walkExpr(decl, in, locals, param, .empty, fn_return, false);
                }
            },
            .block, .block_semicolon, .block_two, .block_two_semicolon => {
                const saved_len: usize = locals.items.len;
                defer locals.items.len = saved_len;
                var stmt_buf: [2]Index = undefined;
                const stmts: []const Index = ast.blockStatements(&stmt_buf, node) orelse return;
                for (stmts) |stmt| {
                    try self.walkExpr(decl, in, locals, stmt, .empty, fn_return, false);
                }
            },
            .simple_var_decl, .local_var_decl, .global_var_decl, .aligned_var_decl => {
                const vd: Ast.full.VarDecl = ast.fullVarDecl(node) orelse return;
                const name: []const u8 = ast.tokenSlice(vd.ast.mut_token + 1);
                var local_target: ExprTarget = .unknown;
                var init_expected: ContainerSet = .empty;
                if (vd.ast.type_node.unwrap()) |tn| {
                    try self.walkExpr(decl, in, locals, tn, .empty, fn_return, false);
                    local_target = try self.resolveExprTarget(in, locals.items, tn);
                    if (local_target == .containers) {
                        init_expected = local_target.containers;
                    }
                }
                if (vd.ast.init_node.unwrap()) |init_node| {
                    try self.walkExpr(decl, in, locals, init_node, init_expected, fn_return, false);
                    if (local_target == .unknown) {
                        local_target = try self.resolveExprTarget(in, locals.items, init_node);
                    }
                }
                if (!eql(u8, name, "_")) {
                    try locals.append(self.arena, .{ .name = name, .target = local_target });
                }
            },
            .assign => {
                const lhs: Index, const rhs: Index = data.node_and_node;
                try self.walkExpr(decl, in, locals, lhs, .empty, fn_return, false);
                const lhs_target: ExprTarget = try self.resolveExprTarget(in, locals.items, lhs);
                const rhs_exp: ContainerSet = if (lhs_target == .containers) lhs_target.containers else .empty;
                try self.walkExpr(decl, in, locals, rhs, rhs_exp, fn_return, false);
            },
            .@"return" => {
                if (data.opt_node.unwrap()) |ret_val| {
                    const ret_exp: ContainerSet = if (fn_return == .containers) fn_return.containers else .empty;
                    try self.walkExpr(decl, in, locals, ret_val, ret_exp, fn_return, false);
                }
            },
            .struct_init,
            .struct_init_comma,
            .struct_init_one,
            .struct_init_one_comma,
            .struct_init_dot,
            .struct_init_dot_comma,
            .struct_init_dot_two,
            .struct_init_dot_two_comma,
            => {
                var si_buf: [2]Index = undefined;
                const si: Ast.full.StructInit = ast.fullStructInit(&si_buf, node) orelse return;
                var struct_containers: ContainerSet = expected;
                if (si.ast.type_expr.unwrap()) |te| {
                    try self.walkExpr(decl, in, locals, te, .empty, fn_return, false);
                    const te_target: ExprTarget = try self.resolveExprTarget(in, locals.items, te);
                    if (te_target == .containers) {
                        struct_containers = te_target.containers;
                    }
                }
                for (si.ast.fields) |field_init| {
                    var field_expected: ContainerSet = .empty;
                    const first_tok: u32 = ast.firstToken(field_init);
                    if (first_tok >= 2 and ast.tokenTag(first_tok - 1) == .equal and
                        ast.tokenTag(first_tok - 2) == .identifier)
                    {
                        const fname: []const u8 = ast.tokenSlice(first_tok - 2);
                        for (struct_containers.slice()) |container| {
                            if (container.fields.get(fname)) |ftype_opt| {
                                if (ftype_opt) |ft| {
                                    const ft_target: ExprTarget = try self.resolveExprTarget(container, &.{}, ft);
                                    if (ft_target == .containers) {
                                        field_expected.merge(ft_target.containers);
                                    }
                                }
                            }
                        }
                    }
                    try self.walkExpr(decl, in, locals, field_init, field_expected, fn_return, false);
                }
            },
            .equal_equal, .bang_equal => {
                const lhs: Index, const rhs: Index = data.node_and_node;
                try self.walkExpr(decl, in, locals, lhs, .empty, fn_return, true);
                try self.walkExpr(decl, in, locals, rhs, .empty, fn_return, true);
            },
            .@"switch", .switch_comma => {
                const full_switch: Ast.full.Switch = ast.fullSwitch(node) orelse return;
                try self.walkExpr(decl, in, locals, full_switch.ast.condition, .empty, fn_return, false);
                const cond_target: ExprTarget = try self.resolveExprTarget(in, locals.items, full_switch.ast.condition);
                for (full_switch.ast.cases) |case_node| {
                    const full_case: Ast.full.SwitchCase = ast.fullSwitchCase(case_node) orelse continue;
                    for (full_case.ast.values) |val| {
                        try self.walkExpr(decl, in, locals, val, .empty, fn_return, true);
                    }
                    const saved: usize = locals.items.len;
                    defer locals.items.len = saved;
                    if (full_case.payload_token) |ptok| {
                        const cap_tok: u32 = if (ast.tokenTag(ptok) == .asterisk) ptok + 1 else ptok;
                        if (ast.tokenTag(cap_tok) == .identifier) {
                            var payload_target: ExprTarget = .unknown;
                            const is_single_enum_tag: bool = full_case.ast.values.len == 1 and
                                ast.nodeTag(full_case.ast.values[0]) == .enum_literal and
                                cond_target == .containers;
                            if (is_single_enum_tag) {
                                const tag_name: []const u8 = ast.tokenSlice(ast.nodeMainToken(full_case.ast.values[0]));
                                var pset: ContainerSet = .empty;
                                for (cond_target.containers.slice()) |c| {
                                    if (c.fields.get(tag_name)) |ft_opt| {
                                        if (ft_opt) |ft| {
                                            const ft_res: ExprTarget = try self.resolveExprTarget(c, &.{}, ft);
                                            if (ft_res == .containers) {
                                                pset.merge(ft_res.containers);
                                            }
                                        }
                                    }
                                }
                                if (pset.len > 0) {
                                    payload_target = .{ .containers = pset };
                                }
                            }
                            try locals.append(self.arena, .{
                                .name = ast.tokenSlice(cap_tok),
                                .target = payload_target,
                            });
                        }
                    }
                    try self.walkExpr(decl, in, locals, full_case.ast.target_expr, expected, fn_return, false);
                }
            },
            .if_simple, .@"if" => {
                const full_if: Ast.full.If = ast.fullIf(node) orelse return;
                try self.walkExpr(decl, in, locals, full_if.ast.cond_expr, .empty, fn_return, false);
                const cond_target: ExprTarget = try self.resolveExprTarget(in, locals.items, full_if.ast.cond_expr);
                {
                    const saved: usize = locals.items.len;
                    defer locals.items.len = saved;
                    if (full_if.payload_token) |ptok| {
                        const cap_tok: u32 = if (ast.tokenTag(ptok) == .asterisk) ptok + 1 else ptok;
                        if (ast.tokenTag(cap_tok) == .identifier) {
                            try locals.append(self.arena, .{
                                .name = ast.tokenSlice(cap_tok),
                                .target = cond_target,
                            });
                        }
                    }
                    try self.walkExpr(decl, in, locals, full_if.ast.then_expr, expected, fn_return, false);
                }
                if (full_if.ast.else_expr.unwrap()) |else_expr| {
                    const saved: usize = locals.items.len;
                    defer locals.items.len = saved;
                    if (full_if.error_token) |etok| {
                        if (ast.tokenTag(etok) == .identifier) {
                            try locals.append(self.arena, .{ .name = ast.tokenSlice(etok), .target = .external });
                        }
                    }
                    try self.walkExpr(decl, in, locals, else_expr, expected, fn_return, false);
                }
            },
            .for_simple, .@"for" => {
                const full_for: Ast.full.For = ast.fullFor(node) orelse return;
                for (full_for.ast.inputs) |input| {
                    try self.walkExpr(decl, in, locals, input, .empty, fn_return, false);
                }
                const saved: usize = locals.items.len;
                defer locals.items.len = saved;
                // Bind loop captures `|a, *b|` to their corresponding input element types.
                var tok: u32 = full_for.payload_token;
                var input_idx: usize = 0;
                while (tok < ast.tokens.len) : (tok += 1) {
                    const ttag: std.zig.Token.Tag = ast.tokenTag(tok);
                    if (ttag == .pipe) {
                        break;
                    }
                    if (ttag == .identifier) {
                        const target: ExprTarget = if (input_idx < full_for.ast.inputs.len)
                            try self.resolveExprTarget(in, locals.items, full_for.ast.inputs[input_idx])
                        else
                            .unknown;
                        const cap_name: []const u8 = ast.tokenSlice(tok);
                        if (!eql(u8, cap_name, "_")) {
                            try locals.append(self.arena, .{ .name = cap_name, .target = target });
                        }
                        input_idx += 1;
                    }
                }
                try self.walkExpr(decl, in, locals, full_for.ast.then_expr, .empty, fn_return, false);
                if (full_for.ast.else_expr.unwrap()) |else_expr| {
                    try self.walkExpr(decl, in, locals, else_expr, .empty, fn_return, false);
                }
            },
            .while_simple, .while_cont, .@"while" => {
                const full_while: Ast.full.While = ast.fullWhile(node) orelse return;
                try self.walkExpr(decl, in, locals, full_while.ast.cond_expr, .empty, fn_return, false);
                const cond_target: ExprTarget = try self.resolveExprTarget(in, locals.items, full_while.ast.cond_expr);
                {
                    const saved: usize = locals.items.len;
                    defer locals.items.len = saved;
                    if (full_while.payload_token) |ptok| {
                        const cap_tok: u32 = if (ast.tokenTag(ptok) == .asterisk) ptok + 1 else ptok;
                        if (ast.tokenTag(cap_tok) == .identifier) {
                            try locals.append(self.arena, .{
                                .name = ast.tokenSlice(cap_tok),
                                .target = cond_target,
                            });
                        }
                    }
                    if (full_while.ast.cont_expr.unwrap()) |ce| {
                        try self.walkExpr(decl, in, locals, ce, .empty, fn_return, false);
                    }
                    try self.walkExpr(decl, in, locals, full_while.ast.then_expr, .empty, fn_return, false);
                }
                if (full_while.ast.else_expr.unwrap()) |else_expr| {
                    try self.walkExpr(decl, in, locals, else_expr, .empty, fn_return, false);
                }
            },
            .@"catch" => {
                const lhs: Index, const rhs: Index = data.node_and_node;
                try self.walkExpr(decl, in, locals, lhs, expected, fn_return, false);
                const saved: usize = locals.items.len;
                defer locals.items.len = saved;
                const main_tok: u32 = ast.nodeMainToken(node);
                if (main_tok + 2 < ast.tokens.len and ast.tokenTag(main_tok + 1) == .pipe and
                    ast.tokenTag(main_tok + 2) == .identifier)
                {
                    try locals.append(self.arena, .{
                        .name = ast.tokenSlice(main_tok + 2),
                        .target = .external,
                    });
                }
                try self.walkExpr(decl, in, locals, rhs, expected, fn_return, false);
            },
            .@"orelse" => {
                const lhs: Index, const rhs: Index = data.node_and_node;
                try self.walkExpr(decl, in, locals, lhs, expected, fn_return, false);
                try self.walkExpr(decl, in, locals, rhs, expected, fn_return, false);
            },
            .grouped_expression, .unwrap_optional => {
                try self.walkExpr(decl, in, locals, data.node_and_token[0], expected, fn_return, is_enum_tag_context);
            },
            .@"try", .@"comptime", .@"nosuspend", .deref, .address_of => {
                try self.walkExpr(decl, in, locals, data.node, expected, fn_return, false);
            },
            else => {
                var child_buf: ChildBuffer = .{};
                var it: ChildIterator = allChildren(ast, node, &child_buf);
                while (it.next()) |child| {
                    try self.walkExpr(decl, in, locals, child, .empty, fn_return, false);
                }
            },
        }
    }

    fn findTypeInfoArg(self: *Program, ast: *const Ast, node: Index) ?Index {
        _ = self;
        const tag: Ast.Node.Tag = ast.nodeTag(node);
        if (tag == .field_access) {
            return findTypeInfoCallArg(ast, ast.nodeData(node).node_and_token[0]);
        }
        return findTypeInfoCallArg(ast, node);
    }

    fn findTypeInfoCallArg(ast: *const Ast, node: Index) ?Index {
        var buf: [2]Index = undefined;
        const params: []const Index = ast.builtinCallParams(&buf, node) orelse return null;
        if (params.len == 1 and eql(u8, ast.tokenSlice(ast.nodeMainToken(node)), "@typeInfo")) {
            return params[0];
        }
        return null;
    }

    // ---- Public API visibility propagation (`--api`) ------------------------------------------

    /// Expose `container`'s `pub` declarations as public library API, following Zig's exact rules:
    /// - `pub const sub = @import("sub.zig")` exposes `sub.zig`'s `pub` decls.
    /// - `pub const T = @import("other.zig").T` exposes ONLY `T` (and `T`'s `pub` members).
    /// - Private `const impl = @import("impl.zig")` exposes NOTHING of `impl.zig`.
    /// - Parameter/return/field container types of exposed `pub` decls also get `pub` method exposure
    ///   so external callers can construct argument structs and call methods on returned values.
    fn exposeApiContainer(
        self: *Program,
        container: *Container,
        prod_queue: *ArrayList(*Decl),
    ) Oom!void {
        if (container.api_exposed) {
            return;
        }
        container.api_exposed = true;
        container.file.prod_imported = true;

        var it: StringHashMap(*Decl).ValueIterator = container.members.valueIterator();
        while (it.next()) |decl_ptr| {
            const decl: *Decl = decl_ptr.*;
            if (!decl.is_pub) {
                continue;
            }
            try self.exposeApiDecl(decl, prod_queue);
        }

        // Field types of an API-exposed struct are also reachable by external callers (`s.field.method()`).
        var fit: StringHashMap(?Index).ValueIterator = container.fields.valueIterator();
        while (fit.next()) |ftype_ptr| {
            if (ftype_ptr.*) |ft| {
                const target: ExprTarget = try self.resolveExprTarget(container, &.{}, ft);
                if (target == .containers) {
                    for (target.containers.slice()) |field_c| {
                        try self.exposeApiContainer(field_c, prod_queue);
                    }
                }
            }
        }
    }

    fn exposeApiDecl(
        self: *Program,
        decl: *Decl,
        prod_queue: *ArrayList(*Decl),
    ) Oom!void {
        if (decl.api_root) {
            return;
        }
        decl.api_root = true;
        decl.is_root = true;
        try self.enqueueDecl(.prod, decl, prod_queue);

        for (decl.owned_containers.items) |owned| {
            try self.exposeApiContainer(owned, prod_queue);
        }

        const ast: *const Ast = decl.file.ast;
        if (ast.fullVarDecl(decl.node)) |vd| {
            if (vd.ast.type_node.unwrap()) |tn| {
                const t_res: ExprTarget = try self.resolveExprTarget(decl.container, &.{}, tn);
                if (t_res == .containers) {
                    for (t_res.containers.slice()) |c| {
                        try self.exposeApiContainer(c, prod_queue);
                    }
                }
            }
            if (vd.ast.init_node.unwrap()) |init_node| {
                try self.exposeApiAliasInit(decl.container, init_node, prod_queue);
            }
        } else if (ast.nodeTag(decl.node) == .fn_decl) {
            const proto_node: Index = ast.nodeData(decl.node).node_and_node[0];
            var proto_buf: [1]Index = undefined;
            if (ast.fullFnProto(&proto_buf, proto_node)) |proto| {
                var pit: Ast.full.FnProto.Iterator = proto.iterate(ast);
                while (pit.next()) |param| {
                    if (param.type_expr) |te| {
                        const pt: ExprTarget = try self.resolveExprTarget(decl.container, &.{}, te);
                        if (pt == .containers) {
                            for (pt.containers.slice()) |c| {
                                try self.exposeApiContainer(c, prod_queue);
                            }
                        }
                    }
                }
                if (proto.ast.return_type.unwrap()) |rt| {
                    const rt_res: ExprTarget = try self.resolveExprTarget(decl.container, &.{}, rt);
                    if (rt_res == .containers) {
                        for (rt_res.containers.slice()) |c| {
                            try self.exposeApiContainer(c, prod_queue);
                        }
                    }
                }
            }
        }
    }

    fn exposeApiAliasInit(
        self: *Program,
        in: *Container,
        node: Index,
        prod_queue: *ArrayList(*Decl),
    ) Oom!void {
        const ast: *const Ast = in.file.ast;
        // Whole-file re-export: `pub const sub = @import("sub.zig");`
        if (isImportCall(ast, node)) |spec| {
            if (try self.resolveImport(in.file, spec)) |target_file| {
                if (target_file.has_ast) {
                    try self.exposeApiContainer(target_file.top, prod_queue);
                }
            }
            return;
        }
        // Selective re-export: `pub const Thing = @import("other.zig").Thing;` or `pub const X = other.Y;`
        if (ast.nodeTag(node) == .field_access) {
            const lhs: Index, const name_tok: u32 = ast.nodeData(node).node_and_token;
            const name: []const u8 = ast.tokenSlice(name_tok);
            const lhs_target: ExprTarget = try self.resolveExprTarget(in, &.{}, lhs);
            if (lhs_target == .containers) {
                for (lhs_target.containers.slice()) |c| {
                    if (c.members.get(name)) |target_decl| {
                        try self.exposeApiDecl(target_decl, prod_queue);
                    }
                }
            }
            return;
        }
        // Same-file re-export: `pub const Alias = LocalThing;`
        if (ast.nodeTag(node) == .identifier) {
            const name: []const u8 = ast.tokenSlice(ast.nodeMainToken(node));
            if (lookupContainerDecl(in, name)) |target_decl| {
                try self.exposeApiDecl(target_decl, prod_queue);
            }
            return;
        }
        // Branched re-export: `pub const current = switch (...) { ... => web, ... };`
        if (ast.nodeTag(node) == .if_simple or ast.nodeTag(node) == .@"if") {
            const full_if: Ast.full.If = ast.fullIf(node) orelse return;
            try self.exposeApiAliasInit(in, full_if.ast.then_expr, prod_queue);
            if (full_if.ast.else_expr.unwrap()) |else_expr| {
                try self.exposeApiAliasInit(in, else_expr, prod_queue);
            }
            return;
        }
        if (ast.nodeTag(node) == .@"switch" or ast.nodeTag(node) == .switch_comma) {
            const full_switch: Ast.full.Switch = ast.fullSwitch(node) orelse return;
            for (full_switch.ast.cases) |case_node| {
                const full_case: Ast.full.SwitchCase = ast.fullSwitchCase(case_node) orelse continue;
                try self.exposeApiAliasInit(in, full_case.ast.target_expr, prod_queue);
            }
            return;
        }
    }

    // ---- Two-color + suppressed reachability propagation --------------------------------------

    fn enqueueDecl(
        self: *Program,
        color: ReachColor,
        decl: *Decl,
        queue: *ArrayList(*Decl),
    ) Oom!void {
        if (decl.isLiveFor(color)) {
            return;
        }
        if (color == .suppressed and decl.prod_live) {
            return;
        }
        decl.setLiveFor(color);
        try queue.append(self.arena, decl);
    }

    fn activateContainer(
        self: *Program,
        color: ReachColor,
        container: *Container,
        queue: *ArrayList(*Decl),
        active_wildcards: *StringHashMap(WildcardKind),
        active_typeinfo_fields: *StringHashMap(void),
    ) Oom!void {
        if (container.isLiveFor(color)) {
            return;
        }
        container.setLiveFor(color);
        container.file.setImportedFor(color);

        // If this container is nested, its owning type declaration and enclosing containers are also live.
        if (container.owner_decl) |owner| {
            try self.enqueueDecl(color, owner, queue);
        }
        if (container.outer) |outer| {
            try self.activateContainer(color, outer, queue, active_wildcards, active_typeinfo_fields);
        }

        // Container-level `comptime { ... }` blocks run whenever their container is live.
        for (container.comptimes.items) |ct| {
            try self.enqueueDecl(color, ct, queue);
        }

        const owner_reflected: bool = if (container.owner_decl) |owner|
            owner.is_pub and active_typeinfo_fields.contains(owner.name)
        else
            false;

        // Activate exports, std duck-typed hooks, shader `_io` schema sections, and pending wildcards.
        var mit: StringHashMap(*Decl).ValueIterator = container.members.valueIterator();
        while (mit.next()) |decl_ptr| {
            const member: *Decl = decl_ptr.*;
            const is_auto_live: bool = member.is_export or member.is_extern_var or
                (member.is_pub and !container.is_file and isStdDuckHook(member.name)) or
                (member.is_pub and container.is_file and container.file.is_shader_io and
                    isShaderIoSection(member.name)) or
                (owner_reflected and member.is_pub);
            if (is_auto_live) {
                member.is_root = true;
                try self.enqueueDecl(color, member, queue);
                continue;
            }
            if (member.is_pub) {
                if (active_wildcards.get(member.name)) |wkind| {
                    if (wkind == .any or member.kind == .fn_decl) {
                        try self.enqueueDecl(color, member, queue);
                    }
                }
            }
        }

        // In test reachability, activating a file also runs its `test` blocks.
        if (color == .test_only and container.is_file) {
            for (container.file.tests.items) |tdecl| {
                try self.enqueueDecl(color, tdecl, queue);
            }
        }
    }

    fn propagate(self: *Program, color: ReachColor, queue: *ArrayList(*Decl)) Oom!void {
        var active_wildcards: StringHashMap(WildcardKind) = .empty;
        var active_typeinfo_fields: StringHashMap(void) = .empty;
        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            const decl: *Decl = queue.items[head];
            try self.activateContainer(color, decl.container, queue, &active_wildcards, &active_typeinfo_fields);
            for (decl.owned_containers.items) |owned| {
                try self.activateContainer(color, owned, queue, &active_wildcards, &active_typeinfo_fields);
            }
            for (decl.import_edges.items) |imp_file| {
                if (!imp_file.has_ast) {
                    imp_file.setImportedFor(color);
                    continue;
                }
                try self.activateContainer(color, imp_file.top, queue, &active_wildcards, &active_typeinfo_fields);
            }
            for (decl.edges.items) |target| {
                try self.enqueueDecl(color, target, queue);
            }
            for (decl.typeinfo_targets.items) |target_c| {
                try self.activateContainer(color, target_c, queue, &active_wildcards, &active_typeinfo_fields);
                var mit: StringHashMap(*Decl).ValueIterator = target_c.members.valueIterator();
                while (mit.next()) |mp| {
                    if (mp.*.is_pub) {
                        try self.enqueueDecl(color, mp.*, queue);
                    }
                }
            }
            for (decl.typeinfo_field_names.items) |fname| {
                const gop: StringHashMap(void).GetOrPutResult =
                    try active_typeinfo_fields.getOrPut(self.arena, fname);
                if (!gop.found_existing) {
                    if (self.decls_by_name.get(fname)) |candidates| {
                        for (candidates.items) |cand| {
                            if (!cand.is_pub) {
                                continue;
                            }
                            if (!cand.container.isLiveFor(color) and !cand.file.isImportedFor(color)) {
                                continue;
                            }
                            for (cand.owned_containers.items) |owned| {
                                try self.activateContainer(
                                    color,
                                    owned,
                                    queue,
                                    &active_wildcards,
                                    &active_typeinfo_fields,
                                );
                                var mit: StringHashMap(*Decl).ValueIterator = owned.members.valueIterator();
                                while (mit.next()) |mp| {
                                    if (mp.*.is_pub) {
                                        try self.enqueueDecl(color, mp.*, queue);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (decl.wildcards.items) |wc| {
                const prev: ?WildcardKind = active_wildcards.get(wc.name);
                const upgraded: bool = prev == null or (prev.? == .fn_only and wc.kind == .any);
                if (upgraded) {
                    try active_wildcards.put(self.arena, wc.name, wc.kind);
                    if (self.decls_by_name.get(wc.name)) |candidates| {
                        for (candidates.items) |cand| {
                            if (wc.kind == .fn_only and cand.kind != .fn_decl) {
                                continue;
                            }
                            const visible_to_wc: bool = cand.is_pub or cand.file == wc.origin_file;
                            if (!visible_to_wc) {
                                continue;
                            }
                            const cand_reachable_container: bool = cand.container.isLiveFor(color) or
                                cand.file.isImportedFor(color);
                            if (cand_reachable_container) {
                                try self.enqueueDecl(color, cand, queue);
                            }
                        }
                    }
                } else {
                    // Still resolve same-file private method calls even if wildcard name was already seen elsewhere.
                    if (self.decls_by_name.get(wc.name)) |candidates| {
                        for (candidates.items) |cand| {
                            if (cand.is_pub or cand.file != wc.origin_file) {
                                continue;
                            }
                            if (wc.kind == .fn_only and cand.kind != .fn_decl) {
                                continue;
                            }
                            try self.enqueueDecl(color, cand, queue);
                        }
                    }
                }
            }
        }
    }

    // ---- Entry seeding & sibling shader _io linkage -------------------------------------------

    fn seedEntryFile(
        self: *Program,
        file: *File,
        prod_queue: *ArrayList(*Decl),
    ) Oom!void {
        if (!file.has_ast) {
            file.prod_imported = true;
            return;
        }
        file.prod_imported = true;
        if (file.is_build_zig) {
            // `build.zig` is both a build entry (`pub fn build`) and a package root (`@import("zimr")`).
            try self.exposeApiContainer(file.top, prod_queue);
            return;
        }
        if (file.entry_symbols.len > 0) {
            // Named compute kernel entries + kompute contract (`config`, `Buffers`, `Params`).
            var syms: std.mem.TokenIterator(u8, .scalar) = std.mem.tokenizeScalar(u8, file.entry_symbols, ',');
            while (syms.next()) |sym| {
                if (file.top.members.get(sym)) |decl| {
                    decl.is_root = true;
                    try self.enqueueDecl(.prod, decl, prod_queue);
                }
            }
            var mit: StringHashMap(*Decl).ValueIterator = file.top.members.valueIterator();
            while (mit.next()) |mp| {
                const m: *Decl = mp.*;
                if (m.is_pub and isComputeContractName(m.name)) {
                    m.is_root = true;
                    try self.enqueueDecl(.prod, m, prod_queue);
                }
            }
        } else {
            var saw_standard: bool = false;
            var mit: StringHashMap(*Decl).ValueIterator = file.top.members.valueIterator();
            while (mit.next()) |mp| {
                const m: *Decl = mp.*;
                if ((m.is_pub and isStandardEntryName(m.name)) or m.is_export or m.is_extern_var) {
                    m.is_root = true;
                    saw_standard = true;
                    try self.enqueueDecl(.prod, m, prod_queue);
                    // Root std hooks (`pub const debug = struct { pub const handleSegfault = ...; }`,
                    // `std_options`, `panic`, `os`) have their pub members read directly by `std`.
                    const is_std_root_ns: bool = eql(u8, m.name, "std_options") or
                        eql(u8, m.name, "debug") or eql(u8, m.name, "panic") or eql(u8, m.name, "os");
                    if (m.is_pub and is_std_root_ns) {
                        for (m.owned_containers.items) |owned| {
                            try self.exposeApiContainer(owned, prod_queue);
                        }
                    }
                }
            }
            // Single-entry `kompute` kernel file (`pub const config` + kernel `pub fn`, no `main`/`app`,
            // and no `comptime { k.installKernel... }` block or `kernels` list).
            const is_kompute_single: bool = !saw_standard and file.top.members.contains("config") and
                !file.top.members.contains("kernels") and file.top.comptimes.items.len == 0;
            if (is_kompute_single) {
                var kit: StringHashMap(*Decl).ValueIterator = file.top.members.valueIterator();
                while (kit.next()) |mp| {
                    const m: *Decl = mp.*;
                    const is_kernel_root: bool = m.is_pub and
                        (m.kind == .fn_decl or isComputeContractName(m.name));
                    if (is_kernel_root) {
                        m.is_root = true;
                        try self.enqueueDecl(.prod, m, prod_queue);
                    }
                }
            }
        }
        for (file.top.comptimes.items) |ct| {
            try self.enqueueDecl(.prod, ct, prod_queue);
        }

        // If this entry is a shader (`*_vs.zig` / `*_fs.zig`), link its sibling `*_io.zig` schema.
        const is_shader: bool = endsWith(u8, file.canonical_path, "_vs.zig") or
            endsWith(u8, file.canonical_path, "_fs.zig");
        if (is_shader) {
            const stem_len: usize = file.canonical_path.len - ".zig".len;
            const io_path: []const u8 = try allocPrint(self.arena, "{s}_io.zig", .{
                file.canonical_path[0..stem_len],
            });
            if (self.file_of_path.get(io_path)) |io_file| {
                io_file.is_shader_io = true;
                io_file.prod_imported = true;
                if (io_file.has_ast) {
                    var iit: StringHashMap(*Decl).ValueIterator = io_file.top.members.valueIterator();
                    while (iit.next()) |mp| {
                        const m: *Decl = mp.*;
                        if (m.is_pub and isShaderIoSection(m.name)) {
                            m.is_root = true;
                            try self.enqueueDecl(.prod, m, prod_queue);
                        }
                    }
                }
            }
        }
    }

    // ---- Iterative Tarjan SCC on dead declarations --------------------------------------------

    const SccResult = struct {
        /// Component id per dead index (0..dead_list.len).
        comp_of: []u32,
        /// Size of each component id.
        comp_size: []u32,
    };

    fn deadSccs(self: *Program, dead_list: []*Decl) Oom!SccResult {
        const n: usize = dead_list.len;
        var dead_index: AutoHashMap(u32, u32) = .empty;
        for (dead_list, 0..) |d, i| {
            try dead_index.put(self.arena, d.id, @intCast(i));
        }

        const index: []i64 = try self.arena.alloc(i64, n);
        const lowlink: []i64 = try self.arena.alloc(i64, n);
        const on_stack: []bool = try self.arena.alloc(bool, n);
        const comp_of: []u32 = try self.arena.alloc(u32, n);
        @memset(index, -1);
        @memset(lowlink, 0);
        @memset(on_stack, false);
        @memset(comp_of, 0);

        var comp_sizes: ArrayList(u32) = .empty;
        var tarjan_stack: ArrayList(u32) = .empty;
        const Frame = struct { v: u32, next_edge: usize };
        var work: ArrayList(Frame) = .empty;
        var counter: i64 = 0;

        for (0..n) |start| {
            if (index[start] != -1) {
                continue;
            }
            try work.append(self.arena, .{ .v = @intCast(start), .next_edge = 0 });
            while (work.items.len > 0) {
                const top: *Frame = &work.items[work.items.len - 1];
                const v: u32 = top.v;
                if (top.next_edge == 0 and index[v] == -1) {
                    index[v] = counter;
                    lowlink[v] = counter;
                    counter += 1;
                    try tarjan_stack.append(self.arena, v);
                    on_stack[v] = true;
                }
                const edges: []const *Decl = dead_list[v].edges.items;
                if (top.next_edge < edges.len) {
                    const target: *Decl = edges[top.next_edge];
                    top.next_edge += 1;
                    const w: u32 = dead_index.get(target.id) orelse continue;
                    if (w == v) {
                        continue;
                    }
                    if (index[w] == -1) {
                        try work.append(self.arena, .{ .v = w, .next_edge = 0 });
                    } else if (on_stack[w] and index[w] < lowlink[v]) {
                        lowlink[v] = index[w];
                    }
                } else {
                    if (lowlink[v] == index[v]) {
                        const cid: u32 = @intCast(comp_sizes.items.len);
                        var sz: u32 = 0;
                        while (true) {
                            const w: u32 = tarjan_stack.items[tarjan_stack.items.len - 1];
                            tarjan_stack.items.len -= 1;
                            on_stack[w] = false;
                            comp_of[w] = cid;
                            sz += 1;
                            if (w == v) {
                                break;
                            }
                        }
                        try comp_sizes.append(self.arena, sz);
                    }
                    _ = work.pop();
                    if (work.items.len > 0) {
                        const parent: u32 = work.items[work.items.len - 1].v;
                        if (lowlink[v] < lowlink[parent]) {
                            lowlink[parent] = lowlink[v];
                        }
                    }
                }
            }
        }
        return .{ .comp_of = comp_of, .comp_size = comp_sizes.items };
    }
};

// ---- Public entry point -----------------------------------------------------------------------

/// Whole-project dead-code check over `sources`. Appends every finding to `findings` (each message
/// allocated with `gpa`). When `stats_out` is non-null, writes summary counts.
pub fn check(
    gpa: Allocator,
    io: Io,
    sources: []const Source,
    options: Options,
    findings: *ArrayList(Finding),
    stats_out: ?*Stats,
) (Oom || Io.Cancelable)!void {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();

    // 1. Allocate & parallel-parse every file.
    const file_storage: []File = try arena.alloc(File, sources.len);
    const file_ptrs: []*File = try arena.alloc(*File, sources.len);
    for (file_storage, sources, 0..) |*file, source, i| {
        file.* = .{
            .index = @intCast(i),
            .source = source,
            .canonical_path = try std.fs.path.resolveAlloc(arena, &.{source.path}),
            .is_shader_io = endsWith(u8, source.path, "_io.zig"),
            .is_build_zig = eql(u8, std.fs.path.basename(source.path), "build.zig"),
        };
        file_ptrs[i] = file;
    }
    defer for (file_storage) |*file| {
        if (file.parsed) |*ast| {
            ast.deinit(gpa);
        }
        if (file.line_starts.len > 0) {
            gpa.free(file.line_starts);
        }
    };

    var group: Io.Group = .init;
    for (file_storage) |*file| {
        group.async(io, parseFile, .{ gpa, file });
    }
    try group.await(io);

    var p: Program = .{
        .arena = arena,
        .files = file_ptrs,
    };

    // 2. Index paths, stems, `//! lint:alias`, and explicit `--module` / `--entry` / `--api` / `--test-root`.
    for (file_ptrs) |file| {
        try p.file_of_path.put(arena, file.canonical_path, file);
        const stem: []const u8 = std.fs.path.stem(file.canonical_path);
        if (file.source.is_checked) {
            const c_gop: StringHashMap(?*File).GetOrPutResult = try p.checked_file_of_stem.getOrPut(arena, stem);
            if (!c_gop.found_existing) {
                c_gop.value_ptr.* = file;
            } else {
                c_gop.value_ptr.* = null;
            }
        }
        const stem_gop: StringHashMap(?*File).GetOrPutResult = try p.file_of_stem.getOrPut(arena, stem);
        if (!stem_gop.found_existing) {
            stem_gop.value_ptr.* = file;
        } else {
            stem_gop.value_ptr.* = null; // ambiguous basename across folders
        }
        if (extractLintAlias(file.source.text)) |alias| {
            try p.file_of_module.put(arena, alias, file);
        }
        if (eql(u8, std.fs.path.basename(file.canonical_path), "zimr.zig")) {
            try p.file_of_module.put(arena, "zimr", file);
        }
    }
    for (options.modules) |mod| {
        const mod_path: []const u8 = try std.fs.path.resolveAlloc(arena, &.{mod.path});
        if (p.file_of_path.get(mod_path)) |target_file| {
            try p.file_of_module.put(arena, mod.name, target_file);
        }
    }

    var has_explicit_roots: bool = false;
    for (options.roots) |root| {
        const root_path: []const u8 = try std.fs.path.resolveAlloc(arena, &.{root.path});
        const target_file: *File = p.file_of_path.get(root_path) orelse continue;
        has_explicit_roots = true;
        switch (root.kind) {
            .entry => {
                target_file.is_entry = true;
                if (root.symbols.len > 0) {
                    if (target_file.entry_symbols.len == 0) {
                        target_file.entry_symbols = root.symbols;
                    } else {
                        target_file.entry_symbols = try allocPrint(
                            arena,
                            "{s},{s}",
                            .{ target_file.entry_symbols, root.symbols },
                        );
                    }
                }
            },
            .api => target_file.is_api = true,
            .test_root => target_file.is_test_root = true,
        }
    }

    // 3. Populate containers and declarations.
    for (file_ptrs) |file| {
        const ast: *const Ast = if (file.parsed) |*parsed| parsed else return error.OutOfMemory;
        file.ast = ast;
        if (ast.errors.len > 0) {
            continue;
        }
        file.has_ast = true;
        file.top = try p.createContainer(file, .root, null, std.fs.path.stem(file.source.path), null);
        try p.populateContainer(file.top);
    }

    // 4. Analyze every declaration's references.
    for (p.decls.items) |decl| {
        try p.analyzeDecl(decl);
    }

    // Auto-discover roots only when caller gave no `--entry` / `--api` / `--test-root` flags.
    if (!has_explicit_roots) {
        var found_entry: bool = false;
        for (file_ptrs) |file| {
            if (!file.has_ast or file.source.is_consumer) {
                continue;
            }
            var mit: StringHashMap(*Decl).ValueIterator = file.top.members.valueIterator();
            while (mit.next()) |mp| {
                const m: *Decl = mp.*;
                if ((m.is_pub and isStandardEntryName(m.name)) or m.is_export) {
                    file.is_entry = true;
                    found_entry = true;
                    break;
                }
            }
        }
        if (!found_entry) {
            for (file_ptrs) |file| {
                if (!file.has_ast or file.source.is_consumer) {
                    continue;
                }
                if (file.tests.items.len > 0) {
                    file.is_test_root = true;
                } else {
                    file.is_api = true;
                }
            }
        }
    }

    // 5A. Seed production reachability WITHOUT `lint:off` seeds.
    var prod_queue: ArrayList(*Decl) = .empty;
    for (file_ptrs) |file| {
        if (file.is_api and file.has_ast) {
            try p.exposeApiContainer(file.top, &prod_queue);
        }
    }
    for (file_ptrs) |file| {
        if (file.is_entry) {
            try p.seedEntryFile(file, &prod_queue);
        }
    }
    for (file_ptrs) |file| {
        if (!file.source.is_consumer or !file.has_ast) {
            continue;
        }
        file.prod_imported = true;
        for (file.decls.items) |d| {
            try p.enqueueDecl(.prod, d, &prod_queue);
        }
        for (file.comptimes.items) |ct| {
            try p.enqueueDecl(.prod, ct, &prod_queue);
        }
    }
    try p.propagate(.prod, &prod_queue);

    // 5B. Seed `// lint:off dead-code` transitive reachability.
    var suppressed_queue: ArrayList(*Decl) = .empty;
    for (file_ptrs) |file| {
        if (!file.has_ast) {
            continue;
        }
        if (file.source.file_suppressed) {
            file.suppressed_imported = true;
            for (file.decls.items) |d| {
                if (!d.prod_live) {
                    try p.enqueueDecl(.suppressed, d, &suppressed_queue);
                }
            }
            for (file.comptimes.items) |ct| {
                if (!ct.prod_live) {
                    try p.enqueueDecl(.suppressed, ct, &suppressed_queue);
                }
            }
            continue;
        }
        for (file.decls.items) |d| {
            if (d.is_suppressed and !d.prod_live) {
                try p.enqueueDecl(.suppressed, d, &suppressed_queue);
            }
        }
    }
    try p.propagate(.suppressed, &suppressed_queue);

    // 5C. Seed test reachability (`test` blocks in imported files + `--test-root` files).
    var test_queue: ArrayList(*Decl) = .empty;
    for (file_ptrs) |file| {
        if (!file.has_ast) {
            continue;
        }
        if (file.is_test_root) {
            file.test_imported = true;
            for (file.tests.items) |tdecl| {
                try p.enqueueDecl(.test_only, tdecl, &test_queue);
            }
            for (file.comptimes.items) |ct| {
                try p.enqueueDecl(.test_only, ct, &test_queue);
            }
            for ([_][]const u8{ "std_options", "debug", "panic", "os" }) |hook| {
                if (file.top.members.get(hook)) |hdecl| {
                    if (hdecl.is_pub) {
                        try p.enqueueDecl(.test_only, hdecl, &test_queue);
                        for (hdecl.owned_containers.items) |owned| {
                            var mit: StringHashMap(*Decl).ValueIterator = owned.members.valueIterator();
                            while (mit.next()) |mp| {
                                if (mp.*.is_pub) {
                                    try p.enqueueDecl(.test_only, mp.*, &test_queue);
                                }
                            }
                        }
                    }
                }
            }
        } else if (file.prod_imported or file.suppressed_imported) {
            for (file.tests.items) |tdecl| {
                try p.enqueueDecl(.test_only, tdecl, &test_queue);
            }
        }
    }
    try p.propagate(.test_only, &test_queue);

    // 6. Classify dead declarations across all files (needed for SCC cycle & dead-caller labels).
    var all_dead: ArrayList(*Decl) = .empty;
    var dead_in_set: AutoHashMap(u32, void) = .empty;
    var stats: Stats = .{ .files_total = file_ptrs.len };

    const sorted_files: []*File = try arena.dupe(*File, file_ptrs);
    sortSlice(*File, sorted_files, {}, lessFileByPath);

    for (sorted_files) |file| {
        if (!file.has_ast or !file.source.is_checked) {
            continue;
        }
        const is_orphan: bool = !file.prod_imported and !file.suppressed_imported and
            !file.test_imported and !file.is_entry and !file.is_api and !file.is_test_root;
        if (is_orphan) {
            if (!file.source.file_suppressed) {
                stats.orphan_files += 1;
                const msg: []u8 = try allocPrint(
                    gpa,
                    "orphan file: never imported by any entry point, public API, or test root",
                    .{},
                );
                errdefer gpa.free(msg);
                try findings.append(gpa, .{ .path = file.source.path, .line = 1, .column = 1, .message = msg });
            }
            continue;
        }

        const is_test_only_file: bool = !file.prod_imported and !file.suppressed_imported and file.test_imported;
        for (file.decls.items) |decl| {
            // Report stale `// lint:off dead-code` when the decl is already reachable without suppression.
            if (!file.source.file_suppressed and decl.is_suppressed and decl.prod_live) {
                stats.stale_directives += 1;
                const msg: []u8 = try allocPrint(
                    gpa,
                    "stale 'lint:off dead-code': '{s}' is reachable - remove the directive",
                    .{decl.name},
                );
                errdefer gpa.free(msg);
                try findings.append(gpa, .{
                    .path = file.source.path,
                    .line = decl.suppress_directive_line,
                    .column = 1,
                    .message = msg,
                });
                continue;
            }
            if (decl.prod_live or decl.suppressed_live or decl.is_export or decl.is_extern_var) {
                continue;
            }
            if (file.source.file_suppressed) {
                continue;
            }
            if (is_test_only_file) {
                if (decl.test_live) {
                    continue;
                }
                try all_dead.append(arena, decl);
                try dead_in_set.put(arena, decl.id, {});
            } else {
                if (decl.test_live) {
                    if (decl.isEffectivelyPub()) {
                        stats.test_only_pub_decls += 1;
                        try all_dead.append(arena, decl);
                        try dead_in_set.put(arena, decl.id, {});
                    } else {
                        stats.test_only_private_decls += 1;
                        if (options.flag_private_test_only) {
                            try all_dead.append(arena, decl);
                            try dead_in_set.put(arena, decl.id, {});
                        }
                    }
                } else {
                    try all_dead.append(arena, decl);
                    try dead_in_set.put(arena, decl.id, {});
                }
            }
        }
    }

    // 7. Tarjan SCC + dead-caller map for rich diagnostics.
    const scc: Program.SccResult = try p.deadSccs(all_dead.items);
    var dead_pos: AutoHashMap(u32, u32) = .empty;
    for (all_dead.items, 0..) |d, i| {
        try dead_pos.put(arena, d.id, @intCast(i));
    }
    const dead_caller: []?*Decl = try arena.alloc(?*Decl, all_dead.items.len);
    const has_self_edge: []bool = try arena.alloc(bool, all_dead.items.len);
    @memset(dead_caller, null);
    @memset(has_self_edge, false);
    for (all_dead.items, 0..) |d, i| {
        for (d.edges.items) |target| {
            if (target == d) {
                has_self_edge[i] = true;
                continue;
            }
            if (dead_pos.get(target.id)) |tidx| {
                if (dead_caller[tidx] == null) {
                    dead_caller[tidx] = d;
                }
            }
        }
    }

    // Emit decl findings sorted by file path, then line/column.
    for (sorted_files) |file| {
        if (!file.has_ast or !file.source.is_checked) {
            continue;
        }
        var file_dead: ArrayList(*Decl) = .empty;
        for (file.decls.items) |d| {
            if (dead_in_set.contains(d.id)) {
                try file_dead.append(arena, d);
            }
        }
        sortSlice(*Decl, file_dead.items, {}, lessDeclByLoc);
        const is_test_only_file: bool = !file.prod_imported and !file.suppressed_imported and file.test_imported;
        for (file_dead.items) |d| {
            const idx: u32 = dead_pos.get(d.id).?;
            const vis: []const u8 = if (d.is_pub) "pub " else "private ";
            const klabel: []const u8 = kindLabel(d);
            const msg: []u8 = if (!is_test_only_file and d.test_live) blk: {
                break :blk try allocPrint(
                    gpa,
                    "dead {s}{s} '{s}' (only reached by tests - unreachable from production)",
                    .{ vis, klabel, d.name },
                );
            } else if (scc.comp_size[scc.comp_of[idx]] > 1) blk: {
                const cid: u32 = scc.comp_of[idx];
                var peer_name: []const u8 = d.name;
                for (all_dead.items, 0..) |other, oidx| {
                    if (scc.comp_of[oidx] == cid and other != d) {
                        peer_name = other.name;
                        break;
                    }
                }
                break :blk try allocPrint(
                    gpa,
                    "dead {s}{s} '{s}' (in unreachable cycle with '{s}')",
                    .{ vis, klabel, d.name, peer_name },
                );
            } else if (has_self_edge[idx]) blk: {
                break :blk try allocPrint(
                    gpa,
                    "dead {s}{s} '{s}' (only calls itself)",
                    .{ vis, klabel, d.name },
                );
            } else if (dead_caller[idx]) |caller| blk: {
                break :blk try allocPrint(
                    gpa,
                    "dead {s}{s} '{s}' (only reached from dead '{s}')",
                    .{ vis, klabel, d.name, caller.name },
                );
            } else blk: {
                break :blk try allocPrint(
                    gpa,
                    "dead {s}{s} '{s}' (never referenced)",
                    .{ vis, klabel, d.name },
                );
            };
            errdefer gpa.free(msg);
            stats.dead_decls += 1;
            try findings.append(gpa, .{
                .path = file.source.path,
                .line = d.line,
                .column = d.column,
                .message = msg,
            });
        }
    }

    if (stats_out) |out| {
        out.* = stats;
    }
}

// ---- Unit tests -------------------------------------------------------------------------------

fn collectTestDirectives(
    gpa: Allocator,
    text: [:0]const u8,
    let_pass: *ArrayList(u32),
    directive_lines: *ArrayList(u32),
) !void {
    var line_no: u32 = 1;
    var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, text, '\n');
    while (lines.next()) |line| : (line_no += 1) {
        const marker: []const u8 = "// lint:off dead-code";
        const pos: usize = indexOf(u8, line, marker) orelse continue;
        try directive_lines.append(gpa, line_no);
        try let_pass.append(gpa, line_no);
        var leading: bool = true;
        for (line[0..pos]) |c| {
            if (c != ' ' and c != '\t') {
                leading = false;
                break;
            }
        }
        if (leading) {
            try let_pass.append(gpa, line_no + 1);
        }
    }
}

const TestFile = struct {
    path: []const u8,
    text: [:0]const u8,
    is_checked: bool = true,
    is_consumer: bool = false,
};

fn runTestCheck(
    test_files: []const TestFile,
    options: Options,
    findings: *ArrayList(Finding),
) !void {
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();

    const sources: []Source = try arena.alloc(Source, test_files.len);
    for (sources, test_files) |*dst, tf| {
        var lp: ArrayList(u32) = .empty;
        var dl: ArrayList(u32) = .empty;
        try collectTestDirectives(arena, tf.text, &lp, &dl);
        dst.* = .{
            .path = tf.path,
            .text = tf.text,
            .is_checked = tf.is_checked,
            .file_suppressed = indexOf(u8, tf.text, "//! lint:off dead-code") != null,
            .is_consumer = tf.is_consumer,
            .lines_let_pass = lp.items,
            .directive_lines = dl.items,
        };
    }

    var threaded: Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    try check(gpa, threaded.io(), sources, options, findings, null);
}

fn freeFindings(findings: *ArrayList(Finding)) void {
    for (findings.items) |f| {
        testing_allocator.free(f.message);
    }
    findings.deinit(testing_allocator);
}

test "dead-code catches cross-file unused pub fn and keeps live pub fn" {
    var findings: ArrayList(Finding) = .empty;
    defer freeFindings(&findings);
    try runTestCheck(&.{
        .{
            .path = "app.zig",
            .text =
            \\const helper = @import("helper.zig");
            \\pub fn main() void {
            \\    helper.used();
            \\}
            ,
        },
        .{
            .path = "helper.zig",
            .text =
            \\pub fn used() void {}
            \\pub fn unused() void {}
            ,
        },
    }, .{
        .roots = &.{.{ .path = "app.zig", .kind = .entry }},
    }, &findings);
    try expectEqual(@as(usize, 1), findings.items.len);
    try expect(indexOf(u8, findings.items[0].message, "'unused'") != null);
}

test "dead-code catches dead private and pub struct methods, cycles, and self-recursion" {
    var findings: ArrayList(Finding) = .empty;
    defer freeFindings(&findings);
    try runTestCheck(&.{
        .{
            .path = "app.zig",
            .text =
            \\const Thing = struct {
            \\    val: u32 = 0,
            \\    pub fn init(v: u32) Thing {
            \\        return .{ .val = v };
            \\    }
            \\    pub fn liveMethod(self: *const Thing) u32 {
            \\        return self.livePrivate();
            \\    }
            \\    fn livePrivate(self: *const Thing) u32 {
            \\        return self.val;
            \\    }
            \\    fn deadPrivate(self: *const Thing) u32 {
            \\        return self.val + 1;
            \\    }
            \\    pub fn deadPub(self: *const Thing) u32 {
            \\        return self.val + 2;
            \\    }
            \\};
            \\fn deadRec(n: u32) u32 {
            \\    return if (n == 0) 0 else deadRec(n - 1);
            \\}
            \\fn cycleA() void {
            \\    cycleB();
            \\}
            \\fn cycleB() void {
            \\    cycleA();
            \\}
            \\pub fn main() void {
            \\    const t: Thing = .init(7);
            \\    _ = t.liveMethod();
            \\}
            ,
        },
    }, .{
        .roots = &.{.{ .path = "app.zig", .kind = .entry }},
    }, &findings);
    try expectEqual(@as(usize, 5), findings.items.len);
    var saw_dead_private: bool = false;
    var saw_dead_pub: bool = false;
    var saw_self: bool = false;
    var saw_cycle: bool = false;
    for (findings.items) |f| {
        if (indexOf(u8, f.message, "'deadPrivate'") != null) {
            saw_dead_private = true;
        }
        if (indexOf(u8, f.message, "'deadPub'") != null) {
            saw_dead_pub = true;
        }
        if (indexOf(u8, f.message, "only calls itself") != null) {
            saw_self = true;
        }
        if (indexOf(u8, f.message, "unreachable cycle") != null) {
            saw_cycle = true;
        }
    }
    try expect(saw_dead_private);
    try expect(saw_dead_pub);
    try expect(saw_self);
    try expect(saw_cycle);
}

test "dead-code flags orphan files and respects test-root files" {
    var findings: ArrayList(Finding) = .empty;
    defer freeFindings(&findings);
    try runTestCheck(&.{
        .{
            .path = "app.zig",
            .text =
            \\pub fn main() void {}
            ,
        },
        .{
            .path = "orphan.zig",
            .text =
            \\pub fn forgotten() void {}
            ,
        },
        .{
            .path = "suite_tests.zig",
            .text =
            \\const helper = @import("test_support.zig");
            \\test "runs" {
            \\    helper.usedByTest();
            \\}
            ,
        },
        .{
            .path = "test_support.zig",
            .text =
            \\pub fn usedByTest() void {}
            \\pub fn unusedInTestSupport() void {}
            ,
        },
    }, .{
        .roots = &.{
            .{ .path = "app.zig", .kind = .entry },
            .{ .path = "suite_tests.zig", .kind = .test_root },
        },
    }, &findings);
    try expectEqual(@as(usize, 2), findings.items.len);
    var saw_orphan: bool = false;
    var saw_unused_support: bool = false;
    for (findings.items) |f| {
        if (eql(u8, f.path, "orphan.zig") and indexOf(u8, f.message, "orphan file") != null) {
            saw_orphan = true;
        }
        if (eql(u8, f.path, "test_support.zig") and indexOf(u8, f.message, "'unusedInTestSupport'") != null) {
            saw_unused_support = true;
        }
    }
    try expect(saw_orphan);
    try expect(saw_unused_support);
}

test "dead-code flags pub fn only reached by tests or refAllDecls, while allowing same-file private test helpers" {
    var findings: ArrayList(Finding) = .empty;
    defer freeFindings(&findings);
    try runTestCheck(&.{
        .{
            .path = "app.zig",
            .text =
            \\const physics = @import("physics.zig");
            \\pub fn main() void {
            \\    physics.liveStep();
            \\}
            ,
        },
        .{
            .path = "physics.zig",
            .text =
            \\const std = @import("std");
            \\const refAllDecls = std.testing.refAllDecls;
            \\pub fn liveStep() void {}
            \\pub fn stalePubFeature() void {}
            \\pub fn sweptOnlyByRefAll() void {}
            \\fn localTestHelper() void {}
            \\test "stale test" {
            \\    refAllDecls(@This());
            \\    stalePubFeature();
            \\    localTestHelper();
            \\}
            ,
        },
    }, .{
        .roots = &.{.{ .path = "app.zig", .kind = .entry }},
    }, &findings);
    try expectEqual(@as(usize, 2), findings.items.len);
    var saw_test_only: bool = false;
    var saw_refall_dead: bool = false;
    for (findings.items) |f| {
        if (indexOf(u8, f.message, "'stalePubFeature'") != null and
            indexOf(u8, f.message, "only reached by tests") != null)
        {
            saw_test_only = true;
        }
        if (indexOf(u8, f.message, "'sweptOnlyByRefAll'") != null and
            indexOf(u8, f.message, "never referenced") != null)
        {
            saw_refall_dead = true;
        }
    }
    try expect(saw_test_only);
    try expect(saw_refall_dead);
}

test "dead-code --api follows Zig pub re-export boundaries and keeps private internals checked" {
    var findings: ArrayList(Finding) = .empty;
    defer freeFindings(&findings);
    try runTestCheck(&.{
        .{
            .path = "lib.zig",
            .text =
            \\const internal = @import("internal.zig");
            \\pub const exported_sub = @import("exported_sub.zig");
            \\pub const Widget = @import("widgets.zig").Widget;
            \\pub fn entryApi() void {
            \\    internal.usedInternal();
            \\}
            \\fn deadPrivateInApi() void {}
            ,
        },
        .{
            .path = "exported_sub.zig",
            .text =
            \\pub fn publicSubApi() void {}
            \\fn deadPrivateInSub() void {}
            ,
        },
        .{
            .path = "widgets.zig",
            .text =
            \\pub const Widget = struct {
            \\    pub fn draw(_: Widget) void {}
            \\    fn deadPrivateWidgetHelper(_: Widget) void {}
            \\};
            \\pub fn unexportedInternalFn() void {}
            ,
        },
        .{
            .path = "internal.zig",
            .text =
            \\pub fn usedInternal() void {}
            \\pub fn deadInternalPub() void {}
            ,
        },
    }, .{
        .roots = &.{.{ .path = "lib.zig", .kind = .api }},
    }, &findings);
    try expectEqual(@as(usize, 5), findings.items.len);
    const wanted = [_][]const u8{
        "'deadPrivateInApi'",
        "'deadPrivateInSub'",
        "'deadPrivateWidgetHelper'",
        "'unexportedInternalFn'",
        "'deadInternalPub'",
    };
    for (wanted) |needle| {
        var found: bool = false;
        for (findings.items) |f| {
            if (indexOf(u8, f.message, needle) != null) {
                found = true;
                break;
            }
        }
        try expect(found);
    }
}

test "dead-code transitive lint:off keeps helpers alive and flags stale lint:off" {
    var findings: ArrayList(Finding) = .empty;
    defer freeFindings(&findings);
    try runTestCheck(&.{
        .{
            .path = "app.zig",
            .text =
            \\// lint:off dead-code: debug tool kept on purpose
            \\pub fn debugDump() void {
            \\    debugDumpHelper();
            \\}
            \\fn debugDumpHelper() void {}
            \\// lint:off dead-code: forgot to remove after wiring up
            \\fn alreadyLive() void {}
            \\pub fn main() void {
            \\    alreadyLive();
            \\}
            ,
        },
    }, .{
        .roots = &.{.{ .path = "app.zig", .kind = .entry }},
    }, &findings);
    try expectEqual(@as(usize, 1), findings.items.len);
    try expect(indexOf(u8, findings.items[0].message, "stale 'lint:off dead-code'") != null);
    try expect(indexOf(u8, findings.items[0].message, "'alreadyLive'") != null);
}

test "dead-code resolves multi-branch platform switches, anytype receivers, and std duck hooks" {
    var findings: ArrayList(Finding) = .empty;
    defer freeFindings(&findings);
    try runTestCheck(&.{
        .{
            .path = "app.zig",
            .text =
            \\const plat = @import("plat.zig");
            \\const Box = struct {
            \\    pub fn format(_: Box) void {}
            \\    pub fn paint(_: Box) void {}
            \\};
            \\fn drawGeneric(sink: anytype) void {
            \\    sink.paint();
            \\}
            \\pub fn main() void {
            \\    plat.current.beep();
            \\    const b: Box = .{};
            \\    drawGeneric(b);
            \\}
            ,
        },
        .{
            .path = "plat.zig",
            .text =
            \\const web = @import("web.zig");
            \\const win = @import("win.zig");
            \\const mode: u32 = 0;
            \\pub const current = switch (mode) {
            \\    0 => web,
            \\    else => win,
            \\};
            ,
        },
        .{
            .path = "web.zig",
            .text =
            \\pub fn beep() void {}
            \\pub fn deadWebOnly() void {}
            ,
        },
        .{
            .path = "win.zig",
            .text =
            \\pub fn beep() void {}
            ,
        },
    }, .{
        .roots = &.{.{ .path = "app.zig", .kind = .entry }},
    }, &findings);
    try expectEqual(@as(usize, 1), findings.items.len);
    try expect(indexOf(u8, findings.items[0].message, "'deadWebOnly'") != null);
}

test "dead-code walks inline structs in fn bodies, comptime type params, and std.enums.values" {
    var findings: ArrayList(Finding) = .empty;
    defer freeFindings(&findings);
    try runTestCheck(&.{
        .{
            .path = "app.zig",
            .text =
            \\const std = @import("std");
            \\const scale_k: f32 = 2.0;
            \\const Tier = enum {
            \\    a,
            \\    b,
            \\    fn weight(t: Tier) f32 {
            \\        return if (t == .a) 1.0 else 2.0;
            \\    }
            \\};
            \\const SwShader = struct {
            \\    pub fn shaderMain() f32 {
            \\        return 1.0;
            \\    }
            \\};
            \\fn runShader(comptime S: type) f32 {
            \\    return S.shaderMain();
            \\}
            \\fn innerHelper(x: f32) f32 {
            \\    return x * scale_k;
            \\}
            \\pub fn main() void {
            \\    const Eval = struct {
            \\        fn apply(x: f32) f32 {
            \\            return innerHelper(x);
            \\        }
            \\    };
            \\    _ = Eval.apply(1.0);
            \\    _ = runShader(SwShader);
            \\    for (std.enums.values(Tier)) |t| {
            \\        _ = t.weight();
            \\    }
            \\}
            ,
        },
    }, .{
        .roots = &.{.{ .path = "app.zig", .kind = .entry }},
    }, &findings);
    try expectEqual(@as(usize, 0), findings.items.len);
}

test "dead-code links @embedFile wgsl, Builtins io, checked stem precedence, and kompute single kernels" {
    var findings: ArrayList(Finding) = .empty;
    defer freeFindings(&findings);
    try runTestCheck(&.{
        .{
            .path = "app.zig",
            .text =
            \\const wgsl = @embedFile("demo_vs.wgsl");
            \\pub fn main() void {
            \\    _ = wgsl;
            \\}
            ,
        },
        .{
            .path = "shaders/demo_vs.zig",
            .text =
            \\const io = @import("demo_vs_io.zig");
            \\pub fn shaderMain() void {
            \\    _ = io.Ubo;
            \\}
            ,
        },
        .{
            .path = "shaders/demo_vs_io.zig",
            .text =
            \\pub const Builtins = struct { vertex_index: u32 };
            \\pub const Ubo = struct { x: f32 };
            ,
        },
        .{
            .path = "reads/demo_vs.zig",
            .is_checked = false,
            .text =
            \\pub fn shaderMain() void {}
            ,
        },
        .{
            .path = "kernel.zig",
            .text =
            \\pub const config: u32 = 64;
            \\pub fn stepParticles() void {
            \\    helper();
            \\}
            \\fn helper() void {}
            ,
        },
    }, .{
        .roots = &.{
            .{ .path = "app.zig", .kind = .entry },
            .{ .path = "kernel.zig", .kind = .entry },
        },
    }, &findings);
    try expectEqual(@as(usize, 0), findings.items.len);
}

test "dead-code handles test-root refAllDecls(@This()), dynamic @hasDecl, and kompute installKernelLean" {
    var findings: ArrayList(Finding) = .empty;
    defer freeFindings(&findings);
    try runTestCheck(&.{
        .{
            .path = "agg_tests.zig",
            .text =
            \\const std = @import("std");
            \\const refAllDecls = std.testing.refAllDecls;
            \\pub const sub = @import("sub_tests.zig");
            \\const skip_set = struct {
            \\    pub const alpha: void = {};
            \\    pub const beta: void = {};
            \\};
            \\fn deadInAgg() void {}
            \\test {
            \\    refAllDecls(@This());
            \\    const names = [_][]const u8{ "alpha", "beta" };
            \\    inline for (names) |n| {
            \\        _ = @hasDecl(skip_set, n);
            \\    }
            \\}
            ,
        },
        .{
            .path = "sub_tests.zig",
            .text =
            \\const std = @import("std");
            \\test "ok" {
            \\    try std.testing.expect(true);
            \\}
            ,
        },
        .{
            .path = "kernel_lists.zig",
            .text =
            \\pub const kernels = [_][:0]const u8{"stepA"};
            ,
        },
        .{
            .path = "multi_kernel.zig",
            .text =
            \\const k = @import("kompute");
            \\const lists = @import("kernel_lists.zig");
            \\pub const config: u32 = 64;
            \\pub const kernels = lists.kernels;
            \\pub fn stepA() void {
            \\    helper();
            \\}
            \\fn helper() void {}
            \\pub fn forgotToInstall() void {}
            \\comptime {
            \\    for (kernels) |name| {
            \\        k.installKernelLean(@This(), name);
            \\    }
            \\}
            ,
        },
    }, .{
        .roots = &.{
            .{ .path = "agg_tests.zig", .kind = .test_root },
            .{ .path = "multi_kernel.zig", .kind = .entry },
        },
    }, &findings);
    try expectEqual(@as(usize, 2), findings.items.len);
    var saw_agg: bool = false;
    var saw_kernel: bool = false;
    for (findings.items) |f| {
        if (eql(u8, f.path, "agg_tests.zig") and indexOf(u8, f.message, "'deadInAgg'") != null) {
            saw_agg = true;
        }
        if (eql(u8, f.path, "multi_kernel.zig") and indexOf(u8, f.message, "'forgotToInstall'") != null) {
            saw_kernel = true;
        }
    }
    try expect(saw_agg);
    try expect(saw_kernel);
}

test "dead-code handles generic @typeInfo(T.ranges).decl_names and root std_options/debug hooks" {
    var findings: ArrayList(Finding) = .empty;
    defer freeFindings(&findings);
    try runTestCheck(&.{
        .{
            .path = "runner.zig",
            .text =
            \\const heap = @import("heap.zig");
            \\pub const debug = struct {
            \\    pub const handleSegfault = heap.handleSegfault;
            \\};
            \\pub const Settings = struct {
            \\    pub const ranges = struct {
            \\        pub const count: u32 = 10;
            \\        pub const glide: f32 = 0.5;
            \\    };
            \\    pub const unused_const: u32 = 99;
            \\};
            \\fn clampAll(values: anytype) void {
            \\    const Values: type = @TypeOf(values);
            \\    inline for (@typeInfo(Values.ranges).@"struct".decl_names) |name| {
            \\        _ = @field(Values.ranges, name);
            \\    }
            \\}
            \\pub fn main() void {
            \\    var s: Settings = .{};
            \\    clampAll(&s);
            \\}
            ,
        },
        .{
            .path = "heap.zig",
            .text =
            \\pub fn handleSegfault() void {}
            ,
        },
        .{
            .path = "unit_tests.zig",
            .text =
            \\fn dropLog() void {}
            \\pub const std_options = struct {
            \\    pub const logFn = dropLog;
            \\};
            \\test "ok" {}
            ,
        },
    }, .{
        .roots = &.{
            .{ .path = "runner.zig", .kind = .entry },
            .{ .path = "unit_tests.zig", .kind = .test_root },
        },
    }, &findings);
    try expectEqual(@as(usize, 1), findings.items.len);
    try expect(indexOf(u8, findings.items[0].message, "'unused_const'") != null);
}

test "dead-code treats pub members of private test helper structs as private and seeds TextureRef" {
    var findings: ArrayList(Finding) = .empty;
    defer freeFindings(&findings);
    try runTestCheck(&.{
        .{
            .path = "app.zig",
            .text =
            \\const wgsl = @embedFile("shade_fs.wgsl");
            \\const test_vectors = struct {
            \\    pub const used_by_test: u32 = 1;
            \\    pub const truly_unused: u32 = 2;
            \\};
            \\pub fn main() void {
            \\    _ = wgsl;
            \\}
            \\test "uses private test_vectors" {
            \\    _ = test_vectors.used_by_test;
            \\}
            ,
        },
        .{
            .path = "shade_fs.zig",
            .text =
            \\pub const TextureRef = struct { id: u32 };
            \\pub fn shaderMain() void {}
            ,
        },
    }, .{
        .roots = &.{.{ .path = "app.zig", .kind = .entry }},
    }, &findings);
    try expectEqual(@as(usize, 1), findings.items.len);
    try expect(indexOf(u8, findings.items[0].message, "'truly_unused'") != null);
}
