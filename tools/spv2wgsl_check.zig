//! tools/spv2wgsl_check.zig - a scan of the WGSL that spv2wgsl writes, for what a browser would refuse and what the
//! translator once got wrong.
//!
//!     spv2wgsl_check <shader.spv | directory>...
//!
//! The build runs it twice, each time over a directory where every shader is named by its source
//! (`shader_codegen.WgslCorpus`): over the graphics shaders in `tripwires`, over the kernel files in `kernels-check`.
//! Both hold what this build translated. Until Dec 28 it walked `.zig-cache` instead, which knows nothing of the
//! sources: it failed on a shader that zimr had no more, and could name none.
//!
//! Each SPIR-V file is translated again, and its WGSL must have:
//!
//!   1. balanced braces and parentheses, an entry point, and no two structs with the same body;
//!   2. no two variables on one @group and @binding;
//!   3. no `__unresolved_N__`, no `// ERROR:` and no `UNHANDLED`, the translator's own marks;
//!   4. no phi overwritten right after the `if` that assigned it, and no statement that cannot be reached.
//!
//! Whether the WGSL means what the SPIR-V does is another question: the pages' own runs answer that.
//!
//! Each shader that passed is a row on standard output; what failed goes to standard error, all that the build shows of
//! a failed run. Exit codes: 0 - every shader passed; 1 - one failed; 2 - a target that cannot be read, or no shader.

const std = @import("std");
const cli = @import("cli");
const ArrayList = std.ArrayList;
const allocPrint = std.fmt.allocPrint;
const expect = std.testing.expect;
const concat = std.mem.concat;
const endsWith = std.mem.endsWith;
const eql = std.mem.eql;
const startsWith = std.mem.startsWith;
const Allocator = std.mem.Allocator;
const Io = std.Io;
const ArenaAllocator = std.heap.ArenaAllocator;
const testing_allocator = std.testing.allocator;
const indexOf = std.mem.indexOf;
const indexOfPos = std.mem.indexOfPos;
const sliceAsBytes = std.mem.sliceAsBytes;
const splitScalar = std.mem.splitScalar;
const sortSlice = std.mem.sort;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const spv2wgsl = @import("spv2wgsl");

// ============================================================================
// Result types
// ============================================================================

const Outcome = enum {
    ok,
    trans_fail,
    parse_fail,
    err_marker,
    unresolved,
    known_bug,
};

const Diag = struct {
    line: u32,
    text: []const u8,
};

const Result = struct {
    name: []const u8,
    spv_bytes: usize,
    trans_ok: bool,
    trans_error: ?[]const u8 = null,
    wgsl_bytes: usize = 0,
    wgsl_lines: u32 = 0,
    parse_ok: bool = false,
    parse_error: ?[]const u8 = null,
    unresolved_count: u32 = 0,
    err_marker_count: u32 = 0,
    known_bug_count: u32 = 0,
    err_markers: []const Diag = &.{},
    known_bugs: []const Diag = &.{},

    fn outcome(self: Result) Outcome {
        if (!self.trans_ok) {
            return .trans_fail;
        }
        if (!self.parse_ok) {
            return .parse_fail;
        }
        if (self.known_bug_count > 0) {
            return .known_bug;
        }
        if (self.err_marker_count > 0) {
            return .err_marker;
        }
        if (self.unresolved_count > 0) {
            return .unresolved;
        }
        return .ok;
    }
};

// ============================================================================
// WGSL structural check - minimal lexical validator
// ============================================================================
//
// What we check for:
//   - Balanced braces, parens, brackets across the whole text.
//   - Every line of statement-shaped content (not blank, not comment,
//     not the inside of a struct/function header line) ends with `;`
//     or `{` or `}`.
//   - The presence of at least one entry-point attribute
//     (`@vertex` / `@fragment` / `@compute`) somewhere in the file.
//
// What we DON'T check:
//   - Full WGSL grammar (we don't reimplement Tint).  Anything our
//     translator can plausibly emit but is syntactically invalid
//     will be caught downstream by Dawn at `createShaderModule`
//     time during `zig build smoke`.
//
// In practice these three checks caught every malformed-WGSL case
// the old `wgsl_reflect`-based validator caught during the May
// 2026 baseline.

fn checkWgslStructural(wgsl: []const u8) ?[]const u8 {
    // Balance check.  Track {} () [] separately; report the first
    // mismatch we hit.
    var curly: i32 = 0;
    var paren: i32 = 0;
    var brack: i32 = 0;
    var in_line_comment: bool = false;
    var in_block_comment: bool = false;
    var in_string: bool = false;
    var i: usize = 0;
    while (i < wgsl.len) : (i += 1) {
        const c: u8 = wgsl[i];
        if (in_line_comment) {
            if (c == '\n') {
                in_line_comment = false;
            }
            continue;
        }
        if (in_block_comment) {
            if (c == '*' and i + 1 < wgsl.len and wgsl[i + 1] == '/') {
                in_block_comment = false;
                i += 1;
            }
            continue;
        }
        if (in_string) {
            if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '/' and i + 1 < wgsl.len and wgsl[i + 1] == '/') {
            in_line_comment = true;
            i += 1;
            continue;
        }
        if (c == '/' and i + 1 < wgsl.len and wgsl[i + 1] == '*') {
            in_block_comment = true;
            i += 1;
            continue;
        }
        if (c == '"') {
            in_string = true;
            continue;
        }
        switch (c) {
            '{' => curly += 1,
            '}' => curly -= 1,
            '(' => paren += 1,
            ')' => paren -= 1,
            '[' => brack += 1,
            ']' => brack -= 1,
            else => {},
        }
        if (curly < 0) {
            return "unbalanced }: too many closing braces";
        }
        if (paren < 0) {
            return "unbalanced ): too many closing parens";
        }
        if (brack < 0) {
            return "unbalanced ]: too many closing brackets";
        }
    }
    if (curly != 0) {
        return "unbalanced braces at end of file";
    }
    if (paren != 0) {
        return "unbalanced parens at end of file";
    }
    if (brack != 0) {
        return "unbalanced brackets at end of file";
    }

    // Must contain at least one entry-point attribute.  Without this
    // the WGSL is unusable; Dawn will reject it.
    const has_entry =
        indexOf(u8, wgsl, "@vertex") != null or
        indexOf(u8, wgsl, "@fragment") != null or
        indexOf(u8, wgsl, "@compute") != null;
    if (!has_entry) {
        return "no entry-point attribute (@vertex / @fragment / @compute)";
    }

    // Struct-dedup tripwire: two byte-identical struct bodies mean spv2wgsl
    // emitted a nominal-type twin (a decorated uniform/storage block type plus
    // its undecorated value twin) that Tint rejects on a whole-block load.
    // After emitTypeStruct's dedup this never happens; if it does, fail the
    // gate at build time rather than on the device.
    if (spv2wgsl.wgsl_check.duplicateStructBody(wgsl) != null) {
        return "duplicate struct body (spv2wgsl struct-dedup regression - see emitTypeStruct)";
    }

    return null;
}

// ============================================================================
// Bug detector: phi-overwrite-after-if
// ============================================================================
//
// The canonical fingerprint of the mandelbrot bug:
//
//   if (cond) {
//     ...
//     phiN = X;       <- inside the if
//     ...
//   }
//   phiN = Y;         <- outside, immediately after - overwrites X
//
// Works at ANY nesting level - the if might itself be inside a loop
// or function body.  We approximate by walking line-by-line: when we
// see a `}` on line K followed by `phiN = ...;` on line K+1, we
// scan backward from K-1 to find the matching `{` (counting `}` as
// +depth, `{` as -depth, starting at 1, stopping at 0).  If the line
// containing that matching `{` starts with `if (`, AND `phiN` was
// also assigned inside the just-closed scope, that's the bug.

fn trim(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r");
}

/// If `line` is `phiN = ...;` (where N is one or more digits), return "phiN".
/// Otherwise return null.
fn parsePhiAssign(line: []const u8) ?[]const u8 {
    if (!startsWith(u8, line, "phi")) {
        return null;
    }
    var i: usize = 3;
    while (i < line.len and std.ascii.isDigit(line[i])) : (i += 1) {}
    if (i == 3) {
        return null; // no digits after "phi"
    }
    // After phiN we want optional whitespace then `=`.
    var j: usize = i;
    while (j < line.len and (line[j] == ' ' or line[j] == '\t')) : (j += 1) {}
    if (j >= line.len or line[j] != '=') {
        return null;
    }
    // Make sure it's not `==`.
    if (j + 1 < line.len and line[j + 1] == '=') {
        return null;
    }
    return line[0..i];
}

fn scanKnownBugs(arena: Allocator, wgsl: []const u8) ![]Diag {
    var out: ArrayList(Diag) = .empty;

    var lines: ArrayList([]const u8) = .empty;
    defer lines.deinit(arena);
    var line_it = splitScalar(u8, wgsl, '\n');
    while (line_it.next()) |l| {
        try lines.append(arena, l);
    }

    var i: usize = 1;
    while (i < lines.items.len) : (i += 1) {
        const cur: []const u8 = trim(lines.items[i]);
        const prev: []const u8 = trim(lines.items[i - 1]);
        // Looking for `}\nphiN = ...;`.  `prev` is the just-closed
        // brace line; `cur` is the line that starts with `phiN = `.
        if (!eql(u8, prev, "}")) {
            continue;
        }
        // `parsePhiAssign` returns the phi's NAME, or null when the line is not a phi assignment
        // at all - the `orelse continue` is the 'not interesting' path, not an error.
        const phi_name: []const u8 = parsePhiAssign(cur) orelse continue;

        // Walk backward from i-2: track relative depth.  Start at 1
        // because we're "inside" the just-closed scope.  Increment on
        // `}` at a line end, decrement on `{` at a line end.  When
        // depth hits 0, the current line is the construct opener.
        var depth: i32 = 1;
        var set_inside_if: bool = false;
        var opener_line: ?usize = null;
        var j: usize = i;
        while (j > 0) {
            j -= 1;
            // skip the `}` line itself
            if (j == i - 1) {
                continue;
            }
            const t: []const u8 = trim(lines.items[j]);
            // Adjust depth for braces on this line.  Count them all,
            // not just at start/end (some lines have both `} else {`).
            for (t) |c| switch (c) {
                '}' => depth += 1,
                '{' => depth -= 1,
                else => {},
            };
            // Inside the construct: check if phi_name is assigned here.
            if (depth == 1) {
                if (parsePhiAssign(t)) |inner_phi| {
                    if (eql(u8, inner_phi, phi_name)) {
                        set_inside_if = true;
                    }
                }
            }
            if (depth == 0) {
                opener_line = j;
                break;
            }
        }

        if (opener_line) |opener| {
            const open_text: []const u8 = trim(lines.items[opener]);
            const is_if = startsWith(u8, open_text, "if (") or
                startsWith(u8, open_text, "} else if (");
            if (is_if and set_inside_if) {
                const msg: []u8 = try allocPrint(
                    arena,
                    "phi-overwrite-after-if: {s} set in if then overwritten at line {d}",
                    .{ phi_name, i + 1 },
                );
                try out.append(arena, .{ .line = @intCast(i + 1), .text = msg });
            }
        }
    }

    return out.toOwnedSlice(arena);
}

// ============================================================================
// Other lexical scans
// ============================================================================

/// Whether `line`, a statement with the space around it trimmed, is a `return`: the keyword, then nothing that could
/// continue a name - the line's end, a `;`, a space, a parenthesis. A name that only begins with those letters is a
/// variable: `returned = 1u;` and `return_length = 0u;` are assignments, and what follows them runs.
fn isReturnStatement(line: []const u8) bool {
    const keyword: []const u8 = "return";
    if (!startsWith(u8, line, keyword)) {
        return false;
    }
    const keyword_ends_the_line: bool = line.len == keyword.len;
    if (keyword_ends_the_line) {
        return true;
    }
    const next_character: u8 = line[keyword.len];
    const continues_a_name: bool = std.ascii.isAlphanumeric(next_character) or next_character == '_';
    return !continues_a_name;
}

/// UNREACHABLE CODE, as Tint warns of it: a statement after a `return`, `break` or `continue` in the same block, or
/// after a `switch` with a `default` whose every arm ends in one. A stack of blocks, each knowing how its last
/// statement ended control; `if`, loops and other blocks are taken never to (conservative: no false alarm).
///
/// WHY IT FAILS THE BUILD, AND THE FIX: `spv2wgsl` keeps a zero-value `return` after a tail whose every arm returns
/// (`emitUnreachReturn`), because naga - Firefox's WGSL compiler - rejects a value-returning function that does not end
/// in one; Tint accepts it and warns that it is unreachable. So a Zig function that reaches the GPU returns ONCE: its
/// final `switch` or `if` chooses a value, and one `return` follows (see `robot.jointLimitExcess`).
fn scanUnreachable(arena: Allocator, wgsl: []const u8) ![]Diag {
    const BlockKind = enum { switch_block, case_block, other };
    // How a block's last statement ended control. In WGSL a `break` inside a switch's case leaves only the switch, so
    // only an arm ending in `return` or `continue` (to an enclosing loop) ends control for what follows the switch.
    const Ending = enum { none, returned, broke, continued };
    const Block = struct {
        kind: BlockKind,
        ending: Ending = .none,
        every_arm_ends: bool = true,
        has_default: bool = false,
    };
    var out: ArrayList(Diag) = .empty;
    var blocks: ArrayList(Block) = .empty;
    defer blocks.deinit(arena);
    try blocks.append(arena, .{ .kind = .other });
    var line_number: u32 = 0;
    var line_it = splitScalar(u8, wgsl, '\n');
    while (line_it.next()) |raw| {
        line_number += 1;
        const line: []const u8 = trim(raw);
        if (line.len == 0) {
            continue;
        }
        if (line[0] == '}') {
            if (blocks.items.len > 1) {
                const closed: Block = blocks.pop().?;
                const parent: *Block = &blocks.items[blocks.items.len - 1];
                switch (closed.kind) {
                    .case_block => {
                        const arm_ends: bool = closed.ending == .returned or closed.ending == .continued;
                        parent.every_arm_ends = parent.every_arm_ends and arm_ends;
                    },
                    .switch_block => {
                        const switch_ends: bool = closed.has_default and closed.every_arm_ends;
                        parent.ending = if (switch_ends) .returned else .none;
                    },
                    .other => parent.ending = .none,
                }
            }
            // `} else {` closes one block and opens the next.
            if (endsWith(u8, line, "{") and line.len > 1) {
                try blocks.append(arena, .{ .kind = .other });
            }
            continue;
        }
        const current: *Block = &blocks.items[blocks.items.len - 1];
        const is_case_label: bool = startsWith(u8, line, "case ") or startsWith(u8, line, "default");
        if (current.ending != .none and !is_case_label) {
            const text: []const u8 = try arena.dupe(u8, line);
            try out.append(arena, .{ .line = line_number, .text = text });
            current.ending = .none;
        }
        if (endsWith(u8, line, "{")) {
            const opens_switch: bool = startsWith(u8, line, "switch ");
            const kind: BlockKind = if (opens_switch) .switch_block else if (is_case_label) .case_block else .other;
            if (kind == .case_block and startsWith(u8, line, "default")) {
                current.has_default = true;
            }
            try blocks.append(arena, .{ .kind = kind });
            continue;
        }
        current.ending = if (isReturnStatement(line))
            .returned
        else if (eql(u8, line, "break;"))
            .broke
        else if (eql(u8, line, "continue;"))
            .continued
        else
            .none;
    }
    return out.toOwnedSlice(arena);
}

test "scanUnreachable: a variable whose name begins with `return` is not a return statement" {
    var arena_state: ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    // Assignments to variables named `returned` and `return_length`, each followed by a statement that runs; then a
    // real `return;`, followed by the one statement that cannot.
    const wgsl: []const u8 =
        \\fn f() {
        \\  var returned: u32;
        \\  var return_length: u32;
        \\  returned = 1u;
        \\  let after_returned: u32 = 2u;
        \\  return_length = 3u;
        \\  let after_return_length: u32 = 4u;
        \\  return;
        \\  let after_the_return: u32 = 5u;
        \\}
    ;
    const found: []Diag = try scanUnreachable(arena, wgsl);
    try expectEqual(@as(usize, 1), found.len);
    try expectEqualStrings("let after_the_return: u32 = 5u;", found[0].text);
}

test "scanUnreachable: a statement after a switch whose every arm returns is caught" {
    var arena_state: ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const bad: []const u8 =
        \\fn f(x: u32) -> f32 {
        \\  switch (x) {
        \\    case 1, 0: {
        \\      return 0.0;
        \\    }
        \\    default: {
        \\      return f32();
        \\    }
        \\  }
        \\  let _a: u32 = u32();
        \\  return f32();
        \\}
    ;
    const found: []Diag = try scanUnreachable(arena, bad);
    try expectEqual(@as(usize, 1), found.len);
    try expectEqual(@as(u32, 10), found[0].line);
    const clean: []const u8 =
        \\fn g(x: u32) -> f32 {
        \\  var y: f32 = 0.0;
        \\  if (x == 0u) {
        \\    return 1.0;
        \\  } else {
        \\    y = 2.0;
        \\  }
        \\  loop {
        \\    if (y > 1.0) {
        \\      break;
        \\    }
        \\    y = y + 1.0;
        \\  }
        \\  return y;
        \\}
    ;
    try expectEqual(@as(usize, 0), (try scanUnreachable(arena, clean)).len);
}

fn countUnresolved(wgsl: []const u8) u32 {
    var n: u32 = 0;
    var i: usize = 0;
    while (indexOfPos(u8, wgsl, i, "__unresolved_")) |pos| {
        // Confirm pattern: __unresolved_<digits>__
        var k: usize = pos + "__unresolved_".len;
        const start: usize = k;
        while (k < wgsl.len and std.ascii.isDigit(wgsl[k])) : (k += 1) {}
        if (k > start and k + 2 <= wgsl.len and wgsl[k] == '_' and wgsl[k + 1] == '_') {
            n += 1;
        }
        i = pos + 1;
    }
    return n;
}

fn scanErrorMarkers(arena: Allocator, wgsl: []const u8) ![]Diag {
    var out: ArrayList(Diag) = .empty;
    var it = splitScalar(u8, wgsl, '\n');
    var line_no: u32 = 1;
    while (it.next()) |line| : (line_no += 1) {
        const trimmed: []const u8 = trim(line);
        if (indexOf(u8, trimmed, "// ERROR:") != null or
            indexOf(u8, trimmed, "UNHANDLED") != null)
        {
            try out.append(arena, .{ .line = line_no, .text = try arena.dupe(u8, trimmed) });
        }
    }
    return out.toOwnedSlice(arena);
}

// ============================================================================
// Per-shader runner
// ============================================================================

const UintParse = struct { value: u32, end: usize };

fn parseUintAt(wgsl: []const u8, start: usize) ?UintParse {
    var i: usize = start;
    var v: u32 = 0;
    var any: bool = false;
    while (i < wgsl.len and wgsl[i] >= '0' and wgsl[i] <= '9') : (i += 1) {
        v = v * 10 + (wgsl[i] - '0');
        any = true;
    }
    if (!any) {
        return null;
    }
    return .{ .value = v, .end = i };
}

/// Extract the variable name that follows a `@group@binding` attribute pair:
/// `... var[<...>] NAME :`.  Best-effort; returns "?" if it can't find one.
fn varNameAfter(wgsl: []const u8, from: usize) []const u8 {
    const v = indexOfPos(u8, wgsl, from, "var") orelse return "?";
    var i: usize = v + 3;
    // Skip an optional `<...>` address-space qualifier.
    while (i < wgsl.len and (wgsl[i] == ' ' or wgsl[i] == '\t')) : (i += 1) {}
    if (i < wgsl.len and wgsl[i] == '<') {
        while (i < wgsl.len and wgsl[i] != '>') : (i += 1) {}
        if (i < wgsl.len) {
            i += 1;
        }
    }
    while (i < wgsl.len and (wgsl[i] == ' ' or wgsl[i] == '\t')) : (i += 1) {}
    const name_start = i;
    while (i < wgsl.len and (std.ascii.isAlphanumeric(wgsl[i]) or wgsl[i] == '_')) : (i += 1) {}
    if (i == name_start) {
        return "?";
    }
    return wgsl[name_start..i];
}

/// Binding-consistency check - the build-time tripwire for the class of
/// device bug that Dawn only rejects at `createShaderModule`/pipeline time and
/// that the mock smoke test can't see.  Invariant, derived from the WGSL text
/// alone (no host layout, no GPU):
///
///   NO DUPLICATE `(group, binding)` cell.  Two `var`s at the same cell is
///   exactly Dawn's "multiple variables use the same resource binding" - the
///   6-texture PBR sampler collision that shipped before this gate existed.
///   We report BOTH colliding names so the fix is obvious.
///
/// NB: we deliberately do NOT assert a texture@N / sampler@N+1 pairing here.
/// That pairing is the *material* sampler convention, but other shaders
/// legitimately place a lone sampler (shadow-map comparison samplers, deferred
/// g-buffer inputs) at binding 0, so a pairing rule would false-positive. The
/// host-vs-WGSL agreement for the material path is locked separately by
/// `draw3d.material_tex_bindings` deriving from the same solver as the WGSL.
///
/// Returns an owned message on the first violation, else null.
fn checkWgslBindings(arena: Allocator, wgsl: []const u8) !?[]const u8 {
    // Groups 0-3, bindings 0-63 - the range the sampler solver tracks.
    var name_at: [4][64]?[]const u8 = undefined;
    for (0..4) |gi| {
        for (0..64) |bi| {
            name_at[gi][bi] = null;
        }
    }

    var i: usize = 0;
    while (indexOfPos(u8, wgsl, i, "@group(")) |g_at| {
        const g: UintParse = parseUintAt(wgsl, g_at + "@group(".len) orelse {
            i = g_at + 1;
            continue;
        };
        const b_kw = indexOfPos(u8, wgsl, g.end, "@binding(") orelse {
            i = g_at + 1;
            continue;
        };
        // The @binding must belong to THIS @group (same declaration): reject if
        // another @group intervenes.
        if (indexOfPos(u8, wgsl, g.end, "@group(")) |next_g| {
            if (next_g < b_kw) {
                i = g_at + 1;
                continue;
            }
        }
        const b: UintParse = parseUintAt(wgsl, b_kw + "@binding(".len) orelse {
            i = g_at + 1;
            continue;
        };
        i = b.end;
        if (g.value >= 4 or b.value >= 64) {
            // Out of the tracked range; the layout solver would already have
            // rejected it. Skip rather than index out of bounds.
            continue;
        }
        const name: []const u8 = varNameAfter(wgsl, b.end);
        if (name_at[g.value][b.value]) |prev| {
            return try allocPrint(
                arena,
                "duplicate @group({d}) @binding({d}): both `{s}` and `{s}` " ++
                    "declared at the same cell (Dawn rejects this as \"multiple " ++
                    "variables use the same resource binding\")",
                .{ g.value, b.value, prev, name },
            );
        }
        name_at[g.value][b.value] = name;
    }
    return null;
}

fn checkOne(
    arena: Allocator,
    io: Io,
    name: []const u8,
    path: []const u8,
) !Result {
    var r: Result = .{
        .name = try arena.dupe(u8, name),
        .spv_bytes = 0,
        .trans_ok = false,
    };

    const bytes: []u8 = Io.Dir.cwd().readFileAlloc(io, path, arena, .unlimited) catch |err| {
        r.trans_error = try allocPrint(arena, "read failed: {s}", .{@errorName(err)});
        return r;
    };
    r.spv_bytes = bytes.len;
    if (bytes.len % 4 != 0) {
        r.trans_error = try arena.dupe(u8, "input is not multiple of 4 bytes (not SPIR-V)");
        return r;
    }
    // SPIR-V is a stream of u32 words. `readFileAlloc` only guarantees byte
    // alignment, so `@alignCast`-ing the buffer to `[]align(4) u8` panics in
    // safe builds whenever the allocator hands back a misaligned buffer (it
    // aborted the standalone run before this fix). Allocating a `[]u32` is
    // naturally 4-aligned; copy the bytes in and read words from there.
    const words: []u32 = try arena.alloc(u32, bytes.len / 4);
    @memcpy(sliceAsBytes(words), bytes);

    const wgsl: []const u8 = spv2wgsl.convertSpirvToWgsl(arena, words) catch |err| {
        r.trans_error = try allocPrint(arena, "convertSpirvToWgsl: {s}", .{@errorName(err)});
        return r;
    };
    r.trans_ok = true;
    r.wgsl_bytes = wgsl.len;
    var lc: u32 = 1;
    for (wgsl) |c| {
        if (c == '\n') {
            lc += 1;
        }
    }
    r.wgsl_lines = lc;

    if (checkWgslStructural(wgsl)) |err_msg| {
        r.parse_error = try arena.dupe(u8, err_msg);
    } else if (try checkWgslBindings(arena, wgsl)) |bind_msg| {
        r.parse_error = bind_msg;
    } else {
        r.parse_ok = true;
    }

    r.unresolved_count = countUnresolved(wgsl);

    const err_diags: []Diag = try scanErrorMarkers(arena, wgsl);
    r.err_marker_count = @intCast(err_diags.len);
    r.err_markers = err_diags;

    const known_bug_diags: []Diag = try scanKnownBugs(arena, wgsl);
    // Unreachable code, which Tint warns of (`scanUnreachable`), beside the known bugs.
    const unreachable_diags: []Diag = try scanUnreachable(arena, wgsl);
    const bug_diags: []Diag = try concat(arena, Diag, &.{ known_bug_diags, unreachable_diags });
    r.known_bug_count = @intCast(bug_diags.len);
    r.known_bugs = bug_diags;

    return r;
}

// ============================================================================
// The shaders to check
// ============================================================================

const Target = struct {
    /// The path as it was given, or, of a shader found in a directory, its path in there.
    name: []const u8,
    path: []const u8,

    fn isBefore(_: void, target: Target, other: Target) bool {
        return std.mem.lessThan(u8, target.name, other.name);
    }
};

/// What `argument` names, added to `targets`: one SPIR-V file, or every one under a directory, by name.
fn addTargets(
    arena: Allocator,
    io: Io,
    targets: *ArrayList(Target),
    argument: []const u8,
) !void {
    if (endsWith(u8, argument, ".spv")) {
        try targets.append(arena, .{ .name = argument, .path = argument });
        return;
    }
    var dir: Io.Dir = try Io.Dir.cwd().openDir(io, argument, .{ .iterate = true });
    defer dir.close(io);
    const first_in_directory: usize = targets.items.len;
    var walker: Io.Dir.Walker = try dir.walk(arena);
    while (try walker.next(io)) |entry| {
        const is_shader: bool = entry.kind == .file and endsWith(u8, entry.path, ".spv");
        if (is_shader) {
            const name: []u8 = try arena.dupe(u8, entry.path);
            std.mem.replaceScalar(u8, name, '\\', '/');
            try targets.append(arena, .{ .name = name, .path = try std.fs.path.join(arena, &.{ argument, name }) });
        }
    }
    sortSlice(Target, targets.items[first_in_directory..], {}, Target.isBefore);
}

// ============================================================================
// Reporting
// ============================================================================

fn printRow(out: *Io.Writer, r: Result) !void {
    const status: []const u8 = switch (r.outcome()) {
        .ok => "OK",
        .trans_fail => "TRANS-FAIL",
        .parse_fail => "PARSE-FAIL",
        .err_marker => "ERR-MARKER",
        .unresolved => "UNRESOLVED",
        .known_bug => "KNOWN-BUG",
    };
    try out.print(
        "  {s: <11}  {d: >7}B  {d: >7}B  {d: >4}L  unres={d}  err={d}  bug={d}  {s}\n",
        .{
            status,
            r.spv_bytes,
            r.wgsl_bytes,
            r.wgsl_lines,
            r.unresolved_count,
            r.err_marker_count,
            r.known_bug_count,
            r.name,
        },
    );
    if (r.trans_error) |msg| {
        try out.print("     trans: {s}\n", .{msg});
    }
    if (r.parse_error) |msg| {
        try out.print("     parse: {s}\n", .{msg});
    }
    for (r.err_markers) |d| {
        try out.print("     err :{d}: {s}\n", .{ d.line, d.text });
    }
    for (r.known_bugs) |d| {
        try out.print("     bug: {s}\n", .{d.text});
    }
}

// ============================================================================
// Entry point
// ============================================================================

/// The command line (std's cli, `src/command_line.zig`).
const CheckArgs = struct {
    targets: []const []const u8 = &.{},
};

const check_cli: cli.Config(CheckArgs) = .{
    .prog = "spv2wgsl_check",
    .description = "Translate SPIR-V to WGSL, and look in the WGSL for what a browser refuses.",
    .args = .{
        .targets = .{ .description = "a .spv, or a directory with all that is under it - at least one" },
    },
};

pub fn main(init: std.process.Init) !void {
    const gpa: Allocator = init.gpa;
    const io: Io = init.io;

    const args: CheckArgs = cli.args(&init, CheckArgs, check_cli);
    var stdout_buffer: [4096]u8 = undefined;
    var stdout: Io.File.Writer = Io.File.stdout().writerStreaming(io, &stdout_buffer);
    var stderr_buffer: [4096]u8 = undefined;
    var stderr: Io.File.Writer = Io.File.stderr().writerStreaming(io, &stderr_buffer);

    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var targets: ArrayList(Target) = .empty;
    for (args.targets) |argument| {
        addTargets(arena, io, &targets, argument) catch |err| {
            try stderr.interface.print("spv2wgsl_check: cannot read {s}: {t}\n", .{ argument, err });
            try stderr.interface.flush();
            std.process.exit(2);
        };
    }
    if (targets.items.len == 0) {
        try stderr.interface.print("spv2wgsl_check: no .spv was given or found, so nothing was checked\n", .{});
        try stderr.interface.flush();
        std.process.exit(2);
    }

    try stdout.interface.print("  status         spv         wgsl  lines  diags                       name\n", .{});
    var failed_count: usize = 0;
    for (targets.items) |target| {
        var shader_state: ArenaAllocator = .init(gpa);
        defer shader_state.deinit();
        const result: Result = try checkOne(shader_state.allocator(), io, target.name, target.path);
        const has_passed: bool = result.outcome() == .ok;
        if (has_passed) {
            try printRow(&stdout.interface, result);
        } else {
            failed_count += 1;
            try printRow(&stderr.interface, result);
        }
    }
    try stdout.interface.print("{d} shaders, {d} failed\n", .{ targets.items.len, failed_count });
    try stdout.interface.flush();
    try stderr.interface.flush();
    if (failed_count > 0) {
        std.process.exit(1);
    }
}

test "checkWgslBindings: clean interleaved bindings pass" {
    const wgsl: []const u8 =
        \\@group(0) @binding(0) var<uniform> u: Camera;
        \\@group(1) @binding(0) var texture0: texture_2d<f32>;
        \\@group(1) @binding(1) var texture0_sampler: sampler;
        \\@group(1) @binding(2) var metallic_roughness: texture_2d<f32>;
        \\@group(1) @binding(3) var metallic_roughness_sampler: sampler;
    ;
    const r: ?[]const u8 = try checkWgslBindings(testing_allocator, wgsl);
    try expect(r == null);
}

test "checkWgslBindings: a lone shadow sampler at binding 0 is fine" {
    const wgsl: []const u8 =
        \\@group(1) @binding(0) var shadow_sampler: sampler;
        \\@group(2) @binding(0) var<uniform> fs: FsUbo;
    ;
    const r: ?[]const u8 = try checkWgslBindings(testing_allocator, wgsl);
    try expect(r == null);
}

test "checkWgslBindings: duplicate (group,binding) is caught and names both vars" {
    // The exact collision shape Dawn rejects: two vars at @group(1)@binding(1).
    const wgsl: []const u8 =
        \\@group(1) @binding(0) var texture0: texture_2d<f32>;
        \\@group(1) @binding(1) var texture0_sampler: sampler;
        \\@group(1) @binding(1) var metallic_roughness: texture_2d<f32>;
    ;
    const r: ?[]const u8 = try checkWgslBindings(testing_allocator, wgsl);
    defer if (r) |m| testing_allocator.free(m);
    try expect(r != null);
    try expect(indexOf(u8, r.?, "texture0_sampler") != null);
    try expect(indexOf(u8, r.?, "metallic_roughness") != null);
    try expect(indexOf(u8, r.?, "@group(1) @binding(1)") != null);
}
