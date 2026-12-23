//! asset_corpus - every baked file of an asset table, held to the corpus beside the table
//! (src/asset_pipeline.zig; src/notes/asset_pipeline_plan.md, 5.4).
//!
//!     asset_corpus <corpus> <row fields>...              check  (`zig build asset-corpus`, in `tripwires`)
//!     asset_corpus --refresh <corpus> <row fields>...    pin    (`zig build asset-corpus-refresh`)
//!
//! The build hands the tool every row of the table as a run of fields (`AssetPipeline.addCorpusRun`):
//! `row=<name> kind=<kind> store=<cache|tree> options=<text> input=<file>... baked=<file> [tree=<file>]`. For each row
//! the tool takes three MD5s - of the inputs' bytes, each preceded by its length; of the options' text; of the baked
//! file - and holds them to the row's line in the corpus:
//!
//!   * no line yet, or other inputs or options than the line's: a note - a refresh pins the new output;
//!   * the same inputs and options, and other bytes: a FAILURE - the baker changed what it makes;
//!   * a `tree` row whose file in the tree is not this build's bake: a FAILURE - the file is stale.
//!
//! After the rows, `named=<path>` for every path the table names, the table's own with them: each file in the table's
//! folder that none of them names is a FAILURE - a source read around the table, or one nothing reads (the plan's 3.3).
//! A README.md, a licence and the corpus need no row.
//!
//! `--refresh` writes the corpus from this build, and copies each `tree` row's bake over its file in the tree.
//!
//! Exit codes: 0 nothing failed, 1 something did, 2 a corpus line this tool does not write, or a row the build
//! described wrong.

const std = @import("std");
const cli = @import("cli");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const Io = std.Io;
const File = Io.File;
const Writer = Io.Writer;
const Md5 = std.crypto.hash.Md5;
const eql = std.mem.eql;
const startsWith = std.mem.startsWith;
const splitScalar = std.mem.splitScalar;
const indexOfScalar = std.mem.indexOfScalar;
const trimEnd = std.mem.trimEnd;
const TokenIterator = std.mem.TokenIterator;
const SplitIterator = std.mem.SplitIterator;
const StringHashMap = std.StringHashMap;
const expectError = std.testing.expectError;
const tokenizeScalar = std.mem.tokenizeScalar;
const bytesToHex = std.fmt.bytesToHex;
const parseInt = std.fmt.parseInt;
const sortSlice = std.mem.sort;
const lessThan = std.mem.lessThan;
const writeInt = std.mem.writeInt;
const testing_allocator = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const replaceScalar = std.mem.replaceScalar;
const allocPrint = std.fmt.allocPrint;
const eqlIgnoreCase = std.ascii.eqlIgnoreCase;
const findIgnoreCase = std.ascii.findIgnoreCase;
const dirname = std.fs.path.dirname;

/// The field that names a path of the table, apart from its rows.
const named_prefix: []const u8 = "named=";

/// A baked file's bytes are read whole; the largest any kind makes is far below this.
const max_file_bytes: usize = 1 << 30;

/// An MD5, as the corpus writes it: 32 lowercase hexadecimal digits.
const Digest = [32]u8;

/// One row as the build describes it.
const Row = struct {
    name: []const u8,
    kind: []const u8 = "",
    store: []const u8 = "",
    options: []const u8 = "",
    inputs: ArrayList([]const u8) = .empty,
    baked: []const u8 = "",
    /// The file in the tree a `tree` row's bake is kept in; null for a `cache` row.
    tree: ?[]const u8 = null,
};

/// What the corpus says of a row, or what this build makes of it: one line of the corpus.
const Pin = struct {
    name: []const u8,
    kind: []const u8,
    store: []const u8,
    inputs_md5: Digest,
    options_md5: Digest,
    baked_md5: Digest,
    baked_bytes: u64,
};

/// How a row's pin in the corpus compares with this build's.
const Verdict = enum {
    /// The corpus has no line for the row.
    new,
    /// The row's kind, store, inputs or options are not the line's: its output may differ, and a refresh pins it.
    remade,
    /// Everything the line pins, as pinned.
    held,
    /// The same inputs and options, other bytes: the baker now makes something else of them.
    drifted,
};

fn judge(pinned: ?Pin, now: Pin) Verdict {
    const pin: Pin = pinned orelse return .new;
    const same_kind_and_store: bool = eql(u8, pin.kind, now.kind) and eql(u8, pin.store, now.store);
    const same_inputs_and_options: bool = eql(u8, &pin.inputs_md5, &now.inputs_md5) and
        eql(u8, &pin.options_md5, &now.options_md5);
    if (!same_kind_and_store or !same_inputs_and_options) {
        return .remade;
    }
    const same_bytes: bool = eql(u8, &pin.baked_md5, &now.baked_md5) and pin.baked_bytes == now.baked_bytes;
    return if (same_bytes) .held else .drifted;
}

fn hexDigest(hash: *Md5) Digest {
    var digest: [Md5.digest_length]u8 = undefined;
    hash.final(&digest);
    return bytesToHex(digest, .lower);
}

fn md5Of(bytes: []const u8) Digest {
    var hash: Md5 = .init(.{});
    hash.update(bytes);
    return hexDigest(&hash);
}

/// The MD5 of several files' bytes, each preceded by its length - so moving bytes from one input to the next is not
/// the same inputs.
fn md5OfInputs(input_bytes: []const []const u8) Digest {
    var hash: Md5 = .init(.{});
    for (input_bytes) |bytes| {
        var length: [8]u8 = undefined;
        writeInt(u64, &length, bytes.len, .little);
        hash.update(&length);
        hash.update(bytes);
    }
    return hexDigest(&hash);
}

/// The rows the build described, from its fields; error.RowNotUnderstood names the field it stopped at in
/// `out_bad_field`.
fn parseRows(
    arena: Allocator,
    fields: []const [:0]const u8,
    out_bad_field: *[]const u8,
) ![]Row {
    var rows: ArrayList(Row) = .empty;
    for (fields) |field| {
        out_bad_field.* = field;
        const separator: usize = indexOfScalar(u8, field, '=') orelse return error.RowNotUnderstood;
        const key: []const u8 = field[0..separator];
        const value: []const u8 = field[separator + 1 ..];
        if (eql(u8, key, "row")) {
            try rows.append(arena, .{ .name = value });
            continue;
        }
        const has_row: bool = rows.items.len > 0;
        if (!has_row) {
            return error.RowNotUnderstood;
        }
        const row: *Row = &rows.items[rows.items.len - 1];
        if (eql(u8, key, "kind")) {
            row.kind = value;
        } else if (eql(u8, key, "store")) {
            row.store = value;
        } else if (eql(u8, key, "options")) {
            row.options = value;
        } else if (eql(u8, key, "input")) {
            try row.inputs.append(arena, value);
        } else if (eql(u8, key, "baked")) {
            row.baked = value;
        } else if (eql(u8, key, "tree")) {
            row.tree = value;
        } else {
            return error.RowNotUnderstood;
        }
    }
    for (rows.items) |row| {
        out_bad_field.* = row.name;
        const store_is_known: bool = eql(u8, row.store, "cache") or eql(u8, row.store, "tree");
        const tree_file_matches_store: bool = (row.tree != null) == eql(u8, row.store, "tree");
        const is_complete: bool = row.kind.len > 0 and row.baked.len > 0 and row.inputs.items.len > 0;
        if (!store_is_known or !tree_file_matches_store or !is_complete) {
            return error.RowNotUnderstood;
        }
    }
    return rows.items;
}

fn readWhole(arena: Allocator, io: Io, path: []const u8) ![]u8 {
    return Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(max_file_bytes));
}

/// This build's pin for `row`: its inputs, options and baked file, read and hashed.
fn pinOf(arena: Allocator, io: Io, row: Row) !Pin {
    const input_bytes: [][]const u8 = try arena.alloc([]const u8, row.inputs.items.len);
    for (row.inputs.items, input_bytes) |input_path, *bytes| {
        bytes.* = try readWhole(arena, io, input_path);
    }
    const baked: []const u8 = try readWhole(arena, io, row.baked);
    return .{
        .name = row.name,
        .kind = row.kind,
        .store = row.store,
        .inputs_md5 = md5OfInputs(input_bytes),
        .options_md5 = md5Of(row.options),
        .baked_md5 = md5Of(baked),
        .baked_bytes = baked.len,
    };
}

/// A digest from `<label>=<32 hexadecimal digits>`.
fn parseDigest(token: []const u8, label: []const u8) !Digest {
    const has_label: bool = startsWith(u8, token, label) and token.len == label.len + 32;
    if (!has_label) {
        return error.CorpusNotUnderstood;
    }
    var digest: Digest = undefined;
    @memcpy(&digest, token[label.len..]);
    return digest;
}

/// One line of the corpus: `<name> <kind> <store> inputs=<md5> options=<md5> baked=<md5> bytes=<count>`.
fn parsePin(line: []const u8) !Pin {
    var tokens: TokenIterator(u8, .scalar) = tokenizeScalar(u8, line, ' ');
    const name: []const u8 = tokens.next() orelse return error.CorpusNotUnderstood;
    const kind: []const u8 = tokens.next() orelse return error.CorpusNotUnderstood;
    const store: []const u8 = tokens.next() orelse return error.CorpusNotUnderstood;
    const inputs_md5: Digest = try parseDigest(tokens.next() orelse "", "inputs=");
    const options_md5: Digest = try parseDigest(tokens.next() orelse "", "options=");
    const baked_md5: Digest = try parseDigest(tokens.next() orelse "", "baked=");
    const bytes_token: []const u8 = tokens.next() orelse return error.CorpusNotUnderstood;
    const has_bytes_label: bool = startsWith(u8, bytes_token, "bytes=");
    if (!has_bytes_label or tokens.next() != null) {
        return error.CorpusNotUnderstood;
    }
    const baked_bytes: u64 = parseInt(u64, bytes_token["bytes=".len..], 10) catch return error.CorpusNotUnderstood;
    return .{
        .name = name,
        .kind = kind,
        .store = store,
        .inputs_md5 = inputs_md5,
        .options_md5 = options_md5,
        .baked_md5 = baked_md5,
        .baked_bytes = baked_bytes,
    };
}

fn printPin(out: *Writer, pin: Pin) !void {
    try out.print("{s} {s} {s} inputs={s} options={s} baked={s} bytes={d}\n", .{
        pin.name,
        pin.kind,
        pin.store,
        &pin.inputs_md5,
        &pin.options_md5,
        &pin.baked_md5,
        pin.baked_bytes,
    });
}

/// The corpus's lines, by name; error.CorpusNotUnderstood gives the line's number in `out_bad_line`.
fn parseCorpus(
    arena: Allocator,
    text: []const u8,
    out_bad_line: *usize,
) !StringHashMap(Pin) {
    var pins: StringHashMap(Pin) = .empty;
    var lines: SplitIterator(u8, .scalar) = splitScalar(u8, text, '\n');
    var line_number: usize = 0;
    while (lines.next()) |raw_line| {
        line_number += 1;
        const line: []const u8 = trimEnd(u8, raw_line, "\r");
        const is_comment_or_blank: bool = line.len == 0 or line[0] == '#';
        if (is_comment_or_blank) {
            continue;
        }
        out_bad_line.* = line_number;
        const pin: Pin = try parsePin(line);
        try pins.put(arena, pin.name, pin);
    }
    return pins;
}

const corpus_header: []const u8 =
    \\# The asset corpus (tools/asset_corpus.zig): every baked file of the asset table beside it - its kind, its store,
    \\# the MD5 of its inputs and of its options, and the MD5 and size of its bytes. `zig build asset-corpus-refresh`
    \\# writes this file and rebakes the `tree` files in place; `zig build asset-corpus` (in `tripwires`) holds every
    \\# baked file to it. Commit it with the change that moved it.
    \\
;

fn pinNameLessThan(context: void, left: Pin, right: Pin) bool {
    _ = context;
    return lessThan(u8, left.name, right.name);
}

/// The corpus's text for `pins`, sorted by name.
fn corpusText(arena: Allocator, pins: []Pin) ![]const u8 {
    sortSlice(Pin, pins, {}, pinNameLessThan);
    var text: Writer.Allocating = .init(arena);
    try text.writer.writeAll(corpus_header);
    for (pins) |pin| {
        try printPin(&text.writer, pin);
    }
    return text.written();
}

/// A file beside the sources that is no asset: a collection's README.md, a licence.
fn needsNoRow(basename: []const u8) bool {
    const is_readme: bool = eqlIgnoreCase(basename, "README.md");
    const is_licence: bool = findIgnoreCase(basename, "license") != null or findIgnoreCase(basename, "licence") != null;
    return is_readme or is_licence;
}

fn pathLessThan(context: void, left: []const u8, right: []const u8) bool {
    _ = context;
    return lessThan(u8, left, right);
}

/// The files under `folder`, in `root`, that no path of `named` names - with the corpus beside them aside, and what
/// `needsNoRow` lets be - as `<folder>/...` with `/` between the parts, sorted. Compared exactly: a file the table
/// names in another case is listed, so a row that only Windows can open shows on Windows too.
fn filesNoRowNames(
    arena: Allocator,
    io: Io,
    root: Io.Dir,
    folder: []const u8,
    corpus_path: []const u8,
    named: []const []const u8,
) ![]const []const u8 {
    var named_paths: StringHashMap(void) = .empty;
    for (named) |path| {
        try named_paths.put(arena, path, {});
    }
    try named_paths.put(arena, corpus_path, {});
    var dir: Io.Dir = try root.openDir(io, folder, .{ .iterate = true });
    defer dir.close(io);
    var walker: Io.Dir.Walker = try dir.walk(arena);
    defer walker.deinit(io);
    var unnamed: ArrayList([]const u8) = .empty;
    while (try walker.next(io)) |entry| {
        const is_file: bool = entry.kind == .file;
        if (!is_file or needsNoRow(entry.basename)) {
            continue;
        }
        const path: []u8 = try allocPrint(arena, "{s}/{s}", .{ folder, entry.path });
        // The walk joins a path's parts with the machine's separator; the table's paths have `/`.
        replaceScalar(u8, path, '\\', '/');
        const is_named: bool = named_paths.contains(path);
        if (!is_named) {
            try unnamed.append(arena, path);
        }
    }
    sortSlice([]const u8, unnamed.items, {}, pathLessThan);
    return unnamed.items;
}

/// Holds every row to the corpus, and the folder to the table: `unnamed`, the files beside it that no row names, has to
/// be empty. Returns the exit code.
fn checkCorpus(
    arena: Allocator,
    io: Io,
    corpus_path: []const u8,
    pinned: StringHashMap(Pin),
    rows: []const Row,
    unnamed: []const []const u8,
    out: *Writer,
) !u8 {
    var failures: usize = 0;
    var notes: usize = 0;
    for (rows) |row| {
        const now: Pin = try pinOf(arena, io, row);
        switch (judge(pinned.get(row.name), now)) {
            .held => {},
            .new => {
                notes += 1;
                try out.print("note: {s} is not in {s} yet - `zig build asset-corpus-refresh` pins it\n", .{
                    row.name,
                    corpus_path,
                });
            },
            .remade => {
                notes += 1;
                try out.print(
                    "note: {s}: its kind, store, inputs or options are not the ones pinned - " ++
                        "`zig build asset-corpus-refresh` pins its new output\n",
                    .{row.name},
                );
            },
            .drifted => {
                failures += 1;
                try out.print(
                    "FAIL {s}: the same inputs and options as pinned, and other bytes - its baker now makes " ++
                        "something else of them. If that was meant, `zig build asset-corpus-refresh` pins it.\n",
                    .{row.name},
                );
            },
        }
        const tree_path: []const u8 = row.tree orelse continue;
        const kept: ?[]u8 = readWhole(arena, io, tree_path) catch |err| switch (err) {
            error.FileNotFound => null,
            else => return err,
        };
        const tree_file_is_current: bool = if (kept) |bytes| eql(u8, &md5Of(bytes), &now.baked_md5) else false;
        if (!tree_file_is_current) {
            failures += 1;
            try out.print(
                "FAIL {s}: {s} is not this build's bake of it - stale, or missing. " ++
                    "`zig build asset-corpus-refresh` rebakes it in place.\n",
                .{ row.name, tree_path },
            );
        }
    }
    var row_names: StringHashMap(void) = .empty;
    for (rows) |row| {
        try row_names.put(arena, row.name, {});
    }
    var pinned_names: StringHashMap(Pin).KeyIterator = pinned.keyIterator();
    while (pinned_names.next()) |name| {
        const row_is_gone: bool = !row_names.contains(name.*);
        if (row_is_gone) {
            notes += 1;
            try out.print("note: {s} is pinned but has no row any more - a refresh drops it\n", .{name.*});
        }
    }
    for (unnamed) |path| {
        try out.print("FAIL {s}: no row of the asset table names it - give it one, or delete it\n", .{path});
    }
    if (failures > 0) {
        try out.print("FAIL asset corpus: {d} of {d} baked files not as {s} holds them\n", .{
            failures,
            rows.len,
            corpus_path,
        });
    }
    if (unnamed.len > 0) {
        try out.print("FAIL asset corpus: {d} files beside the table that no row names\n", .{unnamed.len});
    }
    if (failures > 0 or unnamed.len > 0) {
        return 1;
    }
    try out.print("ok asset corpus: {d} baked files held to {s}, {d} notes\n", .{ rows.len, corpus_path, notes });
    return 0;
}

/// Pins this build's baked files in the corpus, and copies each `tree` row's bake into the tree; returns the exit
/// code.
fn refreshCorpus(
    arena: Allocator,
    io: Io,
    corpus_path: []const u8,
    rows: []const Row,
    out: *Writer,
) !u8 {
    const pins: []Pin = try arena.alloc(Pin, rows.len);
    for (rows, pins) |row, *pin| {
        pin.* = try pinOf(arena, io, row);
        const tree_path: []const u8 = row.tree orelse continue;
        const baked: []const u8 = try readWhole(arena, io, row.baked);
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = tree_path, .data = baked });
        try out.print("asset corpus: {s} rebaked into {s}\n", .{ row.name, tree_path });
    }
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = corpus_path, .data = try corpusText(arena, pins) });
    try out.print("asset corpus: {d} baked files pinned in {s}\n", .{ rows.len, corpus_path });
    return 0;
}

const CorpusArgs = struct {
    @"--refresh": bool = false,
    corpus: []const u8,
    fields: []const [:0]const u8 = &.{},
};

const corpus_cli: cli.Config(CorpusArgs) = .{
    .prog = "asset_corpus",
    .description = "Holds every baked file of an asset table to the corpus beside it, or pins this build's there.",
    .args = .{
        .@"--refresh" = .{ .description = "pin this build's baked files in the corpus instead of checking them" },
        .corpus = .{ .description = "the corpus, beside the table: assets/asset_corpus.txt" },
        .fields = .{
            .description = "every row: row=<name> kind= store= options= input=... baked= [tree=]; and named=<path> " ++
                "for each path the table names",
        },
    },
};

fn runCorpus(arena: Allocator, io: Io, args: CorpusArgs, out: *Writer) !u8 {
    var row_fields: ArrayList([:0]const u8) = .empty;
    var named: ArrayList([]const u8) = .empty;
    for (args.fields) |field| {
        const names_a_path: bool = startsWith(u8, field, named_prefix);
        if (names_a_path) {
            try named.append(arena, field[named_prefix.len..]);
        } else {
            try row_fields.append(arena, field);
        }
    }
    var bad_field: []const u8 = "";
    const rows: []Row = parseRows(arena, row_fields.items, &bad_field) catch |err| switch (err) {
        error.RowNotUnderstood => {
            try out.print("FAIL asset corpus: the build described a row wrong, at '{s}'\n", .{bad_field});
            return 2;
        },
        else => return err,
    };
    if (args.@"--refresh") {
        return refreshCorpus(arena, io, args.corpus, rows, out);
    }
    const corpus_text: []const u8 = readWhole(arena, io, args.corpus) catch |err| switch (err) {
        error.FileNotFound => "",
        else => return err,
    };
    var bad_line: usize = 0;
    const pinned: StringHashMap(Pin) = parseCorpus(arena, corpus_text, &bad_line) catch |err| switch (err) {
        error.CorpusNotUnderstood => {
            try out.print(
                "FAIL {s}:{d}: not a line this tool writes. Restore the file from git, or delete it and run " ++
                    "`zig build asset-corpus-refresh`.\n",
                .{ args.corpus, bad_line },
            );
            return 2;
        },
        else => return err,
    };
    const folder: []const u8 = dirname(args.corpus) orelse ".";
    const unnamed: []const []const u8 = try filesNoRowNames(arena, io, Io.Dir.cwd(), folder, args.corpus, named.items);
    return checkCorpus(arena, io, args.corpus, pinned, rows, unnamed, out);
}

pub fn main(init: std.process.Init) !u8 {
    var arena_state: ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const io: Io = init.io;
    const args: CorpusArgs = cli.args(&init, CorpusArgs, corpus_cli);

    var stdout_buf: [4096]u8 = undefined;
    var stdout_writer: File.Writer = File.stdout().writerStreaming(io, &stdout_buf);
    const out: *Writer = &stdout_writer.interface;
    const exit_code: u8 = try runCorpus(arena, io, args, out);
    try out.flush();
    return exit_code;
}

// ============================================================================
// Tests
// ============================================================================

fn testPin(inputs: u8, options: u8, baked: u8, bytes: u64) Pin {
    return .{
        .name = "helmet_proxy",
        .kind = "proxy_mesh",
        .store = "cache",
        .inputs_md5 = @splat(inputs),
        .options_md5 = @splat(options),
        .baked_md5 = @splat(baked),
        .baked_bytes = bytes,
    };
}

test "judge: new, remade, held and drifted, each from the one difference that makes it" {
    const now: Pin = testPin('a', 'b', 'c', 10);
    try expectEqual(Verdict.new, judge(null, now));
    try expectEqual(Verdict.held, judge(testPin('a', 'b', 'c', 10), now));
    try expectEqual(Verdict.remade, judge(testPin('x', 'b', 'c', 10), now));
    try expectEqual(Verdict.remade, judge(testPin('a', 'x', 'c', 10), now));
    try expectEqual(Verdict.drifted, judge(testPin('a', 'b', 'x', 10), now));
    try expectEqual(Verdict.drifted, judge(testPin('a', 'b', 'c', 11), now));
    var other_store: Pin = testPin('a', 'b', 'c', 10);
    other_store.store = "tree";
    try expectEqual(Verdict.remade, judge(other_store, now));
}

test "md5OfInputs: bytes moved from one input to the next are other inputs" {
    const together: Digest = md5OfInputs(&.{ "ab", "c" });
    const moved: Digest = md5OfInputs(&.{ "a", "bc" });
    try expect(!eql(u8, &together, &moved));
    try expect(eql(u8, &together, &md5OfInputs(&.{ "ab", "c" })));
}

test "a corpus written by corpusText reads back pin for pin, and a line it does not write is refused" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var pins = [_]Pin{ testPin('1', '2', '3', 952), testPin('4', '5', '6', 7) };
    pins[1].name = "bunny_proxy";
    const text: []const u8 = try corpusText(arena, &pins);
    var bad_line: usize = 0;
    const read: StringHashMap(Pin) = try parseCorpus(arena, text, &bad_line);
    try expectEqual(@as(u32, 2), read.count());
    const helmet: Pin = read.get("helmet_proxy").?;
    try expectEqualStrings("proxy_mesh", helmet.kind);
    try expectEqual(@as(u64, 952), helmet.baked_bytes);
    try expect(eql(u8, &helmet.baked_md5, &testPin('1', '2', '3', 952).baked_md5));
    try expectError(
        error.CorpusNotUnderstood,
        parseCorpus(arena, "helmet_proxy proxy_mesh cache inputs=00\n", &bad_line),
    );
    try expectEqual(@as(usize, 1), bad_line);
}

test "parseRows: fields gather into rows, and a field before any row or a row missing its parts is refused" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var bad_field: []const u8 = "";
    const fields = [_][:0]const u8{
        "row=helmet_proxy", "kind=proxy_mesh", "store=cache", "options=grid=16 texture_edge=64",
        "input=a.glb",      "baked=b.zig",     "row=readme",  "kind=file",
        "store=cache",      "options=",        "input=r.md",  "baked=r.md",
    };
    const rows: []Row = try parseRows(arena, &fields, &bad_field);
    try expectEqual(@as(usize, 2), rows.len);
    try expectEqualStrings("grid=16 texture_edge=64", rows[0].options);
    try expectEqualStrings("a.glb", rows[0].inputs.items[0]);
    try expectEqualStrings("", rows[1].options);
    const orphan = [_][:0]const u8{"kind=file"};
    try expectError(error.RowNotUnderstood, parseRows(arena, &orphan, &bad_field));
    const tree_without_file = [_][:0]const u8{ "row=clip", "kind=clip", "store=tree", "input=a", "baked=b" };
    try expectError(error.RowNotUnderstood, parseRows(arena, &tree_without_file, &bad_field));
}

test "needsNoRow: a README.md and a licence, in any case, and nothing else" {
    try expect(needsNoRow("README.md"));
    try expect(needsNoRow("readme.md"));
    try expect(needsNoRow("AtkinsonHyperlegibleMono-LICENSE.txt"));
    try expect(needsNoRow("licence.txt"));
    try expect(!needsNoRow("README.txt"));
    try expect(!needsNoRow("dance1_subject2.bvh"));
    try expect(!needsNoRow("asset_corpus.txt"));
}

test "filesNoRowNames: what the table names, a README, a licence and the corpus are let be; the rest is listed" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const io: Io = std.testing.io;
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "assets/mocap");
    const files = [_][]const u8{
        "assets/assets.zon",       "assets/asset_corpus.txt", "assets/mocap/README.md", "assets/mocap/dance.bvh",
        "assets/Font-LICENSE.txt", "assets/stray.ogg",        "assets/mocap/Walk.bvh",
    };
    for (files) |path| {
        try tmp.dir.writeFile(io, .{ .sub_path = path, .data = "x" });
    }
    // `walk.bvh` is named in another case than the file's: listed, as Linux would refuse to open it.
    const named = [_][]const u8{ "assets/assets.zon", "assets/mocap/dance.bvh", "assets/mocap/walk.bvh" };
    const unnamed: []const []const u8 =
        try filesNoRowNames(arena, io, tmp.dir, "assets", "assets/asset_corpus.txt", &named);
    try expectEqual(@as(usize, 2), unnamed.len);
    try expectEqualStrings("assets/mocap/Walk.bvh", unnamed[0]);
    try expectEqualStrings("assets/stray.ogg", unnamed[1]);
}

test "checkCorpus: a file no row names fails the check, and is named" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const io: Io = std.testing.io;
    const nothing_pinned: StringHashMap(Pin) = .empty;
    var report: Writer.Allocating = .init(arena);
    const corpus: []const u8 = "assets/asset_corpus.txt";
    const clean: u8 = try checkCorpus(arena, io, corpus, nothing_pinned, &.{}, &.{}, &report.writer);
    try expectEqual(@as(u8, 0), clean);
    const unnamed = [_][]const u8{"assets/stray.ogg"};
    const with_a_stray: u8 = try checkCorpus(arena, io, corpus, nothing_pinned, &.{}, &unnamed, &report.writer);
    try expectEqual(@as(u8, 1), with_a_stray);
    try expect(findIgnoreCase(report.written(), "FAIL assets/stray.ogg") != null);
}
