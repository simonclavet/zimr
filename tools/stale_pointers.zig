//! stale_pointers - finds a pointer into a list or a map that is used after a call which may change the list. The
//! linter's rule `stale-pointer` is this file.
//!
//! A list gives its memory back when it grows, and moves its items when one is taken out. A pointer into it ends there,
//! and Zig compiles the program that goes on using it:
//!
//!     const target: *Enemy = &self.enemies.items[index];
//!     try self.throwSparks(target.place); // three functions further down, this appends to `self.enemies`
//!     target.health -= 10; // written to where the enemy was
//!
//! Rust refuses such a program. A debug build of zimr stops at its third line (`src/checked_heap.zig`), but only in a
//! run in which the list did grow just there. This pass finds it by reading, and it reads all files of a run at once:
//! the pointer and the change are seldom in one function, and often not in one file.
//!
//! HOW IT WORKS, in the order of `Program.analyze`
//!   1. `Reader`   ties each name in a function to the variable it means, and notes the calls and assignments.
//!   2. `typeOf`   says what type an expression has, as far as declarations and written types tell it. The compiler is
//!                 not asked: code for every platform is read, also what this machine never builds.
//!   3. `placeOf`  says which list an expression means: the way to it from the function's own names
//!                 (`self.world.enemies`), and its kind, the struct and the field that hold it (`World.enemies`),
//!                 for where the way is not known.
//!   4. `heldBy`   says which lists a value points into: `&list.items[i]`, `map.getPtr(key)`, a slice, an iterator, or
//!                 what a function returned that hands out one of these.
//!   5. `Change`   is a list that a call of a function may change: the ones the function changes itself, and those that
//!                 the functions it calls change, also the ones it calls through a pointer.
//!   6. `Walk`     goes through each function once more, in the order in which it runs: branches, loops, defers. A
//!                 change ends the pointers into that list, a new value renews a pointer, and the use of an ended one
//!                 is a finding.
//!
//! WHAT IT TAKES FOR GRANTED
//!   - Two parameters of one type are two objects, as Rust demands: `fn takeOver(self: *Store, from: *Store) void`.
//!   - A list that was locked (`lockPointers`) does not change before `unlockPointers`: a debug build sees to it.
//!   - What it cannot tell, it lets pass: the type of an `anytype` parameter, a list behind a `*ArrayList` in a field.
//!     It does not know std's `MultiArrayList`, which nobody here uses, nor lists that are built on `alloc` and `free`.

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
const expectEqualStrings = std.testing.expectEqualStrings;
const Index = Ast.Node.Index;
const indexOf = std.mem.indexOf;
const indexOfScalar = std.mem.indexOfScalar;
const Io = std.Io;
const Oom = Allocator.Error;
const splitScalar = std.mem.splitScalar;
const startsWith = std.mem.startsWith;
const StringHashMap = std.StringHashMap;
const testing_allocator = std.testing.allocator;

/// One file to read, with its text.
pub const Source = struct {
    path: []const u8,
    text: [:0]const u8,
    /// Whether findings are wanted in it. The others are read for what their functions change.
    is_checked: bool = true,
    /// The lines, from 1, whose calls and assignments a person has marked as right: they end no pointer.
    lines_let_pass: []const u32 = &.{},
};

/// A pointer that is used after the call at this place may have ended it.
pub const Finding = struct {
    /// Borrowed from the `Source`.
    path: []const u8,
    /// Where the call stands, both from 1.
    line: u32,
    column: u32,
    /// Owned: freed by whoever holds the list of findings.
    message: []u8,
};

// ---- What std's lists and maps do to the pointers into them ----

const How = enum {
    /// It may get new memory, and its items move there.
    grows,
    /// Items go away or change places.
    loses,
};

/// What a method of a list or a map does.
const Method = struct {
    change: ?How = null,
    /// Its result points into the list.
    gives_pointer: bool = false,
};

/// The methods of std's `ArrayList` and hash maps by the words their names start with, the longer ones first. Those
/// that are not here leave the pointers alone. A test goes through std's own list of methods.
const method_starts = [_]struct { words: []const u8, method: Method }{
    .{ .words = "addManyAt", .method = .{ .change = .loses, .gives_pointer = true } },
    .{ .words = "addMany", .method = .{ .change = .grows, .gives_pointer = true } },
    .{ .words = "addOne", .method = .{ .change = .grows, .gives_pointer = true } },
    .{ .words = "allocatedSlice", .method = .{ .gives_pointer = true } },
    .{ .words = "append", .method = .{ .change = .grows } },
    .{ .words = "clear", .method = .{ .change = .loses } },
    .{ .words = "deinit", .method = .{ .change = .loses } },
    .{ .words = "ensure", .method = .{ .change = .grows } },
    .{ .words = "fetchPut", .method = .{ .change = .grows } },
    .{ .words = "fetch", .method = .{ .change = .loses } },
    .{ .words = "getEntry", .method = .{ .gives_pointer = true } },
    .{ .words = "getKeyPtr", .method = .{ .gives_pointer = true } },
    .{ .words = "getLastPtr", .method = .{ .gives_pointer = true } },
    .{ .words = "getOrPut", .method = .{ .change = .grows, .gives_pointer = true } },
    .{ .words = "getPtr", .method = .{ .gives_pointer = true } },
    .{ .words = "insert", .method = .{ .change = .loses } },
    .{ .words = "items", .method = .{ .gives_pointer = true } },
    .{ .words = "iterator", .method = .{ .gives_pointer = true } },
    .{ .words = "keyIterator", .method = .{ .gives_pointer = true } },
    .{ .words = "keys", .method = .{ .gives_pointer = true } },
    .{ .words = "lastPtr", .method = .{ .gives_pointer = true } },
    .{ .words = "move", .method = .{ .change = .loses } },
    .{ .words = "orderedRemove", .method = .{ .change = .loses } },
    .{ .words = "pop", .method = .{ .change = .loses } },
    .{ .words = "print", .method = .{ .change = .grows } },
    .{ .words = "put", .method = .{ .change = .grows } },
    .{ .words = "reIndex", .method = .{ .change = .grows } },
    .{ .words = "rehash", .method = .{ .change = .grows } },
    .{ .words = "reinit", .method = .{ .change = .loses } },
    .{ .words = "remove", .method = .{ .change = .loses } },
    .{ .words = "replaceRange", .method = .{ .change = .loses } },
    .{ .words = "resize", .method = .{ .change = .loses } },
    .{ .words = "setCapacity", .method = .{ .change = .grows } },
    .{ .words = "shrink", .method = .{ .change = .loses } },
    .{ .words = "slice", .method = .{ .gives_pointer = true } },
    .{ .words = "sort", .method = .{ .change = .loses } },
    .{ .words = "swapRemove", .method = .{ .change = .loses } },
    .{ .words = "toManaged", .method = .{ .change = .loses } },
    .{ .words = "toOwnedSlice", .method = .{ .change = .loses } },
    .{ .words = "unusedCapacitySlice", .method = .{ .gives_pointer = true } },
    .{ .words = "valueIterator", .method = .{ .gives_pointer = true } },
    .{ .words = "values", .method = .{ .gives_pointer = true } },
};

/// What `name`, a method of a list or a map, does to the pointers into it. One that is told to stay within the memory
/// there is (`appendAssumeCapacity`, `appendBounded`) does not make the list grow.
fn methodNamed(name: []const u8) Method {
    for (method_starts) |start| {
        if (!startsWith(u8, name, start.words)) {
            continue;
        }
        var method: Method = start.method;
        const stays: bool = indexOf(u8, name, "AssumeCapacity") != null or indexOf(u8, name, "Bounded") != null;
        if (method.change == .grows and stays) {
            method.change = null;
        }
        return method;
    }
    return .{};
}

// ---- Numbers that stand for things ----

/// A type in `Program.types`.
const TypeId = enum(u32) {
    /// Nobody has asked yet: what a file's `types` start as.
    unasked,
    /// It cannot be told.
    unknown,
    /// A number, a bool, an error: nothing in it to follow.
    plain,
    /// `type` itself.
    of_types,
    _,
};

/// A variable in `Program.variables`.
const VariableId = enum(u32) { none = 0xffff_ffff, _ };

/// A path in `Program.paths`.
const PathId = enum(u32) { unknown, _ };

// ---- Lists, and what points into them ----

/// Which list or object an expression means.
const Place = struct {
    /// Which one as far as types tell: the struct and field that hold it.
    kind: PathId = .unknown,
    /// The way to it from the names of the function; unknown where it can't be told.
    path: PathId = .unknown,

    const nowhere: Place = .{};
};

/// What a value points into: a list, or whatever a parameter of the function points into.
const Held = struct {
    into: union(enum) { list: Place, by_parameter: u32 },
    /// When the value is a struct, the field in which it keeps the pointer: its name's place in `Program.names`.
    field: ?u32 = null,
};

// ---- What a program is made of ----

/// A call of one known function.
const Call = struct {
    caller: *Function, // lint:off decl-order: a function has calls, and a call has two functions
    node: Index,
    callee: *Function,
    /// What is handed in, the object of a method first.
    arguments: []const Index,
    /// The same as objects, worked out when they are first needed.
    places: ?[]const Place = null,
    /// How many of the callee's changes have been passed on to the caller.
    passed_on: u32 = 0,
};

/// A list that a call of the function may change.
const Change = struct {
    list: Place,
    how: How,
    /// The call or assignment in the function that does it.
    node: Index,
    /// The function called there and which of its changes it is. Null when it happens right there.
    by: ?struct { function: *Function, change: u32 },
};

/// A list that a pointer points into.
const Pointed = struct {
    list: Place,
    /// The call that hands in the pointer, when it is a parameter.
    from: ?*const Call = null,
};

const Parameter = struct {
    /// Null for `anytype`.
    type_node: ?Index,
    variable: VariableId = .none,
    /// The lists that callers hand in a pointer into, by the function's own names.
    handed: ArrayList(Pointed) = .empty,
};

const Function = struct {
    name: []const u8,
    /// The declaration, or the test.
    node: Index,
    body: Index,
    container: *Container, // lint:off decl-order: a container has functions, and a function stands in one
    parameters: []Parameter = &.{},
    return_type: ?Index = null,
    /// Its variables stand between these two in `Program.variables`, with those of functions in a struct of its own.
    first_variable: u32 = 0,
    variables_end: u32 = 0,
    calls: ArrayList(Index) = .empty,
    assignments: ArrayList(Index) = .empty,
    returned: ArrayList(Index) = .empty,
    /// The calls in it of functions that are known, and the calls of it.
    known_calls: ArrayList(*Call) = .empty,
    callers: ArrayList(*Call) = .empty,
    /// The changes that it makes itself, to lists of its own too.
    own_changes: ArrayList(Change) = .empty,
    /// What a call of it may change, as far as its callers can see it.
    changes: ArrayList(Change) = .empty,
    returned_type: TypeId = .unasked,
    returned_held: ?[]const Held = null,
    returned_place: ?Place = null,
    is_queued: bool = false,
    /// Whether an expression in it may point into a list, beside its variables.
    looks_into_lists: bool = false,
};

const Member = union(enum) {
    /// Its type's node, null for an enum's or an untyped union's.
    field: ?Index,
    function: *Function,
    container: *Container,
    constant: Index,
};

/// A struct, a union, an enum, or a file.
const Container = struct {
    name: []const u8,
    file: *File, // lint:off decl-order: a file is a container, with others in it
    outer: ?*Container,
    members: StringHashMap(Member) = .empty,
    /// Made by a function that returns a type. Its fields say nothing about which list it is: every `Pool(T)` has the
    /// same ones.
    is_generic: bool = false,
};

const File = struct {
    source: Source,
    /// Null when there was no memory for it.
    parsed: ?Ast = null,
    ast: *const Ast = undefined,
    top: *Container = undefined,
    /// The type of each node's value, `unasked` until somebody wants to know.
    types: []TypeId = &.{},
    /// For each identifier in a function, the variable it means.
    variables: []VariableId = &.{},
    containers: AutoHashMap(Index, *Container) = .empty,
    functions: AutoHashMap(Index, *Function) = .empty,
};

const Variable = struct {
    name: []const u8 = "",
    /// Where it is declared: the declaration, the loop, the `if`, the prong. For a parameter, its type.
    node: Index,
    /// What its value comes from: the initial value, what the loop goes over, what the `if` or `switch` looks at.
    from: ?Index = null,
    /// The struct whose names are in sight there.
    container: *Container,
    how: enum {
        parameter,
        constant,
        changing,
        loop_item,
        loop_pointer,
        payload,
        payload_pointer,
        prong,
        prong_pointer,
        other,
    },
    /// Which parameter it is.
    position: u32 = 0,
    type: TypeId = .unasked,
    /// What is assigned to it after it was declared.
    assigned: ArrayList(Index) = .empty,
    /// The assignments to a field of it, or to something that a pointer in it leads to.
    assigned_to_fields: ArrayList(Index) = .empty,
    /// Its address was put into a struct or a variable: something else may lead to it.
    is_shared: bool = false,
    place: ?Place = null,
    held: ?[]const Held = null,
};

/// What a name means, and the container that declares it.
const Declared = struct { owner: *Container, member: Member };

/// A call of a function that is known by its name, with what is handed in: the object of a method first.
const Called = struct { function: *Function, arguments: []const Index };

// ---- The types that the pass tells apart ----

const KeyValue = struct { key: TypeId, value: TypeId };

/// A name of std that makes a list or a map, or leads to one.
const StdName = enum { namespace, map_namespace, list, map, string_map };

const Type = union(enum) {
    unasked,
    unknown,
    plain,
    of_types,
    container: *Container,
    function: *Function,
    /// An `ArrayList` of these.
    list: TypeId,
    map: KeyValue,
    /// What `getOrPut` gives, and a map's iterator: two pointers into the map.
    entry: KeyValue,
    iterator: KeyValue,
    /// A `keyIterator` or `valueIterator`, by what its pointers point at.
    item_iterator: TypeId,
    pointer: TypeId,
    slice: TypeId,
    array: TypeId,
    optional: TypeId,
    /// The expression is a type: this one.
    named: TypeId,
    std_name: StdName,
};

// ---- The way to a list ----

/// The last step of a path, and the path before it.
const Step = union(enum) {
    unknown,
    /// What a parameter of the function is, or points at.
    parameter: u32,
    /// A variable of the function that holds the thing itself.
    variable: VariableId,
    /// A variable of a file or a struct.
    global: struct { container: *Container, declaration: Index },
    /// Whichever object of that struct: where a path starts that only says of what kind a list is.
    any: *Container,
    field: struct { of: PathId, name: u32 },
    /// One of the things in a list, a map or an array. Which one is not told.
    item: PathId,
    /// What a pointer that is kept there points at.
    behind: PathId,
    /// A pointer without a type (`*anyopaque`) that is cast to one with `T` in it, by what `T` is: a store with one map
    /// for each type of its values.
    cast: struct { of: PathId, to: PathId },
};

const Path = struct {
    step: Step,
    /// How many steps it has. One that gets too long is given up (`longest_path`): a function that calls itself would
    /// make it longer in every round.
    length: u8,
    /// Its first step.
    root: PathId,
    /// Its part up to the last pointer it goes through, or its first step: the rest lies in one piece of memory.
    head: PathId,
    /// Whether it has a parameter or a variable of one function in it, and means nothing in another.
    is_local: bool = true,
};

const longest_path: u8 = 8;

// ---- Questions about a node ----

/// Whether `node` is just this name.
fn isNamed(ast: *const Ast, node: ?Index, name: []const u8) bool {
    const named: Index = node orelse return false;
    return ast.nodeTag(named) == .identifier and eql(u8, ast.tokenSlice(ast.nodeMainToken(named)), name);
}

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

fn isBlock(tag: Ast.Node.Tag) bool {
    return switch (tag) {
        .block_two, .block_two_semicolon, .block, .block_semicolon => true,
        else => false,
    };
}

/// The label before a block: `found: { ... }`.
fn labelOf(ast: *const Ast, block: Index) ?[]const u8 {
    const brace: u32 = ast.nodeMainToken(block);
    const has_label: bool = brace >= 2 and ast.tokenTag(brace - 1) == .colon and ast.tokenTag(brace - 2) == .identifier;
    return if (has_label) ast.tokenSlice(brace - 2) else null;
}

/// Whether `node` gives no value, for it leaves or stops the program.
fn leaves(ast: *const Ast, node: Index) bool {
    const tag: Ast.Node.Tag = ast.nodeTag(node);
    if (isBlock(tag)) {
        var buffer: [2]Index = undefined;
        const statements: []const Index = ast.blockStatements(&buffer, node).?;
        const is_plain: bool = statements.len > 0 and labelOf(ast, node) == null;
        return is_plain and leaves(ast, statements[statements.len - 1]);
    }
    return switch (tag) {
        .@"return", .@"break", .@"continue", .unreachable_literal => true,
        .builtin_call_two, .builtin_call_two_comma => eql(u8, ast.tokenSlice(ast.nodeMainToken(node)), "@panic"),
        else => false,
    };
}

/// What `@ptrCast` and its like are asked to cast. Null for any other builtin.
fn castOf(ast: *const Ast, node: Index) ?Index {
    const casts = [_][]const u8{ "@ptrCast", "@alignCast", "@constCast", "@volatileCast", "@as" };
    const name: []const u8 = ast.tokenSlice(ast.nodeMainToken(node));
    for (casts) |cast| {
        if (eql(u8, name, cast)) {
            var buffer: [2]Index = undefined;
            const arguments: []const Index = ast.builtinCallParams(&buffer, node).?;
            return if (arguments.len > 0) arguments[arguments.len - 1] else null;
        }
    }
    return null;
}

/// Whether `node` is `null`, `undefined` or an error: a value that points nowhere.
fn isNullOrError(ast: *const Ast, node: Index) bool {
    return ast.nodeTag(node) == .error_value or isNamed(ast, node, "null") or isNamed(ast, node, "undefined");
}

/// `node` without the fields after its first name: `world` for `world.player.place`.
fn fieldless(ast: *const Ast, node: Index) Index {
    var object: Index = node;
    while (ast.nodeTag(object) == .field_access) {
        object = ast.nodeData(object).node_and_token[0];
    }
    return object;
}

/// The list before `.items`.
fn listOfItems(ast: *const Ast, node: Index) ?Index {
    if (ast.nodeTag(node) != .field_access) {
        return null;
    }
    const object: Index, const name_token: u32 = ast.nodeData(node).node_and_token;
    return if (eql(u8, ast.tokenSlice(name_token), "items")) object else null;
}

/// Gathers the values that a `break` gives to the block called `label`.
fn collectBreaks(
    arena: Allocator,
    ast: *const Ast,
    node: Index,
    label: []const u8,
    values: *ArrayList(Index),
) Oom!void {
    const tag: Ast.Node.Tag = ast.nodeTag(node);
    if (isContainerTag(tag)) {
        return;
    }
    if (tag == .@"break") {
        const label_token: Ast.OptionalTokenIndex, const value: Ast.Node.OptionalIndex =
            ast.nodeData(node).opt_token_and_opt_node;
        if (label_token.unwrap()) |token| {
            if (value.unwrap() != null and eql(u8, ast.tokenSlice(token), label)) {
                try values.append(arena, value.unwrap().?);
            }
        }
    }
    var buffer: ChildBuffer = .{};
    var children: ChildIterator = allChildren(ast, node, &buffer);
    while (children.next()) |child| {
        try collectBreaks(arena, ast, child, label, values);
    }
}

fn lineOf(ast: *const Ast, node: Index) u32 {
    return @intCast(ast.tokenLocation(0, ast.firstToken(node)).line + 1);
}

/// The source of `node` on one line, cut where it gets long.
fn textOf(arena: Allocator, ast: *const Ast, node: Index) Oom![]const u8 {
    const longest: usize = 72;
    var text: ArrayList(u8) = .empty;
    var words = std.mem.tokenizeAny(u8, ast.getNodeSource(node), " \t\r\n");
    while (words.next()) |word| {
        if (text.items.len > 0) {
            try text.append(arena, ' ');
        }
        try text.appendSlice(arena, word);
        if (text.items.len > longest) {
            text.shrinkRetainingCapacity(longest - 3);
            try text.appendSlice(arena, "...");
            break;
        }
    }
    return text.items;
}

/// Goes through a file once and ties its names to variables.
const Reader = struct {
    program: *Program, // lint:off decl-order: the program runs the reader, which adds to the program
    file: *File,
    ast: *const Ast,
    container: *Container,
    function: ?*Function = null,
    /// The variables in sight, the innermost last. A struct within a function sees the function's.
    in_sight: ArrayList(VariableId) = .empty,
    /// The constant that is being declared: the name of a struct in its value.
    declaring: []const u8 = "struct",

    fn declare(r: *Reader, name_token: u32, variable: Variable) Oom!VariableId {
        const p: *Program = r.program;
        const id: VariableId = @fromBackingInt(@intCast(p.variables.items.len));
        try p.variables.append(p.arena, variable);
        p.variables.items[p.variables.items.len - 1].name = r.ast.tokenSlice(name_token);
        try r.in_sight.append(p.arena, id);
        return id;
    }

    /// Declares the name after the `|` of an `if` or a `while`, with or without a `*` before it.
    fn declarePayload(
        r: *Reader,
        payload_token: ?u32,
        node: Index,
        condition: Index,
    ) Oom!void {
        const first: u32 = payload_token orelse return;
        const is_pointer: bool = r.ast.tokenTag(first) == .asterisk;
        _ = try r.declare(first + @intFromBool(is_pointer), .{
            .node = node,
            .from = condition,
            .container = r.container,
            .how = if (is_pointer) .payload_pointer else .payload,
        });
    }

    /// Declares a name whose value is of no interest: an error, a prong's tag.
    fn declareOther(r: *Reader, name_token: u32, node: Index) Oom!void {
        _ = try r.declare(name_token, .{ .node = node, .container = r.container, .how = .other });
    }

    fn find(r: *const Reader, name: []const u8) VariableId {
        var i: usize = r.in_sight.items.len;
        while (i > 0) {
            i -= 1;
            const id: VariableId = r.in_sight.items[i];
            if (eql(u8, r.program.variableAt(id).name, name)) {
                return id;
            }
        }
        return .none;
    }

    fn readAll(r: *Reader, nodes: []const Index) Oom!void {
        for (nodes) |node| {
            try r.read(node);
        }
    }

    fn readOptional(r: *Reader, node: Ast.Node.OptionalIndex) Oom!void {
        try r.read(node.unwrap() orelse return);
    }

    fn readChildren(r: *Reader, node: Index) Oom!void {
        var buffer: ChildBuffer = .{};
        var children: ChildIterator = allChildren(r.ast, node, &buffer);
        while (children.next()) |child| {
            try r.read(child);
        }
    }

    fn readContainer(r: *Reader, container: *Container, node: Index) Oom!void {
        const container_before: *Container = r.container;
        const function_before: ?*Function = r.function;
        r.container = container;
        r.function = null;
        try r.readChildren(node);
        r.container = container_before;
        r.function = function_before;
    }

    fn readFunction(r: *Reader, function: *Function) Oom!void {
        const p: *Program = r.program;
        const mark: usize = r.in_sight.items.len;
        const function_before: ?*Function = r.function;
        r.function = function;
        function.first_variable = @intCast(p.variables.items.len);
        if (r.ast.nodeTag(function.node) == .fn_decl) {
            const proto_node: Index, _ = r.ast.nodeData(function.node).node_and_node;
            var proto_buffer: [1]Index = undefined;
            const proto: Ast.full.FnProto = r.ast.fullFnProto(&proto_buffer, proto_node).?;
            var parameters: ArrayList(Parameter) = .empty;
            var each: Ast.full.FnProto.Iterator = proto.iterate(r.ast);
            while (each.next()) |parameter| {
                const position: u32 = @intCast(parameters.items.len);
                const variable: VariableId = if (parameter.name_token) |name_token| try r.declare(name_token, .{
                    .node = parameter.type_expr orelse proto_node,
                    .container = r.container,
                    .how = .parameter,
                    .position = position,
                    .type = if (parameter.type_expr == null) .unknown else .unasked,
                }) else .none;
                try parameters.append(p.arena, .{ .type_node = parameter.type_expr, .variable = variable });
            }
            function.parameters = parameters.items;
            function.return_type = proto.ast.return_type.unwrap();
            try r.readChildren(proto_node);
        }
        try r.read(function.body);
        function.variables_end = @intCast(p.variables.items.len);
        r.in_sight.shrinkRetainingCapacity(mark);
        r.function = function_before;
    }

    fn readVariable(r: *Reader, node: Index) Oom!void {
        const declaration: Ast.full.VarDecl = r.ast.fullVarDecl(node).?;
        const value: ?Index = declaration.ast.init_node.unwrap();
        const declaring_before: []const u8 = r.declaring;
        r.declaring = r.ast.tokenSlice(declaration.ast.mut_token + 1);
        try r.readChildren(node);
        r.declaring = declaring_before;
        if (value != null and declaration.ast.type_node.unwrap() != null) {
            try r.program.typed_values.append(r.program.arena, .{
                .container = r.container,
                .node = value.?,
                .type_node = declaration.ast.type_node.unwrap().?,
            });
        }
        // A constant pointer to a variable is followed; any other place that keeps its address is not.
        const is_constant: bool = r.ast.tokenTag(declaration.ast.mut_token) == .keyword_const;
        if (r.function == null) {
            return;
        }
        if (!is_constant and value != null) {
            r.shareIfAddress(value.?);
        }
        _ = try r.declare(declaration.ast.mut_token + 1, .{
            .node = node,
            .from = value,
            .container = r.container,
            .how = if (is_constant) .constant else .changing,
        });
    }

    /// Notes that the variable whose address `value` is may be reached by another way from now on.
    fn shareIfAddress(r: *Reader, value: Index) void {
        if (r.ast.nodeTag(value) != .address_of) {
            return;
        }
        const object: Index = fieldless(r.ast, r.ast.nodeData(value).node);
        const id: VariableId = r.file.variables[@backingInt(object)];
        if (id != .none) {
            r.program.variableAt(id).is_shared = true;
        }
    }

    fn readLoop(r: *Reader, node: Index) Oom!void {
        const mark: usize = r.in_sight.items.len;
        if (r.ast.fullFor(node)) |loop| {
            try r.readAll(loop.ast.inputs);
            var token: u32 = loop.payload_token;
            for (loop.ast.inputs) |input| {
                const is_pointer: bool = r.ast.tokenTag(token) == .asterisk;
                token += @intFromBool(is_pointer);
                _ = try r.declare(token, .{
                    .node = node,
                    .from = input,
                    .container = r.container,
                    .how = if (is_pointer) .loop_pointer else .loop_item,
                });
                token += 2;
            }
            try r.read(loop.ast.then_expr);
            r.in_sight.shrinkRetainingCapacity(mark);
            try r.readOptional(loop.ast.else_expr);
            return;
        }
        const loop: Ast.full.While = r.ast.fullWhile(node).?;
        try r.read(loop.ast.cond_expr);
        try r.declarePayload(loop.payload_token, node, loop.ast.cond_expr);
        try r.readOptional(loop.ast.cont_expr);
        try r.read(loop.ast.then_expr);
        r.in_sight.shrinkRetainingCapacity(mark);
        if (loop.error_token) |name_token| {
            try r.declareOther(name_token, node);
        }
        try r.readOptional(loop.ast.else_expr);
        r.in_sight.shrinkRetainingCapacity(mark);
    }

    fn readBranch(r: *Reader, node: Index) Oom!void {
        const mark: usize = r.in_sight.items.len;
        const branch: Ast.full.If = r.ast.fullIf(node).?;
        try r.read(branch.ast.cond_expr);
        try r.declarePayload(branch.payload_token, node, branch.ast.cond_expr);
        try r.read(branch.ast.then_expr);
        r.in_sight.shrinkRetainingCapacity(mark);
        if (branch.error_token) |name_token| {
            try r.declareOther(name_token, node);
        }
        try r.readOptional(branch.ast.else_expr);
        r.in_sight.shrinkRetainingCapacity(mark);
    }

    fn readSwitch(r: *Reader, node: Index) Oom!void {
        const choice: Ast.full.Switch = r.ast.fullSwitch(node).?;
        const mark: usize = r.in_sight.items.len;
        try r.read(choice.ast.condition);
        for (choice.ast.cases) |prong_node| {
            const prong: Ast.full.SwitchCase = r.ast.fullSwitchCase(prong_node).?;
            try r.readAll(prong.ast.values);
            if (prong.payload_token) |first| {
                const is_pointer: bool = r.ast.tokenTag(first) == .asterisk;
                const name_token: u32 = first + @intFromBool(is_pointer);
                _ = try r.declare(name_token, .{
                    .node = prong_node,
                    .from = choice.ast.condition,
                    .container = r.container,
                    .how = if (is_pointer) .prong_pointer else .prong,
                });
                // `|value, tag|`: the tag of an `inline` prong.
                if (r.ast.tokenTag(name_token + 1) == .comma) {
                    try r.declareOther(name_token + 2, prong_node);
                }
            }
            try r.read(prong.ast.target_expr);
            r.in_sight.shrinkRetainingCapacity(mark);
        }
    }

    fn read(r: *Reader, node: Index) Oom!void {
        const p: *Program = r.program;
        const ast: *const Ast = r.ast;
        const tag: Ast.Node.Tag = ast.nodeTag(node);
        const mark: usize = r.in_sight.items.len;
        switch (tag) {
            .identifier => r.file.variables[@backingInt(node)] = r.find(ast.tokenSlice(ast.nodeMainToken(node))),
            .field_access => {
                if (r.function != null and listOfItems(ast, node) != null) {
                    r.function.?.looks_into_lists = true;
                }
                try r.readChildren(node);
            },
            .fn_decl => {
                // A function within a function's struct is declared with the struct, before it is read.
                try r.readFunction(r.file.functions.get(node) orelse return);
            },
            .test_decl => try r.readFunction(r.file.functions.get(node) orelse return),
            .block_two, .block_two_semicolon, .block, .block_semicolon => {
                try r.readChildren(node);
                r.in_sight.shrinkRetainingCapacity(mark);
            },
            .simple_var_decl, .local_var_decl, .global_var_decl, .aligned_var_decl => try r.readVariable(node),
            .if_simple, .@"if" => try r.readBranch(node),
            .while_simple, .while_cont, .@"while", .for_simple, .@"for" => try r.readLoop(node),
            .@"switch", .switch_comma => try r.readSwitch(node),
            .@"catch" => {
                const tried: Index, const fallback: Index = ast.nodeData(node).node_and_node;
                try r.read(tried);
                const bar: u32 = ast.nodeMainToken(node) + 1;
                if (ast.tokenTag(bar) == .pipe) {
                    try r.declareOther(bar + 1, node);
                }
                try r.read(fallback);
                r.in_sight.shrinkRetainingCapacity(mark);
            },
            .@"errdefer" => {
                const bar: u32 = ast.nodeMainToken(node) + 1;
                if (ast.tokenTag(bar) == .pipe) {
                    try r.declareOther(bar + 1, node);
                }
                try r.readChildren(node);
                r.in_sight.shrinkRetainingCapacity(mark);
            },
            .@"return" => {
                try r.readChildren(node);
                const value: Index = ast.nodeData(node).opt_node.unwrap() orelse return;
                r.shareIfAddress(value);
                if (r.function) |function| {
                    try function.returned.append(p.arena, value);
                    if (function.return_type) |type_node| {
                        try p.typed_values.append(p.arena, .{
                            .container = r.container,
                            .node = value,
                            .type_node = type_node,
                        });
                    }
                }
            },
            .assign => {
                try r.readChildren(node);
                const target: Index, const value: Index = ast.nodeData(node).node_and_node;
                r.shareIfAddress(value);
                if (r.function) |function| {
                    try function.assignments.append(p.arena, node);
                }
                const assigned_to: VariableId = r.file.variables[@backingInt(fieldless(ast, target))];
                if (assigned_to != .none) {
                    const v: *Variable = p.variableAt(assigned_to);
                    if (ast.nodeTag(target) == .identifier) {
                        try v.assigned.append(p.arena, value);
                    } else {
                        try v.assigned_to_fields.append(p.arena, node);
                    }
                }
            },
            .call_one, .call_one_comma, .call, .call_comma => {
                try r.readChildren(node);
                if (r.function) |function| {
                    try function.calls.append(p.arena, node);
                }
            },
            .struct_init_one,
            .struct_init_one_comma,
            .struct_init_dot_two,
            .struct_init_dot_two_comma,
            .struct_init_dot,
            .struct_init_dot_comma,
            .struct_init,
            .struct_init_comma,
            => {
                try r.readChildren(node);
                var buffer: [2]Index = undefined;
                for (ast.fullStructInit(&buffer, node).?.ast.fields) |value| {
                    r.shareIfAddress(value);
                }
                try p.literals.append(p.arena, .{ .container = r.container, .node = node });
            },
            else => {
                if (isContainerTag(tag)) {
                    return r.readContainer(r.file.containers.get(node) orelse try r.declareWithin(node), node);
                }
                try r.readChildren(node);
            },
        }
    }

    /// Declares a struct that is not simply a constant's value. The one that a function of types makes has the
    /// function's name.
    fn declareWithin(r: *Reader, node: Index) Oom!*Container {
        const makes_types: bool = if (r.function) |function| isNamed(r.ast, function.return_type, "type") else false;
        return r.program.declareContainer(node, .{
            .name = if (makes_types) r.function.?.name else r.declaring,
            .file = r.file,
            .outer = r.container,
            .is_generic = makes_types or r.container.is_generic,
        });
    }
};

/// A function in a field of a struct.
const KeptFunction = struct {
    function: *Function,
    /// The struct, when it can be told.
    holder: ?*Container,
};

/// All files of a run, and what the pass has worked out about them.
const Program = struct {
    const ChangeId = struct { function: *Function, list: Place };
    const Mention = struct { function: *Function, name: u32 };
    const OfOneKind = struct { function: *Function, kind: PathId };

    arena: Allocator,
    files: ArrayList(*File) = .empty,
    /// The files that are named by a module: `zm` is src/zimrmath.zig, for that file says so (`lint:alias`).
    file_of_module: StringHashMap(*File) = .empty,
    file_of_path: StringHashMap(*File) = .empty,
    types: ArrayList(Type) = .empty,
    type_ids: AutoHashMap(Type, TypeId) = .empty,
    paths: ArrayList(Path) = .empty,
    path_ids: AutoHashMap(Step, PathId) = .empty,
    names: ArrayList([]const u8) = .empty,
    name_ids: StringHashMap(u32) = .empty,
    variables: ArrayList(Variable) = .empty,
    functions: ArrayList(*Function) = .empty,
    /// Every `.{ .field = value }`, for the functions that are kept in fields.
    literals: ArrayList(struct { container: *Container, node: Index }) = .empty,
    /// The values that are given to something with a written type: a variable, or what a function returns.
    typed_values: ArrayList(struct { container: *Container, node: Index, type_node: Index }) = .empty,
    /// The functions that are put into a field, by the field's name: a call through it may be a call of each.
    kept_functions: StringHashMap(ArrayList(KeptFunction)) = .empty,
    /// The functions that are handed in for a parameter.
    handed_functions: AutoHashMap(VariableId, ArrayList(*Function)) = .empty,
    change_ids: AutoHashMap(ChangeId, void) = .empty,
    /// How many lists of one kind a function changes.
    kind_counts: AutoHashMap(OfOneKind, u8) = .empty,

    /// The functions that have something new for others.
    queue: ArrayList(*Function) = .empty,
    /// The walk that is under way, which knows what a variable points into by now.
    walk: ?*Walk = null, // lint:off decl-order: the walk asks the program, and the program the walk
    /// What `mentions` has answered.
    mentioned: AutoHashMap(Mention, bool) = .empty,

    /// More lists of one kind than this in one function, and it is taken to change any of that kind.
    const most_of_a_kind: u8 = 4;

    fn init(arena: Allocator) Oom!Program {
        var p: Program = .{ .arena = arena };
        // In the order of `TypeId`'s and `PathId`'s own names.
        for ([_]Type{ .unasked, .unknown, .plain, .of_types }) |known| {
            _ = try p.typeId(known);
        }
        try p.paths.append(arena, .{ .step = .unknown, .length = 0, .root = .unknown, .head = .unknown });
        return p;
    }

    fn variableAt(p: *const Program, id: VariableId) *Variable {
        return &p.variables.items[@backingInt(id)];
    }

    // ---- Types and paths, each kept once ----

    fn typeId(p: *Program, wanted: Type) Oom!TypeId {
        const found: @TypeOf(p.type_ids).GetOrPutResult = try p.type_ids.getOrPut(p.arena, wanted);
        if (!found.found_existing) {
            found.value_ptr.* = @fromBackingInt(@intCast(p.types.items.len));
            try p.types.append(p.arena, wanted);
        }
        return found.value_ptr.*;
    }

    fn typeAt(p: *const Program, id: TypeId) Type {
        return p.types.items[@backingInt(id)];
    }

    /// The type that a type expression's type names; unknown for the type of anything else.
    fn nameless(p: *const Program, id: TypeId) TypeId {
        const found: Type = p.typeAt(id);
        return if (found == .named) found.named else .unknown;
    }

    /// `id` without the optional around it.
    fn withoutOptional(p: *const Program, id: TypeId) TypeId {
        const found: Type = p.typeAt(id);
        return if (found == .optional) found.optional else id;
    }

    /// The thing itself: `id` without the pointers and optionals around it.
    fn thing(p: *const Program, id: TypeId) TypeId {
        var current: TypeId = id;
        while (true) {
            current = switch (p.typeAt(current)) {
                .pointer => |target| target,
                .optional => |target| target,
                else => return current,
            };
        }
    }

    /// Whether a value of the type points at something else: a pointer or a slice, maybe optional.
    fn isReference(p: *const Program, id: TypeId) bool {
        return switch (p.typeAt(p.withoutOptional(id))) {
            .pointer, .slice => true,
            else => false,
        };
    }

    /// Whether a value of the type may be a pointer, or a method to call.
    fn mayPoint(p: *const Program, id: TypeId) bool {
        return switch (p.typeAt(id)) {
            .unasked, .unknown, .function, .entry, .iterator, .item_iterator, .pointer, .slice => true,
            .array, .optional => |inner| p.mayPoint(inner),
            .plain, .of_types, .container, .list, .map, .named, .std_name => false,
        };
    }

    fn nameId(p: *Program, name: []const u8) Oom!u32 {
        const found: @TypeOf(p.name_ids).GetOrPutResult = try p.name_ids.getOrPut(p.arena, name);
        if (!found.found_existing) {
            found.value_ptr.* = @intCast(p.names.items.len);
            try p.names.append(p.arena, name);
        }
        return found.value_ptr.*;
    }

    fn pathAt(p: *const Program, id: PathId) Path {
        return p.paths.items[@backingInt(id)];
    }

    /// The path that ends with `step`. Unknown when what stands before it is, or when it gets too long.
    fn pathId(p: *Program, step: Step) Oom!PathId {
        const before: PathId = switch (step) {
            .unknown => return .unknown,
            .parameter, .variable, .global, .any => .unknown,
            .field => |field| field.of,
            .item, .behind => |of| of,
            .cast => |cast| if (cast.to == .unknown) .unknown else cast.of,
        };
        const is_start: bool = switch (step) {
            .parameter, .variable, .global, .any => true,
            else => false,
        };
        const length: u8 = p.pathAt(before).length + 1;
        if (!is_start and (before == .unknown or length > longest_path)) {
            return .unknown;
        }
        const found: @TypeOf(p.path_ids).GetOrPutResult = try p.path_ids.getOrPut(p.arena, step);
        if (!found.found_existing) {
            const id: PathId = @fromBackingInt(@intCast(p.paths.items.len));
            found.value_ptr.* = id;
            const start: Path = p.pathAt(before);
            try p.paths.append(p.arena, .{
                .step = step,
                .length = length,
                .root = if (is_start) id else start.root,
                .head = if (is_start or step == .behind or step == .cast) id else start.head,
                .is_local = switch (step) {
                    .unknown, .parameter, .variable => true,
                    .global, .any => false,
                    .field, .item, .behind => start.is_local,
                    .cast => |cast| start.is_local or p.pathAt(cast.to).is_local,
                },
            });
        }
        return found.value_ptr.*;
    }

    // ---- What the files declare ----

    fn declareFunction(
        p: *Program,
        file: *File,
        node: Index,
        container: *Container,
    ) Oom!*Function {
        const ast: *const Ast = file.ast;
        const function: *Function = try p.arena.create(Function);
        if (ast.nodeTag(node) == .test_decl) {
            function.* = .{
                .name = "a test",
                .node = node,
                .body = ast.nodeData(node).opt_token_and_node[1],
                .container = container,
            };
        } else {
            const proto_node: Index, const body: Index = ast.nodeData(node).node_and_node;
            var proto_buffer: [1]Index = undefined;
            const proto: Ast.full.FnProto = ast.fullFnProto(&proto_buffer, proto_node).?;
            function.* = .{
                .name = if (proto.name_token) |name_token| ast.tokenSlice(name_token) else "",
                .node = node,
                .body = body,
                .container = container,
            };
        }
        try file.functions.put(p.arena, node, function);
        try p.functions.append(p.arena, function);
        return function;
    }

    fn declareContainer(p: *Program, node: Index, wanted: Container) Oom!*Container {
        const file: *File = wanted.file;
        const ast: *const Ast = file.ast;
        const container: *Container = try p.arena.create(Container);
        container.* = wanted;
        const within: Container = .{ .name = "", .file = file, .outer = container, .is_generic = wanted.is_generic };
        try file.containers.put(p.arena, node, container);
        var buffer: [2]Index = undefined;
        const members: []const Index = if (node == .root)
            ast.rootDecls()
        else
            ast.fullContainerDecl(&buffer, node).?.ast.members;
        for (members) |member| {
            if (ast.fullContainerField(member)) |field| {
                const field_name: []const u8 = ast.tokenSlice(field.ast.main_token);
                const field_type: ?Index = field.ast.type_expr.unwrap();
                try container.members.put(p.arena, field_name, .{ .field = field_type });
                if (field_type != null and isContainerTag(ast.nodeTag(field_type.?))) {
                    var unnamed: Container = within;
                    unnamed.name = field_name;
                    _ = try p.declareContainer(field_type.?, unnamed);
                }
            } else if (ast.fullVarDecl(member)) |declaration| {
                const constant_name: []const u8 = ast.tokenSlice(declaration.ast.mut_token + 1);
                const value: ?Index = declaration.ast.init_node.unwrap();
                var declared: Member = .{ .constant = member };
                if (value != null and isContainerTag(ast.nodeTag(value.?))) {
                    var named: Container = within;
                    named.name = constant_name;
                    declared = .{ .container = try p.declareContainer(value.?, named) };
                }
                try container.members.put(p.arena, constant_name, declared);
            } else if (ast.nodeTag(member) == .fn_decl) {
                const function: *Function = try p.declareFunction(file, member, container);
                try container.members.put(p.arena, function.name, .{ .function = function });
            } else if (ast.nodeTag(member) == .test_decl) {
                _ = try p.declareFunction(file, member, container);
            }
        }
        return container;
    }

    /// What `name` means where the names of `container` are in sight, and the container that declares it.
    fn declaredAs(container: *Container, name: []const u8) ?Declared {
        var around: ?*Container = container;
        while (around) |owner| : (around = owner.outer) {
            const member: Member = owner.members.get(name) orelse continue;
            if (member != .field) {
                return .{ .owner = owner, .member = member };
            }
        }
        return null;
    }

    /// The file that `@import(name)` in `file` gives.
    fn imported(p: *Program, file: *const File, name: []const u8) Oom!?*File {
        if (!endsWith(u8, name, ".zig")) {
            return p.file_of_module.get(name);
        }
        const folder: []const u8 = std.fs.path.dirname(file.source.path) orelse ".";
        const path: []const u8 = try std.fs.path.resolveAlloc(p.arena, &.{ folder, name });
        return p.file_of_path.get(path) orelse p.file_of_module.get(std.fs.path.stem(name));
    }

    // ---- Types ----

    /// The type of the value of `node`, which stands where the names of `in` are in sight.
    fn typeOf(p: *Program, in: *Container, node: Index) Oom!TypeId {
        const types: []TypeId = in.file.types;
        const i: u32 = @backingInt(node);
        if (types[i] == .unasked) {
            // What asks for itself on the way, does not get to know.
            types[i] = .unknown;
            types[i] = try p.workOutType(in, node);
        }
        return types[i];
    }

    /// The type that the type expression `node` names.
    fn typeNamed(p: *Program, in: *Container, node: ?Index) Oom!TypeId {
        return p.nameless(try p.typeOf(in, node orelse return .unknown));
    }

    fn typeNaming(p: *Program, id: TypeId) Oom!TypeId {
        return p.typeId(.{ .named = id });
    }

    fn workOutType(p: *Program, in: *Container, node: Index) Oom!TypeId {
        const ast: *const Ast = in.file.ast;
        const tag: Ast.Node.Tag = ast.nodeTag(node);
        const data: Ast.Node.Data = ast.nodeData(node);
        var two: [2]Index = undefined;
        switch (tag) {
            .identifier => return p.typeOfName(in, node),
            .field_access => return p.typeOfField(in, node),
            .call_one, .call_one_comma, .call, .call_comma => return p.typeOfCall(in, node),
            .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                return p.typeOfBuiltinCall(in, node);
            },
            .simple_var_decl, .local_var_decl, .global_var_decl, .aligned_var_decl => {
                const declaration: Ast.full.VarDecl = ast.fullVarDecl(node).?;
                const written: TypeId = try p.typeNamed(in, declaration.ast.type_node.unwrap());
                if (written != .unknown and written != .of_types) {
                    return written;
                }
                return p.typeOf(in, declaration.ast.init_node.unwrap() orelse return .unknown);
            },
            .address_of => return p.typeId(.{ .pointer = try p.typeOf(in, data.node) }),
            .deref => {
                const target: Type = p.typeAt(try p.typeOf(in, data.node));
                return if (target == .pointer) target.pointer else .unknown;
            },
            .unwrap_optional => return p.withoutOptional(try p.typeOf(in, data.node_and_token[0])),
            .grouped_expression => return p.typeOf(in, data.node_and_token[0]),
            .@"try", .@"comptime", .@"nosuspend" => return p.typeOf(in, data.node),
            .@"orelse", .@"catch" => {
                const first: Index, const second: Index = data.node_and_node;
                const found: TypeId = try p.typeOf(in, first);
                if (tag == .@"catch") {
                    return if (found == .unknown) p.typeOf(in, second) else found;
                }
                return p.withoutOptional(found);
            },
            .if_simple, .@"if" => {
                const branch: Ast.full.If = ast.fullIf(node).?;
                const found: TypeId = try p.typeOf(in, branch.ast.then_expr);
                const other: Index = branch.ast.else_expr.unwrap() orelse return found;
                return if (found == .unknown) p.typeOf(in, other) else found;
            },
            .@"switch", .switch_comma => {
                for (ast.fullSwitch(node).?.ast.cases) |prong| {
                    const found: TypeId = try p.typeOf(in, ast.fullSwitchCase(prong).?.ast.target_expr);
                    if (found != .unknown) {
                        return found;
                    }
                }
                return .unknown;
            },
            .array_access => {
                const items: Index, _ = data.node_and_node;
                return switch (p.typeAt(p.thing(try p.typeOf(in, items)))) {
                    .slice, .array => |item| item,
                    else => .unknown,
                };
            },
            .slice_open, .slice, .slice_sentinel => {
                const items: Index = ast.fullSlice(node).?.ast.sliced;
                return switch (p.typeAt(p.thing(try p.typeOf(in, items)))) {
                    .slice, .array => |item| p.typeId(.{ .slice = item }),
                    else => .unknown,
                };
            },
            .struct_init_one, .struct_init_one_comma, .struct_init, .struct_init_comma => {
                return p.typeNamed(in, ast.fullStructInit(&two, node).?.ast.type_expr.unwrap());
            },
            .array_init_one, .array_init_one_comma, .array_init, .array_init_comma => {
                return p.typeNamed(in, ast.fullArrayInit(&two, node).?.ast.type_expr.unwrap());
            },
            .optional_type => return p.typeNaming(try p.typeId(.{ .optional = try p.typeNamed(in, data.node) })),
            .error_union => return p.typeOf(in, data.node_and_node[1]),
            .ptr_type_aligned, .ptr_type_sentinel, .ptr_type, .ptr_type_bit_range => {
                const pointer: Ast.full.PtrType = ast.fullPtrType(node).?;
                const target: TypeId = try p.typeNamed(in, pointer.ast.child_type);
                const is_one: bool = pointer.size == .one;
                return p.typeNaming(try p.typeId(if (is_one) .{ .pointer = target } else .{ .slice = target }));
            },
            .array_type, .array_type_sentinel => {
                const item: TypeId = try p.typeNamed(in, ast.fullArrayType(node).?.ast.elem_type);
                return p.typeNaming(try p.typeId(.{ .array = item }));
            },
            .number_literal, .char_literal, .bool_not, .negation, .equal_equal, .less_than, .greater_than => {
                return .plain;
            },
            else => {
                if (isContainerTag(tag)) {
                    const container: *Container = in.file.containers.get(node) orelse return .unknown;
                    return p.typeNaming(try p.typeId(.{ .container = container }));
                }
                return .unknown;
            },
        }
    }

    fn typeOfName(p: *Program, in: *Container, node: Index) Oom!TypeId {
        const ast: *const Ast = in.file.ast;
        const id: VariableId = in.file.variables[@backingInt(node)];
        if (id != .none) {
            return p.typeOfVariable(id);
        }
        const name: []const u8 = ast.tokenSlice(ast.nodeMainToken(node));
        if (declaredAs(in, name)) |declared| {
            return p.typeOfMember(declared.owner, declared.member);
        }
        // `null` and `undefined` say nothing about what else stands there.
        if (!std.zig.primitives.isPrimitive(name) or isNullOrError(ast, node)) {
            return .unknown;
        }
        return p.typeNaming(if (eql(u8, name, "type")) .of_types else .plain);
    }

    fn typeOfMember(p: *Program, owner: *Container, member: Member) Oom!TypeId {
        return switch (member) {
            .container => |container| p.typeNaming(try p.typeId(.{ .container = container })),
            .function => |function| p.typeId(.{ .function = function }),
            .constant => |node| p.typeOf(owner, node),
            // `Kind.first`, one of an enum's values.
            .field => p.typeId(.{ .container = owner }),
        };
    }

    fn typeOfVariable(p: *Program, id: VariableId) Oom!TypeId {
        const known: TypeId = p.variableAt(id).type;
        if (known != .unasked) {
            return known;
        }
        p.variableAt(id).type = .unknown;
        const found: TypeId = try p.workOutVariable(p.variableAt(id).*);
        p.variableAt(id).type = found;
        return found;
    }

    /// The type of what a `for` hands out of `input`, one by one.
    fn itemType(p: *Program, in: *Container, input: Index) Oom!TypeId {
        if (in.file.ast.nodeTag(input) == .for_range) {
            return .plain;
        }
        return switch (p.typeAt(p.thing(try p.typeOf(in, input)))) {
            .slice, .array => |item| item,
            else => .unknown,
        };
    }

    fn workOutVariable(p: *Program, v: Variable) Oom!TypeId {
        const in: *Container = v.container;
        switch (v.how) {
            .parameter => return p.typeNamed(in, v.node),
            .constant, .changing => return p.typeOf(in, v.node),
            .loop_item => return p.itemType(in, v.from.?),
            .loop_pointer => return p.typeId(.{ .pointer = try p.itemType(in, v.from.?) }),
            .payload, .payload_pointer => {
                const payload: TypeId = p.withoutOptional(try p.typeOf(in, v.from.?));
                return if (v.how == .payload) payload else p.typeId(.{ .pointer = payload });
            },
            .prong, .prong_pointer => {
                const field: TypeId = try p.typeOfProng(in, v.from.?, v.node);
                return if (v.how == .prong) field else p.typeId(.{ .pointer = field });
            },
            .other => return .plain,
        }
    }

    /// The name of the one enum value that a prong of a `switch` is about, when there is just one.
    fn prongName(ast: *const Ast, prong: Index) ?[]const u8 {
        const values: []const Index = ast.fullSwitchCase(prong).?.ast.values;
        const is_one: bool = values.len == 1 and ast.nodeTag(values[0]) == .enum_literal;
        return if (is_one) ast.tokenSlice(ast.nodeMainToken(values[0])) else null;
    }

    /// The type of the union's field that `prong` is about, in a `switch` on `condition`.
    fn typeOfProng(
        p: *Program,
        in: *Container,
        condition: Index,
        prong: Index,
    ) Oom!TypeId {
        const name: []const u8 = prongName(in.file.ast, prong) orelse return .unknown;
        const choice: Type = p.typeAt(p.thing(try p.typeOf(in, condition)));
        if (choice != .container) {
            return .unknown;
        }
        const member: Member = choice.container.members.get(name) orelse return .unknown;
        return if (member == .field) p.typeNamed(choice.container, member.field) else .unknown;
    }

    /// What `name` is in the part of std that `from` names, as far as it leads to a list or a map.
    fn stdNamed(from: StdName, name: []const u8) ?StdName {
        if (from == .map_namespace) {
            if (eql(u8, name, "String")) {
                return .string_map;
            }
            if (eql(u8, name, "Auto") or eql(u8, name, "Custom")) {
                return .map;
            }
        }
        if (indexOf(u8, name, "HashMap") != null) {
            return if (indexOf(u8, name, "String") != null) .string_map else .map;
        }
        if (startsWith(u8, name, "ArrayList") or endsWith(u8, name, "Managed") or eql(u8, name, "Aligned")) {
            return .list;
        }
        if (eql(u8, name, "hash_map") or eql(u8, name, "array_hash_map")) {
            return .map_namespace;
        }
        return if (name[0] >= 'a' and name[0] <= 'z') .namespace else null;
    }

    fn typeOfField(p: *Program, in: *Container, node: Index) Oom!TypeId {
        const ast: *const Ast = in.file.ast;
        const object: Index, const name_token: u32 = ast.nodeData(node).node_and_token;
        const name: []const u8 = ast.tokenSlice(name_token);
        switch (p.typeAt(p.thing(try p.typeOf(in, object)))) {
            .container => |container| {
                const member: Member = container.members.get(name) orelse return .unknown;
                const is_field: bool = member == .field;
                return if (is_field) p.typeNamed(container, member.field) else p.typeOfMember(container, member);
            },
            .named => |id| switch (p.typeAt(id)) {
                .container => |container| {
                    return p.typeOfMember(container, container.members.get(name) orelse return .unknown);
                },
                .list => |item| {
                    return if (eql(u8, name, "Slice")) p.typeNaming(try p.typeId(.{ .slice = item })) else .unknown;
                },
                .map => |pair| {
                    if (eql(u8, name, "GetOrPutResult") or eql(u8, name, "Entry")) {
                        return p.typeNaming(try p.typeId(.{ .entry = pair }));
                    }
                    if (eql(u8, name, "Iterator")) {
                        return p.typeNaming(try p.typeId(.{ .iterator = pair }));
                    }
                    if (eql(u8, name, "KeyIterator")) {
                        return p.typeNaming(try p.typeId(.{ .item_iterator = pair.key }));
                    }
                    if (eql(u8, name, "ValueIterator")) {
                        return p.typeNaming(try p.typeId(.{ .item_iterator = pair.value }));
                    }
                    return .unknown;
                },
                else => return .unknown,
            },
            .std_name => |from| return p.typeId(.{ .std_name = stdNamed(from, name) orelse return .unknown }),
            .list => |item| return if (eql(u8, name, "items")) p.typeId(.{ .slice = item }) else .plain,
            .entry => |pair| {
                if (eql(u8, name, "value_ptr")) {
                    return p.typeId(.{ .pointer = pair.value });
                }
                return if (eql(u8, name, "key_ptr")) p.typeId(.{ .pointer = pair.key }) else .plain;
            },
            .slice => |item| return if (eql(u8, name, "ptr")) p.typeId(.{ .slice = item }) else .plain,
            else => return .unknown,
        }
    }

    /// The type of what a function returns. One that returns a type names the struct that it makes.
    fn typeReturned(p: *Program, function: *Function) Oom!TypeId {
        if (function.returned_type != .unasked) {
            return function.returned_type;
        }
        function.returned_type = .unknown;
        const in: *Container = function.container;
        const written: TypeId = try p.typeNamed(in, function.return_type);
        const found: TypeId = if (written == .of_types and function.returned.items.len > 0)
            try p.typeOf(in, function.returned.items[0])
        else
            written;
        function.returned_type = found;
        return found;
    }

    fn typeOfCall(p: *Program, in: *Container, node: Index) Oom!TypeId {
        const ast: *const Ast = in.file.ast;
        var buffer: [1]Index = undefined;
        const call: Ast.full.Call = ast.fullCall(&buffer, node).?;
        const arguments: []const Index = call.ast.params;
        switch (p.typeAt(p.thing(try p.typeOf(in, call.ast.fn_expr)))) {
            .function => |function| return p.typeReturned(function),
            .std_name => |std_name| {
                if (arguments.len == 0) {
                    return .unknown;
                }
                const first: TypeId = try p.typeNamed(in, arguments[0]);
                return switch (std_name) {
                    .list => p.typeNaming(try p.typeId(.{ .list = first })),
                    .string_map => p.typeNaming(try p.typeId(.{ .map = .{ .key = .plain, .value = first } })),
                    .map => p.typeNaming(try p.typeId(.{ .map = .{
                        .key = first,
                        .value = if (arguments.len > 1) try p.typeNamed(in, arguments[1]) else .unknown,
                    } })),
                    .namespace, .map_namespace => .unknown,
                };
            },
            else => {},
        }
        if (ast.nodeTag(call.ast.fn_expr) != .field_access) {
            return .unknown;
        }
        const object: Index, const name_token: u32 = ast.nodeData(call.ast.fn_expr).node_and_token;
        return p.typeOfMethodCall(p.thing(try p.typeOf(in, object)), ast.tokenSlice(name_token));
    }

    /// The type of what the method `name` of a list, a map or a map's iterator returns.
    fn typeOfMethodCall(p: *Program, object: TypeId, name: []const u8) Oom!TypeId {
        switch (p.typeAt(object)) {
            .list => |item| {
                if (startsWith(u8, name, "addManyAsArray")) {
                    return p.typeId(.{ .pointer = try p.typeId(.{ .array = item }) });
                }
                if (startsWith(u8, name, "addOne")) {
                    return p.typeId(.{ .pointer = item });
                }
                if (endsWith(u8, name, "Ptr")) {
                    return p.typeId(.{ .optional = try p.typeId(.{ .pointer = item }) });
                }
                const is_slice: bool = startsWith(u8, name, "addMany") or indexOf(u8, name, "Slice") != null or
                    eql(u8, name, "items") or eql(u8, name, "slice");
                if (is_slice) {
                    return p.typeId(.{ .slice = item });
                }
                if (eql(u8, name, "pop") or eql(u8, name, "last") or eql(u8, name, "getLastOrNull")) {
                    return p.typeId(.{ .optional = item });
                }
                const is_item: bool = eql(u8, name, "getLast") or endsWith(u8, name, "Remove");
                return if (is_item) item else if (eql(u8, name, "clone")) object else .unknown;
            },
            .map => |pair| {
                if (startsWith(u8, name, "getOrPut")) {
                    return p.typeId(.{ .entry = pair });
                }
                if (startsWith(u8, name, "getEntry")) {
                    return p.typeId(.{ .optional = try p.typeId(.{ .entry = pair }) });
                }
                if (startsWith(u8, name, "getPtr")) {
                    return p.typeId(.{ .optional = try p.typeId(.{ .pointer = pair.value }) });
                }
                if (startsWith(u8, name, "getKeyPtr")) {
                    return p.typeId(.{ .optional = try p.typeId(.{ .pointer = pair.key }) });
                }
                if (eql(u8, name, "get") or eql(u8, name, "getAdapted") or eql(u8, name, "getContext")) {
                    return p.typeId(.{ .optional = pair.value });
                }
                if (startsWith(u8, name, "getKey")) {
                    return p.typeId(.{ .optional = pair.key });
                }
                if (eql(u8, name, "iterator")) {
                    return p.typeId(.{ .iterator = pair });
                }
                if (eql(u8, name, "keyIterator") or eql(u8, name, "valueIterator")) {
                    return p.typeId(.{ .item_iterator = if (name[0] == 'k') pair.key else pair.value });
                }
                if (eql(u8, name, "keys") or eql(u8, name, "values")) {
                    return p.typeId(.{ .slice = if (name[0] == 'k') pair.key else pair.value });
                }
                return if (eql(u8, name, "clone")) object else .unknown;
            },
            .iterator => |pair| {
                const is_next: bool = startsWith(u8, name, "next");
                return if (is_next) p.typeId(.{ .optional = try p.typeId(.{ .entry = pair }) }) else .unknown;
            },
            .item_iterator => |item| {
                const is_next: bool = startsWith(u8, name, "next");
                return if (is_next) p.typeId(.{ .optional = try p.typeId(.{ .pointer = item }) }) else .unknown;
            },
            else => return .unknown,
        }
    }

    fn typeOfBuiltinCall(p: *Program, in: *Container, node: Index) Oom!TypeId {
        const ast: *const Ast = in.file.ast;
        const name: []const u8 = ast.tokenSlice(ast.nodeMainToken(node));
        var buffer: [2]Index = undefined;
        const arguments: []const Index = ast.builtinCallParams(&buffer, node).?;
        if (eql(u8, name, "@This")) {
            return p.typeNaming(try p.typeId(.{ .container = in }));
        }
        if (arguments.len == 0) {
            return .unknown;
        }
        if (eql(u8, name, "@import")) {
            const quoted: []const u8 = ast.tokenSlice(ast.nodeMainToken(arguments[0]));
            const module: []const u8 = if (quoted.len > 2) quoted[1 .. quoted.len - 1] else return .unknown;
            if (eql(u8, module, "std")) {
                return p.typeId(.{ .std_name = .namespace });
            }
            const file: *File = try p.imported(in.file, module) orelse return .unknown;
            return p.typeNaming(try p.typeId(.{ .container = file.top }));
        }
        if (eql(u8, name, "@as")) {
            return p.typeNamed(in, arguments[0]);
        }
        if (eql(u8, name, "@TypeOf")) {
            return p.typeNaming(try p.typeOf(in, arguments[0]));
        }
        const keeps_type: bool = eql(u8, name, "@constCast") or eql(u8, name, "@alignCast") or
            eql(u8, name, "@volatileCast");
        return if (keeps_type) p.typeOf(in, arguments[0]) else .unknown;
    }

    // ---- Which list or object an expression means ----

    fn itemOf(p: *Program, of: Place) Oom!Place {
        return .{ .kind = try p.pathId(.{ .item = of.kind }), .path = try p.pathId(.{ .item = of.path }) };
    }

    fn behindOf(p: *Program, of: Place) Oom!Place {
        return .{ .kind = try p.pathId(.{ .behind = of.kind }), .path = try p.pathId(.{ .behind = of.path }) };
    }

    /// The field `name` of the object at `of`, a `holder`. A field of a struct that is made once says of what kind it
    /// is; that of a generic one is known by where the struct is.
    fn fieldOf(p: *Program, of: Place, holder: Type, name: []const u8) Oom!Place {
        const name_id: u32 = try p.nameId(name);
        const is_known: bool = holder == .container and !holder.container.is_generic;
        const kind_of: PathId = if (is_known) try p.pathId(.{ .any = holder.container }) else of.kind;
        return .{
            .kind = try p.pathId(.{ .field = .{ .of = kind_of, .name = name_id } }),
            .path = try p.pathId(.{ .field = .{ .of = of.path, .name = name_id } }),
        };
    }

    /// What is common to two ways that an expression may take.
    fn either(first: Place, second: Place) Place {
        return .{
            .kind = if (first.kind == second.kind) first.kind else .unknown,
            .path = if (first.path == second.path) first.path else .unknown,
        };
    }

    /// Which object `node` is, or points at: a pointer stands for what it points at.
    fn placeOf(p: *Program, in: *Container, node: Index) Oom!Place {
        const ast: *const Ast = in.file.ast;
        const tag: Ast.Node.Tag = ast.nodeTag(node);
        const data: Ast.Node.Data = ast.nodeData(node);
        switch (tag) {
            .identifier => {
                const id: VariableId = in.file.variables[@backingInt(node)];
                if (id != .none) {
                    return if (p.variableAt(id).container == in) p.placeOfVariable(id) else .nowhere;
                }
                const name: []const u8 = ast.tokenSlice(ast.nodeMainToken(node));
                const declared: Declared = declaredAs(in, name) orelse return .nowhere;
                return p.placeOfMember(declared.owner, declared.member);
            },
            .field_access => {
                const object: Index, const name_token: u32 = data.node_and_token;
                const name: []const u8 = ast.tokenSlice(name_token);
                const holder: Type = p.typeAt(p.thing(try p.typeOf(in, object)));
                if (holder == .named) {
                    const container: Type = p.typeAt(holder.named);
                    if (container != .container) {
                        return .nowhere;
                    }
                    return p.placeOfMember(container.container, container.container.members.get(name) orelse
                        return .nowhere);
                }
                const of: Place = try p.placeOf(in, object);
                if (holder == .list) {
                    return of;
                }
                if (holder == .entry) {
                    return p.itemOf(of);
                }
                const found: Place = try p.fieldOf(of, holder, name);
                return if (p.isReference(try p.typeOf(in, node))) p.behindOf(found) else found;
            },
            .array_access => {
                const items: Index, _ = data.node_and_node;
                const found: Place = try p.itemOf(try p.placeOf(in, items));
                return if (p.isReference(try p.typeOf(in, node))) p.behindOf(found) else found;
            },
            .slice_open, .slice, .slice_sentinel => return p.placeOf(in, ast.fullSlice(node).?.ast.sliced),
            .deref, .address_of, .@"try", .@"comptime", .@"nosuspend" => return p.placeOf(in, data.node),
            .unwrap_optional, .grouped_expression => return p.placeOf(in, data.node_and_token[0]),
            .@"orelse", .@"catch" => {
                const first: Index, const second: Index = data.node_and_node;
                const place: Place = try p.placeOf(in, first);
                return if (leaves(ast, second)) place else either(place, try p.placeOf(in, second));
            },
            .if_simple, .@"if" => {
                const branch: Ast.full.If = ast.fullIf(node).?;
                const place: Place = try p.placeOf(in, branch.ast.then_expr);
                const other: Index = branch.ast.else_expr.unwrap() orelse return place;
                return if (leaves(ast, other)) place else either(place, try p.placeOf(in, other));
            },
            .call_one, .call_one_comma, .call, .call_comma => return p.placeOfCall(in, node),
            .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                return p.placeOf(in, castOf(ast, node) orelse return .nowhere);
            },
            else => return .nowhere,
        }
    }

    fn placeOfMember(p: *Program, owner: *Container, member: Member) Oom!Place {
        const path: PathId = switch (member) {
            .constant => |node| try p.pathId(.{ .global = .{ .container = owner, .declaration = node } }),
            // A type, handed in for a parameter.
            .container => |container| try p.pathId(.{ .any = container }),
            .field, .function => return .nowhere,
        };
        return .{ .kind = path, .path = path };
    }

    fn placeOfVariable(p: *Program, id: VariableId) Oom!Place {
        if (p.variableAt(id).place) |known| {
            return known;
        }
        p.variableAt(id).place = .nowhere;
        const found: Place = try p.workOutPlace(id);
        p.variableAt(id).place = found;
        return found;
    }

    fn workOutPlace(p: *Program, id: VariableId) Oom!Place {
        const type_id: TypeId = try p.typeOfVariable(id);
        const v: Variable = p.variableAt(id).*;
        const in: *Container = v.container;
        if (v.how == .parameter) {
            const path: PathId = try p.pathId(.{ .parameter = v.position });
            return .{ .kind = path, .path = path };
        }
        const points_elsewhere: bool = switch (p.typeAt(p.withoutOptional(type_id))) {
            .pointer, .slice, .entry, .iterator, .item_iterator, .unknown => true,
            else => false,
        };
        if (!points_elsewhere) {
            const path: PathId = try p.pathId(.{ .variable = id });
            return .{ .kind = path, .path = path };
        }
        const from: Index = v.from orelse return .nowhere;
        switch (v.how) {
            .parameter, .other => return .nowhere,
            // One that is assigned again may point at anything of its kind.
            .constant, .changing => {
                if (v.assigned.items.len > 0) {
                    return .nowhere;
                }
                const type_node: ?Index = in.file.ast.fullVarDecl(v.node).?.ast.type_node.unwrap();
                return p.placeOfCast(in, type_node, from);
            },
            .loop_item => return p.behindOf(try p.itemOf(try p.placeOf(in, from))),
            .loop_pointer => return p.itemOf(try p.placeOf(in, from)),
            .payload, .payload_pointer => return p.placeOf(in, from),
            .prong, .prong_pointer => {
                const name: []const u8 = prongName(in.file.ast, v.node) orelse return .nowhere;
                const holder: Type = p.typeAt(p.thing(try p.typeOf(in, from)));
                const found: Place = try p.fieldOf(try p.placeOf(in, from), holder, name);
                return if (v.how == .prong) p.behindOf(found) else found;
            },
        }
    }

    /// The object that `value` points at, when it becomes a pointer of the type `type_node`: one that is cast to a type
    /// with `T` in it is known by its `T`.
    fn placeOfCast(
        p: *Program,
        in: *Container,
        type_node: ?Index,
        value: Index,
    ) Oom!Place {
        const place: Place = try p.placeOf(in, value);
        const ast: *const Ast = in.file.ast;
        const is_builtin: bool = switch (ast.nodeTag(value)) {
            .builtin_call_two, .builtin_call_two_comma => true,
            else => false,
        };
        if (!is_builtin or type_node == null or castOf(ast, value) == null) {
            return place;
        }
        const type_name: Index = try p.typeParameterIn(in, type_node.?) orelse return place;
        const to: Place = try p.placeOf(in, type_name);
        return .{
            .kind = try p.pathId(.{ .cast = .{ .of = place.kind, .to = to.kind } }),
            .path = try p.pathId(.{ .cast = .{ .of = place.path, .to = to.path } }),
        };
    }

    /// The first name in a type expression that is a parameter for types: `T` in `*ArrayList(T)`.
    fn typeParameterIn(p: *Program, in: *Container, node: Index) Oom!?Index {
        const ast: *const Ast = in.file.ast;
        if (ast.nodeTag(node) == .identifier) {
            const id: VariableId = in.file.variables[@backingInt(node)];
            const is_parameter: bool = id != .none and p.variableAt(id).how == .parameter;
            return if (is_parameter and try p.typeOfVariable(id) == .of_types) node else null;
        }
        var buffer: ChildBuffer = .{};
        var children: ChildIterator = allChildren(ast, node, &buffer);
        while (children.next()) |child| {
            if (try p.typeParameterIn(in, child)) |found| {
                return found;
            }
        }
        return null;
    }

    /// The object that a call's result points at.
    fn placeOfCall(p: *Program, in: *Container, node: Index) Oom!Place {
        const ast: *const Ast = in.file.ast;
        if (try p.calledIn(in, node)) |called| {
            const returned: Place = try p.placeReturned(called.function);
            const arguments: []const Place = try p.placesOf(in, called.arguments);
            return .{
                .kind = try p.rerooted(returned.kind, arguments, .kind),
                .path = try p.rerooted(returned.path, arguments, .path),
            };
        }
        var buffer: [1]Index = undefined;
        const callee: Index = ast.fullCall(&buffer, node).?.ast.fn_expr;
        if (ast.nodeTag(callee) != .field_access) {
            return .nowhere;
        }
        const object: Index, _ = ast.nodeData(callee).node_and_token;
        switch (p.typeAt(p.thing(try p.typeOf(in, object)))) {
            .list, .map, .iterator, .item_iterator => {},
            else => return .nowhere,
        }
        const of: Place = try p.placeOf(in, object);
        return switch (p.typeAt(p.withoutOptional(try p.typeOf(in, node)))) {
            .pointer => p.itemOf(of),
            .slice, .entry, .iterator, .item_iterator => of,
            else => .nowhere,
        };
    }

    /// The object that a function's result points at, by the function's own names, when all its returns agree.
    fn placeReturned(p: *Program, function: *Function) Oom!Place {
        if (function.returned_place) |known| {
            return known;
        }
        function.returned_place = .nowhere;
        var found: ?Place = null;
        const in: *Container = function.container;
        for (function.returned.items) |value| {
            const place: Place = if (isNullOrError(in.file.ast, value)) continue else try p.placeOf(in, value);
            found = if (found) |before| either(before, place) else place;
        }
        function.returned_place = found orelse .nowhere;
        return function.returned_place.?;
    }

    /// The function that a call calls by its name, and what is handed in: the object of a method first.
    fn calledIn(p: *Program, in: *Container, node: Index) Oom!?Called {
        const ast: *const Ast = in.file.ast;
        var buffer: [1]Index = undefined;
        const call: Ast.full.Call = ast.fullCall(&buffer, node).?;
        const callee: Type = p.typeAt(p.thing(try p.typeOf(in, call.ast.fn_expr)));
        if (callee != .function) {
            return null;
        }
        var arguments: ArrayList(Index) = .empty;
        if (try p.receiverOf(in, call.ast.fn_expr)) |receiver| {
            try arguments.append(p.arena, receiver);
        }
        try arguments.appendSlice(p.arena, call.ast.params);
        return .{ .function = callee.function, .arguments = arguments.items };
    }

    /// The object before the dot, when `callee` is a method's name after an object, not after a type.
    fn receiverOf(p: *Program, in: *Container, callee: Index) Oom!?Index {
        const ast: *const Ast = in.file.ast;
        if (ast.nodeTag(callee) != .field_access) {
            return null;
        }
        const object: Index, _ = ast.nodeData(callee).node_and_token;
        const is_type: bool = p.typeAt(try p.typeOf(in, object)) == .named;
        return if (is_type) null else object;
    }

    fn placesOf(p: *Program, in: *Container, nodes: []const Index) Oom![]const Place {
        const places: []Place = try p.arena.alloc(Place, nodes.len);
        for (places, nodes) |*place, node| {
            place.* = try p.placeOf(in, node);
        }
        return places;
    }

    /// A callee's path by the names of its caller, who hands in `arguments`. Unknown when the caller has no name for
    /// it.
    fn rerooted(
        p: *Program,
        path: PathId,
        arguments: []const Place,
        comptime part: std.meta.FieldEnum(Place),
    ) Oom!PathId {
        if (!p.pathAt(path).is_local) {
            return path;
        }
        switch (p.pathAt(path).step) {
            .unknown, .variable => return .unknown,
            .global, .any => return path,
            .parameter => |position| {
                return if (position < arguments.len) @field(arguments[position], @tagName(part)) else .unknown;
            },
            .field => |step| {
                const of: PathId = try p.rerooted(step.of, arguments, part);
                return p.pathId(.{ .field = .{ .of = of, .name = step.name } });
            },
            .item => |of| return p.pathId(.{ .item = try p.rerooted(of, arguments, part) }),
            .behind => |of| return p.pathId(.{ .behind = try p.rerooted(of, arguments, part) }),
            .cast => |cast| return p.pathId(.{ .cast = .{
                .of = try p.rerooted(cast.of, arguments, part),
                .to = try p.rerooted(cast.to, arguments, part),
            } }),
        }
    }

    /// `path` with `start` in the place of its beginning `prefix`; null when it does not begin so.
    fn withStart(p: *Program, path: PathId, prefix: PathId, start: PathId) Oom!?PathId {
        if (path == prefix) {
            return start;
        }
        switch (p.pathAt(path).step) {
            .unknown, .parameter, .variable, .global, .any => return null,
            .field => |step| {
                const of: PathId = try p.withStart(step.of, prefix, start) orelse return null;
                return try p.pathId(.{ .field = .{ .of = of, .name = step.name } });
            },
            .item => |of| {
                return try p.pathId(.{ .item = try p.withStart(of, prefix, start) orelse return null });
            },
            .behind => |of| {
                return try p.pathId(.{ .behind = try p.withStart(of, prefix, start) orelse return null });
            },
            .cast => |cast| {
                const of: PathId = try p.withStart(cast.of, prefix, start) orelse return null;
                return try p.pathId(.{ .cast = .{ .of = of, .to = cast.to } });
            },
        }
    }

    /// Whether `node`, a variable's name with fields after it, lies in that variable itself: no pointer is on the way.
    fn isWithin(p: *Program, in: *Container, node: Index) Oom!bool {
        const ast: *const Ast = in.file.ast;
        var object: Index = node;
        while (ast.nodeTag(object) == .field_access) {
            object = ast.nodeData(object).node_and_token[0];
            const around: TypeId = try p.typeOf(in, object);
            if (around == .unknown or p.isReference(around)) {
                return false;
            }
        }
        return true;
    }

    // ---- Which lists a value points into ----

    const holds_nothing: []const Held = &.{};

    fn bothHeld(p: *Program, first: []const Held, second: []const Held) Oom![]const Held {
        if (first.len == 0 or second.len == 0) {
            return if (first.len == 0) second else first;
        }
        var all: ArrayList(Held) = .empty;
        try all.appendSlice(p.arena, first);
        for (second) |held| {
            const is_new: bool = for (first) |known| {
                if (std.meta.eql(held, known)) {
                    break false;
                }
            } else true;
            if (is_new) {
                try all.append(p.arena, held);
            }
        }
        return all.items;
    }

    /// The memory of the list or map that `node` is.
    fn heldIn(p: *Program, in: *Container, node: Index) Oom![]const Held {
        const list: Place = try p.placeOf(in, node);
        if (list.kind == .unknown) {
            return holds_nothing;
        }
        return p.arena.dupe(Held, &.{.{ .into = .{ .list = list } }});
    }

    /// The lists that the value of `node` points into: a pointer, a slice, a map's entry or iterator, or a struct with
    /// one of these in it. A value that was copied out of a list points nowhere.
    fn heldBy(p: *Program, in: *Container, node: Index) Oom![]const Held {
        const ast: *const Ast = in.file.ast;
        const tag: Ast.Node.Tag = ast.nodeTag(node);
        const data: Ast.Node.Data = ast.nodeData(node);
        var two: [2]Index = undefined;
        switch (tag) {
            .identifier => {
                const id: VariableId = in.file.variables[@backingInt(node)];
                // What a struct sees of the function around it is known when the program is compiled.
                if (id == .none or p.variableAt(id).container != in) {
                    return holds_nothing;
                }
                if (p.walk) |walk| {
                    if (try walk.heldNow(id)) |held| {
                        return held;
                    }
                }
                return p.heldByVariable(id);
            },
            .address_of => return p.heldByPlace(in, data.node),
            .slice_open, .slice, .slice_sentinel => return p.heldByPlace(in, node),
            .field_access, .array_access => {
                const object: Index = if (tag == .field_access) data.node_and_token[0] else data.node_and_node[0];
                const object_type: TypeId = try p.typeOf(in, object);
                switch (p.typeAt(p.thing(object_type))) {
                    .list => {
                        const is_items: bool = eql(u8, ast.tokenSlice(ast.lastToken(node)), "items");
                        return if (is_items) p.heldIn(in, object) else holds_nothing;
                    },
                    .entry => {
                        const is_pointer: bool = p.isReference(try p.typeOf(in, node));
                        return if (is_pointer) p.heldBy(in, object) else holds_nothing;
                    },
                    else => {
                        // In a struct or an array that the function holds itself: `pair.first`. What a pointer leads
                        // to may point anywhere.
                        if (p.isReference(object_type) or (tag == .field_access and !try p.isWithin(in, node))) {
                            return holds_nothing;
                        }
                        const is_pointer: bool = p.isReference(try p.typeOf(in, node));
                        if (tag == .array_access) {
                            return if (is_pointer) p.heldBy(in, object) else holds_nothing;
                        }
                        const held: []const Held = try p.heldBy(in, fieldless(ast, node));
                        const name: []const u8 = ast.tokenSlice(ast.lastToken(node));
                        return if (is_pointer) p.outOfField(held, try p.nameId(name)) else holds_nothing;
                    },
                }
            },
            .@"try", .@"comptime", .@"nosuspend" => return p.heldBy(in, data.node),
            .unwrap_optional, .grouped_expression => return p.heldBy(in, data.node_and_token[0]),
            .@"orelse", .@"catch" => {
                const first: Index, const second: Index = data.node_and_node;
                return p.bothHeld(try p.heldBy(in, first), try p.heldBy(in, second));
            },
            .if_simple, .@"if" => {
                const branch: Ast.full.If = ast.fullIf(node).?;
                const held: []const Held = try p.heldBy(in, branch.ast.then_expr);
                return p.bothHeld(held, try p.heldBy(in, branch.ast.else_expr.unwrap() orelse return held));
            },
            .@"switch", .switch_comma => {
                var held: []const Held = holds_nothing;
                for (ast.fullSwitch(node).?.ast.cases) |prong| {
                    held = try p.bothHeld(held, try p.heldBy(in, ast.fullSwitchCase(prong).?.ast.target_expr));
                }
                return held;
            },
            .struct_init_one,
            .struct_init_one_comma,
            .struct_init_dot_two,
            .struct_init_dot_two_comma,
            .struct_init_dot,
            .struct_init_dot_comma,
            .struct_init,
            .struct_init_comma,
            => {
                var held: []const Held = holds_nothing;
                for (ast.fullStructInit(&two, node).?.ast.fields) |value| {
                    const name: []const u8 = ast.tokenSlice(ast.firstToken(value) - 2);
                    held = try p.bothHeld(held, try p.inField(try p.heldBy(in, value), try p.nameId(name)));
                }
                return held;
            },
            .array_init_one,
            .array_init_one_comma,
            .array_init_dot_two,
            .array_init_dot_two_comma,
            .array_init_dot,
            .array_init_dot_comma,
            .array_init,
            .array_init_comma,
            => return p.heldByAny(in, ast.fullArrayInit(&two, node).?.ast.elements),
            .block_two, .block_two_semicolon, .block, .block_semicolon => {
                // `blk: { ... break :blk &list.items[i]; }`
                const label: []const u8 = labelOf(ast, node) orelse return holds_nothing;
                var values: ArrayList(Index) = .empty;
                try collectBreaks(p.arena, ast, node, label, &values);
                return p.heldByAny(in, values.items);
            },
            .call_one, .call_one_comma, .call, .call_comma => return p.heldByCall(in, node),
            .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                return p.heldBy(in, castOf(ast, node) orelse return holds_nothing);
            },
            else => return holds_nothing,
        }
    }

    /// `held` by a value that is put into the field `name` of a struct.
    fn inField(p: *Program, held: []const Held, name: u32) Oom![]const Held {
        const in_struct: []Held = try p.arena.dupe(Held, held);
        for (in_struct) |*one| {
            one.field = one.field orelse name;
        }
        return in_struct;
    }

    /// What the field `name` of a struct holds, when the struct holds `held`.
    fn outOfField(p: *Program, held: []const Held, name: u32) Oom![]const Held {
        var of_field: ArrayList(Held) = .empty;
        for (held) |one| {
            if (one.field == null or one.field.? == name) {
                try of_field.append(p.arena, .{ .into = one.into });
            }
        }
        return of_field.items;
    }

    fn heldByAny(p: *Program, in: *Container, nodes: []const Index) Oom![]const Held {
        var held: []const Held = holds_nothing;
        for (nodes) |node| {
            held = try p.bothHeld(held, try p.heldBy(in, node));
        }
        return held;
    }

    /// The lists in whose memory the place `node` lies: `list.items[i].name`. None when it lies elsewhere, on the stack
    /// for example, or when it can't be told.
    fn heldByPlace(p: *Program, in: *Container, node: Index) Oom![]const Held {
        const ast: *const Ast = in.file.ast;
        const tag: Ast.Node.Tag = ast.nodeTag(node);
        const data: Ast.Node.Data = ast.nodeData(node);
        const around: Index = switch (tag) {
            .array_access => data.node_and_node[0],
            .field_access => data.node_and_token[0],
            .slice_open, .slice, .slice_sentinel => ast.fullSlice(node).?.ast.sliced,
            .deref => return p.heldBy(in, data.node),
            .unwrap_optional, .grouped_expression => return p.heldByPlace(in, data.node_and_token[0]),
            else => return holds_nothing,
        };
        const around_type: TypeId = try p.typeOf(in, around);
        const is_entry: bool = p.typeAt(p.withoutOptional(around_type)) == .entry;
        const leads_away: bool = is_entry or p.isReference(around_type);
        return if (leads_away) p.heldBy(in, around) else p.heldByPlace(in, around);
    }

    /// What the variable points into when it is declared.
    fn heldAtFirst(p: *Program, id: VariableId) Oom![]const Held {
        const v: Variable = p.variableAt(id).*;
        switch (v.how) {
            .parameter => return p.arena.dupe(Held, &.{.{ .into = .{ .by_parameter = v.position } }}),
            .constant, .changing => return p.heldBy(v.container, v.from orelse return holds_nothing),
            .loop_pointer, .payload => return p.heldBy(v.container, v.from.?),
            .payload_pointer, .prong_pointer => return p.heldByPlace(v.container, v.from.?),
            .loop_item, .prong, .other => return holds_nothing,
        }
    }

    /// What the variable points into at any time.
    fn heldByVariable(p: *Program, id: VariableId) Oom![]const Held {
        if (p.variableAt(id).held) |known| {
            return known;
        }
        p.variableAt(id).held = holds_nothing;
        const in: *Container = p.variableAt(id).container;
        const ast: *const Ast = in.file.ast;
        var found: []const Held = try p.heldAtFirst(id);
        found = try p.bothHeld(found, try p.heldByAny(in, p.variableAt(id).assigned.items));
        for (p.variableAt(id).assigned_to_fields.items) |assignment| {
            const target: Index, const value: Index = ast.nodeData(assignment).node_and_node;
            if (try p.isWithin(in, target)) {
                const field: u32 = try p.nameId(ast.tokenSlice(ast.lastToken(target)));
                found = try p.bothHeld(found, try p.inField(try p.heldBy(in, value), field));
            }
        }
        p.variableAt(id).held = found;
        return found;
    }

    fn heldByCall(p: *Program, in: *Container, node: Index) Oom![]const Held {
        const ast: *const Ast = in.file.ast;
        if (try p.calledIn(in, node)) |called| {
            var held: []const Held = holds_nothing;
            const returned: []const Held = try p.heldByReturned(called.function);
            if (returned.len == 0) {
                return holds_nothing;
            }
            const arguments: []const Place = try p.placesOf(in, called.arguments);
            for (returned) |by_callee| {
                switch (by_callee.into) {
                    .by_parameter => |position| {
                        if (position < called.arguments.len) {
                            const handed: []const Held = try p.heldBy(in, called.arguments[position]);
                            const kept_in: ?u32 = by_callee.field;
                            held = try p.bothHeld(held, if (kept_in) |name| try p.inField(handed, name) else handed);
                        }
                    },
                    .list => |list| {
                        const here: Place = .{
                            .kind = try p.rerooted(list.kind, arguments, .kind),
                            .path = try p.rerooted(list.path, arguments, .path),
                        };
                        if (here.kind != .unknown) {
                            const one: Held = .{ .into = .{ .list = here }, .field = by_callee.field };
                            held = try p.bothHeld(held, try p.arena.dupe(Held, &.{one}));
                        }
                    },
                }
            }
            return held;
        }
        var buffer: [1]Index = undefined;
        const callee: Index = ast.fullCall(&buffer, node).?.ast.fn_expr;
        if (ast.nodeTag(callee) != .field_access) {
            return holds_nothing;
        }
        const object: Index, const name_token: u32 = ast.nodeData(callee).node_and_token;
        return switch (p.typeAt(p.thing(try p.typeOf(in, object)))) {
            .list, .map => {
                const gives_pointer: bool = methodNamed(ast.tokenSlice(name_token)).gives_pointer;
                return if (gives_pointer) p.heldIn(in, object) else holds_nothing;
            },
            .iterator, .item_iterator => p.heldBy(in, object),
            else => holds_nothing,
        };
    }

    /// What a function's result points into, by the function's own names.
    fn heldByReturned(p: *Program, function: *Function) Oom![]const Held {
        if (function.returned_held) |known| {
            return known;
        }
        function.returned_held = holds_nothing;
        // At any time, not only where a walk is just now.
        const walk: ?*Walk = p.walk;
        p.walk = null;
        defer p.walk = walk;
        function.returned_held = try p.heldByAny(function.container, function.returned.items);
        return function.returned_held.?;
    }

    // ---- What a call may change ----

    /// The function that a value like `onContact` or `&Recorder.onContact` names.
    fn functionOf(p: *Program, in: *Container, node: Index) Oom!?*Function {
        switch (in.file.ast.nodeTag(node)) {
            .identifier, .field_access, .address_of => {},
            else => return null,
        }
        const found: Type = p.typeAt(p.thing(try p.typeOf(in, node)));
        return if (found == .function) found.function else null;
    }

    fn keepFunction(p: *Program, name: []const u8, kept: KeptFunction) Oom!void {
        const same_name: *ArrayList(KeptFunction) =
            (try p.kept_functions.getOrPutValue(p.arena, name, .empty)).value_ptr;
        for (same_name.items) |known| {
            if (std.meta.eql(known, kept)) {
                return;
            }
        }
        try same_name.append(p.arena, kept);
    }

    /// Tells `node`, when it is a literal without a type of its own (`.{ ... }`), and the literals in it, which type is
    /// expected there.
    fn expectType(p: *Program, in: *Container, node: Index, expected: TypeId) Oom!void {
        const ast: *const Ast = in.file.ast;
        const found: Type = p.typeAt(p.thing(expected));
        switch (ast.nodeTag(node)) {
            .address_of => return p.expectType(in, ast.nodeData(node).node, expected),
            .struct_init_dot_two, .struct_init_dot_two_comma, .struct_init_dot, .struct_init_dot_comma => {},
            else => return,
        }
        if (found != .container) {
            return;
        }
        in.file.types[@backingInt(node)] = p.thing(expected);
        var buffer: [2]Index = undefined;
        for (ast.fullStructInit(&buffer, node).?.ast.fields) |value| {
            const name: []const u8 = ast.tokenSlice(ast.firstToken(value) - 2);
            const member: Member = found.container.members.get(name) orelse continue;
            if (member == .field) {
                try p.expectType(in, value, try p.typeNamed(found.container, member.field));
            }
        }
    }

    /// Tells the literals that are given to a variable, returned, or handed to a function which type they have.
    fn typeLiterals(p: *Program) Oom!void {
        for (p.typed_values.items) |value| {
            try p.expectType(value.container, value.node, try p.typeNamed(value.container, value.type_node));
        }
        for (p.functions.items) |function| {
            const in: *Container = function.container;
            for (function.calls.items) |node| {
                const called: Called = try p.calledIn(in, node) orelse continue;
                for (called.function.parameters, 0..) |parameter, i| {
                    if (i < called.arguments.len) {
                        const expected: TypeId = try p.typeNamed(called.function.container, parameter.type_node);
                        try p.expectType(in, called.arguments[i], expected);
                    }
                }
            }
        }
    }

    /// The struct that `node` is or points at, when it can be told.
    fn structOf(p: *Program, in: *Container, node: Index) Oom!?*Container {
        const found: Type = p.typeAt(p.thing(try p.typeOf(in, node)));
        return if (found == .container) found.container else null;
    }

    /// Notes which functions are put into fields, and which are handed in for a parameter.
    fn findKeptFunctions(p: *Program) Oom!void {
        for (p.literals.items) |literal| {
            const in: *Container = literal.container;
            const ast: *const Ast = in.file.ast;
            var buffer: [2]Index = undefined;
            for (ast.fullStructInit(&buffer, literal.node).?.ast.fields) |value| {
                const function: *Function = try p.functionOf(in, value) orelse continue;
                const holder: ?*Container = try p.structOf(in, literal.node);
                const name: []const u8 = ast.tokenSlice(ast.firstToken(value) - 2);
                try p.keepFunction(name, .{ .function = function, .holder = holder });
            }
        }
        for (p.functions.items) |function| {
            const in: *Container = function.container;
            const ast: *const Ast = in.file.ast;
            for (function.assignments.items) |assignment| {
                const target: Index, const value: Index = ast.nodeData(assignment).node_and_node;
                if (ast.nodeTag(target) != .field_access) {
                    continue;
                }
                const object: Index, const name_token: u32 = ast.nodeData(target).node_and_token;
                if (try p.functionOf(in, value)) |kept| {
                    const holder: ?*Container = try p.structOf(in, object);
                    try p.keepFunction(ast.tokenSlice(name_token), .{ .function = kept, .holder = holder });
                }
            }
            for (function.calls.items) |node| {
                var buffer: [1]Index = undefined;
                for (ast.fullCall(&buffer, node).?.ast.params) |argument| {
                    const handed: *Function = try p.functionOf(in, argument) orelse continue;
                    const called: Called = try p.calledIn(in, node) orelse break;
                    for (called.function.parameters, 0..) |parameter, i| {
                        const is_it: bool = i < called.arguments.len and called.arguments[i] == argument;
                        const variable: VariableId = parameter.variable;
                        if (is_it and variable != .none) {
                            const known: *ArrayList(*Function) =
                                (try p.handed_functions.getOrPutValue(p.arena, variable, .empty)).value_ptr;
                            try known.append(p.arena, handed);
                        }
                    }
                }
            }
        }
    }

    /// The functions that a call through a pointer may call: `callee` is what stands before the parentheses.
    fn pointedAt(p: *Program, in: *Container, callee: Index) Oom![]const *Function {
        const ast: *const Ast = in.file.ast;
        const data: Ast.Node.Data = ast.nodeData(callee);
        switch (ast.nodeTag(callee)) {
            .unwrap_optional, .grouped_expression => return p.pointedAt(in, data.node_and_token[0]),
            .deref => return p.pointedAt(in, data.node),
            .@"orelse" => return p.pointedAt(in, data.node_and_node[0]),
            .field_access => {
                const object: Index, const name_token: u32 = data.node_and_token;
                const name: []const u8 = ast.tokenSlice(name_token);
                const same_name: ArrayList(KeptFunction) = p.kept_functions.get(name) orelse return &.{};
                const holder: ?*Container = try p.structOf(in, object);
                const is_field: bool = if (holder) |container|
                    container.members.get(name) != null
                else
                    try p.typeOf(in, object) == .unknown and !eql(u8, name, "init") and !eql(u8, name, "deinit");
                if (!is_field) {
                    return &.{};
                }
                var pointed_at: ArrayList(*Function) = .empty;
                for (same_name.items) |kept| {
                    if (holder == null or kept.holder == null or holder == kept.holder) {
                        try pointed_at.append(p.arena, kept.function);
                    }
                }
                return pointed_at.items;
            },
            .identifier => {
                const id: VariableId = in.file.variables[@backingInt(callee)];
                if (id == .none) {
                    return &.{};
                }
                const v: Variable = p.variableAt(id).*;
                if (v.how == .parameter) {
                    return if (p.handed_functions.get(id)) |handed| handed.items else &.{};
                }
                const is_followed: bool = v.how == .constant or v.how == .payload;
                return if (is_followed and v.from != null) p.pointedAt(v.container, v.from.?) else &.{};
            },
            else => return &.{},
        }
    }

    /// Notes that `function` may change `change.list`, for whoever calls it. What only the function itself can see is
    /// left out.
    fn addChange(p: *Program, function: *Function, change: Change) Oom!void {
        var list: Place = change.list;
        const path: Path = p.pathAt(list.path);
        if (p.pathAt(path.root).step == .variable) {
            if (path.head == path.root) {
                return;
            }
            // Its own variable has led it to something of others.
            list.path = .unknown;
        }
        const kind_root: Step = p.pathAt(p.pathAt(list.kind).root).step;
        if (list.kind == .unknown or kind_root == .variable) {
            return;
        }
        if (p.change_ids.contains(.{ .function = function, .list = .{ .kind = list.kind } })) {
            return;
        }
        const of_one_kind: OfOneKind = .{ .function = function, .kind = list.kind };
        const count: *u8 = (try p.kind_counts.getOrPutValue(p.arena, of_one_kind, 0)).value_ptr;
        if (count.* == most_of_a_kind) {
            list.path = .unknown;
        }
        const change_id: ChangeId = .{ .function = function, .list = list };
        const known: @TypeOf(p.change_ids).GetOrPutResult = try p.change_ids.getOrPut(p.arena, change_id);
        if (known.found_existing) {
            return;
        }
        count.* += 1;
        var noted: Change = change;
        noted.list = list;
        try function.changes.append(p.arena, noted);
        if (!function.is_queued) {
            function.is_queued = true;
            try p.queue.append(p.arena, function);
        }
    }

    /// Notes a change that `function` makes itself.
    fn addOwnChange(
        p: *Program,
        function: *Function,
        list: Place,
        how: How,
        node: Index,
    ) Oom!void {
        if (list.kind == .unknown) {
            return;
        }
        const change: Change = .{ .list = list, .how = how, .node = node, .by = null };
        try function.own_changes.append(p.arena, change);
        try p.addChange(function, change);
    }

    fn addCall(
        p: *Program,
        caller: *Function,
        node: Index,
        callee: *Function,
        arguments: []const Index,
    ) Oom!void {
        const call: *Call = try p.arena.create(Call);
        call.* = .{ .caller = caller, .node = node, .callee = callee, .arguments = arguments };
        try caller.known_calls.append(p.arena, call);
        try callee.callers.append(p.arena, call);
    }

    /// Whether `node` is a list or a map.
    fn isList(p: *Program, in: *Container, node: Index) Oom!bool {
        return switch (p.typeAt(p.thing(try p.typeOf(in, node)))) {
            .list, .map => true,
            else => false,
        };
    }

    /// Notes what `function` changes itself, and which functions it calls.
    fn scan(p: *Program, function: *Function) Oom!void {
        const in: *Container = function.container;
        const ast: *const Ast = in.file.ast;
        for (function.calls.items) |node| {
            var buffer: [1]Index = undefined;
            const call: Ast.full.Call = ast.fullCall(&buffer, node).?;
            if (try p.calledIn(in, node)) |called| {
                try p.addCall(function, node, called.function, called.arguments);
                const gives_pointer: bool = (try p.heldByReturned(called.function)).len > 0;
                function.looks_into_lists = function.looks_into_lists or gives_pointer;
                continue;
            }
            const callee: Index = call.ast.fn_expr;
            const name: []const u8 = ast.tokenSlice(ast.lastToken(callee));
            if (ast.nodeTag(callee) == .field_access) {
                const object: Index, _ = ast.nodeData(callee).node_and_token;
                if (try p.isList(in, object)) {
                    const method: Method = methodNamed(name);
                    function.looks_into_lists = function.looks_into_lists or method.gives_pointer;
                    if (method.change) |how| {
                        try p.addOwnChange(function, try p.placeOf(in, object), how, node);
                    }
                    continue;
                }
            }
            if (eql(u8, name, "swap") and call.ast.params.len == 3) {
                for (call.ast.params[1..]) |swapped| {
                    if (try p.isList(in, swapped)) {
                        try p.addOwnChange(function, try p.placeOf(in, swapped), .loses, node);
                    }
                }
                continue;
            }
            const arguments: []const Index = try p.arena.dupe(Index, call.ast.params);
            for (try p.pointedAt(in, callee)) |pointed_at| {
                try p.addCall(function, node, pointed_at, arguments);
            }
        }
        for (function.assignments.items) |node| {
            const target: Index, _ = ast.nodeData(node).node_and_node;
            // `list = .empty`, and `list.items.len = 3`.
            const is_length: bool = ast.nodeTag(target) == .field_access and
                eql(u8, ast.tokenSlice(ast.lastToken(target)), "len");
            const list: Index = if (is_length) listOfItems(ast, ast.nodeData(target).node_and_token[0]) orelse
                continue else target;
            if (try p.isList(in, list) and (is_length or !p.isReference(try p.typeOf(in, list)))) {
                try p.addOwnChange(function, try p.placeOf(in, list), .loses, node);
            }
        }
    }

    fn placesHanded(p: *Program, call: *Call) Oom![]const Place {
        if (call.places == null) {
            call.places = try p.placesOf(call.caller.container, call.arguments);
        }
        return call.places.?;
    }

    /// A list of the function that is called, by the names of its caller. Null when that has no name for it.
    fn toCaller(p: *Program, list: Place, call: *Call) Oom!?Place {
        const places: []const Place = try p.placesHanded(call);
        const kind: PathId = try p.rerooted(list.kind, places, .kind);
        if (kind == .unknown) {
            return null;
        }
        return .{ .kind = kind, .path = try p.rerooted(list.path, places, .path) };
    }

    /// Whether two calls of one function stand in the same caller and hand in the same objects.
    fn isRepeated(p: *Program, first: *Call, second: *Call) Oom!bool {
        if (first.caller != second.caller) {
            return false;
        }
        const places: []const Place = try p.placesHanded(first);
        const others: []const Place = try p.placesHanded(second);
        return places.len == others.len and for (places, others) |place, other| {
            if (!std.meta.eql(place, other)) {
                break false;
            }
        } else true;
    }

    /// Passes what each function changes on to those that call it, until nothing is new.
    fn passChangesOn(p: *Program) Oom!void {
        // First in, first out: the way to a change that is noted first is a short one.
        var next: usize = 0;
        while (next < p.queue.items.len) : (next += 1) {
            const callee: *Function = p.queue.items[next];
            callee.is_queued = false;
            for (callee.callers.items, 0..) |call, i| {
                // Most calls repeat the one before them: `u.text(...)`, many times in one function.
                if (i > 0 and try p.isRepeated(callee.callers.items[i - 1], call)) {
                    call.passed_on = callee.callers.items[i - 1].passed_on;
                }
                while (call.passed_on < callee.changes.items.len) : (call.passed_on += 1) {
                    const change: Change = callee.changes.items[call.passed_on];
                    const list: Place = try p.toCaller(change.list, call) orelse continue;
                    try p.addChange(call.caller, .{
                        .list = list,
                        .how = change.how,
                        .node = call.node,
                        .by = .{ .function = callee, .change = call.passed_on },
                    });
                }
            }
        }
        p.queue.clearRetainingCapacity();
    }

    // ---- What callers hand in a pointer to ----

    /// The lists behind `held`, by the names of `function`.
    fn listsOf(
        p: *Program,
        function: *const Function,
        held: []const Held,
    ) Oom![]const Pointed {
        var lists: ArrayList(Pointed) = .empty;
        for (held) |one| {
            switch (one.into) {
                .list => |list| try lists.append(p.arena, .{ .list = list }),
                .by_parameter => |position| {
                    if (position < function.parameters.len) {
                        try lists.appendSlice(p.arena, function.parameters[position].handed.items);
                    }
                },
            }
        }
        return lists.items;
    }

    /// Notes that `call` hands its callee a pointer into `list` for the parameter `position`. The callee knows the list
    /// by each argument that leads to it, or else only by its kind.
    fn handIn(p: *Program, call: *Call, position: usize, list: Place) Oom!void {
        const places: []const Place = try p.placesHanded(call);
        const parameter: *Parameter = &call.callee.parameters[position];
        var is_named: bool = false;
        for (places, 0..) |place, i| {
            if (i == position or place.path == .unknown or list.path == .unknown) {
                continue;
            }
            const start: PathId = try p.pathId(.{ .parameter = @intCast(i) });
            const path: PathId = try p.withStart(list.path, place.path, start) orelse continue;
            const kind: PathId = try p.withStart(list.kind, place.kind, start) orelse list.kind;
            is_named = true;
            try p.addHanded(call, parameter, .{ .kind = kind, .path = path });
        }
        const root: Step = p.pathAt(p.pathAt(list.kind).root).step;
        if (!is_named and (root == .any or root == .global)) {
            try p.addHanded(call, parameter, .{ .kind = list.kind });
        }
    }

    fn addHanded(p: *Program, call: *Call, parameter: *Parameter, list: Place) Oom!void {
        for (parameter.handed.items) |known| {
            if (std.meta.eql(known.list, list)) {
                return;
            }
        }
        try parameter.handed.append(p.arena, .{ .list = list, .from = call });
        if (!call.callee.is_queued) {
            call.callee.is_queued = true;
            try p.queue.append(p.arena, call.callee);
        }
    }

    /// Passes what callers hand in down to the functions they call, until nothing is new.
    fn passPointersDown(p: *Program) Oom!void {
        for (p.functions.items) |function| {
            function.is_queued = true;
        }
        try p.queue.appendSlice(p.arena, p.functions.items);
        var next: usize = 0;
        while (next < p.queue.items.len) : (next += 1) {
            const function: *Function = p.queue.items[next];
            function.is_queued = false;
            for (function.known_calls.items) |call| {
                for (call.callee.parameters, 0..) |parameter, position| {
                    if (position >= call.arguments.len) {
                        break;
                    }
                    if (parameter.variable == .none or !p.isReference(try p.typeOfVariable(parameter.variable))) {
                        continue;
                    }
                    const held: []const Held = try p.heldBy(function.container, call.arguments[position]);
                    for (try p.listsOf(function, held)) |pointed| {
                        try p.handIn(call, position, pointed.list);
                    }
                }
            }
        }
        p.queue.clearRetainingCapacity();
    }

    /// Whether a call of `function` may read a field `name`: whether it, or a function that it calls, has `.name` in
    /// it.
    fn mentions(p: *Program, function: *Function, name: u32) Oom!bool {
        const asked: Mention = .{ .function = function, .name = name };
        if (p.mentioned.get(asked)) |answer| {
            return answer;
        }
        try p.mentioned.put(p.arena, asked, false);
        var seen: AutoHashMap(*Function, void) = .empty;
        var reached: ArrayList(*Function) = .empty;
        try reached.append(p.arena, function);
        try seen.put(p.arena, function, {});
        var next: usize = 0;
        while (next < reached.items.len) : (next += 1) {
            const at: *Function = reached.items[next];
            const ast: *const Ast = at.container.file.ast;
            for (ast.firstToken(at.node) + 1..ast.lastToken(at.node)) |i| {
                const token: u32 = @intCast(i);
                const is_field: bool = ast.tokenTag(token) == .identifier and ast.tokenTag(token - 1) == .period;
                if (is_field and eql(u8, ast.tokenSlice(token), p.names.items[name])) {
                    try p.mentioned.put(p.arena, asked, true);
                    return true;
                }
            }
            for (at.known_calls.items) |call| {
                if (!seen.contains(call.callee)) {
                    try seen.put(p.arena, call.callee, {});
                    try reached.append(p.arena, call.callee);
                }
            }
        }
        return false;
    }

    // ---- When two lists are two ----

    /// Whether the path stays within a variable of the function that nothing else leads to.
    fn isOwn(p: *const Program, path: Path) bool {
        const root: Step = p.pathAt(path.root).step;
        return root == .variable and path.head == path.root and !p.variableAt(root.variable).is_shared;
    }

    /// Whether `path` ends with a field of the object that it starts at: `self.children`.
    fn isRightInRoot(path: Path) bool {
        return path.step == .field and path.step.field.of == path.root;
    }

    /// Whether two paths of `function` surely lead to two things. Two parts of one object are two things, and so are
    /// two parameters of one type, as Rust demands. What a pointer in a struct leads to can be anything of its kind.
    fn areApart(
        p: *Program,
        function: *const Function,
        first_id: PathId,
        second_id: PathId,
    ) Oom!bool {
        const first: Path = p.pathAt(first_id);
        const second: Path = p.pathAt(second_id);
        const is_first_own: bool = p.isOwn(first);
        const is_second_own: bool = p.isOwn(second);
        if (first_id == .unknown or second_id == .unknown) {
            return is_first_own or is_second_own;
        }
        if (first.head == second.head) {
            return first_id != second_id;
        }
        const first_root: Step = p.pathAt(first.root).step;
        const second_root: Step = p.pathAt(second.root).step;
        if (is_first_own or is_second_own) {
            // Another variable may keep a pointer to this one.
            const other_root: Step = if (is_first_own) second_root else first_root;
            return (is_first_own and is_second_own) or other_root != .variable;
        }
        const is_first_whole: bool = first.head == first.root;
        const is_second_whole: bool = second.head == second.root;
        if (is_first_whole and is_second_whole and first_root == .parameter and second_root == .parameter) {
            const parameters: []const Parameter = function.parameters;
            const first_type: TypeId = try p.typeOfVariable(parameters[first_root.parameter].variable);
            const second_type: TypeId = try p.typeOfVariable(parameters[second_root.parameter].variable);
            return p.thing(first_type) == p.thing(second_type);
        }
        if (is_first_whole and is_second_whole and first_root == .global and second_root == .global) {
            return true;
        }
        // A pointer that an object keeps does not lead to the object itself: `node.parent.children`, `node.children`.
        return first.root == second.root and
            ((is_first_whole and isRightInRoot(first)) or (is_second_whole and isRightInRoot(second)));
    }

    /// Whether two lists of `function` may be one.
    fn mayBeOne(
        p: *Program,
        function: *const Function,
        first: Place,
        second: Place,
    ) Oom!bool {
        return first.kind == second.kind and !try p.areApart(function, first.path, second.path);
    }

    // ---- The whole run ----

    /// Reads all files, and works out what each function may change and what its callers hand in.
    fn analyze(p: *Program) Oom!void {
        for (p.files.items) |file| {
            const name: []const u8 = std.fs.path.stem(file.source.path);
            file.top = try p.declareContainer(.root, .{ .name = name, .file = file, .outer = null });
        }
        for (p.files.items) |file| {
            var reader: Reader = .{ .program = p, .file = file, .ast = file.ast, .container = file.top };
            try reader.readContainer(file.top, .root);
        }
        try p.typeLiterals();
        try p.findKeptFunctions();
        for (p.functions.items) |function| {
            try p.scan(function);
        }
        try p.passChangesOn();
        try p.passPointersDown();
    }

    /// Makes a file known by its path, by its name, and by the name that it asks for (`//! lint:alias zm`).
    fn addFile(p: *Program, file: *File) Oom!void {
        try p.files.append(p.arena, file);
        const path: []const u8 = file.source.path;
        try p.file_of_path.put(p.arena, try std.fs.path.resolveAlloc(p.arena, &.{path}), file);
        // Where two files have one name, the module is the one in src/.
        const module: []const u8 = std.fs.path.stem(path);
        const found: @TypeOf(p.file_of_module).GetOrPutResult = try p.file_of_module.getOrPut(p.arena, module);
        if (!found.found_existing or startsWith(u8, path, "src/")) {
            found.value_ptr.* = file;
        }
    }

    // ---- In words ----

    /// `Store.tidy`, or the name alone for a function of a file.
    fn nameOf(p: *Program, function: *const Function) Oom![]const u8 {
        const container: *const Container = function.container;
        const is_in_file: bool = container.outer == null;
        return if (is_in_file) function.name else allocPrint(p.arena, "{s}.{s}", .{ container.name, function.name });
    }

    /// `game.zig:120`.
    fn whereIs(p: *Program, function: *const Function, node: Index) Oom![]const u8 {
        const file: *const File = function.container.file;
        const name: []const u8 = std.fs.path.basename(file.source.path);
        return allocPrint(p.arena, "{s}:{d}", .{ name, lineOf(file.ast, node) });
    }

    /// The list as the function would write it, and where that can't be told, the struct and field that hold it.
    fn listInWords(p: *Program, function: *const Function, list: Place) Oom![]const u8 {
        if (list.path != .unknown) {
            return allocPrint(p.arena, "`{s}`", .{try p.describe(function, list.path)});
        }
        return allocPrint(p.arena, "a `{s}`", .{try p.describe(function, list.kind)});
    }

    /// The way from a call to the line that changes the list: `Store.tidy, Store.remove (store.zig:28), then
    /// self.items.swapRemove(i) (store.zig:24)`.
    fn wayTo(p: *Program, first: Change) Oom![]const u8 {
        var way: ArrayList(u8) = .empty;
        var change: Change = first;
        while (change.by) |by| {
            const next: Change = by.function.changes.items[by.change];
            const comma: []const u8 = if (way.items.len > 0) ", " else "";
            const where: []const u8 = try p.whereIs(by.function, next.node);
            try way.print(p.arena, "{s}{s} ({s})", .{ comma, try p.nameOf(by.function), where });
            if (next.by == null) {
                const text: []const u8 = try textOf(p.arena, by.function.container.file.ast, next.node);
                try way.print(p.arena, " with `{s}`", .{text});
            }
            change = next;
        }
        return way.items;
    }

    /// A path as a person writes it: `World.enemies`.
    fn describe(p: *Program, function: *const Function, id: PathId) Oom![]const u8 {
        switch (p.pathAt(id).step) {
            .unknown => return "a list",
            .parameter => |position| {
                const has_name: bool = position < function.parameters.len and
                    function.parameters[position].variable != .none;
                return if (has_name) p.variableAt(function.parameters[position].variable).name else "a parameter";
            },
            .variable => |variable_id| return p.variableAt(variable_id).name,
            .global => |global| {
                const ast: *const Ast = global.container.file.ast;
                return ast.tokenSlice(ast.fullVarDecl(global.declaration).?.ast.mut_token + 1);
            },
            .any => |container| return container.name,
            .field => |step| {
                return allocPrint(p.arena, "{s}.{s}", .{ try p.describe(function, step.of), p.names.items[step.name] });
            },
            .item => |of| return allocPrint(p.arena, "{s}[]", .{try p.describe(function, of)}),
            .behind => |of| return p.describe(function, of),
            .cast => |cast| return allocPrint(p.arena, "{s} of {s}", .{
                try p.describe(function, cast.of), try p.describe(function, cast.to),
            }),
        }
    }
};

// ---- Each function in the order in which it runs ----

/// A variable that a walk follows, because it points into a list at some time, or a `for` that goes over a list.
const Followed = struct {
    /// `none` for a loop.
    variable: VariableId = .none,
    /// The declaration, the loop, the `if`.
    node: Index,
};

/// What a followed variable points into just now.
const Hold = struct {
    held: Held,
    lists: []const Pointed,
    /// The event that ended the pointer, counted from 1; 0 for a good one.
    ended_by: u32 = 0,
};

/// How an ended pointer is used.
const Use = union(enum) {
    variable: struct { followed: u32, at: Index },
    /// The next round of this loop.
    loop: Index,
    /// The place on the left side of an assignment, which is looked up before the right side runs.
    target: Index,
    /// An argument that is looked up before the next one runs.
    argument: Index,
};

/// A change that ends a pointer.
const Event = struct {
    change: Change,
    pointed: Pointed,
    /// Where the pointer is used after that.
    uses: ArrayList(Use) = .empty,
};

/// A pointer that is looked up and not used yet, while the rest of its expression runs.
const Pending = struct {
    use: Use,
    lists: []const Pointed,
    ended_by: u32 = 0,
};

/// What has happened to the followed pointers on the way to one point of the function. Its slices never change: a new
/// state has new ones.
const State = struct {
    /// By followed variable. Those beyond the end point nowhere.
    slots: []const []const Hold = &.{},
    /// The lists that are locked.
    locked: []const Place = &.{},
    is_reachable: bool = true,

    const never: State = .{ .is_reachable = false };

    fn holdsOf(state: State, followed: usize) []const Hold {
        return if (followed < state.slots.len) state.slots[followed] else &.{};
    }

    fn with(
        state: State,
        arena: Allocator,
        followed: usize,
        holds: []const Hold,
    ) Oom!State {
        if (holds.len == 0 and state.holdsOf(followed).len == 0) {
            return state;
        }
        const slots: [][]const Hold = try arena.alloc([]const Hold, @max(state.slots.len, followed + 1));
        for (slots, 0..) |*slot, i| {
            slot.* = if (i == followed) holds else state.holdsOf(i);
        }
        return .{ .slots = slots, .locked = state.locked, .is_reachable = state.is_reachable };
    }

    /// Both `first` and `second`; a pointer that has ended in one of them has ended.
    fn bothHolds(
        arena: Allocator,
        first: []const Hold,
        second: []const Hold,
    ) Oom![]const Hold {
        if (first.ptr == second.ptr or second.len == 0) {
            return first;
        }
        var both: ArrayList(Hold) = .empty;
        try both.appendSlice(arena, first);
        for (second) |hold| {
            for (both.items) |*known| {
                if (std.meta.eql(known.held, hold.held)) {
                    known.ended_by = if (known.ended_by != 0) known.ended_by else hold.ended_by;
                    break;
                }
            } else {
                try both.append(arena, hold);
            }
        }
        return both.items;
    }

    /// What may have happened where two ways meet.
    fn orElse(first: State, arena: Allocator, second: State) Oom!State {
        if (!first.is_reachable or !second.is_reachable) {
            return if (first.is_reachable) first else second;
        }
        var both: State = first;
        for (second.slots, 0..) |holds, i| {
            const joined: []const Hold = try bothHolds(arena, first.holdsOf(i), holds);
            if (joined.ptr != first.holdsOf(i).ptr or joined.len != first.holdsOf(i).len) {
                both = try both.with(arena, i, joined);
            }
        }
        // A list is locked where it is on both ways.
        both.locked = if (first.locked.len <= second.locked.len) first.locked else second.locked;
        return both;
    }

    fn isAs(first: State, second: State) bool {
        if (first.is_reachable != second.is_reachable) {
            return false;
        }
        for (0..@max(first.slots.len, second.slots.len)) |i| {
            const holds: []const Hold = first.holdsOf(i);
            const others: []const Hold = second.holdsOf(i);
            if (holds.len != others.len) {
                return false;
            }
            for (holds, others) |hold, other| {
                if (hold.ended_by != other.ended_by or !std.meta.eql(hold.held, other.held)) {
                    return false;
                }
            }
        }
        return true;
    }
};

/// A block, a loop or a `switch` that the walk is in.
const Frame = struct {
    const Deferred = struct { node: Index, is_for_errors: bool };

    label: ?[]const u8 = null,
    kind: enum { block, loop, choice },
    /// What has happened where a `break` leaves it, and where a `continue` begins the next round.
    left: State = .never,
    again: State = .never,
    deferred: ArrayList(Deferred) = .empty,
};

const Walk = struct {
    p: *Program,
    /// For what lives as long as the walk of one function.
    arena: Allocator,
    function: *Function,
    in: *Container,
    ast: *const Ast,
    followed: ArrayList(Followed) = .empty,
    followed_variables: AutoHashMap(VariableId, u32) = .empty,
    followed_loops: AutoHashMap(Index, u32) = .empty,
    changes_at: AutoHashMap(Index, []const Change) = .empty,
    events: ArrayList(Event) = .empty,
    state: State = .{},
    frames: ArrayList(Frame) = .empty,
    pending: ArrayList(Pending) = .empty,
    /// Whether a `defer` uses a followed pointer: only then does it matter where a `try` leaves.
    has_late_use: bool = false,

    /// A loop is gone through until nothing new happens in it. This is where that is given up.
    const most_rounds: usize = 16;

    fn run(w: *Walk) Oom!void {
        const p: *Program = w.p;
        for (w.function.first_variable..w.function.variables_end) |i| {
            const id: VariableId = @fromBackingInt(@intCast(i));
            if (p.variableAt(id).container != w.in) {
                continue;
            }
            if ((try p.listsOf(w.function, try p.heldByVariable(id))).len > 0) {
                try w.followed_variables.put(w.arena, id, @intCast(w.followed.items.len));
                try w.followed.append(w.arena, .{ .variable = id, .node = p.variableAt(id).node });
            }
        }
        if (w.followed.items.len == 0 and !w.function.looks_into_lists) {
            return;
        }
        // From here on a variable holds what the state says it does.
        p.walk = w;
        defer p.walk = null;
        for (w.followed.items, 0..) |followed, i| {
            if (p.variableAt(followed.variable).how == .parameter) {
                try w.begin(i);
            }
        }
        try w.go(w.function.body);
    }

    /// Whether the function changes a list at all, itself or by what it calls. Most do not, and need no walk.
    fn changesLists(function: *const Function) bool {
        if (function.own_changes.items.len > 0) {
            return true;
        }
        return for (function.known_calls.items) |call| {
            if (call.callee.changes.items.len > 0) {
                break true;
            }
        } else false;
    }

    // ---- What happens to the pointers ----

    /// What the variable points into at this point of the walk. Null for one that is not followed.
    fn heldNow(w: *Walk, id: VariableId) Oom!?[]const Held {
        const followed: u32 = w.followed_variables.get(id) orelse return null;
        const holds: []const Hold = w.state.holdsOf(followed);
        const held: []Held = try w.arena.alloc(Held, holds.len);
        for (held, holds) |*one, hold| {
            one.* = hold.held;
        }
        return held;
    }

    /// The followed variable or loop has a new value, which points into `held`.
    fn give(w: *Walk, followed: usize, held: []const Held) Oom!void {
        var holds: ArrayList(Hold) = .empty;
        for (held) |one| {
            const lists: []const Pointed = try w.p.listsOf(w.function, &.{one});
            if (lists.len > 0) {
                try holds.append(w.arena, .{ .held = one, .lists = lists });
            }
        }
        w.state = try w.state.with(w.arena, followed, holds.items);
    }

    /// The followed variable has the value that it is declared with.
    fn begin(w: *Walk, followed: usize) Oom!void {
        try w.give(followed, try w.p.heldAtFirst(w.followed.items[followed].variable));
    }

    /// The variables that `node` declares have their first value: a declaration, or what a loop or a branch hands out.
    fn beginAt(w: *Walk, node: Index) Oom!void {
        for (w.followed.items, 0..) |followed, i| {
            if (followed.node == node and followed.variable != .none) {
                try w.begin(i);
            }
        }
    }

    /// The followed variable that `node` names.
    fn followedAt(w: *const Walk, node: Index) ?u32 {
        if (w.ast.nodeTag(node) != .identifier) {
            return null;
        }
        return w.followed_variables.get(w.in.file.variables[@backingInt(node)]);
    }

    /// Notes that a pointer is used which `event` has ended: each variable once, where it is used first.
    fn noteUse(w: *Walk, event: u32, use: Use) Oom!void {
        const uses: *ArrayList(Use) = &w.events.items[event - 1].uses;
        for (uses.items) |known| {
            const is_known: bool = switch (use) {
                .variable => |variable| known == .variable and known.variable.followed == variable.followed,
                else => std.meta.eql(known, use),
            };
            if (is_known) {
                return;
            }
        }
        try uses.append(w.arena, use);
    }

    /// Notes a use of the followed variable at `at`. For a struct with pointers in it, only the one in its field
    /// `field` counts when one is named, and only what `reader` may read when the struct is handed to that function.
    fn useVariable(
        w: *Walk,
        followed: u32,
        at: Index,
        field: ?u32,
        reader: ?*Function,
    ) Oom!void {
        for (w.state.holdsOf(followed)) |hold| {
            if (hold.ended_by == 0) {
                continue;
            }
            if (hold.held.field) |holder| {
                const is_other: bool = field != null and field.? != holder;
                if (is_other or (reader != null and !try w.p.mentions(reader.?, holder))) {
                    continue;
                }
            }
            try w.noteUse(hold.ended_by, .{ .variable = .{ .followed = followed, .at = at } });
        }
    }

    /// The changes that the call or assignment `node` may make, by this function's names.
    fn changesAt(w: *Walk, node: Index) Oom![]const Change {
        if (w.changes_at.get(node)) |known| {
            return known;
        }
        var changes: ArrayList(Change) = .empty;
        for (w.function.own_changes.items) |change| {
            if (change.node == node) {
                try changes.append(w.arena, change);
            }
        }
        for (w.function.known_calls.items) |call| {
            if (call.node != node) {
                continue;
            }
            for (call.callee.changes.items, 0..) |change, i| {
                try changes.append(w.arena, .{
                    .list = try w.p.toCaller(change.list, call) orelse continue,
                    .how = change.how,
                    .node = node,
                    .by = .{ .function = call.callee, .change = @intCast(i) },
                });
            }
        }
        try w.changes_at.put(w.arena, node, changes.items);
        return changes.items;
    }

    /// Whether the list is locked just now: this one, or one of its kind when it can't be told which it is.
    fn isLocked(w: *const Walk, list: Place) bool {
        for (w.state.locked) |locked| {
            const is_told: bool = locked.path != .unknown and list.path != .unknown;
            if (if (is_told) locked.path == list.path else locked.kind == list.kind) {
                return true;
            }
        }
        return false;
    }

    /// `list.lockPointers()` or `list.unlockPointers()`.
    fn setLocked(w: *Walk, list: Place, is_locked: bool) Oom!void {
        var locked: ArrayList(Place) = .empty;
        for (w.state.locked) |known| {
            if (!std.meta.eql(known, list)) {
                try locked.append(w.arena, known);
            }
        }
        if (is_locked) {
            try locked.append(w.arena, list);
        }
        w.state.locked = locked.items;
    }

    fn isLetPass(w: *const Walk, node: Index) bool {
        const lines: []const u32 = w.in.file.source.lines_let_pass;
        return lines.len > 0 and indexOfScalar(u32, lines, lineOf(w.ast, node)) != null;
    }

    /// The event that one of `changes` is for a pointer into `lists`, or 0 when it leaves the pointer alone.
    fn eventFor(w: *Walk, lists: []const Pointed, changes: []const Change) Oom!u32 {
        for (lists) |pointed| {
            for (changes) |change| {
                if (!try w.p.mayBeOne(w.function, pointed.list, change.list)) {
                    continue;
                }
                if (change.by != null and w.isLocked(pointed.list)) {
                    continue;
                }
                for (w.events.items, 1..) |known, event| {
                    if (known.change.node == change.node and std.meta.eql(known.pointed.list, pointed.list)) {
                        return @intCast(event);
                    }
                }
                if (w.isLetPass(change.node)) {
                    return 0;
                }
                try w.events.append(w.arena, .{ .change = change, .pointed = pointed });
                return @intCast(w.events.items.len);
            }
        }
        return 0;
    }

    /// Ends the pointers into the lists that the call or assignment `node` may change.
    fn endPointers(w: *Walk, node: Index) Oom!void {
        const changes: []const Change = try w.changesAt(node);
        if (changes.len == 0) {
            return;
        }
        for (w.state.slots, 0..) |holds, i| {
            for (holds, 0..) |hold, k| {
                const event: u32 = if (hold.ended_by == 0) try w.eventFor(hold.lists, changes) else 0;
                if (event != 0) {
                    const ended: []Hold = try w.arena.dupe(Hold, w.state.holdsOf(i));
                    ended[k].ended_by = event;
                    w.state = try w.state.with(w.arena, i, ended);
                }
            }
        }
        for (w.pending.items) |*pending| {
            if (pending.ended_by == 0) {
                pending.ended_by = try w.eventFor(pending.lists, changes);
            }
        }
    }

    /// Follows a pointer that is looked up now and used when its whole expression has run.
    fn expectUse(w: *Walk, use: Use, held: []const Held) Oom!void {
        if (held.len == 0) {
            return;
        }
        const lists: []const Pointed = try w.p.listsOf(w.function, held);
        if (lists.len > 0) {
            try w.pending.append(w.arena, .{ .use = use, .lists = lists });
        }
    }

    /// The expression has run: what was looked up since `mark` is used.
    fn settle(w: *Walk, mark: usize) Oom!void {
        for (w.pending.items[mark..]) |pending| {
            if (pending.ended_by != 0 and w.state.is_reachable) {
                try w.noteUse(pending.ended_by, pending.use);
            }
        }
        w.pending.shrinkRetainingCapacity(mark);
    }

    // ---- The order in which a function runs ----

    fn goAll(w: *Walk, nodes: []const Index) Oom!void {
        for (nodes) |node| {
            try w.go(node);
        }
    }

    /// What is handed to `reader`: a struct whose pointer that function never reads is not used by it.
    fn goHanded(w: *Walk, node: Index, reader: ?*Function) Oom!void {
        const named: Index = if (w.ast.nodeTag(node) == .address_of) w.ast.nodeData(node).node else node;
        const followed: u32 = w.followedAt(named) orelse return w.go(node);
        if (w.state.is_reachable) {
            try w.useVariable(followed, named, null, reader);
        }
    }

    /// `values` one after the other, and then all of them used: arguments, or the fields of a literal.
    fn goThenUse(w: *Walk, values: []const Index, reader: ?*Function) Oom!void {
        const mark: usize = w.pending.items.len;
        for (values) |value| {
            try w.goHanded(value, reader);
            try w.expectUse(.{ .argument = value }, try w.p.heldBy(w.in, value));
        }
        try w.settle(mark);
    }

    fn goChildren(w: *Walk, node: Index) Oom!void {
        var buffer: ChildBuffer = .{};
        var children: ChildIterator = allChildren(w.ast, node, &buffer);
        while (children.next()) |child| {
            try w.go(child);
        }
    }

    /// `node` is a name with fields after it. What stands in a followed variable itself is good for as long as the
    /// function runs: the length of a slice, what `getOrPut` found, a number beside the pointer in a struct.
    fn goField(w: *Walk, node: Index) Oom!void {
        const p: *Program = w.p;
        const object: Index, const name_token: u32 = w.ast.nodeData(node).node_and_token;
        const name: []const u8 = w.ast.tokenSlice(name_token);
        const variable: Index = fieldless(w.ast, node);
        const followed: u32 = w.followedAt(variable) orelse return w.go(object);
        if (p.typeAt(try p.typeOf(w.in, object)) == .slice and eql(u8, name, "len")) {
            return if (try p.isWithin(w.in, object)) {} else w.go(object);
        }
        if (!try p.isWithin(w.in, node)) {
            return w.go(object);
        }
        if (p.mayPoint(try p.typeOf(w.in, node))) {
            try w.useVariable(followed, variable, try p.nameId(name), null);
        }
    }

    /// Runs the defers of the frames from the innermost out to `outermost`, that one too.
    fn runDeferred(w: *Walk, outermost: usize, is_error: bool) Oom!void {
        var i: usize = w.frames.items.len;
        while (i > outermost) {
            i -= 1;
            var k: usize = w.frames.items[i].deferred.items.len;
            while (k > 0) {
                k -= 1;
                const deferred: Frame.Deferred = w.frames.items[i].deferred.items[k];
                if (is_error or !deferred.is_for_errors) {
                    try w.go(w.ast.nodeData(deferred.node).node);
                }
            }
        }
    }

    fn goBlock(w: *Walk, node: Index) Oom!void {
        try w.frames.append(w.arena, .{ .kind = .block, .label = labelOf(w.ast, node) });
        var buffer: [2]Index = undefined;
        try w.goAll(w.ast.blockStatements(&buffer, node).?);
        if (w.state.is_reachable) {
            try w.runDeferred(w.frames.items.len - 1, false);
        }
        const frame: Frame = w.frames.pop().?;
        w.state = try w.state.orElse(w.arena, frame.left);
    }

    /// The frame that a `break` or a `continue` is about.
    fn frameOf(w: *const Walk, label: ?[]const u8, is_break: bool) ?usize {
        var i: usize = w.frames.items.len;
        while (i > 0) {
            i -= 1;
            const frame: Frame = w.frames.items[i];
            const is_meant: bool = if (label) |wanted|
                frame.label != null and eql(u8, frame.label.?, wanted) and (is_break or frame.kind != .block)
            else
                frame.kind == .loop;
            if (is_meant) {
                return i;
            }
        }
        return null;
    }

    fn goJump(w: *Walk, node: Index) Oom!void {
        const is_break: bool = w.ast.nodeTag(node) == .@"break";
        const label_token: Ast.OptionalTokenIndex, const value: Ast.Node.OptionalIndex =
            w.ast.nodeData(node).opt_token_and_opt_node;
        if (value.unwrap()) |given| {
            try w.go(given);
        }
        const label: ?[]const u8 = if (label_token.unwrap()) |token| w.ast.tokenSlice(token) else null;
        const target: usize = w.frameOf(label, is_break) orelse {
            w.state = .never;
            return;
        };
        try w.runDeferred(target, false);
        const frame: *Frame = &w.frames.items[target];
        const reached: *State = if (is_break) &frame.left else &frame.again;
        reached.* = try reached.orElse(w.arena, w.state);
        w.state = .never;
    }

    /// Goes on where an error leaves the function, and comes back. What is looked up for the rest of the expression is
    /// not used on that way.
    fn goWithError(w: *Walk) Oom!void {
        const state: State = w.state;
        const pending: ArrayList(Pending) = w.pending;
        w.pending = .empty;
        try w.runDeferred(0, true);
        w.pending = pending;
        w.state = state;
    }

    /// One round of a loop's body, and what has happened when the next one begins.
    fn goRound(w: *Walk, body: Index, label_token: ?u32, left: *State) Oom!void {
        const label: ?[]const u8 = if (label_token) |token| w.ast.tokenSlice(token) else null;
        try w.frames.append(w.arena, .{ .kind = .loop, .label = label });
        try w.go(body);
        const frame: Frame = w.frames.pop().?;
        left.* = try left.orElse(w.arena, frame.left);
        w.state = try w.state.orElse(w.arena, frame.again);
    }

    /// The pointer that a `for` has into the list it goes over, followed like a variable.
    fn followedLoop(w: *Walk, node: Index, inputs: []const Index) Oom!?u32 {
        const held: []const Held = try w.p.heldByAny(w.in, inputs);
        const known: ?u32 = w.followed_loops.get(node);
        if (known == null and held.len == 0) {
            return null;
        }
        const followed: u32 = known orelse @intCast(w.followed.items.len);
        if (known == null) {
            try w.followed.append(w.arena, .{ .node = node });
            try w.followed_loops.put(w.arena, node, followed);
        }
        try w.give(followed, held);
        return followed;
    }

    fn goFor(w: *Walk, node: Index) Oom!void {
        const loop: Ast.full.For = w.ast.fullFor(node).?;
        try w.goAll(loop.ast.inputs);
        const followed: ?u32 = try w.followedLoop(node, loop.ast.inputs);
        var start: State = w.state;
        var left: State = .never;
        for (0..most_rounds) |_| {
            w.state = start;
            try w.beginAt(node);
            try w.goRound(loop.ast.then_expr, loop.label_token, &left);
            if (followed != null and w.state.is_reachable) {
                for (w.state.holdsOf(followed.?)) |hold| {
                    if (hold.ended_by != 0) {
                        try w.noteUse(hold.ended_by, .{ .loop = node });
                    }
                }
            }
            const next: State = try start.orElse(w.arena, w.state);
            if (next.isAs(start)) {
                break;
            }
            start = next;
        }
        w.state = start;
        if (loop.ast.else_expr.unwrap()) |otherwise| {
            try w.go(otherwise);
        }
        w.state = try w.state.orElse(w.arena, left);
    }

    fn goWhile(w: *Walk, node: Index) Oom!void {
        const loop: Ast.full.While = w.ast.fullWhile(node).?;
        const is_endless: bool = isNamed(w.ast, loop.ast.cond_expr, "true");
        var start: State = w.state;
        var left: State = .never;
        var over: State = .never;
        for (0..most_rounds) |_| {
            w.state = start;
            try w.go(loop.ast.cond_expr);
            if (!is_endless) {
                over = try over.orElse(w.arena, w.state);
            }
            try w.beginAt(node);
            try w.goRound(loop.ast.then_expr, loop.label_token, &left);
            if (loop.ast.cont_expr.unwrap()) |step| {
                try w.go(step);
            }
            const next: State = try start.orElse(w.arena, w.state);
            if (next.isAs(start)) {
                break;
            }
            start = next;
        }
        w.state = over;
        if (loop.ast.else_expr.unwrap()) |otherwise| {
            try w.go(otherwise);
        }
        w.state = try w.state.orElse(w.arena, left);
    }

    fn goSwitch(w: *Walk, node: Index) Oom!void {
        const choice: Ast.full.Switch = w.ast.fullSwitch(node).?;
        try w.go(choice.ast.condition);
        const label: ?[]const u8 = if (choice.label_token) |token| w.ast.tokenSlice(token) else null;
        var start: State = w.state;
        var end: State = .never;
        for (0..most_rounds) |_| {
            // `continue :label value` goes through the prongs once more.
            try w.frames.append(w.arena, .{ .kind = .choice, .label = label });
            for (choice.ast.cases) |prong| {
                w.state = start;
                try w.beginAt(prong);
                try w.go(w.ast.fullSwitchCase(prong).?.ast.target_expr);
                end = try end.orElse(w.arena, w.state);
            }
            const frame: Frame = w.frames.pop().?;
            end = try end.orElse(w.arena, frame.left);
            const next: State = try start.orElse(w.arena, frame.again);
            if (next.isAs(start)) {
                break;
            }
            start = next;
        }
        w.state = end;
    }

    fn goIf(w: *Walk, node: Index) Oom!void {
        const branch: Ast.full.If = w.ast.fullIf(node).?;
        try w.go(branch.ast.cond_expr);
        const asked: State = w.state;
        try w.beginAt(node);
        try w.go(branch.ast.then_expr);
        const then: State = w.state;
        w.state = asked;
        if (branch.ast.else_expr.unwrap()) |otherwise| {
            try w.go(otherwise);
        }
        w.state = try w.state.orElse(w.arena, then);
    }

    fn goAssign(w: *Walk, node: Index) Oom!void {
        const p: *Program = w.p;
        const target: Index, const value: Index = w.ast.nodeData(node).node_and_node;
        const followed: ?u32 = w.followedAt(fieldless(w.ast, target));
        if (w.ast.nodeTag(target) == .identifier) {
            if (isNamed(w.ast, target, "_") and w.ast.nodeTag(value) == .identifier) {
                return; // `_ = pointer;` says only that it is not used
            }
            if (w.ast.nodeTag(node) != .assign) {
                try w.go(target);
            }
            try w.go(value);
            if (followed) |changed| {
                try w.give(changed, try p.heldBy(w.in, value));
            }
        } else if (followed != null and try p.isWithin(w.in, target)) {
            // `pair.first = &list.items[0];`: the struct has a new pointer in this field, and keeps its others.
            try w.go(value);
            const field: u32 = try p.nameId(w.ast.tokenSlice(w.ast.lastToken(target)));
            var holds: ArrayList(Hold) = .empty;
            for (w.state.holdsOf(followed.?)) |hold| {
                if (hold.held.field != field) {
                    try holds.append(w.arena, hold);
                }
            }
            try w.give(followed.?, try p.inField(try p.heldBy(w.in, value), field));
            try holds.appendSlice(w.arena, w.state.holdsOf(followed.?));
            w.state = try w.state.with(w.arena, followed.?, holds.items);
        } else {
            // The place comes first, then the value: `list.items[i] = try makeOne(list);`
            const mark: usize = w.pending.items.len;
            try w.go(target);
            try w.expectUse(.{ .target = target }, try p.heldByPlace(w.in, target));
            try w.go(value);
            try w.settle(mark);
        }
        try w.endPointers(node);
    }

    /// Whether a method's call takes the address of the object before the dot.
    fn takesAddress(w: *Walk, called: ?Called, object: Index) Oom!bool {
        if (try w.p.isList(w.in, object)) {
            return true;
        }
        const parameters: []const Parameter = if (called) |known| known.function.parameters else return false;
        if (parameters.len == 0 or parameters[0].variable == .none) {
            return false;
        }
        return w.p.isReference(try w.p.typeOfVariable(parameters[0].variable));
    }

    fn goCall(w: *Walk, node: Index) Oom!void {
        const p: *Program = w.p;
        const ast: *const Ast = w.ast;
        var buffer: [1]Index = undefined;
        const call: Ast.full.Call = ast.fullCall(&buffer, node).?;
        const callee: Index = call.ast.fn_expr;
        const name: []const u8 = ast.tokenSlice(ast.lastToken(callee));
        const called: ?Called = try p.calledIn(w.in, node);
        const reader: ?*Function = if (called) |known| known.function else null;
        const mark: usize = w.pending.items.len;
        if (try p.receiverOf(w.in, callee)) |object| {
            try w.goHanded(object, reader);
            if (call.ast.params.len > 0 and try w.takesAddress(called, object)) {
                const is_pointer: bool = p.isReference(try p.typeOf(w.in, object));
                const held: []const Held = if (is_pointer)
                    try p.heldBy(w.in, object)
                else
                    try p.heldByPlace(w.in, object);
                try w.expectUse(.{ .argument = object }, held);
            }
            const is_lock: bool = eql(u8, name, "lockPointers") or eql(u8, name, "unlockPointers");
            if (is_lock and try p.isList(w.in, object)) {
                try w.setLocked(try p.placeOf(w.in, object), name[0] == 'l');
            }
        } else {
            try w.go(callee);
        }
        try w.goThenUse(call.ast.params, reader);
        try w.settle(mark);
        try w.endPointers(node);
        const never_returns: bool = if (reader) |function|
            isNamed(function.container.file.ast, function.return_type, "noreturn")
        else
            eql(u8, name, "panic") or eql(u8, name, "exit");
        if (never_returns) {
            w.state = .never;
        }
    }

    /// Whether a function that returns `value` returns an error: `error.Full`, or the one that a `catch` was given.
    fn isError(w: *const Walk, value: Index) bool {
        const id: VariableId = w.in.file.variables[@backingInt(value)];
        const is_caught: bool = id != .none and w.p.variableAt(id).how == .other;
        return w.ast.nodeTag(value) == .error_value or (w.ast.nodeTag(value) == .identifier and is_caught);
    }

    /// Whether `node` has the name of a followed variable in it.
    fn usesFollowed(w: *const Walk, node: Index) bool {
        if (w.followedAt(node) != null) {
            return true;
        }
        var buffer: ChildBuffer = .{};
        var children: ChildIterator = allChildren(w.ast, node, &buffer);
        return while (children.next()) |child| {
            if (w.usesFollowed(child)) {
                break true;
            }
        } else false;
    }

    fn go(w: *Walk, node: Index) Oom!void {
        if (!w.state.is_reachable) {
            return;
        }
        const ast: *const Ast = w.ast;
        const tag: Ast.Node.Tag = ast.nodeTag(node);
        const data: Ast.Node.Data = ast.nodeData(node);
        var two: [2]Index = undefined;
        switch (tag) {
            .identifier => {
                if (w.followedAt(node)) |followed| {
                    try w.useVariable(followed, node, null, null);
                }
            },
            .field_access => try w.goField(node),
            .simple_var_decl, .local_var_decl, .global_var_decl, .aligned_var_decl => {
                if (ast.fullVarDecl(node).?.ast.init_node.unwrap()) |value| {
                    try w.go(value);
                }
                try w.beginAt(node);
            },
            .assign,
            .assign_mul,
            .assign_div,
            .assign_mod,
            .assign_add,
            .assign_sub,
            .assign_shl,
            .assign_shl_sat,
            .assign_shr,
            .assign_bit_and,
            .assign_bit_xor,
            .assign_bit_or,
            .assign_mul_wrap,
            .assign_add_wrap,
            .assign_sub_wrap,
            .assign_mul_sat,
            .assign_add_sat,
            .assign_sub_sat,
            => try w.goAssign(node),
            .assign_destructure => {
                const destructure: Ast.full.AssignDestructure = ast.assignDestructure(node);
                try w.go(destructure.ast.value_expr);
                for (destructure.ast.variables) |target| {
                    if (w.followedAt(target)) |followed| {
                        try w.give(followed, &.{});
                    } else {
                        try w.go(target);
                    }
                }
            },
            .block_two, .block_two_semicolon, .block, .block_semicolon => try w.goBlock(node),
            .if_simple, .@"if" => try w.goIf(node),
            .while_simple, .while_cont, .@"while" => try w.goWhile(node),
            .for_simple, .@"for" => try w.goFor(node),
            .@"switch", .switch_comma => try w.goSwitch(node),
            .@"orelse", .@"catch", .bool_and, .bool_or => {
                const first: Index, const second: Index = data.node_and_node;
                try w.go(first);
                const without: State = w.state;
                try w.go(second);
                w.state = try w.state.orElse(w.arena, without);
            },
            .@"try" => {
                try w.go(data.node);
                if (w.has_late_use) {
                    try w.goWithError();
                }
            },
            .@"return" => {
                const value: ?Index = data.opt_node.unwrap();
                if (value) |given| {
                    try w.go(given);
                }
                try w.runDeferred(0, value != null and w.isError(value.?));
                w.state = .never;
            },
            .@"break", .@"continue" => try w.goJump(node),
            .unreachable_literal => w.state = .never,
            .@"defer", .@"errdefer" => {
                const frame: *Frame = &w.frames.items[w.frames.items.len - 1];
                try frame.deferred.append(w.arena, .{ .node = node, .is_for_errors = tag == .@"errdefer" });
                w.has_late_use = w.has_late_use or w.usesFollowed(data.node);
            },
            .call_one, .call_one_comma, .call, .call_comma => try w.goCall(node),
            .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                try w.goThenUse(ast.builtinCallParams(&two, node).?, null);
                if (eql(u8, ast.tokenSlice(ast.nodeMainToken(node)), "@panic")) {
                    w.state = .never;
                }
            },
            .struct_init_one,
            .struct_init_one_comma,
            .struct_init_dot_two,
            .struct_init_dot_two_comma,
            .struct_init_dot,
            .struct_init_dot_comma,
            .struct_init,
            .struct_init_comma,
            => try w.goThenUse(ast.fullStructInit(&two, node).?.ast.fields, null),
            .array_init_one,
            .array_init_one_comma,
            .array_init_dot_two,
            .array_init_dot_two_comma,
            .array_init_dot,
            .array_init_dot_comma,
            .array_init,
            .array_init_comma,
            => try w.goThenUse(ast.fullArrayInit(&two, node).?.ast.elements, null),
            else => {
                if (!isContainerTag(tag)) {
                    try w.goChildren(node);
                }
            },
        }
    }

    // ---- What it has found ----

    /// `use` as the end of a sentence about the list that a call changes.
    fn useInWords(w: *Walk, event: Event, use: Use) Oom![]const u8 {
        const arena: Allocator = w.arena;
        const call_line: u32 = lineOf(w.ast, event.change.node);
        switch (use) {
            .variable => |variable| {
                const name: []const u8 = w.p.variableAt(w.followed.items[variable.followed].variable).name;
                const handed_in: []const u8 = if (event.pointed.from) |call|
                    try allocPrint(arena, ", handed in at {s},", .{try w.p.whereIs(call.caller, call.node)})
                else
                    "";
                const line: u32 = lineOf(w.ast, variable.at);
                const again: []const u8 = if (line == call_line)
                    "used after the call in the same line"
                else
                    try allocPrint(arena, "used after that in line {d}", .{line});
                return allocPrint(arena, "`{s}`{s} points into it and is {s}", .{ name, handed_in, again });
            },
            .loop => |loop| return allocPrint(arena, "the loop of line {d} goes over it and goes on after that", .{
                lineOf(w.ast, loop),
            }),
            .target => |target| return allocPrint(arena, "`{s}` on the left is looked up in it before that", .{
                try textOf(arena, w.ast, target),
            }),
            .argument => |argument| return allocPrint(arena, "`{s}` is looked up in it before that", .{
                try textOf(arena, w.ast, argument),
            }),
        }
    }

    /// Adds a finding for each change that ends a pointer which is used afterwards.
    fn report(w: *Walk, gpa: Allocator, findings: *ArrayList(Finding)) Oom!void {
        for (w.events.items) |event| {
            if (event.uses.items.len == 0) {
                continue;
            }
            const list: []const u8 = try w.p.listInWords(w.function, event.pointed.list);
            var text: ArrayList(u8) = .empty;
            const does: []const u8 = if (event.change.by == null) "this changes" else "this call may change";
            try text.print(w.arena, "{s} {s}", .{ does, list });
            for (event.uses.items, 0..) |use, i| {
                try text.print(w.arena, "{s} {s}", .{ if (i == 0) ":" else ";", try w.useInWords(event, use) });
            }
            if (event.change.by != null) {
                try text.print(w.arena, ". The way there: {s}", .{try w.p.wayTo(event.change)});
            }
            const place: Ast.Location = w.ast.tokenLocation(0, w.ast.firstToken(event.change.node));
            try findings.append(gpa, .{
                .path = w.in.file.source.path,
                .line = @intCast(place.line + 1),
                .column = @intCast(place.column + 1),
                .message = try gpa.dupe(u8, text.items),
            });
        }
    }
};

// ---- The pass ----

fn parseFile(gpa: Allocator, file: *File) void {
    file.parsed = Ast.parse(gpa, file.source.text, .{ .mode = .zig }) catch null;
}

/// Adds to `findings` each pointer into a list in `sources` that is used after a call which may have ended it.
pub fn check(
    gpa: Allocator,
    io: Io,
    sources: []const Source,
    findings: *ArrayList(Finding),
) (Oom || Io.Cancelable)!void {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();

    const files: []File = try arena.alloc(File, sources.len);
    for (files, sources) |*file, source| {
        file.* = .{ .source = source };
    }
    defer for (files) |*file| {
        if (file.parsed) |*ast| {
            ast.deinit(gpa);
        }
    };
    var group: Io.Group = .init;
    for (files) |*file| {
        group.async(io, parseFile, .{ gpa, file });
    }
    try group.await(io);

    var p: Program = try .init(arena);
    for (files) |*file| {
        file.ast = if (file.parsed) |*ast| ast else return error.OutOfMemory;
        // What does not parse is the compiler's to report.
        if (file.ast.errors.len > 0) {
            continue;
        }
        file.types = try arena.alloc(TypeId, file.ast.nodes.len);
        @memset(file.types, .unasked);
        file.variables = try arena.alloc(VariableId, file.ast.nodes.len);
        @memset(file.variables, .none);
        try p.addFile(file);
    }
    try p.analyze();

    var walk_arena: ArenaAllocator = .init(gpa);
    defer walk_arena.deinit();
    for (p.functions.items) |function| {
        const in: *Container = function.container;
        if (!in.file.source.is_checked or !Walk.changesLists(function)) {
            continue;
        }
        _ = walk_arena.reset(.retain_capacity);
        var walk: Walk = .{
            .p = &p,
            .arena = walk_arena.allocator(),
            .function = function,
            .in = in,
            .ast = in.file.ast,
        };
        try walk.run();
        try walk.report(gpa, findings);
    }
}

// ---- Tests ----

/// What the cases below are about, in a file of its own: a store whose list moves its things.
const store_source: Source = .{
    .path = "store.zig",
    .is_checked = false,
    .text =
    \\const std = @import("std");
    \\const Allocator = std.mem.Allocator;
    \\const ArrayList = std.ArrayList;
    \\
    \\pub const Thing = struct { id: u32, x: f32 = 0, tags: ArrayList(u32) = .empty };
    \\pub const IdMap = std.hash_map.Auto(u32, usize);
    \\
    \\pub const Store = struct {
    \\    gpa: Allocator,
    \\    things: ArrayList(Thing) = .empty,
    \\    by_id: IdMap = .empty,
    \\    names: ArrayList([]const u8) = .empty,
    \\
    \\    pub fn get(self: *Store, id: u32) ?*Thing {
    \\        const i: usize = self.by_id.get(id) orelse return null;
    \\        return &self.things.items[i];
    \\    }
    \\
    \\    pub fn spawn(self: *Store, id: u32) !void {
    \\        try self.things.append(self.gpa, .{ .id = id });
    \\    }
    \\
    \\    pub fn remove(self: *Store, id: u32) void {
    \\        const i: usize = self.by_id.get(id) orelse return;
    \\        _ = self.things.swapRemove(i);
    \\    }
    \\
    \\    pub fn tidy(self: *Store) void {
    \\        self.remove(3);
    \\    }
    \\
    \\    pub fn note(self: *Store, id: u32) !void {
    \\        try self.by_id.put(self.gpa, id, 0);
    \\    }
    \\
    \\    pub fn count(self: *const Store) usize {
    \\        return self.things.items.len;
    \\    }
    \\};
    ,
};

/// What each case starts with.
const case_head: []const u8 =
    \\const std = @import("std");
    \\const Allocator = std.mem.Allocator;
    \\const ArrayList = std.ArrayList;
    \\const Store = @import("store.zig").Store;
    \\const Thing = @import("store.zig").Thing;
    \\const IdMap = @import("store.zig").IdMap;
    \\
;

/// Runs the pass over `text`, and expects a finding for each line that ends with `//~`, and no other.
fn expectFindings(text: []const u8) !void {
    const gpa: Allocator = testing_allocator;
    const whole: [:0]u8 = try std.mem.concatWithSentinel(gpa, u8, &.{ case_head, text }, 0);
    defer gpa.free(whole);
    var let_pass: ArrayList(u32) = .empty;
    defer let_pass.deinit(gpa);
    var expected: ArrayList(u32) = .empty;
    defer expected.deinit(gpa);
    var lines = splitScalar(u8, whole, '\n');
    var number: u32 = 1;
    while (lines.next()) |line| : (number += 1) {
        if (endsWith(u8, line, "//~")) {
            try expected.append(gpa, number);
        }
        if (endsWith(u8, line, "// let pass")) {
            try let_pass.append(gpa, number);
        }
    }

    var findings: ArrayList(Finding) = .empty;
    defer {
        for (findings.items) |finding| {
            gpa.free(finding.message);
        }
        findings.deinit(gpa);
    }
    const case: Source = .{ .path = "case.zig", .text = whole, .lines_let_pass = let_pass.items };
    try check(gpa, std.testing.io, &.{ store_source, case }, &findings);

    var is_right: bool = findings.items.len == expected.items.len;
    for (findings.items) |finding| {
        is_right = is_right and indexOfScalar(u32, expected.items, finding.line) != null;
    }
    if (is_right) {
        return;
    }
    for (findings.items) |finding| {
        std.debug.print("found in line {d}: {s}\n", .{ finding.line, finding.message });
    }
    std.debug.print("expected in lines {any} of\n", .{expected.items});
    lines = splitScalar(u8, whole, '\n');
    number = 1;
    while (lines.next()) |line| : (number += 1) {
        std.debug.print("{d:4}  {s}\n", .{ number, line });
    }
    return error.TestUnexpectedResult;
}

test "a pointer is used after its list has changed" {
    try expectFindings(
        \\fn grown(store: *Store) !void {
        \\    const thing: *Thing = &store.things.items[0];
        \\    try store.things.append(store.gpa, .{ .id = 1 }); //~
        \\    thing.x = 1;
        \\}
        \\fn grownByAnother(store: *Store) !void {
        \\    const thing: *Thing = store.get(1) orelse return;
        \\    try store.spawn(2); //~
        \\    thing.x = 1;
        \\}
        \\fn removedTwoCallsDown(store: *Store) void {
        \\    if (store.get(1)) |thing| {
        \\        store.tidy(); //~
        \\        thing.x = 1;
        \\    }
        \\}
        \\fn slice(gpa: Allocator) !u32 {
        \\    var list: ArrayList(u32) = .empty;
        \\    try list.append(gpa, 1);
        \\    const all: []const u32 = list.items;
        \\    try list.append(gpa, 2); //~
        \\    return all[0];
        \\}
        \\fn listInAThing(store: *Store) !void {
        \\    const thing: *Thing = &store.things.items[0];
        \\    const tag: *u32 = &thing.tags.items[0];
        \\    try addTo(&thing.tags, store.gpa); //~
        \\    tag.* = 2;
        \\    thing.x = 2;
        \\}
        \\fn addTo(list: *ArrayList(u32), gpa: Allocator) !void {
        \\    try list.append(gpa, 1);
        \\}
        \\fn field(store: *Store) !void {
        \\    const thing: *Thing = &store.things.items[0];
        \\    const x: *f32 = &thing.x;
        \\    try store.spawn(4); //~
        \\    x.* = 1;
        \\}
        \\fn handedIn(store: *Store, thing: *Thing) !void {
        \\    try store.spawn(7); //~
        \\    thing.x = 3;
        \\}
        \\fn handsIn(store: *Store) !void {
        \\    try handedIn(store, &store.things.items[0]);
        \\}
    );
}

test "a pointer into a map" {
    try expectFindings(
        \\fn value(map: *std.hash_map.Auto(u32, f32), gpa: Allocator) !void {
        \\    const at: *f32 = map.getPtr(3) orelse return;
        \\    try map.put(gpa, 4, 1); //~
        \\    at.* = 1;
        \\}
        \\fn entry(store: *Store) !void {
        \\    const gop: IdMap.GetOrPutResult = try store.by_id.getOrPut(store.gpa, 3);
        \\    try store.note(4); //~
        \\    gop.value_ptr.* = 1;
        \\}
        \\fn valueOfEntry(store: *Store) !void {
        \\    const gop = try store.by_id.getOrPut(store.gpa, 3);
        \\    const at: *usize = gop.value_ptr;
        \\    try store.note(4); //~
        \\    at.* = 1;
        \\}
        \\fn iterator(store: *Store) !void {
        \\    var it: IdMap.Iterator = store.by_id.iterator();
        \\    while (it.next()) |each| {
        \\        try store.by_id.put(store.gpa, each.key_ptr.* + 1, 1); //~
        \\    }
        \\}
        \\fn found(store: *Store) !bool {
        \\    const gop: IdMap.GetOrPutResult = try store.by_id.getOrPut(store.gpa, 3);
        \\    gop.value_ptr.* = 1;
        \\    try store.note(4);
        \\    return gop.found_existing;
        \\}
    );
}

test "a loop" {
    try expectFindings(
        \\fn removes(store: *Store) void {
        \\    for (store.things.items) |*thing| {
        \\        if (thing.x > 1) {
        \\            store.remove(thing.id); //~
        \\        }
        \\    }
        \\}
        \\fn removesOne(store: *Store) void {
        \\    for (store.things.items) |*thing| {
        \\        if (thing.x > 1) {
        \\            store.remove(thing.id);
        \\            break;
        \\        }
        \\    }
        \\}
        \\fn nextRound(store: *Store) !void {
        \\    var best: *Thing = &store.things.items[0];
        \\    for (0..4) |i| {
        \\        best.x += 1;
        \\        if (i == 2) {
        \\            try store.spawn(3); //~
        \\        }
        \\    }
        \\    best = &store.things.items[0];
        \\}
        \\fn lookedUpInEachRound(store: *Store) !void {
        \\    var i: usize = 0;
        \\    while (i < store.things.items.len) : (i += 1) {
        \\        const thing: *Thing = &store.things.items[i];
        \\        thing.x = 0;
        \\        try store.spawn(5);
        \\    }
        \\}
        \\fn fromTheStartOfTheRound(store: *Store) !void {
        \\    var i: usize = 0;
        \\    while (i < store.things.items.len) : (i += 1) {
        \\        const thing: *Thing = &store.things.items[i];
        \\        if (thing.x > 0) {
        \\            try store.spawn(5); //~
        \\        }
        \\        thing.x = 0;
        \\    }
        \\}
        \\fn goesOnWithTheNext(store: *Store) void {
        \\    var i: usize = store.things.items.len;
        \\    while (i > 0) {
        \\        i -= 1;
        \\        const thing: *Thing = &store.things.items[i];
        \\        if (thing.x > 0) {
        \\            store.remove(thing.id);
        \\            continue;
        \\        }
        \\        thing.x = 0;
        \\    }
        \\}
        \\fn leavesTheOuterLoop(store: *Store) void {
        \\    outer: for (store.things.items) |*thing| {
        \\        while (true) {
        \\            store.remove(thing.id);
        \\            break :outer;
        \\        }
        \\    }
        \\}
        \\fn untilItIsLeft(store: *Store) !void {
        \\    const thing: *Thing = &store.things.items[0];
        \\    while (true) {
        \\        try store.spawn(5); //~
        \\        if (store.count() > 9) {
        \\            break;
        \\        }
        \\    }
        \\    thing.x = 1;
        \\}
        \\fn forEver(store: *Store) !void {
        \\    const thing: *Thing = &store.things.items[0];
        \\    while (true) {
        \\        try store.spawn(5);
        \\    }
        \\    thing.x = 1;
        \\}
    );
}

test "what is right" {
    try expectFindings(
        \\fn usedBefore(store: *Store) !void {
        \\    const thing: *Thing = store.get(1) orelse return;
        \\    thing.x = 2;
        \\    try store.spawn(2);
        \\}
        \\fn lookedUpAgain(store: *Store) !void {
        \\    var thing: *Thing = &store.things.items[0];
        \\    try store.spawn(3);
        \\    thing = &store.things.items[0];
        \\    thing.x = 2;
        \\}
        \\fn aCopy(store: *Store) !f32 {
        \\    const thing: Thing = store.things.items[0];
        \\    try store.spawn(3);
        \\    return thing.x;
        \\}
        \\fn theLength(store: *Store) !usize {
        \\    const things: []Thing = store.things.items;
        \\    try store.spawn(3);
        \\    return things.len;
        \\}
        \\fn anotherList(store: *Store) !void {
        \\    const thing: *Thing = &store.things.items[0];
        \\    try store.note(3);
        \\    try store.names.append(store.gpa, "a");
        \\    thing.x = 1;
        \\}
        \\fn anotherStore(gpa: Allocator) !void {
        \\    var first: Store = .{ .gpa = gpa };
        \\    var second: Store = .{ .gpa = gpa };
        \\    const thing: *Thing = first.get(1) orelse return;
        \\    try second.spawn(1);
        \\    thing.x = 1;
        \\}
        \\fn anotherParameter(store: *Store, from: *Store) !void {
        \\    for (from.things.items) |*thing| {
        \\        try store.spawn(thing.id);
        \\    }
        \\}
        \\fn roomBefore(store: *Store) !void {
        \\    try store.things.ensureUnusedCapacity(store.gpa, 1);
        \\    const thing: *Thing = &store.things.items[0];
        \\    store.things.appendAssumeCapacity(.{ .id = 1 });
        \\    thing.x = 1;
        \\}
        \\fn onAnotherWay(store: *Store, is_new: bool) !void {
        \\    const thing: *Thing = &store.things.items[0];
        \\    if (is_new) {
        \\        try store.spawn(1);
        \\        return;
        \\    }
        \\    thing.x = 1;
        \\}
        \\fn stops(store: *Store) !void {
        \\    const thing: *Thing = &store.things.items[0];
        \\    store.spawn(1) catch @panic("no memory");
        \\    unreachable;
        \\    thing.x = 1;
        \\}
        \\fn notUsed(store: *Store) !void {
        \\    const thing: *Thing = &store.things.items[0];
        \\    try store.spawn(1);
        \\    _ = thing;
        \\}
        \\fn locked(store: *Store) void {
        \\    store.things.lockPointers();
        \\    defer store.things.unlockPointers();
        \\    const thing: *Thing = &store.things.items[0];
        \\    store.tidy();
        \\    thing.x = 1;
        \\}
    );
}

test "a branch, a switch, a block with a value" {
    try expectFindings(
        \\const Kind = enum { still, grows, shrinks };
        \\fn choice(store: *Store, kind: Kind) !void {
        \\    const thing: *Thing = &store.things.items[0];
        \\    switch (kind) {
        \\        .still => {},
        \\        .grows => try store.spawn(1), //~
        \\        .shrinks => return store.tidy(),
        \\    }
        \\    thing.x = 1;
        \\}
        \\fn again(store: *Store, first: Kind) !void {
        \\    const thing: *Thing = &store.things.items[0];
        \\    state: switch (first) {
        \\        .still => thing.x = 1,
        \\        .grows => {
        \\            try store.spawn(1); //~
        \\            continue :state .still;
        \\        },
        \\        .shrinks => {},
        \\    }
        \\}
        \\fn block(store: *Store, id: u32) !void {
        \\    const thing: *Thing = found: {
        \\        if (id == 0) {
        \\            break :found &store.things.items[0];
        \\        }
        \\        break :found store.get(id) orelse return;
        \\    };
        \\    try store.spawn(1); //~
        \\    thing.x = 1;
        \\}
        \\fn eitherOne(store: *Store, id: u32) !void {
        \\    const thing: *Thing = if (id == 0) &store.things.items[0] else store.get(id).?;
        \\    try store.spawn(1); //~
        \\    thing.x = 1;
        \\}
        \\fn maybe(store: *Store) bool {
        \\    const thing: *Thing = &store.things.items[0];
        \\    store.spawn(1) catch return false; //~
        \\    thing.x = 1;
        \\    return true;
        \\}
    );
}

test "the order within one statement" {
    try expectFindings(
        \\fn makeThing(store: *Store) !Thing {
        \\    try store.spawn(1);
        \\    return .{ .id = 2 };
        \\}
        \\fn leftSide(store: *Store) !void {
        \\    store.things.items[0] = try makeThing(store); //~
        \\}
        \\fn valueFirst(store: *Store) !void {
        \\    const made: Thing = try makeThing(store);
        \\    store.things.items[0] = made;
        \\}
        \\fn both(thing: *Thing, made: Thing) void {
        \\    thing.* = made;
        \\}
        \\fn argument(store: *Store) !void {
        \\    both(&store.things.items[0], try makeThing(store)); //~
        \\}
        \\fn lastArgument(store: *Store, made: Thing) !void {
        \\    try handOn(store, made, &store.things.items[0]);
        \\}
        \\fn handOn(store: *Store, made: Thing, thing: *Thing) !void {
        \\    thing.* = made;
        \\    try store.spawn(1);
        \\}
        \\fn listInTheList(store: *Store) !void {
        \\    try store.things.items[0].tags.append(store.gpa, (try makeThing(store)).id); //~
        \\}
        \\fn errorFirst(store: *Store) !void {
        \\    const gop: IdMap.GetOrPutResult = try store.by_id.getOrPut(store.gpa, 3);
        \\    errdefer _ = store.by_id.remove(3);
        \\    if (!gop.found_existing) {
        \\        gop.value_ptr.* = try countedNew(store);
        \\    }
        \\}
        \\fn countedNew(store: *const Store) !usize {
        \\    return if (store.count() > 100) error.Full else store.count();
        \\}
    );
}

test "a defer runs where its block is left" {
    try expectFindings(
        \\fn atTheEnd(store: *Store) !void {
        \\    const thing: *Thing = &store.things.items[0];
        \\    defer thing.x = 0;
        \\    try store.spawn(1); //~
        \\}
        \\fn changesAtTheEnd(store: *Store) void {
        \\    defer store.tidy();
        \\    const thing: *Thing = &store.things.items[0];
        \\    thing.x = 0;
        \\}
        \\fn changesAtTheEndOfABlock(store: *Store) void {
        \\    const thing: *Thing = &store.things.items[0];
        \\    {
        \\        defer store.tidy(); //~
        \\        thing.x = 0;
        \\    }
        \\    thing.x = 1;
        \\}
        \\fn onlyForAnError(store: *Store) !void {
        \\    const thing: *Thing = &store.things.items[0];
        \\    errdefer store.tidy();
        \\    if (thing.x > 2) {
        \\        return error.TooFar;
        \\    }
        \\    thing.x = 1;
        \\}
        \\const View = struct {
        \\    shown: []const Thing = &.{},
        \\    fn close(self: *View) void {
        \\        self.* = undefined;
        \\    }
        \\    fn draw(self: *const View) f32 {
        \\        return self.shown[0].x;
        \\    }
        \\};
        \\fn putBack(gpa: Allocator, view: *View) !void {
        \\    var here: View = view.*;
        \\    defer here.close();
        \\    var things: ArrayList(Thing) = .empty;
        \\    defer things.deinit(gpa);
        \\    try things.append(gpa, .{ .id = 1 });
        \\    const before: []const Thing = here.shown;
        \\    defer here.shown = before;
        \\    here.shown = things.items;
        \\    _ = here.draw();
        \\}
        \\fn neverRead(gpa: Allocator) !void {
        \\    var here: View = .{};
        \\    defer here.close();
        \\    var things: ArrayList(Thing) = .empty;
        \\    defer things.deinit(gpa);
        \\    try things.append(gpa, .{ .id = 1 });
        \\    here.shown = things.items;
        \\    _ = here.draw();
        \\}
        \\fn read(gpa: Allocator) !void {
        \\    var here: View = .{};
        \\    var things: ArrayList(Thing) = .empty;
        \\    here.shown = things.items;
        \\    try things.append(gpa, .{ .id = 1 }); //~
        \\    _ = here.draw();
        \\}
    );
}

test "a pointer in a struct" {
    try expectFindings(
        \\const Pair = struct { first: *Thing, second: *u32, sum: f32 = 0 };
        \\fn literal(store: *Store, number: *u32) !void {
        \\    const pair: Pair = .{ .first = &store.things.items[0], .second = number };
        \\    try store.spawn(4); //~
        \\    pair.first.x = 1;
        \\}
        \\fn anotherField(store: *Store, number: *u32) !f32 {
        \\    const pair: Pair = .{ .first = &store.things.items[0], .second = number };
        \\    try store.spawn(4);
        \\    pair.second.* = 1;
        \\    return pair.sum;
        \\}
        \\fn newField(store: *Store, number: *u32) !void {
        \\    var pair: Pair = .{ .first = &store.things.items[0], .second = number };
        \\    try store.spawn(4);
        \\    pair.first = &store.things.items[0];
        \\    pair.first.x = 1;
        \\}
        \\fn makePair(store: *Store, number: *u32) Pair {
        \\    return .{ .first = &store.things.items[0], .second = number };
        \\}
        \\fn returned(store: *Store, number: *u32) !void {
        \\    const pair: Pair = makePair(store, number);
        \\    try store.spawn(4); //~
        \\    pair.first.x = 1;
        \\}
        \\fn takenOut(store: *Store, number: *u32) !void {
        \\    const pair: Pair = makePair(store, number);
        \\    const second: *u32 = pair.second;
        \\    const first: *Thing = pair.first;
        \\    try store.spawn(4); //~
        \\    second.* = 1;
        \\    first.x = 1;
        \\}
    );
}

test "a function that is called by a pointer" {
    try expectFindings(
        \\const Taker = struct {
        \\    to: *anyopaque,
        \\    takeFn: *const fn (to: *anyopaque, id: u32) bool,
        \\    fn take(self: Taker, id: u32) bool {
        \\        return self.takeFn(self.to, id);
        \\    }
        \\};
        \\fn takeInto(to: *anyopaque, id: u32) bool {
        \\    const store: *Store = @ptrCast(@alignCast(to));
        \\    store.spawn(id) catch return false;
        \\    return true;
        \\}
        \\fn takerOf(store: *Store) Taker {
        \\    return .{ .to = store, .takeFn = &takeInto };
        \\}
        \\fn inAField(store: *Store, taker: Taker) void {
        \\    const thing: *Thing = &store.things.items[0];
        \\    if (taker.take(3)) { //~
        \\        thing.x = 2;
        \\    }
        \\}
        \\fn each(store: *Store, visit: *const fn (*Store) void) void {
        \\    for (store.things.items) |*thing| {
        \\        if (thing.x > 0) {
        \\            visit(store); //~
        \\        }
        \\    }
        \\}
        \\fn removeOne(store: *Store) void {
        \\    store.remove(2);
        \\}
        \\fn asAnArgument(store: *Store) void {
        \\    each(store, &removeOne);
        \\}
        \\const Button = struct { onPress: ?*const fn (*Store) void = null };
        \\fn assigned(store: *Store, button: *Button) void {
        \\    button.onPress = removeOne;
        \\    const thing: *Thing = &store.things.items[0];
        \\    if (button.onPress) |press| {
        \\        press(store); //~
        \\    }
        \\    thing.x = 2;
        \\}
        \\const Key = struct { onPress: *const fn (*Store) void };
        \\fn nothing(store: *Store) void {
        \\    _ = store;
        \\}
        \\const still: Key = .{ .onPress = nothing };
        \\fn anotherStruct(store: *Store) void {
        \\    const thing: *Thing = &store.things.items[0];
        \\    still.onPress(store);
        \\    thing.x = 2;
        \\}
    );
}

test "a store with one map for each type of its values" {
    try expectFindings(
        \\const Slot = struct { map: *anyopaque };
        \\const Memory = struct {
        \\    gpa: Allocator,
        \\    slots: std.hash_map.Auto(u32, Slot) = .empty,
        \\    fn of(self: *Memory, comptime T: type, id: u32) *T {
        \\        const slot: Slot = self.slots.get(T.key).?;
        \\        const typed: *std.hash_map.Auto(u32, T) = @ptrCast(@alignCast(slot.map));
        \\        const entry = typed.getOrPut(self.gpa, id) catch @panic("no memory");
        \\        return entry.value_ptr;
        \\    }
        \\};
        \\const Scroll = struct {
        \\    y: f32 = 0,
        \\    const key: u32 = 1;
        \\};
        \\const Spring = struct {
        \\    v: f32 = 0,
        \\    const key: u32 = 2;
        \\};
        \\fn twoTypes(memory: *Memory) void {
        \\    const scroll: *Scroll = memory.of(Scroll, 7);
        \\    const spring: *Spring = memory.of(Spring, 7);
        \\    scroll.y += spring.v;
        \\}
        \\fn oneType(memory: *Memory) void {
        \\    const first: *Scroll = memory.of(Scroll, 7);
        \\    const second: *Scroll = memory.of(Scroll, 8); //~
        \\    first.y += second.y;
        \\}
    );
}

test "a call that a person has marked as right, and the next one" {
    try expectFindings(
        \\fn marked(store: *Store) !void {
        \\    const thing: *Thing = &store.things.items[0];
        \\    try store.spawn(1); // let pass
        \\    thing.x = 1;
        \\    try store.spawn(2); //~
        \\    thing.x = 2;
        \\}
    );
}

test "three real mistakes, as they stood" {
    // The headers of a sorted table: a click sorts by another column, which writes into the map of the sort orders,
    // and the headers to the right of the clicked one went on reading the order where it was before.
    try expectFindings(
        \\const Order = struct { column: u32 = 0, is_up: bool = true };
        \\const Ui = struct { gpa: Allocator, orders: std.hash_map.Auto(u32, Order) = .empty };
        \\fn sortBy(ui: *Ui, table: u32, column: u32) void {
        \\    const entry = ui.orders.getOrPut(ui.gpa, table) catch return;
        \\    entry.value_ptr.* = .{ .column = column };
        \\}
        \\fn headers(ui: *Ui, table: u32, clicked: ?u32) void {
        \\    const order: ?*const Order = if (ui.orders.getPtr(table)) |at| at else null;
        \\    for (0..4) |column| {
        \\        if (clicked == column) {
        \\            sortBy(ui, table, @intCast(column)); //~
        \\        }
        \\        if (order) |by| {
        \\            if (by.column == column) {
        \\                drawArrow(by.is_up);
        \\            }
        \\        }
        \\    }
        \\}
        \\fn drawArrow(is_up: bool) void {
        \\    _ = is_up;
        \\}
    );
    // Taking a block: where the world is full, the bag has room for one more thing only when another one goes, with
    // its body. The last body then stood in that one's place, and the block that was taken stayed in the world.
    try expectFindings(
        \\const Body = struct { id: u32, net_id: u32 };
        \\const World = struct {
        \\    bodies: ArrayList(Body) = .empty,
        \\    fn removeAt(self: *World, i: usize) void {
        \\        _ = self.bodies.swapRemove(i);
        \\    }
        \\    fn takeOne(self: *World, id: u32, into: Bag.Taker, net_id: *u32) bool {
        \\        for (self.bodies.items, 0..) |*body, i| {
        \\            if (body.id == id) {
        \\                if (!into.take(3)) { //~
        \\                    return false;
        \\                }
        \\                net_id.* = body.net_id;
        \\                self.removeAt(i);
        \\                return true;
        \\            }
        \\        }
        \\        return false;
        \\    }
        \\    fn takeAll(self: *World, into: Bag.Taker) void {
        \\        var i: usize = self.bodies.items.len;
        \\        while (i > 0) {
        \\            i -= 1;
        \\            const body: *const Body = &self.bodies.items[i];
        \\            if (into.take(3)) { //~
        \\                const net_id: u32 = body.net_id;
        \\                self.removeAt(i);
        \\                std.debug.print("{d}", .{net_id});
        \\            }
        \\        }
        \\    }
        \\};
        \\const Bag = struct {
        \\    world: *World,
        \\    const Taker = struct {
        \\        to: *anyopaque,
        \\        takeFn: *const fn (*anyopaque, u32) bool,
        \\        fn take(self: Taker, what: u32) bool {
        \\            return self.takeFn(self.to, what);
        \\        }
        \\    };
        \\    fn taker(self: *Bag) Taker {
        \\        return .{ .to = self, .takeFn = putAway };
        \\    }
        \\    fn putAway(to: *anyopaque, what: u32) bool {
        \\        const self: *Bag = @ptrCast(@alignCast(to));
        \\        self.world.removeAt(0);
        \\        return what > 0;
        \\    }
        \\};
    );
}

test "a finding says what points where, and how the call gets to the change" {
    const gpa: Allocator = testing_allocator;
    var findings: ArrayList(Finding) = .empty;
    defer {
        for (findings.items) |finding| {
            gpa.free(finding.message);
        }
        findings.deinit(gpa);
    }
    const case: Source = .{
        .path = "src/case.zig",
        .text = case_head ++
            \\fn heal(store: *Store) void {
            \\    for (store.things.items) |*thing| {
            \\        store.tidy();
            \\        thing.x = 1;
            \\    }
            \\}
        ,
    };
    var store: Source = store_source;
    store.path = "src/store.zig";
    try check(gpa, std.testing.io, &.{ store, case }, &findings);
    try expectEqual(1, findings.items.len);
    try expectEqualStrings("src/case.zig", findings.items[0].path);
    try expectEqual(9, findings.items[0].line);
    try expectEqual(9, findings.items[0].column);
    try expectEqualStrings(
        "this call may change `store.things`: `thing` points into it and is used after that in line 10; the loop of " ++
            "line 8 goes over it and goes on after that. The way there: Store.tidy (store.zig:29), Store.remove " ++
            "(store.zig:25) with `self.things.swapRemove(i)`",
        findings.items[0].message,
    );
}

/// Whether a value that a method of a list or a map returns points into it: a pointer, a slice, or what has one in it.
fn pointsInto(comptime Returned: type) bool {
    // The key of a map of strings is a string of its own.
    if (Returned == []const u8) {
        return false;
    }
    return switch (@typeInfo(Returned)) {
        .optional => |optional| pointsInto(optional.child),
        .error_union => |fallible| pointsInto(fallible.payload),
        .array => |array| pointsInto(array.child),
        .pointer => true,
        .@"struct" => |info| for (info.field_types) |Field| {
            if (pointsInto(Field)) {
                break true;
            }
        } else false,
        else => false,
    };
}

/// Whether each method of `List` that changes it is known to do so or to leave the pointers alone, and each that hands
/// out a pointer is known for that. Prints the others.
fn areMethodsKnown(comptime List: type) bool {
    var is_all_known: bool = true;
    // They change the list and leave its memory and its items where they are.
    const harmless = [_][]const u8{
        "expandToCapacity",
        "lockPointers",
        "setKey",
        "setKeyContext",
        "unlockPointers",
    };
    // They hand out the memory itself, or a list of its own.
    const givers = [_][]const u8{ "toOwned", "toManaged", "clone", "move", "promote" };
    inline for (@typeInfo(List).@"struct".decl_names) |name| {
        const type_info: std.builtin.Type = @typeInfo(@TypeOf(@field(List, name)));
        if (type_info != .@"fn" or type_info.@"fn".param_types.len == 0) {
            continue;
        }
        const receiver: type = type_info.@"fn".param_types[0] orelse continue;
        const known: Method = methodNamed(name);
        const stays: bool = indexOf(u8, name, "AssumeCapacity") != null or indexOf(u8, name, "Bounded") != null;
        const is_harmless: bool = stays or for (harmless) |one| {
            if (eql(u8, one, name)) {
                break true;
            }
        } else false;
        if (receiver == *List and !is_harmless and known.change == null) {
            std.debug.print("{s}.{s} changes the list\n", .{ @typeName(List), name });
            is_all_known = false;
        }
        const returned: type = type_info.@"fn".return_type orelse continue;
        const is_giver: bool = for (givers) |words| {
            if (startsWith(u8, name, words)) {
                break true;
            }
        } else false;
        const gives_pointer: bool = comptime pointsInto(returned);
        const is_method: bool = receiver == *List or receiver == *const List or receiver == List;
        if (is_method and !is_giver and gives_pointer != known.gives_pointer) {
            std.debug.print("{s}.{s} returns {s}\n", .{ @typeName(List), name, @typeName(returned) });
            is_all_known = false;
        }
    }
    return is_all_known;
}

test "every method of std's lists and maps that changes them is known" {
    const Pair = struct { a: u32, b: f32 };
    var is_all_known: bool = true;
    inline for (.{
        ArrayList(u32),
        std.array_list.Managed(u32),
        std.hash_map.Auto(u32, Pair),
        StringHashMap(Pair),
        std.array_hash_map.Auto(u32, Pair),
        std.array_hash_map.String(Pair),
    }) |List| {
        is_all_known = areMethodsKnown(List) and is_all_known;
    }
    try expect(is_all_known);
}
