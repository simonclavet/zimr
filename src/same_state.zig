//! same_state - ONE THING MADE AS ANOTHER OF ITS KIND IS, each in memory of its own
//!
//!     makeSame(Body, &twin, &first, &.{"replay"});  // what is done alike to both from here on goes alike in both
//!
//! For two things that the same code made with the same sizes: two bodies of one robot, a match and the copy of it that
//! looks ahead. What `from` holds is written into what `to` owns, through all of its slices and pointers. Nothing is
//! allocated and no pointer changes.
//!
//! WHO OWNS WHAT, the types say. What a slice or a pointer lets one write to is owned, and what it leads to is written;
//! where both lead to the same place, that place is shared and left as it is. What may only be read through it
//! (`[]const`) is somebody else's, or is written where its owner is met; it stays `to`'s own, and so do allocators,
//! arenas - whatever gives out memory (`allocator`) -, functions and `*anyopaque`. A type that says itself how it is
//! copied (`copyFrom`, of two pointers) is copied so. And whoever calls names the fields to leave alone, wherever they
//! are: big ones that no step reads again.
//!
//! THAT NOTHING WAS FORGOTTEN only the thing itself can tell: go on alike with both, and compare them to the bit
//! (`robot_walker_tests.zig`, "becomes").

const std = @import("std");
const zm = @import("zm");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const eql = std.mem.eql;
const testing_allocator = std.testing.allocator;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;

const assertf = zm.assertf;

fn isNamed(comptime name: []const u8, comptime names: []const []const u8) bool {
    for (names) |one| {
        if (eql(u8, name, one)) {
            return true;
        }
    }
    return false;
}

/// Whether a `T` has a function `name` of the type `Function`.
fn hasMember(comptime T: type, comptime name: []const u8, comptime Function: type) bool {
    const has_members: bool = switch (@typeInfo(T)) {
        .@"struct", .@"union" => true,
        else => false,
    };
    return has_members and @hasDecl(T, name) and @TypeOf(@field(T, name)) == Function;
}

/// Whether a `T` is an arena, or a heap, or anything else that has memory to give.
fn givesOutMemory(comptime T: type) bool {
    return hasMember(T, "allocator", fn (*T) Allocator);
}

/// What each keeps of its own, whatever the other holds (this file's head).
fn staysItsOwn(comptime T: type) bool {
    if (T == Allocator or T == Io or givesOutMemory(T)) {
        return true;
    }
    return switch (@typeInfo(T)) {
        .@"fn", .@"opaque" => true,
        .pointer => |info| info.attrs.@"const" or staysItsOwn(info.child),
        else => false,
    };
}

/// Whether there is a pointer anywhere in a `T`.
fn leadsSomewhere(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .pointer => true,
        .@"struct" => |info| for (info.field_types) |Field| {
            if (leadsSomewhere(Field)) {
                break true;
            }
        } else false,
        .@"union" => |info| for (info.field_types) |Field| {
            if (leadsSomewhere(Field)) {
                break true;
            }
        } else false,
        .array => |info| leadsSomewhere(info.child),
        .optional => |info| leadsSomewhere(info.child),
        else => false,
    };
}

/// Whether a `T` says itself how it is copied: `copyFrom(to: *T, from: *const T)`.
fn copiesItself(comptime T: type) bool {
    return hasMember(T, "copyFrom", fn (*T, *const T) void);
}

/// `path`: how one comes to it from the whole, field after field, for whoever reads what went wrong.
fn Copying(comptime left_alone: []const []const u8) type {
    return struct {
        fn copy(
            comptime T: type,
            comptime path: []const u8,
            to: *T,
            from: *const T,
        ) void {
            if (comptime staysItsOwn(T)) {
                return;
            }
            if (comptime !leadsSomewhere(T)) {
                to.* = from.*;
                return;
            }
            if (comptime copiesItself(T)) {
                to.copyFrom(from);
                return;
            }
            switch (@typeInfo(T)) {
                .@"struct" => |info| {
                    @setEvalBranchQuota(1_000_000);
                    inline for (info.field_names, info.field_types) |name, Field| {
                        if (comptime !isNamed(name, left_alone)) {
                            copy(Field, path ++ "." ++ name, &@field(to, name), &@field(from, name));
                        }
                    }
                },
                .array => |info| {
                    for (to, from) |*own, *others| {
                        copy(info.child, path, own, others);
                    }
                },
                .optional => |info| {
                    assertf((to.* == null) == (from.* == null), @src(), "{s}: only one of the two has it", .{path});
                    if (to.* != null) {
                        copy(info.child, path, &to.*.?, &from.*.?);
                    }
                },
                .@"union" => switch (from.*) {
                    inline else => |*others, tag| {
                        assertf(to.* == tag, @src(), "{s}: {s} in one of the two only", .{ path, @tagName(tag) });
                        copy(@TypeOf(others.*), path, &@field(to, @tagName(tag)), others);
                    },
                },
                .pointer => |info| follow(T, info, path, to.*, from.*),
                else => comptime unreachable,
            }
        }

        /// What the pointer or slice `others` leads to, written to where `own` leads.
        fn follow(
            comptime T: type,
            comptime info: std.lang.Type.Pointer,
            comptime path: []const u8,
            own: T,
            others: T,
        ) void {
            switch (info.size) {
                .one => if (own != others) {
                    copy(info.child, path, own, others);
                },
                .slice => {
                    const is_shared: bool = own.ptr == others.ptr;
                    if (is_shared) {
                        return;
                    }
                    assertf(own.len == others.len, @src(), "{s}: {d} in one and {d} in the other", .{
                        path,
                        own.len,
                        others.len,
                    });
                    if (comptime !leadsSomewhere(info.child)) {
                        @memcpy(own, others);
                        return;
                    }
                    for (own, others) |*own_one, *others_one| {
                        copy(info.child, path, own_one, others_one);
                    }
                },
                // How much it leads to only its owner knows: shared, or not to be met here.
                .many, .c => assertf(own == others, @src(), "{s}: each has its own, of a length that no type says", .{
                    path,
                }),
            }
        }
    };
}

/// `to` MADE AS `from` IS (this file's head), but for the fields that `left_alone` names, at any depth.
pub fn makeSame(
    comptime T: type,
    to: *T,
    from: *const T,
    comptime left_alone: []const []const u8,
) void {
    Copying(left_alone).copy(T, "", to, from);
}

test "same_state: what each owns is written, what they share and what only one reads is left" {
    const Joint = struct { angle: f32, limits: []const f32 };
    const Way: type = union(enum) {
        stands,
        goes: *f32,
    };
    const Body = struct {
        time: f64,
        joints: []Joint,
        places: [2][]f32,
        way: Way,
        held: ?*[2]u8,
        map: []f32,
        name: []const u8,
        gpa: Allocator,
        big: []f32,
    };
    const limits = [_]f32{ -1, 1 };
    const others_limits = [_]f32{ -2, 2 };
    var map = [_]f32{ 7, 8 };
    var joints = [_]Joint{ .{ .angle = 0, .limits = &limits }, .{ .angle = 0, .limits = &limits } };
    var others_joints = [_]Joint{
        .{ .angle = 3, .limits = &others_limits },
        .{ .angle = 4, .limits = &others_limits },
    };
    var places: [5]f32 = @splat(0);
    var others_places = [_]f32{ 1, 2, 3, 4, 5 };
    var speed: f32 = 0;
    var others_speed: f32 = 9;
    var held = [_]u8{ 0, 0 };
    var others_held = [_]u8{ 5, 6 };
    var big = [_]f32{0};
    var others_big = [_]f32{100};
    var body: Body = .{
        .time = 0,
        .joints = &joints,
        .places = .{ places[0..2], places[2..] },
        .way = .{ .goes = &speed },
        .held = &held,
        .map = &map,
        .name = "the second",
        .gpa = testing_allocator,
        .big = &big,
    };
    const other: Body = .{
        .time = 12,
        .joints = &others_joints,
        .places = .{ others_places[0..2], others_places[2..] },
        .way = .{ .goes = &others_speed },
        .held = &others_held,
        .map = &map,
        .name = "the first",
        .gpa = std.testing.failing_allocator,
        .big = &others_big,
    };
    makeSame(Body, &body, &other, &.{"big"});
    try expectEqual(@as(f64, 12), body.time);
    try expectEqualSlices(f32, &others_places, &places);
    try expectEqualSlices(u8, &others_held, &held);
    try expectEqual(@as(f32, 9), speed);
    try expectEqual(@as(f32, 4), joints[1].angle);
    // Its own still: its memory, its name and its limits, its allocator, and what was to be left alone.
    try expectEqual(@as([*]Joint, &joints), body.joints.ptr);
    try expectEqual(&speed, body.way.goes);
    try expectEqualSlices(u8, "the second", body.name);
    try expectEqualSlices(f32, &limits, joints[1].limits);
    try expectEqual(testing_allocator.vtable, body.gpa.vtable);
    try expectEqual(@as(f32, 0), big[0]);
    // And each goes on by itself.
    places[0] = 50;
    try expectEqual(@as(f32, 1), others_places[0]);
}

test "same_state: whoever says himself how he is copied is copied so" {
    const Heap = struct {
        room: []u32,
        used: usize,

        pub fn copyFrom(heap: *@This(), other: *const @This()) void {
            @memcpy(heap.room[0..other.used], other.room[0..other.used]);
            heap.used = other.used;
        }
    };
    // Room for four in one and for three in the other: field by field that would be refused.
    var room = [_]u32{ 0, 0, 0, 0 };
    var others_room = [_]u32{ 1, 2, 3 };
    var heap: Heap = .{ .room = &room, .used = 4 };
    const other: Heap = .{ .room = &others_room, .used = 2 };
    makeSame(Heap, &heap, &other, &.{});
    try expectEqual(@as(usize, 2), heap.used);
    try expectEqualSlices(u32, &.{ 1, 2, 0, 0 }, &room);
}
