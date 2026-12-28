// Arrays of ONE element, in constants and made at run time. In C such an array is a struct holding `T array[1]`, as big
// as the T itself, so nothing about its SIZE says that it is an array: c2js took `{{ptr, len}}` for the slice's own
// initializer, `{ptr, len}`, and the slice's length stayed 0. A list of one name was a list of one empty name.
const Pair = struct { left: u32, right: u32 };

const Entry = struct {
    name: []const u8,
    others: []const []const u8,
};

const entries = [_]Entry{
    .{ .name = "none", .others = &.{} },
    .{ .name = "one", .others = &.{"seven77"} },
    .{ .name = "two", .others = &.{ "four", "five5" } },
};
const one_pair = [1]Pair{.{ .left = 3, .right = 4 }};
const one_number = [1]u32{50};
const one_byte = [1]u8{6};
const one_float = [1]f32{2.5};
const one_wide = [1]u64{1 << 33};
const pointed_at: u32 = 50;
const one_pointer = [1]*const u32{&pointed_at};
const one_in_one = [1][1]Pair{.{.{ .left = 8, .right = 9 }}};

const Holder = struct {
    before: u32,
    pairs: [1]Pair,
    names: [1][]const u8,
    after: u32,
};
const holder: Holder = .{ .before = 1, .pairs = .{.{ .left = 20, .right = 30 }}, .names = .{"abc"}, .after = 7 };

noinline fn lengths(list: []const []const u8) u32 {
    var sum: u32 = 0;
    for (list) |name| {
        sum += @intCast(name.len);
    }
    return sum;
}

noinline fn first(list: []const Pair) u32 {
    return list[0].left * 10 + list[0].right;
}

noinline fn make(left: u32, right: u32, name: []const u8) Holder {
    return .{ .before = left, .pairs = .{.{ .left = left, .right = right }}, .names = .{name}, .after = right };
}

pub export fn run_test() i32 {
    var index: usize = 0;
    var answer: u32 = 0;
    var weight: u32 = 1;
    const seen: *volatile usize = &index;
    // Constants: 0, 7 and 9 letters.
    while (seen.* < entries.len) : (seen.* += 1) {
        answer += weight * lengths(entries[seen.*].others);
        weight *= 10;
    }
    seen.* = 0;
    answer += first(&one_pair); // 34
    answer += one_number[seen.*]; // 50
    answer += one_byte[seen.*]; // 6
    answer += @trunc(one_float[seen.*] * 2); // 5
    answer += @intCast(one_wide[seen.*] >> 32); // 2
    answer += one_pointer[seen.*].*; // 50
    answer += first(&one_in_one[seen.*]); // 89
    answer += first(&holder.pairs) + lengths(&holder.names) + holder.before + holder.after; // 230 + 3 + 1 + 7
    // Made at run time.
    const made: Holder = make(@intCast(seen.* + 2), 5, entries[1].others[0]);
    answer += 1000 * (first(&made.pairs) + lengths(&made.names) + made.before + made.after); // 25 + 7 + 2 + 5
    return @bitCast(answer);
}
