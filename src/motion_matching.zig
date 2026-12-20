//! MOTION MATCHING, NATIVE TO ZIMR: Simon's flomo (`C:\dev\tests202601\Flomo`, C++ and raylib) ported by
//! `src/notes/motion_matching_plan.md` - its database of feature rows and pose segments, its search, its controller
//! of blended cursors and lookahead dragging, its virtual toes and its leg IK - checked, stage by stage, against the
//! numbers flomo itself computes (the plan's D10).
//!
//! What is here so far (MM0): `FlomoDump`, the reader of the files flomo's `-dumpmm` mode writes, and the tests that
//! read the two fixtures in `src/tests/fixtures/motion_matching/` (its README says how each was made).
//!
//! COORDINATES are a capture's own: y up, metres. Rotations are zimrmath's quaternions. flomo's `Rot6d` - the first
//! two columns of a rotation's matrix, the turned x axis and then the turned y axis - is `zm.twoAxis`, number for
//! number.

const std = @import("std");
const zm = @import("zm");

const eql = std.mem.eql;
const readInt = std.mem.readInt;
const findScalar = std.mem.findScalar;
const splitScalar = std.mem.splitScalar;
const SplitIterator = std.mem.SplitIterator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectError = std.testing.expectError;

const _usize = zm._usize;
const floatMax = zm.floatMax;

// ------------------------------------------------------------------------------------------------------------------
// FLOMO's OWN NUMBERS
// ------------------------------------------------------------------------------------------------------------------

/// FLOMO's OWN NUMBERS FOR ONE TAKE: what `flomo.exe -dumpmm <take.bvh> <out.mmdump>` wrote (`flomo.cpp`,
/// `DumpMotionMatchingGolden`) after building its motion database from that one take exactly as its window builds it -
/// `CharacterDataLoadFromFile`, `flomo_config.json`, `AnimDatabaseRebuild`. It holds the anchor's tracks over the
/// whole take, the poses at sampled frames, the features raw and normalised, and the answers of flomo's brute-force
/// search to 100 queries. Read in place, by section name: nothing is copied.
///
/// The file is "FLOMOMM1" and a u32 version (1), then sections to its end, each a 48-byte name padded with zeros, a
/// u32 kind (0 f32, 1 i32, 2 text), u32 rows and u32 cols, then rows x cols values - all little endian. The values are
/// not aligned (a text section can have any length), so each one is read on its own.
pub const FlomoDump = struct {
    bytes: []const u8,

    /// What a section holds.
    pub const Kind = enum(u32) { float = 0, integer = 1, text = 2 };

    /// One section: its kind, its shape and its values' bytes, in place.
    pub const Section = struct {
        kind: Kind,
        rows: usize,
        cols: usize,
        values: []const u8,
    };

    /// A float section as a row-major table.
    pub const FloatTable = struct {
        rows: usize,
        cols: usize,
        values: []const u8,

        /// The value at row `row`, column `col`.
        pub fn at(table: FloatTable, row: usize, col: usize) f32 {
            const index: usize = row * table.cols + col;
            const bits: u32 = readInt(u32, table.values[index * 4 ..][0..4], .little);
            return @bitCast(bits);
        }
    };

    /// An integer section as a row-major table.
    pub const IntTable = struct {
        rows: usize,
        cols: usize,
        values: []const u8,

        /// The value at row `row`, column `col`.
        pub fn at(table: IntTable, row: usize, col: usize) i32 {
            const index: usize = row * table.cols + col;
            return readInt(i32, table.values[index * 4 ..][0..4], .little);
        }
    };

    pub const Error = error{
        NotAFlomoDump,
        UnknownVersion,
        TruncatedSection,
        UnknownKind,
        MissingSection,
        WrongKind,
        WrongShape,
        NoSuchLine,
    };

    const magic: []const u8 = "FLOMOMM1";
    const supported_version: u32 = 1;
    const name_size: usize = 48;
    const section_header_size: usize = name_size + 3 * 4;
    const file_header_size: usize = magic.len + 4;

    /// The dump in `bytes`, its magic and version checked.
    pub fn init(bytes: []const u8) Error!FlomoDump {
        const long_enough: bool = bytes.len >= file_header_size;
        if (!long_enough or !eql(u8, bytes[0..magic.len], magic)) {
            return error.NotAFlomoDump;
        }
        const version: u32 = readInt(u32, bytes[magic.len..][0..4], .little);
        if (version != supported_version) {
            return error.UnknownVersion;
        }
        return .{ .bytes = bytes };
    }

    /// The section named `name`: the sections are walked from the first, each one's length known from its header.
    pub fn section(dump: FlomoDump, name: []const u8) Error!Section {
        var offset: usize = file_header_size;
        while (offset < dump.bytes.len) {
            if (offset + section_header_size > dump.bytes.len) {
                return error.TruncatedSection;
            }
            const padded_name: []const u8 = dump.bytes[offset..][0..name_size];
            const name_length: usize = findScalar(u8, padded_name, 0) orelse name_size;
            const kind_number: u32 = readInt(u32, dump.bytes[offset + name_size ..][0..4], .little);
            const rows: usize = readInt(u32, dump.bytes[offset + name_size + 4 ..][0..4], .little);
            const cols: usize = readInt(u32, dump.bytes[offset + name_size + 8 ..][0..4], .little);
            const kind: Kind = switch (kind_number) {
                0 => .float,
                1 => .integer,
                2 => .text,
                else => return error.UnknownKind,
            };
            const value_size: usize = if (kind == .text) 1 else 4;
            const values_start: usize = offset + section_header_size;
            const values_length: usize = rows * cols * value_size;
            if (values_start + values_length > dump.bytes.len) {
                return error.TruncatedSection;
            }
            if (eql(u8, padded_name[0..name_length], name)) {
                return .{
                    .kind = kind,
                    .rows = rows,
                    .cols = cols,
                    .values = dump.bytes[values_start..][0..values_length],
                };
            }
            offset = values_start + values_length;
        }
        return error.MissingSection;
    }

    /// The float section named `name`.
    pub fn floats(dump: FlomoDump, name: []const u8) Error!FloatTable {
        const found: Section = try dump.section(name);
        if (found.kind != .float) {
            return error.WrongKind;
        }
        return .{ .rows = found.rows, .cols = found.cols, .values = found.values };
    }

    /// The float section named `name`, which must be `rows` x `cols`.
    pub fn floatsShaped(
        dump: FlomoDump,
        name: []const u8,
        rows: usize,
        cols: usize,
    ) Error!FloatTable {
        const table: FloatTable = try dump.floats(name);
        if (table.rows != rows or table.cols != cols) {
            return error.WrongShape;
        }
        return table;
    }

    /// The integer section named `name`.
    pub fn ints(dump: FlomoDump, name: []const u8) Error!IntTable {
        const found: Section = try dump.section(name);
        if (found.kind != .integer) {
            return error.WrongKind;
        }
        return .{ .rows = found.rows, .cols = found.cols, .values = found.values };
    }

    /// The one integer of the 1 x 1 section named `name`.
    pub fn integer(dump: FlomoDump, name: []const u8) Error!i32 {
        const table: IntTable = try dump.ints(name);
        if (table.rows != 1 or table.cols != 1) {
            return error.WrongShape;
        }
        return table.at(0, 0);
    }

    /// The one number of the 1 x 1 section named `name`.
    pub fn number(dump: FlomoDump, name: []const u8) Error!f32 {
        const table: FloatTable = try dump.floatsShaped(name, 1, 1);
        return table.at(0, 0);
    }

    /// The text of the section named `name`.
    pub fn text(dump: FlomoDump, name: []const u8) Error![]const u8 {
        const found: Section = try dump.section(name);
        if (found.kind != .text) {
            return error.WrongKind;
        }
        return found.values;
    }
};

/// Line `index` of a text that holds one name a line - a dump's joint names or feature names.
pub fn lineAt(lines: []const u8, index: usize) FlomoDump.Error![]const u8 {
    var line_iterator: SplitIterator(u8, .scalar) = splitScalar(u8, lines, '\n');
    var line_index: usize = 0;
    while (line_iterator.next()) |line| : (line_index += 1) {
        if (line_index == index) {
            return line;
        }
    }
    return error.NoSuchLine;
}

// ------------------------------------------------------------------------------------------------------------------
// TESTS
// ------------------------------------------------------------------------------------------------------------------

/// flomo's numbers for `assets/lafan1/walk1_subject2.bvh` (Geno, 20 s at 60 fps, no fingers).
const walk_dump_bytes: []const u8 = @embedFile("tests/fixtures/motion_matching/flomo_walk1_subject2.mmdump");
/// flomo's numbers for the aiming cut beside it (6 s of LAFAN1's aiming1_subject1: walking while aiming aside).
const aiming_dump_bytes: []const u8 = @embedFile("tests/fixtures/motion_matching/flomo_aiming1_subject1_cut.mmdump");

/// The name of the joint whose index is the 1 x 1 integer section `role`, from the dump's joint names.
fn roleName(dump: FlomoDump, role: []const u8) ![]const u8 {
    const joint_names: []const u8 = try dump.text("joint_names");
    const joint: i32 = try dump.integer(role);
    return lineAt(joint_names, _usize(joint));
}

test "a flomo dump: the walk's sizes, roles and configuration read back as flomo printed them" {
    const dump: FlomoDump = try .init(walk_dump_bytes);
    // flomo's own report of this run: 1200 frames, 46 joints (35 named and 11 end sites), 34 features, 297 pose dims
    try expectEqual(1200, try dump.integer("frame_count"));
    try expectEqual(46, try dump.integer("joint_count"));
    try expectEqual(34, try dump.integer("feature_dim"));
    try expectEqual(6 * 46 + 21, try dump.integer("pose_dim"));
    try expectEqual(0, try dump.integer("up_axis"));
    try expect(@abs(try dump.number("frame_time") - 1.0 / 60.0) < 1.0e-6);
    try expect(@abs(try dump.number("scale") - 0.01) < 1.0e-6);
    // the roles, by the names the BVH gives them
    try expectEqualStrings("Hips", try roleName(dump, "role_hips"));
    try expectEqualStrings("Spine1", try roleName(dump, "role_spine1"));
    try expectEqualStrings("Head", try roleName(dump, "role_head"));
    const joint_names: []const u8 = try dump.text("joint_names");
    const toes: FlomoDump.IntTable = try dump.ints("role_toes");
    const hands: FlomoDump.IntTable = try dump.ints("role_hands");
    try expectEqualStrings("LeftToeBase", try lineAt(joint_names, _usize(toes.at(0, 0))));
    try expectEqualStrings("RightToeBase", try lineAt(joint_names, _usize(toes.at(0, 1))));
    try expectEqualStrings("LeftHand", try lineAt(joint_names, _usize(hands.at(0, 0))));
    try expectEqualStrings("RightHand", try lineAt(joint_names, _usize(hands.at(0, 1))));
    // flomo's "spine3" role: the first joint any of its candidates names, which on Geno is Spine2, not Spine3
    try expectEqualStrings("Spine2", try roleName(dump, "role_spine3"));
    // the configuration it was built with: flomo_config.json's weights, 0.2 / 0.4 / 0.8 s ahead, 0.07 s lookahead
    const weights: FlomoDump.FloatTable = try dump.floatsShaped("config_feature_type_weights", 1, 12);
    const expected_weights: [12]f32 = .{ 0, 1.3, 1.3, 0, 0.8, 0.2, 0.1, 0.6, 0.1, 0, 0.1, 0.6 };
    for (expected_weights, 0..) |expected_weight, kind| {
        try expect(@abs(weights.at(0, kind) - expected_weight) < 1.0e-6);
    }
    const future_times: FlomoDump.FloatTable = try dump.floatsShaped("config_future_times", 1, 3);
    try expect(@abs(future_times.at(0, 2) - 0.8) < 1.0e-6);
    try expect(@abs(try dump.number("config_lookahead_time") - 0.07) < 1.0e-6);
    // a missing section, and a section of another kind, are errors rather than garbage
    try expectError(error.MissingSection, dump.section("no_such_section"));
    try expectError(error.WrongKind, dump.ints("magic_yaw"));
}

/// The largest difference between `a` and `b`, relative to the larger of 1 and |b|.
fn relativeDifference(a: f32, b: f32) f32 {
    return @abs(a - b) / @max(1.0, @abs(b));
}

test "a flomo dump: its normalised features are its raw ones, centred, divided by their kind's spread, weighted" {
    for ([_][]const u8{ walk_dump_bytes, aiming_dump_bytes }) |bytes| {
        const dump: FlomoDump = try .init(bytes);
        const frame_count: usize = _usize(try dump.integer("frame_count"));
        const feature_dim: usize = _usize(try dump.integer("feature_dim"));
        const raw: FlomoDump.FloatTable = try dump.floatsShaped("features", frame_count, feature_dim);
        const normalised: FlomoDump.FloatTable = try dump.floatsShaped("normalized_features", frame_count, feature_dim);
        const mean: FlomoDump.FloatTable = try dump.floatsShaped("features_mean", 1, feature_dim);
        const kind_spread: FlomoDump.FloatTable = try dump.floatsShaped("feature_type_std", 1, 12);
        const weights: FlomoDump.FloatTable = try dump.floatsShaped("config_feature_type_weights", 1, 12);
        const kinds: FlomoDump.IntTable = try dump.ints("feature_types");
        var largest_difference: f32 = 0;
        for (0..frame_count) |frame| {
            for (0..feature_dim) |dimension| {
                const kind: usize = _usize(kinds.at(0, dimension));
                const centred: f32 = raw.at(frame, dimension) - mean.at(0, dimension);
                const recomputed: f32 = centred / kind_spread.at(0, kind) * weights.at(0, kind);
                const difference: f32 = relativeDifference(recomputed, normalised.at(frame, dimension));
                largest_difference = @max(largest_difference, difference);
            }
        }
        try expect(largest_difference < 1.0e-5);
    }
}

test "a flomo dump: a plain scan of its normalised table answers each of its 100 queries as flomo's search did" {
    for ([_][]const u8{ walk_dump_bytes, aiming_dump_bytes }) |bytes| {
        const dump: FlomoDump = try .init(bytes);
        const frame_count: usize = _usize(try dump.integer("frame_count"));
        const feature_dim: usize = _usize(try dump.integer("feature_dim"));
        const skipped: usize = _usize(try dump.integer("search_skip_boundary_frames"));
        const table: FlomoDump.FloatTable = try dump.floatsShaped("normalized_features", frame_count, feature_dim);
        const queries: FlomoDump.FloatTable = try dump.floatsShaped("query_normalized", 100, feature_dim);
        const best_frames: FlomoDump.IntTable = try dump.ints("query_best_frames");
        const best_costs: FlomoDump.FloatTable = try dump.floatsShaped("query_best_costs", 1, 100);
        const second_frames: FlomoDump.IntTable = try dump.ints("query_second_frames");
        // one clip: flomo searched from its 60th frame to 60 before its end
        try expectEqual(1, (try dump.ints("clip_start_frames")).cols);
        for (0..100) |query| {
            var best_frame: usize = 0;
            var best_cost: f32 = floatMax(f32);
            var second_frame: usize = 0;
            var second_cost: f32 = floatMax(f32);
            for (skipped..frame_count - skipped) |frame| {
                var cost: f32 = 0;
                for (0..feature_dim) |dimension| {
                    const difference: f32 = queries.at(query, dimension) - table.at(frame, dimension);
                    cost += difference * difference;
                }
                if (cost < best_cost) {
                    second_frame = best_frame;
                    second_cost = best_cost;
                    best_frame = frame;
                    best_cost = cost;
                } else if (cost < second_cost) {
                    second_frame = frame;
                    second_cost = cost;
                }
            }
            try expectEqual(_usize(best_frames.at(0, query)), best_frame);
            try expectEqual(_usize(second_frames.at(0, query)), second_frame);
            try expect(relativeDifference(best_cost, best_costs.at(0, query)) < 1.0e-5);
        }
    }
}
