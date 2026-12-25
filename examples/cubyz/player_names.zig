//! examples/cubyz/player_names.zig - who is who among friends: the names that players start with, what becomes of a
//! name that somebody types, and where a friend's name stands on the screen.
//!
//! `ClientApp` (`cubyz.zig`) gives every player a name and keeps it for the next time; `game_ui.zig` shows it, and lets
//! the player change it at any time. Neither of them runs in the tests, so what can go wrong with names is kept here.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");

const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const clamp01 = zm.clamp01;
const dot = zm.dot;
const inf = zm.inf;
const length = zm.length;
const nan = zm.nan;
const normalize = zm.normalize;
const splat2 = zm.splat2;
const tanRad = zm.tanRad;
const _f64 = zm._f64;
const mulMat = zm.mulMat;
const mulMatVec = zm.mulMatVec;
const vec = zm.vec;
const vec4 = zm.vec4;
const eqlIgnoreCase = std.ascii.eqlIgnoreCase;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const trim = std.mem.trim;
const Random = std.Random;

/// The longest name of a player, in bytes: what the message about a hiker has room for (`net_protocol.P2pGuestPose`).
pub const longest_name: usize = 16;

/// The names for those who have not typed one: 68 gods, 66 heroes, and 66 people from games. Most of the heroes and
/// the people from games belong to somebody: fine among friends, and to be looked at before the game goes on sale.
const given_names = [_][]const u8{
    "Zeus",           "Hera",           "Athena",         "Apollo",          "Artemis",      "Ares",
    "Hermes",         "Hades",          "Poseidon",       "Demeter",         "Dionysus",     "Aphrodite",
    "Hestia",         "Persephone",     "Prometheus",     "Atlas",           "Helios",       "Selene",
    "Nyx",            "Iris",           "Eros",           "Nike",            "Pan",          "Gaia",
    "Morpheus",       "Hephaestus",     "Jupiter",        "Juno",            "Minerva",      "Mars",
    "Venus",          "Mercury",        "Vulcan",         "Neptune",         "Diana",        "Bacchus",
    "Janus",          "Aurora",         "Odin",           "Thor",            "Loki",         "Freya",
    "Frigg",          "Baldur",         "Heimdall",       "Tyr",             "Skadi",        "Njord",
    "Bragi",          "Idun",           "Sif",            "Ullr",            "Ra",           "Osiris",
    "Horus",          "Anubis",         "Thoth",          "Bastet",          "Sekhmet",      "Hathor",
    "Gilgamesh",      "Ishtar",         "Marduk",         "Quetzalcoatl",    "Lugh",         "Morrigan",
    "Brigid",         "Perun",          "Batman",         "Superman",        "Wonder Woman", "Flash",
    "Aquaman",        "Green Lantern",  "Green Arrow",    "Robin",           "Batgirl",      "Nightwing",
    "Supergirl",      "Shazam",         "Cyborg",         "Raven",           "Starfire",     "Beast Boy",
    "Zatanna",        "Blue Beetle",    "Black Canary",   "Catwoman",        "Hawkgirl",     "Static",
    "Spider-Man",     "Iron Man",       "Hulk",           "Captain America", "Black Widow",  "Hawkeye",
    "Black Panther",  "Doctor Strange", "Ant-Man",        "Wasp",            "Vision",       "Scarlet Witch",
    "Falcon",         "War Machine",    "Captain Marvel", "Star-Lord",       "Gamora",       "Groot",
    "Rocket",         "Wolverine",      "Storm",          "Cyclops",         "Rogue",        "Nightcrawler",
    "Gambit",         "Iceman",         "Jubilee",        "Colossus",        "Daredevil",    "Deadpool",
    "Moon Knight",    "She-Hulk",       "Silver Surfer",  "Human Torch",     "Hellboy",      "Spawn",
    "Invincible",     "Mr. Incredible", "Elastigirl",     "Frozone",         "Saitama",      "All Might",
    "Sailor Moon",    "Zorro",          "Mario",          "Luigi",           "Peach",        "Toad",
    "Yoshi",          "Bowser",         "Link",           "Zelda",           "Samus",        "Kirby",
    "Donkey Kong",    "Pikachu",        "Captain Falcon", "Fox McCloud",     "Ness",         "Olimar",
    "Sonic",          "Tails",          "Knuckles",       "Pac-Man",         "Mega Man",     "Bomberman",
    "Frogger",        "Ryu",            "Chun-Li",        "Ken",             "Lara Croft",   "Master Chief",
    "Cortana",        "Kratos",         "Aloy",           "Nathan Drake",    "Crash",        "Spyro",
    "Rayman",         "Geralt",         "Ciri",           "Cloud",           "Tifa",         "Sephiroth",
    "Solid Snake",    "Leon",           "Jill",           "Ezio",            "Altair",       "Sam Fisher",
    "Gordon Freeman", "Alyx",           "GLaDOS",         "Chell",           "Doom Slayer",  "Duke Nukem",
    "Guybrush",       "Banjo",          "Kazooie",        "Earthworm Jim",   "Alucard",      "Simon Belmont",
    "Shovel Knight",  "Madeline",       "Cuphead",        "Ori",             "Hornet",       "Sans",
    "Steve",          "Tracer",
};

/// The name in what somebody has typed or a friend's game has sent: no blanks around it, no longer than a name may be,
/// and no half of a character at its end.
pub fn tidy(text: []const u8) []const u8 {
    const blanks: []const u8 = " \t\r\n";
    const typed: []const u8 = trim(u8, text, blanks);
    var end: usize = @min(typed.len, longest_name);
    // The last character begins at the last byte that does not carry on another one.
    var start: usize = end;
    while (start > 0) {
        start -= 1;
        if (typed[start] & 0xc0 != 0x80) {
            break;
        }
    }
    if (end > 0) {
        const needed: usize = std.unicode.utf8ByteSequenceLength(typed[start]) catch 1;
        if (start + needed > end) {
            end = start;
        }
    }
    return trim(u8, typed[0..end], blanks);
}

/// How far on in the list `another` goes. Gods, heroes and people from games take turns that way, and with a step that
/// shares no divisor with the list's length one comes by every name before the first comes back.
const step_to_another: usize = 77;

fn placeOf(name: []const u8) ?usize {
    for (given_names, 0..) |given, place| {
        if (eqlIgnoreCase(given, name)) {
            return place;
        }
    }
    return null;
}

/// A name for somebody who has none yet, by any number.
pub fn pick(seed: u64) []const u8 {
    var numbers: Random.SplitMix64 = .init(seed);
    return given_names[@intCast(numbers.next() % given_names.len)];
}

/// The given name that comes after `name`.
fn another(name: []const u8) []const u8 {
    const place: usize = placeOf(name) orelse 0;
    return given_names[(place + step_to_another) % given_names.len];
}

/// A friend in the same world, as far as names go.
pub const Friend = struct {
    name: []const u8,
    /// Whether the friend was in this world before the player. Then the name stays theirs.
    was_first: bool,
};

/// The first of `name` and the given names after it that none of the friends has.
fn firstFree(name: []const u8, friends: []const Friend) []const u8 {
    var wanted: []const u8 = name;
    // When all of them are taken, two may as well have the same.
    var tries: usize = 0;
    while (tries < given_names.len) : (tries += 1) {
        const is_taken: bool = for (friends) |friend| {
            if (eqlIgnoreCase(tidy(friend.name), wanted)) {
                break true;
            }
        } else false;
        if (!is_taken) {
            break;
        }
        wanted = another(wanted);
    }
    return wanted;
}

/// What the one who plays here is called.
pub const PlayerName = struct {
    /// What they have typed into the line; empty for as long as the given name will do.
    typed: [longest_name]u8 = @splat(0),
    typed_len: usize = 0,
    given: []const u8 = given_names[0],

    pub fn text(self: *const PlayerName) []const u8 {
        const typed: []const u8 = tidy(self.typed[0..self.typed_len]);
        return if (typed.len > 0) typed else self.given;
    }

    /// Takes the name of last time. A given one is not put into the line, so that there is nothing to wipe out before
    /// one can type.
    pub fn set(self: *PlayerName, name: []const u8) void {
        const wanted: []const u8 = tidy(name);
        self.typed_len = 0;
        if (placeOf(wanted)) |place| {
            self.given = given_names[place];
        } else {
            @memcpy(self.typed[0..wanted.len], wanted);
            self.typed_len = wanted.len;
        }
    }

    /// Takes the next given name that none of the friends has, whatever was typed.
    pub fn takeAnother(self: *PlayerName, friends: []const Friend) void {
        self.given = firstFree(another(self.given), friends);
        self.typed_len = 0;
    }

    /// Two with the same given name would not know who is meant, so the one who came later takes another. Says whether
    /// that was this player. A name that somebody has typed stays theirs.
    pub fn makeWay(self: *PlayerName, friends: []const Friend) bool {
        if (tidy(self.typed[0..self.typed_len]).len > 0) {
            return false;
        }
        const is_taken: bool = for (friends) |friend| {
            if (friend.was_first and eqlIgnoreCase(tidy(friend.name), self.given)) {
                break true;
            }
        } else false;
        if (is_taken) {
            self.given = firstFree(self.given, friends);
        }
        return is_taken;
    }
};

/// From where a frame looks at the world.
pub const Eye = struct {
    position: [3]f64,
    /// Where it looks: of length one, and never straight up or down.
    forward: Vec3,
    /// The angle between the screen's upper and its lower edge.
    fov_y_rad: f32,
    /// The screen's size, in logical pixels.
    screen: Vec2,

    /// Where on the screen a place in the world is; null for one that is not in front.
    fn see(eye: Eye, place: [3]f64) ?Vec2 {
        const away: Vec3 = .{
            _f32(place[0] - eye.position[0]),
            _f32(place[1] - eye.position[1]),
            _f32(place[2] - eye.position[2]),
        };
        const depth: f32 = dot(away, eye.forward);
        // So asked, a friend whose game sends a place that is no number is nowhere.
        if (!(depth >= 0.1)) {
            return null;
        }
        const forward: Vec3 = eye.forward;
        const right: Vec3 = normalize(Vec3{ forward[1], -forward[0], 0.0 });
        // up = right x forward
        const up: Vec3 = .{
            right[1] * forward[2],
            -right[0] * forward[2],
            right[0] * forward[1] - right[1] * forward[0],
        };
        const pixels_a_meter: f32 = 0.5 * eye.screen[1] / (depth * tanRad(0.5 * eye.fov_y_rad));
        const off_middle: Vec2 = .{ dot(away, right), -dot(away, up) };
        return eye.screen * splat2(0.5) + off_middle * splat2(pixels_a_meter);
    }
};

/// A friend's name on the screen.
pub const Label = struct {
    text: []const u8,
    /// The middle of its lower edge.
    place: Vec2,
    /// From 0, where one does not see it, to 1.
    strength: f32,
};

/// How far above a head its name stands.
const above_head_m: f64 = 0.08;
/// A name fades from the first distance on, and from the second on there is none.
const plain_up_to_m: f32 = 40.0;
const readable_up_to_m: f32 = 120.0;
/// The same for how far it stands from the middle of the screen, in screen heights: one reads the names of those one
/// looks at, and the edges of the view stay free of words.
const plain_up_to_heights: f32 = 0.35;
const readable_up_to_heights: f32 = 0.5;

/// The name of the friend whose head is at `head`; null where there is none to show.
pub fn labelFor(eye: Eye, name: []const u8, head: [3]f64) ?Label {
    const text: []const u8 = tidy(name);
    if (text.len == 0) {
        return null;
    }
    const place: Vec2 = eye.see(.{ head[0], head[1], head[2] + above_head_m }) orelse return null;
    const from_eye: Vec3 = .{
        _f32(head[0] - eye.position[0]),
        _f32(head[1] - eye.position[1]),
        _f32(head[2] - eye.position[2]),
    };
    const heights_off: f32 = length(place - eye.screen * splat2(0.5)) / eye.screen[1];
    const near: f32 = clamp01((readable_up_to_m - length(from_eye)) / (readable_up_to_m - plain_up_to_m));
    const looked_at: f32 =
        clamp01((readable_up_to_heights - heights_off) / (readable_up_to_heights - plain_up_to_heights));
    const strength: f32 = near * looked_at;
    return if (strength > 0.0) .{ .text = text, .place = place, .strength = strength } else null;
}

test "there are 200 given names, all different, and each goes to a friend as it is" {
    try expectEqual(@as(usize, 200), given_names.len);
    for (given_names, 0..) |name, place| {
        try expect(name.len >= 2);
        try expectEqualStrings(name, tidy(name));
        // The chat colours words between number signs and sets words between stars in bold.
        for (name) |letter| {
            try expect(std.ascii.isAlphanumeric(letter) or letter == ' ' or letter == '-' or letter == '.');
        }
        try expectEqual(place, placeOf(name).?);
    }
}

test "whoever asks for another name gets each of the others once, and any number picks one" {
    var seen: [given_names.len]bool = @splat(false);
    var name: []const u8 = given_names[0];
    for (0..given_names.len) |_| {
        const place: usize = placeOf(name).?;
        try expect(!seen[place]);
        seen[place] = true;
        name = another(name);
    }
    try expectEqualStrings(given_names[0], name);
    // Somebody with a name of their own gets a given one too.
    try expect(placeOf(another("Simon")) != null);

    var picked: [given_names.len]bool = @splat(false);
    for (0..4000) |seed| {
        picked[placeOf(pick(seed)).?] = true;
    }
    for (picked) |is_picked| {
        try expect(is_picked);
    }
}

test "somebody who types no name has the given one, and what is typed counts at once" {
    var mine: PlayerName = .{};
    mine.set("Zelda");
    try expectEqualStrings("Zelda", mine.text());
    // The line is empty: there is nothing to wipe out first.
    try expectEqual(@as(usize, 0), mine.typed_len);

    @memcpy(mine.typed[0..4], " Ada");
    mine.typed_len = 4;
    try expectEqualStrings("Ada", mine.text());
    mine.typed_len = 0;
    try expectEqualStrings("Zelda", mine.text());

    // The name of last time, typed or given, however it was written.
    mine.set("Ada Lovelace");
    try expectEqualStrings("Ada Lovelace", mine.text());
    mine.set("thor");
    try expectEqualStrings("Thor", mine.text());
    try expectEqual(@as(usize, 0), mine.typed_len);
    // Nothing at all is no name: the last given one stays.
    mine.set("  ");
    try expectEqualStrings("Thor", mine.text());
}

test "of two with the same given name the later one gets a free one, and a typed name stays" {
    var mine: PlayerName = .{};
    mine.set("Thor");
    const after_thor: []const u8 = another("Thor");
    try expect(!mine.makeWay(&.{}));
    try expect(!mine.makeWay(&.{ .{ .name = "Zelda", .was_first = true }, .{ .name = "", .was_first = true } }));
    // It is the friend who has to make way here.
    try expect(!mine.makeWay(&.{.{ .name = "Thor", .was_first = false }}));
    try expectEqualStrings("Thor", mine.text());

    const friends = [_]Friend{ .{ .name = "THOR", .was_first = true }, .{ .name = after_thor, .was_first = false } };
    try expect(mine.makeWay(&friends));
    try expectEqualStrings(another(after_thor), mine.text());
    try expect(!mine.makeWay(&friends));

    // Whoever asks for another one gets none that a friend has.
    mine.set("Thor");
    mine.takeAnother(&friends);
    try expectEqualStrings(another(after_thor), mine.text());

    // A typed name stays, whether a friend has the same one or the given one beneath it.
    mine.set("Thor");
    mine.set("Simon");
    try expect(!mine.makeWay(&.{ .{ .name = "Simon", .was_first = true }, .{ .name = "Thor", .was_first = true } }));
    try expectEqualStrings("Simon", mine.text());
    mine.takeAnother(&.{});
    try expect(placeOf(mine.text()) != null);

    // Even when all of them are taken there is an end to it.
    var everybody: [given_names.len]Friend = undefined;
    for (&everybody, given_names) |*friend, name| {
        friend.* = .{ .name = name, .was_first = true };
    }
    mine.set("Thor");
    try expect(mine.makeWay(&everybody));
    try expect(placeOf(mine.text()) != null);
}

test "a typed name loses its blanks, and what is too long ends with a whole character" {
    try expectEqualStrings("Ada", tidy("  Ada \r\n"));
    try expectEqualStrings("", tidy(" \t "));
    try expectEqualStrings("Captain America", tidy("Captain America the First"));
    // Fifteen letters, then one of two bytes: its first byte would still have room.
    try expectEqualStrings("abcdefghijklmno", tidy("abcdefghijklmno\u{e9}"));
    try expectEqualStrings("abcdefghijklmn\u{e9}", tidy("abcdefghijklmn\u{e9}"));
    // A game from before cut a name wherever it was full.
    try expectEqualStrings("Ren", tidy("Ren\xc3"));
    try expectEqualStrings("", tidy("\xe2\x82"));
}

test "a place in the world is on the screen where the camera's own matrices put it" {
    const Mat = zm.Mat;
    const Vec = zm.Vec;
    const screen: Vec2 = .{ 1280.0, 720.0 };
    const fov_y_rad: f32 = 1.3;
    const forward: Vec3 = normalize(Vec3{ 0.3, 0.8, -0.35 });
    const eye: Eye = .{
        .position = .{ -419.0, -361.0, 23.5 },
        .forward = forward,
        .fov_y_rad = fov_y_rad,
        .screen = screen,
    };
    const look: Mat = zm.lookAtRh(
        vec(0.0, 0.0, 0.0),
        vec(forward[0], forward[1], forward[2]),
        vec(0.0, 0.0, 1.0),
    );
    const view_proj: Mat = mulMat(zm.perspectiveFovRh(fov_y_rad, screen[0] / screen[1], 0.1, 500.0), look);
    for ([_]Vec3{ .{ 1.0, 4.0, -1.0 }, .{ -2.0, 9.0, 1.5 }, .{ 30.0, 60.0, -40.0 }, .{ 3.0, 2.0, 0.2 } }) |away| {
        const clip: Vec = mulMatVec(view_proj, vec4(away[0], away[1], away[2], 1.0));
        const expected: Vec2 = .{
            (0.5 + 0.5 * clip[0] / clip[3]) * screen[0],
            (0.5 - 0.5 * clip[1] / clip[3]) * screen[1],
        };
        const seen: Vec2 = eye.see(.{ -419.0 + _f64(away[0]), -361.0 + _f64(away[1]), 23.5 + _f64(away[2]) }).?;
        try expectApproxEqAbs(expected[0], seen[0], 0.05);
        try expectApproxEqAbs(expected[1], seen[1], 0.05);
    }
    try expect(eye.see(.{ -419.0, -369.0, 23.5 }) == null);
}

test "one reads the name of a friend one looks at, over the head, and of nobody else" {
    const eye: Eye = .{
        .position = .{ 0.0, 0.0, 1.5 },
        .forward = .{ 0.0, 1.0, 0.0 },
        .fov_y_rad = 1.3,
        .screen = .{ 1280.0, 720.0 },
    };
    const beside: Label = labelFor(eye, "Thor", .{ 0.0, 6.0, 1.6 }).?;
    try expectEqualStrings("Thor", beside.text);
    try expectEqual(@as(f32, 1.0), beside.strength);
    try expectApproxEqAbs(@as(f32, 640.0), beside.place[0], 0.01);
    try expect(beside.place[1] < 360.0 and beside.place[1] > 240.0);

    // Far away it is faint, and farther there is none. The same toward the edge of the view, and behind.
    const far: Label = labelFor(eye, "Thor", .{ 0.0, 80.0, 1.6 }).?;
    try expectApproxEqAbs(@as(f32, 0.5), far.strength, 0.01);
    try expect(labelFor(eye, "Thor", .{ 0.0, 121.0, 1.6 }) == null);
    const aside: Label = labelFor(eye, "Thor", .{ 4.0, 6.0, 1.6 }).?;
    try expect(aside.strength > 0.0 and aside.strength < 1.0);
    try expect(labelFor(eye, "Thor", .{ 6.0, 6.0, 1.6 }) == null);
    try expect(labelFor(eye, "Thor", .{ 0.0, -6.0, 1.6 }) == null);
    // Who has said nothing yet has no name either, and a place that is none has no friend.
    try expect(labelFor(eye, "", .{ 0.0, 6.0, 1.6 }) == null);
    for ([_]f64{ nan(f64), inf(f64), -inf(f64) }) |no_number| {
        for (0..3) |axis| {
            var nowhere: [3]f64 = .{ 0.0, 6.0, 1.6 };
            nowhere[axis] = no_number;
            try expect(labelFor(eye, "Thor", nowhere) == null);
        }
    }
}
