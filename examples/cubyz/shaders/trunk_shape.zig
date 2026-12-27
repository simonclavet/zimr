//! examples/cubyz/shaders/trunk_shape.zig - where the bark of a round tree trunk is.
//!
//! A standing natural trunk is cubes, wrapped up close in a round one of 12 flat sides (`trunk_cyl_vs.zig`). What is
//! tied to it - a trail flag's band and its two tails - must lie on that bark, not on the cubes inside. So the shape is
//! written once, here, for the shader that draws it and for the game that hangs things on it (`RoundTrunks`).

const zm = @import("zm");
const Vec = zm.Vec;
const _f32 = zm._f32;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const lerp = zm.lerp;
const pi = zm.pi;
const sqrt = zm.sqrt;

pub const radial_sides: u32 = 12;
/// The angle one side takes.
pub const side_angle: f32 = 2.0 * pi / _f32(radial_sides);
/// Half a side: an EDGE of the bark lies over each corner of the square trunk inside (at 45, 135, 225 and 315 degrees),
/// where the bark is farthest out. With a flat side there, the corners came through as four dark lines.
pub const first_edge_angle: f32 = 0.5 * side_angle;

/// The bark narrows to this share of its radius at the trunk's top.
pub const top_share: f32 = 0.97;
/// The most a trunk bends sideways, in meters: no more than the bark is thicker than the cubes' corners.
pub const most_bend_m: f32 = 0.010;

/// Half the height of a flag's band, and how far its middle stands out of the bark, in meters.
pub const band_half_height_m: f32 = 0.055;
pub const band_bulge_m: f32 = 0.022;

/// The turn of a trunk's root lobes, by where it stands.
pub fn rootTurn(center_x: f32, center_y: f32) f32 {
    return (center_x + center_y) * 0.7;
}

/// One round trunk as the GPU has it: two `Vec`s (`trunk_cyl_vs_io.zig`).
pub const Trunk = struct {
    center_x: f32,
    center_y: f32,
    bottom_z: f32,
    shaft_radius: f32,
    flare: f32,
    height: f32,

    pub fn fromPacked(pos_rad: Vec, shape_meta: Vec) Trunk {
        return .{
            .center_x = pos_rad[0],
            .center_y = pos_rad[1],
            .bottom_z = pos_rad[2],
            .shaft_radius = pos_rad[3],
            .flare = shape_meta[0],
            .height = shape_meta[1],
        };
    }

    /// The three heights over `bottom_z` where the bark has its rings: the root's foot, the collar's top, the top.
    pub fn footHeight(trunk: Trunk) f32 {
        return if (trunk.flare > 0.01) -0.045 else -0.015;
    }

    pub fn collarHeight(trunk: Trunk) f32 {
        return @min(0.95, trunk.height * 0.42);
    }

    pub fn topHeight(trunk: Trunk) f32 {
        return trunk.height + 0.035;
    }

    /// How far the bark's edge at `angle` is from the trunk's middle, `height` meters over `bottom_z`: straight from
    /// ring to ring, as it is drawn. `turn` turns the four root lobes (`rootTurn`).
    pub fn edgeRadius(trunk: Trunk, angle: f32, height: f32, turn: f32) f32 {
        const foot: f32 = trunk.footHeight();
        const collar: f32 = trunk.collarHeight();
        const root_lobes: f32 = 1.0 + 0.14 * cosRad(angle * 4.0 + turn);
        const over_foot: f32 = clamp01((height - foot) / (collar - foot));
        const over_collar: f32 = clamp01((height - collar) / (trunk.topHeight() - collar));
        const flared: f32 = trunk.shaft_radius + trunk.flare * root_lobes * (1.0 - over_foot);
        return flared * lerp(@as(f32, 1.0), top_share, over_collar);
    }

    /// How far the trunk is bent aside at `height`, in meters: most at the collar, not at all at its foot and top.
    pub fn bendAt(trunk: Trunk, height: f32) f32 {
        const foot: f32 = trunk.footHeight();
        const collar: f32 = trunk.collarHeight();
        const over_foot: f32 = clamp01((height - foot) / (collar - foot));
        const over_collar: f32 = clamp01((height - collar) / (trunk.topHeight() - collar));
        return @min(trunk.height * 0.004, most_bend_m) * over_foot * (1.0 - over_collar);
    }

    /// How far the flat of the bark that faces along x or y is from the trunk's middle: `angle` is one of the four.
    pub fn flatRadius(trunk: Trunk, angle: f32, height: f32) f32 {
        const turn: f32 = rootTurn(trunk.center_x, trunk.center_y);
        const before: f32 = trunk.edgeRadius(angle - first_edge_angle, height, turn);
        const after: f32 = trunk.edgeRadius(angle + first_edge_angle, height, turn);
        return 0.5 * (before + after) * cosRad(first_edge_angle);
    }
};

/// THE TRUNKS THAT ARE DRAWN ROUND in this frame, for what is tied to them.
pub const RoundTrunks = struct {
    /// Two `Vec`s a trunk, in the floating origin's meters.
    trunks: []const Vec = &.{},
    eye: [2]f32 = .{ 0, 0 },
    /// Beyond this distance the bark begins to shrink into its cubes.
    whole_within_m: f32 = 0,

    /// The round trunk whose cubes are `half_width` meters wide either way of (`x`, `y`) at the height `z`; null where
    /// the cubes are seen, square: a post, a felled log, a trunk far away.
    pub fn at(
        round: RoundTrunks,
        x: f32,
        y: f32,
        z: f32,
        half_width: f32,
    ) ?Trunk {
        const from_eye_x: f32 = x - round.eye[0];
        const from_eye_y: f32 = y - round.eye[1];
        if (sqrt(from_eye_x * from_eye_x + from_eye_y * from_eye_y) >= round.whole_within_m) {
            return null;
        }
        for (0..round.trunks.len / 2) |index| {
            const trunk: Trunk = .fromPacked(round.trunks[2 * index], round.trunks[2 * index + 1]);
            const is_there: bool = @abs(trunk.center_x - x) < 0.02 and @abs(trunk.center_y - y) < 0.02;
            const is_as_wide: bool = trunk.shaft_radius > half_width and trunk.shaft_radius < 2.0 * half_width;
            const height: f32 = z - trunk.bottom_z;
            if (is_there and is_as_wide and height > 0.0 and height < trunk.height) {
                return trunk;
            }
        }
        return null;
    }
};

/// Three colors of 0 to 1 in one number below zero: 24 bits, which an f32 holds exactly.
fn packColor(rgb: [3]f32) f32 {
    const red: f32 = @round(clamp01(rgb[0]) * 255.0);
    const green: f32 = @round(clamp01(rgb[1]) * 255.0);
    const blue: f32 = @round(clamp01(rgb[2]) * 255.0);
    return -1.0 - (red * 65536.0 + green * 256.0 + blue);
}

/// A FLAG's BAND, as one more instance of the trunk it is on: the same first `Vec`, and in the second the band's color
/// (`packColor`, below zero, where a trunk has its bark's layer) and its height over the trunk's foot.
pub fn packBand(trunk: Trunk, height: f32, rgb: [3]f32) [2]Vec {
    return .{
        .{ trunk.center_x, trunk.center_y, trunk.bottom_z, trunk.shaft_radius },
        .{ trunk.flare, trunk.height, packColor(rgb), height },
    };
}

pub fn unpackColor(color: f32) [3]f32 {
    const whole: f32 = -1.0 - color;
    const red: f32 = @floor(whole / 65536.0);
    const green: f32 = @floor((whole - red * 65536.0) / 256.0);
    const blue: f32 = whole - red * 65536.0 - green * 256.0;
    return .{ red / 255.0, green / 255.0, blue / 255.0 };
}
