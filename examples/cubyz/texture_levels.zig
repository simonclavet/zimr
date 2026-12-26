//! examples/cubyz/texture_levels.zig - the smaller copies of a block's 16x16 picture.
//!
//! On a far face many texels fall into one pixel. Drawn from the full picture, the pixel shows one of them, and another
//! one as soon as the eye moves: distant grass and leaves sparkle. So a GPU reads a far face from a smaller copy, whose
//! texels are the means of those they stand for. `BlockTextureArray` in `renderer.zig` uploads the copies as the
//! texture's mip levels.
//!
//! Nothing here asks the engine, so the tests run without a GPU.

const std = @import("std");
const zm = @import("zm");
const _f32 = zm._f32;
const assert = zm.assert;
const clamp = zm.clamp;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const film_look = @import("shaders/film_look.zig");

/// The side of a full picture, in texels.
pub const full_side: u32 = 16;
/// The full picture and its copies, each half the side of the one before: 16, 8, 4, 2 and 1.
pub const level_count: u32 = 5;
/// A full picture's bytes, RGBA8 (sRGB RGB + linear alpha).
pub const FullPicture = [full_side * full_side * 4]u8;

/// The side of level `level`, in texels; level 0 is the full picture.
pub fn sideOf(level: u32) u32 {
    assert(level < level_count, @src());
    return full_side >> @intCast(level);
}

/// Writes level `level` of `full` into `out_pixels`: each texel is the linear-light mean of the square of sRGB texels
/// it stands for, re-encoded to sRGB bytes so hardware `.rgba8_unorm_srgb` sampling conserves energy across distance.
/// The mean is taken from the full picture every time, so that no level adds its rounding to the next one's. A texel's
/// color counts by how opaque it is: nobody sees the color of a clear texel, and it must not tint its neighbors.
pub fn writeLevel(full: *const FullPicture, level: u32, out_pixels: []u8) void {
    const side: usize = sideOf(level);
    const span: usize = full_side / side;
    assert(out_pixels.len == side * side * 4, @src());
    if (level == 0) {
        @memcpy(out_pixels, full);
        return;
    }
    const covered: u32 = @intCast(span * span);
    const inv_covered: f32 = 1.0 / _f32(covered);
    for (0..side) |row| {
        for (0..side) |column| {
            var alpha_sum: u32 = 0;
            var alpha_f_sum: f32 = 0.0;
            var seen_lin: [3]f32 = @splat(0.0);
            var plain_lin: [3]f32 = @splat(0.0);
            for (0..span) |down| {
                for (0..span) |right| {
                    const texel: usize = ((row * span + down) * full_side + column * span + right) * 4;
                    const alpha: u32 = full[texel + 3];
                    const alpha_f: f32 = _f32(alpha) / 255.0;
                    alpha_sum += alpha;
                    alpha_f_sum += alpha_f;
                    for (0..3) |channel| {
                        const lin: f32 = film_look.srgbToLinearChannel(_f32(full[texel + channel]) / 255.0);
                        seen_lin[channel] += lin * alpha_f;
                        plain_lin[channel] += lin;
                    }
                }
            }
            const out: usize = (row * side + column) * 4;
            for (0..3) |channel| {
                const mean_lin: f32 = if (alpha_sum > 0)
                    seen_lin[channel] / alpha_f_sum
                else
                    plain_lin[channel] * inv_covered;
                const srgb_f: f32 = film_look.linearToSrgbChannel(mean_lin) * 255.0 + 0.5;
                const byte_val: u32 = @trunc(clamp(srgb_f, 0.0, 255.0));
                out_pixels[out + channel] = @intCast(byte_val);
            }
            out_pixels[out + 3] = @intCast((alpha_sum + covered / 2) / covered);
        }
    }
}

test "every level is half the side of the one before, down to a single texel" {
    try expectEqual(full_side, sideOf(0));
    for (1..level_count) |level| {
        try expectEqual(sideOf(@intCast(level - 1)), sideOf(@intCast(level)) * 2);
    }
    try expectEqual(@as(u32, 1), sideOf(level_count - 1));
}

test "level 0 is the picture itself" {
    var picture: FullPicture = undefined;
    for (&picture, 0..) |*byte, i| {
        byte.* = @truncate(i * 37 + i / 64);
    }
    // An opaque picture: a clear texel's color is not kept, nobody sees it.
    for (0..full_side * full_side) |texel| {
        picture[texel * 4 + 3] = 255;
    }
    var copy: FullPicture = undefined;
    writeLevel(&picture, 0, &copy);
    try expectEqual(picture, copy);
}

test "every level preserves the picture's mean linear light and lets as much light through" {
    var picture: FullPicture = undefined;
    var lin_sums: [3]f32 = @splat(0.0);
    var alpha_sum: u32 = 0;
    for (0..full_side * full_side) |texel| {
        const grain: u8 = @truncate((texel * 73 + texel / 16 * 31) % 97);
        const pixel = [4]u8{ 60 + grain, 140 + grain, 20 + grain, 255 };
        picture[texel * 4 ..][0..4].* = pixel;
        for (0..3) |channel| {
            lin_sums[channel] += film_look.srgbToLinearChannel(_f32(pixel[channel]) / 255.0);
        }
        alpha_sum += pixel[3];
    }
    for (0..level_count) |level| {
        const side: usize = sideOf(@intCast(level));
        var level_pixels: FullPicture = undefined;
        writeLevel(&picture, @intCast(level), level_pixels[0 .. side * side * 4]);
        for (0..3) |channel| {
            var sum_lin: f32 = 0.0;
            for (0..side * side) |texel| {
                sum_lin += film_look.srgbToLinearChannel(_f32(level_pixels[texel * 4 + channel]) / 255.0);
            }
            const mean_lin: f32 = sum_lin / _f32(side * side);
            const full_mean_lin: f32 = lin_sums[channel] / _f32(full_side * full_side);
            try expect(@abs(mean_lin - full_mean_lin) < 0.004);
        }
        var a_sum: u32 = 0;
        for (0..side * side) |texel| {
            a_sum += level_pixels[texel * 4 + 3];
        }
        const mean_a: f32 = _f32(a_sum) / _f32(side * side);
        const full_mean_a: f32 = _f32(alpha_sum) / _f32(full_side * full_side);
        try expect(@abs(mean_a - full_mean_a) < 0.6);
    }
}

test "clear texels thin a level out without tinting it" {
    // Red, opaque, on the left half; the right half clear, and black where nobody sees it.
    var picture: FullPicture = @splat(0);
    for (0..full_side) |row| {
        for (0..full_side / 2) |column| {
            picture[(row * full_side + column) * 4 ..][0..4].* = .{ 200, 10, 10, 255 };
        }
    }
    var last: [4]u8 = undefined;
    writeLevel(&picture, level_count - 1, &last);
    try expectEqual([4]u8{ 200, 10, 10, 128 }, last);
}
