//! Integers wider than 128 bits. Zig's C backend keeps one in memory - a `struct int_128x2` of two 128-bit limbs, low
//! limb first - and does its arithmetic through zig.h's `_big` helpers, which take the operands' addresses:
//! zig_mul_big, zig_add_big, zig_shr_big, zig_clz_big, zig_u128_truncate_big, ... Since 0.18.0-dev.1452 Zig's float
//! formatter (std/fmt/fp.zig) multiplies two u128s into a u256 in ReleaseSmall, so every program that prints a float
//! reaches them (float_format_u128). This case drives each helper c2js lowers on its own - unsigned and signed,
//! wrapping and not, shifts across the limb boundary, counts, comparisons, casts both ways - and a u256 constant,
//! whose limbs the data image holds as `zig_init_u128(hi, lo)`. The answer is a checksum of every result's 32-bit
//! words: native ground truth vs transpiled.

const big_constant: u256 = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210_0f1e_2d3c_4b5a_6978_8796_a5b4_c3d2_e1f0;

/// Folds the eight 32-bit words of `x` into `acc`, low word first.
inline fn mixWords(acc: *u32, x: u256) void {
    var rest: u256 = x;
    var word_index: u32 = 0;
    while (word_index < 8) : (word_index += 1) {
        acc.* = (acc.* *% 33) +% @as(u32, @truncate(rest));
        rest >>= 32;
    }
}

/// Folds a small value into `acc`.
inline fn mixSmall(acc: *u32, x: u32) void {
    acc.* = (acc.* *% 33) +% x;
}

export fn run_test() i32 {
    var acc: u32 = 5381;

    // A u128 widened (zig_big_intCast_u128), and products that fill the high limb (zig_mul_big, zig_mulw_big).
    var wide: u128 = 0xffff_ffff_ffff_ffff_ffff_ffff_ffff_fff1;
    _ = &wide;
    var a: u256 = wide;
    var b: u256 = 0x1_0000_0000_0000_0003;
    _ = &b;
    const product: u256 = a * b;
    mixWords(&acc, product);
    mixWords(&acc, product *% product);

    // Carries and borrows across the limb boundary (zig_add_big, zig_addw_big, zig_sub_big, zig_subw_big).
    mixWords(&acc, a + a);
    mixWords(&acc, product +% big_constant);
    mixWords(&acc, product - a);
    mixWords(&acc, a -% product);

    // Shifts across the limb boundary (zig_shl_big, zig_shlw_big, zig_shr_big).
    var shift: u8 = 100;
    _ = &shift;
    mixWords(&acc, a << shift);
    mixWords(&acc, product >> shift);
    mixWords(&acc, big_constant >> 3);

    // Bitwise (zig_and_big, zig_or_big, zig_xor_big, zig_not_big).
    var constant_copy: u256 = big_constant;
    _ = &constant_copy;
    mixWords(&acc, product & constant_copy);
    mixWords(&acc, product | constant_copy);
    mixWords(&acc, product ^ constant_copy);
    mixWords(&acc, ~product);

    // Counts (zig_clz_big, zig_ctz_big), zero included.
    var zero: u256 = 0;
    _ = &zero;
    mixSmall(&acc, @clz(product));
    mixSmall(&acc, @ctz(a << shift));
    mixSmall(&acc, @clz(zero));
    mixSmall(&acc, @ctz(zero));

    // Comparisons (zig_cmp_big) and @min / @max.
    mixSmall(&acc, @intFromBool(product > a));
    mixSmall(&acc, @intFromBool(product < a));
    mixSmall(&acc, @intFromBool(a == constant_copy));
    mixWords(&acc, @min(product, constant_copy));
    mixWords(&acc, @max(product, constant_copy));

    // Back to narrower values (zig_u128_truncate_big, zig_u64_intCast_big, zig_u32_truncate_big).
    const low_limb: u128 = @truncate(product);
    mixSmall(&acc, @as(u32, @truncate(low_limb >> 96)));
    const top_bits: u64 = @intCast(product >> 192);
    mixSmall(&acc, @as(u32, @truncate(top_bits)));

    // Signed: sign extension on widening (zig_big_intCast_i32), on loads, and in an arithmetic shift right; the bits
    // read back unsigned (zig_big_bitCast_big).
    var small_negative: i32 = -12345;
    _ = &small_negative;
    var s: i256 = small_negative;
    s = s * @as(i256, big_constant >> 8);
    mixWords(&acc, @bitCast(s));
    mixWords(&acc, @bitCast(s >> 150));
    mixSmall(&acc, @intFromBool(s < 0));
    mixSmall(&acc, @as(u32, @bitCast(@as(i32, @truncate(s >> 200)))));
    a = 0;
    mixWords(&acc, a);

    return @intCast(acc & 0x7fffffff);
}
