//! A shader whose only job is to fail the build if `zm` stops working on the GPU.
//!
//! WHY THIS FILE EXISTS
//!
//! `zimrmath` is the one module allowed to touch `std.math`, and the deal is that every function
//! it wraps is gated on `comptime !is_gpu` with a hand-rolled GPU branch, **verified to compile
//! for a shader**. That last clause had no mechanism behind it. A function was "verified" if some
//! shader in the tree happened to call it, which meant the least-used helpers - exactly the ones
//! most likely to have a broken GPU branch - were the least verified.
//!
//! It caught a real gap the first time it was written. `nan`, `inf`, `floatMax`, `floatMin` and
//! `floatEps` take a TYPE rather than a value, so `perLane` could not help them, and every one
//! answered `@compileError` for a vector type. A shader's working type IS a vector, so
//! `zm.floatEps(zm.Vec)` - a per-lane tolerance, the obvious thing to want - did not
//! compile at all. They splat now, and this file is what keeps them splatting.
//!
//! HOW TO ADD TO IT: call the function on a vector type and fold the result into `acc`. Anything
//! reachable from the entry point is compiled; anything folded into the output survives dead-code
//! elimination at `-O ReleaseFast`, which is how the build runs it. A call whose result is
//! discarded proves nothing, because the optimiser is entitled to delete it.

const zm = @import("zm");
const angle3 = zm.angle3;
const clamp = zm.clamp;
const cross = zm.cross;
const distance = zm.distance;
const distance2 = zm.distance2;
const distance3 = zm.distance3;
const distanceSq3 = zm.distanceSq3;
const dot = zm.dot;
const dot3 = zm.dot3;
const length2 = zm.length2;
const length3 = zm.length3;
const lerp = zm.lerp;
const moveTowards3 = zm.moveTowards3;
const normalize2 = zm.normalize2;
const normalize3 = zm.normalize3;
const safeNormalize3 = zm.safeNormalize3;
const sw = zm.sw;

/// `zm.Vec` IS `@Vector(4, f32)` - four lanes of f32, what a fragment shader actually computes
/// in, and the case the type-parameterized helpers used to reject.
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const nan = zm.nan;
const inf = zm.inf;
const splat = zm.splat;
const smoothStep = zm.smoothStep;
const smoothStep01 = zm.smoothStep01;
const smootherStep = zm.smootherStep;
const smootherStep01 = zm.smootherStep01;
const trunci = zm.trunci;
const _f32 = zm._f32;
const _u32 = zm._u32;

export fn zmGpuProbe(
    out: *addrspace(.storage_buffer) Vec,
    x: Vec,
) callconv(.{ .spirv_fragment = .{} }) void {
    // The five constant helpers, on a VECTOR type. Each one was a compile error here until the
    // `splatTo` change; none of them has a CPU-only path to fall back on.
    var acc: Vec = zm.floatEps(Vec);
    acc += zm.floatMin(Vec);

    // Clamped against the vector `floatMax`, which is the shape a saturating accumulate wants.
    acc = clamp(x + acc, splat(0.0), zm.floatMax(Vec));

    // `isFinite` returns a vector of bools for a vector input, which is what makes the NaN guard
    // a `@select` rather than a branch - branches are what a shader cannot afford per lane.
    acc = @select(f32, zm.isFinite(acc), acc, splat(0.0));

    // A NaN and an infinity built on the GPU side, then selected away. If `nan`/`inf` stopped
    // compiling for a vector type this line would fail before anything ran.
    const poisoned: Vec = nan(Vec) + inf(Vec);
    acc = @select(f32, zm.isNan(poisoned), acc, acc + splat(1.0));

    // The four easing curves on a vector, two with scalar edges: the clamp and the polynomial, lane by lane,
    // without a branch.
    acc += smoothStep01(x) + smootherStep01(x);
    acc += smoothStep(0.25, 0.75, x) + smootherStep(0.75, 0.25, x);

    // The conversions, lane by lane: float lanes into integer lanes with the rounding named (`trunci`), back
    // through `_f32` - the cast a shader writes for a cell index - and once more with `_u32` on the integer lanes.
    acc += _f32(trunci(@Vector(4, i32), acc));
    acc += _f32(_u32(@abs(trunci(@Vector(4, i32), acc))));

    // The vector functions on three lanes, and with a `Vec` beside them. For two `Vec`s every shader calls them; these
    // are the forms written out lane by lane, which a shader is free to use and none might.
    const way: Vec3 = sw(x, "xyz");
    const up: Vec3 = safeNormalize3(cross(way, acc), way);
    const goal: Vec3 = moveTowards3(way, up, distance3(way, up) * dot3(up, acc));
    acc += splat(length3(goal) + length2(goal) + angle3(way, up) + lerp(dot(way, up), distance2(goal, acc), x[3]));
    acc += splat(distance(normalize3(way), normalize2(goal)) + distanceSq3(goal, acc));

    // Folded into the output so ReleaseFast cannot delete the whole thing and call it verified.
    out.* = acc;
}
