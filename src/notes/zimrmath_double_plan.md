# Double vectors in zimrmath: `VecDouble`, a place in the world

Simon, Dec 27: "full double vectors in zimrmath is very appealing. I would like zimrmath to deal with that natively.
It needs to be easy. zimrmath needs to work on gpu. I don't like chunk plus local f32." `Vec` is for "everything really
that is not a position in the world, and `VecDouble` for world positions". Duplicated functions, `anytype` or longer
names were all fine with him: "Find the best solution".

How to use it is in [`math.md`](math.md), "Places in the world". Here are the reasons and the numbers.

## What was written by hand

Counted by a text search in a large game built on zimr, so each number is a lower bound. Its places were `[3]f64` (508
mentions) and `[2]f64` (40), and it had no vector of f64 at all.

| written by hand | times |
|---|---|
| `x*x + y*y`, a distance along the ground | 131 |
| a place raised or lowered, `.{ p[0], p[1], p[2] + h }` | 63 |
| `x*x + y*y + z*z` | 55 |
| calls of the game's own distance functions (five of them) | 33 |
| place + direction * length, three lines each | 21 |
| place - integer origin into f32, and back, three lines each | 25 |

The two sums of squares count f32 code too. Differences first taken into `dx`, `dy`, `dz` are in the first and third.

## What Zig gives, and what was missing

`@Vector(3, f64)` already has the operators, and the rules a game wants (tried with the pinned compiler):

- f32 lanes widen beside it by themselves: a `Vec3`, a `[3]f32`; whole numbers too (`[3]i32`), since each fits an f64.
- `[3]f64` turns into it and back by assignment.
- The way down is refused: "expected type 'f32', found 'f64'". `_f32(place - eye)` says it.
- 3 lanes beside 4 are refused: "vector length mismatch".

zimrmath's functions were what did not take it. `dot`, `length`, `distance`, `normalize` and `dot2`, `length2`,
`distance2` took any type and answered in f32; `dot3`, `length3`, `distance3`, `cross`, `normalize3` took a `Vec`
alone; `floor`, `round`, `blend`, `sw`, and `lerp` with a `t` in f64 did not compile. (`min`, `max`, `clamp`, `lerp`
with a `t` in f32, `fract`, `abs`, `isFinite` and `_f32` did.)

## The form

**One set of functions, under the names of today.** The number in a name is how many lanes are read, each takes
whatever has that many, and the answer is in the widest of the lanes:

    pub fn distanceSq2(v0: anytype, v1: anytype) @TypeOf(v0[1], v1[1], @as(f32, 0)) {
        comptime requireSameSpace(@TypeOf(v0), @TypeOf(v1));
        const Lane = @TypeOf(v0[1], v1[1], @as(f32, 0));
        const dx: Lane = v1[0] - v0[0];
        const dy: Lane = v1[1] - v0[1];
        return dx * dx + dy * dy;
    }

**`requireSameSpace`** is what `anytype` alone would not have. `distance` and its kind, `moveTowards2` and `lerp` go
from one point to another, and from a place in the world to something in f32 they do not compile, because what is in f32
is counted from another origin, as everything drawn is. Zig alone widens it and gives a number that means nothing.

**Three lanes, not four.** Beside its places the game has about 122 mentions of `Vec3` or `[3]f32`, 113 of whole-number
origins (`[3]i32`) and 72 of `Vec`. Three lanes go together with the first two as they are, and have no w to get into a
length. The price: beside a place, a `Vec` is cut to its first three lanes, `place + sw(v, "xyz")`.

**In a shader** `VecDouble` and `_f64` stop with a sentence that says what to send instead. WGSL, the language of a
browser's shaders, has no f64.

## What it costs

ns for each of 1024 bodies, ReleaseFast, best of 12; "by hand" is `[3]f64` and `dx*dx + dy*dy`. The answers are the
same to the last bit.

| | x86-64 | | wasm, simd128 | |
|---|---|---|---|---|
| | by hand | zm | by hand | zm |
| within 24 m along the ground, `distanceSq2` | 0.69 | 0.71 | 0.67 | 0.75 |
| the nearest in space, `distanceSq3` | 1.13 | 3.32 | 3.96 | 4.28 |
| the same functions on `[3]f64` fields | 1.13 | 1.11 | 3.96 | 3.94 |
| move, then `_f32(place - origin)` | 2.24 | 2.22 | 3.54 | 3.19 |
| follow, `lerp` | 1.77 | 1.83 | 1.86 | 1.93 |
| walk, `moveTowards2` | 3.54 | 3.60 | 5.00 | 3.70 |

One line stands out: LLVM works on several bodies at once when their places are arrays, and not when they are vectors.
The functions take arrays as well, so a loop over thousands of places can keep `[3]f64` fields and lose nothing.

Compile time, 3000 calls: 52 to 56 ms for one set of generic functions against 47 ms for separate names (types only),
3.9 s against 3.6 s in ReleaseFast, once each.

## The shaders are what they were

The 94 shaders of the corpus, compared as WGSL before and after, function by function: 51 are the same to the byte, 40
but for the numbers and names the compiler gives out, and 3 (`raycube_fs`, `rayshadow_fs`, `rt_fs`) write
`safeNormalize3`'s splat in place where they called a function for it. For that, `dot3` and `cross` of two `Vec`s go
their old way, and the forms written out lane by lane are functions of their own (`dot3Lanes`, `crossLanes`): where a
body has `v[0]` in it, a shader gets a copy of the whole argument.

## Tried and left

- **Names of their own** (`distanceDouble`, ...). They give the editor concrete types, but twice the names, and
  `distanceDouble(place, drawn_point)` compiles: a `Vec3` widens into the parameter.
- **Four lanes.** Goes together with a `Vec`, but not with `[3]f64`, `Vec3` or `[3]i32`, needs a value for w in every
  place, and that w gets into `length`.
- **A struct with methods.** No operators in Zig.
- **A chunk and an f32 inside it.** Simon does not want it.
- **`along(place, direction, meters)`**, a helper for the most common three lines. The operators say it already:
  `eye + look * splat3(meters)`.

## Turning a file over

1. The field: `place: VecDouble`. `[3]f64` stays in messages, saves and `extern struct`s, and where a loop goes over
   the axes at run time (a vector's lanes are chosen at compile time).
2. Three lines on x, y and z become one; the file's own distance functions become `distance2`, `distanceSq2`,
   `distance3`.
3. `_f32(place - origin)` on the way to what is drawn, `_f64(local) + origin` on the way back.
4. Where every machine has to get the same numbers, keep the order of the steps, and where they are in f32 and where in
   f64. Compare a hash of the run before and after.
5. `sw`, zimrmath's lanes by name, is a name of the file then: a local variable that is called so needs another one.

The first file went over on Dec 27: animals that run on closed paths through the world. Its 3,462 lines became 3,334, and
its own distance function (15 calls) and its way to the drawn origin (5 calls) are gone. A run of it before and after
gave the same 7.5 million numbers to the last bit: 369 paths near the middle of the world and 7,000 km out, the animals
on them at five frame rates, all that is drawn, sent and saved. One ray test went to f32 with it, after the subtraction
of its two places, and finds the same target for each of 12,000 rays.
