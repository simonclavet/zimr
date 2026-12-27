# Double vectors in zimrmath - PAUSED on Dec 27, before any code

Simon, Dec 27: "full double vectors in zimrmath is very appealing. I would like zimrmath to deal with that natively.
It needs to be easy." `Vec` for everything that is not a position in the world, `VecDouble` for positions in the
world; no chunk plus local f32. Duplicated functions, `anytype` or longer names are all fine with him.

Nothing in `src/zimrmath.zig` has changed yet. This is what was counted and tried, and the form it leans to.

## Counted, in a large game built on zimr

Its places are `[3]f64` (508 mentions) and `[2]f64` (40), and it never uses a vector of f64. By a text search, so each
number is a lower bound:

| written by hand | times |
|---|---|
| `x*x + y*y`, a distance along the ground | 131 |
| a place raised or lowered, `.{ p[0], p[1], p[2] + h }` | 63 |
| `x*x + y*y + z*z` | 55 |
| calls of the game's own distance functions (five of them) | 33 |
| place + direction * length, three lines each | 21 |
| place - integer origin into f32, and back, three lines each | 25 |

The two sums of squares count f32 code too. Differences first taken into `dx`, `dy`, `dz` are in the first and third.

## Tried with the pinned compiler (Debug on x86-64; the first two also in ReleaseFast)

- `@Vector(3, f64) + @Vector(3, f32)` compiles and is a `@Vector(3, f64)`: f32 lanes widen by themselves.
- `[3]f64` and `[3]f32` mix with such a vector as they are, and `[3]f64` turns into it and back by assignment.
- An i32 widens into f64 as well: `place - origin` with `origin: [3]i32` is a vector of f64.
- The way down is refused: "expected type 'f32', found 'f64'". `_f32(place - eye)` says it, and works today.
- 3 lanes with 4 lanes is refused: "vector length mismatch".

So the language already gives the operators, and refuses the one dangerous mistake, a place that silently becomes f32.

## What is missing in zimrmath

- `dot`, `length`, `distance`, `normalize` and `dot2`, `length2`, `distance2`, `cross2` take `anytype` but return
  `f32`, so they do not compile for f64.
- `dot3`, `length3`, `distance3`, `cross`, `normalize3` and their family take `Vec` only.

## The form it leans to

- `VecDouble = @Vector(3, f64)`, and a flat one of 2 lanes.
- ONE set of functions under the names of today. They return the lane type of what they are given: f32 for `Vec`, f64
  for a double, f64 for one of each. No second set of names.
- `_f32(a - b)` is the only way from doubles to single.

      const eye: VecDouble = anchor + back * splat3(distance_m);     // was three lines
      const local: Vec3 = _f32(place - floating_origin);             // was three lines
      if (distance2(rabbit.pos, player.pos) < 24.0) { ... }          // was dx, dy, dx*dx + dy*dy

Three lanes, not four: files and network messages keep `[3]f64` and need no conversion, there is no w lane to get into
a length, and both sizes take 32 bytes in memory. THE COST: `Vec` has four lanes, so `place + v` needs `v` cut to three
first. How often a place meets a `Vec` and how often a `Vec3` is the first thing to count; it can still turn this.

Rejected: a struct with methods, which has no operators; a second set of names (`distanceDouble`), which gives concrete
types to the editor but makes the caller say what the compiler knows. It stays the way out if `anytype` disappoints.

## Not done, in this order

1. Count `Vec` against `Vec3` beside places, and the calls that pass a bare `.{ ... }` to functions that would become
   `anytype`: those calls would stop compiling.
2. Measure both lane counts and both forms: compile time, speed on x86-64 and wasm. Nothing of this is measured.
3. Build it, with tests. In a shader a double must give a clear compile error (`requireFloatLike` is the first line of
   most of these functions); `tests/fixtures/wgsl_corpus.txt` must stay as it is, and `zig build zm-gpu` pass.
4. `src/notes/math.md`, then one contained file of the game as proof, then the others one by one.
