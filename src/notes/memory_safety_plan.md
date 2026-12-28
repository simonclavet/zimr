# Memory safety plan - as easy as Rust to find a memory bug, in debug

Simon, Dec 27: "I want to make zimr as safe as possible, and alleviate zig memory problems relative to rust, when
verifying in debug the program. For ship we will always use releasefast. But I want to make it almost as easy as when
working with rust, to find weird memory problems."

**Part 1 is built (Dec 28)**: how it works and how to use it is in `claude.md`, "A DEBUG BUILD FINDS ITS OWN MEMORY
BUGS". To see each kind of bug and its report: `zbuild run-planted-bugs` (`examples/planted_bugs`). **Of part 2, below,
choice 1 is decided and built; the others wait for Simon.** Nothing here costs a release or a ship build anything.

## What Rust refuses, and what finds it here

| the mistake | Rust | zimr, Dec 28 |
| --- | --- | --- |
| a function returns a pointer to its own variable | does not compile | the linter, as far as one file shows it; the rest `-Dsanitize=address`, as it runs |
| a pointer used after its memory was freed | does not compile | every debug build stops at that line |
| a pointer into a list, used after the list has grown | does not compile | the linter refuses it, through calls and files (`stale-pointer`); what it cannot tell stops every debug build at that line, in the run in which the list was full |
| a pointer into a list, used after an entry before it was removed | does not compile | the linter refuses it; what it cannot tell is found only where the list is locked (`lockPointers`) |
| a pointer kept past the frame of its arena | does not compile | every debug build stops at that line (`FrameArena`) |
| two threads on the same memory | does not compile | `-Dsanitize=thread`, in a run in which both touch it |
| a value read before it was given one | does not compile | a pointer: every debug build. A number: nothing |
| an index past the end | stops | stops, as Zig checks each; past a raw pointer's end too |
| memory never freed | allowed | listed as the program ends |

Two differences stay. Rust looks at all the code, a check at what a run goes through: so the tests and the played
scripts are what the checks are worth. And Rust speaks before the program runs, where only the linter does here.

## Part 2: the choices

### 1. A pointer into a list that grows: let the linter say it

    const enemy: *Enemy = &state.enemies.items[i];
    try state.enemies.append(gpa, .{ ... });
    enemy.health -= 1;                              // refused by Rust; here it works until the list is full

The most usual thing that Rust refuses. The heap finds it only when the list happens to be full in that moment.

- **a. A rule in the linter (recommended, first).** In one function: a pointer or a slice taken from `.items`, `getPtr`,
  `getOrPut`, `addOne`; then a call on the same list or map that may move it (`append`, `insert`, `put`, `resize`,
  `ensureTotalCapacity`, `clearAndFree`, `deinit`); then a use of the pointer. It walks what
  `returned-stack-reference` walks since Dec 28, so about 150 lines more. A list with room enough says so with
  `appendAssumeCapacity`, which the rule leaves alone. What passes through a call into another function it cannot see.
- b. Leave it to the heap.

### 2. Numbers read before they were given a value

Zig fills such memory with 0xaa in debug. A pointer read from it stops the program, and a `u32` is 2863311530; but an
`f32` is -0.0000000000003, which passes for zero. So it can look right in debug and go wrong in a ship build, where the
memory holds whatever was there, and nothing names the line.

- a. **Valgrind, by hand (recommended for now).** It works today: `-Dheap=libc -Dcpu=x86_64_v2`, then `valgrind
  <program>`. 20 to 50 times slower, Linux only, and something to install in WSL, which needs Simon's word.
- b. LLVM's MemorySanitizer, by the way the address checks go (`sanitizedExe`), with a second run-time half of our own.
  It follows every bit from memory to the branch that depends on it. It wants the whole program compiled with it, so it
  fits the tests and not a program with a graphics driver; and it has to be a build without the 0xaa, which would count
  as a value. One to two sessions. Worth it once such a bug has cost one.

### 3. Every heap and every reset arena is a watched one

Memory from `std.heap.smp_allocator`, or from std's arena when it is reset, is not watched. Since Dec 28 every app that
zimr runs, and the game with its server, is on `host.heap`, and the arenas of their frames are watched. Std's still are:
the apps inside a launcher, each on a `DebugAllocator` that counts its leaks; the two arenas of the ray tracer's world,
which a test holds to asking for no memory while things move (`raytracer_world.zig`); the one of `zimrnum.zig`'s tape,
between two passes of a training; a browser worker's, between two jobs; and in the game the one that the land of a new
world is built with. Nothing keeps it at these.

- **a. A small rule in the linter (recommended, with 1):** std's heaps are named in `host.zig` alone, and an arena that
  is reset is a `FrameArena`, or a comment at its line says why it is not.
- b. A sentence in `AGENTS.md`, as now.

### 4. When the checks run

- a. Whoever works on pointers, arenas or threads runs them. That is `AGENTS.md` now.
- **b. Before each landing in the game (recommended):** its tests with `-Dsanitize=address`, 3.5 minutes on 4 cores, and
  its first minutes played by script, 1 minute once built. Machine time, no tokens.

### 5. The program one plays while developing

With the address checks the game runs faster than a plain debug build, for LLVM optimizes it: 912 frames of a walk in
5.3 s against 8.3 s, in the cloud, without drawing. It finds more. But it builds in 2 minutes, not in 40 seconds.

- **a. `zig build run` stays as it is, and `-Dsanitize=address` is there for a long play (recommended).**
- b. The checks are what `run` builds in debug.

### 6. The browser

A debug page runs on wasm's own allocator, unwatched: wasm has no pages to close.

- **a. Leave it (recommended).** The same code runs natively, where everything above applies.
- b. A heap for debug pages that fills freed memory and hands it out late. It would find writes after a free, not reads.

## Decisions

- **Choice 1 (Dec 28): a, the rule in the linter**, with a clear way to mark a place that is correct. The leader decided
  it on what the first checker found, below. Built the same day, and further than it is written above, for it follows
  the calls: `stale-pointer`, `tools/stale_pointers.zig`.

## Journal

- **Dec 28.** Part 1. 22 kinds of planted bugs, each found at its line, on Linux and - all but one, a read past the end
  of a global - on Windows (`zig build memory-bugs`). Real ones, found on the way: two functions of the robot scenes
  that returned a pointer to their own variable, and three places where a thread read what another was writing, two in
  `jobs.zig` and one in the new heap. The fast tests, the game's tests, its server and its first minutes, 12,352
  frames, are clean with the address checks; the threads' tests and a walk of 912 frames with the thread sanitizer.
- **Dec 28, the lock of a list.** Simon asked whether the locks of std's lists would find bugs here. Locks at all of the
  1,250 places in a copy of zimr that hold a pointer into a list stopped only correct code, for a lock knows nothing of
  whether the pointer is used again. So the lock stands where foreign code runs: in `zimrphysics.step`, around the
  callbacks. A checker outside of the build, which reads the code and follows calls through functions and function
  pointers, found three real bugs in about 1,600 places: a click on a table's header in `ui.zig`, and two in the game.
  It named five correct places beside them and four in tests. It is the model for the rule of choice 1.
- **Dec 28, the example.** `examples/planted_bugs`: 40 bugs with their reports, in a window and in a terminal.
  `memory-bugs` runs the same ones, so what the example says of debug and ship is what the check saw. A message of
  Vulkan's validation layer now shows the lines that made the call (`MessageCalls`, wgpu_vulkan.zig). The example's
  window, under the thread sanitizer, found that `native_os.servicesIo` was not safe at its first use by two threads.
- **Dec 28, choice 1: `stale-pointer`.** Its first version named 14 places in zimr, 9 of them correct. Now it names none
  that is correct: it goes through a function in the order in which it runs, so a pointer that was looked up again is a
  new one; it knows which field of a struct holds the pointer, and whether the function that gets the struct reads that
  field; and it tells the functions kept in one struct's field from those in another's. In the old code it finds the
  three bugs, two of them seven calls away through a function pointer. In today's it found three tests that went on with
  an old pointer, two in `ui.zig` and one in the game, now rewritten. One loop of the game was right for a reason that
  the rule cannot see, so its list is locked while the loop runs, and a debug build sees to the reason.
