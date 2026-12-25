# readmev2 - the landing page rebuilt around fifteen live demos - the plan (v1, Dec 20 2026)

STATUS: DONE AND SWITCHED (Dec 21): the page this plan built is `src/web/readme.html`, and the one it replaced is
`src/notes/archive/readme_v1.html`. Two ideas are left, each waiting for something (3.5). The journal (section 8) says
how it went. Written under claude.md's "MAKE A PLAN" procedure
(claude.md:146). Worked by the session "Delta Readme (main)", renamed "David Readme (main)", in `C:\dev\zimr` on
main, under the leader (Leader Alex robot): git, `build.zig`, `tools/c2js.zig`, `tools/doc_gate.zig`,
`tools/doc_sync.zig` and any existing example only through it. `src/web/readme.html` stays untouched until Simon
switches.

Simon's request (Dec 20, through the Delta session): a new version of the landing page, built beside it as
`src/web/readmev2.html`. The launcher moves to the bottom. About fifteen small inline demos run through the page, each
showing one main feature, each a small window with a button that makes it fullscreen. PBR on the CPU, the GPU and at
comptime sits right where the page says zimr runs the same Zig code in those three places. At least one demo each for
2D, 3D, the physics comparison, 2D drawing, procedural 3D shapes, fractals, the raytracer, sound, neural network
training, flow matching, the robot, mocap and the fluid sim. Half the current word count: code and results, not the
boring details - each section a little snippet of beautiful code from the repo, a bit of prose, and its demo right
there.

## 0. The goals, stated so they can fail

- **G1 - a second page, the first untouched.** `zig-out/web/readmev2.html` is made by the docs build from
  `src/web/readmev2.html` and published with the site; `git diff src/web/readme.html` stays empty until the switch.
- **G2 - one live demo per feature.** Fifteen sections, each with a demo running in the page: the thirteen features
  above, PBR three ways, and the Dear ImGui port (the "imgui" in zimr's name). Fails if a box does not draw.
- **G3 - half the words.** At most 6,569 words by the counter of 1.1 (the current page: 13,138), code included.
- **G4 - real code.** Every snippet is code that is in the repo now; the build fails when one drifts.
- **G5 - fifteen demos cost what three do.** Never more than three apps alive at once (two on a phone); a demo
  scrolled well away is not running and holds no memory.
- **G6 - fullscreen.** Each demo's window has a button that makes it fullscreen, and a link to its own page where
  a browser has no fullscreen (an iPhone).
- **G7 - every phase publishable.** Each phase ends with `doc-gate` and `doc-sync` green and every demo then on the
  page checked in a browser.
- **G8 - the launcher last.** The full launcher is the page's last demo, after the fifteen.

## 1. What exists - verified in the code

### 1.1 The current page, measured

`src/web/readme.html`, 2,272 lines. Words counted with the tags stripped and the entities decoded (a Python split on
whitespace, per `<h3>` section; `<pre>` blocks counted as code):

| section | prose | code |
|---|---|---|
| intro: title, Simon's lede, the launcher | 684 | 0 |
| What this is | 330 | 0 |
| One language, several outputs | 419 | 34 |
| The application model | 413 | 109 |
| Coming from raylib or ImGui | 235 | 0 |
| 2D drawing | 584 | 165 |
| Input, time, and the math vocabulary | 295 | 0 |
| Shaders in Zig | 398 | 181 |
| Under the hood: how a schema becomes bindings | 303 | 0 |
| Known edges | 175 | 0 |
| Building the graphics demos | 1,062 | 212 |
| GPU compute (kompute) | 312 | 144 |
| Numerics, deep learning and RL | 844 | 99 |
| Web workers, written in Zig | 886 | 325 |
| 3D and assets | 367 | 70 |
| Procedural shapes and mesh editing | 207 | 212 |
| The Dear ImGui port | 195 | 84 |
| Plotting | 196 | 66 |
| The physics engines | 921 | 28 |
| Motion capture and retargeting | 412 | 15 |
| The profiler, entities, and audio | 244 | 0 |
| Peer-to-peer multiplayer | 466 | 0 |
| Under the hood: host, WebGPU layer, rasterizer | 391 | 0 |
| Tutorials | 310 | 0 |
| More walkthroughs | 366 | 0 |
| Examples | 203 | 0 |
| Status | 176 | 0 |
| **total** | **11,394** | **1,744** |

13,138 words; half is 6,569. One live demo today: the launcher, in an iframe right after the lede
(readme.html:88-101).

### 1.2 How a page is published

- `build.zig:7641-7697`: every published page is a row of `doc_pages`; each goes through `tools/docfmt.zig` (the
  shared stylesheet at the `<!--docfmt:style-->` marker, Zig highlighting of `<code class="language-zig">` at build
  time) into `zig-out/web/<name>`. `zig build readme` makes readme.html alone (`build.zig:7688-7693`).
- `dist` mirrors `zig-out/web` into `prebuilt/` (`tools/buildaux.zig:12`), every example's web build included;
  `zig build publish -Dmode=release` force-pushes it to the `pages` branch (`build.zig:11888-11917`), served at
  https://simonclavet.github.io/zimr/. A page in `doc_pages` is published with no other step.

### 1.3 The doc gate (`tools/doc_gate.zig`)

Seven rules over every published page. Three decide this plan:

- **No `<script>`** except in `index.html`, the gallery, named in `script_ok` (`doc_gate.zig:44-47`).
- **The landing page reaches every page** (`doc_gate.zig:84-96`, `:277-295`): `readme.html` must link every other
  published page and no unpublished `.html`. So once `readmev2.html` is published, the gate fails unless
  `readme.html` links it - which G1 forbids - or the gate knows a second landing page.
- **No `<style>`**: the stylesheet in `tools/docfmt.zig` is the only one.

### 1.4 The stylesheet already has a demo window

`tools/docfmt.zig:172-174`: `.demo-embed iframe{display:block;width:100%;aspect-ratio:16/9;}` - the full column
(860 px at most), 16:9, black (`iframe{...background:#000}`, `:169`). An empty frame is a black box of the right
size. The minimal page needs no new CSS.

### 1.5 Every app has a page of its own, with a fullscreen button

- An app built for the web is `web/<name>/index.html` streaming its `<name>.wasm` and loading `../zimr.js` - one
  runtime for every app, fetched once (`build.zig:5031-5047`, `:2295-2298`).
- Every app page carries a fullscreen button unless the app leaves it out (`build.zig:2288-2293`; only
  `go_puzzles_hero` does, `:8394`). It works in a frame that allows fullscreen (the gallery's frames do,
  `src/web/index.html:248`). Safari on iPhone has no fullscreen for anything but a video (`src/bridge.zig:2230-2244`)
  - hence a link to the demo's own page beside every box.

### 1.6 The gallery already runs one app per frame, and tears it down with the frame

`src/web/index.html:238-253`: "A fresh frame per example, so the previous app (its wasm, its GPU device, its audio)
is torn down with its document - and so the frame's own navigations never land in this page's history." This page's
loader is that pattern applied to several frames.

### 1.7 Code on a page can be checked against its source

`tools/doc_sync.zig`: every line of every `<pre><code>` block of a page must appear verbatim (indentation ignored)
in one of its source files; a line ending in `...` is an elision; `<pre class="sketch">` is exempt. A page is a row of
`pairs` (`doc_sync.zig:48`). `zig build doc-sync` runs it (a gate check).

### 1.8 The demos, measured

Wasm sizes in `zig-out/web` (built Dec 20, 11:14), uncompressed (GitHub Pages sends them gzipped, about a third):

    helmet_sw 4.9 MB   hello_world 1.3   fractal_tree 1.1   bone_socket 1.4   shapes_gallery 1.0   mandel_julia 1.0
    raytracer 1.0      ui_full_showcase 1.4   physics_sidebyside 1.6   fluid_sort 1.5   quadruped 1.7
    geno_dance 5.5     zimrnum_fit 2.3   zimrnum_flow 2.6   magic_isomorphic_keyboard 2.2        launcher 38.4

The fifteen: 30.5 MB in all, about 10 MB on the wire, and never more than three at once in memory (G5).

### 1.9 Checking in a browser

`.claude/launch.json`: `zimr-web-python` serves `zig-out/web` on 127.0.0.1:8081 (`zimr-web`, the repo's own
`serve.exe`, on 8080). The preview browser opens `/readmev2.html` there, scrolls, reads the page and its console,
and takes screenshots.

## 2. The decisions - what was considered, and what is proposed

### 2.1 How a demo is embedded (D1)

- (a) **One frame per demo: the example's own page, `<name>/`.** Nothing new to build; each demo is the app the
  gallery and the launcher already run.
- (b) One wasm hosting every demo, launcher-style, drawing into boxes that follow the scroll (one GPU device). Rejected:
  `pushViewport` remaps rendering but not input (`examples/launcher/launcher.zig:13-15`), so a child's own UI would
  mis-hit; and the launcher's wasm is 38 MB.
- (c) The launcher in every box, a hash naming its app: 38 MB a box.
- (d) New small demos written for the page: fifteen new apps with their build rows, smoke runs and checks - weeks -
  each repeating an example that exists.

**Proposed: (a)**, the examples as they are. A new small demo only for a section no example serves, on Simon's word
(none so far).

**AGREED (Simon, Dec 20): "Agree with D1. We will then tweak the demos to be better. The launcher is still the big
hero app that tests many things, but I now want to be able to write prose and code between the demo windows. But yes,
we show existing examples, like in the launcher."** So: the page shows the existing examples, as the launcher does,
with prose and code between their windows; the launcher stays the hero app, whole, at the bottom; and the demos are
improved later for their windows (section 5, after P5) - each an edit of an existing example.

### 2.2 How fifteen demos share one page (D2)

- (a) `<iframe loading="lazy">`, no script: each starts as it nears the screen and never stops. Scroll to the end and
  fifteen apps run at once - fifteen GPU devices and frame loops (the raytracer alone fills a core).
- (b) **A small loader script:** a demo's frame is created when its box scrolls into view and removed when it scrolls
  well away; never more than three alive (two on a phone), the least recently seen stopped first. Removing the frame
  is the one pause that also frees the app's memory, GPU device and audio (1.6).
- (c) Click to run, no script: a play link that loads the demo into its box's named frame. Nothing runs unless asked -
  but nothing stops either, and the page shows nothing live by itself.
- (d) The runtime pauses itself off-screen (an IntersectionObserver in `src/bridge.zig`): the frames stop, but nothing
  is freed - fifteen apps still held in memory - and it is an engine change.

**Proposed: (b).** Its cost, said when asked: a demo scrolled away and back starts again from its beginning (a
network's training, say, starts over).

**AGREED (Simon, Dec 20): "Agree with D2".**

### 2.3 The loader's language (D3)

- (a) **About fifty lines of JavaScript in the page**, as the gallery has (`src/web/index.html:60-453`, about 390
  lines). The doc gate's `script_ok` gains `readmev2.html`.
- (b) Zig, carried to JavaScript by c2js as the worker's program is (`build.zig:2211-2223`, `src/jobs_worker.zig`).
  On message with the lede ("I also don't want to read or write javascript"), but jobs_worker's JS layer is private
  to it, so the loader needs its own, plus a build step to make the script and a docfmt marker to inline it: four
  shared files for fifty lines.

**Proposed: (a) now**, (b) left out as a later option (section 7).

**AGREED (Simon, Dec 20): (b), from the start - "Lets try zig from the start. Lets be ambitious!"** (He wrote "the
gallery loader": read as this page's demo loader. The gallery's own script, `src/web/index.html`, stays JavaScript -
in section 7 as a later option.) The design, studied after the answer:

- **`src/web/demo_loader.zig`** (new, mine): a c2js program like the worker's and the worklet's. It declares the c2js
  primitives it uses as `extern fn` - `js_global`, `js_get`, `js_set`, `js_call*`, `js_str`, `js_func`, `js_free`,
  `js_pin`... (`tools/c2js.zig:330-366`; the pattern of `src/page_audio.zig:36-141`, the smallest such layer) -
  with a handful of helpers over them, and `export fn start()`. Callbacks are plain Zig functions of handles, wrapped
  by `js_func` (`page_audio.zig:693`). About 150 lines with its doc.
- **Built** as the worker's program is (`buildWorkerJs`, `build.zig:2211-2223`): `zig build-obj -ofmt=c -target
  wasm32-freestanding -OReleaseSmall`, then c2js; the JavaScript installed as `zig-out/web/demo_loader.js`, so `dist`
  and `publish` carry it with the page.
- **Started**: c2js writes a program's functions and calls none of them - the bridge appends `;start();` to the
  worker's program (`src/bridge.zig:4748`), and c2js's own pages call `start()` once the document is ready
  (`tools/c2js.zig:11519-11536`). Proposed: a c2js flag, `--start-on-load`, ending the program with that same call -
  additive, read by no other build. The page then holds only `<script src="demo_loader.js" defer></script>`: no
  JavaScript written by hand anywhere. (Without the flag, the tag's `onload="start()"` would be the one call written
  by hand.)
- **Checked**: lint (`zig build lint-check -Dlint-files=src/web/demo_loader.zig`); in the browser, the frames counted
  from the page (P1). The choice of which demo to stop is a pure function of the boxes' last-seen counters, so it can
  carry a `test` of its own.
- **Its cost in memory**: every c2js program's heap is a 16 MB `ArrayBuffer` (`tools/c2js.zig:2324`) - the page pays
  that once, as each demo pays it for its bridge.

### 2.4 The fullscreen button (D4)

**Proposed: the app's own** (1.5), in every frame (`allow="autoplay; fullscreen"`, as the gallery's), and an
"open ↗" link to the demo's own page in each caption. No button of the page's own: it would need new CSS, and a
second button beside the app's.

**AGREED (Simon, Dec 20, his answer relayed from another of his sessions): "(a) app button + link".**

### 2.5 The snippets (D5)

**Proposed:** real code, five to fifteen lines, from the file the demo runs or the engine function it shows, in
`<pre><code class="language-zig">` (docfmt highlights it). Checked by doc-sync: one row of `pairs`, `readmev2.html`
against every file it quotes. The page says once, in a line, that its code is checked against the source.

**AGREED (Simon, Dec 20): "Agree with D5".** A snippet is tidied only by cutting (`...`), never rewritten; no
`sketch` blocks on this page.

### 2.6 The words (D6)

**Proposed:** the ceiling of G3 (6,569) by the counter of 1.1; the aim about 4,000 (section 3.1's estimates).
Simon's lede - 684 words, "I wrote this part of the readme myself" (readme.html:81) - kept as he wrote it, unless he
trims it.

**AGREED (Simon, Dec 20): "Agree with D6".** The lede is copied into readmev2.html word for word.
**Amended (Simon, Dec 20): "fix the lede's p tags and typos".** Each paragraph after the first opened with its
`<p>` (sixteen were missing), and ten slips fixed: "have used", "are no boundaries", "most of" twice, "$150",
"opinionated", "library", "etc.,", no comma before "(Windows", "are definitely". No other word changed.

### 2.7 Phones (D7)

**Proposed:** a phone starts demos as they scroll in, like a desktop, two alive at most. To check in P1 on Simon's
phone: whether a live demo traps the page's scroll under a finger (a canvas takes its touches). If it does: tap to
start, on phones only.

**AGREED (Simon, Dec 20): "Agree with D7".** P1's phone check decides whether phones move to tap-to-start.

### 2.8 The gate (D8)

**Proposed:** until the switch, `readmev2.html` is a second landing page: it must link every published page, as
`readme.html` must, and no landing page has to be linked from the other. At the switch both exceptions go.

**AGREED (Simon, Dec 20): "Agree with D8".**

### 2.9 The switch (D9, later, on Simon's word)

**Proposed:** v2's content goes into `src/web/readme.html` - the same name, so every link to `readme.html` keeps working
(the gallery's, `src/web/index.html:16`) - and `readmev2.html` and the gate's exceptions are removed.

Two things go with it, written down at the switch for Simon's word:
- **What leaves the site.** Most of the old page's detail has a tutorial (section 17 links them), but some has none:
  multiplayer, the profiler, entities, the asset table, the jobs' internals, the walkthroughs. Each is listed at the
  switch with a home proposed (a tutorial's section, or nowhere); the old page stays in git's history either way.
- **claude.md's rule for the readme** (claude.md:905-910: "Keep it current: any change to a path, type, namespace,
  build step, or behavior it describes gets reflected in readme.html the same turn") was written for the long page.
  It is re-worded for the short one: its snippets are held by doc-sync, its demos by the page check.

The other way, considered: keep the old page published as `readme_v1.html`, linked from v2 - nothing leaves the
site, but two long descriptions to keep current, and the old one would drift.

**AGREED (Simon, Dec 20): "Agree with D9".** The switch itself waits for his word that v2 is complete.

**DONE (Simon, Dec 21, 20:48): "Make the new readme public now. Archive the old one".** Steps 1 to 5 below, and the old
page to `src/notes/archive/readme_v1.html`, whole and unpublished. Step 6 is not needed: claude.md's rule for the readme
is as true of the short page. Step 7's detail stays where it lists it, and in the archived page.

**THE SWITCH, WRITTEN DOWN (P5, Dec 20)** - nothing of it done; each shared file on the leader's OK, the whole on
Simon's word:
1. `src/web/readme.html` takes `src/web/readmev2.html`'s content; `readmev2.html` is deleted.
2. `build.zig`: the readmev2 row leaves `doc_pages`, and the readme step's test goes back to `readme.html` alone; the
   loader's install stays (the landing page loads `demo_loader.js`); comments naming readmev2.html name readme.html.
3. `tools/doc_gate.zig`: `landing_pages` back to `readme.html` alone, and `script_ok`'s `readmev2.html` becomes
   `readme.html`; its landing-page test keeps two names of its own.
4. `tools/doc_sync.zig`: the row's `.doc` becomes `src/web/readme.html`.
5. `src/web/demo_loader.zig` and `tools/c2js_cases/demo_loader_test.cjs`: their docs name readme.html.
6. `src/notes/claude.md:905-910` ("Keep it current"), re-worded for the short page: what zimr is, in fifteen live
   demos; their excerpts held to the source by doc-sync, the page by the doc gate; the detail in the tutorials.
7. What leaves the site with the old page - no published tutorial holds it - each with a home proposed:
   - the application model's lifecycle, input, the shader schema's internals and known edges - the shader-authoring
     tutorial holds the schema; the rest stays in `src/zimr.zig`'s module doc;
   - web workers in Zig (jobs, the worker's program, `Group`) - `src/jobs_worker.zig`'s and `src/jobs.zig`'s docs;
   - the asset table - `src/notes/asset_pipeline_plan.md`;
   - the mesh-ops toolkit and plotting - the gallery (`mesh_builder`, `plot_demo`, each with its source);
   - the profiler and entities - `src/profiler.zig`'s and `src/entities.zig`'s docs;
   - peer-to-peer multiplayer - `src/notes/p2p_multiplayer.md`;
   - the physics checks' table and benchmarks - the robots course (`robots.html`) holds most of it;
   - the walkthroughs and the examples table - the gallery, each example beside its source.
8. Before it: Simon's fullscreen check in Chrome, and his phone (D7).

## 3. The page

### 3.1 The outline

| # | section | feature | demo | snippet from | words |
|---|---|---|---|---|---|
| - | title, Simon's lede, links, contents | - | - | - | 750 |
| 1 | One shader, three machines | PBR on the CPU, the GPU and at comptime | `helmet_sw` | `src/shaders/pbr_fs.zig:60-70` (`distributionGgx`), `examples/helmet_sw/helmet_sw.zig:137-195` (the comptime corner, elided) | 260 |
| 1b | One loop, and its three callers (Dec 21) | one Mandelbrot shader on three machines | `mandel_sidebyside` | `examples/mandelbrot_fs.zig` (the loop), `examples/mandel_sidebyside/mandel_sidebyside.zig` (the three calls) | 240 |
| 2 | An app is a struct and three functions | 2D | `hello_world` | `examples/hello_world/hello_world.zig` (`app`, part of `update`) | 200 |
| 3 | One drawing routine, any target | 2D drawing | `fractal_tree` | `examples/fractal_tree/fractal_tree.zig:29-60` (`branch`, over any sink) | 200 |
| 4 | Models, skeletons, animation | 3D | `bone_socket` | `examples/bone_socket/bone_socket.zig` (the animation and the socket) | 180 |
| 5 | Shapes from functions | procedural 3D shapes | `shapes_gallery` | `src/draw3d.zig:793` (`kleinUv`), `parametricMesh` | 170 |
| 6 | Fractals | fractals | `mandel_julia` | `examples/mandel_julia_fs.zig:53-90` (the escape loop) | 170 |
| 7 | A path tracer | the raytracer | `rt_sidebyside` (Dec 21; was `raytracer`) | `examples/rt_fs.zig` (`shaderMain`'s bounce loop, elided) | 170 |
| 7b | Embree, ported (Dec 21) | the Embree port | `zimr_raytracer_v2` | `src/gpu/rt_kernels.zig` (`dispatchTrace`; in the example until 85bcc79c) | 230 |
| 8 | Dear ImGui, ported | the UI | `ui_full_showcase` | `examples/ui_full_showcase/ui_full_showcase.zig` (one window's widgets) | 180 |
| 9 | Two physics engines, one scene | the physics comparison | `physics_sidebyside` | `examples/physics_sidebyside/physics_sidebyside.zig:100-147, 196-197` | 190 |
| 9b | A world to walk in (Dec 21) | first-person physics | `fps_playground` | `examples/fps_playground/fps_playground.zig` (`Hand.carry`) | 210 |
| 10 | A fluid on the GPU | the fluid sim | `fluid_sort` | `examples/fluid_sort/sort_kernels.zig:320-377` (`density`, a kernel) | 190 |
| 10b | Life from thirty-six numbers (Dec 24) | particle life | `particle_life` | `examples/particle_life/life_kernels.zig` (`pullAt`, the law between two particles) | 170 |
| 11 | A robot from MuJoCo's files | the robot | `quadruped` | `examples/quadruped/quadruped.zig:416-418` and its step | 190 |
| 12 | Motion capture on a robot | mocap | `geno_dance` | `src/robot.zig`: `captureScale`, `buildPointSamples`, `solvePointCloud` | 190 |
| 12b | Motion matching (Dec 22) | motion matching | `motion_matching` | `src/motion_matching.zig` (`Controller.step`) | 180 |
| 13 | A network learns what you draw | neural network training | `zimrnum_fit` | `examples/zimrnum_fit/kernels.zig:126` (`trainSteps`) | 190 |
| 14 | Noise flowing into a drawing | flow matching | `zimrnum_flow` | `examples/zimrnum_flow/exact.zig:79` (`answerAt`, the exact velocity) | 190 |
| 15 | Sound | sound | `magic_isomorphic_keyboard` | its `:588` (the instrument) and a note struck | 170 |
| 15b | Under the hood (Dec 21): how Zig becomes a web page (a diagram), the math library, the linter, entities, workers, the rest of the box, the checks, the map | entities; workers | `ecs_solar_system`, `four_ways` | `src/web/demo_loader.zig`, `src/zimrmath.zig`, `tools/zimrlint.zig`, `examples/ecs_solar_system/ecs_solar_system.zig` | 1,390 |
| 16 | Everything else, in one page | the launcher | `launcher` | - | 60 |
| 17 | Tutorials | every published page linked (1.3) | - | - | 260 |
| 18 | Status | the toolchain pin, the size | - | - | 120 |
| 19 | Building zimr, and a project of your own (Dec 21) | the build commands, the template | - | `AGENTS.md` (the setup, the smoke check), `template/README.md` (commands), `template/build.zig.zon` (`.zimr`), `template/build.zig` (`build`) | 1,260 |
| | | | | **total** | **about 4,000** |

Alternatives, if a pick reads wrong once it runs in its box: 2D - `snake`, `ecs_boids`, `goban`; 3D -
`deferred_render`, `cel_shading`; the physics comparison - `ragdoll_compare` (reduced against maximal coordinates);
fractals - `four_ways` (one function at comptime, on the main thread, a worker and the GPU); sound -
`audio_scale_star_hands`, `composer_drum`; mocap - `flow_player`, `mocap_viewer`.

What goes: the application model's details, coming from raylib, input, the shader internals and known edges, the
graphics demos' boilerplate, kompute's and the jobs' internals, the asset table, the mesh ops, plotting, the physics
tables, the retargeting mathematics, the profiler, multiplayer, under the hood, the walkthroughs and the examples
table. Most of it lives on in a tutorial, which section 17 links; what no tutorial holds is listed at the switch
(2.9).

**AGREED (Simon, Dec 20): "Agree with D10"** - the fifteen demos above, in this order; an alternative only if a pick
reads wrong once it runs in its box, on his word.

**Amended (Simon, Dec 21): "The raytracer you put is just the image. It should be the sidebyside."** Section 7 runs
`rt_sidebyside`: one path-tracing shader, `examples/rt_fs.zig`, on the CPU, on the GPU and at comptime. Its snippet is
that shader's bounce loop; `raytracer` stays in the gallery.

**Amended (Simon, Dec 21): "The new raytracer v2, port of embree should get a mention and a demo and a link to its
tutorial, just after the simple raytracer".** Section 7b, "Embree, ported", follows the path tracer: what the port
holds (BVH2 and QBVH8, LOW/MEDIUM/HIGH builds, refit, watertight triangle tests), its kernels' `dispatchTrace` (the
trace specialized at comptime, picked once per ray), `zimr_raytracer_v2` in its box, and the course's tutorial box,
moved there from section 7.

**Amended (Simon, Dec 21): "At the end of the readme, add a substantial section about the important zig build
commands, and how to start a new zimr project from the template".** Section 19, "Building zimr, and a project of your
own", ends the page after Status, with no demo: the one thing to install (the pinned Zig; `. ./.zenv.sh` on Linux)
and the smoke check, both quoted from `AGENTS.md`; zimr's commands as a list in the Tutorials index's style, one
`zig build` line each (a list is not a snippet, so D5 does not reach it, and nothing checks it: its lines were read off
build.zig's steps on Dec 21; a table, tried first, broke the step names at their dashes in its narrow column); then
`template/`: where it builds, the `.path` of its `build.zig.zon`, pinning with `zig fetch`, its `build.zig`, a new
app, and its commands from its README, every block a quote doc-sync checks. Both navigations link it.

**Amended (Simon, Dec 21): "The mandelbrot sidebyside should be used instead of the one with the web worker. Workers
are not sexy enough to be used at the top of the readme. Keep it for the end. Include the fps physics demo in the
readme. Mention a bit the other subjects near the end, for example entities, linter, spirvvopt, ctojs, zimrmath etc.
Look at the file dag graphical representation visualisation. Maybe we should include it. Brainstorm other such ideas to
make our readme more complete and well explained. The best possible readme".** Four sections change:
- 1b takes the workers' place at the top: the shader's loop, then its three callers - the compiler, the software
  rasterizer, the GPU - and `mandel_sidebyside`, moved up from Fractals. Fractals keeps `mandel_julia` and shows only
  the two lines that turn one set into the other.
- 9b, `fps_playground`, follows the physics comparison: the hand that carries a cube as a body among the others.
- 15b, "Under the hood", between Go and the launcher, which stays the last demo (G8): each subject a short paragraph
  and its own code. `four_ways` is there, with what a job is for.
- The map: the import graph, looked at and included. `zig build dag-png` had drawn it on white; it draws on the page's
  black now. The page shows it live (3.5, 7), the layered picture one click away (`dag.png`).

THE CEILING (G3): "more complete" goes past half of the old page's words: about 8,000 now, 61% of its 13,138.

### 3.2 A section

    <h3 id="pbr">One shader, three machines</h3>
    <p>... one to three sentences ...</p>
    <pre><code class="language-zig">... the snippet ...</code></pre>
    <figure class="demo-embed" data-demo="helmet_sw">
        <iframe title="helmet_sw - PBR on the CPU, the GPU and at compile time"></iframe>
        <figcaption>Live: the left half on the CPU, the right on the GPU, the corner baked by the compiler.
            <a href="helmet_sw/">open &#8599;</a> &middot; <a href="index.html#helmet_sw">code</a></figcaption>
    </figure>

The empty frame is the black 16:9 box of 1.4 until the loader starts the app in it.

**Amended (Simon, Dec 21): "The open link is good but we should also have a link to the code/viewer gallery page
that we already have".** Every caption ends in two links: "open", the app's own page, and "code", the example gallery
on that example (`index.html#<name>`, 1.6): the app running, its source files under it.

### 3.3 The loader

- Each `figure[data-demo]` holds an empty frame.
- When a third of a box is on the screen, its app starts: a new frame (`src="<name>/"`,
  `allow="autoplay; fullscreen"`) replaces the empty one - a new frame, so its navigations never enter the page's
  history (1.6).
- When a box is more than a screen's height away, its app stops: an empty frame replaces it.
- Never more than three alive, two where the pointer is coarse; starting one more stops the one seen least recently.
- Without JavaScript the boxes stay black, and each caption's "open ↗" still runs the demo on its own page.

Zig (D3): `src/web/demo_loader.zig`, about 150 lines with its doc, written in P1 and shown whole. Its `start()` reads
the limit from `matchMedia("(pointer: coarse)")`, pins each box's handle (`js_pin`), and makes two
IntersectionObservers - one at a third of a box on screen (start), one with a screen's margin around the view
(stop) - each calling back into Zig through `js_func`. Each callback frees what it made (`js_mark` / `js_reset`). The
page loads it with `<script src="demo_loader.js" defer></script>`.

### 3.4 More demos (P6) - AGREED Dec 20 ("Add all seven. And actually i like cell shading")

Simon, Dec 20, after seeing the page live: "I think we could add more examples, like the star sound example, side by
side mandelbrot, goban hero, explaining the go solver, maybe the 2d/3d big physics demos, maybe others from the
launcher that could be cool? We can now beef up the readme to make it more complete". Proposed, each an existing
example as D1 wants, wasm sizes from `zig-out/web`:

| where | demo | MB | its excerpt |
|---|---|---|---|
| Fractals, a second box | `mandel_sidebyside` (one shader, CPU beside GPU) | 1.4 | none - the section's loop is the shader |
| new, after Fractals: "One function, four machines" | `four_ways` (comptime, main thread, a worker, the GPU) | 1.4 | its escape function, and the job that runs it |
| new, after Dear ImGui: "Plots" | `plot_demo` (the ImPlot port) | 1.4 | a plot's series, from the example |
| new, after the physics comparison: "Each engine's own demos" | `zimrphysics2d_demo` and `zimrphysics_demo`, two boxes | 1.6, 1.6 | one scene, from the 2D testbed |
| new, after the robot: "A planner thinking in real time" | `mpc_cartpole` (iLQR, replanned every frame) | 1.5 | the iLQR step, from `src/robot_mpc.zig` |
| Sound, a second box | `audio_scale_star_hands` (the scale star, two hands) | 2.2 | none - one sentence |
| new, after Sound: "Go, and the computer that plays it" | `go_puzzles_hero` (fights, life and kill puzzles) | 7.3 | `runIteration`, the search's four steps (`examples/goban/goban.zig`, section 7), and UCB1 |

**And `cel_shading`** (Simon: "i like cell shading"), a section of its own after "Models, skeletons, animation":
the toon bunny, its excerpt the band snap of its fragment shader. Eight demos, then - about 1,000 words more, some
4,200 in all, under G3's 6,569. Each new excerpt checked by doc-sync, as D5 has it; the Go section links the goban
tutorial. Left for another day: the other renderers (`deferred_render`, `decals`, `hybrid_render`), `rt_sidebyside`
and `shadowmap_sw` (the three-machines story the helmet already tells), the small 2D games. (`rt_sidebyside` came in
on Dec 21, in place of `raytracer`: 3.1.)

### 3.5 Ideas for the best possible page (Dec 21) - "Do them all" (Simon, Dec 21)

Thirteen ideas, asked for with 3.1's last amendment and agreed whole. Eleven are in the page; two wait for something.

| # | the idea | what it became |
|---|---|---|
| 1 | Fullscreen in the caption, not in the picture | The loader puts "fullscreen" before each "open", where the browser has it, and hides a demo's own button and log strip inside its box: the page and the demos are one site, so it reaches into the frame, and no demo's page changes. It replaces D4's "app button". `mandel_sidebyside` and `rt_sidebyside`: the CPU's label out from under the panel; `four_ways`: a layout for wide windows. |
| 2 | A wall of pictures at the very top | Twenty-four of the gallery's thumbnails under the subtitle, each a link to its section or to the gallery; `docfmt`'s `.wall`. Full rows, at six across and at four: a new one takes the place of another. |
| 3 | What was ported, in one table | First thing under the hood: the original, its modules here and their size, what it is held to. |
| 4 | A character that learned to move | WAITS for the sixteenth night's run, read on Dec 22. The leader's choice: `geno_lab`. Today that is its "track" mode with the policy N15-1 - one network that walks, runs, dances and gets up after its clips, and takes a push; its "steer" mode is made for tonight's policy. Not "free": it falls after some seconds. |
| 5 | Coming from raylib, or from Dear ImGui | A section after "An app is a struct": each original line as a comment over ours. D5's exception is one rule of doc_sync: a comment opening with `// raylib: ` or `// ImGui: ` is let through, and every line of ours is still looked up. |
| 6 | What the tools make of it | `escape`'s WGSL and its JavaScript in two folds, put there by the docs build (`docfmt --made-wgsl`, `--made-js`), so neither can go stale. |
| 7 | A live map | `examples/import_map`: pan, zoom, point at a module or tap it. Its data is `graph.zon`, written by `zig build dag-png`. It replaced the small static picture made for the page earlier the same evening. |
| 8 | A picture for shared links | `zig build share-card`: twelve thumbnails and the name, drawn by zimr with no GPU; the page's `og:image`. |
| 9 | How it is made | Written, then TAKEN OUT the same evening (Simon: "No need to discuss how it is made. My hand written paragraph is enough"). |
| 10 | What does not work yet | Six lines under Status. |
| 11 | The contents beside the text | From 1,300 px up; `docfmt` makes the list from the page's own headings (`<!--docfmt:contents-->`), so no section can be forgotten in it. |
| 12 | Speed, measured | What a page weighs is in, read off the live site: hello world 200,612 bytes of wasm and 153,549 of JavaScript, gzipped. WAITS for a quiet machine: the fluid's step, a physics step, a robot's step beside MuJoCo's (`zig build robot-bench`, `scripts/robot_bench_mujoco.py`), each number with its command. |
| 13 | Motion matching | IN THE PAGE since Dec 22, after "Motion capture on a robot" (the journal). |

Looked at and left out: the workers' box running `rt_workers` instead (a path tracer whose tiles land as the workers
finish - prettier, but Simon said to keep `four_ways`); `net_cursors` in a box (nothing moves until a friend joins and a
server runs); the graph as an SVG (every box could link its file, but the picture would no longer be drawn by zimr).

## 4. Wiring - each edit named, each shared file on Alex's OK

- **`src/web/demo_loader.zig`** (new, mine): the loader (D3, 3.3).
- **`build.zig`**: `doc_pages` gains `.{ .source = b.path("src/web/readmev2.html"), .name = "readmev2.html" }`
  beside readme.html's row (`:7647`), and `zig build readme` makes it too (the test at `:7688` gains
  `or eql(u8, page.name, "readmev2.html")`). A `demoLoaderJs` beside `buildWorkerJs` (`:2211`): the loader to C,
  then to JavaScript with `--start-on-load`, installed as `web/demo_loader.js` and made by `zig build readme` too. No
  app row: every demo is an example that exists.
- **`tools/c2js.zig`**: the flag `--start-on-load` (2.3), ending a plain program with the call of `start()` its own
  pages make once the document is ready (`:11519-11536`). Additive: no build passes it but the loader's.
- **`tools/doc_gate.zig`**: `script_ok` gains `readmev2.html` (D3); the landing page becomes a list, `readme.html`
  and `readmev2.html`, each required to link every published page but the other (D8), with a test case.
- **`tools/doc_sync.zig`**: one row of `pairs` (D5).
- **`tools/dag_png.zig`** (Dec 21): the page's colours, and the layout written as data for `examples/import_map`.
- **`tools/docfmt.zig`** (Dec 21): `.wall` and `.side`, and the `contents`, `made-wgsl` and `made-js` markers.
- **`tools/doc_sync.zig`** (Dec 21): the other library's line, let through (3.5, 5); its test joins `tools-test`.
- **`tools/share_card.zig`**, **`examples/import_map/`**, **`examples/four_ways/escape_javascript.zig`** (Dec 21, new).
- **`build.zig`** (Dec 21, on the leader's OK, after his own push) and **`src/web/manifest.json`**, together, since the
  build refuses a catalogue out of step with its apps: import_map's row and entry, share-card, the readme's made
  functions, the install of `dag.png` and `share_card.png`, doc_sync's test.
- Nothing else in `src/` changes, and in `examples/` only the layout and labels named in 3.5's row 1. Publishing stays Simon's `zig build publish
  -Dmode=release`.

## 5. Phases - each leaves the page publishable (G7)

- **P1 - the skeleton, and the riskiest part first.** readmev2.html with the lede, the contents, section 1
  (`helmet_sw`), the launcher at the bottom, the tutorials and the status; the loader in Zig (D3) and its c2js
  flag; the wiring edits of section 4. Checks: `zbuild doc-gate doc-sync readme`, and lint over the loader; the
  c2js steps the flag could reach (`c2js-canary`, `c2js-diff`), to show the other programs unchanged; in the browser,
  `helmet_sw` starts when scrolled to, draws in its box,
  goes fullscreen from its button and stops when scrolled away, and the launcher likewise; never more than three
  frames alive (counted from the page); no console error. Measured: the tab's memory with one app alive, then three
  (Simon reads Chrome's task manager), and the page's frame times. Then Simon's phone: does a live demo trap the
  scroll (D7)? The limits (three, two) are confirmed or changed here.
- **P2 - graphics:** `hello_world`, `fractal_tree`, `bone_socket`, `shapes_gallery`, `mandel_julia`, `raytracer`.
- **P3 - UI and simulation:** `ui_full_showcase`, `physics_sidebyside`, `fluid_sort`, `quadruped`, `geno_dance`.
- **P4 - learning and sound:** `zimrnum_fit`, `zimrnum_flow`, `magic_isomorphic_keyboard`.
- **P5 - the whole page.** The word count against G3; the page scrolled top to bottom in one pass (every demo starts,
  never more than three alive); Simon's phone pass; the switch's edits written down for his word.

- **Then - the demos made better for their windows** (Simon, D1: "We will then tweak the demos to be better"):
  what each one's window shows (a panel too big for a small box, a first screen that is not the point), listed
  after P5 from the page itself; each tweak an edit of an existing example, so each on Alex's OK and Simon's word.

In every phase: the phase's apps built for the web in release
(`zbuild --complete <app> ... -Dplatform=web -Dmode=release`, about a minute each; anything over ten minutes is
posted on the board first); the browser check posted on the board, since it runs the GPU, and run on Alex's OK; then
`ready: <paths> - <checks>` to Alex. A commit needs Simon's word in this session.

**AGREED (Simon, Dec 20): "Agree with D11".**

## 6. Decisions - for Simon's agreement, asked one at a time

| | decision | proposed | status |
|---|---|---|---|
| D1 | how a demo is embedded | the example's own page in a frame (2.1 a) | AGREED Dec 20 |
| D2 | fifteen demos on one page | the loader: start in view, stop when away, three alive (2.2 b) | AGREED Dec 20 |
| D3 | the loader's language | Zig through c2js, from the start (2.3 b, Simon's pick) | AGREED Dec 20 |
| D4 | the fullscreen button | the app's own, and an "open" link (2.4) | AGREED Dec 20 |
| D5 | the snippets | real code, checked by doc-sync (2.5) | AGREED Dec 20 |
| D6 | the words | at most 6,569, about 4,000; the lede as Simon wrote it (2.6) | AGREED Dec 20 |
| D7 | phones | start on scroll, two alive; tap to start if a demo traps the scroll (2.7) | AGREED Dec 20 |
| D8 | the gate | readmev2.html a second landing page until the switch (2.8) | AGREED Dec 20 |
| D9 | the switch | v2 into readme.html, readmev2.html removed - on Simon's word, later (2.9) | AGREED Dec 20 |
| D10 | the outline | the fifteen demos and their order (3.1) | AGREED Dec 20 |
| D11 | the phases | P1 to P5, then the demos improved (section 5) | AGREED Dec 20 |

## 7. Left out on purpose - each a later option, on its own go

- The gallery's own script (`src/web/index.html`, about 390 lines of JavaScript) in Zig too, on the loader's road
  (D3 chose Zig for this page's loader).
- Posters: a still of each demo in its box before it starts (the gallery's shots are 224 px wide, too small; a
  larger size from `gallery-shots`, which runs every demo headless on the GPU).
- A fullscreen button of the page's own beside each box (new CSS in docfmt).
- The runtime pausing itself off-screen (2.2 d) - for the gallery and every embed, not only this page.
- New small demos written for the page (2.1 d) - D1 chose the existing examples.
- More sections: `four_ways`, `plot_demo`, `worker_png`, `goban`, `ragdoll_compare`.

## 8. Journal

- **Dec 20, 13:00 - v1 written.** Read: readme.html whole (measured: 1.1), the docs build (`build.zig:7577-7700`), the
  doc gate, docfmt's stylesheet, doc_sync, the gallery's frames (`src/web/index.html`), the app page and its
  fullscreen button (`bridgePage`, `bridge.zig`), `dist` and `publish`, the launcher, and the candidate demos (their
  thumbnails in `zig-out/gallery_shots`, their wasm sizes in `zig-out/web`). Every demo in 3.1 is an example that
  exists and is built; no new demo is needed. Nothing built or run.
- **Dec 20, 13:20 - D1 agreed**, with Simon's note recorded under 2.1: the existing examples, as in the launcher, with
  prose and code between their windows; the launcher stays the hero app; the demos tweaked later (section 5, "Then").
  D2 asked.
- **Dec 20 - D2 agreed** ("Agree with D2"): the loader - a demo starts in view, stops when a screen away, three
  alive at most (two on a phone). D3 asked.
- **Dec 20 - D3 agreed: (b), Zig from the start** ("Lets try zig from the start. Lets be ambitious!"). Studied after
  the answer: c2js's primitives and how a program reaches the DOM (`tools/c2js.zig:330-366`, `src/page_audio.zig`),
  and how a program is started - nothing calls `start()` in a plain program (the bridge appends it to the worker's,
  `bridge.zig:4748`). So the plan gained `src/web/demo_loader.zig` (2.3, 3.3), a c2js flag `--start-on-load`, and a
  build step for `demo_loader.js` (section 4). D4 asked.
- **Dec 20, 13:30 - D4 agreed: (a)**, "(a) app button + link" - Simon's words, relayed from another of his sessions:
  each app's own fullscreen button, and an "open ↗" link to the demo's own page. D5 asked.
- **Dec 20 - D5 agreed** ("Agree with D5"): every snippet real code, checked by doc-sync; cut with `...`, never
  rewritten. D6 asked.
- **Dec 20 - D6 agreed** ("Agree with D6"): the page under 6,569 words, about 4,000 aimed at; the lede word for
  word. D7 asked.
- **Dec 20 - D7 agreed** ("Agree with D7"): phones start demos on scroll, two alive at most; P1's check on Simon's
  phone decides whether they move to tap-to-start. D8 asked.
- **Dec 20 - D8 agreed** ("Agree with D8"): readmev2.html a second landing page in the doc gate until the switch.
  D9 asked, with what leaves the site and claude.md's readme rule written into 2.9 first.
- **Dec 20 - D9 agreed** ("Agree with D9"): at the switch, v2 replaces readme.html under its name; what no tutorial
  holds is listed then with a home proposed; claude.md's readme rule re-worded. D10 asked.
- **Dec 20 - D10 agreed** ("Agree with D10"): the outline of 3.1 as written. 3.1's "what goes" corrected: not every
  cut part has a tutorial (2.9). D11 asked.
- **Dec 20 - D11 agreed** ("Agree with D11"): P1 to P5, then the demos improved for their windows. Every decision
  answered; all eleven listed back for Simon's final agreement.
- **Dec 20 - FINAL** ("agree, final, and start working"): P1 begun - the loader and the page written first (mine),
  the shared files' exact edits sent to the leader.
- **Dec 20, 14:45 - P1, the files of my own written and checked outside the build:**
  - `src/web/demo_loader.zig` (404 lines): two IntersectionObservers - in view is the middle half of the screen
    (`rootMargin "-25% 0px"`), far is more than a screen away (`"100% 0px"`); a demo starts 300 ms after the page holds
    still; the room goes to the running demo out of view that came into view least recently, never one in view
    (`demoToStop`, two tests); a far stop arms the settle timer, so a box waiting in view gets the room (found while
    writing the Node checks). zig fmt, ast-check and zimrlint's 62 rules clean; to C, then c2js: 56 KB of JS.
  - `tools/c2js_cases/demo_loader_test.cjs`: the program as the page loads it, against stand-ins for the document,
    the observers and the timers - 8 checks pass; with the stop rule reversed (a planted bug) it fails.
  - `src/web/readmev2.html`: the lede and the tutorials index copied byte for byte (diffed), section 1 (`helmet_sw`),
    the launcher last, the status re-measured (589,000 lines of Zig in `src/` - the old page said 308,000). 1,287 words.
  - The four shared edits (section 4) made on scratch copies and checked there: fmt, lint, and the edited c2js run
    outside the build - without the flag it gives the bridge's JavaScript byte for byte (1,232,256 bytes), with it the
    old output plus the start call; `--html` with it is refused. Sent to the leader as an exact diff; waiting for its
    OK before any of them is touched.
- **Dec 20, 14:48 - the leader's OK** ("yes, apply the four edits now"; uncommitted until Simon's word; per-phase
  additions - a source line in doc_sync's row, sections in readmev2.html - on the board, no asking each time; the
  browser check by day, done by 21:30). Applied against main 89fd9f48 (Bob's build.zig line in): the three tools
  byte-identical to the checked copies, build.zig the same changes. The configure and the checks run next.
- **Dec 20, 14:50 - P1's checks.** `zbuild --complete readme doc-gate doc-sync test-demo_loader demo-loader-test
  tools-test lint-check -Dlint-files=<the five Zig files>`, 36 s: 63/65 steps, 34/34 tests; doc-gate 19 pages clean
  (readmev2.html a landing page with its script); demo-loader-test 8/8 on the build's own `demo_loader.js`;
  readmev2.html 9 snippet lines, 0 drifted. The one failure was not this plan's: 4 quotes in robots.html left in the
  old cast form by the leader's sweep - the leader fixed them (doc-sync 0 drifted).
- **Dec 20, 14:52 - P1 in the browser** (the preview pane, zig-out/web served on 8081, 1024 x 768): at the top of the
  page nothing runs; the helmet's box scrolled to the middle - nothing at 200 ms, its frame running at 1.7 s, title
  kept, `allow="autoplay; fullscreen"`; it draws its three images (CPU, GPU, the compiler's corner); at the launcher
  both run (the helmet still within a screen); at the bottom both are stopped; no console error. NOT SHOWN HERE:
  fullscreen - the pane never answers `requestFullscreen` (pending, neither granted nor refused), on the helmet's own
  page as in the frame, while the frame's policy allows it (`fullscreenEnabled` true inside) - so it waits for Simon's
  Chrome. Frame times read in the pane while the launcher booted and ran: median 35 ms, worst 1,021 ms (the 38 MB
  launcher's start on the page's own thread - same-origin frames share it); the pane was hidden, which throttles, so
  the reading that counts is Simon's in Chrome. Seen for the demos' tweaks: the app's fullscreen button covers part
  of the helmet's compile-time corner; the launcher opens on the helmet, the demo the page showed just above.
- **Dec 20, 15:06 - P1 to be committed on Simon's word** ("Commit Phase 1 now"), through the leader: `ready` sent
  with the paths and the checks. Still open from P1: fullscreen, the phone (D7) and Chrome's figures - Simon's look in
  Chrome.
- **Dec 20, 15:11 - P2 begun** (P1 in main as 1fe03718, pushed): the six sections drafted earlier put in place between
  the helmet and the launcher, six links in the contents, six sources in doc-sync's readmev2 row; the page 2,204 words
  (554 in code). The six apps building for the web in release, with the page's checks.
- **Dec 20, 15:11 - P2's build and checks:** `zbuild --complete hello-world fractal-tree bone-socket shapes-gallery
  mandel-julia raytracer readme doc-gate doc-sync lint-check -Dlint-files=tools/doc_sync.zig -Dplatform=web
  -Dmode=release`: 465/465 steps in 12 s (the wasm were current); doc-gate 19 pages clean; doc-sync readmev2.html
  100 lines, 0 drifted. The browser check waits for Bob viz's GPU runs to end (the board's rule).
- **Dec 20, 15:14 - P2 in the browser** (the preview pane, 1024 x 768, zig-out/web on 8081): all six draw in their
  boxes - hello_world (its first start cold: black at 3 s while the shared runtime loaded, drawn on the next start),
  fractal_tree, bone_socket, shapes_gallery, mandel_julia, raytracer; each stops two sections away and starts again
  on return. At 1024 x 768 at most two ran at once (a box goes far before a third comes in). THE LIMIT, LIVE: at
  1024 x 7000 four boxes in the middle half - three ran, fractal_tree waited (every running demo in view), the two
  that had left the view stopped for room. A fling past seven boxes in 1.9 s started one (shapes_gallery), stopped
  0.7 s later - the hidden pane throttles the observers' callbacks; if real Chrome shows it too, the settle should
  also check that the page has not moved since the timer was set. Fixed: section 4 said "plays its walk" - it plays
  its attack. FOR THE DEMOS' TWEAKS (after P5): hello_world's slider window covers much of its box, its circle sits at
  the corner while the pointer is outside; bone_socket's character reads as a green blob from its default camera (a
  pick to reconsider - D10's alternatives: deferred_render, cel_shading).
- **Dec 20 - P2 to be committed on Simon's word** ("Commit Phase 2 now"): `ready` sent to the leader.
- **Dec 20, 16:13 - P2 in main** (2f8212cb, pushed). **P3 begun:** the five sections drafted while P2 waited -
  ui_full_showcase, physics_sidebyside, fluid_sort, quadruped, geno_dance - put in place before the launcher, five
  links, five sources in doc-sync's row; 13 boxes, 2,839 words (827 in code). Building the five in release.
- **Dec 20, 16:14 - P3's build and browser check:** 474/474 steps (the five in release); doc-gate 19 pages; doc-sync
  readmev2.html 163 lines, 0 drifted. In the preview pane all five draw in their boxes - ui_full_showcase (its whole
  capstone window), physics_sidebyside, fluid_sort, quadruped, geno_dance (playing: its time 0.385 then 1.180) - two
  at most at once. FOR THE DEMOS' TWEAKS: physics_sidebyside prints a ui.window warning on screen in a small box (its
  "controls" content taller than its viewport); fluid_sort's counter reads 0 fps in the hidden pane; geno_dance's
  panel and a white inset crowd its box, and its skinned mesh is off by default.
- **Dec 20 - P3 to be committed on Simon's word** ("Commit Phase 3 now"): `ready` sent to the leader.
- **Dec 20, 16:34 - P3 in main** (2d7f30a1, pushed). **P4 begun:** zimrnum_fit, zimrnum_flow and
  magic_isomorphic_keyboard put in place before the launcher, three links, three sources in doc-sync's row: all fifteen
  demos on the page, 3,219 words (950 in code) - under a quarter of the old page. Building the three in release.
- **Dec 20, 16:35 - P4's build and browser check:** 474/474 steps (the three in release); doc-gate 19 pages;
  doc-sync readmev2.html 194 lines, 0 drifted. In the preview pane all three run in their boxes: zimrnum_fit (its
  drawing, the network's curve, its loss, "the training runs on a Web Worker"), zimrnum_flow (the noise flowing into
  the drawing), magic_isomorphic_keyboard (its start screen, as audio needs a gesture; pressed, the keyboard, "output:
  zimr's renderer, in the audio worklet" - no key played). FOR THE TWEAKS: zimrnum_flow prints the same small-window
  ui.window warning as physics_sidebyside.
- **Dec 20 - P4 to be committed on Simon's word** ("Do it", to "commit Phase 4 now?"): `ready` sent to the leader.
- **Dec 20, 16:40 - P4 in main** (82d5bd1e, pushed): all fifteen demos on the page. **P5:** the whole page in one pass
  (the preview pane, 1024 x 768): all 16 boxes started as they were reached, never more than two at once, nothing
  running after a fling back to the top; 3,209 words of visible text (3,219 by the counter of 1.1, code included) -
  G3 met with room. The switch written down under 2.9 (16:42), for Simon's word. Open: his fullscreen check in
  Chrome, his phone (D7), then the demos' tweaks (section 5's "Then").
- **Dec 20, 17:11 - the publish** (Simon: "Publish now so i can look at it on the web"; the leader's OK for the machine
  and git): `zig build publish -Dmode=release` running - dist, then prebuilt/ force-pushed to origin's `pages`.
- **Dec 20, 17:21 - published and checked live:** the first run failed before any push (one wasm, a Windows
  file error loading std/Random.zig); the second passed, 12543/12543, origin/pages 314c026e -> dd8185eb. After a 404
  while Pages deployed, https://simonclavet.github.io/zimr/readmev2.html serves: styled, 16 boxes, the loader
  running, the helmet drawing its three images. Open: Simon's phone (D7) and fullscreen, now on the live page.
- **Dec 20 - P6 proposed** (Simon: "I think we could add more examples ... We can now beef up the readme"): seven
  more demos written into 3.4 - mandel_sidebyside, four_ways, plot_demo, the two physics testbeds, mpc_cartpole,
  audio_scale_star_hands, go_puzzles_hero with the Go search explained (MCTS, goban.zig's section 7) - for his OK.
- **Dec 20 - P6 agreed** ("Add all seven. And actually i like cell shading"): the seven of 3.4 and cel_shading.
- **Dec 20, 19:21 - P6 built and checked:** the eight demos placed (cel_shading after the 3D section; mandel_sidebyside
  in Fractals; four_ways; plot_demo; both physics testbeds; mpc_cartpole; audio_scale_star_hands in Sound;
  go_puzzles_hero with the Go search) - 25 boxes, 4,215 words (1,390 in code); seven sources in doc-sync's row.
  537/537 steps; doc-gate 19 pages; doc-sync 271 lines, 0 drifted. In the preview pane all nine run in their boxes;
  the 2D testbed's panel reads "Scene 1/137", so the prose says 137. FOR THE TWEAKS: four_ways' four panels sit below
  a 16:9 box; the 2D testbed opens on one box (scene 1) - a livelier first scene; plot_demo opens on its menu of
  kinds; go_puzzles_hero has no fullscreen button of its own (its build row), so only its "open" link.
- **Dec 20 - P6 to be committed, not published** (Simon: "Commit only for now. Improve the readme text and
  structure"): `ready` sent to the leader; the text and structure next, once that commit is in.
- **Dec 20, 19:42 - the text and structure** (Simon: "Improve the readme text and structure"): the 22 sections
  grouped in chapters (h2) - one source, every machine (the helmet, four_ways, the app); graphics; user interface;
  simulation; machine learning - and sound, Go and the launcher each a chapter of its own, their headings raised; the
  tutorials and the status raised too, the tutorial groups to h3. A paragraph on how to read the page (code checked
  by the build, demos that start and stop, fullscreen, "open", the Zig loader) above a contents bar of the ten
  chapters, where the bar had 24 links. Twelve tutorial boxes, readme.html's `tut` form under the heading, in the
  tutorials index's own words. Fixed: the side-by-side Mandelbrot is its own shader (`mandelbrot_fs.zig`), on three
  machines, not "the same" one beside the GPU; the flow page's mean flow said in words; repeats cut (the SPIR-V line
  in Fractals, the fullscreen line in the helmet's caption). The page's description names today's platforms. The
  lede untouched (D6). 4,488 words; the same 21 code blocks and 25 boxes; readme, doc-gate, doc-sync 18/18; seen in
  the preview pane. Uncommitted.
- **Dec 20, 20:18 - the lede's tags and typos** (Simon: "Commit it, and fix the lede's p tags and typos"):
  D6 amended (section 2.6); the lede's words diffed before and after - exactly the ten fixes, 602 to 605 words, nothing
  outside the lede changed; readme, doc-gate, doc-sync 18/18. `ready` sent to the leader for the restructure and this,
  one commit, before tonight's publish.
- **Dec 21, 08:28 - the path tracer side by side, and a code link under every demo** (Simon: "The raytracer you put is
  just the image. It should be the sidebyside. The open link is good but we should also have a link to the code/viewer
  gallery page that we already have"): section 7 runs `rt_sidebyside` - `examples/rt_fs.zig`'s one shader on the CPU
  (left of the line), the GPU (right of it) and the compiler (the corner, four samples a pixel) - and quotes that
  shader's bounce loop, a loop because a shader cannot recurse; doc-sync's row trades `examples/raytracer/raytracer.zig`
  for `examples/rt_fs.zig`. Each of the 25 captions ends "open ... &middot; code", the code link the gallery on that
  example (`index.html#<name>`), and the reading paragraph says so (3.1 and 3.2 amended). The ray tracer course that
  landed this morning (`raytracer-v2-tutorial.html`, d1e85dbc) had no link from either landing page, so doc-gate was
  red on main: readmev2 links it now, a tutorial box in section 7 and a line in Tutorials' Graphics group; readme.html's
  link is not this plan's (D9) and stays the gate's one finding. 4,696 words. rt-sidebyside, readme, doc-sync and
  lint-check of doc_sync.zig green (doc-sync: readmev2 269 lines, 0 drifted); doc-gate's one finding readme.html's.
  In the preview pane: rt_sidebyside runs in its box; its "code" link opens the gallery on it, its five source files
  under it (rt_fs.zig among them). For the tweaks: the "CPU rt_fs" label sits on the panel's title bar, and the
  fullscreen button covers the comptime corner, as in helmet_sw. Uncommitted.
- **Dec 21, 08:29 - the gate green again:** the leader linked the course from readme.html (7b629d32, as gate
  maintenance), so readmev2's tutorial box and Tutorials line now take that index's words and its place, the Graphics
  group's last line. doc-gate: 20 pages, every page reached; readme and doc-gate 15/15. Uncommitted.
- **Dec 21, 09:01 - committed and published** (Simon: "Commit and publish so I can see it on the web"): b6b76841 by the
  leader; the publish mine on the leader's OK, `zig build publish -Dmode=release` from b6b76841, 08:50 to 08:59,
  12614/12614 steps, origin/pages 3124d4a2. GitHub served it at 09:01: the plain URL has the rt_sidebyside box (the
  raytracer box gone), 25 demo boxes and 25 code links, the course linked twice; rt_sidebyside/, its source.json, the
  gallery, the manifest's entry and the course page all 200.
- **Dec 21, 09:24 - "Embree, ported"** (Simon: "The new raytracer v2, port of embree should get a mention and a demo and
  a link to its tutorial, just after the simple raytracer"): section 7b after the path tracer (3.1 amended) - what the
  port holds (BVH2 and QBVH8, LOW/MEDIUM/HIGH, refit, watertight tests), the kernels written once for WGSL, SPIR-V and
  a CPU twin, `dispatchTrace` quoted whole, `zimr_raytracer_v2` in its box with "open" and "code", and the course's
  tutorial box moved there from section 7; doc-sync's row gains `examples/zimr_raytracer_v2/rt_kernels.zig`. 26 boxes,
  13 tutorial boxes, 5,041 words. zimr-raytracer-v2, readme, doc-gate (20 pages), doc-sync (readmev2 293 lines, 0
  drifted), lint-check of doc_sync.zig: 373/373. In the preview pane it runs in its box (the Cornell box, "Spp" rising),
  its code link opening the gallery on its three files. FOR THE TWEAKS: its 640x360 image is drawn at that size in
  the box's corner, not fitted to it, and its 420x520 panel covers most of the image. Uncommitted.
- **Dec 21, 14:13 - "Building zimr, and a project of your own"** (Simon: "At the end of the readme, add a substantial
  section about the important zig build commands, and how to start a new zimr project from the template"): section 19,
  after Status (3.1 amended), linked from both navigations. The setup - the pinned Zig, `. ./.zenv.sh`,
  `zig build zbuild`, the smoke check, AGENTS.md's lines - then zimr's commands, fourteen `zig build` lines in the
  Tutorials index's style, read off build.zig's steps (a table first: its narrow column broke the step names at their
  dashes, seen in the preview), then `template/`: building in place, `.path`, `zig fetch` and `--fork`, its
  `build.zig`, a new app, its README's commands, `project.addTest`, the linter, and `template-check` in the gate.
  doc-sync's row gains AGENTS.md, template/README.md, template/build.zig.zon and template/build.zig; Charlie's pending
  edits to three of them (zimr_charlie, b75f732b) leave every quoted line as it is. 1,295 words; the page 6,342 (G3:
  6,569). readme, doc-gate (20 pages), doc-sync (readmev2 325 lines, 0 drifted) and lint-check of doc_sync.zig: 22/22.
  In the preview pane, 1024 and 375 px wide: one command a line, the code blocks scrolling sideways like the page's
  others, no demo started. Uncommitted.
- **Dec 21, 14:50 - the Embree section follows 85bcc79c** (raytracer_v2 P5-P7, merged into main as 66d0611e by the
  leader, who set doc_sync.zig's edit aside for the merge and put it back): rt_kernels.zig moved to
  `src/gpu/rt_kernels.zig` and `dispatchTrace` changed there - no longer `inline`, two more doc lines on why, no `p`
  argument (it reads the uniform `P`). doc-sync's row names the new path (3.1's row 7b too), and the quote is taken
  again, whole, from lines 1131-1155. The prose gains what the commit brought, each read in the example: the trees
  in the engine as `z.bvtree`, a scene of copies as a tree of trees (TLAS over BLAS, the "Garden" scene), and path
  tracing by default ("Path GI" on the panel, `integrator_mode`'s default). 6,403 words. readme, doc-gate (20 pages),
  doc-sync (readmev2 326 lines, 0 drifted) and lint-check of doc_sync.zig: 22/22; the built page holds the new quote
  and not the old. Not looked at in the preview pane: the demo box is the one that changed, not the page. Uncommitted.
- **Dec 21, 18:10 - both sections to be committed and published** (Simon, in this session: "On the two readmev2
  sections (the Embree section and the new section on building zimr and starting a project from the template): (a)
  commit and publish them now. That covers readmev2.html, readmev2_plan.md and doc_sync.zig."). Main had moved again:
  origin/main 407e07c6 (raytracer_v2 P8 + P8.1) rewrote `dispatchTrace` - only `node_format` stays `comptime`, and
  `query_kind`, the triangle test and the culling are run-time values, the same across a warp, so each shader module
  holds one traversal function. The quote is taken again from its lines 1196-1217 and the sentence before it rewritten;
  the rest of the section, read against P8's example (Path GI by default, the GPU checkbox and its parity probe, BVH2
  and QBVH8, LOW/MED/HIGH, Moller and Woop, Nodes), still holds. 6,390 words. This doc_sync.zig, compiled on its own and
  run on 407e07c6's 78 quoted files with the page: 0 drifted (readmev2 323 lines, the raytracer course 4,705). Here, on
  a8258441: readme, doc-gate (20 pages) and lint-check of doc_sync.zig green, and doc-sync flags the quote's 14 new
  lines against the old file, as it must - so the three files land on top of 407e07c6. Sent to the leader to commit,
  push and publish.
- **Dec 21, 19:21 - the Mandelbrot at the top, the fps demo, "Under the hood", the map, and thirteen ideas**
  (Simon's words in 3.1's last amendment; the ideas are 3.5). 1b, 9b and 15b written, Fractals cut to its two lines,
  `four_ways` moved
  under the hood with what a job is for, both navigations and Status (counted at 8e2bc794: 614,000 lines in `src/`,
  190,000 in 346 examples, 145,000 in `tools/`, 4,607 tests). Each claim read in its source first: spirvopt AIMS at
  spirv-opt's bytes (the robotgpu plan v7 has one module where the two differ), 62 lint rules (build.zig's list), eleven
  MuJoCo models (`scripts/robot_oracle.py`), 103 of 159 modules importing `zm`. THE MAP: `dag-png` redrawn on the page's
  black - 159 modules now, 111 on Dec 6 - and `dag_small.png` for the page, 1484 x 1145: the layered picture was
  unreadable at the page's width, and its full size takes some 118 MB decoded, too much for a phone to hold as a figure.
  doc-sync's row gains mandelbrot_fs, mandel_sidebyside, fps_playground, demo_loader, zimrmath, zimrlint and
  ecs_solar_system. 28 boxes, 7,976 words. readme, doc-gate (20 pages), doc-sync (readmev2 388 lines, 0 drifted) and
  lint-check of doc_sync.zig and dag_png.zig: 22/22. In the preview pane at 1024 and 375 px: the new boxes start, the
  diagram and the map read at both widths, no sideways scroll. NOT CHECKED: a click in the fps demo's box (fullscreen and
  the mouse's aim, from inside a frame) - the pane was hidden, one frame a second. OPEN: the two pictures' install in
  build.zig, on the leader's word once his own line there is pushed (about 20:45); without it the published page would
  show no map. Uncommitted.
- **Dec 21, 20:07 - "Do them all": ten of the thirteen ideas in the page, three waiting** (3.5's table says which and for
  what). Built through a scratch copy of build.zig and of the gallery's catalogue, so that the leader's file and
  everyone's builds stayed as they were. The page: 29 boxes, 49 headings, about 8,650 words. Checks, on that scratch
  build: demo-loader-test 12 (4 new), tools-test, readme, doc-gate (20 pages), doc-sync (readmev2 400 lines, 0 drifted),
  lint-check of every file touched; import_map headless, 60 frames, 0 validation messages. In the preview pane at 375,
  1024 and 1440 px: the wall, the contents beside the text, the folds, the map lit from `ui` by pointing and by a tap, no
  sideways scroll (the ports table caused some at first: its sizes moved under the names). FOUND ON THE WAY: on an iPhone
  `fullscreenEnabled` is undefined, which read as a number is no number, and no number is not zero - the loader would
  have offered fullscreen there; `js_truthy` now, and the test holds it. NOT CHECKED: a real fullscreen, and the fps demo
  taking the mouse inside a box - the pane was not shown on a screen. At 20:09 the leader gave build.zig over: the
  additions written into it and into manifest.json, the scratch copies deleted, and everything run once more on the real
  files - 532/532 steps, the four demos touched headless with 0 validation messages. To the leader to commit, on Simon's
  words in his chat at 20:07: "Try to sync push all agents of this machine as soon as in a stable state".
- **Dec 21, 20:46 - "How it is made" taken out** (Simon: "No need to discuss how it is made. My hand written paragraph
  is enough"): his introduction says it. In main since 6ac790d1: everything before this line. The page is ready to be
  published, on his word in the leader's chat; 3.5's three waiting ideas come after.
- **Dec 21, 20:51 - THE SWITCH** (Simon: "Make the new readme public now. Archive the old one"): `readme.html` is the new
  page, the old one is in the archive, both byte for byte, and build.zig, doc_gate, doc_sync and the loader name one
  landing page again. No page linked an anchor of the old one. `src/web/readmev2.html` is now a few lines that lead to
  readme.html, for a link kept from these two days. readme, doc-gate (19 pages), doc-sync (400 lines, 0 drifted),
  demo-loader-test, tools-test, lint-check: 76/76; in the browser the old address opens the new page, its 48 local links
  and 24 pictures all there. FOUND: the plain install, and so `dist`, failed on main since the assets branch landed -
  build.zig still copied `assets/smiley.png`, moved to `assets/textures/`; the row follows it. The leader publishes, on
  Simon's word in his own chat.
- **Dec 22, 09:25 - MOTION MATCHING, idea 13** (Simon, to the session "Bob motion matching": "Put motion matching demo
  in the readme with a paragraph explaining it"): one section after "Motion capture on a robot", the paragraph, the
  search in the controller's step as its code, `examples/motion_matching` as its demo. `tools/doc_sync.zig` reads
  `src/motion_matching.zig` for this page too. doc-sync 406 lines, 0 drifted; doc-gate green. Written on zimr_bob.
  Looked at in the preview pane, 1,009 and 375 px wide: the box starts, and steers by its keys and by a finger on its
  stick. In a phone's box, 347 x 195 px, the demo's panel hid the character: it waits behind a button there now. Two of
  David Readme's remarks are in the caption: a box hears no key before a click, and the captures' licence by its name.
  OPEN, for every box: a key pressed in one is not kept from the page (`onKeyDown`, src/bridge.zig, never calls
  preventDefault), so the down arrow may scroll the README while it turns the character. The pane's own keys scroll no
  page at all, so this is read from the code, not seen.
- **Dec 24, 22:15 - PARTICLE LIFE** (Simon, to Eliot: "Include and describe this example in the readme. And in the
  laucher."): one section after "A fluid on the GPU": what it is, the law between two particles as its code (`pullAt`),
  how it runs, `examples/particle_life` as its demo. Its tutorial's line moved there from the fluid's section. In the
  wall it took the place of `julia_gallery`, the second fractal there, so that the rows stay full; that one is in the
  gallery as before. The launcher holds the life too, and the page says thirty-eight. doc-sync 424 lines, 0 drifted;
  doc-gate green. In Chromium on a software GPU, 1,280 and 412 px wide: the box starts, and nothing scrolls sideways.
  NOT CHECKED: a real phone.
