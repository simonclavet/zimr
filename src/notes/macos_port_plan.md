# macOS port plan - zimr on macOS through Cocoa, Vulkan-on-Metal, and CoreAudio

Version 2, Dec 30, 2026. **Status: ALL 9 DECISIONS AGREED (`MC-D1`..`MC-D9`), made precise against `main` (`8d54508`)
and reviewed for likely breakages. No implementation until Simon gives an explicit go.**

This is `platforms_plan.md`'s Phase E ("macOS") planned in detail, following the shape of `linux_port_plan.md` Version
2 and updated for everything that has landed since Oct 7 (the platform contract, `native_window.zig`, `x11.zig`,
`platform/linux.zig`, `tools/elf_needs.zig`, `system_font.zig`, pull-thread audio, file pickers and drops, WebSockets).

Its primary references studied in full:
- **Mach** (`https://code.hexops.org/hexops/mach.git`, `main` `c3729e1` and `emi/core-macos` `2f0f825`):
  `src/core/macOS.zig` (1,797 lines), `src/sysaudio/coreaudio.zig` + `coreaudio_c.zig`, `src/sysgpu/vulkan.zig`,
  `build.zig`, `build.zig.zon`.
- **zimr's own multiplatform design**: `src/notes/platforms_plan.md`, `src/notes/platform_api.md`,
  `src/notes/linux_port_plan.md`, and the current implementations in `src/native_window.zig`, `src/native_loop.zig`,
  `src/native_input.zig`, `src/native_os.zig`, `src/wgpu_vulkan.zig`, `src/vk.zig`, `tools/vk_gen.zig`,
  `tools/vk_abi_check.zig`, `src/platform/linux.zig`, `src/platform/windows.zig`, `src/x11.zig`, `src/sound.zig`,
  `src/system_font.zig`, `src/ui.zig`, `build.zig`.
- **GLFW (`cocoa_window.m`, `cocoa_init.m`), SDL3 (`SDL_cocoawindow.m`, `SDL_cocoakeyboard.m`), sokol (`sokol_app.h`,
  `sokol_audio.h`)** as recorded in `platforms_plan.md` sections 3 and 8.

**The central constraint:** neither Simon nor this sandbox has a Mac right now (Simon has a recent iPad and plans to
use Apple Developer Program / CI / TestFlight rather than buying a Mac). Just as `linux_port_plan.md` was designed to
be built and verified from Windows before ever opening an X server, **macOS is built, linked, and verified on Windows
and Linux without an Apple SDK**, and every risk that only macOS hardware can trigger is analyzed in Section 6 and
mitigated with compile-time layout assertions, binary verification (`tools/macho_needs.zig`), host unit tests, and one
concise first-boot checklist.

Line numbers below are `main` on Dec 30 (`8d54508`); they drift as files change, the shapes do not.

---

## 0. The plan on one screen

| | |
|---|---|
| **Goal** | every example a native macOS program: `zig build <app> -Dplatform=macos` -> `zig-out/macos/<app>` (plus optional `.app` bundle), from the same app code, cross-compiled and linked from Windows or Linux with zero Apple SDK |
| **ObjC bridge** | pure-Zig runtime bridge (`src/objc.zig`) loading `/usr/lib/libobjc.A.dylib` and Apple frameworks via `dlopen` at run time (`MC-D1`); handles both `aarch64` (`objc_msgSend`) and `x86_64` (`objc_msgSend_stret`) |
| **Window** | Cocoa (`src/cocoa.zig`): `NSApplication`, `NSWindow`, custom `ZimrView` (`NSView` + `CAMetalLayer` + `NSTrackingArea` + `NSTextInputClient`), `ZimrWindowDelegate`, minimal `NSMenu` (`Cmd+Q`) |
| **GPU** | the existing Vulkan 1.3 host (`src/wgpu_vulkan.zig`), adding `VK_EXT_metal_surface`, `VK_KHR_portability_enumeration`, and `VK_KHR_portability_subset` (`MC-D2`) — works with KosmicKrisp (Apple Silicon, macOS 15+) and MoltenVK (Apple Silicon & Intel, macOS 13+) |
| **Loop** | zimr's shared `src/native_loop.zig` (selected once in `src/native_window.zig`), pumping AppKit via `nextEventMatchingMask:untilDate:inMode:dequeue:` (`MC-D3`) — single-threaded, zero locks |
| **Input** | Apple `kVK_*` physical keycodes (all 104 `dom_input` keys) -> `dom_input.keyboardKeyFromDomCode`; `flagsChanged:` with per-side `NX_DEVICE*` masks; `Cmd`+`keyUp:` handled directly in `pump()` (no ObjC blocks); text & IME via `NSTextInputClient`; DOM button remap (macOS `1<->2`); trackpad vs wheel scroll scaling; `CGAssociateMouseAndMouseCursorPosition` pointer lock; `Cmd` editing shortcuts in `ui.zig` (`MC-D8`) |
| **Sound** | CoreAudio `AudioUnit` (`kAudioUnitSubType_DefaultOutput`) via `dlopen(AudioToolbox)` (`src/coreaudio.zig`, `MC-D6`): zero-copy, zero-allocation real-time pull callback directly into `src/sound.zig`'s pure-Zig SIMD mixer, structured for iPadOS (`RemoteIO`) reuse |
| **Binary** | `aarch64-macos.13.0` default, optional `-Dmacos-arch=x86_64` (`MC-D4`): links `/usr/lib/libSystem.B.dylib` only (Zig's bundled `libSystem.tbd`), ad-hoc signed (`LC_CODE_SIGNATURE`) by Zig's Mach-O linker |
| **Packaging** | raw `zig-out/macos/<app>` by default + optional `.app` bundle builder `tools/macos_bundle.zig` (`MC-D5`) |
| **Scope** | Pass 1 = Core path M1–M7; Pass 2 = M8–M9 (`MC-D9`) |
| **Checked without a Mac** | full Mach-O cross-link in `platforms-check`; `tools/macho_needs.zig` (dylibs, minos <= 13.0, `LC_CODE_SIGNATURE`); comptime ABI layout asserts; `vk-abi-check` for `VkMetalSurfaceCreateInfoEXT`; host unit tests for all 104 keycodes, coords, button remap, modifiers, `translateMacos`, `objc` ABI dispatch, CoreAudio helpers, Mach-O parser; `native-wgsl-check`; lint |
| **Checked on a Mac / CI** | `macos-abi-check` against Xcode SDK headers; first-boot checklist (or GitHub Actions `macos-15` Apple Silicon runner) |

| Pass | Stage | Scope | Exit, verified without a Mac |
|---|---|---|---|
| **Pass 1** | **M1** | `-Dplatform=macos` in `build.zig` (zimr + `Project`) + `tools/macho_needs.zig` | Mach-O launcher linked & verified by `macho_needs` in `platforms-check`; `macho_needs` unit tests pass; web/Windows/Linux unchanged |
| **Pass 1** | **M2** | Vulkan macOS surface & portability: `vk_gen.zig`, `vk.zig`, `vk_abi_check.zig`, `wgpu_vulkan.zig`, `native_os.zig` search paths | `vk-abi-check` passes; `wgpu_vulkan.zig` compiles cleanly for Windows, Linux, headless, and macOS |
| **Pass 1** | **M3** | `src/objc.zig` (pure-Zig Objective-C runtime bridge, `aarch64` + `x86_64` ABI) | comptime ABI tests + `objc` host unit tests pass; compiles cleanly for `aarch64-macos` & `x86_64-macos` |
| **Pass 1** | **M4** | `src/cocoa.zig` core window + `native_window.zig` + `native_loop.zig` + `native_input.zig` (`kVK_*`, `translateMacos`) + `src/platform/macos.zig` skeleton | full macOS link (`hello_world`, `launcher`); all `native_input` macOS tests pass on host; `contract.requirePlatform(macos)` passes; lint clean |
| **Pass 1** | **M5** | Full input & windowing: `NSTextInputClient` (text + IME preedit + candidate rect), `keyName` (`UCKeyTranslate`), cursors, pointer lock, Spaces fullscreen (`MC-D7`), window controls, `NSScreen` monitors, `Cmd` editing shortcuts in `ui.zig` (`MC-D8`) | macOS link + unit tests for coordinate flip, pointer lock math, modifier state machine, `Cmd` shortcuts |
| **Pass 1** | **M6** | Services & fonts: `NSPasteboard` clipboard, `openUrl`, `keepAwake` (`IOKit`), `preferredLanguage` (`NSLocale`), `system_font.zig` macOS CJK candidates | macOS link + unit tests |
| **Pass 1** | **M7** | Sound: `src/coreaudio.zig` (`AudioUnit` `DefaultOutput` via `dlopen`, zero-copy into `sound.zig`) + silent fallback | macOS link + comptime struct layout asserts + timing/conversion unit tests |
| **Pass 2** | **M8** | Gamepads (`GameController.framework` + optional `CoreHaptics`) & Files (`NSOpenPanel`/`NSSavePanel` + view drag-and-drop) | macOS link + pure mapping/filter unit tests |
| **Pass 2** | **M9** | Packaging: `tools/macos_bundle.zig` (`.app` bundle + `Info.plist` + Frameworks rpath) + `macos-abi-check` + first-boot checklist | bundle generator tests + `macho_needs` on bundled executable |

---

## 1. Decisions — all nine DECIDED (Dec 29–30, Simon)

| # | Decision | Choice | Rejected alternatives | Status |
|---|---|---|---|---|
| **MC-D1** | Objective-C & framework bridge | **Option A:** Pure-Zig `dlopen` (`src/objc.zig`, zero SDK/deps) | `mach_objc` + `xcode_frameworks`; Objective-C `.m` shim | **DECIDED (Option A)** |
| **MC-D2** | GPU backend on macOS | **Option A:** Existing Vulkan 1.3 host (`VK_EXT_metal_surface` + KosmicKrisp/MoltenVK) | Native Metal host (`wgpu_metal.zig`) | **DECIDED (Option A)** |
| **MC-D3** | Event loop & threading | **Option A:** Single-threaded AppKit pump in `native_loop.zig` | Mach/sokol `NSApp.run()` + `CADisplayLink` / render thread | **DECIDED (Option A)** |
| **MC-D4** | Target architectures & OS floor | **Option A:** `aarch64-macos.13.0` default + optional `-Dmacos-arch=x86_64` | `aarch64-macos` only; universal fat binary by default | **DECIDED (Option A)** |
| **MC-D5** | Packaging | **Option A:** Raw `zig-out/macos/<app>` default + optional `.app` bundle builder | Always `.app` bundle; raw executable only | **DECIDED (Option A)** |
| **MC-D6** | Audio backend | **Option A:** CoreAudio `AudioUnit` (`DefaultOutput`) via `dlopen`, zero-copy direct into `sound.zig`'s pure-Zig mixer, structured for iPadOS reuse | Mach's `AUHAL` + device enumeration; `AudioQueue` | **DECIDED (Option A)** |
| **MC-D7** | Fullscreen style | **Option A:** Native macOS Spaces fullscreen (`toggleFullScreen:`) | Borderless window over monitor frame | **DECIDED (Option A)** |
| **MC-D8** | `Cmd` shortcuts in UI | **Option A:** Keep physical keys honest + accept `Cmd` for text-editing shortcuts on macOS | Keep `Ctrl` only; swap `Cmd`/`Ctrl` in `cocoa.zig` | **DECIDED (Option A)** |
| **MC-D9** | Scope before first Mac test | **Option A:** Core path M1–M7 first, then M8–M9 | All M1–M9 in one sweep | **DECIDED (Option A)** |

---

## 2. Where things stand today (`main` `8d54508`)

**Already working or wired for macOS** (compiled today as an object by `zig build platforms-check` for `aarch64-macos` on `platform/unwritten.zig`):

| Part | File & lines | Current macOS state |
|---|---|---|
| Vulkan loader | `src/native_os.zig:70-97` | `dlopen` tries `libvulkan.1.dylib`, then `libMoltenVK.dylib` (M2 expands search paths) |
| Monotonic clock | `src/native_os.zig:144-160` | `std.c.clock_gettime(.MONOTONIC, &now)` — ready |
| Environment | `src/native_os.zig:113-129` | `std.c.getenv` — ready |
| Process priority | `src/native_os.zig:174-190` | `setpriority(PRIO_PROCESS, 0, 10)` — ready |
| Saved values & cache dirs | `src/native_os.zig:494-510, 628-648` | `~/Library/Application Support/zimr/<app>/` and `~/Library/Caches/zimr/<app>/` — ready |
| Files & child processes | `src/native_os.zig` | `std.Io` + `std.process.spawn` + `SIGTERM` — ready |
| Jobs (worker pool) | `src/jobs.zig` | `std.Io.Threaded` — ready |
| WebSockets | `src/net_core.zig` | `native_websocket` (`std.Io.net`) — ready |
| Memory safety fallback | `src/checked_heap.zig:61-65` | `is_supported` is false on macOS -> cleanly falls back to `std.heap.smp_allocator` |
| Vulkan portability flag | `src/vk.zig:1281` | `InstanceCreateFlags.enumerate_portability_khr: bool = false` already generated |
| Build matrix entry | `build.zig:4562-4565` | `platform_check_targets` compiles launcher as an object for `aarch64-macos` |

---

## 3. Study of Mach's macOS layer — what to take, what to improve, what to leave behind

Studied `https://code.hexops.org/hexops/mach.git` (`main` `c3729e1` & `emi/core-macos` `2f0f825`: `src/core/macOS.zig`,
`src/sysaudio/coreaudio.zig`, `src/sysaudio/coreaudio_c.zig`, `src/sysgpu/vulkan.zig`, `build.zig`, `build.zig.zon`).

### 3.1 Hard-won macOS quirks in Mach that we keep

1. **Foreground activation policy (`macOS.zig:1471-1476`):** `NSApp.setActivationPolicy(NSApplicationActivationPolicyRegular)` (`0`) so a bare Mach-O executable launched from Terminal gets a Dock icon, menu bar, and foreground window.
2. **Minimal menu bar (`macOS.zig:1232-1259`):** `NSMenu` with an app submenu containing `"Quit"` (`terminate:`, key equivalent `"q"`) so `Cmd+Q` works and routes cleanly through `applicationShouldTerminate:`.
3. **Window close ownership (`macOS.zig:1538`):** `setReleasedWhenClosed(false)` and `windowShouldClose:` returning `false` while setting `close_requested = true`, preventing AppKit double-free.
4. **Black initial background (`macOS.zig:1587`):** `NSColor.colorWithRed:0 green:0 blue:0 alpha:1` so the window doesn't flash light gray before Vulkan's first present.
5. **Command-key `keyUp:` swallow workaround (`macOS.zig:1479-1503`):** AppKit's `[NSApplication sendEvent:]` eats `NSEventTypeKeyUp` while Command is held. Mach installs an `addLocalMonitorForEventsMatchingMask:` ObjC block; **zimr improves on this** by intercepting `NSEventTypeKeyUp` directly inside `Window.pump()` right after `nextEventMatchingMask:` and *before* `sendEvent:`, needing **zero Objective-C block structs**.
6. **`flagsChanged:` modifier transitions (`macOS.zig:338-361`):** AppKit reports modifier presses/releases via `flagsChanged:`. **zimr improves on this** by testing Apple's documented device-dependent left/right masks (`NX_DEVICELSHIFTKEYMASK = 0x0002`, `NX_DEVICERSHIFTKEYMASK = 0x0004`, `NX_DEVICELCTLKEYMASK = 0x0001`, `NX_DEVICERCTLKEYMASK = 0x2000`, `NX_DEVICELALTKEYMASK = 0x0020`, `NX_DEVICERALTKEYMASK = 0x0040`, `NX_DEVICELCMDKEYMASK = 0x0008`, `NX_DEVICERCMDKEYMASK = 0x0010`) so holding both Left Shift and Right Shift at once never confuses release state.
7. **Pointer lock sequence (`macOS.zig:626-703`):** `CGAssociateMouseAndMouseCursorPosition(0)` -> record `NSEvent.mouseLocation` (converted from AppKit bottom-left to CoreGraphics top-left using primary screen height) -> `CGWarpMouseCursorPosition` to window content center -> `NSCursor.hide` -> set `suppress_next_capture_motion = true` to drop the single warp echo -> read `NSEvent.deltaX`/`deltaY` while locked -> on unlock or `windowDidResignKey:`, warp back while disassociated, then re-associate (`1`) and unhide.
8. **Coordinate flip & Retina scale (`macOS.zig:125-131, 226-233, 1540-1560`):** AppKit uses logical points with bottom-left origin (Y up); zimr flips `y = content_height - loc.y`. `backingScaleFactor` gives scale; `windowDidChangeBackingProperties:` handles monitor DPI changes.
9. **Scroll wheel scaling (`macOS.zig:398-412`):** `hasPreciseScrollingDeltas` scales trackpad/Magic Mouse pixel deltas by `0.1` into notches vs stepped wheel deltas directly.
10. **Function-key PUA filtering (`macOS.zig:485`):** Drop Unicode `0xF700..0xF7FF` in `insertText:replacementRange:` (AppKit arrow/function key private-use codes).
11. **Vulkan portability (`mach/src/sysgpu/vulkan.zig:118-119, 154-157, 447-449, 554-558`):** `VK_EXT_metal_surface`, `VK_KHR_portability_enumeration` + `enumerate_portability_khr = true`, and `VK_KHR_portability_subset` when advertised.
12. **Hand-declared CoreAudio C types (`mach/src/sysaudio/coreaudio_c.zig:3-5`):** Even Mach dropped `@cImport` on Apple AudioToolbox headers because translate-c fails on ObjC blocks (`^`).

### 3.2 Bugs & gaps in Mach that zimr fixes

1. **Mouse button numbering bug (`macOS.zig:240`):** macOS `NSEvent.buttonNumber` is `0 = left, 1 = right, 2 = middle`, whereas DOM / `contract.Button` is `0 = left, 1 = middle, 2 = right`. `native_input.macosButtonToDom` swaps `1 <-> 2`.
2. **Backslash keycode quirk (`macOS.zig:1722, 1762`):** Apple `kVK_ANSI_Backslash = 0x2A` is DOM `"Backslash"` (not `.iso_backslash`; ISO section is `0x0A`).
3. **Cursor `push`/`pop` stack bug (`macOS.zig:1378`):** Unconditional `NSCursor.pop()` risks stack underflow. zimr uses `[cursor set]` + `ZimrView` `cursorUpdate:` / `resetCursorRects` (GLFW/SDL3 pattern).
4. **Full `contract.zig` coverage:** Mach lacks `NSPasteboard`, `NSTextInputClient` preedit composition & candidate rect, `mouseEntered:`/`mouseExited:`, `NSScreen` monitors, fullscreen toggle, minimize/maximize/limits/position, `openUrl`, `keepAwake`, `keyName`, `preferredLanguage`, `GameController`, `NSOpenPanel`/`NSSavePanel`, and drag-and-drop.
5. **Zero external deps (`MC-D1`) and single-threaded pump (`MC-D3`):** Drops `mach_objc`, `xcode_frameworks`, Mach's Zig fork, and Mach's two-thread AppKit/MoltenVK lock-ordering hazard (`macOS.zig:1052`).

---

## 4. Exact file-by-file design

### 4.1 `build.zig` & `tools/macho_needs.zig` (Stage M1)

**Exact edits in `build.zig` (anchored to `main` `8d54508`):**

| Lines | Change |
|---|---|
| `2557` | `pub const Platform = enum { web, windows, linux, macos, android };` |
| `2561-2567` | `hostPlatform()` adds `.macos => .macos` |
| `3919-3948` | `sanitizeRefusal` & `appBuildFor(..., macos_builds)`: `.macos => if (macos_builds.get(name)) |install| return &install.step`; update help text to list `macos` |
| `4058-4090` | `appRunFor(..., macos_builds)`: `.macos` runs directly when `builtin.os.tag == .macos`, else `b.addFail("macos programs run on a Mac (built at zig-out/macos/<name>)")` |
| after `4537` | Add `macos_os_floor = "13.0"`, `MacosArch = enum { aarch64, x86_64 }`, `installMacosApp` (checks `native_wgsl_check` + `macho_needs`, installs to `zig-out/macos/<name>`), `addMacosApp` |
| `4562-4565` | Remove `macos` from `platform_check_targets` (only `android` stays object-only; `macos` is now linked & verified by `macho_needs`!) |
| `5548-5575` | `Project.init`: `-Dplatform` help lists `macos`; `switch (platform orelse .web)` adds `.macos => macos_ctx`; `Project.addApp` adds `if (p.platform == .macos)` installing via `installMacosApp` (so `JustHike` gets `-Dplatform=macos` in M1!) |
| after `7496` | Build `macos_target` (`aarch64-macos.13.0` or `x86_64-macos.13.0` from `-Dmacos-arch`), `macos_numerics`, `zimr_macos_mod` (`.link_libc = true`, imports `shader_interface`, `zm`, `zn`, `zrl`, `build_opts_native`) |
| `7819` | Add `zimr_macos_mod` to the engine modules loop |
| `8241`, `8276` | Add `zimr_macos_mod` SPIR-V shader & externs imports beside `zimr_linux_mod` |
| after `8812` | Create `macos_app_ctx` beside `linux_app_ctx`, pass to `publishEngine` |
| `10698`, `10954-10975` | Add `macos_builds: StringHashMap(*Step.InstallArtifact) = .empty;` and twin `if (platform == .macos)` example + gallery registration block |
| `11034-11076` | Always build `launcher_macos_install`, run `macho_needs` (`--minos 13.0`) on its emitted binary, and wire both into `platforms_check_step` |
| `13058` | Add `macho_needs_test` to `tools_test_step` beside `elf_needs_test` |

**`tools/macho_needs.zig` (twin of `tools/elf_needs.zig`):**
- Mach-O 64-bit binary constants verified against Apple `<mach-o/loader.h>`:
  - `MH_MAGIC_64: u32 = 0xFEEDFACF` (little-endian), `mach_header_64` = 32 bytes (`magic`, `cputype`, `cpusubtype`, `filetype`, `ncmds`, `sizeofcmds`, `flags`, `reserved`).
  - `CPU_TYPE_ARM64: u32 = 0x0100000C`, `CPU_TYPE_X86_64: u32 = 0x01000007`, `MH_EXECUTE: u32 = 2`.
  - Load commands: `LC_LOAD_DYLIB = 0x0C`, `LC_LOAD_WEAK_DYLIB = 0x80000018`, `LC_REEXPORT_DYLIB = 0x8000001F`, `LC_RPATH = 0x8000001C`, `LC_CODE_SIGNATURE = 0x1D`, `LC_BUILD_VERSION = 0x32` (`platform = 1` macOS; `minos` packed as `(major << 16) | (minor << 8) | patch`).
- Checks enforced on every macOS launcher/binary:
  1. Valid `MH_MAGIC_64` + `MH_EXECUTE` + expected `cputype`.
  2. Every `LC_LOAD_DYLIB` / `LC_LOAD_WEAK_DYLIB` is strictly `/usr/lib/libSystem.B.dylib` (catches accidental framework/Homebrew link dependencies).
  3. `LC_BUILD_VERSION` (when present) has `minos <= --minos` (`13.0.0`).
  4. When `cputype == CPU_TYPE_ARM64`, `LC_CODE_SIGNATURE` is present and `datasize > 0` (Apple Silicon kills unsigned binaries on launch with `SIGKILL`).
- Unit tests in `tools/macho_needs.zig` construct synthetic valid & invalid Mach-O buffers (good ARM64, forbidden dylib, minos 15.0 > 13.0, missing `LC_CODE_SIGNATURE`) and verify exact pass/fail behavior.

### 4.2 Vulkan macOS surface & portability (Stage M2)

**Exact edits:**

1. **`tools/vk_gen.zig`:**
   - Line `52`: `const Level = enum { global, instance, surface, win32_surface, xlib_surface, metal_surface, device, swapchain };`
   - After line `98`: add `"MetalSurfaceCreateInfoEXT"` to `structures`.
   - StructureType enum list: add `"VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT"` (`1000217000`).
   - Extension name constants: add `ext_metal_surface_extension_name = "VK_EXT_metal_surface"`, `khr_portability_enumeration_extension_name = "VK_KHR_portability_enumeration"`, `khr_portability_subset_extension_name = "VK_KHR_portability_subset"`.
   - After line `463`: `.{ .level = .metal_surface, .commands = &.{"vkCreateMetalSurfaceEXT"} },`
   - After lines `1437`, `1451`: `.metal_surface => "MetalSurfaceDispatch"` + doc string.
   - Regenerate `src/vk.zig` (or splice exact matching declarations if `vk.xml` is offline, verified against `vk_abi_check.zig`).
2. **`tools/vk_abi_check.zig`:**
   - After line `77`: add `"ext_metal_surface_extension_name"`, `"khr_portability_enumeration_extension_name"`, `"khr_portability_subset_extension_name"`, and check `MetalSurfaceCreateInfoEXT` (`@sizeOf == 32` on LP64: `s_type` @0, `p_next` @8, `flags` @16, `p_layer` @24).
3. **`src/wgpu_vulkan.zig`:**
   - `createInstance` (`1227-1260`): grow `extensions` from `[3]` to `[4]`. Query `has_portability_enum = try hasInstanceExtension(self, vk.khr_portability_enumeration_extension_name)`. When true, append `vk.khr_portability_enumeration_extension_name` and set `instance_info.flags.enumerate_portability_khr = true`.
   - `createDevice` (`1839-1860`): grow `extensions` from `[4]` to `[5]`. Query `offers_portability_subset = try hasDeviceExtension(self, self.gpu.physical_device, vk.khr_portability_subset_extension_name)`. When true, append `vk.khr_portability_subset_extension_name` (required by Vulkan spec VUID-04451 whenever a portability driver advertises it).
   - `createWindowSurface` (`1908-1920`): add:
     ```zig
     } else if (comptime native_window.is_macos) {
         const creation: vk.MetalSurfaceDispatch =
             try vk.loadMetalSurfaceDispatch(get_instance_proc_address, self.instance);
         var surface_info: vk.MetalSurfaceCreateInfoEXT = .{ .p_layer = window.metal_layer };
         try vk.check(creation.createMetalSurfaceEXT(self.instance, &surface_info, null, &self.surface));
     ```
4. **`src/native_os.zig` (`70-75`):**
   - Expand macOS `vulkan_library_names`:
     ```zig
     .macos => &.{
         "@executable_path/../Frameworks/libvulkan.1.dylib",
         "@executable_path/../Frameworks/libMoltenVK.dylib",
         "libvulkan.1.dylib",
         "/opt/homebrew/lib/libvulkan.1.dylib",
         "/usr/local/lib/libvulkan.1.dylib",
         "libMoltenVK.dylib",
         "/opt/homebrew/lib/libMoltenVK.dylib",
         "/usr/local/lib/libMoltenVK.dylib",
     },
     ```
   - Log a clear macOS hint on `VulkanNotInstalled` naming `brew install vulkan-loader molten-vk` / Vulkan SDK / `Contents/Frameworks/`.

### 4.3 Pure-Zig Objective-C runtime bridge (`src/objc.zig`, Stage M3)

Self-contained ~450-line module; zero external dependencies; shared directly with a future iPadOS/iOS port.

- **Dynamic loader (`Runtime`):** `dlopen("/usr/lib/libobjc.A.dylib", .{ .LAZY = true })` + `dlsym` for:
  - `objc_getClass`, `objc_lookUpClass`, `sel_registerName`
  - `objc_msgSend`, `objc_msgSendSuper` (plus `objc_msgSend_stret`, `objc_msgSendSuper_stret` when `builtin.cpu.arch == .x86_64`)
  - `objc_allocateClassPair`, `objc_registerClassPair`, `class_addMethod`, `class_addIvar`, `class_addProtocol`, `objc_getProtocol`, `class_getInstanceVariable`, `ivar_getOffset`
  - `objc_autoreleasePoolPush`, `objc_autoreleasePoolPop`
- **C types & comptime layout assertions** (evaluated when `builtin.target.os.tag == .macos`):
  - `Id = *opaque {}`, `Class = *opaque {}`, `Sel = *opaque {}`, `Protocol = *opaque {}`, `Ivar = *opaque {}`
  - `CGFloat = f64`, `NSInteger = isize`, `NSUInteger = usize`, `BOOL = bool` (`@sizeOf(BOOL) == 1`)
  - `NSPoint` / `CGPoint = extern struct { x: CGFloat, y: CGFloat }` (`@sizeOf == 16`, offsets `0, 8`)
  - `NSSize` / `CGSize = extern struct { width: CGFloat, height: CGFloat }` (`@sizeOf == 16`, offsets `0, 8`)
  - `NSRect` / `CGRect = extern struct { origin: NSPoint, size: NSSize }` (`@sizeOf == 32`, offsets `0, 16`)
  - `NSRange = extern struct { location: NSUInteger, length: NSUInteger }` (`@sizeOf == 16`, offsets `0, 8`)
  - `ObjcSuper = extern struct { receiver: Id, super_class: Class }` (`@sizeOf == 16`, offsets `0, 8`)
- **Architecture-safe `msgSend(comptime Ret: type, target: ?Id, sel: Sel, args: anytype) Ret`:**
  - `pub fn usesStret(comptime Ret: type, comptime arch: std.Target.Cpu.Arch) bool`:
    returns `arch == .x86_64 and @typeInfo(Ret) == .@"struct" and @sizeOf(Ret) > 16`.
  - Casts `runtime.objc_msgSend` (or `runtime.objc_msgSend_stret` when `usesStret(Ret, builtin.cpu.arch)`) to the exact `callconv(.c)` function pointer synthesized from `(Id, Sel, @TypeOf(args)...) -> Ret`.
  - Note: On `x86_64-macos` SysV ABI, `f64` returns in `xmm0` (regular `objc_msgSend`, NOT `fpret`, which is only x87 `long double`), `NSPoint`/`NSSize`/`NSRange` (16 bytes) return in registers (`xmm0`/`xmm1` or `rax`/`rdx`, regular `objc_msgSend`), and `NSRect` (32 bytes) returns via hidden pointer (`objc_msgSend_stret`). On `aarch64-macos`, `objc_msgSend` handles every return type (and `objc_msgSend_stret` does not exist).
  - Unit tests on the host verify `usesStret(NSRect, .x86_64) == true`, `usesStret(NSPoint, .x86_64) == false`, `usesStret(f64, .x86_64) == false`, and `usesStret(NSRect, .aarch64) == false`!
- **Autorelease pool RAII helper:** `const pool = rt.pushPool(); defer rt.popPool(pool);` around `open()`, every `pump()`/`waitForInput()`, and `close()`.
- **Framework helper (`openFramework`):** `dlopen("/System/Library/Frameworks/<Name>.framework/<Name>", .{ .LAZY = true })` for `Foundation`, `AppKit`, `QuartzCore`, `CoreGraphics`, `IOKit`, `Carbon`, `AudioToolbox`, `GameController`. Also resolves exported ObjC string pointer globals (`*const ?Id`, e.g., `NSDefaultRunLoopMode`, `NSPasteboardTypeString`, `NSPasteboardTypeFileURL`).

### 4.4 Cocoa window & native loop (`src/cocoa.zig`, `src/native_window.zig`, `src/native_loop.zig`, Stages M4–M5)

1. **`src/native_window.zig` (`21-33, 69`):**
   - `pub const is_macos: bool = builtin.target.os.tag == .macos;`
   - `pub const system = if (is_x11) x11 else if (is_macos) cocoa else win32;`
   - `pub const surface_extension_name = if (is_x11) vk.khr_xlib_surface_extension_name else if (is_macos) vk.ext_metal_surface_extension_name else vk.khr_win32_surface_extension_name;`
   - Add `cocoa.Window` to the `comptime` `shared_fields` + `shared_methods` check at line `69`.
2. **`src/cocoa.zig` (`Window` struct):**
   - Holds `metal_layer: ?*anyopaque` (`CAMetalLayer`), `ns_app`, `ns_window`, `ns_view`, `window_delegate`, `app_delegate`, `tracking_area`, `backing_scale: f32`, `content_width: f32`, `content_height: f32`, and all 12 `shared_fields` (`client_width` / `client_height` kept in **physical pixels** `= @round(content * backing_scale)` so `native_loop.size()` works identically to Win32 and X11!).
   - **`open(options)`:**
     1. Load `objc.Runtime` + frameworks (`Foundation`, `AppKit`, `QuartzCore`, `CoreGraphics`).
     2. Register `ZimrAppDelegate`, `ZimrWindowDelegate`, `ZimrView` once via `objc_allocateClassPair` + `class_addMethod` + `class_addProtocol(NSTextInputClient)` + `objc_registerClassPair`.
     3. `NSApplication.sharedApplication` -> `setActivationPolicy(Regular)` -> `setDelegate(app_delegate)` -> install minimal `NSMenu` (`Quit`, `Cmd+Q`, `terminate:`) -> `finishLaunching`.
     4. Create `NSWindow` with `Titled | Closable | Miniaturizable | Resizable`, `BackingStoreBuffered`, `setReleasedWhenClosed(false)`, `setCollectionBehavior(FullScreenPrimary)`, black background, centered, title set.
     5. Create `CAMetalLayer`, attach to `ZimrView` (`setWantsLayer(true)`, `setLayer(layer)`, `setContentsScale(backing_scale)`, `setDrawableSize(phys_w, phys_h)`), `setContentView(view)`, `makeFirstResponder(view)`, `setDelegate(window_delegate)`, `setAcceptsMouseMovedEvents(true)`.
     6. `makeKeyAndOrderFront(null)` + `NSApp.activateIgnoringOtherApps(true)`.
   - **Pure helpers exported for host unit tests:**
     - `flipY(content_height: f32, appkit_y: f32) f32`
     - `screenPointToCoreGraphics(primary_screen_height: f64, appkit_point: NSPoint) CGPoint`
     - `textInputAreaToAppKitScreenRect(window_content_screen_rect: NSRect, area: contract.TextInputArea) NSRect`
     - `modifierTransition(keycode: u16, flags: u64, prev_down: bool) ModifierTransition` (pure state machine for `flagsChanged:` using `NX_DEVICE*` left/right masks + CapsLock toggle)
     - `isAppKitPrivateUse(cp: u21) bool` (`cp >= 0xF700 and cp <= 0xF7FF`)
   - **`pump()` & `waitForInput(ms)`:**
     - `pump()` wraps an `AutoreleasePool` and loops `nextEventMatchingMask:NSEventMaskAny untilDate:distantPast inMode:NSDefaultRunLoopMode dequeue:true`:
       - If `event.type == NSEventTypeKeyUp` and `(event.modifierFlags & NSEventModifierFlagCommand) != 0`: forward directly to `ZimrView`'s key-up handler (solving the macOS Cmd+keyUp swallow with zero ObjC blocks!).
       - Else pass to `NSApp.sendEvent:`.
     - After draining, `NSApp.updateWindows()`.
     - `waitForInput(ms)`: calls `nextEventMatchingMask:NSEventMaskAny untilDate:[NSDate dateWithTimeIntervalSinceNow:ms/1000.0] inMode:NSDefaultRunLoopMode dequeue:true`; if an event arrives, dispatches it and drains remaining events.
   - **Live-resize safety:** During interactive resize drag, AppKit enters a nested tracking loop inside `sendEvent:`; `windowDidResize:` updates `client_width`/`client_height`/`CAMetalLayer.drawableSize`/`size_changed = true` cleanly, and `windowWillStartLiveResize:`/`windowDidEndLiveResize:` keep state consistent without deadlocking.
3. **`src/native_loop.zig`:**
   - Line `121`: `queueInput` adds `else if (comptime native_window.is_macos) native_input.translateMacos(message, &input)`.
   - Line `603`: `deliverInput` branches cleanly on `is_x11` / `is_macos` / Windows for file dialogs & drops (`queueFilePosix` / `writeOfferedFilePosix` shared by Linux & macOS; macOS stubs no-op until M8).
   - Line `618`: `const has_window_loop: bool = builtin.target.os.tag == .windows or native_window.is_x11 or native_window.is_macos;`
   - Lines `1499, 1509, 1521, 1531`: `canSleepPrecisely`, `sleepUntilInputOrDue`, `sleepWhileHidden`, `sleepBriefly` treat `native_window.is_x11 or native_window.is_macos` identically via `window.waitForInput(...)`.

### 4.5 Input translation & `ui.zig` `Cmd` shortcuts (`src/native_input.zig`, `src/ui.zig`, Stages M4–M5)

1. **`src/native_input.zig`:**
   - `MacosKeycodeName` table covering **all 104 keys** in `src/dom_input.zig:59-174` (W3C UI Events macOS column, Apple Carbon `HIToolbox/Events.h`):
     - Letters: `0x00=KeyA`, `0x0B=KeyB`, `0x08=KeyC`, `0x02=KeyD`, `0x0E=KeyE`, `0x03=KeyF`, `0x05=KeyG`, `0x04=KeyH`, `0x22=KeyI`, `0x26=KeyJ`, `0x28=KeyK`, `0x25=KeyL`, `0x2E=KeyM`, `0x2D=KeyN`, `0x1F=KeyO`, `0x23=KeyP`, `0x0C=KeyQ`, `0x0F=KeyR`, `0x01=KeyS`, `0x11=KeyT`, `0x20=KeyU`, `0x09=KeyV`, `0x0D=KeyW`, `0x07=KeyX`, `0x10=KeyY`, `0x06=KeyZ`.
     - Digits: `0x1D=Digit0`, `0x12=Digit1`, `0x13=Digit2`, `0x14=Digit3`, `0x15=Digit4`, `0x17=Digit5`, `0x16=Digit6`, `0x1A=Digit7`, `0x1C=Digit8`, `0x19=Digit9`.
     - Punctuation: `0x32=Backquote`, `0x1B=Minus`, `0x18=Equal`, `0x21=BracketLeft`, `0x1E=BracketRight`, `0x2A=Backslash`, `0x29=Semicolon`, `0x27=Quote`, `0x2B=Comma`, `0x2F=Period`, `0x2C=Slash`.
     - Whitespace/editing/arrows: `0x31=Space`, `0x35=Escape`, `0x24=Enter`, `0x30=Tab`, `0x33=Backspace`, `0x72=Insert` (`kVK_Help`), `0x75=Delete`, `0x73=Home`, `0x77=End`, `0x74=PageUp`, `0x79=PageDown`, `0x7C=ArrowRight`, `0x7B=ArrowLeft`, `0x7D=ArrowDown`, `0x7E=ArrowUp`.
     - Function/lock/system: `0x7A=F1`, `0x78=F2`, `0x63=F3`, `0x76=F4`, `0x60=F5`, `0x61=F6`, `0x62=F7`, `0x64=F8`, `0x65=F9`, `0x6D=F10`, `0x67=F11`, `0x6F=F12`, `0x39=CapsLock`, `0x6B=ScrollLock` (`kVK_F14`), `0x47=NumLock` (`kVK_ANSI_KeypadClear`), `0x69=PrintScreen` (`kVK_F13`), `0x71=Pause` (`kVK_F15`).
     - Modifiers & menu: `0x38=ShiftLeft`, `0x3B=ControlLeft`, `0x3A=AltLeft`, `0x37=MetaLeft`, `0x3C=ShiftRight`, `0x3E=ControlRight`, `0x3D=AltRight`, `0x36=MetaRight`, `0x6E=ContextMenu`.
     - Numpad: `0x52=Numpad0`, `0x53=Numpad1`, `0x54=Numpad2`, `0x55=Numpad3`, `0x56=Numpad4`, `0x57=Numpad5`, `0x58=Numpad6`, `0x59=Numpad7`, `0x5B=Numpad8`, `0x5C=Numpad9`, `0x41=NumpadDecimal`, `0x4B=NumpadDivide`, `0x43=NumpadMultiply`, `0x4E=NumpadSubtract`, `0x45=NumpadAdd`, `0x4C=NumpadEnter`, `0x51=NumpadEqual`.
   - Comptime `[128]?KeyboardKey` forward table + `[512]?u16` reverse table (`macosKeycodeOfEngineKey`), verified by host unit tests matching the Windows & Linux table tests (no duplicate keycodes, all `dom_input.dom_key_count` = 104 keys covered, round-trip inverse exact).
   - `macosButtonToDom(button_number: i64) contract.Button`: `0 -> .left`, `1 -> .right`, `2 -> .middle`, `3 -> .back`, `4 -> .forward`, `n -> @fromBackingInt(@intCast(n))`.
   - `isPasteCommand` (`1190-1194`): on macOS also accepts `down.key == .v and down.modifiers.meta and !down.modifiers.alt`.
   - `translateMacos(message: cocoa.InputMessage, queue: *InputQueue)` fully unit-tested on the host.
2. **`src/ui.zig` (`33107-33200`, `34275`, `MC-D8`):**
   - In `editFieldNatively` (`33107-33110`):
     - `is_shortcut_held`: on macOS (`builtin.os.tag == .macos`) `snapshotSuperDown(&ctx.input) and !snapshotAltDown(&ctx.input)`; elsewhere `is_control_held and !snapshotAltDown(&ctx.input)`.
     - Word-motion / word-delete modifier (`33193, 33198` + arrow moves): Option (`snapshotAltDown`) on macOS vs `is_control_held` elsewhere.
   - Update the doc comment at `src/ui.zig:18442` to note `editFieldNatively` uses `Cmd` on macOS while `isCtrlDown()` stays literal Control.

### 4.6 Platform module & system fonts (`src/platform/macos.zig`, `src/platform.zig`, `src/system_font.zig`, Stages M4–M6)

- **`src/platform.zig` (`23, 35, 68`):** add `pub const macos = @import("platform/macos.zig");`, route `native_window.is_macos => macos` in `current`, and add a contract test for `macos`.
- **`src/platform/macos.zig`:** implements all requests in `contract.zig` (verified by `comptime contract.requirePlatform(macos)`):
  - Time (`now`, `epochMillis`, `monotonicMilliseconds`), Window (`size`, `setTitle`, `requestFullscreen`, `fullscreenWay = .on_request`, `setCursor`, `requestPointerLock`, `releasePointerLock`, `showWindow`, `focusWindow`, `setWindowPosition`, `setWindowSizeLimits`, `requestQuit`), Monitors (`NSScreen.screens`), Text/IME (`startTextInput`, `setTextInputArea`, `stopTextInput`, `keyName` via Carbon `UCKeyTranslate` with `usKeyName` fallback), Clipboard (`NSPasteboard`), Services (`openUrl` via `/usr/bin/open` validating `http://`/`https://`/`mailto:`, `keepAwake` via IOKit `IOPMAssertionCreateWithName`, `preferredLanguage` via `NSLocale.preferredLanguages`, `load/save/removeValue` via `native_os`, `log` via `console.log`), WebSockets (`net_core.native_websocket`), CoreAudio (`src/coreaudio.zig`), and Pass-2 stubs (`gamepad` returns `null`, file picker/save queue returns empty until M8).
- **`src/system_font.zig` (`328-362`):** add `if (comptime builtin.os.tag == .macos)` branch with `macosCandidates(script)`:
  - `/System/Library/Fonts/PingFang.ttc` (needles `"PingFang SC"`, `"PingFang TC"`, `"PingFang HK"`), `/System/Library/Fonts/Hiragino Sans GB.ttc`, `/System/Library/Fonts/AppleSDGothicNeo.ttc`, `/System/Library/Fonts/Helvetica.ttc`, `/System/Library/Fonts/Supplemental/Arial Unicode.ttf`.
  - Ensure `faceNameContains` also checks Apple platform ID `1` (MacRoman ASCII) or Unicode platform ID `0` (UTF-16BE) if Microsoft platform `3` isn't present in a macOS `.ttc` face.

### 4.7 Pure-Zig CoreAudio output (`src/coreaudio.zig`, Stage M7, `MC-D6`)

Ultra-thin, zero-copy, zero-allocation real-time pull backend tailored to `src/sound.zig`'s pure-Zig SIMD mixer and
structured so iPadOS (`RemoteIO` + `AVAudioSession`) reuses the same core:

- **Dynamic load:** `dlopen("/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox", .{ .LAZY = true })`, resolving:
  - `AudioComponentFindNext`, `AudioComponentInstanceNew`, `AudioComponentInstanceDispose`
  - `AudioUnitSetProperty`, `AudioUnitGetProperty`, `AudioUnitInitialize`, `AudioUnitUninitialize`
  - `AudioOutputUnitStart`, `AudioOutputUnitStop`
- **CoreAudio C ABI structs & comptime layout asserts** (when `builtin.target.os.tag == .macos`):
  - `AudioComponentDescription`: 20 bytes (`5 x u32`)
  - `AudioStreamBasicDescription`: 40 bytes (`f64` + `8 x u32`)
  - `AudioBuffer`: 16 bytes (`u32`, `u32`, `?*anyopaque`)
  - `AudioBufferList`: 24 bytes (`u32`, 4-byte pad, `[1]AudioBuffer`)
  - `SMPTETime`: 24 bytes; `AudioTimeStamp`: 64 bytes (`f64`, `u64`, `f64`, `u64`, `SMPTETime`, `u32`, `u32`)
  - `AURenderCallbackStruct`: 16 bytes (`inputProc`, `inputProcRefCon`)
- **Constants:**
  - `kAudioUnitType_Output = fourcc("auou")`, `kAudioUnitSubType_DefaultOutput = fourcc("def ")` (on iOS/iPadOS: `kAudioUnitSubType_RemoteIO = fourcc("rioc")`), `kAudioUnitManufacturer_Apple = fourcc("appl")`.
  - `kAudioUnitProperty_StreamFormat = 8`, `kAudioUnitProperty_Latency = 12`, `kAudioUnitProperty_SetRenderCallback = 23`, `kAudioUnitScope_Global = 0`, `kAudioUnitScope_Input = 1`.
  - `kAudioFormatLinearPCM = fourcc("lpcm")`, `kAudioFormatFlagIsFloat = 1`, `kAudioFormatFlagIsPacked = 8` -> `mFormatFlags = 9` (32-bit float interleaved packed — matches `sound.zig`'s exact `[L, R, L, R]` format with zero conversion!).
- **Real-time render callback:**
  - Zero allocations, zero locks, zero intermediate copy: casts `ioData.mBuffers[0].mData` directly to `[]f32` of length `inNumberFrames * channels` and invokes `render_callback.render(context, samples, timing)`.
  - Computes `AudioRenderTiming`: `asked_at_ms = native_os.monotonicMilliseconds()`, `first_frame_out_ms = asked_at_ms + latency_ms` (from `kAudioUnitProperty_Latency`, updated via `mach_timebase_info` / `mHostTime` offset when valid).
  - Fallback: if `AudioToolbox` or output open fails, spawns a real-time silent drain thread (twin of `linux.zig`'s `drainWithoutDevice`) so audio clocks and voice lifetimes never stall.

### 4.8 Pass 2: Gamepads, File Panels/Drops, `.app` Bundle (Stages M8–M9)

- **Stage M8:**
  - Gamepads: `dlopen(GameController.framework)` -> `GCController.controllers` -> `extendedGamepad` (`buttonA/B/X/Y`, `leftShoulder/rightShoulder`, `leftTrigger/rightTrigger`, `buttonOptions/buttonMenu/buttonHome`, `leftThumbstickButton/rightThumbstickButton`, `dpad`, `leftThumbstick/rightThumbstick` -> 1:1 W3C `contract.Gamepad`!). Optional `CoreHaptics` (`CHHapticEngine`) for `setGamepadRumble`.
  - File dialogs & drops: `NSOpenPanel` / `NSSavePanel` modal sheets via `objc.zig`; `ZimrView` `registerForDraggedTypes:@[NSPasteboardTypeFileURL]` + `performDragOperation:` feeding `native_loop.zig`'s shared `queueFilePosix`.
- **Stage M9:**
  - `tools/macos_bundle.zig`: pure-Zig `.app` bundle writer (`Info.plist` with `NSHighResolutionCapable`, `LSMinimumSystemVersion = 13.0`, `Contents/MacOS/<app>`, optional `Contents/Frameworks/` copy when `-Dmacos-vulkan-dir=<path>` is passed).
  - `tools/macos_abi_check.zig`: compiles a small C/ObjC check program against Xcode SDK headers (only runs on macOS or GitHub Actions `macos-15` runner) asserting every struct size/offset and constant in `objc.zig`, `cocoa.zig`, `coreaudio.zig`.

---

## 5. Relationship to iPad / iPadOS (and shipping without buying a Mac)

- **Directly shared with a future iPadOS/iOS port (~60% of the Apple stack):**
  - `src/objc.zig` (Objective-C runtime bridge) — 100% shared.
  - `VK_EXT_metal_surface` + `VK_KHR_portability_enumeration` + `VK_KHR_portability_subset` (`CAMetalLayer`) — 100% shared.
  - `src/coreaudio.zig` — ~90% shared (`RemoteIO` + `AVAudioSession` 5 ms buffer duration on iPadOS, same zero-copy pull into `sound.zig`).
  - `GameController`, `NSLocale`, `~/Library/Application Support` (`native_os.zig`) — 100% shared.
- **Separate on iPadOS:** UIKit (`src/uikit.zig` + `src/platform/ios.zig` with `UIApplicationMain` + `CADisplayLink`, touches, safe area, `UITextInput`) — Phase G of `platforms_plan.md`.
- **No Mac purchase required:** With an Apple Developer Program account (\$99/year), GitHub Actions `macos-15` (Apple Silicon) runners have Xcode + macOS/iOS SDKs pre-installed and can build, sign, notarize, and upload directly to **TestFlight / App Store Connect** so builds install over the air onto a physical iPad (and run automated `macos-abi-check` + headless Vulkan/MoltenVK smoke tests).

---

## 6. Breakage-prediction review (where this is most likely to break without a Mac)

Written before implementation (mirroring `linux_port_plan.md` section 8) so every trap is engineered out up front:

| # | Predicted failure on first Mac run | Root cause | Safeguard built into the plan |
|---|---|---|---|
| **1** | Instant `SIGKILL (Code Signature Invalid)` on Apple Silicon | Apple Silicon refuses unsigned Mach-O executables | `tools/macho_needs.zig` (M1) asserts `LC_CODE_SIGNATURE` is present and non-empty in every `aarch64-macos` binary |
| **2** | Crash / stack corruption calling `window.frame()` or `contentRectForFrameRect:` on Intel Macs | On `x86_64-macos`, returning a 32-byte `NSRect` requires `objc_msgSend_stret`, not `objc_msgSend` (whereas `aarch64` has no `stret`) | `src/objc.zig` (M3) selects `objc_msgSend_stret` via comptime `usesStret(Ret, arch)` (`x86_64` & struct > 16 bytes), unit-tested on host |
| **3** | `NoSuitableGpu` (0 devices) or `vkCreateDevice` validation error (`VUID-04451`) | macOS Vulkan loader hides MoltenVK/KosmicKrisp unless `VK_KHR_portability_enumeration` + `enumerate_portability_khr` is set; creating a device fails if `VK_KHR_portability_subset` is advertised but not enabled | M2 enables both automatically whenever offered by the loader/GPU |
| **4** | `VulkanNotInstalled` on Apple Silicon Macs with Homebrew MoltenVK | `dlopen("libvulkan.1.dylib")` does not search `/opt/homebrew/lib/` by default | M2 searches `@executable_path/../Frameworks/`, system paths, `/opt/homebrew/lib/`, and `/usr/local/lib/`, with a clear error message if none found |
| **5** | Blurry half-resolution rendering or swapchain size mismatch on Retina displays | `CAMetalLayer.contentsScale` defaults to `1.0` even on a `2.0` Retina display, and `drawableSize` must stay synced with `content_rect * backingScaleFactor` | M4 sets `contentsScale` & `drawableSize` in `open()`, `windowDidResize:`, and `windowDidChangeBackingProperties:`, keeping `client_width`/`client_height` in physical pixels |
| **6** | Right-click and middle-click swapped | AppKit `NSEvent.buttonNumber` is `1=right, 2=middle`, opposite of DOM (`1=middle, 2=right`) | `native_input.macosButtonToDom` (M4) swaps `1 <-> 2`, unit-tested on host |
| **7** | Stuck keys after `Cmd+C`, `Cmd+V`, `Cmd+Tab`, or any `Cmd+<key>` | `[NSApplication sendEvent:]` swallows `NSEventTypeKeyUp` while Command is held | `cocoa.Window.pump()` (M4) intercepts `NSEventTypeKeyUp` with `Command` flag *before* `NSApp.sendEvent:` (zero ObjC blocks needed) |
| **8** | Simultaneous Left+Right Shift leaves Shift stuck or drops release | Checking side-independent `NSEventModifierFlagShift` cannot tell which side changed | M4 uses Apple's device-dependent `NX_DEVICE*` masks (`0x0002`/`0x0004`, etc.) in a pure unit-tested state machine |
| **9** | Camera violently snaps on pointer lock, or unlocks to wrong monitor coordinates | `CGWarpMouseCursorPosition` synthesizes a phantom delta event and uses top-left primary-screen coordinates while AppKit uses bottom-left | M5 disassociates before warping, flips Y against primary screen (`NSScreen.screens[0].frame.size.height`, NOT `mainScreen` which is the focused screen!), and drops the first warp delta — pure math unit-tested on host |
| **10** | Unbounded memory growth in `pump()` or crash on `insertText:` attributed strings | Cocoa convenience constructors return autoreleased objects; `insertText:replacementRange:` may pass `NSAttributedString` instead of `NSString`; arrow keys pass PUA `0xF700..0xF7FF` | M3–M5 wrap every `pump()`/`waitForInput()` in `AutoreleasePool`, check `isKindOfClass(NSAttributedString)` before reading `UTF8String`, and filter `0xF700..0xF7FF` |
| **11** | Garbled or silent CoreAudio playback | `AudioStreamBasicDescription` missing `kAudioFormatFlagIsPacked` (`8`) or wrong `mBytesPerFrame`; or `mHostTime` compared against wrong clock epoch | M7 asserts all CoreAudio struct sizes at comptime, uses `mFormatFlags = 9` (`IsFloat | IsPacked`), and anchors `AudioRenderTiming` to `native_os.monotonicMilliseconds()` + `kAudioUnitProperty_Latency` |

*(Note on #9 — caught during review!)* Mach's `macOS.zig:636` uses `NSScreen.mainScreen()` for the CoreGraphics Y-flip, which is actually a **multi-monitor bug** in AppKit: `NSScreen.mainScreen` is the screen containing the *key window*, whereas CoreGraphics global Y=0 is ALWAYS defined by **`NSScreen.screens[0]`** (the primary screen with the menu bar)! Using `screens[0].frame.size.height` fixes multi-monitor pointer lock and window positioning!

---

## 7. First-boot Mac checklist (for when hardware or CI is available)

1. Ensure Vulkan-on-Metal is available (`brew install vulkan-loader molten-vk`, Vulkan SDK, KosmicKrisp, or bundled in `.app/Contents/Frameworks/`).
2. `./zig-out/macos/hello_world`: foreground window opens without gray flash, Retina sharp, `Cmd+Q` and close button exit cleanly with 0 leaks.
3. `./zig-out/macos/ui_text_editing`: ASCII typing, accents/dead keys, CJK IME preedit + candidate box positioned at caret, `Cmd+C`/`V`/`X`/`Z`/`A`, Option+arrows/Backspace, right-click vs middle-click, trackpad & mouse wheel scroll.
4. Sound example: CoreAudio 48 kHz playback, seamless switch when plugging/unplugging headphones.
5. 3D pointer-lock example (`JustHike` / camera demo): smooth relative mouse look, no initial warp snap, `Esc` / `Cmd+Tab` releases lock cleanly, native Spaces fullscreen toggle & live resize work without crash.
6. `./zig-out/macos/zimr_gallery`: launcher + saved state under `~/Library/Application Support/zimr/`.
