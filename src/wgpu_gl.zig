//! lint:alias wgpu_gl
//! src/wgpu_gl.zig - the WebGPU `gl: anytype` adapter (the "third renderer").
//!
//! Two comptime contracts describe what a `gl` must provide - `types.requireGl` (the 2D drawing
//! surface) and `renderer_trait.requireGlScene` (that, plus scene setup) - so a single
//! `fn drawX(gl: anytype, ...)` drives the software rasterizer (`raster`, or `SwAdapter` over it)
//! and this backend alike, with zero overhead. Adding a renderer means implementing that
//! surface - this file is the WebGPU one
//! adapter: a WebGPU one, so the SAME scene code runs on rlgl, raster, AND wgpu.
//!
//! It is the spine of two later goals: the bulk example port (scene code stops
//! caring which backend it draws through) and the raster||wgpu side-by-side demo
//! (N6) - CPU and GPU halves driven by one `shaderMain` AND one `drawScene`.
//!
//! HOW IT WORKS (immediate-mode -> batched)
//! The trait is immediate-mode (raylib/rlgl style): `begin(mode)`, then
//! `vertex2f/3f` + `color4ub` + `texCoord2f` per vertex, then `end`. rlgl and
//! raster consume that natively. `Renderer2D` (the WebGPU 2D pipeline) instead
//! wants batched primitives, so this adapter bridges the two: it accumulates
//! the current primitive's vertices, transforms each by the modelview stack
//! top, and on `end` emits triangles/quads into `Renderer2D`'s shapes batch via
//! `WgpuBackend.drawTriangleBatched`. The PROJECTION stack feeds the batch
//! shader's per-frame view-projection UBO - exactly the rlgl/raster split
//! (modelview transforms verts CPU-side; projection lives in the shader).
//!
//! LIFETIME
//! Holds a `*Renderer2D` (long-lived, owns the batch + pipeline) and a
//! `*PassState` (the live render pass, valid only between beginDrawing /
//! endDrawing). Construct per frame via `WgpuGl.init(renderer, pass)`; no
//! allocation, no teardown - like the other two adapters.
//!
//! v1 SCOPE (N4 in wgpu_new_beginnings.md)
//!  * Primitive modes: points/lines/triangles/quads accumulate + emit as
//!    triangles. `emitLine` says which pixels a line covers.
//!  * `enable/disable/clearColor/clear` are recorded but the heavy lifting
//!    (real scissor, depth toggles) lands with the 2D-parity work in N5; the
//!    trait requires the methods, so they exist and are sound no-ops/recorders.
//!  * texture binding (`setTexture`) swaps the batch's material - wired in N5
//!    when textured 2D lands; for now it forces a flush + records the id.

const renderer_2d = @import("renderer_2d.zig");
const wgpu = @import("wgpu.zig");

const BindGroupHandle = wgpu.BindGroupHandle;
const gpu_iface = @import("gpu_iface.zig");
const raster = @import("raster.zig");
const zm = @import("zm");
const turnsFromRad = zm.turnsFromRad;
const Mat = zm.Mat;
const std_for_tests = @import("std");
const expectApproxEqAbs = std_for_tests.testing.expectApproxEqAbs;
const Random = std_for_tests.Random;
const DefaultPrng = Random.DefaultPrng;
const Vec = zm.Vec;
const identity = zm.identity;
const mulMat = zm.mulMat;
const mulMatVec = zm.mulMatVec;
const vec4 = zm.vec4;
const translation = zm.translation;
const rotationX = zm.rotationX;
const rotationY = zm.rotationY;
const rotationZ = zm.rotationZ;
const radFromTurns = zm.radFromTurns;
const scaling = zm.scaling;
const splat2 = zm.splat2;
const _f32 = zm._f32;

const Renderer2D = renderer_2d.Renderer2D;
const PassState = gpu_iface.PassState;
const Backend = gpu_iface.WgpuBackend;
const Matrix = Mat;
const Color = zm.Color;
const Vec2 = zm.Vec2;
const Rectangle = @import("types.zig").Rectangle;
const draw2d = @import("draw2d.zig");
const WgpuTexture = @import("wgpu_texture.zig").WgpuTexture;
const Texture = @import("types.zig").Texture;
const image_mod = @import("image.zig"); // lint:off canonical-alias: `image` is a member name here
const text2d = @import("text2d.zig");
const glyph_atlas = @import("glyph_atlas.zig");
const Font = @import("types.zig").Font;
const Sprite = @import("sprite.zig").Sprite;
const shapes2d = @import("shapes2d.zig");

// Max vertices buffered for one begin/end primitive group before the adapter
// assembles + emits; a longer shape (a large circle's outline is hundreds of
// vertices) goes out in several groups. A full group must end on a whole
// triangle and on a whole quad: with 256 = 85 triangles + 1 vertex, that vertex
// was dropped and every later triangle of the shape took its neighbour's corner.
const max_group_vertices: usize = 252;
comptime {
    const holds_whole_triangles: bool = max_group_vertices % 3 == 0;
    const holds_whole_quads: bool = max_group_vertices % 4 == 0;
    if (!holds_whole_triangles or !holds_whole_quads) {
        @compileError("max_group_vertices must be a multiple of 3 and of 4: a full group is emitted as it stands");
    }
}

// The ends of lines and points are put on a grid with this many steps to a device pixel. Every GPU tells that many
// places in a pixel apart (Vulkan's subPixelPrecisionBits is at least 4), so it holds the corners exactly. Without the
// grid, the last digit of a 32-bit number decided whether the two sides of a line, one pixel apart, were rounded alike.
// Where they were not, a pixel could fall between them: a real GPU lost 2 of an ellipse's 664.
const thin_grid: f32 = 16.0;

/// A buffered immediate-mode vertex: position is already in MODELVIEW space
/// (the stack transform applied at vertex-call time); the shader applies the
/// projection. uv + color travel through unchanged.
const GroupVertex = struct {
    pos: [2]f32,
    uv: [2]f32,
    color: [4]u8,
};

const max_matrix_depth: usize = 32;

// ============================================================================
// Matrix helpers (column-major [4]Vec, matching zm.Mat / glFrustum)
// ============================================================================

fn identityMatrix() Matrix {
    return identity();
}

/// glFrustum: an off-center perspective projection. Column-major to match
/// zm.Mat's row-of-Vec layout (mulMatVec treats it consistently with the rest
/// of the pipeline).
fn frustumMatrix(
    left: f64,
    right: f64,
    bottom: f64,
    top: f64,
    near: f64,
    far: f64,
) Matrix {
    const l: f32 = @floatCast(left);
    const r: f32 = @floatCast(right);
    const b: f32 = @floatCast(bottom);
    const t: f32 = @floatCast(top);
    const n: f32 = @floatCast(near);
    const f: f32 = @floatCast(far);
    const rl: f32 = r - l;
    const tb: f32 = t - b;
    const fn_: f32 = f - n;
    return .{
        vec4(2 * n / rl, 0, 0, 0),
        vec4(0, 2 * n / tb, 0, 0),
        vec4((r + l) / rl, (t + b) / tb, -(f + n) / fn_, -1),
        vec4(0, 0, -(2 * f * n) / fn_, 0),
    };
}

/// Orthographic projection matrix matching glOrtho / rlOrtho. Column-major to
/// match frustumMatrix + the rest of the matrix stack.
fn orthoMatrix(
    left: f64,
    right: f64,
    bottom: f64,
    top: f64,
    near: f64,
    far: f64,
) Matrix {
    const l: f32 = @floatCast(left);
    const r: f32 = @floatCast(right);
    const b: f32 = @floatCast(bottom);
    const t: f32 = @floatCast(top);
    const n: f32 = @floatCast(near);
    const f: f32 = @floatCast(far);
    const rl: f32 = r - l;
    const tb: f32 = t - b;
    const fn_: f32 = f - n;
    return .{
        vec4(2 / rl, 0, 0, 0),
        vec4(0, 2 / tb, 0, 0),
        vec4(0, 0, -2 / fn_, 0),
        vec4(-(r + l) / rl, -(t + b) / tb, -(f + n) / fn_, 1),
    };
}

const ScissorRect = struct { x: i32, y: i32, w: i32, h: i32 };

/// Convert a GL-convention scissor (bottom-left origin, framebuffer px, as
/// `beginScissorMode` emits) into a WebGPU-convention `setScissorRect`
/// (top-left origin) clamped to the `[0,rw] x [0,rh]` framebuffer.
///
/// The clamp preserves BOTH edges: clamping a negative left/top edge to 0 also
/// shrinks the width/height, so the right/bottom edge stays at its intended
/// position. The earlier bug clamped the origin but kept the full extent, so a
/// negative x (window dragged/scrolled off-screen left) left the right edge at
/// `0 + w` - hundreds of px past the window - and content spilled to the right.
fn clampScissorRect(
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    rw: i32,
    rh: i32,
) ScissorRect {
    // Un-flip: GL y is bottom-left; WebGPU is top-left. top_y = rh - (y + h).
    const top_y: i32 = rh - (y + h);
    const x0: i32 = if (x < 0) 0 else if (x > rw) rw else x;
    const x1: i32 = if (x + w < 0) 0 else if (x + w > rw) rw else x + w;
    const y0: i32 = if (top_y < 0) 0 else if (top_y > rh) rh else top_y;
    const y1: i32 = if (top_y + h < 0) 0 else if (top_y + h > rh) rh else top_y + h;
    return .{
        .x = x0,
        .y = y0,
        .w = if (x1 > x0) x1 - x0 else 0,
        .h = if (y1 > y0) y1 - y0 else 0,
    };
}

/// The WebGPU `gl`: immediate-mode calls gathered into `Renderer2D`'s batch.
pub const WgpuGl = struct {
    renderer_slot: *?Renderer2D,
    pass: *PassState,

    /// Opaque back-pointer to the owning `App` (set by App.beginDrawing). Lets
    /// the `z.beginDrawing`/`z.endDrawing` free functions reach the App's
    /// frame/pass lifecycle from just the `gl` handle. Null when the WgpuGl is
    /// constructed standalone (e.g. in unit tests).
    owner: ?*anyopaque = null,
    /// Backing render-target dimensions (px), set by beginDrawing. Used to
    /// CLAMP scissor rects - WebGPU REJECTS a scissor larger than the render
    /// area (unlike GL, which clamps), so disable(.scissor_test) must reset to
    /// exactly these, not a giant rect.
    render_w: u32 = 0,
    render_h: u32 = 0,
    /// Where the current pass puts world (post-modelview) coordinates, in device
    /// pixels of its target: `device = world * device_scale + device_offset`, per
    /// axis. Set wherever the 2D view-projection is programmed (`setDeviceMapping`);
    /// text reads it to rasterize glyphs at the size they actually land at.
    device_scale: [2]f32 = .{ 1, 1 },
    device_offset: [2]f32 = .{ 0, 0 },

    // Current immediate-mode primitive group.
    mode: raster.DrawMode = .triangles,
    group: [max_group_vertices]GroupVertex = undefined,
    group_len: usize = 0,

    // Per-vertex "current" attributes (raylib/rlgl semantics: color + texcoord
    // are sticky state applied to each subsequent vertex call).
    cur_color: [4]u8 = .{ 255, 255, 255, 255 },
    cur_uv: [2]f32 = .{ 0, 0 },

    // Matrix stacks. `which` selects the stack a matrixMode/loadIdentity/
    // multMatrix call targets. Only the modelview top is applied to vertices
    // here; the projection top is pushed to the shader UBO by the frame setup.
    which: raster.MatrixMode = .modelview,
    modelview: Matrix = identityMatrix(),
    projection: Matrix = identityMatrix(),
    // rlPushMatrix / rlPopMatrix save stack for the MODELVIEW top (rlgl depth 32).
    // The 2D matrix API (drawTextureNPatch, rotated text via rlTranslatef/rlRotatef)
    // pushes a translate+rotate then pops. Projection is set per-frame by the frame
    // setup and is not stacked here, matching the modelview/projection split above.
    modelview_stack: [max_matrix_depth]Matrix = undefined,
    stack_depth: usize = 0,

    pub fn init(renderer_slot: *?Renderer2D, pass: *PassState) WgpuGl {
        return .{ .renderer_slot = renderer_slot, .pass = pass };
    }

    /// The live Renderer2D. SINGLE SOURCE OF TRUTH: `renderer_slot` points at
    /// `App.renderer_2d`, so this can never be a stale copy, and there is no field
    /// to wire per-frame. Asserts (via assertf, so it fires even in ReleaseSmall -
    /// surfacing on the page log rather than compiling out) that the renderer has
    /// been created; a use-before-init is a clear message AT THE SOURCE instead of
    /// an `undefined`/null deref that crashes far away.
    pub fn renderer(gl: *WgpuGl) *Renderer2D {
        zm.assertf(
            gl.renderer_slot.* != null,
            @src(),
            "WgpuGl.renderer used before the Renderer2D was created (ensureFrame/beginDrawing must run first)",
            .{},
        );
        return &gl.renderer_slot.*.?;
    }

    // ---- Immediate-mode primitives -------------------------------------

    pub fn begin(self: *WgpuGl, mode: raster.DrawMode) void {
        switch (mode) {
            // Lines and points have no texture. Without this they would sample the one that was drawn last: after a
            // text, a page of glyphs, most of it empty.
            .points, .lines => self.setTexture(0),
            .triangles, .quads => {},
        }
        self.mode = mode;
        self.group_len = 0;
    }

    fn emitTriangle(
        self: *WgpuGl,
        a: GroupVertex,
        b: GroupVertex,
        c: GroupVertex,
    ) void {
        Backend.drawTriangleBatched(self.pass, .{
            .p0 = a.pos,
            .p1 = b.pos,
            .p2 = c.pos,
            .uv0 = a.uv,
            .uv1 = b.uv,
            .uv2 = c.uv,
            .colors = .{ a.color, b.color, c.color },
        });
    }

    /// Half the width of a line or a point, in device pixels. The width is one unit, so that a line looks alike on
    /// every screen; a whole number of pixels, so that the lines of a page look alike; and at least one, so that a page
    /// drawn smaller than it was made loses none. The camera's zoom does not change it: the vertices have it already.
    fn thinHalfWidth(self: *const WgpuGl) f32 {
        const pixels_per_unit: Vec2 = @abs(@as(Vec2, self.device_scale));
        return 0.5 * @max(@round(@min(pixels_per_unit[0], pixels_per_unit[1])), 1.0);
    }

    /// Where the end of a line, or a point, is drawn, in device pixels: on the grid (`thin_grid`), one step right of
    /// and below its own place there. A line at a whole number runs between two rows of pixels; the step makes sure
    /// that it lights the row that the number names.
    fn thinPlace(self: *const WgpuGl, vertex: GroupVertex) Vec2 {
        const place: Vec2 = @as(Vec2, vertex.pos) * @as(Vec2, self.device_scale) + @as(Vec2, self.device_offset);
        return (@round(place * splat2(thin_grid)) + splat2(1)) / splat2(thin_grid);
    }

    /// The same vertex, at a place that is given in device pixels.
    fn atDevicePlace(self: *const WgpuGl, vertex: GroupVertex, place: Vec2) GroupVertex {
        const pos: Vec2 = (place - @as(Vec2, self.device_offset)) / @as(Vec2, self.device_scale);
        return .{ .pos = pos, .uv = vertex.uv, .color = vertex.color };
    }

    /// One point: the pixel that it lies in, or a square as wide as a line where a unit is several pixels.
    fn emitPoint(self: *WgpuGl, point: GroupVertex) void {
        const center: Vec2 = self.thinPlace(point);
        const half: f32 = self.thinHalfWidth();
        const top_left: GroupVertex = self.atDevicePlace(point, center + Vec2{ -half, -half });
        const bottom_left: GroupVertex = self.atDevicePlace(point, center + Vec2{ -half, half });
        const bottom_right: GroupVertex = self.atDevicePlace(point, center + Vec2{ half, half });
        const top_right: GroupVertex = self.atDevicePlace(point, center + Vec2{ half, -half });
        self.emitTriangle(top_left, bottom_left, bottom_right);
        self.emitTriangle(top_left, bottom_right, top_right);
    }

    /// One line, over the pixels that OpenGL gives it: those whose inner diamond it leaves. The lines of an outline,
    /// each starting where the last one ended, then cover its pixels once: none is missing where two meet, and none is
    /// blended twice when the colour is see-through. (A sharp corner may cut through one pixel twice, as in OpenGL.)
    /// Thin rectangles would do neither: on a model of a GPU, 127 of 400 circles and ellipses drawn with them had a
    /// hole.
    ///
    /// They are the pixels that the back half of a diamond passes over as it goes from `a` to `b`: a tip behind, and a
    /// corner on either side. That is two parallelograms:
    ///
    ///        a.corner ------- b.corner
    ///       /                /
    ///  a.tip ---------- b.tip
    ///       \                \
    ///        a.corner ------- b.corner
    fn emitLine(self: *WgpuGl, a: GroupVertex, b: GroupVertex) void {
        const start: Vec2 = self.thinPlace(a);
        const stop: Vec2 = self.thinPlace(b);
        const along: Vec2 = stop - start;
        if (along[0] == 0 and along[1] == 0) {
            return; // it leaves no pixel
        }
        const half: f32 = self.thinHalfWidth();
        const mostly_x: bool = @abs(along[0]) >= @abs(along[1]);
        const behind: Vec2 = if (mostly_x)
            .{ if (along[0] > 0) -half else half, 0 }
        else
            .{ 0, if (along[1] > 0) -half else half };
        const beside: Vec2 = if (mostly_x) .{ 0, half } else .{ half, 0 };

        const a_tip: GroupVertex = self.atDevicePlace(a, start + behind);
        const b_tip: GroupVertex = self.atDevicePlace(b, stop + behind);
        for ([_]Vec2{ beside, -beside }) |side| {
            const a_corner: GroupVertex = self.atDevicePlace(a, start + side);
            const b_corner: GroupVertex = self.atDevicePlace(b, stop + side);
            self.emitTriangle(a_tip, a_corner, b_corner);
            self.emitTriangle(a_tip, b_corner, b_tip);
        }
    }

    fn resolveSprite(self: *WgpuGl, sprite: Sprite) u32 {
        const r: *Renderer2D = self.renderer();
        if (r.findSprite(sprite.id)) |id| {
            return id;
        }
        const w: u32 = @intCast(sprite.image.width);
        const h: u32 = @intCast(sprite.image.height);
        const bytes: []const u8 = @as([*]const u8, @ptrCast(sprite.image.data.?))[0 .. w * h * 4];
        const wtex: WgpuTexture = .createFromPixels(r.resources.f.device, r.resources.f.queue, .{
            .pixels = bytes,
            .width = w,
            .height = h,
        });
        const id: u32 = r.registerOwnedTexture(wtex);
        r.cacheSprite(sprite.id, id);
        return id;
    }

    fn flushGroup(self: *WgpuGl) void {
        const group: []const GroupVertex = self.group[0..self.group_len];
        var i: usize = 0;
        switch (self.mode) {
            .points => {
                while (i < group.len) : (i += 1) {
                    self.emitPoint(group[i]);
                }
            },
            .lines => {
                while (i + 1 < group.len) : (i += 2) {
                    self.emitLine(group[i], group[i + 1]);
                }
            },
            .triangles => {
                while (i + 2 < group.len) : (i += 3) {
                    self.emitTriangle(group[i], group[i + 1], group[i + 2]);
                }
            },
            .quads => {
                while (i + 3 < group.len) : (i += 4) {
                    self.emitTriangle(group[i], group[i + 1], group[i + 2]);
                    self.emitTriangle(group[i], group[i + 2], group[i + 3]);
                }
            },
        }
    }

    pub fn end(self: *WgpuGl) void {
        self.flushGroup();
        self.group_len = 0;
    }

    pub fn vertex2f(
        self: *WgpuGl,
        x: f32,
        y: f32,
    ) void {
        self.vertex3f(x, y, 0);
    }

    pub fn vertex3f(
        self: *WgpuGl,
        x: f32,
        y: f32,
        z: f32,
    ) void {
        if (self.group_len >= max_group_vertices) {
            // Group overflow: assemble what we have, then keep going. A full group
            // ends on a whole line, triangle or quad (see max_group_vertices), so none is
            // split.
            self.flushGroup();
            self.group_len = 0;
        }
        // Apply the modelview top; the shader applies projection. (z is carried
        // for the transform but the 2D batch is screen-space, so we keep xy.)
        const v: Vec = mulMatVec(self.modelview, vec4(x, y, z, 1));
        self.group[self.group_len] = .{
            .pos = .{ v[0], v[1] },
            .uv = self.cur_uv,
            .color = self.cur_color,
        };
        self.group_len += 1;
    }

    pub fn color4ub(
        self: *WgpuGl,
        r: u8,
        g: u8,
        b: u8,
        a: u8,
    ) void {
        self.cur_color = .{ r, g, b, a };
    }

    pub fn texCoord2f(
        self: *WgpuGl,
        u: f32,
        v: f32,
    ) void {
        self.cur_uv = .{ u, v };
    }

    /// Bind a WgpuTexture directly as the active 2D material (drawn by subsequent
    /// vertices): geometry before the swap keeps the old texture, geometry after
    /// uses `tex`. This is what makes textured quads and the raster framebuffer
    /// upload (N6) work. raylib's `rlSetTexture` shape. An `.invalid` view resets to
    /// the built-in white texture (untextured = solid color).
    pub fn bindTexture(self: *WgpuGl, tex: WgpuTexture) void {
        // Route through the per-texture registry (cached by handle) so this
        // texture gets a DISTINCT, persistent bind group - NOT the shared
        // `bind_groups[1]` mutated in place. The shapes batch resolves the bind
        // group lazily at flush time; mutating a shared slot would alias a prior
        // untextured/other-textured draw onto this texture at submit time (the
        // turn-909 black-shapes bug in the CPU|GPU composite). With a distinct
        // handle per texture, bindTexture(tex) and setTexture(id) are equally
        // safe and neither can reintroduce that aliasing.
        self.useTextureGroup(self.renderer().bindGroupForTexture(tex));
    }

    /// The vertices from here on have this texture. The batch goes on where it is the same one still when the next
    /// vertex comes: the glyphs of a text, or two pictures out of one atlas with `setTexture(0)` after each, are one
    /// draw call.
    fn useTextureGroup(self: *WgpuGl, bg: BindGroupHandle) void {
        if (self.group_len > 0) {
            self.flushGroup(); // vertices of an open shape, given before the change
            self.group_len = 0;
        }
        self.renderer().shapes_batch.bindTextureGroup(bg);
    }

    /// renderer_trait trait method: bind a texture by its REGISTERED id (the same
    /// `setTexture(id: u32)` shape as GlAdapter/SwAdapter). This is what makes
    /// the reusable, `gl: anytype`-generic texture+text stack (drawTexturePro,
    /// drawWithFont, ...) work through WgpuGl: it resolves the id to the
    /// registry's prebuilt material bind group. id 0 = white/untextured.
    pub fn setTexture(self: *WgpuGl, id: u32) void {
        self.useTextureGroup(self.renderer().lookupBindGroup(id));
    }

    /// Record the device-pixel mapping implied by the 2D view-projection `vp`
    /// (column-major, an axis-aligned ortho as `orthoTopLeft` / `fitOrtho` build)
    /// over a `target_w` x `target_h` pixel target. Call it wherever the pass's
    /// view-projection is programmed, with that pass's target size.
    pub fn setDeviceMapping(
        self: *WgpuGl,
        vp: [16]f32,
        target_w: u32,
        target_h: u32,
    ) void {
        const half_w: f32 = _f32(target_w) * 0.5;
        const half_h: f32 = _f32(target_h) * 0.5;
        // NDC x in [-1, 1] -> [0, w] left to right; NDC y in [1, -1] -> [0, h] top to bottom.
        self.device_scale = .{ vp[0] * half_w, -vp[5] * half_h };
        self.device_offset = .{ (vp[12] + 1.0) * half_w, (1.0 - vp[13]) * half_h };
    }

    /// text2d's hook for glyphs rasterized at their drawn size: how draw
    /// coordinates map to device pixels right now - the modelview (camera,
    /// `pushViewport` placement, `drawPro`'s rotation) composed with the pass
    /// mapping. Derived by pushing points through the modelview, so it holds for
    /// whatever the stack contains.
    pub fn glyphDeviceMapping(self: *const WgpuGl) text2d.DeviceMapping {
        const origin: Vec = mulMatVec(self.modelview, vec4(0, 0, 0, 1));
        const unit_x: Vec = mulMatVec(self.modelview, vec4(1, 0, 0, 1));
        const unit_y: Vec = mulMatVec(self.modelview, vec4(0, 1, 0, 1));
        const scale_x: f32 = self.device_scale[0];
        const scale_y: f32 = self.device_scale[1];
        return .{
            .xx = scale_x * (unit_x[0] - origin[0]),
            .xy = scale_x * (unit_y[0] - origin[0]),
            .yx = scale_y * (unit_x[1] - origin[1]),
            .yy = scale_y * (unit_y[1] - origin[1]),
            .tx = scale_x * origin[0] + self.device_offset[0],
            .ty = scale_y * origin[1] + self.device_offset[1],
        };
    }

    /// text2d's hook: the glyph cache's entry for `key`, rasterizing + uploading
    /// it on first use (null when the atlas is full this frame).
    pub fn glyphEntry(
        self: *WgpuGl,
        face: *const text2d.FontFace,
        key: glyph_atlas.Key,
    ) ?glyph_atlas.Entry {
        const r: *Renderer2D = self.renderer();
        return text2d.cachedGlyph(&r.glyph_cache, r.gpa, r, face, key);
    }

    /// text2d's hook: make glyph page `page` the active 2D material. As with
    /// `setTexture`, consecutive glyphs on one page batch into one draw.
    pub fn bindGlyphPage(self: *WgpuGl, page: u32) void {
        self.useTextureGroup(self.renderer().glyphPageBindGroup(page));
    }

    /// Flush the in-flight immediate group + the batch (before a material swap
    /// or pass-state change like scissor), so geometry already submitted keeps
    /// the texture/clip it was drawn with.
    pub fn flushBeforeMaterialSwap(self: *WgpuGl) void {
        self.flushGroup();
        self.group_len = 0;
        Backend.flushBatch(self.pass);
    }

    /// renderer_trait trait: per-vertex normal. 2D drawing ignores it (the shapes
    /// pipeline has no lighting), but drawTexturePro calls it, so it must exist.
    pub fn normal3f(
        self: *WgpuGl,
        x: f32,
        y: f32,
        z: f32,
    ) void {
        _ = self;
        _ = x;
        _ = y;
        _ = z;
    }

    // ---- Matrix stack --------------------------------------------------

    pub fn matrixMode(self: *WgpuGl, mode: raster.MatrixMode) void {
        self.which = mode;
    }

    pub fn loadIdentity(self: *WgpuGl) void {
        switch (self.which) {
            .projection => self.projection = identityMatrix(),
            else => self.modelview = identityMatrix(),
        }
    }

    pub fn multMatrix(self: *WgpuGl, m: *const Matrix) void {
        switch (self.which) {
            .projection => self.projection = mulMat(self.projection, m.*),
            else => self.modelview = mulMat(self.modelview, m.*),
        }
    }

    /// rlPushMatrix: save the current MODELVIEW so a subsequent translate/rotate/scale
    /// can be undone with popMatrix. On overflow we clamp (rlgl records an error; the
    /// 2D depth is shallow so this never bites in practice).
    pub fn pushMatrix(self: *WgpuGl) void {
        if (self.stack_depth >= max_matrix_depth) {
            return;
        }
        self.modelview_stack[self.stack_depth] = self.modelview;
        self.stack_depth += 1;
    }

    /// rlPopMatrix: restore the MODELVIEW saved by the matching pushMatrix.
    pub fn popMatrix(self: *WgpuGl) void {
        if (self.stack_depth == 0) {
            return;
        }
        self.stack_depth -= 1;
        self.modelview = self.modelview_stack[self.stack_depth];
    }

    /// rlTranslatef: post-multiply the modelview by a translation (GL order, so the
    /// translate applies before earlier transforms when the vertex is multiplied in).
    pub fn translate(self: *WgpuGl, x: f32, y: f32, z: f32) void {
        self.modelview = mulMat(self.modelview, translation(x, y, z));
    }

    /// Post-multiply the modelview by a rotation of `angle_turns` (1 = a full circle) about axis
    /// (x, y, z). 2D and text paths use (0, 0, 1); the three principal axes are supported and
    /// anything else falls back to Z.
    ///
    /// TURNS, like `raster.Context.rotate`: the 2D code calls `gl.rotate` without knowing which
    /// backend is live, so the two must agree. (They had drifted: this one took radians, so a text
    /// rotated a quarter turn on the GPU turned 0.25 rad - about 14 degrees - and the same text in the
    /// software rasteriser turned the right 90.) zimrmath's rotation matrices take radians, so the
    /// conversion is here, at the edge.
    pub fn rotate(
        self: *WgpuGl,
        angle_turns: f32,
        x: f32,
        y: f32,
        z: f32,
    ) void {
        const angle_rad: f32 = radFromTurns(angle_turns);
        const m: Matrix = if (x != 0 and y == 0 and z == 0)
            rotationX(angle_rad)
        else if (y != 0 and x == 0 and z == 0)
            rotationY(angle_rad)
        else
            rotationZ(angle_rad);
        self.modelview = mulMat(self.modelview, m);
    }

    /// The current modelview transform - what a shape drawn now is transformed by (raylib's
    /// `rlGetMatrixTransform`). draw2d's outline helper reads its scale to keep a one-pixel line
    /// one pixel wide.
    pub fn getMatrixTransform(self: *const WgpuGl) Matrix {
        return self.modelview;
    }

    /// rlScalef: post-multiply the modelview by a non-uniform scale.
    pub fn scale(self: *WgpuGl, x: f32, y: f32, z: f32) void {
        self.modelview = mulMat(self.modelview, scaling(x, y, z));
    }

    // ---- Unified draw2d surface (see notes/drawing_api.md). One-line delegations to
    // the shared emit helpers, which decompose to setTexture(0)+begin+vertex2f.
    // Rounding is deferred; outline circles fall back to filled for now.

    pub fn rect(self: *WgpuGl, r: Rectangle, opts: draw2d.RectOpts) void {
        if (opts.outline <= 0) {
            draw2d.rectFilled(self, r, opts.color);
        } else {
            draw2d.rectOutline(self, r, opts.color, opts.outline);
        }
    }

    pub fn rectXYWH(
        self: *WgpuGl,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        opts: draw2d.RectOpts,
    ) void {
        self.rect(.{ .x = x, .y = y, .width = w, .height = h }, opts);
    }

    pub fn circle(
        self: *WgpuGl,
        center: Vec2,
        radius: f32,
        opts: draw2d.CircleOpts,
    ) void {
        if (opts.outline <= 0) {
            draw2d.circleFilled(self, center, radius, opts.color, opts.segments);
        } else {
            draw2d.circleOutline(self, center, radius, opts.color, opts.outline, opts.segments);
        }
    }

    /// Unified primitive: draw `sprite` (uploaded + cached on first use) into `dst`.
    /// Reuses the proven `drawTexturePro` / `drawTextureNPatch` paths.
    pub fn image(
        self: *WgpuGl,
        dst: Rectangle,
        sprite: Sprite,
        opts: draw2d.ImageOpts,
    ) void {
        const tex_id: u32 = self.resolveSprite(sprite);
        const img_tex: Texture = .{
            .id = tex_id,
            .width = sprite.image.width,
            .height = sprite.image.height,
            .mipmaps = 1,
            .format = sprite.image.format,
        };
        if (opts.npatch) |np| {
            image_mod.drawTextureNPatch(self, img_tex, np, dst, opts.origin, opts.rotation_rad, opts.tint);
        } else {
            const src: Rectangle = opts.source orelse .{
                .x = 0,
                .y = 0,
                .width = @floatFromInt(sprite.image.width),
                .height = @floatFromInt(sprite.image.height),
            };
            image_mod.drawTexturePro(self, img_tex, src, dst, opts.origin, opts.rotation_rad, opts.tint);
        }
    }

    /// `image` twin taking loose numbers for the destination.
    pub fn imageXYWH(
        self: *WgpuGl,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        sprite: Sprite,
        opts: draw2d.ImageOpts,
    ) void {
        self.image(.{ .x = x, .y = y, .width = w, .height = h }, sprite, opts);
    }

    /// One corner of a (possibly rotated) textured quad: corner `(cx,cy)` relative to
    /// the dst top-left, offset by `-origin`, rotated by (cs,sn), placed at dst.pos.
    /// Reduces to `dst.pos + (cx,cy)` when origin=0 and rotation=0.
    fn texCorner(
        dst: Rectangle,
        cx: f32,
        cy: f32,
        ox: f32,
        oy: f32,
        cs: f32,
        sn: f32,
    ) Vec2 {
        const rx: f32 = cx - ox;
        const ry: f32 = cy - oy;
        return .{ dst.x + rx * cs - ry * sn, dst.y + rx * sn + ry * cs };
    }

    /// Gap primitive: draw an already-loaded GPU `WgpuTexture` into `dst`. Binds the
    /// texture directly and emits a textured quad (the same path as raylib
    /// `drawTexture`), so there is no per-frame registry churn.
    ///
    /// `opts.source` selects a sub-rectangle **in PIXELS** - the same units as
    /// `gl.image` (Sprites) and raylib's `DrawTexturePro`, including raylib's
    /// negative-extent rule: a negative `width`/`height` FLIPS that axis, which is
    /// how you draw a RenderTexture right-way-up (`.height = -h`). `null` draws the
    /// whole texture.
    ///
    /// This primitive used to take raw 0..1 UVs while its doc comment claimed
    /// pixels. Every one of its five call sites therefore hand-divided by the
    /// texture size (`sr.x / tw`, ...) - five private copies of one transform, none
    /// of which could flip. Same bug class as the scissor letterbox: the conversion
    /// belongs in the primitive, so it lives here, once.
    pub fn texture(
        self: *WgpuGl,
        dst: Rectangle,
        tex: WgpuTexture,
        opts: draw2d.TextureOpts,
    ) void {
        const tw: f32 = _f32(@max(tex.width, 1));
        const th: f32 = _f32(@max(tex.height, 1));
        var ua: f32 = 0;
        var va: f32 = 0;
        var ub: f32 = 1;
        var vb: f32 = 1;
        if (opts.source) |source_in| {
            // Identical normalization to image_mod.zig:drawTexturePro - negative width
            // mirrors u; negative height slides the origin down by |height| and
            // leaves the extent negative, so v runs bottom-to-top.
            var src: Rectangle = source_in;
            var flip_x: bool = false;
            if (src.width < 0) {
                flip_x = true;
                src.width *= -1;
            }
            if (src.height < 0) {
                src.y -= src.height;
            }
            const uv_lo: f32 = src.x / tw;
            const uv_hi: f32 = (src.x + src.width) / tw;
            ua = if (flip_x) uv_hi else uv_lo;
            ub = if (flip_x) uv_lo else uv_hi;
            va = src.y / th;
            vb = (src.y + src.height) / th;
        }
        const cs: f32 = @cos(opts.rotation_rad);
        const sn: f32 = @sin(opts.rotation_rad);
        const ox: f32 = opts.origin[0];
        const oy: f32 = opts.origin[1];
        const dw: f32 = dst.width;
        const dh: f32 = dst.height;
        const c00: Vec2 = texCorner(dst, 0, 0, ox, oy, cs, sn);
        const c10: Vec2 = texCorner(dst, dw, 0, ox, oy, cs, sn);
        const c11: Vec2 = texCorner(dst, dw, dh, ox, oy, cs, sn);
        const c01: Vec2 = texCorner(dst, 0, dh, ox, oy, cs, sn);
        self.bindTexture(tex);
        self.begin(.triangles);
        self.color4ub(opts.tint.r, opts.tint.g, opts.tint.b, opts.tint.a);
        self.texCoord2f(ua, va);
        self.vertex2f(c00[0], c00[1]);
        self.texCoord2f(ub, va);
        self.vertex2f(c10[0], c10[1]);
        self.texCoord2f(ub, vb);
        self.vertex2f(c11[0], c11[1]);
        self.texCoord2f(ua, va);
        self.vertex2f(c00[0], c00[1]);
        self.texCoord2f(ub, vb);
        self.vertex2f(c11[0], c11[1]);
        self.texCoord2f(ua, vb);
        self.vertex2f(c01[0], c01[1]);
        self.end();
        self.bindTexture(.{}); // reset to white so subsequent shapes are solid
    }

    // --- gap shape primitives: thin wrappers over shapes2d (host-safe gl:anytype) ---

    pub fn lineDashed(
        self: *WgpuGl,
        a: Vec2,
        b: Vec2,
        thick: f32,
        dash: f32,
        gap: f32,
        opts: draw2d.ShapeOpts,
    ) void {
        draw2d.lineDashedEmit(self, a, b, thick, dash, gap, opts.color);
    }

    pub fn circleSector(
        self: *WgpuGl,
        center: Vec2,
        radius: f32,
        start_rad: f32,
        end_rad: f32,
        segments: i32,
        opts: draw2d.ShapeOpts,
    ) void {
        // draw2d works in turns; this layer's API is raylib-compatible and speaks radians, so the
        // unit changes exactly here and the locals say which side they are on.
        const start_turns: f32 = turnsFromRad(start_rad);
        const end_turns: f32 = turnsFromRad(end_rad);
        draw2d.circleSectorFilled(self, center, radius, start_turns, end_turns, segments, opts.color);
    }

    pub fn circleSectorLines(
        self: *WgpuGl,
        center: Vec2,
        radius: f32,
        start_rad: f32,
        end_rad: f32,
        segments: i32,
        opts: draw2d.ShapeOpts,
    ) void {
        const start_turns: f32 = turnsFromRad(start_rad);
        const end_turns: f32 = turnsFromRad(end_rad);
        shapes2d.drawCircleSectorLines(self, center, radius, start_turns, end_turns, segments, opts.color);
    }

    pub fn ellipse(
        self: *WgpuGl,
        center: Vec2,
        rx: f32,
        ry: f32,
        opts: draw2d.ShapeOpts,
    ) void {
        shapes2d.drawEllipseV(self, center, rx, ry, opts.color);
    }

    pub fn ellipseLines(
        self: *WgpuGl,
        center: Vec2,
        rx: f32,
        ry: f32,
        opts: draw2d.ShapeOpts,
    ) void {
        shapes2d.drawEllipseLinesV(self, center, rx, ry, opts.color);
    }

    pub fn triangleLines(
        self: *WgpuGl,
        a: Vec2,
        b: Vec2,
        c: Vec2,
        opts: draw2d.ShapeOpts,
    ) void {
        shapes2d.drawTriangleLines(self, a, b, c, opts.color);
    }

    pub fn ring(
        self: *WgpuGl,
        center: Vec2,
        inner: f32,
        outer: f32,
        start_rad: f32,
        end_rad: f32,
        segments: i32,
        opts: draw2d.ShapeOpts,
    ) void {
        const start_turns: f32 = turnsFromRad(start_rad);
        const end_turns: f32 = turnsFromRad(end_rad);
        draw2d.ringFilled(self, center, inner, outer, start_turns, end_turns, segments, opts.color);
    }

    pub fn ringLines(
        self: *WgpuGl,
        center: Vec2,
        inner: f32,
        outer: f32,
        start_rad: f32,
        end_rad: f32,
        segments: i32,
        opts: draw2d.ShapeOpts,
    ) void {
        const start_turns: f32 = turnsFromRad(start_rad);
        const end_turns: f32 = turnsFromRad(end_rad);
        shapes2d.drawRingLines(self, center, inner, outer, start_turns, end_turns, segments, opts.color);
    }

    pub fn poly(
        self: *WgpuGl,
        center: Vec2,
        sides: i32,
        radius: f32,
        rotation_rad: f32,
        opts: draw2d.ShapeOpts,
    ) void {
        draw2d.polyFilled(self, center, sides, radius, turnsFromRad(rotation_rad), opts.color);
    }

    pub fn polyLines(
        self: *WgpuGl,
        center: Vec2,
        sides: i32,
        radius: f32,
        rotation_rad: f32,
        opts: draw2d.ShapeOpts,
    ) void {
        shapes2d.drawPolyLines(self, center, sides, radius, turnsFromRad(rotation_rad), opts.color);
    }

    pub fn circleGradient(
        self: *WgpuGl,
        center: Vec2,
        radius: f32,
        inner: Color,
        outer: Color,
    ) void {
        shapes2d.drawCircleGradient(self, center, radius, inner, outer);
    }

    pub fn rectGradientVertical(
        self: *WgpuGl,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        top: Color,
        bottom: Color,
    ) void {
        draw2d.rectGradientVerticalEmit(self, x, y, w, h, top, bottom);
    }

    pub fn rectGradientCorners(
        self: *WgpuGl,
        rec: Rectangle,
        tl: Color,
        bl: Color,
        br: Color,
        tr: Color,
    ) void {
        draw2d.rectGradientCornersEmit(self, rec, tl, bl, br, tr);
    }

    pub fn triangleFan(self: *WgpuGl, points: []const Vec2, opts: draw2d.ShapeOpts) void {
        draw2d.triangleFanEmit(self, points, opts.color);
    }

    pub fn splineLinear(
        self: *WgpuGl,
        points: []const Vec2,
        thick: f32,
        opts: draw2d.ShapeOpts,
    ) void {
        draw2d.splineLinearEmit(self, points, thick, opts.color);
    }

    pub fn splineBasis(
        self: *WgpuGl,
        points: []const Vec2,
        thick: f32,
        opts: draw2d.ShapeOpts,
    ) void {
        draw2d.splineBasisEmit(self, points, thick, opts.color);
    }

    pub fn splineCatmullRom(
        self: *WgpuGl,
        points: []const Vec2,
        thick: f32,
        opts: draw2d.ShapeOpts,
    ) void {
        draw2d.splineCatmullRomEmit(self, points, thick, opts.color);
    }

    pub fn splineBezierCubic(
        self: *WgpuGl,
        points: []const Vec2,
        thick: f32,
        opts: draw2d.ShapeOpts,
    ) void {
        draw2d.splineBezierCubicEmit(self, points, thick, opts.color);
    }

    pub fn rectRoundedLinesXYWH(
        self: *WgpuGl,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        roundness: f32,
        segments: i32,
        thick: f32,
        opts: draw2d.ShapeOpts,
    ) void {
        draw2d.rectRoundedLinesEmit(self, x, y, w, h, roundness, segments, thick, opts.color);
    }

    pub fn line(self: *WgpuGl, a: Vec2, b: Vec2, opts: draw2d.LineOpts) void {
        draw2d.lineEmit(self, a, b, opts.color, opts.thickness);
    }

    /// Unified primitive: a filled triangle.
    pub fn triangle(
        self: *WgpuGl,
        a: Vec2,
        b: Vec2,
        c: Vec2,
        opts: draw2d.ShapeOpts,
    ) void {
        draw2d.triangleFilled(self, a, b, c, opts.color);
    }

    /// Unified primitive: draw `str` at `pos`. `opts.font` is required for now (the
    /// sink default is deferred - a null font draws nothing). Renders via the same
    /// host-safe glyph path as raylib `drawText`.
    pub fn text(self: *WgpuGl, pos: Vec2, str: []const u8, opts: draw2d.TextOpts) void {
        const font: *const Font = opts.font orelse return;
        text2d.drawWithFont(self, 0, font.*, str, pos, opts.size, opts.spacing, opts.color);
    }

    /// `text`, formatting the string first: `f.gl.textf(pos, "{d} fps", .{fps}, opts)`. The
    /// line lives on this call's stack, which is enough - `text` emits its glyphs before
    /// returning. Up to `draw2d.TextLine`'s capacity.
    pub fn textf(
        self: *WgpuGl,
        pos: Vec2,
        comptime fmt: []const u8,
        args: anytype,
        opts: draw2d.TextOpts,
    ) void {
        const formatted: draw2d.TextLine = .print(fmt, args);
        self.text(pos, formatted.slice(), opts);
    }

    /// Gap primitive: rotated filled rectangle (raylib DrawRectanglePro).
    pub fn rectRotated(
        self: *WgpuGl,
        rec: Rectangle,
        origin: Vec2,
        rotation_rad: f32,
        opts: draw2d.RectOpts,
    ) void {
        draw2d.rectRotatedFilled(self, rec, origin, turnsFromRad(rotation_rad), opts.color);
    }

    /// Gap primitive: rounded filled rectangle (loose numbers, roundness 0..1).
    pub fn rectRoundedXYWH(
        self: *WgpuGl,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        roundness: f32,
        segments: u32,
        opts: draw2d.RectOpts,
    ) void {
        draw2d.rectRoundedFilled(self, x, y, w, h, roundness, segments, opts.color);
    }

    /// Gap primitive: triangle with a per-vertex (Gouraud) color.
    pub fn triangleGradient(
        self: *WgpuGl,
        a: Vec2,
        b: Vec2,
        c: Vec2,
        ca: Color,
        cb: Color,
        cc: Color,
    ) void {
        draw2d.triangleGradient(self, a, b, c, ca, cb, cc);
    }

    pub fn frustum(
        self: *WgpuGl,
        left: f64,
        right: f64,
        bottom: f64,
        top: f64,
        near: f64,
        far: f64,
    ) void {
        // Multiply the active stack by an off-center perspective frustum,
        // matching glFrustum / rlFrustum semantics.
        const m: Matrix = frustumMatrix(left, right, bottom, top, near, far);
        switch (self.which) {
            .projection => self.projection = mulMat(self.projection, m),
            else => self.modelview = mulMat(self.modelview, m),
        }
    }

    /// Multiply the active matrix stack by an orthographic projection, matching
    /// glOrtho / rlOrtho semantics. Mirrors `frustum`. Part of the renderer_trait
    /// trait so `fn drawX(gl: anytype)` 2D code (e.g. the UI panel's
    /// `ortho(0, w, h, 0, -1, 1)` top-left setup) runs on the WGPU backend
    /// unchanged.
    pub fn ortho(
        self: *WgpuGl,
        left: f64,
        right: f64,
        bottom: f64,
        top: f64,
        near: f64,
        far: f64,
    ) void {
        const m: Matrix = orthoMatrix(left, right, bottom, top, near, far);
        switch (self.which) {
            .projection => self.projection = mulMat(self.projection, m),
            else => self.modelview = mulMat(self.modelview, m),
        }
    }

    /// Blend recipe. Matches the shape of renderer_trait's trait `setBlendMode` (an
    /// enum-literal `.alpha` coerces to this), but defined locally so the WGPU
    /// backend doesn't depend on renderer_trait -> rlgl. WgpuGl's 2D pipeline is
    /// created with standard alpha blending already, so `.alpha` is native and
    /// this is a no-op - present so `gl: anytype` scene code compiles + runs on
    /// WGPU. (Seam for swapping the pipeline's blend state when more modes land.)
    pub const BlendMode = enum { alpha };
    pub fn setBlendMode(self: *WgpuGl, mode: BlendMode) void {
        _ = self;
        switch (mode) {
            .alpha => {}, // already the pipeline's blend state
        }
    }

    // ---- Render state --------------------------------------------------

    pub fn enable(self: *WgpuGl, cap: raster.Capability) void {
        // Real scissor / depth-toggle wiring is N5; the trait needs the method
        // and the no-op is sound (the 2D pipeline's fixed state covers the
        // shape demos). Kept explicit so N5 has the seam.
        _ = self;
        _ = cap;
    }

    pub fn disable(self: *WgpuGl, cap: raster.Capability) void {
        switch (cap) {
            // Reset the GPU scissor to "everything" (ui.zig's drawing.text ends
            // clipping with `gl.disable(.scissor_test)`). A max-extent rect is
            // clamped to the render area by the GPU, so no surface query needed.
            .scissor_test => {
                self.flushBeforeMaterialSwap();
                wgpu.render_pass.setScissorRect(self.pass.pass, 0, 0, self.render_w, self.render_h);
            },
            else => {},
        }
    }

    /// Set the GPU scissor rect in BACKING pixels (x,y,w,h). ui.zig's
    /// drawing.text clips windows/content via `gl.scissor(...)` (already
    /// DPR-scaled + Y-flipped + clamped to the render area by the caller).
    /// Flushes first (scissor is pass-state). Negative coords/extents are
    /// floored to 0 (WebGPU rejects negatives).
    pub fn scissor(
        self: *WgpuGl,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
    ) void {
        self.flushBeforeMaterialSwap();
        const rw: i32 = @intCast(self.render_w);
        const rh: i32 = @intCast(self.render_h);
        // INCOMING coords are GL-convention (bottom-left origin, framebuffer px,
        // as beginScissorMode emits). clampScissorRect un-flips to WebGPU's
        // top-left origin and clamps BOTH edges to the framebuffer so a negative
        // left/top shrinks the width/height instead of letting the right/bottom
        // edge blow past the window (the off-screen-left "spills right" bug).
        const sc: ScissorRect = clampScissorRect(x, y, w, h, rw, rh);
        wgpu.render_pass.setScissorRect(
            self.pass.pass,
            @intCast(sc.x),
            @intCast(sc.y),
            @intCast(sc.w),
            @intCast(sc.h),
        );
    }

    pub fn clearColor(self: *WgpuGl, c: Color) void {
        // The clear color is applied at beginRenderPass (the frame's clear), not
        // mid-pass; record it for a future clear-within-pass path. No-op now.
        _ = self;
        _ = c;
    }

    pub fn clear(self: *WgpuGl, mask: raster.ClearMask) void {
        // WebGPU clears at render-pass begin (load op), not via an in-pass
        // command, so an in-pass clear is a no-op here. The frame's clear color
        // is set by beginDrawing.
        _ = self;
        _ = mask;
    }
};

// ============================================================================
// Tests - the headline: WgpuGl satisfies the renderer_trait trait, and a single
// `fn drawX(gl: anytype)` compiles against all three adapters.
// ============================================================================

const renderer_trait = @import("renderer_trait.zig");

test "WgpuGl satisfies both gl contracts: the 2D surface and the scene" {
    // Comptime checks: compiling this proves every method each contract names is declared here.
    var dummy: WgpuGl = undefined;
    renderer_trait.requireGlScene(&dummy);
}

test "one `gl: anytype` scene fn compiles against WgpuGl" {
    // This is the whole point of the adapter: scene code written once runs on
    // any renderer. We only need it to COMPILE + instantiate against WgpuGl
    // (the runtime draw path needs a live pass + GPU). Calling it with a
    // WgpuGl instantiates the generic fn for this type, proving the trait
    // surface matches; drawTriangleBatched is a no-op when the batch is unset.
    const Scene = struct {
        fn draw(gl: anytype) void {
            renderer_trait.requireGlScene(gl);
            gl.matrixMode(.modelview);
            gl.loadIdentity();
            gl.begin(.triangles);
            gl.color4ub(255, 0, 0, 255);
            gl.vertex2f(0, 0);
            gl.vertex2f(1, 0);
            gl.vertex2f(0, 1);
            gl.end();
        }
    };
    var dummy_renderer: ?Renderer2D = @as(?Renderer2D, null);
    var dummy_pass: PassState = undefined;
    dummy_pass.batch = null; // emits become no-ops
    var gl: WgpuGl = .init(&dummy_renderer, &dummy_pass);
    Scene.draw(&gl);
}

test "a shape of more vertices than one group holds reaches the batch whole" {
    const t: type = std_for_tests.testing;
    const batch: *gpu_iface.ShapesBatch = try t.allocator.create(gpu_iface.ShapesBatch);
    defer t.allocator.destroy(batch);
    batch.* = .{};
    var dummy_renderer: ?Renderer2D = @as(?Renderer2D, null);
    var dummy_pass: PassState = undefined;
    dummy_pass.batch = batch;
    var gl: WgpuGl = .init(&dummy_renderer, &dummy_pass);

    // A hundred of each in one begin/end, more than a group holds. Each stands at its own x, so a vertex that is lost
    // or that slips into the next one shows.
    const shape_count: usize = 100;
    gl.begin(.triangles);
    for (0..shape_count) |i| {
        const x: f32 = @floatFromInt(i);
        gl.vertex2f(x, 0.0);
        gl.vertex2f(x + 0.5, 0.0);
        gl.vertex2f(x, 1.0);
    }
    gl.end();
    try t.expectEqual(@as(u32, 3 * shape_count), batch.vertex_count);
    for (0..shape_count) |i| {
        const x: f32 = @floatFromInt(i);
        try t.expectEqual([2]f32{ x, 0.0 }, batch.vertices[3 * i].pos);
        try t.expectEqual([2]f32{ x + 0.5, 0.0 }, batch.vertices[3 * i + 1].pos);
        try t.expectEqual([2]f32{ x, 1.0 }, batch.vertices[3 * i + 2].pos);
    }

    // A quad goes out as two triangles, its first corner in both.
    batch.* = .{};
    gl.begin(.quads);
    for (0..shape_count) |i| {
        const x: f32 = @floatFromInt(i);
        gl.vertex2f(x, 0.0);
        gl.vertex2f(x + 0.5, 0.0);
        gl.vertex2f(x + 0.5, 1.0);
        gl.vertex2f(x, 1.0);
    }
    gl.end();
    try t.expectEqual(@as(u32, 6 * shape_count), batch.vertex_count);
    for (0..shape_count) |i| {
        const x: f32 = @floatFromInt(i);
        try t.expectEqual([2]f32{ x, 0.0 }, batch.vertices[6 * i].pos);
        try t.expectEqual([2]f32{ x, 0.0 }, batch.vertices[6 * i + 3].pos);
        try t.expectEqual([2]f32{ x, 1.0 }, batch.vertices[6 * i + 5].pos);
    }
}

/// The adapter over a renderer that has its batch and nothing else: enough to draw plain shapes and read them back.
const TestCanvas = struct {
    const white: BindGroupHandle = @fromBackingInt(1);
    /// A texture with a number for `setTexture`.
    const atlas: BindGroupHandle = @fromBackingInt(3);
    const atlas_id: u32 = 1;
    const first_free_id: u32 = 2;

    renderer: ?Renderer2D,
    pass: PassState,
    gl: WgpuGl,

    fn init(self: *TestCanvas) void {
        self.* = .{
            .renderer = @as(Renderer2D, undefined),
            .pass = .{ .pass = .invalid },
            .gl = WgpuGl.init(&self.renderer, &self.pass),
        };
        self.renderer.?.shapes_batch = .{};
        self.renderer.?.shapes_batch.resetTextureGroup(white);
        self.renderer.?.registered_count = first_free_id;
        self.renderer.?.registered_bind_groups[atlas_id] = atlas;
        self.renderer.?.resources.bind_groups[1] = white;
        self.pass.batch = self.batch();
    }

    fn batch(self: *TestCanvas) *gpu_iface.ShapesBatch {
        return &self.renderer.?.shapes_batch;
    }

    /// Start over, on a target with this many device pixels to a unit.
    fn clear(self: *TestCanvas, pixels_per_unit: f32) void {
        self.batch().vertex_count = 0;
        self.batch().drawn_count = 0;
        self.gl.device_scale = @splat(pixels_per_unit);
    }

    /// Two triangles, a unit wide, that begin at `x`.
    fn drawSquare(self: *TestCanvas, x: f32) void {
        self.gl.begin(.quads);
        self.gl.vertex2f(x, 0.0);
        self.gl.vertex2f(x + 1.0, 0.0);
        self.gl.vertex2f(x + 1.0, 1.0);
        self.gl.vertex2f(x, 1.0);
        self.gl.end();
    }
};

/// How many times a GPU draws each pixel of a small target, given the batch's triangles. It works out their corners in
/// 32-bit numbers, so each is a little off; it rounds them to 1/256 of a pixel; and a pixel whose center is on the edge
/// between two triangles belongs to one of them only (the top-left rule).
const PixelCounts = struct {
    const size: usize = 64;
    /// How far a corner may be off, in device pixels: four last digits, 4,000 pixels from the target's edge.
    const last_digits: f32 = 0.001;

    times: [size][size]u32 = @splat(@splat(0)),

    fn init(canvas: *TestCanvas) PixelCounts {
        var counts: PixelCounts = .{};
        const vertices: []const gpu_iface.Vertex2D = canvas.batch().vertices[0..canvas.batch().vertex_count];
        var prng: DefaultPrng = .init(1);
        const random: Random = prng.random();
        var first: usize = 0;
        while (first < vertices.len) : (first += 3) {
            var corners: [3][2]i64 = undefined;
            for (&corners, vertices[first..][0..3]) |*corner, vertex| {
                const noise: Vec2 = .{ random.float(f32) - 0.5, random.float(f32) - 0.5 };
                const exact: Vec2 = @as(Vec2, vertex.pos) * @as(Vec2, canvas.gl.device_scale);
                const place: Vec2 = @round((exact + noise * splat2(2 * last_digits)) * splat2(256));
                corner.* = .{ @trunc(place[0]), @trunc(place[1]) };
            }
            counts.add(corners);
        }
        return counts;
    }

    /// Which side of the line from `a` to `b` the point `p` is on: positive to the right of it, as y goes down.
    fn side(a: [2]i64, b: [2]i64, p: [2]i64) i64 {
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    }

    fn add(self: *PixelCounts, corners: [3][2]i64) void {
        const turn: i64 = side(corners[0], corners[1], corners[2]);
        if (turn == 0) {
            return;
        }
        const around: [3][2]i64 = if (turn > 0) corners else .{ corners[0], corners[2], corners[1] };
        for (&self.times, 0..) |*row, y| {
            for (row, 0..) |*times, x| {
                const center: [2]i64 = .{ @intCast(x * 256 + 128), @intCast(y * 256 + 128) };
                var inside: bool = true;
                for (around, [_][2]i64{ around[1], around[2], around[0] }) |a, b| {
                    const top_or_left: bool = b[1] < a[1] or (b[1] == a[1] and b[0] > a[0]);
                    const from_edge: i64 = side(a, b, center);
                    inside = inside and (from_edge > 0 or (from_edge == 0 and top_or_left));
                }
                times.* += @intFromBool(inside);
            }
        }
    }

    /// How many pixels are drawn at least `least` times.
    fn drawn(self: *const PixelCounts, least: u32) u32 {
        var pixels: u32 = 0;
        for (self.times) |row| {
            for (row) |times| {
                pixels += @intFromBool(times >= least);
            }
        }
        return pixels;
    }

    /// Whether what is drawn keeps a pixel apart from the corner of the target. An outline with a hole does not.
    fn encloses(self: *const PixelCounts, x: usize, y: usize) bool {
        var reached: [size][size]bool = @splat(@splat(false));
        reached[0][0] = true;
        var spreading: bool = true;
        while (spreading) {
            spreading = false;
            for (0..size) |j| {
                for (0..size) |i| {
                    const beside: bool = (i > 0 and reached[j][i - 1]) or (i + 1 < size and reached[j][i + 1]) or
                        (j > 0 and reached[j - 1][i]) or (j + 1 < size and reached[j + 1][i]);
                    if (beside and !reached[j][i] and self.times[j][i] == 0) {
                        reached[j][i] = true;
                        spreading = true;
                    }
                }
            }
        }
        return !reached[y][x];
    }
};

test "a rectangle of lines covers its border, each pixel once, corners included" {
    const t: type = std_for_tests.testing;
    const canvas: *TestCanvas = try t.allocator.create(TestCanvas);
    defer t.allocator.destroy(canvas);
    canvas.init();
    canvas.clear(1.0);
    shapes2d.drawRectangleLines(&canvas.gl, 5, 7, 12, 9, .{ .r = 255, .g = 0, .b = 0, .a = 255 });
    const counts: PixelCounts = .init(canvas);
    for (counts.times, 0..) |row, y| {
        for (row, 0..) |times, x| {
            const within: bool = x >= 5 and x < 17 and y >= 7 and y < 16;
            const on_border: bool = within and (x == 5 or x == 16 or y == 7 or y == 15);
            try t.expectEqual(@as(u32, @intFromBool(on_border)), times);
        }
    }
}

test "round outlines of lines have no hole, at any density of the screen, and draw a pixel twice only at a turn" {
    const t: type = std_for_tests.testing;
    // An outline turns four times from mostly sideways to mostly up or down, or back. There the path may leave a pixel
    // and cut through it again. OpenGL counts that one twice too.
    const turns: u32 = 4;
    const canvas: *TestCanvas = try t.allocator.create(TestCanvas);
    defer t.allocator.destroy(canvas);
    canvas.init();
    const color: Color = .{ .r = 255, .g = 255, .b = 255, .a = 128 };
    for ([_]f32{ 1.0, 2.0, 3.0 }) |pixels_per_unit| {
        const middle: f32 = 32.0 / pixels_per_unit;
        for (0..6) |k| {
            // The middle moves by a fraction of a pixel and the radius grows, so the joints fall everywhere on pixels.
            const radius: f32 = (6.0 + 4.6 * _f32(k)) / pixels_per_unit;
            const center: Vec2 = .{ middle + 0.13 * _f32(k), middle - 0.17 * _f32(k) };
            canvas.clear(pixels_per_unit);
            shapes2d.drawCircleLinesV(&canvas.gl, center, radius, color);
            const circle: PixelCounts = .init(canvas);
            try t.expect(circle.drawn(2) <= turns);
            try t.expect(circle.encloses(32, 32));

            canvas.clear(pixels_per_unit);
            shapes2d.drawEllipseLinesV(&canvas.gl, center, radius, radius * 0.6, color);
            const ellipse: PixelCounts = .init(canvas);
            try t.expect(ellipse.drawn(2) <= turns);
            try t.expect(ellipse.encloses(32, 32));
        }
    }
}

test "a line at whole numbers lights the row and the column that they name, drawn either way" {
    const t: type = std_for_tests.testing;
    const canvas: *TestCanvas = try t.allocator.create(TestCanvas);
    defer t.allocator.destroy(canvas);
    canvas.init();
    const color: Color = .{ .r = 255, .g = 255, .b = 255, .a = 255 };
    for ([_][2]i32{ .{ 10, 30 }, .{ 30, 10 } }) |ends| {
        canvas.clear(1.0);
        shapes2d.drawLine(&canvas.gl, ends[0], 20, ends[1], 20, color);
        shapes2d.drawLine(&canvas.gl, 40, ends[0], 40, ends[1], color);
        const counts: PixelCounts = .init(canvas);
        try t.expectEqual(@as(u32, 40), counts.drawn(1));
        for (10..30) |i| {
            try t.expectEqual(@as(u32, 1), counts.times[20][i]);
            try t.expectEqual(@as(u32, 1), counts.times[i][40]);
        }
    }

    // On a page drawn at 0.4 of its size a line has no hole. On a screen of three pixels to a unit it is three wide.
    canvas.clear(0.4);
    shapes2d.drawLine(&canvas.gl, 10, 30, 110, 30, color);
    try t.expectEqual(@as(u32, 40), PixelCounts.init(canvas).drawn(1));
    canvas.clear(3.0);
    shapes2d.drawLine(&canvas.gl, 2, 5, 12, 5, color);
    try t.expectEqual(@as(u32, 3 * 30), PixelCounts.init(canvas).drawn(1));

    // A line of no length lights nothing.
    canvas.clear(1.0);
    shapes2d.drawLine(&canvas.gl, 10, 20, 10, 20, color);
    try t.expectEqual(@as(u32, 0), canvas.batch().vertex_count);
}

test "a point lights the pixel that it lies in" {
    const t: type = std_for_tests.testing;
    const canvas: *TestCanvas = try t.allocator.create(TestCanvas);
    defer t.allocator.destroy(canvas);
    canvas.init();
    canvas.clear(1.0);
    canvas.gl.begin(.points);
    canvas.gl.vertex2f(10.0, 20.0);
    canvas.gl.vertex2f(12.5, 20.5);
    canvas.gl.vertex2f(14.9, 20.9);
    canvas.gl.end();
    const counts: PixelCounts = .init(canvas);
    try t.expectEqual(@as(u32, 3), counts.drawn(1));
    for ([_]usize{ 10, 12, 14 }) |x| {
        try t.expectEqual(@as(u32, 1), counts.times[20][x]);
    }
}

test "lines and points are drawn with the white texture, whatever was drawn before them" {
    const t: type = std_for_tests.testing;
    const canvas: *TestCanvas = try t.allocator.create(TestCanvas);
    defer t.allocator.destroy(canvas);
    canvas.init();
    const glyphs: BindGroupHandle = @fromBackingInt(2);
    for ([_]raster.DrawMode{ .points, .lines }) |mode| {
        canvas.batch().bindTextureGroup(glyphs);
        canvas.gl.begin(mode);
        canvas.gl.vertex2f(1.0, 2.0);
        canvas.gl.vertex2f(9.0, 2.0);
        canvas.gl.end();
        try t.expect(canvas.batch().waitingCount() > 0);
        try t.expectEqual(TestCanvas.white, canvas.batch().current_texture_bind_group);
    }
    // A shape that may be textured keeps the texture that it was given.
    canvas.batch().bindTextureGroup(glyphs);
    canvas.drawSquare(0.0);
    try t.expectEqual(glyphs, canvas.batch().current_texture_bind_group);
}

test "a texture that nothing is drawn with makes no draw call" {
    const t: type = std_for_tests.testing;
    const canvas: *TestCanvas = try t.allocator.create(TestCanvas);
    defer t.allocator.destroy(canvas);
    canvas.init();
    canvas.clear(1.0);
    const batch: *gpu_iface.ShapesBatch = canvas.batch();

    // Pictures out of one atlas, as an interface draws them: each puts the white texture back.
    canvas.drawSquare(0.0);
    for ([_]f32{ 1.0, 2.0, 3.0 }) |x| {
        canvas.gl.setTexture(TestCanvas.atlas_id);
        canvas.drawSquare(x);
        canvas.gl.setTexture(0);
    }
    // The white square has its draw call, and the three pictures wait for one of their own.
    try t.expectEqual(@as(u32, 6), batch.drawn_count);
    try t.expectEqual(@as(u32, 18), batch.waitingCount());
    try t.expectEqual(TestCanvas.atlas, batch.current_texture_bind_group);
    canvas.drawSquare(4.0);
    try t.expectEqual(@as(u32, 24), batch.drawn_count);
    try t.expectEqual(TestCanvas.white, batch.current_texture_bind_group);

    // A change in the middle of an open shape leaves the vertices before it what they were given.
    canvas.gl.begin(.triangles);
    canvas.gl.vertex2f(5.0, 0.0);
    canvas.gl.vertex2f(6.0, 0.0);
    canvas.gl.vertex2f(5.0, 1.0);
    canvas.gl.setTexture(TestCanvas.atlas_id);
    try t.expectEqual(@as(u32, 9), batch.waitingCount());
    try t.expectEqual(TestCanvas.white, batch.current_texture_bind_group);
    canvas.gl.end();
}

test "the vertices of a pass are sent once, when it ends, and none is lost when the staging is full" {
    const t: type = std_for_tests.testing;
    const canvas: *TestCanvas = try t.allocator.create(TestCanvas);
    defer t.allocator.destroy(canvas);
    canvas.init();
    canvas.clear(1.0);
    const batch: *gpu_iface.ShapesBatch = canvas.batch();

    canvas.drawSquare(0.0);
    canvas.gl.setTexture(TestCanvas.atlas_id);
    canvas.drawSquare(1.0);
    canvas.gl.flushBeforeMaterialSwap();
    try t.expectEqual(@as(u32, 0), batch.vbo_vertex_base); // drawn, and not sent
    canvas.drawSquare(2.0);
    Backend.endRenderPass(&canvas.pass);
    // The third square had no draw call: it waits for the next pass, and goes behind the first two.
    try t.expectEqual(@as(u32, 12), batch.vbo_vertex_base);
    try t.expectEqual(@as(u32, 6), batch.vertex_count);
    try t.expectEqual(@as(u32, 0), batch.drawn_count);
    try t.expectEqual([2]f32{ 2.0, 0.0 }, batch.vertices[0].pos);

    const square_count: u32 = 2 * gpu_iface.max_batch_vertices / 6;
    for (0..square_count) |_| {
        canvas.drawSquare(3.0);
    }
    canvas.gl.flushBeforeMaterialSwap();
    try t.expectEqual(12 + 6 + 6 * square_count, batch.vbo_vertex_base + batch.vertex_count);
    try t.expect(batch.vbo_vertex_base > gpu_iface.max_batch_vertices);
}

// ----------------------------------------------------------------------------
// Scissor clamp (pure, unit-tested) - see WgpuGl.scissor for usage.

test "clampScissorRect: in-bounds rect keeps its size" {
    const sc: ScissorRect = clampScissorRect(100, 100, 400, 200, 1080, 2000);
    try std_for_tests.testing.expectEqual(@as(i32, 100), sc.x);
    try std_for_tests.testing.expectEqual(@as(i32, 400), sc.w);
}

test "clampScissorRect: off-screen-left preserves the right edge" {
    // x=-500, w=884 in a 1080-wide target: right edge intended at 384.
    // The bug left width=884 (right edge 884); the fix gives width=384.
    const sc: ScissorRect = clampScissorRect(-500, 100, 884, 200, 1080, 2000);
    try std_for_tests.testing.expectEqual(@as(i32, 0), sc.x);
    try std_for_tests.testing.expectEqual(@as(i32, 384), sc.w);
}

test "clampScissorRect: off-screen-right clamps width to framebuffer" {
    const sc: ScissorRect = clampScissorRect(900, 100, 884, 200, 1080, 2000);
    try std_for_tests.testing.expectEqual(@as(i32, 900), sc.x);
    try std_for_tests.testing.expectEqual(@as(i32, 180), sc.w);
}

test "clampScissorRect: fully off-screen left yields zero width" {
    const sc: ScissorRect = clampScissorRect(-2000, 100, 884, 200, 1080, 2000);
    try std_for_tests.testing.expectEqual(@as(i32, 0), sc.x);
    try std_for_tests.testing.expectEqual(@as(i32, 0), sc.w);
}

test "clampScissorRect: y un-flip with top clamp preserves bottom edge" {
    // y=500,h=200,rh=600 => top_y = 600-700 = -100 (clamped to 0); the bottom
    // edge top_y+h = 100 is preserved, so height = 100.
    const sc: ScissorRect = clampScissorRect(0, 500, 100, 200, 1080, 600);
    try std_for_tests.testing.expectEqual(@as(i32, 0), sc.y);
    try std_for_tests.testing.expectEqual(@as(i32, 100), sc.h);
}

test "rotate takes TURNS, like raster's: a quarter turn about Z maps X onto Y" {
    var gl: WgpuGl = undefined;
    gl.modelview = identityMatrix();
    gl.rotate(0.25, 0, 0, 1);
    // A quarter turn about Z sends the X axis to +Y and Y to -X - the very matrix raster's twin
    // test asserts. (Taking radians, this rotated 0.25 rad and the two backends disagreed.)
    try expectApproxEqAbs(@as(f32, 0.0), gl.modelview[0][0], 1e-6);
    try expectApproxEqAbs(@as(f32, 1.0), gl.modelview[0][1], 1e-6);
    try expectApproxEqAbs(@as(f32, -1.0), gl.modelview[1][0], 1e-6);
    try expectApproxEqAbs(@as(f32, 0.0), gl.modelview[1][1], 1e-6);
}
