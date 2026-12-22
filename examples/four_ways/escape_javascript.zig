//! examples/four_ways/escape_javascript.zig - `escape.zig`'s function as a c2js program, so that the readme can show
//! what it becomes in JavaScript, beside its WGSL (`tools/docfmt.zig`, the `made-js` marker). No page runs it.
const escape = @import("escape.zig").escape;

export fn escape_point(cx: f32, cy: f32, max: u32) u32 {
    return escape(cx, cy, max);
}
