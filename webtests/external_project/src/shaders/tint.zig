//! What a shader of this project shares with others: `trivial_fs.zig` imports it by its path. The build compiles the
//! shader again when this file changes (`ShaderPipeline.addModuleRoot`).

/// How blue the picture is at its brightest.
pub const most_blue: f32 = 0.5;
