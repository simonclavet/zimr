//! life_twins - the kernels of both worlds as one module, for a test that lays what a graphics card writes beside what
//! the processor does (`tools/vk_host_test.zig`). The two share their rules, and a file belongs to one module only.
pub const life_kernels = @import("life_kernels.zig");
pub const life_kernels_3d = @import("life_kernels_3d.zig");
pub const life_rules = @import("life_rules.zig");
pub const life_settings_3d = @import("life_settings_3d.zig");
