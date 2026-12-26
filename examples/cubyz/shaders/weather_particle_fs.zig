//! examples/cubyz/shaders/weather_particle_fs.zig - procedural alpine weather particle fragment shader.
//!
//! Renders four sharp procedural shapes with zero texture fetches:
//!   0 = rain streak (soft motion-blurred core + bright specular spine)
//!   1 = alpine snowflake (soft 6-fold crystalline star silhouette)
//!   2 = drifting alpine leaf (tapered organic leaf silhouette + central vein)
//!   3 = forest sunbeam mote (soft glowing bokeh orb)

const zm = @import("zm");
const clamp01 = zm.clamp01;
const exp = zm.exp;
const sqrt = zm.sqrt;
const vec4 = zm.vec4;
const shader_io = @import("weather_particle_fs_io.zig");
const shader_externs = @import("weather_particle_fs_externs");

pub const Io = shader_externs.IoT(void);
pub const Out = shader_externs.Out;

comptime {
    _ = shader_io;
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) f32 {
    const span: f32 = edge1 - edge0;
    const denom: f32 = if (@abs(span) < 1.0e-5) (if (span < 0.0) -1.0e-5 else 1.0e-5) else span;
    const t: f32 = clamp01((x - edge0) / denom);
    return t * t * (3.0 - 2.0 * t);
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const u: f32 = io_in.uv_kind_seed[0];
    const v: f32 = io_in.uv_kind_seed[1];
    const kind_f: f32 = io_in.uv_kind_seed[2];

    var col_r: f32 = io_in.color_alpha[0];
    var col_g: f32 = io_in.color_alpha[1];
    var col_b: f32 = io_in.color_alpha[2];
    const base_a: f32 = io_in.color_alpha[3];

    var shape_a: f32 = 0.0;
    if (kind_f < 0.5) {
        // 0: Rain streak - crisp central spine + soft lengthwise motion-blur taper.
        const across: f32 = exp(-u * u * 5.2);
        const along: f32 = smoothstep(1.0, 0.22, @abs(v));
        const spine: f32 = 1.0 + 0.35 * exp(-u * u * 16.0);
        col_r *= spine;
        col_g *= spine;
        col_b *= spine;
        shape_a = across * along;
    } else if (kind_f < 1.5) {
        // 1: Alpine snowflake - soft glowing core + gentle 6-fold crystal lobes using pure polynomial symmetry.
        const r2: f32 = u * u + v * v;
        const r: f32 = sqrt(r2);
        const inv_r: f32 = 1.0 / @max(r, 1.0e-4);
        const cx: f32 = u * inv_r;
        // cos(6 * theta) = 32*c^6 - 48*c^4 + 18*c^2 - 1 (exact 6-fold snowflake symmetry, zero trig!).
        const c2: f32 = cx * cx;
        const c4: f32 = c2 * c2;
        const c6: f32 = c4 * c2;
        const cos6: f32 = 32.0 * c6 - 48.0 * c4 + 18.0 * c2 - 1.0;
        const crystal_r: f32 = r * (1.0 - 0.14 * cos6);
        const core: f32 = smoothstep(0.96, 0.18, crystal_r);
        const halo: f32 = exp(-r2 * 3.8) * 0.45;
        shape_a = clamp01(core * 0.85 + halo);
    } else if (kind_f < 2.5) {
        // 2: Organic tapered alpine leaf silhouette (`|v| <= (1 - u^2) * 0.88`) + subtle midrib vein.
        const u_sq: f32 = u * u;
        const env: f32 = @max(1.0 - u_sq, 0.0) * 0.88;
        const leaf_edge: f32 = smoothstep(env + 0.10, env - 0.12, @abs(v)) * smoothstep(1.0, 0.82, @abs(u));
        const vein: f32 = 1.0 - 0.18 * exp(-v * v * 48.0);
        col_r *= vein;
        col_g *= vein;
        col_b *= vein;
        shape_a = leaf_edge;
    } else if (kind_f < 3.5) {
        // 3: Soft circular golden/silver forest sunbeam mote.
        const r2: f32 = u * u + v * v;
        shape_a = exp(-r2 * 4.8) * smoothstep(1.0, 0.25, r2);
    } else if (kind_f < 4.5) {
        // 4: Dusk/night bioluminescent firefly - bright pinpoint lantern core + warm chartreuse-gold halo.
        const r2: f32 = u * u + v * v;
        const core: f32 = exp(-r2 * 16.0);
        const halo: f32 = exp(-r2 * 3.4) * 0.42;
        const boost: f32 = 1.0 + core * 1.15;
        col_r *= boost;
        col_g *= boost;
        col_b *= boost;
        shape_a = clamp01((core * 0.92 + halo) * smoothstep(1.0, 0.35, r2));
    } else {
        // 5: Rising campfire ember spark - hot glowing stretched spark core + soft orange aura.
        const e2: f32 = u * u * 7.5 + v * v * 3.8;
        const core: f32 = exp(-e2 * 2.2);
        const halo: f32 = exp(-e2 * 0.65) * 0.40;
        const boost: f32 = 1.0 + core * 0.90;
        col_r *= boost;
        col_g *= boost;
        col_b *= boost;
        shape_a = clamp01((core + halo) * smoothstep(1.0, 0.25, u * u + v * v));
    }

    const alpha: f32 = clamp01(base_a * shape_a);
    out.out_color = vec4(col_r, col_g, col_b, alpha);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
