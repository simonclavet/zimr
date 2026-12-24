//! examples/cubyz/shaders/block_size.zig - how large a block is, for the shaders.
//!
//! Chunks and their faces are counted in blocks; the eye, the fires, the sun's shadow map and everything that moves are
//! in metres. `voxel.zig` says how many blocks lie on a metre, but no shader can import it, so the number stands here
//! once more; a test in `cubyz.zig` holds the two together.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const vec3 = zm.vec3;

/// How many blocks lie side by side along a metre.
pub const blocks_per_m: f32 = 3.0;

/// Where a place in a chunk is, in metres from the floating origin.
///
/// `chunk_row` is the chunk's row of the GPU's table (`WorldRenderer.rebuildAndUploadChunkDescriptors`): the lowest
/// corner in whole blocks, and in w how many blocks its voxels are wide. `place` is in voxels from that corner. The sum
/// is a whole number of blocks at every corner of a voxel, which an f32 holds exactly, so the faces of neighboring
/// chunks meet in the very same points.
pub fn placeInMeters(chunk_row: Vec, place: Vec3) Vec3 {
    return vec3(
        (chunk_row[0] + place[0] * chunk_row[3]) / blocks_per_m,
        (chunk_row[1] + place[1] * chunk_row[3]) / blocks_per_m,
        (chunk_row[2] + place[2] * chunk_row[3]) / blocks_per_m,
    );
}
