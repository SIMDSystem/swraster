//! POD render data shared across the per-frame pipeline: triangles, cone buffer,
//! pose snapshots, shadow box.

use crate::clip::VertexVaryings;
use crate::draw::RasterTriangleSetup;
use crate::shadow::ShadowVertex;

#[derive(Clone, Copy)]
pub struct RenderTriangle {
    pub v0: VertexVaryings,
    pub v1: VertexVaryings,
    pub v2: VertexVaryings,
    pub rgb_setup: RasterTriangleSetup,
    /// Texture-table index (-1 = untextured); an index keeps RenderTriangle Send/Sync.
    pub texture_id: i32,
    pub debug_unlit_red: bool,
}

/// One shadow-map triangle, already divided through to shadow-map pixels.
#[derive(Clone, Copy)]
pub struct ShadowTriangle {
    pub v0: ShadowVertex,
    pub v1: ShadowVertex,
    pub v2: ShadowVertex,
    /// -1 = solid, 0..7 = 4x4 50% mask.
    pub screendoor_mask: i32,
}

/// Triangles written once by one T&L worker and read in place by raster.
/// Cache-line aligned: every push writes the vector lengths, which neighbours
/// must not share.
#[derive(Default)]
#[repr(align(64))]
pub struct TrianglePool {
    pub rgb: Vec<RenderTriangle>,
    pub shadow: Vec<ShadowTriangle>,
}

/// What the bins, sorts and merges move instead of the triangle: sort key plus
/// (worker, index) into that worker's TrianglePool.
#[derive(Clone, Copy)]
pub struct TriRef {
    pub sort_z: f32,
    id: u32,
}
impl TriRef {
    const INDEX_BITS: u32 = 22;
    #[inline]
    pub fn new(sort_z: f32, worker: usize, index: usize) -> TriRef {
        TriRef { sort_z, id: ((worker as u32) << Self::INDEX_BITS) | index as u32 }
    }
    #[inline]
    pub fn worker(self) -> usize {
        (self.id >> Self::INDEX_BITS) as usize
    }
    #[inline]
    pub fn index(self) -> usize {
        (self.id & ((1 << Self::INDEX_BITS) - 1)) as usize
    }
}

#[derive(Clone, Copy, Default)]
pub struct LuminaireConeTri {
    pub v0: VertexVaryings,
    pub v1: VertexVaryings,
    pub v2: VertexVaryings,
}

#[derive(Default)]
pub struct LuminaireConeBuffer {
    pub tris: Vec<LuminaireConeTri>,
    pub valid: bool,
}

#[derive(Clone, Copy, Default)]
pub struct ShadowBoxBuffer {
    pub vertices: [ShadowVertex; 8],
    pub visible: [bool; 8],
}

#[derive(Clone, Copy, Default)]
pub struct InstancePose {
    pub tx: f32,
    pub ty: f32,
    pub tz: f32,
    pub qx: f32,
    pub qy: f32,
    pub qz: f32,
    pub qw: f32,
}

#[derive(Default, Clone)]
pub struct PoseSnapshot {
    pub poses: Vec<InstancePose>,
    pub sim_time: f32,
    pub sequence: u64,
}

#[derive(Clone, Copy)]
pub struct InstanceDepth {
    pub depth: f32,
    pub index: usize,
}
