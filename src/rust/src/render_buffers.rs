//! POD render data shared across the per-frame pipeline: triangles, cone buffer,
//! pose snapshots, shadow box.

use crate::clip::VertexVaryings;
use crate::draw::RasterTriangleSetup;
use crate::geometry::TriangleIndices;
use crate::linalg::{Mat4, Vec3};
use crate::shadow::ShadowVertex;

/// Elements past the end that `grow` keeps writable, so SIMD can store whole vectors.
pub const VECTOR_SLACK: usize = 8;

/// Room for `more` elements after the end of `v`, plus the slack. The caller fills
/// them through the returned pointer and then sets the length.
#[inline]
pub fn grow<T>(v: &mut Vec<T>, more: usize) -> *mut T {
    v.reserve(more + VECTOR_SLACK);
    v.spare_capacity_mut().as_mut_ptr().cast()
}

/// One triangle ready for rasterization. The indices point into the pool's `vertices`.
#[derive(Clone, Copy)]
pub struct RenderTriangle {
    pub setup: RasterTriangleSetup,
    pub indices: TriangleIndices,
    /// Texture-table index (-1 = untextured); an index keeps RenderTriangle Send/Sync.
    pub texture_id: i32,
    pub debug_unlit_red: bool,
}

/// One shadow-map triangle; the indices point into the pool's `shadow_vertices`.
#[derive(Clone, Copy)]
pub struct ShadowTriangle {
    pub indices: TriangleIndices,
    /// -1 = solid, 0..7 = 4x4 50% mask.
    pub screendoor_mask: i32,
}

/// Everything one T&L worker emits in a frame, read in place by raster: each vertex
/// and each triangle is written once. Cache-line aligned: every push writes the
/// vector lengths, which neighbours must not share.
#[derive(Default)]
#[repr(align(64))]
pub struct TrianglePool {
    pub vertices: Vec<VertexVaryings>,
    /// In shadow-map pixels.
    pub shadow_vertices: Vec<ShadowVertex>,
    pub rgb: Vec<RenderTriangle>,
    pub shadow: Vec<ShadowTriangle>,
}
impl TrianglePool {
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.shadow_vertices.clear();
        self.rgb.clear();
        self.shadow.clear();
    }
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

/// Pre-T&L'd spotlight cone fan. Empty when the spotlight is off.
#[derive(Default)]
pub struct LuminaireConeBuffer {
    pub vertices: Vec<VertexVaryings>,
    pub tris: Vec<RenderTriangle>,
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

/// What T&L reads of the frame: camera, light and target size.
#[derive(Clone, Copy, Default)]
pub struct TlParams {
    pub view: Mat4,
    pub projection: Mat4,
    pub shadow_matrix: Mat4,
    pub shadow_view: Mat4,
    pub light_dir: Vec3,
    pub light_pos: Vec3,
    pub spot_dir: Vec3,
    pub use_spotlight: bool,
    pub spot_inner_cos: f32,
    pub spot_outer_cos: f32,
    pub shadow_near: f32,
    pub shadow_far: f32,
    pub camera_aspect: f32,
    pub camera_tan_half_fov_y: f32,
    pub camera_far: f32,
    pub screen_width: i32,
    pub screen_height: i32,
}
