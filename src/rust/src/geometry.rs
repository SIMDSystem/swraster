//! Vertex/face types, Utah teapot control points, and the primitive generators.

use crate::linalg::{Vec3, Vec4};
use std::collections::HashMap;
use std::f32::consts::PI;

#[derive(Clone, Copy, Debug)]
pub struct Vertex3D {
    pub position: Vec4,
    pub normal: Vec3,
    pub u: f32,
    pub v: f32,
}

impl Default for Vertex3D {
    fn default() -> Self {
        Self {
            position: Vec4::new(0.0, 0.0, 0.0, 1.0),
            normal: Vec3::zero(),
            u: 0.0,
            v: 0.0,
        }
    }
}

impl Vertex3D {
    #[inline]
    pub fn at(x: f32, y: f32, z: f32) -> Vertex3D {
        Vertex3D { position: Vec4::new(x, y, z, 1.0), ..Default::default() }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Face {
    pub v0: i32,
    pub v1: i32,
    pub v2: i32,
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

pub type RenderVertexList = Vec<Vertex3D>;
pub type FaceList = Vec<Face>;

#[inline]
fn face(v0: i32, v1: i32, v2: i32, r: f32, g: f32, b: f32, a: f32) -> Face {
    Face { v0, v1, v2, r, g, b, a }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct TriangleIndices {
    pub v: [u32; 3],
}

/// One float per vertex each.
#[derive(Clone, Copy)]
pub enum Stream { Px, Py, Pz, Nx, Ny, Nz, R, G, B, A, U, V }
const STREAM_COUNT: usize = Stream::V as usize + 1;

/// A mesh as the T&L workers read it: one stream per attribute, padded so SIMD loads
/// never run off the end. Face colours live on the vertices.
pub struct Mesh {
    /// STREAM_COUNT runs of `stride`.
    streams: Vec<f32>,
    pub triangles: Vec<TriangleIndices>,
    pub vertex_count: usize,
    pub stride: usize,
    pub bound_radius: f32,
    pub opaque: bool,
}
impl Mesh {
    #[inline(always)]
    pub fn stream(&self, s: Stream) -> *const f32 {
        self.streams[s as usize * self.stride..].as_ptr()
    }
}

pub fn build_mesh((vertices, faces): (RenderVertexList, FaceList)) -> Mesh {
    // Keep only vertices a face uses, split where faces of different colour share one.
    let mut index_of = HashMap::new();
    let mut used: Vec<(&Vertex3D, &Face)> = Vec::new();
    let mut triangles = Vec::with_capacity(faces.len());
    for face in &faces {
        let color = [face.r, face.g, face.b, face.a].map(f32::to_bits);
        let v = [face.v0, face.v1, face.v2].map(|corner| {
            *index_of.entry((corner, color)).or_insert_with(|| {
                used.push((&vertices[corner as usize], face));
                used.len() as u32 - 1
            })
        });
        triangles.push(TriangleIndices { v });
    }
    let vertex_count = used.len();
    let stride = vertex_count.next_multiple_of(8);
    let mut streams = vec![0.0; stride * STREAM_COUNT];
    for (i, (v, f)) in used.iter().enumerate() {
        let (p, n) = (v.position, v.normal);
        let attributes: [f32; STREAM_COUNT] = [p.x, p.y, p.z, n.x, n.y, n.z, f.r, f.g, f.b, f.a, v.u, v.v];
        for (k, a) in attributes.into_iter().enumerate() {
            streams[k * stride + i] = a;
        }
    }
    Mesh {
        streams,
        triangles,
        vertex_count,
        stride,
        bound_radius: vertices.iter().map(|v| v.position.head3().norm()).fold(0.0, f32::max),
        opaque: faces.iter().all(|f| f.a >= 0.995),
    }
}

// Utah Teapot Bezier patch control points (32 patches, 4x4 control points each).
#[rustfmt::skip]
pub const TEAPOT_DATA: [[[[f32; 3]; 4]; 4]; 32] = [
    [[[1.4,2.25,0.0],[1.3375,2.38125,0.0],[1.4375,2.38125,0.0],[1.5,2.25,0.0]],[[1.4,2.25,0.784],[1.3375,2.38125,0.749],[1.4375,2.38125,0.805],[1.5,2.25,0.84]],[[0.784,2.25,1.4],[0.749,2.38125,1.3375],[0.805,2.38125,1.4375],[0.84,2.25,1.5]],[[0.0,2.25,1.4],[0.0,2.38125,1.3375],[0.0,2.38125,1.4375],[0.0,2.25,1.5]]],
    [[[0.0,2.25,1.4],[0.0,2.38125,1.3375],[0.0,2.38125,1.4375],[0.0,2.25,1.5]],[[-0.784,2.25,1.4],[-0.749,2.38125,1.3375],[-0.805,2.38125,1.4375],[-0.84,2.25,1.5]],[[-1.4,2.25,0.784],[-1.3375,2.38125,0.749],[-1.4375,2.38125,0.805],[-1.5,2.25,0.84]],[[-1.4,2.25,0.0],[-1.3375,2.38125,0.0],[-1.4375,2.38125,0.0],[-1.5,2.25,0.0]]],
    [[[-1.4,2.25,0.0],[-1.3375,2.38125,0.0],[-1.4375,2.38125,0.0],[-1.5,2.25,0.0]],[[-1.4,2.25,-0.784],[-1.3375,2.38125,-0.749],[-1.4375,2.38125,-0.805],[-1.5,2.25,-0.84]],[[-0.784,2.25,-1.4],[-0.749,2.38125,-1.3375],[-0.805,2.38125,-1.4375],[-0.84,2.25,-1.5]],[[0.0,2.25,-1.4],[0.0,2.38125,-1.3375],[0.0,2.38125,-1.4375],[0.0,2.25,-1.5]]],
    [[[0.0,2.25,-1.4],[0.0,2.38125,-1.3375],[0.0,2.38125,-1.4375],[0.0,2.25,-1.5]],[[0.784,2.25,-1.4],[0.749,2.38125,-1.3375],[0.805,2.38125,-1.4375],[0.84,2.25,-1.5]],[[1.4,2.25,-0.784],[1.3375,2.38125,-0.749],[1.4375,2.38125,-0.805],[1.5,2.25,-0.84]],[[1.4,2.25,0.0],[1.3375,2.38125,0.0],[1.4375,2.38125,0.0],[1.5,2.25,0.0]]],
    [[[1.5,2.25,0.0],[1.75,1.725,0.0],[2.0,1.2,0.0],[2.0,0.75,0.0]],[[1.5,2.25,0.84],[1.75,1.725,0.98],[2.0,1.2,1.12],[2.0,0.75,1.12]],[[0.84,2.25,1.5],[0.98,1.725,1.75],[1.12,1.2,2.0],[1.12,0.75,2.0]],[[0.0,2.25,1.5],[0.0,1.725,1.75],[0.0,1.2,2.0],[0.0,0.75,2.0]]],
    [[[0.0,2.25,1.5],[0.0,1.725,1.75],[0.0,1.2,2.0],[0.0,0.75,2.0]],[[-0.84,2.25,1.5],[-0.98,1.725,1.75],[-1.12,1.2,2.0],[-1.12,0.75,2.0]],[[-1.5,2.25,0.84],[-1.75,1.725,0.98],[-2.0,1.2,1.12],[-2.0,0.75,1.12]],[[-1.5,2.25,0.0],[-1.75,1.725,0.0],[-2.0,1.2,0.0],[-2.0,0.75,0.0]]],
    [[[-1.5,2.25,0.0],[-1.75,1.725,0.0],[-2.0,1.2,0.0],[-2.0,0.75,0.0]],[[-1.5,2.25,-0.84],[-1.75,1.725,-0.98],[-2.0,1.2,-1.12],[-2.0,0.75,-1.12]],[[-0.84,2.25,-1.5],[-0.98,1.725,-1.75],[-1.12,1.2,-2.0],[-1.12,0.75,-2.0]],[[0.0,2.25,-1.5],[0.0,1.725,-1.75],[0.0,1.2,-2.0],[0.0,0.75,-2.0]]],
    [[[0.0,2.25,-1.5],[0.0,1.725,-1.75],[0.0,1.2,-2.0],[0.0,0.75,-2.0]],[[0.84,2.25,-1.5],[0.98,1.725,-1.75],[1.12,1.2,-2.0],[1.12,0.75,-2.0]],[[1.5,2.25,-0.84],[1.75,1.725,-0.98],[2.0,1.2,-1.12],[2.0,0.75,-1.12]],[[1.5,2.25,0.0],[1.75,1.725,0.0],[2.0,1.2,0.0],[2.0,0.75,0.0]]],
    [[[2.0,0.75,0.0],[2.0,0.3,0.0],[1.5,0.075,0.0],[1.5,0.0,0.0]],[[2.0,0.75,1.12],[2.0,0.3,1.12],[1.5,0.075,0.84],[1.5,0.0,0.84]],[[1.12,0.75,2.0],[1.12,0.3,2.0],[0.84,0.075,1.5],[0.84,0.0,1.5]],[[0.0,0.75,2.0],[0.0,0.3,2.0],[0.0,0.075,1.5],[0.0,0.0,1.5]]],
    [[[0.0,0.75,2.0],[0.0,0.3,2.0],[0.0,0.075,1.5],[0.0,0.0,1.5]],[[-1.12,0.75,2.0],[-1.12,0.3,2.0],[-0.84,0.075,1.5],[-0.84,0.0,1.5]],[[-2.0,0.75,1.12],[-2.0,0.3,1.12],[-1.5,0.075,0.84],[-1.5,0.0,0.84]],[[-2.0,0.75,0.0],[-2.0,0.3,0.0],[-1.5,0.075,0.0],[-1.5,0.0,0.0]]],
    [[[-2.0,0.75,0.0],[-2.0,0.3,0.0],[-1.5,0.075,0.0],[-1.5,0.0,0.0]],[[-2.0,0.75,-1.12],[-2.0,0.3,-1.12],[-1.5,0.075,-0.84],[-1.5,0.0,-0.84]],[[-1.12,0.75,-2.0],[-1.12,0.3,-2.0],[-0.84,0.075,-1.5],[-0.84,0.0,-1.5]],[[0.0,0.75,-2.0],[0.0,0.3,-2.0],[0.0,0.075,-1.5],[0.0,0.0,-1.5]]],
    [[[0.0,0.75,-2.0],[0.0,0.3,-2.0],[0.0,0.075,-1.5],[0.0,0.0,-1.5]],[[1.12,0.75,-2.0],[1.12,0.3,-2.0],[0.84,0.075,-1.5],[0.84,0.0,-1.5]],[[2.0,0.75,-1.12],[2.0,0.3,-1.12],[1.5,0.075,-0.84],[1.5,0.0,-0.84]],[[2.0,0.75,0.0],[2.0,0.3,0.0],[1.5,0.075,0.0],[1.5,0.0,0.0]]],
    [[[-1.6,1.875,0.0],[-2.3,1.875,0.0],[-2.7,1.875,0.0],[-2.7,1.65,0.0]],[[-1.6,1.875,0.3],[-2.3,1.875,0.3],[-2.7,1.875,0.3],[-2.7,1.65,0.3]],[[-1.5,2.1,0.3],[-2.5,2.1,0.3],[-3.0,2.1,0.3],[-3.0,1.65,0.3]],[[-1.5,2.1,0.0],[-2.5,2.1,0.0],[-3.0,2.1,0.0],[-3.0,1.65,0.0]]],
    [[[-1.5,2.1,0.0],[-2.5,2.1,0.0],[-3.0,2.1,0.0],[-3.0,1.65,0.0]],[[-1.5,2.1,-0.3],[-2.5,2.1,-0.3],[-3.0,2.1,-0.3],[-3.0,1.65,-0.3]],[[-1.6,1.875,-0.3],[-2.3,1.875,-0.3],[-2.7,1.875,-0.3],[-2.7,1.65,-0.3]],[[-1.6,1.875,0.0],[-2.3,1.875,0.0],[-2.7,1.875,0.0],[-2.7,1.65,0.0]]],
    [[[-2.7,1.65,0.0],[-2.7,1.425,0.0],[-2.5,0.975,0.0],[-2.0,0.75,0.0]],[[-2.7,1.65,0.3],[-2.7,1.425,0.3],[-2.5,0.975,0.3],[-2.0,0.75,0.3]],[[-3.0,1.65,0.3],[-3.0,1.2,0.3],[-2.65,0.7875,0.3],[-1.9,0.45,0.3]],[[-3.0,1.65,0.0],[-3.0,1.2,0.0],[-2.65,0.7875,0.0],[-1.9,0.45,0.0]]],
    [[[-3.0,1.65,0.0],[-3.0,1.2,0.0],[-2.65,0.7875,0.0],[-1.9,0.45,0.0]],[[-3.0,1.65,-0.3],[-3.0,1.2,-0.3],[-2.65,0.7875,-0.3],[-1.9,0.45,-0.3]],[[-2.7,1.65,-0.3],[-2.7,1.425,-0.3],[-2.5,0.975,-0.3],[-2.0,0.75,-0.3]],[[-2.7,1.65,0.0],[-2.7,1.425,0.0],[-2.5,0.975,0.0],[-2.0,0.75,0.0]]],
    [[[1.7,1.275,0.0],[2.6,1.275,0.0],[2.3,1.95,0.0],[2.7,2.25,0.0]],[[1.7,1.275,0.66],[2.6,1.275,0.66],[2.3,1.95,0.25],[2.7,2.25,0.25]],[[1.7,0.45,0.66],[3.1,0.675,0.66],[2.4,1.875,0.25],[3.3,2.25,0.25]],[[1.7,0.45,0.0],[3.1,0.675,0.0],[2.4,1.875,0.0],[3.3,2.25,0.0]]],
    [[[1.7,0.45,0.0],[3.1,0.675,0.0],[2.4,1.875,0.0],[3.3,2.25,0.0]],[[1.7,0.45,-0.66],[3.1,0.675,-0.66],[2.4,1.875,-0.25],[3.3,2.25,-0.25]],[[1.7,1.275,-0.66],[2.6,1.275,-0.66],[2.3,1.95,-0.25],[2.7,2.25,-0.25]],[[1.7,1.275,0.0],[2.6,1.275,0.0],[2.3,1.95,0.0],[2.7,2.25,0.0]]],
    [[[2.7,2.25,0.0],[2.8,2.325,0.0],[2.9,2.325,0.0],[2.8,2.25,0.0]],[[2.7,2.25,0.25],[2.8,2.325,0.25],[2.9,2.325,0.15],[2.8,2.25,0.15]],[[3.3,2.25,0.25],[3.525,2.34375,0.25],[3.45,2.3625,0.15],[3.2,2.25,0.15]],[[3.3,2.25,0.0],[3.525,2.34375,0.0],[3.45,2.3625,0.0],[3.2,2.25,0.0]]],
    [[[3.3,2.25,0.0],[3.525,2.34375,0.0],[3.45,2.3625,0.0],[3.2,2.25,0.0]],[[3.3,2.25,-0.25],[3.525,2.34375,-0.25],[3.45,2.3625,-0.15],[3.2,2.25,-0.15]],[[2.7,2.25,-0.25],[2.8,2.325,-0.25],[2.9,2.325,-0.15],[2.8,2.25,-0.15]],[[2.7,2.25,0.0],[2.8,2.325,0.0],[2.9,2.325,0.0],[2.8,2.25,0.0]]],
    [[[0.01,3.0,0.0],[0.8,3.0,0.0],[0.0,2.7,0.0],[0.2,2.55,0.0]],[[0.0,3.0,0.01],[0.8,3.0,0.45],[0.0,2.7,0.0],[0.2,2.55,0.112]],[[0.01,3.0,0.0],[0.45,3.0,0.8],[0.0,2.7,0.0],[0.112,2.55,0.2]],[[0.0,3.0,0.01],[0.0,3.0,0.8],[0.0,2.7,0.0],[0.0,2.55,0.2]]],
    [[[0.0,3.0,0.01],[0.0,3.0,0.8],[0.0,2.7,0.0],[0.0,2.55,0.2]],[[-0.01,3.0,0.0],[-0.45,3.0,0.8],[0.0,2.7,0.0],[-0.112,2.55,0.2]],[[0.0,3.0,0.01],[-0.8,3.0,0.45],[0.0,2.7,0.0],[-0.2,2.55,0.112]],[[-0.01,3.0,0.0],[-0.8,3.0,0.0],[0.0,2.7,0.0],[-0.2,2.55,0.0]]],
    [[[-0.01,3.0,0.0],[-0.8,3.0,0.0],[0.0,2.7,0.0],[-0.2,2.55,0.0]],[[0.0,3.0,-0.01],[-0.8,3.0,-0.45],[0.0,2.7,0.0],[-0.2,2.55,-0.112]],[[-0.01,3.0,0.0],[-0.45,3.0,-0.8],[0.0,2.7,0.0],[-0.112,2.55,-0.2]],[[0.0,3.0,-0.01],[0.0,3.0,-0.8],[0.0,2.7,0.0],[0.0,2.55,-0.2]]],
    [[[0.0,3.0,-0.01],[0.0,3.0,-0.8],[0.0,2.7,0.0],[0.0,2.55,-0.2]],[[0.01,3.0,0.0],[0.45,3.0,-0.8],[0.0,2.7,0.0],[0.112,2.55,-0.2]],[[0.0,3.0,-0.01],[0.8,3.0,-0.45],[0.0,2.7,0.0],[0.2,2.55,-0.112]],[[0.01,3.0,0.0],[0.8,3.0,0.0],[0.0,2.7,0.0],[0.2,2.55,0.0]]],
    [[[0.2,2.55,0.0],[0.4,2.4,0.0],[1.3,2.4,0.0],[1.3,2.25,0.0]],[[0.2,2.55,0.112],[0.4,2.4,0.224],[1.3,2.4,0.728],[1.3,2.25,0.728]],[[0.112,2.55,0.2],[0.224,2.4,0.4],[0.728,2.4,1.3],[0.728,2.25,1.3]],[[0.0,2.55,0.2],[0.0,2.4,0.4],[0.0,2.4,1.3],[0.0,2.25,1.3]]],
    [[[0.0,2.55,0.2],[0.0,2.4,0.4],[0.0,2.4,1.3],[0.0,2.25,1.3]],[[-0.112,2.55,0.2],[-0.224,2.4,0.4],[-0.728,2.4,1.3],[-0.728,2.25,1.3]],[[-0.2,2.55,0.112],[-0.4,2.4,0.224],[-1.3,2.4,0.728],[-1.3,2.25,0.728]],[[-0.2,2.55,0.0],[-0.4,2.4,0.0],[-1.3,2.4,0.0],[-1.3,2.25,0.0]]],
    [[[-0.2,2.55,0.0],[-0.4,2.4,0.0],[-1.3,2.4,0.0],[-1.3,2.25,0.0]],[[-0.2,2.55,-0.112],[-0.4,2.4,-0.224],[-1.3,2.4,-0.728],[-1.3,2.25,-0.728]],[[-0.112,2.55,-0.2],[-0.224,2.4,-0.4],[-0.728,2.4,-1.3],[-0.728,2.25,-1.3]],[[0.0,2.55,-0.2],[0.0,2.4,-0.4],[0.0,2.4,-1.3],[0.0,2.25,-1.3]]],
    [[[0.0,2.55,-0.2],[0.0,2.4,-0.4],[0.0,2.4,-1.3],[0.0,2.25,-1.3]],[[0.112,2.55,-0.2],[0.224,2.4,-0.4],[0.728,2.4,-1.3],[0.728,2.25,-1.3]],[[0.2,2.55,-0.112],[0.4,2.4,-0.224],[1.3,2.4,-0.728],[1.3,2.25,-0.728]],[[0.2,2.55,0.0],[0.4,2.4,0.0],[1.3,2.4,0.0],[1.3,2.25,0.0]]],
    [[[0.0,0.0,0.0],[0.0,0.0,0.0],[0.0,0.0,0.0],[0.0,0.0,0.0]],[[1.425,0.0,0.0],[1.425,0.0,0.798],[0.798,0.0,1.425],[0.0,0.0,1.425]],[[1.5,0.075,0.0],[1.5,0.075,0.84],[0.84,0.075,1.5],[0.0,0.075,1.5]],[[1.5,0.15,0.0],[1.5,0.15,0.84],[0.84,0.15,1.5],[0.0,0.15,1.5]]],
    [[[0.0,0.0,0.0],[0.0,0.0,0.0],[0.0,0.0,0.0],[0.0,0.0,0.0]],[[0.0,0.0,1.425],[-0.798,0.0,1.425],[-1.425,0.0,0.798],[-1.425,0.0,0.0]],[[0.0,0.075,1.5],[-0.84,0.075,1.5],[-1.5,0.075,0.84],[-1.5,0.075,0.0]],[[0.0,0.15,1.5],[-0.84,0.15,1.5],[-1.5,0.15,0.84],[-1.5,0.15,0.0]]],
    [[[0.0,0.0,0.0],[0.0,0.0,0.0],[0.0,0.0,0.0],[0.0,0.0,0.0]],[[-1.425,0.0,0.0],[-1.425,0.0,-0.798],[-0.798,0.0,-1.425],[0.0,0.0,-1.425]],[[-1.5,0.075,0.0],[-1.5,0.075,-0.84],[-0.84,0.075,-1.5],[0.0,0.075,-1.5]],[[-1.5,0.15,0.0],[-1.5,0.15,-0.84],[-0.84,0.15,-1.5],[0.0,0.15,-1.5]]],
    [[[0.0,0.0,0.0],[0.0,0.0,0.0],[0.0,0.0,0.0],[0.0,0.0,0.0]],[[0.0,0.0,-1.425],[0.798,0.0,-1.425],[1.425,0.0,-0.798],[1.425,0.0,0.0]],[[0.0,0.075,-1.5],[0.84,0.075,-1.5],[1.5,0.075,-0.84],[1.5,0.075,0.0]],[[0.0,0.15,-1.5],[0.84,0.15,-1.5],[1.5,0.15,-0.84],[1.5,0.15,0.0]]],
];

pub fn generate_cube() -> (RenderVertexList, FaceList) {
    let mut vertices = RenderVertexList::new();
    let mut faces = FaceList::new();

    let mk = |verts: &mut RenderVertexList,
              x: f32,
              y: f32,
              z: f32,
              nx: f32,
              ny: f32,
              nz: f32,
              u: f32,
              vv: f32|
     -> i32 {
        let mut vert = Vertex3D::at(x, y, z);
        vert.normal = Vec3::new(nx, ny, nz);
        vert.u = u;
        vert.v = vv;
        verts.push(vert);
        (verts.len() - 1) as i32
    };

    // Front (Z+)
    let f0 = mk(&mut vertices, -1.0, -1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0);
    let f1 = mk(&mut vertices, 1.0, -1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0);
    let f2 = mk(&mut vertices, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0);
    let f3 = mk(&mut vertices, -1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0);
    faces.push(face(f0, f1, f2, 1.0, 0.0, 0.0, 1.0));
    faces.push(face(f0, f2, f3, 1.0, 0.0, 0.0, 1.0));
    // Back (Z-)
    let b0 = mk(&mut vertices, 1.0, -1.0, -1.0, 0.0, 0.0, -1.0, 0.0, 1.0);
    let b1 = mk(&mut vertices, -1.0, -1.0, -1.0, 0.0, 0.0, -1.0, 1.0, 1.0);
    let b2 = mk(&mut vertices, -1.0, 1.0, -1.0, 0.0, 0.0, -1.0, 1.0, 0.0);
    let b3 = mk(&mut vertices, 1.0, 1.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0);
    faces.push(face(b0, b1, b2, 0.0, 1.0, 0.0, 1.0));
    faces.push(face(b0, b2, b3, 0.0, 1.0, 0.0, 1.0));
    // Right (X+)
    let r0 = mk(&mut vertices, 1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    let r1 = mk(&mut vertices, 1.0, -1.0, -1.0, 1.0, 0.0, 0.0, 1.0, 1.0);
    let r2 = mk(&mut vertices, 1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 1.0, 0.0);
    let r3 = mk(&mut vertices, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0);
    faces.push(face(r0, r1, r2, 1.0, 0.0, 1.0, 1.0));
    faces.push(face(r0, r2, r3, 1.0, 0.0, 1.0, 1.0));
    // Left (X-)
    let l0 = mk(&mut vertices, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0);
    let l1 = mk(&mut vertices, -1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 1.0, 1.0);
    let l2 = mk(&mut vertices, -1.0, 1.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.0);
    let l3 = mk(&mut vertices, -1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0);
    faces.push(face(l0, l1, l2, 0.0, 1.0, 1.0, 1.0));
    faces.push(face(l0, l2, l3, 0.0, 1.0, 1.0, 1.0));
    // Top (Y+)
    let t0 = mk(&mut vertices, -1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0);
    let t1 = mk(&mut vertices, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0);
    let t2 = mk(&mut vertices, 1.0, 1.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0);
    let t3 = mk(&mut vertices, -1.0, 1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0);
    faces.push(face(t0, t1, t2, 0.0, 0.0, 1.0, 1.0));
    faces.push(face(t0, t2, t3, 0.0, 0.0, 1.0, 1.0));
    // Bottom (Y-)
    let bt0 = mk(&mut vertices, -1.0, -1.0, -1.0, 0.0, -1.0, 0.0, 0.0, 1.0);
    let bt1 = mk(&mut vertices, 1.0, -1.0, -1.0, 0.0, -1.0, 0.0, 1.0, 1.0);
    let bt2 = mk(&mut vertices, 1.0, -1.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0);
    let bt3 = mk(&mut vertices, -1.0, -1.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0);
    faces.push(face(bt0, bt1, bt2, 1.0, 1.0, 0.0, 1.0));
    faces.push(face(bt0, bt2, bt3, 1.0, 1.0, 0.0, 1.0));

    (vertices, faces)
}

pub fn generate_sphere(radius: f32, slices: i32, stacks: i32) -> (RenderVertexList, FaceList) {
    let mut vertices = RenderVertexList::new();
    let mut faces = FaceList::new();

    for i in 0..=stacks {
        let v = i as f32 / stacks as f32;
        let phi = v * PI;
        for j in 0..=slices {
            let u = j as f32 / slices as f32;
            let theta = u * 2.0 * PI;
            let x = -theta.cos() * phi.sin();
            let y = -phi.cos();
            let z = theta.sin() * phi.sin();
            let mut vert = Vertex3D::at(x * radius, y * radius, z * radius);
            vert.normal = Vec3::new(x, y, z);
            vert.u = u;
            vert.v = v;
            vertices.push(vert);
        }
    }

    for i in 0..stacks {
        for j in 0..slices {
            let first = (i * (slices + 1)) + j;
            let second = first + slices + 1;
            faces.push(face(first, first + 1, second, 1.0, 1.0, 1.0, 1.0));
            faces.push(face(second, first + 1, second + 1, 1.0, 1.0, 1.0, 1.0));
        }
    }

    (vertices, faces)
}

pub fn generate_spotlight_housing(
    radius: f32,
    slices: i32,
    stacks: i32,
    opening_half_angle_deg: f32,
) -> (RenderVertexList, FaceList) {
    let mut vertices = RenderVertexList::new();
    let mut faces = FaceList::new();

    let ring = slices + 1;
    let vcount = (stacks + 1) * ring;
    for block in 0..2 {
        let nsign: f32 = if block == 0 { 1.0 } else { -1.0 };
        for i in 0..=stacks {
            let v = i as f32 / stacks as f32;
            let phi = v * PI;
            for j in 0..=slices {
                let u = j as f32 / slices as f32;
                let theta = u * 2.0 * PI;
                let x = -theta.cos() * phi.sin();
                let y = -phi.cos();
                let z = theta.sin() * phi.sin();
                let mut vert = Vertex3D::at(x * radius, y * radius, z * radius);
                vert.normal = Vec3::new(nsign * x, nsign * y, nsign * z);
                vert.u = u;
                vert.v = v;
                vertices.push(vert);
            }
        }
    }

    let out_r = 0.55;
    let out_g = 0.08;
    let out_b = 0.85;
    let in_r = 1.0;
    let in_g = 1.0;
    let in_b = 1.0;

    let open_cos = (opening_half_angle_deg * PI / 180.0).cos();
    for i in 0..stacks {
        let phi_top = (i + 1) as f32 / stacks as f32 * PI;
        let y_top = -phi_top.cos();
        if y_top > open_cos {
            continue;
        }
        for j in 0..slices {
            let first = (i * ring) + j;
            let second = first + ring;
            faces.push(face(first, first + 1, second, out_r, out_g, out_b, 1.0));
            faces.push(face(second, first + 1, second + 1, out_r, out_g, out_b, 1.0));
            let fi = first + vcount;
            let si = second + vcount;
            faces.push(face(fi, si, fi + 1, in_r, in_g, in_b, 1.0));
            faces.push(face(si, si + 1, fi + 1, in_r, in_g, in_b, 1.0));
        }
    }

    (vertices, faces)
}

pub fn generate_torus(main_radius: f32, tube_radius: f32, slices: i32, stacks: i32) -> (RenderVertexList, FaceList) {
    let mut vertices = RenderVertexList::new();
    let mut faces = FaceList::new();

    for i in 0..=slices {
        let u = i as f32 / slices as f32 * 2.0 * PI;
        let cos_u = u.cos();
        let sin_u = u.sin();
        for j in 0..=stacks {
            let v = (j as f32 / stacks as f32 * 2.0 * PI) + PI;
            let cos_v = v.cos();
            let sin_v = v.sin();
            let r = main_radius + tube_radius * cos_v;
            let x = r * cos_u;
            let z = r * sin_u;
            let y = tube_radius * sin_v;
            let nx = cos_v * cos_u;
            let ny = sin_v;
            let nz = cos_v * sin_u;
            let mut vert = Vertex3D::at(x, y, z);
            vert.normal = Vec3::new(nx, ny, nz);
            vert.u = (i as f32 / slices as f32) * 2.0;
            vert.v = j as f32 / stacks as f32;
            vertices.push(vert);
        }
    }

    for i in 0..slices {
        for j in 0..stacks {
            let first = (i * (stacks + 1)) + j;
            let second = first + stacks + 1;
            faces.push(face(first, first + 1, second, 1.0, 1.0, 1.0, 0.5));
            faces.push(face(second, first + 1, second + 1, 1.0, 1.0, 1.0, 0.5));
        }
    }

    (vertices, faces)
}

fn bezier_curve(p: &[Vec3; 4], t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    let mt = 1.0 - t;
    let mt2 = mt * mt;
    let mt3 = mt2 * mt;
    p[0]
        .scale(mt3)
        .add(p[1].scale(3.0 * mt2 * t))
        .add(p[2].scale(3.0 * mt * t2))
        .add(p[3].scale(t3))
}

fn bezier_patch(patch: &[[Vec3; 4]; 4], u: f32, v: f32) -> Vec3 {
    let mut u_curve: [Vec3; 4] = [Vec3::zero(); 4];
    for i in 0..4 {
        let v_curve = [patch[i][0], patch[i][1], patch[i][2], patch[i][3]];
        u_curve[i] = bezier_curve(&v_curve, v);
    }
    bezier_curve(&u_curve, u)
}

pub fn generate_teapot() -> (RenderVertexList, FaceList) {
    let mut vertices = RenderVertexList::new();
    let mut faces = FaceList::new();

    let scale: f32 = 0.5;
    let tessellation: i32 = 8;
    let tolerance: f32 = 0.001;
    let inv_tolerance: f32 = 1.0 / tolerance;

    let mut vertex_map: HashMap<[i32; 3], i32> = HashMap::new();
    let mut patch_vertex_indices: Vec<i32> = Vec::new();

    for patch_idx in 0..32 {
        let mut patch: [[Vec3; 4]; 4] = [[Vec3::zero(); 4]; 4];
        for pi in 0..4 {
            for pj in 0..4 {
                patch[pi][pj] = Vec3::new(
                    TEAPOT_DATA[patch_idx][pi][pj][0] * scale,
                    TEAPOT_DATA[patch_idx][pi][pj][1] * scale,
                    TEAPOT_DATA[patch_idx][pi][pj][2] * scale,
                );
            }
        }

        patch_vertex_indices.clear();
        for i in 0..=tessellation {
            let u = i as f32 / tessellation as f32;
            for j in 0..=tessellation {
                let v = j as f32 / tessellation as f32;
                let pos = bezier_patch(&patch, u, v);
                let qx = (pos.x * inv_tolerance) as i32;
                let qy = (pos.y * inv_tolerance) as i32;
                let qz = (pos.z * inv_tolerance) as i32;
                let key = [qx, qy, qz];
                if let Some(&idx) = vertex_map.get(&key) {
                    patch_vertex_indices.push(idx);
                } else {
                    let mut vert = Vertex3D::at(pos.x, pos.y, pos.z);
                    vert.normal = Vec3::zero();
                    vert.u = u;
                    vert.v = v;
                    let vertex_idx = vertices.len() as i32;
                    vertices.push(vert);
                    vertex_map.insert(key, vertex_idx);
                    patch_vertex_indices.push(vertex_idx);
                }
            }
        }

        for i in 0..tessellation {
            for j in 0..tessellation {
                let base = i * (tessellation + 1) + j;
                let next_row = base + tessellation + 1;
                let v0_idx = patch_vertex_indices[base as usize];
                let v1_idx = patch_vertex_indices[next_row as usize];
                let v2_idx = patch_vertex_indices[(base + 1) as usize];
                let v3_idx = patch_vertex_indices[(next_row + 1) as usize];
                faces.push(face(v0_idx, v1_idx, v2_idx, 1.0, 1.0, 1.0, 1.0));
                faces.push(face(v2_idx, v1_idx, v3_idx, 1.0, 1.0, 1.0, 1.0));
            }
        }
    }

    let mut face_normals: Vec<Vec3> = Vec::with_capacity(faces.len());
    for f in faces.iter() {
        let v0 = vertices[f.v0 as usize].position.head3();
        let v1 = vertices[f.v1 as usize].position.head3();
        let v2 = vertices[f.v2 as usize].position.head3();
        let normal = v1.sub(v0).cross(v2.sub(v0));
        let len = normal.norm();
        face_normals.push(if len > 0.0001 { normal.scale(1.0 / len) } else { Vec3::new(0.0, 0.0, 1.0) });
    }

    let mut sums: Vec<Vec3> = vec![Vec3::zero(); vertices.len()];
    let mut counts: Vec<i32> = vec![0; vertices.len()];
    for (f, fc) in faces.iter().enumerate() {
        let n = face_normals[f];
        sums[fc.v0 as usize] = sums[fc.v0 as usize].add(n);
        sums[fc.v1 as usize] = sums[fc.v1 as usize].add(n);
        sums[fc.v2 as usize] = sums[fc.v2 as usize].add(n);
        counts[fc.v0 as usize] += 1;
        counts[fc.v1 as usize] += 1;
        counts[fc.v2 as usize] += 1;
    }

    for (vi, vert) in vertices.iter_mut().enumerate() {
        if counts[vi] > 0 {
            let len = sums[vi].norm();
            vert.normal = if len > 0.0001 { sums[vi].scale(1.0 / len) } else { Vec3::new(0.0, 0.0, 1.0) };
        } else {
            vert.normal = Vec3::new(0.0, 0.0, 1.0);
        }
    }

    (vertices, faces)
}
