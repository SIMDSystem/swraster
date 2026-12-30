//! Conservative sphere/frustum + occlusion tests run before T&L.

use crate::linalg::Vec3;

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct OccluderEye {
    pub eye_pos: Vec3,
    pub inner_radius: f32,
}

#[inline]
pub fn sphere_intersects_camera_frustum_eye(
    center: Vec3,
    radius: f32,
    aspect: f32,
    tan_half_fov_y: f32,
    near_plane: f32,
    far_plane: f32,
) -> bool {
    let depth = -center.z;
    if depth + radius < near_plane {
        return false;
    }
    if depth - radius > far_plane {
        return false;
    }
    let half_y = depth * tan_half_fov_y;
    let half_x = half_y * aspect;
    if center.x - radius > half_x || center.x + radius < -half_x {
        return false;
    }
    if center.y - radius > half_y || center.y + radius < -half_y {
        return false;
    }
    true
}

#[inline]
pub fn sphere_intersects_spotlight_frustum_eye(
    center: Vec3,
    radius: f32,
    light_pos: Vec3,
    spot_dir: Vec3,
    outer_cos: f32,
    near_plane: f32,
    far_plane: f32,
) -> bool {
    let to_center = center.sub(light_pos);
    let axial = to_center.dot(spot_dir);
    if axial + radius < near_plane {
        return false;
    }
    if axial - radius > far_plane {
        return false;
    }
    let dist2 = to_center.squared_norm();
    let radial2 = (dist2 - axial * axial).max(0.0);
    let tan_outer = (1.0 - outer_cos * outer_cos).max(0.0).sqrt() / outer_cos;
    let max_radius = axial * tan_outer + radius;
    radial2 <= max_radius * max_radius
}
