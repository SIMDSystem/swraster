// cull — conservative sphere/frustum tests run before T&L.

const la = @import("linalg.zig");
const Vec3 = la.Vec3;

pub const OccluderEye = extern struct {
    eye_pos: Vec3 = .{},
    inner_radius: f32 = 0,
};

pub inline fn sphereIntersectsCameraFrustumEye(center: Vec3, radius: f32, aspect: f32, tan_half_fov_y: f32, near_plane: f32, far_plane: f32) bool {
    @setFloatMode(.optimized);
    const depth = -center.z;
    if (depth + radius < near_plane) return false;
    if (depth - radius > far_plane) return false;

    const half_y = depth * tan_half_fov_y;
    const half_x = half_y * aspect;
    if (center.x - radius > half_x or center.x + radius < -half_x) return false;
    if (center.y - radius > half_y or center.y + radius < -half_y) return false;
    return true;
}

pub inline fn sphereIntersectsSpotlightFrustumEye(center: Vec3, radius: f32, light_pos: Vec3, spot_dir: Vec3, outer_cos: f32, near_plane: f32, far_plane: f32) bool {
    @setFloatMode(.optimized);
    const to_center = center.sub(light_pos);
    const axial = to_center.dot(spot_dir);
    if (axial + radius < near_plane) return false;
    if (axial - radius > far_plane) return false;

    const dist2 = to_center.squaredNorm();
    const radial2 = @max(0.0, dist2 - axial * axial);
    const tan_outer = @sqrt(@max(0.0, 1.0 - outer_cos * outer_cos)) / outer_cos;
    const max_radius = axial * tan_outer + radius;
    return radial2 <= max_radius * max_radius;
}
