//! Coordinate system, rotation, camera projection, and glTF RH->LH helpers.
//!
//! Conventions (matching `RustEngine3D`):
//! - World/view space: Left-Handed Y-Up (`+X` Right, `+Y` Up, `+Z` Forward)
//! - Front-face winding: `CLOCKWISE`
//! - Euler order: intrinsic **Y-Z-X** (`R = R_y(yaw) * R_z(roll) * R_x(pitch)`)
//! - Vulkan clip space: Y-flipped + Reversed-Z (`near -> 1.0`, `far -> 0.0`)

use nalgebra::{Matrix3, Matrix4, Quaternion, UnitQuaternion, Vector2, Vector3, Vector4};

pub const HALF_PI: f32 = std::f32::consts::PI * 0.5;
pub const TWO_PI: f32 = std::f32::consts::PI * 2.0;

pub const WORLD_RIGHT: Vector3<f32> = Vector3::new(1.0, 0.0, 0.0);
pub const WORLD_UP: Vector3<f32> = Vector3::new(0.0, 1.0, 0.0);
pub const WORLD_FRONT: Vector3<f32> = Vector3::new(0.0, 0.0, 1.0);

#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}

#[inline]
pub fn degree_to_radian(degree: f32) -> f32 {
    degree / 180.0 * std::f32::consts::PI
}

#[inline]
pub fn radian_to_degree(radian: f32) -> f32 {
    radian / std::f32::consts::PI * 180.0
}

#[inline]
pub fn normalized_diff_radian(a: f32, b: f32) -> f32 {
    let diff = b - a;
    (diff + std::f32::consts::PI).rem_euclid(TWO_PI) - std::f32::consts::PI
}

#[inline]
pub fn lerp_radian(a: f32, b: f32, t: f32) -> f32 {
    a + normalized_diff_radian(a, b) * t
}

#[inline]
pub fn get_min(lhs: &Vector3<f32>, rhs: &Vector3<f32>) -> Vector3<f32> {
    Vector3::new(lhs.x.min(rhs.x), lhs.y.min(rhs.y), lhs.z.min(rhs.z))
}

#[inline]
pub fn get_max(lhs: &Vector3<f32>, rhs: &Vector3<f32>) -> Vector3<f32> {
    Vector3::new(lhs.x.max(rhs.x), lhs.y.max(rhs.y), lhs.z.max(rhs.z))
}

pub fn safe_normalize(vec: &Vector3<f32>) -> Vector3<f32> {
    let mag_sq = vec.magnitude_squared();
    if mag_sq > 0.0 {
        vec / mag_sq.sqrt()
    } else {
        Vector3::zeros()
    }
}

#[inline]
pub fn make_vector_xz(vec: &Vector3<f32>) -> Vector3<f32> {
    Vector3::new(vec.x, 0.0, vec.z)
}

#[inline]
pub fn get_norm_xz(vec: &Vector3<f32>) -> f32 {
    (vec.x * vec.x + vec.z * vec.z).sqrt()
}

pub fn make_normalize_xz(vec: &Vector3<f32>) -> Vector3<f32> {
    let dist = get_norm_xz(vec);
    if dist > 0.0 {
        Vector3::new(vec.x / dist, 0.0, vec.z / dist)
    } else {
        Vector3::zeros()
    }
}

pub fn check_arrival_with_radius(
    position_before: &Vector3<f32>,
    position: &Vector3<f32>,
    target_position: &Vector3<f32>,
    radius: f32,
    ignore_y_axis: bool,
) -> bool {
    let mut to_target_before = target_position - position_before;
    let mut to_target = target_position - position;
    if ignore_y_axis {
        to_target_before.y = 0.0;
        to_target.y = 0.0;
    }
    if to_target_before.dot(&to_target) < 0.0 {
        return true;
    }
    to_target.magnitude_squared() <= radius * radius
}

/// Intrinsic Y-Z-X rotation matrix: `R = R_y(yaw) * R_z(roll) * R_x(pitch)`.
pub fn make_rotation_matrix_yzx(pitch: f32, yaw: f32, roll: f32) -> Matrix4<f32> {
    let ch = yaw.cos();
    let sh = yaw.sin();
    let ca = roll.cos();
    let sa = roll.sin();
    let cb = pitch.cos();
    let sb = pitch.sin();
    Matrix4::from_columns(&[
        Vector4::new(ch * ca, sa, -sh * ca, 0.0),
        Vector4::new(sh * sb - ch * sa * cb, ca * cb, sh * sa * cb + ch * sb, 0.0),
        Vector4::new(
            ch * sa * sb + sh * cb,
            -ca * sb,
            -sh * sa * sb + ch * cb,
            0.0,
        ),
        Vector4::new(0.0, 0.0, 0.0, 1.0),
    ])
}

/// Normalizes the upper-left 3x3 column axes to strip scale before decomposition.
pub fn extract_orthonormal_axes(matrix: &Matrix4<f32>) -> Matrix3<f32> {
    let col0 = safe_normalize(&matrix.column(0).xyz());
    let col1 = safe_normalize(&matrix.column(1).xyz());
    let col2 = safe_normalize(&matrix.column(2).xyz());
    Matrix3::from_columns(&[col0, col1, col2])
}

/// Decomposes a matrix into `(pitch, yaw, roll)` matching `make_rotation_matrix_yzx`.
pub fn decompose_pitch_yaw_roll_yzx(matrix: &Matrix4<f32>) -> Vector3<f32> {
    let r = extract_orthonormal_axes(matrix);
    let sin_roll = r.m21.clamp(-1.0, 1.0);
    let roll = sin_roll.asin();
    let (pitch, yaw) = if 1.0 - sin_roll.abs() > 1e-6 {
        ((-r.m23).atan2(r.m22), (-r.m31).atan2(r.m11))
    } else {
        (0.0, r.m13.atan2(r.m33))
    };
    Vector3::new(pitch, yaw, roll)
}

/// Converts intrinsic Y-Z-X Euler angles `(pitch, yaw, roll)` to a unit quaternion.
pub fn euler_yzx_to_quaternion(pitch: f32, yaw: f32, roll: f32) -> UnitQuaternion<f32> {
    let q_y = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), yaw);
    let q_z = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), roll);
    let q_x = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), pitch);
    q_y * q_z * q_x
}

/// Converts a unit quaternion to intrinsic Y-Z-X Euler angles `(pitch, yaw, roll)`.
pub fn quaternion_to_euler_yzx(quat: &UnitQuaternion<f32>) -> Vector3<f32> {
    decompose_pitch_yaw_roll_yzx(&quat.to_homogeneous())
}

/// Left-handed look-at view matrix (`+Z` points from `eye` toward `target`).
pub fn look_at_lh(eye: &Vector3<f32>, target: &Vector3<f32>, up: &Vector3<f32>) -> Matrix4<f32> {
    let f = safe_normalize(&(target - eye));
    let s = safe_normalize(&up.cross(&f));
    let u = f.cross(&s);
    Matrix4::new(
        s.x,
        s.y,
        s.z,
        -s.dot(eye),
        u.x,
        u.y,
        u.z,
        -u.dot(eye),
        f.x,
        f.y,
        f.z,
        -f.dot(eye),
        0.0,
        0.0,
        0.0,
        1.0,
    )
}

/// Left-handed Vulkan perspective projection with Y-flip and Reversed-Z (`near -> 1.0`, `far -> 0.0`).
pub fn perspective_lh_reverse_z_vk(aspect: f32, fov_deg: f32, near: f32, far: f32) -> Matrix4<f32> {
    let fov_half_tan = degree_to_radian(fov_deg * 0.5).tan();
    Matrix4::new(
        1.0 / (fov_half_tan * aspect),
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0 / fov_half_tan,
        0.0,
        0.0,
        0.0,
        0.0,
        near / (near - far),
        -(near * far) / (near - far),
        0.0,
        0.0,
        1.0,
        0.0,
    )
}

/// Left-handed Vulkan orthographic projection with Y-flip and Reversed-Z (`near -> 1.0`, `far -> 0.0`).
pub fn orthographic_lh_reverse_z_vk(
    left: f32,
    right: f32,
    bottom: f32,
    top: f32,
    near: f32,
    far: f32,
) -> Matrix4<f32> {
    Matrix4::new(
        2.0 / (right - left),
        0.0,
        0.0,
        -(right + left) / (right - left),
        0.0,
        2.0 / (bottom - top),
        0.0,
        -(bottom + top) / (bottom - top),
        0.0,
        0.0,
        1.0 / (near - far),
        -far / (near - far),
        0.0,
        0.0,
        0.0,
        1.0,
    )
}

/// Converts a glTF right-handed static node/vertex matrix to left-handed via `F * M`
/// where `F = diag(1, 1, -1, 1)` (negates row 2).
pub fn convert_gltf_static_matrix_rh_to_lh(m: &Matrix4<f32>) -> Matrix4<f32> {
    let mut out = *m;
    for col in 0..4 {
        out[(2, col)] = -out[(2, col)];
    }
    out
}

/// Converts glTF right-handed bone TRS to left-handed via similarity `F * M * F`
/// (`t.z = -t.z`, `q = (w, -x, -y, +z)`), preserving positive determinant.
pub fn convert_gltf_bone_trs_rh_to_lh(
    translation: Vector3<f32>,
    rotation: Quaternion<f32>,
    scale: Vector3<f32>,
) -> (Vector3<f32>, Quaternion<f32>, Vector3<f32>) {
    (
        Vector3::new(translation.x, translation.y, -translation.z),
        Quaternion::new(rotation.w, -rotation.i, -rotation.j, rotation.k),
        scale,
    )
}

/// Converts a glTF right-handed bone / inverse-bind matrix to left-handed via similarity `F * M * F`
/// where `F = diag(1, 1, -1, 1)` (negates row 2 and column 2; preserves `(2,2)` and `det(M) > 0`).
pub fn convert_gltf_bone_matrix_rh_to_lh(m: &Matrix4<f32>) -> Matrix4<f32> {
    let mut out = *m;
    for i in 0..4 {
        out[(2, i)] = -out[(2, i)];
    }
    for i in 0..4 {
        out[(i, 2)] = -out[(i, 2)];
    }
    out
}

/// Radical inverse base-2 for Hammersley/Halton low-discrepancy sequences.
pub fn radical_inverse_base2(bits: u32) -> f32 {
    let mut b = bits.rotate_left(16);
    b = ((b & 0x5555_5555) << 1) | ((b & 0xAAAA_AAAA) >> 1);
    b = ((b & 0x3333_3333) << 2) | ((b & 0xCCCC_CCCC) >> 2);
    b = ((b & 0x0F0F_0F0F) << 4) | ((b & 0xF0F0_F0F0) >> 4);
    b = ((b & 0x00FF_00FF) << 8) | ((b & 0xFF00_FF00) >> 8);
    (b as f32) * 2.328_306_4e-10
}

pub fn radical_inverse(base: u32, mut index: u32) -> f32 {
    let inv_base = 1.0 / (base as f32);
    let mut f = inv_base;
    let mut result = 0.0;
    while index > 0 {
        result += f * ((index % base) as f32);
        index /= base;
        f *= inv_base;
    }
    result
}

pub fn hammersley_2d(sample_idx: u32, num_samples: u32) -> Vector2<f32> {
    Vector2::new(
        (sample_idx as f32) / (num_samples as f32),
        radical_inverse_base2(sample_idx),
    )
}

pub fn halton_2d(sample_idx: u32) -> Vector2<f32> {
    let idx = sample_idx + 1;
    Vector2::new(radical_inverse_base2(idx), radical_inverse(3, idx))
}

/// Centered sub-pixel Halton (2, 3) jitter in `[-0.5, 0.5]` for TAA / upscaler inputs.
pub fn halton_2_3(frame_index: u32) -> [f32; 2] {
    let h = halton_2d(frame_index % 16);
    [h.x - 0.5, h.y - 0.5]
}
