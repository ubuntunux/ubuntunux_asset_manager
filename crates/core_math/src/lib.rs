//! Layer 0 pure math library: LH Y-Up coordinates, intrinsic Y-Z-X Euler angles,
//! Vulkan Reversed-Z projections, `Transform`, `Aabb`/`Obb`, and `SeededRng`.

mod bounds;
mod coords;
mod rng;
mod transform;

pub use bounds::{Aabb, Obb};
pub use coords::{
    HALF_PI, TWO_PI, WORLD_FRONT, WORLD_RIGHT, WORLD_UP, check_arrival_with_radius,
    convert_gltf_bone_matrix_rh_to_lh, convert_gltf_bone_trs_rh_to_lh,
    convert_gltf_static_matrix_rh_to_lh, decompose_pitch_yaw_roll_yzx, degree_to_radian,
    euler_yzx_to_quaternion, extract_orthonormal_axes, get_max, get_min, get_norm_xz, halton_2_3,
    halton_2d, hammersley_2d, lerp, lerp_radian, look_at_lh, make_normalize_xz,
    make_rotation_matrix_yzx, make_vector_xz, normalized_diff_radian, orthographic_lh_reverse_z_vk,
    perspective_lh_reverse_z_vk, quaternion_to_euler_yzx, radian_to_degree, radical_inverse,
    radical_inverse_base2, safe_normalize,
};
pub use rng::SeededRng;
pub use transform::Transform;

pub type Vec2 = nalgebra::Vector2<f32>;
pub type Vec3 = nalgebra::Vector3<f32>;
pub type Vec4 = nalgebra::Vector4<f32>;
pub type Mat3 = nalgebra::Matrix3<f32>;
pub type Mat4 = nalgebra::Matrix4<f32>;
pub type Quat = nalgebra::Quaternion<f32>;
pub type UnitQuat = nalgebra::UnitQuaternion<f32>;

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn yzx_euler_matrix_quat_roundtrip_strips_non_uniform_scale() {
        let pitch = 0.31_f32;
        let yaw = -0.87_f32;
        let roll = 0.19_f32;

        let rot_mat = make_rotation_matrix_yzx(pitch, yaw, roll);
        let q = euler_yzx_to_quaternion(pitch, yaw, roll);
        let q_mat = q.to_homogeneous();

        for i in 0..4 {
            for j in 0..4 {
                assert!(
                    approx_eq(rot_mat[(i, j)], q_mat[(i, j)], 1e-5),
                    "matrix mismatch at ({i},{j}): {} vs {}",
                    rot_mat[(i, j)],
                    q_mat[(i, j)]
                );
            }
        }

        let mut scaled = rot_mat;
        for r in 0..3 {
            scaled[(r, 0)] *= 2.5;
            scaled[(r, 1)] *= 0.4;
            scaled[(r, 2)] *= 3.7;
        }
        let decomposed = decompose_pitch_yaw_roll_yzx(&scaled);
        assert!(approx_eq(decomposed.x, pitch, 1e-5));
        assert!(approx_eq(decomposed.y, yaw, 1e-5));
        assert!(approx_eq(decomposed.z, roll, 1e-5));

        let q_euler = quaternion_to_euler_yzx(&q);
        assert!(approx_eq(q_euler.x, pitch, 1e-5));
        assert!(approx_eq(q_euler.y, yaw, 1e-5));
        assert!(approx_eq(q_euler.z, roll, 1e-5));
    }

    #[test]
    fn perspective_reverse_z_vk_maps_depth_and_y_flip() {
        let near = 0.1_f32;
        let far = 500.0_f32;
        let proj = perspective_lh_reverse_z_vk(16.0 / 9.0, 60.0, near, far);

        let p_near = proj * Vec4::new(0.0, 0.0, near, 1.0);
        let p_far = proj * Vec4::new(0.0, 0.0, far, 1.0);
        let p_up = proj * Vec4::new(0.0, 1.0, 2.0, 1.0);

        assert!(approx_eq(p_near.z / p_near.w, 1.0, 1e-5));
        assert!(approx_eq(p_far.z / p_far.w, 0.0, 1e-5));
        assert!(p_up.y / p_up.w < 0.0, "Vulkan Y must be flipped");
    }

    #[test]
    fn gltf_bone_similarity_transform_preserves_positive_determinant() {
        let t = Vec3::new(1.0, 2.0, 3.0);
        let q = UnitQuat::from_euler_angles(0.2, -0.4, 0.1).into_inner();
        let s = Vec3::new(1.0, 1.0, 1.0);

        let (lt, lq, ls) = convert_gltf_bone_trs_rh_to_lh(t, q, s);
        assert!(approx_eq(lt.z, -3.0, 1e-6));

        let lh_mat = Transform {
            position: lt,
            rotation: lq,
            scale: ls,
        }
        .to_matrix();
        assert!(lh_mat.determinant() > 0.0);

        let m_rh = Transform {
            position: t,
            rotation: q,
            scale: s,
        }
        .to_matrix();
        let flip = Mat4::from_diagonal(&Vec4::new(1.0, 1.0, -1.0, 1.0));
        let expected = flip * m_rh * flip;
        for i in 0..4 {
            for j in 0..4 {
                assert!(approx_eq(lh_mat[(i, j)], expected[(i, j)], 1e-5));
            }
        }
        let m_ibm_rh = m_rh.try_inverse().expect("invertible");
        let bind_lh = convert_gltf_bone_matrix_rh_to_lh(&m_rh);
        let ibm_lh = convert_gltf_bone_matrix_rh_to_lh(&m_ibm_rh);
        assert!(bind_lh.determinant() > 0.0);
        assert!(ibm_lh.determinant() > 0.0);
        let prod = bind_lh * ibm_lh;
        for i in 0..4 {
            for j in 0..4 {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!(approx_eq(prod[(i, j)], target, 1e-5));
            }
        }
    }

    #[test]
    fn arvo_aabb_transform_bounds_rotated_unit_cube() {
        let unit = Aabb::UNIT;
        let tf = Transform::from_position_euler_yzx(
            Vec3::new(5.0, 0.0, 0.0),
            0.0,
            std::f32::consts::FRAC_PI_4,
            0.0,
        );
        let world = unit.transform_by_matrix(&tf.to_matrix());
        let sqrt2 = std::f32::consts::SQRT_2;
        assert!(approx_eq(world.center().x, 5.0, 1e-5));
        assert!(approx_eq(world.extents().x, sqrt2, 1e-5));
        assert!(approx_eq(world.extents().y, 1.0, 1e-5));
        assert!(approx_eq(world.extents().z, sqrt2, 1e-5));
    }

    #[test]
    fn seeded_rng_is_deterministic_across_clones() {
        let mut a = SeededRng::from_seed(0xDEAD_BEEF_CAFE_BABE);
        let mut b = SeededRng::from_seed(0xDEAD_BEEF_CAFE_BABE);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
            let f = a.next_f32();
            assert!((0.0..1.0).contains(&f));
            assert_eq!(f.to_bits(), b.next_f32().to_bits());
        }
    }

    #[test]
    fn transform_json_roundtrip() {
        let tf = Transform::from_position_euler_yzx(Vec3::new(1.0, 2.0, 3.0), 0.1, 0.5, -0.2);
        let json = serde_json::to_string(&tf).unwrap();
        let decoded: Transform = serde_json::from_str(&json).unwrap();
        assert_eq!(tf, decoded);
    }

    #[test]
    fn ortho_reverse_z_and_halton_2_3_match_vulkan_conventions() {
        let proj = orthographic_lh_reverse_z_vk(-10.0, 10.0, -5.0, 5.0, 0.5, 50.0);
        let p_near = proj * Vec4::new(0.0, 0.0, 0.5, 1.0);
        let p_far = proj * Vec4::new(0.0, 0.0, 50.0, 1.0);
        let p_top = proj * Vec4::new(0.0, 5.0, 1.0, 1.0);
        assert!(approx_eq(p_near.z / p_near.w, 1.0, 1e-5));
        assert!(approx_eq(p_far.z / p_far.w, 0.0, 1e-5));
        assert!(p_top.y / p_top.w < 0.0, "Vulkan Y must be flipped");

        for idx in 0..16 {
            let [jx, jy] = halton_2_3(idx);
            assert!((-0.5..=0.5).contains(&jx));
            assert!((-0.5..=0.5).contains(&jy));
        }
        assert_eq!(halton_2_3(0), [0.0, (1.0 / 3.0) - 0.5]);
    }
}
