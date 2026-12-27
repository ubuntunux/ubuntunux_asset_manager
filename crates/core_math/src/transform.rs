use crate::coords::{euler_yzx_to_quaternion, lerp, quaternion_to_euler_yzx};
use nalgebra::{Matrix4, Quaternion, UnitQuaternion, Vector3, Vector4};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Serializable TRS transform using LH Y-Up coordinates.
///
/// `nalgebra::Quaternion` serializes via `serde-serialize` as `[i, j, k, w]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Transform {
    #[schemars(with = "[f32; 3]")]
    pub position: Vector3<f32>,
    #[schemars(with = "[f32; 4]")]
    pub rotation: Quaternion<f32>,
    #[schemars(with = "[f32; 3]")]
    pub scale: Vector3<f32>,
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform {
    pub const IDENTITY: Self = Self {
        position: Vector3::new(0.0, 0.0, 0.0),
        rotation: Quaternion::new(1.0, 0.0, 0.0, 0.0),
        scale: Vector3::new(1.0, 1.0, 1.0),
    };

    pub fn from_position(position: Vector3<f32>) -> Self {
        Self {
            position,
            ..Self::IDENTITY
        }
    }

    pub fn from_position_euler_yzx(
        position: Vector3<f32>,
        pitch: f32,
        yaw: f32,
        roll: f32,
    ) -> Self {
        let q = euler_yzx_to_quaternion(pitch, yaw, roll);
        Self {
            position,
            rotation: q.into_inner(),
            scale: Vector3::new(1.0, 1.0, 1.0),
        }
    }

    #[inline]
    pub fn unit_rotation(&self) -> UnitQuaternion<f32> {
        UnitQuaternion::new_normalize(self.rotation)
    }

    pub fn euler_yzx(&self) -> Vector3<f32> {
        quaternion_to_euler_yzx(&self.unit_rotation())
    }

    pub fn right(&self) -> Vector3<f32> {
        self.unit_rotation() * Vector3::x()
    }

    pub fn up(&self) -> Vector3<f32> {
        self.unit_rotation() * Vector3::y()
    }

    pub fn forward(&self) -> Vector3<f32> {
        self.unit_rotation() * Vector3::z()
    }

    pub fn to_matrix(&self) -> Matrix4<f32> {
        let rot = self.unit_rotation().to_homogeneous();
        Matrix4::from_columns(&[
            rot.column(0) * self.scale.x,
            rot.column(1) * self.scale.y,
            rot.column(2) * self.scale.z,
            Vector4::new(self.position.x, self.position.y, self.position.z, 1.0),
        ])
    }

    pub fn to_cols_array_2d(&self) -> [[f32; 4]; 4] {
        let m = self.to_matrix();
        [
            [m.m11, m.m21, m.m31, m.m41],
            [m.m12, m.m22, m.m32, m.m42],
            [m.m13, m.m23, m.m33, m.m43],
            [m.m14, m.m24, m.m34, m.m44],
        ]
    }

    pub fn inverse_matrix(&self) -> Matrix4<f32> {
        let inv_rot = self.unit_rotation().inverse().to_homogeneous();
        let inv_scale = Vector3::new(
            if self.scale.x.abs() > f32::EPSILON {
                1.0 / self.scale.x
            } else {
                0.0
            },
            if self.scale.y.abs() > f32::EPSILON {
                1.0 / self.scale.y
            } else {
                0.0
            },
            if self.scale.z.abs() > f32::EPSILON {
                1.0 / self.scale.z
            } else {
                0.0
            },
        );
        let rs_inv = Matrix4::from_columns(&[
            inv_rot.column(0) * inv_scale.x,
            inv_rot.column(1) * inv_scale.y,
            inv_rot.column(2) * inv_scale.z,
            Vector4::new(0.0, 0.0, 0.0, 1.0),
        ]);
        let neg_t = Vector4::new(-self.position.x, -self.position.y, -self.position.z, 1.0);
        let t_inv = rs_inv * neg_t;
        Matrix4::from_columns(&[
            rs_inv.column(0).into_owned(),
            rs_inv.column(1).into_owned(),
            rs_inv.column(2).into_owned(),
            Vector4::new(t_inv.x, t_inv.y, t_inv.z, 1.0),
        ])
    }

    pub fn lerp(&self, other: &Self, alpha: f32) -> Self {
        let pos = Vector3::new(
            lerp(self.position.x, other.position.x, alpha),
            lerp(self.position.y, other.position.y, alpha),
            lerp(self.position.z, other.position.z, alpha),
        );
        let scale = Vector3::new(
            lerp(self.scale.x, other.scale.x, alpha),
            lerp(self.scale.y, other.scale.y, alpha),
            lerp(self.scale.z, other.scale.z, alpha),
        );
        let rot = self.unit_rotation().slerp(&other.unit_rotation(), alpha);
        Self {
            position: pos,
            rotation: rot.into_inner(),
            scale,
        }
    }
}
