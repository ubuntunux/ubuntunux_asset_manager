use crate::coords::{get_max, get_min};
use nalgebra::{Matrix3, Matrix4, Vector3, Vector4};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Axis-aligned bounding box in LH Y-Up space.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Aabb {
    #[schemars(with = "[f32; 3]")]
    pub min: Vector3<f32>,
    #[schemars(with = "[f32; 3]")]
    pub max: Vector3<f32>,
}

impl Default for Aabb {
    fn default() -> Self {
        Self::UNIT
    }
}

impl Aabb {
    pub const UNIT: Self = Self {
        min: Vector3::new(-1.0, -1.0, -1.0),
        max: Vector3::new(1.0, 1.0, 1.0),
    };

    pub fn new(a: Vector3<f32>, b: Vector3<f32>) -> Self {
        Self {
            min: get_min(&a, &b),
            max: get_max(&a, &b),
        }
    }

    pub fn from_points(points: &[[f32; 3]]) -> Self {
        if points.is_empty() {
            return Self::UNIT;
        }
        let mut min_v = Vector3::new(f32::MAX, f32::MAX, f32::MAX);
        let mut max_v = Vector3::new(f32::MIN, f32::MIN, f32::MIN);
        for p in points {
            min_v.x = min_v.x.min(p[0]);
            min_v.y = min_v.y.min(p[1]);
            min_v.z = min_v.z.min(p[2]);
            max_v.x = max_v.x.max(p[0]);
            max_v.y = max_v.y.max(p[1]);
            max_v.z = max_v.z.max(p[2]);
        }
        Self {
            min: min_v,
            max: max_v,
        }
    }

    #[inline]
    pub fn center(&self) -> Vector3<f32> {
        (self.min + self.max) * 0.5
    }

    #[inline]
    pub fn extents(&self) -> Vector3<f32> {
        (self.max - self.min) * 0.5
    }

    #[inline]
    pub fn radius(&self) -> f32 {
        self.extents().magnitude()
    }

    #[inline]
    pub fn radius_xz(&self) -> f32 {
        let e = self.extents();
        (e.x * e.x + e.z * e.z).sqrt()
    }

    pub fn contains_point(&self, pos: &Vector3<f32>) -> bool {
        self.min.x <= pos.x
            && pos.x <= self.max.x
            && self.min.y <= pos.y
            && pos.y <= self.max.y
            && self.min.z <= pos.z
            && pos.z <= self.max.z
    }

    pub fn intersects_aabb(&self, other: &Self) -> bool {
        self.min.x <= other.max.x
            && other.min.x <= self.max.x
            && self.min.y <= other.max.y
            && other.min.y <= self.max.y
            && self.min.z <= other.max.z
            && other.min.z <= self.max.z
    }

    pub fn intersects_aabb_xz(&self, other: &Self) -> bool {
        self.min.x <= other.max.x
            && other.min.x <= self.max.x
            && self.min.z <= other.max.z
            && other.min.z <= self.max.z
    }

    pub fn intersects_sphere(&self, center: &Vector3<f32>, radius: f32) -> bool {
        if radius < 0.0 {
            return false;
        }
        let clamp_dist_sq = |val: f32, lo: f32, hi: f32| {
            let d = if val < lo {
                lo - val
            } else if val > hi {
                val - hi
            } else {
                0.0
            };
            d * d
        };
        let dist_sq = clamp_dist_sq(center.x, self.min.x, self.max.x)
            + clamp_dist_sq(center.y, self.min.y, self.max.y)
            + clamp_dist_sq(center.z, self.min.z, self.max.z);
        dist_sq <= radius * radius
    }

    /// Conservative AABB test against an affine orthographic Vulkan view-projection
    /// matrix (NDC X/Y in `[-1, 1]`, NDC Z in `[0, 1]`, `w == 1`).
    pub fn intersects_ortho_view_projection(&self, vp: &Matrix4<f32>) -> bool {
        let c = self.center();
        let e = self.extents();
        let pc = vp * Vector4::new(c.x, c.y, c.z, 1.0);
        let px = vp[(0, 0)].abs() * e.x + vp[(0, 1)].abs() * e.y + vp[(0, 2)].abs() * e.z;
        let py = vp[(1, 0)].abs() * e.x + vp[(1, 1)].abs() * e.y + vp[(1, 2)].abs() * e.z;
        let pz = vp[(2, 0)].abs() * e.x + vp[(2, 1)].abs() * e.y + vp[(2, 2)].abs() * e.z;
        pc.x + px >= -1.0
            && pc.x - px <= 1.0
            && pc.y + py >= -1.0
            && pc.y - py <= 1.0
            && pc.z + pz >= 0.0
            && pc.z - pz <= 1.0
    }

    /// Transforms an AABB by an affine matrix using Arvo's method:
    /// `center' = M * center`, `extents' = |M_3x3| * extents`.
    pub fn transform_by_matrix(&self, m: &Matrix4<f32>) -> Self {
        let c = self.center();
        let e = self.extents();
        let new_center = (m * Vector4::new(c.x, c.y, c.z, 1.0)).xyz();
        let abs_m = Matrix3::new(
            m.m11.abs(),
            m.m12.abs(),
            m.m13.abs(),
            m.m21.abs(),
            m.m22.abs(),
            m.m23.abs(),
            m.m31.abs(),
            m.m32.abs(),
            m.m33.abs(),
        );
        let new_extents = abs_m * e;
        Self {
            min: new_center - new_extents,
            max: new_center + new_extents,
        }
    }
}

/// Oriented bounding box stored as center, half-extents, and orthonormal basis.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Obb {
    #[schemars(with = "[f32; 3]")]
    pub center: Vector3<f32>,
    #[schemars(with = "[f32; 3]")]
    pub extents: Vector3<f32>,
    #[schemars(with = "[[f32; 3]; 3]")]
    pub orientation: Matrix3<f32>,
}

impl Default for Obb {
    fn default() -> Self {
        Self {
            center: Vector3::zeros(),
            extents: Vector3::new(1.0, 1.0, 1.0),
            orientation: Matrix3::identity(),
        }
    }
}

impl Obb {
    pub fn from_aabb(aabb: &Aabb) -> Self {
        Self {
            center: aabb.center(),
            extents: aabb.extents(),
            orientation: Matrix3::identity(),
        }
    }

    pub fn bounding_aabb(&self) -> Aabb {
        let abs_o = Matrix3::new(
            self.orientation.m11.abs(),
            self.orientation.m12.abs(),
            self.orientation.m13.abs(),
            self.orientation.m21.abs(),
            self.orientation.m22.abs(),
            self.orientation.m23.abs(),
            self.orientation.m31.abs(),
            self.orientation.m32.abs(),
            self.orientation.m33.abs(),
        );
        let e = abs_o * self.extents;
        Aabb {
            min: self.center - e,
            max: self.center + e,
        }
    }
}
