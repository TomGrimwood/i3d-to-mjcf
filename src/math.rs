//! Frames. FS is Y up, Z forward, X left; MJCF here is Z up, X forward, Y
//! left. The map is a cyclic permutation (determinant +1), so handedness and
//! triangle winding survive it.

use glam::{DAffine3, DMat3, DQuat, DVec3};

/// A point or direction from FS axes to Z-up axes.
#[must_use]
pub const fn z_up(v: DVec3) -> DVec3 {
    DVec3::new(v.z, v.x, v.y)
}

/// A placement from FS axes to Z-up axes: `P A Pᵀ`.
#[must_use]
pub fn affine_z_up(a: DAffine3) -> DAffine3 {
    let p = DMat3::from_cols(DVec3::Y, DVec3::Z, DVec3::X);
    DAffine3::from_mat3_translation(p * a.matrix3 * p.transpose(), p * a.translation)
}

/// A rigid placement: what an MJCF body can hold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub rot: DQuat,
    pub pos: DVec3,
}

impl Frame {
    pub const IDENTITY: Self = Self {
        rot: DQuat::IDENTITY,
        pos: DVec3::ZERO,
    };

    /// The rotation and translation of a placement that may carry scale,
    /// shear or a mirror. What is left over stays in [`Self::relative_affine`].
    #[must_use]
    pub fn rigid(a: DAffine3) -> Self {
        let m = a.matrix3;
        let x = m.x_axis.try_normalize().unwrap_or(DVec3::X);
        let y = (m.y_axis - x * m.y_axis.dot(x))
            .try_normalize()
            .unwrap_or_else(|| x.any_orthonormal_vector());
        let z = x.cross(y);
        Self {
            rot: DQuat::from_mat3(&DMat3::from_cols(x, y, z)).normalize(),
            pos: a.translation,
        }
    }

    #[must_use]
    pub fn inverse(self) -> Self {
        let rot = self.rot.conjugate();
        Self {
            rot,
            pos: rot * -self.pos,
        }
    }

    /// `self` then `child`: `child` placed in this frame.
    #[must_use]
    pub fn then(self, child: Self) -> Self {
        Self {
            rot: (self.rot * child.rot).normalize(),
            pos: self.point(child.pos),
        }
    }

    #[must_use]
    pub fn point(self, p: DVec3) -> DVec3 {
        self.pos + self.rot * p
    }

    /// A world point in this frame.
    #[must_use]
    pub fn local_point(self, p: DVec3) -> DVec3 {
        self.rot.conjugate() * (p - self.pos)
    }

    /// A world direction in this frame.
    #[must_use]
    pub fn local_dir(self, d: DVec3) -> DVec3 {
        self.rot.conjugate() * d
    }

    /// `other` as seen from this frame.
    #[must_use]
    pub fn relative(self, other: Self) -> Self {
        self.inverse().then(other)
    }

    /// A placement with scale, as seen from this frame.
    #[must_use]
    pub fn relative_affine(self, a: DAffine3) -> DAffine3 {
        DAffine3::from_rotation_translation(self.rot, self.pos).inverse() * a
    }
}
