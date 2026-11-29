//! **The gap between two curved surfaces as the bodies turn within a step.**
//!
//! A contact is found once a step, and each substep measures the gap by moving the two touching
//! (material) points with their bodies and projecting onto the step's normal. That is exact for flat
//! faces and wrong for curved ones that turn: a ring rolling on a bar carries its material point off
//! the bar while the true touching point moves round, and the true gap shrinks by a term in the
//! square of the turn that the material points never see. Friction holds a rolling body still at the
//! contact point for the step, so it pivots there, sinks into the other body by that term, and the
//! next step pushes it out along the new normal: it climbs, and a ring hung on a bar swings wider
//! every swing. The gain scales with the step and not with substeps.
//!
//! **The correction.** In the tangent plane at the contact, put each surface as a quadric: surface
//! 1 at height `-½uᵀAu` and surface 2 at `g₀ + ½uᵀBu`, `A` and `B` their curvature tensors (positive
//! where they bulge toward each other). After the bodies move, surface `i` has its material point
//! displaced by `dᵢ` (tangent part `tᵢ`) and is tilted by its rotation to slope `sᵢ = −(ΔRᵢ n)ₜ`. To
//! second order the height between them is then
//!
//! `h(u) = G + c + b·u + ½uᵀ(A+B)u`, with
//! `b = (s₂ − s₁) − B t₂ − A t₁` and
//! `c = ½(t₂ᵀB t₂ + t₁ᵀA t₁) + s₁·t₁ − s₂·t₂`,
//!
//! `G` being the material points' gap. The true gap is its minimum, `G + c − ½bᵀ(A+B)⁻¹b`, so the
//! correction is `c − ½bᵀ(A+B)⁻¹b`. A ball spun in place on a floor comes out unmoved; a ring of
//! inner radius `Ri` pivoting by `δ` on a bar of radius `rb` sinks `Ri·rb·δ²/(2(Ri − rb))`.
//!
//! **Where it is not used.** Directions in which `A + B` is about zero (flat on flat, along a
//! cylinder on a floor) are left out, since the touching line or patch is already covered by the
//! manifold's other points. The minimum is looked for only within half the smallest radius of either
//! surface, where the quadrics are good; outside, the height is taken at that edge, which can only
//! underestimate the correction. Using the sine of the tilt rather than the angle does the same for
//! a large turn in one step (a ball spun in place: `½r·sin²θ` rather than the exact `r(1 − cos θ)`).

use crate::prelude::*;
use bevy::reflect::Reflect;
#[cfg(feature = "serialize")]
use bevy::reflect::{ReflectDeserialize, ReflectSerialize};

use super::super::solver_body::SolverBody;

/// Directions in which the two surfaces' curvatures sum to less than this (1/m) are left out.
const MIN_CURVATURE: Scalar = 1.0e-2;

/// Where a contact has moved to within a step, from [`CurvatureCorrection::moved`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MovedContact {
    /// Add this to the separation the material points give.
    pub separation: Scalar,
    /// How far the touching point has moved since the step began, in world space.
    pub shift: Vector,
    /// The contact normal there, from the first body to the second.
    pub normal: Vector,
    /// The bodies moved too far for the quadrics to say: use the step's contact as it was.
    pub unmoved: bool,
}

/// What a contact point needs to correct its gap for the curvature of the two surfaces as the
/// bodies turn within a step. See [the module](self).
#[derive(Clone, Copy, Debug, PartialEq, Reflect)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serialize", reflect(Serialize, Deserialize))]
#[reflect(Debug, PartialEq)]
pub struct CurvatureCorrection {
    /// The directions in the tangent plane along which the curvatures are counted, the
    /// eigenvectors of `A + B`; one is zero when it was left out.
    pub axes: [Vector; 2],
    /// `A` in the `axes` basis: `[a00, a01, a11]`.
    pub a: [Scalar; 3],
    /// `B` in the `axes` basis.
    pub b: [Scalar; 3],
    /// The eigenvalues of `A + B` along the `axes` (zero for one left out).
    pub m: [Scalar; 2],
    /// How far from the contact the quadrics are trusted: half the smaller radius, and no further
    /// than either surface's own reach (a capsule's cap ends at its seam).
    pub reach: Scalar,
}

impl CurvatureCorrection {
    /// The correction for a contact with `normal` (from the first body to the second) between
    /// surfaces curving as `c1` and `c2`, or `None` when it would be zero (a flat contact) or the
    /// curvature of either is unknown.
    pub fn new(normal: Vector, c1: Option<SurfaceCurvature>, c2: Option<SurfaceCurvature>) -> Option<Self> {
        let (c1, c2) = (c1?, c2?);
        let t1 = normal.any_orthonormal_vector();
        let t2 = normal.cross(t1);
        let tensor = |c: SurfaceCurvature| {
            let d = Vector2::new(c.dir.dot(t1), c.dir.dot(t2)).normalize_or(Vector2::X);
            let p = Vector2::new(-d.y, d.x);
            [
                c.k1 * d.x * d.x + c.k2 * p.x * p.x,
                c.k1 * d.x * d.y + c.k2 * p.x * p.y,
                c.k1 * d.y * d.y + c.k2 * p.y * p.y,
            ]
        };
        let (a, b) = (tensor(c1), tensor(c2));
        let m = [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
        // The eigenvectors of the symmetric 2×2 `m`.
        let mean = 0.5 * (m[0] + m[2]);
        let spread = (0.25 * (m[0] - m[2]).powi(2) + m[1] * m[1]).sqrt();
        let lambda = [mean + spread, mean - spread];
        let angle = 0.5 * (2.0 * m[1]).atan2(m[0] - m[2]);
        let e = [Vector2::new(angle.cos(), angle.sin()), Vector2::new(-angle.sin(), angle.cos())];
        let mut axes = [Vector::ZERO; 2];
        let mut eig = [0.0; 2];
        for i in 0..2 {
            if lambda[i] >= MIN_CURVATURE {
                axes[i] = t1 * e[i].x + t2 * e[i].y;
                eig[i] = lambda[i];
            }
        }
        if eig == [0.0; 2] {
            return None;
        }
        // The tensors in the eigenbasis (the left-out axis's rows are never read).
        let rotate = |t: [Scalar; 3]| {
            let at = |u: Vector2, v: Vector2| u.x * (t[0] * v.x + t[1] * v.y) + u.y * (t[1] * v.x + t[2] * v.y);
            [at(e[0], e[0]), at(e[0], e[1]), at(e[1], e[1])]
        };
        let reach = [c1.k1, c1.k2, c2.k1, c2.k2]
            .into_iter()
            .filter(|k| k.abs() > MIN_CURVATURE)
            .map(|k| 0.5 / k.abs())
            .fold(c1.reach.min(c2.reach), Scalar::min);
        Some(Self { axes, a: rotate(a), b: rotate(b), m: eig, reach })
    }

    /// **Where the contact is after the bodies have moved by `body1` and `body2` this step**:
    /// how much nearer the surfaces are than the material points say (negative when they have
    /// rolled into each other), how far the touching point has moved, and the normal there.
    /// `anchor1` and `anchor2` are the contact's anchors (relative to the centres of mass).
    pub fn moved(&self, normal: Vector, anchor1: Vector, anchor2: Vector, body1: &SolverBody, body2: &SolverBody) -> MovedContact {
        let moved = |body: &SolverBody, anchor: Vector| {
            let d = body.delta_position + body.delta_rotation * anchor - anchor;
            let tilt = -(body.delta_rotation * normal);
            (self.flat(d), self.flat(tilt), d.dot(normal))
        };
        let (t1, s1, h1) = moved(body1, anchor1);
        let (t2, s2, h2) = moved(body2, anchor2);
        let mul = |t: &[Scalar; 3], v: Vector2| Vector2::new(t[0] * v.x + t[1] * v.y, t[1] * v.x + t[2] * v.y);
        let b = (s2 - s1) - mul(&self.b, t2) - mul(&self.a, t1);
        let c = 0.5 * (t2.dot(mul(&self.b, t2)) + t1.dot(mul(&self.a, t1))) + s1.dot(t1) - s2.dot(t2);
        // Where the height is least, `u = −(A+B)⁻¹b`, held within reach.
        let inv = |i: usize| if self.m[i] > 0.0 { 1.0 / self.m[i] } else { 0.0 };
        let u = Vector2::new(-b.x * inv(0), -b.y * inv(1));
        if u.length() > self.reach {
            // Beyond where the quadrics are good: no estimate, so the point stays where the step found it.
            return MovedContact { separation: 0.0, shift: Vector::ZERO, normal, unmoved: true };
        }
        let gap = c + b.dot(u) + 0.5 * (self.m[0] * u.x * u.x + self.m[1] * u.y * u.y);
        // Each surface's height and slope there; the touching point is midway between them.
        let (w1, w2) = (u - t1, u - t2);
        let z1 = h1 + s1.dot(w1) - 0.5 * w1.dot(mul(&self.a, w1));
        let z2 = h2 + s2.dot(w2) + 0.5 * w2.dot(mul(&self.b, w2));
        let slope = 0.5 * ((s1 - mul(&self.a, w1)) + (s2 + mul(&self.b, w2)));
        let world = |v: Vector2| self.axes[0] * v.x + self.axes[1] * v.y;
        MovedContact {
            separation: gap,
            shift: world(u) + normal * (0.5 * (z1 + z2)),
            normal: (normal - world(slope)).normalize_or(normal),
            unmoved: false,
        }
    }

    /// `v`'s components along the axes counted.
    fn flat(&self, v: Vector) -> Vector2 {
        Vector2::new(v.dot(self.axes[0]), v.dot(self.axes[1]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(delta_position: Vector, delta_rotation: Quaternion) -> SolverBody {
        SolverBody { delta_position, delta_rotation: Rotation(delta_rotation), ..Default::default() }
    }

    /// A ball rolled along a floor keeps touching it below its centre.
    #[test]
    fn a_rolling_ball_touches_below_its_centre() {
        let r = 0.1;
        let floor = SurfaceCurvature { dir: Vector::X, k1: 0.0, k2: 0.0, reach: Scalar::MAX };
        let ball = SurfaceCurvature { dir: Vector::X, k1: 1.0 / r, k2: 1.0 / r, reach: Scalar::MAX };
        let corr = CurvatureCorrection::new(Vector::Y, Some(floor), Some(ball)).unwrap();
        let anchor2 = -Vector::Y * r;
        let theta = 0.05;
        // Rolling toward -X turns it anticlockwise about Z.
        let along = Vector::NEG_X * r * theta;
        let moved = corr.moved(Vector::Y, Vector::ZERO, anchor2, &SolverBody::default(), &body(along, Quaternion::from_rotation_z(theta)));
        assert!((moved.shift - along).length() < 1.0e-3 * r * theta, "{:?} against {along:?}", moved.shift);
        assert!(moved.normal.dot(Vector::Y) > 1.0 - 1.0e-6, "{:?}", moved.normal);
        let material = (along + Quaternion::from_rotation_z(theta) * anchor2 - anchor2).y;
        assert!((material + moved.separation).abs() < 1.0e-2 * r * theta * theta, "{material} + {}", moved.separation);
    }

    /// A ball of radius 0.1 on a floor (the floor is the first body, the normal up), spun in place
    /// about its centre: the touching point does not move, and nor does the gap.
    #[test]
    fn a_ball_spun_in_place_stays_on_the_floor() {
        let r = 0.1;
        let floor = SurfaceCurvature { dir: Vector::X, k1: 0.0, k2: 0.0, reach: Scalar::MAX };
        let ball = SurfaceCurvature { dir: Vector::X, k1: 1.0 / r, k2: 1.0 / r, reach: Scalar::MAX };
        let corr = CurvatureCorrection::new(Vector::Y, Some(floor), Some(ball)).unwrap();
        // The ball's anchor is its bottom, `r` below its centre of mass.
        let anchor2 = -Vector::Y * r;
        for theta in [0.01, 0.1, 0.5] {
            let turn = Quaternion::from_rotation_z(theta);
            let moved = turn * anchor2 - anchor2;
            let material = moved.dot(Vector::Y);
            let fix = corr.moved(Vector::Y, Vector::ZERO, anchor2, &SolverBody::default(), &body(Vector::ZERO, turn)).separation;
            let left = material + fix;
            assert!(fix < 0.0 && left >= -1.0e-6, "θ {theta}: the material gap {material}, corrected by {fix}");
            assert!(left < 0.1 * material, "θ {theta}: {left} of the material point's {material} is left");
        }
    }

    /// A ring of inner radius `ri` hanging on a bar of radius `rb` (the bar the first body below,
    /// the normal up), turned by `δ` about the touching point: it sinks into the bar by
    /// `ri·rb·δ²/(2(ri − rb))`, which the material points do not see at all.
    #[test]
    fn a_ring_pivoting_on_a_bar_sinks_into_it() {
        let (ri, rb) = (0.1, 0.02);
        let bar = SurfaceCurvature { dir: Vector::Z, k1: 0.0, k2: 1.0 / rb, reach: Scalar::MAX };
        let ring = SurfaceCurvature { dir: Vector::X, k1: -1.0 / ri, k2: 200.0, reach: Scalar::MAX };
        let corr = CurvatureCorrection::new(Vector::Y, Some(bar), Some(ring)).unwrap();
        // The ring's centre of mass is `ri` below the touching point; it turns about the point.
        let anchor2 = Vector::Y * ri;
        let delta = 0.03;
        let turn = Quaternion::from_rotation_z(delta);
        let shift = anchor2 - turn * anchor2;
        let material = (shift + turn * anchor2 - anchor2).dot(Vector::Y);
        let moved = corr.moved(Vector::Y, Vector::ZERO, anchor2, &SolverBody::default(), &body(shift, turn));
        let sinks = ri * rb * delta * delta / (2.0 * (ri - rb));
        assert!(material.abs() < 1.0e-7);
        assert!((moved.separation + sinks).abs() < 0.01 * sinks, "{} against {}", moved.separation, -sinks);
        // The touching point slides back along the bar as the ring rolls forward, by
        // `ri·rb·δ/(ri − rb)`, and the normal tips with it, toward the ring's new centre.
        let slides = ri * rb * delta / (ri - rb);
        assert!((moved.shift.x + slides).abs() < 0.01 * slides, "{:?} against {}", moved.shift, -slides);
        let tips = ri * delta / (ri - rb);
        assert!((moved.normal.x + tips).abs() < 0.01 * tips, "{:?} against {}", moved.normal, -tips);
    }

    /// A ring of inner radius `ri` slid by `t` along a bar of radius `rb` it hangs on, without
    /// turning, against the exact circles, with the ring as either body.
    #[test]
    fn a_ring_slid_along_a_bar_matches_the_circles() {
        let (ri, rb, t): (Scalar, Scalar, Scalar) = (0.04, 0.012, 0.002);
        let l = ri - rb;
        let d = (l * l + t * t).sqrt();
        let gap = l - d;
        // The touching point and the normal (bar to ring), the touching point at the origin first.
        let (c, b) = (Vector::new(t, -ri, 0.0), Vector::new(0.0, -rb, 0.0));
        let up = (b - c) / d;
        let touch = 0.5 * ((c + up * ri) + (b + up * rb));
        let bar = SurfaceCurvature { dir: Vector::Z, k1: 0.0, k2: 1.0 / rb, reach: Scalar::MAX };
        let ring = SurfaceCurvature { dir: Vector::X, k1: -1.0 / ri, k2: 150.0, reach: Scalar::MAX };
        let slid = body(Vector::X * t, Quaternion::IDENTITY);
        // The bar first: the normal up, the ring's anchor `ri` above its centre.
        let corr = CurvatureCorrection::new(Vector::Y, Some(bar), Some(ring)).unwrap();
        let m = corr.moved(Vector::Y, Vector::Y * rb, Vector::Y * ri, &SolverBody::default(), &slid);
        assert!((m.separation - gap).abs() < 0.02 * gap.abs(), "bar first: {} against {gap}", m.separation);
        assert!((m.shift - touch).length() < 0.02 * touch.length(), "bar first: {:?} against {touch:?}", m.shift);
        assert!((m.normal - up).length() < 0.02 * (up - Vector::Y).length(), "bar first: {:?} against {up:?}", m.normal);
        // The ring first: the normal down.
        let corr = CurvatureCorrection::new(-Vector::Y, Some(ring), Some(bar)).unwrap();
        let m = corr.moved(-Vector::Y, Vector::Y * ri, Vector::Y * rb, &slid, &SolverBody::default());
        assert!((m.separation - gap).abs() < 0.02 * gap.abs(), "ring first: {} against {gap}", m.separation);
        assert!((m.shift - touch).length() < 0.02 * touch.length(), "ring first: {:?} against {touch:?}", m.shift);
        assert!((m.normal + up).length() < 0.02 * (up - Vector::Y).length(), "ring first: {:?} against {:?}", m.normal, -up);
    }

    #[test]
    fn flat_on_flat_needs_nothing() {
        let flat = SurfaceCurvature { dir: Vector::X, k1: 0.0, k2: 0.0, reach: Scalar::MAX };
        assert!(CurvatureCorrection::new(Vector::Y, Some(flat), Some(flat)).is_none());
        assert!(CurvatureCorrection::new(Vector::Y, None, Some(flat)).is_none());
    }
}
