//! What the mechanism does: run it through each input's range and read the
//! joint off each node's motion.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use glam::{DQuat, DVec3};

use crate::i3d::NodeId;
use crate::math::Frame;
use crate::mechanism::{Mechanism, Pose};

/// Points sampled along each input.
const SAMPLES: usize = 24;
/// How far an unlimited input is swept, radians or metres.
const FREE_SWEEP: f64 = PI * 0.9;
const STILL_ANGLE: f64 = 1e-4;
const STILL_DISTANCE: f64 = 1e-4;
/// Worst misfit for a motion to count as one axis: 1.5 degrees, and metres.
const AXIS_ERROR: f64 = 0.026;
const POINT_ERROR: f64 = 5e-3;
/// Worst error of a polynomial follower, in radians or metres.
const FIT_ERROR: f64 = 2e-3;

/// How a node moves relative to its parent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Hinge { axis: DVec3, pivot: DVec3 },
    Slide { axis: DVec3 },
    /// Turns about no one axis.
    Ball { pivot: DVec3 },
}

/// One moving node. Vectors are world, at the rest pose.
#[derive(Clone, Debug)]
pub struct Moved {
    pub node: NodeId,
    pub kind: Kind,
    pub range: [f64; 2],
    /// Inputs that move it, each with `(input, joint value)` samples.
    pub drivers: BTreeMap<usize, Vec<(f64, f64)>>,
}

/// The mechanism at rest, and everything that moves in it.
#[derive(Clone, Debug)]
pub struct Observation {
    pub rest: Pose,
    pub moved: Vec<Moved>,
}

/// Motion of `node` relative to rest, in its parent's frame.
fn delta(m: &Mechanism, node: NodeId, pose: &Pose, rest: Frame) -> Frame {
    let parent = m.parents[node.index()].map_or(Frame::IDENTITY, |p| Frame::rigid(pose.world[p.index()]));
    let now = parent.relative(Frame::rigid(pose.world[node.index()]));
    let rot = (now.rot * rest.rot.conjugate()).normalize();
    Frame { rot, pos: now.pos - rot * rest.pos }
}

/// A rotation as `(axis, angle)` with the angle in `-π..π`.
fn axis_angle(q: DQuat) -> (DVec3, f64) {
    let (axis, mut angle) = q.to_axis_angle();
    if angle > PI {
        angle -= 2.0 * PI;
    }
    (axis, angle)
}

/// The point a rotation-plus-shift leaves in place.
fn fixed_point(axis: DVec3, angle: f64, shift: DVec3) -> DVec3 {
    let flat = shift - axis * shift.dot(axis);
    (flat + axis.cross(flat) / (angle * 0.5).tan()) * 0.5
}

/// Read one node's joint off its samples: one axis if that explains them
/// to within [`AXIS_ERROR`] and [`POINT_ERROR`], else a ball.
fn classify(deltas: &[Frame]) -> Option<(LocalKind, Vec<f64>)> {
    let ball = || Some((LocalKind::Ball, vec![0.0; deltas.len()]));
    let (mut turn, mut best_angle, mut best) = (DVec3::ZERO, 0.0, None);
    let mut far_shift = DVec3::ZERO;
    for d in deltas {
        let (axis, angle) = axis_angle(d.rot);
        // One direction for the axis, so samples either side of rest add up.
        let along = if turn.dot(axis) < 0.0 { -axis } else { axis };
        turn += along * angle.abs();
        if angle.abs() > best_angle {
            best_angle = angle.abs();
            best = Some((axis, angle, d.pos));
        }
        if d.pos.length() > far_shift.length() {
            far_shift = d.pos;
        }
    }
    if best_angle < STILL_ANGLE {
        let far = far_shift.length();
        if far < STILL_DISTANCE {
            return None;
        }
        let axis = far_shift / far;
        let values: Vec<f64> = deltas.iter().map(|d| d.pos.dot(axis)).collect();
        let straight = deltas
            .iter()
            .zip(&values)
            .all(|(d, v)| (d.pos - axis * *v).length() < POINT_ERROR);
        return if straight { Some((LocalKind::Slide { axis }, values)) } else { ball() };
    }
    let (first, angle, shift) = best?;
    let axis = turn.try_normalize().unwrap_or(first);
    let angle = angle * first.dot(axis).signum();
    let pivot = fixed_point(axis, angle, shift);
    let mut values = Vec::with_capacity(deltas.len());
    for d in deltas {
        let (a, v) = axis_angle(d.rot);
        let signed = if v.abs() < STILL_ANGLE { 0.0 } else { v * a.dot(axis).signum() };
        let about = DQuat::from_axis_angle(axis, signed);
        let (_, off_axis) = axis_angle((d.rot * about.conjugate()).normalize());
        let expected = pivot - about * pivot;
        if off_axis.abs() > AXIS_ERROR || (d.pos - expected).length() > POINT_ERROR {
            return ball();
        }
        values.push(signed);
    }
    Some((LocalKind::Hinge { axis, pivot }, values))
}

/// A [`Kind`] in the parent's frame.
#[derive(Clone, Copy, Debug)]
enum LocalKind {
    Hinge { axis: DVec3, pivot: DVec3 },
    Slide { axis: DVec3 },
    Ball,
}

/// Sweep every input and record what moves.
#[must_use]
pub fn observe(m: &Mechanism) -> Observation {
    let zero = vec![0.0; m.dofs.len()];
    let mut pose = m.pose();
    m.solve_all(&zero, &mut pose);
    let rest = pose.clone();
    let movers = m.movers();
    let frames: Vec<Frame> = movers
        .iter()
        .map(|&n| {
            let parent = m.parents[n.index()].map_or(Frame::IDENTITY, |p| Frame::rigid(rest.world[p.index()]));
            parent.relative(Frame::rigid(rest.world[n.index()]))
        })
        .collect();

    // Per mover: all deltas in order, and which input each came from.
    let mut series: Vec<Vec<Frame>> = vec![Vec::new(); movers.len()];
    let mut inputs: Vec<(usize, f64)> = Vec::new();
    let mut q = zero;
    for (d, dof) in m.dofs.iter().enumerate() {
        let [lo, hi] = dof.range.unwrap_or([-FREE_SWEEP, FREE_SWEEP]);
        for i in 0..=SAMPLES {
            let value = lo + (hi - lo) * i as f64 / SAMPLES as f64;
            q[d] = value;
            m.solve(&q, &mut pose);
            inputs.push((d, value));
            for (k, &node) in movers.iter().enumerate() {
                series[k].push(delta(m, node, &pose, frames[k]));
            }
        }
        q[d] = 0.0;
    }

    let mut moved = Vec::new();
    for (k, &node) in movers.iter().enumerate() {
        let Some((kind, values)) = classify(&series[k]) else {
            continue;
        };
        let parent = m.parents[node.index()].map_or(Frame::IDENTITY, |p| Frame::rigid(rest.world[p.index()]));
        let inputs_own = m.dofs.iter().filter(|d| d.tracks.iter().any(|t| t.node() == node)).count();
        if (matches!(kind, LocalKind::Ball) || inputs_own > 1)
            && let Some(split) = per_input(m, node, &series[k], &inputs, parent)
        {
            moved.extend(split.into_iter().map(|(kind, range, dof, samples)| Moved {
                node,
                kind,
                range,
                drivers: BTreeMap::from([(dof, samples)]),
            }));
            continue;
        }
        let origin = Frame::rigid(rest.world[node.index()]).pos;
        let kind = match kind {
            LocalKind::Hinge { axis, pivot } => Kind::Hinge {
                axis: parent.rot * axis,
                pivot: parent.point(pivot),
            },
            LocalKind::Slide { axis } => Kind::Slide { axis: parent.rot * axis },
            LocalKind::Ball => Kind::Ball { pivot: origin },
        };
        let mut drivers: BTreeMap<usize, Vec<(f64, f64)>> = BTreeMap::new();
        for (i, frame) in series[k].iter().enumerate() {
            let (dof, input) = inputs[i];
            drivers.entry(dof).or_default();
            let (_, angle) = axis_angle(frame.rot);
            if angle.abs() > STILL_ANGLE || frame.pos.length() > STILL_DISTANCE {
                drivers.get_mut(&dof).expect("just added").push((input, values[i]));
            }
        }
        drivers.retain(|_, s| !s.is_empty());
        for (dof, samples) in &mut drivers {
            let all: Vec<(f64, f64)> = inputs
                .iter()
                .zip(&values)
                .filter(|((d, _), _)| d == dof)
                .map(|((_, x), y)| (*x, *y))
                .collect();
            *samples = all;
        }
        let low = values.iter().copied().fold(0.0, f64::min);
        let high = values.iter().copied().fold(0.0, f64::max);
        moved.push(Moved { node, kind, range: [low, high], drivers });
    }
    Observation { rest, moved }
}

/// A node no one axis explains, or one several inputs turn themselves, read
/// input by input: a component joint free
/// about several axes (an articulated frame that steers and oscillates, an
/// axle that pitches and rolls) is one hinge or slide per free axis, each
/// moved by its own input alone, where a ball would lose their stops.
/// `None` unless every input that moves it turns or shifts it itself, along
/// one axis: a part that only follows them (a ram aimed across the joint)
/// stays a ball.
fn per_input(
    m: &Mechanism,
    node: NodeId,
    deltas: &[Frame],
    inputs: &[(usize, f64)],
    parent: Frame,
) -> Option<Vec<(Kind, [f64; 2], usize, Vec<(f64, f64)>)>> {
    let mut dofs: Vec<usize> = inputs.iter().map(|i| i.0).collect();
    dofs.dedup();
    let mut out = Vec::new();
    for dof in dofs {
        let picked: Vec<usize> = (0..inputs.len()).filter(|&i| inputs[i].0 == dof).collect();
        let still = picked.iter().all(|&i| {
            let (_, angle) = axis_angle(deltas[i].rot);
            angle.abs() < STILL_ANGLE && deltas[i].pos.length() < STILL_DISTANCE
        });
        if still {
            continue;
        }
        if !m.dofs[dof].tracks.iter().any(|t| t.node() == node) {
            return None;
        }
        let slice: Vec<Frame> = picked.iter().map(|&i| deltas[i]).collect();
        let Some((kind, values)) = classify(&slice) else { continue };
        let kind = match kind {
            LocalKind::Hinge { axis, pivot } => Kind::Hinge { axis: parent.rot * axis, pivot: parent.point(pivot) },
            LocalKind::Slide { axis } => Kind::Slide { axis: parent.rot * axis },
            LocalKind::Ball => return None,
        };
        let low = values.iter().copied().fold(0.0, f64::min);
        let high = values.iter().copied().fold(0.0, f64::max);
        let samples = picked.iter().zip(&values).map(|(&i, &v)| (inputs[i].1, v)).collect();
        out.push((kind, [low, high], dof, samples));
    }
    (out.len() > 1).then_some(out)
}

/// `y = c₁x + c₂x² + c₃x³ + c₄x⁴` through the origin, if that fits within
/// [`FIT_ERROR`].
#[must_use]
pub fn fit_polynomial(points: &[(f64, f64)]) -> Option<[f64; 4]> {
    let span = points.iter().map(|p| p.0.abs()).fold(0.0, f64::max);
    if span < 1e-9 {
        return None;
    }
    let mut a = [[0.0; 5]; 4];
    for &(x, y) in points {
        let u = x / span;
        let powers = [u, u * u, u * u * u, u * u * u * u];
        for row in 0..4 {
            for (col, power) in powers.iter().enumerate() {
                a[row][col] += powers[row] * power;
            }
            a[row][4] += powers[row] * y;
        }
    }
    for pivot in 0..4 {
        let best = (pivot..4).max_by(|&i, &j| a[i][pivot].abs().total_cmp(&a[j][pivot].abs()))?;
        a.swap(pivot, best);
        if a[pivot][pivot].abs() < 1e-12 {
            return None;
        }
        for row in 0..4 {
            if row != pivot {
                let factor = a[row][pivot] / a[pivot][pivot];
                let source = a[pivot];
                for (cell, value) in a[row].iter_mut().zip(source).skip(pivot) {
                    *cell -= factor * value;
                }
            }
        }
    }
    let scaled: [f64; 4] = std::array::from_fn(|i| a[i][4] / a[i][i]);
    let c = [
        scaled[0] / span,
        scaled[1] / span.powi(2),
        scaled[2] / span.powi(3),
        scaled[3] / span.powi(4),
    ];
    let fits = points.iter().all(|&(x, y)| {
        let value = x * (c[0] + x * (c[1] + x * (c[2] + x * c[3])));
        (value - y).abs() <= FIT_ERROR
    });
    fits.then_some(c)
}
