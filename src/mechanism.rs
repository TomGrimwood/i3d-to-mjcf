//! FS's kinematics: a few scalar inputs, and nodes that re-aim themselves.
//!
//! [`Mechanism::solve`] does what FS does to a vehicle each frame. Nothing
//! here decides what becomes a joint: `motion` watches this run and says.

use std::collections::HashMap;
use std::f64::consts::PI;

use glam::{DAffine3, DMat3, DVec3};

use crate::i3d::{NodeId, Scene};
use crate::math::Frame;
use crate::vehicle::{Motion, Vehicle};

/// How many times the drives run per solve: a part can depend on one later
/// in the file, and FS settles the same way over successive frames.
const PASSES: usize = 3;

/// A node's placement in its parent.
#[derive(Clone, Copy, Debug)]
pub struct Local {
    pub t: DVec3,
    pub r: DMat3,
    pub s: DVec3,
}

impl Local {
    #[must_use]
    pub fn affine(&self) -> DAffine3 {
        DAffine3::from_mat3_translation(self.r * DMat3::from_diagonal(self.s), self.t)
    }
}

/// What an input does to one node.
#[derive(Clone, Debug)]
pub enum Track {
    /// Turn about an axis of the parent frame, about `pivot` if given.
    Turn {
        node: NodeId,
        axis: DVec3,
        ratio: f64,
        pivot: Option<DVec3>,
    },
    /// Slide along an axis of the parent frame.
    Shift { node: NodeId, axis: DVec3, ratio: f64 },
    /// An animation part: interpolated over its slice of the input `0..1`.
    Keys {
        node: NodeId,
        span: [f64; 2],
        rotation: Option<[DVec3; 2]>,
        translation: Option<[DVec3; 2]>,
    },
}

impl Track {
    #[must_use]
    pub const fn node(&self) -> NodeId {
        match self {
            Self::Turn { node, .. } | Self::Shift { node, .. } | Self::Keys { node, .. } => *node,
        }
    }

    fn scaled(&self, by: f64) -> Self {
        let mut out = self.clone();
        if let Self::Turn { ratio, .. } | Self::Shift { ratio, .. } = &mut out {
            *ratio *= by;
        }
        out
    }

    fn apply(&self, q: f64, origin: f64, local: &mut [Local]) {
        match self {
            Self::Turn { node, axis, ratio, pivot } => {
                let i = node.index();
                let turn = DMat3::from_axis_angle(*axis, q * ratio);
                local[i].r = turn * local[i].r;
                // About the pivot from where the node is now: a node turned
                // by two inputs (a frame that steers and oscillates) keeps
                // the first's turn of its place.
                if let Some(p) = pivot {
                    local[i].t = *p + turn * (local[i].t - *p);
                }
            }
            Self::Shift { node, axis, ratio } => local[node.index()].t += *axis * (q * ratio),
            Self::Keys { node, span, rotation, translation } => {
                let time = q + origin;
                let width = (span[1] - span[0]).max(1e-9);
                let at = ((time - span[0]) / width).clamp(0.0, 1.0);
                let i = node.index();
                if let Some([a, b]) = rotation {
                    let e = a.lerp(*b, at) * PI / 180.0;
                    local[i].r = DMat3::from_euler(glam::EulerRot::ZYX, e.z, e.y, e.x);
                }
                if let Some([a, b]) = translation {
                    local[i].t = a.lerp(*b, at);
                }
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DofRole {
    /// An operator function, on FS's input axis if it has one.
    Tool { control: Option<String> },
    /// Free play at a component joint.
    Compliance,
    Steer,
}

/// One scalar input.
#[derive(Clone, Debug)]
pub struct Dof {
    pub name: String,
    pub role: DofRole,
    /// About the rest pose; `None` is unlimited.
    pub range: Option<[f64; 2]>,
    pub speed: f64,
    pub stiffness: f64,
    pub damping: f64,
    /// The value at rest, for an input measured from elsewhere (animation time).
    pub origin: f64,
    pub tracks: Vec<Track>,
}

/// What a part aims along.
#[derive(Clone, Copy, Debug)]
pub enum Aim {
    Point(NodeId),
    FrameZ(NodeId),
    WorldUp(NodeId),
}

/// A part and a child held a fixed distance from the reference.
#[derive(Clone, Copy, Debug)]
pub struct TwoBar {
    /// The far bar's joint on the part: what reaches the reference.
    pub elbow: NodeId,
    pub radius: f64,
    pub reach: f64,
    pub side: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct RodDrive {
    pub node: NodeId,
    pub offset: f64,
    pub start: f64,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub divide: bool,
}

/// A node FS re-places from others each frame.
#[derive(Clone, Debug)]
pub enum Drive {
    /// `delayedNode`: the same local placement as `from`.
    Copy { node: NodeId, from: NodeId },
    Aim {
        node: NodeId,
        aim: Aim,
        up: NodeId,
        /// The one parent-frame axis it may turn about.
        limited: Option<DVec3>,
        invert: bool,
        two_bar: Option<TwoBar>,
        rods: Vec<RodDrive>,
    },
}

impl Drive {
    #[must_use]
    pub const fn node(&self) -> NodeId {
        match self {
            Self::Copy { node, .. } | Self::Aim { node, .. } => *node,
        }
    }
}

/// The nodes' placements in one configuration of the inputs.
#[derive(Clone, Debug)]
pub struct Pose {
    pub local: Vec<Local>,
    pub world: Vec<DAffine3>,
}

/// A vehicle as FS moves it.
#[derive(Clone, Debug)]
pub struct Mechanism {
    pub dofs: Vec<Dof>,
    pub drives: Vec<Drive>,
    /// Each node's parent: the scene's, or for a component, its joint's.
    pub parents: Vec<Option<NodeId>>,
    rest: Vec<Local>,
    /// Parents first, every node.
    order: Vec<NodeId>,
    /// Parents first, only nodes that move or are looked at.
    active: Vec<NodeId>,
}

impl Mechanism {
    #[must_use]
    pub fn new(v: &Vehicle, s: &Scene) -> Self {
        let worlds = s.worlds();
        let mut m = Self {
            dofs: Vec::new(),
            drives: Vec::new(),
            parents: s.nodes.iter().map(|n| n.parent).collect(),
            rest: s
                .nodes
                .iter()
                .map(|n| Local { t: n.translation, r: n.rotation_matrix(), s: n.scale })
                .collect(),
            order: Vec::new(),
            active: Vec::new(),
        };
        m.link_components(v, s, &worlds);
        m.add_tools(v, s);
        m.add_steering(v, s);
        m.add_parts(v, s, &worlds);
        m.order = topological(&m.parents, None);
        let mut wanted = vec![false; s.nodes.len()];
        let mut mark = |id: NodeId, parents: &[Option<NodeId>]| {
            let mut at = Some(id);
            while let Some(n) = at {
                if std::mem::replace(&mut wanted[n.index()], true) {
                    break;
                }
                at = parents[n.index()];
            }
        };
        for dof in &m.dofs {
            for track in &dof.tracks {
                mark(track.node(), &m.parents);
            }
        }
        for drive in &m.drives {
            mark(drive.node(), &m.parents);
            match drive {
                Drive::Copy { from, .. } => mark(*from, &m.parents),
                Drive::Aim { aim, up, rods, .. } => {
                    let (Aim::Point(t) | Aim::FrameZ(t) | Aim::WorldUp(t)) = *aim;
                    mark(t, &m.parents);
                    mark(*up, &m.parents);
                    rods.iter().for_each(|r| mark(r.node, &m.parents));
                }
            }
        }
        m.active = m.order.iter().copied().filter(|n| wanted[n.index()]).collect();
        m
    }

    /// Hang each component from its joint, as FS re-places it there when a
    /// tool turns the joint's node. Free play becomes an input.
    fn link_components(&mut self, v: &Vehicle, s: &Scene, worlds: &[DAffine3]) {
        let count = v.components.len().min(s.roots.len());
        let mut placed = vec![false; count];
        if count > 0 {
            placed[0] = true;
        }
        let actors: HashMap<usize, bool> = v
            .tools
            .iter()
            .flat_map(|t| t.component_joints.iter().copied())
            .collect();
        let mut progress = true;
        while progress {
            progress = false;
            for (index, joint) in v.joints.iter().enumerate() {
                let (a, b) = (joint.a, joint.b);
                if a >= count || b >= count || placed[a] == placed[b] {
                    continue;
                }
                let (from, to) = if placed[a] { (a, b) } else { (b, a) };
                placed[to] = true;
                progress = true;
                let (root, base) = (s.roots[to], s.roots[from]);
                let named = v.node(s, &joint.node);
                let actor = joint.node_actor.as_deref().and_then(|n| v.node(s, n));
                let chosen = if actors.get(&index) == Some(&true) { actor.or(named) } else { named };
                let anchor = chosen.filter(|n| !s.is_under(*n, root)).unwrap_or(base);
                self.reparent(root, anchor, worlds);

                let pivot_world = named.map_or(worlds[root.index()], |n| worlds[n.index()]);
                let in_anchor = Frame::rigid(worlds[anchor.index()]).relative(Frame::rigid(pivot_world));
                let name = crate::rig::slug(&s.node(root).name);
                if let Some(steer) = v.articulation.filter(|a| a.joint == index) {
                    self.dofs.push(Dof {
                        name: format!("{name}_articulation"),
                        role: DofRole::Steer,
                        range: Some(steer.range),
                        speed: steer.speed,
                        stiffness: 0.0,
                        damping: 0.0,
                        origin: 0.0,
                        tracks: vec![Track::Turn {
                            node: root,
                            axis: in_anchor.rot * basis(1),
                            ratio: 1.0,
                            pivot: Some(in_anchor.pos),
                        }],
                    });
                }
                for axis in 0..3 {
                    let along = in_anchor.rot * basis(axis);
                    let limit = joint.rot_limit[axis];
                    if limit != 0.0 {
                        self.dofs.push(Dof {
                            name: format!("{name}_rot{axis}"),
                            role: DofRole::Compliance,
                            range: (limit > 0.0).then_some([-limit, limit]),
                            speed: 0.0,
                            stiffness: joint.rot_spring[axis] * 1000.0,
                            damping: joint.rot_damping[axis] * 1000.0,
                            origin: 0.0,
                            tracks: vec![Track::Turn {
                                node: root,
                                axis: along,
                                ratio: 1.0,
                                pivot: Some(in_anchor.pos),
                            }],
                        });
                    }
                    let limit = joint.trans_limit[axis];
                    if limit != 0.0 {
                        self.dofs.push(Dof {
                            name: format!("{name}_trans{axis}"),
                            role: DofRole::Compliance,
                            range: (limit > 0.0).then_some([-limit, limit]),
                            speed: 0.0,
                            stiffness: joint.trans_spring[axis] * 1000.0,
                            damping: joint.trans_damping[axis] * 1000.0,
                            origin: 0.0,
                            tracks: vec![Track::Shift { node: root, axis: along, ratio: 1.0 }],
                        });
                    }
                }
            }
        }
        // Whatever no joint reaches rides the first root.
        for &root in s.roots.iter().skip(1) {
            if self.parents[root.index()].is_none() {
                self.reparent(root, s.roots[0], worlds);
            }
        }
    }

    fn reparent(&mut self, node: NodeId, parent: NodeId, worlds: &[DAffine3]) {
        let relative = Frame::rigid(worlds[parent.index()]).relative_affine(worlds[node.index()]);
        let frame = Frame::rigid(relative);
        let m = relative.matrix3;
        self.parents[node.index()] = Some(parent);
        self.rest[node.index()] = Local {
            t: frame.pos,
            r: DMat3::from_quat(frame.rot),
            s: DVec3::new(m.x_axis.length(), m.y_axis.length(), m.z_axis.length()),
        };
    }

    fn add_tools(&mut self, v: &Vehicle, s: &Scene) {
        let mut by_node: HashMap<NodeId, usize> = HashMap::new();
        let mut speeds = Vec::new();
        for tool in &v.tools {
            let Some(motion) = &tool.motion else { continue };
            let Some(node) = v.node(s, &tool.node) else { continue };
            let n = s.node(node);
            let (range, speed, tracks, origin) = match motion {
                Motion::Rotation { axis, min, max, speed, .. } => {
                    let rest = n.rotation[*axis].to_radians();
                    let track = Track::Turn { node, axis: n.euler_axis(*axis), ratio: 1.0, pivot: None };
                    (about(*min, *max, rest), *speed, vec![track], 0.0)
                }
                Motion::Translation { axis, min, max, speed, .. } => {
                    let rest = n.translation[*axis];
                    let track = Track::Shift { node, axis: basis(*axis), ratio: 1.0 };
                    (about(*min, *max, rest), *speed, vec![track], 0.0)
                }
                Motion::Animation(name) => {
                    let Some(animation) = v.animations.get(name) else { continue };
                    let end = animation
                        .parts
                        .iter()
                        .map(|p| p.end_time)
                        .fold(0.0, f64::max)
                        .max(1e-9);
                    let tracks: Vec<Track> = animation
                        .parts
                        .iter()
                        .filter_map(|p| {
                            Some(Track::Keys {
                                node: v.node(s, &p.node)?,
                                span: [p.start_time / end, p.end_time / end],
                                rotation: p.start_rot.zip(p.end_rot).map(|(a, b)| [a, b]),
                                translation: p.start_trans.zip(p.end_trans).map(|(a, b)| [a, b]),
                            })
                        })
                        .collect();
                    (Some([0.0, 1.0]), 0.0, tracks, 0.0)
                }
            };
            if tracks.is_empty() || range.is_some_and(|[lo, hi]| hi - lo < 1e-6) {
                continue;
            }
            if let Some(delayed) = tool.delayed.as_deref().and_then(|d| v.node(s, d)) {
                self.drives.push(Drive::Copy { node: delayed, from: node });
            }
            by_node.insert(node, self.dofs.len());
            speeds.push((self.dofs.len(), speed));
            self.dofs.push(Dof {
                name: crate::rig::slug(&n.name),
                role: DofRole::Tool { control: tool.control.clone() },
                range,
                speed,
                stiffness: 0.0,
                damping: 0.0,
                origin,
                tracks,
            });
        }

        // A tool with no control of its own moves with the one naming it.
        let mut absorbed = Vec::new();
        for tool in &v.tools {
            let Some(&leader) = v.node(s, &tool.node).and_then(|n| by_node.get(&n)) else {
                continue;
            };
            for (dependent, scale) in &tool.dependents {
                let Some(&follower) = v.node(s, dependent).and_then(|n| by_node.get(&n)) else {
                    continue;
                };
                let silent = matches!(&self.dofs[follower].role, DofRole::Tool { control: None });
                if follower == leader || !silent || absorbed.contains(&follower) {
                    continue;
                }
                let (a, b) = (self.dofs[leader].speed, self.dofs[follower].speed);
                let ratio = if a.abs() > 1e-9 && b.abs() > 1e-9 { scale * b / a } else { *scale };
                let moved: Vec<Track> = self.dofs[follower].tracks.iter().map(|t| t.scaled(ratio)).collect();
                self.dofs[leader].tracks.extend(moved);
                absorbed.push(follower);
            }
        }
        absorbed.sort_unstable();
        for index in absorbed.into_iter().rev() {
            self.dofs.remove(index);
        }
    }

    /// One steering input over every steered wheel, each at its FS rate.
    fn add_steering(&mut self, v: &Vehicle, s: &Scene) {
        let Some(first) = v.wheels.iter().find(|w| w.steer_rate.abs() > 1e-6) else {
            return;
        };
        let lock = v.steer_max.unwrap_or(35f64.to_radians());
        let mut tracks = Vec::new();
        for wheel in v.wheels.iter().filter(|w| w.steer_rate.abs() > 1e-6) {
            let Some(repr) = v.node(s, &wheel.repr) else { continue };
            let ratio = wheel.steer_rate / first.steer_rate;
            tracks.push(Track::Turn { node: repr, axis: DVec3::Y, ratio, pivot: None });
            let Some(steering) = &wheel.steering else { continue };
            if let (Some(node), Some(x)) = (v.node(s, &steering.node), steering.max_trans_x) {
                tracks.push(Track::Shift { node, axis: DVec3::X, ratio: ratio * x / lock });
            }
            let rot_node = steering.rot_node.as_deref().unwrap_or(&steering.node);
            if let (Some(node), Some(y)) = (v.node(s, rot_node), steering.max_rot_y) {
                tracks.push(Track::Turn { node, axis: DVec3::Y, ratio: ratio * y / lock, pivot: None });
            }
        }
        if !tracks.is_empty() {
            self.dofs.push(Dof {
                name: "steer".to_owned(),
                role: DofRole::Steer,
                range: Some([-lock, lock]),
                speed: 0.0,
                stiffness: 0.0,
                damping: 0.0,
                origin: 0.0,
                tracks,
            });
        }
    }

    fn add_parts(&mut self, v: &Vehicle, s: &Scene, worlds: &[DAffine3]) {
        for part in &v.parts {
            let Some(node) = v.node(s, &part.node) else { continue };
            let frame = part.reference_frame.as_deref().and_then(|r| v.node(s, r));
            let point = part.reference_point.as_deref().and_then(|r| v.node(s, r));
            let aim = match (point, frame) {
                (Some(p), _) => Aim::Point(p),
                (None, Some(f)) if part.align_world_y => Aim::WorldUp(f),
                (None, Some(f)) => Aim::FrameZ(f),
                (None, None) => continue,
            };
            let to_local = worlds[node.index()].inverse();
            let two_bar = point
                .zip(part.local_reference.as_deref().and_then(|r| v.node(s, r)))
                .map(|(p, l)| {
                    let at = to_local.transform_point3(worlds[p.index()].translation);
                    let on = to_local.transform_point3(worlds[l.index()].translation);
                    TwoBar {
                        elbow: l,
                        radius: (on.y * on.y + on.z * on.z).sqrt(),
                        reach: (at - on).length(),
                        side: on.y * (at.z - on.z) - on.z * (at.y - on.y),
                    }
                });
            let rods = part
                .rods
                .iter()
                .filter_map(|rod| {
                    let id = v.node(s, &rod.node)?;
                    let at = worlds[id.index()]
                        .inverse()
                        .transform_point3(worlds[point?.index()].translation);
                    Some(RodDrive {
                        node: id,
                        offset: rod.reference_distance.unwrap_or(at.z),
                        start: s.node(id).translation.z,
                        min: rod.min_z,
                        max: rod.max_z,
                        divide: rod.divide,
                    })
                })
                .collect();
            self.drives.push(Drive::Aim {
                node,
                aim,
                up: frame.unwrap_or(node),
                limited: part.limited_axis.map(|a| s.node(node).euler_axis(a)),
                invert: part.invert_z,
                two_bar,
                rods,
            });
        }
    }

    /// Every node that an input or a drive can move.
    #[must_use]
    pub fn movers(&self) -> Vec<NodeId> {
        let mut out: Vec<NodeId> = self
            .dofs
            .iter()
            .flat_map(|d| d.tracks.iter().map(Track::node))
            .collect();
        for drive in &self.drives {
            out.push(drive.node());
            if let Drive::Aim { rods, .. } = drive {
                out.extend(rods.iter().map(|r| r.node));
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        Pose {
            local: self.rest.clone(),
            world: vec![DAffine3::IDENTITY; self.rest.len()],
        }
    }

    /// Place the moving nodes for inputs `q`, as FS would.
    pub fn solve(&self, q: &[f64], pose: &mut Pose) {
        pose.local.copy_from_slice(&self.rest);
        for (dof, &value) in self.dofs.iter().zip(q) {
            for track in &dof.tracks {
                track.apply(value, dof.origin, &mut pose.local);
            }
        }
        self.refresh(&self.active, pose);
        for _ in 0..PASSES {
            for drive in &self.drives {
                self.apply(drive, pose);
                self.refresh(&self.active, pose);
            }
        }
    }

    /// [`Self::solve`], with every node's world placement filled in.
    pub fn solve_all(&self, q: &[f64], pose: &mut Pose) {
        self.solve(q, pose);
        self.refresh(&self.order, pose);
    }

    fn refresh(&self, nodes: &[NodeId], pose: &mut Pose) {
        for &n in nodes {
            let local = pose.local[n.index()].affine();
            pose.world[n.index()] = match self.parents[n.index()] {
                Some(p) => pose.world[p.index()] * local,
                None => local,
            };
        }
    }

    fn apply(&self, drive: &Drive, pose: &mut Pose) {
        match drive {
            Drive::Copy { node, from } => {
                let source = pose.local[from.index()];
                let target = &mut pose.local[node.index()];
                target.t = source.t;
                target.r = source.r;
            }
            Drive::Aim { node, aim, up, limited, invert, two_bar, rods } => {
                let at = pose.world[node.index()];
                let reference = match aim {
                    Aim::Point(p) => Some(pose.world[p.index()].translation),
                    _ => None,
                };
                let mut dir = match (aim, reference) {
                    (Aim::Point(_), Some(point)) => match two_bar {
                        Some(bar) => {
                            let local = at.inverse().transform_point3(point);
                            circle_hit(*bar, local.y, local.z)
                                .map_or(DVec3::ZERO, |(y, z)| at.transform_vector3(DVec3::new(0.0, y, z)))
                        }
                        None => point - at.translation,
                    },
                    (Aim::FrameZ(f), _) => pose.world[f.index()].transform_vector3(DVec3::Z),
                    (Aim::WorldUp(f), _) => {
                        let frame = pose.world[f.index()];
                        let mut l = frame.inverse().transform_vector3(DVec3::Y);
                        l.z = l.z.abs();
                        frame.transform_vector3(l)
                    }
                    _ => DVec3::ZERO,
                };
                if *invert {
                    dir = -dir;
                }
                if let Some(dir) = dir.try_normalize() {
                    let up_dir = pose.world[up.index()].transform_vector3(DVec3::Y);
                    let parent = self.parents[node.index()]
                        .map_or(DMat3::IDENTITY, |p| DMat3::from_quat(Frame::rigid(pose.world[p.index()]).rot));
                    set_direction(&mut pose.local[node.index()], parent, dir, up_dir, *limited);
                    let local = pose.local[node.index()].affine();
                    pose.world[node.index()] = match self.parents[node.index()] {
                        Some(p) => pose.world[p.index()] * local,
                        None => local,
                    };
                }
                if let (Some(point), false) = (reference, rods.is_empty()) {
                    let mut z = pose.world[node.index()].inverse().transform_point3(point).z;
                    let divider = rods.iter().filter(|r| r.divide).count().max(1) as f64;
                    for rod in rods {
                        let mut value = z - rod.offset;
                        if rod.divide {
                            value /= divider;
                        }
                        if let Some(min) = rod.min {
                            value = value.max(min);
                        }
                        if let Some(max) = rod.max {
                            value = value.min(max);
                        }
                        if !rod.divide {
                            z -= value - rod.start;
                        }
                        pose.local[rod.node.index()].t.z = value;
                    }
                }
            }
        }
    }
}

/// Where a two-bar's far joint lands in the part's YZ plane, on its side.
fn circle_hit(bar: TwoBar, y: f64, z: f64) -> Option<(f64, f64)> {
    let d = (y * y + z * z).sqrt();
    if d < 1e-9 || d > bar.radius + bar.reach || d < (bar.radius - bar.reach).abs() {
        return None;
    }
    let a = (bar.radius * bar.radius - bar.reach * bar.reach + d * d) / (2.0 * d);
    let h = (bar.radius * bar.radius - a * a).max(0.0).sqrt();
    let (mid_y, mid_z) = (a * y / d, a * z / d);
    let (off_y, off_z) = (h * z / d, -h * y / d);
    let first = (mid_y + off_y, mid_z + off_z);
    let second = (mid_y - off_y, mid_z - off_z);
    let side = |p: (f64, f64)| p.0 * (z - p.1) - p.1 * (y - p.0);
    Some(if (side(first) < 0.0) == (bar.side < 0.0) { first } else { second })
}

/// Point a node's Z along `dir` with its Y toward `up`; or, pinned to one
/// axis, turn it about that axis as far toward `dir` as it can go.
fn set_direction(local: &mut Local, parent: DMat3, dir: DVec3, up: DVec3, limited: Option<DVec3>) {
    let in_parent = parent.transpose() * dir;
    if let Some(axis) = limited {
        let axis = axis.normalize();
        let flat = |v: DVec3| v - axis * v.dot(axis);
        let (Some(from), Some(to)) = (
            flat(local.r * DVec3::Z).try_normalize(),
            flat(in_parent).try_normalize(),
        ) else {
            return;
        };
        let angle = from.cross(to).dot(axis).atan2(from.dot(to));
        local.r = DMat3::from_axis_angle(axis, angle) * local.r;
        return;
    }
    let up = parent.transpose() * up;
    let Some(x) = up.cross(in_parent).try_normalize() else { return };
    local.r = DMat3::from_cols(x, in_parent.cross(x), in_parent);
}

fn basis(axis: usize) -> DVec3 {
    match axis {
        0 => DVec3::X,
        1 => DVec3::Y,
        _ => DVec3::Z,
    }
}

fn about(min: Option<f64>, max: Option<f64>, rest: f64) -> Option<[f64; 2]> {
    let (lo, hi) = (min? - rest, max? - rest);
    Some([lo.min(hi), lo.max(hi)])
}

/// Parents before children.
fn topological(parents: &[Option<NodeId>], only: Option<&[bool]>) -> Vec<NodeId> {
    let mut children: Vec<Vec<NodeId>> = vec![Vec::new(); parents.len()];
    let mut stack = Vec::new();
    for (i, parent) in parents.iter().enumerate() {
        let id = NodeId(u32::try_from(i).unwrap_or(u32::MAX));
        match parent {
            Some(p) => children[p.index()].push(id),
            None => stack.push(id),
        }
    }
    let mut out = Vec::with_capacity(parents.len());
    while let Some(id) = stack.pop() {
        if only.is_none_or(|o| o[id.index()]) {
            out.push(id);
        }
        stack.extend(children[id.index()].iter().copied());
    }
    out
}
