//! From what moves to a [`Rig`]: **a node is a body if the mechanism moves
//! it relative to its parent; everything else is geometry on the nearest
//! body above it.**

use std::collections::{BTreeMap, HashMap};

use anyhow::{Result, ensure};
use glam::{DAffine3, DVec3};

use super::{
    Actuator, ActuatorKind, Body, Closure, Coupling, Geom, GeomShape, Inertial, Joint, JointKind,
    JointRole, Material, Mesh, Rig, Site, slug,
};
use crate::Options;
use crate::art::{self, Piece};
use crate::i3d::{NodeId, Scene, Shapes};
use crate::math::{Frame, affine_z_up, z_up};
use crate::mechanism::{Aim, Dof, DofRole, Drive, Mechanism};
use crate::motion::{Kind, Observation, fit_polynomial, observe};
use crate::vehicle::{Vehicle, resolve_file};

/// Below this a triangle set is a placeholder.
const MIN_AREA: f64 = 1e-8;
/// Thinnest extent counted when sharing mass by volume, metres.
const MIN_THICKNESS: f64 = 0.02;
/// A hull flatter than this cannot be compiled, metres.
const MIN_HULL_DEPTH: f64 = 1e-3;
/// How firmly an actuator holds, as a natural frequency, rad/s.
const SERVO_RATE: f64 = 8.0;

/// Build the rig of a vehicle whose scene is already posed.
///
/// # Errors
/// The scene has no roots.
pub fn build(vehicle: &Vehicle, scene: &Scene, shapes: &Shapes, options: &Options) -> Result<Rig> {
    ensure!(!scene.roots.is_empty(), "{} has no nodes", scene.path.display());
    let mechanism = Mechanism::new(vehicle, scene);
    let observed = observe(&mechanism);
    Ok(Builder::new(vehicle, scene, shapes, options, &mechanism, &observed).run())
}

struct Builder<'a> {
    v: &'a Vehicle,
    s: &'a Scene,
    shapes: &'a Shapes,
    o: &'a Options,
    m: &'a Mechanism,
    seen: &'a Observation,
    world: Vec<DAffine3>,
    frames: Vec<Frame>,
    /// A hidden driver node rides its visible twin.
    twin: HashMap<NodeId, NodeId>,
    is_body: Vec<bool>,
    index: HashMap<NodeId, usize>,
    names: BTreeMap<String, usize>,
}

/// One drawn shape's share of a body, for sharing out mass.
struct Chunk {
    body: usize,
    component: usize,
    min: DVec3,
    max: DVec3,
}

#[derive(Default)]
struct Buffer {
    positions: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    faces: Vec<[u32; 3]>,
    has_uv: bool,
}

impl<'a> Builder<'a> {
    fn new(
        v: &'a Vehicle,
        s: &'a Scene,
        shapes: &'a Shapes,
        o: &'a Options,
        m: &'a Mechanism,
        seen: &'a Observation,
    ) -> Self {
        let world: Vec<DAffine3> = seen.rest.world.iter().copied().map(affine_z_up).collect();
        let frames = world.iter().copied().map(Frame::rigid).collect();
        let twin = m
            .drives
            .iter()
            .filter_map(|d| match d {
                Drive::Copy { node, from } => Some((*from, *node)),
                Drive::Aim { .. } => None,
            })
            .collect();
        let mut is_body = vec![false; s.nodes.len()];
        is_body[s.roots[0].index()] = true;
        let mut b = Self {
            v,
            s,
            shapes,
            o,
            m,
            seen,
            world,
            frames,
            twin,
            is_body,
            index: HashMap::new(),
            names: BTreeMap::new(),
        };
        for moved in &seen.moved {
            if !b.twin.contains_key(&moved.node) {
                b.is_body[moved.node.index()] = true;
            }
        }
        for wheel in &v.wheels {
            let drive = wheel.drive.as_deref().or(Some(wheel.repr.as_str()));
            if let Some(id) = drive.and_then(|d| v.node(s, d)) {
                b.is_body[id.index()] = true;
            }
        }
        b
    }

    fn frame(&self, id: NodeId) -> Frame {
        self.frames[id.index()]
    }

    /// The body a node rides on.
    fn owner(&self, mut id: NodeId) -> NodeId {
        for _ in 0..=self.s.nodes.len() {
            if self.is_body[id.index()] {
                return id;
            }
            if let Some(&to) = self.twin.get(&id) {
                id = to;
                continue;
            }
            match self.m.parents[id.index()] {
                Some(parent) => id = parent,
                None => break,
            }
        }
        self.s.roots[0]
    }

    fn parent_body(&self, id: NodeId) -> NodeId {
        self.m.parents[id.index()].map_or(self.s.roots[0], |p| self.owner(p))
    }

    fn unique(&mut self, wanted: &str) -> String {
        let base = slug(wanted);
        let count = self.names.entry(base.clone()).or_insert(0);
        *count += 1;
        if *count == 1 { base } else { format!("{base}_{}", *count - 1) }
    }

    fn run(mut self) -> Rig {
        let mut rig = Rig { name: slug(&self.v.name), ..Rig::default() };
        self.bodies(&mut rig);
        self.joints(&mut rig);
        let chunks = self.geometry(&mut rig);
        self.masses(&mut rig, &chunks);
        self.tyres(&mut rig);
        self.sites(&mut rig);
        self.actuators(&mut rig);
        rig
    }

    fn bodies(&mut self, rig: &mut Rig) {
        let root = self.s.roots[0];
        let mut children: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
        for raw in 0..self.s.nodes.len() {
            let id = NodeId(raw as u32);
            if self.is_body[raw] && id != root {
                children.entry(self.parent_body(id)).or_default().push(id);
            }
        }
        let mut order = vec![root];
        let mut next = 0;
        while next < order.len() {
            if let Some(kids) = children.get(&order[next]) {
                order.extend(kids.iter().copied());
            }
            next += 1;
        }
        self.index = order.iter().enumerate().map(|(i, n)| (*n, i)).collect();
        for &id in &order {
            let wanted = if id == root { "root" } else { &self.s.node(id).name };
            let name = self.unique(wanted);
            let parent = (id != root).then(|| self.index[&self.parent_body(id)]);
            rig.bodies.push(Body {
                name,
                node: Some(id),
                parent,
                frame: self.frame(id),
                joints: Vec::new(),
                inertial: None,
                geoms: Vec::new(),
                sites: Vec::new(),
            });
        }
    }

    /// The node an input acts on most directly, whose joint speaks for it.
    fn leader_of(&self, dof: &Dof) -> Option<NodeId> {
        dof.tracks.iter().find_map(|t| {
            let node = t.node();
            let node = self.twin.get(&node).copied().unwrap_or(node);
            self.seen.moved.iter().any(|m| m.node == node).then_some(node)
        })
    }

    fn joints(&mut self, rig: &mut Rig) {
        let leaders: Vec<Option<NodeId>> = self.m.dofs.iter().map(|d| self.leader_of(d)).collect();
        let rods: BTreeMap<NodeId, NodeId> = self
            .m
            .drives
            .iter()
            .filter_map(|d| match d {
                Drive::Aim { node, rods, .. } => Some(rods.iter().map(|r| (r.node, *node))),
                Drive::Copy { .. } => None,
            })
            .flatten()
            .collect();

        // First pass: every joint, named for its body.
        let mut joint_of: HashMap<NodeId, String> = HashMap::new();
        let mut joint_of_input: HashMap<(NodeId, usize), String> = HashMap::new();
        for moved in &self.seen.moved {
            let Some(&body) = self.index.get(&moved.node) else { continue };
            let name = &rig.bodies[body].name;
            let (kind, pos, axis, suffix) = match moved.kind {
                Kind::Hinge { axis, pivot } => (JointKind::Hinge, pivot, axis, "hinge"),
                Kind::Slide { axis } => (JointKind::Slide, self.frame(moved.node).pos, axis, "slide"),
                Kind::Ball { pivot } => (JointKind::Ball, pivot, DVec3::Z, "ball"),
            };
            let (pos, axis) = self.to_z_up(pos, axis);
            // A node moved by several inputs, one axis each, is one joint per input.
            let alone = self.seen.moved.iter().filter(|m| m.node == moved.node).count() > 1;
            let own = moved.drivers.keys().next().copied().filter(|_| alone);
            let joint_name = match own {
                Some(dof) => self.unique(&self.m.dofs[dof].name.clone()),
                None => format!("{name}_{suffix}"),
            };
            let led = own.or_else(|| leaders.iter().position(|l| *l == Some(moved.node)));
            let (role, range, speed, stiffness, damping) = match led.map(|d| &self.m.dofs[d]) {
                Some(dof) => {
                    let role = match &dof.role {
                        DofRole::Tool { control } => JointRole::Tool { control: control.clone() },
                        DofRole::Compliance => JointRole::Compliance,
                        DofRole::Steer => JointRole::Steer,
                    };
                    let range = dof.range.map(|_| moved.range);
                    (role, range, dof.speed, dof.stiffness, dof.damping)
                }
                None if rods.contains_key(&moved.node) => {
                    (JointRole::Rod, Some(moved.range), 0.0, 0.0, 0.0)
                }
                None => (JointRole::Follower, Some(moved.range), 0.0, 0.0, 0.0),
            };
            let range = if kind == JointKind::Ball { None } else { range };
            joint_of.entry(moved.node).or_insert_with(|| joint_name.clone());
            if let Some(dof) = own {
                joint_of_input.insert((moved.node, dof), joint_name.clone());
            }
            rig.bodies[body].joints.push(Joint {
                name: joint_name,
                kind,
                role,
                pos,
                axis,
                range,
                stiffness,
                damping,
                speed,
            });
        }

        // Second pass: tie each follower to its input.
        let mut closed = Vec::new();
        for moved in &self.seen.moved {
            let Some(name) = joint_of.get(&moved.node) else { continue };
            if leaders.contains(&Some(moved.node)) {
                continue;
            }
            let tie = (moved.drivers.len() == 1 && !matches!(moved.kind, Kind::Ball { .. }))
                .then(|| moved.drivers.iter().next())
                .flatten()
                .and_then(|(&dof, samples)| {
                    let leader = leaders[dof]?;
                    let reference = self.seen.moved.iter().find(|m| m.node == leader && m.drivers.contains_key(&dof))?;
                    let leader_samples = reference.drivers.get(&dof)?;
                    let pairs: Vec<(f64, f64)> = leader_samples
                        .iter()
                        .zip(samples)
                        .map(|(a, b)| (a.1, b.1))
                        .collect();
                    let name = joint_of_input.get(&(leader, dof)).or_else(|| joint_of.get(&leader))?;
                    Some((name.clone(), fit_polynomial(&pairs)?))
                });
            match tie {
                Some((leader, poly)) => rig.couplings.push(Coupling {
                    leader,
                    follower: name.clone(),
                    poly,
                }),
                None => closed.push(moved.node),
            }
        }
        self.close(rig, &closed);

        // Wheels turn on their own axle, whatever else moves them.
        for wheel in &self.v.wheels {
            let drive = wheel.drive.as_deref().unwrap_or(&wheel.repr);
            let Some(id) = self.v.node(self.s, drive) else { continue };
            let Some(&body) = self.index.get(&id) else { continue };
            let frame = self.frame(id);
            let name = format!("{}_spin", rig.bodies[body].name);
            rig.bodies[body].joints.push(Joint {
                name,
                kind: JointKind::Hinge,
                role: JointRole::Spin,
                pos: frame.pos,
                axis: frame.rot * z_up(DVec3::X),
                range: None,
                stiffness: 0.0,
                damping: 0.0,
                speed: 0.0,
            });
        }
    }

    /// World-frame vectors from the FS-axis observation into Z-up.
    fn to_z_up(&self, pos: DVec3, axis: DVec3) -> (DVec3, DVec3) {
        (z_up(pos), z_up(axis).try_normalize().unwrap_or(DVec3::Z))
    }

    /// Parts no single input explains get a real loop: a point constraint
    /// at their reference point, through their rod if they have one.
    /// A two-bar's far bar is a fixed length from its elbow to the reference,
    /// so the loop closes rigidly at its tip, and the far bar's own aim at the
    /// same point is that closure, not another.
    fn close(&mut self, rig: &mut Rig, nodes: &[NodeId]) {
        let elbows: Vec<(usize, NodeId)> = self
            .m
            .drives
            .iter()
            .filter_map(|d| match d {
                Drive::Aim { aim: Aim::Point(target), two_bar: Some(bar), .. } => {
                    Some((*self.index.get(&self.owner(bar.elbow))?, *target))
                }
                _ => None,
            })
            .collect();
        for drive in &self.m.drives {
            let Drive::Aim { node, aim: Aim::Point(target), rods, two_bar, .. } = drive else {
                continue;
            };
            let on_rod = rods.iter().any(|r| nodes.contains(&r.node));
            if !nodes.contains(node) && !on_rod {
                continue;
            }
            let Some(&part) = self.index.get(node) else { continue };
            let Some(&other) = self.index.get(&self.owner(*target)) else { continue };
            let anchor = self.world[target.index()].translation;
            let elbow = two_bar.and_then(|bar| self.index.get(&self.owner(bar.elbow)).copied());
            if two_bar.is_none() && rods.is_empty() && elbows.contains(&(part, *target)) {
                continue;
            }
            let body = match rods.last().and_then(|r| self.index.get(&r.node)) {
                Some(&rod) => rod,
                None if two_bar.is_some() => elbow.unwrap_or(part),
                None => {
                    let frame = rig.bodies[part].frame;
                    let name = self.unique(&format!("{}_aim", rig.bodies[part].name));
                    let axis = (anchor - frame.pos).try_normalize().unwrap_or(DVec3::Z);
                    rig.bodies.push(Body {
                        joints: vec![Joint {
                            name: format!("{name}_slide"),
                            kind: JointKind::Slide,
                            role: JointRole::Rod,
                            pos: frame.pos,
                            axis,
                            range: None,
                            stiffness: 0.0,
                            damping: 0.0,
                            speed: 0.0,
                        }],
                        name,
                        node: None,
                        parent: Some(part),
                        frame,
                        inertial: None,
                        geoms: Vec::new(),
                        sites: Vec::new(),
                    });
                    rig.bodies.len() - 1
                }
            };
            if body != other {
                rig.closures.push(Closure { body, other, anchor });
            }
        }
    }

    fn geometry(&mut self, rig: &mut Rig) -> Vec<Chunk> {
        let roots: HashMap<NodeId, usize> = self.s.roots.iter().enumerate().map(|(i, r)| (*r, i)).collect();
        let mut buffers: BTreeMap<(NodeId, Option<u32>), Buffer> = BTreeMap::new();
        let mut chunks = Vec::new();
        for piece in art::gather(self.s, self.shapes, &self.world) {
            let owner = self.owner(piece.home);
            let Some(&body) = self.index.get(&owner) else { continue };
            let frame = self.frame(owner);
            if piece.collision {
                if self.s.node(piece.node).collides {
                    self.collision(rig, body, frame, &piece);
                }
                continue;
            }
            let buffer = buffers.entry((owner, piece.material)).or_default();
            let base = buffer.positions.len() as u32;
            let (mut min, mut max) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
            for p in &piece.positions {
                let at = frame.local_point(*p);
                min = min.min(at);
                max = max.max(at);
                buffer.positions.push([at.x as f32, at.y as f32, at.z as f32]);
            }
            if piece.uvs.is_empty() {
                buffer.uvs.resize(buffer.positions.len(), [0.0, 0.0]);
            } else {
                buffer.has_uv = true;
                buffer.uvs.extend_from_slice(&piece.uvs);
            }
            buffer.faces.extend(piece.faces.iter().map(|f| f.map(|i| i + base)));
            // FS weighs wheels and loaded parts apart from their component; a
            // merged shape's piece belongs to the component of its bone.
            if piece.node.index() < self.s.own_nodes {
                let component = roots
                    .get(&self.s.root_of(piece.home))
                    .copied()
                    .unwrap_or(0)
                    .min(self.v.components.len().saturating_sub(1));
                chunks.push(Chunk { body, component, min, max });
            }
        }

        let mut materials: HashMap<u32, usize> = HashMap::new();
        for ((owner, material), buffer) in buffers {
            let Some(&body) = self.index.get(&owner) else { continue };
            // MuJoCo wants at least a tetrahedron's worth of vertices.
            if buffer.positions.len() < 4 || area(&buffer) < MIN_AREA {
                continue;
            }
            let material = material.and_then(|m| self.material(rig, &mut materials, m));
            let label = material.map_or("plain", |m| rig.materials[m].name.as_str());
            let name = format!("{}__{label}", rig.bodies[body].name);
            rig.meshes.push(Mesh {
                name,
                uvs: if buffer.has_uv { buffer.uvs } else { Vec::new() },
                positions: buffer.positions,
                faces: buffer.faces,
            });
            rig.bodies[body].geoms.push(Geom {
                shape: GeomShape::Mesh(rig.meshes.len() - 1),
                material,
                collision: false,
            });
        }
        chunks
    }

    fn material(&self, rig: &mut Rig, seen: &mut HashMap<u32, usize>, id: u32) -> Option<usize> {
        if let Some(&m) = seen.get(&id) {
            return Some(m);
        }
        let source = self.s.materials.get(&id)?;
        let base = self.s.path.parent()?;
        let texture = source.texture.and_then(|f| self.s.files.get(&f)).and_then(|f| {
            resolve_file(f, base, &self.o.data_dirs)
                .or_else(|| resolve_file(f, &self.v.mod_root, &self.o.data_dirs))
        });
        // FS states colours in linear light; MuJoCo draws what it is given.
        let [r, g, b, a] = source.diffuse.unwrap_or([0.6, 0.6, 0.6, 1.0]);
        let rgba = match (source.color_scale, &texture) {
            (Some([cr, cg, cb]), _) => [srgb(cr), srgb(cg), srgb(cb), a],
            (None, Some(_)) => [1.0, 1.0, 1.0, a],
            (None, None) => [srgb(r), srgb(g), srgb(b), a],
        };
        rig.materials.push(Material {
            name: format!("{}_{id}", slug(&source.name)),
            rgba,
            texture,
            color_scale: source.color_scale,
        });
        seen.insert(id, rig.materials.len() - 1);
        Some(rig.materials.len() - 1)
    }

    fn collision(&mut self, rig: &mut Rig, body: usize, frame: Frame, piece: &Piece) {
        let positions: Vec<[f32; 3]> = piece
            .positions
            .iter()
            .map(|p| {
                let at = frame.local_point(*p);
                [at.x as f32, at.y as f32, at.z as f32]
            })
            .collect();
        if !is_solid(&positions) {
            return;
        }
        let name = self.unique(&format!("{}__col_{}", rig.bodies[body].name, self.s.node(piece.node).name));
        rig.meshes.push(Mesh { name, positions, uvs: Vec::new(), faces: piece.faces.clone() });
        rig.bodies[body].geoms.push(Geom {
            shape: GeomShape::Mesh(rig.meshes.len() - 1),
            material: None,
            collision: true,
        });
    }

    /// FS weighs components, not parts: each component's mass goes to its
    /// bodies by the volume of what they carry.
    fn masses(&self, rig: &mut Rig, chunks: &[Chunk]) {
        let volume = |c: &Chunk| {
            let size = (c.max - c.min).max(DVec3::splat(MIN_THICKNESS));
            size.x * size.y * size.z
        };
        let mut totals = vec![0.0; self.v.components.len().max(1)];
        for chunk in chunks {
            totals[chunk.component] += volume(chunk);
        }
        let mut sums = vec![(0.0, DVec3::ZERO, DVec3::ZERO); rig.bodies.len()];
        for chunk in chunks {
            let total = totals[chunk.component];
            let component = self.v.components.get(chunk.component).map_or(0.0, |c| c.mass);
            if total <= 0.0 || component <= 0.0 {
                continue;
            }
            let m = component * volume(chunk) / total;
            let c = (chunk.min + chunk.max) * 0.5;
            let s = (chunk.max - chunk.min).max(DVec3::splat(MIN_THICKNESS));
            let sum = &mut sums[chunk.body];
            sum.0 += m;
            sum.1 += c * m;
            sum.2 += squares(s) * m / 12.0 + squares(c) * m;
        }
        for (body, (m, moment, inertia)) in sums.into_iter().enumerate() {
            if m > 0.0 {
                let com = moment / m;
                rig.bodies[body].inertial = Some(Inertial {
                    mass: m,
                    com,
                    diagonal: (inertia - squares(com) * m).max(DVec3::splat(1e-4)),
                });
            }
        }
    }

    /// A wheel's tyre: FS sizes it in the XML; the art is often elsewhere.
    fn tyres(&self, rig: &mut Rig) {
        for wheel in &self.v.wheels {
            let drive = wheel.drive.as_deref().unwrap_or(&wheel.repr);
            let Some(&body) = self.v.node(self.s, drive).and_then(|id| self.index.get(&id)) else {
                continue;
            };
            let Some(radius) = wheel.radius else { continue };
            let half_length = wheel.width.unwrap_or(0.3) * 0.5;
            let frame = rig.bodies[body].frame;
            let axis = rig.bodies[body]
                .joints
                .iter()
                .find(|j| j.role == JointRole::Spin)
                .map_or(DVec3::Y, |j| frame.local_dir(j.axis));
            let shape = GeomShape::Cylinder { radius, half_length, axis };
            let tyre = rig.materials.iter().position(|m| m.name == "tyre").unwrap_or_else(|| {
                rig.materials.push(Material {
                    name: "tyre".to_owned(),
                    rgba: [0.08, 0.08, 0.08, 1.0],
                    texture: None,
                    color_scale: None,
                });
                rig.materials.len() - 1
            });
            if !rig.bodies[body].geoms.iter().any(|g| !g.collision) {
                rig.bodies[body].geoms.push(Geom {
                    shape: shape.clone(),
                    material: Some(tyre),
                    collision: false,
                });
            }
            rig.bodies[body].geoms.push(Geom { shape, material: None, collision: true });
            if let Some(mass) = wheel.mass.filter(|m| *m > 0.0) {
                let across = mass * (3.0 * radius * radius + 4.0 * half_length * half_length) / 12.0;
                let along = mass * radius * radius / 2.0;
                let diagonal = DVec3::new(
                    if axis.x.abs() > 0.7 { along } else { across },
                    if axis.y.abs() > 0.7 { along } else { across },
                    if axis.z.abs() > 0.7 { along } else { across },
                );
                let inertial = rig.bodies[body].inertial.get_or_insert(Inertial {
                    mass: 0.0,
                    com: DVec3::ZERO,
                    diagonal: DVec3::ZERO,
                });
                inertial.mass += mass;
                inertial.diagonal += diagonal;
            }
        }
    }

    fn sites(&mut self, rig: &mut Rig) {
        let v = self.v;
        for (prefix, list) in [("mount", &v.attachers), ("input", &v.inputs)] {
            for attacher in list {
                let Some(id) = v.node(self.s, &attacher.node) else { continue };
                let Some(&body) = self.index.get(&self.owner(id)) else { continue };
                let name = self.unique(&format!("{prefix}_{}", attacher.joint_type));
                let frame = rig.bodies[body].frame.relative(self.frame(id));
                rig.bodies[body].sites.push(Site { name, frame });
            }
        }
    }

    /// Serve every operator function, sized to what it has to move.
    fn actuators(&self, rig: &mut Rig) {
        let coms: Vec<Option<(f64, DVec3)>> = rig
            .bodies
            .iter()
            .map(|b| b.inertial.map(|i| (i.mass, b.frame.point(i.com))))
            .collect();
        let load = |root: usize, pivot: DVec3, slide: bool| {
            let mut total = 0.0;
            for (i, com) in coms.iter().enumerate() {
                let Some((m, c)) = com else { continue };
                let mut at = Some(i);
                while let Some(a) = at {
                    if a == root {
                        total += if slide { *m } else { m * (*c - pivot).length_squared() };
                        break;
                    }
                    at = rig.bodies[a].parent;
                }
            }
            f64::max(total, 1.0)
        };
        let mut actuators = Vec::new();
        for (index, body) in rig.bodies.iter().enumerate() {
            for j in &body.joints {
                let wanted = match &j.role {
                    JointRole::Tool { control } => control.is_some(),
                    JointRole::Steer => true,
                    JointRole::Spin => self.v.motorized,
                    _ => false,
                };
                if !wanted || rig.couplings.iter().any(|c| c.follower == j.name) {
                    continue;
                }
                let inertia = load(index, j.pos, j.kind == JointKind::Slide);
                let kind = match j.range {
                    Some(_) if j.role != JointRole::Spin => {
                        ActuatorKind::Position { kp: inertia * SERVO_RATE * SERVO_RATE }
                    }
                    _ => ActuatorKind::Velocity { kv: inertia * SERVO_RATE },
                };
                let ctrl_range = match kind {
                    ActuatorKind::Position { .. } => j.range,
                    ActuatorKind::Velocity { .. } => (j.speed > 0.0).then_some([-j.speed, j.speed]),
                };
                actuators.push(Actuator {
                    name: format!("act_{}", j.name),
                    joint: j.name.clone(),
                    kind,
                    ctrl_range,
                });
            }
        }
        rig.actuators = actuators;
    }
}

/// A linear colour channel, gamma-encoded.
fn srgb(linear: f64) -> f64 {
    let c = linear.clamp(0.0, 1.0);
    if c <= 0.003_130_8 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

fn vec3(p: [f32; 3]) -> DVec3 {
    DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]))
}

/// The inertia-tensor diagonal of a unit point at `v`.
fn squares(v: DVec3) -> DVec3 {
    DVec3::new(v.y * v.y + v.z * v.z, v.x * v.x + v.z * v.z, v.x * v.x + v.y * v.y)
}

fn area(buffer: &Buffer) -> f64 {
    let p = |i: u32| vec3(buffer.positions[i as usize]);
    buffer
        .faces
        .iter()
        .map(|f| (p(f[1]) - p(f[0])).cross(p(f[2]) - p(f[0])).length() * 0.5)
        .sum()
}

/// Whether points span a volume, so a convex hull of them exists.
fn is_solid(points: &[[f32; 3]]) -> bool {
    let p: Vec<DVec3> = points.iter().copied().map(vec3).collect();
    let Some(&a) = p.first() else { return false };
    let farthest = |key: &dyn Fn(DVec3) -> f64| p.iter().copied().max_by(|x, y| key(*x).total_cmp(&key(*y)));
    let Some(b) = farthest(&|v| (v - a).length_squared()) else { return false };
    let Some(ab) = (b - a).try_normalize() else { return false };
    let Some(c) = farthest(&|v| (v - a).cross(ab).length_squared()) else { return false };
    let Some(normal) = ab.cross(c - a).try_normalize() else { return false };
    p.iter().any(|v| (*v - a).dot(normal).abs() > MIN_HULL_DEPTH)
}
