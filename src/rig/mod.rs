//! A machine with FS's vocabulary gone: bodies, joints, loops, geometry.
//!
//! Everything is in world coordinates at the rest pose, so a patch can move,
//! rename or drop things without keeping relative frames straight. The MJCF
//! writer works out what is relative to what.

mod build;

use std::path::PathBuf;

use glam::DVec3;

pub use build::build;

/// An MJCF- and filesystem-safe name.
#[must_use]
pub fn slug(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        let c = if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' };
        if c != '_' || !out.ends_with('_') {
            out.push(c);
        }
    }
    let out = out.trim_matches('_');
    let out = &out[..out.len().min(MAX_NAME)];
    if out.is_empty() { "node".to_owned() } else { out.to_owned() }
}

/// Keeps `<body>__<material>.msh` inside a filesystem's name limit.
const MAX_NAME: usize = 64;

use crate::i3d::NodeId;
use crate::math::Frame;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JointKind {
    Hinge,
    Slide,
    Ball,
}

/// Why a joint exists.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JointRole {
    /// An operator function; `control` is FS's input axis.
    Tool { control: Option<String> },
    /// Follows a tool through a closed loop (a ram's pivot, a link).
    Follower,
    /// A cylinder rod's stroke.
    Rod,
    /// Free play between two physics components (an oscillating axle).
    Compliance,
    Steer,
    Spin,
}

#[derive(Clone, Debug)]
pub struct Joint {
    pub name: String,
    pub kind: JointKind,
    pub role: JointRole,
    /// World position at rest.
    pub pos: DVec3,
    /// World direction at rest (unused for a ball).
    pub axis: DVec3,
    /// Relative to the rest pose.
    pub range: Option<[f64; 2]>,
    pub stiffness: f64,
    pub damping: f64,
    /// Rate at full input, per second, where FS states one.
    pub speed: f64,
}

#[derive(Clone, Debug)]
pub enum GeomShape {
    /// Index into [`Rig::meshes`].
    Mesh(usize),
    /// Along the local axis `axis`.
    Cylinder {
        radius: f64,
        half_length: f64,
        axis: DVec3,
    },
}

#[derive(Clone, Debug)]
pub struct Geom {
    pub shape: GeomShape,
    pub material: Option<usize>,
    /// Takes part in contact; otherwise drawn only.
    pub collision: bool,
}

/// A named point on a body, such as where a tool attaches.
#[derive(Clone, Debug)]
pub struct Site {
    pub name: String,
    pub frame: Frame,
}

#[derive(Clone, Copy, Debug)]
pub struct Inertial {
    pub mass: f64,
    /// Body-local.
    pub com: DVec3,
    pub diagonal: DVec3,
}

#[derive(Clone, Debug)]
pub struct Body {
    pub name: String,
    /// The scene node this body is; `None` for one with no node of its own.
    pub node: Option<NodeId>,
    /// Before this body in [`Rig::bodies`]; `None` only for the root.
    pub parent: Option<usize>,
    /// World placement at rest.
    pub frame: Frame,
    pub joints: Vec<Joint>,
    pub inertial: Option<Inertial>,
    pub geoms: Vec<Geom>,
    pub sites: Vec<Site>,
}

/// Indexed triangles in their body's frame.
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub faces: Vec<[u32; 3]>,
}

#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    pub rgba: [f64; 4],
    pub texture: Option<PathBuf>,
    /// The i3d's `colorScale`, in linear light.
    pub color_scale: Option<[f64; 3]>,
}

/// Two bodies held together at a point: what closes a linkage.
#[derive(Clone, Copy, Debug)]
pub struct Closure {
    pub body: usize,
    pub other: usize,
    /// World position at rest.
    pub anchor: DVec3,
}

/// `follower = c₁x + c₂x² + c₃x³ + c₄x⁴` of the leader's value `x`.
#[derive(Clone, Debug)]
pub struct Coupling {
    pub leader: String,
    pub follower: String,
    pub poly: [f64; 4],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActuatorKind {
    /// Holds the joint at its commanded position.
    Position { kp: f64 },
    /// Holds the joint at its commanded rate.
    Velocity { kv: f64 },
}

#[derive(Clone, Debug)]
pub struct Actuator {
    pub name: String,
    pub joint: String,
    pub kind: ActuatorKind,
    pub ctrl_range: Option<[f64; 2]>,
}

#[derive(Clone, Debug, Default)]
pub struct Rig {
    pub name: String,
    pub bodies: Vec<Body>,
    pub closures: Vec<Closure>,
    pub couplings: Vec<Coupling>,
    pub actuators: Vec<Actuator>,
    pub meshes: Vec<Mesh>,
    pub materials: Vec<Material>,
}

impl Rig {
    #[must_use]
    pub fn body(&self, name: &str) -> Option<usize> {
        self.bodies.iter().position(|b| b.name == name)
    }

    /// The joint called `name`, wherever it is.
    pub fn joint_mut(&mut self, name: &str) -> Option<&mut Joint> {
        self.bodies
            .iter_mut()
            .flat_map(|b| b.joints.iter_mut())
            .find(|j| j.name == name)
    }

    /// The body a scene node is.
    #[must_use]
    pub fn body_of(&self, node: NodeId) -> Option<usize> {
        self.bodies.iter().position(|b| b.node == Some(node))
    }

    /// Whether `body` is `ancestor` or hangs below it.
    #[must_use]
    pub fn is_under(&self, body: usize, ancestor: usize) -> bool {
        let mut at = Some(body);
        while let Some(b) = at {
            if b == ancestor {
                return true;
            }
            at = self.bodies[b].parent;
        }
        false
    }

    /// Set a body's mass, keeping its shape of inertia.
    pub fn set_mass(&mut self, body: usize, mass: f64) {
        let inertial = self.bodies[body].inertial.get_or_insert(Inertial {
            mass: 0.0,
            com: DVec3::ZERO,
            diagonal: DVec3::splat(mass * 0.01),
        });
        if inertial.mass > 0.0 {
            inertial.diagonal *= mass / inertial.mass;
        }
        inertial.mass = mass;
    }

    /// Total mass, kg.
    #[must_use]
    pub fn mass(&self) -> f64 {
        self.bodies
            .iter()
            .filter_map(|b| b.inertial.map(|i| i.mass))
            .sum()
    }

    /// Rename a body, keeping every joint name it prefixes in step.
    pub fn rename_body(&mut self, from: &str, to: &str) -> bool {
        let Some(index) = self.body(from) else {
            return false;
        };
        let body = &mut self.bodies[index];
        body.name = to.to_owned();
        let mut renames = Vec::new();
        for joint in &mut body.joints {
            if let Some(tail) = joint.name.strip_prefix(from) {
                let name = format!("{to}{tail}");
                renames.push((std::mem::replace(&mut joint.name, name.clone()), name));
            }
        }
        for (old, new) in renames {
            for actuator in &mut self.actuators {
                if actuator.joint == old {
                    actuator.joint.clone_from(&new);
                }
            }
            for coupling in &mut self.couplings {
                if coupling.leader == old {
                    coupling.leader.clone_from(&new);
                }
                if coupling.follower == old {
                    coupling.follower.clone_from(&new);
                }
            }
        }
        true
    }
}
