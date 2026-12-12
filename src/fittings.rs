//! What a vehicle carries for its operator, read from its XML and i3d: its
//! lamps, mirrors, camera monitors and cameras, each placed in the vehicle
//! and on the node that carries it.
//!
//! ```text
//! vehicle.xml <lights> <mirrors> <enterable><cameras>  +  .i3d nodes  →  Fittings  →  JSON
//! ```
//!
//! # Frames
//!
//! Everything is in metres, Z up: `+X` ahead, `+Y` left, `+Z` up (FS's Z,
//! X and Y), in the pose the scene was assembled in. Each fitting is given
//! twice: in the vehicle (`pos`, `aim`, `up`) and in its *carrier* (`local`),
//! the nearest node at or above it that FS moves: a component's root, or a
//! node an input or a drive moves (a slewing house, a boom, a door). A
//! converter makes a body of each of these; a fitting rides that body.
//!
//! # What each part of `<lights>` gives
//!
//! - `realLights`: the lights that light the world, each an i3d `<Light>`
//!   with its children. The `high` profile is read (FS's own on all but the
//!   lowest settings), else `low`. One lamp per light source, with the
//!   source's own colour, range and cone.
//! - `sharedLight`: a lamp housing from FS's `$data`, placed at its link
//!   node, facing the node's +Z turned by its `rotationNode`. Its art and
//!   light are in the base game, so only where it is and what it does are
//!   known.
//! - `defaultLights`, `brakeLights`, `turnLights`, `reverseLights`, ... and
//!   the beacons' `staticLight`s: the emissive lens shapes. Each gives where
//!   its lens is (the shape's middle), how big, which way it faces (its
//!   faces' mean normal) and FS's `intensity`.
//! - `staticLightCompound` nodes: lens shapes whose functions are in their
//!   texture coordinates; given as one lens each, kind `compound`.
//! - `beaconLights`: a beacon at its node.
//!
//! # Units
//!
//! FS states a light as a linear RGB `color` whose size is its strength, a
//! `range` where it has faded to nothing (m), a spot's full `coneAngle`
//! (degrees) and a `dropOff` exponent. They are given as they are, and as
//! `colour` (the hue, its largest channel 1), `strength` (that largest
//! channel), `outer` (half the cone, degrees) and `inner`: the angle off the
//! axis inside which a spot is at least 90% as bright as on its axis,
//! taking FS's falloff as `((cos θ - cos outer) / (1 - cos outer))^dropOff`.
//! A static lens's `intensity` is FS's emissive scale, unitless.
//!
//! # Kinds
//!
//! FS's light types are `0` default (head and tail lamps), `1` work light
//! back, `2` work light front, `3` high beam; mods add their own above
//! that. A lamp's `kind` follows its role, then its colour and type:
//!
//! | it is | kind |
//! | --- | --- |
//! | a beacon | `beacon` |
//! | a turn light | `indicator` |
//! | a reverse light | `reverse` |
//! | a brake light, or red | `brake` if it brakes, else `tail` |
//! | an interior light | `interior` |
//! | shorter than 1.5 m (a number plate's, a filler's) | `detail` |
//! | named a high beam | `high_beam` |
//! | type 0, facing ahead | `head` |
//! | otherwise | `work` |
//!
//! A shared housing's kind is its file's: a working light `work`, a front
//! light `head`, an orange rear light `indicator`, a rear light `brake` (a
//! rear cluster: tail, brake and turn), a side marker `marker`, a number
//! plate light `detail`; reflectors are left out.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result};
use glam::{DAffine3, DMat3, DVec3, EulerRot};
use serde::Serialize;

use crate::assembly::{housing_kind, stand_in};
use crate::i3d::{NodeId, Scene, Shapes, clean_xml};
use crate::math::{Frame, affine_z_up, z_up};
use crate::mechanism::Mechanism;
use crate::vehicle::Vehicle;
use crate::{Loaded, Options, Patch, StartPose, assemble};

type El<'a, 'i> = roxmltree::Node<'a, 'i>;

/// A placement, as written: a point and the way it faces, with an up.
#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
pub struct Pose {
    pub pos: [f64; 3],
    /// Unit: where a lamp shines, a camera looks, a glass faces.
    pub aim: [f64; 3],
    pub up: [f64; 3],
}

impl Pose {
    fn new(pos: DVec3, aim: DVec3, up: DVec3) -> Self {
        let aim = aim.try_normalize().unwrap_or(DVec3::X);
        let up = (up - aim * up.dot(aim))
            .try_normalize()
            .unwrap_or_else(|| aim.any_orthonormal_vector());
        Self {
            pos: round(pos),
            aim: round(aim),
            up: round(up),
        }
    }

    fn seen_from(self, frame: Frame) -> Self {
        let v = DVec3::from_array;
        Self::new(
            frame.local_point(v(self.pos)),
            frame.local_dir(v(self.aim)),
            frame.local_dir(v(self.up)),
        )
    }
}

fn round(v: DVec3) -> [f64; 3] {
    v.to_array().map(|c| (c * 1e5).round() / 1e5 + 0.0)
}

/// Where a fitting is: its node, the node that carries it, and its pose in
/// the vehicle and in that carrier.
#[derive(Clone, Debug, Serialize)]
pub struct Place {
    pub node: String,
    /// Its index path, as `0>1|2`.
    pub path: String,
    pub carrier: String,
    pub carrier_path: String,
    #[serde(flatten)]
    pub pose: Pose,
    pub local: Pose,
}

/// A light's parameters: as FS states them, and converted (see the module).
#[derive(Clone, Debug, Serialize)]
pub struct Light {
    /// `spot` or `point`.
    #[serde(rename = "type")]
    pub kind: String,
    pub color: [f64; 3],
    pub range: f64,
    pub cone_angle: f64,
    pub drop_off: f64,
    pub shadows: bool,
    pub colour: [f64; 3],
    pub strength: f64,
    pub outer: f64,
    pub inner: f64,
}

/// One lamp.
#[derive(Clone, Debug, Serialize)]
pub struct Lamp {
    pub kind: &'static str,
    /// `real`, `shared`, `static` or `beacon`.
    pub source: &'static str,
    /// What FS has it do: `light`, `brake`, `turn_left`, `turn_right`,
    /// `reverse`, `interior`, `day` (a daytime running light), `beacon`,
    /// `compound`.
    pub roles: Vec<&'static str>,
    pub light_types: Vec<u32>,
    /// What the XML calls it, where that is not its node's name (a mapping).
    pub reference: Option<String>,
    #[serde(flatten)]
    pub place: Place,
    /// A real light's own parameters.
    pub light: Option<Light>,
    /// A static lens's or beacon's stated `intensity`.
    pub intensity: Option<f64>,
    /// A shared housing's or beacon's file.
    pub file: Option<String>,
    /// A lens shape's extent along the vehicle's axes, m.
    pub size: Option<[f64; 3]>,
    /// A shared housing drawn as a stand-in box (its art is the base
    /// game's): across, up and out from `pos` along `aim`, m.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub housing: Option<[f64; 3]>,
    /// A lens's own surface: what glows when it is lit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shape: Option<Shape>,
}

/// A lens's triangles in the vehicle, m: each a triple of `points`.
#[derive(Clone, Debug, Serialize)]
pub struct Shape {
    pub points: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

impl Shape {
    /// `tris` with their shared corners (to a tenth of a millimetre) once.
    fn of(tris: &[[DVec3; 3]]) -> Option<Self> {
        let mut index: HashMap<[i64; 3], u32> = HashMap::new();
        let mut points = Vec::new();
        let mut corner = |p: DVec3| {
            let key = (p * 1e4).round().to_array().map(|c| c as i64);
            *index.entry(key).or_insert_with(|| {
                points.push(key.map(|c| c as f64 / 1e4));
                points.len() as u32 - 1
            })
        };
        let triangles: Vec<[u32; 3]> = tris.iter().map(|t| t.map(&mut corner)).collect();
        (!triangles.is_empty()).then_some(Self { points, triangles })
    }
}

/// A mirror's glass, or a monitor's screen: a flat shape.
#[derive(Clone, Debug, Serialize)]
pub struct Glass {
    /// The glass's middle, its face's normal (`aim`, the way it faces) and
    /// its up (the vehicle's up laid in its plane).
    #[serde(flatten)]
    pub place: Place,
    /// Width (along `up × aim`, to the glass's right seen face on) and
    /// height (along `up`), m.
    pub size: [f64; 2],
    /// Its outline seen face on: (right, up) from the middle, m, convex,
    /// anticlockwise.
    pub outline: Vec<[f64; 2]>,
    /// How far its vertices stand off its plane at most, m: 0 for a flat one.
    pub sag: f64,
    pub prio: Option<u32>,
    /// Whether the configured vehicle draws it: false for one the mod
    /// defines in a hidden group (a backup camera's screen left out).
    pub shown: bool,
}

/// A camera: the operator's eye, an outside camera, or a rear camera that
/// feeds a monitor.
#[derive(Clone, Debug, Serialize)]
pub struct Camera {
    /// `indoor`, `outdoor`, or `monitor` for one feeding a screen.
    pub kind: &'static str,
    #[serde(flatten)]
    pub place: Place,
    /// Vertical field of view, degrees: the XML's where it states one,
    /// else the i3d's.
    pub fov: f64,
    pub near: f64,
    pub far: f64,
}

/// A screen in the cab showing a camera.
#[derive(Clone, Debug, Serialize)]
pub struct Monitor {
    pub screen: Glass,
    pub camera: Camera,
}

/// A node that carries fittings.
#[derive(Clone, Debug, Serialize)]
pub struct Carrier {
    pub node: String,
    pub path: String,
    /// Its origin and axes in the vehicle: `aim` its +X, `up` its +Z.
    #[serde(flatten)]
    pub pose: Pose,
}

/// Everything a vehicle carries for its operator.
#[derive(Clone, Debug, Serialize)]
pub struct Fittings {
    pub format: u32,
    pub vehicle: String,
    pub xml: String,
    pub i3d: String,
    pub axes: &'static str,
    /// `loaded` (each tool where FS starts it) or `authored` (as the i3d
    /// stands).
    pub pose: &'static str,
    pub carriers: Vec<Carrier>,
    /// The operator's eye: the first inside camera.
    pub eye: Option<Camera>,
    pub cameras: Vec<Camera>,
    pub lamps: Vec<Lamp>,
    pub mirrors: Vec<Glass>,
    pub monitors: Vec<Monitor>,
}

impl Fittings {
    /// As pretty JSON.
    ///
    /// # Errors
    /// Never in practice: every value is plain data.
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

/// Read a vehicle's fittings: assembled as `options` ask, with `patch`.
///
/// # Errors
/// A file is missing or malformed.
pub fn read(path: &Path, options: &Options, patch: &dyn Patch) -> Result<Fittings> {
    of(&assemble(path, options, patch)?, options.pose)
}

/// The fittings of a vehicle already assembled in `pose`.
///
/// # Errors
/// Its XML is unreadable or malformed.
pub fn of(loaded: &Loaded, pose: StartPose) -> Result<Fittings> {
    let path = &loaded.vehicle.path;
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let text = clean_xml(&bytes);
    let doc = roxmltree::Document::parse(&text).with_context(|| format!("parse {}", path.display()))?;
    let pose = if pose == StartPose::Authored { "authored" } else { "loaded" };
    Ok(Reader::new(loaded).read(doc.root_element(), pose))
}

/// The mirror glasses drawn by node `id`, for a mod that neither lists its
/// mirrors nor names them as such: one for each piece of its shape large
/// enough to be a glass.
#[must_use]
pub fn glasses(loaded: &Loaded, id: NodeId) -> Vec<Glass> {
    let reader = Reader::new(loaded);
    pieces(reader.triangles(id), GLASS_AREA)
        .iter()
        .filter_map(|piece| reader.glass(id, piece, None))
        .collect()
}

/// A vehicle's scene, placed, with what carries what.
struct Reader<'a> {
    v: &'a Vehicle,
    s: &'a Scene,
    shapes: &'a Shapes,
    /// Every node's placement, Z up, scale included.
    world: Vec<DAffine3>,
    visible: Vec<bool>,
    carriers: Vec<NodeId>,
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn number(el: El, attr: &str) -> Option<f64> {
    el.attribute(attr)?.trim().parse().ok()
}

fn numbers(el: El, attr: &str) -> Vec<f64> {
    el.attribute(attr)
        .unwrap_or_default()
        .split_whitespace()
        .filter_map(|t| t.parse().ok())
        .collect()
}

fn child<'a, 'i>(el: El<'a, 'i>, tag: &str) -> Option<El<'a, 'i>> {
    el.children().find(|c| c.has_tag_name(tag))
}

fn children<'a, 'i, 't>(el: El<'a, 'i>, tag: &'t str) -> impl Iterator<Item = El<'a, 'i>> + 't
where
    'a: 't,
    'i: 't,
{
    el.children().filter(move |c| c.has_tag_name(tag))
}

fn light_types(el: El) -> Vec<u32> {
    numbers(el, "lightTypes").into_iter().map(|t| t as u32).collect()
}

impl<'a> Reader<'a> {
    fn new(loaded: &'a Loaded) -> Self {
        let (v, s) = (&loaded.vehicle, &loaded.scene);
        let mut carriers: Vec<NodeId> = s.roots.clone();
        carriers.extend(Mechanism::new(v, s).movers());
        for wheel in &v.wheels {
            let drive = wheel.drive.as_deref().unwrap_or(&wheel.repr);
            carriers.extend(v.node(s, drive));
        }
        carriers.sort_unstable();
        carriers.dedup();
        Self {
            v,
            s,
            shapes: &loaded.shapes,
            world: s.worlds().into_iter().map(affine_z_up).collect(),
            visible: s.visibility(),
            carriers,
        }
    }

    /// Whether a node is drawn as the configurations leave it. A real
    /// light's own node is hidden until lit, so only what is above it counts.
    fn shown(&self, id: NodeId) -> bool {
        match self.s.node(id).parent {
            Some(p) if self.s.lights.contains_key(&id) => self.visible[p.index()],
            _ => self.visible[id.index()],
        }
    }

    fn carrier_of(&self, mut id: NodeId) -> NodeId {
        loop {
            if self.carriers.contains(&id) {
                return id;
            }
            match self.s.node(id).parent {
                Some(p) => id = p,
                None => return id,
            }
        }
    }

    fn frame(&self, id: NodeId) -> Frame {
        Frame::rigid(self.world[id.index()])
    }

    /// A node's axis `local` (FS axes) in the vehicle.
    fn axis(&self, id: NodeId, local: DVec3) -> DVec3 {
        self.world[id.index()].matrix3 * z_up(local)
    }

    fn place(&self, id: NodeId, pose: Pose) -> Place {
        let carrier = self.carrier_of(id);
        Place {
            node: self.s.node(id).name.clone(),
            path: self.s.path_of(id),
            carrier: self.s.node(carrier).name.clone(),
            carrier_path: self.s.path_of(carrier),
            local: pose.seen_from(self.frame(carrier)),
            pose,
        }
    }

    /// A node as FS points it: down its -Z, +Y up.
    fn pointing(&self, id: NodeId) -> Pose {
        let at = self.world[id.index()].translation;
        Pose::new(at, self.axis(id, DVec3::NEG_Z), self.axis(id, DVec3::Y))
    }

    fn node(&self, reference: &str) -> Option<NodeId> {
        self.v.node(self.s, reference)
    }

    fn read(&self, root: El, pose: &'static str) -> Fittings {
        let enterable = child(root, "enterable");
        let cameras: Vec<Camera> = enterable
            .and_then(|e| child(e, "cameras"))
            .into_iter()
            .flat_map(|c| children(c, "camera"))
            .filter_map(|c| {
                let inside = c.attribute("isInside") == Some("true");
                self.camera(c.attribute("node")?, if inside { "indoor" } else { "outdoor" }, None)
            })
            .collect();
        let eye = cameras.iter().find(|c| c.kind == "indoor").cloned();
        let (mut mirrors, monitors) = self.mirrors(root, eye.as_ref());
        if let Some(eye) = eye.as_ref().filter(|_| mirrors.is_empty()) {
            mirrors = self.unlisted_mirrors(DVec3::from_array(eye.place.pose.pos));
        }
        let mut used: HashSet<String> = HashSet::new();
        for p in self
            .lamps(root)
            .iter()
            .map(|l| &l.place)
            .chain(mirrors.iter().map(|m| &m.place))
        {
            used.insert(p.carrier_path.clone());
        }
        for p in cameras
            .iter()
            .map(|c| &c.place)
            .chain(monitors.iter().flat_map(|m| [&m.screen.place, &m.camera.place]))
        {
            used.insert(p.carrier_path.clone());
        }
        let carriers = self
            .carriers
            .iter()
            .copied()
            .filter(|&c| used.contains(&self.s.path_of(c)))
            .map(|c| {
                let f = self.frame(c);
                Carrier {
                    node: self.s.node(c).name.clone(),
                    path: self.s.path_of(c),
                    pose: Pose::new(f.pos, f.rot * DVec3::X, f.rot * DVec3::Z),
                }
            })
            .collect();
        Fittings {
            format: 1,
            vehicle: self.v.name.clone(),
            xml: file_name(&self.v.path),
            i3d: file_name(&self.v.i3d),
            axes: "metres; +X ahead, +Y left, +Z up (FS's Z, X, Y)",
            pose,
            carriers,
            eye,
            cameras,
            lamps: self.lamps(root),
            mirrors,
            monitors,
        }
    }

    fn camera(&self, reference: &str, kind: &'static str, fov: Option<f64>) -> Option<Camera> {
        let id = self.node(reference)?;
        let lens = self.s.lenses.get(&id).copied().unwrap_or(crate::i3d::Lens {
            fov: 60.0,
            near: 0.1,
            far: 5000.0,
        });
        Some(Camera {
            kind,
            place: self.place(id, self.pointing(id)),
            fov: fov.unwrap_or(lens.fov),
            near: lens.near,
            far: lens.far,
        })
    }

    /// The `<mirror>`s: glass, or with a `cameraNode` a monitor's screen.
    fn mirrors(&self, root: El, eye: Option<&Camera>) -> (Vec<Glass>, Vec<Monitor>) {
        let mut seen = HashSet::new();
        let (mut mirrors, mut monitors) = (Vec::new(), Vec::new());
        let eye = eye.map(|e| DVec3::from_array(e.place.pose.pos));
        for m in root
            .descendants()
            .filter(|e| e.has_tag_name("mirror") && e.parent().is_some_and(|p| p.has_tag_name("mirrors")))
        {
            let Some(id) = m.attribute("node").and_then(|r| self.node(r)) else {
                continue;
            };
            if !seen.insert(id) {
                continue;
            }
            // FS shows a mirror's glass (or a monitor's screen) itself while
            // it draws; whether it is fitted at all is its parent's.
            let shown = self.s.node(id).parent.is_none_or(|p| self.visible[p.index()]);
            // One shape may hold several glasses (a main and a wide-angle).
            let pieces = pieces(self.triangles(id), GLASS_AREA);
            let split = pieces.len() > 1;
            for (k, piece) in pieces.into_iter().enumerate() {
                let fit = if m.attribute("cameraNode").is_some() { fit_screen } else { fit_glass };
                let Some(mut glass) = fit(&piece, eye).map(|f| self.glass_at(id, f)) else {
                    continue;
                };
                if split {
                    glass.place.node = format!("{}#{k}", glass.place.node);
                }
                glass.prio = number(m, "prio").map(|p| p as u32);
                glass.shown = shown;
                match m
                    .attribute("cameraNode")
                    .and_then(|c| self.camera(c, "monitor", number(m, "cameraFovY")))
                {
                    Some(camera) => monitors.push(Monitor { screen: glass, camera }),
                    None => mirrors.push(glass),
                }
            }
        }
        (mirrors, monitors)
    }

    /// The glasses of a mod that draws its mirrors but lists none: the
    /// pieces of every drawn shape named a mirror that are as thin and as
    /// large as a glass, face the eye from within [`MIRROR_REACH`] and are
    /// not shut in a box (the ZX300's toolbox holds a piece of its mirrors).
    fn unlisted_mirrors(&self, eye: DVec3) -> Vec<Glass> {
        let mut out: Vec<Glass> = Vec::new();
        for (k, node) in self.s.nodes.iter().enumerate() {
            if !self.visible[k] || !node.name.to_lowercase().contains("mirror") {
                continue;
            }
            let id = NodeId(k as u32);
            let mut tris = Vec::new();
            self.own_triangles(id, &mut tris);
            for piece in pieces(tris, GLASS_AREA) {
                let Some(glass) = self.glass(id, &piece, Some(eye)) else { continue };
                let (at, aim) = (DVec3::from_array(glass.place.pose.pos), DVec3::from_array(glass.place.pose.aim));
                let small = glass.size[0].min(glass.size[1]);
                let (to, large) = (eye - at, glass.size[0].max(glass.size[1]));
                let glass_like = small > 0.06 && large < 0.8 && glass.sag < 0.15 * small;
                // A coarser level of detail draws the same glass again.
                let again = out.iter().any(|g| DVec3::from_array(g.place.pose.pos).distance(at) < SAME_GLASS);
                let faces = to.length() < MIRROR_REACH && to.normalize_or_zero().dot(aim) > 0.2;
                if glass_like && !again && faces && !self.covered(id, at, to.normalize_or_zero()) {
                    out.push(glass);
                }
            }
        }
        out
    }

    /// Whether another drawn shape than `own` lies over `at` on the way `to`,
    /// unit, within [`COVER`].
    fn covered(&self, own: NodeId, at: DVec3, to: DVec3) -> bool {
        let mut tris = Vec::new();
        (0..self.s.nodes.len()).any(|k| {
            let id = NodeId(k as u32);
            if id == own || !self.visible[k] || self.s.node(id).non_renderable {
                return false;
            }
            tris.clear();
            self.own_triangles(id, &mut tris);
            tris.iter().any(|t| crossed(t, at, to).is_some_and(|d| COVER.contains(&d)))
        })
    }

    /// The triangles of the visible shapes at and below `id`, in the vehicle.
    fn triangles(&self, id: NodeId) -> Vec<[DVec3; 3]> {
        let mut out = Vec::new();
        let mut stack = vec![id];
        while let Some(n) = stack.pop() {
            stack.extend(self.s.node(n).children.iter().copied());
            if self.visible[n.index()] || n == id {
                self.own_triangles(n, &mut out);
            }
        }
        out
    }

    /// A lens's triangles: its node's own shape, or with none the shapes
    /// below it. FS lights the node it is given and no other, so a lens with
    /// a lens for a child (the D11's lamp pairs, each listed) is not
    /// measured across both: that stood one wide lens between the two.
    fn lens_triangles(&self, id: NodeId) -> Vec<[DVec3; 3]> {
        let mut own = Vec::new();
        self.own_triangles(id, &mut own);
        if own.is_empty() { self.triangles(id) } else { own }
    }

    /// Node `n`'s own shape's triangles, in the vehicle; none of a skinned one.
    fn own_triangles(&self, n: NodeId, out: &mut Vec<[DVec3; 3]>) {
        let Some(shape) = self.s.node(n).shape.and_then(|s| self.shapes.by_id.get(&s)) else {
            return;
        };
        if shape.skin.is_some() {
            return;
        }
        let at = self.world[n.index()];
        let p = |i: u32| {
            shape
                .positions
                .get(i as usize)
                .map(|v| at.transform_point3(z_up(DVec3::from_array(v.map(f64::from)))))
        };
        for t in shape.indices.chunks_exact(3) {
            if let (Some(a), Some(b), Some(c)) = (p(t[0]), p(t[1]), p(t[2])) {
                out.push([a, b, c]);
            }
        }
    }

    /// A flat shape's glass, as [`fit_glass`] finds it.
    fn glass(&self, id: NodeId, tris: &[[DVec3; 3]], eye: Option<DVec3>) -> Option<Glass> {
        fit_glass(tris, eye).map(|fit| self.glass_at(id, fit))
    }

    fn glass_at(&self, id: NodeId, fit: FittedGlass) -> Glass {
        Glass {
            place: self.place(id, fit.pose),
            size: fit.size,
            outline: fit.outline,
            sag: fit.sag,
            prio: None,
            shown: true,
        }
    }

    /// A lens shape's triangles: its middle, its extent, the way it faces.
    fn lens(tris: &[[DVec3; 3]]) -> Option<(DVec3, DVec3, DVec3)> {
        let points = tris.iter().flatten();
        let (lo, hi) = points.fold((DVec3::MAX, DVec3::MIN), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
        if lo.x > hi.x {
            return None;
        }
        let normal = tris.iter().map(|[a, b, c]| (*b - *a).cross(*c - *a)).sum::<DVec3>();
        Some(((lo + hi) / 2.0, hi - lo, normal))
    }

    fn lamps(&self, root: El) -> Vec<Lamp> {
        let Some(lights) = child(root, "lights") else {
            return Vec::new();
        };
        let mut out = self.real_lights(lights);
        out.extend(self.shared_lights(lights));
        out.extend(self.static_lights(lights));
        out.extend(self.beacons(lights));
        out
    }

    /// The `realLights`: one lamp per light source, roles merged per node.
    fn real_lights(&self, lights: El) -> Vec<Lamp> {
        let Some(real) = child(lights, "realLights") else {
            return Vec::new();
        };
        let Some(profile) = child(real, "high").or_else(|| child(real, "low")) else {
            return Vec::new();
        };
        let mut order: Vec<NodeId> = Vec::new();
        let mut roles: HashMap<NodeId, (BTreeSet<&'static str>, BTreeSet<u32>, String)> = HashMap::new();
        for el in profile.children().filter(El::is_element) {
            let role = match el.tag_name().name() {
                "light" => "light",
                "brakeLight" => "brake",
                "turnLightLeft" => "turn_left",
                "turnLightRight" => "turn_right",
                "reverseLight" => "reverse",
                "interiorLight" => "interior",
                _ => continue,
            };
            let reference = el.attribute("node").unwrap_or_default();
            let Some(id) = self.node(reference) else { continue };
            if !roles.contains_key(&id) {
                order.push(id);
            }
            let entry = roles.entry(id).or_default();
            if entry.2.is_empty() {
                entry.2 = reference.to_owned();
            }
            entry.0.insert(role);
            entry.1.extend(light_types(el));
        }
        let mut out = Vec::new();
        for id in order {
            let (roles, types, reference) = &roles[&id];
            let mut stack = vec![id];
            while let Some(n) = stack.pop() {
                stack.extend(self.s.node(n).children.iter().rev().copied());
                let Some(source) = self.s.lights.get(&n) else { continue };
                if !self.shown(n) {
                    continue;
                }
                let light = convert(source);
                let pose = self.pointing(n);
                // The XML's name for it: what the mod meant it to be.
                let kind = real_kind(roles, types, &light, reference, DVec3::from_array(pose.aim));
                out.push(Lamp {
                    kind,
                    source: "real",
                    roles: roles.iter().copied().collect(),
                    light_types: types.iter().copied().collect(),
                    reference: Some(reference.clone()),
                    place: self.place(n, pose),
                    light: Some(light),
                    intensity: None,
                    file: None,
                    size: None,
                    housing: None,
                    shape: None,
                });
            }
        }
        out
    }

    /// The `sharedLight`s: housings from FS's own data, at their link nodes.
    fn shared_lights(&self, lights: El) -> Vec<Lamp> {
        let mut out = Vec::new();
        for el in children(lights, "sharedLight") {
            let file = el.attribute("filename").unwrap_or_default();
            let Some(kind) = housing_kind(file) else { continue };
            let Some(id) = self
                .node(el.attribute("linkNode").unwrap_or("0>"))
                .filter(|&id| self.shown(id))
            else {
                continue;
            };
            // FS sets each named rotation node; one housing has one.
            let turn = children(el, "rotationNode")
                .find_map(|r| {
                    let v = numbers(r, "rotation");
                    (v.len() == 3).then(|| DVec3::new(v[0], v[1], v[2]))
                })
                .unwrap_or(DVec3::ZERO)
                * (std::f64::consts::PI / 180.0);
            let r = DMat3::from_euler(EulerRot::ZYX, turn.z, turn.y, turn.x);
            let at = self.world[id.index()].translation;
            // Its stand-in's way, where the model draws one.
            let housing = stand_in(self.s, self.shapes, id);
            let pose = match housing {
                Some((box_node, _)) => Pose::new(at, self.axis(box_node, DVec3::Z), self.axis(box_node, DVec3::Y)),
                None => Pose::new(at, self.axis(id, r * DVec3::Z), self.axis(id, r * DVec3::Y)),
            };
            let mut roles = vec!["light"];
            if el.attribute("reverseLight") == Some("true") {
                roles.push("reverse");
            }
            out.push(Lamp {
                kind,
                source: "shared",
                roles,
                light_types: light_types(el),
                reference: None,
                place: self.place(id, pose),
                light: None,
                intensity: None,
                file: Some(file.to_owned()),
                size: None,
                housing: housing.map(|(_, size)| round(size)),
                shape: None,
            });
        }
        out
    }

    /// A static lens: where its shape (or `piece` of it) is, the way it faces.
    fn static_lamp(
        &self,
        id: NodeId,
        piece: Option<&[[DVec3; 3]]>,
        roles: Vec<&'static str>,
        types: Vec<u32>,
        intensity: f64,
    ) -> Lamp {
        let tris = piece.map_or_else(|| self.lens_triangles(id), <[_]>::to_vec);
        let (centre, size, normal) =
            Self::lens(&tris).unwrap_or((self.world[id.index()].translation, DVec3::ZERO, DVec3::ZERO));
        let normal = if normal.length_squared() > 1e-12 {
            normal
        } else {
            self.axis(id, DVec3::Z)
        };
        let up = if normal.normalize_or_zero().z.abs() > 0.9 {
            DVec3::X
        } else {
            DVec3::Z
        };
        let kind = static_kind(&roles, &types, normal);
        Lamp {
            kind,
            source: if roles.contains(&"beacon") { "beacon" } else { "static" },
            roles,
            light_types: types,
            reference: None,
            place: self.place(id, Pose::new(centre, normal, up)),
            light: None,
            intensity: Some(intensity),
            file: None,
            size: Some(round(size)),
            housing: None,
            shape: Shape::of(&tris),
        }
    }

    /// `defaultLights`, `brakeLights`, `turnLights`, ... and compounds.
    fn static_lights(&self, lights: El) -> Vec<Lamp> {
        let groups: [(&str, &str, &'static str); 9] = [
            ("defaultLights", "defaultLight", "light"),
            ("topLights", "topLight", "light"),
            ("bottomLights", "bottomLight", "light"),
            ("brakeLights", "brakeLight", "brake"),
            ("reverseLights", "reverseLight", "reverse"),
            ("dayTimeLights", "dayTimeLight", "day"),
            ("turnLights", "turnLightLeft", "turn_left"),
            ("turnLights", "turnLightRight", "turn_right"),
            ("staticLightCompounds", "staticLightCompound", "compound"),
        ];
        let mut out = Vec::new();
        for (group, tag, role) in groups {
            for el in child(lights, group).into_iter().flat_map(|g| children(g, tag)) {
                let nodes: Vec<(El, f64)> = if role == "compound" {
                    children(el, "node")
                        .map(|n| (n, number(n, "intensity").unwrap_or(5.0)))
                        .collect()
                } else {
                    vec![(el, number(el, "intensity").unwrap_or(1.0))]
                };
                for (n, intensity) in nodes {
                    let reference = n.attribute("node").or_else(|| n.attribute("shaderNode"));
                    let Some(id) = reference.and_then(|r| self.node(r)).filter(|&id| self.shown(id)) else {
                        continue;
                    };
                    let types = light_types(n);
                    if role != "compound" {
                        out.push(self.static_lamp(id, None, vec![role], types, intensity));
                        continue;
                    }
                    // A compound's lenses are one shape; each is a lamp.
                    for piece in pieces(self.triangles(id), LENS_AREA) {
                        out.push(self.static_lamp(id, Some(&piece), vec![role], types.clone(), intensity));
                    }
                }
            }
        }
        out
    }

    fn beacons(&self, lights: El) -> Vec<Lamp> {
        let mut out = Vec::new();
        let list = child(lights, "beaconLights")
            .into_iter()
            .flat_map(|b| children(b, "beaconLight"));
        for el in list {
            if let Some(id) = el.attribute("node").and_then(|r| self.node(r)) {
                if !self.shown(id) {
                    continue;
                }
                let up = if self.axis(id, DVec3::Y).normalize_or_zero().z.abs() > 0.9 {
                    DVec3::X
                } else {
                    DVec3::Z
                };
                let pose = Pose::new(self.world[id.index()].translation, self.axis(id, DVec3::Y), up);
                out.push(Lamp {
                    kind: "beacon",
                    source: "beacon",
                    roles: vec!["beacon"],
                    light_types: Vec::new(),
                    reference: None,
                    place: self.place(id, pose),
                    light: None,
                    intensity: number(el, "intensity"),
                    file: el.attribute("filename").map(str::to_owned),
                    size: None,
                    housing: None,
                    shape: None,
                });
                continue;
            }
            for s in children(el, "staticLight") {
                let Some(id) = s
                    .attribute("node")
                    .and_then(|r| self.node(r))
                    .filter(|&id| self.shown(id))
                else {
                    continue;
                };
                out.push(self.static_lamp(
                    id,
                    None,
                    vec!["beacon"],
                    Vec::new(),
                    number(s, "intensity").unwrap_or(1.0),
                ));
            }
        }
        out
    }
}

/// FS's light, with its hue and strength apart and its cone as half angles.
fn convert(l: &crate::i3d::LightSource) -> Light {
    let c = DVec3::from_array(l.color);
    let strength = c.max_element().max(0.0);
    let colour = if strength > 0.0 { c / strength } else { DVec3::ONE };
    let outer = (l.cone_angle / 2.0).clamp(0.0, 90.0);
    // Where ((cos θ - cos o) / (1 - cos o))^d = 0.9.
    let co = outer.to_radians().cos();
    let k = 0.9f64.powf(1.0 / l.drop_off.max(1e-3));
    let inner = (co + k * (1.0 - co)).clamp(-1.0, 1.0).acos().to_degrees();
    let r = |x: f64| (x * 1e4).round() / 1e4;
    Light {
        kind: l.kind.clone(),
        color: l.color,
        range: l.range,
        cone_angle: l.cone_angle,
        drop_off: l.drop_off,
        shadows: l.casts_shadows,
        colour: colour.to_array().map(r),
        strength: r(strength),
        outer: r(outer),
        inner: r(inner),
    }
}

fn is_red(colour: [f64; 3]) -> bool {
    colour[0] > 0.5 && colour[1] < 0.3 && colour[2] < 0.3
}

fn real_kind(roles: &BTreeSet<&str>, types: &BTreeSet<u32>, light: &Light, name: &str, aim: DVec3) -> &'static str {
    if roles.contains("turn_left") || roles.contains("turn_right") {
        "indicator"
    } else if roles.contains("reverse") && !roles.contains("light") {
        "reverse"
    } else if roles.contains("brake") || is_red(light.colour) {
        if roles.contains("brake") { "brake" } else { "tail" }
    } else if roles.contains("interior") {
        "interior"
    } else if light.range < 1.5 {
        "detail"
    } else if name.to_ascii_lowercase().contains("highbeam") {
        "high_beam"
    } else if types.contains(&0) && aim.x > 0.5 {
        "head"
    } else {
        "work"
    }
}

/// A static lens's kind: its group's, or for a default light by its type
/// and the way it faces.
fn static_kind(roles: &[&str], types: &[u32], normal: DVec3) -> &'static str {
    match roles.first().copied() {
        Some("brake") => "brake",
        Some("reverse") => "reverse",
        Some("turn_left" | "turn_right") => "indicator",
        Some("beacon") => "beacon",
        Some("compound") => "compound",
        Some("day") => "head",
        _ if types.contains(&0) && normal.x > 0.0 => "head",
        _ if types.contains(&0) => "tail",
        _ => "work",
    }
}

/// A glass fitted to its triangles: its middle, the way it faces, its up,
/// its size, outline and sag, as [`Glass`] states them.
#[derive(Clone, Debug)]
pub struct FittedGlass {
    pub pose: Pose,
    pub size: [f64; 2],
    pub outline: Vec<[f64; 2]>,
    pub sag: f64,
}

/// The plane through a glass's triangles, facing the way their winding does
/// (or, with none to go by, towards `eye`), its up the vehicle's laid in it.
#[must_use]
pub fn fit_glass(tris: &[[DVec3; 3]], eye: Option<DVec3>) -> Option<FittedGlass> {
    fit_upright(tris, eye, DVec3::Z)
}

/// [`fit_glass`] of a screen: its up the side of it nearest the vehicle's,
/// so a picture lies square in a screen that is tilted in its mount.
#[must_use]
pub fn fit_screen(tris: &[[DVec3; 3]], eye: Option<DVec3>) -> Option<FittedGlass> {
    let level = fit_glass(tris, eye)?;
    let (up, aim) = (DVec3::from_array(level.pose.up), DVec3::from_array(level.pose.aim));
    let right = up.cross(aim);
    // The longest side within 45 degrees of upright.
    let next = level.outline.iter().cycle().skip(1);
    let side = level
        .outline
        .iter()
        .zip(next)
        .map(|(a, b)| [b[0] - a[0], b[1] - a[1]])
        .filter(|d| d[1].abs() > d[0].abs())
        .max_by(|a, b| a[0].hypot(a[1]).total_cmp(&b[0].hypot(b[1])));
    let Some([x, y]) = side else { return Some(level) };
    fit_upright(tris, eye, (right * x + up * y) * y.signum())
}

/// [`fit_glass`], its up `upright` laid in its plane.
fn fit_upright(tris: &[[DVec3; 3]], eye: Option<DVec3>, upright: DVec3) -> Option<FittedGlass> {
    let points: Vec<DVec3> = tris.iter().flatten().copied().collect();
    if points.len() < 3 {
        return None;
    }
    let mean = points.iter().sum::<DVec3>() / points.len() as f64;
    let winding = tris.iter().map(|[a, b, c]| (*b - *a).cross(*c - *a)).sum::<DVec3>();
    // The plane's own normal, from the spread of its points; the faces say
    // which side is the glass.
    let fitted = least_spread(&points, mean);
    let normal = if winding.length_squared() > 1e-12 {
        if fitted.dot(winding) < 0.0 { -fitted } else { fitted }
    } else {
        eye.map_or(fitted, |e| if fitted.dot(e - mean) < 0.0 { -fitted } else { fitted })
    };
    let up = upright - normal * upright.dot(normal);
    let up = up.try_normalize().unwrap_or_else(|| normal.any_orthonormal_vector());
    let right = up.cross(normal);
    let flat: Vec<[f64; 2]> = points
        .iter()
        .map(|p| [(*p - mean).dot(right), (*p - mean).dot(up)])
        .collect();
    let (lo, hi) = flat.iter().fold(([f64::MAX; 2], [f64::MIN; 2]), |(lo, hi), p| {
        ([lo[0].min(p[0]), lo[1].min(p[1])], [hi[0].max(p[0]), hi[1].max(p[1])])
    });
    let middle = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
    let centre = mean + right * middle[0] + up * middle[1];
    let sag = points
        .iter()
        .map(|p| (*p - centre).dot(normal).abs())
        .fold(0.0, f64::max);
    let outline = hull(flat.iter().map(|p| [p[0] - middle[0], p[1] - middle[1]]).collect())
        .into_iter()
        .map(|p| p.map(|c| (c * 1e4).round() / 1e4 + 0.0))
        .collect();
    Some(FittedGlass {
        pose: Pose::new(centre, normal, up),
        size: [hi[0] - lo[0], hi[1] - lo[1]].map(|c| (c * 1e4).round() / 1e4),
        outline: simplify(outline, 24),
        sag: (sag * 1e4).round() / 1e4,
    })
}

/// The least a mirror's glass and a lamp's lens can be, m².
const GLASS_AREA: f64 = 0.0025;
/// How far from the eye a machine's mirrors are, at most, m.
const MIRROR_REACH: f64 = 4.0;
/// What lies this far in front of a glass shuts it in, m: short of the
/// cab's panes.
const COVER: std::ops::Range<f64> = 0.015..0.3;
/// Two glasses' middles this near are one, m.
const SAME_GLASS: f64 = 0.03;
const LENS_AREA: f64 = 0.0002;

/// Triangles in pieces that touch (corners within a millimetre), largest
/// first; pieces under `least` m² left out.
fn pieces(tris: Vec<[DVec3; 3]>, least: f64) -> Vec<Vec<[DVec3; 3]>> {
    let key = |p: DVec3| (p * 1000.0).round().as_ivec3().to_array();
    let mut corner: HashMap<[i32; 3], usize> = HashMap::new();
    let mut parent: Vec<usize> = (0..tris.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for (i, t) in tris.iter().enumerate() {
        for p in t {
            let j = *corner.entry(key(*p)).or_insert(i);
            let (a, b) = (root(&mut parent, i), root(&mut parent, j));
            parent[a] = b;
        }
    }
    let mut groups: BTreeMap<usize, Vec<[DVec3; 3]>> = BTreeMap::new();
    for (i, t) in tris.into_iter().enumerate() {
        groups.entry(root(&mut parent, i)).or_default().push(t);
    }
    let area = |g: &Vec<[DVec3; 3]>| {
        g.iter()
            .map(|[a, b, c]| (*b - *a).cross(*c - *a).length() / 2.0)
            .sum::<f64>()
    };
    let mut out: Vec<(f64, Vec<[DVec3; 3]>)> = groups
        .into_values()
        .map(|g| (area(&g), g))
        .filter(|(a, _)| *a > least)
        .collect();
    out.sort_by(|a, b| b.0.total_cmp(&a.0));
    out.into_iter().map(|(_, g)| g).collect()
}

/// How far along the ray from `at` towards `to` it crosses the triangle.
fn crossed([a, b, c]: &[DVec3; 3], at: DVec3, to: DVec3) -> Option<f64> {
    let (u, v) = (*b - *a, *c - *a);
    let p = to.cross(v);
    let det = u.dot(p);
    if det.abs() < 1e-12 {
        return None;
    }
    let s = at - *a;
    let q = s.cross(u);
    let (x, y) = (s.dot(p) / det, to.dot(q) / det);
    (x >= 0.0 && y >= 0.0 && x + y <= 1.0).then(|| v.dot(q) / det)
}

/// The direction in which `points` spread least about `mean`.
fn least_spread(points: &[DVec3], mean: DVec3) -> DVec3 {
    let mut m = DMat3::ZERO;
    for p in points {
        let d = *p - mean;
        m += DMat3::from_cols(d * d.x, d * d.y, d * d.z);
    }
    // Inverse iteration: the largest of (m + εI)⁻¹ is m's smallest.
    let eps = m.x_axis.x.abs().max(m.y_axis.y.abs()).max(m.z_axis.z.abs()) * 1e-9 + 1e-15;
    let inv = (m + DMat3::from_diagonal(DVec3::splat(eps))).inverse();
    let mut v = DVec3::new(0.577, 0.577, 0.577);
    for _ in 0..64 {
        v = (inv * v).try_normalize().unwrap_or(DVec3::Z);
    }
    v
}

/// The convex hull, anticlockwise (Andrew's monotone chain).
fn hull(mut p: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut out: Vec<[f64; 2]> = Vec::new();
    for pass in 0..2 {
        let start = out.len();
        let points: Box<dyn Iterator<Item = &[f64; 2]>> = if pass == 0 {
            Box::new(p.iter())
        } else {
            Box::new(p.iter().rev())
        };
        for &q in points {
            while out.len() >= start + 2 && cross(out[out.len() - 2], out[out.len() - 1], q) <= 0.0 {
                out.pop();
            }
            out.push(q);
        }
        out.pop();
    }
    out
}

/// At most `n` of a polygon's corners: the least turning ones dropped first.
fn simplify(mut p: Vec<[f64; 2]>, n: usize) -> Vec<[f64; 2]> {
    while p.len() > n.max(3) {
        let len = p.len();
        let area = |i: usize| {
            let (a, b, c) = (p[(i + len - 1) % len], p[i], p[(i + 1) % len]);
            ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs()
        };
        let worst = (0..len).min_by(|&a, &b| area(a).total_cmp(&area(b))).unwrap_or(0);
        p.remove(worst);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn falloff_inner_angle() {
        let l = convert(&crate::i3d::LightSource {
            kind: "spot".into(),
            color: [0.85, 0.85, 1.0],
            range: 20.0,
            cone_angle: 90.0,
            drop_off: 2.0,
            casts_shadows: true,
        });
        assert!((l.strength - 1.0).abs() < 1e-9);
        assert!((l.colour[0] - 0.85).abs() < 1e-9);
        assert!((l.outer - 45.0).abs() < 1e-9);
        assert!(l.inner > 0.0 && l.inner < l.outer);
    }

    #[test]
    fn hull_of_a_square_with_a_middle() {
        let h = hull(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]]);
        assert_eq!(h.len(), 4);
        assert!(!h.contains(&[0.5, 0.5]));
    }

    #[test]
    fn a_screen_tilted_in_its_mount_keeps_its_own_square() {
        // 0.14 wide, 0.24 tall, facing -X, rolled 7 degrees.
        let (s, c) = 7.0_f64.to_radians().sin_cos();
        let at = |y: f64, z: f64| DVec3::new(0.0, y * c - z * s, y * s + z * c);
        let (a, b, e, d) = (at(0.07, -0.12), at(-0.07, -0.12), at(-0.07, 0.12), at(0.07, 0.12));
        let fit = fit_screen(&[[a, b, e], [a, e, d]], None).unwrap();
        assert!((fit.size[0] - 0.14).abs() < 1e-3 && (fit.size[1] - 0.24).abs() < 1e-3, "{:?}", fit.size);
        assert!(DVec3::from_array(fit.pose.up).dot(at(0.0, 1.0)) > 0.9999);
    }

    #[test]
    fn a_ray_crosses_a_triangle_ahead_of_it() {
        let t = [DVec3::new(1.0, -1.0, -1.0), DVec3::new(1.0, 1.0, -1.0), DVec3::new(1.0, 0.0, 1.0)];
        assert_eq!(crossed(&t, DVec3::ZERO, DVec3::X), Some(1.0));
        assert_eq!(crossed(&t, DVec3::ZERO, DVec3::NEG_X), Some(-1.0));
        assert_eq!(crossed(&t, DVec3::new(0.0, 2.0, 0.0), DVec3::X), None);
    }

    #[test]
    fn glass_faces_its_winding_and_measures_its_outline() {
        // A 0.2 m wide, 0.3 m tall glass facing -X, two glasses side by side
        // made one by `pieces` only where they touch.
        let quad = |y0: f64| {
            let (a, b, c, d) = (
                DVec3::new(0.0, y0 + 0.2, 1.0),
                DVec3::new(0.0, y0, 1.0),
                DVec3::new(0.0, y0, 1.3),
                DVec3::new(0.0, y0 + 0.2, 1.3),
            );
            vec![[a, b, c], [a, c, d]]
        };
        let glass = fit_glass(&quad(0.0), None).unwrap();
        assert!((glass.pose.aim[0] + 1.0).abs() < 1e-9, "{:?}", glass.pose);
        assert!((glass.pose.up[2] - 1.0).abs() < 1e-9);
        assert!((glass.size[0] - 0.2).abs() < 1e-9 && (glass.size[1] - 0.3).abs() < 1e-9);
        assert_eq!(glass.outline.len(), 4);
        assert!((glass.pose.pos[1] - 0.1).abs() < 1e-9 && (glass.pose.pos[2] - 1.15).abs() < 1e-9);
        let mut two = quad(0.0);
        two.extend(quad(0.5));
        assert_eq!(pieces(two, GLASS_AREA).len(), 2);
    }

    #[test]
    fn plane_normal_of_a_tilted_quad() {
        let pts = [
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(0.0, 1.0, 1.0),
            DVec3::new(0.0, 0.0, 1.0),
        ];
        let mean = pts.iter().sum::<DVec3>() / 4.0;
        let n = least_spread(&pts, mean);
        assert!(n.x.abs() > 0.999);
    }
}
