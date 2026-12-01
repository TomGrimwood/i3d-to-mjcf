//! An FS vehicle XML: what the game loads into its specializations.
//!
//! Only meaning is read here. Paths stay strings until [`Vehicle::node`]
//! resolves them against a [`Scene`], as FS resolves them against its
//! `i3dMappings`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use glam::DVec3;
use roxmltree::Node as El;

use crate::i3d::{NodeId, Scene, clean_xml};

/// How a `<movingTool>` moves its node.
#[derive(Clone, Debug, PartialEq)]
pub enum Motion {
    /// Euler axis 0..3; radians.
    Rotation {
        axis: usize,
        min: Option<f64>,
        max: Option<f64>,
        start: Option<f64>,
        speed: f64,
    },
    /// Axis 0..3; metres.
    Translation {
        axis: usize,
        min: Option<f64>,
        max: Option<f64>,
        start: Option<f64>,
        speed: f64,
    },
    Animation(String),
}

#[derive(Clone, Debug)]
pub struct MovingTool {
    pub node: String,
    /// The visible node that follows `node`, where FS splits them.
    pub delayed: Option<String>,
    pub motion: Option<Motion>,
    /// The operator axis, such as `AXIS_CRANE_ARM2`.
    pub control: Option<String>,
    pub invert: bool,
    pub dependents: Vec<(String, f64)>,
    /// Component joints this tool carries: index, and whether the second
    /// component follows the joint's `nodeActor1`.
    pub component_joints: Vec<(usize, bool)>,
}

#[derive(Clone, Debug)]
pub struct MovingPart {
    pub node: String,
    pub reference_point: Option<String>,
    pub reference_frame: Option<String>,
    /// A point on this part that must reach `reference_point`: the part and
    /// the child there are a rigid two-bar chain.
    pub local_reference: Option<String>,
    /// The Euler axis (0..3) it may turn about, where FS pins it.
    pub limited_axis: Option<usize>,
    pub invert_z: bool,
    pub scale_z: bool,
    pub align_world_y: bool,
    pub rods: Vec<Rod>,
}

/// A `<translatingPart>`: slides along its part's Z to reach the reference.
#[derive(Clone, Debug)]
pub struct Rod {
    pub node: String,
    pub reference_distance: Option<f64>,
    pub min_z: Option<f64>,
    pub max_z: Option<f64>,
    pub divide: bool,
}

#[derive(Clone, Debug)]
pub struct Component {
    pub mass: f64,
    pub center_of_mass: DVec3,
}

/// A `<components><joint>`; component indices are 0-based.
#[derive(Clone, Debug)]
pub struct ComponentJoint {
    pub a: usize,
    pub b: usize,
    pub node: String,
    pub node_actor: Option<String>,
    /// Free play about each axis, radians; negative is unlimited.
    pub rot_limit: DVec3,
    pub trans_limit: DVec3,
    pub rot_spring: DVec3,
    pub rot_damping: DVec3,
    pub trans_spring: DVec3,
    pub trans_damping: DVec3,
}

#[derive(Clone, Debug)]
pub struct Wheel {
    pub repr: String,
    pub drive: Option<String>,
    pub radius: Option<f64>,
    pub width: Option<f64>,
    /// Kilograms.
    pub mass: Option<f64>,
    /// FS's steering rate: 0 is fixed, its sign and size the wheel's share.
    pub steer_rate: f64,
    /// A node moved with the steering (`<steering>`).
    pub steering: Option<SteeringNode>,
    /// Its `<physics>` as FS states it, in FS's units: what it carries at
    /// rest (t), its suspension's travel (m), spring (kN/m) and damper
    /// (kN s/m), its grip over the tyre type's, the tyre type (`crawler`
    /// for a track's wheel).
    pub physics: WheelPhysics,
}

/// A wheel's `<physics>` beyond its size, as FS states it.
#[derive(Clone, Debug, Default)]
pub struct WheelPhysics {
    pub rest_load: Option<f64>,
    pub susp_travel: Option<f64>,
    pub spring: Option<f64>,
    pub damper: Option<f64>,
    pub friction_scale: Option<f64>,
    pub tire_type: Option<String>,
    /// Which crawler's wheel it is, where a `<crawler wheelNodes>` names it.
    pub crawler: Option<usize>,
}

/// The selected `<motorConfiguration>`: what FS drives the machine with.
#[derive(Clone, Debug, Default)]
pub struct Motor {
    pub name: Option<String>,
    /// The engine's horsepower, as the configuration states it.
    pub hp: Option<f64>,
    /// km/h.
    pub max_forward: Option<f64>,
    pub max_backward: Option<f64>,
    /// Each forward and backward gear's top speed, km/h, where FS states
    /// it so (`maxSpeed`), else its ratio (`gearRatio`).
    pub forward: Vec<f64>,
    pub backward: Vec<f64>,
    pub forward_ratios: Vec<f64>,
    pub backward_ratios: Vec<f64>,
    /// FS's brake force figure.
    pub brake_force: Option<f64>,
}

/// One `<differential>`: two wheels (1-based) or two differentials.
#[derive(Clone, Debug)]
pub struct Differential {
    pub torque_ratio: f64,
    pub max_speed_ratio: f64,
    pub wheels: Option<[usize; 2]>,
    pub differentials: Option<[usize; 2]>,
}

/// A `<crawler>`: a track's art, its side and the wheels it runs on.
#[derive(Clone, Debug)]
pub struct Crawler {
    pub link: String,
    pub left: bool,
    pub wheel_nodes: Vec<String>,
    pub file: Option<String>,
}

#[derive(Clone, Debug)]
pub struct SteeringNode {
    pub node: String,
    pub rot_node: Option<String>,
    /// X translation at full lock, metres.
    pub max_trans_x: Option<f64>,
    /// Y rotation at full lock, radians.
    pub max_rot_y: Option<f64>,
}

/// A `<lights><sharedLight>`: a lamp housing of FS's own linked in at load.
#[derive(Clone, Debug)]
pub struct SharedLight {
    /// The housing's XML, usually under `$data`.
    pub file: String,
    pub link: String,
    /// Its `rotationNode`'s turn, Euler degrees (the housing's head, as set).
    pub turn: DVec3,
}

/// Part of another i3d that FS links in at load.
#[derive(Clone, Debug)]
pub struct Graft {
    pub file: String,
    /// Index path inside that file.
    pub path: String,
    pub link: String,
    pub translation: DVec3,
    /// Euler degrees; `None` keeps the part's own.
    pub rotation: Option<DVec3>,
    pub scale: Option<DVec3>,
    /// Paths under the part left undrawn (a belt only a shader can bend).
    pub hide: Vec<String>,
    /// Shown even if its link is hidden: FS shows a wheel's node once it has
    /// linked the wheel's art under it.
    pub reveal: bool,
}

/// A place tools attach (`attacherJoint`) or how this attaches (`input…`).
#[derive(Clone, Debug)]
pub struct Attacher {
    pub node: String,
    pub joint_type: String,
    pub sub_types: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct AnimationPart {
    pub node: String,
    /// Euler degrees at the animation's two ends.
    pub start_rot: Option<DVec3>,
    pub end_rot: Option<DVec3>,
    pub start_trans: Option<DVec3>,
    pub end_trans: Option<DVec3>,
    /// Seconds.
    pub start_time: f64,
    pub end_time: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Animation {
    pub parts: Vec<AnimationPart>,
}

/// A cab gauge or lever FS turns with an input (`<dashboard displayType="ROT">`).
#[derive(Clone, Debug)]
pub struct Dashboard {
    pub node: String,
    /// What it shows: `movingTool`, `speedDir`, ...
    pub value: String,
    /// The tool's input axis, for a `movingTool`.
    pub axis: Option<String>,
    /// 0-based, where stated.
    pub rot_axis: Option<usize>,
    /// Degrees, one or three.
    pub min_rot: Vec<f64>,
    pub max_rot: Vec<f64>,
}

/// A `<connectionHoses><localHose>`: FS draws it between two nodes at runtime.
#[derive(Clone, Debug)]
pub struct LocalHose {
    pub node: String,
    pub target: String,
    pub length: f64,
    pub diameter: f64,
    /// Only drawn with an implement attached.
    pub tool_only: bool,
}

/// What the selected configurations change on a node.
#[derive(Clone, Debug, Default)]
pub struct ObjectChange {
    pub visible: Option<bool>,
    pub translation: Option<DVec3>,
    pub rotation: Option<DVec3>,
}

#[derive(Clone, Debug)]
pub struct Vehicle {
    pub path: PathBuf,
    /// The folder FS resolves this file's paths against.
    pub mod_root: PathBuf,
    pub name: String,
    pub i3d: PathBuf,
    pub mappings: HashMap<String, String>,
    pub components: Vec<Component>,
    pub joints: Vec<ComponentJoint>,
    pub tools: Vec<MovingTool>,
    pub parts: Vec<MovingPart>,
    pub wheels: Vec<Wheel>,
    pub grafts: Vec<Graft>,
    /// Drawn only while the vehicle is working.
    pub hidden: Vec<String>,
    pub steer_max: Option<f64>,
    pub crawler_nodes: Vec<String>,
    /// `<speedRotatingPart>` nodes: what FS spins with the wheels, such as a
    /// crawler's rollers.
    pub speed_rotating: Vec<String>,
    /// The first `<tipSide>`'s body and door `<animation>`s.
    pub tip_animation: Option<String>,
    pub door_animation: Option<String>,
    /// The first `<fillVolume>` volume's node.
    pub fill_volume: Option<String>,
    /// `<steeringWheel node>` and `<ackermannSteering rotCenterNode>`.
    pub steering_wheel: Option<String>,
    pub steer_center: Option<String>,
    /// A `<shovel>` section, and its `<shovelNode>`s.
    pub has_shovel: bool,
    /// `<foldable>`'s `<foldingPart animationName>`s: the animations the
    /// operator's fold control plays, such as a ripper's lift.
    pub folding: Vec<String>,
    /// A `<cultivator isSubsoiler="true">`: a ripper or subsoiler, shanks
    /// drawn through the ground.
    pub subsoiler: bool,
    pub shovel_nodes: Vec<String>,
    pub shared_lights: Vec<SharedLight>,
    pub attachers: Vec<Attacher>,
    /// `<attacherJointConfiguration>` names, in order.
    pub attacher_configs: Vec<String>,
    pub inputs: Vec<Attacher>,
    pub animations: HashMap<String, Animation>,
    pub changes: HashMap<String, ObjectChange>,
    /// Drives itself (`<motorized>`), rather than being towed or carried.
    pub motorized: bool,
    pub dashboards: Vec<Dashboard>,
    pub hoses: Vec<LocalHose>,
    /// The operator's eye: the first inside camera's node.
    pub inside_camera: Option<String>,
    /// Where the engine's smoke leaves.
    pub exhaust: Option<String>,
    /// Steers by turning a component joint (`<articulatedAxis>`).
    pub articulation: Option<Articulation>,
    pub motor: Option<Motor>,
    pub differentials: Vec<Differential>,
    pub crawlers: Vec<Crawler>,
}

/// A frame steered at a component joint, as a wheel loader's is.
#[derive(Clone, Copy, Debug)]
pub struct Articulation {
    /// Into [`Vehicle::joints`].
    pub joint: usize,
    /// About the joint's vertical, radians.
    pub range: [f64; 2],
    /// Radians a second.
    pub speed: f64,
}

/// A tyre's radius and width, metres, from the size FS names it by
/// (`650_65R25`, `315_80R22_5`, `20.5R25`) when no file states them.
fn tyre_size(dimensions: &str) -> Option<(f64, f64)> {
    let (section, rim) = dimensions.split_once('R')?;
    let rim: f64 = rim.replace('_', ".").parse().ok()?;
    let section = section.trim_start_matches(|c: char| c.is_ascii_alphabetic());
    let (width, aspect) = match section.split_once('_') {
        Some((w, a)) => (w.parse::<f64>().ok()?, a.parse::<f64>().ok()? / 100.0),
        // Earthmover sizes state inches and no aspect: about 0.85 high.
        None => (section.parse::<f64>().ok()?, 0.85),
    };
    let width = if width > 100.0 { width / 1000.0 } else { width * 0.0254 };
    Some((rim * 0.0254 / 2.0 + width * aspect, width))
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

fn at<'a, 'i>(el: El<'a, 'i>, path: &[&str]) -> Option<El<'a, 'i>> {
    path.iter().try_fold(el, |e, tag| child(e, tag))
}

fn number(el: El, attr: &str) -> Option<f64> {
    el.attribute(attr)?.trim().parse().ok()
}

fn radians(el: El, attr: &str) -> Option<f64> {
    number(el, attr).map(f64::to_radians)
}

fn vec3(el: El, attr: &str) -> Option<DVec3> {
    let v: Vec<f64> = el
        .attribute(attr)?
        .split_whitespace()
        .filter_map(|t| t.parse().ok())
        .collect();
    (v.len() == 3).then(|| DVec3::new(v[0], v[1], v[2]))
}

fn text(el: El, attr: &str) -> Option<String> {
    el.attribute(attr)
        .filter(|v| !v.is_empty())
        .map(str::to_owned)
}

fn flag(el: El, attr: &str) -> Option<bool> {
    match el.attribute(attr)?.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Some(true),
        "false" | "0" | "no" => Some(false),
        _ => None,
    }
}

/// `category` → 1-based option, from `<configurationSets>`.
fn default_choices(root: El) -> HashMap<String, usize> {
    let mut out = HashMap::new();
    let Some(sets) = child(root, "configurationSets") else {
        return out;
    };
    for set in children(sets, "configurationSet") {
        if set.attribute("isDefault") != Some("true") {
            continue;
        }
        for option in children(set, "configuration") {
            if let (Some(name), Some(index)) = (
                option.attribute("name"),
                option.attribute("index").and_then(|v| v.parse().ok()),
            ) {
                out.insert(name.to_owned(), index);
            }
        }
    }
    out
}

/// The option FS selects in `<xConfigurations>`, 0-based.
fn selected(options: &[El], category: &str, choices: &HashMap<String, usize>) -> usize {
    choices.get(category).map_or_else(
        || {
            options
                .iter()
                .position(|o| flag(*o, "isDefault") == Some(true))
                .unwrap_or(0)
        },
        |chosen| chosen.saturating_sub(1),
    )
}

fn object_changes(root: El, choices: &HashMap<String, usize>) -> HashMap<String, ObjectChange> {
    let mut out: HashMap<String, ObjectChange> = HashMap::new();
    let mut apply = |option: El, suffix: &str| {
        for change in children(option, "objectChange") {
            let Some(node) = change.attribute("node") else {
                continue;
            };
            let entry = out.entry(node.to_owned()).or_default();
            if let Some(v) = flag(change, &format!("visibility{suffix}")) {
                entry.visible = Some(v);
            }
            if let Some(v) = vec3(change, &format!("translation{suffix}")) {
                entry.translation = Some(v);
            }
            if let Some(v) = vec3(change, &format!("rotation{suffix}")) {
                entry.rotation = Some(v);
            }
        }
    };
    for group in root.descendants().filter(El::is_element) {
        let tag = group.tag_name().name();
        let Some(category) = tag.strip_suffix("Configurations") else {
            continue;
        };
        let option_tag = format!("{category}Configuration");
        let options: Vec<El> = children(group, &option_tag).collect();
        if options.is_empty() {
            continue;
        }
        let pick = selected(&options, category, choices);
        // Inactive first, so the selected option wins a node both touch.
        for (i, option) in options.iter().enumerate() {
            if i != pick {
                apply(*option, "Inactive");
            }
        }
        if let Some(option) = options.get(pick) {
            apply(*option, "Active");
        }
    }
    out
}

fn parse_motion(el: El) -> Option<Motion> {
    if let Some(r) = child(el, "rotation") {
        return Some(Motion::Rotation {
            axis: number(r, "rotationAxis").map_or(0, |a| (a as usize).clamp(1, 3) - 1),
            min: radians(r, "rotMin"),
            max: radians(r, "rotMax"),
            start: radians(r, "startRot"),
            speed: radians(r, "rotSpeed").unwrap_or(0.0),
        });
    }
    if let Some(t) = child(el, "translation") {
        return Some(Motion::Translation {
            axis: number(t, "translationAxis").map_or(2, |a| (a as usize).clamp(1, 3) - 1),
            min: number(t, "transMin"),
            max: number(t, "transMax"),
            start: number(t, "startTrans"),
            speed: number(t, "transSpeed").unwrap_or(0.0),
        });
    }
    child(el, "animation")
        .and_then(|a| text(a, "animName"))
        .map(Motion::Animation)
}

fn parse_tool(el: El) -> MovingTool {
    let controls = child(el, "controls");
    MovingTool {
        node: text(el, "node").unwrap_or_default(),
        delayed: text(el, "delayedNode"),
        motion: parse_motion(el),
        control: controls.and_then(|c| text(c, "axis")),
        invert: controls.and_then(|c| flag(c, "invertAxis")).unwrap_or(false),
        dependents: children(el, "dependentMovingTool")
            .filter_map(|d| Some((text(d, "node")?, number(d, "speedScale").unwrap_or(1.0))))
            .collect(),
        component_joints: children(el, "componentJoint")
            .filter_map(|c| {
                let index = (number(c, "index")? as usize).checked_sub(1)?;
                Some((index, number(c, "anchorActor") == Some(1.0)))
            })
            .collect(),
    }
}

fn parse_part(el: El) -> MovingPart {
    MovingPart {
        node: text(el, "node").unwrap_or_default(),
        reference_point: text(el, "referencePoint"),
        reference_frame: text(el, "referenceFrame"),
        local_reference: text(el, "localReferencePoint"),
        limited_axis: number(el, "limitedAxis").map(|a| (a as usize).clamp(1, 3) - 1),
        invert_z: flag(el, "invertZ").unwrap_or(false),
        scale_z: flag(el, "scaleZ").unwrap_or(false),
        align_world_y: flag(el, "alignToWorldY").unwrap_or(false),
        rods: children(el, "translatingPart")
            .filter_map(|t| {
                Some(Rod {
                    node: text(t, "node")?,
                    reference_distance: number(t, "referenceDistance"),
                    min_z: number(t, "minZTrans"),
                    max_z: number(t, "maxZTrans"),
                    divide: flag(t, "divideTranslatingDistance")
                        .or_else(|| flag(el, "divideTranslatingDistance"))
                        .unwrap_or(true),
                })
            })
            .collect(),
    }
}

fn parse_attachers(root: El, group: &str, tag: &str, choices: &HashMap<String, usize>) -> Vec<Attacher> {
    let read = |el: El| {
        Some(Attacher {
            node: text(el, "node")?,
            joint_type: text(el, "jointType")?,
            sub_types: children(el, "subType")
                .filter_map(|s| text(s, "name"))
                .collect(),
        })
    };
    let singular = &group[..group.len() - 1];
    let mut out = Vec::new();
    for block in root.descendants().filter(|e| e.has_tag_name(group)) {
        out.extend(children(block, tag).filter_map(read));
        let list = format!("{singular}Configurations");
        let item = format!("{singular}Configuration");
        if let Some(configs) = child(block, &list) {
            let options: Vec<El> = children(configs, &item).collect();
            if let Some(option) = options.get(selected(&options, singular, choices)) {
                out.extend(children(*option, tag).filter_map(read));
            }
        }
    }
    out
}

/// One visual part of a wheel: an attribute from the vehicle, else its tyre file.
struct WheelPart<'a, 'i> {
    here: Option<El<'a, 'i>>,
    file: Option<El<'a, 'i>>,
}

impl WheelPart<'_, '_> {
    fn get(&self, attr: &str) -> Option<String> {
        self.here
            .and_then(|e| text(e, attr))
            .or_else(|| self.file.and_then(|e| text(e, attr)))
    }

    fn numbers(&self, attr: &str) -> Option<Vec<f64>> {
        let v: Vec<f64> = self
            .get(attr)?
            .split_whitespace()
            .filter_map(|t| t.parse().ok())
            .collect();
        (!v.is_empty()).then_some(v)
    }

    /// As FS's `WheelVisualPart`: a side's node, its offset, its size.
    fn graft(&self, link: &str, left: bool, mod_root: &Path, data: &[PathBuf]) -> Option<Graft> {
        let mut file = self.get("filename")?;
        let side = if left { "nodeLeft" } else { "nodeRight" };
        let mut path = self.get(side).or_else(|| self.get("node")).unwrap_or_else(|| "0|0".to_owned());
        if file.ends_with(".xml") {
            let bytes = std::fs::read(resolve_file(&file, mod_root, data)?).ok()?;
            let source = clean_xml(&bytes);
            let doc = roxmltree::Document::parse(&source).ok()?;
            let entry = child(doc.root_element(), "file")?;
            file = text(entry, "name")?;
            path = text(entry, if left { "leftNode" } else { "rightNode" })?;
        }
        let offset = self.numbers("offset").map_or(0.0, |v| v[0]);
        let inches = 0.0254;
        let scale = self
            .numbers("widthAndDiam")
            .filter(|v| v.len() == 2)
            .map(|v| DVec3::new(v[0] * inches, v[1] * inches, v[1] * inches))
            .or_else(|| self.numbers("scale").filter(|v| v.len() == 3).map(|v| DVec3::new(v[0], v[1], v[2])));
        Some(Graft {
            file,
            path,
            link: link.to_owned(),
            translation: DVec3::new(if left { offset } else { -offset }, 0.0, 0.0),
            rotation: None,
            scale,
            hide: Vec::new(),
            reveal: false,
        })
    }
}

fn parse_wheels(
    root: El,
    mod_root: &Path,
    data_dirs: &[PathBuf],
    choices: &HashMap<String, usize>,
) -> (Vec<Wheel>, Vec<Graft>) {
    let Some(wheels) = child(root, "wheels") else {
        return (Vec::new(), Vec::new());
    };
    let holder = child(wheels, "wheelConfigurations").and_then(|configs| {
        let options: Vec<El> = children(configs, "wheelConfiguration").collect();
        options.get(selected(&options, "wheel", choices)).copied()
    });
    let list = holder
        .and_then(|h| child(h, "wheels"))
        .or_else(|| child(wheels, "wheels"))
        .unwrap_or(wheels);
    let mut out = Vec::new();
    let mut grafts = Vec::new();
    // A wheel whose shared file is not on this machine wears the first that is.
    let here = |f: &&str| resolve_file(f, mod_root, data_dirs).is_some();
    let spare = children(list, "wheel").filter_map(|w| w.attribute("filename")).find(|f| here(f));
    let read = |file: Option<&str>| {
        file.and_then(|f| resolve_file(f, mod_root, data_dirs))
            .and_then(|p| std::fs::read(p).ok())
            .map(|b| clean_xml(&b))
    };
    for w in children(list, "wheel") {
        let Some(physics) = child(w, "physics") else { continue };
        let Some(repr) = text(physics, "repr") else { continue };
        let drive = text(physics, "driveNode");
        let source = read(w.attribute("filename").filter(|f| here(f)).or(spare));
        let doc = source.as_deref().and_then(|t| roxmltree::Document::parse(t).ok());
        let defaults = doc.as_ref().and_then(|d| child(d.root_element(), "default"));
        let tyre = defaults.and_then(|d| child(d, "physics"));
        let merged = |attr: &str| number(physics, attr).or_else(|| tyre.and_then(|t| number(t, attr)));
        let left = flag(w, "isLeft").unwrap_or(true);
        let link = drive.clone().unwrap_or_else(|| repr.clone());
        // A twin pair straddles the hub: FS states the gap edge to edge.
        let twins: Vec<El> = children(w, "additionalWheel").collect();
        let half = twins
            .first()
            .map_or(0.0, |t| (merged("width").unwrap_or(0.0) + number(*t, "offset").unwrap_or(0.0)) / 2.0);
        let mut wear = |own: El, file: Option<El>, shift: f64| {
            for tag in ["tire", "outerRim", "innerRim", "additional"] {
                let here: Vec<El> = children(own, tag).collect();
                let there: Vec<El> = file.into_iter().flat_map(|d| children(d, tag)).collect();
                for i in 0..here.len().max(there.len()) {
                    let part = WheelPart { here: here.get(i).copied(), file: there.get(i).copied() };
                    grafts.extend(part.graft(&link, left, mod_root, data_dirs).map(|g| Graft {
                        reveal: true,
                        translation: g.translation + DVec3::X * shift,
                        ..g
                    }));
                }
            }
        };
        wear(w, defaults, half);
        for twin in &twins {
            wear(*twin, defaults, -half);
        }
        let named = w.attribute("dimensions").and_then(tyre_size);
        out.push(Wheel {
            repr,
            drive,
            radius: merged("radius").or(named.map(|n| n.0)),
            width: merged("width").or(named.map(|n| n.1)),
            mass: merged("mass").map(|tonnes| tonnes * 1000.0),
            steer_rate: number(physics, "rotSpeed").unwrap_or(0.0),
            physics: WheelPhysics {
                rest_load: merged("restLoad"),
                susp_travel: merged("suspTravel"),
                spring: merged("spring"),
                damper: merged("damper"),
                friction_scale: merged("frictionScale"),
                tire_type: text(physics, "tireType").or_else(|| tyre.and_then(|t| text(t, "tireType"))),
                crawler: None,
            },
            steering: child(w, "steering").and_then(|s| {
                Some(SteeringNode {
                    node: text(s, "node")?,
                    rot_node: text(s, "rotNode"),
                    max_trans_x: number(s, "nodeMaxTransX"),
                    max_rot_y: radians(s, "nodeMaxRotY"),
                })
            }),
        });
    }
    (out, grafts)
}

/// The `<crawler>`s of the selected wheel configuration, or all where none is.
fn parse_crawler_list(root: El, choices: &HashMap<String, usize>) -> Vec<Crawler> {
    let configs: Vec<El> = root
        .descendants()
        .filter(|e| e.has_tag_name("wheelConfiguration"))
        .collect();
    let holder = configs.get(selected(&configs, "wheel", choices)).copied();
    let scope: Vec<El> = match holder {
        Some(h) if h.descendants().any(|e| e.has_tag_name("crawler")) => h.descendants().collect(),
        _ => root.descendants().collect(),
    };
    let mut seen = Vec::new();
    scope
        .into_iter()
        .filter(|e| e.has_tag_name("crawler"))
        .filter_map(|c| {
            let link = text(c, "linkNode")?;
            if seen.contains(&link) {
                return None;
            }
            seen.push(link.clone());
            Some(Crawler {
                link,
                left: flag(c, "isLeft").unwrap_or(true),
                wheel_nodes: c.attribute("wheelNodes").unwrap_or("").split_whitespace().map(str::to_owned).collect(),
                file: text(c, "filename"),
            })
        })
        .collect()
}

/// The selected `<motorConfiguration>`'s engine and gears.
fn parse_motor(root: El, choices: &HashMap<String, usize>) -> Option<Motor> {
    let configs: Vec<El> = root.descendants().filter(|e| e.has_tag_name("motorConfiguration")).collect();
    let config = *configs.get(selected(&configs, "motor", choices))?;
    let motor = child(config, "motor");
    let transmission = child(config, "transmission");
    let gears = |tag: &str, attr: &str| -> Vec<f64> {
        transmission
            .into_iter()
            .flat_map(|t| children(t, tag))
            .filter_map(|g| number(g, attr))
            .collect()
    };
    Some(Motor {
        name: text(config, "name"),
        hp: number(config, "hp"),
        max_forward: motor.and_then(|m| number(m, "maxForwardSpeed")),
        max_backward: motor.and_then(|m| number(m, "maxBackwardSpeed")),
        forward: gears("forwardGear", "maxSpeed"),
        backward: gears("backwardGear", "maxSpeed"),
        forward_ratios: gears("forwardGear", "gearRatio"),
        backward_ratios: gears("backwardGear", "gearRatio"),
        brake_force: motor.and_then(|m| number(m, "brakeForce")),
    })
}

/// Each track's art, from the external file a `<crawler>` names.
fn parse_crawlers(root: El, mod_root: &Path, data_dirs: &[PathBuf]) -> Vec<Graft> {
    root.descendants()
        .filter(|e| e.has_tag_name("crawler"))
        .filter_map(|c| {
            let link = text(c, "linkNode")?;
            let bytes = std::fs::read(resolve_file(c.attribute("filename")?, mod_root, data_dirs)?).ok()?;
            let source = clean_xml(&bytes);
            let doc = roxmltree::Document::parse(&source).ok()?;
            let file = child(doc.root_element(), "file")?;
            let left = flag(c, "isLeft").unwrap_or(true);
            Some(Graft {
                file: text(file, "name")?,
                path: text(file, if left { "leftNode" } else { "rightNode" })?,
                link,
                translation: vec3(c, "offset").unwrap_or(DVec3::ZERO),
                rotation: Some(DVec3::ZERO),
                scale: None,
                hide: child(doc.root_element(), "scrollerNodes")
                    .into_iter()
                    .flat_map(|n| children(n, "scrollerNode"))
                    .filter_map(|n| text(n, "node"))
                    .collect(),
                reveal: false,
            })
        })
        .collect()
}

/// Nodes FS only shows while working: particle meshes and fill volumes.
fn parse_shared_lights(root: El) -> Vec<SharedLight> {
    child(root, "lights")
        .into_iter()
        .flat_map(|l| children(l, "sharedLight"))
        .filter_map(|el| {
            Some(SharedLight {
                file: text(el, "filename")?,
                link: text(el, "linkNode").unwrap_or_else(|| "0>".to_owned()),
                // FS sets each named rotation node; a housing has one.
                turn: children(el, "rotationNode")
                    .find_map(|r| vec3(r, "rotation"))
                    .unwrap_or(DVec3::ZERO),
            })
        })
        .collect()
}

fn parse_hidden(root: El) -> Vec<String> {
    let effects = root
        .descendants()
        .filter(|e| e.has_tag_name("effectNode"))
        .filter_map(|e| text(e, "effectNode"));
    // A tool's `<workParticles>`: the soil it throws, drawn as emitter
    // shapes (a ripper's cones under its beam).
    let particles = root
        .descendants()
        .filter(|e| e.has_tag_name("node") && e.ancestors().any(|a| a.has_tag_name("workParticles")))
        .filter_map(|e| text(e, "node"));
    let volumes = root
        .descendants()
        .filter(|e| e.has_tag_name("fillVolume"))
        .flat_map(|f| f.descendants().filter(|e| e.has_tag_name("volume")))
        .filter_map(|e| text(e, "node"));
    effects.chain(particles).chain(volumes).collect()
}

fn parse_loaded_parts(root: El) -> Vec<Graft> {
    child(root, "dynamicallyLoadedParts")
        .into_iter()
        .flat_map(|d| children(d, "dynamicallyLoadedPart"))
        .filter_map(|p| {
            Some(Graft {
                file: text(p, "filename")?,
                path: text(p, "node").unwrap_or_else(|| "0|0".to_owned()),
                link: text(p, "linkNode").unwrap_or_else(|| "0>".to_owned()),
                translation: vec3(p, "position").unwrap_or(DVec3::ZERO),
                rotation: Some(vec3(p, "rotation").unwrap_or(DVec3::ZERO)),
                scale: None,
                hide: Vec::new(),
                reveal: false,
            })
        })
        .collect()
}

/// A file named in an FS XML: `$data/…` against the game's data folders, the
/// rest against the mod. FS swaps `.png` and `.dds` freely.
#[must_use]
pub fn resolve_file(name: &str, base: &Path, data_dirs: &[PathBuf]) -> Option<PathBuf> {
    let name = name.replace('\\', "/");
    let candidates: Vec<PathBuf> = name.strip_prefix("$data/").map_or_else(
        || vec![base.join(&name)],
        |rest| data_dirs.iter().map(|d| d.join(rest)).collect(),
    );
    candidates.into_iter().find_map(|path| {
        if path.is_file() {
            return Some(path);
        }
        ["dds", "png"]
            .iter()
            .map(|ext| path.with_extension(ext))
            .find(|p| p.is_file())
    })
}

impl Vehicle {
    /// Whether a file is an FS vehicle: `<vehicle>` naming an i3d.
    #[must_use]
    pub fn is_vehicle(path: &Path) -> bool {
        let Ok(bytes) = std::fs::read(path) else {
            return false;
        };
        let text = clean_xml(&bytes);
        roxmltree::Document::parse(&text).is_ok_and(|doc| {
            let root = doc.root_element();
            root.has_tag_name("vehicle") && at(root, &["base", "filename"]).is_some()
        })
    }

    /// Read a vehicle XML with some configurations chosen (`category` →
    /// 1-based option) over its defaults.
    ///
    /// # Errors
    /// Unreadable, not XML, or no i3d named.
    pub fn load(
        path: &Path,
        overrides: &HashMap<String, usize>,
        data_dirs: &[PathBuf],
    ) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let source = clean_xml(&bytes);
        let doc = roxmltree::Document::parse(&source)
            .with_context(|| format!("parse {}", path.display()))?;
        let root = doc.root_element();
        let here = path.parent().unwrap_or(Path::new("."));
        let mod_root = here
            .ancestors()
            .find(|d| d.join("modDesc.xml").is_file())
            .unwrap_or(here)
            .to_owned();
        // FS17 states its i3d at the top level, later versions under `<base>`.
        let file = at(root, &["base", "filename"])
            .or_else(|| child(root, "filename"))
            .and_then(|f| f.text())
            .map(str::trim)
            .with_context(|| format!("{} names no i3d", path.display()))?;
        let i3d = [mod_root.join(file), here.join(file)]
            .into_iter()
            .find(|p| p.is_file())
            .with_context(|| format!("{}: no {file}", path.display()))?;

        let mut choices = default_choices(root);
        choices.extend(overrides.iter().map(|(k, v)| (k.clone(), *v)));

        let base = child(root, "base");
        // The components, or the chosen `<componentConfiguration>`'s.
        let components_el = base.and_then(|b| child(b, "components")).or_else(|| {
            let options: Vec<El> = base
                .and_then(|b| child(b, "componentConfigurations"))
                .into_iter()
                .flat_map(|c| children(c, "componentConfiguration"))
                .collect();
            options.get(selected(&options, "component", &choices)).copied()
        });
        let components = components_el
            .into_iter()
            .flat_map(|c| children(c, "component"))
            .map(|c| Component {
                mass: number(c, "mass").unwrap_or(0.0),
                center_of_mass: vec3(c, "centerOfMass").unwrap_or(DVec3::ZERO),
            })
            .collect();
        let degrees = |v: DVec3| v * std::f64::consts::PI / 180.0;
        let joints = components_el
            .into_iter()
            .flat_map(|c| children(c, "joint"))
            .filter_map(|j| {
                Some(ComponentJoint {
                    a: (number(j, "component1")? as usize).checked_sub(1)?,
                    b: (number(j, "component2")? as usize).checked_sub(1)?,
                    node: text(j, "node")?,
                    node_actor: text(j, "nodeActor1"),
                    rot_limit: degrees(vec3(j, "rotLimit").unwrap_or(DVec3::ZERO)),
                    trans_limit: vec3(j, "transLimit").unwrap_or(DVec3::ZERO),
                    rot_spring: vec3(j, "rotLimitSpring").unwrap_or(DVec3::ZERO),
                    rot_damping: vec3(j, "rotLimitDamping").unwrap_or(DVec3::ZERO),
                    trans_spring: vec3(j, "transLimitSpring").unwrap_or(DVec3::ZERO),
                    trans_damping: vec3(j, "transLimitDamping").unwrap_or(DVec3::ZERO),
                })
            })
            .collect();

        let cylindered = child(root, "cylindered");
        // Its own tools and parts, then the chosen `<cylinderedConfiguration>`'s.
        let configured = {
            let options: Vec<El> = cylindered
                .and_then(|c| child(c, "cylinderedConfigurations"))
                .into_iter()
                .flat_map(|c| children(c, "cylinderedConfiguration"))
                .collect();
            options.get(selected(&options, "cylindered", &choices)).copied()
        };
        let list = move |group: &'static str, tag: &'static str| {
            [cylindered, configured]
                .into_iter()
                .flatten()
                .filter_map(move |c| child(c, group))
                .flat_map(move |g| children(g, tag))
        };
        let (mut wheels, mut grafts) = parse_wheels(root, &mod_root, data_dirs, &choices);
        let crawlers = parse_crawler_list(root, &choices);
        for (k, c) in crawlers.iter().enumerate() {
            for w in wheels.iter_mut().filter(|w| c.wheel_nodes.contains(&w.repr)) {
                w.physics.crawler = Some(k);
            }
        }
        grafts.extend(parse_loaded_parts(root));
        grafts.extend(parse_crawlers(root, &mod_root, data_dirs));
        let animations = child(root, "animations")
            .into_iter()
            .flat_map(|a| children(a, "animation"))
            .filter_map(|a| {
                let parts = children(a, "part")
                    .filter_map(|p| {
                        Some(AnimationPart {
                            node: text(p, "node")?,
                            start_rot: vec3(p, "startRot"),
                            end_rot: vec3(p, "endRot"),
                            start_trans: vec3(p, "startTrans"),
                            end_trans: vec3(p, "endTrans"),
                            start_time: number(p, "startTime").unwrap_or(0.0),
                            end_time: number(p, "endTime").unwrap_or_else(|| {
                                number(p, "startTime").unwrap_or(0.0)
                                    + number(p, "duration").unwrap_or(0.0)
                            }),
                        })
                    })
                    .collect();
                Some((text(a, "name")?, Animation { parts }))
            })
            .collect();

        Ok(Self {
            path: path.to_owned(),
            name: at(root, &["storeData", "name"])
                .and_then(|n| {
                    child(n, "en")
                        .and_then(|e| e.text())
                        .or_else(|| n.text())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| {
                    path.file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_default()
                }),
            i3d,
            mappings: child(root, "i3dMappings")
                .into_iter()
                .flat_map(|m| children(m, "i3dMapping"))
                .filter_map(|m| Some((text(m, "id")?, text(m, "node")?)))
                .collect(),
            components,
            joints,
            tools: list("movingTools", "movingTool").map(parse_tool).collect(),
            parts: list("movingParts", "movingPart").map(parse_part).collect(),
            wheels,
            grafts,
            hidden: parse_hidden(root),
            steer_max: root
                .descendants()
                .find(|e| e.has_tag_name("ackermannSteering"))
                .and_then(|e| radians(e, "rotMax")),
            has_shovel: child(root, "shovel").is_some(),
            folding: root
                .descendants()
                .filter(|e| e.has_tag_name("foldingPart") && e.ancestors().any(|a| a.has_tag_name("foldable")))
                .filter_map(|e| text(e, "animationName"))
                .fold(Vec::new(), |mut out, name| {
                    if !out.contains(&name) {
                        out.push(name);
                    }
                    out
                }),
            subsoiler: root
                .descendants()
                .any(|e| e.has_tag_name("cultivator") && flag(e, "isSubsoiler") == Some(true)),
            shared_lights: parse_shared_lights(root),
            shovel_nodes: root
                .descendants()
                .filter(|n| n.has_tag_name("shovelNode"))
                .filter_map(|n| n.attribute("node").map(str::to_owned))
                .collect(),
            tip_animation: root
                .descendants()
                .find(|e| e.has_tag_name("tipSide"))
                .and_then(|t| child(t, "animation"))
                .and_then(|a| text(a, "name")),
            door_animation: root
                .descendants()
                .find(|e| e.has_tag_name("tipSide"))
                .and_then(|t| child(t, "doorAnimation"))
                .and_then(|a| text(a, "name")),
            fill_volume: root
                .descendants()
                .find(|e| e.has_tag_name("volume") && e.ancestors().any(|a| a.has_tag_name("fillVolume")))
                .and_then(|e| text(e, "node")),
            steering_wheel: root
                .descendants()
                .find(|e| e.has_tag_name("steeringWheel"))
                .and_then(|e| text(e, "node")),
            steer_center: root
                .descendants()
                .find(|e| e.has_tag_name("ackermannSteering"))
                .and_then(|e| text(e, "rotCenterNode")),
            speed_rotating: root
                .descendants()
                .filter(|n| n.has_tag_name("speedRotatingPart"))
                .filter_map(|n| n.attribute("node").map(str::to_owned))
                .collect(),
            crawler_nodes: root
                .descendants()
                .filter(|e| e.has_tag_name("crawler"))
                .filter_map(|e| text(e, "linkNode"))
                .collect(),
            attacher_configs: root
                .descendants()
                .filter(|e| e.has_tag_name("attacherJointConfiguration"))
                .enumerate()
                .map(|(i, e)| e.attribute("name").map_or_else(|| (i + 1).to_string(), str::to_owned))
                .collect(),
            attachers: parse_attachers(root, "attacherJoints", "attacherJoint", &choices),
            inputs: parse_attachers(root, "inputAttacherJoints", "inputAttacherJoint", &choices),
            animations,
            changes: object_changes(root, &choices),
            motorized: child(root, "motorized").is_some(),
            dashboards: root
                .descendants()
                .filter(|e| e.has_tag_name("dashboard") && e.attribute("displayType") == Some("ROT"))
                .filter_map(|e| {
                    let list = |attr: &str| -> Vec<f64> {
                        e.attribute(attr)
                            .unwrap_or("0")
                            .split_whitespace()
                            .filter_map(|t| t.parse().ok())
                            .collect()
                    };
                    Some(Dashboard {
                        node: text(e, "node")?,
                        value: text(e, "valueType").unwrap_or_default(),
                        axis: text(e, "axis"),
                        rot_axis: number(e, "rotAxis").map(|a| (a as usize).clamp(1, 3) - 1),
                        min_rot: list("minRot"),
                        max_rot: list("maxRot"),
                    })
                })
                .collect(),
            hoses: at(root, &["connectionHoses"])
                .into_iter()
                .flat_map(|c| children(c, "localHose"))
                .filter_map(|h| {
                    let (start, end) = (child(h, "hose")?, child(h, "target")?);
                    Some(LocalHose {
                        node: text(start, "node")?,
                        target: text(end, "node")?,
                        length: number(start, "length").unwrap_or(0.0),
                        diameter: number(start, "diameter").unwrap_or(0.03),
                        tool_only: end.attribute("attacherJointIndices").is_some(),
                    })
                })
                .collect(),
            inside_camera: root
                .descendants()
                .filter(|e| e.has_tag_name("camera") && e.attribute("isInside") == Some("true"))
                .find_map(|e| text(e, "node")),
            exhaust: root
                .descendants()
                .find(|e| e.has_tag_name("exhaustEffect"))
                .and_then(|e| text(e, "node")),
            articulation: child(root, "articulatedAxis").and_then(|a| {
                Some(Articulation {
                    joint: (number(a, "componentJointIndex")? as usize).checked_sub(1)?,
                    range: [radians(a, "rotMin")?, radians(a, "rotMax")?],
                    speed: radians(a, "rotSpeed").map_or(0.0, f64::abs),
                })
            }),
            motor: parse_motor(root, &choices),
            differentials: root
                .descendants()
                .filter(|e| e.has_tag_name("differential"))
                .take_while({
                    // Only the first configuration's.
                    let first = root.descendants().find(|e| e.has_tag_name("differentials"));
                    move |e| first.is_some_and(|f| e.ancestors().any(|a| a == f))
                })
                .map(|d| {
                    let pair = |a: &str, b: &str| Some([number(d, a)? as usize, number(d, b)? as usize]);
                    Differential {
                        torque_ratio: number(d, "torqueRatio").unwrap_or(0.5),
                        max_speed_ratio: number(d, "maxSpeedRatio").unwrap_or(1.0),
                        wheels: pair("wheelIndex1", "wheelIndex2"),
                        differentials: pair("differentialIndex1", "differentialIndex2"),
                    }
                })
                .collect(),
            crawlers,
            mod_root,
        })
    }

    /// A node reference: a mapping id, an index path, or a unique name.
    #[must_use]
    pub fn node(&self, scene: &Scene, reference: &str) -> Option<NodeId> {
        if let Some(path) = self.mappings.get(reference) {
            return scene.at_path(path);
        }
        if reference.contains('>') {
            return scene.at_path(reference);
        }
        let mut hits = scene
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.name == reference);
        let (index, _) = hits.next()?;
        hits.next()
            .is_none()
            .then(|| NodeId(u32::try_from(index).unwrap_or(u32::MAX)))
    }

    /// Put the scene in the pose FS loads this vehicle in: the selected
    /// configurations' changes, then, unless `authored`, every tool at its
    /// start position.
    pub fn pose(&self, scene: &mut Scene, authored: bool) {
        for (reference, change) in &self.changes {
            let Some(id) = self.node(scene, reference) else {
                continue;
            };
            let node = scene.node_mut(id);
            if let Some(visible) = change.visible {
                node.visible = visible;
            }
            if let Some(translation) = change.translation {
                node.translation = translation;
            }
            if let Some(rotation) = change.rotation {
                node.rotation = rotation;
            }
        }
        for reference in &self.hidden {
            if let Some(id) = self.node(scene, reference) {
                scene.node_mut(id).visible = false;
            }
        }
        if authored {
            return;
        }
        for tool in &self.tools {
            let targets: Vec<NodeId> = [Some(&tool.node), tool.delayed.as_ref()]
                .into_iter()
                .flatten()
                .filter_map(|r| self.node(scene, r))
                .collect();
            for id in targets {
                let node = scene.node_mut(id);
                match tool.motion {
                    Some(Motion::Rotation { axis, start: Some(start), .. }) => {
                        node.rotation[axis] = start.to_degrees();
                    }
                    Some(Motion::Translation { axis, start: Some(start), .. }) => {
                        node.translation[axis] = start;
                    }
                    _ => {}
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::tyre_size;

    #[test]
    fn tyre_sizes() {
        let near = |dimensions: &str, radius: f64, width: f64| {
            let (r, w) = tyre_size(dimensions).unwrap();
            assert!((r - radius).abs() < 1e-3 && (w - width).abs() < 1e-3, "{dimensions}: {r} {w}");
        };
        near("650_65R25", 0.74, 0.65);
        near("315_80R22_5", 0.5378, 0.315);
        near("IF710_70R42", 1.0304, 0.71);
        near("20.5R25", 0.7605, 0.5207);
        assert!(tyre_size("wide").is_none());
    }
}
