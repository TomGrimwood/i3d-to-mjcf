//! The `.i3d` scene graph.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use glam::{DAffine3, DMat3, DVec3, EulerRot};

use super::{Shapes, clean_xml};

/// Degrees below which a node's `rotation` is exporter noise.
const ROTATION_NOISE: f64 = 1e-3;

/// A node of [`Scene::nodes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub u32);

impl NodeId {
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeKind {
    Group,
    Shape,
    Other,
}

/// One placed element.
#[derive(Clone, Debug)]
pub struct Node {
    pub name: String,
    pub kind: NodeKind,
    pub translation: DVec3,
    /// Euler degrees, applied X then Y then Z.
    pub rotation: DVec3,
    pub scale: DVec3,
    pub shape: Option<u32>,
    pub materials: Vec<u32>,
    pub visible: bool,
    pub non_renderable: bool,
    /// A physics shape that is not a trigger volume.
    pub collides: bool,
    /// `nodeId`s a skinned shape's bone indices name.
    pub skin_bind: Vec<u32>,
    pub node_id: Option<u32>,
    pub parent: Option<NodeId>,
    pub children: Vec<NodeId>,
}

impl Node {
    /// Placement in the parent's frame.
    #[must_use]
    pub fn local(&self) -> DAffine3 {
        DAffine3::from_translation(self.translation)
            * DAffine3::from_mat3(self.rotation_matrix())
            * DAffine3::from_scale(self.scale)
    }

    #[must_use]
    pub fn rotation_matrix(&self) -> DMat3 {
        // Exporter noise (values like -1.4e-5) is no rotation at all.
        if self.rotation.abs().max_element() < ROTATION_NOISE {
            return DMat3::IDENTITY;
        }
        let r = self.rotation * std::f64::consts::PI / 180.0;
        DMat3::from_euler(EulerRot::ZYX, r.z, r.y, r.x)
    }

    /// The axis, in the parent's frame, that changing Euler angle `axis`
    /// (0, 1, 2) turns this node about.
    #[must_use]
    pub fn euler_axis(&self, axis: usize) -> DVec3 {
        let r = self.rotation * std::f64::consts::PI / 180.0;
        match axis {
            0 => DMat3::from_rotation_z(r.z) * DMat3::from_rotation_y(r.y) * DVec3::X,
            1 => DMat3::from_rotation_z(r.z) * DVec3::Y,
            _ => DVec3::Z,
        }
    }
}

/// One `<Material>`.
#[derive(Clone, Debug)]
pub struct Material {
    pub id: u32,
    pub name: String,
    pub texture: Option<u32>,
    pub diffuse: Option<[f64; 4]>,
    pub color_scale: Option<[f64; 3]>,
    /// A `colorMask` shader's `colorMat0..7`, linear: a face names its slot
    /// in its texture coordinates.
    pub color_mask: Option<[[f64; 3]; 8]>,
    pub alpha_blend: bool,
}

/// A `<Light>`'s own parameters, as the i3d states them. FS lights shine
/// down their node's -Z.
#[derive(Clone, Debug, PartialEq)]
pub struct LightSource {
    /// `spot`, `point` or `directional`.
    pub kind: String,
    /// Linear RGB; its size is the light's strength (FS has no other).
    pub color: [f64; 3],
    /// Where it has faded to nothing, metres.
    pub range: f64,
    /// A spot's full cone, degrees.
    pub cone_angle: f64,
    /// How sharply a spot fades towards its cone's edge: an exponent.
    pub drop_off: f64,
    pub casts_shadows: bool,
}

/// A `<Camera>`'s lens. FS cameras look down their node's -Z, +Y up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lens {
    /// Vertical field of view, degrees.
    pub fov: f64,
    pub near: f64,
    pub far: f64,
}

/// A `<ReferenceNode>`'s link: the node at index path `child` of `file`
/// (as the file's `<Files>` names it: relative to it, or `$data/…`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reference {
    pub file: String,
    pub child: String,
}

/// How one file's ids map into the scene it was imported to.
#[derive(Clone, Copy, Debug)]
pub struct Imported {
    file: u32,
    material: u32,
    shape: u32,
}

/// A parsed `.i3d`.
#[derive(Clone, Debug)]
pub struct Scene {
    pub path: PathBuf,
    /// Parents before children.
    pub nodes: Vec<Node>,
    pub roots: Vec<NodeId>,
    pub shapes_file: Option<PathBuf>,
    pub files: HashMap<u32, String>,
    pub materials: HashMap<u32, Material>,
    pub by_node_id: HashMap<u32, NodeId>,
    /// The `<Light>` and `<Camera>` nodes' own parameters.
    pub lights: HashMap<NodeId, LightSource>,
    pub lenses: HashMap<NodeId, Lens>,
    /// The `<ReferenceNode>`s: where each links in another file's node.
    pub references: HashMap<NodeId, Reference>,
    /// How many nodes are the file's own; the rest were grafted on.
    pub own_nodes: usize,
}

/// Whether a shape's name says it is a lesser level of detail (`lod1_left`).
fn coarser(name: &str) -> bool {
    let name = name.to_lowercase();
    name.split("lod").skip(1).any(|n| n.starts_with(|c: char| ('1'..='9').contains(&c)))
}

const fn node_kind(tag: &str) -> Option<NodeKind> {
    match tag.as_bytes() {
        // A reference stands where its file's node goes: a group, whatever
        // that file holds, so the index paths past it count it.
        b"TransformGroup" | b"ReferenceNode" => Some(NodeKind::Group),
        b"Shape" => Some(NodeKind::Shape),
        b"Light" | b"Camera" | b"Audio" => Some(NodeKind::Other),
        _ => None,
    }
}

fn vec3(el: roxmltree::Node, attr: &str, default: DVec3) -> DVec3 {
    let Some(raw) = el.attribute(attr) else {
        return default;
    };
    let v: Vec<f64> = raw.split_whitespace().filter_map(|t| t.parse().ok()).collect();
    if v.len() == 3 {
        DVec3::new(v[0], v[1], v[2])
    } else {
        default
    }
}

fn is_true(el: roxmltree::Node, attr: &str) -> bool {
    el.attribute(attr) == Some("true")
}

impl Scene {
    /// Parse an `.i3d`.
    ///
    /// # Errors
    /// Unreadable, not XML, or no `<Scene>`.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let text = clean_xml(&bytes);
        let doc = roxmltree::Document::parse(&text)
            .with_context(|| format!("parse {}", path.display()))?;
        let root = doc.root_element();
        let child = |tag: &str| root.children().find(|c| c.has_tag_name(tag));
        let scene = child("Scene").with_context(|| format!("{} has no <Scene>", path.display()))?;

        let mut out = Self {
            path: path.to_owned(),
            nodes: Vec::new(),
            roots: Vec::new(),
            shapes_file: child("Shapes")
                .and_then(|s| s.attribute("externalShapesFile"))
                .map(|f| path.with_file_name(f)),
            files: HashMap::new(),
            materials: HashMap::new(),
            by_node_id: HashMap::new(),
            lights: HashMap::new(),
            lenses: HashMap::new(),
            references: HashMap::new(),
            own_nodes: 0,
        };
        if let Some(files) = child("Files") {
            for f in files.children().filter(|c| c.has_tag_name("File")) {
                if let (Some(id), Some(name)) = (
                    f.attribute("fileId").and_then(|v| v.parse().ok()),
                    f.attribute("filename"),
                ) {
                    out.files.insert(id, name.to_owned());
                }
            }
        }
        if let Some(materials) = child("Materials") {
            for m in materials.children().filter(|c| c.has_tag_name("Material")) {
                if let Some(material) = parse_material(m) {
                    out.materials.insert(material.id, material);
                }
            }
        }
        for el in scene.children().filter(|c| c.is_element()) {
            if let Some(id) = out.add(el, None) {
                out.roots.push(id);
            }
        }
        out.own_nodes = out.nodes.len();
        Ok(out)
    }

    fn add(&mut self, el: roxmltree::Node, parent: Option<NodeId>) -> Option<NodeId> {
        let kind = node_kind(el.tag_name().name())?;
        let id = NodeId(u32::try_from(self.nodes.len()).ok()?);
        let physics = ["static", "dynamic", "kinematic", "compound", "compoundChild"];
        let node_id = el.attribute("nodeId").and_then(|v| v.parse().ok());
        self.nodes.push(Node {
            name: el.attribute("name").unwrap_or_default().to_owned(),
            kind,
            translation: vec3(el, "translation", DVec3::ZERO),
            rotation: vec3(el, "rotation", DVec3::ZERO),
            scale: vec3(el, "scale", DVec3::ONE),
            shape: el.attribute("shapeId").and_then(|v| v.parse().ok()),
            materials: el
                .attribute("materialIds")
                .unwrap_or_default()
                .split(',')
                .filter_map(|v| v.trim().parse().ok())
                .collect(),
            visible: el.attribute("visibility") != Some("false"),
            non_renderable: is_true(el, "nonRenderable"),
            collides: physics.iter().any(|a| is_true(el, a)) && !is_true(el, "trigger"),
            skin_bind: el
                .attribute("skinBindNodeIds")
                .unwrap_or_default()
                .split_whitespace()
                .filter_map(|v| v.parse().ok())
                .collect(),
            node_id,
            parent,
            children: Vec::new(),
        });
        if let Some(n) = node_id {
            self.by_node_id.insert(n, id);
        }
        match el.tag_name().name() {
            "Light" => {
                self.lights.insert(id, parse_light(el));
            }
            "ReferenceNode" => {
                let file = el
                    .attribute("referenceId")
                    .and_then(|v| v.parse().ok())
                    .and_then(|f: u32| self.files.get(&f).cloned());
                if let Some(file) = file {
                    let child = el.attribute("referenceChildPath").unwrap_or("0").to_owned();
                    self.references.insert(id, Reference { file, child });
                }
            }
            "Camera" => {
                let number = |attr: &str, default: f64| el.attribute(attr).and_then(|v| v.trim().parse().ok()).unwrap_or(default);
                let lens = Lens { fov: number("fov", 60.0), near: number("nearClip", 0.1), far: number("farClip", 5000.0) };
                self.lenses.insert(id, lens);
            }
            _ => {}
        }
        for child in el.children().filter(|c| c.is_element()) {
            if let Some(child) = self.add(child, Some(id)) {
                self.nodes[id.index()].children.push(child);
            }
        }
        // `lodDistance="0 45"`: its first child is what is drawn up close,
        // the next the same part again, coarser, from that far off. Children
        // past the distances are parts of their own (a twin tyre's second),
        // a coarser one among them told by its name.
        if let Some(distances) = el.attribute("lodDistance") {
            let levels = distances.split_whitespace().count();
            let children = self.nodes[id.index()].children.clone();
            for (k, child) in children.into_iter().enumerate().skip(1) {
                let child = &mut self.nodes[child.index()];
                if k < levels || coarser(&child.name) {
                    child.visible = false;
                }
            }
        }
        Some(id)
    }

    #[must_use]
    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.index()]
    }

    pub fn node_mut(&mut self, id: NodeId) -> &mut Node {
        &mut self.nodes[id.index()]
    }

    /// Every node's placement in scene coordinates, FS axes, scale included.
    #[must_use]
    pub fn worlds(&self) -> Vec<DAffine3> {
        let mut out: Vec<DAffine3> = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let local = node.local();
            out.push(node.parent.map_or(local, |p| out[p.index()] * local));
        }
        out
    }

    /// Whether each node is drawn: its own flag and all its ancestors'.
    #[must_use]
    pub fn visibility(&self) -> Vec<bool> {
        let mut out: Vec<bool> = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let above = node.parent.is_none_or(|p| out[p.index()]);
            out.push(node.visible && above);
        }
        out
    }

    /// Follow an index path like `0>0|1|0`.
    #[must_use]
    pub fn at_path(&self, path: &str) -> Option<NodeId> {
        let (head, tail) = path.split_once('>').unwrap_or((path, ""));
        let mut node = *self.roots.get(head.trim().parse::<usize>().ok()?)?;
        for step in tail.split('|').filter(|s| !s.trim().is_empty()) {
            node = *self.node(node).children.get(step.trim().parse::<usize>().ok()?)?;
        }
        Some(node)
    }

    /// Follow a path from the file's root, like `0|0`, as FS's `indexToObject`.
    #[must_use]
    pub fn at_index(&self, path: &str) -> Option<NodeId> {
        let mut steps = path.split(['|', '>']).filter(|s| !s.trim().is_empty());
        let mut node = *self.roots.get(steps.next()?.trim().parse::<usize>().ok()?)?;
        for step in steps {
            node = *self.node(node).children.get(step.trim().parse::<usize>().ok()?)?;
        }
        Some(node)
    }

    /// Take in another file's materials, textures and shapes, and return
    /// how its ids map into this scene.
    pub fn import(&mut self, source: &Self, own: &mut Shapes, shapes: Shapes) -> Imported {
        let next = |keys: &mut dyn Iterator<Item = u32>| keys.max().map_or(0, |k| k + 1);
        let ids = Imported {
            file: next(&mut self.files.keys().copied()),
            material: next(&mut self.materials.keys().copied()),
            shape: next(&mut own.by_id.keys().copied()),
        };
        let dir = source.path.parent().unwrap_or(Path::new("."));
        for (id, name) in &source.files {
            let name = if name.starts_with('$') {
                name.clone()
            } else {
                dir.join(name).to_string_lossy().into_owned()
            };
            self.files.insert(id + ids.file, name);
        }
        for (id, material) in &source.materials {
            let mut material = material.clone();
            material.id = id + ids.material;
            material.texture = material.texture.map(|t| t + ids.file);
            self.materials.insert(material.id, material);
        }
        for (id, mut shape) in shapes.by_id {
            shape.id = id + ids.shape;
            own.by_id.insert(shape.id, shape);
        }
        ids
    }

    /// Copy `root` of an imported file under `parent`.
    pub fn graft(&mut self, source: &Self, root: NodeId, parent: NodeId, ids: &Imported) -> NodeId {
        let node_ids = self.by_node_id.keys().max().map_or(0, |k| k + 1);
        let top = self.copy(source, root, parent, ids, node_ids);
        self.node_mut(parent).children.push(top);
        top
    }

    fn copy(&mut self, source: &Self, id: NodeId, parent: NodeId, ids: &Imported, node_ids: u32) -> NodeId {
        let at = NodeId(self.nodes.len() as u32);
        let mut node = source.node(id).clone();
        node.parent = Some(parent);
        node.children.clear();
        node.shape = node.shape.map(|s| s + ids.shape);
        node.materials.iter_mut().for_each(|m| *m += ids.material);
        node.skin_bind.iter_mut().for_each(|b| *b += node_ids);
        node.node_id = node.node_id.map(|n| n + node_ids);
        if let Some(n) = node.node_id {
            self.by_node_id.insert(n, at);
        }
        if let Some(light) = source.lights.get(&id) {
            self.lights.insert(at, light.clone());
        }
        if let Some(lens) = source.lenses.get(&id) {
            self.lenses.insert(at, *lens);
        }
        self.nodes.push(node);
        for &child in &source.node(id).children {
            let copied = self.copy(source, child, at, ids, node_ids);
            self.nodes[at.index()].children.push(copied);
        }
        at
    }

    /// A node's index path, such as `0>0|1|0`.
    #[must_use]
    pub fn path_of(&self, id: NodeId) -> String {
        let mut steps = Vec::new();
        let mut at = id;
        while let Some(parent) = self.node(at).parent {
            let index = self.node(parent).children.iter().position(|c| *c == at).unwrap_or(0);
            steps.push(index.to_string());
            at = parent;
        }
        steps.reverse();
        let root = self.roots.iter().position(|r| *r == at).unwrap_or(0);
        format!("{root}>{}", steps.join("|"))
    }

    /// The scene root above a node.
    #[must_use]
    pub fn root_of(&self, mut id: NodeId) -> NodeId {
        while let Some(parent) = self.node(id).parent {
            id = parent;
        }
        id
    }

    /// Whether `id` is `ancestor` or below it.
    #[must_use]
    pub fn is_under(&self, mut id: NodeId, ancestor: NodeId) -> bool {
        loop {
            if id == ancestor {
                return true;
            }
            match self.node(id).parent {
                Some(parent) => id = parent,
                None => return false,
            }
        }
    }
}

/// A `<Light>`'s attributes, with GIANTS Editor's defaults for any left out.
fn parse_light(el: roxmltree::Node) -> LightSource {
    let number = |attr: &str, default: f64| el.attribute(attr).and_then(|v| v.trim().parse().ok()).unwrap_or(default);
    let color = vec3(el, "color", DVec3::ONE);
    LightSource {
        kind: el.attribute("type").unwrap_or("point").to_owned(),
        color: color.to_array(),
        range: number("range", 1.0),
        cone_angle: number("coneAngle", 60.0),
        drop_off: number("dropOff", 4.0),
        casts_shadows: is_true(el, "castShadowMap"),
    }
}

fn parse_material(m: roxmltree::Node) -> Option<Material> {
    let id = m.attribute("materialId")?.parse().ok()?;
    let numbers = |raw: &str| -> Vec<f64> {
        raw.split_whitespace().filter_map(|t| t.parse().ok()).collect()
    };
    let diffuse = m.attribute("diffuseColor").map(numbers).and_then(|v| {
        (v.len() >= 3).then(|| [v[0], v[1], v[2], v.get(3).copied().unwrap_or(1.0)])
    });
    let color_scale = m
        .children()
        .find(|c| c.has_tag_name("CustomParameter") && c.attribute("name") == Some("colorScale"))
        .and_then(|c| c.attribute("value"))
        .map(numbers)
        .and_then(|v| (v.len() >= 3).then(|| [v[0], v[1], v[2]]));
    let color_mask = m
        .attribute("customShaderVariation")
        .is_some_and(|v| v.contains("colorMask"))
        .then(|| {
            let mut slots = [[0.5; 3]; 8];
            for c in m.children().filter(|c| c.has_tag_name("CustomParameter")) {
                let index = c.attribute("name").and_then(|n| n.strip_prefix("colorMat")).and_then(|n| n.parse::<usize>().ok());
                if let (Some(i), Some(v)) = (index, c.attribute("value").map(numbers))
                    && i < 8 && v.len() >= 3 {
                        slots[i] = [v[0], v[1], v[2]];
                    }
            }
            slots
        });
    Some(Material {
        id,
        name: m.attribute("name").unwrap_or_default().to_owned(),
        texture: m
            .children()
            .find(|c| c.has_tag_name("Texture"))
            .and_then(|t| t.attribute("fileId"))
            .and_then(|v| v.parse().ok()),
        diffuse,
        color_scale,
        color_mask,
        alpha_blend: m.attribute("alphaBlending") == Some("true"),
    })
}
