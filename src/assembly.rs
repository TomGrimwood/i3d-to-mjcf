//! What FS links into a vehicle at load: dynamically loaded parts, wheel
//! art and the i3d's own `<ReferenceNode>`s. All are "this node of that
//! i3d, under this node of ours". A lamp housing whose art is the base
//! game's, which no mod carries, is stood in for by a plain box.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use glam::{DMat3, DVec3, EulerRot};

use crate::i3d::{Imported, Material, Node, NodeId, NodeKind, Scene, Shape, Shapes};
use crate::vehicle::{Vehicle, resolve_file};

/// A real light this near a shared housing's link node is its own, m.
pub const LIGHT_REACH: f64 = 0.35;
/// A stand-in housing's material's name.
const STAND_IN: &str = "standInHousing";
/// A stand-in housing's colour: black plastic.
const HOUSING_COLOUR: [f64; 3] = [0.04, 0.04, 0.04];

/// Link each `<ReferenceNode>`'s node of its file under it, where the file
/// is on this machine: relative to the i3d, or `$data/…` in `data_dirs`.
/// The reference's own placement places it.
pub fn link_references(scene: &mut Scene, shapes: &mut Shapes, data_dirs: &[PathBuf]) {
    let base = scene.path.parent().map(Path::to_owned).unwrap_or_default();
    let mut references: Vec<_> = scene
        .references
        .iter()
        .filter(|(id, _)| id.index() < scene.own_nodes)
        .map(|(id, r)| (*id, r.clone()))
        .collect();
    references.sort_by_key(|(id, _)| *id);
    let mut files: HashMap<PathBuf, Option<(Scene, Imported)>> = HashMap::new();
    for (link, reference) in references {
        let Some(path) = resolve_file(&reference.file, &base, data_dirs) else { continue };
        let entry = files.entry(path).or_insert_with_key(|p| open(p, scene, shapes));
        let Some((source, ids)) = entry else { continue };
        let Some(root) = source.at_index(&reference.child) else { continue };
        let top = scene.graft(source, root, link, ids);
        let node = scene.node_mut(top);
        node.translation = DVec3::ZERO;
        node.rotation = DVec3::ZERO;
        hide_variants(scene, top);
    }
}

/// A box where each shared lamp housing stands whose art did not come in
/// (the base game's, under `$data`), of its kind's usual size
/// ([`housing_size`]): its back on the link node, its lens face out along
/// the link's +Z as the housing's `rotationNode` turns it, as FS lays a
/// shared light on its link. A `<ReferenceNode>` link is turned as its
/// file's art needs, which is the base game's and not here: its housing
/// faces the way the real light beside it (within [`LIGHT_REACH`]) shines.
pub fn stand_in_housings(v: &Vehicle, scene: &mut Scene, shapes: &mut Shapes) {
    let mut material = None;
    let world = scene.worlds();
    let visible = scene.visibility();
    // Each real light shown: where it is and the way it shines (its -Z).
    let lights: Vec<(DVec3, DVec3)> = scene
        .lights
        .keys()
        .filter(|id| scene.node(**id).parent.is_none_or(|p| visible[p.index()]))
        .map(|id| {
            let at = world[id.index()];
            (at.translation, -(at.matrix3 * DVec3::Z).normalize_or_zero())
        })
        .collect();
    for light in &v.shared_lights {
        let Some(size) = housing_kind(&light.file).map(housing_size) else { continue };
        let Some(link) = v.node(scene, &light.link) else { continue };
        if drawn_below(scene, link) {
            continue;
        }
        let here = world[link.index()];
        let referenced = scene.references.contains_key(&link);
        let beside = lights
            .iter()
            .filter(|_| referenced)
            .map(|(at, aim)| (at.distance(here.translation), *aim))
            .filter(|(d, _)| *d < LIGHT_REACH)
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let rotation = beside.map_or(light.turn, |(_, aim)| facing(here.matrix3, aim));
        let material = *material.get_or_insert_with(|| {
            let id = scene.materials.keys().max().map_or(0, |m| m + 1);
            scene.materials.insert(
                id,
                Material {
                    id,
                    name: STAND_IN.to_owned(),
                    texture: None,
                    diffuse: None,
                    color_scale: Some(HOUSING_COLOUR),
                    color_mask: None,
                    alpha_blend: false,
                },
            );
            id
        });
        let shape = shapes.by_id.keys().max().map_or(0, |s| s + 1);
        shapes.by_id.insert(shape, housing_box(shape, size));
        let at = NodeId(u32::try_from(scene.nodes.len()).unwrap_or(u32::MAX));
        let name = format!("{}_housing", scene.node(link).name);
        scene.nodes.push(Node {
            name,
            kind: NodeKind::Shape,
            translation: DVec3::ZERO,
            rotation,
            scale: DVec3::ONE,
            shape: Some(shape),
            materials: vec![material],
            visible: true,
            non_renderable: false,
            collides: false,
            skin_bind: Vec::new(),
            node_id: None,
            parent: Some(link),
            children: Vec::new(),
        });
        scene.node_mut(link).children.push(at);
    }
}

/// Euler degrees, as a node's `rotation`, that turn a node whose parent
/// is placed by `parent` (FS axes) to face `aim` (in the scene) down its
/// +Z, its +Y as near the parent's as that leaves.
fn facing(parent: DMat3, aim: DVec3) -> DVec3 {
    let inverse = parent.inverse();
    let z = (inverse * aim).normalize_or(DVec3::Z);
    let up = if z.y.abs() < 0.9 { DVec3::Y } else { DVec3::Z };
    let x = up.cross(z).normalize();
    let (rz, ry, rx) = DMat3::from_cols(x, z.cross(x), z).to_euler(EulerRot::ZYX);
    DVec3::new(rx, ry, rz) * (180.0 / std::f64::consts::PI)
}

/// Whether a node is a stand-in housing: drawn, but no part of the
/// vehicle's mass, which FS weighs without its lamps.
#[must_use]
pub fn is_stand_in(scene: &Scene, id: NodeId) -> bool {
    let node = scene.node(id);
    node.materials
        .first()
        .and_then(|m| scene.materials.get(m))
        .is_some_and(|m| m.name == STAND_IN)
}

/// The stand-in housing [`stand_in_housings`] put under a link node, if it
/// put one: its node and size.
#[must_use]
pub fn stand_in(scene: &Scene, shapes: &Shapes, link: NodeId) -> Option<(NodeId, DVec3)> {
    scene.node(link).children.iter().find_map(|&c| {
        if !is_stand_in(scene, c) {
            return None;
        }
        let node = scene.node(c);
        let shape = shapes.by_id.get(&node.shape?)?;
        let far = shape.positions.iter().fold([0.0f32; 3], |m, p| [m[0].max(p[0]), m[1].max(p[1]), m[2].max(p[2])]);
        Some((c, DVec3::new(2.0 * f64::from(far[0]), 2.0 * f64::from(far[1]), f64::from(far[2]))))
    })
}

/// Whether anything is drawn at or below a node.
fn drawn_below(scene: &Scene, id: NodeId) -> bool {
    let mut stack = vec![id];
    while let Some(n) = stack.pop() {
        let node = scene.node(n);
        if node.kind == NodeKind::Shape && !node.non_renderable {
            return true;
        }
        stack.extend(node.children.iter().copied());
    }
    false
}

/// A shared housing's kind from its file's name (a maker's prefix, as
/// `hella`, aside): `work`, `head`, `indicator`, `brake` (a rear cluster),
/// `marker` or `detail`; `None` for a reflector.
#[must_use]
pub fn housing_kind(file: &str) -> Option<&'static str> {
    let f = file.to_ascii_lowercase();
    let name = f.rsplit('/').next().unwrap_or(&f);
    Some(if f.contains("reflector") {
        return None;
    } else if name.contains("workinglight") {
        "work"
    } else if name.contains("frontlight") {
        "head"
    } else if name.contains("rearlight") && name.contains("orange") {
        "indicator"
    } else if name.contains("rearlight") {
        "brake"
    } else if name.contains("sidemarker") {
        "marker"
    } else {
        "detail"
    })
}

/// A shared housing's size by its kind: across, up and out along its
/// beam, metres. Assumed: about the base game's lamps of each kind, which no
/// mod carries.
#[must_use]
pub fn housing_size(kind: &str) -> DVec3 {
    let [w, h, d] = match kind {
        "work" => [0.13, 0.11, 0.08],
        "head" => [0.22, 0.13, 0.1],
        "indicator" => [0.12, 0.08, 0.05],
        "brake" => [0.26, 0.11, 0.06],
        "marker" => [0.08, 0.04, 0.03],
        // A number plate's lamp, and anything else small.
        _ => [0.07, 0.03, 0.03],
    };
    DVec3::new(w, h, d)
}

/// A closed box in FS's axes: `size.x` across, `size.y` up, from z = 0
/// out to `size.z`, its faces wound outward.
fn housing_box(id: u32, size: DVec3) -> Shape {
    let corner = |i: usize| {
        [
            if i & 1 == 0 { -0.5 * size.x } else { 0.5 * size.x },
            if i & 2 == 0 { -0.5 * size.y } else { 0.5 * size.y },
            if i & 4 == 0 { 0.0 } else { size.z },
        ]
    };
    let positions: Vec<[f32; 3]> = (0..8).map(|i| corner(i).map(|c| c as f32)).collect();
    // Each face: the corners with `bit` set to `side`, in a ring.
    let mut indices = Vec::with_capacity(36);
    for bit in [1usize, 2, 4] {
        for side in [0, bit] {
            let others: Vec<usize> = [1usize, 2, 4].into_iter().filter(|b| *b != bit).collect();
            let ring = [0, others[0], others[0] | others[1], others[1]].map(|o| (o | side) as u32);
            let p = |k: usize| DVec3::from_array(corner(ring[k] as usize));
            let normal = (p(1) - p(0)).cross(p(2) - p(0));
            let out = DVec3::from_array(corner(side)) - DVec3::from_array(corner(side ^ bit));
            let ring = if normal.dot(out) > 0.0 { ring } else { [ring[0], ring[3], ring[2], ring[1]] };
            indices.extend([ring[0], ring[1], ring[2], ring[0], ring[2], ring[3]]);
        }
    }
    Shape {
        name: STAND_IN.to_owned(),
        id,
        positions,
        uvs: None,
        indices,
        subsets: vec![(0, 36)],
        skin: None,
        no_bind_pose: false,
    }
}

/// Link every part the vehicle names. A file not on this machine (the base
/// game's `$data`) is left out.
pub fn graft_parts(v: &Vehicle, scene: &mut Scene, shapes: &mut Shapes, data_dirs: &[PathBuf]) {
    let mut files: HashMap<PathBuf, Option<(Scene, Imported)>> = HashMap::new();
    for graft in &v.grafts {
        let Some(link) = v.node(scene, &graft.link) else { continue };
        let Some(path) = resolve_file(&graft.file, &v.mod_root, data_dirs) else { continue };
        let entry = files
            .entry(path)
            .or_insert_with_key(|p| open(p, scene, shapes));
        let Some((source, ids)) = entry else { continue };
        let Some(root) = source.at_index(&graft.path) else { continue };
        let top = scene.graft(source, root, link, ids);
        if graft.reveal {
            scene.node_mut(link).visible = true;
        }
        let node = scene.node_mut(top);
        node.translation = graft.translation;
        if let Some(rotation) = graft.rotation {
            node.rotation = rotation;
        }
        if let Some(scale) = graft.scale {
            node.scale = scale;
        }
        hide_variants(scene, top);
        for path in &graft.hide {
            let below = path.split(['|', '>']).filter(|p| !p.is_empty()).try_fold(top, |at, step| {
                scene.node(at).children.get(step.trim().parse::<usize>().ok()?).copied()
            });
            if let Some(id) = below {
                scene.node_mut(id).visible = false;
            }
        }
    }
}

/// A shared file's alternatives, which the engine picks between at load: the
/// lesser detail levels and the mud overlay.
fn hide_variants(scene: &mut Scene, top: NodeId) {
    let mut stack = vec![top];
    while let Some(id) = stack.pop() {
        let node = scene.node(id);
        let name = node.name.as_str();
        let lesser = name.strip_prefix("lod").and_then(|n| n.parse::<u32>().ok()).is_some_and(|n| n > 0);
        if lesser || name.contains("mudMesh") {
            scene.node_mut(id).visible = false;
            continue;
        }
        stack.extend(node.children.iter().copied());
    }
}

fn open(path: &Path, scene: &mut Scene, shapes: &mut Shapes) -> Option<(Scene, Imported)> {
    let source = Scene::load(path).ok()?;
    let own = source.shapes_file.as_deref().and_then(|f| Shapes::load(f).ok())?;
    let ids = scene.import(&source, shapes, own);
    Some((source, ids))
}
