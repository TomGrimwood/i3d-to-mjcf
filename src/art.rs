//! Everything a vehicle draws or collides with, as runs of triangles in
//! world space. What body each run ends up on is the caller's business.

use std::collections::HashMap;

use glam::{DAffine3, DVec3};

use crate::i3d::{NodeId, NodeKind, Scene, Shape, Shapes, Skin};
use crate::math::z_up;

/// Triangles sharing a home, a space and a colour become one piece.
type RunKey = (NodeId, NodeId, Option<u8>);

/// One run of triangles: a shape's material slot, on one node.
#[derive(Clone, Debug)]
pub struct Piece {
    /// The shape node it came from.
    pub node: NodeId,
    /// The node it moves with: the shape's, or for a skin, its main bone's.
    pub home: NodeId,
    /// The i3d material; `None` on a shape with no material slots.
    pub material: Option<u32>,
    /// Which of the shape's material slots.
    pub slot: usize,
    /// On a `colorMask` material, the colour its faces name: 0..=7, or 8 for
    /// FS's shared material library.
    pub color_slot: Option<u8>,
    /// Takes part in contact, and is not drawn.
    pub collision: bool,
    /// World, Z up.
    pub positions: Vec<DVec3>,
    /// Empty when the shape has none; else one per position.
    pub uvs: Vec<[f32; 2]>,
    pub faces: Vec<[u32; 3]>,
}

/// Which node a vertex moves with, and whose space it is stored in.
fn vertex_home(scene: &Scene, visible: &[bool], node: NodeId, shape: &Shape, vertex: u32) -> Option<(NodeId, NodeId)> {
    let n = scene.node(node);
    let bone = match &shape.skin {
        Some(Skin::Merge(slots)) => Some(usize::from(*slots.get(vertex as usize)?)),
        Some(Skin::Armature { bones, weights }) => {
            let (b, w) = (bones.get(vertex as usize)?, weights.get(vertex as usize)?);
            let best = (0..4).max_by(|&x, &y| w[x].total_cmp(&w[y]))?;
            Some(usize::from(b[best]))
        }
        None => None,
    };
    let Some(bone) = bone.filter(|_| !n.skin_bind.is_empty()) else {
        return Some((node, node));
    };
    let bound = *scene.by_node_id.get(n.skin_bind.get(bone)?)?;
    if !visible[bound.index()] {
        return None;
    }
    Some((bound, if shape.no_bind_pose { bound } else { node }))
}

/// Every drawn and colliding run of triangles, placed by `world` (Z up, one
/// per node).
#[must_use]
pub fn gather(scene: &Scene, shapes: &Shapes, world: &[DAffine3]) -> Vec<Piece> {
    let visible = scene.visibility();
    let mut out = Vec::new();
    for (raw, node) in scene.nodes.iter().enumerate() {
        let id = NodeId(raw as u32);
        if node.kind != NodeKind::Shape {
            continue;
        }
        let Some(shape) = node.shape.and_then(|s| shapes.by_id.get(&s)) else {
            continue;
        };
        let collision = node.non_renderable;
        let wanted = if collision {
            true
        } else {
            visible[raw] || shape.skin.is_some()
        };
        if !wanted {
            continue;
        }
        let whole = [(0, shape.indices.len() as u32)];
        let subsets: &[(u32, u32)] = if shape.subsets.is_empty() || collision { &whole } else { &shape.subsets };
        for (slot, &(first, count)) in subsets.iter().enumerate() {
            let material = node.materials.get(slot).or_else(|| node.materials.first()).copied();
            let (start, end) = (first as usize, (first + count) as usize);
            let Some(indices) = shape.indices.get(start..end.min(shape.indices.len())) else {
                continue;
            };
            // Triangles sharing a home and a space become one piece.
            let masked = material.and_then(|m| scene.materials.get(&m)).is_some_and(|m| m.color_mask.is_some());
            let mut pieces: HashMap<RunKey, (Piece, HashMap<u32, u32>)> = HashMap::new();
            for tri in indices.as_chunks::<3>().0 {
                let Some((home, space)) = vertex_home(scene, &visible, id, shape, tri[0]) else {
                    continue;
                };
                let color_slot = masked.then(|| face_color(shape, tri[0]));
                let (piece, remap) = pieces.entry((home, space, color_slot)).or_insert_with(|| {
                    let piece = Piece {
                        node: id,
                        home,
                        material,
                        slot,
                        color_slot,
                        collision,
                        positions: Vec::new(),
                        uvs: Vec::new(),
                        faces: Vec::new(),
                    };
                    (piece, HashMap::new())
                });
                let place = world[space.index()];
                let mut face = [0; 3];
                for (corner, &vertex) in tri.iter().enumerate() {
                    face[corner] = *remap.entry(vertex).or_insert_with(|| {
                        let [x, y, z] = shape.positions[vertex as usize];
                        let local = z_up(DVec3::new(f64::from(x), f64::from(y), f64::from(z)));
                        piece.positions.push(place.transform_point3(local));
                        if let Some(uv) = shape.uvs.as_ref().and_then(|u| u.get(vertex as usize)) {
                            piece.uvs.push(*uv);
                        }
                        piece.positions.len() as u32 - 1
                    });
                }
                if place.matrix3.determinant() < 0.0 {
                    face.swap(1, 2);
                }
                piece.faces.push(face);
            }
            let mut found: Vec<Piece> = pieces.into_values().map(|(piece, _)| piece).collect();
            found.sort_by_key(|p| (p.home, p.color_slot));
            out.extend(found);
        }
    }
    out
}

/// The colour a `colorMask` face names by its first vertex: a texture
/// coordinate with v below zero takes `colorMat[u]`, any other FS's library.
fn face_color(shape: &Shape, vertex: u32) -> u8 {
    match shape.uvs.as_ref().and_then(|u| u.get(vertex as usize)) {
        Some(&[u, v]) if v < 0.0 => (u.max(0.0) as u8).min(7),
        _ => 8,
    }
}
