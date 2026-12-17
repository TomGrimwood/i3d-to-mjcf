//! Geometry out of an `.i3d.shapes`, keyed by the `shapeId` the scene names.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

use super::cipher::Cipher;
use super::{Scene, clean_xml};

const HAS_NORMALS: u32 = 0x01;
const HAS_UV1: u32 = 0x02;
const HAS_COLOR: u32 = 0x20;
const HAS_SKIN: u32 = 0x40;
const HAS_TANGENTS: u32 = 0x80;
const SINGLE_WEIGHT: u32 = 0x100;
const NO_BIND_POSE: u32 = 0x8000_0000;

/// How a shape's vertices follow other nodes.
#[derive(Clone, Debug)]
pub enum Skin {
    /// A merge group: each vertex belongs wholly to one bound node.
    Merge(Vec<u8>),
    /// An armature: each vertex is weighted over up to four bound nodes.
    Armature {
        bones: Vec<[u8; 4]>,
        weights: Vec<[f32; 4]>,
    },
}

/// One decoded shape: indexed triangles, grouped by material subset.
#[derive(Clone, Debug)]
pub struct Shape {
    pub name: String,
    pub id: u32,
    pub positions: Vec<[f32; 3]>,
    pub uvs: Option<Vec<[f32; 2]>>,
    pub indices: Vec<u32>,
    /// Per material slot: first index, index count.
    pub subsets: Vec<(u32, u32)>,
    pub skin: Option<Skin>,
    /// Skinned vertices are stored in each bound node's space.
    pub no_bind_pose: bool,
}

/// Every shape of a file.
#[derive(Clone, Debug, Default)]
pub struct Shapes {
    pub by_id: HashMap<u32, Shape>,
}

impl Shapes {
    /// Read and decrypt a file.
    ///
    /// # Errors
    /// The file is unreadable, or not a shapes file of a known version.
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        Self::parse(&raw).with_context(|| format!("decode {}", path.display()))
    }

    /// The shapes of `scene`: its shapes file's, or those its i3d writes out
    /// as text (`<IndexedTriangleSet>`), as small hand-made parts do.
    ///
    /// # Errors
    /// A file is unreadable or malformed.
    pub fn of(scene: &Scene) -> Result<Self> {
        if let Some(file) = &scene.shapes_file {
            return Self::load(file);
        }
        let path = scene.path.display();
        let bytes = std::fs::read(&scene.path).with_context(|| format!("read {path}"))?;
        let text = clean_xml(&bytes);
        let doc = roxmltree::Document::parse(&text).with_context(|| format!("parse {path}"))?;
        Self::written(&doc).with_context(|| format!("shapes of {path}"))
    }

    /// The shapes an i3d writes out as text.
    fn written(doc: &roxmltree::Document) -> Result<Self> {
        let sets = doc
            .root_element()
            .children()
            .filter(|c| c.has_tag_name("Shapes"))
            .flat_map(|s| s.children().filter(|c| c.has_tag_name("IndexedTriangleSet")));
        let by_id = sets.map(|set| written_shape(set).map(|s| (s.id, s))).collect::<Result<_>>()?;
        Ok(Self { by_id })
    }

    /// Decode a file's bytes.
    ///
    /// # Errors
    /// Not a shapes file of a known version, or truncated.
    pub fn parse(raw: &[u8]) -> Result<Self> {
        ensure!(raw.len() >= 4, "too short for a header");
        let (version, seed) = (raw[0], raw[2]);
        ensure!((4..=10).contains(&version), "unsupported version {version}");
        let cipher = Cipher::new(seed);
        let mut stream = Stream {
            data: &raw[4..],
            pos: 0,
            block: 0,
            cipher: &cipher,
        };
        let count = stream.u32()?;
        ensure!(count <= 1_000_000, "implausible entity count {count}");
        let mut by_id = HashMap::new();
        for _ in 0..count {
            let kind = stream.u32()?;
            let size = stream.u32()? as usize;
            let body = stream.bytes(size)?;
            if matches!(kind, 1 | 4 | 5) {
                let shape = parse_shape(&body, kind, version)?;
                by_id.insert(shape.id, shape);
            }
        }
        Ok(Self { by_id })
    }
}

/// The container: every read is ciphered as its own run of blocks.
struct Stream<'a> {
    data: &'a [u8],
    pos: usize,
    block: u64,
    cipher: &'a Cipher,
}

impl Stream<'_> {
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        let end = self.pos.checked_add(n).context("size overflow")?;
        let Some(slice) = self.data.get(self.pos..end) else {
            bail!("entity runs past the end of the file");
        };
        let mut out = slice.to_vec();
        self.pos = end;
        self.block = self.cipher.apply(&mut out, self.block);
        Ok(out)
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

/// A decrypted entity.
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).context("size overflow")?;
        let out = self
            .data
            .get(self.pos..end)
            .context("shape runs past its entity")?;
        self.pos = end;
        Ok(out)
    }

    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn align(&mut self, to: usize) {
        self.pos = self.pos.next_multiple_of(to);
    }

    fn floats<const N: usize>(&mut self, count: usize) -> Result<Vec<[f32; N]>> {
        let raw = self.take(count * N * 4)?;
        Ok(raw
            .chunks_exact(N * 4)
            .map(|c| {
                std::array::from_fn(|i| {
                    f32::from_le_bytes([c[i * 4], c[i * 4 + 1], c[i * 4 + 2], c[i * 4 + 3]])
                })
            })
            .collect())
    }
}

/// One `<IndexedTriangleSet>`: its vertices' places and first texture
/// coordinates, its triangles, and its subsets (one of them all, unstated).
fn written_shape(set: roxmltree::Node) -> Result<Shape> {
    let name = set.attribute("name").unwrap_or_default().to_owned();
    let id = set.attribute("shapeId").context("a shape without an id")?.parse()?;
    let list = |outer: &'static str, inner: &'static str| {
        set.children()
            .filter(move |c| c.has_tag_name(outer))
            .flat_map(move |c| c.children().filter(move |e| e.has_tag_name(inner)))
    };
    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    for v in list("Vertices", "v") {
        positions.push(numbers::<f32, 3>(v, "p").with_context(|| format!("`{name}`: a vertex"))?);
        uvs.extend(numbers::<f32, 2>(v, "t0"));
    }
    let mut indices = Vec::new();
    for t in list("Triangles", "t") {
        let corners = numbers::<u32, 3>(t, "vi").with_context(|| format!("`{name}`: a triangle"))?;
        ensure!(corners.iter().all(|&i| (i as usize) < positions.len()), "`{name}`: a triangle past its vertices");
        indices.extend(corners);
    }
    let mut subsets = Vec::new();
    for s in list("Subsets", "Subset") {
        let get = |a: &str| s.attribute(a).and_then(|v| v.parse::<u32>().ok());
        let (first, count) = get("firstIndex").zip(get("numIndices")).with_context(|| format!("`{name}`: a subset"))?;
        ensure!((first as usize + count as usize) <= indices.len(), "`{name}`: a subset past its triangles");
        subsets.push((first, count));
    }
    if subsets.is_empty() {
        subsets.push((0, u32::try_from(indices.len())?));
    }
    Ok(Shape {
        name,
        id,
        uvs: (uvs.len() == positions.len()).then_some(uvs),
        positions,
        indices,
        subsets,
        skin: None,
        no_bind_pose: false,
    })
}

/// The `N` numbers of an attribute.
fn numbers<T: std::str::FromStr, const N: usize>(el: roxmltree::Node, attr: &str) -> Option<[T; N]> {
    let v: Vec<T> = el.attribute(attr)?.split_whitespace().map_while(|n| n.parse().ok()).collect();
    v.try_into().ok()
}

fn parse_shape(data: &[u8], kind: u32, version: u8) -> Result<Shape> {
    let mut r = Reader { data, pos: 0 };
    let name_len = r.u32()? as usize;
    let name = decode_name(r.take(name_len)?);
    r.align(4);
    let id = r.u32()?;

    // Type 5 (tree attachments) has no bounding sphere.
    if kind != 5 {
        r.take(16)?;
    }
    let corners = r.u32()? as usize;
    let subset_count = r.u32()? as usize;
    let vertices = r.u32()? as usize;
    let options = r.u32()?;
    if version >= 9 {
        r.take(4)?; // vertex compression
    }

    let uv_sets = (0..4).filter(|i| options & (HAS_UV1 << i) != 0).count();
    let mut subsets = Vec::with_capacity(subset_count);
    for _ in 0..subset_count {
        r.take(4)?; // first vertex
        r.take(4)?; // vertex count
        let first = r.u32()?;
        let count = r.u32()?;
        if version >= 6 {
            r.take(uv_sets * 4)?; // UV densities
        }
        subsets.push((first, count));
    }
    if version >= 10 {
        for _ in 0..subset_count {
            let n = usize::from(r.u16()?);
            r.take(n)?;
            r.align(2);
        }
        r.align(4);
    }
    if version == 9 {
        r.take(4)?;
    }

    let corners = corners - corners % 3;
    let indices: Vec<u32> = if vertices > 0x1_0000 {
        r.take(corners * 4)?
            .as_chunks::<4>().0.iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    } else {
        r.take(corners * 2)?
            .as_chunks::<2>().0.iter()
            .map(|c| u32::from(u16::from_le_bytes([c[0], c[1]])))
            .collect()
    };
    r.align(4);

    let positions = r.floats::<3>(vertices)?;
    if options & HAS_NORMALS != 0 {
        r.take(vertices * 12)?;
    }
    if options & HAS_TANGENTS != 0 && version >= 5 {
        r.take(vertices * 16)?;
    }
    let mut uvs = None;
    for set in 0..4 {
        if options & (HAS_UV1 << set) == 0 {
            continue;
        }
        let mut uv = r.floats::<2>(vertices)?;
        if version <= 5 {
            uv.iter_mut().for_each(|v| v.swap(0, 1));
        }
        if set == 0 {
            uvs = Some(uv);
        }
    }
    if options & HAS_COLOR != 0 {
        r.take(vertices * 16)?;
    }
    let skin = if options & HAS_SKIN == 0 {
        None
    } else if options & SINGLE_WEIGHT != 0 {
        Some(Skin::Merge(r.take(vertices)?.to_vec()))
    } else {
        let weights = r.floats::<4>(vertices)?;
        let bones = r
            .take(vertices * 4)?
            .as_chunks::<4>().0.iter()
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect();
        Some(Skin::Armature { bones, weights })
    };

    Ok(Shape {
        name,
        id,
        positions,
        uvs,
        indices,
        subsets,
        skin,
        no_bind_pose: options & NO_BIND_POSE != 0,
    })
}

fn decode_name(raw: &[u8]) -> String {
    String::from_utf8(raw.to_vec()).unwrap_or_else(|_| raw.iter().map(|&b| char::from(b)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_written_as_text_are_read() {
        let doc = roxmltree::Document::parse(
            r#"<i3D><Shapes><IndexedTriangleSet name="plate" shapeId="4">
              <Vertices count="4"><v p="0 0 0" t0="0 0"/><v p="1 0 0" t0="1 0"/><v p="1 1 0" t0="1 1"/><v p="0 1 0" t0="0 1"/></Vertices>
              <Triangles count="2"><t vi="0 1 2"/><t vi="0 2 3"/></Triangles>
            </IndexedTriangleSet></Shapes></i3D>"#,
        )
        .unwrap();
        let shapes = Shapes::written(&doc).unwrap();
        let plate = &shapes.by_id[&4];
        assert_eq!(plate.indices, [0, 1, 2, 0, 2, 3]);
        assert_eq!(plate.subsets, [(0, 6)]);
        assert_eq!(plate.uvs.as_ref().unwrap()[2], [1.0, 1.0]);
    }
}
