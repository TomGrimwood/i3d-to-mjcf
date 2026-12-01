//! GIANTS' `.i3d` file pair: the XML scene graph and the encrypted
//! `.i3d.shapes` geometry beside it.

mod cipher;
mod keys;
mod scene;
mod shapes;

pub use scene::{Imported, Lens, LightSource, Material, Node, NodeId, NodeKind, Reference, Scene};
pub use shapes::{Shape, Shapes, Skin};

/// Parse FS's XML. FS's own parser tolerates comments a strict one rejects
/// (`--` inside them is common), and no comment means anything, so they go.
pub(crate) fn clean_xml(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let text = text.trim_start_matches('\u{feff}');
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<!--") {
        out.push_str(&rest[..start]);
        match rest[start + 4..].find("-->") {
            Some(end) => rest = &rest[start + 4 + end + 3..],
            None => return out,
        }
    }
    out.push_str(rest);
    out
}
