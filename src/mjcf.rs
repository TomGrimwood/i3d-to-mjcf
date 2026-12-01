//! A [`Rig`] as MJCF: one XML, its meshes as `.msh`, its textures as PNG.

use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use glam::{DQuat, DVec3};

use crate::Options;
use crate::math::Frame;
use crate::rig::{ActuatorKind, Body, Geom, GeomShape, JointKind, Rig};
use crate::texture;

fn v3(v: DVec3) -> String {
    format!("{:.6} {:.6} {:.6}", v.x, v.y, v.z)
}

fn quat(q: DQuat) -> String {
    format!("{:.6} {:.6} {:.6} {:.6}", q.w, q.x, q.y, q.z)
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('"', "&quot;")
}

fn pose(f: Frame) -> String {
    let mut out = format!("pos=\"{}\"", v3(f.pos));
    if f.rot.angle_between(DQuat::IDENTITY) > 1e-6 {
        let _ = write!(out, " quat=\"{}\"", quat(f.rot));
    }
    out
}

/// MuJoCo's binary mesh.
fn write_msh(path: &Path, mesh: &crate::rig::Mesh) -> Result<()> {
    let mut bytes = Vec::with_capacity(
        16 + mesh.positions.len() * 12 + mesh.uvs.len() * 8 + mesh.faces.len() * 12,
    );
    for count in [mesh.positions.len(), 0, mesh.uvs.len(), mesh.faces.len()] {
        bytes.extend_from_slice(&i32::try_from(count)?.to_le_bytes());
    }
    for value in mesh.positions.iter().flatten().chain(mesh.uvs.iter().flatten()) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for index in mesh.faces.iter().flatten() {
        bytes.extend_from_slice(&index.to_le_bytes());
    }
    let mut file = fs::File::create(path).with_context(|| format!("create {}", path.display()))?;
    file.write_all(&bytes)?;
    Ok(())
}

fn geom_xml(rig: &Rig, geom: &Geom) -> String {
    let class = if geom.collision { "collision" } else { "visual" };
    let material = geom
        .material
        .map(|m| format!(" material=\"{}\"", escape(&rig.materials[m].name)))
        .unwrap_or_default();
    match &geom.shape {
        GeomShape::Mesh(m) => format!(
            "<geom class=\"{class}\" type=\"mesh\" mesh=\"{}\"{material}/>",
            escape(&rig.meshes[*m].name)
        ),
        GeomShape::Cylinder { radius, half_length, axis } => {
            let q = DQuat::from_rotation_arc(DVec3::Z, axis.normalize());
            format!(
                "<geom class=\"{class}\" type=\"cylinder\" size=\"{radius:.5} {half_length:.5}\" quat=\"{}\"{material}/>",
                quat(q)
            )
        }
    }
}

fn body_xml(rig: &Rig, index: usize, parent: Frame, depth: usize, out: &mut String) {
    let body: &Body = &rig.bodies[index];
    let pad = "  ".repeat(depth);
    let relative = parent.relative(body.frame);
    let _ = writeln!(out, "{pad}<body name=\"{}\" {}>", escape(&body.name), pose(relative));
    if index == 0 {
        let _ = writeln!(out, "{pad}  <freejoint name=\"root_free\"/>");
    }
    if let Some(i) = body.inertial {
        let _ = writeln!(
            out,
            "{pad}  <inertial pos=\"{}\" mass=\"{:.3}\" diaginertia=\"{}\"/>",
            v3(i.com),
            i.mass,
            v3(i.diagonal)
        );
    }
    for j in &body.joints {
        let kind = match j.kind {
            JointKind::Hinge => "hinge",
            JointKind::Slide => "slide",
            JointKind::Ball => "ball",
        };
        let mut attrs = format!(
            "name=\"{}\" type=\"{kind}\" pos=\"{}\"",
            escape(&j.name),
            v3(body.frame.local_point(j.pos))
        );
        if j.kind != JointKind::Ball {
            let _ = write!(attrs, " axis=\"{}\"", v3(body.frame.local_dir(j.axis)));
        }
        if let Some([lo, hi]) = j.range {
            let _ = write!(attrs, " limited=\"true\" range=\"{lo:.5} {hi:.5}\"");
        }
        if j.stiffness > 0.0 {
            let _ = write!(attrs, " stiffness=\"{:.3}\"", j.stiffness);
        }
        if j.damping > 0.0 {
            let _ = write!(attrs, " damping=\"{:.3}\"", j.damping);
        }
        let _ = writeln!(out, "{pad}  <joint {attrs}/>");
    }
    for geom in &body.geoms {
        let _ = writeln!(out, "{pad}  {}", geom_xml(rig, geom));
    }
    for site in &body.sites {
        let _ = writeln!(
            out,
            "{pad}  <site name=\"{}\" {} size=\"0.03\" group=\"4\"/>",
            escape(&site.name),
            pose(site.frame)
        );
    }
    for (child, b) in rig.bodies.iter().enumerate() {
        if b.parent == Some(index) {
            body_xml(rig, child, body.frame, depth + 1, out);
        }
    }
    let _ = writeln!(out, "{pad}</body>");
}

/// Write `<out>/<name>.xml` and `<out>/<name>/` beside it.
///
/// # Errors
/// A file cannot be written. A texture that cannot be read is a warning.
pub fn write(rig: &Rig, out: &Path, stem: &str, options: &Options) -> Result<(PathBuf, Vec<String>)> {
    let dir = out.join(stem);
    fs::create_dir_all(dir.join("meshes"))?;
    fs::create_dir_all(dir.join("textures"))?;
    let mut warnings = Vec::new();
    let mut x = String::new();
    let _ = writeln!(x, "<mujoco model=\"{}\">", escape(&rig.name));
    let _ = writeln!(
        x,
        "  <compiler angle=\"radian\" meshdir=\"{stem}\" texturedir=\"{stem}\" boundmass=\"0.1\" boundinertia=\"0.001\"/>"
    );
    x.push_str("  <option integrator=\"implicitfast\" timestep=\"0.001\" impratio=\"50\" cone=\"elliptic\"/>\n");
    x.push_str("  <default>\n");
    x.push_str("    <default class=\"visual\"><geom contype=\"0\" conaffinity=\"0\" group=\"1\" density=\"0\"/></default>\n");
    x.push_str("    <default class=\"collision\"><geom contype=\"2\" conaffinity=\"1\" group=\"3\" density=\"0\"/></default>\n");
    x.push_str("  </default>\n  <asset>\n");

    for material in &rig.materials {
        let [r, g, b, a] = material.rgba;
        let mut attrs = format!("name=\"{}\" rgba=\"{r:.4} {g:.4} {b:.4} {a:.4}\"", escape(&material.name));
        if let Some(source) = &material.texture {
            let file = format!("textures/{}.png", material.name);
            let is_image = source.extension().is_some_and(|e| {
                e.eq_ignore_ascii_case("dds") || e.eq_ignore_ascii_case("png")
            });
            let converted = if is_image {
                texture::convert(source, &dir.join(&file), options.max_texture)
            } else {
                Err(anyhow::anyhow!("not an image"))
            };
            match converted {
                Ok(()) => {
                    let _ = writeln!(
                        x,
                        "    <texture name=\"{0}\" type=\"2d\" file=\"{file}\"/>",
                        escape(&material.name)
                    );
                    let _ = write!(attrs, " texture=\"{}\"", escape(&material.name));
                }
                Err(e) => warnings.push(format!("{}: {e:#}", source.display())),
            }
        }
        let _ = writeln!(x, "    <material {attrs}/>");
    }
    for mesh in &rig.meshes {
        let file = format!("meshes/{}.msh", mesh.name);
        write_msh(&dir.join(&file), mesh)?;
        let _ = writeln!(
            x,
            "    <mesh name=\"{}\" file=\"{file}\" inertia=\"shell\"/>",
            escape(&mesh.name)
        );
    }
    x.push_str("  </asset>\n  <worldbody>\n");
    if !rig.bodies.is_empty() {
        body_xml(rig, 0, Frame::IDENTITY, 2, &mut x);
    }
    x.push_str("  </worldbody>\n");

    if !rig.closures.is_empty() || !rig.couplings.is_empty() {
        x.push_str("  <equality>\n");
        for c in &rig.closures {
            let _ = writeln!(
                x,
                "    <connect body1=\"{}\" body2=\"{}\" anchor=\"{}\"/>",
                escape(&rig.bodies[c.body].name),
                escape(&rig.bodies[c.other].name),
                v3(rig.bodies[c.body].frame.local_point(c.anchor))
            );
        }
        for c in &rig.couplings {
            let _ = writeln!(
                x,
                "    <joint joint1=\"{}\" joint2=\"{}\" polycoef=\"0 {:.7} {:.7} {:.7} {:.7}\"/>",
                escape(&c.follower),
                escape(&c.leader),
                c.poly[0],
                c.poly[1],
                c.poly[2],
                c.poly[3]
            );
        }
        x.push_str("  </equality>\n");
    }
    if !rig.actuators.is_empty() {
        x.push_str("  <actuator>\n");
        for a in &rig.actuators {
            let range = a
                .ctrl_range
                .map(|[lo, hi]| format!(" ctrllimited=\"true\" ctrlrange=\"{lo:.5} {hi:.5}\""))
                .unwrap_or_default();
            let line = match a.kind {
                ActuatorKind::Position { kp } => format!(
                    "<position name=\"{}\" joint=\"{}\" kp=\"{kp:.1}\" dampratio=\"1\"{range}/>",
                    escape(&a.name),
                    escape(&a.joint)
                ),
                ActuatorKind::Velocity { kv } => format!(
                    "<velocity name=\"{}\" joint=\"{}\" kv=\"{kv:.1}\"{range}/>",
                    escape(&a.name),
                    escape(&a.joint)
                ),
            };
            let _ = writeln!(x, "    {line}");
        }
        x.push_str("  </actuator>\n");
    }
    x.push_str("</mujoco>\n");
    let path = out.join(format!("{stem}.xml"));
    fs::write(&path, x).with_context(|| format!("write {}", path.display()))?;
    Ok((path, warnings))
}
