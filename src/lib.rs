//! Convert GIANTS Farming Simulator vehicles to MuJoCo MJCF.
//!
//! ```text
//! vehicle.xml + .i3d + .i3d.shapes  →  Vehicle + Scene + Shapes  →  Rig  →  MJCF
//! ```
//!
//! Nothing here knows any particular machine. What one mod needs that FS
//! does not state (a real mass, a corrected pin, the names a simulator
//! expects) belongs in a [`Patch`] in the crate doing the import.

pub mod art;
pub mod assembly;
pub mod fittings;
pub mod i3d;
pub mod math;
pub mod mechanism;
pub mod mjcf;
pub mod motion;
pub mod rig;
pub mod texture;
pub mod vehicle;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use rayon::prelude::*;

pub use i3d::{Scene, Shapes};
pub use rig::Rig;
pub use vehicle::Vehicle;

/// Which pose a vehicle is read in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StartPose {
    /// Each tool at the `startRot` / `startTrans` FS loads it at.
    #[default]
    Loaded,
    /// As the i3d stands, before FS moves anything.
    Authored,
}

/// How to read and write a vehicle.
#[derive(Clone, Debug)]
pub struct Options {
    /// Configurations to choose over the defaults: category → 1-based option.
    pub configs: HashMap<String, usize>,
    /// Folders standing in for FS's `$data`.
    pub data_dirs: Vec<PathBuf>,
    /// Longest texture side, pixels.
    pub max_texture: usize,
    /// Steering lock when the XML states none, radians.
    pub default_steer: f64,
    pub pose: StartPose,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            configs: HashMap::new(),
            data_dirs: Vec::new(),
            max_texture: 1024,
            default_steer: 35f64.to_radians(),
            pose: StartPose::Loaded,
        }
    }
}

/// Changes for one import, at each stage of the pipeline. Every method
/// defaults to doing nothing.
pub trait Patch: Sync {
    /// Correct what the vehicle XML says.
    fn vehicle(&self, _vehicle: &mut Vehicle) {}
    /// Correct the posed scene graph.
    fn scene(&self, _vehicle: &Vehicle, _scene: &mut Scene) {}
    /// Rename, reweigh or add to the finished rig.
    fn rig(&self, _vehicle: &Vehicle, _scene: &Scene, _rig: &mut Rig) {}
}

/// No changes.
impl Patch for () {}

/// What a conversion produced.
#[derive(Clone, Debug)]
pub struct Report {
    pub source: PathBuf,
    pub mjcf: PathBuf,
    pub bodies: usize,
    pub joints: usize,
    pub closures: usize,
    pub actuators: usize,
    pub meshes: usize,
    pub triangles: usize,
    pub mass: f64,
    pub warnings: Vec<String>,
}

/// A vehicle read and assembled: configurations applied, parts grafted on,
/// with `patch`'s corrections.
#[derive(Clone, Debug)]
pub struct Loaded {
    pub vehicle: Vehicle,
    pub scene: Scene,
    pub shapes: Shapes,
}

/// Read a vehicle and put it together as FS does at load.
///
/// # Errors
/// A file is missing or malformed.
pub fn assemble(path: &Path, options: &Options, patch: &dyn Patch) -> Result<Loaded> {
    let mut vehicle = Vehicle::load(path, &options.configs, &options.data_dirs)?;
    patch.vehicle(&mut vehicle);
    let mut scene = Scene::load(&vehicle.i3d)?;
    let authored = options.pose == StartPose::Authored;
    vehicle.pose(&mut scene, authored);
    patch.scene(&vehicle, &mut scene);
    let mut shapes = match &scene.shapes_file {
        Some(file) => Shapes::load(file)?,
        None => Shapes::default(),
    };
    assembly::graft_parts(&vehicle, &mut scene, &mut shapes, &options.data_dirs);
    assembly::link_references(&mut scene, &mut shapes, &options.data_dirs);
    assembly::stand_in_housings(&vehicle, &mut scene, &mut shapes);
    Ok(Loaded { vehicle, scene, shapes })
}

/// Read a vehicle as far as a [`Rig`], with `patch` applied.
///
/// # Errors
/// A file is missing or malformed.
pub fn load(path: &Path, options: &Options, patch: &dyn Patch) -> Result<(Vehicle, Rig)> {
    let Loaded { vehicle, scene, shapes } = assemble(path, options, patch)?;
    let mut rig = rig::build(&vehicle, &scene, &shapes, options)?;
    patch.rig(&vehicle, &scene, &mut rig);
    Ok((vehicle, rig))
}

/// Convert one vehicle to `<out>/<stem>.xml`.
///
/// # Errors
/// A file is missing, malformed or cannot be written.
pub fn convert(path: &Path, out: &Path, stem: &str, options: &Options, patch: &dyn Patch) -> Result<Report> {
    let (_, rig) = load(path, options, patch)?;
    let (mjcf, warnings) = mjcf::write(&rig, out, stem, options)?;
    Ok(Report {
        source: path.to_owned(),
        mjcf,
        bodies: rig.bodies.len(),
        joints: rig.bodies.iter().map(|b| b.joints.len()).sum(),
        closures: rig.closures.len(),
        actuators: rig.actuators.len(),
        meshes: rig.meshes.len(),
        triangles: rig.meshes.iter().map(|m| m.faces.len()).sum(),
        mass: rig.mass(),
        warnings,
    })
}

/// Every vehicle XML under a folder, sorted.
///
/// # Errors
/// The folder cannot be read.
pub fn discover(root: &Path) -> Result<Vec<PathBuf>> {
    let mut stack = vec![root.to_owned()];
    let mut found = Vec::new();
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).with_context(|| format!("read {}", dir.display()))? {
            let path = entry?.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "xml") {
                found.push(path);
            }
        }
    }
    let mut vehicles: Vec<PathBuf> = found.into_par_iter().filter(|p| Vehicle::is_vehicle(p)).collect();
    vehicles.sort();
    Ok(vehicles)
}

/// A file-safe name for a vehicle, unique within a folder walk: its mod's
/// folder and its own stem.
#[must_use]
pub fn stem_for(path: &Path, root: &Path) -> String {
    let relative = path.strip_prefix(root).unwrap_or(path).with_extension("");
    let joined = relative
        .components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("_");
    joined
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect()
}

/// Convert every vehicle under `root`, in parallel.
#[must_use]
pub fn convert_all(root: &Path, out: &Path, options: &Options, patch: &dyn Patch) -> Vec<(PathBuf, Result<Report>)> {
    let Ok(vehicles) = discover(root) else {
        return Vec::new();
    };
    vehicles
        .into_par_iter()
        .map(|path| {
            let stem = stem_for(&path, root);
            let report = convert(&path, out, &stem, options, patch);
            (path, report)
        })
        .collect()
}
