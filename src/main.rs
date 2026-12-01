//! `i3d-to-mjcf <vehicle.xml | folder> -o <out> [--data DIR] [--config cat=N]`
//! `i3d-to-mjcf fittings <vehicle.xml> [-o <out.json>] [--authored] [--data DIR] [--config cat=N]`

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use i3d_to_mjcf::{Options, Report, StartPose, convert, convert_all, fittings, stem_for};

const USAGE: &str = "usage: i3d-to-mjcf <vehicle.xml | folder> -o <out> [--data DIR]... [--config category=N]... [--max-texture PX]
       i3d-to-mjcf fittings <vehicle.xml> [-o <out.json>] [--authored] [--data DIR]... [--config category=N]...";

struct Args {
    /// `fittings`: write the vehicle's lamps, mirrors and cameras as JSON.
    fittings: bool,
    input: PathBuf,
    out: Option<PathBuf>,
    options: Options,
}

fn parse() -> Result<Args> {
    let mut options = Options::default();
    let (mut input, mut out, mut fittings) = (None, None, false);
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some_and(|a| a == "fittings") {
        fittings = true;
        args.next();
    }
    while let Some(arg) = args.next() {
        let mut value = |flag: &str| args.next().with_context(|| format!("{flag} needs a value"));
        match arg.as_str() {
            "-o" | "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--data" => options.data_dirs.push(PathBuf::from(value("--data")?)),
            "--max-texture" => options.max_texture = value("--max-texture")?.parse()?,
            "--authored" => options.pose = StartPose::Authored,
            "--config" => {
                let pair = value("--config")?;
                let (category, index) = pair.split_once('=').context("--config takes category=N")?;
                options.configs.insert(category.to_owned(), index.parse()?);
            }
            "-h" | "--help" => bail!(USAGE),
            other if other.starts_with('-') => bail!("unknown option {other}\n{USAGE}"),
            other => input = Some(PathBuf::from(other)),
        }
    }
    let out = if fittings { out } else { Some(out.context(USAGE)?) };
    Ok(Args {
        fittings,
        input: input.context(USAGE)?,
        out,
        options,
    })
}

/// The fittings of one vehicle, to a file or standard output.
fn write_fittings(args: &Args) -> Result<bool> {
    let json = fittings::read(&args.input, &args.options, &())?.to_json()?;
    match &args.out {
        Some(path) => std::fs::write(path, json + "\n").with_context(|| format!("write {}", path.display()))?,
        None => println!("{json}"),
    }
    Ok(true)
}

fn line(r: &Report) -> String {
    format!(
        "{:<44} {:>3} bodies {:>3} joints {:>2} loops {:>2} act {:>3} meshes {:>8} tris {:>7.0} kg",
        r.mjcf.file_stem().unwrap_or_default().to_string_lossy(),
        r.bodies,
        r.joints,
        r.closures,
        r.actuators,
        r.meshes,
        r.triangles,
        r.mass
    )
}

fn run() -> Result<bool> {
    let args = parse()?;
    if args.fittings {
        return write_fittings(&args);
    }
    let out = args.out.clone().unwrap_or_default();
    std::fs::create_dir_all(&out)?;
    if args.input.is_file() {
        let parent = args.input.parent().unwrap_or(&args.input);
        let stem = stem_for(&args.input, parent);
        let report = convert(&args.input, &out, &stem, &args.options, &())?;
        println!("{}", line(&report));
        report.warnings.iter().for_each(|w| eprintln!("warning: {w}"));
        return Ok(true);
    }
    let mut results = convert_all(&args.input, &out, &args.options, &());
    results.sort_by(|a, b| a.0.cmp(&b.0));
    let mut failed = 0;
    let mut warned = 0;
    for (path, result) in &results {
        match result {
            Ok(report) => {
                println!("{}", line(report));
                warned += report.warnings.len();
            }
            Err(e) => {
                failed += 1;
                eprintln!("FAILED {}: {e:#}", path.display());
            }
        }
    }
    println!("{} converted, {failed} failed, {warned} texture warnings", results.len() - failed);
    Ok(failed == 0)
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("{e:#}");
            ExitCode::FAILURE
        }
    }
}
