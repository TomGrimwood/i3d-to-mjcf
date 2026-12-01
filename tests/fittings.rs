//! The fittings of a small made-up machine.

use std::path::Path;

use i3d_to_mjcf::{Options, StartPose, fittings};

fn close(a: [f64; 3], b: [f64; 3]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3)
}

#[test]
fn reads_lamps_cameras_and_carriers() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fittings/vehicle.xml");
    let options = Options {
        pose: StartPose::Authored,
        ..Options::default()
    };
    let f = fittings::read(&path, &options, &()).unwrap();
    assert_eq!(f.vehicle, "Fitted test machine");

    // The eye is the inside camera, on the house that turns.
    let eye = f.eye.as_ref().unwrap();
    assert_eq!(
        (eye.place.node.as_str(), eye.place.carrier.as_str()),
        ("indoorCamera", "house")
    );
    assert!(close(eye.place.pose.pos, [0.3, 0.6, 2.8]), "{:?}", eye.place.pose);
    assert!(eye.place.pose.aim[0] > 0.9, "looks ahead: {:?}", eye.place.pose);
    assert!((eye.fov - 70.0).abs() < 1e-9);
    // In the house, 1 m above the body.
    assert!(close(eye.place.local.pos, [0.3, 0.6, 1.8]));

    let kind = |node: &str| f.lamps.iter().find(|l| l.place.node == node).map(|l| l.kind);
    // A real light and its child, each a lamp with its own light.
    assert_eq!(kind("workLightFront"), Some("work"));
    assert_eq!(kind("workLightFront1"), Some("work"));
    let work = f.lamps.iter().find(|l| l.place.node == "workLightFront").unwrap();
    let light = work.light.as_ref().unwrap();
    assert!((light.outer - 45.0).abs() < 1e-9 && light.inner < light.outer && light.shadows);
    assert!(
        work.place.pose.aim[0] > 0.9 && work.place.pose.aim[2] < -0.3,
        "ahead and down: {:?}",
        work.place.pose
    );
    // Red and braking: the tail and brake lamp; the turn light.
    assert_eq!(kind("backLights"), Some("brake"));
    assert_eq!(kind("turnLeft"), Some("indicator"));
    // A shared work lamp, its rotation node tilting it 15 degrees down.
    let roof = f.lamps.iter().find(|l| l.place.node == "roofLamp").unwrap();
    assert_eq!((roof.kind, roof.source), ("work", "shared"));
    assert!(
        close(roof.place.pose.aim, [0.96593, 0.0, -0.25882]),
        "{:?}",
        roof.place.pose
    );
    // No reflector, no hidden beacon.
    assert_eq!(kind("reflector"), None);
    assert_eq!(kind("hiddenBeacon"), None);
    assert_eq!(kind("beacon"), Some("beacon"));
    assert!(f.carriers.iter().any(|c| c.node == "house"));

    let json: serde_json::Value = serde_json::from_str(&f.to_json().unwrap()).unwrap();
    assert_eq!(json["lamps"][0]["light"]["type"], "spot");
    assert!(json["eye"]["local"]["pos"].is_array());
}

#[test]
fn a_reference_counts_and_a_missing_housing_is_stood_in_for() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fittings/vehicle.xml");
    let options = Options {
        pose: StartPose::Authored,
        ..Options::default()
    };
    let loaded = i3d_to_mjcf::assemble(&path, &options, &()).unwrap();
    // A path past a reference node finds the node it names.
    let past = loaded.vehicle.node(&loaded.scene, "pastReference").unwrap();
    assert_eq!(loaded.scene.node(past).name, "pastReference");

    let f = fittings::of(&loaded, StartPose::Authored).unwrap();
    let rear = f.lamps.iter().find(|l| l.place.node == "rearLamp").unwrap();
    assert_eq!((rear.kind, rear.source), ("brake", "shared"));
    // Its art is the base game's: a box of a rear cluster's size, facing
    // back as the brake light beside it shines, whatever the link's turn.
    assert_eq!(rear.housing, Some([0.26, 0.11, 0.06]));
    assert!(rear.place.pose.aim[0] < -0.9, "{:?}", rear.place.pose);
    // The shared lamp with no real light near keeps its own turn; none on
    // a reflector.
    let roof = f.lamps.iter().find(|l| l.place.node == "roofLamp").unwrap();
    assert!(roof.housing.is_some());
}
