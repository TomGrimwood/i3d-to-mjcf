# i3d-to-mjcf design

Status: implemented for the modes our packs use. All 54 vehicles convert,
compile in MuJoCo 3.17 and step.

## The idea

Do not classify FS parts with rules. Run FS's own kinematics and look at what
moves.

FS moves a whole vehicle with one small model: a few scalar inputs (tools,
animations, wheels) and one recursive update that re-aims the dependent parts.
Reimplement that model, sweep the inputs through their ranges, and read the
MuJoCo description off the observed motion:

| Observed motion of a node, relative to its parent | Becomes |
| --- | --- |
| none | geometry on the parent body |
| rotation about a fixed axis | hinge, range as observed |
| translation along a fixed line | slide, stroke as observed |
| anything else | ball or hinge plus slide, closed at its reference point |

Axes, ranges, ram strokes and which parts matter all come from this one sweep.
No four-bar solver, travel table, axis guess or per-machine linkage code.

## Pipeline

```text
Package    vehicle XML, i3d, shapes, as FS's schema describes them
Assembly   one scene graph: configurations applied, sub-i3ds grafted on
Mechanism  inputs (Dof) and dependent nodes (Drive)
Motion     what each node does across a sweep of the inputs
Rig        bodies, joints, couplings, closures, geometry; no FS concepts
MJCF       one writer
```

Each stage only reads the one before it. A `Patch` can edit any of them.

## Abstractions

### Schema

`vehicle.rs`: plain structs mirroring FS's `registerXMLPaths`, read with small
typed attribute helpers. Node references stay strings until resolved against
the scene, as FS resolves them against its `i3dMappings`.

### Assembly

Three operations on a scene graph, used by everything:

- `resolve(reference)`: mapping id, index path, or name.
- `apply(change)`: FS's `ObjectChange`, the single mechanism behind every
  configuration (visibility, translation, rotation, scale).
- `graft(file, node, link)`: load a sub-i3d and link it in. Dynamically loaded
  parts (54 in our packs) and wheel, rim and tyre art are all this.

### Mechanism

```rust
struct Dof { name, range, role, effect: Effect }

enum Effect {
    Turn { node, axis },
    Move { node, axis },
    Keyframes(Vec<Track>),      // an animation: rotation, translation, scale
}

enum Drive {
    Copy { from },              // delayedNode
    Aim { at, up, limited_axis, invert, stretch },
    TwoBar { at, local, side }, // FS's circle-circle intersection
    Align { frame },            // a part with no reference point
    Stroke { part, offset },    // translatingPart: z to the reference, less offset
}
```

`solve(q, &mut pose)` applies the effects, then the drives in dependency order.
A joint with no free play is rigid at its joint node even while a tool turns
that node, so a component needs no special case: it is `Copy`.

Modes used by the 54 vehicles in our packs: aim 139, aim with rod 107, frame
align 18, two-bar 4, with `scaleZ` on 14 and `alignToWorldY` on 6. Only these
are built. A mode we have not seen is reported, not guessed at.

### Motion

`observe(mechanism)` samples each input across its range with the others at
rest, and fits each node's motion to a hinge, a slide or a ball, with the inputs
that drive it.

### Rig

Follows from Motion. A dependent joint is tied to its driver in one of two ways:

- **Coupled**: `follower = polynomial(leader)`, fitted from the sweep, written
  as a MuJoCo joint equality. One constraint row, no loop to solve. The default
  for links, brackets and anything else that carries no load.
- **Closed**: a point constraint at the reference point. For load paths, such
  as a hydraulic ram that really drives its joint, or where the fit is poor or
  a node has more than one driver.

### Geometry

One function: which body and which node's space a vertex belongs to. Plain
shapes, merge groups and armatures differ only in that lookup. Non-uniform
scale is baked through the full affine, so no shear approximation is needed.

### Patch

```rust
trait Patch {
    fn package(&self, &mut Package) {}
    fn assembly(&self, &mut Assembly) {}
    fn rig(&self, &mut Rig) {}
}
```

## What goes where

**i3d-to-mjcf**: everything true of any FS vehicle. No machine names.

**The crate doing the import**: one data file per machine (real masses, corrected
pins, the configuration to use) and whatever names, actuators, sensors and sites
its simulator expects. Those are not FS concepts.

## Using the Lua documentation

`FS25-Community-LUADOC` is the reference for behaviour: which attributes exist,
their defaults, and what the update does. The Lua is GIANTS' code, so it is read
and not copied. This crate implements the behaviour in its own terms.

## Size

4781 lines of Rust, the cipher key table aside.

## Remaining

1. Track belts. FS bends them in a shader, so they need generating.
2. Skinned hoses as MuJoCo skins; today each triangle rides its main bone.

## Risks

- A polynomial may fit some linkages badly. Those fall back to Closed.
- A part is checked against each input alone, so a motion that only appears
  with two inputs combined would be missed.
