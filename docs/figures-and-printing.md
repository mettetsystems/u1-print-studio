# Figures, joints and plate exports

[Back to the workflow chooser](../README.md#figures-and-subframes) · [Edit parts](#edit-parts-and-joints) · [Fit reports](#read-the-fit-report) · [Snap-on kits](#snap-on-kit-checks) · [Plates](#plate-layout-and-export)

## Start a joint draft

In the pod, choose **Agentic CAD → Joints → New draft**. Set the figure type or let the studio infer it from the description. Mechanical and animal-like figures can use the general layout. Select the source that matches your files.

| Build from | When to use it |
|---|---|
| **Body template** | Start with neutral stock and no existing model. |
| **Object in viewer** | Use an intact uploaded STL or reconstructed sculpt. |
| **Project parts** | Preserve the pieces and seams supplied by PartCrafter. |
| **Automatic** | Let the studio choose from available project data. |

PartCrafter produces plain parts. The studio attempts an initial joint draft afterward. Review each seam, especially small scraps or a part that contains both sides of a limb. If only separated parts remain, the studio keeps their seams. To place a new detailed layout on the original character, select the intact sculpt.

### Detailed 100 mm articulation

The [100 mm layout](../figure100.py) defines the joints and body sections independently of face, clothing and surface details. **Detailed figure** and **Detailed subframe** use the same landmarks. The AgentCAD workspace tool is `detailed_draft`.

| Region | Mechanisms | Sites |
|---|---|---:|
| Head and trunk | Ball hinge at the neck, torso rocker, ball waist | 3 |
| Both arms | Butterfly, shoulder disc, bicep swivel, double-pin elbow, wrist disc | 10 |
| Both legs | Ball hip, thigh swivel, double-pin knee, shin swivel, ankle rocker | 10 |

Check the upright model's right (+X) and left (−X) sides. The neutral wrist axes are perpendicular. Use **Explode** and **Names** to review the 24 sections, loose pins, links and sockets. Inspect the abdomen from multiple angles. A pivot should have material around it on both mating parts.

A draft shows hardware overlapping the uncut stock. **Build all joints** cuts pockets and joins hardware to the relevant bodies. Print from the resulting individual parts after checking the report.

## Edit parts and joints

Expand **Edit parts and joints** under the viewer. Opening it returns a built assembly to an editable draft and temporarily closes the exploded view. Click the model or use the target list to select a part or hidden joint. Use **Ghost others** or **Isolate** to look inside. Drag empty space to orbit and scroll to zoom.

| Action | How it works |
|---|---|
| Move (**G**) | Drag a handle or enter millimeters. For a joint, check both mating parts. **Parent** changes the anatomical connection. |
| Rotate (**R**) | Enter degrees about world X, then Y, then Z. Rotating a joint around its mounting direction changes hinge roll. |
| Scale (**S**) | Resize uniformly or by axis. A stretched body keeps the hardware diameter and clearance. Set joint size separately in millimeters. |
| Mirror | Under **Pivot and symmetry**, enable **Mirror edit**, select the partner, then set the reflection plane and offset. Separate joined left and right bodies first. |
| Cut | **Plane cut** previews a movable, tiltable plane. **Cut part** caps and keeps both halves. For a connector, put the plane origin inside solid material. Repair open surfaces first. |
| Separate | **Separate pieces** splits disconnected shells. A combined limb pair otherwise moves as one body. |
| Pose | **Pose preview** temporarily bends the child chain for supported joints. |
| Save or discard | **Apply** writes a revision. **Reset** or Escape cancels the preview. **Undo** and **Redo** cover up to 30 edits. |

Hold Shift to snap. Change the transform pivot in assembly coordinates under **Pivot and symmetry**. Joint rows also accept sizes from 3 to 60 mm. The + and − buttons move in 1 mm increments. Clear the field to restore automatic sizing.

For a written adjustment, try “Move the chest joint 2 mm along +Y” under **Your guidance**, then choose **Apply guidance**. The **Joint catalog** lets you preview samples and select a mechanism. See [joint_catalog.py](../joint_catalog.py), [joint_build.py](../joint_build.py) and [joint_assembly.py](../joint_assembly.py) for the definitions and geometry.

### Mark a location in the pod

1. Select **Top view**. The grid origin is the bed center. +X points right, +Y away from you and +Z up. A click reports the offset from the part center.
2. Choose **Pin and note**, then click the surface at each desired site. Pick a joint and orientation, or add a note such as “ratchet joint facing east.” A solid ring points toward you. A dashed ring points away.
3. Choose **Apply pins**. Joint pins enter the draft. Plain notes such as “thicken this edge” go to the CAD agent together.

A surface marker identifies a location for the designer. Check the actual internal pivot after building. The standalone [desktop pin tool](desktop.md#inspect-and-mark-an-stl) exports annotations separately.

## Read the fit report

After editing, run **Build all joints** again. Open **Joint fit** or download `fit-report.json` from the latest build under `outputs/<project>/joints/`. Editing clears the previous result. A single-object build may lack the mating body needed to evaluate fit.

| Finding | What to do |
|---|---|
| **Incomplete** | Find missing sites, missing bodies or zero samples. Review any failures already recorded. |
| Protruding joint or omitted socket | Check the pivot, axis, surrounding material and parent body. Move the seam or reduce joint size, then rebuild. |
| Collision or small gap | Inspect the first colliding pose and both mating surfaces. Check the requested clearance and adjacent links. |
| Wall review | Inspect the finished socket whenever a wall sample is missing or below 0.8 mm. |
| Balance or torque warning | Check the support polygon, tilt and measured holding capacity. A zero capacity setting means unknown. |

**Placement.** Manifold3D probes the center and eight points on a ring with radius 42% of joint size. It checks facing surfaces, offsets and available material. The stock threshold is the larger of 1 mm and 20% of joint size. These probes precede cutting. The report samples finished walls separately.

**Motion.** Trimesh restores assembly coordinates. PyBullet tests sampled poses and Manifold3D checks nearby solids for intersection and clearance. For complete assemblies, inspect rest, partial and combined poses, support margin and tilt after one second under gravity. The gravity model holds each pose rigid and excludes loose hardware, frictional retention and active balancing.

**Corrections.** The builder can shift an automatic site once by up to a quarter of its size, adjust clearance or reduce size within the revision budget. Pinned and user-edited joints stay fixed. Each attempt gets a separate folder. Unchanged seam geometry and recent physics results can be reused.

**Physical checks.** The default effective density is 1.24 g/cm³. Enter measured holding capacity in N·mm in the joint settings to compare it with the peak sampled gravity moment. A pass only covers sampled poses. Test small pins, compound mechanisms, retention and full travel with coupons. For a living hinge, check both anchors, the single connecting web, relief, flex angle and fatigue.

## Snap-on kit checks

[Fit a full character to a subframe](../README.md#fit-a-full-character-to-a-subframe) uses AgentCAD's `fit_character` tool. This path skips PartCrafter and does not require GPU inference. The pod uses Blender for cleanup and a parented assembly, FreeCAD for clip and receiver geometry, CadQuery for the torso and Manifold3D for segmentation, cavities and joint relief. A fallback without native applications uses mesh primitives and omits native files.

Use a neutral A or T pose. The converter estimates landmarks from cross sections and limb proportions. Specify Y or Z up if automatic alignment fails. Bent poses, asymmetrical accessories and disconnected clothing can produce incorrect seams. Voxel repair of open surfaces may soften details. Hands and feet stay on the lower limbs.

Check these outputs before arranging the 37 components.

- **Aligned reference and `assembly.stl`** show the pose and placement. Keep them off the print plate.
- **`fit.json`** records the component names, alignment, mount positions, exposed frame volumes, resting overlaps and warnings. Compare excluded fragments with the original sculpt.
- **Joint samples** cover adjacent pairs independently at −15°, −7.5°, 0°, 7.5° and 15°. Combined poses, full travel, fatigue, wall strength and clip holding force remain unverified.
- **`coupons/`** contains matching panel and receiver samples. Match their depth, then test insertion and removal before printing the corresponding components.

For the blank library, see [the torso frame prototype](../README.md#torso-frame-prototype). Its sliding studs and adaptive slicing process are specific to those plates.

## Plate layout and export

Follow [Arrange plates and export](../README.md#arrange-plates-and-export) in the browser. For a folder of individual STLs, use the following command.

```bash
make plates PARTS=path/to/print-parts
```

Use a single build's `print-parts/` directory. Exclude assembly and preview copies. The command reads the top level only, keeps Z up and creates a fresh `plates-*/` directory with `layout.json`, STL, 3MF and validation files. Slot 1 is the CLI default. The browser allows per-part slots, orientations and copies.

### Placement rules

| Setting | Behavior |
|---|---|
| Bed | [U1 build volume](https://www.snapmaker.com/en/snapmaker-u1/specs) of 270 × 270 × 270 mm. The minimum 11 mm edge margin leaves 248 × 248 mm, or 84.4% of bed area. |
| Spacing | Default 73 mm, rounded up from the [profile clearance radius](https://github.com/OrcaSlicer/OrcaSlicer/blob/v2.5.4/resources/profiles/Snapmaker/machine/fdm_U1.json). Validation flags spacing below 73 mm even if you request a smaller gap. |
| Prime tower | Rear-right 70 mm square plus 8 mm buffer. Size the reservation for the real tower and brim. Zero removes the reservation. |
| Limits | 300 instances per layout, 2.6 million triangles per plate and 128 MiB per input STL. |
| Packing | Rectangular footprints, multiple orderings and quarter turns. The planner favors fewer plates, then more pieces on plate one. It compares center-out placement with compact groups while keeping each plate's parts together. |

Numbered boxes correspond to input files. Copies share the same number. A single oversized part needs reorientation or splitting. When comparing print times, keep the profile and spacing consistent. Check travel in Orca after import.

### Choose an orientation

- **Keep Z** preserves the vertical orientation. A quarter turn in the bed plane is still possible.
- **Flat** tests six axis directions, preferring the shortest fitting pose with a planar contact, then larger contact area.
- **Best balance** requires flat contact and a positive tipping angle. It prefers fewer warnings, then greater tipping angle and contact area.
- **Print optimized** also accounts for the specified tension axis and projected support volume. Check face winding before using it. The host pipeline saves six support projections per part in `pipeline.json`.

### Check balance and validation

The browser highlights stability warnings in orange. Review contact area, center of mass in plate coordinates, support margin and tipping angle. The CLI records these in `layout.json`.

The static estimate assumes a closed, uniform solid. Vertices within 0.01 mm of the bed define the support polygon, including the span between feet. Only resting triangles count as contact. A nonpositive margin places the gravity projection on or beyond a support edge. Point or line support, contact below 1 mm² and angles below 5° warrant review. Open, inconsistently wound or disconnected geometry can yield unknown balance.

**Validate plate** also checks shells, sampled walls, floating pieces, overhangs, bridge candidates and spacing. The support estimate projects steep areas at 45° using 15% fill and 1.24 g/cm³. It can double-count supports or miss bridges. Inspect the actual layers in Orca for adhesion, supports, brims, nozzle strikes, tool changes and purge space.

### Save and review

**Save plate 3MF** preserves separate named objects and material hints. White, black, yellow and red represent slots 1–4. Verify actual colors, machine and process settings after import. **Save plate STL** preserves spaced shells without colors, sprues or a connecting frame. Open the STL as one assembly and avoid automatic rearrangement.

For the local Roxy kit only, `make roxy-plates` uses the supplied source files to generate alternatives under `outputs/roxy/`. Choose **Wide** for 73 mm spacing or **Two** for two by-layer plates at 28 mm spacing. Use one set and verify all four slots and clearances in Orca.

### Repair, compare and inspect

Run these commands separately with your file paths and measured values.

```bash
make repair STL=part.stl
make stress-part STL=part.stl FIXED=x- FORCE=0,0,-5 E_MPA=2000 POISSON=0.35 GRID=10
make inspect-gcode GCODE=plate.gcode
```

- Repair removes duplicate and degenerate faces, fills small holes and fixes normals in a separate `part.repaired.stl`. Compare dimensions and defects with the original.
- The stress example clamps the negative X face and distributes a force in newtons across the opposite face. Supply actual material properties and loads. Compare grids from 6 to 14 cells along the longest side, volume ratio, peak von Mises stress in MPa and displacement in mm. A solid isotropic model can miss thin walls, layer weakness and infill effects. Validate against physical tests.
- The G-code inspector reads plain text and reports a hash, command counts, extrusion bounds, tool indices, positioning modes, pauses and warnings. Review arcs, offsets, macros and packaged files in the slicer. It executes no printer commands.
