# U1 Print Studio

Design a part, turn a reference image into a 3D model, or build an articulated figure for the Snapmaker U1. Inspect the geometry, arrange parts on a plate and export files for Snapmaker Orca. **The studio never sends a job to the printer.**

[Start the studio](#start-the-studio) · [Create a project](#create-a-project) · [Image to 3D](#turn-an-image-into-a-model) · [Figures and subframes](#figures-and-subframes) · [Arrange plates](#arrange-plates-and-export) · [Troubleshooting](#troubleshooting)

## Start the studio

Choose **one** launch path. If this machine is already set up, use just the launch command. If the studio is running, open its address in your browser.

| What you want to do | First installation | Launch | Open |
|---|---|---|---|
| Work on saved projects, generate images, edit joints or fit subframes | `make install` | `make pod` | [Project studio](http://127.0.0.1:47832) |
| Inspect an STL, use the CAD assistant or arrange plates without CUDA | `make setup` | `make run` | [CPU desktop](http://127.0.0.1:47831) |
| Reconstruct a single photo or generate a mesh on a GPU without the pod | `make setup-gpu` | `make run-gpu` | [GPU desktop](http://127.0.0.1:47831) |

Run commands from the repository root on Linux. If you downloaded a ZIP, extract it completely, including `.agents/`. Use GNU Make, Bash and a browser with WebGL 2. Run `make help` to list the available commands. Initial setup needs internet access for packages and selected models.

### Project studio

Use the pod for the walkthroughs below. The standard setup uses Podman, Python 3 and curl. For GPU generation, check the [GPU prerequisites and models](docs/operations.md#gpu-prerequisites-and-models) before installing.

```bash
make setup-orca
make install
make pod
```

1. `make setup-orca` verifies and extracts Snapmaker Orca into `vendor/orca/`. The installer also runs this step if needed.
2. `make install` builds the pod image and writes `pod/pod.generated.yaml`. On a capable GPU host, choose the image, reconstruction, PartCrafter and model runtime components you need.
3. `make pod` starts the studio and its host services. Open [127.0.0.1:47832](http://127.0.0.1:47832) and check **Service status**. Run `make status` in a terminal to see service health and GPU usage.

### Local and hosted chat

The launcher looks for an RTX 5090 with at least 24 GB and local Qwen weights. If the local runtime cannot start, it can use a saved hosted provider or prompt for an API key. Hosted requests can send design text to the provider and incur charges. For offline work, verify the active model before sending a request. A chat API key alone does not provide GPU reconstruction.

### Restart or stop the pod

Wait for active work to finish. Both `make pod` and `make pod-dev` stop leftover services before launch. After changes to the pod code or bundled skill, run `make pod-build` and then `make pod`. To shut down, run `make pod-stop`. [See service management and recovery](docs/operations.md#manage-the-pod).

### CPU desktop

For a quick start with an existing STL, install Python 3.11 with venv and run the following commands. If Python 3.11 is missing, `make setup-python` can install a project-local copy.

```bash
make setup
make run
```

Open [127.0.0.1:47831](http://127.0.0.1:47831). Choose **Open local STL** to inspect a model, or **Parts sheet** to arrange files. These tools work without a key. Both commands stay CPU-only. Stop the server with Ctrl+C.

The desktop and pod have different controls. See the [desktop guide](docs/desktop.md) for assistant setup, photo uploads, GPU reconstruction, the HTTP API and optional Codex integrations.

## Create a project

In the [project studio](http://127.0.0.1:47832), enter a **New project name**, click **Create project**, or choose an existing project from the header. Select a workspace based on your starting point.

| Starting point | Where to go |
|---|---|
| Measurements or a part description | **Agentic CAD → Design → Design request** |
| An existing STL | **Agentic CAD → Design → Start from an existing STL → Upload STL for adjustment** |
| A sketch, photo or description for a generated model | **Image → 3D → Parts → Describe** |
| A blank figure template | **Agentic CAD → Joints → New draft**. Set **Build from** to **Body template**. |
| Individual STLs ready to arrange | **Agentic CAD → Plates → Part files** |

Try this first CAD request to check the workflow.

> Make a spacer 24 mm across and 4 mm high with a 6 mm bore. Export STL and STEP.

Use **Adjust** to mark changes on the model, **Joints** to edit articulation, **Plates** to prepare layouts and **Files** to download results. Uploaded originals stay under `inputs/`. The studio writes new files to `outputs/<project>/` and numbers successive generations. The downloads list and ZIP follow the active project.

## Turn an image into a model

Open **Image → 3D → Parts**. For a figure, use a clear full-body view with visible space between the arms, torso and legs. A plain background helps you check the silhouette.

1. **Describe.** Click **Upload reference image** or drop one PNG, JPEG or WebP into the box. The limit is 12 MiB and 24 megapixels. Describe what to keep or change. You can also start from text alone. Choose an image profile, set **Draft count** (1–6, default 3) and click **Ask the agent for a Flux draft**.
2. **Review images.** Click a draft to select it. **Simple redraft** sends feedback directly to Flux. **Full redraft** asks the chat model to rewrite the brief. Click **Use selected image →** when the image looks right.
3. **3D mesh.** Set **Longest side** in millimeters (default 100) and **Mesh detail** (default 384). Click **Approve selected image and generate 3D**. TripoSR reconstructs the selected draft. Rotate the mesh and inspect the back, limbs, thin features and any disconnected pieces.
4. **Parts.** For a general split, click **Mesh looks good →**, choose 1–16 parts (default 9) and click **Continue to PartCrafter**. Review the dimensions and any flagged scraps. Choose **Pull parts into Agentic CAD** to refine the joint draft.

**For a snap-on character**, you can skip step 4. Select the intact reconstruction in the viewer and use [Fit to subframe](#fit-a-full-character-to-a-subframe) before splitting it.

### Which image will Flux use?

| Action | Source for the next draft |
|---|---|
| Submit from **Describe** | A fresh brief with the project's reference, or text alone |
| Redraft with a gallery image selected | The selected draft |
| Click the selected image again to clear it, then redraft | The saved reference, or the text brief if there is no reference |

The studio saves an orientation-corrected copy and pads it to a square to preserve proportions. **Replace image** and **Remove** affect the project copy only. Select a generated draft before reconstructing it.

The image profile belongs to the project. **⚙ Settings** controls shared defaults across projects. See [image profiles and generation settings](docs/operations.md#image-profiles-and-generation-settings) for model downloads, style adapters and memory use.

## Figures and subframes

Choose the workflow by the result you want. **A detailed subframe draft and a fitted snap-on kit use different joint layouts.**

| Goal | Control | Size | Result |
|---|---|---|---|
| Articulate the sculpt itself | **Detailed figure** | 100–240 mm | 24 body sections and 23 editable joint sites |
| Design an internal frame | **Detailed subframe** | 100–240 mm | Frame stock with the same 23 sites |
| Turn a full-body STL into a removable shell kit | **Generate snap-on parts** | 150–240 mm, default 177.8 | 11 joints, carriers, a pin and clipped panels |
| Test a torso with removable panels | **Torso frame** | 150–240 mm, default 177.8 | Abdominal hinge, waist swivel and slide-on panels |

Eight body profiles are available in standard and reinforced variants. The five women's profiles are hourglass, pear, apple, rectangle and inverted triangle. The three men's profiles are lean, athletic and broad. **Reinforced armor** keeps the matching joint locations. Use the panels made for the chosen variant.

### Detailed figure and subframe drafts

1. Open **Agentic CAD → Joints → New draft**. Choose **Humanoid** and set **Build from** to **Object in viewer** for an intact A- or T-pose STL, or **Body template** for a blank body.
2. Under **Articulation**, choose **Detailed figure** or **Detailed subframe**. Check height and up axis. For a subframe, choose a body profile and optional reinforcement. Automatic profile selection without a sculpt uses rectangle.
3. Click **Create joint draft**. Use **Explode** to inspect the neck, abdomen, waist, shoulder assemblies, wrists, hips, knees and ankles. The default 100 mm layout controls articulation while the sculpt supplies the character's appearance.
4. [Edit the parts and joints](docs/figures-and-printing.md#edit-parts-and-joints), then choose **Build all joints**. Open **Joint fit** and review failed, omitted or incomplete sites. Test a fit coupon before committing to a full kit.

To inspect all 16 variants after `make setup`, run `make subframes`. The resulting `outputs/subframes-*/100mm-drafts.zip` contains assembled and exploded STLs, stock geometry and joint maps. **Do not slice these previews.** Hardware intentionally overlaps stock until the joints are built.

### Fit a full character to a subframe

Start with a closed, upright, full-body STL. Separate bases and accessories first. Fused limbs, long skirts and bent poses can hide the landmarks needed for segmentation.

1. Select the uploaded STL or reviewed reconstruction in the **Model** viewer. Expand **Fit to subframe**.
2. Choose the frame, armor option, height and up axis. **Automatic** compares measured cross sections with the frame profiles.
3. Click **Generate snap-on parts**. Inspect the assembled preview, then open **Fit report** and **Download kit**.
4. Check the aligned reference and seams. The 37 assembly components are 12 carriers, one pin and 24 panels. Use the `parts` list in `fit.json` to identify them. Print the matching coupon pair first to test insertion, retention and removal.

The converter writes a separate `character-*/` folder and `character.zip`. It preserves the source and existing joint draft. [Review how the converter checks motion](docs/figures-and-printing.md#snap-on-kit-checks) before printing.

### Torso frame prototype

Select a closed torso covering the pelvis, abdomen and chest. Orient it with Z up, X across the shoulders and +Y forward. In **Edit parts and joints**, choose **Torso frame**, select a profile and align the origin to the abdomen. At the nominal 177.8 mm figure height, reinforcement adds 2 mm of width and 1.6 mm of depth. The supported height range is 150–240 mm.

**Export prototype** saves an assembly, parametric Python source, frame STEP, part STLs and a JSON report in the project's joints folder. The frame uses an X-axis abdominal hinge, a removable pin and a Z-axis waist swivel. Panels slide onto 2.6 mm studs with 0.25 mm radial allowance. The generator checks socket cover and samples bend and twist separately at 0°, ±15° and ±30°. Review disconnected panels, realign if necessary and test retention with coupons.

For the blank torso library, run `make frames` after `make setup`. To slice all 16 kits, run `make setup-orca` and then `make slice-frames KITS=outputs/torso-kits-XXXXXXXX`, replacing the example path with the folder printed by `make frames`. The slicer creates two plates per kit with adaptive 3MF inputs, settings, G-code and inspection reports. The editable plates alone do not apply these settings.

The U1 process uses a 0.4 mm nozzle, Generic PLA, Textured PEI and a 0.25 mm first layer. The core uses 0.12–0.24 mm layers, five walls, 45% infill and normal build-plate supports. Panels use 0.10–0.16 mm layers, three walls, 15% infill and 30 mm/s outer walls. Keep panel exteriors down and sockets up. Check the layers, brims, supports and nozzle travel in Orca.

Run `make benchmark-viewer` to measure selection and transform costs if a large model is slow to edit.

## Arrange plates and export

1. In **Agentic CAD → Plates**, choose **Load joint build** for the latest built bodies and hardware, or **Load original parts** for the source parts. Either replaces the current list. To supply individual STLs, use **Part files** here or in the desktop **Parts sheet**.
2. Check copies, filament slots and orientation. **Keep Z** preserves the supplied up axis. **Best balance** favors a stable base. **Print optimized** also considers the tension axis and estimated supports.
3. Click **Arrange plates**. The planner starts near the U1 bed center (135, 135 mm) and works outward. It can center a compact group to avoid spreading parts out or needing another plate. Shorter moves can save time. Orca determines print order and estimates the actual travel.
4. Select each plate and click **Validate plate**. Investigate orange footprints, floating shells, thin walls, overhangs and potential collisions. Rebuild and reload the plate after changing joints.
5. Choose **Save plate 3MF** for named objects and filament slot hints, or **Save plate STL** for one group of spaced shells. In Snapmaker Orca, preserve placement, select the U1 machine, nozzle, material and process, then check the by-layer preview before exporting G-code.

The 270 × 270 mm bed has an 11 mm minimum edge margin. The default gap is 73 mm. Yellow reserves a 70 mm rear-right prime tower square with an additional 8 mm buffer. Position the actual tower in Orca, or set the square to zero for a job without a tower.

For a folder of individual STLs, use `make plates PARTS=path/to/print-parts` after `make setup` with Node.js installed. Exclude previews and assembled copies. [See plate limits, validation and export details](docs/figures-and-printing.md#plate-layout-and-export).

## Troubleshooting

| Symptom | What to check |
|---|---|
| I cannot find **Joints**, **Plates** or **Describe** | Open [the pod on port 47832](http://127.0.0.1:47832), select a project and switch workspaces. |
| The pod asks for an API key | Verify local GPU availability, model weights and runtime with `make check-vendors` and `make status`. |
| A service is unavailable | Open **Service status → Check now**. Check the [service logs](docs/operations.md#service-status-and-logs) before restarting. |
| A new feature is missing after an update | Once the pod is idle, run `make pod-build`, then `make pod`, then refresh the browser. |
| The image profile is missing | Install its [weights](docs/operations.md#image-profiles-and-generation-settings) on the GPU host. |
| A joint protrudes or a plate fails validation | [Check stock and fit](docs/figures-and-printing.md#read-the-fit-report), inspect the placed parts and rebuild after edits. |
| A job was interrupted | [Check its recorded state and retry the failed stage](docs/operations.md#recover-an-interrupted-job). |

## More guides

- [Desktop and optional integrations](docs/desktop.md) covers the CPU assistant, GPU desktop, API examples, Blender, FreeCAD, Orca and Codex.
- [Figures and printing](docs/figures-and-printing.md) covers pins, plane cuts, symmetry, fit reports, balance and plate exports.
- [Installation and operations](docs/operations.md) covers models, settings, project storage, recovery, tests and offline use.

For local development, run `make setup` and `make test` with Node.js installed. Use `make test-fit` for joint fit checks and `make test-mcp` for CAD integration. GPU downloads and global MCP registration are separate choices.
