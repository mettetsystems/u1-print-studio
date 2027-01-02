# U1 Print Studio

Linux desktop CAD studio with CPU and optional GPU workflows. Extract the entire ZIP, including .agents. Run from the project directory. Hosted model calls may incur charges. No printer control.

Both modes listen on loopback port 47831 by default. To change it, run `export U1_PORT=47832` before starting the server and in any terminal running the API client.

## Make commands

Run `make` from the repository root to list commands. Use GNU Make and Node.js for the local test suite. On an installed laptop run `make run`. Use `make run U1_PORT=47832` to override the port for one launch. Run `make test` to check the viewer, planner and CAD exports.

## CPU-only CAD and image-to-code

Use this path on a Linux laptop without CUDA. It requires Python 3.11 with venv and internet for packages. It skips AI weights. The browser viewer uses WebGL 2, typically available with integrated graphics. Run from the repo root.

```bash
make setup
make run
```

### CPU assistant and local tools

Open http://127.0.0.1:47831. The viewer, reference gallery and plate planner work without a key. To enable the CAD assistant, set an endpoint before starting the studio. For OpenAI, enter the key at the hidden prompt in Bash.

```bash
read -rs -p 'OpenAI API key ' OPENAI_API_KEY
export OPENAI_API_KEY
export OPENAI_MODEL=gpt-4.1
make run
```

For another tool-capable provider, set `U1_AI_URL` to a trusted OpenAI-compatible base ending in `/v1` or a complete `/chat/completions` or `/responses` URL. Set `U1_AI_MODEL` to its model ID and supply its own key through `U1_AI_KEY`. Loopback HTTP endpoints may omit the key. Other endpoints require HTTPS and a key. The standard `OPENAI_BASE_URL` variable also works with `OPENAI_API_KEY`. A custom `U1_AI_URL` never inherits that key. Codex and Cursor can also work with local MCP servers in their own clients. The browser requires a tool-calling API and does not reuse editor logins.

Try “Make a spacer 24 mm across and 4 mm high with a 6 mm bore. Export STL and STEP.” The assistant can ask for dimensions, call tools and show downloads and STL previews. Session history is in memory and expires after an hour of inactivity. Files remain under `outputs/`. The assistant sends your text, tool schemas and tool results including paths and logs to the configured provider. Hosted requests may cost money. Reference uploads stay local unless you explicitly use a tool or external client to share them.

**Local MCP tools** lists the servers and their functions. Studio starts the bundled CAD, workspace, Blender, FreeCAD and Orca servers over stdio. A listed server can still lack its application. Ask the assistant to run the application status tools to check. The CPU path skips GPU photo reconstruction, Flux, Qwen and GPU coordination.

* Blender uses a local `blender` executable or the optional Python runtime installed by `make setup-blender`. FreeCAD uses the project console installed by `make setup-freecad` or an existing FreeCAD installation on PATH.
* To use running desktop add-ons instead, set `U1_BLENDER_MCP` or `U1_FREECAD_MCP` to the corresponding trusted, installed stdio command with arguments before `make run`. Commands are parsed without a shell. Global registration stays separate.
* Built-in spacer, hinge, joint catalog and application status calls run directly. Other tools show the proposed arguments for a one-time decision. Review scripts carefully. They execute with your host permissions and can access the network and local files. MCP path checks do not sandbox Python. Declining closes that conversation.
* The CPU API uses authenticated POST requests to `/ai/status` and `/ai/turn`. Send a JSON object with `prompt` and optionally the prior `session`. For a pending tool send the returned `session`, `review` token and boolean `allow`. The endpoint and credentials are configured on the server.

### Local FreeCAD MCP

On Linux x86_64, run these commands from the project root after `make setup`.

```bash
make setup-freecad
make test-freecad
```

The installer downloads the official FreeCAD 26.3 AppImage, verifies its SHA-256 digest, and extracts the console under `vendor/freecad`. This local installation uses no system packages or running GUI. If FreeCADCmd is already on PATH, you can skip the download and run the test directly.

The test starts the same stdio server used by the CPU assistant. It creates an editable spacer with a cylindrical bore, checks the STL, reopens the native document for STEP export, checks the solid dimensions and volume with CadQuery, then imports the STL as a separate mesh document. Find the files and logs in the printed `outputs/freecad-test-…` folder.

Start the studio with `make run` and ask the assistant to check FreeCAD or create a part. The bundled server exposes `freecad_status`, `run_script`, `import_stl` and `export_step`. The CPU assistant shows scripts for review before running them. Mesh import creates a mesh object. STEP export requires a solid.

Studio discovers this server automatically. To also expose the headless server to Codex, explicitly run `make register-freecad-local` and restart Codex. This registers `u1-freecad` for the current user. Only run trusted scripts since they execute as your account. The separate `make register-freecad` integration uses a desktop GUI add-on.

### OrcaSlicer

The bundled Orca MCP supports status checks, support ranking and file-only slicing. Run `make setup-orca` to download the official Snapmaker Orca 2.4.3 Linux AppImage, verify its SHA-256, and extract it under `vendor/orca`. That staged tree is required by `make install`, `make pod-build` and `make pod`. The pod mounts `vendor/orca` at `/opt/orca`. On the CPU desktop the same tree is used first; a native `ORCA_BIN` or the installed `com.orcaslicer.OrcaSlicer` Flatpak still works there. The Flatpak runs with networking disabled and cannot be mounted into the pod. To select a different native slicer use `ORCA_BIN=/absolute/path/to/orca-slicer`. The separate Codex registration target takes an MCP server executable.

Run `make test-orca` to generate a temporary spacer, verify the STL volume and STEP output, rank orientations, arrange two copies on a plate and check the sliced plate for G-code motion commands. Its diagnostic preset is disposable. For real work use a configured 3MF or put your exported machine, process and filament JSON profiles under `inputs/`. Ask the assistant to pass machine and process paths in `settings` and material paths in `filaments` to `slice_model`. Bare STL defaults can fail on Orca 2.5. Check the machine, material and toolpath preview in Orca before printing. No MCP tool starts a print.

### Service status

Open **Service status** in either WebUI to see individual checks, their last successful poll times and the next scheduled refresh. Errors stay visible with the panel closed. **Check now** refreshes discovery without repeating a job. A failed progress poll means the current job state is unknown. A failed job shows its stage and error separately. A delayed response flags readings that may be stale. The CPU assistant shows a configured endpoint until you send a request, so monitoring uses no model tokens.

The pod’s **Image service** row shows the model ID and backend reported by the host. Auto keeps the host model, which defaults to `black-forest-labs/FLUX.1-schnell`. Set `U1_IMAGE_MODEL` before startup to override Auto.

The CPU page checks every 30 seconds. The pod checks services every five seconds and progress every second during work or every five seconds when idle. Failed polls back off up to 30 seconds. Polling pauses in hidden tabs and resumes when you return.

### Image profiles

On the GPU host, update the image environment and stage weights explicitly. Fast and Balanced share one download. Existing Schnell weights stay in place.

```bash
make setup-text
make setup-profile PROFILE=balanced
make check-vendors
make pod-build
make pod
```

Select a project and open **Text-image-3D-PartCrafter → Describe your object → Image profile**. The project saves the selection for future drafts and revisions. Existing projects start on Auto.

In **Describe**, click **Upload reference image** or drop one PNG, JPEG or WebP into the box (up to 12 MiB and 24 megapixels). Add a description of what to keep or change, then request a Flux draft. The studio keeps a local copy for this project, corrects orientation and pads it to a square to preserve proportions. **Replace image** and **Remove** update that copy without changing the original file.

Submitting from **Describe** starts a fresh draft. In **Review images**, redrafts use the selected draft if you pick one, or the saved reference if you leave the selection empty. Choose a generated draft before moving to 3D.

| Profile | Model | Draft size | Weight setup |
|---|---|---|---|
| Auto | Host default | Settings or host default | Existing host configuration |
| Fast | FLUX.2 Klein 4B | 512 × 512 | `make setup-profile PROFILE=fast` |
| Balanced | FLUX.2 Klein 4B | 1024 × 1024 | `make setup-profile PROFILE=balanced` |
| Quality | FLUX.2 Klein 9B | 1024 × 1024 | `make setup-profile PROFILE=quality` |
| Legacy | FLUX.1 Schnell | 1024 × 1024 | `make setup-profile PROFILE=legacy` |

[Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) uses Apache 2.0. [Klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) uses the FLUX non-commercial license. Review its terms and obtain model access before staging Quality. For gated downloads, authenticate on the GPU host using your Hugging Face environment.

Named profiles use local Diffusers weights and override resolution. Auto retains the original backend selection and size settings. Klein uses the selected reference image directly for revisions, with guidance 1 and four steps by default. The image service loads the pipeline for the selected model, then checks that a selected LoRA matches Schnell, Klein 4B or Klein 9B. Name files with `schnell`, `klein4b` or `klein9b`. The word `base` is not required: training may use a Klein base checkpoint, and drafts still run on the distilled model. An unavailable named profile fails visibly so a comparison never silently switches models. Klein needs Diffusers 0.37.1 from `make setup-text`.

Under **Service status**, **Image service** reports the host model and **Last draft** shows model preparation time, generation time including PNG save, and peak PyTorch CUDA memory allocated during the request in MiB. External vLLM runs show VRAM as unavailable. Each generation’s `pipeline.json` retains per-draft readings under `stages.image.samples`. Compare the same prompt, seed and step count across profiles. Compare first-load and warm drafts separately, then reconstruct each candidate at the same mesh detail to assess printability.

### Vendor checks

`make setup` checks the CPU installation, MCP sources and available local runtimes and models. Missing optional assets appear with setup hints. To enforce specific host requirements, use e.g. `make setup U1_REQUIRED_ASSETS=blender,freecad,orca`. The same option works with `make pod-build`.

Before stopping services, `make pod-build` stages Snapmaker Orca if needed, adds the Orca mount to older generated manifests and checks required sources plus the Orca and GGUF mounts. To migrate an older installation without stopping services, run `make pod-mounts` followed by `make check-pod-assets`. The migration preserves existing mounts and model settings. A new installation still needs `make install`. Inside the image it checks Python, Blender, FreeCAD, llama-server and the MCP tools, including an actual FreeCAD export. Host GPU environments, weights and vendor directories stay outside the image. A host Flatpak installation of Orca works for the CPU studio. Pod slicing uses the extracted `vendor/orca` tree from `make setup-orca`. Asset checks verify file presence and permissions. Use the integration tests to verify operation.

### Verification and recovery

| Command | Purpose |
|---|---|
| `make setup-orca` | Download, verify and extract Snapmaker Orca into vendor/orca |
| `make check-vendors` | Inspect host assets without installing anything |
| `make check-pod-assets` | Check build inputs and host mounts without stopping services |
| `make doctor` | Check the CPU environment and list optional GPU assets |
| `make status` | Probe running sidecars and show host RAM and GPU usage |
| `make benchmark` | Time 500 synthetic database operations and summarize locally recorded stage times |
| `make test` | Run the CPU suite including recovery and stress tests |
| `make test-recovery` | Exercise restart recovery, cancellation, warm workers and GPU handoff using test doubles |
| `make test-stress` | Check concurrent submissions, duplicate approvals and discovery caching |
| `make test-fit` | Check placement, clearance, chain collisions and the revision budget |
| `make test-mcp` | Verify CAD exports and the CPU assistant using real MCP servers and a simulated provider |

The pipeline service migrates `data/u1-pipeline-jobs.json` to `data/u1-pipeline-jobs.sqlite3` once, preserving the original. Invalid JSON stops migration so it can be repaired. On startup, unfinished actions become failed. Completed stages and pending reviews survive. While the service is stopped, back up the database together with any WAL files. The service logs stage durations in `data/pipeline.log` with three rotated backups.

POST `/jobs/{id}/cancel` or `/jobs/{id}/retry` with an empty JSON object on the pipeline service. The pod proxy uses `/api/pipeline/{id}/cancel` and `/api/pipeline/{id}/retry`. Cancellation interrupts managed subprocesses and takes effect between requests for an in-flight image call. Retry repeats the last failed or cancelled action, including both stages of a one-shot filename job. Settings in seconds are `U1_IMAGE_TIMEOUT` (1200), `U1_RECON_TIMEOUT` (600), `U1_PARTS_TIMEOUT` (1800), `U1_CAD_TIMEOUT` (300) and `U1_GPU_LOCK_TIMEOUT` (120).

For GPU machines, rebuild the pod using `make pod-build` before restarting with `make pod`. The coordinator and pod now share a renewable claim token. Lower-resolution reconstruction shares the primary lock whenever its GPU UUID matches the image GPU. Dashboard discovery caches model probes for 60 seconds and MCP inventory for five minutes. Progress polling slows while idle and pauses in hidden tabs.

For an experimental warm-worker comparison run `U1_WARM_WORKERS=1 make pod`. The default remains isolated per-stage processes. Compatible TripoSR and PartCrafter workers cache model factories and return weights to CPU memory between jobs. They retire on error, after `U1_WORKER_IDLE` seconds (120), below `U1_WORKER_FREE_MB` (12000) or above `U1_WORKER_RSS_MB` (16000) at stage boundaries. Compare repeated jobs at identical settings with `make benchmark`. Vendor CLI changes may require leaving reuse disabled. Octree flags are sent only when the local PartCrafter script supports them.

Optional registration with Codex uses `make register-cad`. To test the local MCP connection without registering it globally, run `make test-mcp`. It creates example STEP and STL files under outputs/ and validates mesh volumes and dimensions.

Open http://127.0.0.1:47831 for STL review, joint pins and parts sheets. Use Codex for authoring. Start a fresh Codex session here and try “Use $u1-design to make a spacer 24 mm across, 4 mm high with a 6 mm bore. Files only.” Open the returned STL with Open local STL. For image-to-code, attach a drawing or photo to a vision-capable Codex session and supply dimensions. Hosted processing sends the attachment to the provider. There is no bundled offline vision model for photo-to-code. The separate GPU studio reconstructs meshes.

The full desktop setup also installs CadQuery in .cad to isolate its dependencies. The u1-cad MCP offers make_spacer and make_hinge. Both save STEP, STL and design.json under outputs/. The hinge is an unretained loose-pin prototype with no fasteners or motion stops. Setup tests STEP round trips and static interference. Check print tolerances, retention and full travel separately. For other designs the skill can write [CadQuery](https://cadquery.readthedocs.io/en/stable/quickstart.html) Python source and run it using .cad/bin/python.

## Human and humanoid figures

Use `$u1-design HUMANOID` for a printable figure. Requests for human and humanoid figures, anthropomorphic characters and action figures also select the [figure workflow](.agents/skills/u1-design/humanoid.md) by subject. This is a skill instruction for a model that has loaded the skill. The studio's GPU generator runs independently.

> Use $u1-design HUMANOID to make a pilot from these two photos. Keep the flight suit and boots sculpted into the figure. Files only.

The defaults include a 7-inch finished display, natural adult proportions, Blender sculpting, CAD swivel-hinges at the hips and shoulders, a 90° forward hip bend and a four-color U1 plate. Specify another size, style or pose in the same request. Fixed statues and busts use the sculpting guidance without the articulated kit. Roxy's local files are optional.

For a disconnected desktop, copy [the offline ZIP](offline/u1-design-offline.zip) and extract it. Load the included skill folder in a compatible host or paste the standalone text into the local model's instructions. Use `HUMANOID` in the request. The bundle contains instructions only.

After editing the shared figure guide or the offline skill outside its marked section, run `make offline-skill` to refresh the embedded guide, text, ZIP and checksums. Run `make test-skill` to check the files without rewriting them. This check also runs in `make test`.

## Disconnected local skill pod

Use this path when the pod should sandbox the design skill, CAD tools and MCP servers. The model can be a locally hosted runtime or a frontier model. Files and tools stay in the pod. `make setup` and `make run` stay CPU-only. GPU reconstruction weights stay an explicit later mount.

```bash
make install
make pod
```

Use `make pod-dev` while changing the studio. Developer mode starts the on-disk `Qwen2.5-7B-Instruct` Q4_K_M model and defaults Auto drafts to 512 px. Each prompt writes 3 draft images by default. Use the Draft count scaler to choose 1 to 6 images. Rebuild the pod image with `make pod-build`, which stops the pod, Qwen, Flux, the pipeline service, the GPU coordinator and their child workloads first so the rebuild does not compete with those services for memory. `make pod` and `make pod-dev` also stop leftovers before starting, and interrupted Flux or 3D jobs are marked failed instead of remaining queued.

`make install` runs the install wizard. It builds `localhost/u1-design-local:offline`, seeks local OpenAI-compatible endpoints such as Ollama, LM Studio, llama.cpp and vLLM, and asks whether to install the GPU components for text-to-image, image-to-3D, PartCrafter and vLLM when local VRAM is sufficient. Press Enter to accept the defaults. For an unattended run use `U1_INSTALL_YES=1 make install`. Set `U1_INSTALL_GPU=0` to skip the GPU questions. The image already contains the local skill, CadQuery, Blender, FreeCAD, the studio helpers and the MCP servers for CAD, workspace files, Blender, FreeCAD, Orca and photo reconstruction. The model does not download those tools at runtime.

Open http://127.0.0.1:47832 after `make pod`. The pod is the sandbox for tools and files. `make pod` first checks for an RTX 5090 with at least 24 GB. If that GPU is present, it starts a local vLLM runtime with the on-disk `Qwen3-32B-Q4_K_M.gguf` file. If there is no suitable 5090, or the local runtime cannot start, it prompts for a frontier model API key and stores it in `.u1-frontier.json`, which Git ignores. A frontier model may receive the chat needed for the design. Project files stay in the pod. Each project gets its own folder named from the project title under `outputs/`. New pipeline generations keep that project name and add the next number, such as `Owl-figurine-01`. The Downloads list and zip show only the current project's files. After PartCrafter finishes, the studio shows `3D assets created, move to Agentic CAD for further refinement`. You can redraft, reconstruct, or run PartCrafter again for the next numbered generation. Upload an existing STL in the app to inspect it and ask the skill for adjustments. The original stays in `inputs/`. Adjusted files are written under the current project's outputs folder and can be downloaded. Create or select a project in the app before sending a design request. Each project keeps its own memory, Flux draft, markup, conversation log and decisions in `data/u1-memory.sqlite` and `data/artifacts/<project-id>/` so later turns can reuse that project's dimensions, constraints, tool results and accepted decisions. LangGraph checkpoints each job stage in `data/u1-graph.sqlite` and resumes after a failed code-3d or text-image-3d step. The model viewer loads local STL files, opens in a top-down view, shows the true 270 × 270 mm U1 print bed with the model centered on that bed, compass labels, a 10 mm grid and 1 mm ticks, lets you select and tag a part or region, preview a manual transform, and send notes such as “make this part 20% larger” to the agent. The studio shows a progress bar while the agent, Flux, or 3D stages are working. During active work the pipeline status card polls every second and shows the current Flux draft, step, elapsed time, GPU owner and pipeline stage. Run `make discover` to refresh the endpoint list. Stop the pod and the local studio services with `make pod-stop`. Export the image for another air-gapped machine with `make pod-save`.

## Image, 3D and PartCrafter parts

Choose Agentic CAD or Text-image-3D-PartCrafter for the current project. Design request is for Agentic CAD, or for refining a part that already came from the image pipeline. Use the Image → 3D → PartCrafter form for Flux drafts. After the image pipeline writes part STLs, pull those parts into Agentic CAD for refinement. The skill otherwise chooses the modeling path from local GPU resources. If VRAM is insufficient, it uses the foundational model's code-to-3D ability and writes CadQuery, Blender or FreeCAD. If VRAM is sufficient and the GPU environments are installed, it uses Text to Image to 3D to Model: the agent makes a best-guess Flux draft, you review the images in the UI, Each prompt writes 3 Flux drafts by default, and the Draft count scaler can choose 1 to 6 images. Simple redraft keeps Flux loaded and applies the feedback, Full redraft wakes Qwen and revises the brief, an approved draft reconstructs a mesh for the model viewer, and PartCrafter makes the initial parts only after that mesh is reviewed. Joints are added afterwards in the first Agentic CAD draft. Mesh detail defaults to 384 and can be raised to 512 for both reconstruction and PartCrafter. Image-to-image follows the ComfyUI Flux path: keep the same loaded bf16 model, VAE-encode the selected draft, and sample with denoise. The image endpoint refuses a draft when system memory is too low, unloads Flux if the weights leave bf16 or the process grows past the RAM limit, and unloads Flux after a review draft if holding the model would leave too little RAM. The agent reads those job artifacts instead of a raw chat transcript.

### Workspaces

The switch at the top of the studio opens a workspace for one pipeline. **Agentic CAD** keeps the model viewer beside four tabs: Design, Adjust, Joints and Files. **Image → 3D → Parts** walks through four steps (Describe, Review images, 3D mesh, Parts) and advances on its own as each stage finishes. Click any step to go back and iterate. After PartCrafter, each part chip shows its bounding-box size in millimetres, and small or empty scraps are flagged for review. **Pull parts into Agentic CAD** on the last step opens the parts in the CAD workspace.

### Generation settings

**⚙ Settings** in the header opens controls for each model: chat temperature, max turns, reply length, top P, top K and repeat penalty; Flux resolution, steps, CFG, denoise, seed and prompts; TripoSR resolution and sampling; PartCrafter steps, CFG, tokens and grid resolution; and joint clearance. Each pipeline step also links to its own group. Values are shared by all projects, saved in `data/u1-settings.json` and read at the start of every run. The Draft, Balanced and Quality presets replace all values, and settings can be exported to or imported from JSON. The available controls and their limits are defined in `gen_settings.py`.

### Editing parts in the pod Model viewer

In **Agentic CAD → Joints**, open a parts draft or draft from an uploaded STL. Expand **Edit parts and joints** below the WebGL canvas. The editor returns a built assembly to an editable draft and temporarily closes the exploded view. Pick a part on the canvas or select a named joint, including hidden hardware, from the list. **Ghost others** and **Isolate** help with interior parts. Drag empty space to orbit and scroll to zoom.

- Use **G** to move in millimetres, **R** to rotate in degrees and **S** to scale. Drag colored handles or enter values. Hold Shift to snap. Expanding **Pivot and symmetry** lets you change the center of rotation or scaling in assembly coordinates. Rotations apply about world X, then Y, then Z. Body scale can be uniform or independent per axis. Hardware retains its diameter and manufacturing clearance when a body stretches.
- A joint selection includes all its mating pieces. Change its size in mm or rotate it around the mounting direction to change the hinge roll. **Move → Parent** corrects a mistaken anatomical connection. An unsupported torso pocket is omitted with a warning. Check both mating parts after moving a seam. **Pose preview** temporarily bends the child chain for supported joints. A combined left/right STL moves as one body, so separate its pieces before posing one limb.
- **Plane cut** previews the retained side of a movable, tiltable plane. **Cut part** keeps both halves, caps the cut and optionally adds a connector at the plane origin. Place that origin inside solid stock. Repair open surfaces before cutting. **Separate pieces** separates existing disconnected shells without cutting. To mirror a body edit, separate the sides, choose a partner, and set the reflection axis and plane position. Paired joint entries can mirror edits directly.
- **Apply** writes a new revision. **Reset** or Escape discards the active preview. **Undo** and **Redo** recover up to 30 edits. Source STLs remain unchanged. Run **Build all joints** to check motion and regenerate print parts. Review the fit report and any omitted joints before using the new parts.

### Detailed figure and subframe drafts

A new **100 mm humanoid** draft uses 24 body sections and 23 joint sites. This sets the articulation only. The selected sculpt supplies the face, body, clothing and exterior details. In **Joints → New draft**, choose **Object in viewer** with a whole A- or T-pose STL, or **Body template** for neutral stock. Choose **Detailed figure** for the sculpt or **Detailed subframe** for its internal carriers. The detailed controls support 100–240 mm. The AgentCAD equivalent is `detailed_draft`. Standard and reinforced subframes share axes and centers. Automatic profile selection without a sculpt uses the rectangle profile. An existing parts set without an intact reconstruction keeps its own seams.

The neck uses a ball hinge, the torso a rocker and the waist a ball. Each side includes a butterfly, disc shoulder, bicep swivel, double-pin elbow, disc wrist, ball hip, thigh swivel, double-pin knee, shin swivel and rocker ankle. The wrist axes are perpendicular. Check the assumed right (+X) and left (−X) in the upright figure. Explode the draft to inspect loose pins, sockets and links. Use **Build all joints** for a fit report. Some mechanisms can interfere at this scale. Confirm clearances, wall thickness, retention and small pins before printing.

Run `make subframes` to export all eight 100 mm body profiles in standard and reinforced variants, with assembled and exploded STLs and JSON joint maps. These are overlapping preview solids and stock pieces. Never slice them directly. The 11-joint snap-on converter below remains a separate workflow with its original height range.

### Fit a full character to a subframe

In the Model viewer, upload or select an upright humanoid STL, open **Fit to subframe**, then click **Generate snap-on parts**. The reviewed image-to-3D reconstruction can be used directly before PartCrafter. The AgentCAD workspace tool is `fit_character`. No GPU inference is needed. Use Auto or select one of the eight profiles below, optionally reinforced. Auto measures cross sections and compares them to nominal carrier dimensions. Height sets the standing STL extent in mm. Use Y or Z up if automatic detection is wrong.

Use a neutral A or T pose with visible space between both legs and between arms and torso. Separate bases, weapons and long skirts first. Fused anatomy, bent poses, asymmetrical accessories and disconnected clothing can cause rejection or incorrect seams. The fit uses measured landmarks and approximate elbow and knee fractions. It is a prototype. Inspect the aligned source, joint positions and every warning.

The pod uses Blender for cleanup and a parented assembly, FreeCAD for spring clips and receiver tools, CadQuery for the torso and Manifold3D for segmentation, cavities and joint relief. Open surfaces may need voxel repair, which can soften fine details. Without the native programs the CPU path uses mesh primitives and omits native files. Each run creates a fresh project subfolder and ZIP with 12 carriers, a hinge pin, 24 clipped panels, an assembled preview, an aligned reference, matching coupons and `fit.json`. Hands and feet remain on lower limbs. Only the 37 files listed in `parts` are assembly components. Keep the original STL and review any excluded fragments against the reference.

Review exposed frame volumes and resting interference. Motion checks cover adjacent pairs independently at −15°, −7.5°, 0°, 7.5° and 15° around the reported axis. Combined poses, full travel, fatigue, wall strength and holding force are unverified. Print the matching coupon pair first and check insertion, retention and removal. Slice the fitted components separately from the blank kit library.

### Torso frame prototype

Select a closed, upright torso with Z up, X across the shoulders and +Y forward. Use **Torso frame** to choose Women (hourglass, pear, apple, rectangle, inverted triangle) or Men (lean, athletic, broad). **Reinforced armor** increases carrier width by 2 mm and depth by 1.6 mm at nominal size while keeping joint locations fixed. Use each variant’s own panels. The nominal figure height is 177.8 mm, adjustable from 150 to 240 mm. Align the origin to the abdomen with the handles. Use the body transforms first to orient and size the sculpt. The outline shows the frame envelope. The prototype expects the selected mesh to cover the pelvis, abdomen and chest.

**Export prototype** writes a separate assembly, parametric Python source, frame STEP, individual STLs and a JSON report under the project's joints folder. The frame uses an X-axis abdominal hinge, removable pin and Z-axis waist swivel. Front and rear panels slide onto 2.6 mm studs with 0.25 mm radial allowance. The generator checks socket cover, leaves hinge relief and samples bend and twist independently at 0°, ±15° and ±30°. If the sculpt lacks material or creates disconnected panels, inspect the warnings and realign the torso. These are sliding prototype fittings. Retention, load capacity and print tolerances need physical coupons. The frame export leaves the active draft unchanged.

Run `make frames` to build all 16 torso prototypes with fitted blank panels and editable core and panel plates. Run `make setup-orca` if needed, then `make slice-frames KITS=outputs/torso-kits-XXXXXXXX` with the folder printed by the build. This creates a new local slice directory with two plates per kit, adaptive 3MF inputs, settings, G-code and inspection reports. The editable plates alone do not apply these process settings.

The Snapmaker U1 defaults use a 0.4 mm nozzle, Generic PLA, Textured PEI and a 0.25 mm first layer. Subsequent core layers range from 0.12 to 0.24 mm with five walls, 45% infill and normal build-plate supports. Panels use 0.10 to 0.16 mm layers, three walls, 15% infill and 30 mm/s outside walls. The adaptive bands follow the supplied plate orientation and socket depths. Keep panel exteriors down and sockets up. Check overhangs, nozzle travel, brims and supports in Orca before printing. No printer connection is used.

Run `make benchmark-viewer` to measure CPU selection and matrix update times for 150k, 500k and 825k triangles. Browser frame rates also depend on WebGL hardware and display size.

### Articulation drafts and orientation

The **Joints** tab in the Agentic CAD workspace creates a best-effort joint layout for a humanoid, mechanical or animorphic figure. It detects the type from the project description, or you can choose one. As soon as PartCrafter finishes, the studio creates the first joint draft on those parts. The figure parts stay unchanged, and each joint piece is added as a separate part of the assembled preview. Move those joint parts into place in the Model viewer, or use Blender or FreeCAD for external edits. A draft is also created when you first ask the CAD agent about joints or articulation. Projects without parts get a body template. **Build all joints** still cuts and bonds the joints when you want the studio to do that step.

Each PartCrafter part stays whole. When a part holds a mirrored pair, such as both forearms, one joint entry covers both sides. For uneven cases, say "split" followed by the part name, or use the **Split a part** buttons, to separate its pieces.

The draft opens in an exploded view colored by part group (core, head, arms, legs, wings and tail, hardware, extras). Use the **Explode** slider to pull parts apart or put them back together. Revise the draft with the row controls or with written guidance, then build one object or all of them. Each joint row has **−** and **+** buttons and a size field in millimetres. The buttons change that draft joint by 1 mm, within 3 to 60 mm. Clear the field to return to the automatic size. Files go to `outputs/<project>/joints/`.

The **Joint catalog** shows 26 joint types with an illustration of each. Pick one to add it to an object or preview a 3D sample. The generated joints are prototypes, so print a fit coupon before a full figure. The catalog lives in `joint_catalog.py` and the geometry in `joint_build.py` and `joint_assembly.py`.

### Joint placement and fit reports

Use **Agentic CAD → Joints → Build all joints** and expand **Joint fit**. The latest build folder contains `fit-report.json`. Each side lists its pivot, axis, measured gap, issues and first collision when present. **Incomplete** means at least one site or required body could not be checked, or there were zero samples. Review individual failures even on incomplete builds. Single-object pins without a mating body cannot establish assembly fit. Editing a draft clears its last result.

- Manifold3D probes the original solids along the placement direction at the center and eight points on a ring of radius 42% of joint size. It flags missing stock, center normals more than 60° from the facing direction, mismatched surfaces, offsets and stock thinner than the larger of 1 mm and 20% of joint size. These are screening heuristics before cutting. They do not measure finished socket walls.
- Trimesh restores assembled coordinates. Mirrored components are assigned by proximity where the pair separates into two closed pieces. Ambiguous pairs need review. PyBullet screens one moving chain against the stationary bodies at sampled poses. Manifold3D checks nearby solids for actual intersections and clearance. A gap below the requested minimum fails. Excessive separation and a pivot far from either body also trigger review.
- The studio can shift an automatic site once by at most a quarter of its size to a location that passes the stock checks, adjust that joint’s modeling clearance or reduce its size. It rebuilds and retests within the part-count budget. Pinned sites and user-edited joints stay fixed. Every attempt has a separate build folder.
- Inspect the intended anatomical position, finished walls, loose hardware, retention, simultaneous motion and loads separately. A pass covers the sampled rigid bodies only. Compound mechanisms use simplified motion. Test a coupon before printing the full kit.

The report also samples finished walls near each pivot. Treat a missing sample or less than 0.8 mm as a review prompt. A living hinge prints as one web with its attached parts. The check covers both anchors and surrounding relief. Verify flex angle and fatigue with a physical coupon.

For complete assemblies, review **Joint fit** for simultaneous rest, partial and combined poses, pairwise intersections, support margin, and tilt after one second under gravity. PyBullet holds each pose rigid on a convex envelope. The model excludes loose hardware, frictional retention and active balancing. **Joints** settings include effective density in g/cm³ (default 1.24) and a measured holding capacity in N·mm (default zero means unknown). The reported peak is the largest sampled gravity moment of the child chain. Exceeding a supplied limit fails the check. Balance and wall warnings remain advisory. Each attempt records its report in project memory. Unchanged seam geometry is cached on disk and recent identical physics results are reused within the process.

Run `make test-fit` for the CPU checks. `make setup` installs Manifold3D 4, Trimesh and PyBullet. Rebuild an existing pod with `make pod-build` to include the new checks and skills.

To mark exact spots, choose **Pin and note** above the model viewer and click the model once per pin. For each pin pick a joint and orientation, or write them in the note, such as "ratchet joint facing east". A pin with only a note, such as "thicken this edge", becomes an edit request. **Apply pins** saves them all in one pass and sends any plain notes to the CAD agent together. The arrow on each pin shows its heading. A solid ring points toward you and a dashed ring points away. Pins join the articulation draft and are included when you build.

The viewer opens looking straight down with each object centered on the grid. The axis origin sits in the middle of the plate, with +X to the right, +Y away, and +Z up. A click reports the axis offset from the part center. Each draft joint has an axis heading and X, Y and Z controls that move it by 1 mm. The CAD agent still accepts the older compass words through `locate_on_object`, `add_joint`, `list_joints` and `joint_draft`.

On this workstation the RTX 5090 plus RTX 2070 are sufficient. The 5090 runs image generation, PartCrafter, and mesh detail 384 or 512. The 2070 runs TripoSR at mesh detail 128 or 256. `make install` installs those GPU components on a capable machine. Until the install finishes, the skill stays on the code-to-3D path.

```bash
make install
make image
make pipeline
make pod
```

`make setup` and `make run` stay CPU-only. The image generator runs as a loopback endpoint on port 47834. It prefers vLLM-Omni when that environment exists, wakes the model for a task, then sleeps or unloads it before the next stage. If vLLM is not installed, the endpoint uses the local FLUX loader and still unloads after each task. The GPU coordinator on loopback port 47835 hands the RTX 5090 to one tenant at a time: Qwen for chat, Flux for drafts, and PartCrafter for later stages. Qwen sleeps in system RAM while Flux or PartCrafter runs, then wakes for the next reply. The app ships default chat and image system prompts that steer answers toward a later printable 3D model. After the GPU environments exist, `make pod` also starts the pipeline service on loopback port 47833, the image endpoint and the GPU coordinator. Use the pipeline form in the app. Wait for the current Flux draft to finish before sending another redraft. Review part seams, joint stock and clearances before printing.

To steer Flux toward a genre or style, put a local `.safetensors` LoRA in `inputs/loras` or upload one in the pipeline form. Choose the LoRA, strength and optional trigger for the current project. The image endpoint loads that LoRA on top of Flux for the draft, then unloads both. LoRA drafts use the local Diffusers loader.

Slicing stays files-only unless a local Orca binary is already on disk. `make install` mounts that binary when it finds one. Photo reconstruction stays unavailable until TripoSR weights and code are mounted into the pod. Never submit a print from this workflow.

## Upload reference photos

In either mode, drop JPEG or PNG files into **Reference photos** or select multiple files. Each image can be up to 16 MB and 24 megapixels. Assign views, copy the instructions and paste them into Codex from this repository. In GPU mode choose **Use for Image to 3D** on one picture to use it for reconstruction.

The server saves orientation-corrected PNGs under inputs/ with unique names. The gallery and view labels last until refresh. Excluding a picture removes it from the instructions and preview only. Saved images remain on disk and are ignored by Git. Uploading alone stays local. Asking a hosted model to inspect them can send images to that provider.

## Optional application connectors

The project skill chooses from tools available to Codex. The CPU assistant uses its own MCP connections. The standalone GPU job adapter submits HTTP jobs. Registration changes your Codex configuration. Check make mcp-list first. Register only desired tools, review third-party packages and use trusted local documents since these add-ons can execute code.

| Application | Setup before registration | Registration |
|---|---|---|
| [FreeCAD MCP](https://github.com/neka-nat/freecad-mcp) | Install uv and FreeCAD, copy addon/FreeCADMCP into the FreeCAD add-on directory, restart and start RPC in the MCP workbench | make register-freecad |
| [MCP for Blender](https://github.com/ahujasid/mcp-for-blender) | Install uv and Blender, run uvx mcp-for-blender install-addon and enable the connection in Blender | make register-blender |
| [OrcaSlicer MCP](https://github.com/dmikushin/orca-slicer-mcp) | Review [.agents/skills/u1-design/orca.md](.agents/skills/u1-design/orca.md) and install separately if compatible | make register-orca ORCA_BIN=/absolute/path/to/orca-slicer-mcp |

Restart Codex after registration. Keep the relevant application and its add-on active for native editing. You may override the skill, for example “Use FreeCAD for this assembly” or “CadQuery only, no slicer.”

## Full GPU setup

Install Python 3.11 with venv and development headers, Git, a C++ build toolchain and CUDA toolkit 12.8. Check nvcc --version and nvidia-smi. Allow substantial disk and system RAM for diffusion offload. Review upstream packages before installing. Desktop setup uses third-party builds that have not been verified on this GPU.

```bash
make setup-gpu
make test-gpu
make run-gpu
```

Open http://127.0.0.1:47831 in the same desktop session. The launcher selects the RTX 5090 by UUID unless CUDA_VISIBLE_DEVICES is already set. The second GPU is left idle. For images only, make setup-image skips the text environment. For a missing text environment run make setup-text. Avoid concurrent CLI and studio inference.

* Text to 3D runs [FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) in a separate process, then TripoSR. Flux weights download on first use. If prompted, accept the model terms at Hugging Face and authenticate locally with .text/bin/huggingface-cli login. Image mode works independently.
* 2D reference saves a PNG for inspection. To reuse it download it and select it under Image to 3D. Single-view inference approximates hidden details.
* The UI downloads STL and shows a mesh report. Job history is in memory. Files persist under inputs/ and outputs/. No automatic toolpath validation.
* The optional Codex skill lives in [.agents/skills/u1-design](.agents/skills/u1-design/SKILL.md). Start Codex from this folder and ask “Use $u1-design to design an articulated owl with a fixed base.” It prompts for slicer use, installation guidance or files only. See [Orca setup](.agents/skills/u1-design/orca.md). The upstream MCP requires a compatible separate install for automation.

## GPU studio API and optional OpenAI job client

The following job examples use `make run-gpu`. For CPU requests use the assistant API above.

GET http://127.0.0.1:47831/openapi.json provides the OpenAPI 3.1 schema. Keep loopback private. The same-user UI embeds the session token. This does not protect against other users on the same machine. Do not expose or tunnel the server. In a second terminal enter the token printed by the studio.

```bash
read -rs U1_TOKEN
export U1_TOKEN
base=http://127.0.0.1:${U1_PORT:-47831}
curl -H "Authorization: Bearer $U1_TOKEN" -F image=@object.png "$base/upload"
# Use the returned filename for image mode. Text example below.
curl -H "Authorization: Bearer $U1_TOKEN" -H 'Content-Type: application/json' -d '{"mode":"text","prompt":"round owl figurine","longest_mm":80}' "$base/jobs"
# Replace ID with the returned id
curl "$base/jobs/ID"
curl -f "$base/jobs/ID/stl" -o owl.stl
```

POST /upload returns filename. POST /jobs returns id. GET /jobs/{id} gives queued, running, done or failed in state and available result links. Download kinds are png and stl. Inspect error on failure. To connect a tool-capable OpenAI model, set OPENAI_API_KEY and OPENAI_MODEL locally and run the following command with U1_TOKEN exported. The local adapter sends the prompt and tool schema to the [Responses API](https://developers.openai.com/api/docs/guides/function-calling), validates the returned arguments, submits one local job and prints its ID. It does not upload image bytes. API billing is separate from Codex. Skip this command for an entirely local workflow.

```bash
.venv/bin/python openai_job.py "Create a 90 mm long toy tugboat with a flat base"
```

## Assembly, infill and support material

```bash
.venv/bin/python joints.py model.stl ball 15 15 20 --out outputs/head
.venv/bin/python supports.py outputs/head/socket.stl
.venv/bin/python compare.py tests.csv 45
python3 inspect_gcode.py existing.gcode
```

Use ball, pivot or snap. Supply X Y Z in STL millimeters and a new output directory. The horizontal cut needs solid stock of radius 7 mm from Z−3 through Z+12. The ball adds 5 mm of separation and pivot adds 0.4 mm. Radial clearance defaults to 0.25 mm. Print a test coupon before use. Rotate and arrange parts independently. This is a manual seam, not semantic segmentation. Test insertion force, retention and motion. Do not rely on prototype joints for safety-critical use.

The UI recommends six axis-aligned orientations ranked by projected steep surface area times bed height with a contact filter. This ignores bridges, occlusion, support branching and actual filament paths. Inspect each viable variant in Orca. Compare passing slice totals in the UI. For physical tests use CSV columns profile,grams,newtons. Each profile identifies a full layout, orientation and settings. Include all material in grams. The argument 45 is an example minimum load with margin. Output tuples give worst mass, profile, weakest observed load and sample count in ascending mass order. Repeat tests under matched conditions.

The G-code inspector is read-only. It reports a hash, command counts and selected events with line numbers. Always review the original context and preview edits separately.


Local single-photo reconstruction for a Linux RTX 5090 desktop. Produces OBJ, STL and a JSON inspection report. No printer connection, slicing, paid API or cloud inference. Photos stay on the desktop. Setup and first use need internet for dependencies and weights.

## Model choice

[TripoSR weights on Hugging Face](https://huggingface.co/stabilityai/TripoSR/tree/main) · [Direct checkpoint](https://huggingface.co/stabilityai/TripoSR/resolve/main/model.ckpt) · [Upstream code and MIT license](https://github.com/VAST-AI-Research/TripoSR)

I chose TripoSR for an accessible geometry-first pipeline. Its code and weights are MIT licensed, it outputs a mesh directly and upstream reports about 6 GB VRAM with defaults. Setup downloads config.yaml and model.ckpt automatically. Background removal may download its own weights on first use.

The image pipeline reconstructs with TripoSR. [Microsoft TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) is not a selectable option here: a run needs gated DINOv3 and RMBG-2.0 weights that are not on this machine, and those downloads returned HTTP 403. `make setup-trellis` remains available if those helper models are obtained later.

## Desktop setup

Assumes Linux x86-64, current NVIDIA driver supporting CUDA 12.8, CUDA toolkit 12.8 with nvcc on PATH, compatible C++ compiler, Git, Python 3.11 with venv and development headers. Use the desktop terminal in this directory. The setup script creates a local virtual environment and builds upstream dependencies including torchmcubes for every local GPU architecture, so TripoSR can extract a mesh on the RTX 2070 as well as the RTX 5090. It tracks upstream at first clone and records that revision in .venv/triposr-revision.

```bash
nvidia-smi
nvcc --version
make setup-gpu
cp /path/to/your/photo.jpg inputs/object.jpg
.venv/bin/python pipeline.py object.jpg --mm 100 --resolution 256
```

Use a sharp three-quarter view with the whole subject visible against a plain contrasting background. Use a simple filename. The size sets the longest bounding-box axis, including any stray geometry. Try 128 for a quick check, 384 or 512 for a denser surface if memory permits. More samples cannot recover hidden details. For fitted parts use measured CAD instead.

## Optional Codex MCP

With Codex CLI on the desktop, run from the repo root after setup, then start a fresh Codex session.

```bash
make register-gpu
make mcp-list
```

Example request — “Use U1-Print-Studio to generate object.jpg at 100 mm along its longest axis. Report mesh warnings and give me the STL path.” The tool accepts only a filename in inputs/. If a long job times out, use the CLI command above.

## Verify locally

Open outputs/<job>/preview.stl in Snapmaker Orca with your U1 profile. STL is unitless, so import in millimeters. Check report.json for dimensions, multiple components, open edges and inconsistent winding. Inspect even a closed mesh for thin walls, self-intersections, floating parts and invented details. Orient it, slice and review layers before printing. STL carries no color. The original mesh is in 0/mesh.obj. Check run.log if inference fails.

Run `make test-gpu` to check STL export without running inference. GPU setup and inference still need validation on the desktop. Inputs, generated files, dependencies and weights are excluded from Git.

## Inspect a model

The built-in WebGL 2 viewer opens generated STLs automatically. Choose **Open local STL** to inspect a binary or ASCII STL up to 128 MiB without uploading it. Drag or use arrow keys to rotate, scroll or press +/− to zoom, and use Top, Reset, Edges or Full screen to inspect details. Dimensions are X × Y × Z assuming millimeters. Viewing leaves the file unchanged. A local preview replaces only the view. The generated download still points to the original job.

For articulated figures, inspect each joint half separately. The viewer displays one mesh at a time and does not simulate fit or motion. Run make test-ui for parser checks.

## Mark joint locations

Choose **+ Joint pin** and click or tap the visible STL surface. Dragging still orbits the camera. Choose ball and socket, hinge, pivot or fixed snap. For hinge and pivot select a model axis and rotation. Clockwise and counterclockwise are viewed from the positive axis toward the pin. The gold arc shows direction. Rotate the view if the arc is edge-on.

Select a numbered marker or use the list to move, reclassify or delete it. Markers remain visible through the mesh. Export JSON before starting another job, changing files or refreshing. The plan records model-space surface coordinates in millimeters and applicable axis and direction. Pins are design notes only. A surface point is distinct from an internal joint center. The connector generator needs a separate solid-stock check and does not consume these files or create directional hinges.

## From joint builds to G-code

In the pod, open **Agentic CAD → Joints → Build all joints**, then **Plates → Load joint build**. This replaces the list and arranges the latest build. Rebuild older projects to get individual bodies and loose hardware under the build folder’s `print-parts/` directory. A selected-object build contains only that object and its hardware. Check the fit report before slicing. **Load original parts** uses the latest project parts without joints. Local STL files can also be added. Reload after rebuilding and save downloads before changing projects.

Check the numbered footprints, adjust copies and up axes, and use **Arrange plates** after changes. Choose each plate and **Save plate STL**. Open each STL as one object in Snapmaker Orca, keep the relative placement, and select the U1, nozzle, material and process profiles. STL carries no filament assignments. Check bed placement after import, set supports and prime tower as needed, slice by layer, inspect the preview and export G-code. The planner does not generate printer commands.

For a folder containing only individual part STLs, run `make plates PARTS=path/to/print-parts` with Node.js and the CPU environment from `make setup`. It keeps Z up, uses the spacing defaults below and writes a new `plates-*/` subfolder with plate STLs and a `layout.json` map of filenames, positions, rotations and contact areas. Use the browser for orientation changes. Each input STL stays together, including any disconnected shells within it.

### Print validation and export

**Arrange plates** and `make plates` start near the U1 bed center (135, 135 mm) and work outward. If anchoring a part at the center would require another plate or spread the group out, the planner can center a compact group instead. It preserves the selected gap, edge margin and prime tower reservation. Shorter moves between parts can save time. Centering alone changes little for a group with the same spacing. Check the sliced time and travel preview in Orca, which determines the actual print order.

In either planner, assign a filament slot per input part. **Print optimized** compares six axes, prefers stable bases, avoids tension across layers along the supplied model axis, then minimizes projected support volume. This assumes consistent face normals. The host pipeline also saves six support projections per part in `pipeline.json`. Batches of at least 50,000 triangles can use the secondary reconstruction card when CUDA is unrestricted and the GPU environment is present. Smaller jobs and fallback analysis use CPU.

After arranging, select each plate and choose **Validate plate**. Review open solids, disconnected or floating shells, sampled wall thickness, overhangs, near-horizontal bridge candidates, bed and tower limits, and the 73 mm toolhead spacing screen. The 45° projection extends unsupported areas to the bed using 15% fill and 1.24 g/cm³. It can double-count supports and cannot distinguish all printable bridges. Verify actual nozzle clearances, brims, tool changes and layer paths in Orca.

**Save plate 3MF** keeps separate named objects, base materials and slot paint for multicolor layouts. White, black, yellow and red represent slots 1 to 4. Confirm physical colors and assignments in the slicer. STL inputs carry no original paint. The file contains geometry and material hints, without machine presets. `make plates` also creates a 3MF and a `.validation.json` report per plate with slot 1 as the default.

- `make repair STL=part.stl` removes duplicate and degenerate faces, fills small holes and fixes normals in a new `part.repaired.stl`. Inspect the reported defects and compare dimensions before using the copy. Existing copies are preserved.
- `make stress-part STL=part.stl FIXED=x- FORCE=0,0,-5 E_MPA=2000 POISSON=0.35 GRID=10` illustrates a coarse SciPy finite element comparison. Supply measured material properties and actual loads. Clamp one extreme face (x, y or z with a sign) and distribute the XYZ force in newtons across the opposite extreme. Compare grids from 6 to 14 cells along the longest side, the volume ratio, peak von Mises stress in MPa and displacement in mm. The solid isotropic tetrahedral model can miss thin features, layer weakness, infill and stress concentrations. Validate on matched coupons before relying on it.
- `make inspect-gcode GCODE=plate.gcode` reads plain text without sending commands. The Orca MCP also inspects new text slices. Check extrusion bounds, tool indices, positioning modes, pauses and warnings. Arcs, macros, offsets and containers require slicer review. Always preview the actual U1 profile and layers before printing.

### Check balance before slicing

Both browser planners and `make plates` check every placed copy. The plate selector counts warnings and orange footprints identify parts to review. The browser report and the CLI’s `layout.json` give contact area, estimated center of mass in plate coordinates, signed support margin and tipping angle. The CLI prints warnings and preserves the selected Z orientation. Warnings allow export for review in Orca.

**Best balance** compares the six axis-aligned orientations that fit the bed and tower reservation. It requires a flat contact and a positive tipping angle, favors poses without warnings, then prefers a greater tipping angle and larger contact area. **Keep Z** remains the default. Select **Arrange plates** after changing the orientation.

The static check assumes one rigid, closed solid of uniform density on a level bed. It integrates signed tetrahedron volumes to estimate the center of mass. Vertices within 0.01 mm of the bed define the support polygon, including the span between feet. Only triangles within that tolerance contribute to contact area. A nonpositive margin means gravity projects onto or past a support edge. The angle estimates the smallest tilt toward an edge that would tip the part without sliding. The planner flags point or line support, missing flat contact, contact below 1 mm² and angles below 5°. These thresholds are review prompts. Open, inconsistently wound or disconnected geometry can give unknown balance. Check the mesh or separate loose pieces.

This check evaluates the completed shape. It does not simulate layer growth, infill, motion, adhesion, supports or nozzle strikes. Use Orca’s layer preview to check those printing conditions. PyBullet joint checks still run separately during joint construction.

## Arrange a parts sheet

Add one STL per part in **Parts sheet**, set copies and select the up axis for each design. Keep Z preserves the supplied vertical orientation. Flat tries the six axis-aligned poses and picks the shortest fitting pose with a planar contact, breaking ties by contact area. Review the chosen orientation in 3D. Use a fixed axis for repeatability if layer strength or appearance matters.

Select **Arrange plates**. The planner limits the entire layout to a centered 248 × 248 mm square (84.4% of the U1 bed) with at least 11 mm edge margins. The default 73 mm gap rounds up the [U1 profile clearance radius](https://github.com/OrcaSlicer/OrcaSlicer/blob/v2.5.4/resources/profiles/Snapmaker/machine/fdm_U1.json). This is a conservative spacing reference. Check the actual toolhead, supports and travel in the slicer. A yellow 70 mm square reserves the rear-right corner for a prime tower with an additional 8 mm model buffer. Change the square to fit the sliced tower and brim, or use zero for jobs without a tower. Place the actual tower in Orca. When two plates cannot fit the parts with these clearances the planner adds plates. A single oversized part needs reorientation or a design split.

For the local Roxy project, `make roxy-plates` regenerates two alternative sets under `outputs/roxy` from the oriented overview STL, facet ranges and supplied kit scripts. Choose **Wide** for 73 mm spacing. **Two** provides two by-layer prints with reduced 28 mm spacing. Use only one set. Verify the four filament assignments and toolpaths after import. The generic STL sheet planner has no color information.

Numbered boxes correspond to file numbers. The planner uses the [U1 nominal build volume](https://www.snapmaker.com/en/snapmaker-u1/specs) and rectangular footprints, trying multiple orderings and quarter turns. It favors fewer plates, then more parts on the first. This heuristic does not guarantee optimal nesting. Limits are 300 instances per layout and 2.6 million triangles per exported plate.

Save each plate separately. Each STL holds unconnected shells with spacing preserved, without a frame or connecting sprues. Open as one assembly in Snapmaker Orca, avoid auto-arranging, and verify actual available area, first layers, supports, brims, purge space and nozzle clearance. Print by layer. Check any in-plane rotations against surface finish requirements. A full plate can amplify first-layer failures, so validate critical fits before printing batches. Run make test-ui for packing and STL checks.

## Local Blender modeling

For a Blender script without the desktop app, run `make setup` and then explicitly opt in with `make setup-blender`. This installs Blender 4.5's Python module and its dependencies under `vendor/roxy-blender`. The download is several hundred megabytes. The CAD environment stays separate. This workflow does not register an MCP server.

Run a trusted local script with `make blender-script SCRIPT=path/to/file.py`. Scripts can create geometry, evaluate modifiers and save native Blender scenes. Only run scripts you trust, since they execute as your local user. Projects under `outputs/` stay local and are excluded from Git.
