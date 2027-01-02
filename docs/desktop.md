# Desktop studio and optional integrations

[Back to the quick start](../README.md) · [CPU assistant](#configure-the-cpu-assistant) · [GPU desktop](#gpu-desktop) · [API examples](#desktop-api) · [Local applications](#local-applications) · [Codex](#codex-and-the-design-skill)

Run commands from the repository root. Both desktop modes default to [127.0.0.1:47831](http://127.0.0.1:47831). Use one at a time or change the desktop port, for example `make run U1_PORT=47836`. Set the same `U1_PORT` in any terminal running a client. The project pod uses port 47832.

## Inspect and mark an STL

After `make setup`, run `make run`. The viewer and planner work without a model or API key.

1. Choose **Open local STL** for a binary or ASCII STL up to 128 MiB. This opens the file in your browser without uploading it. The viewer assumes millimeters.
2. Drag or use arrow keys to rotate. Scroll or press +/− to zoom. Use **Top**, **Reset**, **Edges** or **Full screen** to inspect the mesh. A local preview leaves the original generated download intact.
3. Choose **+ Joint pin** and click a visible surface. Select ball and socket, hinge, pivot or fixed snap. For hinges and pivots, set an axis and direction. Clockwise is viewed from the positive axis toward the pin. Rotate the view if the arc is edge-on.
4. Select a marker to move, reclassify or delete it. Export JSON before changing models or refreshing. It records surface locations and directions. The desktop pins are annotations. Use [pod joint drafts](figures-and-printing.md) to place internal pivots, cut sockets and test motion.

### Reference photos

In **Reference photos**, upload JPEG or PNG images up to 16 MB and 24 megapixels each. Assign views, copy the instructions and paste them into a Codex session opened in this repository. On the GPU desktop, **Use for Image to 3D** selects a single photo directly for reconstruction.

The server stores orientation-corrected PNGs under `inputs/`. Refreshing clears the gallery and view labels. Excluding an image leaves the saved file on disk. Uploads stay local until you share them with an external client or provider.

For a project reference that guides Flux drafts, use [Describe in the pod](../README.md#turn-an-image-into-a-model). It has its own file formats and size limit.

## Configure the CPU assistant

The **CAD assistant** needs a tool-capable API. It runs independently of editor logins. Set credentials in Bash before starting the CPU server. This example uses OpenAI.

```bash
read -rs -p 'OpenAI API key ' OPENAI_API_KEY
echo
export OPENAI_API_KEY
export OPENAI_MODEL=gpt-4.1
make run
```

For another provider, set `U1_AI_URL` to a trusted OpenAI-compatible base ending in `/v1` or a complete `/chat/completions` or `/responses` URL. Set `U1_AI_MODEL` and the provider's `U1_AI_KEY`. Loopback HTTP can omit a key. Remote endpoints require HTTPS and a key. `OPENAI_BASE_URL` works with `OPENAI_API_KEY`. A custom `U1_AI_URL` uses its own key.

Try “Make a spacer 24 mm across and 4 mm high with a 6 mm bore. Export STL and STEP.” Check the dimensions in the preview. Sessions expire after an hour of inactivity. Files stay in `outputs/`.

The configured provider can receive prompts, tool definitions and results, including paths and logs. Hosted requests can incur charges. Review the arguments shown for tools requiring approval. Scripts run with your account's file and network access. Declining a tool closes the conversation.

## GPU desktop

Check the [GPU prerequisites](operations.md#gpu-prerequisites-and-models) before setting up the GPU desktop.

```bash
make setup-gpu
make test-gpu
make run-gpu
```

The desktop launcher selects an RTX 5090 by UUID unless `CUDA_VISIBLE_DEVICES` is set. Setup installs TripoSR, Flux and CadQuery in separate environments. `make setup-image` prepares reconstruction alone. `make setup-text` prepares the text-to-image environment. First use may download additional model weights. `make test-gpu` checks exports without inference.

| Mode | Result |
|---|---|
| **Text to 3D** | Flux creates a reference and TripoSR reconstructs a mesh. |
| **Image to 3D** | TripoSR reconstructs one uploaded photo. |
| **2D reference** | Flux saves a PNG for review. Download it to reuse in Image to 3D. |

Use a clear three-quarter view on a plain background. Single-view reconstruction estimates hidden surfaces. For fitted mechanical interfaces, supply measurements and use CAD. Job history is in memory. Inputs and outputs persist on disk.

### Reconstruct a photo from the terminal

With the GPU environment installed, replace the example path with a real photo. Avoid simultaneous browser and terminal inference.

```bash
cp /path/to/your/photo.jpg inputs/object.jpg
.venv/bin/python pipeline.py object.jpg --mm 100 --resolution 256
```

The longest bounding-box axis includes stray geometry. Try resolution 128 for a quick check, 256 for an initial mesh or 384–512 for more samples if memory permits.

Inspect `outputs/<job>/preview.stl` and `report.json` for dimensions, disconnected components, open edges and inconsistent winding. Check thin walls and details from several angles. The original mesh is in `0/mesh.obj`. Review `run.log` if inference fails.

### Manual seams and physical comparisons

The GPU desktop environment also includes standalone utilities. Use an existing STL and a fresh output folder.

```bash
.venv/bin/python joints.py model.stl ball 15 15 20 --out outputs/head
.venv/bin/python supports.py outputs/head/socket.stl
.venv/bin/python compare.py tests.csv 45
```

- `joints.py` cuts a horizontal seam at X, Y, Z in millimeters. Choose `ball`, `pivot` or `snap`. Allow solid stock of radius 7 mm from Z−3 through Z+12. The ball adds 5 mm of separation and the pivot adds 0.4 mm. Default radial clearance is 0.25 mm. Check insertion, retention and motion on a coupon.
- `supports.py` compares six axis-aligned orientations. Its projected area estimate omits bridges, occlusion, branching and actual toolpaths. Verify supports in Orca.
- `compare.py` reads CSV columns `profile,grams,newtons`. Identify each complete layout and process with one profile name. Include all material and repeat tests under matched conditions. The example threshold is 45 N. Passing groups are ordered by worst mass and include the profile, weakest observation and sample count.

## Desktop API

The desktop serves [its OpenAPI schema](http://127.0.0.1:47831/openapi.json). Keep the server on loopback. The local page embeds a token, so it cannot isolate users on a shared machine. Avoid exposing or tunneling the service.

With `make run-gpu` active, open another terminal and enter the **local session token** printed by the server. This example submits a text job.

```bash
read -rs -p 'Local session token ' U1_TOKEN
echo
export U1_TOKEN
base="http://127.0.0.1:${U1_PORT:-47831}"
curl -fsS -H "Authorization: Bearer $U1_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"mode":"text","prompt":"round owl figurine","longest_mm":80}' \
  "$base/jobs"
```

Copy the returned `id`. Check the state until it reaches `done`. If it reaches `failed`, inspect `error` before retrying.

```bash
read -r -p 'Job ID ' job
curl -fsS "$base/jobs/$job"
```

Once the mesh is ready, download it with `curl -fsS "$base/jobs/$job/stl" -o owl.stl`. For a generated reference, use the `/png` result link.

For a photo job, upload a local file with `curl -fsS -H "Authorization: Bearer $U1_TOKEN" -F image=@object.png "$base/upload"`. Use the returned `filename` in the job JSON with `"mode":"image"`.

The CPU desktop instead accepts authenticated `POST /ai/status` and `POST /ai/turn`. Send `prompt` and an optional prior `session`. For a pending tool decision, return the `session`, `review` token and boolean `allow`. Provider credentials remain on the server.

### Optional OpenAI job client

With `U1_TOKEN`, `OPENAI_API_KEY` and `OPENAI_MODEL` exported, run `.venv/bin/python openai_job.py "Create a 90 mm toy tugboat with a flat base"`. The adapter sends the prompt and tool schema to the [Responses API](https://developers.openai.com/api/docs/guides/function-calling), validates the arguments, submits one local job and prints the result. It sends no image bytes. API charges are separate from Codex.

## Local applications

**Local MCP tools** lists the CPU assistant's Model Context Protocol servers. A listed server may still need its application installed. Ask the assistant to check application status. The built-in connections use standard input and output and require no global Codex registration.

### FreeCAD

Run `make setup-freecad` on Linux x86-64 to verify and extract the FreeCAD 26.3 console under `vendor/freecad/`. Skip this download if FreeCADCmd is already available on PATH. Run `make test-freecad` after `make setup`.

The test creates an editable spacer, checks the STL, reopens the native file for STEP export, verifies dimensions and volume, then imports the STL as a mesh document. Results go to `outputs/freecad-test-*/`. The server offers `freecad_status`, `run_script`, `import_stl` and `export_step`. STEP export requires a solid.

### Blender

Use a local `blender` executable or run `make setup-blender` after `make setup` for the isolated Blender 4.5 Python module under `vendor/roxy-blender/`. The download is several hundred megabytes. Run a trusted local script with `make blender-script SCRIPT=path/to/file.py`.

For a running desktop add-on, set `U1_BLENDER_MCP` or `U1_FREECAD_MCP` to its trusted stdio command and arguments before `make run`. The studio parses the command without a shell.

### Snapmaker Orca

Run `make setup-orca` to verify and extract Snapmaker Orca 2.4.3 under `vendor/orca/`. The pod requires this staged copy. The CPU desktop can also use a native slicer selected through `ORCA_BIN=/absolute/path/to/orca-slicer` or the installed `com.orcaslicer.OrcaSlicer` Flatpak. The Flatpak runs without networking and cannot serve as the pod mount.

Run `make test-orca` after `make setup` with Node.js installed. It creates a spacer, checks geometry, ranks orientations, packs two copies and slices STL and 3MF exports. For real jobs, supply a configured 3MF or export compatible machine, process and filament JSON profiles to `inputs/`. Pass machine and process paths in `settings` and filament paths in `filaments` to `slice_model`. Verify the preview and selected U1 profile in Orca.

## Codex and the design skill

Start Codex in this repository. The [u1-design skill](../.agents/skills/u1-design/SKILL.md) can create measured CAD models and use available applications. For image-to-code, attach a drawing to a vision-capable session and supply measurements. A hosted session can send the attachment to the provider.

> Use $u1-design HUMANOID to make a pilot from these two photos. Keep the flight suit and boots sculpted into the figure. Files only.

The [humanoid guide](../.agents/skills/u1-design/humanoid.md) defaults to a 7-inch display unless you specify a different size. Request a 100 mm articulated figure for the detailed layout. Fixed statues and busts can stay unarticulated. The standalone GPU generator follows its own controls.

For an offline host, extract [the skill ZIP](../offline/u1-design-offline.zip) and load the skill folder or paste the standalone instructions into your model. After editing the shared guide or the offline skill's unmarked content, run `make offline-skill`. Verify the text, archive and checksums with `make test-skill`.

### Optional global registration

Run `make mcp-list` first. Register only the tools you want, then restart Codex. To test the local connection without changing the global configuration, run `make test-mcp`.

| Tool | Preparation | Registration |
|---|---|---|
| CadQuery | `make setup`. The spacer and loose-pin hinge tools write STEP, STL and `design.json`. Check hinge retention and travel separately. | `make register-cad` |
| GPU photo reconstruction | `make setup-gpu`. Supply a filename under `inputs/`. | `make register-gpu` |
| Bundled headless FreeCAD | Verify the console with `make test-freecad`. | `make register-freecad-local` |
| [FreeCAD desktop add-on](https://github.com/neka-nat/freecad-mcp) | Install uv and FreeCAD, copy `addon/FreeCADMCP` into the add-on folder, restart and start RPC in the MCP workbench. | `make register-freecad` |
| [Blender add-on](https://github.com/ahujasid/mcp-for-blender) | Install uv and Blender, run `uvx mcp-for-blender install-addon` and enable the connection. | `make register-blender` |
| [External Orca MCP](https://github.com/dmikushin/orca-slicer-mcp) | Review the [Orca guide](../.agents/skills/u1-design/orca.md). This target takes the **MCP server executable**, distinct from the slicer binary. | `make register-orca ORCA_BIN=/absolute/path/to/orca-slicer-mcp` |
