# Installation and operations

[Back to the quick start](../README.md#start-the-studio) · [Image profiles](#image-profiles-and-generation-settings) · [Logs](#service-status-and-logs) · [Recovery](#recover-an-interrupted-job) · [Tests](#verify-the-installation)

## GPU prerequisites and models

Use the [CPU desktop](desktop.md) for CAD, STL inspection and plate planning without CUDA. For local generation, prepare a Linux x86-64 host with an NVIDIA driver compatible with CUDA 12.8, CUDA toolkit 12.8, Python 3.11 with venv and development headers, Git and a compatible C++ toolchain. Allow space for model weights and system RAM for offloading.

Run these checks from the project root before downloading models.

```bash
nvidia-smi
nvcc --version
make check-vendors
```

The pod installer offers GPU components when the host meets its memory checks. Run `make install` interactively to choose them. `U1_INSTALL_GPU=0 make install` skips the GPU questions. `U1_INSTALL_YES=1 make install` accepts defaults, including eligible GPU downloads. Review the defaults before using unattended mode.

Use individual targets to add or repair a component. The installer keeps GPU environments and model weights on the host.

| Command | What it prepares |
|---|---|
| `make setup-python` | Project-local Python 3.11 if a suitable interpreter is missing |
| `make setup-text` | Flux and Diffusers in `.text/`, including Klein support |
| `make setup-image` | [TripoSR](https://github.com/VAST-AI-Research/TripoSR) in `.venv/` and its [checkpoint](https://huggingface.co/stabilityai/TripoSR/tree/main) |
| `make setup-partcrafter` | PartCrafter and its weights for splitting meshes |
| `make setup-vllm` | Local vLLM and vLLM-Omni runtime |
| `make setup-trellis` | Optional [TRELLIS.2](https://huggingface.co/microsoft/TRELLIS.2-4B) environment requiring access to helper weights. The current reconstruction picker offers TripoSR only. |

For local chat, the normal launcher checks for an RTX 5090 with at least 24,000 MB of VRAM and `Qwen3-32B-Q4_K_M.gguf`. Use `U1_QWEN_GGUF` to point to an existing model file and `U1_QWEN_TOKENIZER` for a local tokenizer. Developer mode uses Qwen2.5-7B-Instruct and defaults Auto drafts to 512 pixels. Check `make check-vendors` for missing assets.

If local startup fails, the launcher checks saved provider settings or asks for an API key. It can use `U1_FRONTIER_API_KEY`, `U1_FRONTIER_URL` and `U1_FRONTIER_MODEL`. Credentials entered at the prompt are stored in the Git-ignored `.u1-frontier.json`. Keep this file private. For disconnected use, stage dependencies and weights in advance and check the selected model under **Service status**.

## Manage the pod

| Task | Command |
|---|---|
| Verify and extract Snapmaker Orca | `make setup-orca` |
| Install the image and generate the pod manifest | `make install` |
| Start the installed pod | `make pod` |
| Start with smaller developer models | `make pod-dev` |
| Discover local OpenAI-compatible endpoints | `make discover` |
| Check host assets or pod inputs without restarting | `make check-vendors` or `make check-pod-assets` |
| Add the staged Orca mount to an older manifest | `make pod-mounts` followed by `make check-pod-assets` |
| Stop the pod, Qwen, Flux, pipeline and GPU coordinator | `make pod-stop` |
| Export the container image to `u1-design-local-offline.tar` | `make pod-save` |

After updating the studio, wait until active work finishes before rebuilding.

```bash
make pod-build
make pod
make status
```

`make pod-build` checks the Orca staging directory and configured mounts, stops the services and builds `localhost/u1-design-local:offline`. The build checks Blender, FreeCAD, llama-server and the tools inside the image. The pod mounts the host's `vendor/orca/` at `/opt/orca`. For a required set of host assets, use `make setup U1_REQUIRED_ASSETS=blender,freecad,orca` or pass the same variable to `make pod-build`.

The exported image excludes the host's project data, runtimes and model weights. Transfer those separately for another machine. The [offline skill ZIP](../offline/u1-design-offline.zip) contains instructions only.

## Image profiles and generation settings

Open **Image → 3D → Parts → Describe → Image profile**. The selected profile persists with the project. To stage a named profile, run `make setup-text`, then its download command and `make check-vendors`. Fast and Balanced share weights. Authenticate with Hugging Face on the host for gated models.

| Profile | Model | Resolution | Weight setup |
|---|---|---|---|
| Auto | Host default, normally [FLUX.1 Schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) | Host settings | Existing host configuration |
| Fast | [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | 512 × 512 | `make setup-profile PROFILE=fast` |
| Balanced | Klein 4B | 1024 × 1024 | `make setup-profile PROFILE=balanced` |
| Quality | [FLUX.2 Klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) | 1024 × 1024 | `make setup-profile PROFILE=quality` |
| Legacy | Schnell | 1024 × 1024 | `make setup-profile PROFILE=legacy` |

Check the model terms before use, especially the non-commercial restriction shown for Quality. Named profiles use local Diffusers weights, override the shared resolution and report missing weights. Auto uses the host backend and size settings. Set `U1_IMAGE_MODEL` before startup to change its model.

- **Reference images.** Klein accepts a source directly. Schnell uses image-to-image sampling with denoise, which defaults to 0.40. Higher denoise allows more change. See [how the studio chooses the source](../README.md#which-image-will-flux-use).
- **Style adapters.** Place a `.safetensors` file in `inputs/loras/` or upload it under **Style (LoRA)**. Choose the adapter, strength and optional trigger. Include `schnell`, `klein4b` or `klein9b` in the filename to identify the compatible model.
- **Shared settings.** The header's **⚙ Settings** controls chat, Flux, TripoSR, PartCrafter and joint clearance across projects. Export the current JSON before applying a Draft, Balanced or Quality preset. Presets replace the shared settings in `data/u1-settings.json`. Runs read the values at startup. See [gen_settings.py](../gen_settings.py) for limits.
- **Performance.** Compare drafts at the same seed, prompt and steps. Separate the first load from warm runs. **Service status → Last draft** shows preparation time, generation time including PNG save, and peak PyTorch GPU memory when available. External vLLM runs may lack VRAM readings. The generation's `pipeline.json` records `stages.image.samples`.

The image service can release a model between drafts or reject a draft when memory is low. The GPU coordinator hands the primary device between chat, image generation and reconstruction tasks. On a 5090 and 2070 setup, lower-detail TripoSR jobs can use the secondary card. Reduce detail to 128 or 256 for a quick check. Review 384 or 512 results at the same dimensions.

## Service status and logs

**Check now** refreshes the dashboard without repeating the job. A failed progress poll means the current state is unknown. A failed job displays a stage and error. Check the last successful reading before retrying.

| Service | Default port | Host log or check |
|---|---|---|
| CPU or GPU desktop | 47831 | Terminal running the server |
| Project studio | 47832 | **Service status**, `make discover` |
| Pipeline | 47833 | `/tmp/u1-pipeline.log` and `data/pipeline.log` |
| Image generation | 47834 | `/tmp/u1-image.log` |
| GPU coordinator | 47835 | `/tmp/u1-gpu-coord.log` |

`make pod` starts the host services. For individual service debugging, use `make gpu-coord`, `make image` or `make pipeline` in separate terminals when the corresponding service is stopped. Avoid running duplicate services on the same ports.

The desktop checks every 30 seconds. The pod checks services every five seconds and progress every second during work or every five seconds while idle. Hidden tabs pause polling. Failures back off to 30 seconds. Discovery caches model probes for 60 seconds and the tool inventory for five minutes.

## Project files and backups

| Location | Contents |
|---|---|
| `inputs/` | Uploaded originals, project reference copies in `references/` and style adapters in `loras/` |
| `outputs/<project>/` | Numbered generations, built parts, exports and character kits |
| `data/artifacts/<project-id>/` | Project state, briefs, conversation and feedback |
| `data/u1-memory.sqlite` and `data/u1-graph.sqlite` | Project memory and graph checkpoints |
| `data/u1-pipeline-jobs.sqlite3` | Pipeline stages, reviews and job state |
| `data/u1-settings.json` | Shared settings |

Back up `inputs/`, `outputs/` and `data/` together while the services are stopped. Include SQLite WAL files if present. The pipeline migrates the old `data/u1-pipeline-jobs.json` once and retains the original. Invalid JSON stops migration. Repair a copy before retrying. The stage log rotates with three backups.

## Recover an interrupted job

1. Check **Service status**, `make status` and the stage log. Confirm the previous job is no longer running.
2. Resolve the reported error, such as missing weights or insufficient memory. On restart, unfinished actions are marked failed. Completed stages and pending reviews survive.
3. Use the pipeline job ID, which differs from the project ID. Send a `POST` with an empty JSON object to `/api/pipeline/{id}/retry` on the pod, or to `/jobs/{id}/retry` on the pipeline service. Retry repeats the failed or cancelled action. A one-shot filename job can repeat both stages.

For cancellation use the corresponding `/cancel` endpoint. An in-flight image request may take time to stop. Check the final state before resubmitting.

Default timeouts in seconds are `U1_IMAGE_TIMEOUT=1200`, `U1_RECON_TIMEOUT=600`, `U1_PARTS_TIMEOUT=1800`, `U1_CAD_TIMEOUT=300` and `U1_GPU_LOCK_TIMEOUT=120`.

### Optional worker reuse

The default isolates stages in separate processes. To compare repeated jobs, start with `U1_WARM_WORKERS=1 make pod` and use `make benchmark`. Compatible TripoSR and PartCrafter workers cache model factories and move weights back to CPU between jobs. They retire on error or at the configured thresholds for idle time (`U1_WORKER_IDLE=120` seconds), free RAM (`U1_WORKER_FREE_MB=12000`) and process memory (`U1_WORKER_RSS_MB=16000`). Disable reuse if a vendor CLI changes.

## Verify the installation

Start with `make setup` and install Node.js for the browser tests. These checks do not send printer commands.

| Command | Coverage |
|---|---|
| `make doctor` | CPU dependencies and optional GPU assets |
| `make test` | Local suite including viewer, planner, CAD, pod, offline skill, pipeline, recovery and stress tests |
| `make test-ui`, `make test-cad`, `make test-pod` | Focused browser helpers, CAD exports or project workflows |
| `make test-fit` | Joint placement, clearance, motion and revisions |
| `make test-mcp` | CAD exports and assistant tools with a simulated provider |
| `make test-freecad`, `make test-orca` | Installed FreeCAD and Orca integrations |
| `make test-gpu`, `make test-pipeline` | GPU environment or pipeline checks without model inference |
| `make test-recovery`, `make test-stress` | Recovery, cancellation, GPU handoff and concurrent requests |
| `make benchmark` | Synthetic database operations and recorded stage timings |
| `make benchmark-viewer` | CPU picking and transforms for 150k, 500k and 825k triangles. Browser frame rate also depends on WebGL hardware. |
