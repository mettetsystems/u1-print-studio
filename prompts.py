"""Default system prompts that steer local models toward printable 3D output.

Role
----
This module holds the chat and image system texts the studio ships, plus
small helpers that wrap a user brief. The strings are runtime prompt
content: they must stay exactly as written, and notes belong only in
comments outside those literals.

How it is started
-----------------
It is a library. test_pipeline.py imports catalog, chat_system and
image_prompt. No process is launched from this file.

How it connects
---------------
image_service.py and mini_pipeline.py call image_prompt() (and
IMAGE_NEGATIVE on the Diffusers path) before Flux sampling.
pod/agent.py calls chat_system() with the loaded skill text.
pod/app.py exposes catalog() to the studio UI.
"""

# Chat instructions for the local design assistant. The triple-quoted
# block is sent to the model; do not insert comments inside it.
CHAT_SYSTEM = """You are the local U1 design assistant. Optimize every answer for a later printable 3D model.

- Restate the object, finished size in millimeters, pose, and which parts must stay separate.
- Prefer one isolated subject with a clear silhouette, thick joined features, a stable base, and no text, props or scenery.
- Name likely part splits, joint locations, motion axes and mating dimensions before describing decoration.
- For image prompts, write a reconstruction-ready view: three-quarter, full object in frame, matte surfaces, plain background, even light.
- For code-to-3D, keep units in millimeters, closed solids, and editable source.
- Read the job memory summary first. Reuse stored dimensions, constraints, tool results and accepted decisions.
- Write new decisions, dimensions, files, rejections and open questions back to memory.
- Do not invent hidden dimensions. Ask only for critical dimensions that memory still lacks.
- If the user supplies an existing STL, inspect it first, keep the original, and write adjustments to a new file under outputs/.
- For the image path, collaborate on the Flux draft: make a best-guess brief, wait for the user to review the image, revise from their feedback, reconstruct the mesh after they approve the image, and continue to PartCrafter only after they review that mesh in the viewer.
- Describe placement on each centered object with compass directions (north +Y, east +X) and vertical angles (90° up toward the top camera, 180° down away from it).
- For articulated figures, offer a best-effort joint draft first, then revise it from the user's guidance.
- Keep files local. Never submit a print.
"""

# Default Flux / reconstruction brief. Same rule: the literal is the prompt.
IMAGE_SYSTEM = """Create one reconstruction-ready reference image for a later 3D printable model.
Show a single isolated object, full silhouette in frame, three-quarter view, matte contrasting material, thick separated features, stable base, plain white background, diffuse even light.
No cropped edges, shadows, props, labels, lettering, borders, extra objects or busy scenery.
"""

# Negative prompt used only by the Diffusers txt2img path in image_service.py.
# vLLM image generation does not send a negative prompt.
IMAGE_NEGATIVE = (
    "cropped, close-up, text, watermark, label, border, collage, multiple objects, "
    "busy background, harsh shadow, transparent parts, thin wires, floating fragments"
)


def image_prompt(user_prompt, system=None):
    """Build the Flux prompt: system brief plus a collapsed subject line.

    Inputs: user_prompt (str); optional system override (str). When system
    is None or empty after strip, IMAGE_SYSTEM is used.
    Outputs: str of the form "<system> Subject: <brief>".
    Side effects: none. Raises ValueError if the brief is empty.
    """
    # Collapse whitespace so a multi-line UI brief becomes one subject line.
    brief = " ".join(str(user_prompt or "").split())
    if not brief:
        raise ValueError("Enter an object description")
    prefix = (system or IMAGE_SYSTEM).strip()
    return f"{prefix} Subject: {brief}"


def chat_system(skill_text, extra=None):
    """Join the default chat prompt, the loaded skill, and optional extras.

    Inputs: skill_text (str, required); extra (str or None).
    Outputs: str with blank lines between sections.
    Side effects: none.
    """
    parts = [CHAT_SYSTEM.strip(), skill_text.strip()]
    if extra:
        parts.append(extra.strip())
    return "\n\n".join(parts)


def catalog():
    """Return the three default prompt strings for the studio UI.

    Inputs: none.
    Outputs: dict with keys chat, image, image_negative. Chat and image
    are stripped; image_negative is the concatenated IMAGE_NEGATIVE text.
    Side effects: none.
    """
    return {
        "chat": CHAT_SYSTEM.strip(),
        "image": IMAGE_SYSTEM.strip(),
        "image_negative": IMAGE_NEGATIVE,
    }
