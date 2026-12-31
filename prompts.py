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
- For image prompts, write a reconstruction-ready view: one centered subject, three-quarter, full object in frame, matte surfaces, plain neutral background, soft even light, no hard shadows, rim light or colored gels.
- If the subject is a human, humanoid, anthropomorphic character or human-shaped figure, the Flux image must show a T-pose from the front or only a slight three-quarter view: standing upright, both arms extended straight out to the sides at shoulder height, legs straight and slightly apart, full body in frame. Keep weapons, capes, wings, shields, packs and other accessories away from the body with visible gaps.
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
Show a single centered subject, the full object in frame with no cropped parts, three-quarter view, matte contrasting material, thick separated features, and a stable base.
If the subject is a human, humanoid, anthropomorphic character or human-shaped figure, generate it in a T-pose from the front or only a slight three-quarter view: standing upright, both arms extended straight out to the sides at shoulder height, legs straight and slightly apart, full body visible. Keep weapons, capes, wings, shields, packs and other accessories away from the body with visible gaps. Do not use an action pose, A-pose, sitting pose or arms at the sides.
Use a plain neutral background and soft even studio lighting with readable form shading.
No hard shadows, rim light, colored gels, dramatic lighting, text, labels, borders, collage, extra objects or busy scenery.
"""

# Img2img redraft prefix. Keeps the silhouette, viewpoint and lighting TripoSR
# already saw, and applies only the requested revision.
IMAGE_REDRAFT = """Revise the selected reference image for a later 3D printable model.
Keep the same subject identity, silhouette, viewpoint, framing, plain neutral background, and soft even lighting unless the revision asks to change them.
If the subject is a human, humanoid, anthropomorphic character or human-shaped figure, keep it in a T-pose from the front or only a slight three-quarter view, with both arms extended straight out to the sides at shoulder height and accessories kept away from the body.
Apply only the requested change. Keep the full object in frame with no cropped parts.
No hard shadows, rim light, colored gels, text, collage, or extra objects.
"""

REDRAFT_KEEP = (
    "Keep the same identity, silhouette, viewpoint, framing, plain neutral background "
    "and soft even lighting unless the revision asks to change them."
)

# Negative prompt used only by the Diffusers txt2img path in image_service.py.
# vLLM image generation does not send a negative prompt.
IMAGE_NEGATIVE = (
    "cropped, close-up, text, watermark, label, border, collage, multiple objects, "
    "busy background, harsh shadow, rim light, colored gel, dramatic lighting, "
    "transparent parts, thin wires, floating fragments, action pose, A-pose, "
    "arms at sides, sitting pose, crouching, accessories overlapping the body, "
    "weapon across the chest, cape wrapped around the torso"
)

# Extra T-pose clause appended when the subject brief looks humanoid.
HUMANOID_TPOSE = (
    "The humanoid figure must be in a T-pose from the front or only a slight "
    "three-quarter view: standing upright, both arms extended straight out to "
    "the sides at shoulder height, legs straight and slightly apart, full body "
    "in frame. Keep weapons, capes, wings, shields, packs and other accessories "
    "away from the body with visible gaps."
)

# Whole-word cues that a Flux brief is a humanoid figure rather than a prop
# or animal. "figurine" alone is not enough, so an owl figurine stays posed
# as a bird.
HUMANOID_MARKERS = (
    "humanoid", "humanoids", "human", "humans", "anthropomorphic",
    "action figure", "action figures", "human-shaped", "person", "people",
    "man", "woman", "boy", "girl", "knight", "soldier", "warrior",
    "superhero", "android", "cyborg", "mecha", "robot figure",
)


def looks_humanoid(text):
    """True when a Flux brief names a human, humanoid or human-shaped figure.

    Inputs: subject text.
    Outputs: bool.
    Side effects: none.
    """
    lowered = " ".join(str(text or "").lower().split())
    if not lowered:
        return False
    padded = f" {lowered} "
    for marker in HUMANOID_MARKERS:
        if f" {marker} " in padded or lowered.startswith(marker + " ") or lowered.endswith(" " + marker) or lowered == marker:
            return True
        if " " in marker and marker in lowered:
            return True
    return False


def image_prompt(user_prompt, system=None, redraft=False):
    """Build the Flux prompt: system brief plus a collapsed subject line.

    Inputs: user_prompt (str); optional system override (str); redraft True
    selects IMAGE_REDRAFT when system is empty, and appends REDRAFT_KEEP
    to a custom style prefix. When system is None or empty after strip,
    IMAGE_SYSTEM is used for a new draft. Humanoid briefs also receive
    the T-pose clause.
    Outputs: str of the form "<system> Subject: <brief>".
    Side effects: none. Raises ValueError if the brief is empty.
    """
    # Collapse whitespace so a multi-line UI brief becomes one subject line.
    brief = " ".join(str(user_prompt or "").split())
    if not brief:
        raise ValueError("Enter an object description")
    custom = (system or "").strip()
    if custom:
        prefix = custom
        if redraft and REDRAFT_KEEP not in prefix:
            prefix = f"{prefix} {REDRAFT_KEEP}"
    else:
        prefix = (IMAGE_REDRAFT if redraft else IMAGE_SYSTEM).strip()
    if looks_humanoid(brief) and HUMANOID_TPOSE.lower() not in brief.lower():
        brief = f"{brief}. {HUMANOID_TPOSE}"
        if HUMANOID_TPOSE.lower() not in prefix.lower():
            prefix = f"{prefix} {HUMANOID_TPOSE}"
    return f"{prefix} Subject: {brief}"


def image_redraft_prompt(user_prompt, system=None):
    """Build the img2img Flux prompt that keeps silhouette and lighting.

    Inputs: user_prompt (str); optional system override (str).
    Outputs: image_prompt(..., redraft=True).
    Side effects: none.
    """
    return image_prompt(user_prompt, system, redraft=True)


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
    The image string is the built-in Flux prefix shown in the studio.
    Side effects: none.
    """
    return {
        "chat": CHAT_SYSTEM.strip(),
        "image": IMAGE_SYSTEM.strip(),
        "image_negative": IMAGE_NEGATIVE,
    }
