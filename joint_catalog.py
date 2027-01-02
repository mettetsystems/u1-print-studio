"""Joint catalog, shared orientation language and articulation drafting for Agentic CAD.

Pure Python so the pod, the MCP tools and the tests can all import it.
"""
# Role: names, aliases, orientation, family classification, body templates,
# the joint plan dict, and plain-language guidance. joint_build.py turns
# catalog ids into Manifold solids. joint_assembly.py fits those solids
# between PartCrafter parts. pod/joint_plan.py persists the plan and calls
# the helpers here. No manifold3d dependency.
#
# Joint plan dict produced by draft_plan and later mutated by attach_parts,
# apply_edit, apply_guidance and pins:
#   family: humanoid | mechanical | animorphic
#   body_plan: biped, quadruped, bird, theropod, serpent, walker, vehicle, arm
#   traits: subset of wings, tail, jaw, ears, armored
#   reason, size_mm, description, revision, guidance, mode (template|parts)
#   objects: template {name, center[x,y,z], size[w,l,h], shape, file, group}
#     or parts {name, part, file, shape, group, paired, pieces, center, size}
#   joints: list of entries (see make_entry). Seam fits add contact_mm, axis,
#     auto_mm and optional mirror [{contact_mm, axis}]. Pins add pin_mm, note.
#
# Joint entry keys: id (jN), name, object (parent), child, kind
#   (joint|object|note), joint (catalog id or ""), add (accessory name),
#   cardinal, vertical (None|90|180), size_mm, source (draft|user).
#
# Frame: millimetres. North +Y, east +X, 90° = +Z toward the top camera,
# 180° = -Z. BED_MM 270 is the U1 bed; objects are later centred on it.
from __future__ import annotations

import math
import re

BED_MM = 270.0
BED_CENTER = (BED_MM / 2, BED_MM / 2)

# ---------------------------------------------------------------- orientation

CARDINALS = {
    "north": (0.0, 1.0),
    "northeast": (math.sqrt(0.5), math.sqrt(0.5)),
    "east": (1.0, 0.0),
    "southeast": (math.sqrt(0.5), -math.sqrt(0.5)),
    "south": (0.0, -1.0),
    "southwest": (-math.sqrt(0.5), -math.sqrt(0.5)),
    "west": (-1.0, 0.0),
    "northwest": (-math.sqrt(0.5), math.sqrt(0.5)),
}
CARDINAL_ALIASES = {
    "n": "north", "northern": "north", "northward": "north",
    "e": "east", "eastern": "east", "eastward": "east",
    "s": "south", "southern": "south", "southward": "south",
    "w": "west", "western": "west", "westward": "west",
    "ne": "northeast", "northeastern": "northeast", "se": "southeast", "southeastern": "southeast",
    "sw": "southwest", "southwestern": "southwest", "nw": "northwest", "northwestern": "northwest",
}
VERTICALS = {90: (0.0, 0.0, 1.0), 180: (0.0, 0.0, -1.0)}

ORIENTATION_TEXT = (
    "Each object starts centered on the 270 x 270 mm grid, and the default camera looks straight down. "
    "North is +Y (top of the view), east is +X (right), south is -Y, west is -X. "
    "Directions are measured from that object's own center. "
    "Vertical 90 degrees points up toward the default camera (+Z). "
    "Vertical 180 degrees points down away from the default camera (-Z). "
    "A cardinal direction alone puts the edit on that end, pointing outward. "
    "A vertical angle alone puts it on the top (90) or bottom (180) face. "
    "Both together put it on that side of the top or bottom face, pointing vertically."
)


def normalize_cardinal(value):
    """Canonical cardinal name, or "" for empty/center.

    Strips spaces, underscores and hyphens, maps aliases, then requires a
    CARDINALS key. Raises ValueError for an unknown direction.
    """
    text = re.sub(r"[\s_\-]+", "", str(value or "").strip().lower())
    if text in {"", "none", "center", "centre"}:
        return ""
    text = CARDINAL_ALIASES.get(text, text)
    if text not in CARDINALS:
        raise ValueError(f"Unknown direction '{value}'. Use north, east, south, west or a diagonal such as northeast.")
    return text


def normalize_vertical(value):
    """Return 90, 180 or None.

    Accepts up/top/toward as 90 and down/bottom/away as 180. Degree marks
    and the words degree(s)/deg are stripped. Any other angle is rejected
    because the viewer only defines those two vertical headings.
    """
    if value in (None, "", 0, "0", "none", "flat"):
        return None
    text = str(value).strip().lower().replace("°", "").replace("degrees", "").replace("degree", "").replace("deg", "").strip()
    aliases = {"up": 90, "top": 90, "toward": 90, "down": 180, "bottom": 180, "away": 180}
    if text in aliases:
        return aliases[text]
    try:
        angle = float(text)
    except ValueError:
        raise ValueError("Vertical orientation must be 90 (toward the camera) or 180 (away from the camera)") from None
    if angle not in (90, 180):
        raise ValueError("Vertical orientation must be 90 (toward the camera) or 180 (away from the camera)")
    return int(angle)


def direction_vector(cardinal="", vertical=None):
    """Unit heading in the object's frame. Vertical wins over cardinal.

    Outputs: (x, y, z) with north +Y, east +X, 90 +Z, 180 -Z.
    Raises if neither a cardinal nor a vertical is given.
    """
    cardinal = normalize_cardinal(cardinal)
    vertical = normalize_vertical(vertical)
    if vertical:
        return VERTICALS[vertical]
    if not cardinal:
        raise ValueError("Give a cardinal direction or a vertical angle of 90 or 180")
    x, y = CARDINALS[cardinal]
    return (x, y, 0.0)


def describe_placement(cardinal="", vertical=None):
    """Human label for a placement: end, face, or side of a face."""
    cardinal = normalize_cardinal(cardinal)
    vertical = normalize_vertical(vertical)
    if vertical and cardinal:
        face = "top" if vertical == 90 else "bottom"
        return f"{cardinal} side of the {face} face, {vertical}°"
    if vertical:
        return "top face, 90° toward camera" if vertical == 90 else "bottom face, 180° away from camera"
    return f"{cardinal} end" if cardinal else "unplaced"


def anchor_point(lo, hi, cardinal="", vertical=None):
    """Point on the bounding box of one object for a placement."""
    # lo/hi are AABB corners in millimetres. Vertical placements sit on the
    # top or bottom face, 60% of the way from centre toward any named side.
    # Diagonal cardinals use reach 1.25 so the point sits near the corner;
    # axis-aligned cardinals use 1.0 (the face centre). Calls direction_vector
    # so a missing heading still raises.
    # CARDINALS stores unit XY headings; a diagonal such as northeast is
    # (sqrt(0.5), sqrt(0.5)), so multiplying by 1.25 overshoots the AABB
    # slightly and lands nearer the named corner than a unit step would.
    # An empty cardinal with a vertical heading keeps x=y=0, so the point
    # is the centre of the top (hi Z) or bottom (lo Z) face.
    cardinal = normalize_cardinal(cardinal)
    vertical = normalize_vertical(vertical)
    direction_vector(cardinal, vertical)
    center = [(a + b) / 2 for a, b in zip(lo, hi)]
    half = [(b - a) / 2 for a, b in zip(lo, hi)]
    x, y = CARDINALS.get(cardinal, (0.0, 0.0))
    if vertical:
        # 0.6 keeps a side-of-face point inside the face rather than on the
        # rim, which matters later when surface_anchor searches nearby vertices.
        reach = 0.6
        return [center[0] + x * half[0] * reach, center[1] + y * half[1] * reach, hi[2] if vertical == 90 else lo[2]]
    # x and y are both nonzero only for the four diagonals.
    reach = 1.0 if not (x and y) else 1.25
    return [center[0] + x * half[0] * reach, center[1] + y * half[1] * reach, center[2]]


def object_frame(lo, hi):
    """Describe one object in the shared frame. Coordinates stay in the STL's own millimeters."""
    # grid_offset_mm is the translation that would centre the object on the
    # 270 mm bed and sit it on Z=0. Used by the inspect_stl MCP report.
    center = [(a + b) / 2 for a, b in zip(lo, hi)]
    r = lambda p: [round(float(v), 2) for v in p]
    return {
        "center_mm": r(center),
        "grid_offset_mm": r([BED_CENTER[0] - center[0], BED_CENTER[1] - center[1], -lo[2]]),
        "anchors_mm": {name: r(anchor_point(lo, hi, name)) for name in ("north", "east", "south", "west")},
        "vertical_mm": {"90": r(anchor_point(lo, hi, "", 90)), "180": r(anchor_point(lo, hi, "", 180))},
        "convention": "north +Y, east +X, south -Y, west -X, 90° = +Z toward the top camera, 180° = -Z away from it",
    }


def locate(lo, hi, point):
    """Name the side of an object that a point lies on."""
    # Normalise the point into the AABB (half-extents floored at 1e-6).
    # Planar radius > 0.3 assigns a cardinal via atan2(nx, ny) so 0° is north.
    # |nz| > 0.6 and at least as large as the XY components assigns 90/180.
    # If the point is also near the axis (planar < 0.45) the cardinal is dropped.
    # nx/ny/nz are signed fractions of the half-extent: 1.0 is a face centre,
    # values above 1 mean the point sits outside that AABB face.
    center = [(a + b) / 2 for a, b in zip(lo, hi)]
    half = [max((b - a) / 2, 1e-6) for a, b in zip(lo, hi)]
    nx, ny, nz = [(p - c) / h for p, c, h in zip(point, center, half)]
    planar = math.hypot(nx, ny)
    cardinal = ""
    if planar > 0.3:
        # CARDINALS is insertion-ordered north, northeast, ... so index 0 is
        # north. atan2(nx, ny) uses east as X and north as Y, matching the
        # studio frame. Rounding to 45° bins maps a heading onto one of the
        # eight names; % 8 wraps 360° back to north.
        names = list(CARDINALS)
        cardinal = names[int(round(math.degrees(math.atan2(nx, ny)) / 45)) % 8]
    vertical = None
    if abs(nz) > 0.6 and abs(nz) >= max(abs(nx), abs(ny)):
        # Vertical wins only when the point is clearly above or below the
        # mid-plane and Z is the dominant offset. A side click with a modest
        # Z offset stays a cardinal placement.
        vertical = 90 if nz > 0 else 180
        if planar < 0.45:
            # Near the vertical axis the XY heading is noise, so drop it and
            # report a pure top or bottom face, matching describe_placement.
            cardinal = ""
    return {"cardinal": cardinal, "vertical": vertical,
            "label": describe_placement(cardinal, vertical) if (cardinal or vertical) else "center"}


# ---------------------------------------------------------------- catalog

def _j(key, name, group, motion, uses, build, aliases=(), dof=1):
    """One catalog row. dof defaults to 1; fixed connectors pass 0, balls pass 3."""
    return {"id": key, "name": name, "group": group, "motion": motion, "uses": uses,
            "build": build, "aliases": list(aliases), "dof": dof}


JOINTS = [
    # Ball family
    _j("ball", "Ball joint", "Ball", "Tilts and turns in every direction", "head, hips, waist, tail base",
       "Ball on a short neck that snaps into a socket with a retaining lip.", ("ball and socket", "ball socket", "ball"), 3),
    _j("double_ball", "Double ball (barbell)", "Ball", "Extended tilt at both ends", "neck, hips, waist",
       "Separate bar with a ball at each end, seated in two sockets.", ("barbell", "double ball", "dumbbell", "hip bar"), 3),
    _j("ball_hinge", "Ball hinge", "Ball", "Hinge bend plus ball rotation", "shoulders, neck, wrists, ankles",
       "Disc hinge on the body with a ball peg leaving the disc.", ("ball hinge", "hinged ball"), 3),
    _j("ball_chain", "Ball chain", "Ball", "Bends along several linked segments", "tails, tentacles, spines, cables",
       "Chain of short links, each with a ball on one end and a socket on the other.", ("chain", "segmented", "beaded", "flexi", "ball chain"), 3),
    # Hinge family
    _j("hinge", "Single hinge", "Hinge", "Bends on one axis", "elbows, knees, toes, jaws, lids",
       "Tongue between two fork cheeks, held by a cross pin.", ("single hinge", "pin hinge", "hinge", "clevis", "toe hinge", "toe articulation", "jaw hinge", "crunch", "ab crunch", "abdominal crunch", "torso hinge", "hinge torso")),
    _j("double_hinge", "Double hinge", "Hinge", "Folds past 150° on two pins", "elbows, knees",
       "Capsule link with two parallel pins joining two forked ends.", ("double hinge", "double hinged", "double pin", "double joint", "double jointed", "double-jointed"), 2),
    _j("disc_hinge", "Disc hinge", "Hinge", "Bends on one axis around a round disc", "shoulders, wrists, ankles",
       "Round disc with a peg, pinned inside a slotted housing.", ("disc hinge", "disk hinge", "disc joint", "disc shoulder", "disc wrist", "ball disc")),
    _j("swivel_hinge", "Swivel hinge", "Hinge", "Rotates on a peg and bends on a pin", "shoulders, biceps, wrists, hips",
       "Rotating plug in a round bore carrying a pinned hinge eye.", ("swivel hinge", "swivel-hinge", "hinge swivel", "revolute swivel"), 2),
    _j("butterfly", "Butterfly joint", "Hinge", "Swings the shoulder forward and back", "inner shoulders, wing roots",
       "Block pivoting on a vertical pin inside the torso, carrying the shoulder mount.", ("butterfly", "shoulder hinge", "inner shoulder")),
    _j("rocker", "Rocker joint", "Hinge", "Rocks side to side on a short arc", "ankles, torso, wrists",
       "Rounded rocker block on a cross pin with angled stops.", ("rocker", "ankle rocker", "ankle pivot", "foot pivot", "rocker torso", "disc rocker")),
    _j("ratchet", "Ratchet joint", "Hinge", "Clicks and holds at fixed steps", "robot knees, hips, heavy limbs, wings",
       "Toothed wheel on a pin with a sprung pawl that holds each step.", ("ratchet", "clicky", "click joint", "detent")),
    _j("drop_hip", "Drop-down hip", "Hinge", "Lowers the hip mount for deeper kicks", "hips",
       "Swinging arm inside the pelvis that carries the hip ball downward.", ("drop hip", "drop down hip", "drop-down", "dropdown hip", "drop down"), 3),
    # Swivel family
    _j("swivel", "Flat plane swivel", "Swivel", "Spins 360° around one axis", "biceps, thighs, calves, waist, turrets",
       "Flat cut across the limb with a mushroom peg that turns in a bore.", ("flat plane", "swivel", "pivot", "cut joint", "mushroom peg", "turntable", "turret")),
    _j("universal", "Universal joint", "Swivel", "Bends on two perpendicular axes", "waists, necks, drive shafts",
       "Cross-shaped spider pinned between two forks set 90° apart.", ("universal", "u-joint", "u joint", "cardan", "gimbal"), 2),
    _j("saddle", "Saddle joint", "Swivel", "Rocks on two axes without twisting", "thumbs, wrists, claws",
       "Two interlocking curved saddles that rock across each other.", ("saddle",), 2),
    # Sliding and linkage
    _j("slider", "Slider", "Mechanical", "Slides in a straight line", "pistons, rails, drawers, extenders",
       "Keyed rod sliding in a sleeve with an end stop.", ("slider", "slide", "prismatic", "linear", "rail", "piston", "telescoping", "telescopic")),
    _j("four_bar", "Four-bar linkage", "Mechanical", "Linked parallel motion", "robot arms, excavators, folding wings",
       "Two parallel links pinned at four points.", ("four bar", "4 bar", "four-bar", "linkage", "parallelogram")),
    _j("screw", "Threaded screw", "Mechanical", "Turns to advance along its axis", "adjusters, caps, vises",
       "Coarse helical thread on a shaft inside a matching nut.", ("screw", "thread", "threaded", "lead screw")),
    _j("wheel_axle", "Wheel axle", "Mechanical", "Free continuous rotation", "wheels, rollers, gears",
       "Axle with a retaining cap passing through a hub.", ("axle", "wheel", "wheel axle", "bearing")),
    _j("living_hinge", "Living hinge", "Flex", "Flexes through a thin web", "flaps, lids, claws, small wings",
       "Thin flexible strip joining two rigid sections in one print.", ("living hinge", "flexure", "flex hinge", "compliant")),
    _j("t_crotch", "T-bar / O-ring", "Flex", "Swings legs on an elastic-held bar", "retro figure hips and waist",
       "T-shaped bar hooked to an elastic O-ring inside the torso.", ("t crotch", "t-crotch", "t bar", "t-bar", "o ring", "o-ring", "oring"), 2),
    # Fixed connectors
    _j("peg", "Fixed peg", "Fixed", "Holds parts in one position", "accessories, armor, hands on props",
       "Round or D-shaped peg pressed into a matching hole.", ("peg", "fixed peg", "post", "friction peg"), 0),
    _j("snap", "Snap fit", "Fixed", "Clicks together and locks", "armor, shells, swappable parts",
       "Split barbed stud that compresses and locks behind a lip.", ("snap", "snap fit", "snap-fit", "clip", "cantilever"), 0),
    _j("c_clip", "C-clip", "Fixed", "Clips sideways onto a bar and can pivot", "grips, handles, hoses",
       "Open C-shaped ring that snaps around a round bar.", ("c clip", "c-clip", "cclip", "bar clip")),
    _j("dovetail", "Dovetail", "Fixed", "Slides in and locks against pull-out", "panels, armor plates, modular kits",
       "Flared tongue sliding into a matching trapezoid channel.", ("dovetail", "dove tail"), 0),
    _j("magnet", "Magnet socket", "Fixed", "Holds with a press-fit magnet", "swappable heads, hands, bases",
       "Pocket sized for a disc magnet in each mating face.", ("magnet", "magnetic"), 0),
]
JOINT_BY_ID = {j["id"]: j for j in JOINTS}


def _norm(text):
    """Lowercase, turn _-/ into spaces, collapse whitespace."""
    return " ".join(re.sub(r"[_\-/]+", " ", str(text or "").lower()).split())


def _alias_table():
    """Map every id, name and alias to a joint id, longest alias first.

    Longest-first matters so "double hinge" is claimed before "hinge".
    Parenthetical bits of the display name are also registered without them.
    """
    table = {}
    for joint in JOINTS:
        for alias in [joint["id"], joint["name"], re.sub(r"\(.*?\)", "", joint["name"]), *joint["aliases"]]:
            table[_norm(alias)] = joint["id"]
    return sorted(table.items(), key=lambda kv: -len(kv[0]))


ALIASES = _alias_table()


def find_joints(text):
    """Return [(position, joint_id)] for every joint named in text, longest names first."""
    # Word boundaries are letter/digit so "hinge" does not match inside a
    # longer token. Optional plural e?s is allowed. Matched spans are blanked
    # so a later shorter alias cannot rematch the same words.
    hay = " " + _norm(text) + " "
    found = []
    for alias, key in ALIASES:
        for match in re.finditer(r"(?<![a-z0-9])" + re.escape(alias) + r"(?:e?s)?(?![a-z0-9])", hay):
            found.append((match.start(), key))
            hay = hay[:match.start()] + " " * (match.end() - match.start()) + hay[match.end():]
    return sorted(found)


def resolve_joint(value):
    """Catalog id for an id, name or alias. Raises ValueError if unknown."""
    key = str(value or "").strip().lower()
    if key in JOINT_BY_ID:
        return key
    found = find_joints(key)
    if not found:
        raise ValueError(f"Unknown joint '{value}'. Choose one from the joint catalog.")
    return found[0][1]


# ---------------------------------------------------------------- classification

FAMILIES = ("humanoid", "mechanical", "animorphic")

WORDS = {
    "humanoid": r"human|humanoid|person|man|woman|girl|boy|knight|warrior|soldier|hero|heroine|figure|action figure|archer|ninja|samurai|wizard|elf|orc|android|cyborg|anthropomorphic|anthro|biped|character|trooper|astronaut|gauntlets?|boots?|pauldrons?|helm|waist|calves|abs|torso|golem|zombie|skeleton|superhero",
    "mechanical": r"mechanical|mechanism|machine|robot arm|robotic arm|arm kit|excavator|crane|gripper|vehicle|car|truck|tank|drone|turret|engine|gear|gearbox|piston|linkage|hinge box|clamp|rover|mech|mecha|robot|robotic|exoskeleton|walker|spider bot|manipulator|chassis|thrusters?",
    "animorphic": r"animorphic|animal|zoomorphic|creature|beast|quadruped|four[- ]legged|dog|puppy|wolf|fox|cat|lion|tiger|panther|bear|horse|unicorn|deer|cow|bull|pig|rabbit|bunny|mouse|rat|dragon|wyvern|dinosaur|dino|raptor|t-?rex|lizard|crocodile|alligator|turtle|frog|bird|owl|eagle|hawk|raven|crow|parrot|griffin|gryphon|phoenix|bat|snake|serpent|worm|centipede|octopus|spider|scorpion|crab|insect|beetle|fish|shark|whale|monster|kaiju|tail|wings?|paws?|talons?|beak",
}
STRONG_HUMANOID = r"human|humanoid|person|man|woman|girl|boy|knight|warrior|soldier|hero|heroine|action figure|archer|ninja|samurai|wizard|elf|orc|android|cyborg|anthropomorphic|anthro|trooper|astronaut|gauntlets?|boots?|pauldrons?|helm|superhero|mech|mecha|gundam|golem|zombie|catgirl|kemonomimi"
STRONG_MECH = r"mechanical|mechanism|machine|robot arm|robotic arm|arm kit|excavator|crane|gripper|vehicle|car|truck|tank|drone|turret|engine|gearbox|piston|linkage|clamp|rover|manipulator|chassis|walker"
BIRDS = r"bird|owl|eagle|hawk|raven|crow|parrot|phoenix|bat|wyvern|griffin|gryphon"
BIPED_BEASTS = r"raptor|t-?rex|kaiju|dinosaur|dino|kangaroo"
SERPENTS = r"snake|serpent|worm|eel|centipede|tentacle"
MANY_LEGS = r"spider|scorpion|crab|insect|beetle|ant|octopus"


def _hits(pattern, text):
    """Whole-word matches, allowing a trailing s. Used by classify and body_plan."""
    return re.findall(r"(?<![a-z])(?:" + pattern + r")s?(?![a-z])", text)


def classify(text, extents=None):
    """Best-effort guess of the figure family and its traits."""
    # Score is hit count, plus 2 per strong humanoid/mech word. Strong
    # humanoid words force humanoid unless the text is mechanical and lacks
    # human/knight/figure/mech/android/cyborg words. Ties break animorphic,
    # then mechanical, then humanoid. With no words, a tall AABB is humanoid,
    # an elongated one animorphic, otherwise mechanical. Default humanoid.
    # extents, if given, is [x, y, z] millimetres.
    # _hits uses (?<![a-z]) ... s?(?![a-z]), so "man" does not match inside
    # "human" and a trailing plural s is accepted. WORDS patterns already
    # include optional plurals such as wings? and paws?.
    low = str(text or "").lower()
    score = {name: len(_hits(pattern, low)) for name, pattern in WORDS.items()}
    human = _hits(STRONG_HUMANOID, low)
    mech = _hits(STRONG_MECH, low)
    # Strong lists are a subset of intent: "knight" or "excavator" should
    # outweigh a generic animal or figure word that also appears.
    score["humanoid"] += 2 * len(human)
    score["mechanical"] += 2 * len(mech)
    traits = []
    # Trait patterns fire independently of family. A dragon therefore gets
    # wings, tail and jaw even when classify later picks animorphic.
    # armored also matches knight/android so biped hips can switch to ratchet.
    for trait, pattern in (("wings", r"wings?|winged|dragon|wyvern|angel|griffin|gryphon|bird|owl|eagle|hawk|phoenix|bat"),
                           ("tail", r"tails?|dragon|dinosaur|dino|raptor|t-?rex|lizard|cat|fox|wolf|dog|kaiju|crocodile|scorpion|lion|tiger|horse"),
                           ("jaw", r"jaws?|dragon|dinosaur|dino|raptor|t-?rex|crocodile|alligator|wolf|shark|kaiju|monster"),
                           ("ears", r"long ears|bunny|rabbit|fox|movable ears"),
                           ("armored", r"mech|mecha|robot|robotic|armor|armou?red|exoskeleton|gundam|knight|cyborg|android")):
        if _hits(pattern, low):
            traits.append(trait)
    # Force humanoid when a strong person/figure word is present, unless the
    # text is also strongly mechanical and none of the mixed rescue words
    # (human, knight, figure, mech, android, ...) appear. "cat girl warrior"
    # therefore stays biped because warrior is a strong humanoid hit.
    if human and not (mech and not _hits(r"human|humanoid|knight|warrior|figure|action figure|mech|mecha|android|cyborg", low)):
        family = "humanoid"
    elif max(score.values()) > 0:
        # Tuple order is the tie-break: animorphic beats mechanical beats
        # humanoid when scores are equal, because max() keeps the first max.
        family = max(("animorphic", "mechanical", "humanoid"), key=lambda k: score[k])
    elif extents:
        x, y, z = extents
        # 1.4: a standing figure is taller than it is wide or deep.
        # 1.5: a creature laid along one horizontal axis is elongated.
        # A compact box with no keywords is treated as a mechanism.
        family = "humanoid" if z > 1.4 * max(x, y) else "animorphic" if max(x, y) > 1.5 * min(x, y) else "mechanical"
    else:
        family = "humanoid"
    # Evidence is the unique family-word hits, plus strong humanoid hits
    # when that family won, sorted and capped at 6 for the reason string.
    evidence = sorted(set(_hits(WORDS[family], low) + (human if family == "humanoid" else [])))[:6]
    return {"family": family, "traits": traits, "evidence": evidence}


def body_plan(family, text=""):
    """Pick a template name from family and keywords.

    humanoid always biped. mechanical: vehicle, walker, else arm.
    animorphic: serpent, walker, bird, theropod, else quadruped.
    """
    low = str(text or "").lower()
    if family == "humanoid":
        return "biped"
    if family == "mechanical":
        if _hits(r"vehicle|car|truck|tank|rover|wheels?|turret", low):
            return "vehicle"
        if _hits(r"walker|spider|quadruped|hexapod|drone|crab", low):
            return "walker"
        return "arm"
    if _hits(SERPENTS, low):
        return "serpent"
    if _hits(MANY_LEGS, low):
        return "walker"
    if _hits(BIRDS, low):
        return "bird"
    if _hits(BIPED_BEASTS, low):
        return "theropod"
    return "quadruped"


# ---------------------------------------------------------------- body templates
# Layouts are drawn as seen from the default top camera: +Y north, +X east.
# Upright figures are laid out like an articulation chart with the head to the north.

def _seg(name, x, y, w, l, h=None, shape="box"):
    """Template segment. Default height is 80% of the smaller of width/length."""
    return {"name": name, "center": [x, y], "size": [w, l, h if h is not None else min(w, l) * 0.8], "shape": shape}


def _link(name, parent, child, joint):
    """Template joint from parent object to child object."""
    return {"name": name, "parent": parent, "child": child, "joint": joint}


def _mirror(segs, links):
    """Duplicate side segments and links as west (x negated) and east.

    A link parent that is not in the side set (for example chest) is left
    unprefixed so both sides attach to the shared torso.
    """
    out_s, out_l = [], []
    for side, sign in (("west", -1), ("east", 1)):
        names = {s["name"] for s in segs}
        for s in segs:
            out_s.append({**s, "name": f"{side} {s['name']}", "center": [s["center"][0] * sign, s["center"][1]]})
        for k in links:
            out_l.append({**k, "name": f"{side} {k['name']}",
                          "parent": f"{side} {k['parent']}" if k["parent"] in names else k["parent"],
                          "child": f"{side} {k['child']}"})
    return out_s, out_l


def template(plan, traits=()):
    """Return (segments, links) for a body plan. Coordinates are chart millimetres before scaling.

    armored traits swap some hips/knees/wings to ratchet. wings/ears/tail/jaw
    add optional segments. Unknown plans fall through to the mechanical arm.
    """
    traits = set(traits)
    # armored swaps load-bearing hips and some wing roots to ratchet so the
    # pose holds. Other joints stay the lighter catalog defaults.
    heavy = "armored" in traits
    if plan == "biped":
        # Chart millimetres, head toward +Y (north). Centres are (x, y);
        # _seg size is [width X, length Y, height Z]. Default height is
        # 80% of min(width, length) when h is omitted.
        # Spine stack: head y=74, chest 42, abdomen 18, pelvis 2. Arms sit
        # near x=30..33 and legs near x=11..12 so _mirror can negate X.
        segs = [_seg("head", 0, 74, 20, 24, 22, "round"), _seg("chest", 0, 42, 40, 30, 22),
                _seg("abdomen", 0, 18, 28, 14, 18), _seg("pelvis", 0, 2, 34, 14, 20)]
        # Neck uses double_ball for extra tilt. Torso hinge is the crunch.
        # Waist ball lets the chest turn on the pelvis.
        links = [_link("neck", "chest", "head", "double_ball"),
                 _link("torso", "abdomen", "chest", "hinge"),
                 _link("waist", "pelvis", "abdomen", "ball")]
        side_s = [_seg("upper arm", 30, 40, 11, 28, 11, "limb"), _seg("forearm", 32, 10, 10, 26, 10, "limb"),
                  _seg("hand", 33, -11, 9, 13, 7, "round"), _seg("thigh", 11, -27, 15, 38, 15, "limb"),
                  _seg("shin", 12, -66, 12, 36, 12, "limb"), _seg("foot", 12, -91, 12, 12, 18)]
        # Shoulder butterfly swings the arm forward. Elbow and knee fold
        # past 150° on double_hinge. Wrist swivel_hinge both turns and bends.
        # Ankle rocker is a short side-to-side arc. Hip is ball unless heavy.
        side_l = [_link("shoulder", "chest", "upper arm", "butterfly"),
                  _link("elbow", "upper arm", "forearm", "double_hinge"),
                  _link("wrist", "forearm", "hand", "swivel_hinge"),
                  _link("hip", "pelvis", "thigh", "ratchet" if heavy else "ball"),
                  _link("knee", "thigh", "shin", "double_hinge"),
                  _link("ankle", "shin", "foot", "rocker")]
        if "wings" in traits:
            # Wings sit outboard of the arms (x=62) and are thin in Z (5 mm).
            side_s.append(_seg("wing", 62, 40, 34, 50, 5))
            side_l.append(_link("wing root", "chest", "wing", "ratchet" if heavy else "ball_hinge"))
        if "ears" in traits:
            side_s.append(_seg("ear", 7, 96, 6, 18, 5, "limb"))
            side_l.append(_link("ear base", "head", "ear", "ball"))
        if "tail" in traits:
            # Tail is a centreline piece, so it is not passed through _mirror.
            segs.append(_seg("tail", 0, -40, 7, 50, 7, "limb"))
            links.append(_link("tail base", "pelvis", "tail", "ball_chain"))
        ms, ml = _mirror(side_s, side_l)
        return segs + ms, links + ml
    if plan == "quadruped":
        # Head north, tail south. Chest and hips are the two torso masses
        # joined by a spine ball. Neck is a separate limb so the head can
        # sit on a double_ball.
        segs = [_seg("head", 0, 62, 22, 26, 20, "round"), _seg("neck", 0, 40, 14, 16, 14, "limb"),
                _seg("chest", 0, 14, 30, 34, 26), _seg("hips", 0, -22, 28, 34, 24)]
        links = [_link("head", "neck", "head", "ball"), _link("neck base", "chest", "neck", "double_ball"),
                 _link("spine", "chest", "hips", "ball")]
        # Legs run along +X (east) rather than -Y, because a quadruped is
        # drawn from above with the body along Y. Front legs attach at the
        # chest (y=22), rear legs at the hips (y=-28).
        side_s = [_seg("front upper leg", 26, 22, 20, 11, 11, "limb"), _seg("front lower leg", 48, 22, 22, 9, 9, "limb"),
                  _seg("front paw", 65, 24, 10, 12, 8, "round"),
                  _seg("rear upper leg", 27, -28, 22, 14, 13, "limb"), _seg("rear lower leg", 50, -28, 22, 9, 9, "limb"),
                  _seg("rear paw", 67, -26, 10, 12, 8, "round")]
        side_l = [_link("shoulder", "chest", "front upper leg", "swivel_hinge"),
                  _link("elbow", "front upper leg", "front lower leg", "hinge"),
                  _link("front ankle", "front lower leg", "front paw", "rocker"),
                  _link("hip", "hips", "rear upper leg", "ball"),
                  _link("knee", "rear upper leg", "rear lower leg", "double_hinge"),
                  _link("rear ankle", "rear lower leg", "rear paw", "rocker")]
        if "wings" in traits:
            side_s.append(_seg("wing", 50, 52, 44, 26, 5))
            side_l.append(_link("wing root", "chest", "wing", "butterfly"))
        if "jaw" in traits:
            # Jaw is north of the head (y=82) and hinged, not mirrored.
            segs.append(_seg("jaw", 0, 82, 14, 12, 6))
            links.append(_link("jaw", "head", "jaw", "hinge"))
        if "ears" in traits:
            side_s.append(_seg("ear", 14, 70, 6, 16, 5, "limb"))
            side_l.append(_link("ear base", "head", "ear", "ball"))
        # Quadrupeds always get a two-piece tail; ball_chain is the flexible tip.
        segs += [_seg("tail", 0, -56, 10, 30, 10, "limb"), _seg("tail tip", 0, -84, 6, 24, 6, "limb")]
        links += [_link("tail base", "hips", "tail", "ball"), _link("tail mid", "tail", "tail tip", "ball_chain")]
        ms, ml = _mirror(side_s, side_l)
        return segs + ms, links + ml
    if plan in ("bird", "theropod"):
        # Shared upright two-leg chart. Birds get a shorter round body, a
        # box tail on a hinge, and two-segment wings. Theropods get a longer
        # head, a limb tail on a ball_chain, short arms, and always a jaw.
        bird = plan == "bird"
        segs = [_seg("head", 0, 58, 22, 24 if bird else 32, 20, "round"), _seg("neck", 0, 38, 12, 14, 12, "limb"),
                _seg("body", 0, 8, 32, 44, 28, "round" if bird else "box"), _seg("tail", 0, -36, 16 if bird else 12, 40, 8 if bird else 12, "box" if bird else "limb")]
        links = [_link("head", "neck", "head", "ball"), _link("neck base", "body", "neck", "double_ball"),
                 _link("tail base", "body", "tail", "hinge" if bird else "ball_chain")]
        side_s = [_seg("thigh", 16, -14, 11, 24, 11, "limb"), _seg("shin", 18, -40, 8, 26, 8, "limb"),
                  _seg("foot", 19, -60, 14, 12, 6)]
        # Bird knees are a single hinge; theropod knees use double_hinge.
        side_l = [_link("hip", "body", "thigh", "ball"), _link("knee", "thigh", "shin", "hinge" if bird else "double_hinge"),
                  _link("ankle", "shin", "foot", "rocker")]
        if bird:
            side_s += [_seg("inner wing", 36, 18, 36, 24, 5), _seg("outer wing", 72, 14, 34, 18, 4)]
            side_l += [_link("wing root", "body", "inner wing", "butterfly"), _link("wing fold", "inner wing", "outer wing", "hinge")]
        else:
            # Theropod arms are short and sit beside the body at y=22.
            side_s += [_seg("upper arm", 24, 22, 14, 7, 7, "limb"), _seg("forearm", 38, 22, 12, 6, 6, "limb")]
            side_l += [_link("shoulder", "body", "upper arm", "swivel_hinge"), _link("elbow", "upper arm", "forearm", "hinge")]
            if "wings" in traits:
                side_s.append(_seg("wing", 50, 0, 40, 24, 5))
                side_l.append(_link("wing root", "body", "wing", "butterfly"))
        if "jaw" in traits or not bird:
            # Theropod jaw sits at y=80; a bird jaw, when requested, at y=76.
            segs.append(_seg("jaw", 0, 80 if not bird else 76, 12, 10, 6))
            links.append(_link("jaw", "head", "jaw", "hinge"))
        ms, ml = _mirror(side_s, side_l)
        return segs + ms, links + ml
    if plan == "serpent":
        # Six tapering segments south of the head. Width starts at 16 mm and
        # shrinks 1.6 mm per step. Height is 80% of that width. Spacing is
        # 24 mm in Y so neighbouring 22 mm lengths nearly meet.
        segs = [_seg("head", 0, 70, 20, 24, 14, "round")]
        links, prev = [], "head"
        for i in range(6):
            name = f"segment {i + 1}"
            width = 16 - i * 1.6
            segs.append(_seg(name, 0, 46 - i * 24, width, 22, width * 0.8, "limb"))
            # The first link is named neck and is stored parent=segment 1,
            # child=head so the head remains the visual north end. Later
            # links run parent=previous segment, child=next. The last joint
            # is ball_chain; the others are single balls.
            links.append(_link("neck" if i == 0 else f"spine {i}", name if i == 0 else prev, prev if i == 0 else name,
                               "ball" if i < 5 else "ball_chain"))
            prev = name
        return segs, links
    if plan == "vehicle":
        # Chassis is 80 mm long in Y. Turret sits on the origin with a
        # swivel; the barrel points north and hinges for elevation.
        segs = [_seg("chassis", 0, 0, 44, 80, 18), _seg("turret", 0, 0, 26, 26, 30, "round"), _seg("barrel", 0, 40, 7, 50, 7, "limb")]
        links = [_link("turret ring", "chassis", "turret", "swivel"), _link("barrel mount", "turret", "barrel", "hinge")]
        # Wheels are round, 22 mm tall, placed at x=30 so _mirror makes four.
        side_s = [_seg("front wheel", 30, 26, 10, 22, 22, "round"), _seg("rear wheel", 30, -26, 10, 22, 22, "round")]
        side_l = [_link("front axle", "chassis", "front wheel", "wheel_axle"), _link("rear axle", "chassis", "rear wheel", "wheel_axle")]
        ms, ml = _mirror(side_s, side_l)
        return segs + ms, links + ml
    if plan == "walker":
        # Hexapod-style body. Armored walkers use a box body; others a round
        # one. Head swivels on the body. Three leg pairs at y=18, 0, -18.
        segs = [_seg("body", 0, 0, 36, 50, 18, "box" if heavy else "round"), _seg("head", 0, 36, 20, 16, 14, "round")]
        links = [_link("neck", "body", "head", "swivel")]
        side_s, side_l = [], []
        for label, y in (("front", 18), ("middle", 0), ("rear", -18)):
            side_s += [_seg(f"{label} upper leg", 32, y, 24, 8, 8, "limb"), _seg(f"{label} lower leg", 58, y, 26, 6, 6, "limb")]
            side_l += [_link(f"{label} hip", "body", f"{label} upper leg", "swivel_hinge"),
                       _link(f"{label} knee", f"{label} upper leg", f"{label} lower leg", "ratchet" if heavy else "hinge")]
        ms, ml = _mirror(side_s, side_l)
        return segs + ms, links + ml
    # mechanical arm: unknown plans fall through here. Base is south
    # (y=-70), fingers north (y=76). Shoulder is a ratchet so the arm holds
    # a pose; wrist is a universal joint. Two fingers come from _mirror.
    segs = [_seg("base", 0, -70, 44, 30, 14), _seg("turntable", 0, -46, 28, 14, 20),
            _seg("lower arm", 0, -14, 14, 46, 14), _seg("upper arm", 0, 32, 12, 42, 12), _seg("wrist", 0, 60, 18, 10, 12)]
    links = [_link("base swivel", "base", "turntable", "swivel"), _link("shoulder", "turntable", "lower arm", "ratchet"),
             _link("elbow", "lower arm", "upper arm", "hinge"), _link("wrist", "upper arm", "wrist", "universal")]
    side_s = [_seg("finger", 8, 76, 5, 20, 8)]
    side_l = [_link("grip", "wrist", "finger", "hinge")]
    ms, ml = _mirror(side_s, side_l)
    return segs + ms, links + ml


def placement_between(parent_center, child_center, parent_size=None):
    """Cardinal or vertical placement of a child relative to its parent."""
    # If parent_size is given, the delta is divided by half-extents so a
    # long parent does not bias the heading. |dz| more than 1.1 times the
    # XY length becomes 90/180. A zero XY delta also becomes 90.
    d = [c - p for c, p in zip(child_center, parent_center)] + [0.0] * (3 - len(parent_center))
    if parent_size:
        d = [v / max(s / 2, 1e-6) for v, s in zip(d, list(parent_size) + [1.0] * (3 - len(parent_size)))]
    if abs(d[2]) > max(abs(d[0]), abs(d[1])) * 1.1:
        return "", 90 if d[2] > 0 else 180
    if math.hypot(d[0], d[1]) < 1e-6:
        return "", 90
    names = list(CARDINALS)
    return names[int(round(math.degrees(math.atan2(d[0], d[1])) / 45)) % 8], None


def make_entry(index, name, obj, joint, cardinal="", vertical=None, child="", source="draft", size=None, kind="joint", add=""):
    """Build one plan joint entry. Resolves joint ids unless kind is not joint.

    index becomes id jN. size is stored as given (callers validate range).
    """
    return {"id": f"j{index}", "name": name, "object": obj, "child": child, "kind": kind,
            "joint": resolve_joint(joint) if kind == "joint" else "", "add": add,
            "cardinal": normalize_cardinal(cardinal), "vertical": normalize_vertical(vertical),
            "size_mm": size, "source": source}


def draft_plan(text="", family="", size_mm=None, extents=None):
    """Build a template-mode plan from a description.

    family "" or "auto" uses classify(). Aliases animal/zoomorphic/mech map
    onto the three families. size_mm defaults to 177.8 (7 inch) for humanoid
    and 160 otherwise, then clamped to 40–240. The template is scaled so its
    XY span matches that target and recentred on the origin, Z sitting at
    half height. Joints point from parent toward child via placement_between.
    """
    guess = classify(text, extents)
    family = (family or "").strip().lower()
    family = {"animal": "animorphic", "zoomorphic": "animorphic", "mech": "mechanical"}.get(family, family)
    if family in ("", "auto"):
        family = guess["family"]
    if family not in FAMILIES:
        raise ValueError("Figure type must be humanoid, mechanical or animorphic")
    traits = list(guess["traits"])
    if family == "mechanical" and "armored" not in traits:
        traits.append("armored")
    plan = body_plan(family, text)
    import figure100
    if not size_mm and family == "humanoid" and re.search(r"(?<![.\d])(?:100(?:\.0+)?\s*-?\s*mm|10(?:\.0+)?\s*-?\s*cm)\b",text or "",re.I):
        size_mm = 100
    target = float(size_mm or (177.8 if family == "humanoid" else 160.0))
    detailed = family == "humanoid" and plan == "biped" and abs(target-100) < .05
    segs, links = figure100.chart(_seg, _link, _mirror) if detailed else template(plan, traits)
    xs = [s["center"][0] + k * s["size"][0] / 2 for s in segs for k in (-1, 1)]
    ys = [s["center"][1] + k * s["size"][1] / 2 for s in segs for k in (-1, 1)]
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    target = max(40.0, min(target, 240.0))
    k = target / span
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    objects = []
    for s in segs:
        w, l, h = (round(v * k, 2) for v in s["size"])
        objects.append({"name": s["name"], "center": [round((s["center"][0] - cx) * k, 2), round((s["center"][1] - cy) * k, 2), round(h / 2, 2)],
                        "size": [w, l, h], "shape": s["shape"], "file": "", "group": part_group(s["name"])})
    by = {o["name"]: o for o in objects}
    entries = []
    for i, link in enumerate(links, 1):
        a, b = by[link["parent"]], by[link["child"]]
        cardinal, vertical = placement_between(a["center"][:2], b["center"][:2])
        entries.append(make_entry(i, link["name"], a["name"], link["joint"], cardinal, vertical, b["name"]))
    reason = ("Detected from: " + ", ".join(guess["evidence"])) if guess["evidence"] and family == guess["family"] else \
        ("Chosen by you" if family != guess["family"] else "Best guess from the available shape and description")
    if detailed:
        for obj in objects:
            obj["group"] = figure100.group(obj["name"])
        for e in entries:
            e["auto_mm"] = figure100.SIZES[e["name"].split()[-1]]
        reason = "100 mm articulation · 24 body sections · check small pins and wall thickness"
    return {**({"profile": figure100.PROFILE} if detailed else {}),
            "family": family, "body_plan": plan, "traits": traits, "reason": reason, "size_mm": round(target, 1),
            "description": " ".join(str(text or "").split())[:600], "objects": objects, "joints": entries,
            "revision": 1, "guidance": [], "mode": "template"}


# Viewer colours for exploded-draft groups. Keys must match the group
# strings stored on plan objects. Extras is the fallback when no word hits.
GROUPS = {"Core": "#e8b04a", "Head": "#ef6f6c", "Arms": "#5aa9e6", "Legs": "#7bc96f",
          "Wings & tail": "#b48ce0", "Hardware": "#f28fbf", "Extras": "#4fc9b8"}


# First matching row wins, so order is the disambiguation rule. "wrist" is
# listed under Core because the mechanical-arm template names that last
# segment "wrist"; putting Arms first would steal it. "finger" is Hardware
# rather than Arms for the same reason. Matching is whole tokens after
# splitting on whitespace, so "upper arm" hits Arms via "arm".
GROUP_WORDS = [
    ("Wings & tail", {"wing", "tail", "fin"}),
    ("Head", {"head", "neck", "jaw", "ear"}),
    ("Hardware", {"wheel", "finger", "barrel", "turret"}),
    ("Arms", {"arm", "forearm", "hand"}),
    ("Legs", {"thigh", "shin", "foot", "leg", "paw"}),
    ("Core", {"chest", "abdomen", "pelvis", "body", "hips", "segment", "base", "chassis", "turntable", "wrist"}),
]


def part_group(name):
    """Colour group for a part name. First matching GROUP_WORDS row wins; else Extras."""
    # Side prefixes such as "west" are extra tokens and do not affect the
    # match, because the set intersection only needs one group word.
    words = set(name.lower().split())
    return next((g for g, keys in GROUP_WORDS if words & keys), "Extras")


def _heading(axis):
    """Cardinal/vertical heading of a 3-vector, via placement_between from the origin."""
    return placement_between([0, 0, 0], axis)


def _biped_roles(objects, root, across, up, traits, links):
    """Name the pieces of an upright figure from where they sit around the torso."""
    # objects carry temporary _c (centroid) and _w (area-like weight).
    # across/up are axis indices. Roles map id(object) to
    # (display name, group, joint name, joint id). Central pieces within
    # 0.3 half-widths of the torso become head, pelvis or tail. Side pieces
    # follow the link tree; below the hip line they are legs unless they
    # sit far out and high (arms). Small sibling plates become peg-mounted armor.
    # id(object) is used as the key because names are rewritten later and
    # two units can share a temporary "part#i" label.
    heavy = "armored" in traits
    # Remaining axis after across and up. When Z is up, depth is the other
    # horizontal axis (usually Y). When Y is up, depth is Z.
    depth = 3 - across - up if up == 2 else 2
    cx = root["_c"][across]
    half = max(root["size"][across] / 2, 1e-6)
    top, bottom = root["_c"][up] + root["size"][up] / 2, root["_c"][up] - root["size"][up] / 2
    height = max(o["_c"][up] + o["size"][up] / 2 for o in objects) - min(o["_c"][up] - o["size"][up] / 2 for o in objects)
    roles = {id(root): ("torso", "Core", None, None)}
    # West is the negative across direction from the torso centroid, matching
    # the template chart where -X is west.
    side_of = lambda o: "west" if o["_c"][across] < cx else "east"
    rest = [o for o in objects if o is not root]
    # 0.3 half-widths: a head or pelvis whose centre is nearly on the spine.
    central = [o for o in rest if abs(o["_c"][across] - cx) < 0.3 * half]
    for o in list(rest):
        # behind: centroid is more than 35% of torso depth toward +depth.
        # wide: AABB across is more than 1.6 times the torso width.
        behind = o["_c"][depth] - root["_c"][depth] > 0.35 * root["size"][depth]
        wide = o["size"][across] > 1.6 * root["size"][across]
        # Wings if the trait is set and the piece is wide or a tall rear
        # plate, or if it is both wide and behind even without the trait.
        if ("wings" in traits and (wide or (behind and o["size"][up] > 0.4 * height))) or (wide and behind):
            roles[id(o)] = ("wings" if o in central else f"{side_of(o)} wing", "Wings & tail", "wing root", "ratchet" if heavy else "ball_hinge")
            rest.remove(o)
            if o in central:
                central.remove(o)
    # Heaviest central piece above the torso becomes the head. Weight is
    # surface area when the survey supplied it, otherwise AABB face area.
    above = sorted([o for o in central if o["_c"][up] > root["_c"][up]], key=lambda o: -o["_w"])
    if above:
        roles[id(above[0])] = ("head", "Head", "neck", "double_ball")
        rest.remove(above[0])
    below = sorted([o for o in central if o in rest and o["_c"][up] < root["_c"][up]], key=lambda o: -o["_w"])
    # Default hip line is a quarter of the way up the torso from its bottom.
    hip_line = bottom + 0.25 * root["size"][up]
    # Pelvis must sit near the torso: centroid above torso-bottom minus 30%
    # of figure height. A piece far below that is left for the tail/leg pass.
    if below and below[0]["_c"][up] > bottom - 0.3 * height:
        pelvis = below[0]
        for upper, lower in links:
            if (upper in below and lower in below and pelvis in (upper, lower)
                    and any(p is root and c is upper for p, c in links)
                    and bottom - .3*height < lower["_c"][up] < upper["_c"][up]
                    and min(upper["size"][across], lower["size"][across]) >= .4*root["size"][across]):
                roles[id(upper)] = ("abdomen", "Core", "torso", "hinge")
                rest.remove(upper)
                pelvis = lower
                break
        roles[id(pelvis)] = ("pelvis", "Core", "waist", "ball")
        rest.remove(pelvis)
        hip_line = pelvis["_c"][up]
    if "tail" in traits:
        for o in [o for o in central if o in rest]:
            roles[id(o)] = ("tail", "Wings & tail", "tail base", "ball_chain")
            rest.remove(o)
            break
    # Canonical three-segment chains. Fitted two-segment limbs drop the
    # middle name rather than inventing a missing shin or forearm.
    chains = {
        "Legs": [("thigh", "hip", "ratchet" if heavy else "ball"), ("shin", "knee", "double_hinge"), ("foot", "ankle", "rocker")],
        "Arms": [("upper arm", "shoulder", "swivel_hinge"), ("forearm", "elbow", "double_hinge"), ("hand", "wrist", "swivel_hinge")],
    }
    for side in ("west", "east"):
        mine = [o for o in rest if o not in central and side_of(o) == side]
        # Follow the link tree outward to decide which limb each piece belongs to.
        limb = {}
        for parent, child in links:
            if child in mine:
                inherited = limb.get(id(parent))
                if not inherited:
                    # outer: more than 0.62 torso half-widths off centre.
                    # A piece below the hip line is a leg unless it is both
                    # outer and still near torso height (then it is an arm).
                    outer = abs(child["_c"][across] - cx) > 0.62 * half
                    inherited = "Legs" if child["_c"][up] < hip_line and not (outer and child["_c"][up] > bottom - 0.1 * height) else "Arms"
                limb[id(child)] = inherited
        for group, chain in chains.items():
            members = [c for _, c in links if limb.get(id(c)) == group]
            # Small plates riding on a limb are armor, not another segment.
            main = []
            for c in members:
                parent = next(p for p, k in links if k is c)
                siblings = [k for p, k in links if p is parent and k in members]
                biggest = max(siblings, key=lambda k: k["_w"])
                # Keep a child only if it is the heaviest sibling, its parent
                # is already on the main chain or is not a limb member (the
                # torso/pelvis), and the chain is still shorter than 3.
                if c is biggest and (parent in main or parent not in members) and len(main) < 3:
                    main.append(c)
            steps = chain if len(main) == 3 else [chain[0], chain[2]] if len(main) == 2 and group == "Legs" else chain[:len(main)]
            if len(main) == 2 and group == "Arms":
                # Two arm pieces hanging below the torso are treated as
                # forearm+hand; otherwise upper arm+forearm.
                steps = [("forearm", "elbow", "double_hinge"), chain[2]] if main[0]["_c"][up] < root["_c"][up] else chain[:2]
            for c, (name, joint_name, joint) in zip(main, steps):
                roles[id(c)] = (f"{side} {name}", group, f"{side} {joint_name}", joint)
            for c in members:
                if id(c) not in roles:
                    roles[id(c)] = (f"{side} armor", group, f"{side} armor mount", "peg")
    for o in rest:
        roles.setdefault(id(o), ("armor", "Extras", "armor mount", "peg"))
    return roles


def attach_parts(plan, parts, contacts=()):
    """Fit the drafted body plan onto measured parts, keeping every part whole.

    A part holding a mirrored pair is measured per side, then folded back into one object
    with one joint entry that covers both sides.
    """
    # parts: survey infos with name, file, lo, hi, optional units, pieces, debris.
    # contacts: seam dicts whose a/b keys are file or file#side.
    # Fewer than two live parts leaves the template plan unchanged.
    # After fitting, sides of a pair collapse to one object; the second seam
    # is stored on entry["mirror"]. Joints whose parent and child collapse
    # to the same object are dropped.
    # Debris parts stay in the incoming list so the later object loop can
    # still emit a mesh, but they are excluded from the live count and from
    # the unit expansion that _fit_units sees.
    live = [p for p in parts if not p.get("debris")]
    if len(live) < 2:
        return plan
    units = []
    for p in live:
        # A mirrored pair arrives as units=[side0, side1]. Each side is a
        # separate fitting unit so the tree can attach west and east limbs
        # independently. owner remembers the original part name for collapse.
        sides = p.get("units") or [p]
        for i, u in enumerate(sides):
            key = f"{p['file']}#{i}" if p.get("units") else p["file"]
            units.append({**u, "name": f"{p['name']}#{i}", "file": key, "owner": p["name"]})
    _fit_units(plan, units, contacts, len(live))
    owner = {u["name"]: u["owner"] for u in units}
    by_owner = {}
    for o in plan["objects"]:
        by_owner.setdefault(owner[o["part"]], []).append(o)
    rename, objects = {}, []
    strip = lambda n: re.sub(r"^(west|east) ", "", n)
    for p in parts:
        mine = by_owner.get(p["name"], [])
        paired = len(mine) > 1
        # Prefer the fitted role name. A pair drops the west/east prefix so
        # "west thigh" becomes "thigh" before pluralising.
        name = (strip(mine[0]["name"]) if paired else mine[0]["name"]) if mine else p["name"]
        if name.startswith(p["name"]):
            name = p["name"]
        # part_NN names stay singular. foot/armor have irregular plurals.
        if paired and not name.endswith("s") and not name.startswith("part_"):
            name = {"foot": "feet", "armor": "armor"}.get(name, name + "s")
        base, n = name, 2
        while any(o["name"] == name for o in objects):
            name, n = f"{base} {n}", n + 1
        for o in mine:
            rename[o["name"]] = name
        # Combined AABB of the original part, not of one side, so the viewer
        # box covers both halves of a pair.
        objects.append({"name": name, "part": p["name"], "file": p["file"], "shape": "mesh",
                        "group": mine[0]["group"] if mine else "Extras", "paired": paired,
                        "pieces": p.get("pieces", 1),
                        "center": [round((a + b) / 2, 2) for a, b in zip(p["lo"], p["hi"])],
                        "size": [round(b - a, 2) for a, b in zip(p["lo"], p["hi"])]})
    paired = {o["name"] for o in objects if o["paired"]}
    merged = {}
    for e in plan["joints"]:
        a, b = rename[e["object"]], rename[e["child"]]
        if a == b:
            continue
        key = frozenset((a, b))
        if key in merged:
            first = merged[key]
            # The second seam of a pair is stored only when the child names
            # match, so a reversed duplicate cannot overwrite the first axis.
            if first["child"] == b:
                first.setdefault("mirror", []).append({"contact_mm": e["contact_mm"], "axis": e["axis"]})
            continue
        e.update(id=f"j{len(merged) + 1}", object=a, child=b)
        if b in paired:
            e["name"] = strip(e["name"]).replace(next(o["part"] for o in objects if o["name"] == b), b)
        merged[key] = e
    plan.update(objects=objects, joints=list(merged.values()))
    return plan


def _fit_units(plan, parts, contacts, count):
    """Link units into a tree along their strongest seams and give each a body role."""
    # Chooses across/up axes from the assembly AABB. Upright plans treat Z
    # as up when Z is at least 80% of Y. Root is the unpaired unit with the
    # highest rootness (large, thick, near the upper-middle). Prim-style
    # growth always attaches the cheapest remaining unit. Cost prefers
    # touching seams (touch fraction and width) over box gap; units of the
    # same owner cannot join (cost 1e9). With 6+ parts, biped uses
    # _biped_roles; other plans match template names by normalised XY.
    # auto_mm is clamped 4–18 from span, seam width and part thickness.
    # parts here are fitting units, not collapsed objects: a mirrored pair
    # contributes two units that share an owner. count is the live part
    # count before that expansion, used for the detailed-role threshold.
    lo = [min(p["lo"][i] for p in parts) for i in range(3)]
    hi = [max(p["hi"][i] for p in parts) for i in range(3)]
    ext = [max(hi[i] - lo[i], 1e-6) for i in range(3)]
    span = max(ext)
    body = plan["body_plan"]
    upright_body = body in ("biped", "bird", "theropod", "arm")
    if upright_body:
        # 0.8: if Z is nearly as long as Y, the figure is standing. Otherwise
        # Y is treated as up, which covers a figure still lying in the XY plane.
        up = 2 if ext[2] >= ext[1] * 0.8 else 1
        across = 0 if up == 1 or ext[0] >= ext[1] else 1
    else:
        # Quadruped, serpent, vehicle, walker: the longer horizontal axis is
        # "up" along the body, the other is across.
        across, up = (0, 1) if ext[1] >= ext[0] else (1, 0)
    tby = {o["name"]: o for o in plan["objects"]}
    objects = []
    for p in parts:
        center = [(a + b) / 2 for a, b in zip(p["lo"], p["hi"])]
        size = [b - a for a, b in zip(p["lo"], p["hi"])]
        objects.append({"name": p["name"], "part": p["name"], "file": p["file"], "shape": "mesh",
                        "center": [round(v, 2) for v in center], "size": [round(v, 2) for v in size],
                        "_c": list(p.get("centroid") or center),
                        # Fallback weight is xy + yz + zx of the AABB, the
                        # three unique face areas, used when survey area is missing.
                        "_w": p.get("area") or size[0] * size[1] + size[1] * size[2] + size[0] * size[2]})
    owner = {p["name"]: p["owner"] for p in parts}
    touch = {}
    for c in contacts:
        touch[(c["a"], c["b"])] = c
        # Reverse lookup flips the axis so parent→child heading stays outward
        # from whichever unit the tree later treats as parent.
        touch[(c["b"], c["a"])] = {**c, "axis": [-v for v in c["axis"]]} if c.get("axis") else c

    def box_gap(a, b):
        # Euclidean gap between AABBs: zero on an axis when the boxes overlap.
        return math.sqrt(sum(max(0.0, abs(a["center"][i] - b["center"][i]) - (a["size"][i] + b["size"][i]) / 2) ** 2 for i in range(3)))

    def cost(ab):
        a, b = ab
        c = touch.get((a["file"], b["file"]))
        if owner[a["part"]] == owner[b["part"]]:
            return 1e9
        # Small centroid-distance term breaks ties between equally gapped pairs.
        near = 0.05 * math.dist(a["_c"], b["_c"])
        if not c:
            return box_gap(a, b) + near
        # touch is capped at 0.3 so a huge contact patch cannot dominate.
        # width/span * 100 rewards a wide seam. gap * 3 penalises separation.
        strength = min(c.get("touch", 0), 0.3) * 60 + c.get("width", 0) / span * 100
        return c["gap"] * 3 - strength + near

    cents = [o["_c"] for o in objects]
    middle = [sorted(c[i] for c in cents)[len(cents) // 2] for i in range(3)]
    if upright_body:
        # Aim the root search at the horizontal centre and 62% of the way up,
        # which is typically the chest rather than the head or feet.
        middle[across] = (lo[across] + hi[across]) / 2
        middle[up] = lo[up] + 0.62 * ext[up]

    def rootness(o):
        off = math.dist(o["_c"], middle) / span
        thin = min(o["size"]) / max(max(o["size"]), 1e-6)
        # Large area, not thin, and close to middle. The 8 and 4 in the
        # denominator make a modest offset drop the score quickly.
        return o["_w"] * (0.3 + thin) / (1 + 8 * off * off * 4)
    # Prefer an unpaired unit so a mirrored limb cannot become the torso.
    singles = [o for o in objects if list(owner.values()).count(owner[o["part"]]) == 1]
    root = max(singles or objects, key=rootness)

    joined, rest, links = [root], [o for o in objects if o is not root], []
    while rest:
        parent, child = min(((a, b) for a in joined for b in rest), key=cost)
        joined.append(child)
        rest.remove(child)
        links.append((parent, child))

    # Six or more units, or six or more original parts, is enough structure
    # to assign named roles. Fewer seams keep a family-default joint.
    detailed = len(parts) >= 6 or count >= 6
    general = {"humanoid": "ball", "mechanical": "swivel", "animorphic": "ball_hinge"}[plan["family"]]
    clo = [min(c[i] for c in cents) for i in range(3)]
    cext = [max(max(c[i] for c in cents) - clo[i], 1e-6) for i in range(3)]
    pnorm = lambda p: [(p[across] - clo[across]) / cext[across], (p[up] - clo[up]) / cext[up]]
    roles = {}
    if detailed and body == "biped":
        roles = _biped_roles(objects, root, across, up, plan.get("traits", []), links)
    elif detailed:
        # Match each fitted unit to the unused template name whose normalised
        # XY centre is closest. The root may only claim a Core template name.
        tc = [o["center"] for o in plan["objects"]]
        tlo = [min(c[i] for c in tc) for i in range(2)]
        text_ = [max(max(c[i] for c in tc) - tlo[i], 1e-6) for i in range(2)]
        tnorm = lambda n: [(tby[n]["center"][i] - tlo[i]) / text_[i] for i in range(2)]
        by_child = {e["child"]: e for e in plan["joints"]}
        by_parent = {e["object"]: e for e in plan["joints"]}
        free = set(tby)
        for o in [root] + [c for _, c in links]:
            if not free:
                break
            pool = [n for n in free if part_group(n) == "Core"] if o is root else list(free)
            n = min(pool or free, key=lambda n: math.dist(tnorm(n), pnorm(o["_c"])))
            free.discard(n)
            e = by_child.get(n) or by_parent.get(n)
            roles[id(o)] = (n, part_group(n), e["name"], e["joint"])
    names = {}

    def unique(table, name):
        table[name] = table.get(name, 0) + 1
        return name if table[name] == 1 else f"{name} {table[name]}"

    for o in objects:
        if id(o) in roles:
            o["name"], o["group"] = unique(names, roles[id(o)][0]), roles[id(o)][1]
        else:
            # Coarse colouring when roles were not assigned: high and central
            # is Head, low is Legs, far from centre is Arms.
            x, y = pnorm(o["_c"])
            o["group"] = ("Core" if o is root else "Head" if y > 0.75 and abs(x - 0.5) < 0.3 else
                          "Legs" if y < 0.35 else "Arms" if abs(x - 0.5) > 0.2 else "Extras")
    entries, used = [], {}
    named = {o["name"]: o for o in objects}
    for parent, child in links:
        # Contact strength alone can route the skeleton through clothing.
        if detailed and body == "biped":
            side, _, limb = child["name"].partition(" ")
            expected = {"head": "torso", "abdomen": "torso",
                        "pelvis": "abdomen" if "abdomen" in named else "torso"}.get(child["name"])
            if side in ("east", "west"):
                expected = {"upper arm": "torso", "forearm": side+" upper arm",
                            "hand": side+" forearm", "thigh": "pelvis" if "pelvis" in named else "torso",
                            "shin": side+" thigh", "foot": side+(" shin" if side+" shin" in named else " thigh")}.get(limb)
            if expected in named:
                parent = named[expected]
        hit = touch.get((parent["file"], child["file"])) or {}
        # Missing survey point: midpoint of the overlapping AABB interval.
        contact = hit.get("point") or [
            (max(parent["center"][i] - parent["size"][i] / 2, child["center"][i] - child["size"][i] / 2)
             + min(parent["center"][i] + parent["size"][i] / 2, child["center"][i] + child["size"][i] / 2)) / 2 for i in range(3)]
        axis = hit.get("axis") or [c - p for c, p in zip(child["_c"], parent["_c"])]
        norm = math.sqrt(sum(v * v for v in axis))
        axis = [round(v / norm, 3) for v in axis] if norm > 1e-9 else [0, 0, 1]
        role = roles.get(id(child))
        name, joint = (role[2], role[3]) if role and role[3] else (f"{child['name']} seam", general)
        if name in ("torso", "waist") and parent["name"] in ("torso", "abdomen"):
            axis = [0, 0, 0]
            axis[up] = -1 if child["_c"][up] < parent["_c"][up] else 1
        cardinal, vertical = _heading(axis)
        entry = make_entry(len(entries) + 1, unique(used, name), parent["name"], joint, cardinal, vertical, child["name"])
        entry["contact_mm"] = [round(v, 2) for v in contact]
        entry["axis"] = axis
        # Joint size: at least 4 mm, at most 18 mm, also limited by 10% of
        # span, 90% of seam width, and 60% of the second-smallest AABB side
        # of either part (the thinner usable thickness).
        limit = min(sorted(parent["size"])[1], sorted(child["size"])[1]) * 0.6
        if name in ("torso", "waist"):
            for part in (parent, child):
                if part["name"] == "abdomen":
                    limit = min(limit, .52 * part["size"][up])
        width = hit.get("width") or limit
        entry["auto_mm"] = round(max(4.0, min(18.0, span * 0.1, max(width, 4.0) * 0.9, max(limit, 4.0))), 1)
        entries.append(entry)
    for o in objects:
        del o["_c"], o["_w"]
    plan["reason"] += f". Fitted to {count} parts" + ("" if detailed else "; with so few parts each seam gets a general joint")
    plan.update(objects=objects, joints=entries, mode="parts", size_mm=round(span, 1))
    return plan


# ---------------------------------------------------------------- guidance

DIR_RE = re.compile(r"\b(north[\s-]?east|north[\s-]?west|south[\s-]?east|south[\s-]?west|north|south|east|west)(?:ern|ward)?\b", re.I)
VERT_RE = re.compile(r"(?<![\d.])(90|180)\s*(?:°|º|deg\b|degs\b|degrees?\b|-degree)|\b(?:at|to|vertical(?:ly)?|angle)\s+(90|180)\b(?!\s*(?:mm|cm|%))", re.I)
SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*mm\b", re.I)
REMOVE_RE = re.compile(r"\b(remove|delete|drop|no|without|get rid of|take off|fuse|eliminate)\b", re.I)


def parse_vertical(text):
    """90 or 180 from a clause, or None. Also accepts toward/away camera phrasing."""
    m = VERT_RE.search(text)
    if m:
        return int(m.group(1) or m.group(2))
    low = text.lower()
    if re.search(r"\b(toward|towards|facing) (the )?(default )?camera\b|\b(top|upper) (face|surface|side)\b|\bpointing up\b|\bupward", low):
        return 90
    if re.search(r"\baway from (the )?(default )?camera\b|\b(bottom|underside|lower) (face|surface|side)\b|\bunderside\b|\bpointing down\b|\bdownward", low):
        return 180
    return None


def parse_cardinal(text):
    """First cardinal or diagonal named in text, or ""."""
    m = DIR_RE.search(text)
    return normalize_cardinal(m.group(1)) if m else ""


def _strip_dirs(text):
    """Remove cardinal words so an added-object name does not keep 'east'."""
    return DIR_RE.sub(" ", text)


def _words(text):
    """Token list with feet→foot and a crude trailing-s stem (not ss)."""
    out = []
    for w in re.findall(r"[a-z0-9]+", _norm(text)):
        w = {"feet": "foot"}.get(w, w)
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def _mentions(text, names):
    """Names mentioned in text, best first. Returns [(score, position, name)]."""
    # Full token match scores 10+length. Matching only the non-cardinal core
    # (so "knee" hits "west knee") scores 5+length. Results keep the best
    # score, or any full match, sorted by position then score.
    words = _words(text)
    hits = []
    for name in names:
        target = _words(name)
        if not target:
            continue
        core = [w for w in target if w not in CARDINALS] or target
        if all(w in words for w in target):
            hits.append((10 + len(target), min(words.index(w) for w in core), name))
        elif core != target and all(w in words for w in core):
            hits.append((5 + len(core), min(words.index(w) for w in core), name))
    if not hits:
        return []
    best = max(h[0] for h in hits)
    return sorted([h for h in hits if h[0] >= 10 or h[0] == best], key=lambda h: (h[1], -h[0]))


def _added_object(text):
    """Guess an accessory name from add/attach/needs phrasing, or ""."""
    clean = VERT_RE.sub(" ", text)
    clean = SIZE_RE.sub(" ", clean)
    patterns = [
        r"\bneeds?\s+(?:an?\s+|the\s+)?(.+?)\s+(?:to be\s+)?(?:added|attached|mounted)\b",
        r"\b(?:add|attach|mount|put|place|give it)\s+(?:an?\s+|the\s+|some\s+)?(.+?)(?:\s+(?:to|on|onto|at|facing|pointing|toward|towards)\b|[.,;]|$)",
        r"\bneeds?\s+(?:an?|the)\s+(.+?)(?:[.,;]|$)",
    ]
    for pattern in patterns:
        m = re.search(pattern, clean, re.I)
        if m:
            thing = re.sub(r"\b(object|new|there|also)\b", " ", _strip_dirs(m.group(1)), flags=re.I)
            thing = " ".join(thing.split()).strip(" -")
            if thing and thing.lower() not in {"it", "one", "that", "this"} and len(thing) < 40:
                return thing
    return ""


def split_clauses(text):
    """Split guidance on punctuation and conjunctions such as while/then/and."""
    parts = re.split(r"[;\n]+|(?<=[a-z0-9)])\.\s+|,?\s+\b(?:while|whereas|and then|then|but)\b\s*|,\s*(?:and\s+)?|\s+and\s+(?=(?:the\s+)?(?:north|south|east|west|add|remove|change|make|replace|use|put|attach)\w*)",
                     str(text or ""), flags=re.I)
    return [p.strip(" .") for p in parts if p and p.strip(" .")]


def next_index(plan):
    """Next unused jN index, also considering plan['seq'] after removals."""
    nums = [int(e["id"][1:]) for e in plan["joints"] if re.fullmatch(r"j\d+", e.get("id", ""))]
    return max([plan.get("seq", 0), *nums]) + 1


def _new(plan, *args, **kwargs):
    """Allocate the next id, append a make_entry result, return the entry."""
    index = next_index(plan)
    plan["seq"] = index
    entry = make_entry(index, *args, **kwargs)
    plan["joints"].append(entry)
    return entry


def entry_label(e):
    """One-line description of a joint, pin, note or added object."""
    if e["kind"] == "note":
        at = ", ".join(f"{v:g}" for v in e["pin_mm"])
        return f"{e['name']}: note on {e['object']} at ({at}) mm ({describe_placement(e['cardinal'], e['vertical'])}): \"{e['note']}\""
    what = JOINT_BY_ID[e["joint"]]["name"] if e["kind"] == "joint" else f"add {e['add']}"
    size = f", {e['size_mm']:g} mm" if e.get("size_mm") else ""
    if e.get("pin_mm"):
        at = ", ".join(f"{v:g}" for v in e["pin_mm"])
        note = f' Note: "{e["note"]}"' if e.get("note") else ""
        return f"{e['name']}: {what} pinned on {e['object']} at ({at}) mm, {describe_heading(e['cardinal'], e['vertical'])}{size}.{note}"
    both = ", both sides" if e.get("mirror") else ""
    return f"{e['name']}: {what} on {e['object']} ({describe_placement(e['cardinal'], e['vertical'])}{size}{both})"


def describe_heading(cardinal="", vertical=None):
    """Short heading phrase for pin labels."""
    if vertical:
        return "pointing up at 90°" if vertical == 90 else "pointing down at 180°"
    return f"pointing {cardinal}"


def parse_pin(note="", joint="", cardinal="", vertical=None, fallback=None):
    """Resolve a pin's joint and heading. Explicit choices win over words in the note.

    joint="note" records a plain edit note with no joint.
    """
    # Returns a spec dict consumed by add_pin. Size is the first N mm in the
    # note. If heading is still missing, fallback (usually locate()) is used,
    # then vertical 90. A vertical heading clears cardinal.
    note = " ".join(str(note or "").split())[:300]
    if joint == "note":
        if not note:
            raise ValueError("Write a note for this pin")
        fallback = fallback or {}
        cardinal = normalize_cardinal(cardinal) or fallback.get("cardinal") or ""
        vertical = normalize_vertical(vertical) or (None if cardinal else fallback.get("vertical") or 90)
        return {"joint": "", "kind": "note", "cardinal": cardinal, "vertical": vertical, "note": note, "size_mm": None}
    found = find_joints(note)
    if not joint and not found:
        raise ValueError("Choose a joint or name one in the note, such as \"ratchet joint facing east\"")
    joint = resolve_joint(joint) if joint else found[0][1]
    cardinal, vertical = normalize_cardinal(cardinal), normalize_vertical(vertical)
    if not cardinal and not vertical:
        cardinal, vertical = parse_cardinal(note), parse_vertical(note)
    if not cardinal and not vertical and fallback:
        cardinal, vertical = fallback.get("cardinal") or "", fallback.get("vertical")
    if not cardinal and not vertical:
        vertical = 90
    if vertical:
        cardinal = ""
    size = SIZE_RE.search(note)
    return {"joint": joint, "cardinal": cardinal, "vertical": vertical, "note": note,
            "size_mm": float(size.group(1)) if size else None}


def add_pin(plan, obj, point, spec, size=None):
    """Append a pin entry at an XYZ point in draft millimetres.

    Mutates plan pins counter and joints. Point must be three finite numbers.
    """
    point = [round(float(v), 2) for v in point]
    if len(point) != 3 or not all(math.isfinite(v) for v in point):
        raise ValueError("A pin needs an X, Y, Z point")
    number = plan.get("pins", 0) + 1
    plan["pins"] = number
    entry = _new(plan, f"pin {number}", obj, spec["joint"], spec["cardinal"], spec["vertical"], source="user",
                 size=_size(size or spec.get("size_mm")), kind=spec.get("kind", "joint"))
    entry["pin_mm"] = point
    entry["note"] = spec.get("note", "")
    return entry


def apply_edit(plan, edit):
    """Apply one structured edit and return a short description."""
    # ops: add, remove, update. add needs a known object and a heading.
    # update may change joint, heading, size or note. Seam joints keep
    # contact_mm and only rotate axis; mirrored axes flip on the dominant
    # XY separation. Pins keep pin_mm. Changing heading on a non-seam,
    # non-pin entry drops contact_mm.
    op = edit.get("op")
    entries = plan["joints"]
    names = [o["name"] for o in plan["objects"]]
    if op == "add":
        obj = edit.get("object") or (names[0] if names else "")
        if obj not in names:
            raise ValueError(f"Unknown object '{obj}'")
        cardinal, vertical = normalize_cardinal(edit.get("cardinal")), normalize_vertical(edit.get("vertical"))
        direction_vector(cardinal, vertical)
        size = _size(edit.get("size_mm"))
        where = cardinal or ("top" if vertical == 90 else "bottom")
        if edit.get("add"):
            thing = " ".join(str(edit["add"]).split())[:40]
            entry = _new(plan, f"{thing} on {obj}", obj, "", cardinal, vertical, source="user", size=size, kind="object", add=thing)
        else:
            joint = resolve_joint(edit.get("joint"))
            entry = _new(plan, edit.get("name") or f"{obj} {where}", obj, joint, cardinal, vertical,
                         edit.get("child") or "", source="user", size=size)
        return "Added " + entry_label(entry)
    entry = next((e for e in entries if e["id"] == edit.get("id")), None)
    if not entry:
        raise ValueError("Unknown joint in this draft")
    if op == "remove":
        plan["seq"] = next_index(plan) - 1
        entries.remove(entry)
        return f"Removed {entry['name']}"
    if op == "update":
        if edit.get("joint"):
            entry["joint"] = resolve_joint(edit["joint"])
            entry["kind"], entry["add"] = "joint", ""
        if "cardinal" in edit or "vertical" in edit:
            cardinal = normalize_cardinal(edit.get("cardinal", entry["cardinal"]))
            vertical = normalize_vertical(edit.get("vertical", entry["vertical"]))
            direction_vector(cardinal, vertical)
            if (cardinal, vertical) != (entry["cardinal"], entry["vertical"]):
                for site in [entry, *entry.get("mirror", [])]:
                    site.pop("x_axis", None)
                    if not entry.get("child"):
                        site.pop("axis", None)
                if entry.get("contact_mm") and entry.get("axis"):
                    # A seam between real parts stays put; only its heading changes.
                    entry["axis"] = list(direction_vector(cardinal, vertical))
                    for m in entry.get("mirror") or []:
                        flip = 0 if abs(m["contact_mm"][0] - entry["contact_mm"][0]) >= abs(m["contact_mm"][1] - entry["contact_mm"][1]) else 1
                        m["axis"] = [-v if i == flip else v for i, v in enumerate(entry["axis"])]
                else:
                    entry.pop("contact_mm", None)
                if entry.get("pin_mm"):
                    # A pin keeps its spot; only its heading changes.
                    if "cardinal" in edit and "vertical" not in edit and cardinal:
                        vertical = None
                    elif vertical:
                        cardinal = ""
            entry["cardinal"], entry["vertical"] = cardinal, vertical
        if "size_mm" in edit:
            entry["size_mm"] = _size(edit["size_mm"])
            for side in entry.get("mirror", []):
                side.pop("size_mm", None)
        if "position_mm" in edit:
            point = [round(float(v), 2) for v in edit["position_mm"]]
            if len(point) != 3 or not all(math.isfinite(v) for v in point):
                raise ValueError("A joint position needs finite X, Y and Z millimetres")
            previous = entry.get("pin_mm") or entry.get("contact_mm")
            if entry.get("pin_mm"):
                entry["pin_mm"] = point
            else:
                entry["contact_mm"] = point
                entry["adjusted"] = True
                if previous and entry.get("mirror"):
                    delta = [point[i] - previous[i] for i in range(3)]
                    flip = max(range(3), key=lambda i: abs((entry["mirror"][0].get("contact_mm") or previous)[i] - previous[i]))
                    for mirror in entry["mirror"]:
                        if mirror.get("contact_mm"):
                            mirror["contact_mm"] = [round(mirror["contact_mm"][i] + (-delta[i] if i == flip else delta[i]), 2) for i in range(3)]
                            mirror["adjusted"] = True
        if "note" in edit:
            entry["note"] = " ".join(str(edit["note"] or "").split())[:300]
        entry["source"] = "user"
        return "Updated " + entry_label(entry)
    raise ValueError("Unknown edit")


def _size(value):
    """None for empty/zero, else a millimetre size in [3, 60]."""
    if value in (None, "", 0):
        return None
    size = float(value)
    if not 3 <= size <= 60:
        raise ValueError("Joint size must be between 3 and 60 mm")
    return size


def apply_guidance(plan, text, focus=""):
    """Interpret plain guidance. Returns (changes, unparsed_clauses)."""
    # Each clause is parsed for direction, size, joint names and object
    # names. Joint aliases are scrubbed before object matching so "wheel"
    # does not select a wheel object. "east knee" can name one side of a
    # pair; if the clause is not "east end/side of ...", the cardinal is
    # then cleared so it is treated as a name, not a placement.
    # Order of attempts: remove, add accessory, update named joints, add or
    # replace a placed joint, swap one joint type for another, retarget all
    # joints on named objects. Failures append the clause to unparsed.
    # Order matters because later branches are broader. Remove must run
    # first or "remove the west ankle" would be treated as a placement
    # update. Accessory add runs before named-joint update so "add a horn"
    # is not swallowed by a coincidental joint-name hit. Named-joint update
    # runs before placed add so "change the knees to ratchet" edits the
    # existing knees. Placed add/replace runs before the two-type swap so
    # "north end needs a swivel" creates a joint rather than converting
    # every swivel. The swap of joints[0]→joints[-1] runs before the
    # all/every retarget, which would otherwise rewrite every joint.
    changes, unparsed = [], []
    names = [o["name"] for o in plan["objects"]]
    # focus is the UI-selected object. Later clauses reuse current after a
    # successful add so "add a horn" then "make it 8 mm" can stay on it.
    current = focus if focus in names else ""
    for clause in split_clauses(text):
        cardinal, vertical = parse_cardinal(clause), parse_vertical(clause)
        size_m = SIZE_RE.search(clause)
        size = float(size_m.group(1)) if size_m else None
        joints = [k for _, k in find_joints(clause)]
        # Hide the requested joint words so "hip bar" or "wheel" does not select an object.
        # Only multi-word aliases and the four short tokens swivel/hinge/
        # pivot/ball are scrubbed. Other single-word aliases stay, because
        # they are less likely to collide with object names.
        scrub = _norm(clause)
        for alias, _ in ALIASES:
            if " " in alias or alias in {"swivel", "hinge", "pivot", "ball"}:
                scrub = re.sub(r"(?<![a-z0-9])" + re.escape(alias) + r"s?(?![a-z0-9])", " ", scrub)
        obj_hits = _mentions(scrub, names)
        joint_hits = _mentions(scrub, [e["name"] for e in plan["joints"]])
        # "east knee" names one side of a mirrored pair.
        # Score >= 10 means a full token match from _mentions. The negative
        # lookahead keeps "east end of the head" as a placement, not a name.
        sided = [h for h in joint_hits + obj_hits if h[0] >= 10 and cardinal and h[2].startswith(cardinal)]
        if sided and not re.search(r"(north|south|east|west)\w*\s+(end|side|face|edge|of|tip|corner)", clause, re.I):
            cardinal = ""
        try:
            if obj_hits:
                top = max(h[0] for h in obj_hits)
                objs = [h[2] for h in obj_hits if h[0] == top]
            else:
                objs = []
            targets = []
            if joint_hits:
                top = max(h[0] for h in joint_hits)
                wanted = {h[2] for h in joint_hits if h[0] == top}
                targets = [e for e in plan["joints"] if e["name"] in wanted]
            # "drop hip" / "drop-down" must not count as remove, because
            # REMOVE_RE includes the word drop.
            removing = bool(REMOVE_RE.search(clause)) and not re.search(r"drop[\s-]?down|drop hip", clause, re.I)
            placed = bool(cardinal or vertical)

            if removing:
                if not targets:
                    # No named joint: collect seams that touch the named
                    # objects, then filter by heading and catalog id.
                    pool = [e for e in plan["joints"] if not objs or e["object"] in objs or e["child"] in objs]
                    if placed:
                        pool = [e for e in pool if (not cardinal or e["cardinal"] == cardinal) and (not vertical or e["vertical"] == vertical)]
                        if not objs and current:
                            pool = [e for e in pool if e["object"] == current] or pool
                    if joints:
                        pool = [e for e in pool if e["joint"] in joints]
                    # A bare "remove" with no object, joint or heading is
                    # refused rather than deleting the whole draft.
                    targets = pool if (placed or joints or objs) else []
                if not targets:
                    unparsed.append(clause)
                    continue
                changes += [apply_edit(plan, {"op": "remove", "id": e["id"]}) for e in targets]
                continue

            # Accessory names are guessed only when the clause names no
            # catalog joint, so "add a hinge" stays a joint add.
            thing = "" if joints else _added_object(clause)
            if thing and placed and not (targets and size):
                # targets and size together means the user is resizing a
                # named joint, not adding a new accessory.
                obj = objs[0] if objs else current or _default_object(plan)
                changes.append(apply_edit(plan, {"op": "add", "object": obj, "add": thing, "cardinal": cardinal, "vertical": vertical, "size_mm": size}))
                current = obj
                continue

            explicit_add = bool(re.search(r"\b(add|attach|another|new|extra|install|mount)\b", clause, re.I))
            if targets and not (explicit_add and placed) and (joints or size or placed):
                # A joint named after its object ("tail") with a direction is a new placement on that object.
                # Skip the update when the named "joint" is actually an
                # object name, a heading is present, a catalog id is named,
                # and the clause is not a move/turn/rotate verb.
                if not (placed and objs and not re.search(r"\b(move|turn|rotate|point|face|orient|shift)\w*", clause, re.I)
                        and all(t["name"] in names or t["child"] in objs for t in targets) and joints):
                    for e in targets:
                        edit = {"op": "update", "id": e["id"]}
                        if joints:
                            # Last named catalog id wins: "change hinge to ratchet".
                            edit["joint"] = joints[-1]
                        if size:
                            edit["size_mm"] = size
                        if placed:
                            edit["cardinal"], edit["vertical"] = cardinal, vertical
                        changes.append(apply_edit(plan, edit))
                    continue

            if joints and placed:
                for obj in (objs or [current or _default_object(plan)]):
                    same = [e for e in plan["joints"] if e["object"] == obj and e["cardinal"] == cardinal and e["vertical"] == vertical and e["kind"] == "joint"]
                    if same and not explicit_add:
                        # Same object and heading already has a joint: replace
                        # its type unless the user said add/another/new.
                        edit = {"op": "update", "id": same[0]["id"], "joint": joints[-1]}
                        if size:
                            edit["size_mm"] = size
                        changes.append(apply_edit(plan, edit))
                    else:
                        changes.append(apply_edit(plan, {"op": "add", "object": obj, "joint": joints[-1], "cardinal": cardinal, "vertical": vertical, "size_mm": size}))
                    current = obj
                continue

            if len(joints) > 1 and re.search(r"\b(replace|swap|change|switch|convert)\w*", clause, re.I):
                # "replace hinges with ratchets": joints[0] is the old type,
                # joints[-1] is the new type, applied to every matching entry.
                pool = [e for e in plan["joints"] if e["joint"] == joints[0]]
                if pool:
                    changes += [apply_edit(plan, {"op": "update", "id": e["id"], "joint": joints[-1]}) for e in pool]
                    continue
            if joints and (objs or re.search(r"\b(all|every|everything)\b", clause, re.I)):
                # Prefer joints whose child is a named object ("change the
                # knees"), then joints sitting on that object. kind joint
                # skips notes and accessories.
                pool = plan["joints"] if not objs else [e for e in plan["joints"] if e["child"] in objs] or [e for e in plan["joints"] if e["object"] in objs]
                pool = [e for e in pool if e["kind"] == "joint"]
                if pool:
                    changes += [apply_edit(plan, {"op": "update", "id": e["id"], "joint": joints[-1]}) for e in pool]
                    continue
        except ValueError as exc:
            unparsed.append(f"{clause} ({exc})")
            continue
        unparsed.append(clause)
    return changes, unparsed


def _default_object(plan):
    """Largest object by AABB volume. Raises if the draft has no objects."""
    if not plan["objects"]:
        raise ValueError("This draft has no objects")
    return max(plan["objects"], key=lambda o: o["size"][0] * o["size"][1] * o["size"][2])["name"]


def plan_summary(plan, limit=40):
    """Multi-line summary for the agent and UI. Pins are listed first."""
    if not plan:
        return ""
    lines = [f"Joint draft r{plan.get('revision', 1)}: {plan['family']} ({plan['body_plan']}), {plan['size_mm']:g} mm. {plan.get('reason', '')}"]
    ordered = sorted(plan["joints"], key=lambda e: not e.get("pin_mm"))
    for e in ordered[:limit]:
        lines.append(f"- [{e['id']}] {entry_label(e)}")
    return "\n".join(lines)


def catalog_summary():
    """Compact 'id (uses)' list for prompts."""
    return "; ".join(f"{j['id']} ({j['uses']})" for j in JOINTS)


ARTICULATION_RE = re.compile(r"\b(articulat\w*|joints?|jointed|posable|poseable|action figure|humanoid|animorphic|sub[ -]?frames?)\b", re.I)
