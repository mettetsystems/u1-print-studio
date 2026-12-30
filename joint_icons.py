"""Small articulation-chart style illustrations for each joint in the catalog."""
# Role: SVG thumbnails for the Joints tab and GET /joints/<id>.svg. Keys of
# ICONS must match joint_catalog.JOINT_BY_ID; test_joints.py asserts that
# every catalog id has an icon and that icon_svg returns an <svg> document.
# These drawings are schematic, not the Manifold geometry in joint_build.py.
# Canvas is 120×120 user units, Y down (SVG). Grey fills are body parts,
# near-black fills are joint hardware, red strokes are motion arrows.
import math

K = "#1c1c1c"      # joint hardware
G = "url(#g)"      # body parts
R = "#d62828"      # motion
W = "#f4f4f2"      # icon background / pin holes


# ---------------------------------------------------------------- SVG primitives

def body(x, y, w, h, r=8):
    """Rounded rectangle for a body part. x,y is the top-left in SVG units."""
    # Fill is the shared grey gradient G. Stroke #8a8a8a matches gpath so
    # body rectangles and custom body paths read as the same material.
    # Default corner radius 8 is large enough to look like a limb end at
    # the 120 px icon size.
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{G}" stroke="#8a8a8a" stroke-width="1"/>'


def rect(x, y, w, h, r=2, f=K):
    """Filled rectangle, default hardware colour. Used for pins, plates, bars."""
    # Default fill K is near-black hardware. Callers pass "#5d5d5d" for a
    # mid-grey block that sits inside a body, as butterfly and drop_hip do.
    # Default rx=2 keeps pins slightly rounded without looking like body().
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{f}"/>'


def circ(x, y, r, f=K):
    """Filled circle. Default hardware colour; pass W for a pin hole."""
    # Used for balls, pin heads and wheel hubs. hole() is the light variant.
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{f}"/>'


def hole(x, y, r=3.2):
    """Light disc that reads as a pin hole through dark hardware."""
    # 3.2 user units is the default bore drawn on hinge, disc and rocker
    # icons. Larger holes (disc_hinge 6, ratchet 5) pass an explicit radius.
    return circ(x, y, r, W)


def path(d, f=K, extra=""):
    """Filled SVG path. extra is inserted as raw attributes (already a string)."""
    # extra is concatenated after fill, so callers must include a leading
    # space if they pass attributes. gpath uses that for the body stroke.
    return f'<path d="{d}" fill="{f}" {extra}/>'


def gpath(d):
    """Body-coloured path with the same grey stroke as body()."""
    # Used when a body part is not a rounded rectangle: cups, saddles,
    # snap housings, dovetail channels.
    return path(d, G, 'stroke="#8a8a8a" stroke-width="1"')


def line(d, c=R, w=2.4, arrow=True, both=False):
    """Motion stroke. arrow adds an end marker; both adds a start marker too."""
    # Default colour R is the red motion arrow. four_bar and living_hinge
    # pass K and arrow=False to draw structural links instead of motion.
    # Marker id "a" is defined once in DEFS and reused by every icon.
    m = ' marker-end="url(#a)"' if arrow else ""
    m += ' marker-start="url(#a)"' if both else ""
    return f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linecap="round"{m}/>'


def spin(x, y, rx=22, ry=6):
    """Flattened ellipse arc suggesting rotation about a vertical axis."""
    # Arc from (x-rx, y) to (x+rx, y-1) with radii rx, ry. The 1 mm Y nudge
    # on the end point keeps the SVG arc from collapsing to a straight line.
    # large-arc=1 and sweep=0 draw the long way around the flattened ellipse.
    return line(f"M{x - rx} {y} A{rx} {ry} 0 1 0 {x + rx} {y - 1}")


def swing(x, y, r=26, a0=-50, a1=50):
    """Double-headed arc from angle a0 to a1, 0° pointing up the page.

    Angles are degrees. The large-arc flag is set when the sweep exceeds 180°.
    """
    # 0° is up the page because SVG Y grows downward: y - r*cos(a). Positive
    # angles swing toward +X. both=True puts arrowheads on both ends so the
    # joint reads as able to move either way.
    pt = lambda a: (x + r * math.sin(math.radians(a)), y - r * math.cos(math.radians(a)))
    (x0, y0), (x1, y1) = pt(a0), pt(a1)
    return line(f"M{x0:.1f} {y0:.1f} A{r} {r} 0 {1 if a1 - a0 > 180 else 0} 1 {x1:.1f} {y1:.1f}", both=True)


def rot(a, x, y, inner):
    """Rotate an SVG fragment by a degrees about (x, y)."""
    # Used to pose a child limb at a typical bend: hinge 35°, ball_hinge 25°,
    # drop_hip -30°. The pivot is usually the pin centre.
    return f'<g transform="rotate({a} {x} {y})">{inner}</g>'


def cup(x, y, r=13):
    """Body socket opening downward around (x, y)."""
    # Outer wall, inner cavity and a retaining lip so the ball reads as captured.
    # o = r+9 is the outer half-width. i = r+2 is the cavity radius.
    # lip = 0.8*i pinches the opening; low = 0.6*i is how far the mouth
    # drops below the ball centre. The -4 on the top edge lifts the cup.
    o, i = r + 9, r + 2
    lip = round(i * 0.8, 1)
    low = round(i * 0.6, 1)
    return gpath(f"M{x - o} {y - o - 4} H{x + o} V{y + low} H{x + lip} A{i} {i} 0 1 0 {x - lip} {y + low} H{x - o} Z")


def gear(x, y, r, n=12):
    """Toothed polygon for the ratchet icon. n teeth, 4 samples per tooth."""
    # Default 12 teeth matches the Manifold ratchet builder's tooth count.
    # Samples 1 and 2 of each group of 4 sit on the outer radius r; 0 and 3
    # sit on 0.8*r, giving each tooth a flat top rather than a sharp spike.
    pts = []
    for i in range(n * 4):
        a = 2 * math.pi * i / (n * 4)
        # Two of every four samples sit on the outer radius so each tooth has width.
        rr = r if i % 4 in (1, 2) else r * 0.8
        pts.append(f"{x + rr * math.cos(a):.1f},{y + rr * math.sin(a):.1f}")
    return f'<polygon points="{" ".join(pts)}" fill="{K}"/>'


# ---------------------------------------------------------------- catalog drawings
# Each value is an SVG fragment in the 120×120 viewBox. Order follows the
# catalog families only loosely; lookup is by joint id.

ICONS = {
    "ball": cup(60, 46, 14) + body(44, 86, 32, 24) + rect(55, 56, 10, 34) + circ(60, 48, 13) + swing(60, 48, 40, 105, 145) + swing(60, 48, 40, 215, 255),
    "double_ball": cup(60, 34, 10) + rot(180, 60, 60, cup(60, 34, 10)) + rect(56, 34, 8, 52) + circ(60, 35, 10) + circ(60, 85, 10) + swing(60, 60, 38, 60, 120),
    "ball_hinge": body(30, 76, 60, 32) + rect(44, 70, 32, 12, 3) + rot(25, 60, 66, rect(56, 36, 8, 30) + circ(60, 32, 12) + circ(60, 66, 14) + hole(60, 66)) + swing(60, 66, 56, -30, 5) + spin(75, 30, 20, 5),
    "ball_chain": "".join(rot(a, x, y, rect(x - 3, y - 4, 6, 22) + path(f"M{x - 11} {y + 12} h22 v12 a11 11 0 0 1 -22 0z")) + circ(x, y, 8) for x, y, a in ((34, 26, -35), (52, 50, -20), (62, 78, -5))) + circ(64, 106, 7) + swing(60, 60, 44, 40, 110),
    "hinge": body(42, 70, 36, 40) + rot(35, 60, 64, body(46, 14, 28, 50) + rect(53, 40, 14, 26)) + circ(60, 64, 13) + hole(60, 64, 4) + swing(60, 64, 44, -40, 5),
    "double_hinge": body(40, 82, 34, 30) + rot(60, 57, 44, body(42, 4, 30, 42)) + rect(45, 32, 24, 58, 12) + hole(57, 44, 4) + hole(57, 78, 4) + swing(57, 78, 50, -55, -10),
    "disc_hinge": body(28, 62, 64, 44, 14) + rect(54, 18, 12, 40) + circ(60, 62, 20) + hole(60, 62, 6) + swing(60, 62, 50, -35, 35),
    "swivel_hinge": body(36, 84, 48, 28) + rect(54, 66, 12, 26) + rect(46, 62, 28, 8) + rot(-30, 60, 52, body(48, 8, 24, 40) + rect(54, 36, 12, 18)) + circ(60, 52, 12) + hole(60, 52) + spin(60, 78, 26, 6) + swing(60, 52, 36, 5, 60),
    "butterfly": body(14, 30, 50, 64, 10) + rect(40, 44, 26, 36, 0, "#5d5d5d") + rot(-20, 50, 62, rect(50, 50, 34, 24, 6) + rect(80, 57, 14, 10) + circ(96, 62, 10)) + circ(50, 62, 12) + hole(50, 62, 4) + swing(50, 62, 60, 40, 100),
    "rocker": body(42, 8, 36, 40) + rot(-12, 60, 62, gpath("M26 100 V82 Q30 72 46 72 H74 Q100 76 104 100 Z") + rect(52, 60, 16, 18)) + circ(60, 60, 12) + hole(60, 60) + swing(60, 60, 50, 155, 205),
    "ratchet": body(40, 76, 40, 36) + rot(30, 60, 60, rect(53, 14, 14, 46) + body(46, 8, 28, 22, 6)) + gear(60, 60, 22) + hole(60, 60, 5) + path("M28 96 L30 70 L42 66 L38 96Z") + swing(60, 60, 40, 75, 125),
    "drop_hip": body(16, 22, 60, 50, 12) + rect(40, 44, 26, 30, 4, "#5d5d5d") + rot(-30, 52, 52, rect(46, 50, 12, 34) + circ(52, 86, 12)) + circ(52, 52, 10) + hole(52, 52) + line("M96 52 V92"),
    "swivel": body(40, 14, 40, 40, 10) + body(40, 70, 40, 40, 10) + rect(55, 52, 10, 20) + rect(50, 58, 20, 7, 3) + spin(60, 62, 34, 9),
    "universal": body(14, 44, 26, 32, 6) + rect(36, 40, 26, 8) + rect(36, 72, 26, 8) + body(84, 46, 26, 28, 6) + rect(62, 54, 26, 12) + circ(62, 60, 12, "#555") + rect(59, 38, 6, 44, 2) + circ(62, 60, 5) + swing(62, 60, 40, -35, 35) + swing(62, 60, 40, 145, 215),
    "saddle": gpath("M26 108 V66 Q60 100 94 66 V108Z") + path("M36 44 H84 V58 Q60 88 36 58Z") + body(44, 14, 32, 34, 6) + swing(60, 60, 46, -75, -35) + swing(60, 60, 46, 35, 75),
    "slider": body(14, 40, 56, 40, 5) + rect(30, 52, 42, 16, 0, "#5d5d5d") + rect(40, 55, 56, 10) + rect(94, 44, 12, 32, 3) + line("M74 28 H108", both=True),
    "four_bar": body(12, 30, 18, 64, 4) + body(88, 18, 18, 64, 4) + line("M26 44 L92 30", K, 9, False) + line("M26 80 L92 66", K, 9, False) + "".join(hole(x, y) for x, y in ((26, 44), (92, 30), (26, 80), (92, 66))) + line("M60 104 Q72 96 70 82", both=True),
    "screw": rect(50, 14, 20, 92, 3) + "".join(line(f"M48 {y + 6} L72 {y}", W, 3, False) for y in range(20, 104, 11)) + gpath("M32 50 H88 L94 62 L88 74 H32 L26 62Z") + spin(60, 30, 26, 7) + line("M104 76 V48", both=True),
    "wheel_axle": body(12, 36, 24, 48, 5) + rect(34, 55, 70, 10) + rect(100, 50, 8, 20, 3) + f'<ellipse cx="70" cy="60" rx="18" ry="36" fill="{G}" stroke="#8a8a8a"/>' + f'<ellipse cx="70" cy="60" rx="8" ry="16" fill="{K}"/>' + rect(76, 55, 26, 10) + line("M56 18 A24 44 0 0 0 56 102"),
    "living_hinge": body(12, 64, 44, 22, 4) + line("M54 75 Q66 75 72 64", K, 4, False) + rot(-50, 72, 66, body(70, 56, 44, 22, 4)) + swing(60, 75, 50, -20, 15),
    "t_crotch": gpath("M30 14 H90 V62 Q60 84 30 62Z") + f'<ellipse cx="60" cy="30" rx="12" ry="9" fill="none" stroke="{R}" stroke-width="4"/>' + rect(55, 36, 10, 50) + rect(26, 82, 68, 12, 6) + body(18, 76, 18, 36, 8) + body(84, 76, 18, 36, 8),
    "peg": body(34, 12, 52, 40, 6) + rect(52, 30, 16, 23, 0, "#5d5d5d") + body(34, 84, 52, 26, 6) + path("M53 86 V66 L56 62 H64 L67 66 V86Z") + line("M100 86 V60"),
    "snap": gpath("M30 12 H90 V58 H70 V46 H76 V30 H44 V46 H50 V58 H30Z") + body(34, 92, 52, 20, 5) + path("M50 94 V76 H46 L53 64 H57 V94Z M70 94 V76 H74 L67 64 H63 V94Z") + line("M102 94 V68"),
    "c_clip": body(44, 84, 32, 28, 5) + rect(54, 70, 12, 18) + path("M44 30 A26 26 0 1 0 76 30 L70 40 A15 15 0 1 1 50 40Z") + f'<circle cx="60" cy="52" r="11" fill="{G}" stroke="#8a8a8a"/>' + line("M60 8 V24"),
    "dovetail": gpath("M20 14 H100 V60 H74 L82 36 H38 L46 60 H20Z") + body(20, 92, 80, 18, 3) + path("M48 94 L42 72 H78 L72 94Z") + line("M60 70 V44"),
    "magnet": body(30, 12, 60, 36, 6) + body(30, 74, 60, 36, 6) + rect(46, 38, 28, 10, 1) + rect(46, 74, 28, 10, 1) + line("M52 68 V56 M68 68 V56") + line("M98 70 Q108 61 98 52", arrow=False),
}

# Shared gradient for body fills and the red arrow marker used by line().
DEFS = (f'<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#e2e2e0"/>'
        f'<stop offset="1" stop-color="#a9a9a7"/></linearGradient>'
        f'<marker id="a" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse">'
        f'<path d="M0 0 L10 5 L0 10z" fill="{R}"/></marker></defs>')


def icon_svg(kind):
    """Wrap one catalog drawing as a standalone 120×120 SVG document.

    Inputs: joint id that must exist in ICONS.
    Outputs: SVG string with xmlns, rounded background and DEFS.
    Side effects: none. Raises KeyError for an unknown kind.
    """
    # viewBox 0 0 120 120 matches the drawing coordinates used by every
    # helper. rx=10 on the background rect rounds the thumbnail. DEFS must
    # come first so url(#g) and url(#a) resolve inside the fragment.
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120" width="120" height="120">{DEFS}'
            f'<rect width="120" height="120" rx="10" fill="{W}"/>{ICONS[kind]}</svg>')
