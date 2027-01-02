# Prototype joint geometry, draft previews and joint placement on STL objects.
#
# Role: Manifold builders for every catalog id, plus the JSON worker that
# pod/joint_plan.py launches as `python joint_build.py job.json`. Catalog
# names, orientation language and the plan dict live in joint_catalog.py.
# Assembly of matched halves between separate parts lives in joint_assembly.py.
# Needs manifold3d and trimesh, so the pod runs this with the CAD interpreter
# when the current Python lacks manifold3d.
#
# Joint plan dict consumed here:
#   mode: "template" (blockout bodies) or "parts" (STL files).
#   objects: {name, center, size, shape, file, group, optional separate}.
#   joints: entries with object, child, kind (joint/object/note), joint,
#     cardinal, vertical, size_mm, optional pin_mm, contact_mm, axis, auto_mm,
#     add, mirror.
# Unit frame for builders: size 10 mm, z=0 on the attachment surface, +z out
# of the parent. build_joint scales that frame by size/10. World placement
# uses frame()/place() so +z follows the requested heading.
"""Prototype joint geometry, articulation draft previews and joint placement on STL objects."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import manifold3d as md
import trimesh

from joint_catalog import (BED_CENTER, JOINT_BY_ID, anchor_point, describe_placement,
                           direction_vector, resolve_joint)

M = md.Manifold
# Tessellation segments for cylinders and spheres. 32 is coarse enough for
# draft STLs and fine enough that sockets still print as round.
Q = 32


# ---------------------------------------------------------------- primitives (unit scale: size 10 mm)

def cyl(r, z0, z1, r2=None, x=0.0, y=0.0):
    """Z cylinder or cone from z0 to z1, optional XY offset. Units: mm."""
    # Q=32 tessellation segments. r2 defaults to r so the solid is a cylinder;
    # a smaller r2 makes a cone.
    return M.cylinder(z1 - z0, r, r if r2 is None else r2, Q).translate((x, y, z0))


def xcyl(r, x0, x1, y=0.0, z=0.0):
    """Cylinder along +X from x0 to x1. Used for hinge pins and forks."""
    return M.cylinder(x1 - x0, r, r, Q).rotate((0, 90, 0)).translate((x0, y, z))


def ycyl(r, y0, y1, x=0.0, z=0.0):
    """Cylinder along +Y from y0 to y1. Used for butterfly and drop-hip pins."""
    return M.cylinder(y1 - y0, r, r, Q).rotate((-90, 0, 0)).translate((x, y0, z))


def ball(r, x=0.0, y=0.0, z=0.0):
    """Sphere of radius r at (x, y, z)."""
    return M.sphere(r, Q).translate((x, y, z))


def box(x0, x1, y0, y1, z0, z1):
    """Axis-aligned box from min corner to max corner."""
    return M.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def union(*parts):
    """Manifold union of one or more solids."""
    return M.batch_boolean(list(parts), md.OpType.Add)


def hull(*parts):
    """Convex hull of the given solids. Used for rounded forks and links."""
    return M.batch_hull(list(parts))


# Each builder returns dict(male=, cut=, mates=[...]) in a 10 mm unit frame.
# z=0 is the attachment surface and +z points out of the object.

def _socket(r, z, c, top=None, outer=None):
    """Ball socket: outer cup minus a clearance sphere and a neck bore.

    r ball radius, z ball centre, c clearance. top/outer default from r.
    The parent or child that owns the socket gets this solid as a mate.
    """
    # Defaults: outer wall is ball radius + 1.6 mm; top sits 2.5 mm above
    # the ball. The cup starts 0.55*r below the ball centre so the retaining
    # lip wraps past the equator. Neck bore radius is 0.55*r.
    outer = outer or r + 1.6
    top = top if top is not None else z + r + 2.5
    body = cyl(outer, z - r * 0.55, top)
    return body - ball(r + c, z=z) - cyl(r * 0.55, z - r - 2, z)


def _stud(r, z, neck=None):
    """Ball on a short neck. Neck starts at z=-2 so it buries into the parent."""
    return union(cyl(neck or r * 0.5, -2, z), ball(r, z=z))


def _fork(gap, cheek, r, z, c, pin=1.2):
    """Two cheeks with a pin bore. gap is the inner span, cheek the wall."""
    # a is the inner half-gap, b the outer half-width including both cheeks.
    # Each cheek is a hull of a box and a cylinder so the pin boss is round.
    # Pin bore uses 0.4*c extra rather than full clearance, keeping the pin
    # snug in the parent while the tongue uses full c.
    a, b = gap / 2, gap / 2 + cheek
    side = lambda s: hull(box(min(s * a, s * b), max(s * a, s * b), -r, r, -2, z), xcyl(r, min(s * a, s * b), max(s * a, s * b), z=z))
    return union(side(1), side(-1), box(-b, b, -r, r, -2, 0.4)) - xcyl(pin + c * 0.4, -b - 1, b + 1, z=z)


def _tongue(gap, r, z, c, length=6, pin=1.2):
    """Single tongue that sits in a fork, with a pin bore and clearance c."""
    h = gap / 2 - c
    return hull(xcyl(r, -h, h, z=z), box(-h, h, -r * 0.8, r * 0.8, z, z + length)) - xcyl(pin + c, -h - 1, h + 1, z=z)


def _pin(half, z, pin=1.2, c=0.25):
    """Loose cross pin with a slightly larger head on the +X end."""
    return union(xcyl(pin, -half, half, z=z), xcyl(pin * 1.6, half + c, half + c + 0.8, z=z), xcyl(pin, half - 0.1, half + c + 0.1, z=z))


def _mushroom(r, z0, z1):
    """Peg with a flared head used by swivel, swivel_hinge and wheel_axle."""
    return union(cyl(r, z0, z1 - 1.5), cyl(r * 1.3, z1 - 1.6, z1 - 0.8), cyl(r * 1.3, z1 - 0.8, z1, r * 0.9))


def _mushroom_cut(r, z0, z1, c):
    """Clearance cavity that matches _mushroom, grown by c."""
    return union(cyl(r + c, z0 - 1, z1), cyl(r * 1.3 + c, z1 - 1.6 - c, z1 + c))


def _gear(r, teeth, x0, x1, z):
    """Star-polygon extrusion along X, centred at height z. Used by ratchet."""
    pts = []
    for i in range(teeth * 2):
        a = math.pi * i / teeth
        # Alternate outer r and 0.82*r so each tooth has a root. 2*teeth
        # samples give one peak and one valley per tooth.
        rr = r if i % 2 == 0 else r * 0.82
        pts.append((rr * math.cos(a), rr * math.sin(a)))
    return md.CrossSection([pts]).extrude(x1 - x0).rotate((0, 90, 0)).translate((x0, 0, z))


def _thread(r, length, pitch, depth):
    """Twisted extrusion of a cosine-modulated circle. Approximate screw, not a true helix profile."""
    n = 48
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        # Cosine modulation: radius varies from r-depth to r around the circle.
        rr = r - depth * (0.5 + 0.5 * math.cos(a))
        pts.append((rr * math.cos(a), rr * math.sin(a)))
    turns = length / pitch
    # 16 twist slices per turn. This is an approximate screw, not a true
    # helical thread profile, which is enough for a printable prototype.
    return md.CrossSection([pts]).extrude(length, int(turns * 16), 360 * turns)


def build_unit(kind, c=0.25):
    """Build one catalog joint in the 10 mm unit frame.

    Inputs: catalog id, clearance c in unit millimetres.
    Outputs: dict with optional male, optional cut, and mates list.
      male is unioned onto the parent. cut is subtracted from the parent.
      mates are the remaining pieces; joint_assembly.CHILD_PIECE says which
      mate is fused to the child. Unlisted kinds fuse mates[0] to the child.
    Side effects: none. Raises ValueError for an unknown kind.
    Frame: z=0 attachment, +z outward. Units: millimetres at size 10.
    """
    k = kind
    if k == "ball":
        # Parent gets the ball stud. Child gets mates[0], the retaining socket.
        return dict(male=_stud(3.5, 4.5), mates=[_socket(3.5, 4.5, c)])
    if k == "double_ball":
        # Parent is cut with a near socket. mates[0] is the loose barbell;
        # CHILD_PIECE 1 fuses mates[1], the far socket, onto the child.
        cut = union(ball(3 + c, z=-1.2), cyl(2.2, -1.2, 3))
        bar = union(ball(3, z=-1.2), ball(3, z=7.5), cyl(1.4, -1.2, 7.5))
        return dict(cut=cut, mates=[bar, _socket(3, 7.5, c)])
    if k == "ball_hinge":
        # Parent gets the fork. mates[0] disc and mates[1] pin stay loose;
        # CHILD_PIECE 2 fuses mates[2], the ball socket, onto the child.
        disc = union(xcyl(3.6, -1.6 + c, 1.6 - c, z=4.5), cyl(1.3, 4.5, 10.5), ball(2.8, z=11)) - xcyl(1.1 + c, -3, 3, z=4.5)
        return dict(male=_fork(3.2, 1.8, 3.6, 4.5, c, 1.1), mates=[disc, _pin(3.4, 4.5, 1.1, c), _socket(2.8, 11, c)])
    if k == "ball_chain":
        # Parent gets the first stud. mates are three stacked links; CHILD_PIECE
        # 2 fuses the last link onto the child, the first two stay loose.
        mates, z = [], 3.5
        for i in range(3):
            # Each link is a socket of radius 2.6. The first two also carry
            # a neck and ball for the next socket. Spacing is 8 mm in Z.
            link = _socket(2.6, z, c, top=z + 4, outer=4)
            if i < 2:
                link = union(link, cyl(1.3, z + 3.5, z + 8), ball(2.6, z=z + 8))
            mates.append(link)
            z += 8
        return dict(male=_stud(2.6, 3.5), mates=mates)
    if k == "hinge":
        # Parent gets the fork. Default CHILD_PIECE 0 fuses the tongue onto
        # the child; the pin stays loose hardware.
        # Tongue sits in a 3.6 mm gap. The extra box at z=9.5..13 is the
        # child-side pad that later unions onto the child part.
        tongue = union(_tongue(3.6, 3.5, 4.5, c), box(-3.6, 3.6, -3, 3, 9.5, 13))
        return dict(male=_fork(3.6, 2, 3.5, 4.5, c), mates=[tongue, _pin(3.8, 4.5, c=c)])
    if k == "double_hinge":
        # Parent gets the lower fork. mates[0] capsule and both pins stay
        # loose; CHILD_PIECE 1 fuses the mirrored upper fork onto the child.
        # Capsule link spans pin centres at z=4 and z=11, a 7 mm throw.
        # Upper fork is the lower fork mirrored and lifted to z=15.
        h = 1.8 - c
        link = hull(xcyl(3.2, -h, h, z=4), xcyl(3.2, -h, h, z=11)) - xcyl(1.2 + c, -3, 3, z=4) - xcyl(1.2 + c, -3, 3, z=11)
        upper = union(_fork(3.6, 2, 3.2, 4, c).mirror((0, 0, 1)).translate((0, 0, 15)), box(-3.8, 3.8, -3.2, 3.2, 16, 19))
        return dict(male=_fork(3.6, 2, 3.2, 4, c), mates=[link, upper, _pin(3.8, 4, c=c), _pin(3.8, 11, c=c)])
    if k == "disc_hinge":
        # Parent gets the slotted housing. Default mates[0] is the disc fused
        # to the child; the pin stays loose.
        # Housing is a 5 mm radius cylinder with a 3.2 mm slot and a pin bore.
        # Disc thickness is 3.2 mm minus clearance on each side so it turns
        # in the slot. Pin half-length 4.9 mm spans the housing.
        housing = cyl(5, -2, 6.5) - box(-1.6, 1.6, -6, 6, 0.5, 7) - xcyl(1.2 + c * 0.4, -6, 6, z=4.5)
        disc = union(xcyl(3.4, -1.6 + c, 1.6 - c, z=4.5), cyl(1.3, 4.5, 12)) - xcyl(1.2 + c, -3, 3, z=4.5)
        return dict(male=housing, mates=[disc, _pin(4.9, 4.5, c=c)])
    if k == "swivel_hinge":
        # Parent is cut with a mushroom bore. mates[0] plug and mates[2] pin
        # stay loose; CHILD_PIECE 1 fuses the tongue onto the child.
        # Plug is a mirrored mushroom buried 5 mm into the parent, carrying
        # a fork trimmed at z=1 so it does not collide with the parent face.
        plug = union(_mushroom(2.2, -6, 0).mirror((0, 0, 1)).translate((0, 0, -5)), cyl(2.2, -1, 1.5),
                     _fork(3, 1.6, 3, 5, c, 1.1).trim_by_plane((0, 0, 1), 1), cyl(3.6, 0.6, 1.8))
        cut = _mushroom_cut(2.2, -6, 0, c).mirror((0, 0, 1)).translate((0, 0, -5))
        tongue = union(_tongue(3, 3, 5, c, 6, 1.1), cyl(3.2, 10, 13))
        return dict(cut=cut, mates=[plug, tongue, _pin(3.1, 5, 1.1, c)])
    if k == "butterfly":
        # Parent is cut with a pocket and pin bore. mates[0] block and
        # mates[1] pin stay loose; CHILD_PIECE 2 fuses the ball socket.
        # Pocket is grown by clearance on X and Y. Pin runs along Y at z=-3
        # so the shoulder can swing forward and back.
        cut = union(box(-3 - c, 3 + c, -8, 3.5 + c, -7, 1), ycyl(1.3, -12, 8, z=-3))
        block = union(hull(ycyl(3.2, -3, 3, z=-3), box(-2.5, 2.5, -3, 3, -3, 3)), cyl(1.6, 2.5, 7), ball(3, z=7.5)) - ycyl(1.3 + c, -5, 5, z=-3)
        pin = ycyl(1.3, -11, 7, z=-3)
        return dict(cut=cut, mates=[block, pin, _socket(3, 7.5, c)])
    if k == "rocker":
        # Parent gets the fork base. Default mates[0] is the rocker fused to
        # the child; the pin stays loose.
        base = union(_fork(4, 2, 3.2, 4, c), box(-4, 4, -4, 4, -2, 0.8))
        h = 2 - c
        rocker = union(hull(xcyl(3, -h, h, z=4), box(-h, h, -4.5, 4.5, 8, 9)), box(-4.5, 4.5, -5.5, 5.5, 8.5, 11)) - xcyl(1.2 + c, -3, 3, z=4)
        return dict(male=base, mates=[rocker, _pin(4, 4, c=c)])
    if k == "ratchet":
        # Parent gets the fork plus a sprung-looking pawl block. Default
        # mates[0] is the toothed wheel fused to the child; pin stays loose.
        # Pawl is two boxes beside the fork: a tooth that meets the wheel
        # and a root that ties the pawl to the parent. Wheel has 12 teeth,
        # outer radius 3.9 mm, matching the icon gear helper's default n=12.
        fork = union(_fork(3.6, 2, 4.2, 5, c), box(-1.2, 1.2, 3.9 + c * 0.5, 5.2, -2, 4.2), box(-1.2, 1.2, 0, 5.2, -2, 0.5))
        h = 1.8 - c
        wheel = union(_gear(3.9, 12, -h, h, 5), box(-h, h, -2, 2, 5, 11), box(-3.8, 3.8, -3, 3, 10.5, 14)) - xcyl(1.2 + c, -3, 3, z=5)
        return dict(male=fork, mates=[wheel, _pin(3.8, 5, c=c)])
    if k == "drop_hip":
        # Parent is cut with a slot. mates[0] swinging arm and mates[1] pin
        # stay loose; CHILD_PIECE 2 fuses the hip ball socket onto the child.
        cut = union(box(-2.2 - c, 2.2 + c, -10, 3.5, -7, 1), xcyl(1.2, -8, 8, z=-3.5))
        arm = union(hull(xcyl(3, -2.2, 2.2, z=-3.5), box(-2.2, 2.2, -2, 2, -3.5, 4)), cyl(1.6, 3.5, 8), ball(3.2, z=8.5)) - xcyl(1.2 + c, -3, 3, z=-3.5)
        return dict(cut=cut, mates=[arm, xcyl(1.2, -7, 7, z=-3.5), _socket(3.2, 8.5, c)])
    if k == "swivel":
        # Parent gets the mushroom peg on a flange. Default mates[0] is the
        # bored mate fused to the child.
        # Flange radius 5 mm sits on the cut face. Mushroom peg radius 2.5
        # with a 1.3x head so the child bore can snap over and still turn.
        male = union(cyl(5, -2, 0.6), _mushroom(2.5, 0.5, 6.5))
        mate = cyl(5, 0.6 + c, 9) - _mushroom_cut(2.5, 0.5, 6.5, c)
        return dict(male=male, mates=[mate])
    if k == "universal":
        # Parent gets the lower fork. mates[0] spider and mates[2] pin stay
        # loose; CHILD_PIECE 1 fuses the 90°-rotated upper fork to the child.
        # Only one pin solid is generated even though the spider has two bores.
        lower = _fork(6, 1.8, 2.6, 6, c, 1.1)
        s = 3 - c
        spider = box(-s, s, -s, s, 6 - 2.4, 6 + 2.4) - xcyl(1.1 + c, -4, 4, z=6) - ycyl(1.1 + c, -4, 4, z=6)
        upper = union(_fork(6, 1.8, 2.6, 6, c, 1.1).mirror((0, 0, 1)).rotate((0, 0, 90)).translate((0, 0, 12)), box(-2.6, 2.6, -4.8, 4.8, 13, 15))
        return dict(male=lower, mates=[spider, upper, _pin(4.8, 6, 1.1, c)])
    if k == "saddle":
        # Parent gets the lower saddle. Default mates[0] is the upper saddle
        # fused to the child. The two curves rock across each other.
        lower = union(box(-4, 4, -4, 4, -2, 1), xcyl(4, -4, 4, z=1) - ycyl(5, -6, 6, z=8.5))
        lower = lower.trim_by_plane((0, 0, 1), -2)
        upper = (ycyl(5 - c, -4, 4, z=8.5) ^ box(-4, 4, -4, 4, 3, 9))
        upper = union(upper, box(-4, 4, -4, 4, 8, 11)) - (lower.translate((0, 0, c)))
        return dict(male=lower, mates=[upper])
    if k == "slider":
        # Parent gets the keyed sleeve. Default mates[0] is the rod with an
        # end stop, fused to the child.
        # Sleeve outer 8x8 mm. Keyed bore is 4 x 5 mm plus clearance so the
        # rod cannot rotate. End stop at z=16..18 keeps the rod from leaving.
        sleeve = box(-4, 4, -4, 4, -2, 10) - box(-2 - c, 2 + c, -2.5 - c, 2.5 + c, 1, 11)
        rod = union(box(-2, 2, -2.5, 2.5, 3, 16), box(-3.5, 3.5, -3.5, 3.5, 16, 18))
        return dict(male=sleeve, mates=[rod])
    if k == "four_bar":
        # Parent gets the lower bar with two pin bosses. mates[0] and [1] are
        # the loose side links; CHILD_PIECE 2 fuses the top bar to the child.
        base = union(box(-1.5, 1.5, -7, 7, -2, 3), xcyl(2.5, -1.5, 1.5, y=-5, z=3), xcyl(2.5, -1.5, 1.5, y=5, z=3))
        holes = union(xcyl(1 + c, -5, 5, y=-5, z=3), xcyl(1 + c, -5, 5, y=5, z=3))
        base = base - holes
        mates = []
        for y in (-5, 5):
            mates.append(hull(xcyl(2.2, 1.5 + c, 3 + c, y=y, z=3), xcyl(2.2, 1.5 + c, 3 + c, y=y, z=15)) - xcyl(1 + c, 0, 5, y=y, z=3) - xcyl(1 + c, 0, 5, y=y, z=15))
        top = union(box(-1.5, 1.5, -7, 7, 15, 18), xcyl(2.5, -1.5, 1.5, y=-5, z=15), xcyl(2.5, -1.5, 1.5, y=5, z=15)) - holes.translate((0, 0, 12))
        return dict(male=base, mates=mates + [top])
    if k == "screw":
        # Parent gets the threaded shaft. Default mates[0] is the hex nut
        # fused to the child. Thread is the approximate _thread solid.
        # Thread radius 3.5 mm, pitch 2.5 mm, depth 1.0 mm. Nut is a hex
        # prism (6 sides) whose bore uses the same thread grown by clearance.
        shaft = union(cyl(4.5, -2, 0.8), _thread(3.5, 10, 2.5, 1.0).translate((0, 0, 0.7)))
        nut = M.cylinder(6, 6, 6, 6).translate((0, 0, 3.2)) - _thread(3.5 + c, 10, 2.5, 1.0).translate((0, 0, 0.7))
        return dict(male=shaft, mates=[nut])
    if k == "wheel_axle":
        # Parent gets the axle with a mushroom cap. Default mates[0] is the
        # wheel/hub fused to the child.
        axle = union(cyl(3.5, -2, 0.8), _mushroom(2, 0.7, 9))
        wheel = (cyl(8, 0.8 + c, 7) - _mushroom_cut(2, 0.7, 9, c))
        return dict(male=axle, mates=[wheel])
    if k == "living_hinge":
        # One printed web: two pads joined by a thin strip. No mates. Assembly
        # unions male onto both parent and child.
        return dict(male=union(box(-4.5, 4.5, -1.5, 1.5, -2, 1), box(-4.5, 4.5, -0.3, 0.3, 0.9, 4.1), box(-4.5, 4.5, -1.5, 1.5, 4, 10)), mates=[])
    if k == "t_crotch":
        # Parent is cut with a slot and pin bore. Default mates[0] is the
        # T-bar fused to the child. Catalog text mentions an elastic O-ring;
        # this builder only makes the bar and cut.
        cut = union(box(-1.8 - c, 1.8 + c, -1.8 - c, 1.8 + c, -6, 1), xcyl(1.2, -6, 6, z=-4))
        bar = union(box(-1.8, 1.8, -1.8, 1.8, -5.5, 4), xcyl(2.2, -8, 8, z=4)) - xcyl(1.2, -3, 3, z=-4)
        return dict(cut=cut, mates=[bar])
    if k == "peg":
        # Parent gets a D-shaped peg (cylinder clipped by a box). Default
        # mates[0] is the matching hole fused to the child.
        d = lambda r, z0, z1: cyl(r, z0, z1) ^ box(-r - 1, r * 0.7 + (r - 2.5), -r - 1, r + 1, z0 - 1, z1 + 1)
        return dict(male=d(2.5, -2, 6), mates=[cyl(4.5, c, 8.5) - d(2.5 + c * 0.6, -1, 6 + c)])
    if k == "snap":
        # Parent gets a split barbed stud. Default mates[0] is the lipped
        # socket fused to the child.
        # Split slot is 1.6 mm wide so the barb can compress. Barb radius
        # grows from 2.8 to 3.5 then tapers to 2.6 at the tip.
        stud = union(cyl(2.8, -2, 5), cyl(2.8, 5, 6, 3.5), cyl(3.5, 6, 8, 2.6)) - box(-0.8, 0.8, -5, 5, 1, 9)
        mate = cyl(5.5, c, 10) - cyl(2.8 + c, -1, 5) - cyl(3.5 + c, 4.8, 8 + c)
        return dict(male=stud, mates=[mate])
    if k == "c_clip":
        # Parent gets the open C ring on a short stem. Default mates[0] is
        # the round bar fused to the child.
        ring = xcyl(4.2, -3, 3, z=5) - xcyl(2.6 + c, -4, 4, z=5) - box(-4, 4, -2, 2, 5, 10)
        return dict(male=union(ring, box(-3, 3, -2, 2, -2, 1.8)), mates=[xcyl(2.6, -8, 8, z=5)])
    if k == "dovetail":
        # Parent gets the flared tongue. Default mates[0] is the channel
        # fused to the child. Cross-section is in (x, z), extruded along y.
        def trap(g, z0):
            pts = [(-2.2 - g, z0), (2.2 + g, z0), (2.2 + g, 0), (3.6 + g, 4 + g), (-3.6 - g, 4 + g), (-2.2 - g, 0)]
            # cross-section in (x, z), extruded along y
            return md.CrossSection([pts]).extrude(10 + 2 * g).rotate((90, 0, 0)).translate((0, 5 + g, 0))
        return dict(male=trap(0, -2), mates=[box(-6, 6, -5, 5, c, 7) - trap(c, -1)])
    if k == "magnet":
        # Parent is cut with a disc pocket (~6.1 mm plus clearance). Default
        # mates[0] is the matching pocketed pad fused to the child. Magnets
        # themselves are not modelled.
        # 3.05 mm radius is a 6.1 mm disc pocket, sized for a common 6 mm
        # magnet plus a little clearance scaled by 0.4*c. Depth 2.1 mm.
        pocket = cyl(3.05 + c * 0.4, -2.1, 1)
        return dict(cut=pocket, mates=[cyl(5, c, 5) - cyl(3.05 + c * 0.4, 0, 2.1 + c)])
    raise ValueError(f"No geometry for joint {kind}")


def build_joint(kind, size=10.0, clearance=0.25):
    """Scale a unit joint to size millimetres.

    Inputs: catalog id or alias, size in [3, 60] mm, clearance in [0.05, 0.8].
    Outputs: {male, cut, mates} with None preserved for missing pieces.
    Clearance is converted into the unit frame (clearance / scale) and capped
    at 0.6 so a large joint does not get an oversized gap in unit space.
    """
    kind = resolve_joint(kind)
    size = float(size)
    if not 3 <= size <= 60:
        raise ValueError("Joint size must be between 3 and 60 mm")
    if not 0.05 <= clearance <= 0.8:
        raise ValueError("Clearance must be between 0.05 and 0.8 mm")
    s = size / 10.0
    # Clearance is specified in world millimetres. Dividing by s converts it
    # into the 10 mm unit frame. Cap 0.6 stops a 3 mm joint (s=0.3) from
    # receiving a unit clearance of 0.25/0.3 ≈ 0.83 that would eat the walls.
    unit = build_unit(kind, min(clearance / s, 0.6))
    sc = lambda m: m.scale((s, s, s)) if m is not None else None
    return {"male": sc(unit.get("male")), "cut": sc(unit.get("cut")), "mates": [sc(m) for m in unit.get("mates", [])]}


# ---------------------------------------------------------------- frames and meshes

def frame(origin, direction, x_hint=None):
    """3x4 transform whose +Z is direction and whose origin is origin.

    Picks world +Z as the reference unless direction is nearly vertical, in
    which case world +Y is used, so the X axis stays well-defined.
    Outputs: 3x4 matrix with columns x, y, z, origin. Units follow origin.
    """
    z = np.array(direction, float)
    z /= np.linalg.norm(z)
    # 0.9: if |direction·Z| is below this, world +Z is a stable reference.
    # Near-vertical headings switch to world +Y so the cross product is not
    # near zero and the X axis does not flip unpredictably.
    ref = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(ref, z)
    if x_hint is not None:
        x = np.asarray(x_hint) - np.dot(x_hint, z)*z
        if np.linalg.norm(x) < 1e-8:
            raise ValueError("Invalid joint orientation")
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z, np.asarray(origin, float)])


def place(solid, origin, direction, x_hint=None):
    """Map a unit-frame solid so its +Z follows direction at origin."""
    return solid.transform(frame(origin, direction, x_hint).tolist())


def to_mesh(solid):
    """Manifold to Trimesh without vertex welding, so Boolean topology stays."""
    mesh = solid.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties[:, :3], float), np.asarray(mesh.tri_verts), process=False)


def to_solid(mesh):
    """Trimesh to Manifold, or None if the result is empty or non-positive volume."""
    try:
        solid = M(md.Mesh(np.asarray(mesh.vertices, dtype="float32"), np.asarray(mesh.faces, dtype="uint32")))
    except Exception:
        return None
    return None if solid.is_empty() or solid.volume() <= 0 else solid


def load(path):
    """Load an STL as one Trimesh. Raises if there are no triangles."""
    mesh = trimesh.load(str(path), force="mesh")
    if mesh.is_empty:
        raise ValueError(f"{Path(path).name} has no triangles")
    return mesh


def vertices(path):
    """Read STL vertices quickly without building a full mesh."""
    # Binary STL: 80-byte header, uint32 count, 50 bytes per triangle.
    # If the size does not match, fall back to trimesh (ASCII or repaired).
    data = Path(path).read_bytes()
    if len(data) >= 84:
        n = int.from_bytes(data[80:84], "little")
        # Binary STL size is exactly 84 + 50*n. A mismatch means ASCII or a
        # truncated file, so fall through to trimesh.
        if n and 84 + 50 * n == len(data):
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84, count=n)
            return rec["v"].reshape(-1, 3).astype(float)
    return np.asarray(load(path).vertices, float)


def measure(path):
    """Axis-aligned min and max of STL vertices, as two lists of three floats."""
    v = vertices(path)
    return v.min(0).tolist(), v.max(0).tolist()


def surface_anchor(mesh, cardinal="", vertical=None):
    """Find where the placement ray meets the actual surface."""
    # Start from the bounding-box anchor, then take the farthest vertex along
    # the heading that lies within a growing radial tube. Flat solids may
    # only have corner vertices, so a ray cast from outside is the fallback.
    # Subsamples above 60000 vertices. Returns a 3-vector in mesh millimetres.
    # target is the AABB placement from joint_catalog.anchor_point. The
    # search then slides that point along d until it meets the mesh.
    lo, hi = mesh.bounds
    d = np.asarray(direction_vector(cardinal, vertical), float)
    target = np.asarray(anchor_point(lo, hi, cardinal, vertical), float)
    v = np.asarray(mesh.vertices)
    if len(v) > 60000:
        # Stride keeps roughly 60000 vertices so a dense scan stays cheap.
        v = v[:: len(v) // 60000 + 1]
    rel = v - target
    along = rel @ d
    radial = np.linalg.norm(rel - np.outer(along, d), axis=1)
    span = float(np.max(hi - lo))
    # Growing tube: 4%, 8%, 15%, then 30% of span, floored at 1 mm. The
    # first tube with at least 3 vertices wins. along.max() is the outermost
    # vertex in that tube, so a concave dent does not pull the joint inward.
    for frac in (0.04, 0.08, 0.15, 0.3):
        near = radial <= max(span * frac, 1.0)
        if near.sum() >= 3:
            return target + d * float(along[near].max())
    # Flat faces of simple solids have vertices only at corners.
    try:
        # Cast from span+10 mm outside the AABB back toward the target.
        start = target + d * (span + 10)
        hits, _, _ = mesh.ray.intersects_location([start], [-d])
        if len(hits):
            return hits[np.argmax((hits - target) @ d)]
    except Exception:
        pass
    return target


def auto_size(extents):
    """Pick a joint size from an object's AABB extents, clamped to 4–16 mm.

    If the smallest extent is under 4 mm the joint is 75% of the middle
    extent; otherwise 90% of the smaller of the two smallest extents.
    """
    dims = sorted(float(v) for v in extents)
    # dims[0] is the thinnest AABB side. Under 4 mm the part is a plate, so
    # size follows 75% of the middle extent instead of 90% of the thin side.
    # Result is clamped to 4–16 mm so a huge torso does not get a 40 mm joint
    # and a tiny accessory still gets a printable 4 mm prototype.
    return round(max(4.0, min(16.0, dims[1] * 0.75 if dims[0] < 4 else min(dims[0], dims[1]) * 0.9)), 1)


def accessory(name, size):
    """Simple stand-in shape for an added object, pointing along +z."""
    # Keyword match on the user-facing name. Unknown names become a box.
    # size is millimetres; the solid is in the unit joint frame.
    # Order matters: the first matching regex wins. A "horn" is a tapering
    # cylinder; a "shield" is a thin plate; a "cannon" is a hollow tube.
    n, s = name.lower(), size
    # First matching pattern wins. Unknown names fall through to a box.
    if re.search(r"tail|tentacle|antenna|horn", n):
        # Taper from 0.35*size radius to 0.08*size, length 2.5*size, buried
        # 0.2*size into the parent so the union has overlap.
        return cyl(s * 0.35, -s * 0.2, s * 2.5, s * 0.08)
    if re.search(r"wing|fin|shield|panel|plate|cape", n):
        return hull(box(-s * 0.3, s * 0.3, -s * 0.1, s * 0.1, -s * 0.2, s * 0.2), box(-s, s, -s * 0.06, s * 0.06, s * 1.2, s * 2))
    if re.search(r"spike|blade|claw|sword|spear", n):
        # Four-sided cone, length 2.2*size, tip radius 0.2 mm.
        return M.cylinder(s * 2.2, s * 0.4, 0.2, 4).translate((0, 0, -s * 0.2))
    if re.search(r"wheel|thruster|cannon|barrel|tube|jet", n):
        return cyl(s * 0.5, -s * 0.2, s * 1.2) - cyl(s * 0.3, s * 0.6, s * 1.3)
    if re.search(r"ball|orb|gem|eye|knob", n):
        return ball(s * 0.6, z=s * 0.4)
    return box(-s / 2, s / 2, -s / 2, s / 2, -s * 0.2, s)


def attach(mesh, entries, clearance=0.25, solid=None):
    """Attach entries to one mesh. Returns (body_mesh, [mate meshes], notes)."""
    # Used for single-object drafts and add_to_file. Closed meshes get
    # Boolean cut/union; open meshes keep the original and concatenate male
    # geometry, with a note that the socket was not cut.
    # Pin entries use pin_mm; otherwise surface_anchor from cardinal/vertical.
    # Caller may pass an already-built solid (template segment) so attach
    # does not try to close a preview mesh that is already Manifold.
    solid = solid if solid is not None else to_solid(mesh)
    loose, mates, notes = [], [], []
    for e in entries:
        size = e.get("size_mm") or auto_size(mesh.extents)
        d = e.get("axis") or direction_vector(e.get("cardinal"), e.get("vertical"))
        origin = np.asarray(e["pin_mm"], float) if e.get("pin_mm") else surface_anchor(mesh, e.get("cardinal"), e.get("vertical"))
        if e.get("kind") == "object":
            # Accessories have no socket and no loose mates; they union onto
            # the body as a stand-in shape pointing along the heading.
            part = {"male": accessory(e.get("add", ""), size), "cut": None, "mates": []}
        else:
            part = build_joint(e["joint"], size, clearance)
        put = lambda m: place(m, origin, d, e.get("x_axis"))
        if solid is not None:
            if part["cut"] is not None:
                solid = solid - put(part["cut"])
            if part["male"] is not None:
                solid = solid + put(part["male"])
        else:
            if part["male"] is not None:
                loose.append(to_mesh(put(part["male"])))
            if part["cut"] is not None:
                notes.append(f"{e.get('name', 'joint')}: the mesh is open, so its socket was not cut")
        mates += [to_mesh(put(m)) for m in part["mates"]]
    body = to_mesh(solid) if solid is not None else trimesh.util.concatenate([mesh] + loose)
    if solid is None and loose:
        notes.append("The mesh is open, so added geometry overlaps it without a Boolean union")
    return body, mates, notes


# ---------------------------------------------------------------- draft preview

def segment(o):
    """Blockout solid for one template object. Frame: object centre, mm.

    shape round: ellipsoid. limb: capsule along the longer of X/Y. else:
    rounded box via hull of three stretched cubes. size is [width, length, height].
    """
    w, l, h = o["size"]
    x, y, z = o["center"]
    if o["shape"] == "round":
        # Unit sphere scaled to the AABB half-extents. 24 segments is coarser
        # than the joint tessellation Q=32 because blockouts are previews.
        s = M.sphere(1, 24).scale((w / 2, l / 2, h / 2))
    elif o["shape"] == "limb":
        # Capsule radius is half the smallest side. The longer of X/Y is the
        # capsule axis so arms along Y and quadruped legs along X both work.
        r = min(w, l, h) / 2
        if l >= w:
            s = hull(M.sphere(r, 16).translate((0, -l / 2 + r, 0)), M.sphere(r, 16).translate((0, l / 2 - r, 0)))
        else:
            s = hull(M.sphere(r, 16).translate((-w / 2 + r, 0, 0)), M.sphere(r, 16).translate((w / 2 - r, 0, 0)))
    else:
        # 0.18 of the smallest side is the corner bevel. Three stretched
        # cubes hulled together round the edges without a true fillet.
        b = min(w, l, h) * 0.18
        s = hull(M.cube((w - 2 * b, l, h - 2 * b), True), M.cube((w, l - 2 * b, h - 2 * b), True), M.cube((w - 2 * b, l - 2 * b, h), True))
    return s.translate((x, y, z))


def _glyph_mesh(kind, size, origin, d):
    """Preview meshes for male plus every mate, placed at origin along d."""
    j = build_joint(kind, max(3.0, min(60.0, size)))
    return [to_mesh(place(p, origin, d)) for p in [j["male"], *j["mates"]] if p is not None]


def _entry_mesh(e, size, at, d):
    """Preview meshes for a joint glyph or an accessory stand-in."""
    if e["kind"] == "joint":
        return _glyph_mesh(e["joint"], size, at, d)
    return [to_mesh(place(accessory(e["add"], size), at, d))]


def torso_joint(e):
    return (e.get("kind") == "joint" and e.get("joint") in ("hinge", "ball")
            and not e.get("pin_mm") and e.get("child")
            and {e["object"], e["child"]} <= {"chest", "torso", "abdomen", "pelvis"})


def _template_torso(plan, clearance, notes):
    """Fit both ends of the abdomen together for the preview and print parts."""
    import joint_assembly
    import joint_placement

    objs = {o["name"]: o for o in plan["objects"] if not o.get("file")}
    seams = [e for e in plan["joints"] if torso_joint(e) and e["object"] in objs
             and e["child"] in objs and e["cardinal"] == "north" and not e.get("vertical")]
    bounds = {}
    for e in seams:
        a, b = e["object"], e["child"]
        for n in (a, b):
            o = objs[n]
            bounds.setdefault(n, np.array(o["center"]) + np.outer([-.5, .5], o["size"]))
        # Close the chart spacing down to the requested running clearance.
        mid = (bounds[a][1, 1] + bounds[b][0, 1])/2
        bounds[a][1, 1], bounds[b][0, 1] = mid-clearance/2, mid+clearance/2
    solids = {n: segment({**objs[n], "center": box.mean(0), "size": box[1]-box[0]})
              for n, box in bounds.items()}
    hardware = {n: [] for n in solids}
    axis = [0, 1, 0]
    for e in seams:
        a, b = e["object"], e["child"]
        # Reserve half of the short abdominal segment for each mechanism.
        size = e.get("size_mm") or max(4, min(14, .52*min(objs[n]["size"][1] for n in (a,b))))
        point = (bounds[a][1]+bounds[b][0])/2
        seat = joint_placement.torso_seat(solids[a], solids[b], point, axis, size,
                                          clearance, bool(e.get("size_mm")))
        if seat is None:
            notes.append(f"{e['name']}: no room inside both parts, joint omitted")
            continue
        point, size = seat
        solids[a], solids[b], loose = joint_assembly.fit_joint(
            solids[a], solids[b], e["joint"], point, axis, size, clearance, recessed=True)
        hardware[a].extend(to_mesh(m) for m in loose)
    return solids, hardware, seams


def template_bodies(plan, notes=None):
    """Blockout bodies for a template draft, with gaps opened for the joint hardware."""
    # For each parent-child joint, shrink both boxes along the dominant XY
    # axis so a gap of 0.45*size appears, but never more than 30% of a side.
    # Glyphs sit on the parent. Pins and accessories are placed afterwards
    # on the trimmed body surface.
    # separate objects (pins on unrelated STLs) are omitted from this
    # blockout. trim stores mutable AABB corners so several joints can
    # nibble the same body.
    objs = {o["name"]: o for o in plan["objects"] if not o.get("separate")}
    entries = [e for e in plan["joints"] if e["kind"] != "note" and e["object"] in objs]
    trim = {n: [np.array(o["center"]) - np.array(o["size"]) / 2, np.array(o["center"]) + np.array(o["size"]) / 2] for n, o in objs.items()}
    extra = {n: [] for n in objs}
    core, pins, seams = _template_torso(plan, TUNING["clearance"], notes if notes is not None else [])
    extra.update(pins)
    for e in entries:
        if e in seams:
            continue
        a, b = objs.get(e["object"]), objs.get(e.get("child"))
        if not b or e["kind"] != "joint" or e.get("pin_mm"):
            continue
        ca, cb = np.array(a["center"]), np.array(b["center"])
        delta = cb - ca
        # Only XY is considered: template charts are laid out in the top view.
        axis = int(np.argmax(np.abs(delta[:2])))
        if abs(delta[axis]) < 1e-3:
            continue
        sign = 1 if delta[axis] > 0 else -1
        # Preview size is clamped 4–14 mm from 90% of the smaller body's
        # smallest side, unless the user set size_mm.
        size = e.get("size_mm") or max(4.0, min(14.0, min(min(a["size"]), min(b["size"])) * 0.9))
        # mid is halfway between the facing AABB faces of parent and child.
        mid = (ca[axis] + sign * a["size"][axis] / 2 + cb[axis] - sign * b["size"][axis] / 2) / 2
        gap = size * 0.45
        for o, s in ((a, sign), (b, -sign)):
            lo, hi = trim[o["name"]]
            limit = o["size"][axis] * 0.3
            if s > 0:
                hi[axis] = max(min(hi[axis], mid - gap), o["center"][axis] + o["size"][axis] / 2 - limit)
            else:
                lo[axis] = min(max(lo[axis], mid + gap), o["center"][axis] - o["size"][axis] / 2 + limit)
        at = (ca + cb) / 2
        other = 1 - axis
        # Align the glyph with the narrower body on the unused XY axis so a
        # thin limb does not hang the joint off the thicker torso.
        small = a if a["size"][other] < b["size"][other] else b
        at[other] = small["center"][other]
        at[2] = max(size * 0.5, min(ca[2], cb[2]))
        d = np.zeros(3)
        d[axis] = sign
        # 0.55*size backs the glyph origin into the parent so the hardware
        # sits in the opened gap rather than floating at mid.
        at[axis] = mid - sign * size * 0.55
        extra[a["name"]] += _glyph_mesh(e["joint"], size, at, d)
    bodies = {}
    for n, o in objs.items():
        lo, hi = trim[n]
        body = to_mesh(core[n]) if n in core else to_mesh(segment({**o, "center": ((lo + hi) / 2).tolist(), "size": (hi - lo).tolist()}))
        bodies[n] = body
        for e in entries:
            # Parent-child seams were already drawn. Remaining entries are
            # pins, accessories, or joints with no child in this draft.
            if e["object"] != n or (e.get("child") in objs and e["kind"] == "joint"):
                continue
            size = e.get("size_mm") or auto_size(o["size"])
            at = np.asarray(e["pin_mm"], float) if e.get("pin_mm") else surface_anchor(body, e["cardinal"], e["vertical"])
            extra[n] += _entry_mesh(e, size, at, direction_vector(e["cardinal"], e["vertical"]))
    return bodies, extra


def is_assembly(plan):
    """True when the draft has more than one shared STL part to fit together."""
    return plan.get("mode") == "parts" and sum(1 for o in plan["objects"] if o.get("file") and not o.get("separate")) > 1


# Overridden per job by pod/joint_plan.py from the Settings panel.
TUNING = {"clearance": 0.25, "build_faces": 60000}


def draft_joint_parts(plan, bodies, notes=None):
    """Keep hardware selectable by site, sharing its frame with the build."""
    import joint_assembly as ja
    import joint_placement
    notes = [] if notes is None else notes
    parts = []
    for entry in plan["joints"]:
        parent = bodies.get(entry["object"])
        if parent is None or entry["kind"] == "note":
            continue
        if entry.get("review"):
            notes.append(entry["name"] + " · " + entry["review"])
        for side, site in enumerate([entry, *entry.get("mirror", [])]):
            size = site.get("size_mm") or entry.get("size_mm") or entry.get("auto_mm") or auto_size(parent.extents)
            at = site.get("contact_mm") or site.get("pin_mm")
            if at is None:
                at = surface_anchor(parent, entry["cardinal"], entry["vertical"]).tolist()
            heading = site.get("axis") or direction_vector(entry["cardinal"], entry["vertical"])
            surface = not entry.get("child")
            recessed = bool(torso_joint(entry))
            if recessed:
                a, b = to_solid(parent), to_solid(bodies[entry["child"]])
                seat = None if a is None or b is None else joint_placement.torso_seat(
                    a, b, at, heading, size, TUNING["clearance"], bool(entry.get("size_mm")),
                    entry.get("source") == "user" or site.get("adjusted"))
                if not seat:
                    notes.append(entry["name"] + " · insufficient torso stock, joint omitted")
                    continue
                at, size = seat
                site["contact_mm"] = at
                entry["auto_mm"] = size
            basis = frame(at, heading, site.get("x_axis"))[:, :3]
            if entry["kind"] == "object":
                pieces = [to_mesh(place(accessory(entry.get("add", ""), size), at, heading, site.get("x_axis")))]
            else:
                pieces = ja.placed_pieces(entry["joint"], at, heading, size,
                    max(entry.get("fit_clearance", 0), TUNING["clearance"]), recessed, site.get("x_axis"), surface)
            meta = dict(joint_id=entry["id"], side=side, anchor=at, size_mm=size,
                        axis=basis[:, 2].tolist(), x_axis=basis[:, 0].tolist())
            if not surface and entry["kind"] == "joint":
                kind = entry["joint"]
                bearing = {"hinge":4.5, "disc_hinge":4.5, "ball":4.5, "swivel_hinge":5, "rocker":4, "ratchet":5}
                if kind in bearing or kind == "swivel":
                    origin, direction, _ = ja.joint_origin(kind, at, heading, size,
                        max(entry.get("fit_clearance", 0), TUNING["clearance"]), recessed)
                    meta["motion_axis"] = meta["axis"] if kind == "swivel" else meta["x_axis"]
                    meta["motion_pivot"] = (origin+direction*bearing.get(kind,0)*size/10).tolist()
                    meta["child_index"] = ja.CHILD_PIECE.get(kind, 0)+1
            for index, mesh in enumerate(pieces):
                meta["child_piece"] = index == meta.get("child_index")
                parts.append((f"{entry['name']} {side + 1}.{index + 1}", mesh, dict(meta, piece=index)))
    return parts


def render_draft(plan, root, out):
    """Write one preview STL in assembled coordinates and describe each part's triangle range."""
    # Objects pinned from unrelated files have their own coordinates, so keep them out of the shared preview.
    # Scene entries record name, group, triangle start/count and body centre
    # so the viewer can colour and explode by part.
    objs = [o for o in plan["objects"] if not o.get("separate")]
    notes = []
    extra_parts = []
    if plan.get("mode") == "parts":
        # First draft keeps the figure parts unchanged and adds each joint
        # piece as its own part. Bonding happens later, after positioning.
        bodies = {o["name"]: load(Path(root) / o["file"]) for o in objs if o.get("file")}
        extra_parts = draft_joint_parts(plan, bodies, notes)
    else:
        bodies, extra = template_bodies(plan, notes)
        extra_parts = [(f"{name} joint {index}", mesh, {}) for name, meshes in extra.items() for index, mesh in enumerate(meshes, 1)]
    meshes, scene, start = [], [], 0
    for o in objs:
        body = bodies[o["name"]]
        count = len(body.faces)
        # start/count are triangle ranges in the concatenated preview STL.
        scene.append({"object_id": o.get("id"), "name": o["name"], "group": o.get("group") or "Core", "start": start, "count": count,
                      "center": [round(float(v), 2) for v in body.bounds.mean(0)]})
        start += count
        meshes.append(body)
    for name, mesh, meta in extra_parts:
        scene.append({**meta, "name": name, "group": "Hardware", "start": start, "count": len(mesh.faces),
                      "center": [round(float(v), 2) for v in mesh.bounds.mean(0)]})
        start += len(mesh.faces)
        meshes.append(mesh)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    trimesh.util.concatenate(meshes).export(str(out))
    if plan.get("profile") and plan.get("mode")=="parts":
        from figure100 import explode_chart
        explode_chart(scene,plan)
    return {"path": str(out), "scene": scene, "notes": notes, "joints": plan["joints"]}


def slug(text):
    """Filename-safe token, max 40 chars, fallback 'object'."""
    return re.sub(r"[^A-Za-z0-9]+", "-", str(text)).strip("-")[:40] or "object"


def file_ids(plan):
    """Stable even for selected-only rebuilds, punctuation, case and truncated names."""
    import hashlib
    result = {}
    for obj in plan["objects"]:
        name = obj["name"]
        token = slug(name) + "-" + hashlib.sha256(name.encode()).hexdigest()[:12]
        if name in result or token in result.values():
            raise ValueError("Duplicate object identity: " + name)
        result[name] = token
    return result


def center_on_grid(meshes):
    """Translate meshes so XY sits on the 270 mm bed centre and min Z is 0.

    Mutates the meshes in place. Returns the applied [dx, dy, dz] shift so
    pin coordinates on the written STL can be mapped back to draft space.
    """
    lo = np.min([m.bounds[0] for m in meshes], axis=0)
    hi = np.max([m.bounds[1] for m in meshes], axis=0)
    # BED_CENTER is (135, 135) on the 270 mm U1 bed. Z shift sits the lowest
    # vertex on the bed. The returned shift is later stored in plan frames.
    shift = [BED_CENTER[0] - (lo[0] + hi[0]) / 2, BED_CENTER[1] - (lo[1] + hi[1]) / 2, -lo[2]]
    for m in meshes:
        m.apply_translation(shift)
    return shift


def export_print_parts(path, group):
    """Keep loose hardware independent without splitting intentional body shells."""
    folder = path.parent / "print-parts"
    folder.mkdir(exist_ok=True)
    files = []
    for i, mesh in enumerate(group):
        suffix = f"-mate-{i}" if i else "-body"
        dest = folder / f"{path.stem}{suffix}.stl"
        mesh.export(str(dest))
        files.append(str(dest))
    return files


def build_plan(plan, root, out_dir, prefix, only="", clearance=0.25):
    """Write each object with its joints attached, centered on the grid."""
    # Assembly drafts go to joint_assembly.write_assembly. Otherwise each
    # object with joints (or the named only-object) is attached, centred,
    # and written as prefix-slug.stl. Objects with no joints are skipped
    # unless only is set. Raises if nothing was written.
    if is_assembly(plan):
        import joint_assembly
        return joint_assembly.write_assembly(plan, root, out_dir, prefix, only, clearance, TUNING["build_faces"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = file_ids(plan)
    print_parts = []
    files, notes, frames = [], [], {}
    core, pins, seams = _template_torso(plan, clearance, notes)
    for o in plan["objects"]:
        if only and o["name"] not in ([only] if isinstance(only, str) else only):
            continue
        entries = [e for e in plan["joints"] if e["object"] == o["name"] and e["kind"] != "note"]
        entries = [e for e in entries if e not in seams]
        if not entries and not only and o["name"] not in core:
            continue
        if o.get("file"):
            mesh, solid = load(Path(root) / o["file"]), None
        else:
            # Template objects have no STL; segment() builds the blockout
            # solid so attach can Boolean the joint into it.
            blank = segment(o)
            solid = core.get(o["name"], blank)
            mesh = to_mesh(blank)
        body, mates, extra = attach(mesh, entries, clearance, solid)
        notes += extra
        group = [body] + mates + pins.get(o["name"], [])
        shift = center_on_grid(group)
        path = out_dir / f"{prefix}-{ids[o['name']]}.stl"
        trimesh.util.concatenate(group).export(str(path))
        print_parts.extend(export_print_parts(path, group))
        files.append(str(path))
        # shift lets later pins on this written STL map back to draft space.
        frames[str(path)] = {"object": o["name"], "shift": [round(float(v), 3) for v in shift]}
    if not files:
        raise ValueError("No joints to build")
    return {"files": files, "notes": sorted(set(notes)), "frames": frames, "print_parts": print_parts}


def add_to_file(src, out, kind, cardinal="", vertical=None, size=None, clearance=0.25):
    """Add one catalog joint to an STL and write the body plus mate files.

    Used by the MCP tool add_joint. Body is written to out; mates are
    out-stem-mateN.stl. Does not centre on the grid. Returns placement text,
    size and a prototype warning.
    """
    mesh = load(src)
    entry = {"name": kind, "kind": "joint", "joint": resolve_joint(kind), "cardinal": cardinal, "vertical": vertical, "size_mm": size}
    body, mates, notes = attach(mesh, [entry], clearance)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    body.export(str(out))
    written = [str(out)]
    for i, m in enumerate(mates, 1):
        # Loose mates are written beside the body as stem-mateN.stl so the
        # user can print the pin or socket separately.
        p = out.with_name(f"{out.stem}-mate{i}.stl")
        m.export(str(p))
        written.append(str(p))
    return {"path": str(out), "files": written, "joint": entry["joint"], "placement": describe_placement(cardinal, vertical),
            "size_mm": size or auto_size(mesh.extents), "notes": notes + ["Prototype geometry. Print a fit coupon first."]}


def export_coupon(kind, out, size=10.0, clearance=0.25):
    """Write a fit-coupon STL: a square pad with the joint, plus loose mates.

    The pad is 1.8*size square and size tall, centred on Z=0 so the joint
    grows upward. Used by the Joints tab sample preview.
    """
    j = build_joint(kind, size, clearance)
    # Pad is 1.8*size square so the joint hardware has a printable margin.
    # Centre-origin cube translated down by size/2 puts the top face on Z=0,
    # which is the attachment plane the builders expect.
    base = M.cube((size * 1.8, size * 1.8, size), True).translate((0, 0, -size / 2))
    if j["cut"] is not None:
        base = base - j["cut"]
    if j["male"] is not None:
        base = base + j["male"]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    trimesh.util.concatenate([to_mesh(p) for p in [base, *j["mates"]]]).export(str(out))
    return {"path": str(out), "joint": resolve_joint(kind), "name": JOINT_BY_ID[resolve_joint(kind)]["name"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job", help="JSON job file")
    job = json.loads(Path(ap.parse_args().job).read_text())
    try:
        op = job["op"]
        TUNING.update(job.get("tuning") or {})
        if op == "detail_draft":
            import detail_draft
            res = detail_draft.prepare(job)
        elif op == "character":
            import character_native
            res = character_native.run(job)
        elif op == "editor":
            import model_editor
            res = model_editor.apply(job)
        elif op == "measure":
            res = {"bounds": {f: measure(Path(job["root"]) / f) for f in job["files"]}}
        elif op == "prepare":
            import joint_assembly
            parts = job["parts"]
            if job.get("split"):
                # Replace the named part with its spatial pieces before
                # prepare, so a mirrored pair becomes two independent parts.
                target = next(p for p in parts if p["name"] == job["split"])
                parts = [p for p in parts if p is not target] + joint_assembly.split_part(target["path"], job["out"], job["prefix"], target["name"])
            infos, notes = joint_assembly.prepare(parts, job["out"], job["prefix"], job.get("turn", False))
            res = {**joint_assembly.survey_parts(infos), "notes": notes}
        elif op == "render":
            res = render_draft(job["plan"], job["root"], job["out"])
        elif op == "build":
            res = build_plan(job["plan"], job["root"], job["out"], job["prefix"], job.get("only", ""), TUNING["clearance"])
        elif op == "coupon":
            res = export_coupon(job["joint"], job["out"], job.get("size") or 10.0, TUNING["clearance"])
        else:
            raise ValueError("unknown op")
    except Exception as exc:
        res = {"error": str(exc)[:500]}
    print(json.dumps(res))
