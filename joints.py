# Horizontal seam splitter with a snap, pivot or ball connector.
#
# Role: the original CPU/CAD helper documented in the README. CLI and the MCP
# tool split_joint cut one closed STL on a horizontal plane through a supplied
# XYZ and grow a matched stud/socket pair. This is a manual seam, not semantic
# segmentation, and it is independent of the later catalog in joint_catalog.py
# / joint_build.py / joint_assembly.py. Needs manifold3d, so it is run with
# .cad/bin/python. Output is a new directory containing stud.stl and socket.stl.
#
# Coordinate frame: STL millimetres. The cut is always the plane Z = pos[2]
# after translating the body so pos sits at the origin; rotate the source
# first for a different axis. The README requires solid stock of radius 7 mm
# from 3 mm below the seam to 12 mm above it.
"""Split a solid STL and build a matched pair of experimental connectors."""
import argparse
from pathlib import Path
import numpy as np
import manifold3d as md
import trimesh

M = md.Manifold


def write_stl(solid, path):
    """Export one connected Manifold solid to STL after topology checks.

    Inputs: solid, destination path.
    Outputs: none; writes path.
    Side effects: writes an STL. Raises if the solid is empty, decomposes
      into more than one piece, has non-positive volume, or the resulting
      mesh is not watertight with consistent winding.
    """
    if solid.is_empty() or len(solid.decompose()) != 1 or solid.volume() <= 0:
        raise ValueError('Expected one connected solid per part')
    mesh = solid.to_mesh()
    obj = trimesh.Trimesh(mesh.vert_properties[:, :3], mesh.tri_verts, process=False)
    if not obj.is_watertight or not obj.is_winding_consistent:
        raise ValueError('Check topology')
    obj.export(str(path))


def cylinder(z, h, radius, top=None):
    """Z-axis cylinder (or cone if top is set) starting at height z.

    Inputs: base Z, height, bottom radius, optional top radius. 64 segments.
    Outputs: Manifold solid in the current local frame.
    Units: millimetres.
    """
    return M.cylinder(h, radius, radius if top is None else top, 64).translate((0, 0, z))


def split(body, kind, pos, clearance):
    """Cut body on the horizontal plane through pos and add a connector.

    Inputs:
      body: closed Manifold solid.
      kind: 'snap', 'pivot' or 'ball'.
      pos: (x, y, z) seam centre in STL millimetres.
      clearance: radial gap in millimetres, allowed range 0.1 to 0.5.
    Outputs: (male, female) Manifold solids translated back to pos.
      Male is the lower half plus the stud; female is the upper half minus
      the cavity.
    Side effects: none on disk.
    Raises if the kind/clearance is invalid, the body is not a closed solid,
      the 7 mm radius envelope is not filled, or the two halves still collide.
    """
    if kind not in ('snap', 'pivot', 'ball') or not 0.1 <= clearance <= 0.5:
        raise ValueError('Invalid joint or radial clearance')
    if body.is_empty() or body.volume() <= 0:
        raise ValueError('Input must be a closed oriented solid')
    # Work in a frame where the seam centre is the origin and the cut is Z=0.
    local = body.translate(tuple(-v for v in pos))
    upper, lower = local.split_by_plane((0, 0, 1), 0)
    # Envelope from README: radius 7 mm, Z from -3 to +12 relative to the seam.
    envelope = cylinder(-3, 15, 7)
    if (envelope - local).volume() > 0.001:
        raise ValueError('Need solid radius 7 mm from 3 mm below to 12 mm above seam')
    c = clearance
    if kind == 'ball':
        # Slotted ball compresses through the socket lip. Space the faces for tilt.
        stud = cylinder(-1, 6, 2.2) + M.sphere(4, 64).translate((0, 0, 5))
        cavity = cylinder(-1, 6, 3.6) + M.sphere(4+c, 64).translate((0, 0, 5))
        gap = 5
    else:
        # Shared peg for pivot and snap: shaft plus a short retaining flare.
        stud = cylinder(-1, 8, 3) + cylinder(7, 1, 3, 3.65) + cylinder(8, 2, 3.65, 2.8)
        cavity = cylinder(-1, 8, 3+c) + cylinder(6.8, 4, 3.65+c)
        gap = 0.4 if kind == 'pivot' else 0
        if kind == 'snap':
            # Secondary key blocks rotation.
            stud += M.cube((1.5, 2, 5)).translate((4, -1, -1))
            cavity += M.cube((1.5+2*c, 2+2*c, 5+2*c)).translate((4-c, -1-c, -c))
    # Cross slot lets the stud flex; ball gets a second slot at 90°.
    slot = M.cube((1.6, 12, 13)).translate((-0.8, -6, 0.6))
    if kind == 'ball':
        slot += slot.rotate((0, 0, 90))
    male = lower + (stud - slot).translate((0, 0, gap))
    if gap:
        # Fill the extra separation so the neck still reaches the lower half.
        male += cylinder(-1, 1+gap+0.1, 2.2 if kind == 'ball' else 3)
    female = (upper - cavity).translate((0, 0, gap))
    if (male ^ female).volume() > 0.001:
        raise ValueError('Connector collision')
    return male.translate(pos), female.translate(pos)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stl', type=Path)
    p.add_argument('kind', choices=['snap', 'pivot', 'ball'])
    p.add_argument('xyz', type=float, nargs=3, help='seam center X Y Z in mm')
    p.add_argument('--clearance', type=float, default=0.25)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    mesh = trimesh.load(str(args.stl), force='mesh')
    solid = M(md.Mesh(np.asarray(mesh.vertices, dtype='float32'),
                      np.asarray(mesh.faces, dtype='uint32')))
    parts = split(solid, args.kind, args.xyz, args.clearance)
    # exist_ok=False so a previous split is never overwritten.
    args.out.mkdir(parents=True, exist_ok=False)
    for part, name in zip(parts, ('stud', 'socket')):
        write_stl(part, args.out / (name + '.stl'))
