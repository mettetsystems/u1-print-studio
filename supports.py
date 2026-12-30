# Rank six axis-aligned print orientations from triangle area and bed height.
#
# Role: a cheap geometric proxy used by the studio UI, pipeline.py and the MCP
# tool rank_supports. It does not run a slicer, so bridges, occlusion, support
# branching and actual filament paths are ignored. The README tells the user
# to inspect each viable pose in Orca afterwards.
#
# Coordinate frame: input triangles are in the STL's own XYZ, millimetres
# assumed. For each candidate the chosen axis is remapped so that the face
# that will sit on the bed becomes Z=0 after a min-shift. Contact uses a
# 0.05 mm slab; steep overhangs are faces whose downward component exceeds
# cos(45°) of the triangle area.
import numpy as np


def orientations(triangles):
    """Score the six ways to lay a mesh on the bed by rotating 90° about X or Y.

    Inputs:
      triangles: (N, 3, 3) array of triangle vertices in STL millimetres.
    Outputs:
      list of dicts {rotation, bed_mm2, overhang_proxy_mm3}, best first.
      Sort key: contact below 1 mm² is treated as a failure, then lower
      overhang proxy, then larger contact area.
    Side effects: none.
    Units: bed_mm2 is square millimetres of triangles lying in the 0.05 mm
      slab; overhang_proxy_mm3 is downward projected area times mean height
      of those steep faces (a volume-like score, not a true support volume).
    """
    t = np.asarray(triangles, dtype=float)
    # Half the cross product is the triangle area vector; its length is area.
    cross = np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0]) / 2
    area = np.linalg.norm(cross, axis=1)
    rows = []
    # Axis 0/1/2 with the two signs covers: Y±90, X±90, identity and X 180.
    # The labels are the rotations a person would apply, not the remap itself.
    for axis, angle in enumerate([('Y -90°','Y +90°'), ('X +90°','X -90°'), ('unchanged','X 180°')]):
        for i, sign in enumerate((1,-1)):
            # Remap so the candidate bed face is the new Z, then sit on Z=0.
            z = t[:,:,axis]*sign
            z -= z.min()
            # Downward component of the area vector after the same remap.
            down = -cross[:,axis]*sign
            # A triangle counts as bed contact only if its highest vertex is
            # within 0.05 mm of the bed after the sit-on-bed shift.
            on_bed = z.max(axis=1) <= 0.05
            contact = float(area[on_bed].sum())
            # 0.707107 ≈ cos(45°): faces steeper than 45° from vertical that
            # are not themselves sitting on the bed contribute to the proxy.
            steep = (down > area*0.707107) & ~on_bed
            proxy = float(down[steep] @ z[steep].mean(axis=1))
            rows.append(dict(rotation=angle[i], bed_mm2=round(contact,2),
                             overhang_proxy_mm3=round(proxy,2)))
    # Prefer a real contact patch, then less overhang, then more contact.
    return sorted(rows, key=lambda r:(r['bed_mm2'] < 1, r['overhang_proxy_mm3'], -r['bed_mm2']))


if __name__ == '__main__':
    import sys, trimesh
    # CLI prints one dict per orientation; process=False keeps the STL as-is.
    for row in orientations(trimesh.load(sys.argv[1], force='mesh', process=False).triangles):
        print(row)
