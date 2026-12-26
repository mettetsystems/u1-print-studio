"""Rank six bed faces using triangle area and distance to bed. No slicer simulation."""
import numpy as np


def orientations(triangles):
    t = np.asarray(triangles, dtype=float)
    cross = np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0]) / 2
    area = np.linalg.norm(cross, axis=1)
    rows = []
    for axis, angle in enumerate([('Y -90°','Y +90°'), ('X +90°','X -90°'), ('unchanged','X 180°')]):
        for i, sign in enumerate((1,-1)):
            z = t[:,:,axis]*sign
            z -= z.min()
            down = -cross[:,axis]*sign
            on_bed = z.max(axis=1) <= 0.05
            contact = float(area[on_bed].sum())
            steep = (down > area*0.707107) & ~on_bed
            proxy = float(down[steep] @ z[steep].mean(axis=1))
            rows.append(dict(rotation=angle[i], bed_mm2=round(contact,2),
                             overhang_proxy_mm3=round(proxy,2)))
    return sorted(rows, key=lambda r:(r['bed_mm2'] < 1, r['overhang_proxy_mm3'], -r['bed_mm2']))


if __name__ == '__main__':
    import sys, trimesh
    for row in orientations(trimesh.load(sys.argv[1], force='mesh', process=False).triangles):
        print(row)
