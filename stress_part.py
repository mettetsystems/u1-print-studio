"""Coarse linear elasticity comparison in mm, N and MPa. No printer defaults."""
import itertools
import json
import sys

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve
import trimesh


def discretize(mesh, resolution):
    from joint_build import to_solid
    solid = to_solid(mesh)
    if not mesh.is_volume or solid is None or mesh.body_count != 1:
        raise ValueError('Use one closed, connected solid')
    pitch = mesh.extents.max()/resolution
    lo, hi = mesh.bounds
    shape = np.ceil(mesh.extents/pitch).astype(int)
    grid = np.zeros(shape, dtype=bool)
    z = lo[2] + (np.arange(shape[2])+.5)*pitch
    for i, j in np.ndindex(*shape[:2]):
        x, y = lo[:2] + (np.array([i, j])+.5)*pitch
        hits = solid.ray_cast([x,y,lo[2]-1], [x,y,hi[2]+1])
        for hit in hits:
            if abs(hit.normal[2]) > 1e-8:
                grid[i,j,z > hit.position[2]] = hit.normal[2] < 0
    cells = np.argwhere(grid)
    if ndimage.label(grid)[1] != 1 or np.any(np.ptp(cells, axis=0) < 1):
        raise ValueError('Mesh too coarse to resolve this section or connectivity')
    # Six conforming tetrahedra per occupied cube, sharing its body diagonal.
    paths = [np.vstack([np.zeros(3, int), np.eye(3, dtype=int)[list(order)].cumsum(0)])
             for order in itertools.permutations(range(3))]
    points = cells[:, None, None, :] + np.array(paths)
    nodes, ids = np.unique(points.reshape(-1, 3), axis=0, return_inverse=True)
    return lo+nodes*pitch, ids.reshape(-1, 4), pitch


def solve(mesh, fixed, force, young, nu, resolution=10):
    force = np.asarray(force, float)
    if (fixed not in ('x-', 'x+', 'y-', 'y+', 'z-', 'z+') or force.shape != (3,)
            or not np.isfinite([*force, young, nu]).all() or not np.linalg.norm(force)
            or young <= 0 or not -1 < nu < .5 or not 6 <= resolution <= 14):
        raise ValueError('Supply a fixed face, nonzero force vector in N, E > 0 MPa, -1 < Poisson < 0.5, grid 6–14')
    nodes, tet, pitch = discretize(mesh, resolution)
    coords = nodes[tet]
    jac = coords[:, 1:] - coords[:, :1]
    gradient = np.linalg.inv(jac).transpose(0, 2, 1)
    gradient = np.concatenate([-gradient.sum(axis=1, keepdims=True), gradient], axis=1)
    strain = np.zeros((len(tet), 6, 12))
    for i in range(3):
        strain[:, i, i::3] = gradient[:, :, i]
        j = (i+1)%3
        strain[:, i+3, i::3] = gradient[:, :, j]
        strain[:, i+3, j::3] = gradient[:, :, i]
    shear = young/(2*(1+nu))
    hooke = np.diag([2*shear]*3+[shear]*3)
    hooke[:3, :3] += young*nu/((1+nu)*(1-2*nu))
    stiffness = (strain.transpose(0,2,1) @ hooke @ strain)*(pitch**3/6)
    dofs = (tet[:,:,None]*3 + np.arange(3)).reshape(-1,12)
    indices = np.broadcast_arrays(dofs[:,:,None], dofs[:,None,:])
    matrix = sparse.coo_matrix((stiffness.ravel(), tuple(i.ravel() for i in indices)),
                               shape=(nodes.size, nodes.size)).tocsr()
    position = nodes[:, 'xyz'.index(fixed[0])]
    ends = sorted([position.min(), position.max()], reverse=fixed[1]=='+')
    free = np.repeat(position != ends[0], 3)
    loaded = position == ends[1]
    rhs = np.zeros_like(nodes)
    # Consistent uniform traction on end triangles, including edge nodes.
    triangles = tet[loaded[tet].sum(axis=1) == 3]
    boundary = triangles[loaded[triangles]]
    np.add.at(rhs, boundary, force/len(boundary))
    u = np.zeros(nodes.size)
    u[free] = spsolve(matrix[free][:,free], rhs.ravel()[free])
    stress = (hooke @ strain @ u[dofs, None]).squeeze(-1)
    if not np.isfinite(stress).all():
        raise ValueError('Singular or nonfinite solution')
    xx, yy, zz, xy, yz, zx = stress.T
    mises = np.sqrt(((xx-yy)**2+(yy-zz)**2+(zz-xx)**2)/2+3*(xy**2+yz**2+zx**2))
    return dict(fixed=fixed, force_n=force.tolist(), young_mpa=young, poisson=nu, pitch_mm=float(pitch),
                elements=len(tet), volume_ratio=float(len(tet)*pitch**3/(6*mesh.volume)),
                max_displacement_mm=float(np.linalg.norm(u.reshape(-1,3),axis=1).max()),
                peak_von_mises_mpa=float(mises.max()),
                assumptions='Voxel approximation, solid isotropic linear elasticity, clamped end, uniform opposite-end traction. Compare grids and test coupons. Thin details, infill, layers and failure are unresolved.')


if __name__ == '__main__':
    path, face, vector, modulus, ratio, grid = sys.argv[1:]
    print(json.dumps(solve(trimesh.load(path, force='mesh'), face, vector.split(','),
                           float(modulus), float(ratio), int(grid)), indent=2))
