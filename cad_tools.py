"""Local parametric CAD tools. All dimensions are millimeters."""
import json
import math
from pathlib import Path
import sys
from uuid import uuid4

OUTPUT = Path(__file__).resolve().parent / 'outputs'


def dimensions(**values):
    if any(not 0 < v <= 270 for v in values.values()):
        raise ValueError('Dimensions must be positive and at most 270 mm')
    return values


def export(parts, params):
    import cadquery as cq
    folder = OUTPUT / uuid4().hex
    folder.mkdir(parents=True)
    result = dict(parameters_mm=params, parts={})
    for name, obj in parts.items():
        shape = obj.val()
        if not shape.isValid() or len(shape.Solids()) != 1 or shape.Volume() <= 0:
            raise ValueError(f'Invalid solid: {name}')
        bounds = shape.BoundingBox()
        files = {}
        for ext in ('step', 'stl'):
            path = folder / f'{name}.{ext}'
            cq.exporters.export(obj, str(path), tolerance=0.02, angularTolerance=0.1)
            files[ext] = str(path)
        files['size_mm'] = [round(n, 4) for n in (bounds.xlen, bounds.ylen, bounds.zlen)]
        result['parts'][name] = files
    (folder/'design.json').write_text(json.dumps(result, indent=2))
    return result


def make_spacer(outer_mm: float, bore_mm: float, height_mm: float) -> dict:
    """Make a cylindrical spacer with a concentric through hole. Supply diameters and height in mm."""
    params = dimensions(outer_mm=outer_mm, bore_mm=bore_mm, height_mm=height_mm)
    if outer_mm <= bore_mm:
        raise ValueError('Outer diameter must exceed bore')
    import cadquery as cq
    part = cq.Workplane('XY').circle(outer_mm/2).circle(bore_mm/2).extrude(height_mm)
    return export({'spacer':part}, params)


def make_hinge(length_mm: float, pin_mm: float, wall_mm: float,
               clearance_mm: float, leaf_mm: float) -> dict:
    """Make separate three-knuckle hinge leaves and loose pin, free rotation about Z.
    Specify axial length, pin diameter, barrel wall, radial and axial gap (same value),
    and flat leaf extension beyond barrel, all in mm. No pin retention or screw holes.
    """
    params = dimensions(length_mm=length_mm, pin_mm=pin_mm, wall_mm=wall_mm,
                        clearance_mm=clearance_mm, leaf_mm=leaf_mm)
    bore = pin_mm/2 + clearance_mm
    radius = bore + wall_mm
    third = (length_mm - 2*clearance_mm)/3
    if (third <= wall_mm or clearance_mm >= wall_mm or
            max(2*radius, radius+leaf_mm+clearance_mm) > 270 or length_mm+2 > 270):
        raise ValueError('Adjust dimensions for clearance, knuckle length or plate size')
    import cadquery as cq
    def cylinder(r,z,h):
        return cq.Workplane('XY',origin=(0,0,z)).circle(r).extrude(h)
    def leaf(indices):
        start = radius+clearance_mm
        end = radius+leaf_mm+clearance_mm
        obj = cq.Workplane('XY').box(leaf_mm,wall_mm,length_mm).translate(
            ((start+end)/2,0,length_mm/2))
        for i in indices:
            z = i*(third+clearance_mm)
            root = radius-wall_mm/2
            bridge = cq.Workplane('XY').box(start-root+leaf_mm/2,wall_mm,third).translate(
                ((start+leaf_mm/2+root)/2,0,z+third/2))
            obj = obj.union(bridge).union(cylinder(radius,z,third))
        return obj.cut(cylinder(bore,-1,length_mm+2))
    return export({'outer_leaf':leaf([0,2]),
                   'middle_leaf':leaf([1]).rotate((0,0,0),(0,0,1),180),
                   'pin':cylinder(pin_mm/2,-1,length_mm+2)},params)


if __name__ == '__main__':
    if sys.argv[1:] == ['--test']:
        import tempfile
        import cadquery as cq
        from mcp.server.fastmcp import FastMCP
        with tempfile.TemporaryDirectory() as tmp:
            OUTPUT = Path(tmp)
            spacer = make_spacer(24,6,4)['parts']['spacer']
            obj = cq.importers.importStep(spacer['step']).val()
            assert math.isclose(obj.Volume(), math.pi*(144-9)*4,rel_tol=1e-6)
            parts = make_hinge(36,4,2,.25,16)['parts']
            solids = [cq.importers.importStep(p['step']).val() for p in parts.values()]
            for i,a in enumerate(solids):
                for b in solids[:i]:
                    assert a.intersect(b).Volume() < 1e-6
        print('CAD export and static assembly checks passed')
    else:
        from mcp.server.fastmcp import FastMCP
        server = FastMCP('U1 CAD')
        server.tool()(make_spacer)
        server.tool()(make_hinge)
        server.run(transport='stdio')
