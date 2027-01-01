"""Native tools for the studio character worker. Only bundled scripts are run."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

FREECAD = """
import FreeCAD as App, Part, json
from pathlib import Path
folder = Path(__file__).parent
doc = App.newDocument("Latches")
for index,d in enumerate(json.loads((folder/"depths.json").read_text())):
    t=-d+1.65
    # Same lead-in, undercut and release ramp as the CPU latch.
    outline=[(.55,d+.62),(.55,t-1.38),(1.55,t-1.38),(2.12,t-.39),
             (2.12,t-.28),(1.55,t+.06),(1.55,d+.62)]
    points=[App.Vector(x,y,-.74) for x,y in outline]
    finger=Part.Face(Part.makePolygon(points+points[:1])).extrude(App.Vector(0,0,1.48))
    pair=Part.makeCompound([finger,finger.mirror(App.Vector(),App.Vector(1,0,0))])
    bore=Part.makeBox(3.54,2*d+2,1.92,App.Vector(-1.77,-d-1,-.96))
    pocket=Part.makeBox(4.76,2.65,1.92,App.Vector(-2.38,-d-1,-.96))
    for label,shape in [("clip",pair),("receiver",bore.fuse(pocket).removeSplitter())]:
        obj=doc.addObject("Part::Feature",label+str(index))
        obj.Shape=shape
        obj.Label=label+" half depth "+str(d)+" mm"
        shape.exportStl(str(folder/(label+str(index)+".stl")))
doc.recompute()
doc.saveAs(str(folder/"latches.FCStd"))
"""

BLENDER = """
import bpy, bmesh, json
from pathlib import Path
from mathutils import Vector
folder=Path(__file__).parent.parent
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.unit_settings.system='METRIC'
scene.unit_settings.scale_length=.001
def load(path):
    if hasattr(bpy.ops.wm,'stl_import'):
        bpy.ops.wm.stl_import(filepath=str(path))
    else:
        bpy.ops.import_mesh.stl(filepath=str(path))
    return bpy.context.object

if not (folder/'fit.json').exists():
    obj=load(folder/'native/source.stl')
    m=bmesh.new()
    m.from_mesh(obj.data)
    bmesh.ops.remove_doubles(m,verts=list(m.verts),dist=max(obj.dimensions)*1e-7)
    bmesh.ops.recalc_face_normals(m,faces=list(m.faces))
    needs_repair=any(not e.is_manifold for e in m.edges)
    m.to_mesh(obj.data)
    m.free()
    if needs_repair:
        obj.data.remesh_voxel_size=max(obj.dimensions)/384
        bpy.ops.object.voxel_remesh()
        (folder/'native/remeshed.txt').write_text('Voxel repair at 1/384 of maximum extent')
    path=str(folder/'native/clean.stl')
    if hasattr(bpy.ops.wm,'stl_export'):
        bpy.ops.wm.stl_export(filepath=path)
    else:
        bpy.ops.export_mesh.stl(filepath=path)
else:
    report=json.loads((folder/'fit.json').read_text())
    objects={}
    pivots={j['child']:j['pivot'] for j in report['joints']}
    for name in report['parts']:
        obj=load(folder/(name+'.stl'))
        obj.name=name
        objects[name]=obj
        if name in pivots:
            pivot=Vector(pivots[name])
            for v in obj.data.vertices:
                v.co-=pivot
            obj.location+=pivot
    bpy.context.view_layer.update()
    parents={j['child']:j['parent'] for j in report['joints']}
    parents['pin']='abdomen'
    for name in objects:
        if name.endswith(('-front','-back')):
            parents[name]=name.rsplit('-',1)[0]
    for name,parent in parents.items():
        obj=objects[name]
        obj.parent=objects[parent]
        obj.matrix_parent_inverse=obj.parent.matrix_world.inverted()
    bpy.ops.wm.save_as_mainfile(filepath=str(folder/'character.blend'))
"""


def blender(folder):
    script=folder/"native"/"assembly.py"
    script.write_text(BLENDER)
    res=subprocess.run(["blender","--background","--factory-startup","--disable-autoexec",
                        "--python-exit-code","1","--python",str(script)],timeout=150,
                       capture_output=True,text=True,errors="replace")
    if res.returncode:
        raise ValueError("Blender character processing failed: "+(res.stdout+res.stderr)[-300:])


def templates(folder,depths):
    from mcp_freecad import console
    dest=folder/"native"
    unique=sorted(set(depths.values()))
    (dest/"depths.json").write_text(json.dumps(unique))
    script=dest/"latches.py"
    script.write_text(FREECAD)
    result=console(script)
    if result.returncode or not (dest/"latches.FCStd").exists():
        raise ValueError("FreeCAD latch generation failed: "+(result.stdout+result.stderr)[-300:])
    import joint_build as jb
    shapes={}
    for i,d in enumerate(unique):
        pair=[jb.to_solid(jb.load(dest/(label+str(i)+".stl"))) for label in ("clip","receiver")]
        if any(part is None for part in pair):
            raise ValueError("Invalid FreeCAD latch solids")
        shapes[d]=pair
    return shapes


def run(job):
    from character_fit import convert
    folder=Path(job["out"])
    source=Path(job["source"])
    native=folder/"native"
    native.mkdir()
    sys.path.insert(0,str(Path(__file__).parent/"pod"))
    use_blender=bool(shutil.which("blender"))
    use_freecad=any(shutil.which(b) for b in ("freecadcmd","FreeCADCmd","freecad","FreeCAD"))
    if use_blender:
        shutil.copyfile(source,native/"source.stl")
        blender(folder)
        source=native/"clean.stl"
    report=convert(source,folder,**job["options"],tooling=templates if use_freecad else None)
    if (native/"remeshed.txt").exists():
        report["warnings"].append("Blender repaired open geometry by voxel remeshing. Check fine surface detail.")
    if use_blender:
        blender(folder)
    # Native intermediate meshes are temporary worker copies. Preserve the assembly,
    # construction scripts and depth parameters without publishing duplicate STLs.
    for path in native.glob("*.stl"):
        path.unlink()
    report["tools"]=["Manifold3D","CadQuery"]+["Blender"]*use_blender+["FreeCAD"]*use_freecad
    report["source"]=str(Path(job["source"]).relative_to(job["root"]))
    (folder/"fit.json").write_text(json.dumps(report,indent=2))
    return report
