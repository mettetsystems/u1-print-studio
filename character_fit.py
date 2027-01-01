"""Fit a neutral humanoid sculpt to a mechanical frame in millimetres."""
import json
from pathlib import Path

import numpy as np
import trimesh

import joint_build as jb
from frame_profiles import SHAPES, dimensions
from torso_frame import core, NAMES


def section(solid, z):
    """Bounding boxes of material islands at a horizontal landmark."""
    boxes = []
    for area in solid.slice(float(z)).decompose():
        if area.area() > 5:
            x,y,u,v = area.bounds()
            boxes.append(np.array([[x,y],[u,v]]))
    return sorted(boxes, key=lambda box: box[0,0])


def largest(solid, name, notes):
    islands = sorted(solid.decompose(), key=lambda s: s.volume(), reverse=True)
    if not islands or islands[0].volume()<1:
        raise ValueError(f"No solid {name}. Use an upright figure with separated limbs.")
    lost = sum(max(0,s.volume()) for s in islands[1:])
    if lost > .01:
        notes.append(f"{name}: excluded {lost:.2f} mm³ of disconnected geometry. Review the seam.")
    return islands[0]


def align(mesh, height, up, notes):
    if up == "auto":
        up = "Y" if mesh.extents[1] > mesh.extents[2] else "Z"
    if up not in ("Y","Z") or not 150 <= height <= 240:
        raise ValueError("Use Y or Z up and 150–240 mm standing height.")
    if up == "Y":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
    scale = height/mesh.extents[2]
    mesh.apply_scale(scale)
    mesh.apply_translation([0,0,-mesh.bounds[0,2]])
    body = jb.to_solid(mesh)
    if body is None or not mesh.is_volume:
        raise ValueError("Repair the STL into a closed, outward-facing solid first.")
    body = largest(body,"figure",notes)
    # Find two similarly sized calf sections before assuming a facing direction.
    # Thin weapon shafts and disconnected scraps cannot establish the lateral axis.
    for level in (.24,.28,.32,.20,.36):
        legs=[b for b in section(body,height*level) if min(b[1]-b[0])>.045*height
              and max(b[1]-b[0])<.22*height]
        if len(legs)!=2:
            continue
        delta=legs[1].mean(axis=0)-legs[0].mean(axis=0)
        if .08*height<np.linalg.norm(delta)<.50*height:
            break
    else:
        raise ValueError("Cannot identify both legs. Separate feet and legs in a neutral stance.")
    yaw=-np.degrees(np.arctan2(delta[1],delta[0]))
    body=body.rotate((0,0,yaw))
    legs=[b for b in section(body,height*level) if min(b[1]-b[0])>.045*height
          and max(b[1]-b[0])<.25*height]
    if len(legs)!=2:
        raise ValueError("Ambiguous leg alignment. Separate accessories and use a neutral stance.")
    mid = np.mean([b[:,0].mean() for b in legs])
    k=height/177.8
    # First crossing of the sagittal plane above the separated legs.
    for z in np.arange(.32*height,.56*height,.5*k):
        if any(b[0,0]<mid<b[1,0] for b in section(body,z)):
            break
    else:
        raise ValueError("Could not find the pelvis above the legs.")
    # Seat the pelvis base inside the widening crotch rather than on its first tangent.
    origin_z=z+27.5*k
    widths=[]
    centers=[]
    for level in (-16,-1,18):
        choices=[b for b in section(body,origin_z+level*k) if b[0,0]<mid<b[1,0]]
        if not choices:
            raise ValueError("Missing central torso section. Straighten the pose.")
        b=choices[0]
        widths.append((b[1]-b[0])/2)
        centers.append(b.mean(axis=0))
    center=np.r_[np.median(centers,axis=0),origin_z]
    body=body.translate(tuple(-center))
    # Compare measured radii after allowing for the shell, in nominal mm.
    target=np.r_[np.array(widths)[:,0]/k-7,np.median(np.array(widths)[:,1])/k-5.7]
    return body, target, dict(up=up, yaw_degrees=float(yaw), scale=float(scale), abdomen_from_base_mm=center.tolist(),
                               measured_radii_mm=np.round(widths,3).tolist())


def inside(s, axis, low, high):
    limits=[-500,500]*3
    limits[2*axis:2*axis+2]=[low,high]
    return s ^ jb.box(*limits)


def station(part,axis,at):
    # Rotate a lateral section onto XY to use the same section code.
    rows=section(part if axis==2 else part.rotate((0,-90,0)),at)
    if not rows:
        raise ValueError("Landmark outside sculpt. Check pose, up axis and scale.")
    b=max(rows,key=lambda b: np.prod(b[1]-b[0]))
    a,y=b.mean(axis=0)
    return np.array([a,y,at] if axis==2 else [at,y,-a])


def segment(body,k,notes):
    """Separate extremities first, then cut trunk bands in the frame coordinates."""
    parts={}
    centers={}
    joints=[]
    row=section(body,-2*k)
    torso=next((b for b in row if b[0,0]<0<b[1,0]),None)
    if torso is None:
        raise ValueError("Cannot center waist. Use an upright pose.")
    # A pose has gaps at the waist. T pose arms extend laterally above it.
    lateral=len(row)==1
    if lateral and (body.bounding_box()[3]-body.bounding_box()[0]) < 115*k:
        raise ValueError("Cannot separate arms. Leave a gap at the waist or extend both arms sideways.")
    if len(row) not in (1,3):
        raise ValueError("Ambiguous arms at waist. Use a clean A or T pose.")
    neck= min(np.arange(30,48,.5)*k,key=lambda z: sum(b[1,0]-b[0,0] for b in section(body,z)) or 1e6)
    rest=body
    for sign,side in ((-1,"left"),(1,"right")):
        border=torso[int(sign>0),0]
        if lateral:
            shoulder=border+sign*4*k
        else:
            inner=row[0 if sign<0 else 2][int(sign<0),0]
            shoulder=(border+inner)/2
        arm=inside(inside(body,2,-37*k,neck),0,*((-400,shoulder) if sign<0 else (shoulder,400)))
        arm=largest(arm,side+" arm",notes)
        rest=rest-arm
        ax=0 if lateral else 2
        bounds=arm.bounding_box()
        start=shoulder if lateral else bounds[5]-5*k
        end=bounds[3 if sign>0 else 0] if lateral else bounds[2]
        if abs(end-start)<32*k:
            raise ValueError("Arm too short for this frame. Extend the arms away from the torso.")
        elbow=start+.43*(end-start)
        pivot=station(arm,ax,start+np.sign(end-start)*.5*k)
        if not lateral:
            pivot[0]=shoulder
        parent="chest"
        for label,a,b in (("upper-arm",start,elbow),("forearm-hand",elbow,end)):
            key=side+"-"+label
            edge=elbow+np.sign(end-start)*(.5 if label=="forearm-hand" else -.5)
            keep_low=(label=="upper-arm")== (start<end)
            parts[key]=largest(inside(arm,ax,*((-400,edge) if keep_low else (edge,400))),key,notes)
            centers[key]=station(arm,ax,(a+b)/2)
            joints.append((parent,key,pivot))
            parent,pivot=key,station(arm,ax,elbow)
        leg=inside(inside(rest,2,-400,-24*k-.5),0,*((-400,0) if sign<0 else (0,400)))
        leg=largest(leg,side+" leg",notes)
        knee=-24*k+.47*(leg.bounding_box()[2]+24*k)
        parent="pelvis"
        for label,a,b in (("thigh",-24*k,knee),("shin-foot",knee,leg.bounding_box()[2])):
            key=side+"-"+label
            parts[key]=largest(inside(leg,2,b+.5 if label=="thigh" else -400,a-.5),key,notes)
            centers[key]=station(leg,2,(a+b)/2)
            joints.append((parent,key,station(leg,2,a-(1 if label=="thigh" else 0))))
            parent=key
    parts["head"]=largest(inside(rest,2,neck+.5,400),"head",notes)
    centers["head"]=station(rest,2,(neck+rest.bounding_box()[5])/2)
    joints.append(("chest","head",station(rest,2,neck)))
    for name,a,b,z in zip(NAMES,(-24,-8,8),(-8,8,neck/k),(-16,-1,18)):
        parts[name]=largest(inside(rest,2,a*k+.5,b*k-.5),name,notes)
        centers[name]=np.array([0.,0.,z*k])
    return parts,centers,joints


def latch(depth,face):
    """Two spring fingers with lead-in and extraction ramps in a stepped receiver."""
    # Local +Y is the panel side. Two Z lanes let opposed panels release independently.
    shoulder=-depth+1.65
    finger=jb.box(.55,1.55,shoulder,depth+.62,-.74,.74)
    barb=jb.hull(jb.box(.55,2.12,shoulder-.39,shoulder-.28,-.74,.74),
                 jb.box(.55,1.55,shoulder-1.38,shoulder+.06,-.74,.74))
    half=finger+barb
    clip=half+half.mirror((1,0,0))
    hole=jb.box(-1.77,1.77,-depth-1,depth+1,-.96,.96)+jb.box(-2.38,2.38,-depth-1,shoulder,-.96,.96)
    return [s.translate((0,0,1.32)).rotate((180 if face<0 else 0,0,0)) for s in (clip,hole)]


def link(a,b,r):
    return jb.hull(jb.ball(r,*a),jb.ball(r,*b))


def skeleton(preset,height,armor,centers,joints):
    parts,_,depth,_=core(preset,height,.25,armor,studs=False)
    frames={}
    depths={}
    for name,part in parts.items():
        vertices,faces=part.val().tessellate(.03,.12)
        frames[name]=jb.to_solid(trimesh.Trimesh([v.toTuple() for v in vertices],faces))
        depths[name]=depth
    for name,c in centers.items():
        if name not in frames:
            d=3.5 if armor else 3.2
            depths[name]=d
            frames[name]=jb.box(-d,d,-d,d,-3.6,3.6).translate(c)
    # Parent ball and split socket on the child. The throat faces the parent stem.
    for parent,child,p in joints:
        a,b=centers[parent],centers[child]
        direction=a-p
        axis=direction/np.linalg.norm(direction)
        if np.linalg.norm(b-p)<8 or np.linalg.norm(a-p)<8:
            raise ValueError("Joint spacing too short for a retained socket at "+child)
        frames[parent]-=jb.ball(4.2,*p)
        frames[parent]+=link(a,p,1.12)+jb.ball(2.4,*p)
        cup=jb.ball(3.85,*p)+link(b,p,1.6)
        relief=jb.ball(2.65)+jb.cyl(2.23,0,5)+jb.box(-.42,.42,-5,5,-.65,5)
        frames[child]+=cup-jb.place(relief,p,axis)
    return frames,depths


def rotation(solid,p,axis,angle):
    m=trimesh.transformations.rotation_matrix(np.radians(angle),axis,p)
    return solid.transform(m[:3].tolist())


def convert(source,output,preset="auto",armored=False,height=177.8,up="auto",tooling=None):
    notes=[]
    height=float(height)
    mesh=jb.load(source)
    body,target,alignment=align(mesh,height,up,notes)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(
        np.radians(alignment["yaw_degrees"]),[0,0,1]))
    mesh.apply_translation(-np.array(alignment["abdomen_from_base_mm"]))
    mesh.export(output/"aligned-source.stl")
    if preset=="auto":
        preset=min(SHAPES,key=lambda n: np.linalg.norm(target-dimensions(n,armored)))
    if preset not in SHAPES or type(armored) is not bool:
        raise ValueError("Unknown character profile or armor selection.")
    k=height/177.8
    sections,centers,joints=segment(body,k,notes)
    frames,depths=skeleton(preset,height,armored,centers,joints)
    # Trim each panel around adjacent moving bodies and their bearing envelopes.
    cuts={n:[] for n in centers}
    motions=[]
    for parent,child,p in joints+[("pelvis","abdomen",np.array([0,0,-8*k])),
                                  ("abdomen","chest",np.array([0,0,8*k]))]:
        axis=[0,0,1] if child=="abdomen" else [1,0,0]
        if "upper-arm" in child and abs(centers[child][0]-p[0])>abs(centers[child][2]-p[2]):
            axis=[0,1,0]
        motions.append((parent,child,p,axis))
        for name,other in ((parent,child),(child,parent)):
            cuts[name].append(jb.ball(4.25,*p))
            # Sweep only the local seam so a distant fingertip cannot erase the chest.
            local=sections[other] ^ jb.ball((32 if child=="head" else 21)*k,*p)
            for angle in (-15,-7.5,0,7.5,15):
                cuts[name].append(rotation(local,p,axis,angle))
            for a in (-15,-7.5,0,7.5,15):
                cuts[name].append(rotation(frames[other],p,axis,a))
    for name in ("abdomen","chest"):
        cuts[name].append(jb.xcyl(1.56,-5*k-.3,5*k+.3,z=8*k))
    templates=tooling(output,depths) if tooling else {}
    mounts={}
    panels={}
    for name,c in centers.items():
        d=depths[name]
        carrier=frames[name]
        # Extrude the XZ footprint through the mid-plane to leave a Y withdrawal path.
        footprint=carrier.rotate((90,0,0)).project().offset(.28)
        cavity=footprint.extrude(2*(d+.25)).translate((0,0,-d-.25)).rotate((-90,0,0)).translate((0,c[1],0))
        # Stepped projections clear the withdrawal path of angled links beyond the
        # main carrier slab without thinning the panel at its clip roots.
        bounds=carrier.bounding_box()
        for side in (-1,1):
            extent=side*(bounds[4 if side>0 else 1]-c[1])
            for start in np.arange(d,extent,1.):
                far=c[1]+side*(start+.001)
                cap=inside(carrier,1,*((far,400) if side>0 else (-400,far)))
                if cap.is_empty():
                    continue
                cross=cap.rotate((90,0,0)).project().offset(.25)
                end=start+1.25
                swept=cross.extrude(end).rotate((-90,0,0)).translate((0,c[1]-(end if side<0 else 0),0))
                cavity+=swept
        shell=sections[name]-cavity-jb.union(*cuts[name])
        mount=c.copy()
        if name=="abdomen":
            mount[0]=min(5.8,dimensions(preset,armored)[1]*k-2.65)
            if mount[0]<4.9:
                # Move the lower lane above the swivel bore in a narrow waist.
                mount[2]=.28*k
        sites={}
        for side,sign in (("front",1),("back",-1)):
            key=name+"-"+side
            if templates:
                clip,hole=[part.translate((0,0,1.32)).rotate((180 if sign<0 else 0,0,0))
                           for part in templates[d]]
            else:
                clip,hole=latch(d,sign)
            skin=inside(shell,1,*((c[1]+.14,400) if sign>0 else (-400,c[1]-.14)))
            sites[key]=(largest(skin,key,notes),clip,hole)
        # Keep both spring fingers rooted, moving the paired slots together
        # across the abdomen if the sculpt has a local recess.
        candidates=[mount]
        if name=="abdomen":
            candidates.extend([mount*[-1,1,1],np.array([0.,0.,.28*k])])
        for at in candidates:
            if all((skin ^ clip.translate(at)).volume()>.85 for skin,clip,_ in sites.values()):
                break
        else:
            raise ValueError(f"{name} lacks clip backing. Choose a smaller frame or thicker sculpt.")
        mounts[name]=at.tolist()
        for key,(skin,clip,hole) in sites.items():
            frames[name]-=hole.translate(at)
            panels[key]=skin+clip.translate(at)
    solids={**frames,**panels}
    # Save fit coupons separately so they cannot be confused with assembly parts.
    coupons=output/"coupons"
    coupons.mkdir()
    for d in sorted(set(depths.values())):
        clip,hole=latch(d,1)
        receiver=jb.box(-4,4,-d,d,-3.6,3.6)-hole
        test_panel=jb.box(-4,4,d+.25,d+2.25,-3.6,3.6)+clip
        for label,part in (("receiver",receiver),("panel",test_panel)):
            jb.to_mesh(part).export(coupons/f"{2*d:.3f}mm-{label}.stl")
    report=dict(clip=dict(throat_mm=3.54,barb_span_mm=4.24,undercut_per_side_mm=.35,
                         retention="untested",withdrawal_axis="±Y"),
                preset=preset,armored=armored,height=height,alignment=alignment,
                mounts=mounts,warnings=notes,
                joints=[],overlap_mm3={},parts=list(solids))
    groups={n:jb.union(frames[n],panels[n+"-front"],panels[n+"-back"]) for n in centers}
    for parent,child,p,axis in motions:
        collisions={}
        for angle in (-15,-7.5,0,7.5,15):
            moved=rotation(groups[child],p,axis,angle)
            collisions[str(angle)]=round((groups[parent]^moved).volume(),4)
        if max(collisions.values())>.001:
            notes.append(f"{child}: motion interference. Review sampled angles.")
        report["joints"].append(dict(parent=parent,child=child,pivot=p.tolist(),axis=axis,overlap_mm3=collisions))
    meshes=[]
    report["frame_outside_mm3"]={}
    for name,frame in frames.items():
        outside=(frame-body).volume()
        if outside>.01:
            report["frame_outside_mm3"][name]=round(outside,3)
    if report["frame_outside_mm3"]:
        notes.append("Exposed frame at "+", ".join(report["frame_outside_mm3"])+". Review alignment.")
    for name,s in solids.items():
        if len(s.decompose())!=1 or not jb.to_mesh(s).is_volume:
            raise ValueError("Disconnected or invalid "+name+". Review pose or thickness.")
        other_names=list(solids)[:len(meshes)]
        for other in other_names:
            if s.min_gap(solids[other],.01)>.001:
                continue
            overlap=(s^solids[other]).volume()
            if overlap>.001:
                report["overlap_mm3"][name+"/"+other]=round(overlap,4)
        mesh=jb.to_mesh(s)
        mesh.export(output/(name+".stl"))
        meshes.append(mesh)
    if report["overlap_mm3"]:
        notes.append("Resting overlaps detected. Review fit.json before printing.")
    trimesh.util.concatenate(meshes).export(output/"assembly.stl")
    (output/"fit.json").write_text(json.dumps(report,indent=2))
    return report
