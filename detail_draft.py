"""Prepare editable upright figure parts and subframes from a common landmark map."""
from pathlib import Path
import tempfile

import numpy as np

import character_fit as cf
from frame_profiles import SHAPES, dimensions
import joint_build as jb
import joint_catalog as jc


def halves(stock, axis, at, sign, name, notes):
    normal = np.eye(3)[axis]*sign
    distal = stock.trim_by_plane(normal, sign*at+.22)
    proximal = stock.trim_by_plane(-normal, -sign*at+.22)
    return (cf.largest(proximal,name,notes), cf.largest(distal,name,notes))


def divide(mesh, notes, up="auto"):
    # Analyze in nominal units, so all the section tolerances remain independent
    # of the chosen print height. Keep the original triangle surfaces at cuts.
    body, target, alignment = cf.align(mesh,177.8,up,notes)
    parts, _, links = cf.segment(body,1,notes)
    pivots = {child:p for _,child,p in links}
    lateral = len(cf.section(body,-2)) == 1
    for side,sign in (("left",-1),("right",1)):
        prefix = "west " if sign<0 else "east "
        upper = parts.pop(side+"-upper-arm")
        lower = parts.pop(side+"-forearm-hand")
        thigh = parts.pop(side+"-thigh")
        shin = parts.pop(side+"-shin-foot")
        shoulder = pivots[side+"-upper-arm"]
        # The inboard butterfly is a separate piece of the chest. Keep its
        # lower border above the abdominal rocker and its outer face at the arm.
        edge = shoulder[0]-sign*min(8.5,abs(shoulder[0])*.39)
        patch = cf.inside(parts["chest"],2,12,400)
        _,yoke = halves(patch,0,edge,sign,prefix+"shoulder yoke",notes)
        parts[prefix+"shoulder yoke"] = yoke
        parts["chest"] = cf.largest(parts["chest"]-cf.inside(patch,0,*(
            (-400,edge+.22) if sign<0 else (edge-.22,400))),"chest",notes)
        axis,direction = (0,sign) if lateral else (2,-1)

        def cut(solid, fraction, key, ax=2, sense=-1):
            lo,hi = np.asarray(solid.bounding_box()).reshape(2,3)[:,ax]
            at = lo+(hi-lo)*(fraction if sense>0 else 1-fraction)
            return halves(solid,ax,at,sense,prefix+key,notes)

        parts[prefix+"shoulder cap"],parts[prefix+"upper arm"] = cut(upper,.43,"bicep",axis,direction)
        parts[prefix+"forearm"],parts[prefix+"hand"] = cut(lower,.64,"wrist",axis,direction)
        parts[prefix+"hip cuff"],parts[prefix+"thigh"] = cut(thigh,.32,"thigh")
        parts[prefix+"shin"],bottom = cut(shin,.52,"shin")
        parts[prefix+"boot"],parts[prefix+"foot"] = cut(bottom,.52,"ankle")
    return parts,lateral,target,alignment


def blank(objects, preset):
    """Joint layout stock for an unsourced draft. Avoid imposing a character sculpt."""
    pieces={}
    hip,waist,chest,depth=dimensions(preset)
    for o in objects:
        name=o["name"]
        x,z,_=o["center"]
        w,h,d=o["size"]
        # Move each chain with its root, identically on standard and armored kits.
        if name in ("chest","pelvis","abdomen"):
            w=dict(chest=16+(chest-10)*.7, pelvis=20+(hip-10)*.8,abdomen=16+(waist-8))[name]
            d+=depth-4
        elif o["group"]=="Arms":
            x+=np.sign(x)*(chest-10)*.35
        elif o["group"]=="Legs":
            x+=np.sign(x)*(hip-10)*.2
        half=np.array([w,d,h])*.5
        half[2]-=.14
        if "shoulder" in name:
            half[0]-=.14
        # A narrow flat rim on each end seats the joint against real material.
        def ring(t):
            return jb.cyl(1,t-.02,t+.02).scale((half[0],half[1],1))
        piece=jb.hull(ring(-half[2]+.02),ring(half[2]-.02),
                      jb.ball(1).scale((half[0]*1.04,half[1]*1.04,half[2])))
        pieces[name]=piece.translate((x,0,z))
    return pieces


def seam(a,b,idx,sign):
    """Center on common stock near the cut, including non-circular limbs."""
    ba,bb=[np.array(s.bounding_box()).reshape(2,3) for s in (a,b)]
    where=(ba[int(sign>0),idx]+bb[int(sign<0),idx])/2
    def near(s,edge,d):
        bounds=cf.inside(s,idx,*sorted((edge,edge+d))).bounding_box()
        return np.array(bounds).reshape(2,3)
    sa=near(a,ba[int(sign>0),idx],-sign*.45)
    sb=near(b,bb[int(sign<0),idx],sign*.45)
    point=(np.maximum(sa[0],sb[0])+np.minimum(sa[1],sb[1]))/2
    point[idx]=where
    return point


def prepare(job):
    root=Path(job["root"])
    folder=Path(job["out"])
    plan=job["plan"]
    height=job["height"]
    scale=height/100
    preset=job.get("preset","auto")
    armored=job.get("armored",False)
    subframe=job.get("subframe",False)
    notes=[]
    if job.get("source"):
        mesh=jb.load(job["source"])
        if not mesh.is_volume:
            import shutil
            if not shutil.which("blender"):
                raise ValueError("Use a closed STL or repair the figure in Blender first.")
            import character_native
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                temp=Path(tmp)
                (temp/"native").mkdir()
                shutil.copyfile(job["source"],temp/"native/source.stl")
                character_native.blender(temp)
                mesh=jb.load(temp/"native/clean.stl")
                notes.append("Blender repaired the source. Compare fine details with the original.")
        parts,lateral,target,alignment=divide(mesh,notes,job.get("up","auto"))
        if preset=="auto":
            preset=min(SHAPES,key=lambda n:np.linalg.norm(target-dimensions(n)))
        plan["alignment"]=alignment
        parts={name:s.scale(height/177.8) for name,s in parts.items()}
    else:
        if preset=="auto":
            preset="Women / Rectangle"
        lateral=False
        parts={name:s.scale(scale) for name,s in blank(plan["objects"],preset).items()}

    sites={n:[] for n in parts}
    for e in plan["joints"]:
        name=e["name"]
        role=name.split()[-1]
        side=-1 if name.startswith("west") else 1
        a,b=e["object"],e["child"]
        across=role in ("butterfly","shoulder") or (lateral and role in ("bicep","elbow","wrist"))
        idx=0 if across else 2
        sign=side if across else 1 if role in ("neck","torso","waist") else -1
        axis=np.eye(3)[idx]*sign
        p=seam(parts[a],parts[b],idx,sign)
        # For a hanging arm the seam spans the side of the chest, not the
        # maximum breadth of the sleeve. Use the shoulder itself as the cut.
        if job.get("source") and role=="butterfly":
            p=cf.station(parts[b],0,parts[b].bounding_box()[0 if side>0 else 3]+side*.1)
            p[0]-=side*.32*height/177.8
        if job.get("source") and role=="shoulder":
            p[0]=parts[b].bounding_box()[0 if side>0 else 3]
        hint=[0,1,0] if across or role=="ankle" else [1,0,0]
        if role=="wrist":
            hint=([0,0,1] if across else [1,0,0]) if side>0 else [0,1,0]
            e["wrist_orientation"]="vertical" if side>0 else "horizontal"
        card,vert=jc.placement_between([0,0,0],axis)
        e.update(contact_mm=p.tolist(),axis=axis.tolist(),x_axis=hint,cardinal=card,vertical=vert,
                 auto_mm=round(e["auto_mm"]*scale,3))
        sites[a].append((p,axis,e["auto_mm"]))
        sites[b].append((p,-axis,e["auto_mm"]))
    for obj in plan["objects"]:
        name=obj["name"]
        stock=parts[name]
        if subframe:
            stock=carrier(stock,name,sites[name],preset,armored,scale)
        mesh=jb.to_mesh(stock)
        if not mesh.is_volume or len(stock.decompose())!=1:
            raise ValueError(f"Check {name}. The section is open or disconnected.")
        path=folder/(name.replace(" ","-")+".stl")
        mesh.export(path)
        obj.update(file=str(path.relative_to(root)),part=name,center=mesh.bounds.mean(axis=0).tolist(),
                   size=mesh.extents.tolist(),shape="mesh",edited_mesh=True)
    plan.update(mode="parts",lateral=lateral,size_mm=height,prep_notes=notes,subframe=subframe,
                reason=f"{height:g} mm · 24 sections · check pin strength and clearance")
    if subframe:
        plan.update(preset=preset,armored=armored)
        plan["reason"]+=f" · {preset} "+("reinforced" if armored else "standard")+" subframe"
    return plan


def carrier(stock,name,sites,preset,armored,scale):
    """Inboard webs and full-size mounting pads, clipped to the original silhouette."""
    lo,hi=np.array(stock.bounding_box()).reshape(2,3)
    center=(lo+hi)*.5
    widths=dimensions(preset,armored)
    half=(hi-lo)*(.36 if armored else .29)
    if name in ("pelvis","abdomen","chest"):
        half[0]=widths[("pelvis","abdomen","chest").index(name)]*scale/1.778
        half[1]=widths[3]*scale/1.778
    pads=[jb.ball(1).scale(half).translate(center)]
    for p,axis,size in sites:
        if name in ("abdomen","pelvis") and axis[2] and (name=="pelvis")==bool(axis[2]>0):
            # Keep a full rim and anchor behind the waist socket.
            radius,depth=.75*size+1.02,size*1.05
        else:
            radius,depth=size*(.57 if armored else .51),size*.52
        pads.append(jb.place(jb.cyl(radius,-depth,0),p,axis))
    return jb.hull(*pads) ^ stock
