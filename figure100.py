"""100 mm humanoid articulation chart. No character appearance is prescribed."""

PROFILE = "humanoid-100"


def chart(seg, link, mirror):
    # Chart coordinates are X across and Y up. Depth is the third dimension.
    trunk = [seg("head",0,93,12,14,13,"round"), seg("chest",0,77,16,18,13),
             seg("abdomen",0,64,16,8,11), seg("pelvis",0,55,20,10,12)]
    spine = [link("neck","chest","head","ball_hinge"),
             link("torso","abdomen","chest","rocker"),
             link("waist","pelvis","abdomen","ball")]
    limbs = [seg("shoulder yoke",10.5,80,5,10,10,"limb"),
             seg("shoulder cap",17,79,8,12,9,"limb"),
             seg("upper arm",17,68,8,10,8,"limb"),
             seg("forearm",17,55,7,16,7,"limb"),
             seg("hand",17,42,6,10,6,"round"),
             seg("hip cuff",5.5,46,9,8,10,"limb"),
             seg("thigh",5.5,34,9,16,10,"limb"),
             seg("shin",5.5,20,8,12,9,"limb"),
             seg("boot",5.5,10,7,8,8,"limb"),
             seg("foot",5.5,3,8,6,14)]
    chain = [link("butterfly","chest","shoulder yoke","butterfly"),
             link("shoulder","shoulder yoke","shoulder cap","disc_hinge"),
             link("bicep","shoulder cap","upper arm","swivel"),
             link("elbow","upper arm","forearm","double_hinge"),
             link("wrist","forearm","hand","disc_hinge"),
             link("hip","pelvis","hip cuff","ball"),
             link("thigh","hip cuff","thigh","swivel"),
             link("knee","thigh","shin","double_hinge"),
             link("shin","shin","boot","swivel"),
             link("ankle","boot","foot","rocker")]
    sides, links = mirror(limbs, chain)
    return trunk + sides, spine + links


# Nominal mechanism envelope in mm. Keep manufacturing allowances absolute.
SIZES = dict(neck=4.5, torso=6, waist=5, butterfly=3.5, shoulder=4,
             bicep=3.5, elbow=4.5, wrist=3.5, hip=4.5, thigh=4,
             knee=5, shin=3.5, ankle=4)


def group(name):
    if name.startswith(("west ", "east ")):
        return "Legs" if name.split()[1] in ("hip","thigh","shin","boot","foot") else "Arms"
    return "Head" if name == "head" else "Core"


def explode_chart(scene, plan):
    """Give each joint its own gap and fan loose links and pins across it."""
    by_name = {o["name"]: o for o in plan["objects"]}
    step = plan["size_mm"]/100
    offsets = {}
    for name, obj in by_name.items():
        side = -1 if name.startswith("west ") else 1
        part = name.split(" ",1)[-1]
        # At slider 0.6, leave vertical gaps for the double links and pins.
        if part in ("head","chest","abdomen","pelvis"):
            dx,dz = 0,dict(head=39,chest=11,abdomen=-6,pelvis=-22)[part]
        elif part in ("shoulder yoke","shoulder cap","upper arm","forearm","hand"):
            dx,dz = {"shoulder yoke":(20,11),"shoulder cap":(40,11),
                     "upper arm":(40,-4),"forearm":(40,-26),"hand":(40,-41)}[part]
            if plan.get("lateral") and part not in ("shoulder yoke","shoulder cap"):
                dx,dz = dx+11-dz,11
        elif part in ("hip cuff","thigh","shin","boot","foot"):
            dx,dz = 10,dict(zip(("hip cuff","thigh","shin","boot","foot"),(-38,-52,-74,-88,-104)))[part]
        else:
            continue
        offsets[name] = [side*step*dx,0,step*dz]
    entries = {e["id"]:e for e in plan["joints"]}
    for item in scene:
        entry = entries.get(item.get("joint_id"))
        if entry is None:
            if item["name"] in offsets:
                item["explode_mm"]=offsets[item["name"]]
            continue
        a,b = offsets.get(entry["object"]),offsets.get(entry.get("child"))
        if a is None or b is None:
            continue
        shift = [(x+y)/2 for x,y in zip(a,b)]
        i = item["piece"]
        # A double fork has two independent pins. Offset both along the pin axis.
        if (entry["joint"]=="double_hinge" and i>=3) or (entry["joint"] in
                ("disc_hinge","ball_hinge","rocker") and i==2):
            for j,v in enumerate(item["x_axis"]):
                shift[j]+=step*11*v*(-1 if entry["name"].startswith("west") else 1)
        item["explode_mm"]=shift
