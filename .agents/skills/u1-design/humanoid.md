## HUMANOID figure workflow

Use this workflow when the user says `HUMANOID` or asks to create or revise a printable human, humanoid, human-shaped action figure or anthropomorphic character, including one identified from reference art. Continue it for edits to that character. Apply it only to the character in a mixed kit. Skip incidental people, ordinary hardware, reprints, plate layout and slicing questions.

### Start from the brief

- Use Roxy's articulated figure design as a starting point. The current request and references take priority. Preserve accepted features during revisions. For a statue, bust or fixed pose, apply the sculpting guidance and omit unrequested moving parts. Match the subject's age, anatomy, build, face, clothing and style. Give each character a distinct silhouette. Bunny features, a motorcycle and club insignia belong only where the brief calls for them.
- Read prior answers first. Summarize the intended size, silhouette, motion and print layout briefly. Ask once for unresolved critical dimensions or interfaces, such as an existing neck ball or a saddle and grips. Combine with any pending slicer question. If the user asks for dimensions before modeling, wait for those answers. Otherwise use the defaults below for unspecified choices and state them. Avoid a separate approval round for each joint.
- Work in a fresh character folder. When available, consult the local `outputs/roxy/` design, sculpt and joint sources for the baseline. Inspect and adapt a copy. Keep the prior kit intact. The dimensions below also work as starting values without those files.

### Shape the figure in Blender

- Default to a 7 inch (177.8 mm) finished display from the support plane to the highest feature in the intended pose. For a standalone figure use standing height. For a seated kit include the vehicle. Keep standing anatomy and posed display height as separate parameters.
- For a natural adult figure target about 7½ head lengths from sole to skull crown while standing. Measure the head from chin to crown, excluding hair volume, headwear, ears and horns. With a fixed body, divide sole-to-chin height by 6.5 for head length. Keep functional sockets circular when changing the head shape.
- For the women-centered teen and adult collection, use expressive eyes, a readable profile and a defined waist and hip silhouette guided by the reference. For Roxy's feminine look, shape a slender heart-shaped face with a wider brow, soft cheekbones, tapered jaw and small rounded chin. Check the silhouette from the front and side, including any muzzle or neck housing.
- Sculpt clothes into the parts that wear them. Build real relief for hems, seams, lapels, folds, pockets, fasteners and footwear where present. Use cuffs, belts and garment edges to conceal splits. Inspect the uncolored exported mesh for missing detail and clothing that bridges moving parts.

### Add articulation in CAD

- Fit the sculpt to display size first. Apply clearances in final millimeters and recut joints after resizing. Expose centers, axes, wall thickness, diameters and clearances as parameters.
- At both shoulders and both hips use matching **swivel-hinges**. A retained rotating plug seats in a round torso or pelvic socket. Its eye sits in a fork in the upper arm or thigh. A perpendicular headed cross pin lets the limb hinge outward. The swivel carries the hinge axis. Sweep relief for the shaft, collar and clothing. Leave a path for inserting the eye and pin.
- Target 90° forward hip flexion from standing on each side independently and 40° outward hinge motion at all four joints. Keep separate thigh and forearm swivels, elbow and knee hinges, waist rotation, and ball sockets at the neck, wrists and ankles. Give long movable character ears individual sockets where present.
- Roxy's prototype uses a 6.79 mm shaft in a 7.27 mm bore, a 3.61 mm pin in a 4.09 mm bore and an 8.32 mm eye in an 8.80 mm slot. That gives about 0.24 mm radial or per-side clearance. Split balls started near 0.15 mm radial clearance with a throat 0.33 mm smaller than ball diameter. Recheck retention, wall thickness and room for flex at the actual scale. Supply hip and shoulder fit coupons. These values have no physical fit guarantee.

### Check the first version before presenting it

- For each side, check the joint center against the intended anatomical landmark, the hinge pin against the bend axis and the socket against local material depth. Where available, review the latest joint placement report for missing sites, clearance and chain collisions. A geometric pass alone cannot establish anatomical correctness. Check unsplit pairs independently before claiming left and right motion.
- Check sampled walls at shoulder and hip sockets, torque from downstream limbs and balance in every available combined pose. Report unmeasured holding capacity and missing poses. Validate with coupons and include accessories in a separate load check.
- Inspect standing, intended display and full hip bend poses. Check both sides through sampled swivel, hinge and combined motion, including fitting over accessories. Sample hip flexion at one-degree intervals where tools permit. Check pivot coincidence after export and keep related parts on a shared rigid transform. Correct collisions or state actual limits and any necessary arm clearance.
- Keep an editable Blender assembly with joint origins and parented limbs, CAD source and dimensions, separate closed parts, and a clearly labeled assembled preview. Include a face close-up, neutral clothing view and joint breakdown. Verify the 3D viewer against exported parts where available. Label faceted STEP exports.
- Follow the shared print layout and Orca color handoff rules for all figure kits. Default to PLA1 white, PLA2 black, PLA3 yellow and PLA4 red unless other slots are specified. Label each printable plate separately from assembled pose previews.
