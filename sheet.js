'use strict'
// ---------------------------------------------------------------------------
// Role
// ---------------------------------------------------------------------------
// Parts-sheet planner for the Snapmaker U1. index.html loads this after
// viewer.js. It reuses readSTL from viewer.js, packs rectangular footprints
// onto 270 x 270 mm plates, draws a top view on #bed, and exports a binary
// STL of unconnected shells. sheet.test.js requires pose, packSheet and
// plateSTL in Node.
//
// Units: millimetres. Bed is 270 mm. Default gap 73 mm, edge 11 mm, prime
// tower square 70 mm. The planner never talks to the printer.
// ---------------------------------------------------------------------------
// sheet.test.js also round-trips plateSTL through readSTL and checks that
// packed X extent equals the farthest part edge minus the 11 mm margin.
// README documents the 248 mm usable square (270 - 2*11) as 84.4% of the
// 270 mm bed. The planner uses axis-aligned rectangles, not true outlines.
// ---------------------------------------------------------------------------
// All bases are right-handed. The third coordinate points up.
// Each entry is a signed permutation of axes 1=X, 2=Y, 3=Z. Index 0 keeps
// the supplied orientation. Index 1 puts -Z up. Indices 2..5 put +X, -X,
// +Y and -Y up. pose() and plateSTL() both read this table.
const bases=[[1,2,3],[-1,2,-3],[2,3,1],[-2,3,-1],[3,1,2],[-3,1,-2]]
function pose(mesh,index){
  // Inputs: normalized mesh from readSTL; index into bases (0..5).
  // Outputs: {size, index, area}. size is the remapped [X,Y,Z] extents in
  // millimetres. area is the bed-contact area in mm^2 of triangles whose
  // highest vertex sits within 0.01 mm of the chosen bed plane.
  // Side effects: none.
  // bases entries are signed 1-based axis numbers. Example: [-1,2,-3]
  // means new X = -old X, new Y = old Y, new Z = -old Z.
  // mesh.size is the original STL bounding-box extents. mesh.xyz is still
  // in the normalized frame from normalizeMesh: (mm - center) / radius.
  // Remap size by taking the absolute axis index, so a sign flip does not
  // change the reported extents. size[2] is the height after this pose.
  const size=bases[index].map(k=>mesh.size[Math.abs(k)-1])
  const z=bases[index][2], xyz=mesh.xyz
  let area=0
  // Reconstruct original height along the up axis, then shift so the bed
  // is 0. sign(z) flips the axis when the negative face is down.
  // i is a packed-float index. The vertex's original axis is i%3, but
  // height() is called with the first float of each vertex (i, i+3, i+6),
  // so Math.abs(z)-1 selects X, Y or Z of that vertex.
  const height=i=>Math.sign(z)*xyz[i+Math.abs(z)-1]*mesh.radius+size[2]/2
  // In-plane axes of the ORIGINAL mesh, chosen from |z|.
  // |z|=1 (X up) uses Y and Z. |z|=2 (Y up) uses Z and X. |z|=3 (Z up)
  // uses X and Y. Those two axes are enough for a 2D triangle area.
  const x=Math.abs(z)%3,y=(x+1)%3
  // Walk packed triangles (9 floats each). Skip any triangle whose highest
  // vertex is more than 0.01 mm above the bed. Remaining triangles are
  // treated as bed-contact faces even if they are slightly tilted.
  for(let i=0;i<xyz.length;i+=9){
    if(Math.max(height(i),height(i+3),height(i+6))>.01)continue
    // 2D cross product of edges (v1-v0) and (v2-v0) in the in-plane axes.
    // Multiply by radius^2 because xyz is normalized, then divide by 2.
    // Absolute value ignores winding, so a flipped face still adds area.
    area+=Math.abs((xyz[i+x+3]-xyz[i+x])*(xyz[i+y+6]-xyz[i+y])-
      (xyz[i+y+3]-xyz[i+y])*(xyz[i+x+6]-xyz[i+x]))*mesh.radius**2/2
  }
  return {size,index,area}
}

// Keep the complete layout inside a centered square covering at most 85% of the bed.
// 270 * (1 - sqrt(0.85)) / 2 is about 10.54, and Math.ceil raises that to 11.
// A 10 mm margin would leave a 250 mm square, which is more than 85% of
// 270*270. An 11 mm margin leaves 248 mm, which is 84.4% of the bed area.
const edge85=Math.ceil(270*(1-Math.sqrt(.85))/2)
function packSheet(parts,gap=73,margin=11,tower=70){
  // Inputs: parts with {id, size:[w,h,z], ...}; gap, margin, tower in mm.
  // Outputs: array of plates, each an array of placed parts with x,y,w,h,turn.
  // Side effects: none. Throws if spacing is invalid or a part cannot fit.
  // margin is raised to at least edge85 (11 mm) so the usable square stays
  // within 85% of bed area. side = 270 - 2*margin. A non-zero tower also
  // reserves tower+8 mm in the rear-right corner.
  // Default arguments match the form: gap 73, margin 11, tower 70.
  // sheet.test.js also calls packSheet with gap 5 / margin 8, gap 6 /
  // margin 10, and gap 0 / margin 0 / tower 0.
  // Raise a too-small margin first so later side and fit checks use 11 mm.
  margin=Math.max(edge85,margin)
  const side=270-2*margin
  // Reject non-finite spacing, negative gap or tower, and a tower that
  // would consume the whole usable side. side<=tower also fails when the
  // raised margin leaves too little room for the requested square.
  if(![gap,margin,tower].every(Number.isFinite)||gap<0||tower<0||side<=tower)
    throw Error('Check the spacing, margin and prime tower size.')
  // Zero tower means no reserved corner. Otherwise keep tower plus 8 mm
  // between models and the yellow square drawn by initSheet.draw().
  const clearance=tower ? tower+8 : 0
  // Per-part fit: footprint must fit the usable square in at least one
  // axis-aligned orientation of the already-chosen pose, height must stay
  // within the 270 mm build volume, and no extent may be zero or negative.
  for(const p of parts){
    const [w,h,z]=p.size
    if(Math.max(w,h)>side||z>270||Math.min(w,h,z)<=0)
      throw Error(p.name+' does not fit. Change the orientation or margin.')
  }
  // Maximal free rectangles. Pad the high edges once to maintain the requested gap.
  function fill(order){
    // Greedy placement: for each part try every free rect and 0/90 turn,
    // pick the lowest score (tight leftover * 1000 + other leftover).
    // Parts that do not fit stay for a later plate. Returned w/h exclude gap.
    // full is the usable square plus one gap on the high X and high Y
    // edges. That padding lets the last part sit on the far margin while
    // still charging gap millimetres between neighbouring footprints.
    const full={x:margin,y:margin,w:side+gap,h:side+gap}
    // Keep the rear-right corner clear, including an 8 mm buffer to models.
    // Two overlapping free rectangles form an L: one loses the right strip,
    // the other loses the top strip. Their union leaves the corner empty.
    // With defaults, clearance is 78 mm and 270-11-78 = 181, matching the
    // sheet.test.js check that each part ends at x+w<=181 or y+h<=181.
    let free=clearance ? [{...full,w:full.w-clearance},{...full,h:full.h-clearance}] : [full]
    const placed=[]
    for(const part of order){
      let best
      // turn 0 keeps size[0] as width and size[1] as depth. turn 1 swaps
      // them, which is the 90 degree in-plane rotation plateSTL applies.
      for(const box of free)for(const turn of [0,1]){
        const w=part.size[turn]+gap,h=part.size[1-turn]+gap
        // 1e-7 mm slack absorbs floating-point noise on exact fits.
        if(w>box.w+1e-7||h>box.h+1e-7)continue
        // Prefer the placement that leaves the smaller leftover side as
        // tight as possible; the *1000 weight makes that the primary key.
        const score=Math.min(box.w-w,box.h-h)*1000+Math.max(box.w-w,box.h-h)
        if(!best||score<best.score)best={x:box.x,y:box.y,w,h,turn,score}
      }
      // Skip this part on the current plate; a later plate may still fit it.
      if(!best)continue
      const {x,y,w,h,turn}=best
      // Store the true footprint (gap subtracted) at the free-rect origin.
      placed.push({...part,x,y,w:w-gap,h:h-gap,turn})
      const boxes=[]
      // Split every free rectangle that overlaps the occupied w+gap by
      // h+gap box into up to four leftover slabs: left, below, right, above.
      for(const b of free){
        const r=b.x+b.w,t=b.y+b.h
        if(x>=r||y>=t||x+w<=b.x||y+h<=b.y){boxes.push(b);continue}
        if(x>b.x)boxes.push({...b,w:x-b.x})
        if(y>b.y)boxes.push({...b,h:y-b.y})
        if(x+w<r)boxes.push({...b,x:x+w,w:r-x-w})
        if(y+h<t)boxes.push({...b,y:y+h,h:t-y-h})
      }
      // Drop rectangles fully contained in another; keep the first of equals.
      // A rectangle survives only if no other rectangle covers it and is
      // strictly larger, or equal and listed earlier (j<i).
      free=boxes.filter((b,i)=>!boxes.some((c,j)=>i!==j&&c.x<=b.x&&c.y<=b.y&&
        c.x+c.w>=b.x+b.w&&c.y+c.h>=b.y+b.h&&(c.w>b.w||c.h>b.h||j<i)))
    }
    return placed
  }
  const area=p=>p.size[0]*p.size[1]
  // Three orderings: large area first, small area first, long side first.
  // Each ordering fills plates until every part is placed. Plates inside a
  // layout are sorted so the first plate holds the most parts. The winning
  // layout has the fewest plates, then the most parts on plate 1.
  // key(b)-key(a) sorts descending, so the first two keys put large then
  // small footprints first; the third key uses the longer XY side.
  const layouts=[area,p=>-area(p),p=>Math.max(p.size[0],p.size[1])].map(key=>{
    let left=[...parts].sort((a,b)=>key(b)-key(a))
    const plates=[]
    while(left.length){
      const plate=fill(left)
      // An empty fill means the next remaining part cannot share a plate
      // even alone, usually because the tower reserve plus 85% square
      // leave too little room. The caller should reorient or split.
      if(!plate.length)throw Error('A part cannot fit with the 85% limit and tower reserve. Reorient or split it.')
      plates.push(plate)
      const ids=new Set(plate.map(p=>p.id))
      left=left.filter(p=>!ids.has(p.id))
    }
    return plates.sort((a,b)=>b.length-a.length)
  })
  // layouts[0] after this sort is the chosen packing. Equal plate counts
  // break toward the layout whose first plate holds more parts.
  return layouts.sort((a,b)=>a.length-b.length||b[0].length-a[0].length)[0]
}

function plateSTL(plate){
  // Inputs: one packed plate from packSheet, each item carrying mesh, index,
  // turn, x, y, w, h, size.
  // Outputs: ArrayBuffer of a binary STL (80-byte header left zero, count,
  // 50-byte triangles). Throws above 2.6 million triangles.
  // Side effects: none. Coordinates are clamped to >= 0. Normals are
  // recomputed from the transformed vertices.
  // Units: millimetres. turn=1 applies a 90 degree in-plane rotation by
  // swapping and negating the first two basis axes: [-b, a, c].
  // Triangle count is the sum of xyz.length/9 over every shell on the plate.
  const n=plate.reduce((s,p)=>s+p.mesh.xyz.length/9,0)
  if(n>2600000)throw Error('Plate exceeds 2.6 million triangles. Reduce mesh detail or quantity.')
  // 80-byte header stays zero. Byte 80 is the little-endian uint32 count.
  // Each triangle then occupies 50 bytes: normal, 9 float32 vertices, attr.
  const buffer=new ArrayBuffer(84+50*n), out=new DataView(buffer)
  out.setUint32(80,n,true)
  let offset=84
  for(const p of plate){
    const {xyz,radius}=p.mesh
    // index selects the up-axis pose. turn 1 remaps that pose by 90 degrees
    // in the bed plane: new X = -old Y, new Y = old X, Z unchanged.
    const [a,b,c]=bases[p.index],basis=p.turn?[-b,a,c]:[a,b,c]
    // Place the mesh so its packed footprint is centred on the rectangle
    // and its lowest point sits at Z=0 (centre Z is half the posed height).
    const center=[p.x+p.w/2,p.y+p.h/2,p.size[2]/2]
    const v=new Float64Array(9)
    for(let i=0;i<xyz.length;i+=9){
      for(let j=0;j<9;j++){
        // basis[j%3] is the signed original axis that becomes this output
        // coordinate. Restore millimetres with * radius, then add center.
        // j-j%3 is the first float of the current vertex inside the triangle.
        const k=basis[j%3]
        v[j]=center[j%3]+Math.sign(k)*xyz[i+j-j%3+Math.abs(k)-1]*radius
        // Clamp to the non-negative octant so a tiny negative from rounding
        // does not place a vertex off the bed. Vertices start 12 bytes in.
        out.setFloat32(offset+12+j*4,Math.max(0,v[j]),true)
      }
      // Face normal from the transformed (unclamped) vertices: cross of
      // edges (v1-v0) and (v2-v0). A zero-length cross becomes length 1.
      const normal=[0,1,2].map(k=>{
        const x=(k+1)%3,y=(k+2)%3
        return (v[x+3]-v[x])*(v[y+6]-v[y])-(v[y+3]-v[y])*(v[x+6]-v[x])
      })
      const len=Math.hypot(...normal)||1
      normal.forEach((f,k)=>out.setFloat32(offset+4*k,f/len,true))
      offset+=50
    }
  }
  return buffer
}

function initSheet(){
  // Inputs: none. Binds the parts-sheet form in index.html.
  // Outputs: none.
  // Side effects: file reads, DOM updates, canvas drawing, STL download or
  // viewer load. rows holds loaded meshes; plates holds the last pack.
  // counter is a monotonic label used in the list and on the bed drawing.
  // Row shape: {mesh, label, div, name}. Packed part shape adds id, size,
  // index, area, x, y, w, h, turn after submit.
  const get=id=>document.getElementById(id)
  const status=get('sheetStatus'),select=get('plate'),ctx=get('bed').getContext('2d')
  let rows=[],plates=[],counter=0
  function draw(){
    // Canvas is 800x800. Transform maps millimetres to pixels with Y up:
    // scale 2.8, origin (22, 778) so 270 mm fits with a small pad.
    // Yellow square is the reserved prime-tower corner. Part boxes use
    // the packed footprint without the gap.
    // 270*2.8 = 756 px, plus 22 px pad on the left and 22 px below the
    // origin, which fits the 800 px canvas. Negative Y scale flips the
    // canvas so millimetre Y increases upward, matching the bed.
    ctx.setTransform(2.8,0,0,-2.8,22,778)
    ctx.clearRect(-10,-10,290,290)
    ctx.strokeStyle='#37605b';ctx.lineWidth=.35
    // 10 mm grid across the full 270 mm bed, including the margin band.
    for(let i=0;i<=270;i+=10){
      ctx.beginPath();ctx.moveTo(i,0);ctx.lineTo(i,270);ctx.moveTo(0,i);ctx.lineTo(270,i);ctx.stroke()
    }
    // Read live form values so the yellow square and usable outline follow
    // the inputs even before Arrange plates is pressed.
    const margin=Math.max(edge85,Number(get('margin').value))
    const tower=Number(get('tower').value)
    if(tower){
      // Rear-right corner: origin at 270-margin-tower on both axes.
      const corner=270-margin-tower
      ctx.fillStyle='#ffd068'
      ctx.fillRect(corner,corner,tower,tower)
      // Flip text upright because the canvas transform has Y pointing up.
      ctx.save();ctx.translate(corner+tower/2,corner+tower/2);ctx.scale(1,-1)
      ctx.textAlign='center';ctx.fillStyle='#123632';ctx.font='bold 7px system-ui'
      ctx.fillText('Prime tower',0,2,tower*.95);ctx.restore()
    }
    // Light outline of the usable square after the (possibly raised) margin.
    ctx.strokeStyle='#def3cb';ctx.strokeRect(margin,margin,270-2*margin,270-2*margin)
    // Hue steps by 47 degrees per label so neighbouring numbers stay distinct.
    for(const p of plates[select.selectedIndex]||[]){
      ctx.fillStyle='hsl('+((p.label*47+65)%360)+' 66% 75%)'
      ctx.fillRect(p.x,p.y,p.w,p.h)
      ctx.strokeStyle='#123632';ctx.strokeRect(p.x,p.y,p.w,p.h)
      ctx.save();ctx.translate(p.x+p.w/2,p.y+p.h/2);ctx.scale(1,-1)
      ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillStyle='#123632'
      ctx.font='bold '+Math.min(8,p.h*.6)+'px system-ui'
      ctx.fillText('#'+p.label,0,0,p.w*.86);ctx.restore()
    }
  }
  function invalidate(){
    // Any spacing or part-list change drops the last layout.
    plates=[]
    get('plateActions').hidden=true
    status.textContent='Numbered boxes show part footprints. Arrange to update the layout.'
    draw()
  }
  // gap, margin, tower and the parts list all fire input; a change hides
  // View in 3D / Save plate STL until the user packs again.
  for(const id of ['gap','margin','tower','parts'])get(id).oninput=invalidate
  get('partFiles').onchange=async e=>{
    // Load each STL (max 128 MiB), append a copies/orientation row.
    // File input is cleared so the same file can be chosen again.
    const files=Array.from(e.target.files)
    e.target.value=''
    invalidate()
    get('pack').disabled=true
    try{
      for(const file of files){
        if(file.size>128*1024*1024)throw Error('Maximum 128 MiB per STL')
        // readSTL throws on unrecognized, incomplete or degenerate meshes.
        const mesh=readSTL(await file.arrayBuffer())
        const label=++counter,div=document.createElement('div')
        // Static markup: copies 1..300 and up-axis choices Keep Z, Flat,
        // and the five other bases. textContent later fills the filename.
        div.innerHTML='<div class="pair"><strong></strong><button type="button" class="remove">Remove</button></div><div class="pair"><label>Copies<input type="number" min="1" max="300" value="1" required></label><label>Up axis<select><option value="0">Keep Z</option><option value="flat">Flat</option><option value="1">−Z</option><option value="2">+X</option><option value="3">−X</option><option value="4">+Y</option><option value="5">−Y</option></select></label></div>'
        div.querySelector('strong').textContent='#'+label+' '+file.name
        const row={mesh,label,div,name:file.name}
        div.querySelector('button').onclick=()=>{rows=rows.filter(r=>r!==row);div.remove();invalidate()}
        rows.push(row)
        get('parts').append(div)
      }
    }catch(err){status.textContent=err.message}
    finally{get('pack').disabled=false}
  }
  get('sheet').onsubmit=e=>{
    // Build the instance list (max 300), choose orientation, pack, fill
    // the plate selector. Flat tries all six bases, keeps poses with
    // contact area > 0 that fit the bed, then prefers shortest height
    // and larger contact. Keep Z / fixed axis uses pose(mesh, index).
    e.preventDefault()
    invalidate()
    try{
      const parts=[]
      if(!rows.length)throw Error('Add at least one STL file.')
      for(const row of rows){
        const {div,mesh,name,label}=row
        const up=div.querySelector('select').value
        // Flat filter: positive contact area, height <= 270, and the
        // longer XY side fits inside 270-2*margin using the live margin
        // field (packSheet will still raise that margin to edge85).
        const orientation=up==='flat'?bases.map((_,i)=>pose(mesh,i))
          .filter(p=>p.area>0 && p.size[2]<=270 && Math.max(...p.size.slice(0,2))<=270-2*get('margin').value)
          .sort((a,b)=>a.size[2]-b.size[2]||b.area-a.area)[0]:pose(mesh,+up)
        if(!orientation)throw Error(name+' has no fitting flat face. Pick an axis manually.')
        // Each copy is a separate packer instance with a unique id. label
        // stays the file number so copies share a colour and #N on the bed.
        for(let i=0;i<+div.querySelector('input').value;i++){
          if(parts.length>=300)throw Error('Maximum 300 parts per layout.')
          parts.push({...orientation,mesh,name,label,id:parts.length})
        }
      }
      plates=packSheet(parts,+get('gap').value,+get('margin').value,+get('tower').value)
      select.replaceChildren(...plates.map((p,i)=>new Option('Plate '+(i+1)+' · '+p.length+' parts',i)))
      get('plateActions').hidden=false
      // area<1 mm^2 warns that a chosen pose barely touches the bed.
      status.textContent=parts.length+' parts across '+plates.length+' plate(s). Boxes show clearance footprints without the gap.'+
        (parts.some(p=>p.area<1)?' Check small bed contacts.':'')
      draw()
    }catch(err){status.textContent=err.message}
  }
  select.onchange=draw
  function output(inspect){
    // Build a File from plateSTL. inspect=true loads it in the 3D viewer
    // after an optional confirm if joint pins would be discarded.
    // savePins is disabled only when the viewer has no pins, so a enabled
    // export button means pins exist and load() would call editor.reset().
    try{
      const file=new File([plateSTL(plates[select.selectedIndex])],'U1-plate-'+(select.selectedIndex+1)+'.stl')
      if(inspect){
        if(!get('savePins').disabled&&!confirm('Replace the viewer and discard its joint pins?'))return
        window.stlViewer.load(file)
        get('openStl').scrollIntoView()
      }else{
        const a=document.createElement('a')
        a.href=URL.createObjectURL(file);a.download=file.name;a.click()
        setTimeout(()=>URL.revokeObjectURL(a.href),10000)
      }
    }catch(err){status.textContent=err.message}
  }
  get('inspectPlate').onclick=()=>output(true)
  get('savePlate').onclick=()=>output(false)
  // First paint: empty bed, grid, and the default tower square.
  draw()
}
// Node (sheet.test.js) imports pose, packSheet and plateSTL. The browser
// path binds the form immediately; viewer.js must already have defined
// readSTL because this file is loaded after /viewer.js in index.html.
if(typeof window==='undefined')module.exports={pose,packSheet,plateSTL}
else initSheet()
