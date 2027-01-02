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
// packed extents match the placed footprint bounds.
// README documents the 248 mm usable square (270 - 2*11) as 84.4% of the
// 270 mm bed. The planner uses axis-aligned rectangles, not true outlines.
// ---------------------------------------------------------------------------
// All bases are right-handed. The third coordinate points up.
// Each entry is a signed permutation of axes 1=X, 2=Y, 3=Z. Index 0 keeps
// the supplied orientation. Index 1 puts -Z up. Indices 2..5 put +X, -X,
// +Y and -Y up. pose() and plateSTL() both read this table.
const bases=[[1,2,3],[-1,2,-3],[2,3,1],[-2,3,-1],[3,1,2],[-3,1,-2]]
// Uniform-density solid, in the centred mesh frame. Cache only the result so
// copies, rotations and re-packing don't repeat topology checks or retain edges.
const massCache=new WeakMap()
function solidCenter(mesh){
  if(massCache.has(mesh))return massCache.get(mesh)
  const center=integrateSolid(mesh)
  massCache.set(mesh,center)
  return center
}

function integrateSolid({xyz,radius}){
  // Weld identical STL vertices. Sort packed numeric edges to check that
  // every edge occurs exactly twice, with opposite winding. The STL size
  // limit keeps the integer keys well below Number.MAX_SAFE_INTEGER.
  const n=xyz.length/3
  const vertices=new Map(), parent=new Uint32Array(n), edges=new Float64Array(n)
  function vertex(i){
    const key=xyz[i]+','+xyz[i+1]+','+xyz[i+2]
    if(!vertices.has(key)){
      const id=vertices.size
      vertices.set(key,id)
      parent[id]=id
    }
    return vertices.get(key)
  }
  function root(i){
    while(parent[i]!==i){
      parent[i]=parent[parent[i]]
      i=parent[i]
    }
    return i
  }
  function edge(a,b){
    parent[root(a)]=root(b)
    return 2*(Math.min(a,b)*n+Math.max(a,b))+(a>b?1:0)
  }
  let volume6=0
  const moment=[0,0,0]
  for(let i=0;i<xyz.length;i+=9){
    const a=vertex(i), b=vertex(i+3), c=vertex(i+6)
    if(a===b||b===c||a===c)return null
    edges[i/3]=edge(a,b)
    edges[i/3+1]=edge(b,c)
    edges[i/3+2]=edge(c,a)
    // Signed tetrahedra with the origin as the fourth vertex.
    const v=xyz[i]*(xyz[i+4]*xyz[i+8]-xyz[i+5]*xyz[i+7])
           +xyz[i+1]*(xyz[i+5]*xyz[i+6]-xyz[i+3]*xyz[i+8])
           +xyz[i+2]*(xyz[i+3]*xyz[i+7]-xyz[i+4]*xyz[i+6])
    volume6+=v
    for(let k=0;k<3;k++)moment[k]+=v*(xyz[i+k]+xyz[i+3+k]+xyz[i+6+k])
  }
  if(!Number.isFinite(volume6)||Math.abs(volume6)*radius**3<1e-9)return null
  for(let i=1;i<vertices.size;i++)if(root(i)!==root(0))return null
  vertices.clear()
  edges.sort()
  for(let i=0;i<n;i+=2)if(edges[i]%2||edges[i+1]!==edges[i]+1)return null
  return moment.map(m=>radius*m/(4*volume6))
}

function sideOf(a,b,p){
  return (b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])
}

// The convex hull spans the gaps between feet. Actual bed contact area
// remains the sum of resting triangles, not the area inside this polygon.
function supportHull(points){
  function chain(list){
    const out=[]
    for(const p of list){
      while(out.length>=2&&sideOf(out[out.length-2],out[out.length-1],p)<=0)out.pop()
      out.push(p)
    }
    out.pop()
    return out
  }
  points.sort((a,b)=>a[0]-b[0]||a[1]-b[1])
  return chain(points).concat(chain(points.reverse()))
}

function balance(mesh,index,size,area,contacts){
  const center=solidCenter(mesh)
  const com=center&&bases[index].map((axis,k)=>size[k]/2+Math.sign(axis)*center[Math.abs(axis)-1])
  const hull=supportHull(contacts)
  const warnings=[]
  let margin=null, angle=null
  if(!com)warnings.push('Unknown balance — check for open, inconsistent or separate shells')
  if(!area)warnings.push('No flat bed contact')
  else if(area<1)warnings.push('Small bed contact')
  if(com&&hull.length>=3){
    margin=Infinity
    for(let i=0;i<hull.length;i++){
      const a=hull[i],b=hull[(i+1)%hull.length]
      margin=Math.min(margin,sideOf(a,b,com)/Math.hypot(b[0]-a[0],b[1]-a[1]))
    }
    angle=Math.atan2(Math.max(0,margin),com[2])*180/Math.PI
    if(margin<=1e-6)warnings.push('Tipping risk — center of mass on or outside support')
    else if(angle<5)warnings.push('Low tipping angle')
  }else if(com)warnings.push('Tipping risk — point or line support')
  return {com,margin,angle,warnings}
}

// Convert the posed center from footprint coordinates to actual plate mm,
// including the packer's optional quarter turn about Z.
function plateBalance(part){
  const {com,margin,angle,warnings}=part.balance
  const center=com&&(part.turn?[part.x+part.w-com[1],part.y+com[0],com[2]]:
    [part.x+com[0],part.y+com[1],com[2]])
  return {center_mm:center,margin_mm:margin,tip_degrees:angle,warnings}
}

function pose(mesh,index){
  const axes=bases[index],size=axes.map(k=>mesh.size[Math.abs(k)-1])
  const {xyz,radius}=mesh
  const coord=(i,k)=>Math.sign(axes[k])*xyz[i+Math.abs(axes[k])-1]*radius+size[k]/2
  const contacts=new Map()
  let area=0
  for(let i=0;i<xyz.length;i+=9){
    const face=[]
    for(let j=i;j<i+9;j+=3){
      if(coord(j,2)>.01)continue
      const p=[coord(j,0),coord(j,1)]
      contacts.set(p.join(','),p)
      face.push(p)
    }
    if(face.length===3)area+=Math.abs(sideOf(...face))/2
  }
  return {size,index,area,balance:balance(mesh,index,size,area,[...contacts.values()])}
}

// Keep the complete layout inside a centered square covering at most 85% of the bed.
// 270 * (1 - sqrt(0.85)) / 2 is about 10.54, and Math.ceil raises that to 11.
// A 10 mm margin would leave a 250 mm square, which is more than 85% of
// 270*270. An 11 mm margin leaves 248 mm, which is 84.4% of the bed area.
const edge85=Math.ceil(270*(1-Math.sqrt(.85))/2)
const triangleLimit=2600000
const facets=p=>p.mesh ? p.mesh.xyz.length/9 : 0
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
    if(facets(p)>triangleLimit)throw Error(p.name+" exceeds 2.6 million triangles. Reduce mesh detail.")
    const [w,h,z]=p.size
    if(Math.max(w,h)>side||z>270||Math.min(w,h,z)<=0)
      throw Error(p.name+' does not fit. Change the orientation or margin.')
  }
  // Maximal free rectangles. Pad the high edges once to maintain the requested gap.
  function fill(order,mode='capacity'){
    const centerOut=mode==='center'
    // Try every free rectangle and 0/90 turn. First establish capacity,
    // then try the nearest legal position to the bed center on each plate.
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
    let remaining=triangleLimit
    for(const part of order){
      if(facets(part)>remaining)continue
      let best
      // turn 0 keeps size[0] as width and size[1] as depth. turn 1 swaps
      // them, which is the 90 degree in-plane rotation plateSTL applies.
      for(const box of free)for(const turn of [0,1]){
        const w=part.size[turn]+gap,h=part.size[1-turn]+gap
        // 1e-7 mm slack absorbs floating-point noise on exact fits.
        if(w>box.w+1e-7||h>box.h+1e-7)continue
        // Center the real footprint, excluding its high-edge spacing.
        const targetX=135-part.size[turn]/2,targetY=135-part.size[1-turn]/2
        const x=centerOut?Math.max(box.x,Math.min(targetX,box.x+box.w-w)):box.x
        const y=centerOut?Math.max(box.y,Math.min(targetY,box.y+box.h-h)):box.y
        let score=Math.min(box.w-w,box.h-h)*1000+Math.max(box.w-w,box.h-h)
        if(centerOut)score=(x-targetX)**2+(y-targetY)**2
        if(mode==='compact')score=(x+w-margin)**2+(y+h-margin)**2
        if(!best||score<best.score)best={x,y,w,h,turn,score}
      }
      // Skip this part on the current plate; a later plate may still fit it.
      if(!best)continue
      const {x,y,w,h,turn}=best
      // Store the true footprint (gap subtracted) at the chosen position.
      remaining-=facets(part)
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
  // Five orderings: large area, small area, long side, facets and perimeter.
  // Each ordering fills plates until every part is placed. Plates inside a
  // layout are sorted so the first plate holds the most parts. The winning
  // layout has the fewest plates, then the most parts on plate 1.
  // key(b)-key(a) sorts descending, so the first two keys put large then
  // small footprints first; the third key uses the longer XY side.
  const layouts=[area,p=>-area(p),p=>Math.max(p.size[0],p.size[1]),facets,p=>p.size[0]+p.size[1]].map(key=>{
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
  function centerGroup(plate){
    // Move a dense layout as one group. It starts at (margin,margin).
    const dx=(270-margin-Math.max(...plate.map(p=>p.x+p.w)))/2
    const dy=(270-margin-Math.max(...plate.map(p=>p.y+p.h)))/2
    const corner=270-margin-clearance
    let best={x:0,y:0,score:Infinity}
    // Each right edge passing the tower buffer can reduce the legal Y shift.
    // Test those boundaries as well as the ideal centered translation.
    for(const x of [0,dx,...plate.map(p=>corner-(p.x+p.w))]){
      if(x<0||x>dx)continue
      let y=dy
      for(const p of plate)if(x>corner-(p.x+p.w))y=Math.min(y,corner-(p.y+p.h))
      const score=(dx-x)**2+(dy-y)**2
      if(y>=0&&score<best.score)best={x,y,score}
    }
    return plate.map(p=>({...p,x:p.x+best.x,y:p.y+best.y}))
  }
  const distance=p=>(p.x+p.w/2-135)**2+(p.y+p.h/2-135)**2
  const spread=plate=>plate.reduce((sum,p)=>sum+distance(p),0)
  const span=plate=>Math.hypot(
    Math.max(...plate.map(p=>p.x+p.w))-Math.min(...plate.map(p=>p.x)),
    Math.max(...plate.map(p=>p.y+p.h))-Math.min(...plate.map(p=>p.y)))
  if(!parts.length)return []
  const packed=layouts.sort((a,b)=>a.length-b.length||b[0].length-a[0].length)[0]
  return packed.map(plate=>{
    // Keep plate membership fixed. A literal center anchor can fragment
    // the usable space, or stretch four close neighbors into a wide T.
    const centered=fill(plate,'center')
    let best=centered.length===plate.length?centered:centerGroup(plate)
    if(plate.length>=3){
      const compact=fill(plate,'compact')
      if(compact.length===plate.length&&span(compact)<span(best)-1e-7){
        const group=centerGroup(compact)
        if(spread(group)<spread(best))best=group
      }
    }
    return best.sort((a,b)=>distance(a)-distance(b))
  })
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
  if(n>triangleLimit)throw Error('Plate exceeds 2.6 million triangles. Reduce mesh detail or quantity.')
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

// Prefer a pose with no warnings, then the greatest tilt before tipping.
// A quarter turn cannot change the angle or fit against the square tower.
function bestBalance(mesh,margin,tower,optimize=false,loadAxis=0){
  const side=270-2*Math.max(margin,edge85)
  const fits=({size:[w,h,z],area,balance})=>area>0&&balance.angle>0&&z<=270&&
    Math.max(w,h)<=side&&(!tower||Math.min(w,h)<=side-tower-8)
  const choices=bases.map((_,i)=>pose(mesh,i)).filter(fits)
  if(optimize)for(const p of choices){
    const axis=bases[p.index][2]
    p.acrossLayers=Number(Math.abs(axis)===loadAxis)
    const {xyz,radius}=mesh
    let volume=0
    for(let i=0;i<xyz.length;i+=9){
      const k=Math.abs(axis)-1,u=(k+1)%3,v=(k+2)%3
      const cross=(x,y)=>(xyz[i+3+x]-xyz[i+x])*(xyz[i+6+y]-xyz[i+y])-
        (xyz[i+3+y]-xyz[i+y])*(xyz[i+6+x]-xyz[i+x])
      const down=-Math.sign(axis)*cross(u,v)
      if(down<=0||down<Math.hypot(cross(v,k),cross(k,u)))continue
      const z=p.size[2]/2+Math.sign(axis)*radius*(xyz[i+k]+xyz[i+k+3]+xyz[i+k+6])/3
      if(z>.01)volume+=z*down*radius*radius/2
    }
    p.supportVolume=volume
  }
  return choices.sort((a,b)=>
    a.balance.warnings.length-b.balance.warnings.length||
    (optimize&&(a.acrossLayers-b.acrossLayers||a.supportVolume-b.supportVolume))||
    b.balance.angle-a.balance.angle||b.area-a.area)[0]
}

function initSheet(parse=readSTL){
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
  function showBalance(plate){
    const report=get('balanceReport')
    report.replaceChildren()
    for(const p of plate){
      const {center_mm,margin_mm,tip_degrees,warnings}=plateBalance(p)
      const row=document.createElement('p')
      const heading=document.createElement('strong')
      heading.textContent='#'+p.label+' '+p.name+' · '+(warnings.join(' · ')||'Balanced')
      if(warnings.length)heading.style.color='#9b380d'
      const details=document.createElement('small')
      details.style.display='block'
      const fmt=n=>n===null?'unknown':n.toFixed(2)
      details.textContent='Contact '+fmt(p.area)+' mm² · Center of mass (X, Y, Z) '+
        (center_mm?center_mm.map(fmt).join(', ')+' mm':'unknown')+
        ' · Margin '+(margin_mm===null?'unknown':fmt(margin_mm)+' mm')+
        ' · Tip angle '+(tip_degrees===null?'unknown':fmt(tip_degrees)+'°')
      row.append(heading,details)
      report.append(row)
    }
  }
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
    const active=plates[select.selectedIndex]||[]
    showBalance(active)
    for(const p of active){
      ctx.fillStyle=p.balance.warnings.length?'#ffa575':'hsl('+((p.label*47+65)%360)+' 66% 75%)'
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
    get("validationReport").textContent=""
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
    load(()=>files)
  }
  let generation=0
  function clear(){
    rows=[]
    counter=0
    get('parts').replaceChildren()
    if(get('plateSource'))get('plateSource').textContent=''
    invalidate()
  }
  function busy(value){
    get('pack').disabled=get('partFiles').disabled=value
  }
  async function load(source,replace=false){
    const ticket=++generation
    busy(true)
    invalidate()
    status.textContent='Loading parts…'
    try{
      const files=await source()
      if(ticket!==generation)return
      if(!files.length)throw Error('No printable parts found.')
      if(files.length+(replace?0:rows.length)>300)throw Error('Maximum 300 parts per layout.')
      // Stage the entire batch so a failed download cannot silently drop a part.
      const pending=[]
      for(const file of files){
        if(file.size>128*1024*1024)throw Error('Maximum 128 MiB per STL')
        const buffer=await file.arrayBuffer()
        if(ticket!==generation)return
        if(buffer.byteLength>128*1024*1024)throw Error('Maximum 128 MiB per STL')
        pending.push({file,mesh:parse(buffer)})
      }
      if(replace){
        clear()
        if(get('plateSource'))get('plateSource').textContent=files[0].summary||''
      }
      for(const {file,mesh} of pending){
        const label=++counter,div=document.createElement('div')
        // Static markup: copies 1..300 and up-axis choices Keep Z, Flat,
        // and the five other bases. textContent later fills the filename.
        div.innerHTML='<div class="pair"><strong></strong><button type="button" class="remove">Remove</button></div><div class="pair"><label>Copies<input type="number" min="1" max="300" value="1" required></label><label>Up axis<select><option value="0">Keep Z</option><option value="flat">Flat</option><option value="optimized">Print optimized</option><option value="balance">Best balance</option><option value="1">−Z</option><option value="2">+X</option><option value="3">−X</option><option value="4">+Y</option><option value="5">−Y</option></select></label></div><div class="pair"><label>Filament slot<select class="slot"><option>1</option><option>2</option><option>3</option><option>4</option></select></label><label>Tension axis (optimized)<select class="loadAxis"><option value="0">Unknown</option><option value="1">X</option><option value="2">Y</option><option value="3">Z</option></select></label></div>'
        div.querySelector('strong').textContent='#'+label+' '+file.name
        const row={mesh,label,div,name:file.name}
        div.querySelector('button').onclick=()=>{rows=rows.filter(r=>r!==row);div.remove();invalidate()}
        rows.push(row)
        get('parts').append(div)
      }
      invalidate()
      if(replace){
        busy(false)
        get('sheet').requestSubmit()
      }
    }catch(err){if(ticket===generation)status.textContent=err.message}
    finally{if(ticket===generation)busy(false)}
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
        const orientation=up==='optimized'?bestBalance(mesh,+get('margin').value,+get('tower').value,true,+div.querySelector('.loadAxis').value):
          up==='balance'?bestBalance(mesh,+get('margin').value,+get('tower').value):
          up==='flat'?bases.map((_,i)=>pose(mesh,i))
          .filter(p=>p.area>0 && p.size[2]<=270 && Math.max(...p.size.slice(0,2))<=270-2*get('margin').value)
          .sort((a,b)=>a.size[2]-b.size[2]||b.area-a.area)[0]:pose(mesh,+up)
        if(!orientation)throw Error(name+' has no suitable '+(up==='balance'?'balanced pose':'flat face')+'. Pick an axis manually.')
        // Each copy is a separate packer instance with a unique id. label
        // stays the file number so copies share a colour and #N on the bed.
        for(let i=0;i<+div.querySelector('input').value;i++){
          if(parts.length>=300)throw Error('Maximum 300 parts per layout.')
          parts.push({...orientation,mesh,name,label,slot:+div.querySelector('.slot').value,id:parts.length})
        }
      }
      plates=packSheet(parts,+get('gap').value,+get('margin').value,+get('tower').value)
      const flagged=plate=>plate.filter(p=>p.balance.warnings.length).length
      select.replaceChildren(...plates.map((p,i)=>new Option('Plate '+(i+1)+' · '+p.length+' parts'+
        (flagged(p)?' · '+flagged(p)+' to review':''),i)))
      get('plateActions').hidden=false
      status.textContent=parts.length+' parts across '+plates.length+' plate(s). Boxes show clearance footprints without the gap.'+
        (flagged(parts)?' Review '+flagged(parts)+' orange part(s) for stability.':' No static balance warnings.')
      draw()
    }catch(err){status.textContent=err.message}
  }
  const report=get('validationReport')
  select.onchange=()=>{report.textContent='';draw()}
  async function processPlate(action){
    const index=select.selectedIndex,plate=plates[index]
    const data=new FormData()
    report.textContent='Processing plate…'
    try{
      const token=get('plateActions').dataset.token
      const headers={'X-U1-Plate':'1'}
      if(token)headers.Authorization='Bearer '+token
      data.append('stl',new Blob([plateSTL(plate)]),'plate.stl')
      data.append('manifest',JSON.stringify({parts:plate.map(p=>({name:p.name,slot:p.slot,triangles:facets(p)})),
        tower:+get('tower').value,margin:+get('margin').value,gap:+get('gap').value}))
      const res=await fetch('/plate/'+action,{method:'POST',headers,body:data})
      if(!res.ok)throw Error(await res.text())
      if(plate!==plates[select.selectedIndex])return
      if(action==='validate'){
        const result=await res.json()
        if(plate!==plates[select.selectedIndex])return
        report.textContent=[result.flagged+' part(s) flagged. '+result.note,...result.parts.map((p,i)=>
          (i+1)+'. '+p.name+' · slot '+p.slot+' · wall '+(p.wall_mm??'?')+' mm · overhang '+p.overhang_mm2+
          ' mm² · possible bridge '+p.bridge_candidate_mm2+' mm² · support ~'+p.support_g+' g · '+p.warnings.join(', '))].join('\n')
      }else{
        const a=document.createElement('a')
        a.href=URL.createObjectURL(await res.blob());a.download='U1-plate-'+(index+1)+'.3mf';a.click()
        setTimeout(()=>URL.revokeObjectURL(a.href),10000)
        report.textContent='Verify slot assignments and printer profile in Orca.'
      }
    }catch(err){if(plate===plates[select.selectedIndex])report.textContent=err.message}
  }
  get('checkPlate').onclick=()=>processPlate('validate')
  get('save3mf').onclick=()=>processPlate('3mf')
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
  if(get('inspectPlate'))get('inspectPlate').onclick=()=>output(true)
  get('savePlate').onclick=()=>output(false)
  // First paint: empty bed, grid, and the default tower square.
  draw()
  return {replace:source=>load(source,true),reset(){generation++;busy(false);clear()}}
}
// Node (sheet.test.js) imports pose, packSheet and plateSTL. The browser
// path binds the form immediately; viewer.js must already have defined
// readSTL because this file is loaded after /viewer.js in index.html.
if(typeof window==='undefined')module.exports={pose,packSheet,plateSTL,plateBalance,bestBalance}
else if(document.getElementById('openStl'))initSheet()
