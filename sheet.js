'use strict'
// All bases are right-handed. The third coordinate points up.
const bases=[[1,2,3],[-1,2,-3],[2,3,1],[-2,3,-1],[3,1,2],[-3,1,-2]]
function pose(mesh,index){
  const size=bases[index].map(k=>mesh.size[Math.abs(k)-1])
  const z=bases[index][2], xyz=mesh.xyz
  let area=0
  const height=i=>Math.sign(z)*xyz[i+Math.abs(z)-1]*mesh.radius+size[2]/2
  const x=Math.abs(z)%3,y=(x+1)%3
  for(let i=0;i<xyz.length;i+=9){
    if(Math.max(height(i),height(i+3),height(i+6))>.01)continue
    area+=Math.abs((xyz[i+x+3]-xyz[i+x])*(xyz[i+y+6]-xyz[i+y])-
      (xyz[i+y+3]-xyz[i+y])*(xyz[i+x+6]-xyz[i+x]))*mesh.radius**2/2
  }
  return {size,index,area}
}

// Keep the complete layout inside a centered square covering at most 85% of the bed.
const edge85=Math.ceil(270*(1-Math.sqrt(.85))/2)
function packSheet(parts,gap=73,margin=11,tower=70){
  margin=Math.max(edge85,margin)
  const side=270-2*margin
  if(![gap,margin,tower].every(Number.isFinite)||gap<0||tower<0||side<=tower)
    throw Error('Check the spacing, margin and prime tower size.')
  const clearance=tower ? tower+8 : 0
  for(const p of parts){
    const [w,h,z]=p.size
    if(Math.max(w,h)>side||z>270||Math.min(w,h,z)<=0)
      throw Error(p.name+' does not fit. Change the orientation or margin.')
  }
  // Maximal free rectangles. Pad the high edges once to maintain the requested gap.
  function fill(order){
    const full={x:margin,y:margin,w:side+gap,h:side+gap}
    // Keep the rear-right corner clear, including an 8 mm buffer to models.
    let free=clearance ? [{...full,w:full.w-clearance},{...full,h:full.h-clearance}] : [full]
    const placed=[]
    for(const part of order){
      let best
      for(const box of free)for(const turn of [0,1]){
        const w=part.size[turn]+gap,h=part.size[1-turn]+gap
        if(w>box.w+1e-7||h>box.h+1e-7)continue
        const score=Math.min(box.w-w,box.h-h)*1000+Math.max(box.w-w,box.h-h)
        if(!best||score<best.score)best={x:box.x,y:box.y,w,h,turn,score}
      }
      if(!best)continue
      const {x,y,w,h,turn}=best
      placed.push({...part,x,y,w:w-gap,h:h-gap,turn})
      const boxes=[]
      for(const b of free){
        const r=b.x+b.w,t=b.y+b.h
        if(x>=r||y>=t||x+w<=b.x||y+h<=b.y){boxes.push(b);continue}
        if(x>b.x)boxes.push({...b,w:x-b.x})
        if(y>b.y)boxes.push({...b,h:y-b.y})
        if(x+w<r)boxes.push({...b,x:x+w,w:r-x-w})
        if(y+h<t)boxes.push({...b,y:y+h,h:t-y-h})
      }
      free=boxes.filter((b,i)=>!boxes.some((c,j)=>i!==j&&c.x<=b.x&&c.y<=b.y&&
        c.x+c.w>=b.x+b.w&&c.y+c.h>=b.y+b.h&&(c.w>b.w||c.h>b.h||j<i)))
    }
    return placed
  }
  const area=p=>p.size[0]*p.size[1]
  const layouts=[area,p=>-area(p),p=>Math.max(p.size[0],p.size[1])].map(key=>{
    let left=[...parts].sort((a,b)=>key(b)-key(a))
    const plates=[]
    while(left.length){
      const plate=fill(left)
      if(!plate.length)throw Error('A part cannot fit with the 85% limit and tower reserve. Reorient or split it.')
      plates.push(plate)
      const ids=new Set(plate.map(p=>p.id))
      left=left.filter(p=>!ids.has(p.id))
    }
    return plates.sort((a,b)=>b.length-a.length)
  })
  return layouts.sort((a,b)=>a.length-b.length||b[0].length-a[0].length)[0]
}

function plateSTL(plate){
  const n=plate.reduce((s,p)=>s+p.mesh.xyz.length/9,0)
  if(n>2600000)throw Error('Plate exceeds 2.6 million triangles. Reduce mesh detail or quantity.')
  const buffer=new ArrayBuffer(84+50*n), out=new DataView(buffer)
  out.setUint32(80,n,true)
  let offset=84
  for(const p of plate){
    const {xyz,radius}=p.mesh
    const [a,b,c]=bases[p.index],basis=p.turn?[-b,a,c]:[a,b,c]
    const center=[p.x+p.w/2,p.y+p.h/2,p.size[2]/2]
    const v=new Float64Array(9)
    for(let i=0;i<xyz.length;i+=9){
      for(let j=0;j<9;j++){
        const k=basis[j%3]
        v[j]=center[j%3]+Math.sign(k)*xyz[i+j-j%3+Math.abs(k)-1]*radius
        out.setFloat32(offset+12+j*4,Math.max(0,v[j]),true)
      }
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
  const get=id=>document.getElementById(id)
  const status=get('sheetStatus'),select=get('plate'),ctx=get('bed').getContext('2d')
  let rows=[],plates=[],counter=0
  function draw(){
    ctx.setTransform(2.8,0,0,-2.8,22,778)
    ctx.clearRect(-10,-10,290,290)
    ctx.strokeStyle='#37605b';ctx.lineWidth=.35
    for(let i=0;i<=270;i+=10){
      ctx.beginPath();ctx.moveTo(i,0);ctx.lineTo(i,270);ctx.moveTo(0,i);ctx.lineTo(270,i);ctx.stroke()
    }
    const margin=Math.max(edge85,Number(get('margin').value))
    const tower=Number(get('tower').value)
    if(tower){
      const corner=270-margin-tower
      ctx.fillStyle='#ffd068'
      ctx.fillRect(corner,corner,tower,tower)
      ctx.save();ctx.translate(corner+tower/2,corner+tower/2);ctx.scale(1,-1)
      ctx.textAlign='center';ctx.fillStyle='#123632';ctx.font='bold 7px system-ui'
      ctx.fillText('Prime tower',0,2,tower*.95);ctx.restore()
    }
    ctx.strokeStyle='#def3cb';ctx.strokeRect(margin,margin,270-2*margin,270-2*margin)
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
    plates=[]
    get('plateActions').hidden=true
    status.textContent='Numbered boxes show part footprints. Arrange to update the layout.'
    draw()
  }
  for(const id of ['gap','margin','tower','parts'])get(id).oninput=invalidate
  get('partFiles').onchange=async e=>{
    const files=Array.from(e.target.files)
    e.target.value=''
    invalidate()
    get('pack').disabled=true
    try{
      for(const file of files){
        if(file.size>128*1024*1024)throw Error('Maximum 128 MiB per STL')
        const mesh=readSTL(await file.arrayBuffer())
        const label=++counter,div=document.createElement('div')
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
    e.preventDefault()
    invalidate()
    try{
      const parts=[]
      if(!rows.length)throw Error('Add at least one STL file.')
      for(const row of rows){
        const {div,mesh,name,label}=row
        const up=div.querySelector('select').value
        const orientation=up==='flat'?bases.map((_,i)=>pose(mesh,i))
          .filter(p=>p.area>0 && p.size[2]<=270 && Math.max(...p.size.slice(0,2))<=270-2*get('margin').value)
          .sort((a,b)=>a.size[2]-b.size[2]||b.area-a.area)[0]:pose(mesh,+up)
        if(!orientation)throw Error(name+' has no fitting flat face. Pick an axis manually.')
        for(let i=0;i<+div.querySelector('input').value;i++){
          if(parts.length>=300)throw Error('Maximum 300 parts per layout.')
          parts.push({...orientation,mesh,name,label,id:parts.length})
        }
      }
      plates=packSheet(parts,+get('gap').value,+get('margin').value,+get('tower').value)
      select.replaceChildren(...plates.map((p,i)=>new Option('Plate '+(i+1)+' · '+p.length+' parts',i)))
      get('plateActions').hidden=false
      status.textContent=parts.length+' parts across '+plates.length+' plate(s). Boxes show clearance footprints without the gap.'+
        (parts.some(p=>p.area<1)?' Check small bed contacts.':'')
      draw()
    }catch(err){status.textContent=err.message}
  }
  select.onchange=draw
  function output(inspect){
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
  draw()
}
if(typeof window==='undefined')module.exports={pose,packSheet,plateSTL}
else initSheet()
