// ---------------------------------------------------------------------------
// Role: Node checks for sheet.js, run by make test-ui. Uses readSTL from
// viewer.js to round-trip plateSTL. Units: millimetres on a 270 mm bed.
// Default packSheet gap 73, margin 11, tower 70 unless overridden.
// ---------------------------------------------------------------------------
const {pose,packSheet,plateSTL}=require('./sheet.js')
const readSTL=require('./viewer.js')
const assert=require('node:assert/strict')
// 26 squares of 45 mm with gap 5 and margin 8 (raised to 11) fill 21+5.
const parts=Array.from({length:26},(_,id)=>({id,size:[45,45,20]}))
const plates=packSheet(parts,5,8)
assert.deepEqual(plates.map(p=>p.length),[21,5])
const center=p=>[p.x+p.w/2,p.y+p.h/2]
for(const plate of plates)assert.deepEqual(center(plate[0]),[135,135])
// Gap padding belongs between footprints. It must not shift a single part.
assert.deepEqual(center(packSheet([{id:1,size:[70,25,5]}])[0][0]),[135,135])
assert.deepEqual(packSheet([]),[])
// The default tower forces an oversize square off center along one axis.
const large=packSheet([{id:1,size:[150,150,5]}])[0][0]
assert.deepEqual(center(large).sort((a,b)=>a-b),[106,135])
// Two halves cannot share the plate if one is anchored to its exact center.
const halves=packSheet([0,1].map(id=>({id,size:[100,100,10]})),15,11,0)
assert.equal(halves.length,1)
assert.deepEqual(halves[0].map(center),[[77.5,135],[192.5,135]])
const blocks=Array.from({length:5},(_,id)=>({id,size:[18,18,10]}))
// A centered square keeps four parts closer together than a T.
const square=packSheet(blocks.slice(0,4),73,11,0)[0]
assert.deepEqual(square.map(center).sort(),[[89.5,89.5],[89.5,180.5],[180.5,89.5],[180.5,180.5]].sort())
const cross=packSheet(blocks,73,11,0)[0]
assert.deepEqual(cross.map(p=>Math.hypot(...center(p).map(v=>v-135))),[0,91,91,91,91])
assert.throws(()=>packSheet([{size:[260,40,10]}],5,8))
const mixed=packSheet(parts.map(({id})=>({id,size:[35+id*3,18+id,20]})),6,10)
assert.equal(new Set(mixed.flat().map(p=>p.id)).size,26)
for(const plate of mixed)for(const a of plate){
  assert.ok(a.x>=10 && a.y>=10 && a.x+a.w<=260 && a.y+a.h<=260)
  for(const b of plate)if(a!==b)assert.ok(a.x+a.w+6<=b.x||b.x+b.w+6<=a.x||a.y+a.h+6<=b.y||b.y+b.h+6<=a.y)
}
const mesh=readSTL(new TextEncoder().encode('solid test\nvertex 0 0 0\nvertex 20 10 0\nvertex 0 0 5\nendsolid test').buffer)
// Each of the six bases: two copies pack, plate STL keeps Z size, sits
// with centre Z at half height, and preserves the arranged XY positions.
for(let i=0;i<6;i++){
  const p=pose(mesh,i)
  const [plate]=packSheet([{...p,mesh,id:0},{...p,mesh,id:1}],5,8)
  const out=readSTL(plateSTL(plate))
  assert.equal(out.xyz.length,18)
  assert.ok(Math.abs(out.size[2]-p.size[2])<.001)
  assert.ok(Math.abs(out.center[2]-out.size[2]/2)<.001)
  for(const [i,axis,width] of [[0,'x','w'],[1,'y','h']]){
    const lo=Math.min(...plate.map(q=>q[axis])),hi=Math.max(...plate.map(q=>q[axis]+q[width]))
    assert.ok(Math.abs(out.size[i]-(hi-lo))<.001)
    assert.ok(Math.abs(out.center[i]-(lo+hi)/2)<.001)
  }
}

// Default 73 mm gap and 70 mm tower: every part stays inside 11..259 and
// outside the rear-right reserve (x+w<=181 or y+h<=181).
const wide=packSheet(parts)
assert.equal(wide.flat().length,parts.length)
for(const plate of wide)for(const a of plate){
  assert.ok(a.x>=11 && a.y>=11 && a.x+a.w<=259 && a.y+a.h<=259)
  assert.ok(a.x+a.w<=181 || a.y+a.h<=181)
  for(const b of plate)if(a!==b)assert.ok(a.x+a.w+73<=b.x || b.x+b.w+73<=a.x ||
    a.y+a.h+73<=b.y || b.y+b.h+73<=a.y)
}
assert.equal(packSheet([0,1].map(id=>({id,size:[250-2,126,5]})),0,0,0).length,2)
assert.throws(()=>packSheet([{id:1,size:[249,249,1]}],0,0,0))
assert.throws(()=>packSheet([{id:1,size:[180,180,1]}]))

// Folder workflow uses the same Z-up placement and does not re-import earlier runs.
const fs=require('node:fs')
const path=require('node:path')
const arrange=require('./plates.js')
const folder=fs.mkdtempSync(path.join(require('node:os').tmpdir(),'u1-plates-'))
try {
  assert.throws(()=>arrange(folder),/individual STL/)
  for(const name of ['body','mate']){
    fs.writeFileSync(path.join(folder,name+'.stl'),'solid test\nvertex 0 0 40\nvertex 150 150 40\nvertex 0 0 45\nendsolid test')
  }
  const first=arrange(folder)
  assert.notEqual(first,arrange(folder))
  const layout=JSON.parse(fs.readFileSync(path.join(first,'layout.json')))
  assert.deepEqual(layout.map(p=>p.parts[0].name),['body.stl','mate.stl'])
  for(const {file} of layout){
    const output=readSTL(Uint8Array.from(fs.readFileSync(path.join(first,file))).buffer)
    assert.ok(Math.abs(output.center[2]-2.5)<.001)
  }
  fs.writeFileSync(path.join(folder,'kit-assembly.stl'),'')
  assert.throws(()=>arrange(folder),/assembly/)
} finally {
  fs.rmSync(folder,{recursive:true})
}

// Static balance on closed uniform solids, including a deliberately offset apex.
const {plateBalance,bestBalance}=require('./sheet.js')
function solid(vertices,faces){
  const lines=faces.flat().map(i=>'vertex '+vertices[i].join(' '))
  return readSTL(new TextEncoder().encode(['solid test',...lines,'endsolid test'].join('\n')).buffer)
}
const cubeFaces=[[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
  [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
function box(w,h,z){
  return solid([[0,0,0],[w,0,0],[w,h,0],[0,h,0],[0,0,z],[w,0,z],[w,h,z],[0,h,z]],cubeFaces)
}
const near=(a,b)=>assert.ok(Math.abs(a-b)<.001,a+' differs from '+b)
const block=pose(box(10,20,10),0)
assert.deepEqual(block.balance.warnings,[])
near(block.area,200)
near(block.balance.margin,5)
near(block.balance.angle,45)
const thin=box(2,10,100)
assert.ok(pose(thin,0).balance.warnings.includes('Low tipping angle'))
const better=bestBalance(thin,11,70)
near(better.size[2],2)
assert.deepEqual(better.balance.warnings,[])
assert.equal(bestBalance(box(180,180,180),11,70),undefined)
assert.ok(pose(box(.5,.5,.5),0).balance.warnings.includes('Small bed contact'))
const tetra=solid([[0,0,0],[4,0,0],[0,4,0],[24,0,12]],[[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
const offset=pose(tetra,0)
near(offset.area,8)
near(offset.balance.com[0],7)
near(offset.balance.com[1],1)
near(offset.balance.com[2],3)
assert.ok(offset.balance.margin<0&&offset.balance.warnings.length)
assert.equal(offset.balance.angle,0)
const turned=plateBalance({...offset,x:11,y:15,w:4,turn:1})
turned.center_mm.forEach((v,i)=>near(v,[14,22,3][i]))
assert.equal(pose(tetra,1).balance.angle,null)
assert.equal(pose(mesh,0).balance.com,null)
const pair=packSheet([0,1].map(id=>({...block,id,mesh:box(10,20,10)})))[0]
assert.equal(pose(readSTL(plateSTL(pair)),0).balance.com,null)

const dense=id=>({id,size:[10,10,10],mesh:{xyz:{length:9*1400000}}})
assert.equal(packSheet([dense(1),dense(2)]).length,2)
assert.throws(()=>packSheet([{...dense(1),mesh:{xyz:{length:9*2600001}}}]),/million triangles/)
assert.equal(bestBalance(box(20,20,10),11,70,true,3).acrossLayers,0)
