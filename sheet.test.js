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
assert.throws(()=>packSheet([{size:[260,40,10]}],5,8))
const mixed=packSheet(parts.map(({id})=>({id,size:[35+id*3,18+id,20]})),6,10)
assert.equal(new Set(mixed.flat().map(p=>p.id)).size,26)
for(const plate of mixed)for(const a of plate){
  assert.ok(a.x>=10 && a.y>=10 && a.x+a.w<=260 && a.y+a.h<=260)
  for(const b of plate)if(a!==b)assert.ok(a.x+a.w+6<=b.x||b.x+b.w+6<=a.x||a.y+a.h+6<=b.y||b.y+b.h+6<=a.y)
}
const mesh=readSTL(new TextEncoder().encode('solid test\nvertex 0 0 0\nvertex 20 10 0\nvertex 0 0 5\nendsolid test').buffer)
// Each of the six bases: two copies pack, plate STL keeps Z size, sits
// with centre Z at half height, and X extent matches packed max minus 11.
for(let i=0;i<6;i++){
  const p=pose(mesh,i)
  const [plate]=packSheet([{...p,mesh,id:0},{...p,mesh,id:1}],5,8)
  const out=readSTL(plateSTL(plate))
  assert.equal(out.xyz.length,18)
  assert.ok(Math.abs(out.size[2]-p.size[2])<.001)
  assert.ok(Math.abs(out.center[2]-out.size[2]/2)<.001)
  assert.equal(out.size[0],Math.max(...plate.map(q=>q.x+q.w))-11)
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
