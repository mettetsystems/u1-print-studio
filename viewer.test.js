// ---------------------------------------------------------------------------
// Role: Node checks for viewer.js, run by make test-ui. No WebGL.
// Protects STL decode, camera/hitTest, and kitView posing used by the
// Roxy panel. Coordinates after readSTL are normalized; size/center stay
// in original units (assumed millimetres).
// ---------------------------------------------------------------------------
const readSTL=require('./viewer.js')
const assert=require('node:assert/strict')
// Same triangle as ASCII and as a 134-byte binary STL (84 + 50).
const ascii=new TextEncoder().encode('solid shape\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 2 0 0\nvertex 0 3 0\nendloop\nendfacet\nendsolid shape').buffer
const binary=new ArrayBuffer(134)
new DataView(binary).setUint32(80,1,true)
new Float32Array(binary,96,9).set([0,0,0,2,0,0,0,3,0])
assert.deepEqual(readSTL(binary),readSTL(ascii))
assert.deepEqual(readSTL(binary).size,[2,3,0])
assert.throws(()=>readSTL(binary.slice(0,130)))
new DataView(binary).setFloat32(96,NaN,true)
assert.throws(()=>readSTL(binary))

const {camera,hitTest}=readSTL
// Two triangles at z=-1 and z=1. Top view (pitch pi/2) hits the nearer
// z=1 face at the origin. Front view misses because both faces are edge-on
// in XY. A far pointer misses. A projected interior point round-trips.
const faces=[-1,1].flatMap(z=>[-1,-1,z, 1,-1,z, 0,1,z])
assert.deepEqual(hitTest(faces,camera(0,Math.PI/2),0,0).map(x=>Math.round(x)+0),[0,0,1])
assert.equal(hitTest(faces,camera(0,0),0,0),null)
assert.equal(hitTest(faces,camera(0,.7),3,3),null)
const pt=[.1,.2,-1],view=camera(.4,-1.3)
const xy=view.slice(0,2).map(row=>row.reduce((v,n,i)=>v+n*pt[i],0))
assert.ok(hitTest(faces,view,...xy).every((n,i)=>Math.abs(n-pt[i])<1e-6))

const two=readSTL(new TextEncoder().encode('solid shape\n'+
  'vertex 0 0 0\nvertex 2 0 0\nvertex 0 3 0\n'+
  'vertex 0 0 0\nvertex 4 0 0\nvertex 0 5 0\nendsolid shape').buffer)
const kit={groups:[[1,[1,0,0],'bike_frame'],[1,[0,1,0],'bunny_head']],
  poses:[{bunny_head:[[0,-1,0,5],[1,0,0,2],[0,0,1,0]]}]}
// Bike keeps only non-bunny groups. Standing keeps bunny_head and applies
// the pose matrix (rotate 90 deg about Z, translate +5 X +2 Y).
assert.deepEqual(readSTL.kitView(two,kit,'bike').groups,[kit.groups[0]])
const standing=readSTL.kitView(two,kit,'standing',0)
assert.deepEqual(standing.groups,[kit.groups[1]])
assert.ok(standing.mesh.size.every((v,i)=>Math.abs(v-[5,4,0][i])<.00001))
assert.ok(standing.mesh.center.every((v,i)=>Math.abs(v-[2.5,4,0][i])<.00001))
// Assembled view with ear/pose matrices keeps both groups.
const tilted=readSTL.kitView(two,kit,'roxy',0,kit.poses[0])
assert.equal(tilted.groups.length,2)
assert.ok(tilted.mesh.size.every((v,i)=>Math.abs(v-[5,6,0][i])<.00001))
const hipExample={groups:[[1,[0,0,0],'bunny_R_plug'],[1,[1,0,0],'bunny_cap']],
  hips:[{bunny_R_plug:[[1,0,0,0],[0,1,0,20],[0,0,1,0]]}]}
const exploded=readSTL.kitView(two,hipExample,'hips',0)
assert.deepEqual(exploded.groups,[hipExample.groups[0]])
assert.ok(Math.abs(exploded.mesh.center[1]-21.5)<1e-5)
const flex={groups:[[1,[1,0,0],'bunny_L_hip'],[1,[1,0,0],'bunny_R_hip']],
  bend:[{}, {bunny_L_hip:[[1,0,0,10],[0,1,0,0],[0,0,1,0]],
             bunny_R_hip:[[1,0,0,20],[0,1,0,0],[0,0,1,0]]}]}
// Independent L/R bend angles change the combined X extent.
for(const [angles,width] of [[{L:0,R:0},4],[{L:1,R:0},12],[{L:0,R:1},24],[{L:1,R:1},14]]){
  const pose=readSTL.kitView(two,flex,'bend',0,{},angles)
  assert.ok(Math.abs(pose.mesh.size[0]-width)<.00001)
}
// Rotation of the plug must carry the pin and the hinged limb together.
const identity=[[1,0,0,0],[0,1,0,0],[0,0,1,0]]
const swivel=[[0,-1,0,0],[1,0,0,0],[0,0,1,0]]
const hinge=[[1,0,0,5],[0,1,0,0],[0,0,1,0]]
const shoulders={groups:[[1,[0,0,0],'bunny_R_sleeve'],[1,[1,0,0],'bike_frame']],
  shoulders:[{bunny_R_sleeve:identity},{bunny_R_sleeve:hinge}],
  joints:{shoulders:{minimum:0,swivel:{bunny_R_sleeve:[identity,swivel]},hinge:{bunny_R_sleeve:[identity,hinge]}}}}
const raised=readSTL.kitView(two,shoulders,'shoulders',0,{},{swivel:1,hinge:1})
assert.deepEqual(raised.groups,[shoulders.groups[0]])
assert.ok(Math.abs(raised.mesh.center[1]-6)<1e-5)
assert.ok(Math.abs(readSTL.kitView(two,shoulders,'shoulders',1).mesh.center[0]-6)<1e-5)
