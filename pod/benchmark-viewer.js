// Deterministic, spatially ordered triangle patches. No browser or GPU required.
const {readSTL,hitTest,setScene,explode}=require('./markup.js')
const {transform,euler}=require('./editor.js')
const elapsed=f=>{
  const values=[]
  for(let i=0;i<13;i++){ const start=performance.now(); f(i); values.push(performance.now()-start) }
  return values.sort((a,b)=>a-b)[6].toFixed(3)
}
for(const n of [150000,500000,825000]){
  const b=new ArrayBuffer(84+50*n), d=new DataView(b)
  d.setUint32(80,n,true)
  for(let i=0;i<n;i++){
    const x=(i%500)*.25, y=Math.floor(i/500)*.1
    for(const [j,v] of [x,y,0,x+.25,y,0,x,y+.1,0].entries())d.setFloat32(96+i*50+j*4,v,true)
  }
  const m=readSTL(b)
  setScene(m,Array.from({length:20},(_,i)=>({start:i*n/20,count:n/20,center:[i,0,0],group:'Core',name:String(i)})))
  explode(m,0)
  const pick=elapsed(i=>hitTest(m,.1,.8,1,800,600,400+i,300))
  const update=elapsed(i=>m.parts.map(p=>transform(euler([0,i,0]),p.center,[0,0,0],[1,1,1])))
  console.log(n+' triangles · median pick '+pick+' ms · 20 transform matrices '+update+' ms (CPU only)')
}
