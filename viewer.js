'use strict'

// Decode both common STL encodings. Use the binary count, since headers can start with "solid".
function readSTL(buffer) {
  const view = new DataView(buffer)
  const count = buffer.byteLength >= 84 ? view.getUint32(80, true) : 0
  let xyz
  if (count && 84 + count * 50 === buffer.byteLength) {
    xyz = new Float32Array(count * 9)
    for (let f=0; f<count; f++) {
      for (let i=0; i<9; i++) xyz[9*f+i] = view.getFloat32(96+50*f+4*i,true)
    }
  } else {
    const text = new TextDecoder().decode(buffer)
    if (!/^\s*solid\b/i.test(text)) throw Error('Unrecognized or incomplete STL')
    const vertices = text.matchAll(/\bvertex\s+(\S+)\s+(\S+)\s+(\S+)/gi)
    xyz = new Float32Array(Math.floor(buffer.byteLength/4))
    let n=0
    for (const v of vertices) {
      for (let i=1;i<=3;i++) xyz[n++] = Number(v[i])
    }
    if (!n || n%9 || n>xyz.length) throw Error('Incomplete STL triangles')
    xyz = xyz.subarray(0,n)
  }
  const lo=[Infinity,Infinity,Infinity], hi=lo.map(x=>-x)
  for (let i=0;i<xyz.length;i++) {
    const a=i%3
    lo[a]=Math.min(lo[a],xyz[i])
    hi[a]=Math.max(hi[a],xyz[i])
  }
  const size=hi.map((x,i)=>x-lo[i])
  const radius=Math.hypot(...size)/2
  if (!Number.isFinite(radius) || !radius) throw Error('Invalid STL coordinates')
  const center=lo.map((x,i)=>x+size[i]/2)
  for (let i=0;i<xyz.length;i++) xyz[i]=(xyz[i]-center[i%3])/radius
  return {xyz,size,center,radius}
}

function renderer(canvas) {
  const gl=canvas.getContext('webgl2',{antialias:true})
  if (!gl) throw Error('Enable WebGL 2 in your browser for 3D review.')
  const program=gl.createProgram()
  function shader(type,src) {
    const s=gl.createShader(type)
    gl.shaderSource(s,src)
    gl.compileShader(s)
    if (!gl.getShaderParameter(s,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s))
    gl.attachShader(program,s)
  }
  shader(gl.VERTEX_SHADER,`#version 300 es
    layout(location=0) in vec3 point;
    uniform vec2 scale;
    uniform vec2 angles;
    out vec3 pos;
    out vec3 bary;
    void main(){
      vec2 c=cos(angles), s=sin(angles);
      float x=c.x*point.x-s.x*point.y;
      float y=s.x*point.x+c.x*point.y;
      pos=vec3(x,c.y*point.z+s.y*y,c.y*y-s.y*point.z);
      gl_Position=vec4(pos.xy*scale,pos.z*.95,1.);
      bary=vec3(0.);
      bary[gl_VertexID%3]=1.;
    }`)
  shader(gl.FRAGMENT_SHADER,`#version 300 es
    precision highp float;
    in vec3 pos;
    in vec3 bary;
    uniform bool edges;
    out vec4 color;
    void main(){
      vec3 n=normalize(cross(dFdx(pos),dFdy(pos)));
      float light=.32+.63*max(0.,dot(n,normalize(vec3(-.5,.8,.65))))+.14*n.z;
      vec3 shaded=vec3(.78,.94,.84)*light;
      vec3 lines=smoothstep(vec3(0.),max(fwidth(bary),vec3(.00001)),bary);
      if(edges) shaded=mix(vec3(.04,.17,.16),shaded,min(lines.x,min(lines.y,lines.z)));
      color=vec4(shaded,1.);
    }`)
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program))
  gl.useProgram(program)
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer())
  gl.enableVertexAttribArray(0)
  gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0)
  gl.enable(gl.DEPTH_TEST)
  const uniform=name=>gl.getUniformLocation(program,name)
  const scale=uniform('scale'),angles=uniform('angles'),edges=uniform('edges')
  let count=0
  return {
    upload(xyz){
      gl.bufferData(gl.ARRAY_BUFFER,xyz,gl.STATIC_DRAW)
      if (gl.getError()!==gl.NO_ERROR) throw Error('Mesh too large for browser GPU')
      count=xyz.length/3
    },
    draw(yaw,pitch,zoom,wire){
      const d=Math.min(devicePixelRatio,2)
      const w=Math.round(canvas.clientWidth*d), h=Math.round(canvas.clientHeight*d)
      if (!w||!h) return
      if (canvas.width!==w || canvas.height!==h) {canvas.width=w; canvas.height=h}
      gl.viewport(0,0,w,h)
      gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT)
      const k=Math.min(w,h)*zoom
      gl.uniform2f(scale,k/w,k/h)
      gl.uniform2f(angles,yaw,pitch)
      gl.uniform1i(edges,wire)
      gl.drawArrays(gl.TRIANGLES,0,count)
    }
  }
}

// Match the vertex shader's orthographic view, with smaller depth closer to the eye.
function camera(yaw,pitch) {
  const c=Math.cos(yaw),s=Math.sin(yaw),u=Math.cos(pitch),v=Math.sin(pitch)
  return [[c,-s,0],[v*s,v*c,u],[u*s,u*c,-v]]
}

function hitTest(xyz,view,x,y) {
  let nearest=Infinity, result=null
  const q=new Float64Array(9)
  for(let i=0;i<xyz.length;i+=9){
    for(let k=0;k<3;k++){
      const [a,b,c]=view[k]
      for(let j=0;j<9;j+=3) q[j+k]=xyz[i+j]*a+xyz[i+j+1]*b+xyz[i+j+2]*c
    }
    const ax=q[3]-q[0], ay=q[4]-q[1], bx=q[6]-q[0], by=q[7]-q[1]
    const det=ax*by-ay*bx
    if(Math.abs(det)<1e-15) continue
    const dx=x-q[0],dy=y-q[1]
    const a=(dx*by-dy*bx)/det,b=(dy*ax-dx*ay)/det
    if(a<0||b<0||a+b>1) continue
    const z=(1-a-b)*q[2]+a*q[5]+b*q[8]
    if(z<nearest){
      nearest=z
      result=[0,1,2].map(k=>(1-a-b)*xyz[i+k]+a*xyz[i+3+k]+b*xyz[i+6+k])
    }
  }
  return result
}

function jointEditor(get,render){
  const canvas=get('model'), overlay=get('markers'), ctx=overlay.getContext('2d')
  const list=get('pinList'),type=get('pinType'),axis=get('pinAxis'),turn=get('pinTurn')
  const hint=get('pinHint')
  let mesh, name, pins=[], selected=-1, mode='', screen=[]
  const mm=p=>p.point.map((v,k)=>+(v*mesh.radius+mesh.center[k]).toFixed(5))
  function edit(action=''){
    mode=action
    canvas.classList.toggle('placing',!!mode)
    get('addPin').textContent=mode?'Cancel placement':'+ Joint pin'
    hint.textContent=mode?'Tap the model surface. Drag to adjust your view.':'Drag to orbit · Scroll to zoom · Tap a numbered pin to edit.'
    get('pinEditor').hidden=!pins.length
    get('savePins').disabled=!pins.length
    list.replaceChildren(...pins.map((p,i)=>new Option('#'+(i+1)+' · '+p.type,i)))
    list.selectedIndex=selected
    const p=pins[selected]
    if(p){
      type.value=p.type
      axis.value=p.axis
      turn.value=p.turn
      get('hingeSettings').hidden=!['hinge','pivot'].includes(p.type)
      get('pinCoords').textContent='X / Y / Z   '+mm(p).join('  /  ')+' mm'
    }
    render()
  }
  function reset(data,filename){
    mesh=data; name=filename; pins=[]; selected=-1; screen=[]
    edit()
  }
  get('addPin').onclick=()=>edit(mode?'':'add')
  get('movePin').onclick=()=>edit('move')
  get('removePin').onclick=()=>{
    pins.splice(selected,1)
    selected=Math.min(selected,pins.length-1)
    edit()
  }
  list.onchange=()=>{selected=list.selectedIndex;edit()}
  type.onchange=axis.onchange=turn.onchange=()=>{
    Object.assign(pins[selected],{type:type.value,axis:axis.value,turn:turn.value})
    edit()
  }
  get('savePins').onclick=()=>{
    const joints=pins.map((p,i)=>({
      id:i+1,type:p.type,surface_mm:mm(p),
      ...(['hinge','pivot'].includes(p.type)?{positive_axis:p.axis,rotation_from_positive_end:p.turn}:{})
    }))
    const blob=new Blob([JSON.stringify({version:1,model:name,joints},null,2)],{type:'application/json'})
    const a=document.createElement('a')
    a.href=URL.createObjectURL(blob)
    a.download=name.replace(/\.stl$/i,'')+'.joints.json'
    a.click()
    setTimeout(()=>URL.revokeObjectURL(a.href),10000)
  }
  function click(e,view,zoom){
    if(!mesh) return
    const rect=canvas.getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top
    if(!mode){
      const i=screen.findIndex(([a,b])=>Math.hypot(x-a,y-b)<15)
      if(i>=0){selected=i;edit()}
      return
    }
    const scale=Math.min(rect.width,rect.height)*zoom/2
    const point=hitTest(mesh.xyz,view,(x-rect.width/2)/scale,(rect.height/2-y)/scale)
    if(!point){hint.textContent='Missed the mesh. Tap directly on a surface.';return}
    if(mode==='move') pins[selected].point=point
    else selected=pins.push({point,type:'ball',axis:'X',turn:'both'})-1
    edit()
  }
  function draw(view,zoom){
    const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(devicePixelRatio,2)
    if(overlay.width!==canvas.width || overlay.height!==canvas.height){
      overlay.width=canvas.width;overlay.height=canvas.height
    }
    ctx.setTransform(d,0,0,d,0,0)
    ctx.clearRect(0,0,w,h)
    const scale=Math.min(w,h)*zoom/2
    function project(point){
      const dot=row=>row.reduce((sum,v,i)=>sum+v*point[i],0)
      return [w/2+scale*dot(view[0]),h/2-scale*dot(view[1])]
    }
    screen=pins.map(p=>project(p.point))
    const p=pins[selected]
    if(p && ['hinge','pivot'].includes(p.type)){
      const k='XYZ'.indexOf(p.axis)
      const end=p.point.slice()
      end[k]+=.36/zoom
      ctx.strokeStyle=ctx.fillStyle='#ffbc4a'
      ctx.lineWidth=3
      ctx.beginPath();ctx.moveTo(...screen[selected]);ctx.lineTo(...project(end));ctx.stroke()
      const [x,y]=project(end)
      ctx.font='bold 15px system-ui'
      ctx.textAlign='left'
      ctx.fillText('+'+p.axis,x+12,y-12)
      function ring(t){
        const pt=p.point.slice()
        pt[(k+1)%3]+=.25*Math.cos(t)/zoom
        pt[(k+2)%3]+=.25*Math.sin(t)/zoom
        return project(pt)
      }
      ctx.beginPath()
      for(let i=0;i<=60;i++)ctx.lineTo(...ring(-2.4+i*.08))
      ctx.stroke()
      for(const sign of [-1,1]){
        if(p.turn!=='both' && (p.turn==='cw')!==(sign===-1))continue
        const [a,b]=ring(sign*2.4),[u,v]=ring(sign*2.25)
        ctx.save();ctx.translate(a,b);ctx.rotate(Math.atan2(b-v,a-u))
        ctx.beginPath();ctx.moveTo(4,0);ctx.lineTo(-8,6);ctx.lineTo(-8,-6);ctx.fill();ctx.restore()
      }
    }
    screen.forEach(([x,y],i)=>{
      ctx.fillStyle=i===selected?'#cef577':'#fff'
      ctx.strokeStyle='#102d2c';ctx.lineWidth=2
      ctx.beginPath();ctx.arc(x,y,11,0,Math.PI*2);ctx.fill();ctx.stroke()
      ctx.fillStyle='#102d2c';ctx.font='bold 12px system-ui';ctx.textAlign='center'
      ctx.fillText(i+1,x,y+4)
    })
  }
  return {draw,click,reset}
}

function initViewer(){
  const get=id=>document.getElementById(id)
  const canvas=get('model'), box=get('viewport'), info=get('meshInfo'), file=get('stlFile')
  let gpu, yaw,pitch,zoom,drag,serial=0,frame=0
  const editor=jointEditor(get,render)
  let start
  function render(){
    if (!frame) frame=requestAnimationFrame(()=>{
      frame=0
      if (!box.hidden) {
        gpu.draw(yaw,pitch,zoom,get('edges').ariaPressed==='true')
        editor.draw(camera(yaw,pitch),zoom)
      }
    })
  }
  function reset(){ yaw=-.55; pitch=.46; zoom=.94; render() }
  function magnify(f){ zoom=Math.max(.1,Math.min(30,zoom*f)); render() }
  function clear(){
    editor.reset()
    serial++
    box.hidden=true
    info.textContent='View a file here without uploading it.'
  }
  async function load(input){
    clear()
    const current=serial
    info.textContent='Loading mesh…'
    try {
      let blob=input
      if(typeof input==='string'){
        const response=await fetch(input)
        if(!response.ok) throw Error('STL could not be fetched')
        blob=await response.blob()
      }
      if(blob.size>128*1024*1024) throw Error('Preview limit is 128 MiB. Open this file in Orca.')
      const buffer=await blob.arrayBuffer()
      if(serial!==current) return
      const mesh=readSTL(buffer)
      const {xyz,size}=mesh
      gpu ??= renderer(canvas)
      gpu.upload(xyz)
      editor.reset(mesh,blob.name||'preview.stl')
      info.textContent=(blob.name||'Generated STL')+' · '+size.map(x=>+x.toFixed(2)).join(' × ')+' mm · '+(xyz.length/9).toLocaleString()+' triangles'
      box.hidden=false
      reset()
    } catch(e) {
      if(serial===current) info.textContent='Preview unavailable. '+e.message
    }
  }
  get('openStl').onclick=()=>file.click()
  file.onchange=()=>{if(file.files[0]) load(file.files[0]);file.value=''}
  get('fitView').onclick=reset
  get('topView').onclick=()=>{yaw=0;pitch=Math.PI/2;render()}
  get('more').onclick=()=>magnify(1.25)
  get('less').onclick=()=>magnify(.8)
  get('edges').onclick=function(){this.ariaPressed=this.ariaPressed==='true'?'false':'true';render()}
  get('expand').hidden=!document.fullscreenEnabled
  get('expand').onclick=()=>document.fullscreenElement?document.exitFullscreen():box.requestFullscreen()
  document.onfullscreenchange=()=>get('expand').textContent=document.fullscreenElement?'Exit':'Full screen'
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);start=drag=e}
  canvas.onpointerup=e=>{
    if(start?.pointerId===e.pointerId && Math.hypot(e.clientX-start.clientX,e.clientY-start.clientY)<5)
      editor.click(e,camera(yaw,pitch),zoom)
    start=drag=null
  }
  canvas.onlostpointercapture=()=>{drag=null}
  canvas.onpointermove=e=>{
    if(drag?.pointerId!==e.pointerId) return
    if(start && Math.hypot(e.clientX-start.clientX,e.clientY-start.clientY)<5) return
    start=null
    yaw-=(e.clientX-drag.clientX)*.01
    pitch+=(e.clientY-drag.clientY)*.01
    drag=e
    render()
  }
  canvas.onwheel=e=>{e.preventDefault();magnify(Math.exp(-e.deltaY*.0015))}
  canvas.onkeydown=e=>{
    switch(e.key){
      case 'ArrowLeft': yaw+=.15;break
      case 'ArrowRight': yaw-=.15;break
      case 'ArrowUp': pitch+=.15;break
      case 'ArrowDown': pitch-=.15;break
      case '+': case '=': magnify(1.25);break
      case '-': magnify(.8);break
      default:return
    }
    e.preventDefault()
    render()
  }
  new ResizeObserver(render).observe(canvas)
  return {load,clear}
}
if(typeof window!=='undefined') window.stlViewer=initViewer()
else module.exports=Object.assign(readSTL,{camera,hitTest})
