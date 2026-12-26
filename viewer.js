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
  return {xyz,size}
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

function initViewer(){
  const get=id=>document.getElementById(id)
  const canvas=get('model'), box=get('viewport'), info=get('meshInfo'), file=get('stlFile')
  let gpu, yaw,pitch,zoom,drag,serial=0,frame=0
  function render(){
    if (!frame) frame=requestAnimationFrame(()=>{
      frame=0
      if (!box.hidden) gpu.draw(yaw,pitch,zoom,get('edges').ariaPressed==='true')
    })
  }
  function reset(){ yaw=-.55; pitch=.46; zoom=.94; render() }
  function magnify(f){ zoom=Math.max(.1,Math.min(30,zoom*f)); render() }
  function clear(){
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
      const {xyz,size}=readSTL(buffer)
      gpu ??= renderer(canvas)
      gpu.upload(xyz)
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
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=e}
  canvas.onlostpointercapture=()=>{drag=null}
  canvas.onpointermove=e=>{
    if(drag?.pointerId!==e.pointerId) return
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
else module.exports=readSTL
