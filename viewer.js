'use strict'
// ---------------------------------------------------------------------------
// Role
// ---------------------------------------------------------------------------
// Browser WebGL 2 viewer for one STL at a time, plus optional Roxy kit
// posing and joint-pin markup. index.html loads this file before sheet.js.
// sheet.js calls readSTL and window.stlViewer. viewer.test.js requires
// this module in Node and exercises the parser, camera, hit test and kit
// posing without a GPU.
//
// Coordinate frames
// -----------------
// STL vertices are treated as millimetres. normalizeMesh recenters the
// bounding box and divides by half the box diagonal so the GPU sees a
// roughly unit mesh. Joint pins convert back to millimetres with
// point * radius + center. The camera is orthographic: yaw then pitch,
// smaller view-space Z is closer to the eye.
// ---------------------------------------------------------------------------
// Packed mesh layout used throughout this file: Float32Array of triangles,
// 9 floats per triangle in vertex order (x0,y0,z0, x1,y1,z1, x2,y2,z2).
// There is no index buffer. renderer.upload and hitTest both walk that
// packing. After normalizeMesh the coordinates sit near the origin with
// radius 1 equal to half the original bounding-box diagonal.
// ---------------------------------------------------------------------------

// Decode both common STL encodings. Use the binary count, since headers can start with "solid".
function readSTL(buffer) {
  // Inputs: ArrayBuffer of a binary or ASCII STL.
  // Outputs: {xyz, size, center, radius} from normalizeMesh.
  // Side effects: none. Throws if the encoding is unrecognized, triangles
  // are incomplete, or coordinates are non-finite / degenerate.
  // Binary layout: 80-byte header, uint32 triangle count at byte 80,
  // then 50 bytes per triangle (normal + 9 float32 vertices + attribute).
  // Vertices start at byte 96. The length check 84 + count*50 is what
  // distinguishes a real binary file from an ASCII file whose header
  // happens to start with "solid".
  // viewer.test.js builds a 134-byte binary (84+50) and a matching ASCII
  // triangle and asserts both decode to the same normalized mesh.
  const view = new DataView(buffer)
  // Files shorter than 84 bytes cannot hold a binary header plus count.
  // Little-endian uint32 at byte 80 is the triangle count claimed by a
  // binary STL. A zero count falls through to the ASCII decoder.
  const count = buffer.byteLength >= 84 ? view.getUint32(80, true) : 0
  let xyz
  if (count && 84 + count * 50 === buffer.byteLength) {
    // Allocate exactly 9 floats per triangle. Skip the 12-byte normal at
    // the start of each 50-byte record; lighting is recomputed later.
    xyz = new Float32Array(count * 9)
    // Face f occupies bytes 84+50*f .. 133+50*f. Vertices begin 12 bytes
    // later, at 96+50*f, as nine little-endian float32 values.
    for (let f=0; f<count; f++) {
      for (let i=0; i<9; i++) xyz[9*f+i] = view.getFloat32(96+50*f+4*i,true)
    }
  } else {
    const text = new TextDecoder().decode(buffer)
    // ASCII files may have leading whitespace before the solid keyword.
    // Anything else is rejected rather than guessed as binary.
    if (!/^\s*solid\b/i.test(text)) throw Error('Unrecognized or incomplete STL')
    // Facet normals and loop markers are ignored; only vertex triples count.
    const vertices = text.matchAll(/\bvertex\s+(\S+)\s+(\S+)\s+(\S+)/gi)
    // Over-allocate from byte length; ASCII is larger than 4 bytes per float.
    xyz = new Float32Array(Math.floor(buffer.byteLength/4))
    let n=0
    for (const v of vertices) {
      for (let i=1;i<=3;i++) xyz[n++] = Number(v[i])
    }
    // n must be a positive multiple of 9 so every triangle has 3 vertices.
    // n>xyz.length would mean the regex found more numbers than the
    // over-allocation, which should not happen for well-formed ASCII.
    if (!n || n%9 || n>xyz.length) throw Error('Incomplete STL triangles')
    xyz = xyz.subarray(0,n)
  }
  return normalizeMesh(xyz)
}

function normalizeMesh(xyz){
  // Inputs: Float32Array of packed triangle vertices (9 floats each).
  // Outputs: {xyz, size, center, radius}. xyz is mutated in place.
  // Side effects: rewrites every coordinate. size and center stay in the
  // original STL units (assumed millimetres). radius is half the diagonal.
  // Throws if any coordinate is non-finite or the mesh has zero extent.
  // lo/hi start at +/- Infinity so the first finite sample always wins.
  const lo=[Infinity,Infinity,Infinity], hi=lo.map(x=>-x)
  // i%3 walks X, Y, Z in the packed float stream. One pass finds the AABB.
  for (let i=0;i<xyz.length;i++) {
    const a=i%3
    lo[a]=Math.min(lo[a],xyz[i])
    hi[a]=Math.max(hi[a],xyz[i])
  }
  const size=hi.map((x,i)=>x-lo[i])
  // radius is half the space diagonal, so a cube of side 2 has radius
  // sqrt(3). Dividing by radius later puts the farthest corner near 1.
  const radius=Math.hypot(...size)/2
  // NaN coordinates make radius NaN. A point or empty mesh makes radius 0.
  if (!Number.isFinite(radius) || !radius) throw Error('Invalid STL coordinates')
  const center=lo.map((x,i)=>x+size[i]/2)
  // After this loop each axis is centred on 0 and the box diagonal is 2.
  for (let i=0;i<xyz.length;i++) xyz[i]=(xyz[i]-center[i%3])/radius
  return {xyz,size,center,radius}
}

// Hinge motion travels with the rotating socket plug.
function jointPose(spec,angles){
  // Inputs: spec.swivel maps part key -> array of 3x4 matrices indexed by
  // (swivel angle - spec.minimum). spec.hinge maps part key -> array of
  // 3x4 matrices indexed by hinge angle. angles.swivel / angles.hinge
  // default to 0 when missing.
  // Outputs: map of part key -> 3x4 matrix. If a hinge row exists, the
  // swivel matrix is multiplied on the left of the hinge so the hinge
  // rides with the already-swiveled plug.
  // Side effects: none. Matrix layout is row-major 3x4; translation is
  // column 3. The i===3 term keeps the homogeneous 1 in that column.
  // viewer.test.js applies swivel=1 then hinge=1 on bunny_R_sleeve and
  // expects the posed centre Y to land at 6 after the combined transform.
  const pose={}
  // Only parts listed under spec.swivel receive a live joint matrix.
  // The kitView caller copies this map over the exploded/joined table.
  for(const [part,turns] of Object.entries(spec.swivel)){
    const turn=turns[(angles.swivel ?? 0)-spec.minimum]
    const hinge=spec.hinge[part]?.[angles.hinge ?? 0]
    // Row i of the product is turn_row dotted with each hinge column,
    // plus turn translation when writing the homogeneous column.
    pose[part]=hinge ? turn.map(row=>row.map((_,i)=>
      row[0]*hinge[0][i]+row[1]*hinge[1][i]+row[2]*hinge[2][i]+(i===3?row[3]:0))) : turn
  }
  return pose
}

// Each color range stays attached to its rigid part in every pose.
function kitView(mesh,manifest,view,step,ears={},angles={}){
  // Inputs: normalized source mesh; Roxy viewer.json manifest; view name
  // (roxy, standing, bike, bend, hips, shoulders, plate); pose step;
  // optional ear matrices keyed by part name; optional bend/joint angles.
  // Outputs: {mesh, groups} where mesh is re-normalized after posing and
  // groups is the subset of color ranges that remain visible.
  // Side effects: none on the source mesh. Builds a new Float32Array.
  // Units: undoes normalizeMesh (xyz*radius+center) before applying 3x4
  // matrices that viewer.json stores in millimetres, then re-normalizes.
  // Group tuple: [triangleCount, rgb, partKey].
  // Manifest may be either {groups:[...], poses, ...} or a bare groups
  // array. The fallback treats the whole object as the groups list.
  const groups=manifest.groups || manifest
  const riding=view==='roxy'
  const joint=view==='hips' || view==='shoulders'
  const bend=view==='bend'
  // Fast path: assembled / bike / plate views with no ear offsets skip posing.
  // plate and assembled-with-no-ears return the source mesh unchanged.
  // bike is excluded here because it still has to hide bunny_* groups.
  if(!joint && !bend && view!=='standing' && view!=='bike' && !(riding && Object.keys(ears).length)) return {mesh,groups}
  const figure=bend || view==='standing'
  // bend starts with an empty pose map; per-part matrices come from
  // manifest.bend[angle][key] inside the group loop. Joint views copy
  // the exploded/joined table for this slider step. Standing copies
  // manifest.poses[step]. Bike and eared assembled views keep {}.
  const pose=bend ? {} : joint ? {...manifest[view][step]} : figure ? manifest.poses[step] : {}
  // Step 0 of a joint view can overlay live swivel/hinge matrices.
  if(joint && step===0 && manifest.joints?.[view])Object.assign(pose,jointPose(manifest.joints[view],angles))
  const xyz=new Float32Array(mesh.xyz.length)
  const visible=[]
  // first/end index the source packed floats for this color group.
  // out counts floats written for visible groups only, so hidden parts
  // leave a shorter buffer that normalizeMesh then recenters.
  let first=0, out=0
  for(const group of groups){
    const [count,,key]=group
    const end=first+count*9
    // Bike hides bunny_* parts. Standing/bend keep only bunny_* parts.
    // Joint views keep only keys present in the current pose map.
    // riding (assembled) keeps every group, including the motorcycle.
    if(joint ? Object.hasOwn(pose,key) : riding || key.startsWith('bunny_')===figure){
      visible.push(group)
      // Bend sliders are keyed L/R from the second underscore token.
      // bunny_L_hip -> L, bunny_R_hip -> R. Missing keys default to 0.
      const angle=angles[key.split('_')[1]] ?? 0
      // Ear matrices override pose[key] when the ear sliders are active.
      // A missing matrix copies millimetre coordinates unchanged.
      const m=bend ? manifest.bend[angle][key] : ears[key] || pose[key]
      for(let i=first;i<end;i+=3){
        // Undo the source normalization so the 3x4 matrices, stored in
        // millimetres, apply in the original STL frame.
        const x=mesh.xyz[i]*mesh.radius+mesh.center[0]
        const y=mesh.xyz[i+1]*mesh.radius+mesh.center[1]
        const z=mesh.xyz[i+2]*mesh.radius+mesh.center[2]
        if(m){
          for(let j=0;j<3;j++)xyz[out++]=m[j][0]*x+m[j][1]*y+m[j][2]*z+m[j][3]
        }else{
          xyz[out++]=x; xyz[out++]=y; xyz[out++]=z
        }
      }
    }
    first=end
  }
  // Re-normalize the posed subset so the GPU again sees a unit-scale mesh.
  // size/center on the returned mesh describe the posed millimetre box.
  return {mesh:normalizeMesh(xyz.subarray(0,out)),groups:visible}
}

function renderer(canvas) {
  // Inputs: the #model canvas.
  // Outputs: {upload, draw}. Throws if WebGL 2 is missing or shaders fail.
  // Side effects: creates a GL program, buffer and depth test on the canvas.
  // Vertex shader: yaw around Z, then pitch; orthographic clip with z*.95.
  // barycentric coords come from gl_VertexID%3 so the fragment shader can
  // draw screen-space edges without an index buffer.
  // Shader source lives in the template literals below; comments stay
  // outside those literals so the GLSL text is unchanged.
  const gl=canvas.getContext('webgl2',{antialias:true})
  if (!gl) throw Error('Enable WebGL 2 in your browser for 3D review.')
  // One program for the life of the canvas. Shaders are compiled once.
  const program=gl.createProgram()
  function shader(type,src) {
    // Compile one shader stage and attach it. Throws with the GL info log.
    const s=gl.createShader(type)
    gl.shaderSource(s,src)
    gl.compileShader(s)
    if (!gl.getShaderParameter(s,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s))
    gl.attachShader(program,s)
  }
  // Vertex stage uniforms: scale is zoom mapped into clip XY; angles is
  // (yaw, pitch) in radians. Output pos is view space for lighting.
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
  // Fragment stage: screen-space normal from dFdx/dFdy of view pos, a
  // key light plus a small +Z fill, optional edge darkening from bary.
  shader(gl.FRAGMENT_SHADER,`#version 300 es
    precision highp float;
    in vec3 pos;
    in vec3 bary;
    uniform bool edges;
    uniform vec3 pigment;
    out vec4 color;
    void main(){
      vec3 n=normalize(cross(dFdx(pos),dFdy(pos)));
      float light=.32+.63*max(0.,dot(n,normalize(vec3(-.5,.8,.65))))+.14*n.z;
      vec3 shaded=pigment*light;
      vec3 lines=smoothstep(vec3(0.),max(fwidth(bary),vec3(.00001)),bary);
      if(edges) shaded=mix(vec3(.04,.17,.16),shaded,min(lines.x,min(lines.y,lines.z)));
      color=vec4(shaded,1.);
    }`)
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program))
  gl.useProgram(program)
  // One ARRAY_BUFFER holds the packed xyz. Attribute 0 is tightly packed
  // vec3 floats. Depth test keeps nearer (smaller view Z) fragments.
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer())
  gl.enableVertexAttribArray(0)
  gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0)
  gl.enable(gl.DEPTH_TEST)
  const uniform=name=>gl.getUniformLocation(program,name)
  const scale=uniform('scale'),angles=uniform('angles'),edges=uniform('edges')
  // batches is [[triangleCount, rgb], ...] in mesh order. Kit groups
  // supply rgb; ordinary STLs get one pale-green batch.
  let batches=[]
  return {
    upload(xyz,groups){
      // Inputs: normalized xyz; optional groups [[triangleCount, rgb], ...].
      // Default pigment is a pale green used for ordinary STLs.
      // Throws if the GPU rejects the buffer or group counts do not sum
      // to the triangle count.
      gl.bufferData(gl.ARRAY_BUFFER,xyz,gl.STATIC_DRAW)
      if (gl.getError()!==gl.NO_ERROR) throw Error('Mesh too large for browser GPU')
      // groups from kitView still carry the part key as a third tuple
      // item; draw() only reads triangleCount and rgb.
      batches=groups || [[xyz.length/9,[.78,.94,.84]]]
      if(batches.reduce((sum,[n])=>sum+n,0)!==xyz.length/9) throw Error('Color groups do not match mesh')
    },
    draw(yaw,pitch,zoom,wire,clay){
      // Inputs: yaw/pitch radians, zoom factor, edge flag, clay flag.
      // Side effects: resizes the drawing buffer to client size * min(dpr,2)
      // and issues one drawArrays per color batch. Clay replaces pigment
      // with a warm grey so filament colors do not hide seams.
      // Cap devicePixelRatio at 2 to bound the drawing-buffer size.
      const d=Math.min(devicePixelRatio,2)
      const w=Math.round(canvas.clientWidth*d), h=Math.round(canvas.clientHeight*d)
      // A hidden or zero-size canvas skips the draw rather than setting
      // a 0x0 viewport, which some drivers reject.
      if (!w||!h) return
      if (canvas.width!==w || canvas.height!==h) {canvas.width=w; canvas.height=h}
      gl.viewport(0,0,w,h)
      gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT)
      // k/w and k/h keep the shorter canvas side at zoom, so a non-square
      // canvas does not stretch the orthographic view.
      const k=Math.min(w,h)*zoom
      gl.uniform2f(scale,k/w,k/h)
      gl.uniform2f(angles,yaw,pitch)
      gl.uniform1i(edges,wire)
      let first=0
      for(const [triangles,rgb] of batches){
        gl.uniform3fv(uniform('pigment'),clay ? [.88,.87,.84] : rgb)
        gl.drawArrays(gl.TRIANGLES,first,triangles*3)
        first+=triangles*3
      }
    }
  }
}

// Match the vertex shader's orthographic view, with smaller depth closer to the eye.
function camera(yaw,pitch) {
  // Inputs: yaw and pitch in radians, same convention as the vertex shader.
  // Outputs: 3x3 row-major view matrix. Row 0 is screen X, row 1 screen Y,
  // row 2 depth. Used by hitTest and the pin overlay.
  // Yaw rotates XY; pitch then mixes the yawed Y with Z. Row 2 is the
  // view-space Z that hitTest treats as depth (smaller is closer).
  const c=Math.cos(yaw),s=Math.sin(yaw),u=Math.cos(pitch),v=Math.sin(pitch)
  // Row 0: yawed X. Row 1: pitched Y. Row 2: pitched depth. Matches the
  // vertex shader's x, then pos.y / pos.z construction.
  return [[c,-s,0],[v*s,v*c,u],[u*s,u*c,-v]]
}

function hitTest(xyz,view,x,y) {
  // Inputs: normalized packed triangles; camera() matrix; pointer in the
  // same normalized screen units the shader uses (origin at view center).
  // Outputs: interpolated model-space point [x,y,z] of the nearest hit,
  // or null. Nearest means smallest view-space Z.
  // Side effects: none. Degenerate projected triangles (|det|<1e-15) skip.
  // viewer.test.js: top view hits the z=1 face of two stacked triangles;
  // a front view misses because those faces are edge-on; a far pointer
  // misses; an interior projected point round-trips within 1e-6.
  let nearest=Infinity, result=null
  const q=new Float64Array(9)
  // Linear scan of every triangle. There is no BVH; kit and preview
  // meshes are small enough for a click-time walk.
  for(let i=0;i<xyz.length;i+=9){
    // Transform the three vertices into view space. q holds 9 floats:
    // view X,Y,Z for vertex 0, then vertex 1, then vertex 2.
    for(let k=0;k<3;k++){
      const [a,b,c]=view[k]
      for(let j=0;j<9;j+=3) q[j+k]=xyz[i+j]*a+xyz[i+j+1]*b+xyz[i+j+2]*c
    }
    // Edge vectors in view XY from vertex 0 to vertex 1 (a) and vertex 2 (b).
    const ax=q[3]-q[0], ay=q[4]-q[1], bx=q[6]-q[0], by=q[7]-q[1]
    const det=ax*by-ay*bx
    if(Math.abs(det)<1e-15) continue
    const dx=x-q[0],dy=y-q[1]
    // Barycentric weights of vertex 1 (a) and vertex 2 (b). Vertex 0
    // weight is 1-a-b. Outside the triangle if any weight is negative.
    const a=(dx*by-dy*bx)/det,b=(dy*ax-dx*ay)/det
    if(a<0||b<0||a+b>1) continue
    const z=(1-a-b)*q[2]+a*q[5]+b*q[8]
    if(z<nearest){
      nearest=z
      // Interpolate the original normalized model-space coordinates, not
      // the view-space q values, so the pin stores a surface point.
      result=[0,1,2].map(k=>(1-a-b)*xyz[i+k]+a*xyz[i+3+k]+b*xyz[i+6+k])
    }
  }
  return result
}

function jointEditor(get,render){
  // Inputs: get(id) DOM lookup; render() redraw callback from initViewer.
  // Outputs: {draw, click, reset} used by the viewer pointer handlers.
  // Side effects: binds pin UI controls, downloads a .joints.json blob.
  // Pins store normalized surface points. mm() converts to STL millimetres
  // rounded to 5 decimals. Pins are design notes; joints.py does not read
  // the exported JSON.
  // Pin record: {point:[x,y,z] normalized, type, axis, turn}.
  // mode is '' (idle), 'add' (place a new pin) or 'move' (relocate selected).
  // screen caches projected CSS-pixel positions for click hit testing.
  const canvas=get('model'), overlay=get('markers'), ctx=overlay.getContext('2d')
  const list=get('pinList'),type=get('pinType'),axis=get('pinAxis'),turn=get('pinTurn')
  const hint=get('pinHint')
  let mesh, name, pins=[], selected=-1, mode='', screen=[]
  // Inverse of normalizeMesh for one pin: millimetres = n * radius + center.
  const mm=p=>p.point.map((v,k)=>+(v*mesh.radius+mesh.center[k]).toFixed(5))
  function edit(action=''){
    // Refresh placement mode, list, editor fields and the overlay.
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
      // Axis and rotation controls appear only for hinge and pivot.
      get('hingeSettings').hidden=!['hinge','pivot'].includes(p.type)
      get('pinCoords').textContent='X / Y / Z   '+mm(p).join('  /  ')+' mm'
    }
    render()
  }
  function reset(data,filename){
    // Drop pins when a new mesh is shown. data may be undefined on clear().
    mesh=data; name=filename; pins=[]; selected=-1; screen=[]
    edit()
  }
  // Toggle add mode off if it is already on; otherwise enter add mode.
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
    // JSON records millimetre surface points. Axis/turn only for hinge/pivot.
    // version 1, model filename, and 1-based ids. Ball and snap omit axis.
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
    // Inputs: pointer event, camera matrix, zoom. A click within 15 CSS px
    // of a projected pin selects it when not placing. Placement converts
    // CSS pixels to normalized screen units using min(width,height)*zoom/2.
    if(!mesh) return
    const rect=canvas.getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top
    // Idle clicks only select an existing numbered marker. Placement and
    // move require mode to be add or move.
    if(!mode){
      const i=screen.findIndex(([a,b])=>Math.hypot(x-a,y-b)<15)
      if(i>=0){selected=i;edit()}
      return
    }
    // Y is flipped: canvas Y grows downward, view Y grows upward.
    const scale=Math.min(rect.width,rect.height)*zoom/2
    const point=hitTest(mesh.xyz,view,(x-rect.width/2)/scale,(rect.height/2-y)/scale)
    if(!point){hint.textContent='Missed the mesh. Tap directly on a surface.';return}
    if(mode==='move') pins[selected].point=point
    else selected=pins.push({point,type:'ball',axis:'X',turn:'both'})-1
    edit()
  }
  function draw(view,zoom){
    // Overlay canvas matches the WebGL drawing-buffer size. Pins stay
    // visible through the mesh because this canvas sits above #model.
    // Hinge/pivot glyphs: gold +axis line, arc, and arrowheads for cw/ccw.
    // Lengths .36/zoom and .25/zoom keep the glyph a constant screen size.
    const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(devicePixelRatio,2)
    if(overlay.width!==canvas.width || overlay.height!==canvas.height){
      overlay.width=canvas.width;overlay.height=canvas.height
    }
    ctx.setTransform(d,0,0,d,0,0)
    ctx.clearRect(0,0,w,h)
    const scale=Math.min(w,h)*zoom/2
    function project(point){
      const dot=row=>row.reduce((sum,v,i)=>sum+v*point[i],0)
      // Same orthographic mapping as the shader: centre plus scale times
      // view X, and centre minus scale times view Y (canvas Y is down).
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
        // Point on a circle in the plane perpendicular to the chosen axis.
        // (k+1)%3 and (k+2)%3 are the two axes that are not the hinge axis.
        const pt=p.point.slice()
        pt[(k+1)%3]+=.25*Math.cos(t)/zoom
        pt[(k+2)%3]+=.25*Math.sin(t)/zoom
        return project(pt)
      }
      ctx.beginPath()
      // Arc from -2.4 to about +2.4 radians in 0.08 steps (61 samples).
      for(let i=0;i<=60;i++)ctx.lineTo(...ring(-2.4+i*.08))
      ctx.stroke()
      for(const sign of [-1,1]){
        // cw draws only the negative-sign arrow; ccw only the positive.
        // both draws both arrowheads. README: viewed from +axis toward pin.
        if(p.turn!=='both' && (p.turn==='cw')!==(sign===-1))continue
        const [a,b]=ring(sign*2.4),[u,v]=ring(sign*2.25)
        ctx.save();ctx.translate(a,b);ctx.rotate(Math.atan2(b-v,a-u))
        ctx.beginPath();ctx.moveTo(4,0);ctx.lineTo(-8,6);ctx.lineTo(-8,-6);ctx.fill();ctx.restore()
      }
    }
    // Numbered discs: selected pin is lime, others white, dark outline.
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
  // Inputs: none. Looks up viewer DOM ids from index.html.
  // Outputs: {load, clear} stored on window.stlViewer in the browser.
  // Side effects: pointer, wheel, keyboard, resize and toolbar handlers.
  // serial increments on every clear/load so a stale fetch cannot replace
  // a newer mesh. gpu is created lazily on the first successful load.
  // Camera state: yaw, pitch in radians; zoom is a unitless scale.
  // drag/start hold pointer events for orbit versus click discrimination.
  const get=id=>document.getElementById(id)
  const canvas=get('model'), box=get('viewport'), info=get('meshInfo'), file=get('stlFile')
  let gpu, yaw,pitch,zoom,drag,serial=0,frame=0
  const editor=jointEditor(get,render)
  // start is the pointerdown event used to measure click-versus-drag.
  let start
  function render(){
    // Coalesce redraws to one animation frame. Skip work while hidden.
    if (!frame) frame=requestAnimationFrame(()=>{
      frame=0
      // ariaPressed is the string 'true'/'false' set by the Edges and
      // Clay buttons. The GPU draw reads those flags every frame.
      if (!box.hidden) {
        gpu.draw(yaw,pitch,zoom,get('edges').ariaPressed==='true',get('clay').ariaPressed==='true')
        editor.draw(camera(yaw,pitch),zoom)
      }
    })
  }
  // Default three-quarter camera used by Reset and by the first load.
  function reset(){ yaw=-.55; pitch=.46; zoom=.94; render() }
  // Zoom is clamped to [0.1, 30] so the mesh cannot vanish or explode.
  function magnify(f){ zoom=Math.max(.1,Math.min(30,zoom*f)); render() }
  function clear(){
    // Hide pose/joint/bend/ear bars, drop pin state, bump serial, hide viewport.
    editor.reset()
    get('poseBar').hidden=true
    get('poseSlide').oninput=null
    get('jointAxes').hidden=true
    for(const input of get('jointAxes').querySelectorAll('input'))input.oninput=null
    get('bendBar').hidden=true
    for(const input of get('bendBar').querySelectorAll('input'))input.oninput=null
    get('earBar').hidden=true
    for(const input of get('earBar').querySelectorAll('input'))input.oninput=null
    for(const button of document.querySelectorAll('[data-kit]'))button.ariaPressed='false'
    serial++
    box.hidden=true
    info.textContent='View a file here without uploading it.'
  }
  async function load(input,label,view){
    // Inputs: File/Blob or URL string; optional kit label; optional kit view.
    // Side effects: fetch STL (and /roxy/viewer.json when label is set),
    // reject files over 128 MiB, upload to the GPU, wire pose sliders.
    // A later load/clear with a newer serial aborts this one after await.
    // Dimensions in meshInfo are the posed bounding-box size in millimetres.
    clear()
    const current=serial
    info.textContent='Loading mesh…'
    try {
      let blob=input
      // Kit buttons pass a /roxy/*.stl URL. Open local STL and job review
      // pass a File or Blob, which already has arrayBuffer().
      if(typeof input==='string'){
        const response=await fetch(input)
        if(!response.ok) throw Error('STL could not be fetched')
        blob=await response.blob()
      }
      if(blob.size>128*1024*1024) throw Error('Preview limit is 128 MiB. Open this file in Orca.')
      const manifest=label ? await fetch('/roxy/viewer.json').then(r=>r.json()) : null
      const buffer=await blob.arrayBuffer()
      // A newer load() or clear() bumped serial while this fetch ran.
      if(serial!==current) return
      const source=readSTL(buffer)
      gpu ??= renderer(canvas)
      // ears maps part key -> 3x4 matrix. angles holds swivel/hinge or L/R
      // bend degrees, depending on the active kit view.
      const ears={}, angles={}
      const display=step=>{
        const {mesh,groups}=manifest ? kitView(source,manifest,view,step,ears,angles) : {mesh:source}
        const {xyz,size}=mesh
        gpu.upload(xyz,groups)
        editor.reset(mesh,blob.name||'preview.stl')
        info.textContent=(label||blob.name||'Generated STL')+' · '+size.map(x=>+x.toFixed(2)).join(' × ')+' mm · '+(xyz.length/9).toLocaleString()+' triangles'
        render()
      }
      const slider=get('poseSlide')
      const joint=view==='hips' || view==='shoulders'
      if(view==='standing' || joint){
        get('poseStart').textContent=joint?'Joined':'Seated'
        get('poseEnd').textContent=joint?'Exploded':'Standing'
        slider.setAttribute('aria-label',joint?'Separate joint components':'Rider pose from seated to standing')
        slider.max=(joint ? manifest[view] : manifest.poses).length-1
        // Start at the last step: standing pose, or fully exploded joint.
        slider.value=slider.max
        const spec=manifest.joints?.[view]
        const axes=get('jointAxes').querySelectorAll('input')
        function resetAxes(){
          for(const input of axes){
            angles[input.dataset.axis]=0
            input.value=0
            input.nextElementSibling.textContent='0°'
          }
        }
        if(spec){
          get('jointAxes').hidden=false
          for(const input of axes){
            const axis=input.dataset.axis
            // Swivel range starts at spec.minimum; hinge starts at 0.
            // max is min + matrixCount - 1, so each integer is one matrix.
            input.min=axis==='swivel'?spec.minimum:0
            input.max=Number(input.min)+Object.values(spec[axis])[0].length-1
            input.oninput=()=>{
              slider.value=0
              angles[axis]=+input.value
              input.nextElementSibling.textContent=input.value+'°'
              display(0)
            }
          }
          resetAxes()
        }
        slider.oninput=()=>{
          // Leaving step 0 drops live swivel/hinge angles so exploded
          // steps use the stored tables rather than the joint overlay.
          if(spec && +slider.value)resetAxes()
          display(+slider.value)
        }
        get('poseBar').hidden=false
      }
      if(view==='bend'){
        get('bendBar').hidden=false
        for(const input of get('bendBar').querySelectorAll('input')){
          const side=input.dataset.side
          input.max=manifest.bend.length-1
          input.value=input.max
          angles[side]=+input.value
          input.nextElementSibling.textContent=input.value+'°'
          input.oninput=()=>{
            angles[side]=+input.value
            input.nextElementSibling.textContent=input.value+'°'
            display(0)
          }
        }
      }
      if(manifest?.ears && (view==='roxy' || view==='standing')){
        get('earBar').hidden=false
        for(const input of get('earBar').querySelectorAll('input')){
          const key=input.dataset.ear
          const degrees=input.nextElementSibling
          input.value=0
          degrees.textContent='0°'
          input.oninput=()=>{
            const angle=Number(input.value)
            degrees.textContent=angle+'°'
            // Ear matrices are stored from min (-15) upward, so index is
            // angle - min. Units on the slider are degrees.
            ears[key]=manifest.ears[key][angle-Number(input.min)]
            display(+slider.value)
          }
        }
      }
      display(+slider.value)
      box.hidden=false
      reset()
      // Kit views override the default three-quarter camera after reset().
      // plate looks straight down. bend, joint and standing use a lower
      // pitch. Any other labelled kit view only lowers pitch and zooms in.
      if(view==='plate'){ yaw=0; pitch=Math.PI/2; zoom=1.25 }
      else if(view==='bend'){ yaw=-.45; pitch=.18; zoom=1.14 }
      else if(joint){ yaw=-1.18; pitch=.32; zoom=1.12 }
      else if(view==='standing'){ yaw=-1.05; pitch=.1; zoom=1.1 }
      else if(label){ pitch=.16; zoom=1.2 }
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
  for (const mode of ['edges','clay']){
    get(mode).onclick=function(){this.ariaPressed=this.ariaPressed==='true'?'false':'true';render()}
  }
  get('expand').hidden=!document.fullscreenEnabled
  get('expand').onclick=()=>document.fullscreenElement?document.exitFullscreen():box.requestFullscreen()
  document.onfullscreenchange=()=>get('expand').textContent=document.fullscreenElement?'Exit':'Full screen'
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);start=drag=e}
  // Pointer capture keeps move/up events even if the cursor leaves the canvas.
  canvas.onpointerup=e=>{
    // Movement under 5 CSS px counts as a click for pin place/select.
    if(start?.pointerId===e.pointerId && Math.hypot(e.clientX-start.clientX,e.clientY-start.clientY)<5)
      editor.click(e,camera(yaw,pitch),zoom)
    start=drag=null
  }
  canvas.onlostpointercapture=()=>{drag=null}
  canvas.onpointermove=e=>{
    if(drag?.pointerId!==e.pointerId) return
    if(start && Math.hypot(e.clientX-start.clientX,e.clientY-start.clientY)<5) return
    start=null
    // 0.01 radian per CSS pixel. Horizontal drag changes yaw; vertical
    // drag changes pitch. The 5 px dead zone keeps a tap from orbiting.
    yaw-=(e.clientX-drag.clientX)*.01
    pitch+=(e.clientY-drag.clientY)*.01
    drag=e
    render()
  }
  canvas.onwheel=e=>{e.preventDefault();magnify(Math.exp(-e.deltaY*.0015))}
  // Canvas is tabindex 0 so arrow keys and +/- work after a click.
  canvas.onkeydown=e=>{
    switch(e.key){
      // 0.15 radian steps, about 8.6 degrees per key press.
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
  // Layout changes (fullscreen, window resize) redraw at the new client size.
  new ResizeObserver(render).observe(canvas)
  return {load,clear}
}
// Browser: construct the viewer and publish load/clear on window.stlViewer.
// Node: viewer.test.js and sheet.test.js require this file and receive
// readSTL with camera, hitTest and kitView attached as properties.
if(typeof window!=='undefined') window.stlViewer=initViewer()
else module.exports=Object.assign(readSTL,{camera,hitTest,kitView})
