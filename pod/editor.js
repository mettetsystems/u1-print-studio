// Preview transforms stay in assembly millimetres until the WebGL draw call.
const editorMath = (() => {
  const add = (a,b)=>a.map((v,i)=>v+b[i])
  const sub = (a,b)=>a.map((v,i)=>v-b[i])
  const mul = (a,k)=>a.map(v=>v*k)
  const dot = (a,b)=>a.reduce((v,x,i)=>v+x*b[i],0)
  const unit = i=>[0,1,2].map(j=>Number(i===j))
  const mv = (m,v)=>m.map(row=>dot(row,v))
  const transpose = m=>m.map((_,i)=>m.map(row=>row[i]))
  const mm = (a,b)=>a.map(row=>mv(transpose(b),row))
  function rotate(axis,degrees) {
    const [x,y,z]=axis, t=degrees*Math.PI/180, c=Math.cos(t), s=Math.sin(t)
    const skew=[[0,-z,y],[z,0,-x],[-y,x,0]]
    return axis.map((v,i)=>axis.map((w,j)=>c*Number(i===j)+(1-c)*v*w+s*skew[i][j]))
  }
  const euler = angles=>angles.reduce((r,a,i)=>mm(rotate(unit(i),a),r),[0,1,2].map(unit))
  function transform(r,pivot,move,scale) {
    const linear=r.map(row=>row.map((v,j)=>v*scale[j]))
    const normal=r.map(row=>row.map((v,j)=>v/scale[j]))
    return {linear,normal,shift:sub(add(pivot,move),mv(linear,pivot))}
  }
  function mirror(t,i,offset) {
    const f=[0,1,2].map(j=>mul(unit(j),i===j?-1:1))
    const b=mul(unit(i),2*offset)
    const reflect=p=>add(mv(f,p),b)
    if(t.plane) return {plane:{n:mv(f,t.plane.n),p:reflect(t.plane.p)}}
    return {linear:mm(mm(f,t.linear),f),normal:mm(mm(f,t.normal),f),shift:reflect(add(mv(t.linear,b),t.shift))}
  }
  return {add,sub,mul,dot,unit,mv,rotate,euler,transform,mirror}
})()

function initModelEditor(viewer,joints) {
  const {add,sub,mul,dot,unit,mv,rotate,euler,transform,mirror}=editorMath
  const $=id=>document.getElementById(id)
  const panel=$('studioEdit'),canvas=$('modelView'),target=$('edTarget'),mode=$('edMode')
  const status=$('edStatus'), axes=['X','Y','Z'], colors=['#ff7973','#b3ed66','#62caff']
  const zero=[0,0,0],one=[1,1,1]
  let plan,parts=[],selected,body,entry,drag,handles=[],effects=new Map(),busy=false,session=0
  const key=p=>p.joint_id ? p.joint_id+'/'+p.side : p.object_id
  const active=p=>key(p)===key(selected)
  const value=id=>Number($(id).value)
  const values=id=>axes.map(x=>value(id+x))
  const number=(id,label,v,step=.1)=>'<label>'+label+' <input id="'+id+'" type="number" step="'+step+'" value="'+Number(v.toFixed(4))+'"></label>'
  const triple=(id,v)=>axes.map((x,i)=>number(id+x,x,v[i])).join('')
  const axisSelect=id=>'<select id="'+id+'" aria-label="Axis"><option>X</option><option>Y</option><option selected>Z</option></select>'
  const partners=()=>plan.objects.filter(o=>o.file && !o.separate && o.id!==body?.id)
  function choose(p) {
    if (!p || !parts.includes(p)) return
    selected=p
    target.value=key(p)
    body=plan.objects.find(o=>o.id===p.object_id)
    entry=plan.joints.find(e=>e.id===p.joint_id)
    for(const option of mode.options) {
      option.disabled=(['plane','frame'].includes(option.value) && !body) ||
        (option.value==='pose' && (!entry?.child || !p.motion_axis))
    }
    if(!mode.selectedOptions[0] || mode.selectedOptions[0].disabled) mode.value='move'
    $('edSplit').hidden=!body
    $('edSplit').onclick=()=>send({op:'split',object:body.name})
    $('edPartner').hidden=!body
    $('edPartner').replaceChildren(new Option('Choose partner',''),...partners().map(o=>new Option(o.name,o.id)))
    $('edPartner').value=body?.partner || ''
    if(body?.partner && $('edPartner').value) {
      const peer=partners().find(o=>o.id===body.partner)
      const diff=sub(peer.center,body.center).map(Math.abs)
      $('edReflect').selectedIndex=diff.indexOf(Math.max(...diff))
    }
    $('edMirror').checked=false
    $('edMirror').disabled=!!entry && !entry.mirror?.length
    const other=partners().find(o=>o.id===$('edPartner').value)
    const pairedAnchor=entry?.mirror?.[0]?.contact_mm
    const c=other?mul(add(other.center,body.center),.5):
      pairedAnchor?mul(add(pairedAnchor,entry.contact_mm),.5):viewer.mesh().center
    $('edOffset').value=c[$('edReflect').selectedIndex]
    reset()
  }
  function reset() {
    drag=null
    const tool=mode.value
    const pivot=selected.anchor || selected.center
    $('edPivot').innerHTML='Pivot mm '+triple('pivot',pivot)
    $('edMore').hidden=['pose','frame'].includes(tool)
    $('edApply').hidden=tool==='pose'
    $('edApply').textContent=tool==='frame'?'Export prototype':tool==='plane'?'Cut part':'Apply'
    let v='',options=''
    if(tool==='frame') {
      v='<label>Build <select id="edPreset"></select></label><label><input type="checkbox" id="edArmored"> Reinforced armor</label>' +number('edHeight','Figure mm',177.8)
      options='Frame center mm '+triple('origin',pivot)
    } else if(tool==='pose') {
      v=number('edAngle','Bend °',0,1)+'<input aria-label="Pose angle" id="edBend" type="range" min="-120" max="120" value="0">'
    } else if(tool==='plane') {
      v='Normal '+axisSelect('edNormal')+number('edDistance','Offset mm',0)
      options='Tilt ° '+triple('val',zero)+'<select id="edJoin" aria-label="Cut connector"><option value="">No connector</option><option value="peg">Peg</option><option value="ball">Ball</option><option value="hinge">Hinge</option></select>'
    } else if(tool==='scale' && entry) {
      v=number('edSize','Size mm',selected.size_mm)
    } else {
      v=({move:'Move mm ',rotate:'Rotate ° ',scale:'Scale × '})[tool]+triple('val',tool==='scale'?one:zero)
      if(tool==='scale') options='<label><input type="checkbox" id="edUniform" checked> Uniform</label>'
    }
    if(entry?.child && tool==='move') options='<label>Parent <select id="edParent"></select></label>'
    $('edValues').innerHTML=v
    $('edSettings').innerHTML=options
    if(tool==='frame') for(const name of Object.keys(joints.frameProfiles())) $('edPreset').add(new Option(name,name))
    if($('edParent')) for(const o of partners()) if(o.name!==entry.child) $('edParent').add(new Option(o.name,o.id,false,o.name===entry.object))
    status.textContent=entry?.review || (tool==='frame'?'Select a closed, upright torso. Align the center to the abdomen.':tool==='pose'?'Temporary pose only. Check collisions with Build all joints.':'Drag a colored handle or type values. Shift snaps. Esc resets.')
    preview(false)
  }
  function command() {
    const tool=mode.value,pivot=values('pivot')
    const spec={id:body?.id || entry.id,side:selected.side,op:entry?'joint_transform':'transform',pivot}
    if(tool==='move') {spec.move=values('val');spec.parent_id=$('edParent')?.value}
    if(tool==='rotate') spec.degrees=values('val')
    if(tool==='scale') {
      if(entry) spec.size_mm=value('edSize')
      else spec.scale=values('val')
    }
    if(tool==='plane') {
      spec.op='plane'
      spec.normal=mv(euler(values('val')),unit($('edNormal').selectedIndex))
      spec.point=add(pivot,mul(spec.normal,value('edDistance')))
      spec.connector=$('edJoin').value
    }
    if(tool==='frame') return {op:'frame',id:body.id,preset:$('edPreset').value,armored:$('edArmored').checked,height:value('edHeight'),origin:values('origin')}
    if($('edMirror').checked && tool!=='pose') {
      spec.mirror=true
      spec.partner=$('edPartner').value
      spec.mirror_normal=unit($('edReflect').selectedIndex)
      spec.mirror_point=mul(spec.mirror_normal,value('edOffset'))
    }
    return spec
  }
  function preview(pending=true) {
    const s=command(),tool=mode.value
    controller.pending=pending
    controller.transparent=$('edView').selectedIndex===2
    effects.clear()
    let t=transform(euler(s.degrees||zero),s.pivot||zero,s.move||zero,
      s.scale || (s.size_mm ? mul(one,s.size_mm/selected.size_mm) : one))
    if(tool==='plane') t={plane:{n:s.normal,p:s.point}}
    const chain=new Set()
    if(tool==='pose') {
      chain.add(entry.child)
      for(let i=0;i<plan.objects.length;i++) for(const e of plan.joints) if(e.child && chain.has(e.object)) chain.add(e.child)
      t=transform(rotate(selected.motion_axis,value('edAngle')),selected.motion_pivot,zero,one)
    }
    const peer=plan.objects.find(o=>o.id===s.partner)
    for(const p of parts) {
      const j=plan.joints.find(e=>e.id===p.joint_id)
      const follows=o=>o && j && [j.object,j.child].includes(o.name)
      if(tool==='pose') {
        if(chain.has(p.name) || chain.has(j?.object) || (active(p) && p.child_piece)) effects.set(p,t)
      } else if(active(p)) effects.set(p,t)
      else if(s.mirror && (entry ? p.joint_id===entry.id : p.object_id===s.partner)) effects.set(p,mirror(t,$('edReflect').selectedIndex,value('edOffset')))
      else if(body && tool!=='plane' && (follows(body) || follows(peer))) {
        const other=!follows(body)
        const a=other?mirror(t,$('edReflect').selectedIndex,value('edOffset')):t
        const r=other?mirror(transform(euler(s.degrees||zero),zero,zero,one),$('edReflect').selectedIndex,0).linear:euler(s.degrees||zero)
        effects.set(p,transform(r,p.anchor,sub(add(mv(a.linear,p.anchor),a.shift),p.anchor),one))
      }
    }
    viewer.redraw()
  }
  function overlay(ctx,project) {
    handles=[]
    const s=command(),tool=mode.value
    const origin=tool==='pose'?selected.motion_pivot:s.origin||s.point||add(s.pivot,s.move||zero)
    const [x,y]=project(origin)
    if(tool==='frame') {
      const k=value('edHeight')/177.8
      const [hip,waist,chest,d]=joints.frameProfiles()[s.preset][s.armored?'armored':'standard']
      ctx.strokeStyle='#b3ed66';ctx.lineWidth=1.5
      for(const [w,lo,hi] of [[hip,-24,-8],[waist,-8,4],[chest,12,24]]) {
        const corners=[[-1,-1],[-1,1],[1,1],[1,-1]]
        const point=([a,b],z)=>project(add(origin,mul([a*w,b*d,z],k)))
        ctx.beginPath()
        for(const z of [lo,hi]) {
          for(const c of corners) ctx.lineTo(...point(c,z).slice(0,2))
          ctx.closePath()
          ctx.moveTo(...point(corners[0],hi).slice(0,2))
        }
        for(const c of corners) {
          ctx.moveTo(...point(c,lo).slice(0,2))
          ctx.lineTo(...point(c,hi).slice(0,2))
        }
        ctx.stroke()
      }
    }
    if(tool==='plane') {
      const r=euler(values('val')),i=$('edNormal').selectedIndex
      const u=mv(r,unit((i+1)%3)),v=mv(r,unit((i+2)%3)),d=Math.max(...selected.size)*.72
      ctx.beginPath()
      for(const [a,b] of [[1,1],[1,-1],[-1,-1],[-1,1]]) {
        const p=project(add(origin,add(mul(u,d*a),mul(v,d*b))))
        ctx.lineTo(p[0],p[1])
      }
      ctx.closePath();ctx.fillStyle='#62caff42';ctx.fill();ctx.strokeStyle='#99dfff';ctx.stroke()
    }
    for(let i=0;i<3;i++) {
      const p=project(add(origin,unit(i)))
      const dx=p[0]-x,dy=p[1]-y,len=Math.hypot(dx,dy)
      if(tool==='rotate') {
        ctx.beginPath()
        const radius=44+i*10
        ctx.arc(x,y,radius,0,2*Math.PI)
        ctx.strokeStyle=colors[i];ctx.lineWidth=2;ctx.stroke()
        handles.push({x,y,radius,i,dx:1,dy:0,len:1})
        ctx.fillStyle=colors[i];ctx.fillText(axes[i],x+radius-3,y-10-i*9)
      } else if(len>.001 && tool!=='pose') {
        const u=dx/len,v=dy/len
        const a=x+u*66,b=y+v*66
        ctx.strokeStyle=ctx.fillStyle=colors[i];ctx.lineWidth=3
        ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(a,b);ctx.stroke()
        ctx.fillRect(a-5,b-5,10,10);ctx.fillText(axes[i],a+6,b-6)
        handles.push({x:a,y:b,i,dx:u,dy:v,len})
      }
    }
    ctx.fillStyle='white';ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fill()
  }
  function field(i) {
    if(mode.value==='frame') return 'origin'+axes[i]
    if(mode.value==='plane') return 'pivot'+axes[i]
    if(mode.value==='scale' && entry) return 'edSize'
    return 'val'+axes[i]
  }
  const controller={
    effect:p=>({...effects.get(p),active:active(p),opacity:controller.ghost(p) ? .22 : 1}),
    visible:p=>$('edView').selectedIndex!==1 || active(p) || effects.has(p),
    ghost:p=>controller.transparent && !active(p) && !effects.has(p),
    overlay,pick:p=>choose(p),
    start(e) {
      const h=handles.find(h=>Math.abs(Math.hypot(e.offsetX-h.x,e.offsetY-h.y)-(h.radius||0))<(h.radius?5:13))
      if(!h || busy) return false
      drag={...h,px:e.offsetX,py:e.offsetY,start:value(field(h.i))}
      return true
    },
    move(e) {
      if(!drag) return
      const {i,px,py,dx,dy,len,radius,x,y,start}=drag
      const amount=(e.offsetX-px)*dx+(e.offsetY-py)*dy
      let delta=radius?(Math.atan2(e.offsetY-y,e.offsetX-x)-Math.atan2(py-y,px-x))*180/Math.PI:
        mode.value==='scale' ? amount*(entry ? .1:.01):amount/len
      const step=radius?15:mode.value==='scale' && body ? .1:1
      if(e.shiftKey || $('edSnap').checked) delta=Math.round(delta/step)*step
      const input=$(field(i))
      input.value=(start+delta).toFixed(3)
      input.dispatchEvent(new Event('input',{bubbles:true}))
    },
    stop(){drag=null}
  }
  async function send(spec) {
    if(busy) return
    if(plan?.preview!==joints.draft()?.preview) {
      status.textContent='Draft changed. Reopen the latest preview before editing.'
      return
    }
    const ticket=session
    busy=true; status.textContent='Checking geometry…'
    try {
      const next=await joints.edit({...spec,revision:plan.revision})
      if(spec.op==='frame' && ticket===session) {
        status.textContent=next.frame_prototype.summary+' '
        for(const file of next.frame_prototype.files) {
          const link=document.createElement('a')
          link.href='/download/'+file.split('/').map(encodeURIComponent).join('/')
          link.textContent=file.split('/').pop()
          status.append(link)
        }
      } else if(!panel.hidden && next.preview===joints.draft()?.preview) panel.open=true
    } catch(error) {if(ticket===session) status.textContent=error.message}
    finally {busy=false}
  }
  function leave() {
    viewer.edit(null)
    $('explode').disabled=false
    $('pinMode').disabled=false
    viewer.setExplode(value('explode'))
    drag=null
  }
  panel.ontoggle=()=>{
    if(!panel.open) {leave();return}
    if(!plan || panel.hidden) return
    if(!parts.length) {
      if(!busy) send({op:'reopen'})
      return
    }
    if ($('pinMode').classList.contains('on')) $('pinMode').click()
    $('explode').disabled=true
    $('pinMode').disabled=true
    viewer.setExplode(0)
    viewer.edit(controller)
    choose(parts.find(p=>key(p)===target.value)||parts[0])
  }
  panel.oninput=e=>{
    if(e.target===mode || e.target===target || !selected) return
    if(e.target===$('edUniform') && e.target.checked) {
      $('valY').value=$('valZ').value=$('valX').value
    }
    if(e.target===$('edBend')) $('edAngle').value=e.target.value
    if($('edUniform')?.checked && e.target.id.startsWith('val')) for(const x of axes) $('val'+x).value=e.target.value
    if(e.target===$('edReflect') || e.target===$('edPartner')) {
      const other=partners().find(o=>o.id===$('edPartner').value)
      const center=other && body?mul(add(other.center,body.center),.5):viewer.mesh().center
      $('edOffset').value=center[$('edReflect').selectedIndex]
    }
    preview(controller.pending || !['edView','edSnap'].includes(e.target.id))
  }
  mode.onchange=reset
  target.onchange=()=>choose(parts.find(p=>key(p)===target.value))
  $('edApply').onclick=()=>{
    if(!selected) return
    if(mode.value==='scale' && entry && (value('edSize')<3 || value('edSize')>60)) {
      status.textContent='Choose a joint size from 3 to 60 mm.';return
    }
    if([...panel.querySelectorAll('input[type=number]')].some(el=>!Number.isFinite(el.valueAsNumber))) {
      status.textContent='Enter finite numbers in all fields.';return
    }
    send(command())
  }
  $('edReset').onclick=reset
  $('edUndo').onclick=()=>send({op:'undo'})
  $('edRedo').onclick=()=>send({op:'redo'})
  document.addEventListener('keydown',e=>{
    if(!panel.open || panel.hidden || !selected || e.ctrlKey || e.metaKey || e.altKey || e.target.matches('input,textarea,select,[contenteditable]')) return
    if(e.key==='Escape') reset()
    const tool={g:'move',r:'rotate',s:'scale'}[e.key.toLowerCase()]
    if(tool) {mode.value=tool;reset()}
  })
  return {
    close(){session++;panel.open=false;panel.hidden=true;selected=null;plan=null;viewer.edit(null)},
    loaded(file) {
      plan=joints.draft()
      panel.hidden=!viewer.webgl || plan?.mode!=='parts' || plan.preview!==file
      if(panel.hidden) return
      const old=target.value
      parts=(viewer.mesh().parts||[]).filter(p=>p.object_id || p.joint_id && plan.joints.some(e=>e.id===p.joint_id && e.kind==='joint'))
      const options=new Map(parts.map(p=>[key(p),p]))
      target.replaceChildren(...Array.from(options,([id,p])=>new Option(p.joint_id?plan.joints.find(e=>e.id===p.joint_id).name+' · '+(p.side+1):p.name,id)))
      if(options.has(old)) target.value=old
      $('edUndo').disabled=!plan.undo?.length
      $('edRedo').disabled=!plan.redo?.length
    }
  }
}
if(typeof module!=='undefined') module.exports=editorMath
