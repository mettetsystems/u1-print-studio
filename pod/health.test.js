const assert = require('node:assert/strict')
const {services, create} = require('./health.js')
const fixtures = {
  model: {selected: {model:'chat'}},
  checked: {mcp:123},
  mcp: [{name:'freecad',ok:true,available:false,tools:['freecad_status']},
        {name:'blender',ok:false,error:'Timed out'}],
  pipeline: {service:true,route:{ready:true,reason:'GPU ready'}},
  image: {service:true,model:'demo/model',last_error:'Flux failed'},
  gpu: {service:false,error:'Coordinator down'}
}
const rows=services(fixtures,false)
assert.match(rows.find(r=>r.name==='Image service').text,/demo\/model · Flux failed/)
assert.equal(rows.find(r=>r.name==='Image service').state,'Error')
assert.equal(rows.find(r=>r.name==='GPU coordinator').text,'Coordinator down')
assert.equal(rows.find(r=>r.name==='MCP · freecad').state,'Limited')
assert.equal(rows.find(r=>r.name==='MCP · blender').checked,123000)
assert.equal(services({model:'model',endpoint:'localhost'},true)[0].state,'Configured')
const sample = {load_seconds:0.12,generation_seconds:2.3,peak_vram_mib:8120}
const draft = services({...fixtures,image:{service:true,profile:'balanced',metrics:sample}},false)
assert.match(draft.find(r=>r.name==='Last draft').text,/balanced · Load 0.12s · Generate 2.3s · 8120 MiB peak VRAM/)
const nodes={}
function node(){return {dataset:{},append(){},replaceChildren(){},setAttribute(){},querySelector(id){return nodes[id] ??= node()}}}
global.document={addEventListener(){},createElement:node}
let tick
global.setInterval=fn=>{tick=fn}
const root=node()
const panel=create(root,()=>{})
panel.snapshot(fixtures,false,5000)
assert.equal(root.dataset.level,'error')
assert.match(nodes['.healthAlerts'].textContent,/Coordinator down/)
panel.snapshot({model:'chat',endpoint:'localhost',servers:[{name:'freecad',ok:true}]},true,30000)
panel.update('Progress poll','Error','HTTP 503',2000)
assert.equal(root.dataset.level,'error')
assert.match(nodes['.healthTime'].textContent,/Progress retry/)
panel.update('Progress poll','Ready','Reconstructing',1000)
assert.equal(root.dataset.level,'ok')
assert.equal(nodes['.healthAlerts'].textContent,'')
const now = Date.now
Date.now = () => now() + 10000
tick()
assert.equal(root.dataset.level,'warning')
assert.match(nodes['.healthAlerts'].textContent,/stale/)
Date.now = now
panel.update('Project job','Error','bad mesh')
panel.update('Progress poll','Ready','Job failed',5000)
assert.match(nodes['.healthAlerts'].textContent,/bad mesh/)
console.log('Status, outage and recovery checks passed')
