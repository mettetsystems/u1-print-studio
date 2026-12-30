'use strict'
// Joint catalog and articulation draft panel for Agentic CAD.
;(function () {
  const $ = id => document.getElementById(id)
  const esc = v => String(v == null ? '' : v).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]))
  let catalog = null, byId = {}, plan = null, chosen = '', group = '', loadedFor = null, shownKey = '', busy = false, host = null

  const cap = s => s.charAt(0).toUpperCase() + s.slice(1)
  const dirOptions = (value, blank) => (blank ? `<option value="">${blank}</option>` : '') +
    catalog.directions.map(d => `<option value="${d}"${d === value ? ' selected' : ''}>${cap(d)}</option>`).join('')
  const vertOptions = value => `<option value="">Flat</option>` +
    catalog.verticals.map(v => `<option value="${v.value}"${v.value === value ? ' selected' : ''}>${v.value}° ${v.value === 90 ? 'up' : 'down'}</option>`).join('')
  function jointOptions(value) {
    const groups = [...new Set(catalog.joints.map(j => j.group))]
    return groups.map(g => `<optgroup label="${g}">` + catalog.joints.filter(j => j.group === g)
      .map(j => `<option value="${j.id}"${j.id === value ? ' selected' : ''}>${esc(j.name)}</option>`).join('') + '</optgroup>').join('')
  }
  let pinning = false, viewed = ''
  const say = text => { $('jointOut').textContent = text || ''; $('pinOut').textContent = text || '' }

  // ---- Pin and note, applied in one pass
  let lastShown = '', queue = [], current = -1, explodeAmount = 0.6, autoTried = ''
  const sceneFor = file => plan && catalog && host.allowed() && file && file === plan.preview && (plan.scene || []).length > 1
    ? {parts: plan.scene.map(p => ({...p, paired: Boolean((plan.objects.find(o => o.name === p.name) || {}).paired)})), colors: catalog.groups, amount: explodeAmount} : null
  function renderExplode() {
    const on = Boolean(sceneFor(viewed))
    $('explodeBar').hidden = !on
    if (!on) return
    const groups = [...new Set(plan.scene.map(p => p.group))]
    $('explodeLegend').innerHTML = groups.map(g => `<span><i style="background:${catalog.groups[g] || '#b8db73'}"></i>${esc(g)}</span>`).join('')
  }
  function frameFor(file) {
    if (!plan || !file) return null
    const known = (plan.frames || {})[file]
    if (known) return known
    const o = plan.objects.find(o => o.file === file)
    if (o) return {object: o.name, shift: [0, 0, 0]}
    return file === plan.preview ? {object: '', shift: [0, 0, 0]} : null
  }
  function visiblePins() {
    const frame = frameFor(viewed)
    if (!frame) return []
    return plan.joints.filter(e => e.pin_mm && (frame.object ? e.object === frame.object
      : !(plan.objects.find(o => o.name === e.object) || {}).separate))
      .map(e => ({...e, point: e.pin_mm.map((v, i) => v + frame.shift[i])}))
  }
  const heading = (c, v) => v ? String(v) : (c || '')
  const splitHeading = h => h === '90' || h === '180' ? {cardinal: '', vertical: Number(h)} : {cardinal: h, vertical: null}
  const headingText = e => e.vertical ? (e.vertical === 90 ? '90° up' : '180° down') : cap(e.cardinal)
  const pinNumber = e => e.name.replace('pin ', '')
  function namedJoint(text) {
    const t = ' ' + text.toLowerCase().replace(/[_/-]+/g, ' ') + ' '
    let best = null
    for (const j of catalog.joints) for (const a of [j.name, ...j.aliases]) {
      const k = a.toLowerCase().replace(/[_/-]+/g, ' ')
      if (new RegExp(`\\b${k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(e?s)?\\b`).test(t) && (!best || k.length > best.k)) best = {id: j.id, k: k.length}
    }
    return best ? best.id : ''
  }
  // What a queued pin will become: a joint when one is chosen or named, otherwise a plain note.
  function resolve(q) {
    const joint = q.joint || namedJoint(q.note) || 'note'
    let h = splitHeading(q.heading)
    if (!q.heading) {
      const note = q.note.toLowerCase()
      const v = note.match(/\b(90|180)\s*(°|deg)/)
      const c = note.match(/\b(north[\s-]?east|north[\s-]?west|south[\s-]?east|south[\s-]?west|north|south|east|west)/)
      const w = q.where || {}
      h = v ? splitHeading(v[1]) : c ? splitHeading(c[1].replace(/[\s-]/, ''))
        : w.vertical || !w.cardinal ? {cardinal: '', vertical: w.vertical || 90} : {cardinal: w.cardinal, vertical: null}
    }
    return {joint, ...h}
  }
  const ready = q => q.joint && q.joint !== 'note' || q.note.trim()
  function paintPins() {
    if (!host) return
    if (!host.allowed()) { host.pins([]); return }
    const edited = new Set(queue.map(q => q.id).filter(Boolean))
    const list = visiblePins().filter(e => !edited.has(e.id)).map(e => ({point: e.point, object: e.object, cardinal: e.cardinal, vertical: e.vertical, label: pinNumber(e), note: e.kind === 'note'}))
    queue.forEach((q, i) => {
      if (q.file !== viewed) return
      const r = resolve(q)
      list.push({point: q.point, object: q.object, cardinal: r.cardinal, vertical: r.vertical, label: String.fromCharCode(65 + i % 26), note: r.joint === 'note', queued: true, active: i === current})
    })
    host.pins(list)
  }
  function readForm() {
    const q = queue[current]; if (!q) return
    Object.assign(q, {joint: $('pinJoint').value, heading: $('pinHeading').value, size: $('pinSize').value, note: $('pinNote').value})
  }
  function fillForm() {
    const q = queue[current] || {}
    $('pinJoint').value = q.joint || ''; $('pinHeading').value = q.heading || ''
    $('pinSize').value = q.size || ''; $('pinNote').value = q.note || ''
  }
  function describe(q) {
    const r = resolve(q)
    const what = r.joint === 'note' ? (q.note.trim() ? 'Note' : '<em>Choose a joint or write a note</em>') : `${esc(byId[r.joint].name)} · ${headingText(r)}`
    return `${what}${q.object ? ' · ' + esc(q.object) : ''}${q.note.trim() ? '<br><i>' + esc(q.note) + '</i>' : ''}`
  }
  function renderQueue() {
    $('pinQueue').innerHTML = queue.map((q, i) => `<div class="pinItem queued${i === current ? ' on' : ''}" data-q="${i}"><b>${String.fromCharCode(65 + i % 26)}</b><span>${describe(q)}</span><button type="button" data-drop aria-label="Discard pin">×</button></div>`).join('')
    $('pinApply').disabled = busy || !queue.length
    $('pinApply').textContent = queue.length ? `Apply ${queue.length} pin${queue.length > 1 ? 's' : ''}` : 'Apply pins'
    $('pinClear').disabled = busy || !queue.length
    paintPins()
  }
  function renderPins() {
    if (!catalog) return
    renderExplode()
    $('pinMode').hidden = !host.allowed()
    if ($('pinMode').hidden) pinning = false
    $('pinMode').classList.toggle('on', pinning)
    $('pinMode').textContent = pinning ? 'Done pinning' : 'Pin and note'
    $('pinBox').hidden = !pinning
    $('pinForm').hidden = current < 0
    $('modelView').classList.toggle('pinning', pinning)
    const pins = visiblePins()
    const q = queue[current]
    $('pinHint').textContent = q ? `Pin ${String.fromCharCode(65 + current % 26)}${q.object ? ' on ' + q.object : ''}. Fill it in, then click the model to add another.`
      : 'Click the model to drop pins. Add as many as you like, then apply them all at once.'
    $('pinBuild').disabled = !pins.some(e => e.kind === 'joint') || busy
    const edited = new Set(queue.map(q => q.id).filter(Boolean))
    $('pinList').innerHTML = pins.filter(e => !edited.has(e.id)).map(e => `<div class="pinItem${e.kind === 'note' ? ' note' : ''}" data-id="${e.id}"><b>${esc(pinNumber(e))}</b>
      <span>${e.kind === 'note' ? 'Note' : esc((byId[e.joint] || {}).name || e.joint) + ' · ' + headingText(e)} · ${esc(e.object)}${e.note ? '<br><i>' + esc(e.note) + '</i>' : ''}</span>
      <button type="button" data-pin="edit">Edit</button><button type="button" data-pin="remove" aria-label="Remove pin">×</button></div>`).join('')
    renderQueue()
  }
  function clearPins() { queue = []; current = -1; fillForm(); renderPins() }
  function drop(detail, file) {
    if (!pinning) return false
    viewed = file
    readForm()
    const frame = frameFor(file)
    const q = {id: '', file, point: detail.hit_mm, where: detail.where, object: detail.object || (frame && frame.object) || '', joint: '', heading: '', size: '', note: ''}
    if (queue[current] && !ready(queue[current])) queue[current] = q
    else { queue.push(q); current = queue.length - 1 }
    fillForm(); renderPins()
    $('pinNote').focus({preventScroll: true})
    return true
  }
  function loaded(file) {
    if (file === viewed) return
    viewed = file
    if (catalog) renderPins()
  }
  function initPins() {
    $('pinJoint').innerHTML = '<option value="">Auto (from note)</option><option value="note">Note only</option>' + jointOptions('')
    $('pinHeading').innerHTML = '<option value="">Auto / from note</option>' +
      catalog.directions.map(d => `<option value="${d}">${cap(d)}</option>`).join('') +
      catalog.verticals.map(v => `<option value="${v.value}">${esc(v.label)}</option>`).join('')
    $('explode').value = explodeAmount
    $('explode').addEventListener('input', e => { explodeAmount = Number(e.target.value); host.explode(explodeAmount) })
    $('explodeLabels').addEventListener('change', e => host.labels(e.target.checked))
    $('pinMode').addEventListener('click', () => { readForm(); pinning = !pinning; $('pinOut').textContent = ''; renderPins() })
    $('pinClear').addEventListener('click', clearPins)
    for (const id of ['pinJoint', 'pinHeading', 'pinSize', 'pinNote']) $(id).addEventListener('input', () => { readForm(); renderQueue() })
    $('pinQueue').addEventListener('click', e => {
      const row = e.target.closest('[data-q]'); if (!row) return
      readForm()
      const i = Number(row.dataset.q)
      if (e.target.closest('[data-drop]')) { queue.splice(i, 1); current = Math.min(current, queue.length - 1) } else current = i
      fillForm(); renderPins()
    })
    $('pinApply').addEventListener('click', async () => {
      readForm()
      const missing = queue.findIndex(q => !ready(q))
      if (missing >= 0) { current = missing; fillForm(); renderPins(); $('pinOut').textContent = `Pin ${String.fromCharCode(65 + missing % 26)} needs a joint or a note.`; return }
      const onDraft = plan && viewed === plan.preview
      const pins = queue.map(q => ({id: q.id, file: q.file, point: q.point, object: q.object, joint: resolve(q).joint,
        ...splitHeading(q.heading), note: q.note, size_mm: q.size || null}))
      const data = await act('pins', {pins}, `Applying ${pins.length} pin${pins.length > 1 ? 's' : ''}…`)
      if (!data) return
      clearPins(); host.refresh()
      if (onDraft) await showPreview()
      if (data.notes.length) {
        const files = Object.fromEntries(plan.objects.map(o => [o.name, o.file]))
        host.notes('These pins are edit notes, not joints. Handle all of them in one pass. Write any changed geometry to new files.\n' + data.notes.map(n =>
          `- ${n.name} on ${n.object}${files[n.object] ? ' (' + files[n.object] + ')' : ''} at (${n.pin_mm.join(', ')}) mm, ${u1markup.placementLabel(n.cardinal, n.vertical)}: ${n.note}`).join('\n'))
      }
    })
    $('pinList').addEventListener('click', async e => {
      const b = e.target.closest('[data-pin]'); if (!b) return
      const pin = visiblePins().find(p => p.id === b.closest('.pinItem').dataset.id); if (!pin) return
      if (b.dataset.pin === 'remove') {
        const onDraft = viewed === plan.preview
        if (await act('edit', {op: 'remove', id: pin.id}, 'Removing pin…') && onDraft) showPreview()
        return
      }
      readForm()
      queue.push({id: pin.id, file: viewed, point: pin.point, object: pin.object, where: {cardinal: pin.cardinal, vertical: pin.vertical},
        joint: pin.kind === 'note' ? 'note' : pin.joint, heading: pin.kind === 'note' ? '' : heading(pin.cardinal, pin.vertical), size: pin.size_mm || '', note: pin.note || ''})
      current = queue.length - 1
      fillForm(); renderPins()
    })
    $('pinBuild').addEventListener('click', async () => {
      const names = [...new Set(visiblePins().filter(p => p.kind === 'joint').map(p => p.object))]
      const data = await act('build', {objects: names}, 'Building pinned joints…')
      if (data && data.files.length) { host.show(data.files[0]); host.refresh() }
    })
  }

  function renderCatalog() {
    const groups = ['', ...new Set(catalog.joints.map(j => j.group))]
    $('jointGroups').innerHTML = groups.map(g => `<button type="button" data-group="${g}" class="${g === group ? 'on' : ''}">${g || 'All ' + catalog.joints.length}</button>`).join('')
    $('jointGrid').innerHTML = catalog.joints.filter(j => !group || j.group === group).map(j =>
      `<button type="button" data-joint="${j.id}" class="${j.id === chosen ? 'on' : ''}" title="${esc(j.motion + '. ' + j.uses)}"><img src="${j.icon}" alt="${esc(j.name)}" loading="lazy"><span>${esc(j.name)}</span></button>`).join('')
    const j = byId[chosen]
    $('jointDetail').innerHTML = j
      ? `<img src="${j.icon}" alt=""><div><b>${esc(j.name)}</b><br>${esc(j.motion)}.<br><small>Used for: ${esc(j.uses)}. ${esc(j.build)}</small></div>`
      : '<div>Pick a joint to see how it moves and add it to an object.</div>'
    $('jointCatalog').classList.toggle('picked', Boolean(j))
    $('jointSample').disabled = !j || busy
    $('jointAdd').disabled = !j || !plan || busy
    renderPins()
  }

  function renderPlan(force) {
    const key = plan ? JSON.stringify([loadedFor, plan.revision, plan.builds, plan.preview]) : 'none:' + loadedFor
    if (!force && key === shownKey) return
    shownKey = key
    if ($('jointWork').hidden === Boolean(plan) || !plan) $('jointSetup').open = !plan
    $('jointWork').hidden = !plan
    $('jointDraft').textContent = plan ? 'Start a new draft' : 'Create joint draft'
    if (!plan) {
      $('jointSummary').textContent = 'Create a first draft of the joints for this figure. You can change any of them afterwards.'
      renderCatalog()
      return
    }
    $('jointSummary').textContent = `${cap(plan.family)} · ${plan.body_plan} · ${plan.joints.length} joints · draft ${plan.revision}. ${plan.reason}.` +
      (plan.preview_error ? ` Preview unavailable: ${plan.preview_error}` : '') + ((plan.notes || []).length ? ' ' + plan.notes.join('. ') + '.' : '')
    const splittable = plan.objects.filter(o => o.part && o.pieces > 1)
    $('jointSplit').innerHTML = splittable.length ? '<span>Split a part:</span>' + splittable.map(o => `<button type="button" data-split="${esc(o.name)}" title="${o.paired ? 'Mirrored pair' : 'Uneven pieces'}">${esc(o.name)}</button>`).join('') : ''
    $('jointSplit').hidden = !splittable.length
    const focus = $('jointObject').value
    $('jointObject').innerHTML = plan.objects.map(o => `<option value="${esc(o.name)}">${esc(o.name)}</option>`).join('')
    if (plan.objects.some(o => o.name === focus)) $('jointObject').value = focus
    $('jointRows').innerHTML = plan.joints.map(e => `<div class="jointRow${e.source === 'user' ? ' edited' : ''}" data-id="${e.id}">
      ${e.kind === 'joint' ? `<img src="/joints/${e.joint}.svg" alt="">` : '<i>+</i>'}
      <div class="jointName"><b>${esc(e.name)}</b><small>${e.pin_mm ? 'pinned on ' : 'on '}${esc(e.object)}${e.child ? ' → ' + esc(e.child) : ''}${e.mirror ? ' · both sides' : ''}${e.note ? ' · ' + esc(e.note) : ''}</small></div>
      ${e.kind === 'joint' ? `<select data-k="joint" aria-label="Joint for ${esc(e.name)}">${jointOptions(e.joint)}</select>` : `<span>${e.kind === 'note' ? 'Note' : esc(e.add)}</span>`}
      <select data-k="cardinal" aria-label="Direction for ${esc(e.name)}">${dirOptions(e.cardinal, 'Center')}</select>
      <select data-k="vertical" aria-label="Vertical angle for ${esc(e.name)}">${vertOptions(e.vertical)}</select>
      <button type="button" data-remove aria-label="Remove ${esc(e.name)}">×</button></div>`).join('') || '<p>No joints in this draft. Pick one from the catalog to add it.</p>'
    renderCatalog()
  }

  function setBusy(on) {
    busy = on
    for (const id of ['jointDraft', 'jointGuide', 'jointBuild', 'jointBuildOne', 'jointShow']) $(id).disabled = on
    $('jointRows').querySelectorAll('select,button').forEach(el => { el.disabled = on })
    if (catalog) renderCatalog()
  }

  async function act(action, body, waiting) {
    const id = host.jobId()
    if (!id) { say('Create or select a project first.'); return null }
    if (busy) return null
    setBusy(true)
    say(waiting)
    try {
      const response = await fetch(`/api/projects/${id}/joints/${action}`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)})
      const data = await response.json()
      if (id !== host.jobId()) return null
      if (data.error) { say(data.error); renderPlan(true); return null }
      if (data.plan) {
        if (plan && data.plan.preview !== plan.preview && (data.plan.frames || {})[plan.preview]) queue.forEach(q => { if (q.file === plan.preview) q.file = data.plan.preview })
        plan = data.plan; loadedFor = id; renderPlan(true)
      }
      say(data.message || '')
      return data
    } catch (err) {
      say('The studio did not answer. ' + err.message)
      return null
    } finally {
      setBusy(false)
    }
  }

  async function sync() {
    if (!catalog) return
    const id = host.jobId()
    $('jointPane').hidden = !host.allowed()
    if (id !== loadedFor) { plan = null; loadedFor = id; say(''); clearPins(); renderPlan(true) }
    if ($('pinMode').hidden === host.allowed()) renderPins()
    if (!id || busy || $('jointPane').hidden) return
    const data = await (await fetch(`/api/projects/${id}/joints`)).json()
    if (id !== host.jobId() || busy) return
    plan = data.plan || null
    const opt = $('jointSource').querySelector('option[value=parts]')
    opt.disabled = !data.parts
    opt.textContent = data.parts ? `Project parts (${data.parts})` : 'Project parts (none)'
    if (opt.disabled && $('jointSource').value === 'parts') $('jointSource').value = 'auto'
    renderPlan(false)
    if (plan && plan.source && !data.pending) host.models()
    if (data.pending && autoTried !== id) {
      autoTried = id
      const made = await act('auto', {}, 'Fitting the first joint draft to the new parts…')
      if (made && made.plan) { showPreview(); host.refresh() }
    }
  }

  function showPreview() {
    if (!plan || !plan.preview) return
    // Upright assemblies read best from the front; flat layouts from above.
    const zs = (plan.scene || []).map(p => p.center[2]), ys = (plan.scene || []).map(p => p.center[1])
    const tall = plan.mode === 'parts' && zs.length > 1 && Math.max(...zs) - Math.min(...zs) > Math.max(...ys) - Math.min(...ys)
    const keep = lastShown && lastShown === viewed && host.model() === viewed
    lastShown = plan.preview
    return host.show(plan.preview, keep ? 'keep' : tall ? 'front' : 'top')
  }
  function adopt(next) { lastShown = ''; plan = next; loadedFor = host.jobId(); renderPlan(true); return showPreview() }

  async function init(h) {
    host = h
    catalog = await (await fetch('/api/joints')).json()
    byId = Object.fromEntries(catalog.joints.map(j => [j.id, j]))
    $('jointDir').innerHTML = dirOptions('north', 'Center')
    $('jointVert').innerHTML = vertOptions(null)
    initPins()
    renderCatalog()
    renderPlan(true)

    $('jointGroups').addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return
      group = b.dataset.group; renderCatalog()
    })
    $('jointGrid').addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return
      chosen = chosen === b.dataset.joint ? '' : b.dataset.joint
      if (pinning && chosen) $('pinJoint').value = chosen
      renderCatalog()
    })
    $('jointDraft').addEventListener('click', async () => {
      const data = await act('draft', {description: $('jointDesc').value, family: $('jointFamily').value,
        source: $('jointSource').value, model: host.model()}, 'Drafting joints…')
      if (data) { showPreview(); host.refresh() }
    })
    const guide = async () => {
      const text = $('jointText').value.trim()
      if (!text) { say('Write what you want changed first.'); return }
      const data = await act('guide', {text, focus: $('jointObject').value}, 'Applying your guidance…')
      if (data && data.changes.length) { $('jointText').value = ''; showPreview() }
      if (data) host.refresh()
    }
    $('jointGuide').addEventListener('click', guide)
    $('jointAdd').addEventListener('click', async () => {
      const data = await act('edit', {op: 'add', joint: chosen, object: $('jointObject').value,
        cardinal: $('jointDir').value, vertical: $('jointVert').value || null, size_mm: $('jointSize').value || null}, 'Adding joint…')
      if (data) showPreview()
    })
    $('jointSample').addEventListener('click', async () => {
      const data = await act('sample', {joint: chosen, size_mm: Number($('jointSize').value) || null}, 'Building a sample…')
      if (data) { say(`Showing a sample of the ${byId[chosen].name}.`); host.show(data.path, 'angled') }
    })
    $('jointRows').addEventListener('change', async e => {
      const row = e.target.closest('.jointRow'); if (!row) return
      const k = e.target.dataset.k
      const edit = {op: 'update', id: row.dataset.id, [k]: e.target.value || null}
      if (k === 'cardinal') edit.cardinal = e.target.value
      if (await act('edit', edit, 'Updating…')) showPreview()
    })
    $('jointRows').addEventListener('click', async e => {
      if (!e.target.matches('[data-remove]')) return
      if (await act('edit', {op: 'remove', id: e.target.closest('.jointRow').dataset.id}, 'Removing…')) showPreview()
    })
    const build = async object => {
      const data = await act('build', {object}, 'Building joints…')
      if (data && data.files.length) { host.show(data.files[0]); host.refresh() }
    }
    $('jointSplit').addEventListener('click', async e => {
      const b = e.target.closest('[data-split]'); if (!b) return
      if (await act('edit', {op: 'split', object: b.dataset.split}, 'Splitting and refitting joints…')) showPreview()
    })
    $('jointBuild').addEventListener('click', () => build(''))
    $('jointBuildOne').addEventListener('click', () => build($('jointObject').value))
    $('jointShow').addEventListener('click', showPreview)
    sync()
  }

  // Carry a click in the viewer over to the placement controls.
  function pick(where, file) {
    if (!catalog || !where) return
    $('jointDir').value = where.cardinal || ''
    $('jointVert').value = where.vertical || ''
    const o = plan && plan.objects.find(o => o.file && o.file === file)
    if (o) $('jointObject').value = o.name
  }

  window.u1joints = {init, sync, pick, drop, loaded, scene: sceneFor, adopt, reveal: showPreview,
    preferred: () => plan && plan.source && loadedFor === host.jobId() && host.allowed() ? loadedFor + plan.source : ''}
})()
