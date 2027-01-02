// Joint catalog, articulation draft, and pin-and-note panel for Agentic CAD.
// Served by pod/app.py at GET /joints.js. index.html calls u1joints.init with
// host callbacks for the current project id, viewer load, explode, and pins.
// Catalog: GET /api/joints. Plan: GET /api/projects/{id}/joints.
// Mutations: POST /api/projects/{id}/joints/{action} with action in
// draft, guide, edit, auto, pins, build, sample.
// Icons come from GET /joints/{kind}.svg. Placement uses the viewer axes:
// +X right, +Y away on the top view, +Z up.
// IIFE keeps catalog state off window except the u1joints export at the bottom.
'use strict'
// Joint catalog and articulation draft panel for Agentic CAD.
;(function () {
  // ---- DOM helpers and shared panel state.
  // Escape is required because catalog names, object names and pin notes are interpolated into innerHTML.
  const $ = id => document.getElementById(id)
  // Escape text before it is interpolated into innerHTML templates.
  const esc = v => String(v == null ? '' : v).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]))
  // catalog: GET /api/joints payload. byId: joint id to catalog row.
  // plan: current articulation draft. chosen/group: catalog selection.
  // loadedFor: project id the plan belongs to. shownKey: last rendered plan fingerprint.
  // busy: a joints POST is in flight. host: callbacks from index.html.
  // catalog stays null until init() fetches GET /api/joints. plan stays null until a draft exists.
  let catalog = null, byId = {}, plan = null, chosen = '', group = '', loadedFor = null, shownKey = '', busy = false, host = null

  // Capitalize the first letter of a catalog direction or family name for display.
  // Direction and family names from the catalog are lowercase; the UI capitalizes them for display.
  const cap = s => s.charAt(0).toUpperCase() + s.slice(1)
  // blank is the empty first choice, e.g. Center on the catalog Direction select.
  // Multi-line template: comments stay outside the string.
  // Build <option> markup for catalog.directions. blank adds an empty first choice.
  const dirOptions = (value, blank) => (blank ? `<option value="">${blank}</option>` : '') +
    catalog.directions.map(d => `<option value="${d}"${d === value ? ' selected' : ''}>${cap(d)}</option>`).join('')
  // Vertical options: empty means Flat; 90 is up, 180 is down.
  // Empty vertical means Flat. 90 and 180 come from catalog.verticals.
  const vertOptions = value => `<option value="">Flat</option>` +
    catalog.verticals.map(v => `<option value="${v.value}"${v.value === value ? ' selected' : ''}>${v.value}° ${v.value === 90 ? 'up' : 'down'}</option>`).join('')
  // Viewer axes. The draft still stores the matching cardinal or vertical heading.
  const AXES = [['+x', 'east', ''], ['-x', 'west', ''], ['+y', 'north', ''], ['-y', 'south', ''], ['+z', '', '90'], ['-z', '', '180']]
  const axisOptions = (cardinal, vertical, blank) => (blank ? `<option value="">${blank}</option>` : '') +
    AXES.map(([axis]) => `<option value="${axis}"${axis === axisOf(cardinal, vertical) ? ' selected' : ''}>${axis.toUpperCase()}</option>`).join('')
  function axisOf(cardinal, vertical) {
    if (Number(vertical) === 90) return '+z'
    if (Number(vertical) === 180) return '-z'
    const name = String(cardinal || '')
    if (name.includes('east')) return '+x'
    if (name.includes('west')) return '-x'
    if (name.includes('south')) return '-y'
    if (name.includes('north')) return '+y'
    return ''
  }
  function headingFromAxis(axis) {
    const found = AXES.find(item => item[0] === axis)
    return found ? {cardinal: found[1], vertical: found[2] ? Number(found[2]) : null} : {cardinal: '', vertical: null}
  }
  const jointPoint = entry => entry.pin_mm || entry.contact_mm || null
  // Grouped <select> of every catalog joint, marking value as selected.
  // Groups catalog joints into optgroups for the pin Joint select and each draft row.
  function jointOptions(value) {
    const groups = [...new Set(catalog.joints.map(j => j.group))]
    return groups.map(g => `<optgroup label="${g}">` + catalog.joints.filter(j => j.group === g)
      .map(j => `<option value="${j.id}"${j.id === value ? ' selected' : ''}>${esc(j.name)}</option>`).join('') + '</optgroup>').join('')
  }
  // pinning is Pin and note mode. viewed is the STL path last passed to drop() or loaded().
  // pinning: Pin and note mode is on. viewed: STL path currently in the viewer.
  let pinning = false, viewed = ''
  // Write the same status string to the Joints tab and the pin box.
  // Joints tab and pin box share one status string so a failed POST is visible in both places.
  const say = text => { $('jointOut').textContent = text || ''; $('pinOut').textContent = text || '' }

  // Pin queue is local until Apply. Applied pins live on plan.joints with pin_mm set.
  // ---- Pin and note, applied in one pass
  // lastShown: preview path last opened by showPreview. queue: unapplied pins.
  // current: index of the pin being edited. explodeAmount: slider 0..1.5.
  // autoTried: project id for which auto-draft was already attempted.
  // explodeAmount default 0.6 matches the slider's HTML value. autoTried prevents a second auto-draft POST.
  let lastShown = '', queue = [], current = -1, explodeAmount = 0.6, autoTried = ''
  // Scene passed to markup.js load() when the viewed file is the draft preview
  // sceneFor is exported as u1joints.scene. loadSelected() passes it into viewer.load().
  // Requires allowed(), the viewed file equal to plan.preview, and more than one scene part.
  // paired is copied from plan.objects so explode() can split a mirrored STL.
  // and the plan has more than one scene part. Otherwise the viewer stays plain.
  const sceneFor = file => plan && catalog && host.allowed() && file && file === plan.preview && (plan.scene || []).length > 0
    ? {parts: plan.scene.map(p => ({...p, paired: Boolean((plan.objects.find(o => o.name === p.name) || {}).paired)})), colors: catalog.groups, amount: explodeAmount} : null
  // Show the explode slider and group-color legend only for a multi-part preview.
  // Called from renderPins(). Hides the bar when the viewed file is not a multi-part preview.
  function renderExplode() {
    const on = Boolean(sceneFor(viewed))
    $('explodeBar').hidden = !on
    if (!on) return
    // Unique groups in scene order. Color falls back to the default green if catalog.groups lacks the name.
    const groups = [...new Set(plan.scene.map(p => p.group))]
    $('explodeLegend').innerHTML = groups.map(g => `<span><i style="background:${catalog.groups[g] || '#b8db73'}"></i>${esc(g)}</span>`).join('')
  }
  // Map a viewed STL path to {object, shift} so pins drawn on a built file
  // line up with the draft. plan.frames is filled by the backend after a build.
    // plan.frames[file] is {object, shift} written after a build or preview render.
  function frameFor(file) {
    if (!plan || !file) return null
    const known = (plan.frames || {})[file]
    // A draft object's own STL maps with zero shift.
    if (known) return known
    const o = plan.objects.find(o => o.file === file)
    // The preview itself is identity. Any other file is unknown and shows no applied pins.
    if (o) return {object: o.name, shift: [0, 0, 0]}
    return file === plan.preview ? {object: '', shift: [0, 0, 0]} : null
  }
  // Pins that belong on the currently viewed file, with frame.shift applied.
  // On the assembled preview, skip objects marked separate (shown as their own STL).
    // No frame: this STL is not part of the draft, so no applied pins are drawn.
  function visiblePins() {
    const frame = frameFor(viewed)
    // On a single object file, keep pins for that object. On the preview, skip separate extras.
    if (!frame) return []
    return plan.joints.filter(e => e.pin_mm && (frame.object ? e.object === frame.object
      // Add frame.shift so pins drawn on a built file line up with the draft coordinates.
      : !(plan.objects.find(o => o.name === e.object) || {}).separate))
      .map(e => ({...e, point: e.pin_mm.map((v, i) => v + frame.shift[i])}))
  }
  // The pin form uses one select for heading. Vertical 90/180 win over a cardinal.
  // Encode heading as the pin form's single select value: '90', '180', or a cardinal.
  const heading = (c, v) => axisOf(c, v)
  // Inverse of heading(): split an axis value into cardinal and vertical fields.
  const splitHeading = h => headingFromAxis(h)
  // Used by describe() and the applied-pin list.
  const headingText = e => (axisOf(e.cardinal, e.vertical) || 'center').toUpperCase()
  // Pin names from the backend look like "pin 3"; the overlay shows just the number.
  const pinNumber = e => e.name.replace('pin ', '')
  // Backend pin names are 'pin 3'. The overlay badge shows 3.
  // Longest catalog name or alias that appears as a whole word in the note wins.
  function namedJoint(text) {
    // Normalize separators so 'ball-joint' and 'ball joint' match the same alias.
    // Longest matching alias wins, so 'ball hinge' beats 'ball'. Optional plural e?s.
    const t = ' ' + text.toLowerCase().replace(/[_/-]+/g, ' ') + ' '
    let best = null
    for (const j of catalog.joints) for (const a of [j.name, ...j.aliases]) {
      const k = a.toLowerCase().replace(/[_/-]+/g, ' ')
      if (new RegExp(`\\b${k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(e?s)?\\b`).test(t) && (!best || k.length > best.k)) best = {id: j.id, k: k.length}
    }
    return best ? best.id : ''
  }
  // What a queued pin will become: a joint when one is chosen or named, otherwise a plain note.
  // Heading prefers the form, then 90/180 in the note, then a compass word,
  // Called when painting queued pins and when Apply builds the POST body.
  // Joint: form value, else a catalog name/alias in the note, else 'note'.
  // Heading: form value if set; otherwise 90/180 in the note, then a compass word, then locate().
  // then the click's locate() result, defaulting to 90 if the click had no cardinal.
  function resolve(q) {
    // q.joint '' means Auto (from note). 'note' means Note only.
    const joint = q.joint || namedJoint(q.note) || 'note'
    let h = splitHeading(q.heading)
    // Empty heading: infer from the note, then from the click's locate() result.
    if (!q.heading) {
      const note = q.note.toLowerCase()
      const v = note.match(/\b(90|180)\s*(°|deg)/)
      const c = note.match(/\b(north[\s-]?east|north[\s-]?west|south[\s-]?east|south[\s-]?west|north|south|east|west)/)
      // Compass regex prefers the longer diagonal names before north/south/east/west.
      const w = q.where || {}
      // If locate() had no cardinal, default vertical to 90 so the pin still has a heading.
      h = v ? splitHeading(v[1]) : c ? splitHeading(c[1].replace(/[\s-]/, ''))
        : w.vertical || !w.cardinal ? {cardinal: '', vertical: w.vertical || 90} : {cardinal: w.cardinal, vertical: null}
    }
    return {joint, ...h}
  }
  // Apply refuses a pin that is neither a joint nor a non-empty note.
  // A pin can be applied once it has a joint type or a non-empty note.
  const ready = q => q.joint && q.joint !== 'note' || q.note.trim()
  // Push applied pins plus queued pins for the viewed file to the viewer overlay.
    // Design requests not allowed: clear the overlay.
  // Queued pins that edit an existing id hide the original so the user sees one marker.
  function paintPins() {
    if (!host) return
    // Applied pins whose id is being edited in the queue are hidden so one marker remains.
    if (!host.allowed()) { host.pins([]); return }
    const edited = new Set(queue.map(q => q.id).filter(Boolean))
    const list = visiblePins().filter(e => !edited.has(e.id)).map(e => ({point: e.point, object: e.object, cardinal: e.cardinal, vertical: e.vertical, label: pinNumber(e), note: e.kind === 'note'}))
      // Queued pins use letters A, B, C. Only pins for the viewed file are drawn.
    queue.forEach((q, i) => {
      if (q.file !== viewed) return
      const r = resolve(q)
      list.push({point: q.point, object: q.object, cardinal: r.cardinal, vertical: r.vertical, label: String.fromCharCode(65 + i % 26), note: r.joint === 'note', queued: true, active: i === current})
    })
    host.pins(list)
  }
  // Copy the pin form into the current queue entry. No-op if nothing is selected.
    // Nothing selected: leave the form as it is.
  function readForm() {
    const q = queue[current]; if (!q) return
    Object.assign(q, {joint: $('pinJoint').value, heading: $('pinHeading').value, size: $('pinSize').value, note: $('pinNote').value})
  }
  // Copy the current queue entry back into the pin form fields.
    // Missing queue entry clears the form fields.
  function fillForm() {
    const q = queue[current] || {}
    $('pinJoint').value = q.joint || ''; $('pinHeading').value = q.heading || ''
    $('pinSize').value = q.size || ''; $('pinNote').value = q.note || ''
  }
  // HTML summary of a queued pin for the queue list. Uses resolve() so Auto fields show.
    // resolve() so Auto fields show the inferred joint and heading.
  function describe(q) {
    const r = resolve(q)
    const what = r.joint === 'note' ? (q.note.trim() ? 'Note' : '<em>Choose a joint or write a note</em>') : `${esc(byId[r.joint].name)} · ${headingText(r)}`
    return `${what}${q.object ? ' · ' + esc(q.object) : ''}${q.note.trim() ? '<br><i>' + esc(q.note) + '</i>' : ''}`
  }
  // Queue HTML uses data-q index and data-drop on the discard button.
  // Rebuild the queued-pin list and enable Apply/Discard when the queue is non-empty.
  function renderQueue() {
    $('pinQueue').innerHTML = queue.map((q, i) => `<div class="pinItem queued${i === current ? ' on' : ''}" data-q="${i}"><b>${String.fromCharCode(65 + i % 26)}</b><span>${describe(q)}</span><button type="button" data-drop aria-label="Discard pin">×</button></div>`).join('')
    // Apply label includes the count. Both Apply and Discard disable while busy or empty.
    $('pinApply').disabled = busy || !queue.length
    $('pinApply').textContent = queue.length ? `Apply ${queue.length} pin${queue.length > 1 ? 's' : ''}` : 'Apply pins'
    $('pinClear').disabled = busy || !queue.length
    paintPins()
  }
  // Refresh pin mode chrome, the applied-pin list, and the queue.
    // Catalog not loaded yet: pin chrome cannot be filled.
  // Pin mode is hidden when the host says design requests are not allowed.
  function renderPins() {
    if (!catalog) return
    renderExplode()
    // If design requests are not allowed, force pin mode off and hide the button.
    $('pinMode').hidden = !host.allowed()
    if ($('pinMode').hidden) pinning = false
    $('pinMode').classList.toggle('on', pinning)
    $('pinMode').textContent = pinning ? 'Done pinning' : 'Pin and note'
    $('pinBox').hidden = !pinning
    $('pinForm').hidden = current < 0
    $('modelView').classList.toggle('pinning', pinning)
    // Hint text names the current letter and object, or the empty-queue instruction.
    const pins = visiblePins()
    const q = queue[current]
    $('pinHint').textContent = q ? `Pin ${String.fromCharCode(65 + current % 26)}${q.object ? ' on ' + q.object : ''}. Fill it in, then click the model to add another.`
      : 'Click the model to drop pins. Add as many as you like, then apply them all at once.'
    // Build pinned joints needs at least one applied joint pin on this file.
    $('pinBuild').disabled = !pins.some(e => e.kind === 'joint') || busy
    const edited = new Set(queue.map(q => q.id).filter(Boolean))
    // Applied list skips pins currently being edited in the queue.
    $('pinList').innerHTML = pins.filter(e => !edited.has(e.id)).map(e => `<div class="pinItem${e.kind === 'note' ? ' note' : ''}" data-id="${e.id}"><b>${esc(pinNumber(e))}</b>
      <span>${e.kind === 'note' ? 'Note' : esc((byId[e.joint] || {}).name || e.joint) + ' · ' + headingText(e)} · ${esc(e.object)}${e.note ? '<br><i>' + esc(e.note) + '</i>' : ''}</span>
      <button type="button" data-pin="edit">Edit</button><button type="button" data-pin="remove" aria-label="Remove pin">×</button></div>`).join('')
    renderQueue()
  }
  // Drop every queued pin and reset the form. Applied pins on the plan are unchanged.
  // Does not POST. Applied pins stay on the plan.
  function clearPins() { queue = []; current = -1; fillForm(); renderPins() }
  // Viewer click while pinning: queue a new pin, or replace the current one if it is incomplete.
  // Inputs: select-event detail from markup.js, viewed file path. Output: true if consumed.
    // Not pinning: return false so the studio select handler can open Adjust.
  function drop(detail, file) {
    if (!pinning) return false
    viewed = file
    // Save the form into the current queue entry before adding or replacing a pin.
    readForm()
    const frame = frameFor(file)
    // object prefers the clicked scene part, then the frame's object name.
    const q = {id: '', file, point: detail.hit_mm, where: detail.where, object: detail.object || (frame && frame.object) || '', joint: '', heading: '', size: '', note: ''}
    // Incomplete current pin is replaced so a mis-click can be corrected without growing the queue.
    if (queue[current] && !ready(queue[current])) queue[current] = q
    else { queue.push(q); current = queue.length - 1 }
    fillForm(); renderPins()
    // Focus the note so the user can type immediately. preventScroll avoids jumping the viewer.
    $('pinNote').focus({preventScroll: true})
    return true
  }
  // Called when the viewer loads a different STL so visible pins match the new file.
    // Same file: keep the current pin chrome.
  function loaded(file) {
    if (file === viewed) return
    viewed = file
    if (catalog) renderPins()
  }
  // Wire pin-mode controls once the catalog is loaded. Apply posts to
  // POST /api/projects/{id}/joints/pins. Edit/remove use .../joints/edit.
  // Build pinned joints posts .../joints/build with the visible object names.
    // Pin Joint: Auto, Note only, then every catalog joint. Heading: Auto, cardinals, verticals.
  function initPins() {
    $('pinJoint').innerHTML = '<option value="">Auto (from note)</option><option value="note">Note only</option>' + jointOptions('')
    $('pinHeading').innerHTML = axisOptions('', null, 'Auto / from note')
    $('explode').value = explodeAmount
    // Explode slider input: store amount and ask the viewer to re-explode.
    $('explode').addEventListener('input', e => { explodeAmount = Number(e.target.value); host.explode(explodeAmount) })
    // Names checkbox: show or hide part labels on the overlay.
    $('explodeLabels').addEventListener('change', e => host.labels(e.target.checked))
    // Pin and note click: save the form, toggle pinning, clear pin status, redraw chrome.
    $('pinMode').addEventListener('click', () => { readForm(); pinning = !pinning; $('pinOut').textContent = ''; renderPins() })
    // Discard all: drop the queue. Applied pins stay.
    $('pinClear').addEventListener('click', clearPins)
    // Any pin-form field input: copy into the current queue entry and repaint the queue.
    for (const id of ['pinJoint', 'pinHeading', 'pinSize', 'pinNote']) $(id).addEventListener('input', () => { readForm(); renderQueue() })
    // Queue row click: select that pin, or discard it if the click hit data-drop.
    $('pinQueue').addEventListener('click', e => {
      const row = e.target.closest('[data-q]'); if (!row) return
      readForm()
      const i = Number(row.dataset.q)
      if (e.target.closest('[data-drop]')) { queue.splice(i, 1); current = Math.min(current, queue.length - 1) } else current = i
      fillForm(); renderPins()
    })
    // Apply pins. POST .../joints/pins body {pins: [{id, file, point, object, joint, cardinal, vertical, note, size_mm}]}.
    // Success: {plan, changes, pins, notes, message}. notes are kind===note entries.
    $('pinApply').addEventListener('click', async () => {
      readForm()
      // First incomplete pin: select it and refuse to POST.
      const missing = queue.findIndex(q => !ready(q))
      if (missing >= 0) { current = missing; fillForm(); renderPins(); $('pinOut').textContent = `Pin ${String.fromCharCode(65 + missing % 26)} needs a joint or a note.`; return }
      // Remember whether the preview was showing, so a successful apply can reopen it.
      const onDraft = plan && viewed === plan.preview
      // joint comes from resolve(); heading is sent as the raw form value, not the resolved one.
      // joint is resolve()'d. heading is the raw form value split into cardinal/vertical, not the resolved heading.
      // The backend parse_pin() infers heading from the note when those fields are empty.
      const pins = queue.map(q => ({id: q.id, file: q.file, point: q.point, object: q.object, joint: resolve(q).joint,
        ...splitHeading(q.heading), note: q.note, size_mm: q.size || null}))
      // act() returns null on error or project switch.
      const data = await act('pins', {pins}, `Applying ${pins.length} pin${pins.length > 1 ? 's' : ''}…`)
      if (!data) return
      // Clear the queue and refresh projects so conversation and files update.
      clearPins(); host.refresh()
      if (onDraft) await showPreview()
      // Note pins are handed to the CAD agent as one prompt listing every note.
      if (data.notes.length) {
        const files = Object.fromEntries(plan.objects.map(o => [o.name, o.file]))
        host.notes('These pins are edit notes, not joints. Handle all of them in one pass. Write any changed geometry to new files.\n' + data.notes.map(n =>
          `- ${n.name} on ${n.object}${files[n.object] ? ' (' + files[n.object] + ')' : ''} at (${n.pin_mm.join(', ')}) mm, ${u1markup.placementLabel(n.cardinal, n.vertical)}: ${n.note}`).join('\n'))
      }
    })
    // Applied-pin list click: Edit copies the pin into the queue; remove POSTs .../joints/edit op remove.
    $('pinList').addEventListener('click', async e => {
      const b = e.target.closest('[data-pin]'); if (!b) return
      const pin = visiblePins().find(p => p.id === b.closest('.pinItem').dataset.id); if (!pin) return
      // Remove: if the preview was showing, reopen it after the plan re-renders.
      if (b.dataset.pin === 'remove') {
        const onDraft = viewed === plan.preview
        if (await act('edit', {op: 'remove', id: pin.id}, 'Removing pin…') && onDraft) showPreview()
        return
      }
      // Edit: queue a copy with the existing id so Apply updates that pin instead of adding a new one.
      readForm()
      queue.push({id: pin.id, file: viewed, point: pin.point, object: pin.object, where: {cardinal: pin.cardinal, vertical: pin.vertical},
        joint: pin.kind === 'note' ? 'note' : pin.joint, heading: pin.kind === 'note' ? '' : heading(pin.cardinal, pin.vertical), size: pin.size_mm || '', note: pin.note || ''})
      current = queue.length - 1
      fillForm(); renderPins()
    })
    // Build pinned joints. POST .../joints/build body {objects: [names]}.
    // Success: {files, notes, plan, message}. Opens the first built STL.
    $('pinBuild').addEventListener('click', async () => {
      const names = [...new Set(visiblePins().filter(p => p.kind === 'joint').map(p => p.object))]
      const data = await act('build', {objects: names}, 'Building pinned joints…')
      if (data && data.files.length) { host.show(data.files[0]); host.refresh() }
    })
  }

  // ---- Catalog grid and draft rows.
  // Group chips include All. Grid tiles use joint.icon from GET /joints/{id}.svg.
  // jointCatalog.picked unhides the Object/Direction pairs.
  // Paint group filters, joint thumbnails, and the detail blurb for the chosen joint.
  function renderCatalog() {
    const groups = ['', ...new Set(catalog.joints.map(j => j.group))]
    $('jointGroups').innerHTML = groups.map(g => `<button type="button" data-group="${g}" class="${g === group ? 'on' : ''}">${g || 'All ' + catalog.joints.length}</button>`).join('')
    $('jointGrid').innerHTML = catalog.joints.filter(j => !group || j.group === group).map(j =>
      `<button type="button" data-joint="${j.id}" class="${j.id === chosen ? 'on' : ''}" title="${esc(j.motion + '. ' + j.uses)}"><img src="${j.icon}" alt="${esc(j.name)}" loading="lazy"><span>${esc(j.name)}</span></button>`).join('')
    const j = byId[chosen]
    $('jointDetail').innerHTML = j
      ? `<img src="${j.icon}" alt=""><div><b>${esc(j.name)}</b><br>${esc(j.motion)}.<br><small>Used for: ${esc(j.uses)}. ${esc(j.build)}</small></div>`
      : '<div>Pick a joint to see how it moves and add it to an object.</div>'
    // Sample needs a chosen joint. Add also needs a plan.
    $('jointCatalog').classList.toggle('picked', Boolean(j))
    $('jointSample').disabled = !j || busy
    $('jointAdd').disabled = !j || !plan || busy
    renderPins()
  }

  function renderFit(fit) {
    $('jointFit').hidden = !fit?.status
    $('fitSites').replaceChildren()
    if (!fit?.status) return
    $('fitStatus').textContent = 'Joint fit ' + fit.status + ' · ' + fit.tested + '/' + fit.joints.length + ' sites sampled'
    $('fitDownload').href = '/download/' + fit.path.split('/').map(encodeURIComponent).join('/')
    const physics = fit.physics
    if (physics?.available) {
      const lines = [physics.mass_g+' g estimated · '+(physics.holding_capacity_nmm || 'unknown')+' N·mm holding capacity',
        ...physics.poses.map(p => p.pose+' · margin '+(p.margin_mm??'?')+' mm · tilt after 1 s '+p.tilt_after_1s_deg+'°'+(p.review?' · review balance':'')),
        ...physics.collisions.map(c => c.pose+' collision · '+c.parts.join(' / '))]
      for (const text of lines) {
        const line = document.createElement('p')
        line.textContent = text
        $('fitSites').append(line)
      }
    } else if (physics) $('fitSites').append(physics.reason)
    for (const row of fit.joints) {
      const line = document.createElement('p')
      const gap = row.gap_mm == null ? 'gap unknown' : 'gap ' + row.gap_mm + ' mm'
      const stock = row.placement.stock_mm
      const hit = row.collisions[0]
      line.textContent = [
        row.id + ' side ' + (row.side + 1) + ' · ' + row.parent + (row.child ? ' → ' + row.child : ''),
        row.ok ? 'Passed' : row.issues.join(', ').replaceAll('_', ' '),
        gap + ' (target ' + row.clearance_mm + ' mm)',
        row.wall_mm && 'sampled walls '+row.wall_mm.map(v=>v??'?').join(' / ')+' mm'+(row.wall_review?' · review wall':''),
        row.peak_torque_nmm!=null && 'peak moment '+row.peak_torque_nmm+' N·mm',
        stock && 'stock ' + stock.join(' / ') + ' mm',
        row.previous_contact_mm && 'shifted from ' + row.previous_contact_mm.join(', ') + ' to ' + row.contact_mm.join(', ') + ' mm',
        hit && hit.moving + ' hits ' + hit.fixed + ' at ' + (hit.pose[0] === 'slide' ? hit.pose[2] + ' mm' : hit.pose[1] + '°')
      ].filter(Boolean).join(' · ')
      $('fitSites').append(line)
    }
  }

  // shownKey fingerprints loadedFor, revision, builds and preview so a poll does not rebuild the rows.
  // force true after a POST so a failed edit still restores the selects from the plan.
  // Rebuild the draft summary, split buttons, object picker, and joint rows.
  // force true skips the shownKey cache so a failed POST still refreshes the UI.
    // plan null uses 'none:'+loadedFor so switching projects still refreshes the empty state.
  function renderPlan(force) {
    // Unchanged fingerprint: skip DOM writes.
    const key = plan ? JSON.stringify([loadedFor, plan.revision, plan.builds, plan.preview]) : 'none:' + loadedFor
    if (!force && key === shownKey) return
    // Open New draft when there is no plan; close it when a plan appears.
    shownKey = key
    renderFit(plan?.fit)
    if ($('jointWork').hidden === Boolean(plan) || !plan) $('jointSetup').open = !plan
    $('jointWork').hidden = !plan
    // No plan: reset the summary and still paint the catalog.
    $('jointDraft').textContent = plan ? 'Start a new draft' : 'Create joint draft'
    if (!plan) {
      $('jointSummary').textContent = 'Create a first draft of the joints for this figure. You can change any of them afterwards.'
      renderCatalog()
      return
    }
    // Summary: family, body plan, joint count, revision, reason, optional preview_error and notes.
    $('jointSummary').textContent = `${cap(plan.family)} · ${plan.body_plan} · ${plan.joints.length} joints · draft ${plan.revision}. ${plan.reason}.` +
      (plan.preview_error ? ` Preview unavailable: ${plan.preview_error}` : '') + ((plan.notes || []).length ? ' ' + plan.notes.join('. ') + '.' : '')
    // Split buttons: parts-mode objects with pieces > 1. Title distinguishes mirrored pairs from uneven pieces.
    const splittable = plan.objects.filter(o => o.part && o.pieces > 1)
    $('jointSplit').innerHTML = splittable.length ? '<span>Split a part:</span>' + splittable.map(o => `<button type="button" data-split="${esc(o.name)}" title="${o.paired ? 'Mirrored pair' : 'Uneven pieces'}">${esc(o.name)}</button>`).join('') : ''
    $('jointSplit').hidden = !splittable.length
    // Rebuild object picker, keeping the focused name if it still exists.
    const focus = $('jointObject').value
    $('jointObject').innerHTML = plan.objects.map(o => `<option value="${esc(o.name)}">${esc(o.name)}</option>`).join('')
    if (plan.objects.some(o => o.name === focus)) $('jointObject').value = focus
    // One row per plan.joints entry. Notes and accessories show a plus icon instead of a joint SVG.
    // Selects and the size field carry data-k joint|cardinal|vertical|size_mm for the change handler.
    $('jointRows').innerHTML = plan.joints.map(e => `<div class="jointRow${e.source === 'user' ? ' edited' : ''}" data-id="${e.id}">
      ${e.kind === 'joint' ? `<img src="/joints/${e.joint}.svg" alt="">` : '<i>+</i>'}
      <div class="jointName"><b>${esc(e.name)}</b><small>${e.pin_mm ? 'pinned on ' : 'on '}${esc(e.object)}${e.child ? ' → ' + esc(e.child) : ''}${e.mirror ? ' · both sides' : ''}${e.note ? ' · ' + esc(e.note) : ''}</small></div>
      ${e.kind === 'joint' ? `<select data-k="joint" aria-label="Joint for ${esc(e.name)}">${jointOptions(e.joint)}</select>` : `<span>${e.kind === 'note' ? 'Note' : esc(e.add)}</span>`}
      <select data-k="axis" aria-label="Axis for ${esc(e.name)}">${axisOptions(e.cardinal, e.vertical, 'Center')}</select>
      ${e.kind === 'joint' ? `<span class="jointSize"><button type="button" data-size="-1" aria-label="Shrink ${esc(e.name)}">−</button><input data-k="size_mm" type="number" min="3" max="60" step="0.5" value="${e.size_mm || e.auto_mm || ''}" placeholder="auto" aria-label="Size in millimetres for ${esc(e.name)}"><button type="button" data-size="1" aria-label="Increase ${esc(e.name)}">+</button></span>` : '<span></span>'}
      <button type="button" data-remove aria-label="Remove ${esc(e.name)}">×</button>
      ${jointPoint(e) ? `<div class="jointMove">${['X', 'Y', 'Z'].map((name, i) => `<label>${name}<button type="button" data-nudge="${i}" data-step="-1" aria-label="Move ${esc(e.name)} along -${name}">−</button><input data-pos="${i}" type="number" step="0.5" value="${jointPoint(e)[i]}" aria-label="${name} position of ${esc(e.name)}"><button type="button" data-nudge="${i}" data-step="1" aria-label="Move ${esc(e.name)} along +${name}">+</button></label>`).join('')}</div>` : ''}</div>`).join('') || '<p>No joints in this draft. Pick one from the catalog to add it.</p>'
    renderCatalog()
  }

  // Draft buttons and row controls disable together. renderCatalog() then sets Add/Sample from busy.
  // Disable draft controls while a joints POST is in flight, then re-enable catalog buttons.
  function setBusy(on) {
    busy = on
    for (const id of ['jointDraft', 'jointGuide', 'jointBuild', 'jointBuildOne', 'jointShow']) $(id).disabled = on
    $('jointRows').querySelectorAll('select,button,input').forEach(el => { el.disabled = on })
    if (catalog) renderCatalog()
  }

  // action is draft, guide, edit, auto, pins, build or sample.
  // Success bodies always include plan except sample, which returns {path}.
  // Error bodies are {error}. 409 if the turn lock is held. 422 if design requests are not allowed.
  // POST /api/projects/{id}/joints/{action}. Returns the JSON body or null.
  // Drops the result if the user switched projects mid-request.
  // If the preview path changed, queued pins that pointed at the old preview follow it.
  async function act(action, body, waiting) {
    // No project: tell the user and skip the POST.
    const id = host.jobId()
    if (!id) { say('Create or select a project first.'); return null }
    // A second click while busy is ignored.
    if (busy) return null
    setBusy(true)
    say(waiting)
    try {
      // Same-origin POST. JSON body is the action payload.
      const response = await fetch(`/api/projects/${id}/joints/${action}`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)})
      const data = await response.json()
      // User switched projects while waiting: drop the result.
      if (id !== host.jobId()) return null
      // Error: show it and force-render the last good plan so selects snap back.
      if (data.error) { say(data.error); renderPlan(true); return null }
      // New plan: if the preview path changed and the old preview is in frames, retarget queued pins.
      if (data.plan) {
        if (plan && data.plan.preview !== plan.preview && (data.plan.frames || {})[plan.preview]) queue.forEach(q => { if (q.file === plan.preview) q.file = data.plan.preview })
        plan = data.plan; loadedFor = id; renderPlan(true)
      }
      // message is the user-facing sentence from the backend.
      say(data.message || '')
      return data
    } catch (err) {
      // Network failure: the studio process did not answer.
      say('The studio did not answer. ' + err.message)
      return null
    } finally {
      setBusy(false)
    }
  }

  // Called from index.html refreshProjects via host.refresh, from init(), and after project changes.
  // GET /api/projects/{id}/joints returns {plan, parts, pending}.
  // pending true means PartCrafter parts exist that this plan has not fitted yet.
  // Poll GET /api/projects/{id}/joints and refresh the panel.
  // Called from index.html after project changes. If pending is set, POST .../joints/auto
  // once per project to fit the first draft onto newly arrived PartCrafter parts.
  async function sync() {
    // Catalog missing: init() has not finished.
    if (!catalog) return
    const id = host.jobId()
    // Hide the Joints pane when design requests are not allowed.
    $('jointPane').hidden = !host.allowed()
    // Project changed: drop the plan, clear pins, force-render the empty state.
    if (id !== loadedFor) { plan = null; loadedFor = id; say(''); clearPins(); renderPlan(true) }
    // If pinMode hidden flag disagrees with allowed(), refresh pin chrome.
    if ($('pinMode').hidden === host.allowed()) renderPins()
    // No project, busy, or pane hidden: skip the GET.
    if (!id || busy || $('jointPane').hidden) return
    const data = await (await fetch(`/api/projects/${id}/joints`)).json()
    // Drop a stale GET if the project changed or a POST started.
    if (id !== host.jobId() || busy || (data.plan && plan && data.plan.revision < plan.revision)) return
    plan = data.plan || null
    // parts is a count. Disable the Project parts source when it is 0.
    const opt = $('jointSource').querySelector('option[value=parts]')
    opt.disabled = !data.parts
    opt.textContent = data.parts ? `Project parts (${data.parts})` : 'Project parts (none)'
    if (opt.disabled && $('jointSource').value === 'parts') $('jointSource').value = 'auto'
    renderPlan(false)
    // After a sourced plan, ask the studio to refresh the STL picker so the preview appears.
    if (plan && plan.source && !data.pending) host.models()
    // pending: POST .../joints/auto once per project. Success opens the preview.
    if (data.pending && autoTried !== id) {
      autoTried = id
      const made = await act('auto', {}, 'Fitting the first joint draft to the new parts…')
      if (made && made.plan) { showPreview(); host.refresh() }
    }
  }

  // Tall parts-mode layouts (Z span > Y span) use the front camera. Otherwise top.
  // keep is passed when the same preview is already in the viewer, so orbit is preserved.
  // Open the draft preview STL. Tall part layouts use a front camera; flat ones use top.
  // If the same preview is already showing, keep the current orbit.
  function showPreview() {
    if (!plan || !plan.preview) return
    // Compare Z span of scene centers to Y span. Template drafts skip this and use top.
    // Upright assemblies read best from the front; flat layouts from above.
    const zs = (plan.scene || []).map(p => p.center[2]), ys = (plan.scene || []).map(p => p.center[1])
    // keep only if lastShown, viewed and host.model() all name the same file.
    const tall = plan.mode === 'parts' && zs.length > 1 && Math.max(...zs) - Math.min(...zs) > Math.max(...ys) - Math.min(...ys)
    const keep = lastShown && lastShown === viewed && host.model() === viewed
    lastShown = plan.preview
    return host.show(plan.preview, keep ? 'keep' : tall ? 'front' : 'top')
  }
  // handoff returns a plan. lastShown is cleared so showPreview does not keep the previous orbit.
  // Take a plan returned by POST /handoff and open its preview. Used after pulling parts into CAD.
  function adopt(next) { lastShown = ''; plan = next; loadedFor = host.jobId(); renderPlan(true); return showPreview() }

  // Fetch GET /api/joints, fill catalog selects, bind Joints-tab controls, then sync().
  // GET /api/joints returns {joints, families, groups, directions, verticals, orientation}.
  // Each joint: id, name, group, motion, uses, build, aliases, dof, icon.
  // groups maps Core/Head/Arms/... to hex colors used by the explode legend.
  // host is the callback bag from index.html (jobId, allowed, model, refresh, models, show, explode, labels, notes, pins).
  async function init(h) {
    host = h
    // Catalog fetch happens once. Failure rejects init; the studio does not catch it here.
    catalog = await (await fetch('/api/joints')).json()
    for (const name of Object.keys(catalog.frame_profiles || {})) {
      for (const key of ['fitShape','detailShape']) $(key).add(new Option(name,name))
    }
    $('jointLayout').addEventListener('change', () => {
      const detailed = $('jointLayout').value !== 'auto'
      $('jointDetailSetup').hidden = !detailed
      $('jointFrameSetup').hidden = $('jointLayout').value !== 'subframe'
      $('jointFamily').disabled = detailed
      const source = $('jointSource')
      for (const option of source.options) option.disabled = detailed && !['template','model'].includes(option.value)
      if (source.selectedOptions[0]?.disabled) source.value = host.model() ? 'model' : 'template'
    })
    byId = Object.fromEntries(catalog.joints.map(j => [j.id, j]))
    $('jointAxis').innerHTML = axisOptions('north', null, 'Center')
    initPins()
    renderCatalog()
    renderPlan(true)

    // Group chip click: set group ('' means All) and repaint the grid.
    $('jointGroups').addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return
      group = b.dataset.group; renderCatalog()
    })
    // Tile click: toggle chosen. Clicking the same tile again clears the choice.
    // While pinning, a chosen joint is copied into the pin Joint select.
    $('jointGrid').addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return
      chosen = chosen === b.dataset.joint ? '' : b.dataset.joint
      if (pinning && chosen) $('pinJoint').value = chosen
      renderCatalog()
    })
    // Create joint draft. POST .../joints/draft body {description, family, source, model}.
    // model is the STL currently in the viewer, used when source is model.
    // Success: {plan, message}. Then open the preview and refresh projects.
    $('jointDraft').addEventListener('click', async () => {
      if ($('jointLayout').value !== 'auto') {
        if (!$('detailHeight').reportValidity()) return
        const useModel = $('jointSource').value === 'model'
        if (useModel && !host.model()) return say('Select a full-body STL in the viewer.')
        if (queue.length || pinning) return say('Finish pinning and apply or clear queued pins first.')
        const frame = $('jointLayout').value === 'subframe'
        const data = await act('detail', {description: $('jointDesc').value, model:useModel ? host.model() : '',
          subframe:frame, height:Number($('detailHeight').value), up:$('detailUp').value,
          preset:frame ? $('detailShape').value : 'auto', armored:frame && $('detailArmor').checked},
          'Separating body sections and seating joints…')
        if (data) { showPreview(); host.refresh() }
        return
      }
      const data = await act('draft', {description: $('jointDesc').value, family: $('jointFamily').value,
        source: $('jointSource').value, model: host.model()}, 'Drafting joints…')
      if (data) { showPreview(); host.refresh() }
    })
    // POST .../joints/guide with the guidance textarea and the focused object name.
    // Apply guidance. POST .../joints/guide body {text, focus}.
    // Success: {plan, changes, message}. Empty changes leaves the textarea filled.
    const guide = async () => {
      const text = $('jointText').value.trim()
      // Empty guidance: do not POST.
      if (!text) { say('Write what you want changed first.'); return }
      const data = await act('guide', {text, focus: $('jointObject').value}, 'Applying your guidance…')
      if (data && data.changes.length) { $('jointText').value = ''; showPreview() }
      if (data) host.refresh()
    }
    $('jointGuide').addEventListener('click', guide)
    // Add joint to draft. POST .../joints/edit body {op:'add', joint, object, cardinal, vertical, size_mm}.
    // Empty vertical and size become null so the backend treats them as unset.
    $('jointAdd').addEventListener('click', async () => {
      const heading = headingFromAxis($('jointAxis').value)
      const data = await act('edit', {op: 'add', joint: chosen, object: $('jointObject').value,
        cardinal: heading.cardinal, vertical: heading.vertical, size_mm: $('jointSize').value || null}, 'Adding joint…')
      if (data) showPreview()
    })
    // Preview sample. POST .../joints/sample body {joint, size_mm}. Success {path}. Opens angled and zoomed.
    $('jointSample').addEventListener('click', async () => {
      const data = await act('sample', {joint: chosen, size_mm: Number($('jointSize').value) || null}, 'Building a sample…')
      if (data) { say(`Showing a sample of the ${byId[chosen].name}.`); host.show(data.path, 'angled') }
    })
    // Draft row change. POST .../joints/edit body {op:'update', id, [k]: value or null}.
    // Cardinal empty string is kept as '' rather than null, because Center is a real heading.
    // An empty size returns the joint to the automatic size.
    $('jointRows').addEventListener('change', async e => {
      const row = e.target.closest('.jointRow'); if (!row) return
      if (e.target.dataset.pos != null) {
        const point = [...row.querySelectorAll('[data-pos]')].map(input => Number(input.value))
        if (point.length === 3 && point.every(Number.isFinite) && await act('edit', {op: 'update', id: row.dataset.id, position_mm: point}, 'Moving…')) showPreview()
        return
      }
      if (!e.target.dataset.k) return
      const k = e.target.dataset.k
      const edit = {op: 'update', id: row.dataset.id, [k]: e.target.value || null}
      if (k === 'axis') Object.assign(edit, headingFromAxis(e.target.value), {axis: undefined})
      if (k === 'size_mm' && e.target.value) edit.size_mm = Number(e.target.value)
      if (await act('edit', edit, 'Updating…')) showPreview()
    })
    // Row size buttons and remove. Size steps by 1 mm within 3 to 60. Remove posts {op:'remove', id}.
    $('jointRows').addEventListener('click', async e => {
      const row = e.target.closest('.jointRow'); if (!row) return
      const nudge = e.target.closest('[data-nudge]')
      if (nudge) {
        const point = [...row.querySelectorAll('[data-pos]')].map(input => Number(input.value))
        point[Number(nudge.dataset.nudge)] = Math.round((point[Number(nudge.dataset.nudge)] + Number(nudge.dataset.step)) * 2) / 2
        if (await act('edit', {op: 'update', id: row.dataset.id, position_mm: point}, 'Moving…')) showPreview()
        return
      }
      const step = e.target.closest('[data-size]')
      if (step) {
        const input = row.querySelector('[data-k="size_mm"]')
        const current = Number(input.value) || 8
        const size = Math.min(60, Math.max(3, Math.round((current + Number(step.dataset.size)) * 2) / 2))
        if (await act('edit', {op: 'update', id: row.dataset.id, size_mm: size}, 'Updating…')) showPreview()
        return
      }
      if (!e.target.matches('[data-remove]')) return
      if (await act('edit', {op: 'remove', id: row.dataset.id}, 'Removing…')) showPreview()
    })
    // POST .../joints/build. Empty object builds every object; otherwise one named object.
    // Build all or one object. POST .../joints/build body {object}. Empty object builds every object.
    // Success {files, notes, plan, message}. Opens files[0].
    const build = async object => {
      const data = await act('build', {object}, 'Building joints…')
      if (data && data.files.length) { host.show(data.files[0]); host.refresh() }
    }
    // Split a part. POST .../joints/edit body {op:'split', object}. Then reopen the preview.
    $('jointSplit').addEventListener('click', async e => {
      const b = e.target.closest('[data-split]'); if (!b) return
      if (await act('edit', {op: 'split', object: b.dataset.split}, 'Splitting and refitting joints…')) showPreview()
    })
    // Build all joints: empty object name.
    $('jointBuild').addEventListener('click', () => build(''))
    // Build selected object: current jointObject value.
    $('jointBuildOne').addEventListener('click', () => build($('jointObject').value))
    // Show draft: open plan.preview with the tall/flat camera choice.
    $('jointShow').addEventListener('click', showPreview)
    sync()
  }

  // Carry a click in the viewer over to the placement controls.
  // Canvas click outside pin mode. where is locate() output. Sets Direction, Vertical, and Object if the file belongs to a draft object.
  // where is locate() output; file is the viewed STL. Sets object if that file belongs to a draft object.
  function pick(where, file) {
    if (!catalog || !where) return
    $('jointAxis').value = axisOf(where.cardinal, where.vertical)
    const o = plan && plan.objects.find(o => o.file && o.file === file)
    if (o) $('jointObject').value = o.name
  }

  // preferred() is a change key for refreshModels(), not a path. Empty string means do not auto-open a draft.
  // reveal is showPreview. scene is sceneFor. adopt takes a handoff plan.
  // Public surface used by index.html. preferred() is a change key, not a file path:
  // refreshModels opens the draft when this key differs from openedDraft.
  window.u1joints = {init, sync,
    frameProfiles: () => catalog.frame_profiles,
    draft: () => host.allowed() && loadedFor === host.jobId() ? plan : null,
    edit: async body => {
      if (queue.length || pinning) throw Error('Finish pinning and apply or clear queued pins first.')
      const result = await act('edit',body,'Updating geometry…')
      if (!result) throw Error($('jointOut').textContent || 'Edit failed')
      if (body.op !== 'frame') await showPreview()
      return result.plan
    }, pick, drop, loaded, scene: sceneFor, adopt, reveal: showPreview,
    preferred: () => plan && plan.source && loadedFor === host.jobId() && host.allowed() ? loadedFor + plan.source : ''}
})()
