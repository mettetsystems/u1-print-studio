'use strict'
// Generation settings drawer. The form is built from the schema served by
// GET /api/settings (gen_settings.py), so new knobs need no UI changes here.
// Every edit is saved immediately and applies to the next run.
;(function () {
  const $ = id => document.getElementById(id)
  const esc = v => String(v == null ? '' : v).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]))
  let data = null, queue = Promise.resolve(), pending = 0
  const open = new Set()

  const value = (g, f) => (data.values[g] || {})[f.key] ?? f.default
  const changed = (g, f) => (data.values[g] || {})[f.key] !== undefined
  const autoLabel = (g, f) => { const a = ((data.auto || {})[g] || {})[f.key]; return a ? `Auto (${a})` : 'Auto' }

  function control(g, f) {
    const v = value(g, f), id = `set-${g}-${f.key}`, attrs = `id="${id}" data-g="${g}" data-k="${f.key}"`
    if (f.type === 'choice') {
      const opts = (f.auto ? [`<option value="">${autoLabel(g, f)}</option>`] : [])
        .concat(f.options.map(o => `<option value="${esc(o)}"${o === v ? ' selected' : ''}>${esc(o)}</option>`))
      return `<select ${attrs}>${opts.join('')}</select>`
    }
    if (f.type === 'text') return `<textarea ${attrs} rows="2" maxlength="800" placeholder="Default">${esc(v)}</textarea>`
    const num = `<input type="number" ${attrs} min="${f.min}" max="${f.max}" step="${f.type === 'seed' ? 1 : f.step}" value="${v ?? ''}" placeholder="${f.auto ? 'Auto' : ''}">`
    if (f.type === 'seed') return `<div class="setRow">${num}<button type="button" class="quiet" data-dice title="Random seed" aria-label="Random seed">🎲</button></div>`
    return `<div class="setRow"><input type="range" data-range min="${f.min}" max="${f.max}" step="${f.step}" value="${v ?? f.min}" aria-label="${esc(f.label)}">${num}</div>`
  }

  function render() {
    $('settingsBody').innerHTML = data.groups.map(g => { return `<details class="setNode" data-node="${g.id}"${open.has(g.id) ? ' open' : ''}>
        <summary><span>${esc(g.title)}</span><em></em></summary>
        <p class="hint">${esc(g.note)}</p>
        ${g.fields.map(f => `<div class="setField" title="${esc(f.help)}">
          <div class="setHead"><label for="set-${g.id}-${f.key}">${esc(f.label)}</label>
          <button type="button" data-undo title="Reset to default" aria-label="Reset ${esc(f.label)}">↺</button></div>
          ${control(g.id, f)}<small>${esc(f.help)}</small></div>`).join('')}
        <button type="button" class="quiet" data-reset="${g.id}">Reset ${esc(g.title)}</button>
      </details>`
    }).join('')
    sync()
  }

  // Update values in place so focus and in-progress clicks survive a save.
  function sync() {
    let total = 0
    for (const g of data.groups) {
      const node = document.querySelector(`[data-node="${g.id}"]`), n = Object.keys(data.values[g.id] || {}).length
      total += n
      node.querySelector('em').textContent = n ? `${n} changed` : ''
      node.querySelector('[data-reset]').disabled = !n
      for (const f of g.fields) {
        const input = $(`set-${g.id}-${f.key}`), field = input.closest('.setField'), v = value(g.id, f) ?? ''
        if (input.value !== String(v) && !(input === document.activeElement && pending > 0)) input.value = v
        const range = field.querySelector('[data-range]')
        if (range) { range.value = v === '' ? f.min : v; range.classList.toggle('auto', v === '') }
        field.classList.toggle('changed', changed(g.id, f))
        field.querySelector('[data-undo]').hidden = !changed(g.id, f)
      }
    }
    $('settingsOpen').textContent = total ? `⚙ Settings (${total})` : '⚙ Settings'
  }

  function say(text, bad) { $('settingsOut').textContent = text; $('settingsOut').classList.toggle('bad', Boolean(bad)) }

  // Saves run one at a time so quick edits cannot overwrite each other.
  function post(body, done) {
    pending++
    queue = queue.then(async () => {
      try {
        const r = await fetch('/api/settings', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)})
        const next = await r.json()
        if (next.error) say(next.error, true)
        else { data = next; say(done || 'Saved. Applies to the next run.') }
      } catch (err) { say('Could not save settings. ' + err.message, true) }
      pending--
      sync()
    })
    return queue
  }
  const set = (g, k, v) => post({values: {[g]: {[k]: v}}})

  function show(group) {
    if (group) { open.clear(); open.add(group) }
    else if (!open.size) open.add(document.getElementById('cadWorkspace').hidden ? 'image' : 'llm')
    render()
    $('settings').showModal()
    $('settings').scrollTop = 0
    const node = document.querySelector('.setNode[open]')
    if (group && node && node.previousElementSibling) node.scrollIntoView({block: 'start'})
  }

  async function init() {
    data = await (await fetch('/api/settings')).json()
    $('settingsPresets').innerHTML = data.presets.map(p => `<button type="button" class="quiet" data-preset="${esc(p)}">${esc(p)}</button>`).join('')
    render()
    $('settingsOpen').addEventListener('click', () => show())
    document.querySelectorAll('[data-settings]').forEach(b => b.addEventListener('click', () => show(b.dataset.settings)))
    $('settingsClose').addEventListener('click', () => $('settings').close())
    // A click on the backdrop lands on the dialog element itself.
    $('settings').addEventListener('click', e => { if (e.target === $('settings')) $('settings').close() })
    $('settingsPresets').addEventListener('click', e => {
      const b = e.target.closest('[data-preset]')
      if (b) post({preset: b.dataset.preset}, `${b.dataset.preset} preset applied.`)
    })
    const body = $('settingsBody')
    body.addEventListener('toggle', e => { const n = e.target.dataset && e.target.dataset.node; if (n) e.target.open ? open.add(n) : open.delete(n) }, true)
    body.addEventListener('input', e => {
      const row = e.target.closest('.setRow'); if (!row) return
      const range = row.querySelector('[data-range]'), num = row.querySelector('[type=number]')
      if (!range) return
      if (e.target === range) num.value = range.value
      else if (num.value !== '') range.value = num.value
    })
    body.addEventListener('change', e => {
      const field = e.target.closest('.setField'); if (!field) return
      const input = field.querySelector('[data-k]')
      set(input.dataset.g, input.dataset.k, e.target.value)
    })
    body.addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return
      if (b.dataset.reset) return post({reset: b.dataset.reset}, 'Reset to defaults.')
      const input = b.closest('.setField').querySelector('[data-k]')
      if (b.hasAttribute('data-undo')) set(input.dataset.g, input.dataset.k, null)
      if (b.hasAttribute('data-dice')) set(input.dataset.g, input.dataset.k, Math.floor(Math.random() * 2147483647))
    })
    $('settingsExport').addEventListener('click', () => {
      const a = document.createElement('a')
      a.href = URL.createObjectURL(new Blob([JSON.stringify(data.values, null, 2)], {type: 'application/json'}))
      a.download = 'u1-settings.json'; a.click(); URL.revokeObjectURL(a.href)
    })
    $('settingsImport').addEventListener('click', () => $('settingsFile').click())
    $('settingsFile').addEventListener('change', async e => {
      const file = e.target.files[0]; e.target.value = ''
      if (!file) return
      let values
      try { values = JSON.parse(await file.text()) } catch (_) { return say('That file is not valid JSON.', true) }
      // Clear everything first so the import replaces the current setup.
      const full = Object.fromEntries(data.groups.map(g => [g.id, {...Object.fromEntries(g.fields.map(f => [f.key, null])), ...(values[g.id] || {})}]))
      post({values: full}, 'Settings imported.')
    })
  }
  init().catch(() => { $('settingsOpen').hidden = true })
})()
