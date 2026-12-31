// Shared CPU and pod monitor. Keep the last successful sample when a request fails.
(function () {
  const clock = timestamp => timestamp ? new Date(timestamp).toLocaleTimeString() : 'Never'
  function services(data, cpu) {
    const rows = []
    const add = (name, state, text, key) =>
      rows.push({name, state, text, checked: (data.checked?.[key] || 0) * 1000})
    if (cpu) {
      add('AI endpoint', data.error ? 'Setup' : 'Configured',
        data.error || data.model + ' · ' + data.endpoint + ' · Connection tested on request')
    } else {
      const model = data.model?.selected
      add('AI endpoint', model ? (model.remote ? 'Configured' : 'Ready') : 'Offline',
        model?.model || 'No endpoint found. Check your model service or provider settings.', 'model')
      const pipeline = data.pipeline || {}, image = data.image || {}, gpu = data.gpu || {}
      add('Pipeline', !pipeline.service ? 'Offline' : pipeline.route?.ready && pipeline.route.hardware_ok !== false ? 'Ready' : 'Limited',
        pipeline.error || pipeline.route?.reason || 'Run make pipeline to start the service.', 'pipeline')
      add('Image service', !image.service ? 'Offline' : image.last_error ? 'Error' : image.busy ? 'Busy' : 'Ready',
        [image.model, image.backend, image.error || image.last_error ||
          (image.service ? (image.loaded ? 'loaded' : 'offloaded') : 'Run make image.')].filter(Boolean).join(' · '), 'image')
      const metrics = image.metrics
      if (image.service && metrics && Number.isFinite(metrics.generation_seconds)) {
        const peak = Number.isFinite(metrics.peak_vram_mib) ? metrics.peak_vram_mib + ' MiB peak VRAM' : 'VRAM unavailable'
        add('Last draft', 'Ready', [image.profile, 'Load ' + metrics.load_seconds + 's',
          'Generate ' + metrics.generation_seconds + 's', peak].filter(Boolean).join(' · '), 'image')
      }
      add('GPU coordinator', gpu.service ? 'Ready' : 'Offline',
        gpu.error || (gpu.service ? 'Owner · ' + (gpu.owner || 'idle') : 'Run make gpu-coord.'), 'gpu')
    }
    const servers = data.servers || data.mcp || []
    if (!servers.length) add('MCP', 'Offline', 'No tool servers responded. Check make doctor.', 'mcp')
    for (const s of servers) {
      const missing = {blender:'Blender missing. Run make setup-blender.', freecad:'FreeCAD missing. Run make setup-freecad.',
        orca:'Slicer missing. Support ranking still works.'}
      const state = !s.ok ? 'Offline' : s.error ? 'Error' : s.available === false ? 'Limited' : 'Ready'
      const text = s.error || (state === 'Limited' ? (cpu ? missing[s.name] : 'Application unavailable inside pod.') :
        [s.runtime, (s.tools || []).length + ' tools'].filter(Boolean).join(' · '))
      add('MCP · ' + s.name, state, text, 'mcp')
    }
    return rows
  }

  function create(element, retry) {
    element.innerHTML = `<div class="healthBar">
      <button type="button" class="healthToggle" aria-expanded="false" aria-controls="healthRows">Service status</button>
      <span class="healthSummary" role="status"></span>
      <span class="healthTime"></span>
      <button type="button" class="healthRetry">Check now</button>
      </div><div class="healthAlerts" role="alert"></div><div id="healthRows" hidden></div>`
    const find = selector => element.querySelector(selector)
    const toggle = find('.healthToggle'), rows = find('#healthRows'), button = find('.healthRetry')
    const channels = new Map()
    let snapshot = [], lastAlert = '', lastRows = ''
    toggle.onclick = () => {
      rows.hidden = !rows.hidden
      toggle.setAttribute('aria-expanded', String(!rows.hidden))
      render()
    }
    button.onclick = () => retry()
    function update(name, state, text, delay) {
      const now = Date.now(), old = channels.get(name)
      const checked = ['Error','Checking'].includes(state) ? old?.checked : now
      channels.set(name, {name, state, text, checked, started: now, due: delay ? now + delay : 0})
      render()
    }
    function render() {
      const checks = Array.from(channels.values(), item => {
        if (document.hidden || item.state === 'Error') return item
        const deadline = item.due || (item.state === 'Checking' ? item.started : 0)
        if (!deadline || Date.now() <= deadline + 8000) return item
        return {...item, state:'Delayed', text:'Waiting for a response. Previous readings may be stale.'}
      })
      const all = [...checks, ...snapshot]
      const errors = all.filter(r => r.state === 'Offline' || r.state === 'Error')
      const limited = all.filter(r => r.state === 'Limited' || r.state === 'Setup' || r.state === 'Delayed')
      const status = channels.get('Status poll')
      const progress = channels.get('Progress poll')
      const polling = status?.state === 'Checking'
      button.disabled = polling
      const warnings = [...errors, ...limited]
      const text = warnings.map(r => r.name + ' — ' + r.text).join('\n')
      if (lastAlert !== text) {
        find('.healthAlerts').textContent = text
        lastAlert = text
      }
      element.dataset.level = errors.length ? 'error' : limited.length ? 'warning' : 'ok'
      const label = errors.length ? errors.length + ' failing' : limited.length ? limited.length + ' limited' :
        polling ? 'Checking…' : 'Checks passed'
      const summary = find('.healthSummary')
      if (summary.textContent !== label) summary.textContent = label
      const cadence = checks.filter(c => c.due).map(c => {
        const seconds = Math.ceil((c.due - Date.now())/1000)
        return c.name.split(' ')[0] + (c.state === 'Error' ? ' retry' : '') + (seconds > 0 ? ' in ' + seconds + 's' : ' due')
      })
      find('.healthTime').textContent = [
        document.hidden ? 'Polling paused' : polling ? 'Checking services…' : cadence.join(' · '),
        'Last status ' + clock(status?.checked),
        progress && 'Progress ' + clock(progress.checked)
      ].filter(Boolean).join('  ·  ')
      if (!rows.hidden) {
        const signature = JSON.stringify(all)
        if (signature === lastRows) return
        lastRows = signature
        rows.replaceChildren()
        for (const item of all) {
          const row = document.createElement('div')
          row.className = 'healthRow'
          row.dataset.state = item.state
          for (const value of [item.name, item.state, item.text, item.checked ? clock(item.checked) : '—']) {
            const cell = document.createElement('span')
            cell.textContent = value
            row.append(cell)
          }
          rows.append(row)
        }
      }
    }
    setInterval(() => { if (!document.hidden) render() }, 1000)
    document.addEventListener('visibilitychange', render)
    update('Status poll', 'Checking', 'Loading services')
    return {
      update,
      snapshot(data, desktop, delay) {
        snapshot = services(data, desktop)
        update('Status poll', 'Ready', desktop ? 'Every 30s · MCP discovery cached for 5 min' :
          'Every 5s · Model discovery cached for 60s, MCP for 5 min', delay)
      },
      clear(name) { channels.delete(name); render() }
    }
  }
  if (typeof module !== 'undefined') module.exports = {services, create}
  else window.StudioHealth = {create}
})()
