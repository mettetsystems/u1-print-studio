'use strict'

function readSTL(buffer) {
  const view = new DataView(buffer)
  const count = buffer.byteLength >= 84 ? view.getUint32(80, true) : 0
  let xyz
  if (count && 84 + count * 50 === buffer.byteLength) {
    xyz = new Float32Array(count * 9)
    for (let f = 0; f < count; f++) {
      for (let i = 0; i < 9; i++) xyz[9 * f + i] = view.getFloat32(96 + 50 * f + 4 * i, true)
    }
  } else {
    const text = new TextDecoder().decode(buffer)
    const vertices = text.matchAll(/\bvertex\s+(\S+)\s+(\S+)\s+(\S+)/gi)
    const values = []
    for (const v of vertices) values.push(Number(v[1]), Number(v[2]), Number(v[3]))
    if (!values.length || values.length % 9) throw Error('This file is not a readable STL mesh')
    xyz = new Float32Array(values)
  }
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < xyz.length; i++) {
    lo[i % 3] = Math.min(lo[i % 3], xyz[i])
    hi[i % 3] = Math.max(hi[i % 3], xyz[i])
  }
  const size = hi.map((v, i) => v - lo[i])
  const center = lo.map((v, i) => (v + hi[i]) / 2)
  const mesh = {xyz, lo, hi, size, center, radius: 1}
  const bounds = gridBounds(mesh)
  let radius = Math.hypot(...size) / 2
  for (const x of [lo[0], hi[0], bounds.x0, bounds.x1]) {
    for (const y of [lo[1], hi[1], bounds.y0, bounds.y1]) {
      for (const z of [lo[2], hi[2], bounds.z]) {
        radius = Math.max(radius, Math.hypot(x - center[0], y - center[1], z - center[2]))
      }
    }
  }
  if (!Number.isFinite(radius) || !radius) throw Error('Invalid STL coordinates')
  mesh.radius = radius
  const draw = new Float32Array(xyz.length)
  for (let i = 0; i < xyz.length; i++) draw[i] = (xyz[i] - center[i % 3]) / radius
  mesh.draw = draw
  mesh.grid = buildGrid(mesh)
  return mesh
}

function camera(yaw, pitch) {
  const c = Math.cos(yaw), s = Math.sin(yaw), u = Math.cos(pitch), v = Math.sin(pitch)
  return [
    [c, -s, 0],
    [v * s, v * c, u],
    [u * s, u * c, -v],
  ]
}

function columnMajor(view) {
  return new Float32Array([
    view[0][0], view[1][0], view[2][0],
    view[0][1], view[1][1], view[2][1],
    view[0][2], view[1][2], view[2][2],
  ])
}

function viewScale(zoom, width, height) {
  return Math.min(width, height) * zoom * 0.84
}

function projectPoint(mesh, view, zoom, width, height, x, y, z) {
  const px = (x - mesh.center[0]) / mesh.radius
  const py = (y - mesh.center[1]) / mesh.radius
  const pz = (z - mesh.center[2]) / mesh.radius
  const vx = view[0][0] * px + view[0][1] * py + view[0][2] * pz
  const vy = view[1][0] * px + view[1][1] * py + view[1][2] * pz
  const vz = view[2][0] * px + view[2][1] * py + view[2][2] * pz
  const k = viewScale(zoom, width, height)
  return [width / 2 + vx * k / 2, height / 2 - vy * k / 2, vz, x, y, z]
}

function snapDown(value, step) {
  const snapped = Math.floor(value / step) * step
  return snapped === 0 ? 0 : snapped
}

function snapUp(value, step) {
  const snapped = Math.ceil(value / step) * step
  return snapped === 0 ? 0 : snapped
}

function pushLine(out, mesh, x1, y1, z1, x2, y2, z2) {
  out.push(
    (x1 - mesh.center[0]) / mesh.radius, (y1 - mesh.center[1]) / mesh.radius, (z1 - mesh.center[2]) / mesh.radius,
    (x2 - mesh.center[0]) / mesh.radius, (y2 - mesh.center[1]) / mesh.radius, (z2 - mesh.center[2]) / mesh.radius,
  )
}

function gridBounds(mesh) {
  const pad = 10
  return {
    x0: snapDown(mesh.lo[0] - pad, 10),
    x1: snapUp(mesh.hi[0] + pad, 10),
    y0: snapDown(mesh.lo[1] - pad, 10),
    y1: snapUp(mesh.hi[1] + pad, 10),
    z: mesh.lo[2] - 0.05,
  }
}

function onCentimeter(value) {
  return ((value % 10) + 10) % 10 === 0
}

function buildGrid(mesh) {
  const {x0, x1, y0, y1, z} = gridBounds(mesh)
  const cm = [], mm = []
  for (let x = x0; x <= x1; x += 10) pushLine(cm, mesh, x, y0, z, x, y1, z)
  for (let y = y0; y <= y1; y += 10) pushLine(cm, mesh, x0, y, z, x1, y, z)
  for (let x = x0; x <= x1; x += 1) {
    const len = onCentimeter(x) ? 2.8 : 1.4
    pushLine(mm, mesh, x, y0, z, x, y0 + len, z)
    pushLine(mm, mesh, x, y1, z, x, y1 - len, z)
  }
  for (let y = y0; y <= y1; y += 1) {
    const len = onCentimeter(y) ? 2.8 : 1.4
    pushLine(mm, mesh, x0, y, z, x0 + len, y, z)
    pushLine(mm, mesh, x1, y, z, x1 - len, y, z)
  }
  return {cm: new Float32Array(cm), mm: new Float32Array(mm), bounds: {x0, x1, y0, y1, z}}
}

function hitTest(mesh, yaw, pitch, zoom, width, height, px, py) {
  const view = camera(yaw, pitch)
  let best = null, bestZ = -Infinity
  for (let i = 0; i < mesh.xyz.length; i += 9) {
    const pts = []
    for (let k = 0; k < 3; k++) {
      pts.push(projectPoint(mesh, view, zoom, width, height, mesh.xyz[i + 3 * k], mesh.xyz[i + 3 * k + 1], mesh.xyz[i + 3 * k + 2]))
    }
    const [a, b, c] = pts
    const den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if (Math.abs(den) < 1e-8) continue
    const w1 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / den
    const w2 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / den
    const w3 = 1 - w1 - w2
    if (w1 < 0 || w2 < 0 || w3 < 0) continue
    const z = w1 * a[2] + w2 * b[2] + w3 * c[2]
    if (z >= bestZ) {
      bestZ = z
      best = [
        w1 * a[3] + w2 * b[3] + w3 * c[3],
        w1 * a[4] + w2 * b[4] + w3 * c[4],
        w1 * a[5] + w2 * b[5] + w3 * c[5],
      ]
    }
  }
  return best
}

function compile(gl, type, source) {
  const shader = gl.createShader(type)
  gl.shaderSource(shader, source)
  gl.compileShader(shader)
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    throw Error(gl.getShaderInfoLog(shader) || 'Shader compile failed')
  }
  return shader
}

function createGL(canvas) {
  const options = {antialias: true, alpha: false, preserveDrawingBuffer: true}
  return canvas.getContext('webgl', options) || canvas.getContext('experimental-webgl', options)
}

function initMarkupViewer(canvas) {
  const gl = createGL(canvas)
  const ctx2d = gl ? null : canvas.getContext('2d')
  if (!gl && !ctx2d) throw Error('This browser cannot draw the model view')
  let prog = null, buf = null, gridBuf = null, attrib = null, uniforms = null
  if (gl) {
    prog = gl.createProgram()
    gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, 'attribute vec3 p;uniform mat3 r;uniform vec2 scale;void main(){vec3 v=r*p;gl_Position=vec4(v.x*scale.x,v.y*scale.y,v.z*0.95,1.0);}'))
    gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, 'precision mediump float;uniform vec3 color;void main(){gl_FragColor=vec4(color,1.0);}'))
    gl.linkProgram(prog)
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(prog) || 'Shader link failed')
    buf = gl.createBuffer()
    gridBuf = gl.createBuffer()
    attrib = gl.getAttribLocation(prog, 'p')
    uniforms = {
      r: gl.getUniformLocation(prog, 'r'),
      scale: gl.getUniformLocation(prog, 'scale'),
      color: gl.getUniformLocation(prog, 'color'),
    }
  }
  function drawLines(vertices, color) {
    if (!vertices.length) return
    gl.bindBuffer(gl.ARRAY_BUFFER, gridBuf)
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW)
    gl.vertexAttribPointer(attrib, 3, gl.FLOAT, false, 0, 0)
    gl.uniform3f(uniforms.color, color[0], color[1], color[2])
    gl.drawArrays(gl.LINES, 0, vertices.length / 3)
  }
  let mesh = null, yaw = -0.55, pitch = 0.46, zoom = 1, drag = null, selected = null
  function resize() {
    const ratio = Math.min(window.devicePixelRatio || 1, 1.5)
    canvas.width = Math.max(1, Math.floor(canvas.clientWidth * ratio))
    canvas.height = Math.max(1, Math.floor(canvas.clientHeight * ratio))
    draw()
  }
  function draw() {
    if (!mesh) return
    const view = camera(yaw, pitch)
    const color = selected ? [0.81, 0.96, 0.45] : [0.72, 0.86, 0.45]
    if (gl) {
      gl.viewport(0, 0, canvas.width, canvas.height)
      gl.clearColor(0.07, 0.16, 0.15, 1)
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
      gl.enable(gl.DEPTH_TEST)
      gl.useProgram(prog)
      gl.enableVertexAttribArray(attrib)
      gl.uniformMatrix3fv(uniforms.r, false, columnMajor(view))
      const k = viewScale(zoom, canvas.width, canvas.height)
      gl.uniform2f(uniforms.scale, k / canvas.width, k / canvas.height)
      drawLines(mesh.grid.cm, [0.42, 0.68, 0.58])
      drawLines(mesh.grid.mm, [0.28, 0.48, 0.42])
      gl.bindBuffer(gl.ARRAY_BUFFER, buf)
      gl.bufferData(gl.ARRAY_BUFFER, mesh.draw, gl.STATIC_DRAW)
      gl.vertexAttribPointer(attrib, 3, gl.FLOAT, false, 0, 0)
      gl.uniform3f(uniforms.color, color[0], color[1], color[2])
      gl.drawArrays(gl.TRIANGLES, 0, mesh.draw.length / 3)
      return
    }
    ctx2d.setTransform(1, 0, 0, 1, 0, 0)
    ctx2d.fillStyle = '#123632'
    ctx2d.fillRect(0, 0, canvas.width, canvas.height)
    const faces = []
    const width = canvas.clientWidth || canvas.width
    const height = canvas.clientHeight || canvas.height
    const sx = canvas.width / width, sy = canvas.height / height
    function strokeGrid(vertices, color) {
      ctx2d.strokeStyle = color
      ctx2d.beginPath()
      for (let i = 0; i < vertices.length; i += 6) {
        const a = projectPoint(mesh, view, zoom, width, height,
          vertices[i] * mesh.radius + mesh.center[0],
          vertices[i + 1] * mesh.radius + mesh.center[1],
          vertices[i + 2] * mesh.radius + mesh.center[2])
        const b = projectPoint(mesh, view, zoom, width, height,
          vertices[i + 3] * mesh.radius + mesh.center[0],
          vertices[i + 4] * mesh.radius + mesh.center[1],
          vertices[i + 5] * mesh.radius + mesh.center[2])
        ctx2d.moveTo(a[0] * sx, a[1] * sy)
        ctx2d.lineTo(b[0] * sx, b[1] * sy)
      }
      ctx2d.stroke()
    }
    strokeGrid(mesh.grid.cm, '#6bad94')
    strokeGrid(mesh.grid.mm, '#477a6b')
    for (let i = 0; i < mesh.xyz.length; i += 9) {
      const pts = [0, 1, 2].map(k => projectPoint(mesh, view, zoom, width, height, mesh.xyz[i + 3 * k], mesh.xyz[i + 3 * k + 1], mesh.xyz[i + 3 * k + 2]))
      faces.push({pts, z: (pts[0][2] + pts[1][2] + pts[2][2]) / 3})
    }
    faces.sort((a, b) => a.z - b.z)
    ctx2d.fillStyle = selected ? '#cef577' : '#b8db73'
    ctx2d.strokeStyle = '#0b2422'
    for (const face of faces) {
      ctx2d.beginPath()
      ctx2d.moveTo(face.pts[0][0] * sx, face.pts[0][1] * sy)
      ctx2d.lineTo(face.pts[1][0] * sx, face.pts[1][1] * sy)
      ctx2d.lineTo(face.pts[2][0] * sx, face.pts[2][1] * sy)
      ctx2d.closePath()
      ctx2d.fill()
      ctx2d.stroke()
    }
  }
  canvas.addEventListener('pointerdown', e => { canvas.setPointerCapture(e.pointerId); drag = e })
  canvas.addEventListener('pointerup', e => {
    if (drag && Math.hypot(e.clientX - drag.clientX, e.clientY - drag.clientY) < 5 && mesh) {
      const rect = canvas.getBoundingClientRect()
      const hit = hitTest(mesh, yaw, pitch, zoom, canvas.clientWidth, canvas.clientHeight, e.clientX - rect.left, e.clientY - rect.top)
      if (hit) {
        selected = hit
        canvas.dispatchEvent(new CustomEvent('select', {detail: {hit_mm: hit.map(v => Math.round(v * 1000) / 1000)}}))
        draw()
      }
    }
    drag = null
  })
  canvas.addEventListener('pointermove', e => {
    if (!drag) return
    yaw -= (e.clientX - drag.clientX) * 0.01
    pitch += (e.clientY - drag.clientY) * 0.01
    drag = e
    draw()
  })
  canvas.addEventListener('wheel', e => { e.preventDefault(); zoom *= Math.exp(-e.deltaY * 0.0015); draw() }, {passive: false})
  new ResizeObserver(resize).observe(canvas)
  resize()
  return {
    async load(url) {
      const response = await fetch(url)
      if (!response.ok) throw Error('Could not load STL')
      mesh = readSTL(await response.arrayBuffer())
      selected = null
      resize()
      return mesh
    },
    mesh: () => mesh,
    selected: () => selected,
  }
}

if (typeof window !== 'undefined') window.u1markup = {readSTL, hitTest, buildGrid, initMarkupViewer}
else module.exports = {readSTL, hitTest, buildGrid}
