'use strict'

function faceNormal(xyz, offset) {
  const ax = xyz[offset], ay = xyz[offset + 1], az = xyz[offset + 2]
  const bx = xyz[offset + 3], by = xyz[offset + 4], bz = xyz[offset + 5]
  const cx = xyz[offset + 6], cy = xyz[offset + 7], cz = xyz[offset + 8]
  const ux = bx - ax, uy = by - ay, uz = bz - az
  const vx = cx - ax, vy = cy - ay, vz = cz - az
  let nx = uy * vz - uz * vy
  let ny = uz * vx - ux * vz
  let nz = ux * vy - uy * vx
  const length = Math.hypot(nx, ny, nz) || 1
  return [nx / length, ny / length, nz / length]
}

function readSTL(buffer) {
  const view = new DataView(buffer)
  const count = buffer.byteLength >= 84 ? view.getUint32(80, true) : 0
  let xyz, normals
  if (count && 84 + count * 50 === buffer.byteLength) {
    xyz = new Float32Array(count * 9)
    normals = new Float32Array(count * 9)
    for (let f = 0; f < count; f++) {
      const base = 84 + 50 * f
      let nx = view.getFloat32(base, true)
      let ny = view.getFloat32(base + 4, true)
      let nz = view.getFloat32(base + 8, true)
      for (let i = 0; i < 9; i++) xyz[9 * f + i] = view.getFloat32(base + 12 + 4 * i, true)
      if (!Number.isFinite(nx + ny + nz) || Math.hypot(nx, ny, nz) < 1e-8) {
        ;[nx, ny, nz] = faceNormal(xyz, 9 * f)
      } else {
        const length = Math.hypot(nx, ny, nz)
        nx /= length
        ny /= length
        nz /= length
      }
      for (let i = 0; i < 3; i++) {
        normals[9 * f + 3 * i] = nx
        normals[9 * f + 3 * i + 1] = ny
        normals[9 * f + 3 * i + 2] = nz
      }
    }
  } else {
    const text = new TextDecoder().decode(buffer)
    const facets = text.matchAll(/facet\s+normal\s+(\S+)\s+(\S+)\s+(\S+)([\s\S]*?)endfacet/gi)
    const values = []
    const normalValues = []
    for (const facet of facets) {
      const vertices = [...facet[4].matchAll(/\bvertex\s+(\S+)\s+(\S+)\s+(\S+)/gi)]
      if (vertices.length !== 3) continue
      for (const v of vertices) values.push(Number(v[1]), Number(v[2]), Number(v[3]))
      normalValues.push(Number(facet[1]), Number(facet[2]), Number(facet[3]))
    }
    if (!values.length) {
      const vertices = text.matchAll(/\bvertex\s+(\S+)\s+(\S+)\s+(\S+)/gi)
      for (const v of vertices) values.push(Number(v[1]), Number(v[2]), Number(v[3]))
    }
    if (!values.length || values.length % 9) throw Error('This file is not a readable STL mesh')
    xyz = new Float32Array(values)
    normals = new Float32Array(xyz.length)
    for (let f = 0; f < xyz.length / 9; f++) {
      let nx = normalValues[3 * f], ny = normalValues[3 * f + 1], nz = normalValues[3 * f + 2]
      if (!Number.isFinite(nx + ny + nz) || Math.hypot(nx, ny, nz) < 1e-8) {
        ;[nx, ny, nz] = faceNormal(xyz, 9 * f)
      } else {
        const length = Math.hypot(nx, ny, nz)
        nx /= length
        ny /= length
        nz /= length
      }
      for (let i = 0; i < 3; i++) {
        normals[9 * f + 3 * i] = nx
        normals[9 * f + 3 * i + 1] = ny
        normals[9 * f + 3 * i + 2] = nz
      }
    }
  }
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < xyz.length; i++) {
    lo[i % 3] = Math.min(lo[i % 3], xyz[i])
    hi[i % 3] = Math.max(hi[i % 3], xyz[i])
  }
  const size = hi.map((v, i) => v - lo[i])
  const center = lo.map((v, i) => (v + hi[i]) / 2)
  const mesh = {xyz, normals, lo, hi, size, center, radius: 1}
  const bounds = gridBounds(mesh)
  mesh.offset = [
    (bounds.x0 + bounds.x1) / 2 - center[0],
    (bounds.y0 + bounds.y1) / 2 - center[1],
    0,
  ]
  mesh.viewCenter = [
    (bounds.x0 + bounds.x1) / 2,
    (bounds.y0 + bounds.y1) / 2,
    center[2],
  ]
  let radius = Math.hypot(...size) / 2
  for (const x of [lo[0] + mesh.offset[0], hi[0] + mesh.offset[0], bounds.x0, bounds.x1]) {
    for (const y of [lo[1] + mesh.offset[1], hi[1] + mesh.offset[1], bounds.y0, bounds.y1]) {
      for (const z of [lo[2], hi[2], bounds.z]) {
        radius = Math.max(radius, Math.hypot(x - mesh.viewCenter[0], y - mesh.viewCenter[1], z - mesh.viewCenter[2]))
      }
    }
  }
  if (!Number.isFinite(radius) || !radius) throw Error('Invalid STL coordinates')
  mesh.radius = radius
  const draw = new Float32Array(xyz.length)
  for (let i = 0; i < xyz.length; i++) {
    draw[i] = (xyz[i] + mesh.offset[i % 3] - mesh.viewCenter[i % 3]) / radius
  }
  mesh.draw = draw
  mesh.grid = buildGrid(mesh)
  mesh.compass = buildCompass(mesh)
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

function viewOrigin(mesh) {
  return mesh.viewCenter || mesh.center
}

function projectPoint(mesh, view, zoom, width, height, x, y, z) {
  const origin = viewOrigin(mesh)
  const px = (x - origin[0]) / mesh.radius
  const py = (y - origin[1]) / mesh.radius
  const pz = (z - origin[2]) / mesh.radius
  const vx = view[0][0] * px + view[0][1] * py + view[0][2] * pz
  const vy = view[1][0] * px + view[1][1] * py + view[1][2] * pz
  const vz = view[2][0] * px + view[2][1] * py + view[2][2] * pz
  const k = viewScale(zoom, width, height)
  return [width / 2 + vx * k / 2, height / 2 - vy * k / 2, vz, x, y, z]
}

function pushLine(out, mesh, x1, y1, z1, x2, y2, z2) {
  const origin = viewOrigin(mesh)
  out.push(
    (x1 - origin[0]) / mesh.radius, (y1 - origin[1]) / mesh.radius, (z1 - origin[2]) / mesh.radius,
    (x2 - origin[0]) / mesh.radius, (y2 - origin[1]) / mesh.radius, (z2 - origin[2]) / mesh.radius,
  )
}

const U1_BED_MM = 270

function gridBounds(mesh) {
  return {
    x0: 0,
    x1: U1_BED_MM,
    y0: 0,
    y1: U1_BED_MM,
    z: mesh.lo[2] - 0.05,
  }
}

const TOP_VIEW = {yaw: 0, pitch: Math.PI / 2}
const ANGLED_VIEW = {yaw: -0.55, pitch: 0.46}
const COMPASS = ['north', 'northeast', 'east', 'southeast', 'south', 'southwest', 'west', 'northwest']

// Same convention as joint_catalog.locate: north +Y, east +X, 90 = +Z, 180 = -Z.
function locate(mesh, point) {
  const n = [0, 1, 2].map(i => (point[i] - mesh.center[i]) / Math.max(mesh.size[i] / 2, 1e-6))
  const planar = Math.hypot(n[0], n[1])
  let cardinal = ''
  if (planar > 0.3) cardinal = COMPASS[((Math.round(Math.atan2(n[0], n[1]) / (Math.PI / 4)) % 8) + 8) % 8]
  let vertical = null
  if (Math.abs(n[2]) > 0.6 && Math.abs(n[2]) >= Math.max(Math.abs(n[0]), Math.abs(n[1]))) {
    vertical = n[2] > 0 ? 90 : 180
    if (planar < 0.45) cardinal = ''
  }
  return {cardinal, vertical, label: placementLabel(cardinal, vertical)}
}

function placementLabel(cardinal, vertical) {
  if (vertical && cardinal) return `${cardinal} side of the ${vertical === 90 ? 'top' : 'bottom'} face, ${vertical}°`
  if (vertical) return vertical === 90 ? 'top face, 90° toward camera' : 'bottom face, 180° away from camera'
  return cardinal ? `${cardinal} end` : 'center'
}

function headingVector(cardinal, vertical) {
  if (Number(vertical) === 90) return [0, 0, 1]
  if (Number(vertical) === 180) return [0, 0, -1]
  const i = COMPASS.indexOf(cardinal)
  if (i < 0) return [0, 0, 1]
  return [Math.sin(i * Math.PI / 4), Math.cos(i * Math.PI / 4), 0]
}

// ---- Exploded, color-grouped view of a multi-part draft.
const hexRGB = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255)

function setScene(mesh, scene, colors) {
  const last = scene && scene[scene.length - 1]
  if (!last || scene.length < 2 || (last.start + last.count) * 9 !== mesh.xyz.length) { mesh.parts = null; return false }
  const seen = {}
  mesh.parts = scene.map(part => {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
    for (let i = part.start * 9; i < (part.start + part.count) * 9; i++) {
      lo[i % 3] = Math.min(lo[i % 3], mesh.xyz[i]); hi[i % 3] = Math.max(hi[i % 3], mesh.xyz[i])
    }
    // Parts in one group share a hue, with a slight shade change between neighbours.
    const n = seen[part.group] = (seen[part.group] || 0) + 1
    const shade = [1, 0.8, 1.15, 0.9][(n - 1) % 4]
    return {...part, lo, hi, size: hi.map((v, i) => v - lo[i]), mid: lo.map((v, i) => (v + hi[i]) / 2),
      rgb: hexRGB((colors || {})[part.group] || '#b8db73').map(v => Math.min(1, v * shade)), shift: [0, 0, 0]}
  })
  mesh.shown = new Float32Array(mesh.xyz)
  explode(mesh, 0)
  return true
}

function explode(mesh, amount) {
  if (!mesh.parts) return
  const span = Math.max(...mesh.size)
  const core = mesh.parts.filter(p => p.group === 'Core')
  const base = core.length ? core : mesh.parts
  const vol = p => p.size[0] * p.size[1] * p.size[2]
  const anchor = base.reduce((a, p) => vol(p) > vol(a) ? p : a).center
  const flat = mesh.size[2] < 0.4 * Math.max(mesh.size[0], mesh.size[1])
  const push = (from, k) => {
    const d = from.map((v, i) => v - anchor[i])
    if (flat) d[2] = 0
    const len = Math.hypot(...d)
    if (len < span * 0.03) return [0, 0, 0]
    const dir = d.map(v => v / len)
    // Sideways travel is exaggerated so limbs clear the torso.
    return dir.map((v, i) => amount * (d[i] * 0.9 + v * span * (i === 2 ? 0.12 : 0.3)))
  }
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
  for (const p of mesh.parts) {
    const axis = p.paired ? (p.size[0] >= p.size[1] ? 0 : 1) : -1
    p.axis = axis
    p.cut = axis < 0 ? 0 : p.mid[axis]
    if (axis < 0) p.sides = [push(p.center), push(p.center)]
    else {
      // Each half of a mirrored pair moves outward on its own side.
      p.sides = [-1, 1].map(sign => { const c = p.center.slice(); c[axis] = p.cut + sign * p.size[axis] * 0.35; return push(c) })
      const other = p.sides[0].map((v, i) => (v + p.sides[1][i]) / 2)
      const out = Math.max(Math.abs(p.sides[0][axis]), Math.abs(p.sides[1][axis]))
      p.sides = [-1, 1].map(sign => other.map((v, i) => i === axis ? sign * out : v))
    }
  }
  const lift = Math.max(0, ...mesh.parts.flatMap(p => p.sides.map(sh => mesh.lo[2] - (p.lo[2] + sh[2]))))
  for (const p of mesh.parts) {
    p.sides = p.sides.map(sh => [sh[0], sh[1], sh[2] + lift])
    for (let i = p.start * 9; i < (p.start + p.count) * 9; i += 9) {
      const sh = p.sides[p.axis >= 0 && mesh.xyz[i + p.axis] > p.cut ? 1 : 0]
      for (let j = 0; j < 9; j++) {
        const a = j % 3, v = mesh.shown[i + j] = mesh.xyz[i + j] + sh[a]
        mesh.draw[i + j] = (v + mesh.offset[a] - mesh.viewCenter[a]) / mesh.radius
        if (v < lo[a]) lo[a] = v
        if (v > hi[a]) hi[a] = v
      }
    }
  }
  mesh.shownSize = hi.map((v, i) => v - lo[i])
  mesh.shownMid = hi.map((v, i) => (v + lo[i]) / 2)
  mesh.dirty = true
}

function partShift(mesh, name, point) {
  const p = (mesh.parts || []).find(p => p.name === name)
  if (!p) return [0, 0, 0]
  return p.sides[p.axis >= 0 && point[p.axis] > p.cut ? 1 : 0]
}
const partAt = (mesh, tri) => (mesh.parts || []).find(p => tri >= p.start && tri < p.start + p.count) || null

function drawLabels(ctx, mesh, view, zoom, width, height) {
  ctx.font = '600 11px system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'
  const placed = []
  for (const p of mesh.parts) {
    const c = p.center.slice()
    if (p.axis >= 0) c[p.axis] = p.cut + p.size[p.axis] * 0.35
    const sh = partShift(mesh, p.name, c)
    const a = projectPoint(mesh, view, zoom, width, height, ...meshViewXYZ(mesh, ...c.map((v, i) => v + sh[i])))
    const w = ctx.measureText(p.name).width + 8
    let y = a[1]
    for (let n = 0; n < 12 && placed.some(b => Math.abs(b[0] - a[0]) < (b[2] + w) / 2 && Math.abs(b[1] - y) < 16); n++) y += 16
    placed.push([a[0], y, w])
    ctx.fillStyle = 'rgba(10,30,28,.72)'; ctx.fillRect(a[0] - w / 2, y - 8, w, 16)
    ctx.fillStyle = '#fff'; ctx.fillText(p.name, a[0], y + 0.5)
  }
}

function drawPins(ctx, mesh, pins, view, zoom, width, height) {
  const at = p => projectPoint(mesh, view, zoom, width, height, ...meshViewXYZ(mesh, p[0], p[1], p[2]))
  const reach = 34 * mesh.radius / (viewScale(zoom, width, height) / 2)
  for (const pin of pins) {
    const shift = partShift(mesh, pin.object, pin.point)
    const point = pin.point.map((v, i) => v + shift[i])
    const a = at(point), d = headingVector(pin.cardinal, pin.vertical)
    const b = at(point.map((v, i) => v + d[i] * reach))
    const color = pin.active ? '#ff8c00' : pin.queued ? '#d6336c' : pin.note ? '#3b5bdb' : '#e03131'
    const len = Math.hypot(b[0] - a[0], b[1] - a[1])
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 3
    if (pin.note) {
      // Notes carry no heading.
    } else if (len > 12) {
      const ux = (b[0] - a[0]) / len, uy = (b[1] - a[1]) / len
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke()
      ctx.beginPath(); ctx.moveTo(b[0] + ux * 8, b[1] + uy * 8)
      ctx.lineTo(b[0] - ux * 4 - uy * 6, b[1] - uy * 4 + ux * 6); ctx.lineTo(b[0] - ux * 4 + uy * 6, b[1] - uy * 4 - ux * 6); ctx.fill()
    } else {
      // Heading points along the line of sight: a ring for toward, a dashed ring for away.
      ctx.setLineDash(b[2] < a[2] ? [] : [4, 4])
      ctx.beginPath(); ctx.arc(a[0], a[1], 15, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([])
    }
    ctx.beginPath(); ctx.arc(a[0], a[1], 10, 0, Math.PI * 2); ctx.fill()
    ctx.lineWidth = 1.5; ctx.strokeStyle = '#fff'; ctx.stroke()
    ctx.fillStyle = '#fff'; ctx.font = 'bold 11px system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'
    ctx.fillText(pin.label, a[0], a[1] + 0.5)
  }
}

const LETTERS = {
  N: [[0, 0, 0, 1], [0, 1, 0.7, 0], [0.7, 0, 0.7, 1]],
  E: [[0.7, 1, 0, 1], [0, 1, 0, 0], [0, 0, 0.7, 0], [0, 0.5, 0.55, 0.5]],
  S: [[0.7, 1, 0, 1], [0, 1, 0, 0.5], [0, 0.5, 0.7, 0.5], [0.7, 0.5, 0.7, 0], [0.7, 0, 0, 0]],
  W: [[0, 1, 0.2, 0], [0.2, 0, 0.4, 0.6], [0.4, 0.6, 0.6, 0], [0.6, 0, 0.8, 1]],
}

function buildCompass(mesh) {
  const {x0, x1, y0, y1, z} = gridBounds(mesh)
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, h = 16, gap = 8
  const north = [], rest = []
  const letter = (out, key, x, y) => {
    for (const [a, b, c, d] of LETTERS[key]) {
      for (const o of [-0.5, 0, 0.5]) pushLine(out, mesh, x + (a - 0.35) * h + o, y + (b - 0.5) * h, z, x + (c - 0.35) * h + o, y + (d - 0.5) * h, z)
    }
  }
  letter(north, 'N', cx, y1 + gap + h / 2)
  letter(rest, 'S', cx, y0 - gap - h / 2)
  letter(rest, 'E', x1 + gap + h / 2, cy)
  letter(rest, 'W', x0 - gap - h / 2, cy)
  pushLine(north, mesh, cx, y1, z, cx, y1 - 14, z)
  pushLine(north, mesh, cx, y1, z, cx - 5, y1 - 7, z)
  pushLine(north, mesh, cx, y1, z, cx + 5, y1 - 7, z)
  for (const [dx, dy] of [[1, 0], [0, 1]]) pushLine(rest, mesh, cx - dx * 6, cy - dy * 6, z, cx + dx * 6, cy + dy * 6, z)
  return {north: new Float32Array(north), rest: new Float32Array(rest)}
}

function meshViewXYZ(mesh, x, y, z) {
  const offset = mesh.offset || [0, 0, 0]
  return [x + offset[0], y + offset[1], z + offset[2]]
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
  const shown = mesh.parts ? mesh.shown : mesh.xyz
  let best = null, bestZ = Infinity
  mesh.hitPart = null
  for (let i = 0; i < mesh.xyz.length; i += 9) {
    const pts = []
    for (let k = 0; k < 3; k++) {
      const viewXYZ = meshViewXYZ(mesh, shown[i + 3 * k], shown[i + 3 * k + 1], shown[i + 3 * k + 2])
      const projected = projectPoint(mesh, view, zoom, width, height, viewXYZ[0], viewXYZ[1], viewXYZ[2])
      pts.push([projected[0], projected[1], projected[2], mesh.xyz[i + 3 * k], mesh.xyz[i + 3 * k + 1], mesh.xyz[i + 3 * k + 2]])
    }
    const [a, b, c] = pts
    const den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if (Math.abs(den) < 1e-8) continue
    const w1 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / den
    const w2 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / den
    const w3 = 1 - w1 - w2
    if (w1 < 0 || w2 < 0 || w3 < 0) continue
    const z = w1 * a[2] + w2 * b[2] + w3 * c[2]
    if (z <= bestZ) {
      bestZ = z
      if (mesh.parts) mesh.hitPart = partAt(mesh, i / 9)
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
  let meshProg = null, lineProg = null, buf = null, normalBuf = null, gridBuf = null
  let meshAttrib = null, normalAttrib = null, lineAttrib = null, meshUniforms = null, lineUniforms = null
  if (gl) {
    meshProg = gl.createProgram()
    gl.attachShader(meshProg, compile(gl, gl.VERTEX_SHADER, [
      'attribute vec3 p;attribute vec3 n;uniform mat3 r;uniform vec2 scale;uniform vec3 pan;varying vec3 vn;',
      'void main(){vec3 v=r*(p-pan);vn=r*n;gl_Position=vec4(v.x*scale.x,v.y*scale.y,v.z*0.5,1.0);}',
    ].join('')))
    gl.attachShader(meshProg, compile(gl, gl.FRAGMENT_SHADER, [
      'precision mediump float;uniform vec3 color;varying vec3 vn;',
      'void main(){',
      'vec3 N=normalize(vn);',
      'vec3 key=normalize(vec3(0.38,0.62,0.78));',
      'vec3 fill=normalize(vec3(-0.58,0.18,0.42));',
      'float kd=abs(dot(N,key));',
      'float fd=abs(dot(N,fill));',
      'float rim=pow(1.0-abs(N.z),2.0);',
      'vec3 lit=color*(0.26+0.64*kd+0.22*fd)+vec3(0.10,0.14,0.08)*rim;',
      'gl_FragColor=vec4(lit,1.0);',
      '}',
    ].join('')))
    gl.linkProgram(meshProg)
    if (!gl.getProgramParameter(meshProg, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(meshProg) || 'Shader link failed')
    lineProg = gl.createProgram()
    gl.attachShader(lineProg, compile(gl, gl.VERTEX_SHADER, 'attribute vec3 p;uniform mat3 r;uniform vec2 scale;uniform vec3 pan;void main(){vec3 v=r*(p-pan);gl_Position=vec4(v.x*scale.x,v.y*scale.y,v.z*0.5,1.0);}'))
    gl.attachShader(lineProg, compile(gl, gl.FRAGMENT_SHADER, 'precision mediump float;uniform vec3 color;void main(){gl_FragColor=vec4(color,1.0);}'))
    gl.linkProgram(lineProg)
    if (!gl.getProgramParameter(lineProg, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(lineProg) || 'Shader link failed')
    buf = gl.createBuffer()
    normalBuf = gl.createBuffer()
    gridBuf = gl.createBuffer()
    meshAttrib = gl.getAttribLocation(meshProg, 'p')
    normalAttrib = gl.getAttribLocation(meshProg, 'n')
    lineAttrib = gl.getAttribLocation(lineProg, 'p')
    meshUniforms = {
      r: gl.getUniformLocation(meshProg, 'r'),
      scale: gl.getUniformLocation(meshProg, 'scale'),
      color: gl.getUniformLocation(meshProg, 'color'),
      pan: gl.getUniformLocation(meshProg, 'pan'),
    }
    lineUniforms = {
      r: gl.getUniformLocation(lineProg, 'r'),
      scale: gl.getUniformLocation(lineProg, 'scale'),
      color: gl.getUniformLocation(lineProg, 'color'),
      pan: gl.getUniformLocation(lineProg, 'pan'),
    }
  }
  function drawLines(vertices, color) {
    if (!vertices.length) return
    gl.useProgram(lineProg)
    if (meshAttrib >= 0) gl.disableVertexAttribArray(meshAttrib)
    if (normalAttrib >= 0) gl.disableVertexAttribArray(normalAttrib)
    gl.bindBuffer(gl.ARRAY_BUFFER, gridBuf)
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW)
    gl.enableVertexAttribArray(lineAttrib)
    gl.vertexAttribPointer(lineAttrib, 3, gl.FLOAT, false, 0, 0)
    gl.uniformMatrix3fv(lineUniforms.r, false, columnMajor(camera(yaw, pitch)))
    const k = viewScale(zoom, canvas.width, canvas.height)
    gl.uniform2f(lineUniforms.scale, k / canvas.width, k / canvas.height)
    gl.uniform3f(lineUniforms.color, color[0], color[1], color[2])
    gl.uniform3fv(lineUniforms.pan, pan)
    gl.drawArrays(gl.LINES, 0, vertices.length / 3)
  }
  const HOME_ZOOM = 1.12
  let mesh = null, yaw = TOP_VIEW.yaw, pitch = TOP_VIEW.pitch, zoom = HOME_ZOOM, drag = null, selected = null
  let loading = 0, pins = [], pan = [0, 0, 0], labels = true, uploaded = null
  // CPU projection uses the same panned origin as the shaders.
  const cam = () => pan.some(v => v) ? {...mesh, viewCenter: mesh.viewCenter.map((v, i) => v + pan[i] * mesh.radius)} : mesh
  function frame() {
    if (!mesh || !mesh.parts) { pan = [0, 0, 0]; return }
    pan = mesh.shownMid.map((v, i) => (v + mesh.offset[i] - mesh.viewCenter[i]) / mesh.radius)
    zoom = Math.max(0.6, Math.min(6, 1.9 * mesh.radius / Math.max(...mesh.shownSize)))
  }
  const overlay = document.createElement('canvas')
  overlay.className = 'pinLayer'
  canvas.after(overlay)
  const pinCtx = overlay.getContext('2d')
  function paintPins() {
    const width = canvas.clientWidth || canvas.width, height = canvas.clientHeight || canvas.height
    if (overlay.width !== canvas.width || overlay.height !== canvas.height) { overlay.width = canvas.width; overlay.height = canvas.height }
    pinCtx.setTransform(1, 0, 0, 1, 0, 0)
    pinCtx.clearRect(0, 0, overlay.width, overlay.height)
    if (!mesh) return
    pinCtx.setTransform(overlay.width / width, 0, 0, overlay.height / height, 0, 0)
    const view = cam()
    if (mesh.parts && labels) drawLabels(pinCtx, view, camera(yaw, pitch), zoom, width, height)
    if (pins.length) drawPins(pinCtx, view, pins, camera(yaw, pitch), zoom, width, height)
  }
  function resize() {
    const ratio = Math.min(window.devicePixelRatio || 1, 2)
    canvas.width = Math.max(1, Math.floor(canvas.clientWidth * ratio))
    canvas.height = Math.max(1, Math.floor(canvas.clientHeight * ratio))
    draw()
  }
  function draw() {
    paintPins()
    if (!mesh) return
    const view = camera(yaw, pitch)
    const color = selected ? [0.81, 0.96, 0.45] : [0.72, 0.86, 0.45]
    if (gl) {
      gl.viewport(0, 0, canvas.width, canvas.height)
      gl.clearColor(0.07, 0.16, 0.15, 1)
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
      gl.enable(gl.DEPTH_TEST)
      const k = viewScale(zoom, canvas.width, canvas.height)
      drawLines(mesh.grid.cm, [0.42, 0.68, 0.58])
      drawLines(mesh.grid.mm, [0.28, 0.48, 0.42])
      drawLines(mesh.compass.rest, [0.85, 0.92, 0.88])
      drawLines(mesh.compass.north, [1.0, 0.45, 0.35])
      gl.useProgram(meshProg)
      if (lineAttrib >= 0) gl.disableVertexAttribArray(lineAttrib)
      const fresh = uploaded !== mesh
      gl.bindBuffer(gl.ARRAY_BUFFER, buf)
      if (fresh || mesh.dirty) gl.bufferData(gl.ARRAY_BUFFER, mesh.draw, gl.STATIC_DRAW)
      gl.enableVertexAttribArray(meshAttrib)
      gl.vertexAttribPointer(meshAttrib, 3, gl.FLOAT, false, 0, 0)
      gl.bindBuffer(gl.ARRAY_BUFFER, normalBuf)
      if (fresh) gl.bufferData(gl.ARRAY_BUFFER, mesh.normals, gl.STATIC_DRAW)
      uploaded = mesh; mesh.dirty = false
      gl.uniform3fv(meshUniforms.pan, pan)
      gl.enableVertexAttribArray(normalAttrib)
      gl.vertexAttribPointer(normalAttrib, 3, gl.FLOAT, false, 0, 0)
      gl.uniformMatrix3fv(meshUniforms.r, false, columnMajor(view))
      gl.uniform2f(meshUniforms.scale, k / canvas.width, k / canvas.height)
      if (mesh.parts) {
        for (const p of mesh.parts) {
          gl.uniform3fv(meshUniforms.color, p.rgb)
          gl.drawArrays(gl.TRIANGLES, p.start * 3, p.count * 3)
        }
        return
      }
      gl.uniform3f(meshUniforms.color, color[0], color[1], color[2])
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
        const origin = viewOrigin(mesh)
        const a = projectPoint(mesh, view, zoom, width, height,
          vertices[i] * mesh.radius + origin[0],
          vertices[i + 1] * mesh.radius + origin[1],
          vertices[i + 2] * mesh.radius + origin[2])
        const b = projectPoint(mesh, view, zoom, width, height,
          vertices[i + 3] * mesh.radius + origin[0],
          vertices[i + 4] * mesh.radius + origin[1],
          vertices[i + 5] * mesh.radius + origin[2])
        ctx2d.moveTo(a[0] * sx, a[1] * sy)
        ctx2d.lineTo(b[0] * sx, b[1] * sy)
      }
      ctx2d.stroke()
    }
    const real = mesh, shown = mesh.parts ? mesh.shown : mesh.xyz
    mesh = cam()
    strokeGrid(mesh.grid.cm, '#6bad94')
    strokeGrid(mesh.grid.mm, '#477a6b')
    strokeGrid(mesh.compass.rest, '#d9ebe0')
    strokeGrid(mesh.compass.north, '#ff7359')
    for (let i = 0; i < mesh.xyz.length; i += 9) {
      const pts = [0, 1, 2].map(k => {
        const viewXYZ = meshViewXYZ(mesh, shown[i + 3 * k], shown[i + 3 * k + 1], shown[i + 3 * k + 2])
        return projectPoint(mesh, view, zoom, width, height, viewXYZ[0], viewXYZ[1], viewXYZ[2])
      })
      const nx = mesh.normals[i], ny = mesh.normals[i + 1], nz = mesh.normals[i + 2]
      const lit = 0.28 + 0.72 * Math.abs(nx * 0.38 + ny * 0.62 + nz * 0.78)
      const part = partAt(mesh, i / 9)
      faces.push({pts, z: (pts[0][2] + pts[1][2] + pts[2][2]) / 3, lit, tone: part && part.rgb.map(v => v * 255)})
    }
    mesh = real
    faces.sort((a, b) => b.z - a.z)
    ctx2d.strokeStyle = '#0b2422'
    for (const face of faces) {
      const tone = face.tone || (selected ? [206, 245, 119] : [184, 219, 115])
      ctx2d.fillStyle = `rgb(${Math.round(tone[0] * face.lit)},${Math.round(tone[1] * face.lit)},${Math.round(tone[2] * face.lit)})`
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
      const view = cam()
      const hit = hitTest(view, yaw, pitch, zoom, canvas.clientWidth, canvas.clientHeight, e.clientX - rect.left, e.clientY - rect.top)
      if (hit) {
        selected = hit
        const part = view.hitPart
        canvas.dispatchEvent(new CustomEvent('select', {detail: {hit_mm: hit.map(v => Math.round(v * 1000) / 1000),
          where: part ? locate({center: part.mid, size: part.size}, hit) : locate(mesh, hit), object: part ? part.name : ''}}))
        draw()
      }
    }
    drag = null
  })
  canvas.addEventListener('pointermove', e => {
    if (!drag) return
    yaw -= (e.clientX - drag.clientX) * 0.01
    pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, pitch - (e.clientY - drag.clientY) * 0.01))
    drag = e
    draw()
  })
  canvas.addEventListener('wheel', e => { e.preventDefault(); zoom *= Math.exp(-e.deltaY * 0.0015); draw() }, {passive: false})
  new ResizeObserver(resize).observe(canvas)
  resize()
  return {
    async load(url, scene) {
      const ticket = ++loading
      const response = await fetch(url)
      if (!response.ok) throw Error('Could not load STL')
      const bytes = await response.arrayBuffer()
      if (ticket !== loading) return null
      const next = readSTL(bytes)
      const had = mesh && mesh.parts
      mesh = next
      selected = null
      pan = [0, 0, 0]
      if (scene && setScene(mesh, scene.parts, scene.colors)) {
        explode(mesh, scene.amount)
        frame()
      } else if (had) zoom = HOME_ZOOM
      resize()
      return mesh
    },
    setExplode(amount) { if (mesh && mesh.parts) { explode(mesh, amount); frame(); draw() } },
    setLabels(on) { labels = on; paintPins() },
    setView(name, focus) {
      if (name === 'keep') return
      const view = name === 'angled' ? ANGLED_VIEW : name === 'front' ? {yaw: 0.35, pitch: 0.25} : TOP_VIEW
      yaw = view.yaw
      pitch = view.pitch
      zoom = focus && mesh ? Math.max(HOME_ZOOM, Math.min(8, 0.9 * mesh.radius / (Math.hypot(...mesh.size) / 2))) : HOME_ZOOM
      frame()
      draw()
    },
    setPins(list) { pins = list || []; paintPins() },
    mesh: () => mesh,
    selected: () => selected,
  }
}

if (typeof window !== 'undefined') window.u1markup = {readSTL, hitTest, buildGrid, initMarkupViewer, locate, placementLabel}
else module.exports = {readSTL, hitTest, buildGrid, faceNormal, camera, projectPoint, locate, TOP_VIEW, headingVector, setScene, explode}
