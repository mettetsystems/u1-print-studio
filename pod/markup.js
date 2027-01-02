// WebGL 2 (with a 2D fallback) STL viewer for the U1 studio.
// Served by pod/app.py at GET /markup.js. The inline script in index.html
// calls initMarkupViewer on #modelView, then load() fetches STL bytes from
// GET /download/{path}. joints.js supplies an optional exploded scene and
// pin overlays; this file never talks to /api/joints itself.
// Coordinate frames used throughout:
//   STL mm: the file's own X/Y/Z, assumed millimetres.
//   Bed mm: STL mm plus mesh.offset, which recenters XY onto the 270 mm U1 bed.
//   View units: (bed mm - viewCenter) / radius, so the camera math is scale-free.
//   Screen px: orthographic projection of view units, Y flipped for canvas.
// Axes: +X is right, +Y is away on the top view, +Z is up.
// The same frame is north +Y and east +X in the joint catalog.
'use strict'
// 'use strict' so accidental globals in the viewer fail loudly during development.

// Unit face normal from three vertices packed as 9 floats starting at offset.
// Inputs: xyz array, start index of the first vertex. Output: [nx, ny, nz].
// Degenerate triangles (zero cross product) return a unit vector along +X-ish
// because length is forced to 1; callers treat that as a last-resort normal.
// Used by readSTL when a stored normal is missing, NaN, or near zero.
// Offset is the first of nine floats: Ax Ay Az Bx By Bz Cx Cy Cz.
function faceNormal(xyz, offset) {
  const ax = xyz[offset], ay = xyz[offset + 1], az = xyz[offset + 2]
  const bx = xyz[offset + 3], by = xyz[offset + 4], bz = xyz[offset + 5]
  const cx = xyz[offset + 6], cy = xyz[offset + 7], cz = xyz[offset + 8]
  // Unpack the three vertices. Binary STL stores them as little-endian float32.
  // Edge vectors from vertex A; the cross product is the un-normalized normal.
  const ux = bx - ax, uy = by - ay, uz = bz - az
  const vx = cx - ax, vy = cy - ay, vz = cz - az
  let nx = uy * vz - uz * vy
  let ny = uz * vx - ux * vz
  let nz = ux * vy - uy * vx
  // length || 1 avoids divide-by-zero on a degenerate triangle; the result is then a unit vector.
  const length = Math.hypot(nx, ny, nz) || 1
  return [nx / length, ny / length, nz / length]
}

// Parse a binary or ASCII STL ArrayBuffer into a drawable mesh.
// Input: ArrayBuffer of the file. Output: mesh object with xyz, normals,
// bounds, offset, viewCenter, radius, draw, grid and compass.
// Side effects: none. Throws if the file is not a readable STL or has
// non-finite coordinates. Binary is chosen only when the 80-byte header
// plus 4-byte count plus 50 bytes per facet matches the buffer length.
// Binary detection is exact: 84 + 50*count must equal byteLength. A binary file whose
// header happens to start with 'solid' still takes this path when the length matches.
// ASCII files that fail the length check fall through to the text parser.
function readSTL(buffer) {
  const view = new DataView(buffer)
  // Files shorter than 84 bytes cannot be binary STL; count stays 0 and ASCII is tried.
  // Binary STL stores the triangle count as a little-endian uint32 at byte 80.
  const count = buffer.byteLength >= 84 ? view.getUint32(80, true) : 0
  // Length match: treat as binary even if the 80-byte header looks like ASCII text.
  let xyz, normals
    // xyz and normals are packed as 9 floats per triangle, matching the GPU attribute layout.
  if (count && 84 + count * 50 === buffer.byteLength) {
    xyz = new Float32Array(count * 9)
    normals = new Float32Array(count * 9)
      // Facet layout: normal xyz, then three vertices, then a uint16 attribute that is ignored.
    for (let f = 0; f < count; f++) {
      // Each binary facet is 50 bytes: 12-byte normal, 36-byte vertices, 2-byte attribute.
      const base = 84 + 50 * f
      let nx = view.getFloat32(base, true)
      let ny = view.getFloat32(base + 4, true)
      let nz = view.getFloat32(base + 8, true)
      // Copy the nine vertex floats. The stored normal is handled separately below.
      for (let i = 0; i < 9; i++) xyz[9 * f + i] = view.getFloat32(base + 12 + 4 * i, true)
      // Many exporters write a zero or NaN normal; rebuild it from the winding.
      // Zero or non-finite normals are common in exported STLs; rebuild from winding.
      if (!Number.isFinite(nx + ny + nz) || Math.hypot(nx, ny, nz) < 1e-8) {
        ;[nx, ny, nz] = faceNormal(xyz, 9 * f)
        // Stored normal is usable; normalize it because some files write un-normalized values.
      } else {
        const length = Math.hypot(nx, ny, nz)
        nx /= length
        ny /= length
        nz /= length
      }
      // Flat shading: the same face normal is written onto all three vertices.
      // Repeat the face normal onto all three vertices so the GPU can light flat.
      for (let i = 0; i < 3; i++) {
        normals[9 * f + 3 * i] = nx
        normals[9 * f + 3 * i + 1] = ny
        normals[9 * f + 3 * i + 2] = nz
      }
    }
  } else {
    // ASCII or unrecognized binary: decode the whole buffer as text.
    // ASCII path: match facet ... endfacet blocks, then fall back to bare vertices.
    const text = new TextDecoder().decode(buffer)
    // Prefer facet blocks so the stored normal can be kept when it is valid.
    const facets = text.matchAll(/facet\s+normal\s+(\S+)\s+(\S+)\s+(\S+)([\s\S]*?)endfacet/gi)
    const values = []
    const normalValues = []
    for (const facet of facets) {
      const vertices = [...facet[4].matchAll(/\bvertex\s+(\S+)\s+(\S+)\s+(\S+)/gi)]
      // A facet that does not have exactly three vertices is skipped rather than aborting the file.
      if (vertices.length !== 3) continue
      for (const v of vertices) values.push(Number(v[1]), Number(v[2]), Number(v[3]))
      normalValues.push(Number(facet[1]), Number(facet[2]), Number(facet[3]))
    }
    // Some ASCII files omit facet headers; collect every vertex triple instead.
    // No facet blocks: some writers emit only vertex lines. Group them later in nines.
    if (!values.length) {
      const vertices = text.matchAll(/\bvertex\s+(\S+)\s+(\S+)\s+(\S+)/gi)
      for (const v of vertices) values.push(Number(v[1]), Number(v[2]), Number(v[3]))
    }
    // Empty or not a multiple of 9 floats: not a triangle mesh.
    if (!values.length || values.length % 9) throw Error('This file is not a readable STL mesh')
    xyz = new Float32Array(values)
    normals = new Float32Array(xyz.length)
    // Same normal repair as the binary path. Missing facet normals become NaN and get rebuilt.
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
  // Bounds in the file's own millimetres, before bed centering.
  // Axis-aligned bounds in STL millimetres, used for size, center and locate().
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < xyz.length; i++) {
    lo[i % 3] = Math.min(lo[i % 3], xyz[i])
    hi[i % 3] = Math.max(hi[i % 3], xyz[i])
  }
  // size and center feed locate(), explode() and the camera radius.
  const size = hi.map((v, i) => v - lo[i])
  const center = lo.map((v, i) => (v + hi[i]) / 2)
  const mesh = {xyz, normals, lo, hi, size, center, radius: 1}
  // gridBounds is the 270 mm U1 bed; offset recenters the mesh XY onto that bed.
  const bounds = gridBounds(mesh)
  // Shift XY so the mesh bbox center lands on the bed center (135, 135). Z is unchanged.
  mesh.offset = [
    (bounds.x0 + bounds.x1) / 2 - center[0],
    (bounds.y0 + bounds.y1) / 2 - center[1],
    0,
  ]
  // viewCenter XY is the bed center; Z is the mesh mid-height so orbit stays around the model.
  // Camera looks at the bed center in XY and the mesh mid-height in Z.
  mesh.viewCenter = [
    (bounds.x0 + bounds.x1) / 2,
    (bounds.y0 + bounds.y1) / 2,
    center[2],
  ]
  // Radius starts as half the bbox diagonal, then grows to include bed corners
  // so the 270 mm grid stays inside the default framing.
  // Walk mesh corners and bed corners so the default framing includes the 270 mm grid.
  let radius = Math.hypot(...size) / 2
  for (const x of [lo[0] + mesh.offset[0], hi[0] + mesh.offset[0], bounds.x0, bounds.x1]) {
    for (const y of [lo[1] + mesh.offset[1], hi[1] + mesh.offset[1], bounds.y0, bounds.y1]) {
      for (const z of [lo[2], hi[2], bounds.z]) {
        radius = Math.max(radius, Math.hypot(x - mesh.viewCenter[0], y - mesh.viewCenter[1], z - mesh.viewCenter[2]))
      }
    }
  }
  // Non-finite or zero radius means the coordinates cannot be framed.
  if (!Number.isFinite(radius) || !radius) throw Error('Invalid STL coordinates')
  mesh.radius = radius
  // GPU/CPU draw buffer: bed-centered, then normalized by radius into view units.
  // draw is what WebGL uploads: bed-centered view units, independent of model size.
  const draw = new Float32Array(xyz.length)
  for (let i = 0; i < xyz.length; i++) {
    draw[i] = (xyz[i] + mesh.offset[i % 3] - mesh.viewCenter[i % 3]) / radius
  }
  mesh.draw = draw
  // Grid and compass are built in the same view-unit frame as draw.
  mesh.grid = buildGrid(mesh)
  mesh.compass = buildAxes(mesh)
  return mesh
}

// ---- Camera, projection and view-unit helpers.
// yaw rotates around world Z. pitch rotates around camera X after yaw.
// Row 0 is screen-right, row 1 is screen-up, row 2 is camera depth (larger Z is farther in this convention's hit test: smaller Z is closer).
// 3x3 rotation that takes view-unit world coordinates into camera space.
// Inputs: yaw (radians, around world Z) and pitch (radians, around camera X).
// Output: row-major 3x3. Row 0 is screen-right, row 1 is screen-up, row 2 is depth.
// Top view (yaw 0, pitch PI/2) maps +X to screen right and +Y to screen up.
// camera() is called every draw, hitTest, projectPoint and setView. It allocates a new 3x3 each time.
function camera(yaw, pitch) {
  // Precompute the four trig values used by the three rows.
  const c = Math.cos(yaw), s = Math.sin(yaw), u = Math.cos(pitch), v = Math.sin(pitch)
  return [
    // Row 0: yaw only. Pitch does not tilt screen-right.
    [c, -s, 0],
    // Row 1: screen-up mixes yawed XY with pitch so a top view maps +Y to screen up.
    [v * s, v * c, u],
    // Row 2: depth. Top view (pitch PI/2) looks down -Z in camera space after the sign on v.
    [u * s, u * c, -v],
  ]
}

// Pack a row-major 3x3 into the column-major Float32Array WebGL expects.
// Input: camera() matrix. Output: 9-float array. No side effects.
// WebGL uniformMatrix3fv expects column-major. camera() returns row-major, so this transposes.
function columnMajor(view) {
  return new Float32Array([
    view[0][0], view[1][0], view[2][0],
    view[0][1], view[1][1], view[2][1],
    view[0][2], view[1][2], view[2][2],
  ])
}

// Pixel length of one view-unit radius at the current zoom.
// Inputs: zoom factor, canvas width and height in the same units as the caller.
// 0.84 leaves a margin so the framed radius does not touch the canvas edges at HOME_ZOOM.
// min(width, height) keeps the model circular on a wide canvas.
// Output: scalar. 0.84 leaves a margin so the framed radius does not touch the edges.
function viewScale(zoom, width, height) {
  return Math.min(width, height) * zoom * 0.84
}

// Point the camera looks at, in bed millimetres. Falls back to the STL bbox center.
// viewCenter is set by readSTL. Older mesh objects without it fall back to the STL bbox center.
function viewOrigin(mesh) {
  return mesh.viewCenter || mesh.center
}

// Orthographic project a bed-mm point onto the canvas.
// Inputs: mesh, camera matrix, zoom, canvas size, bed-mm x/y/z.
// Output: [screenX, screenY, depth, originalX, originalY, originalZ].
// Screen Y is flipped so +camera-up goes toward the top of the canvas.
// The last three values are a pass-through of the inputs, used by hitTest.
// Used by hitTest, drawLabels, drawPins and the 2D grid stroke.
// Returns screen x/y, camera depth, then the original bed-mm inputs for callers that need them.
function projectPoint(mesh, view, zoom, width, height, x, y, z) {
  // Convert bed mm to view units around the camera origin.
  const origin = viewOrigin(mesh)
  const px = (x - origin[0]) / mesh.radius
  const py = (y - origin[1]) / mesh.radius
  const pz = (z - origin[2]) / mesh.radius
  // Apply the camera matrix. vx/vy are screen axes; vz is depth.
  const vx = view[0][0] * px + view[0][1] * py + view[0][2] * pz
  const vy = view[1][0] * px + view[1][1] * py + view[1][2] * pz
  const vz = view[2][0] * px + view[2][1] * py + view[2][2] * pz
  // viewScale is split across width/2 and height/2 because clip space is -1..1.
  // Screen Y is flipped: canvas Y grows downward, camera Y grows upward.
  const k = viewScale(zoom, width, height)
  return [width / 2 + vx * k / 2, height / 2 - vy * k / 2, vz, x, y, z]
}

// Append one line segment in view units to a growing number array.
// Inputs: output array, mesh, two bed-mm endpoints. Side effect: mutates out.
// Grid and compass builders emit bed-mm endpoints; this converts them to view units.
function pushLine(out, mesh, x1, y1, z1, x2, y2, z2) {
  const origin = viewOrigin(mesh)
  out.push(
    (x1 - origin[0]) / mesh.radius, (y1 - origin[1]) / mesh.radius, (z1 - origin[2]) / mesh.radius,
    (x2 - origin[0]) / mesh.radius, (y2 - origin[1]) / mesh.radius, (z2 - origin[2]) / mesh.radius,
  )
}

// Nominal Snapmaker U1 bed is 270 x 270 mm. Grid and compass are drawn on this square.
// U1_BED_MM is the nominal Snapmaker U1 bed. Grid, compass and bed centering all use this square.
const U1_BED_MM = 270

// Bed rectangle in millimetres. z sits 0.05 mm below the mesh so the grid
// does not z-fight the first layer. mesh is used only for that Z.
// z is 0.05 mm below the mesh floor so the grid does not z-fight the first layer.
// XY is always 0..270 regardless of mesh size; offset later centers the mesh on that bed.
function gridBounds(mesh) {
  return {
    x0: 0,
    x1: U1_BED_MM,
    y0: 0,
    y1: U1_BED_MM,
    z: mesh.lo[2] - 0.05,
  }
}

// TOP_VIEW looks straight down. ANGLED_VIEW is the image-pipeline default after a mesh arrives.
// Default cameras. Top looks straight down; angled is the image-pipeline default.
const TOP_VIEW = {yaw: 0, pitch: Math.PI / 2}
const ANGLED_VIEW = {yaw: -0.55, pitch: 0.46}
// Eight compass names, starting at north and stepping 45 degrees toward east.
const COMPASS = ['north', 'northeast', 'east', 'southeast', 'south', 'southwest', 'west', 'northwest']

// Same convention as joint_catalog.locate: north +Y, east +X, 90 = +Z, 180 = -Z.
// Name the side of an object that a surface point lies on.
// Inputs: mesh-like {center, size}, point in the same frame as center.
// Output: {cardinal, vertical, label}. planar > 0.3 of the half-extent
// is required before a compass name is assigned; |nz| > 0.6 and dominant
// over XY names the top (90) or bottom (180) face.
// point and mesh.center must be in the same frame. Canvas clicks pass STL mm and the mesh (or part) bbox.
// n is the offset from center divided by half-extent, so 1 is the bbox face.
function locate(mesh, point) {
  // Half-extent floor 1e-6 avoids divide-by-zero on a degenerate axis.
  const n = [0, 1, 2].map(i => (point[i] - mesh.center[i]) / Math.max(mesh.size[i] / 2, 1e-6))
  const planar = Math.hypot(n[0], n[1])
  // planar is the XY radius in that normalized space.
  let cardinal = ''
  // atan2(east, north) so 0 is north and the angle increases toward east.
  // atan2(east, north): 0 is north, positive toward east. Round to the nearest 45 degree sector.
  if (planar > 0.3) cardinal = COMPASS[((Math.round(Math.atan2(n[0], n[1]) / (Math.PI / 4)) % 8) + 8) % 8]
  let vertical = null
  // Top or bottom wins only when |nz| is both large and at least as large as the XY components.
  if (Math.abs(n[2]) > 0.6 && Math.abs(n[2]) >= Math.max(Math.abs(n[0]), Math.abs(n[1]))) {
    vertical = n[2] > 0 ? 90 : 180
    // Near the pole, drop the compass name so the label is just top or bottom.
    if (planar < 0.45) cardinal = ''
  }
  return {cardinal, vertical, label: `${placementLabel(cardinal, vertical)} · ${axisOffsetLabel(mesh.center, point)} mm`}
}

// Human-readable placement string for locate() and pin notes.
// Inputs: cardinal name or '', vertical 90/180/null. Output: label string.
// The viewer shows this as an axis heading: +X, -X, +Y, -Y, +Z or -Z.
function placementLabel(cardinal, vertical) {
  if (Number(vertical) === 90) return '+Z'
  if (Number(vertical) === 180) return '-Z'
  const axis = {east: '+X', west: '-X', north: '+Y', south: '-Y',
    northeast: '+X +Y', northwest: '-X +Y', southeast: '+X -Y', southwest: '-X -Y'}
  return axis[cardinal] || 'center'
}

// Offset of a surface point from the part center, labelled on X, Y and Z.
function axisOffsetLabel(center, point) {
  return ['X', 'Y', 'Z'].map((name, i) => {
    const delta = point[i] - center[i]
    return `${name} ${delta >= 0 ? '+' : ''}${delta.toFixed(1)}`
  }).join(', ')
}

// Pin arrows use this unit vector. Vertical 90/180 override any compass name.
// Unknown cardinals default to +Z so a pin still has a defined heading.
// Unit heading in STL/bed XY for a pin arrow. Vertical 90/180 win over compass.
// Unknown cardinals default to +Z so a pin still has a defined direction.
function headingVector(cardinal, vertical) {
  if (Number(vertical) === 90) return [0, 0, 1]
  if (Number(vertical) === 180) return [0, 0, -1]
  const i = COMPASS.indexOf(cardinal)
  if (i < 0) return [0, 0, 1]
  return [Math.sin(i * Math.PI / 4), Math.cos(i * Math.PI / 4), 0]
}

// Exploded multi-part view. joints.js sceneFor() supplies parts and catalog.groups colors.
// ---- Exploded, color-grouped view of a multi-part draft.
// Parse #rrggbb into 0..1 RGB. Input: hex string. Output: [r, g, b].
// Hex is #rrggbb from catalog.groups. Output channels are 0..1 for WebGL uniforms.
const hexRGB = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255)

// Attach a multi-part scene to a loaded mesh so explode() can move groups.
// Inputs: mesh from readSTL, scene array of {start, count, name, group, ...},
// colors map of group name to hex. Output: true if the scene covers the mesh.
// Side effects: sets mesh.parts, mesh.shown, and runs explode(mesh, 0).
// Rejects scenes with fewer than 2 parts or a triangle range that does not
// match mesh.xyz, because a single-part STL should stay a plain viewer mesh.
// scene parts must cover the mesh exactly: last.start+last.count triangles times 9 floats.
// Fewer than two parts returns false so a single-object preview stays a plain mesh.
function setScene(mesh, scene, colors) {
  // Reject and clear mesh.parts so a stale scene cannot linger after a failed attach.
  const last = scene && scene[scene.length - 1]
  if (!last || (last.start + last.count) * 9 !== mesh.xyz.length ||
      scene.some((p,i)=>!Number.isInteger(p.count) || p.count < 1 ||
        p.start !== (i ? scene[i-1].start + scene[i-1].count : 0))) {
    mesh.parts = null
    mesh.blocks = null
    return false
  }
  // seen counts parts per group so neighbouring parts of the same group get different shades.
  const seen = {}
  mesh.parts = scene.map(part => {
    // Per-part bbox in STL mm, used for labels, explode pairing and locate() on click.
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
    for (let i = part.start * 9; i < (part.start + part.count) * 9; i++) {
      lo[i % 3] = Math.min(lo[i % 3], mesh.xyz[i]); hi[i % 3] = Math.max(hi[i % 3], mesh.xyz[i])
    }
    // Parts in one group share a hue, with a slight shade change between neighbours.
    // Shade cycle 1, 0.8, 1.15, 0.9. rgb is clamped to 1 after shading.
    const n = seen[part.group] = (seen[part.group] || 0) + 1
    const shade = [1, 0.8, 1.15, 0.9][(n - 1) % 4]
    return {...part, lo, hi, size: hi.map((v, i) => v - lo[i]), mid: lo.map((v, i) => (v + hi[i]) / 2),
      rgb: hexRGB((colors || {})[part.group] || '#b8db73').map(v => Math.min(1, v * shade)), shift: [0, 0, 0]}
  })
  // shown starts as a copy of xyz; explode() writes the offset vertices into it.
  mesh.shown = new Float32Array(mesh.xyz)
  // amount 0 still computes sides and lift so labels and pins have a defined shift.
  explode(mesh, 0)
  return true
}

// Offset each part away from the largest Core (or largest overall) part.
// Input: mesh with parts, amount in 0..1.5 from the Explode slider.
// Side effects: writes mesh.shown, mesh.draw, shownSize, shownMid, dirty.
// Flat assemblies (Z span < 40% of XY) keep Z fixed so parts slide on the bed.
// amount comes from the Explode slider, 0..1.5. 0 still runs so shown matches xyz plus lift.
function explode(mesh, amount) {
  // Plain meshes have no parts; explode is a no-op.
  if (!mesh.parts) return
  // span is the longest assembled axis, used as the explode distance scale.
  const span = Math.max(...mesh.size)
  // Prefer Core parts as the explode base; if none, every part can be the anchor.
  const core = mesh.parts.filter(p => p.group === 'Core')
  const base = core.length ? core : mesh.parts
  // Bounding-box volume used only to pick the explode anchor.
  // Largest bbox volume among the base parts becomes the anchor.
  const vol = p => p.size[0] * p.size[1] * p.size[2]
  // Flat if Z span is under 40% of the larger XY span: keep parts sliding on the bed.
  // Anchor is the bbox center of the largest core part, not the assembly center.
  const anchor = base.reduce((a, p) => vol(p) > vol(a) ? p : a).center
  const flat = mesh.size[2] < 0.4 * Math.max(mesh.size[0], mesh.size[1])
  // Offset vector from a part center (or a paired-half sample) away from the explode anchor.
    // Vector from the explode anchor to the sample point.
  const push = (from, k) => {
    const d = from.map((v, i) => v - anchor[i])
    // Flat assemblies ignore Z so exploded parts stay on the original floor plane.
    if (flat) d[2] = 0
    const len = Math.hypot(...d)
    // Parts already near the anchor stay put so the torso does not jitter.
    // Parts already near the anchor stay put so the torso does not jitter.
    if (len < span * 0.03) return [0, 0, 0]
    const dir = d.map(v => v / len)
    // 0.9 of the true offset plus an extra sideways push (0.3 XY, 0.12 Z) so limbs clear the torso.
    // Sideways travel is exaggerated so limbs clear the torso.
    return dir.map((v, i) => amount * (d[i] * 0.9 + v * span * (i === 2 ? 0.12 : 0.3)))
  }
  // Track exploded bounds for frame() after the offsets are applied.
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
  for (const p of mesh.parts) {
    // paired parts are one STL holding both sides; split on the longer XY axis.
    // A mirrored pair is one STL holding both sides; split it on the longer XY axis.
    const axis = p.paired ? (p.size[0] >= p.size[1] ? 0 : 1) : -1
    p.axis = axis
    // Unpaired: both sides slots hold the same push from the part center.
    p.cut = axis < 0 ? 0 : p.mid[axis]
    if (axis < 0 && p.explode_mm) {
      const offset = p.explode_mm.map(v => v * amount)
      p.sides = [offset, offset.slice()]
    } else if (axis < 0) p.sides = [push(p.center), push(p.center)]
      // Sample each half 35% of the part size out from the cut, then push that sample.
    else {
      // Each half of a mirrored pair moves outward on its own side.
      // Average the two pushes, then force equal-and-opposite travel on the split axis.
      p.sides = [-1, 1].map(sign => { const c = p.center.slice(); c[axis] = p.cut + sign * p.size[axis] * 0.35; return push(c) })
      const other = p.sides[0].map((v, i) => (v + p.sides[1][i]) / 2)
      const out = Math.max(Math.abs(p.sides[0][axis]), Math.abs(p.sides[1][axis]))
      p.sides = [-1, 1].map(sign => other.map((v, i) => i === axis ? sign * out : v))
    }
  }
  // lift is how far the lowest exploded vertex would drop below the original floor.
  // After exploding, lift the whole assembly so no part drops below the original floor.
  const lift = Math.max(0, ...mesh.parts.flatMap(p => p.sides.map(sh => mesh.lo[2] - (p.lo[2] + sh[2]))))
    // Add lift to every side so no exploded part sits below the original mesh floor.
  for (const p of mesh.parts) {
    p.sides = p.sides.map(sh => [sh[0], sh[1], sh[2] + lift])
    // Walk this part's triangles. Paired parts pick side 1 when the first vertex is past the cut.
    for (let i = p.start * 9; i < (p.start + p.count) * 9; i += 9) {
      const sh = p.sides[p.axis >= 0 && mesh.xyz[i + p.axis] > p.cut ? 1 : 0]
      for (let j = 0; j < 9; j++) {
      // shown gets exploded STL mm; draw gets the same point in bed-centered view units.
        const a = j % 3, v = mesh.shown[i + j] = mesh.xyz[i + j] + sh[a]
        mesh.draw[i + j] = (v + mesh.offset[a] - mesh.viewCenter[a]) / mesh.radius
        if (v < lo[a]) lo[a] = v
        if (v > hi[a]) hi[a] = v
      }
    }
  }
  // shownSize/shownMid feed frame() so the exploded assembly fills the view.
  mesh.shownSize = hi.map((v, i) => v - lo[i])
  mesh.shownMid = hi.map((v, i) => (v + lo[i]) / 2)
  // dirty tells draw() to re-upload mesh.draw on the next WebGL frame.
  mesh.blocks = null
  mesh.dirty = true
}

// Explode offset for a named part at a given STL-mm point.
// Paired parts pick the side of the cut that contains the point.
// Output: [dx, dy, dz] in STL mm, or zeros if the part is unknown.
// Pins and labels call this so they follow the exploded part. Unknown name returns zeros.
function partShift(mesh, name, point) {
  const p = (mesh.parts || []).find(p => p.name === name)
  if (!p) return [0, 0, 0]
  return p.sides[p.axis >= 0 && point[p.axis] > p.cut ? 1 : 0]
}
// Find the scene part that owns triangle index tri, or null for a plain mesh.
// Triangle index tri is i/9 in the packed xyz buffer. Null means a plain mesh.
const partAt = (mesh, tri) => (mesh.parts || []).find(p => tri >= p.start && tri < p.start + p.count) || null

// Draw part-name chips on the 2D overlay, nudged down when they overlap.
// Inputs: 2D context, mesh (possibly with panned viewCenter), camera, zoom, size.
// Side effects: paints ctx. Uses exploded centers so labels follow the parts.
// Overlay labels. mesh may already have a panned viewCenter from cam().
// Overlapping chips are nudged down by 16 px, up to 12 times.
function drawLabels(ctx, mesh, view, zoom, width, height) {
  ctx.font = '600 11px system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'
  const placed = []
    // Label anchor: part center, or 35% out on the split axis for a paired part.
  for (const p of mesh.parts) {
    const c = p.center.slice()
    if (p.axis >= 0) c[p.axis] = p.cut + p.size[p.axis] * 0.35
    // Apply explode shift, then bed-center, then project to CSS pixels.
    const sh = partShift(mesh, p.name, c)
    const a = projectPoint(mesh, view, zoom, width, height, ...meshViewXYZ(mesh, ...c.map((v, i) => v + sh[i])))
    const w = ctx.measureText(p.name).width + 8
    // Collision: similar X and within 16 px Y. Nudge down and retry.
    let y = a[1]
    for (let n = 0; n < 12 && placed.some(b => Math.abs(b[0] - a[0]) < (b[2] + w) / 2 && Math.abs(b[1] - y) < 16); n++) y += 16
    placed.push([a[0], y, w])
    // Dark chip behind white text so names stay readable on the green mesh.
    ctx.fillStyle = 'rgba(10,30,28,.72)'; ctx.fillRect(a[0] - w / 2, y - 8, w, 16)
    ctx.fillStyle = '#fff'; ctx.fillText(p.name, a[0], y + 0.5)
  }
}

// Draw numbered pins and heading arrows on the overlay canvas.
// Inputs: ctx, mesh, pin list from joints.js, camera, zoom, canvas size.
// Colors: orange active queued, magenta queued, blue note, red applied joint.
// reach converts 34 screen pixels back into millimetres so arrows stay readable.
// pins come from joints.js paintPins(): {point, object, cardinal, vertical, label, note, queued, active}.
// Colors: orange active queued, magenta queued, blue note, red applied joint.
function drawPins(ctx, mesh, pins, view, zoom, width, height) {
  // Project an STL-mm point after adding the bed-centering offset.
  const at = p => projectPoint(mesh, view, zoom, width, height, ...meshViewXYZ(mesh, p[0], p[1], p[2]))
  // 34 CSS pixels converted back to millimetres so arrows stay a readable length at any zoom.
  const reach = 34 * mesh.radius / (viewScale(zoom, width, height) / 2)
  for (const pin of pins) {
    // Shift the pin with its exploded part, then project the pin and a point along the heading.
    const shift = partShift(mesh, pin.object, pin.point)
    const point = pin.point.map((v, i) => v + shift[i])
    const a = at(point), d = headingVector(pin.cardinal, pin.vertical)
    const b = at(point.map((v, i) => v + d[i] * reach))
    // Color priority: active, queued, note, applied joint.
    const color = pin.active ? '#ff8c00' : pin.queued ? '#d6336c' : pin.note ? '#3b5bdb' : '#e03131'
    const len = Math.hypot(b[0] - a[0], b[1] - a[1])
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 3
      // Notes have no heading arrow.
    if (pin.note) {
    // Arrow only when the projected heading is longer than 12 px; otherwise it is along the view axis.
      // Notes carry no heading.
    } else if (len > 12) {
      const ux = (b[0] - a[0]) / len, uy = (b[1] - a[1]) / len
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke()
      ctx.beginPath(); ctx.moveTo(b[0] + ux * 8, b[1] + uy * 8)
      ctx.lineTo(b[0] - ux * 4 - uy * 6, b[1] - uy * 4 + ux * 6); ctx.lineTo(b[0] - ux * 4 + uy * 6, b[1] - uy * 4 - ux * 6); ctx.fill()
    } else {
      // Toward camera: solid ring. Away: dashed ring. Depth compare uses projected vz.
      // Heading points along the line of sight: a ring for toward, a dashed ring for away.
      ctx.setLineDash(b[2] < a[2] ? [] : [4, 4])
      ctx.beginPath(); ctx.arc(a[0], a[1], 15, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([])
    }
    // Filled disc, white outline, white label.
    ctx.beginPath(); ctx.arc(a[0], a[1], 10, 0, Math.PI * 2); ctx.fill()
    ctx.lineWidth = 1.5; ctx.strokeStyle = '#fff'; ctx.stroke()
    ctx.fillStyle = '#fff'; ctx.font = 'bold 11px system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'
    ctx.fillText(pin.label, a[0], a[1] + 0.5)
  }
}

// Stroke segments for the axis letters, in a 0..1 box later scaled to 12 mm.
const LETTERS = {
  X: [[0, 0, 0.7, 1], [0, 1, 0.7, 0]],
  Y: [[0, 1, 0.35, 0.5], [0.7, 1, 0.35, 0.5], [0.35, 0.5, 0.35, 0]],
  Z: [[0, 1, 0.7, 1], [0.7, 1, 0, 0], [0, 0, 0.7, 0]],
}

// Build an XYZ triad at the middle of the plate. Each axis is 28 mm long
// and carries its letter at the tip. The renderer paints X, Y and Z separately.
function buildAxes(mesh) {
  const {x0, x1, y0, y1, z} = gridBounds(mesh)
  const origin = [(x0 + x1) / 2, (y0 + y1) / 2, z]
  const length = 28
  const axes = {x: [], y: [], z: []}
  const tip = {x: [origin[0] + length, origin[1], origin[2]],
    y: [origin[0], origin[1] + length, origin[2]],
    z: [origin[0], origin[1], origin[2] + length]}
  const letter = (out, key, at) => {
    for (const [a, b, c, d] of LETTERS[key]) {
      for (const o of [-0.4, 0, 0.4]) {
        pushLine(out, mesh, at[0] + (a - 0.35) * 12 + o, at[1] + (b - 0.5) * 12, at[2],
          at[0] + (c - 0.35) * 12 + o, at[1] + (d - 0.5) * 12, at[2])
      }
    }
  }
  pushLine(axes.x, mesh, ...origin, ...tip.x)
  pushLine(axes.y, mesh, ...origin, ...tip.y)
  pushLine(axes.z, mesh, ...origin, ...tip.z)
  letter(axes.x, 'X', [tip.x[0] + 8, tip.x[1], tip.x[2]])
  letter(axes.y, 'Y', [tip.y[0], tip.y[1] + 8, tip.y[2]])
  letter(axes.z, 'Z', [tip.z[0], tip.z[1], tip.z[2] + 8])
  return {x: new Float32Array(axes.x), y: new Float32Array(axes.y), z: new Float32Array(axes.z)}
}

// Convert STL mm to bed mm by adding the centering offset. Z is unchanged.
// STL mm to bed mm. offset is [dx, dy, 0] from readSTL. Missing offset is treated as zero.
function meshViewXYZ(mesh, x, y, z) {
  const offset = mesh.offset || [0, 0, 0]
  return [x + offset[0], y + offset[1], z + offset[2]]
}

// True when a millimetre coordinate lands on a 10 mm grid line.
// Double modulo keeps the test well-defined if a coordinate is negative.
// The double modulo keeps negatives well-defined, though the bed starts at 0.
function onCentimeter(value) {
  return ((value % 10) + 10) % 10 === 0
}

// Build 10 mm grid lines and 1 mm edge ticks as view-unit line buffers.
// Ticks on centimetre marks are longer (2.8 mm vs 1.4 mm) so the bed reads as a ruler.
// 10 mm lines go in grid.cm. 1 mm edge ticks go in grid.mm, longer on centimetre marks.
function buildGrid(mesh) {
  const {x0, x1, y0, y1, z} = gridBounds(mesh)
  // Vertical and horizontal 10 mm lines covering the full bed.
  const cm = [], mm = []
  for (let x = x0; x <= x1; x += 10) pushLine(cm, mesh, x, y0, z, x, y1, z)
  for (let y = y0; y <= y1; y += 10) pushLine(cm, mesh, x0, y, z, x1, y, z)
  // Bottom and top edge ticks. Centimetre ticks are 2.8 mm, others 1.4 mm.
  for (let x = x0; x <= x1; x += 1) {
    const len = onCentimeter(x) ? 2.8 : 1.4
    pushLine(mm, mesh, x, y0, z, x, y0 + len, z)
    pushLine(mm, mesh, x, y1, z, x, y1 - len, z)
  }
  // Left and right edge ticks, same lengths.
  for (let y = y0; y <= y1; y += 1) {
    const len = onCentimeter(y) ? 2.8 : 1.4
    pushLine(mm, mesh, x0, y, z, x0 + len, y, z)
    pushLine(mm, mesh, x1, y, z, x1 - len, y, z)
  }
  return {cm: new Float32Array(cm), mm: new Float32Array(mm), bounds: {x0, x1, y0, y1, z}}
}

// CPU ray-free pick: project every triangle and keep the closest hit under (px, py).
// Inputs: mesh, yaw, pitch, zoom, canvas CSS size, pointer in CSS pixels.
// Output: STL-mm [x, y, z] of the hit, or null. Side effect: sets mesh.hitPart.
// Projection uses exploded shown positions, but the returned point is the
// original STL coordinate so pins stay in model space after the explode slider moves.
// CPU pick: no GPU readback. Every triangle is projected; the closest screen hit wins.
// Projection uses exploded shown positions. The returned point is original STL mm so pins stay in model space.
// Contiguous triangle blocks allow cheap orthographic rejection without
// copying the vertex buffer. Rebuild only when geometry or explode changes.
function pickBlocks(xyz) {
  const blocks = []
  for (let start = 0; start < xyz.length; start += 9*128) {
    const end = Math.min(xyz.length, start+9*128)
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
    for (let i=start; i<end; i++) {
      const j = i%3
      lo[j] = Math.min(lo[j], xyz[i])
      hi[j] = Math.max(hi[j], xyz[i])
    }
    blocks.push({start, end, mid: lo.map((v,i)=>(v+hi[i])/2), half: lo.map((v,i)=>(hi[i]-v)/2)})
  }
  return blocks
}

function candidateBlocks(mesh, view, zoom, width, height, px, py) {
  const shown = mesh.parts ? mesh.shown : mesh.xyz
  if (!mesh.blocks) mesh.blocks = pickBlocks(shown)
  const k = viewScale(zoom,width,height)/(2*mesh.radius)
  const a = view.map(row=>row.map(v=>Math.abs(v)*k))
  const extent = (r,h)=>r[0]*h[0]+r[1]*h[1]+r[2]*h[2]
  return mesh.blocks.filter(({mid,half})=>{
    const [x,y] = projectPoint(mesh, view, zoom, width, height,
      ...meshViewXYZ(mesh,...mid))
    return Math.abs(px-x)<=extent(a[0],half)+1e-6 && Math.abs(py-y)<=extent(a[1],half)+1e-6
  })
}

function hitTest(mesh, yaw, pitch, zoom, width, height, px, py) {
  const view = camera(yaw, pitch)
  // shown is exploded vertices when parts exist, otherwise the original xyz.
  const shown = mesh.parts ? mesh.shown : mesh.xyz
  let best = null, bestZ = Infinity
  mesh.hitPart = null
  for (const block of candidateBlocks(mesh, view, zoom, width, height, px, py))
  for (let i = block.start; i < block.end; i += 9) {
    if (mesh.only && !mesh.only.has(partAt(mesh, i / 9)?.name)) continue
    const pts = []
    // Project exploded bed-mm positions, but keep original STL xyz in slots 3..5 for the returned hit.
    for (let k = 0; k < 3; k++) {
      const viewXYZ = meshViewXYZ(mesh, shown[i + 3 * k], shown[i + 3 * k + 1], shown[i + 3 * k + 2])
      const projected = projectPoint(mesh, view, zoom, width, height, viewXYZ[0], viewXYZ[1], viewXYZ[2])
      pts.push([projected[0], projected[1], projected[2], mesh.xyz[i + 3 * k], mesh.xyz[i + 3 * k + 1], mesh.xyz[i + 3 * k + 2]])
    }
    const [a, b, c] = pts
    // Barycentric test in screen space. Skip edge-on triangles with a tiny area.
    // Barycentric denominator is twice the signed screen area. Tiny area means the triangle is edge-on.
    const den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if (Math.abs(den) < 1e-8) continue
    // w1/w2/w3 are barycentric weights of the pointer in screen space.
    const w1 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / den
    const w2 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / den
    const w3 = 1 - w1 - w2
    // Outside the triangle.
    if (w1 < 0 || w2 < 0 || w3 < 0) continue
    const z = w1 * a[2] + w2 * b[2] + w3 * c[2]
    // Interpolated camera depth. Smaller vz is closer in this camera convention.
    // Smaller camera-space Z is closer. Ties keep the later triangle.
    // <= so a later triangle wins a depth tie.
    if (z <= bestZ) {
      bestZ = z
      // Record which scene part owns this triangle, for locate() on click.
      if (mesh.parts) mesh.hitPart = partAt(mesh, i / 9)
      // Interpolate original STL coordinates, not the exploded shown positions.
      best = [
        w1 * a[3] + w2 * b[3] + w3 * c[3],
        w1 * a[4] + w2 * b[4] + w3 * c[4],
        w1 * a[5] + w2 * b[5] + w3 * c[5],
      ]
    }
  }
  return best
}

// Compile one WebGL shader. Throws with the info log on failure.
// compile() is used for both mesh and line programs. Failure throws with the GL info log.
function compile(gl, type, source) {
  const shader = gl.createShader(type)
  gl.shaderSource(shader, source)
  gl.compileShader(shader)
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    throw Error(gl.getShaderInfoLog(shader) || 'Shader compile failed')
  }
  return shader
}

// Prefer a WebGL 1 context. preserveDrawingBuffer keeps the last frame readable.
// WebGL 1 is enough for this viewer. preserveDrawingBuffer keeps the last frame readable.
// Tries 'webgl' then 'experimental-webgl'. Returns null if both fail, and init falls back to 2D.
function createGL(canvas) {
  const options = {antialias: true, alpha: false, preserveDrawingBuffer: true}
  return canvas.getContext('webgl', options) || canvas.getContext('experimental-webgl', options)
}

// Create the interactive viewer bound to a canvas.
// Input: canvas element. Output: {load, setExplode, setLabels, setView, setPins, mesh, selected}.
// Side effects: compiles shaders, inserts an overlay canvas, listens for pointer/wheel/resize.
// Bound to #modelView. Returns {load, setExplode, setLabels, setView, setPins, mesh, selected}.
// load() fetches the STL URL. No /api routes are called from this file.
// load() fetches the STL URL (typically /download/...). No other API routes.
function initMarkupViewer(canvas) {
  // Prefer WebGL. 2D is the fallback when createGL returns null.
  const gl = createGL(canvas)
  const ctx2d = gl ? null : canvas.getContext('2d')
  // Neither context: the studio writes this error into #modelInfo.
  if (!gl && !ctx2d) throw Error('This browser cannot draw the model view')
  let meshProg = null, lineProg = null, buf = null, normalBuf = null, gridBuf = null
  let meshAttrib = null, normalAttrib = null, lineAttrib = null, meshUniforms = null, lineUniforms = null
  // Shader compile and buffer setup only on the WebGL path.
  if (gl) {
    // Mesh program: rotate view-unit positions, light with two keys plus a rim.
    // Shader source stays uncommented; the GLSL lives in the string literals below.
    // Mesh vertex shader: rotate (p - pan), pass the rotated normal, orthographic scale.
    // Fragment shader: two key lights, abs() so back faces stay lit, plus a rim term.
    // Shader source stays uncommented inside the string literals.
    meshProg = gl.createProgram()
    gl.attachShader(meshProg, compile(gl, gl.VERTEX_SHADER, [
      'attribute vec3 p;attribute vec3 n;uniform mat3 r;uniform vec2 scale;uniform vec3 pan;uniform mat3 linear,normalMat;uniform vec3 shift;uniform vec4 clip;varying vec3 vn;varying float cut;',
      'void main(){vec3 v=r*(linear*p+shift-pan);vn=r*normalMat*n;cut=dot(clip,vec4(p,1.));gl_Position=vec4(v.x*scale.x,v.y*scale.y,v.z*0.5,1.0);}',
    ].join('')))
    gl.attachShader(meshProg, compile(gl, gl.FRAGMENT_SHADER, [
      'precision mediump float;uniform vec3 color;uniform float opacity;varying vec3 vn;varying float cut;',
      'void main(){',
      'if(cut>0.)discard;vec3 N=normalize(vn);',
      'vec3 key=normalize(vec3(0.38,0.62,0.78));',
      'vec3 fill=normalize(vec3(-0.58,0.18,0.42));',
      'float kd=abs(dot(N,key));',
      'float fd=abs(dot(N,fill));',
      'float rim=pow(1.0-abs(N.z),2.0);',
      'vec3 lit=color*(0.26+0.64*kd+0.22*fd)+vec3(0.10,0.14,0.08)*rim;',
      'gl_FragColor=vec4(lit,opacity);',
      '}',
    ].join('')))
    gl.linkProgram(meshProg)
    if (!gl.getProgramParameter(meshProg, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(meshProg) || 'Shader link failed')
    // Line program shares the same camera uniforms; color is flat, no lighting.
    // Line program for the grid and compass: same camera, flat color, no lighting.
    lineProg = gl.createProgram()
    gl.attachShader(lineProg, compile(gl, gl.VERTEX_SHADER, 'attribute vec3 p;uniform mat3 r;uniform vec2 scale;uniform vec3 pan;void main(){vec3 v=r*(p-pan);gl_Position=vec4(v.x*scale.x,v.y*scale.y,v.z*0.5,1.0);}'))
    gl.attachShader(lineProg, compile(gl, gl.FRAGMENT_SHADER, 'precision mediump float;uniform vec3 color;void main(){gl_FragColor=vec4(color,1.0);}'))
    gl.linkProgram(lineProg)
    if (!gl.getProgramParameter(lineProg, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(lineProg) || 'Shader link failed')
    // buf/normalBuf hold the mesh. gridBuf is reused for every line buffer.
    buf = gl.createBuffer()
    normalBuf = gl.createBuffer()
    gridBuf = gl.createBuffer()
    meshAttrib = gl.getAttribLocation(meshProg, 'p')
    normalAttrib = gl.getAttribLocation(meshProg, 'n')
    lineAttrib = gl.getAttribLocation(lineProg, 'p')
    meshUniforms = {
      linear: gl.getUniformLocation(meshProg,'linear'),
      normal: gl.getUniformLocation(meshProg,'normalMat'),
      shift: gl.getUniformLocation(meshProg,'shift'),
      clip: gl.getUniformLocation(meshProg,'clip'),
      opacity: gl.getUniformLocation(meshProg,'opacity'),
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
  // Upload a view-unit line buffer and draw it with the current camera and pan.
  // Input: Float32Array of xyz pairs, RGB 0..1. Side effects: GPU buffer and draw call.
  // Skip empty buffers. Disable mesh attributes so the line program does not read stale pointers.
  function drawLines(vertices, color) {
    if (!vertices.length) return
    gl.useProgram(lineProg)
    if (meshAttrib >= 0) gl.disableVertexAttribArray(meshAttrib)
    if (normalAttrib >= 0) gl.disableVertexAttribArray(normalAttrib)
    gl.bindBuffer(gl.ARRAY_BUFFER, gridBuf)
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW)
    gl.enableVertexAttribArray(lineAttrib)
    gl.vertexAttribPointer(lineAttrib, 3, gl.FLOAT, false, 0, 0)
    // Camera, scale and pan match the mesh program so grid and mesh stay aligned.
    gl.uniformMatrix3fv(lineUniforms.r, false, columnMajor(camera(yaw, pitch)))
    const k = viewScale(zoom, canvas.width, canvas.height)
    gl.uniform2f(lineUniforms.scale, k / canvas.width, k / canvas.height)
    gl.uniform3f(lineUniforms.color, color[0], color[1], color[2])
    gl.uniform3fv(lineUniforms.pan, pan)
    gl.drawArrays(gl.LINES, 0, vertices.length / 3)
  }
  // HOME_ZOOM 1.12 is slightly closer than 1 so the framed radius still has a margin from 0.84.
  // Viewer camera state. HOME_ZOOM is the framed default after load or setView.
  // mesh is the loaded readSTL result. drag is the last pointerdown event while orbiting.
  const HOME_ZOOM = 1.12
  // loading is a ticket so a stale fetch cannot replace a newer mesh. uploaded tracks the GPU mesh object.
  let mesh = null, yaw = TOP_VIEW.yaw, pitch = TOP_VIEW.pitch, zoom = HOME_ZOOM, drag = null, selected = null
  let loading = 0, pins = [], pan = [0, 0, 0], labels = true, uploaded = null
  // CPU projection uses the same panned origin as the shaders.
  // pan is view units. Multiplying by radius converts it back to bed mm for projectPoint.
  // pan is in view units; multiplying by radius converts it back to bed mm.
  const cam = () => pan.some(v => v) ? {...mesh, viewCenter: mesh.viewCenter.map((v, i) => v + pan[i] * mesh.radius)} : mesh
  // Recenter and zoom so an exploded assembly fills the view. Plain meshes reset pan.
    // Plain mesh: pan stays zero. Exploded mesh: pan to shownMid and zoom to shownSize.
  function frame() {
    if (!mesh || !mesh.parts) { pan = [0, 0, 0]; return }
    pan = mesh.shownMid.map((v, i) => (v + mesh.offset[i] - mesh.viewCenter[i]) / mesh.radius)
    zoom = Math.max(0.6, Math.min(6, 1.9 * mesh.radius / Math.max(...mesh.shownSize)))
  }
  // Overlay canvas sits on top of the WebGL canvas and ignores pointer events.
  // Overlay canvas is inserted after the WebGL canvas. CSS .pinLayer ignores pointer events.
  const overlay = document.createElement('canvas')
  overlay.className = 'pinLayer'
  canvas.after(overlay)
  const pinCtx = overlay.getContext('2d')
  // Paint labels and pins in CSS pixels, then scale the overlay to the backing store.
    // Overlay backing store matches the WebGL canvas. CSS-pixel drawing is scaled by the transform.
  function paintPins() {
    const width = canvas.clientWidth || canvas.width, height = canvas.clientHeight || canvas.height
    if (overlay.width !== canvas.width || overlay.height !== canvas.height) { overlay.width = canvas.width; overlay.height = canvas.height }
    pinCtx.setTransform(1, 0, 0, 1, 0, 0)
    pinCtx.clearRect(0, 0, overlay.width, overlay.height)
    if (!mesh) return
    pinCtx.setTransform(overlay.width / width, 0, 0, overlay.height / height, 0, 0)
    // Labels only for multi-part meshes when the Names checkbox is on. Pins draw even on a plain mesh.
    const view = cam()
    if (editing) {
      const r = camera(yaw,pitch)
      const project = p=>projectPoint(view,r,zoom,width,height,...p.map((v,i)=>v+mesh.offset[i]))
      editing.overlay(pinCtx,project)
      return
    }
    if (mesh.parts && labels) drawLabels(pinCtx, view, camera(yaw, pitch), zoom, width, height)
    if (pins.length) drawPins(pinCtx, view, pins, camera(yaw, pitch), zoom, width, height)
  }
  // Match the backing store to CSS size times devicePixelRatio, capped at 2.
    // devicePixelRatio capped at 2 so a 3x phone does not allocate a huge backing store.
  function resize() {
    // Hidden steps set display:none, so clientWidth/Height become 0. Collapsing
    // the backing store to 1x1 leaves Firefox with a blank viewer when the
    // canvas is shown again, and ResizeObserver may not fire on that unhide.
    if (!canvas.clientWidth || !canvas.clientHeight) return
    const ratio = Math.min(window.devicePixelRatio || 1, 2)
    const width = Math.max(1, Math.floor(canvas.clientWidth * ratio))
    const height = Math.max(1, Math.floor(canvas.clientHeight * ratio))
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width
      canvas.height = height
    }
    draw()
  }
  // Redraw grid, compass, mesh, then the overlay. WebGL path uploads mesh.draw
  // when the mesh object changes or explode() marked it dirty. The 2D path
  // painter-sorts triangles by average depth because it has no depth buffer.
    // Overlay first so labels and pins sit on top of the mesh.
  let editing = null, pendingFrame = 0
  function requestDraw() {
    if (!pendingFrame) pendingFrame = requestAnimationFrame(()=>{ pendingFrame = 0; draw() })
  }
  const identity = [[1,0,0],[0,1,0],[0,0,1]]
  function displayPart(p) {
    const effect = editing?.effect(p)
    const a = effect?.linear || identity
    const b = effect?.shift || [0,0,0]
    const center = mesh.viewCenter.map((v,i)=>v-mesh.offset[i])
    const dot = (r,v)=>r[0]*v[0]+r[1]*v[1]+r[2]*v[2]
    const t = a.map((row,i)=>(dot(row,center)+b[i]-center[i])/mesh.radius)
    const plane = effect?.plane
    gl.uniformMatrix3fv(meshUniforms.linear,false,columnMajor(a))
    gl.uniformMatrix3fv(meshUniforms.normal,false,columnMajor(effect?.normal || identity))
    gl.uniform3fv(meshUniforms.shift,t)
    gl.uniform4fv(meshUniforms.clip,plane ? [...plane.n,(dot(plane.n,center)-dot(plane.n,plane.p))/mesh.radius] : [0,0,0,-1])
    gl.uniform1f(meshUniforms.opacity,effect?.opacity ?? 1)
    gl.uniform3fv(meshUniforms.color,effect?.active ? [1,.67,.24] : p.rgb)
    gl.drawArrays(gl.TRIANGLES,p.start*3,p.count*3)
  }
  function draw() {
    paintPins()
    // No mesh yet: leave the cleared overlay and return.
    if (!mesh) return
    const view = camera(yaw, pitch)
    const color = selected ? [0.81, 0.96, 0.45] : [0.72, 0.86, 0.45]
    // Selected click tints the whole plain mesh lime. Multi-part meshes use per-part rgb instead.
    if (gl) {
    // WebGL path: depth-tested mesh plus unlit grid and compass.
      gl.viewport(0, 0, canvas.width, canvas.height)
      gl.clearColor(0.07, 0.16, 0.15, 1)
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
      gl.enable(gl.DEPTH_TEST)
      const k = viewScale(zoom, canvas.width, canvas.height)
      // Centimetre grid, millimetre ticks, compass rest, then coral north.
      drawLines(mesh.grid.cm, [0.42, 0.68, 0.58])
      drawLines(mesh.grid.mm, [0.28, 0.48, 0.42])
      drawLines(mesh.compass.x, [0.95, 0.35, 0.32])
      drawLines(mesh.compass.y, [0.45, 0.82, 0.38])
      drawLines(mesh.compass.z, [0.35, 0.62, 0.98])
      gl.useProgram(meshProg)
      if (lineAttrib >= 0) gl.disableVertexAttribArray(lineAttrib)
      // Re-upload positions when the mesh object changed or explode() marked dirty.
      const fresh = uploaded !== mesh
      gl.bindBuffer(gl.ARRAY_BUFFER, buf)
      if (fresh || mesh.dirty) gl.bufferData(gl.ARRAY_BUFFER, mesh.draw, gl.STATIC_DRAW)
      gl.enableVertexAttribArray(meshAttrib)
      gl.vertexAttribPointer(meshAttrib, 3, gl.FLOAT, false, 0, 0)
      // Normals only need upload when the mesh object changed; explode does not rewrite normals.
      gl.bindBuffer(gl.ARRAY_BUFFER, normalBuf)
      if (fresh) gl.bufferData(gl.ARRAY_BUFFER, mesh.normals, gl.STATIC_DRAW)
      uploaded = mesh; mesh.dirty = false
      gl.uniform3fv(meshUniforms.pan, pan)
      gl.enableVertexAttribArray(normalAttrib)
      gl.vertexAttribPointer(normalAttrib, 3, gl.FLOAT, false, 0, 0)
      gl.uniformMatrix3fv(meshUniforms.r, false, columnMajor(view))
      gl.uniform2f(meshUniforms.scale, k / canvas.width, k / canvas.height)
        // One drawArrays per part so each group can bind its own color.
      if (mesh.parts) {
        // One draw call per part so each group can have its own color.
        for (const p of mesh.parts) {
          if (!editing || editing.visible(p) && !editing.ghost(p)) displayPart(p)
        }
        if (editing?.transparent) {
          gl.enable(gl.BLEND)
          gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
          gl.depthMask(false)
          for (const p of mesh.parts) if (editing.visible(p) && editing.ghost(p)) displayPart(p)
          gl.depthMask(true)
          gl.disable(gl.BLEND)
        }
        return
      }
      displayPart({rgb:color,start:0,count:mesh.draw.length/9})
      return
    // 2D fallback: no depth buffer, so triangles are painter-sorted by average camera depth.
    }
    ctx2d.setTransform(1, 0, 0, 1, 0, 0)
    ctx2d.fillStyle = '#123632'
    ctx2d.fillRect(0, 0, canvas.width, canvas.height)
    const faces = []
    const width = canvas.clientWidth || canvas.width
    const height = canvas.clientHeight || canvas.height
    const sx = canvas.width / width, sy = canvas.height / height
    // strokeGrid converts view-unit line buffers back to bed mm, then to backing-store pixels.
    // Project a view-unit line buffer back to bed mm, then to canvas pixels.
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
    // Keep the real mesh pointer; cam() may return a shallow copy with a panned viewCenter.
    const real = mesh, shown = mesh.parts ? mesh.shown : mesh.xyz
    // Temporarily swap in the panned viewCenter so projectPoint matches the shaders.
    // Temporarily swap in the panned origin so projectPoint matches the WebGL pan uniform.
    mesh = cam()
    strokeGrid(mesh.grid.cm, '#6bad94')
    strokeGrid(mesh.grid.mm, '#477a6b')
    strokeGrid(mesh.compass.x, '#f25a52')
    strokeGrid(mesh.compass.y, '#73d162')
    strokeGrid(mesh.compass.z, '#5a9ef0')
    // Project exploded shown vertices. Lighting uses the original face normal.
    for (let i = 0; i < mesh.xyz.length; i += 9) {
      const pts = [0, 1, 2].map(k => {
        const viewXYZ = meshViewXYZ(mesh, shown[i + 3 * k], shown[i + 3 * k + 1], shown[i + 3 * k + 2])
        return projectPoint(mesh, view, zoom, width, height, viewXYZ[0], viewXYZ[1], viewXYZ[2])
      })
      const nx = mesh.normals[i], ny = mesh.normals[i + 1], nz = mesh.normals[i + 2]
      // 2D lighting uses one key light; abs() so back faces stay visible.
      // One key light, abs() so back faces stay visible. Part rgb overrides the default green.
      const lit = 0.28 + 0.72 * Math.abs(nx * 0.38 + ny * 0.62 + nz * 0.78)
      const part = partAt(mesh, i / 9)
      faces.push({pts, z: (pts[0][2] + pts[1][2] + pts[2][2]) / 3, lit, tone: part && part.rgb.map(v => v * 255)})
    }
    // Restore mesh before sorting and filling, so later hit tests still see the real object.
    mesh = real
    // Farther triangles first (larger z), then fill and stroke each face.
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
  // pointerdown captures the pointer so orbit continues if the cursor leaves the canvas.
  canvas.addEventListener('pointerdown', e => {
    canvas.setPointerCapture(e.pointerId)
    if (editing?.start(e)) return
    drag = {x:e.clientX,y:e.clientY,px:e.clientX,py:e.clientY,moved:false}
  })
  canvas.addEventListener('pointercancel',()=>{drag=null;editing?.stop()})
  // pointerup: travel under 5 px is a click. Longer travel was an orbit and does not select.
  canvas.addEventListener('pointerup', e => {
    // A short pointer travel counts as a click; longer travel was an orbit drag.
    editing?.stop()
    if (drag && !drag.moved && !editing?.pending && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 5 && mesh) {
      // Hit test in CSS pixels. cam() applies pan so the pick matches the drawn mesh.
      const rect = canvas.getBoundingClientRect()
      const view = cam()
      mesh.blocks ||= pickBlocks(mesh.parts ? mesh.shown : mesh.xyz)
      view.blocks = mesh.blocks
      view.only = editing ? new Set(mesh.parts.filter(p=>editing.visible(p) && !editing.ghost(p)).map(p=>p.name)) : null
      const hit = hitTest(view, yaw, pitch, zoom, canvas.clientWidth, canvas.clientHeight, e.clientX - rect.left, e.clientY - rect.top)
        // Round hit_mm to 0.001 mm. Part clicks locate() against that part's own bbox.
        // The studio listens for this select event on #modelView.
      if (hit) {
        selected = hit
        const part = view.hitPart
        // locate() on a part uses that part's own bbox so "north" is local to the part.
        if (editing) { editing.pick(part,hit); drag=null; requestDraw(); return }
        canvas.dispatchEvent(new CustomEvent('select', {detail: {hit_mm: hit.map(v => Math.round(v * 1000) / 1000),
          where: part ? locate({center: part.mid, size: part.size}, hit) : locate(mesh, hit), object: part ? part.name : ''}}))
        draw()
      }
    }
    drag = null
  })
  // pointermove while dragging: yaw follows X, pitch follows Y and is clamped to +/- 90 degrees.
  canvas.addEventListener('pointermove', e => {
    if (!drag) {editing?.move(e); return}
    drag.moved ||= Math.hypot(e.clientX-drag.x,e.clientY-drag.y)>=5
    if (!drag.moved) return
    yaw -= (e.clientX - drag.px) * 0.01
    pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, pitch - (e.clientY - drag.py) * 0.01))
    drag.px=e.clientX; drag.py=e.clientY
    requestDraw()
  })
  // wheel zoom is exponential so each notch is a constant ratio. preventDefault stops page scroll.
  canvas.addEventListener('wheel', e => { e.preventDefault(); zoom = Math.max(.05,Math.min(120,zoom*Math.exp(-e.deltaY*.0015))); requestDraw() }, {passive: false})
  // ResizeObserver redraws when the card width changes, including workspace switches.
  new ResizeObserver(resize).observe(canvas)
  resize()
  return {
    // Fetch an STL, parse it, optionally attach a joints.js scene, then redraw.
    // url is usually /download/{path}?t=timestamp. scene is {parts, colors, amount} or null.
    // ticket drops a stale response if load() was called again before this fetch finished.
    // A newer load() increments loading so a stale response is dropped (returns null).
    async load(url, scene) {
      const ticket = ++loading
      editing = null
      // Non-OK download (missing STL) throws; loadSelected() catches and clears selectedFile.
      const response = await fetch(url)
      if (ticket !== loading) return null
      if (!response.ok) throw Error('Could not load STL')
      const bytes = await response.arrayBuffer()
      // A newer load already started: return null so the caller does not treat this mesh as current.
      if (ticket !== loading) return null
      const next = readSTL(bytes)
      // had remembers whether the previous mesh was exploded, so leaving a scene can reset zoom.
      const had = mesh && mesh.parts
      mesh = next
      selected = null
      pan = [0, 0, 0]
      // Attach the joints.js scene when it covers this mesh; otherwise stay a plain viewer.
      if (scene && setScene(mesh, scene.parts, scene.colors)) {
        explode(mesh, scene.amount)
        frame()
      // Leaving an exploded scene restores HOME_ZOOM. resize() redraws at the current canvas size.
      } else if (had) zoom = HOME_ZOOM
      resize()
      return mesh
    },
    webgl: Boolean(gl),
    edit(controller) { editing=controller; requestDraw() },
    redraw: requestDraw,
    // Re-run explode and reframing after the Joints tab slider moves.
    // Slider moves call this. No-op on a plain mesh.
    setExplode(amount) { if (mesh && mesh.parts) { explode(mesh, amount); frame(); draw() } },
    // Names checkbox: labels are overlay-only, so paintPins is enough.
    setLabels(on) { labels = on; paintPins() },
    // Snap yaw/pitch to a named camera. name 'keep' leaves the current orbit.
    // focus true zooms in on the mesh bbox, used when previewing a joint sample.
      // 'keep' leaves yaw/pitch/zoom. Used when reopening the same draft preview.
    setView(name, focus) {
      // front is a slight yaw/pitch used for tall part layouts. Anything else is top.
      if (name === 'keep') return
      const view = name === 'angled' ? ANGLED_VIEW : name === 'front' ? {yaw: 0.35, pitch: 0.25} : TOP_VIEW
      yaw = view.yaw
      pitch = view.pitch
      // focus true zooms in on the mesh bbox, used when previewing a joint sample.
      zoom = focus && mesh ? Math.max(HOME_ZOOM, Math.min(8, 0.9 * mesh.radius / (Math.hypot(...mesh.size) / 2))) : HOME_ZOOM
      frame()
      draw()
    },
    // joints.js paintPins() calls this with the overlay list. Empty list clears the pins.
    setPins(list) { pins = list || []; paintPins() },
    // Image-pipeline steps hide the canvas; call this after the slot is shown.
    resize,
    mesh: () => mesh,
    selected: () => selected,
  }
}

// Browser: window.u1markup. Node tests: module.exports of the math helpers.
// initMarkupViewer is browser-only; Node tests import readSTL, hitTest, camera, explode.
// Browser pages get window.u1markup. Node tests import the math helpers via module.exports.
if (typeof window !== 'undefined') window.u1markup = {readSTL, hitTest, buildGrid, initMarkupViewer, locate, placementLabel}
else module.exports = {readSTL, hitTest, buildGrid, faceNormal, camera, projectPoint, locate, TOP_VIEW, headingVector, setScene, explode, placementLabel}
