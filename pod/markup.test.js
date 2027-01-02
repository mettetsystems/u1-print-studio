// ---------------------------------------------------------------------------
// Role: Node checks for pod/markup.js, run by make test-ui. Covers STL
// decode with normals, bed-centred offset, hit testing, the 270 mm grid,
// compass locate/heading, nearest-surface picking, and explode/setScene.
// markup.js keeps original millimetre xyz plus a normalized draw buffer
// and an offset that centres the mesh on the U1 bed at (135, 135).
// ---------------------------------------------------------------------------
const {readSTL, hitTest, buildGrid, camera, projectPoint} = require('./markup.js')
const assert = require('node:assert/strict')
const ascii = new TextEncoder().encode('solid shape\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 2 0 0\nvertex 0 3 0\nendloop\nendfacet\nendsolid shape').buffer
const mesh = readSTL(ascii)
assert.deepEqual(mesh.size, [2, 3, 0])
assert.equal(mesh.draw.length, 9)
assert.equal(mesh.normals.length, 9)
assert.ok(Math.abs(mesh.normals[2] - 1) < 1e-5)
const view = camera(-0.55, 0.46)
const corners = [0, 1, 2].map(i => projectPoint(mesh, view, 1, 200, 200, mesh.xyz[3 * i] + mesh.offset[0], mesh.xyz[3 * i + 1] + mesh.offset[1], mesh.xyz[3 * i + 2]))
const hit = hitTest(mesh, -0.55, 0.46, 1, 200, 200, (corners[0][0] + corners[1][0] + corners[2][0]) / 3, (corners[0][1] + corners[1][1] + corners[2][1]) / 3)
assert.ok(hit && hit.every(n => Number.isFinite(n)))
assert.ok(Math.abs(mesh.center[0] + mesh.offset[0] - 135) < 1e-6)
assert.ok(Math.abs(mesh.center[1] + mesh.offset[1] - 135) < 1e-6)
assert.ok(hit[0] >= -0.1 && hit[0] <= 2.1)
assert.ok(hit[1] >= -0.1 && hit[1] <= 3.1)
const box = readSTL(new TextEncoder().encode([
  'solid box',
  'facet normal 0 0 1',
  'outer loop',
  'vertex 0 0 24',
  'vertex 12 0 24',
  'vertex 0 18 24',
  'endloop',
  'endfacet',
  'endsolid box',
].join('\n')).buffer)
const projected = []
for (let i = 0; i < box.xyz.length; i += 3) {
  const x = (box.xyz[i] - box.center[0]) / box.radius
  const y = (box.xyz[i + 1] - box.center[1]) / box.radius
  projected.push(Math.hypot(x, y))
}
assert.ok(Math.max(...projected) > 0.02)
assert.throws(() => readSTL(new TextEncoder().encode('Final assembled sports car.').buffer), /readable STL/)
const grid = buildGrid(mesh)
assert.equal(grid.bounds.x0, 0)
assert.equal(grid.bounds.y0, 0)
assert.equal(grid.bounds.x1, 270)
assert.equal(grid.bounds.y1, 270)
assert.equal(grid.bounds.x1 - grid.bounds.x0, 270)
assert.equal(grid.bounds.y1 - grid.bounds.y0, 270)
assert.equal(grid.cm.length % 6, 0)
assert.equal(grid.mm.length % 6, 0)
// 10 mm grid: two axes, 270/10+1 lines each, 6 floats per segment.
assert.equal(grid.cm.length / 6, 2 * (270 / 10 + 1))
assert.equal(grid.mm.length / 6, 2 * ((grid.bounds.x1 - grid.bounds.x0) + (grid.bounds.y1 - grid.bounds.y0) + 2))
assert.ok(mesh.grid.cm.length === grid.cm.length)
assert.ok(mesh.radius > 100)
const {locate, TOP_VIEW} = require('./markup.js')
const top = camera(TOP_VIEW.yaw, TOP_VIEW.pitch)
const mid = projectPoint(mesh, top, 1, 400, 400, 135, 135, 0)
const northPt = projectPoint(mesh, top, 1, 400, 400, 135, 235, 0)
const eastPt = projectPoint(mesh, top, 1, 400, 400, 235, 135, 0)
const upPt = projectPoint(mesh, top, 1, 400, 400, 135, 135, 50)
// Top view: +Y is up the screen (smaller canvas Y), +X is right.
// Smaller projected Z is closer to the top camera, so +Z is toward it.
assert.ok(northPt[1] < mid[1] && Math.abs(northPt[0] - mid[0]) < 1e-6)
assert.ok(eastPt[0] > mid[0] && Math.abs(eastPt[1] - mid[1]) < 1e-6)
assert.ok(upPt[2] < mid[2], '90 degrees points toward the top camera')
const cube = {center: [0, 0, 0], size: [20, 20, 20]}
assert.equal(locate(cube, [0, 10, 0]).cardinal, 'north')
assert.equal(locate(cube, [10, 0, 0]).cardinal, 'east')
assert.equal(locate(cube, [-10, -10, 0]).cardinal, 'southwest')
assert.equal(locate(cube, [0, 0, 10]).vertical, 90)
assert.equal(locate(cube, [0, 0, -10]).vertical, 180)
assert.match(locate(cube, [0, 10, 0]).label, /\+Y/)
assert.ok(mesh.compass.x.length > 0 && mesh.compass.y.length > 0 && mesh.compass.z.length > 0)
const axisOrigin = [mesh.compass.x[0], mesh.compass.x[1], mesh.compass.x[2]].map((v, i) => v * mesh.radius + mesh.viewCenter[i])
assert.ok(Math.abs(axisOrigin[0] - 135) < 1e-3 && Math.abs(axisOrigin[1] - 135) < 1e-3)
const {headingVector} = require('./markup.js')
assert.deepEqual(headingVector('', 90), [0, 0, 1])
assert.deepEqual(headingVector('', 180), [0, 0, -1])
assert.ok(Math.abs(headingVector('east')[0] - 1) < 1e-9 && Math.abs(headingVector('north')[1] - 1) < 1e-9)
const tri = z => `facet normal 0 0 1\nouter loop\nvertex -50 -50 ${z}\nvertex 50 -50 ${z}\nvertex 0 50 ${z}\nendloop\nendfacet\n`
const stack = readSTL(new TextEncoder().encode('solid s\n' + tri(0) + tri(20) + 'endsolid s').buffer)
assert.ok(Math.abs(hitTest(stack, TOP_VIEW.yaw, TOP_VIEW.pitch, 1, 400, 400, 200, 200)[2] - 20) < 1e-6, 'picks the surface nearest the camera')
const {setScene, explode} = require('./markup.js')
const quad = x => `facet normal 0 0 1\nouter loop\nvertex ${x - 10} -10 0\nvertex ${x + 10} -10 0\nvertex ${x} 10 0\nendloop\nendfacet\n`
const pair = readSTL(new TextEncoder().encode('solid s\n' + quad(0) + quad(30) + 'endsolid s').buffer)
assert.ok(setScene(pair, [{name: 'a', group: 'Core', start: 0, count: 1, center: [0, 0, 0]}, {name: 'b', group: 'Arms', start: 1, count: 1, center: [30, 0, 0]}], {Core: '#ff0000', Arms: '#0000ff'}))
assert.deepEqual(pair.parts[1].rgb, [0, 0, 1])
explode(pair, 1)
const moved = pair.parts[1].sides[0][0]
assert.ok(moved > 10 && pair.parts[0].sides[0][0] === 0)
const spot = projectPoint(pair, top, 1, 400, 400, 30 + moved + pair.offset[0], pair.offset[1], 0)
const picked = hitTest(pair, TOP_VIEW.yaw, TOP_VIEW.pitch, 1, 400, 400, spot[0], spot[1])
assert.equal(pair.hitPart.name, 'b')
assert.ok(Math.abs(picked[0] - 30) < 1e-3, 'picks map back to assembled coordinates')
console.log('markup viewer checks passed')

pair.parts[1].explode_mm = [10,0,22]
explode(pair,0.6)
assert.deepEqual(pair.parts[1].sides[0],[6,0,13.2])
explode(pair,0)
assert.deepEqual(Array.from(pair.shown),Array.from(pair.xyz))
