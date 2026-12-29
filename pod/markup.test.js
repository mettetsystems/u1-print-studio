const {readSTL, hitTest, buildGrid} = require('./markup.js')
const assert = require('node:assert/strict')
const ascii = new TextEncoder().encode('solid shape\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 2 0 0\nvertex 0 3 0\nendloop\nendfacet\nendsolid shape').buffer
const mesh = readSTL(ascii)
assert.deepEqual(mesh.size, [2, 3, 0])
assert.equal(mesh.draw.length, 9)
const hit = hitTest(mesh, -0.55, 0.46, 1, 200, 200, 100, 100)
assert.ok(hit && hit.every(n => Number.isFinite(n)))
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
assert.ok(Math.max(...projected) > 0.2)
assert.throws(() => readSTL(new TextEncoder().encode('Final assembled sports car.').buffer), /readable STL/)
const grid = buildGrid(mesh)
assert.equal(((grid.bounds.x0 % 10) + 10) % 10, 0)
assert.equal(((grid.bounds.y0 % 10) + 10) % 10, 0)
assert.ok(grid.bounds.x1 - grid.bounds.x0 >= 20)
assert.equal(grid.cm.length % 6, 0)
assert.equal(grid.mm.length % 6, 0)
assert.ok(grid.cm.length >= 6 * 4)
assert.equal(grid.mm.length / 6, 2 * ((grid.bounds.x1 - grid.bounds.x0) + (grid.bounds.y1 - grid.bounds.y0) + 2))
assert.ok(mesh.grid.cm.length === grid.cm.length)
console.log('markup viewer checks passed')
