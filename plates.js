'use strict'
const fs = require('node:fs')
const path = require('node:path')
const readSTL = require('./viewer.js')
const {pose, packSheet, plateSTL, plateBalance} = require('./sheet.js')

// Supply one folder of individual STL parts. Never mix builds or walk subfolders.
function arrange(folder, warn=()=>{}) {
  if (!folder) throw Error('Use make plates PARTS=path/to/print-parts')
  const names = fs.readdirSync(folder, {withFileTypes:true})
    .filter(entry => entry.isFile() && /\.stl$/i.test(entry.name) && !entry.name.startsWith('.'))
    .map(entry => entry.name).sort()
  if (!names.length || names.length > 300) throw Error('Choose a folder with 1–300 individual STL parts.')
  if (names.some(name => /(^|[-_])(assembly|assembled|preview)(-\d+)?\.stl$/i.test(name)) ||
      fs.existsSync(path.join(folder, 'print-parts')))
    throw Error('Choose the print-parts folder without assembly or preview files.')
  const parts = names.map((name,id) => {
    const file = path.join(folder, name)
    if (fs.statSync(file).size > 128*1024*1024) throw Error(name + ' exceeds 128 MiB')
    const data = fs.readFileSync(file)
    const mesh = readSTL(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength))
    return {name,id,mesh,...pose(mesh,0)}
  })
  const plates = packSheet(parts)
  const output = fs.mkdtempSync(path.join(folder, 'plates-'))
  try {
    const layout = plates.map((plate,i) => {
      const file = 'U1-plate-' + (i+1) + '.stl'
      fs.writeFileSync(path.join(output,file), Buffer.from(plateSTL(plate)))
      return {file,parts:plate.map(part => {
        const {name,x,y,w,h,turn,area} = part
        const stability = plateBalance(part)
        if (stability.warnings.length) warn(file+' / '+name+' — '+stability.warnings.join(', '))
        return {name,triangles:part.mesh.xyz.length/9,slot:1,x,y,w,h,rotation:90*turn,contact_mm2:area,stability}
      })}
    })
    fs.writeFileSync(path.join(output,'layout.json'), JSON.stringify(layout,null,2))
  } catch (err) {
    fs.rmSync(output,{recursive:true})
    throw err
  }
  return output
}

if (require.main === module) {
  try {
    const folder=arrange(process.env.PARTS,console.warn)
    console.log('Review each plate in Orca before slicing:', folder)
    require('node:child_process').execFileSync('.cad/bin/python',['plate_tools.py',folder],{stdio:'inherit'})
  } catch (err) {
    console.error(err.message)
    process.exitCode = 1
  }
}
module.exports = arrange
