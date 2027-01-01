import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree
import zipfile

import trimesh
from starlette.testclient import TestClient

import joint_build
import plate_tools
import stress_part
from inspect_gcode import inspect_file


class PrintTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.box = trimesh.creation.box([20,10,10]).apply_translation([40,40,5])

    def test_plate_api(self):
        import studio
        client = TestClient(studio.app, base_url='http://localhost')
        b = self.box.copy().apply_translation([95,0,0])
        data = (self.box+b).export(file_type='stl')
        info = dict(tower=70, gap=73, margin=11, parts=[
            dict(name='A&B', slot=2, triangles=12), dict(name='B', slot=4, triangles=12)])
        def post(action):
            return client.post('/plate/'+action, files={'stl': ('plate.stl',data)},
                               data={'manifest': json.dumps(info)})
        self.assertEqual(post('validate').status_code, 401)
        client.headers.update({'Authorization':'Bearer '+studio.TOKEN, 'X-U1-Plate':'1'})
        report = post('validate').json()
        self.assertEqual(report['flagged'], 0)
        self.assertEqual(report['parts'][0]['wall_mm'], 10)
        with zipfile.ZipFile(io.BytesIO(post('3mf').content)) as archive:
            xml = ElementTree.fromstring(archive.read('3D/3dmodel.model'))
            self.assertEqual([(o.get('name'),o.get('pindex')) for o in xml.findall('.//{*}object')],
                             [('A&B','1'),('B','3')])
            self.assertEqual(len(xml.findall('.//{*}item')), 2)
            self.assertEqual([f.get('paint_color') for f in xml.findall('.//{*}triangle')], ['8']*12+['1C']*12)
        info['parts'][0]['slot'] = 5
        self.assertEqual(post('3mf').status_code, 400)

    def test_defects_and_repair(self):
        floating = trimesh.creation.box([10,10,.4]).apply_translation([80,40,10])
        row = plate_tools.inspect_part(self.box+floating)
        self.assertEqual((row['shells'],row['floating']), (2,1))
        self.assertAlmostEqual(row['wall_mm'], .4, places=3)
        self.assertGreater(row['support_g'], 0)
        self.assertTrue(plate_tools.validate([('one',1,self.box),('two',2,floating)])['flagged'])
        path = self.root/'open.stl'
        self.box.update_faces(range(11))
        self.box.export(path)
        original = path.read_bytes()
        self.assertTrue(trimesh.load(plate_tools.repair(path)['copy']).is_volume)
        self.assertEqual(path.read_bytes(), original)
        with self.assertRaises(FileExistsError):
            plate_tools.repair(path)

    def test_uniform_tension(self):
        report = stress_part.solve(self.box, 'x-', [10,0,0], 1000, 0)
        self.assertAlmostEqual(report['volume_ratio'], 1)
        self.assertAlmostEqual(report['max_displacement_mm'], .002)
        self.assertAlmostEqual(report['peak_von_mises_mpa'], .1)
        with self.assertRaises(ValueError):
            stress_part.solve(self.box, 'x-', [0,0,0], 1000, .3)

    def test_gcode(self):
        path = self.root/'test.gcode'
        path.write_text('G90\nM82\nG1 X10 Y10 Z1\nG92 E0\nG1 X20 E1\nM83\nG91\nG1 X251 E.1\nT4\n')
        result = inspect_file(path)
        self.assertEqual(result['extrusion_moves'], 2)
        self.assertEqual(result['extrusion_bounds_mm'][1], [271,10,1])
        self.assertEqual(len(result['warnings']), 2)
        self.assertTrue(result['preview_required'])

    def test_names_and_cancel(self):
        from pipeline_service import JobStore, Scheduler
        import image_service
        names = ['part-a','part a','part A','/'*60,'?'*60]
        ids = joint_build.file_ids({'objects':[dict(name=n) for n in names]})
        self.assertEqual(len(set(v.lower() for v in ids.values())),len(names))
        scheduler = Scheduler(JobStore(self.root/'jobs.sqlite'), Mock())
        a,b = [scheduler.submit('', 'new', {'prompt':n})[0]['id'] for n in names[:2]]
        with patch('urllib.request.urlopen') as network:
            scheduler.submit(b,'cancel',{})
            network.assert_not_called()
        self.assertFalse(scheduler.active[a].is_set())
        self.assertTrue(scheduler.active[b].is_set())
        with patch.dict(image_service.STATE, request_id='first', cancel=False):
            self.assertFalse(image_service.cancel_request('second'))
            self.assertFalse(image_service.STATE['cancel'])
            self.assertTrue(image_service.cancel_request('first'))
