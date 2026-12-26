import asyncio
import json
import tempfile
import unittest
from unittest.mock import patch
from joints import split, M, write_stl
from supports import orientations
from compare import rank
from studio import app, TOKEN
from pathlib import Path
import trimesh


async def request(path, payload=None, token=TOKEN):
    out = []
    async def send(event):
        out.append(event)
    async def receive():
        return dict(type='http.request',body=json.dumps(payload).encode())
    await app(dict(type='http',method='GET' if payload is None else 'POST',
                   path=path,query_string=b'',scheme='http',
                   headers=[(b'host',b'localhost'),(b'authorization',('Bearer '+token).encode())]),
              receive,send)
    return out[0]['status'],out[-1]['body']


class Tests(unittest.TestCase):
    def test_connectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kind in ('snap','pivot','ball'):
                parts = split(M.cube((30,30,30)),kind,(15,15,15),.25)
                for part in parts:
                    path = Path(tmp)/'part.stl'
                    write_stl(part,path)
                    mesh = trimesh.load(str(path),process=False)
                    self.assertEqual(len(orientations(mesh.triangles)),6)
            with self.assertRaises(ValueError):
                split(M.cube((10,10,10)),'snap',(5,5,5),.25)

    def test_profiles(self):
        rows = [dict(profile=k,grams=g,newtons=f) for k,g,f in [('A',12,50),('A',12,38),('B',15,60)]]
        self.assertEqual(rank(rows,45),[(15,'B',60,1)])

    def test_api(self):
        self.assertIn(b'Print Studio',asyncio.run(request('/'))[1])
        self.assertEqual(json.loads(asyncio.run(request('/openapi.json'))[1])['openapi'],'3.1.0')
        self.assertEqual(asyncio.run(request('/jobs',{},''))[0],401)
        self.assertEqual(asyncio.run(request('/jobs',{'mode':'image','filename':'../foo.png'}))[0],422)
        with patch('studio.pool.submit') as submit:
            status, body = asyncio.run(request('/jobs',{'mode':'text','prompt':'owl'}))
            self.assertEqual(status,202)
            submit.assert_called_once()
            self.assertIn(b'queued',asyncio.run(request('/jobs/'+json.loads(body)['id']))[1])

    def test_gcode(self):
        from inspect_gcode import inspect_file
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'example.gcode'
            data = b'; T3\nT1\nG90\nM83\nG1 X5 ; M600\n'
            p.write_bytes(data)
            self.assertEqual(inspect_file(p)['counts'],{'T1':1,'G90':1,'M83':1,'G1':1})
            self.assertEqual(p.read_bytes(),data)
            p.write_bytes(b'GCDE\x00')
            with self.assertRaises(ValueError):
                inspect_file(p)

    def test_cad_mode(self):
        import cad_tools
        with patch('studio.CAD_ONLY', True):
            self.assertIn(b'Review CAD parts', asyncio.run(request('/'))[1])
            self.assertEqual(asyncio.run(request('/jobs',{}))[0],503)
        with self.assertRaises(ValueError):
            cad_tools.make_spacer(10,12,5)
        with self.assertRaises(ValueError):
            cad_tools.make_hinge(2,5,2,.3,15)

    def test_api_address(self):
        import studio
        for mode in (False, True):
            with patch('studio.CAD_ONLY', mode):
                schema = json.loads(asyncio.run(request('/openapi.json'))[1])
                self.assertEqual(schema['servers'][0]['url'], studio.BASE_URL)
