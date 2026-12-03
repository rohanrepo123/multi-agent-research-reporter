import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import evaluation_ui as ui

class ControlTests(unittest.TestCase):
    def handler(self,path,body=None,headers=None):
        h=object.__new__(ui.Handler)
        h.path=path;h.server=SimpleNamespace(server_port=8766)
        payload=json.dumps(body or {}).encode()
        h.headers={'Host':'127.0.0.1:8766','Content-Length':str(len(payload)),**(headers or {})}
        h.rfile=io.BytesIO(payload)
        h.send=lambda status,data,ctype='application/json':(status,data,ctype)
        return h
    def test_page_and_assets(self):
        for path in ('/','/eval.js','/eval.css'):
            result=self.handler(path).do_GET()
            self.assertEqual(result[0],200);self.assertTrue(result[1])
    def test_reject_cross_origin(self):
        result=self.handler('/api/start',headers={'Origin':'https://evil.example'}).do_POST()
        self.assertEqual(result[0],403)
    def test_reject_unknown_model(self):
        result=self.handler('/api/start',{'models':['bad']}).do_POST()
        self.assertEqual(result[0],422)
    def test_reject_host(self):
        self.assertEqual(self.handler('/api/config',headers={'Host':'evil.example'}).do_GET()[0],403)
    def test_worker_missing_environment_records_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with patch.object(ui,'ROOT',root),patch.object(ui,'RUNS',root/'runs'):
                ui.ACTIVE='test'
                ui.worker('test',dict(models=[ui.MODELS[1]],architectures=['tfidf'],limit=1,top_k=3,repeats=1,quality=False,retrieval_only=False,judge=ui.MODELS[1]))
                result=json.loads((root/'runs/test/state.json').read_text())
                self.assertEqual(result['status'],'failed')
                self.assertEqual(result['events'][-1]['stage'],'startup_failed')
                self.assertIsNone(ui.ACTIVE)
    def test_cancel_keeps_slot_until_worker_finishes(self):
        with patch.object(ui,'ACTIVE','running-id'),patch.object(ui,'PROCESS',None):
            result=self.handler('/api/cancel').do_POST()
            self.assertEqual(result[0],200)
            self.assertEqual(ui.ACTIVE,'running-id')
            self.assertIn('running-id',ui.CANCELLED)
        ui.CANCELLED.discard('running-id')

if __name__=='__main__':unittest.main()
