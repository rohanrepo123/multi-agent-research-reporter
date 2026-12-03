import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import check_environment
import evaluation_ui

class PreflightTests(unittest.TestCase):
    def test_quality_checks_missing_module(self):
        def importer(name):
            if name.startswith('deepeval'):
                error=ModuleNotFoundError('missing');error.name='deepeval';raise error
        with patch.object(check_environment.importlib,'import_module',side_effect=importer):
            result=check_environment.check({'quality':True})
        self.assertFalse(result['ok'])
        self.assertIn('-Quality',result['issues'][0]['detail'])
    def test_local_reranking_checks_sentence_transformers(self):
        calls=[]
        with patch.object(check_environment.importlib,'import_module',side_effect=lambda name:calls.append(name)):
            check_environment.check({'architectures':['openai_rerank']})
        self.assertIn('sentence_transformers',calls)
    def test_retrieval_only_does_not_load_judge(self):
        calls=[]
        with patch.object(check_environment.importlib,'import_module',side_effect=lambda name:calls.append(name)):
            check_environment.check({'quality':True,'retrieval_only':True})
        self.assertFalse(any('deepeval' in name for name in calls))
    def test_worker_blocks_before_provider_process(self):
        options=dict(models=[evaluation_ui.MODELS[1]],architectures=['tfidf'],limit=1,top_k=3,repeats=1,quality=True,retrieval_only=False,judge=evaluation_ui.MODELS[1])
        health={'issues':[{'detail':'Missing deepeval. Run setup -Quality.'}]}
        fake=SimpleNamespace(returncode=2,stdout='PREFLIGHT '+json.dumps(health))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'root'
            python=root/'.venv'/'Scripts'/'python.exe' if os.name=='nt' else root/'.venv'/'bin'/'python'
            python.parent.mkdir(parents=True)
            python.touch()
            with patch.object(evaluation_ui,'ROOT',root),patch.object(evaluation_ui,'RUNS',Path(tmp)/'runs'),patch.object(evaluation_ui.subprocess,'run',return_value=fake),patch.object(evaluation_ui.subprocess,'Popen') as start:
                evaluation_ui.ACTIVE='preflight-test'
                evaluation_ui.worker('preflight-test',options)
                state=json.loads((Path(tmp)/'runs'/'preflight-test'/'state.json').read_text())
                self.assertEqual(state['status'],'blocked')
                self.assertEqual(state['events'][-2]['stage'],'dependency_or_configuration_error')
                start.assert_not_called()

if __name__=='__main__':unittest.main()
