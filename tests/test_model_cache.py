import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.dense_retrieval import resolve_local_model


class LocalModelResolutionTests(unittest.TestCase):
    def test_resolves_model_snapshot_from_hf_home_offline_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            repo = home / "hub" / "models--BAAI--bge-small-en-v1.5"
            snapshot = repo / "snapshots" / "abc123"
            snapshot.mkdir(parents=True)
            (repo / "refs").mkdir()
            (repo / "refs" / "main").write_text("abc123", encoding="utf-8")
            (snapshot / "modules.json").write_text("[]", encoding="utf-8")
            with patch.dict(os.environ, {"HF_HOME": temp}, clear=False):
                self.assertEqual(resolve_local_model("BAAI/bge-small-en-v1.5", "BGE_MODEL_PATH", "modules.json"), str(snapshot))

    def test_explicit_model_path_must_be_a_complete_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.dict(os.environ, {"BGE_MODEL_PATH": temp}, clear=False):
                with self.assertRaises(FileNotFoundError):
                    resolve_local_model("BAAI/bge-small-en-v1.5", "BGE_MODEL_PATH", "modules.json")


if __name__ == "__main__":
    unittest.main()
