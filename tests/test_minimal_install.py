"""The base environment must not import optional ingestion dependencies."""
import subprocess
import sys


def test_environment_import_without_ingestion_stack(tmp_path):
    result = subprocess.run([sys.executable, "-c", '''
import importlib.abc
import sys
class BlockIngestDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"bs4", "docling"}:
            raise ModuleNotFoundError("Optional ingest dependency requested: " + fullname)
sys.meta_path.insert(0, BlockIngestDependencies())
import envs
from surgagent.knowledge_base.ingest import purge_records
assert callable(purge_records)
assert "surgagent.knowledge_base.ingest.staged_pipeline" not in sys.modules
'''], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
