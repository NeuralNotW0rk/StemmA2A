import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))
sys.path.insert(0, str(backend_dir / "scripts"))

from project_stats import summarize


class TestProjectStats(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.project = self.tmp / "moved" / "project"
        (self.project / "generate").mkdir(parents=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_graph(self, nodes: list[dict]) -> None:
        data = {"project_name": "p", "graph": {"elements": {"nodes": [{"data": n} for n in nodes], "edges": []}}}
        (self.project / "graph.json").write_text(json.dumps(data), encoding="utf-8")

    def _genome(self, name: str, size: int) -> None:
        (self.project / "generate" / name).write_bytes(b"x" * size)

    def test_genome_sizes_resolve_stored_paths(self) -> None:
        self._genome("rel.safetensors", 1024)
        self._genome("legacy.safetensors", 3072)
        old_root = self.tmp / "old" / "project"
        self._write_graph([
            # Stored relative to the project root, as graph.json now stores the project's own files
            {"id": "a", "type": "individual", "generation": 1,
             "file": {"path": "generate/rel.safetensors", "uid": "a"}},
            # Saved before paths were stored relative, in the folder the project has since moved from
            {"id": "b", "type": "individual", "generation": 1,
             "file": {"path": str(old_root / "generate" / "legacy.safetensors"), "uid": "b"}},
            {"id": "c", "type": "individual", "generation": 2,
             "file": {"path": "generate/gone.safetensors", "uid": "c"}},
        ])

        stats = summarize(self.project)
        self.assertEqual(stats["genome_files"]["count"], 2)
        self.assertEqual((stats["genome_files"]["min_kb"], stats["genome_files"]["max_kb"]), (1.0, 3.0))
        self.assertEqual(stats["missing_files"], 1)


if __name__ == "__main__":
    unittest.main()
