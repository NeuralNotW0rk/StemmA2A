import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import networkx as nx

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from param_graph.graph import ParameterGraph
from param_graph.transfer import collect_subgraph, write_subgraph
from utils.project_paths import localize_nodes, managed_relative, to_stored


class TestProjectPaths(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "project"
        self.external = self.tmp / "Models" / "sa.ckpt"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _asset(self, path: Path, uid: str) -> dict:
        return {"path": str(path), "uid": uid, "extension": path.suffix, "size": None}

    def _build(self, root: Path) -> ParameterGraph:
        graph = ParameterGraph(str(root))
        graph.project_name = "paths"
        G = graph.G
        G.add_node("model", id="model", type="model", checkpoint=self._asset(self.external, "ckpt"))
        G.add_node("gen", id="gen", type="audio", file=self._asset(root / "generate" / "white-fox.wav", "gen"),
                   context={"baseline_grating": {"id": "g", "file": self._asset(root / "cache" / "ab" / "g", "g")}})
        G.add_node("user", id="user", type="audio", file=self._asset(root / "samples" / "kick.wav", "user"))
        G.add_node("export", id="export", type="audio", file=self._asset(root / "export" / "mix.wav", "export"))
        G.add_node("empty", id="empty", type="audio", file={"path": "", "uid": "empty"})
        # Shared models listed by an engine hide their paths on its machine
        G.add_node("shared", id="shared", type="model", checkpoint={"path": "REMOTE", "uid": "shared"})
        return graph

    def _stored_nodes(self, root: Path) -> dict[str, dict]:
        data = json.loads((root / "graph.json").read_text(encoding="utf-8"))
        return {n["data"]["id"]: n["data"] for n in data["graph"]["elements"]["nodes"]}

    def test_save_stores_managed_paths_relative_and_keeps_others(self) -> None:
        graph = self._build(self.root)
        in_memory = graph.G.nodes["gen"]["file"]
        graph.save()

        stored = self._stored_nodes(self.root)
        self.assertEqual(stored["gen"]["file"]["path"], "generate/white-fox.wav")
        self.assertEqual(stored["gen"]["context"]["baseline_grating"]["file"]["path"], "cache/ab/g")
        self.assertEqual(stored["model"]["checkpoint"]["path"], str(self.external))
        # Inside the project folder but not app-managed: the user's file, stored as given
        self.assertEqual(stored["user"]["file"]["path"], str(self.root / "samples" / "kick.wav"))
        self.assertEqual(stored["export"]["file"]["path"], str(self.root / "export" / "mix.wav"))
        self.assertEqual(stored["empty"]["file"]["path"], "")
        # The in-memory graph keeps absolute paths
        self.assertIs(graph.G.nodes["gen"]["file"], in_memory)
        self.assertEqual(in_memory["path"], str(self.root / "generate" / "white-fox.wav"))

    def test_load_resolves_relative_paths_against_current_folder(self) -> None:
        self._build(self.root).save()
        moved = self.tmp / "renamed copy"
        shutil.copytree(self.root, moved)

        graph = ParameterGraph(str(moved))
        self.assertTrue(graph.load())
        self.assertEqual(graph.G.nodes["gen"]["file"]["path"], str(moved / "generate" / "white-fox.wav"))
        self.assertEqual(graph.G.nodes["gen"]["context"]["baseline_grating"]["file"]["path"],
                         str(moved / "cache" / "ab" / "g"))
        self.assertEqual(graph.get_path_from_id("gen"), str((moved / "generate" / "white-fox.wav").resolve()))
        self.assertEqual(graph.G.nodes["model"]["checkpoint"]["path"], str(self.external))
        self.assertEqual(graph.G.nodes["user"]["file"]["path"], str(self.root / "samples" / "kick.wav"))
        self.assertEqual(graph.G.nodes["shared"]["checkpoint"]["path"], "REMOTE")
        self.assertEqual(graph.G.nodes["empty"]["file"]["path"], "")

    def _write_legacy(self, saved_root: Path, write_to: Path, foreign: Path) -> None:
        """A graph.json from before relative paths: absolute paths into the folder it was saved in."""
        nodes = [
            {"id": "a", "type": "audio", "file": self._asset(saved_root / "generate" / "a.wav", "a")},
            {"id": "b", "type": "grating", "file": self._asset(saved_root / "cache" / "bb" / "b", "b")},
            {"id": "c", "type": "latent", "file": self._asset(saved_root / "process" / "c.pt", "c")},
            # Imported from another project's generate folder
            {"id": "f", "type": "audio", "file": self._asset(foreign / "generate" / "a.wav", "f")},
            {"id": "m", "type": "model", "checkpoint": self._asset(self.external, "m")},
        ]
        G = nx.DiGraph()
        for node in nodes:
            G.add_node(node["id"], **node)
        write_to.mkdir(parents=True, exist_ok=True)
        data = {"project_name": "legacy", "graph": nx.cytoscape_data(G, ident="id")}
        (write_to / "graph.json").write_text(json.dumps(data), encoding="utf-8")

    def test_legacy_project_moved_is_rebased_onto_current_folder(self) -> None:
        old_root, foreign = self.tmp / "old" / "legacy", self.tmp / "other"
        new_root = self.tmp / "new" / "legacy-copy"
        self._write_legacy(old_root, new_root, foreign)

        graph = ParameterGraph(str(new_root))
        self.assertTrue(graph.load())
        G = graph.G
        self.assertEqual(G.nodes["a"]["file"]["path"], str(new_root / "generate" / "a.wav"))
        self.assertEqual(G.nodes["b"]["file"]["path"], str(new_root / "cache" / "bb" / "b"))
        self.assertEqual(G.nodes["c"]["file"]["path"], str(new_root / "process" / "c.pt"))
        self.assertEqual(G.nodes["f"]["file"]["path"], str(foreign / "generate" / "a.wav"))
        self.assertEqual(G.nodes["m"]["checkpoint"]["path"], str(self.external))

        graph.save()
        stored = self._stored_nodes(new_root)
        self.assertEqual(stored["a"]["file"]["path"], "generate/a.wav")
        self.assertEqual(stored["f"]["file"]["path"], str(foreign / "generate" / "a.wav"))

    def test_legacy_project_in_place_is_unchanged(self) -> None:
        foreign = self.tmp / "other"
        self._write_legacy(self.root, self.root, foreign)
        graph = ParameterGraph(str(self.root))
        self.assertTrue(graph.load())
        self.assertEqual(graph.G.nodes["a"]["file"]["path"], str(self.root / "generate" / "a.wav"))
        self.assertEqual(graph.G.nodes["f"]["file"]["path"], str(foreign / "generate" / "a.wav"))

    def test_fork_stores_copied_files_relative(self) -> None:
        source = self._build(self.root)
        gen_file = self.root / "generate" / "white-fox.wav"
        gen_file.parent.mkdir(parents=True)
        gen_file.write_bytes(b"audio")
        source.G.nodes["gen"].pop("context")

        target = ParameterGraph(str(self.tmp / "fork"))
        write_subgraph(collect_subgraph(source, ["gen"], include_lineage=False), target)
        target.save()

        self.assertEqual(self._stored_nodes(target.root)["gen"]["file"]["path"], "generate/white-fox.wav")
        self.assertTrue((target.root / "generate" / "white-fox.wav").exists())

    def test_managed_relative_needs_a_file_under_a_managed_folder(self) -> None:
        self.assertIsNone(managed_relative(str(self.root / "generate"), self.root))
        self.assertIsNone(managed_relative(str(self.root / "generated" / "x.wav"), self.root))
        self.assertIsNone(managed_relative(str(self.tmp / "generate" / "x.wav"), self.root))
        self.assertEqual(managed_relative(str(self.root / "Generate" / "x.wav"), self.root), "Generate/x.wav")

    def test_to_stored_leaves_unchanged_data_uncopied(self) -> None:
        data = {"context": {"values": [1, 2, 3]}, "file": self._asset(self.external, "x")}
        self.assertIs(to_stored(data, self.root), data)
        self.assertEqual(localize_nodes([data], self.root), 0)


if __name__ == "__main__":
    unittest.main()
