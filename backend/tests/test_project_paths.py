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

from param_graph.elements.artifacts.audio_element import Audio
from param_graph.elements.base_elements import Asset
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

    def _asset(self, path: Path, uid: str, project_relative: bool | None = False) -> dict:
        """project_relative=None leaves the flag out, as graph.json files written before it did."""
        asset = {"path": str(path), "uid": uid, "extension": path.suffix, "size": None}
        if project_relative is not None:
            asset["project_relative"] = project_relative
        return asset

    def _build(self, root: Path) -> ParameterGraph:
        graph = ParameterGraph(str(root))
        graph.project_name = "paths"
        G = graph.G
        G.add_node("model", id="model", type="model", checkpoint=self._asset(self.external, "ckpt"))
        G.add_node("gen", id="gen", type="audio", file=self._asset(root / "generate" / "white-fox.wav", "gen", True),
                   context={"baseline_grating": {"id": "g",
                                                 "file": self._asset(root / "cache" / "ab" / "g", "g", True)}})
        G.add_node("user", id="user", type="audio", file=self._asset(root / "samples" / "kick.wav", "user"))
        G.add_node("export", id="export", type="audio", file=self._asset(root / "export" / "mix.wav", "export"))
        G.add_node("empty", id="empty", type="audio", file={"path": "", "uid": "empty"})
        # Shared models listed by an engine hide their paths on its machine
        G.add_node("shared", id="shared", type="model", checkpoint={"path": "REMOTE", "uid": "shared"})
        return graph

    def _stored_nodes(self, root: Path) -> dict[str, dict]:
        data = json.loads((root / "graph.json").read_text(encoding="utf-8"))
        return {n["data"]["id"]: n["data"] for n in data["graph"]["elements"]["nodes"]}

    def test_save_stores_flagged_paths_relative_and_keeps_others(self) -> None:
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
        self.assertTrue(stored["gen"]["file"]["project_relative"])
        self.assertFalse(stored["user"]["file"]["project_relative"])
        self.assertFalse(stored["model"]["checkpoint"]["project_relative"])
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
            {"id": "a", "type": "audio", "file": self._asset(saved_root / "generate" / "a.wav", "a", None)},
            {"id": "b", "type": "grating", "file": self._asset(saved_root / "cache" / "bb" / "b", "b", None)},
            {"id": "c", "type": "latent", "file": self._asset(saved_root / "process" / "c.pt", "c", None)},
            # Imported from another project's generate folder
            {"id": "f", "type": "audio", "file": self._asset(foreign / "generate" / "a.wav", "f", None)},
            {"id": "m", "type": "model", "checkpoint": self._asset(self.external, "m", None)},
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
        # The flag is inferred from where the file was
        self.assertTrue(G.nodes["a"]["file"]["project_relative"])
        self.assertFalse(G.nodes["f"]["file"]["project_relative"])
        self.assertFalse(G.nodes["m"]["checkpoint"]["project_relative"])

        graph.save()
        stored = self._stored_nodes(new_root)
        self.assertEqual(stored["a"]["file"]["path"], "generate/a.wav")
        self.assertTrue(stored["a"]["file"]["project_relative"])
        self.assertEqual(stored["f"]["file"]["path"], str(foreign / "generate" / "a.wav"))
        self.assertFalse(stored["f"]["file"]["project_relative"])

    def test_flag_not_folder_decides_storage(self) -> None:
        """A flagged file outside the app's usual folders stays relative; an unflagged one in them stays absolute."""
        graph = ParameterGraph(str(self.root))
        graph.project_name = "flags"
        graph.G.add_node("owned", id="owned", type="audio",
                         file=self._asset(self.root / "stems" / "bass.wav", "owned", True))
        graph.G.add_node("placed", id="placed", type="audio",
                         file=self._asset(self.root / "generate" / "dropped.wav", "placed", False))
        graph.save()

        stored = self._stored_nodes(self.root)
        self.assertEqual(stored["owned"]["file"]["path"], "stems/bass.wav")
        self.assertEqual(stored["placed"]["file"]["path"], str(self.root / "generate" / "dropped.wav"))

        moved = self.tmp / "moved"
        shutil.copytree(self.root, moved)
        loaded = ParameterGraph(str(moved))
        self.assertTrue(loaded.load())
        self.assertEqual(loaded.G.nodes["owned"]["file"]["path"], str(moved / "stems" / "bass.wav"))
        self.assertEqual(loaded.G.nodes["placed"]["file"]["path"], str(self.root / "generate" / "dropped.wav"))

    def test_flagged_absolute_stored_path_fails_load(self) -> None:
        G = nx.DiGraph()
        G.add_node("a", id="a", type="audio",
                   file=self._asset(self.root / "generate" / "a.wav", "a", True))
        self.root.mkdir(parents=True)
        data = {"project_name": "bad", "graph": nx.cytoscape_data(G, ident="id")}
        (self.root / "graph.json").write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(ValueError):
            ParameterGraph(str(self.root)).load()

    def test_flagged_path_outside_project_fails_save(self) -> None:
        graph = ParameterGraph(str(self.root))
        graph.project_name = "bad"
        graph.G.add_node("a", id="a", type="audio", file=self._asset(self.external, "a", True))
        with self.assertRaises(ValueError):
            graph.save()

    def test_moved_to_resets_flag_and_wire_dict_drops_it(self) -> None:
        owned = Asset(path=str(self.root / "generate" / "a.wav"), uid="a", project_relative=True)
        self.assertFalse(owned.moved_to("/engine/a.wav").project_relative)
        self.assertTrue(owned.moved_to(str(self.root / "cache" / "a"), project_relative=True).project_relative)

        audio = Audio(id="a", name="a", context={}, file=owned)
        self.assertTrue(audio.to_dict()["file"]["project_relative"])
        self.assertNotIn("project_relative", audio.to_wire_dict()["file"])
        self.assertFalse(audio.de_anchor().file.project_relative)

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

    def test_fork_references_unflagged_project_files_in_place(self) -> None:
        source = self._build(self.root)
        sample = self.root / "samples" / "kick.wav"
        sample.parent.mkdir(parents=True)
        sample.write_bytes(b"kick")

        target = ParameterGraph(str(self.tmp / "fork"))
        write_subgraph(collect_subgraph(source, ["user"], include_lineage=False), target)
        target.save()

        stored = self._stored_nodes(target.root)["user"]["file"]
        self.assertEqual(stored["path"], str(sample))
        self.assertFalse(stored["project_relative"])
        self.assertFalse((target.root / "samples").exists())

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
