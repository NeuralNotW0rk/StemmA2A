import sys
import unittest
from pathlib import Path

import networkx as nx

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))
sys.path.insert(0, str(backend_dir / "scripts"))

from export_scene import cut_links, find_absolute_paths, resolve_ref, scrub_paths, select


def build_graph() -> nx.DiGraph:
    """A model feeding a room (a group of two clips, and an individual with an exemplar) and two loose clips."""
    G = nx.DiGraph()
    G.add_node("M", type="model", name="Model")
    G.add_node("R", type="room", name="Room")
    G.add_node("G", type="group", name="Group", room="R", member_ids=["a1", "a2"])
    G.add_node("a1", type="audio", name="first", parent="G")
    G.add_node("a2", type="audio", name="second", parent="G")
    G.add_node("I", type="individual", name="Individual", room="R")
    G.add_node("e1", type="audio", name="exemplar", parent="I")
    G.add_node("o1", type="audio", name="lonely", alias="dup")
    G.add_node("o2", type="audio", name="other", alias="dup")
    G.add_edge("M", "a1")
    G.add_edge("M", "o1")
    G.add_edge("a1", "I")
    return G


class TestSelection(unittest.TestCase):
    def setUp(self):
        self.G = build_graph()

    def test_no_refs_selects_everything(self):
        selected, flattened = select(self.G, [], with_ancestors=False)
        self.assertEqual(selected, set(self.G.nodes))
        self.assertEqual(flattened, set())

    def test_room_brings_its_contents_and_is_flattened(self):
        selected, flattened = select(self.G, ["Room"], with_ancestors=False)
        self.assertEqual(selected, {"G", "a1", "a2", "I", "e1"})
        self.assertEqual(flattened, {"R"})

    def test_compound_brings_its_children(self):
        selected, _ = select(self.G, ["I"], with_ancestors=False)
        self.assertEqual(selected, {"I", "e1"})

    def test_ancestors_add_upstream_elements(self):
        selected, _ = select(self.G, ["I"], with_ancestors=True)
        self.assertEqual(selected, {"I", "e1", "a1", "M"})

    def test_ancestors_skip_similarity_and_phenotype_links(self):
        self.G.add_edge("o1", "a1", type="spring", spring_type="near")
        self.G.add_edge("o2", "I", relation="shares_phenotype")
        selected, _ = select(self.G, ["I"], with_ancestors=True)
        self.assertEqual(selected, {"I", "e1", "a1", "M"})

    def test_refs_resolve_by_id_name_or_alias(self):
        self.assertEqual(resolve_ref(self.G, "o1"), "o1")
        self.assertEqual(resolve_ref(self.G, "lonely"), "o1")
        with self.assertRaisesRegex(ValueError, "names 2 elements"):
            resolve_ref(self.G, "dup")
        with self.assertRaisesRegex(ValueError, "No element"):
            resolve_ref(self.G, "nope")


class TestCutLinks(unittest.TestCase):
    def test_links_outside_the_scene_are_dropped(self):
        data = {"id": "x", "parent": "gone", "room": "R", "member_ids": ["a1", "gone"]}
        cut_links(data, kept={"x", "a1"})
        self.assertEqual(data, {"id": "x", "member_ids": ["a1"]})

    def test_links_inside_the_scene_are_kept(self):
        data = {"id": "x", "parent": "G", "room": "R"}
        cut_links(data, kept={"x", "G", "R"})
        self.assertEqual(data, {"id": "x", "parent": "G", "room": "R"})


class TestPathScrubbing(unittest.TestCase):
    def test_path_fields_become_file_names(self):
        data = {"file": {"path": "C:\\Users\\someone\\project\\clip.wav", "uid": "u"}, "path": "/home/someone/x.wav"}
        self.assertEqual(scrub_paths(data), {"file": {"path": "clip.wav", "uid": "u"}, "path": "x.wav"})
        self.assertEqual(find_absolute_paths(scrub_paths(data)), [])

    def test_paths_in_other_fields_are_reported(self):
        leaks = find_absolute_paths({"context": {"note": "from D:\\samples\\kick.wav"}}, "data")
        self.assertEqual(len(leaks), 1)
        self.assertTrue(leaks[0].startswith("data.context.note"))


if __name__ == "__main__":
    unittest.main()
