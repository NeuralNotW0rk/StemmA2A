import asyncio
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import torch

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import operations.audio  # noqa: F401  registers the DSP operations
from operations.dispatcher import dispatch_operation
from param_graph.elements.artifacts.audio_element import Audio
from param_graph.elements.base_elements import Asset
from param_graph.elements.collections.group_element import Group
from param_graph.graph import ParameterGraph
from utils.audio import save_audio

SAMPLE_RATE = 48000


class TestImmediateDspDispatch(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.pg = ParameterGraph(str(self.tmp / "project"))
        self.pg.save()

        source_path = self.tmp / "source.wav"
        save_audio(torch.rand(2, SAMPLE_RATE * 2) * 0.5 - 0.25, source_path, SAMPLE_RATE, format="wav")
        self.source = Audio(
            id="source_audio", name="source", context={},
            file=Asset(path=str(source_path), uid="source_audio", extension=".wav"),
            sample_rate=SAMPLE_RATE, duration=2.0,
        )
        self.pg.add_element(self.source)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _dispatch(self, operation, **params):
        payload = {"operation": operation, "params": {"source_audio": self.source.id, **params}}
        return asyncio.run(dispatch_operation(
            payload, self.pg, engine_provider=None, graph_lock=threading.Lock(),
            sample_rate=SAMPLE_RATE, data_cache_root=self.tmp / "cache",
        ))

    def test_single_result_adds_linked_artifact(self):
        response, status = self._dispatch("gain", gain_db=6.0)

        self.assertEqual(status, 200, response)
        artifact_id = response["node_id"]
        self.assertEqual(response["artifact"]["id"], artifact_id)
        self.assertIsInstance(self.pg.get_element(artifact_id), Audio)
        self.assertTrue(self.pg.G.has_edge(self.source.id, artifact_id))

    def test_batch_result_is_grouped(self):
        response, status = self._dispatch("slice", chunk_duration=0.5, overlap=0.0)

        self.assertEqual(status, 200, response)
        self.assertEqual(len(response["artifacts"]), 4)
        group = self.pg.get_element(response["node_id"])
        self.assertIsInstance(group, Group)
        self.assertCountEqual(group.member_ids, [a["id"] for a in response["artifacts"]])

    def test_overlapping_slices_stop_at_the_end(self):
        # A slice reaching the end of the clip is the last; no shorter fragments of its tail follow
        response, status = self._dispatch("slice", chunk_duration=1.0, overlap=0.5)

        self.assertEqual(status, 200, response)
        slices = sorted(response["artifacts"], key=lambda a: a["context"]["seconds_start"])
        self.assertEqual([a["context"]["seconds_start"] for a in slices], [0.0, 0.5, 1.0])
        self.assertEqual([a["duration"] for a in slices], [1.0, 1.0, 1.0])

    def test_onset_sensitivity_maps_to_threshold(self):
        from operations.audio.onset_slice import DEFAULT_ONSET_DELTA, onset_delta_from_sensitivity

        self.assertAlmostEqual(onset_delta_from_sensitivity(0.5), DEFAULT_ONSET_DELTA)
        self.assertAlmostEqual(onset_delta_from_sensitivity(0.0), 0.7)
        self.assertAlmostEqual(onset_delta_from_sensitivity(1.0), 0.007)
        for out_of_range in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                onset_delta_from_sensitivity(out_of_range)

    def test_higher_onset_sensitivity_never_gives_fewer_slices(self):
        counts = []
        for sensitivity in (0.0, 0.5, 1.0):
            response, status = self._dispatch("librosa_onset_slice", sensitivity=sensitivity, backtrack=True)
            self.assertEqual(status, 200, response)
            artifacts = response.get("artifacts") or [response["artifact"]]
            self.assertTrue(all(a["context"]["params"]["sensitivity"] == sensitivity for a in artifacts))
            counts.append(len(artifacts))
        self.assertLessEqual(counts[0], counts[1])
        self.assertLessEqual(counts[1], counts[2])
        self.assertLess(counts[0], counts[2])

    def _add_audio(self, node_id, tensor):
        path = self.tmp / f"{node_id}.wav"
        save_audio(tensor, path, SAMPLE_RATE, format="wav")
        element = Audio(
            id=node_id, name=node_id, context={},
            file=Asset(path=str(path), uid=node_id, extension=".wav"),
            sample_rate=SAMPLE_RATE, duration=tensor.shape[-1] / SAMPLE_RATE,
        )
        self.pg.add_element(element)
        return element

    def _dispatch_mix(self, source_ids, **params):
        payload = {"operation": "mix", "params": {"sources": source_ids, **params}}
        return asyncio.run(dispatch_operation(
            payload, self.pg, engine_provider=None, graph_lock=threading.Lock(),
            sample_rate=SAMPLE_RATE, data_cache_root=self.tmp / "cache",
        ))

    def test_mix_links_every_source(self):
        short = self._add_audio("short_audio", torch.full((2, SAMPLE_RATE), 0.25))

        response, status = self._dispatch_mix([self.source.id, short.id])

        self.assertEqual(status, 200, response)
        artifact_id = response["node_id"]
        self.assertAlmostEqual(response["artifact"]["duration"], 2.0)
        self.assertEqual(response["artifact"]["context"]["source_ids"], [self.source.id, short.id])
        self.assertTrue(self.pg.G.has_edge(self.source.id, artifact_id))
        self.assertTrue(self.pg.G.has_edge(short.id, artifact_id))

    def test_mix_applies_per_source_gain(self):
        from utils.audio import load_audio

        a = self._add_audio("a_audio", torch.full((2, SAMPLE_RATE), 0.25))
        b = self._add_audio("b_audio", torch.full((2, SAMPLE_RATE), 0.25))

        response, status = self._dispatch_mix([{"id": a.id, "strength": -6.0206}, {"id": b.id}])

        self.assertEqual(status, 200, response)
        self.assertEqual(response["artifact"]["context"]["params"]["gains_db"], [-6.0206, 0.0])
        mixed = load_audio("cpu", self.pg.get_element(response["node_id"]).file.path, SAMPLE_RATE)
        self.assertAlmostEqual(mixed.mean().item(), 0.375, places=3)

        _, status = self._dispatch_mix([{"id": a.id, "strength": "loud"}, {"id": b.id}])
        self.assertEqual(status, 400)

    def test_mix_rejects_too_few_or_unknown_sources(self):
        _, status = self._dispatch_mix([self.source.id])
        self.assertEqual(status, 400)
        _, status = self._dispatch_mix([self.source.id, "missing_audio"])
        self.assertEqual(status, 400)

    def test_mix_length_and_level_modes(self):
        from operations.audio.mix import mix_tensors

        a = torch.full((2, 4), 0.75)
        b = torch.full((2, 2), 0.5)
        self.assertEqual(mix_tensors([a, b], "longest", "sum").shape[-1], 4)
        self.assertEqual(mix_tensors([a, b], "shortest", "sum").shape[-1], 2)
        self.assertTrue(torch.allclose(mix_tensors([a, b], "longest", "sum")[:, 2:], a[:, 2:]))
        self.assertTrue(torch.allclose(mix_tensors([a, b], "shortest", "average"), torch.full((2, 2), 0.625)))
        self.assertAlmostEqual(mix_tensors([a, b], "longest", "sum_safe").abs().max().item(), 1.0)
        quiet = torch.full((2, 2), 0.1)
        self.assertTrue(torch.allclose(mix_tensors([quiet, quiet], "longest", "sum_safe"), torch.full((2, 2), 0.2)))

    def test_remainder_slice_is_kept(self):
        response, status = self._dispatch("slice", chunk_duration=0.75, overlap=0.0)

        self.assertEqual(status, 200, response)
        durations = sorted(a["duration"] for a in response["artifacts"])
        self.assertEqual(durations, [0.5, 0.75, 0.75])


if __name__ == "__main__":
    unittest.main()
