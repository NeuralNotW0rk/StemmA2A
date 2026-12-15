import asyncio
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import app as app_module
from diffracture.topology.bending import AblateElement, InvertElement
from diffracture.topology.base_element import Element
from diffracture.topology.grating import Grating as DiffractureGrating
from diffracture.topology.lora import LoRAElement
from engine.engine_provider import EngineProvider
from engine.remote_engine import RemoteEngine
from param_graph.elements.artifacts.grating_element import Grating
from param_graph.elements.base_elements import Asset
from param_graph.graph import ParameterGraph


class TestGratingCompatibility(unittest.TestCase):
    """Gratings that don't fit a model are refused on import and at generation, instead of being skipped."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)
        for name in ("param_graph", "engine_provider", "trigger_embedding_update"):
            self.addCleanup(setattr, app_module, name, getattr(app_module, name))

        EngineProvider._engine_instance = None
        self.graph = ParameterGraph(self.tmp_dir)
        self.provider = EngineProvider(data_root=self.tmp_dir)
        app_module.param_graph = self.graph
        app_module.engine_provider = self.provider
        app_module.trigger_embedding_update = MagicMock()
        self.client = app_module.app.test_client()

        self.engine = self.provider.get_engine()
        self.model = asyncio.run(self.engine.register_model(
            "stylegan2", name="Test StyleGAN2", checkpoint_path="", size=256, channel_multiplier=2
        ))
        self.graph.add_element(self.model)
        self.graph.save()
        self.weight = next(
            layer["shape"] for layer in asyncio.run(self.engine.get_model_layers(self.model))
            if layer["address"] == "conv1.conv"
        )

    def save_grating(self, *elements: Element) -> str:
        grating = DiffractureGrating()
        for element in elements:
            grating.add_element(element)
        path = str(Path(self.tmp_dir) / "imported.safetensors")
        grating.save(path)
        return path

    def lora(self, address: str = "conv1.conv", extra_inputs: int = 0) -> LoRAElement:
        _, out_features, in_features, *kernel = self.weight
        return LoRAElement(
            address, rank=2, alpha=2.0, in_features=in_features + extra_inputs, out_features=out_features,
            kernel_size=tuple(kernel), layout={"out_dim": 1, "in_dims": [2, 3, 4]}
        )

    def import_grating(self, path: str) -> dict:
        resp = self.client.post("/register_grating", json={
            "name": "Imported", "checkpoint_path": path, "base_model_id": self.model.id
        })
        self.assertEqual(resp.status_code, 202, resp.get_json())
        for _ in range(1200):
            status = self.client.get(f"/job_status/{resp.get_json()['job_id']}").get_json()
            if status["status"] in ("completed", "failed"):
                return status
            time.sleep(0.05)
        self.fail("Import timed out")

    def grating_nodes(self) -> list[str]:
        return [n for n, data in self.graph.G.nodes(data=True) if data.get("type") == "grating"]

    def test_import_accepts_a_matching_grating(self) -> None:
        status = self.import_grating(self.save_grating(self.lora()))
        self.assertEqual(status["status"], "completed", status.get("error"))
        grating_id = status["result"]["id"]
        self.assertEqual(self.grating_nodes(), [grating_id])
        self.assertTrue(self.graph.G.has_edge(self.model.id, grating_id))

    def test_import_refuses_a_partial_match_and_lists_every_problem(self) -> None:
        status = self.import_grating(self.save_grating(
            self.lora(), self.lora("no.such.layer"), self.lora("convs.0.conv", extra_inputs=1)
        ))
        self.assertEqual(status["status"], "failed")
        self.assertIn("no.such.layer", status["error"])
        self.assertIn("convs.0.conv", status["error"])
        self.assertNotIn("- conv1.conv", status["error"])
        self.assertEqual(self.grating_nodes(), [])

    def test_imported_gratings_without_weights_get_distinct_ids(self) -> None:
        ids = []
        for element in (AblateElement("conv1.conv"), InvertElement("conv1.conv"), AblateElement("conv1.conv", indices=[3])):
            status = self.import_grating(self.save_grating(element))
            self.assertEqual(status["status"], "completed", status.get("error"))
            ids.append(status["result"]["id"])
        self.assertEqual(len(set(ids)), 3)
        self.assertCountEqual(self.grating_nodes(), ids)

    def test_import_rejects_an_unknown_model(self) -> None:
        resp = self.client.post("/register_grating", json={
            "checkpoint_path": self.save_grating(self.lora()), "base_model_id": "missing"
        })
        self.assertEqual(resp.status_code, 404)

    def test_generate_refuses_a_grating_that_does_not_fit(self) -> None:
        path = self.save_grating(self.lora(), self.lora("no.such.layer"))
        artifact = Grating(
            id="g", name="Foreign", file=Asset(path=path, uid="g", extension=".safetensors"),
            base_model_id="another_model", context={}
        )

        async def run() -> dict:
            job_id = await self.engine.execute(
                "generate", model_element=self.model, grating_elements=[artifact], grating_strengths=[1.0],
                gratings=[{"id": "g", "strength": 1.0}], seed=1, truncation=0.7
            )
            while (status := await self.engine.get_job_status(job_id))["status"] in ("pending", "running"):
                await asyncio.sleep(0.05)
            return status

        status = asyncio.run(run())
        self.assertEqual(status["status"], "failed")
        self.assertIn("Grating 'Foreign' doesn't fit this model", status["error"])
        self.assertIn("no.such.layer", status["error"])

    def test_remote_engine_runs_the_check_on_the_service(self) -> None:
        remote = RemoteEngine("http://engine.invalid", data_root=self.tmp_dir)
        remote.execute = AsyncMock(return_value="job")
        remote.get_job_status = AsyncMock(side_effect=[
            {"status": "running"}, {"status": "completed", "result": ["a problem"]}
        ])
        self.assertEqual(asyncio.run(remote.check_grating(self.model, MagicMock())), ["a problem"])
        self.assertEqual(remote.execute.await_args.args, ("check_grating",))

        remote.get_job_status = AsyncMock(return_value={"status": "failed", "error": "boom"})
        with self.assertRaisesRegex(RuntimeError, "boom"):
            asyncio.run(remote.check_grating(self.model, MagicMock()))


if __name__ == "__main__":
    unittest.main()
