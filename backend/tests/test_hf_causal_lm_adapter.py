import asyncio
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import torch

backend_dir = Path(__file__).resolve().parent.parent
for path in (backend_dir, backend_dir / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


from diffracture.actant import Actant
from diffracture.topology.bending import AblateElement
from diffracture.topology.grating import Grating
from diffracture.topology.lora import LoRAElement, find_lora_targets
from engine.model_adapters.hf_causal_lm_adapter import HFCausalLMAdapter, validate_checkpoint_dir
from param_graph.elements.artifacts.grating_element import Grating as GratingArtifact
from param_graph.elements.artifacts.text_element import Text
from param_graph.elements.base_elements import Asset
from utils.uid import UIDMismatchError, XXH3_64, path_from_uid

from tiny_lm import write_tiny_model


class HFCausalLMTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.model_dir = self.tmp / "tiny-qwen"
        write_tiny_model(self.model_dir)
        self.adapter = HFCausalLMAdapter()
        self.adapter.device = "cpu"
        self.adapter.dtype = torch.float32
        self.info = self.adapter.register_model(source="local", checkpoint_path=str(self.model_dir), name="Tiny")

    def tearDown(self) -> None:
        self.adapter.cleanup()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def generate(self, **kwargs: object) -> tuple[Text, str]:
        params = {"prompt": "tell me a story", "max_new_tokens": 12, "temperature": 0.0, **kwargs}
        return self.adapter.generate(**params)


class TestRegistration(HFCausalLMTestCase):
    def test_model_is_identified_by_folder_contents(self) -> None:
        expected = XXH3_64().from_directory(self.model_dir)
        self.assertEqual(self.info.id, expected)
        self.assertEqual(self.info.checkpoint.uid, expected)
        self.assertEqual(self.info.adapter, "hf_causal_lm")
        self.assertEqual(self.info.output_type, "text")
        self.assertEqual(self.info.config["architectures"], ["Qwen2ForCausalLM"])
        self.assertGreater(self.info.checkpoint.size, 0)

    def test_folder_without_safetensors_is_rejected(self) -> None:
        for weights in self.model_dir.glob("*.safetensors"):
            weights.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "safetensors"):
            validate_checkpoint_dir(self.model_dir)

    def test_non_causal_model_is_rejected(self) -> None:
        config_path = self.model_dir / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["architectures"] = ["Qwen2Model"]
        config_path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "ForCausalLM"):
            validate_checkpoint_dir(self.model_dir)

    def test_changed_folder_fails_verification(self) -> None:
        (self.model_dir / "extra.txt").write_text("changed", encoding="utf-8")
        with self.assertRaises(UIDMismatchError):
            self.adapter.load_model(self.info)


class TestGeneration(HFCausalLMTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.adapter.load_model(self.info)

    def test_greedy_generation_is_reproducible(self) -> None:
        first, first_text = self.generate()
        second, second_text = self.generate()
        self.assertEqual(first_text, second_text)
        self.assertEqual(first.id, second.id)
        self.assertEqual(first.id, XXH3_64().from_string(first_text))

    def test_seed_reproduces_sampling(self) -> None:
        _, a = self.generate(temperature=1.5, seed=7)
        _, b = self.generate(temperature=1.5, seed=7)
        self.assertEqual(a, b)

    def test_artifact_records_prompt_and_settings(self) -> None:
        artifact, text = self.generate(system_prompt="be brief")
        self.assertEqual(artifact.type, "text")
        self.assertEqual(artifact.file.extension, ".txt")
        self.assertEqual(artifact.preview, text[:280])
        self.assertGreater(artifact.num_tokens, 0)
        self.assertLessEqual(artifact.num_tokens, 12)
        self.assertEqual(artifact.context["prompt"], "tell me a story")
        self.assertEqual(artifact.context["system_prompt"], "be brief")
        self.assertIn(artifact.context["finish_reason"], ("stop", "length"))

    def test_chat_template_wraps_prompt(self) -> None:
        wrapped = self.adapter.build_prompt("tell me", "be brief", use_chat_template=True)
        self.assertIn("system be brief", wrapped)
        self.assertTrue(wrapped.endswith("assistant "))
        self.assertEqual(self.adapter.build_prompt("tell me", "", use_chat_template=False), "tell me")

    def test_empty_prompt_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "prompt"):
            self.generate(prompt="  ")


class TestMissingChatTemplate(unittest.TestCase):
    def test_chat_prompt_without_template_fails(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        try:
            write_tiny_model(tmp, chat_template=None)
            adapter = HFCausalLMAdapter()
            adapter.device, adapter.dtype = "cpu", torch.float32
            adapter.load_model(adapter.register_model(source="local", checkpoint_path=str(tmp)))
            with self.assertRaisesRegex(ValueError, "chat template"):
                adapter.generate(prompt="tell me", use_chat_template=True, temperature=0.0, max_new_tokens=4)
            _, text = adapter.generate(prompt="tell me", use_chat_template=False, temperature=0.0, max_new_tokens=4)
            self.assertIsInstance(text, str)
            adapter.cleanup()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestBending(HFCausalLMTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.adapter.load_model(self.info)
        self.input_ids = self.adapter.tokenizer("tell me a story", return_tensors="pt")["input_ids"]

    def logits(self) -> torch.Tensor:
        with torch.no_grad():
            return self.adapter.model(self.input_ids).logits

    def assert_bends_and_restores(self, grating: Grating) -> None:
        base = self.logits()
        actant = Actant(self.adapter.model)
        actant.activate(grating, injection_strategy="hook")
        bent = self.logits()
        actant.deactivate()
        self.assertGreater((bent - base).abs().mean().item(), 1e-3)
        self.assertTrue(torch.allclose(self.logits(), base))

    def test_lora_on_attention_projections(self) -> None:
        grating = Grating()
        targets = find_lora_targets(self.adapter.model, include=r"self_attn\.(q|v)_proj\.weight$")
        self.assertEqual(len(targets), 4)
        for address, param, weight in targets:
            element = LoRAElement.for_parameter(address, weight, rank=2, param=param)
            with torch.no_grad():
                element.params["lora_up"].normal_(0, 0.5)
            grating.add_element(element)
        self.assert_bends_and_restores(grating)

    def test_activation_ablation_on_mlp(self) -> None:
        grating = Grating()
        grating.add_element(AblateElement(address="model.layers.0.mlp.down_proj", indices=list(range(16))))
        self.assert_bends_and_restores(grating)

    def test_layers_list_transformer_projections(self) -> None:
        from engine.local_engine import LocalEngine

        # Built without __init__, which would start the job worker and load encoders
        layers = LocalEngine.__new__(LocalEngine)._extract_model_layers(self.adapter.model)
        addresses = {layer["address"] for layer in layers}
        self.assertIn("model.layers.0.self_attn.q_proj", addresses)
        self.assertIn("model.layers.1.mlp.down_proj", addresses)
        self.assertFalse(any(layer["spatial_output"] for layer in layers))


class TestEngineGeneration(unittest.TestCase):
    """The engine applies a grating artifact, generates, and stores the text in the CAS cache."""

    def test_generate_with_grating_writes_text_asset(self) -> None:
        from engine.local_engine import LocalEngine

        tmp = Path(tempfile.mkdtemp())
        try:
            model_dir = tmp / "tiny-qwen"
            write_tiny_model(model_dir)
            engine = LocalEngine(data_root=str(tmp / "data"))
            info = asyncio.run(engine.register_model("hf_causal_lm", source="local", checkpoint_path=str(model_dir)))

            grating = Grating()
            grating.add_element(AblateElement(address="model.layers.0.mlp.down_proj", indices=[0, 1, 2]))
            grating_path = tmp / "ablate.safetensors"
            grating.save(str(grating_path))
            grating_artifact = GratingArtifact(
                id="ablate-grating",
                name="Ablate",
                context={},
                file=Asset(path=str(grating_path), uid="ablate-grating", extension=".safetensors"),
                base_model_id=info.id,
            )

            artifact = asyncio.run(engine._generate_logic(
                model_element=info,
                grating_elements=[grating_artifact],
                prompt="tell me a story",
                max_new_tokens=8,
                temperature=0.0,
            ))

            self.assertEqual(artifact.type, "text")
            stored = Path(artifact.file.path)
            self.assertEqual(stored, tmp / "data" / path_from_uid(artifact.id))
            text = stored.read_text(encoding="utf-8")
            self.assertEqual(XXH3_64().from_string(text), artifact.id)
            self.assertEqual(artifact.context["grating_ids"], ["ablate-grating"])
            engine.model_cache.clear()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestTextContentRoute(unittest.TestCase):
    """The client reads a text node's contents through /text_content."""

    def setUp(self) -> None:
        import app as app_module
        from param_graph.graph import ParameterGraph

        self.app_module = app_module
        self.tmp = Path(tempfile.mkdtemp())
        self.old_graph = app_module.param_graph
        self.graph = ParameterGraph(str(self.tmp / "project"))
        self.graph.project_name = "TextContentTest"
        app_module.param_graph = self.graph
        self.client = app_module.app.test_client()

    def tearDown(self) -> None:
        self.app_module.param_graph = self.old_graph
        shutil.rmtree(self.tmp, ignore_errors=True)

    def add_text(self, content: str, write_file: bool = True) -> Text:
        uid = XXH3_64().from_string(content)
        path = self.tmp / "project" / path_from_uid(uid)
        if write_file:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
        text = Text(id=uid, name="t", context={}, file=Asset(path=str(path), uid=uid, extension=".txt"))
        self.graph.add_element(text)
        return text

    def test_returns_file_contents(self) -> None:
        content = "Bent lighthouse,\nbent sea. ✶"
        text = self.add_text(content)
        resp = self.client.get(f"/text_content/{text.id}")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["text"], content)

    def test_missing_file_is_404(self) -> None:
        text = self.add_text("gone", write_file=False)
        resp = self.client.get(f"/text_content/{text.id}")
        self.assertEqual(resp.status_code, 404)
        self.assertIn("missing", resp.get_json()["error"])

    def test_unknown_node_is_404(self) -> None:
        resp = self.client.get("/text_content/not-a-node")
        self.assertEqual(resp.status_code, 404)

    def test_non_text_node_is_rejected(self) -> None:
        from param_graph.elements.artifacts.image_element import Image

        image = Image(id="img", name="i", context={}, file=Asset(path="", uid="img", extension=".png"))
        self.graph.add_element(image)
        resp = self.client.get("/text_content/img")
        self.assertEqual(resp.status_code, 400)


class TestGenerateThroughApp(unittest.TestCase):
    """Import and generate through the HTTP routes the client uses, with a real local engine."""

    def setUp(self) -> None:
        from unittest.mock import MagicMock

        import app as app_module
        from engine.engine_provider import EngineProvider
        from param_graph.graph import ParameterGraph

        self.app_module = app_module
        self.tmp = Path(tempfile.mkdtemp())
        self.model_dir = self.tmp / "tiny-qwen"
        write_tiny_model(self.model_dir)

        self.saved = {
            name: getattr(app_module, name)
            for name in ("param_graph", "engine_provider", "trigger_embedding_update")
        }
        app_module.trigger_embedding_update = MagicMock()
        self.graph = ParameterGraph(str(self.tmp / "project"))
        self.graph.project_name = "TextGenerateTest"
        self.graph.save()
        app_module.param_graph = self.graph
        EngineProvider._engine_instance = None
        app_module.engine_provider = EngineProvider(data_root=str(self.tmp / "project"))
        self.client = app_module.app.test_client()

    def tearDown(self) -> None:
        from engine.engine_provider import EngineProvider

        self.app_module.engine_provider.get_engine().model_cache.clear()
        for name, value in self.saved.items():
            setattr(self.app_module, name, value)
        EngineProvider._engine_instance = None
        shutil.rmtree(self.tmp, ignore_errors=True)

    def wait(self, job_id: str) -> dict:
        import time

        deadline = time.time() + 120
        while time.time() < deadline:
            data = self.client.get(f"/job_status/{job_id}").get_json()
            if data.get("status") in ("completed", "failed"):
                self.assertEqual(data["status"], "completed", data.get("error"))
                return data
            time.sleep(0.05)
        self.fail(f"Job {job_id} timed out")

    def import_model(self) -> str:
        resp = self.client.post("/register_model", json={
            "adapter": "hf_causal_lm", "source": "local", "checkpoint_path": str(self.model_dir), "name": "Tiny",
        })
        self.assertEqual(resp.status_code, 202, resp.get_json())
        return self.wait(resp.get_json()["job_id"])["result"]["id"]

    def run_operation(self, payload: dict) -> dict:
        resp = self.client.post("/execute_operation", json=payload)
        self.assertEqual(resp.status_code, 202, resp.get_json())
        return self.wait(resp.get_json()["job_id"])

    def test_scatter_from_text_then_generate_exemplar(self) -> None:
        from operations.evolution.resolution import collect_exemplar_presets, find_exemplar, find_exemplars
        from param_graph.elements.artifacts.individual_element import Individual

        model_id = self.import_model()
        prompt = {"prompt": "tell me a story", "max_new_tokens": 6, "temperature": 0.0}
        text_id = self.run_operation({"operation": "generate", "model": model_id, **prompt})["node_id"]
        text_node = self.graph.get_element(text_id)

        # Scattering a text wraps it as a generation-0 individual whose exemplar it becomes
        result = self.run_operation({
            "operation": "scatter",
            "initiator": text_node.to_dict(),
            "offspring_size": 2,
            "noise_scale": 0.5,
            "mutation_rate": 1.0,
            "generate_exemplars": True,
        })["result"]
        offspring_ids = result["individual_ids"]
        self.assertEqual(len(offspring_ids), 2)

        # Auto-generated exemplars inherit the precursor's prompt and settings, one text per child
        self.assertEqual(len(result["job_ids"]), 2)
        for job_id in result["job_ids"]:
            self.wait(job_id)
        for child_id in offspring_ids:
            auto = find_exemplars(child_id, self.graph)
            self.assertEqual(len(auto), 1, child_id)
            self.assertIsInstance(auto[0], Text)
            self.assertEqual(auto[0].context["prompt"], "tell me a story")
            self.assertEqual(auto[0].context["individual_ids"], [child_id])
        gen0_id = next(
            source for source, _, data in self.graph.G.in_edges(offspring_ids[0], data=True)
            if data.get("relation") == "parent"
        )
        self.assertIsInstance(self.graph.get_element(gen0_id), Individual)
        self.assertEqual(find_exemplar(gen0_id, self.graph).id, text_id)

        # Names are plain slugs; the generation and index are a generated alias
        self.assertEqual(self.graph.G.nodes[gen0_id]["alias"], "Gen 0")
        for index, child_id in enumerate(offspring_ids, start=1):
            self.assertEqual(self.graph.G.nodes[child_id]["alias"], f"Gen 1 #{index}")
            self.assertRegex(self.graph.get_element(child_id).name, r"^[a-z]+-[a-z]+$")

        # A further exemplar with a new prompt, generated from the offspring by hand
        offspring = self.graph.get_element(offspring_ids[0])
        auto_id = find_exemplar(offspring.id, self.graph).id
        exemplar_id = self.run_operation({
            "operation": "generate", "initiator": offspring.to_dict(), "params": {**prompt, "prompt": "the sea"},
        })["node_id"]
        self.assertEqual(self.graph.G.nodes[exemplar_id].get("parent"), offspring.id)
        self.assertEqual({e.id for e in find_exemplars(offspring.id, self.graph)}, {auto_id, exemplar_id})

        form = json.loads((backend_dir / "engine" / "model_adapters" / "hf_causal_lm.json").read_text())["generate"]
        presets = collect_exemplar_presets([offspring.id], self.graph, form)
        sources = {s["exemplar_id"] for p in presets for s in p["sources"]}
        self.assertEqual(sources, {auto_id, exemplar_id, text_id})
        self.assertEqual(sorted(p["params"]["prompt"] for p in presets), ["tell me a story", "the sea"])

    def test_bake_offspring_into_a_model(self) -> None:
        from operations.bake.bake import PROVENANCE_FILE

        model_id = self.import_model()
        prompt = {"prompt": "tell me a story", "max_new_tokens": 6, "temperature": 0.0}
        text_id = self.run_operation({"operation": "generate", "model": model_id, **prompt})["node_id"]
        result = self.run_operation({
            "operation": "scatter", "initiator": self.graph.get_element(text_id).to_dict(),
            "offspring_size": 1, "noise_scale": 0.5, "mutation_rate": 1.0,
        })["result"]
        child = self.graph.get_element(result["individual_ids"][0])

        # The client only polls (and refreshes the graph when done) if the job reports itself pending
        resp = self.client.post("/execute_operation", json={"operation": "bake", "initiator": child.to_dict()})
        self.assertEqual(resp.status_code, 202)
        self.assertEqual(resp.get_json()["status"], "pending")
        baked = self.wait(resp.get_json()["job_id"])["result"]

        node = self.graph.get_element(baked["node_id"])
        self.assertEqual(node.adapter, "hf_causal_lm")
        self.assertEqual(node.name, f"Tiny ({child.name})")
        folder = Path(node.checkpoint.path)
        self.assertEqual(folder, self.tmp / "project" / path_from_uid(node.id))
        self.assertEqual(XXH3_64().from_directory(folder), node.id)
        provenance = json.loads((folder / PROVENANCE_FILE).read_text(encoding="utf-8"))
        self.assertEqual(provenance["sources"][0]["id"], child.id)
        self.assertEqual(provenance["tied_output"], "untie")
        # wrap_individual puts a gene on every linear layer, the tied output layer included
        self.assertIn("lm_head", baked["merged_layers"])
        self.assertTrue(baked["untied_output"])
        self.assertEqual(self.graph.G.get_edge_data(child.id, node.id).get("relation"), "baked_to")

        # Baking the same source again reuses the content-addressed model
        again = self.run_operation({"operation": "bake", "initiator": child.to_dict()})["result"]
        self.assertEqual(again["node_id"], node.id)

        dropped = self.run_operation({
            "operation": "bake", "initiator": child.to_dict(), "params": {"tied_output": "drop", "name": "Dropped"},
        })["result"]
        self.assertEqual(dropped["dropped_layers"], ["lm_head"])
        self.assertNotEqual(dropped["node_id"], node.id)

        # The baked model generates like any imported model
        baked_text = self.run_operation({"operation": "generate", "model": node.id, **prompt})
        self.assertIsInstance(self.graph.get_element(baked_text["node_id"]), Text)

    def test_export_model_copies_its_folder(self) -> None:
        import time

        model_id = self.import_model()
        model = self.graph.get_element(model_id)
        destination = self.tmp / "exports"
        destination.mkdir()

        # Right-clicking a model sends it as the initiator; the folder is named after the model
        resp = self.client.post("/execute_operation", json={
            "operation": "export_model", "initiator": model.to_dict(), "params": {"destination": str(destination)},
        })
        self.assertEqual(resp.status_code, 202, resp.get_json())
        self.assertEqual(resp.get_json()["status"], "pending")
        result = self.wait(resp.get_json()["job_id"])["result"]
        exported = destination / "Tiny"
        self.assertEqual(Path(result["export_path"]), exported)
        self.assertEqual(XXH3_64().from_directory(exported), model.id)
        self.assertEqual(sorted(p.name for p in destination.iterdir()), ["Tiny"])

        # An existing folder is never overwritten
        resp = self.client.post("/execute_operation", json={
            "operation": "export_model", "params": {"model": model_id, "destination": str(destination)},
        })
        job_id = resp.get_json()["job_id"]
        deadline = time.time() + 30
        status: dict = {}
        while time.time() < deadline:
            status = self.client.get(f"/job_status/{job_id}").get_json()
            if status.get("status") in ("completed", "failed"):
                break
            time.sleep(0.05)
        self.assertEqual(status.get("status"), "failed")
        self.assertIn("already exists", status["error"])
        self.assertEqual(sorted(p.name for p in destination.iterdir()), ["Tiny"])

        renamed = self.run_operation({
            "operation": "export_model",
            "params": {"model": model_id, "destination": str(destination), "folder_name": "copy: two?"},
        })["result"]
        self.assertEqual(Path(renamed["export_path"]).name, "copy_ two_")

    def test_lineage_without_output_layer_bakes_tied(self) -> None:
        from evolution.genome import LoRAGenome

        model_id = self.import_model()
        prompt = {"prompt": "tell me a story", "max_new_tokens": 6, "temperature": 0.0}
        text = self.graph.get_element(self.run_operation({"operation": "generate", "model": model_id, **prompt})["node_id"])

        resp = self.client.post("/execute_operation", json={
            "operation": "wrap_individual", "initiator": text.to_dict(), "bend_output_layer": False,
        })
        self.assertEqual(resp.status_code, 200, resp.get_json())
        gen0 = self.graph.get_element(resp.get_json()["node_id"])
        self.assertFalse(gen0.context["bend_output_layer"])
        addresses = {gene.address for gene in LoRAGenome.load(gen0.file.path)}
        self.assertNotIn("lm_head", addresses)
        self.assertIn("model.layers.0.mlp.down_proj", addresses)

        child_id = self.run_operation({
            "operation": "scatter", "initiator": gen0.to_dict(),
            "offspring_size": 1, "noise_scale": 0.5, "mutation_rate": 1.0,
        })["result"]["individual_ids"][0]
        self.assertNotIn("lm_head", {g.address for g in LoRAGenome.load(self.graph.get_element(child_id).file.path)})

        # Even the default Untie has nothing to untie, so the baked model keeps the tied layout
        baked = self.run_operation({"operation": "bake", "initiator": self.graph.get_element(child_id).to_dict()})["result"]
        self.assertNotIn("lm_head", baked["merged_layers"])
        self.assertFalse(baked["untied_output"])
        self.assertEqual(baked["dropped_layers"], [])
        self.assertTrue(self.graph.get_element(baked["node_id"]).config["tie_word_embeddings"])

    def test_output_layer_toggle_refuses_a_grating_that_bends_it(self) -> None:
        model_id = self.import_model()
        grating = Grating()
        grating.add_element(LoRAElement.for_parameter("lm_head", torch.zeros(300, 32), rank=1, param="weight"))
        path = self.tmp / "head.safetensors"
        grating.save(str(path))
        artifact = GratingArtifact(
            id="head-g", name="Head", context={"model_id": model_id},
            file=Asset(path=str(path), uid="head-g", extension=".safetensors"), base_model_id=model_id,
        )
        self.graph.add_element(artifact)

        resp = self.client.post("/execute_operation", json={
            "operation": "wrap_individual", "initiator": artifact.to_dict(), "model": model_id,
            "bend_output_layer": False,
        })
        self.assertEqual(resp.status_code, 400)
        self.assertIn("bends the output layer (lm_head)", resp.get_json()["error"])

    def test_bake_rejects_activation_bending(self) -> None:
        from diffracture.topology.bending import AblateElement as Ablate

        model_id = self.import_model()
        grating = Grating()
        grating.add_element(Ablate(address="model.layers.0.mlp.down_proj", indices=[0]))
        path = self.tmp / "ablate.safetensors"
        grating.save(str(path))
        artifact = GratingArtifact(
            id="ablate-g", name="Ablate", context={},
            file=Asset(path=str(path), uid="ablate-g", extension=".safetensors"), base_model_id=model_id,
        )
        self.graph.add_element(artifact)

        resp = self.client.post("/execute_operation", json={"operation": "bake", "initiator": artifact.to_dict()})
        job_id = resp.get_json()["job_id"]
        import time
        deadline = time.time() + 60
        while time.time() < deadline:
            data = self.client.get(f"/job_status/{job_id}").get_json()
            if data.get("status") in ("completed", "failed"):
                break
            time.sleep(0.05)
        self.assertEqual(data["status"], "failed")
        self.assertIn("bend activations", data["error"])
        self.assertFalse((self.tmp / "project" / "tmp" / f"bake_{job_id}").exists())

    def test_import_then_generate_batch(self) -> None:
        model_id = self.import_model()
        model = self.graph.get_element(model_id)
        self.assertEqual(model.adapter, "hf_causal_lm")
        self.assertTrue(any(layer["address"].endswith("q_proj") for layer in model.layers))

        texts = []
        for seed in (1, 2):
            resp = self.client.post("/execute_operation", json={
                "operation": "generate",
                "model": model_id,
                "prompt": "tell me a story",
                "max_new_tokens": 8,
                "temperature": 1.5,
                "seed": seed,
                "group_id": "text-batch",
            })
            self.assertEqual(resp.status_code, 202, resp.get_json())
            done = self.wait(resp.get_json()["job_id"])
            self.assertEqual(done["message"], "Text generated and registered successfully.")
            texts.append(done["artifact"])

        for artifact in texts:
            node = self.graph.get_element(artifact["id"])
            self.assertIsInstance(node, Text)
            self.assertEqual(node.context["operation"], "generate")
            self.assertEqual(Path(node.file.path).read_text(encoding="utf-8")[:280], node.preview)
            resp = self.client.get(f"/text_content/{node.id}")
            self.assertEqual(resp.status_code, 200)
        self.assertEqual(self.graph.get_element("text-batch").member_type, "text")


if __name__ == "__main__":
    unittest.main()
