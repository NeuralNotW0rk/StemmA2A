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

from transformers import AutoModelForCausalLM

from diffracture.actant import Actant
from diffracture.topology.bending import AblateElement
from diffracture.topology.grating import Grating
from diffracture.topology.lora import LoRAElement, find_lora_targets
from engine.model_adapters.hf_causal_lm_adapter import bake_model_folder
from operations.bake.merge import UnmergeableGratingError, merge_gratings

from tiny_lm import write_tiny_model

INPUT_IDS = torch.tensor([[5, 17, 42, 9, 101, 33]])


def lora_grating(model: torch.nn.Module, include: str, std: float, seed: int) -> Grating:
    """A LoRA grating on the matching weights, with random factors so it changes the output."""
    torch.manual_seed(seed)
    grating = Grating()
    for address, param, weight in find_lora_targets(model, include=include):
        element = LoRAElement.for_parameter(address, weight, rank=2, param=param)
        with torch.no_grad():
            element.params["lora_up"].normal_(0, std)
        grating.add_element(element)
    return grating


class BakeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.model_dir = self.tmp / "tiny-qwen"
        write_tiny_model(self.model_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def load(self, folder: Path | None = None) -> torch.nn.Module:
        return AutoModelForCausalLM.from_pretrained(folder or self.model_dir, dtype=torch.float32).eval()

    @staticmethod
    def logits(model: torch.nn.Module) -> torch.Tensor:
        with torch.no_grad():
            return model(INPUT_IDS).logits

    def hooked_logits(self, gratings: list[tuple[Grating, float]]) -> torch.Tensor:
        """The logits generation produces: the base model with every grating hooked on."""
        model = self.load()
        actant = Actant(model)
        for grating, strength in gratings:
            actant.activate(grating, injection_strategy="hook", strength=strength)
        try:
            return self.logits(model)
        finally:
            actant.deactivate()


class TestBakedModelName(unittest.TestCase):
    def test_names_the_sources(self) -> None:
        from operations.bake.bake import baked_model_name

        self.assertEqual(baked_model_name("Qwen", ["large-wasp"]), "Qwen (large-wasp)")
        self.assertEqual(baked_model_name("Qwen", ["a", "b"]), "Qwen (a + b)")
        self.assertEqual(baked_model_name("Qwen", ["a", "b", "c", "d", "e"]), "Qwen (a + b + c +2 more)")


class TestMergeMatchesGeneration(BakeTestCase):
    def test_untie_reproduces_hooked_output_layer(self) -> None:
        model = self.load()
        grating = lora_grating(model, r"(self_attn\.q_proj|lm_head)\.weight$", std=0.5, seed=1)
        expected = self.hooked_logits([(grating, 1.0)])

        report = merge_gratings(model, [(grating, 1.0)], tied_output="untie")

        self.assertTrue(report.untied)
        self.assertIn("lm_head", report.merged)
        self.assertFalse(model.config.tie_word_embeddings)
        self.assertNotEqual(model.lm_head.weight.data_ptr(), model.get_input_embeddings().weight.data_ptr())
        self.assertTrue(torch.allclose(self.logits(model), expected, atol=1e-5))
        # The input embeddings are untouched: only the output layer was bent
        self.assertTrue(torch.equal(model.get_input_embeddings().weight, self.load().get_input_embeddings().weight))

    def test_stacked_gratings_and_strength_add_up(self) -> None:
        model = self.load()
        first = lora_grating(model, r"mlp\.down_proj\.weight$", std=0.4, seed=2)
        second = lora_grating(model, r"(mlp\.down_proj|self_attn\.v_proj)\.weight$", std=0.4, seed=3)
        gratings = [(first, 1.0), (second, -0.5)]
        expected = self.hooked_logits(gratings)

        merge_gratings(model, gratings)

        self.assertTrue(torch.allclose(self.logits(model), expected, atol=1e-5))

    def test_shared_bends_input_embeddings_too(self) -> None:
        model = self.load()
        grating = lora_grating(model, r"lm_head\.weight$", std=0.5, seed=4)
        hooked = self.hooked_logits([(grating, 1.0)])

        report = merge_gratings(model, [(grating, 1.0)], tied_output="shared")

        self.assertFalse(report.untied)
        self.assertTrue(model.config.tie_word_embeddings)
        self.assertEqual(model.lm_head.weight.data_ptr(), model.get_input_embeddings().weight.data_ptr())
        self.assertFalse(torch.equal(model.get_input_embeddings().weight, self.load().get_input_embeddings().weight))
        self.assertFalse(torch.allclose(self.logits(model), hooked, atol=1e-5))

    def test_drop_leaves_output_layer_unbent(self) -> None:
        model = self.load()
        attention = lora_grating(model, r"self_attn\.q_proj\.weight$", std=0.5, seed=5)
        with_head = lora_grating(model, r"self_attn\.q_proj\.weight$", std=0.5, seed=5)
        head = lora_grating(model, r"lm_head\.weight$", std=0.5, seed=6)
        for element in head._nodes:
            with_head.add_element(element)
        expected = self.hooked_logits([(attention, 1.0)])

        report = merge_gratings(model, [(with_head, 1.0)], tied_output="drop")

        self.assertEqual(report.dropped, ["lm_head"])
        self.assertNotIn("lm_head", report.merged)
        self.assertTrue(model.config.tie_word_embeddings)
        self.assertTrue(torch.allclose(self.logits(model), expected, atol=1e-5))

    def test_switched_off_elements_are_skipped(self) -> None:
        model = self.load()
        grating = lora_grating(model, r"self_attn\.q_proj\.weight$", std=0.5, seed=7)
        for element in grating._nodes:
            element.active = False
        base = self.logits(model)

        report = merge_gratings(model, [(grating, 1.0)])

        self.assertEqual(report.merged, [])
        self.assertTrue(torch.equal(self.logits(model), base))

    def test_activation_bending_fails_without_changing_the_model(self) -> None:
        model = self.load()
        grating = lora_grating(model, r"self_attn\.q_proj\.weight$", std=0.5, seed=8)
        grating.add_element(AblateElement(address="model.layers.0.mlp.down_proj", indices=[0, 1]))
        base = self.logits(model)

        with self.assertRaisesRegex(UnmergeableGratingError, r"model\.layers\.0\.mlp\.down_proj \[ablate\]"):
            merge_gratings(model, [(grating, 1.0)])
        self.assertTrue(torch.equal(self.logits(model), base))

    def test_unknown_layer_fails(self) -> None:
        model = self.load()
        grating = Grating()
        grating.add_element(AblateElement(address="model.layers.9.mlp", indices=[0]))
        with self.assertRaisesRegex(ValueError, "names no layer"):
            merge_gratings(model, [(grating, 1.0)])


class TestBakedFolder(BakeTestCase):
    def test_saved_folder_reloads_with_the_merged_weights(self) -> None:
        grating = lora_grating(self.load(), r"(self_attn\.k_proj|lm_head)\.weight$", std=0.5, seed=9)
        expected = self.hooked_logits([(grating, 1.0)])
        out = self.tmp / "baked"

        bake_model_folder(self.model_dir, [(grating, 1.0)], "untie", out)

        for name in ("tokenizer.json", "tokenizer_config.json", "config.json", "model.safetensors"):
            self.assertTrue((out / name).is_file(), name)
        self.assertFalse(json.loads((out / "config.json").read_text())["tie_word_embeddings"])
        self.assertTrue(torch.allclose(self.logits(self.load(out)), expected, atol=1e-5))

    def test_tied_layout_survives_a_shared_bake(self) -> None:
        grating = lora_grating(self.load(), r"lm_head\.weight$", std=0.5, seed=10)
        out = self.tmp / "baked"
        bake_model_folder(self.model_dir, [(grating, 1.0)], "shared", out)
        self.assertTrue(json.loads((out / "config.json").read_text())["tie_word_embeddings"])
        baked = self.load(out)
        self.assertEqual(baked.lm_head.weight.data_ptr(), baked.get_input_embeddings().weight.data_ptr())

    def test_base_config_is_kept_in_its_own_format(self) -> None:
        # Older-format keys that transformers 5 would rewrite (rope_theta into rope_parameters,
        # torch_dtype into dtype); MLC LLM reads only these
        config_path = self.model_dir / "config.json"
        config = json.loads(config_path.read_text())
        config.pop("rope_parameters", None)
        config.pop("dtype", None)
        config.update({"rope_theta": 10000.0, "torch_dtype": "float32"})
        config_path.write_text(json.dumps(config))
        grating = lora_grating(self.load(), r"(self_attn\.k_proj|lm_head)\.weight$", std=0.5, seed=11)

        tied = self.tmp / "tied"
        bake_model_folder(self.model_dir, [(grating, 1.0)], "drop", tied)
        self.assertEqual(json.loads((tied / "config.json").read_text()), config)

        untied = self.tmp / "untied"
        bake_model_folder(self.model_dir, [(grating, 1.0)], "untie", untied)
        self.assertEqual(json.loads((untied / "config.json").read_text()), {**config, "tie_word_embeddings": False})
        self.assertFalse(self.load(untied).config.tie_word_embeddings)


if __name__ == "__main__":
    unittest.main()
