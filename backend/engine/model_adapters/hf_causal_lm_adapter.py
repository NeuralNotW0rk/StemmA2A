"""Adapter for Hugging Face causal language models (e.g. Qwen2.5-0.5B-Instruct), generating Text artifacts."""
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from coolname import generate_slug
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    StoppingCriteria,
    StoppingCriteriaList,
)

from .base_adapter import ModelAdapter, operation
from ..cancellation import raise_if_cancelled
from param_graph.elements.base_elements import Asset, GraphElement
from param_graph.elements.artifacts.text_element import Text
from param_graph.elements.models.hf_causal_lm_element import HFCausalLMModel
from utils.filesystem import get_path_size
from utils.hf_hub import hub_online
from utils.uid import UIDMismatchError

if TYPE_CHECKING:
    from operations.bake.merge import MergeReport

# The files a model folder is made of. Downloads from the Hub are limited to these, so README images,
# ONNX exports and duplicate PyTorch .bin weights don't become part of the model's identity.
HUB_ALLOW_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "*.jinja"]
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
PREVIEW_CHARS = 280


def validate_checkpoint_dir(checkpoint_dir: Path) -> dict:
    """
    Checks that a folder holds a loadable causal language model and returns its config.json.
    Only safetensors weights are accepted: pickled .bin weights can run code when loaded.
    """
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Model folder not found: '{checkpoint_dir}'")

    config_path = checkpoint_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"'{checkpoint_dir}' has no config.json, so it isn't a Hugging Face model folder.")
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    architectures = config.get("architectures") or []
    if not any(arch.endswith("ForCausalLM") for arch in architectures):
        raise ValueError(
            f"'{checkpoint_dir}' is a {architectures or 'model without an architecture'}, not a causal language "
            "model (its config.json should list an architecture ending in 'ForCausalLM')."
        )
    if not any(checkpoint_dir.glob("*.safetensors")):
        raise FileNotFoundError(f"'{checkpoint_dir}' has no .safetensors weights.")
    if not any((checkpoint_dir / name).is_file() for name in TOKENIZER_FILES):
        raise FileNotFoundError(
            f"'{checkpoint_dir}' has no tokenizer (expected {' or '.join(TOKENIZER_FILES)} next to the weights)."
        )
    return config


def bake_model_folder(
    checkpoint_dir: Path,
    gratings: list[tuple[Any, float]],
    tied_output: str,
    output_dir: Path,
) -> "MergeReport":
    """
    Writes a copy of the model folder with the gratings merged into its weights: the same tokenizer and
    support files, the merged weights as safetensors in the original precision, and an updated config.
    Merging runs in float32 on the CPU, so it needs no GPU and loses no precision before the final cast.
    """
    import shutil
    from operations.bake.merge import merge_gratings

    config = validate_checkpoint_dir(checkpoint_dir)
    model = AutoModelForCausalLM.from_pretrained(checkpoint_dir, dtype=torch.float32, local_files_only=True)
    model.eval()
    report = merge_gratings(model, gratings, tied_output)

    output_dir.mkdir(parents=True, exist_ok=True)
    # Tokenizer, chat template and other support files carry over; weights and configs are rewritten
    for item in checkpoint_dir.iterdir():
        if item.is_file() and item.suffix != ".safetensors" and not item.name.endswith(".safetensors.index.json"):
            shutil.copyfile(item, output_dir / item.name)

    saved_dtype = config.get("torch_dtype") or config.get("dtype") or "float32"
    model.to(getattr(torch, saved_dtype))
    model.save_pretrained(output_dir, safe_serialization=True)

    # save_pretrained rewrites the configs in the installed transformers' format (e.g. transformers 5
    # moves rope_theta under rope_parameters), which tools that read the base model's format, such as
    # MLC LLM, reject. A bake changes only weights, so the base model's configs are kept as they were,
    # except that an untied output layer is recorded.
    original_config = json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8"))
    if report.untied:
        original_config["tie_word_embeddings"] = False
    (output_dir / "config.json").write_text(
        json.dumps(original_config, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    if (checkpoint_dir / "generation_config.json").is_file():
        shutil.copyfile(checkpoint_dir / "generation_config.json", output_dir / "generation_config.json")
    return report


class _StopWhenCancelled(StoppingCriteria):
    """Checked after every generated token, so a cancelled job stops at its next token."""

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> torch.BoolTensor:
        raise_if_cancelled()
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


def download_from_hub(repo_id: str) -> Path:
    """Downloads a model's files from the Hub into the local Hugging Face cache and returns the folder."""
    from huggingface_hub import snapshot_download

    print(f"Downloading '{repo_id}' from the Hugging Face Hub...")
    with hub_online():
        return Path(snapshot_download(repo_id=repo_id, allow_patterns=HUB_ALLOW_PATTERNS))


class HFCausalLMAdapter(ModelAdapter):
    # Shares its weight with the input embeddings in tied models such as Qwen2.5-0.5B
    output_layer_address = "lm_head"

    def __init__(self) -> None:
        super().__init__()
        self.name = 'hf_causal_lm'
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Half precision on the GPU; on the CPU float32 is both faster and better supported
        if self.device == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32
        self.model: PreTrainedModel | None = None
        self.tokenizer: PreTrainedTokenizerBase | None = None
        self.model_info: HFCausalLMModel | None = None

    def register_model(self, **kwargs: Any) -> HFCausalLMModel:
        source = kwargs.get("source") or ("local" if kwargs.get("checkpoint_path") else "hub")
        repo_id = (kwargs.get("repo_id") or "").strip()

        if source == "hub":
            if not repo_id:
                raise ValueError("A Hugging Face repo ID (e.g. 'Qwen/Qwen2.5-0.5B-Instruct') is required.")
            checkpoint_dir = download_from_hub(repo_id)
        elif source == "local":
            checkpoint_path = kwargs.get("checkpoint_path")
            if not checkpoint_path:
                raise ValueError("A model folder is required.")
            checkpoint_dir = Path(checkpoint_path)
        else:
            raise ValueError(f"Unknown model source '{source}' (expected 'hub' or 'local').")

        config = validate_checkpoint_dir(checkpoint_dir)

        checkpoint_uid = kwargs.get("checkpoint_uid")
        if not checkpoint_uid:
            print(f"Hashing model folder {checkpoint_dir}...")
            checkpoint_uid = self.uid_generator.from_directory(checkpoint_dir)
        checkpoint_size = kwargs.get("checkpoint_size") or get_path_size(checkpoint_dir)

        checkpoint_asset = Asset(
            path=str(checkpoint_dir).replace("\\", "/"),
            uid=checkpoint_uid,
            size=checkpoint_size,
        )

        context = {"repo_id": repo_id} if source == "hub" else {}
        return HFCausalLMModel(
            id=checkpoint_uid,
            name=kwargs.get("name") or repo_id or checkpoint_dir.name,
            checkpoint=checkpoint_asset,
            config=config,
            context=context,
        )

    def load_model(self, info: HFCausalLMModel, verify: bool = True) -> None:
        if self.model is not None and self.model_info is not None and self.model_info.id == info.id:
            return
        self.cleanup()

        if not info.checkpoint.path:
            raise FileNotFoundError(f"Model '{info.name}' has no local folder to load from.")
        checkpoint_dir = Path(info.checkpoint.path)
        validate_checkpoint_dir(checkpoint_dir)

        if verify:
            if info.checkpoint.size == get_path_size(checkpoint_dir):
                checkpoint_uid = info.checkpoint.uid
            else:
                print(f"Size mismatch or missing for {checkpoint_dir}. Hashing model folder...")
                checkpoint_uid = self.uid_generator.from_directory(checkpoint_dir)
            if checkpoint_uid != info.checkpoint.uid:
                raise UIDMismatchError("Model checkpoint UID mismatch")

        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(checkpoint_dir, dtype=self.dtype, local_files_only=True)
        model.to(self.device)
        model.eval()
        self.model = model
        self.model_info = info

    def cleanup(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self.tokenizer = None
        self.model_info = None

    def build_prompt(self, prompt: str, system_prompt: str, use_chat_template: bool) -> str:
        """The exact text the model continues: the prompt wrapped in the chat template, or the prompt as is."""
        if not use_chat_template:
            return prompt
        if not getattr(self.tokenizer, "chat_template", None):
            raise ValueError(
                f"'{self.model_info.name}' has no chat template, so it can't be prompted as a chat. "
                "Turn off Use Chat Template to have it continue the prompt as plain text."
            )
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @operation(
        name="generate",
        is_standard=True,
        description="Generate text with a causal language model",
        initiator_types=["model", "grating", "individual"],
        context_overrides={
            "model": {
                "name": "Generate Text",
                "description": "Generate text from the selected language model"
            },
            "grating": {
                "name": "generate from grating",
                "description": "Generate text with the selected grating bending the model"
            },
            "individual": {
                "name": "generate exemplar",
                "description": "Generate a text exemplar expressing the selected individual's genome"
            }
        }
    )
    def generate(self, **kwargs: Any) -> tuple[Text, str]:
        prompt = kwargs.get("prompt") or ""
        if not prompt.strip():
            raise ValueError("A prompt is required.")
        system_prompt = kwargs.get("system_prompt") or ""
        use_chat_template = bool(kwargs.get("use_chat_template", True))
        max_new_tokens = int(kwargs.get("max_new_tokens", 200))
        temperature = float(kwargs.get("temperature", 0.8))
        seed = kwargs.get("seed")
        if max_new_tokens < 1:
            raise ValueError("Max New Tokens must be at least 1.")
        if temperature < 0.0:
            raise ValueError("Temperature can't be negative.")

        full_prompt = self.build_prompt(prompt, system_prompt, use_chat_template)
        # The chat template already writes the special tokens, so the tokenizer mustn't add them again
        inputs = self.tokenizer(full_prompt, return_tensors="pt", add_special_tokens=not use_chat_template).to(self.device)

        generation_args: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "repetition_penalty": float(kwargs.get("repetition_penalty", 1.0)),
            "pad_token_id": self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id,
            "stopping_criteria": StoppingCriteriaList([_StopWhenCancelled()]),
        }
        if temperature > 0.0:
            generation_args.update(
                do_sample=True,
                temperature=temperature,
                top_p=float(kwargs.get("top_p", 0.95)),
                top_k=int(kwargs.get("top_k", 50)),
            )
        else:
            # Temperature 0 means greedy decoding: always the most likely token, so the seed has no effect
            generation_args.update(do_sample=False, temperature=None, top_p=None, top_k=None)

        if seed is not None:
            torch.manual_seed(int(seed))

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **generation_args)

        new_ids = output_ids[0, inputs["input_ids"].shape[-1]:]
        completion = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        num_tokens = int(new_ids.shape[-1])
        eos_ids = self.model.generation_config.eos_token_id
        eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
        finish_reason = "stop" if num_tokens > 0 and int(new_ids[-1]) in eos_ids else "length"

        context: dict[str, Any] = {}
        for k, v in kwargs.items():
            if k in ("job_id", "execution_mode"):
                continue
            if k.endswith('_element'):
                context[k.replace('_element', '_id')] = v.id
            elif k.endswith('_elements'):
                context[k.replace('_elements', '_ids')] = [el.id for el in v]
            elif isinstance(v, GraphElement):
                # Other element arguments (e.g. baseline_grating) are referenced by ID, not serialized whole
                context[f"{k}_id"] = v.id
            else:
                context[k] = v
        context["finish_reason"] = finish_reason

        content_uid = self.uid_generator.from_string(completion)
        artifact = Text(
            id=content_uid,
            name=generate_slug(2),
            file=Asset(path=None, uid=content_uid, extension=".txt"),
            preview=completion[:PREVIEW_CHARS],
            num_tokens=num_tokens,
            context=context,
        )
        return artifact, completion

    def invert(self, **kwargs: Any) -> tuple[GraphElement, torch.Tensor]:
        raise NotImplementedError("Text models don't support inversion.")
