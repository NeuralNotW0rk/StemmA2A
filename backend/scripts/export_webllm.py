"""Convert a baked (or any) Hugging Face language model folder into a WebLLM model for the browser.

Usage (from backend/):
    .\\.venv\\Scripts\\python.exe scripts\\export_webllm.py <model_dir> <out_dir>
        [--base <base_model_dir>] [--quantization q4f16_1] [--conv-template qwen2]
        [--mlc-llm <exe> | --mlc-python <python.exe>] [--allow-untied] [--check-only]

<model_dir> is a model folder, e.g. one made by the bake operation (its path is the baked model's
checkpoint in Element details). <out_dir> receives the quantized weight shards and mlc-chat-config.json
that WebLLM loads; upload it as a Hugging Face model repo.

The weights are converted with MLC LLM (`mlc_llm convert_weight` and `gen_config`). MLC LLM isn't part
of the backend's environment: install it in its own environment and pass its executable with --mlc-llm
or its Python with --mlc-python (see https://llm.mlc.ai/docs/install/mlc_llm.html). No model library is
compiled: a bake changes only weights, so the prebuilt WebLLM library for the base model runs it, as
long as the layout is unchanged. That's why a bake that untied the output layer (Tied Output Layer:
Untie) is refused unless --allow-untied is given, in which case you must compile a library yourself.

Before converting, the bend is checked against quantization: WebLLM stores weights in 4 bits, which
rounds away changes smaller than its step size. With --base (defaulting to nothing; give the folder of
the model that was baked from), each changed weight is quantized before and after the bend, emulating
MLC's q4f16_1 (groups of 32 along the input dimension, 4-bit symmetric with a float16 scale), and the
share of the bend that survives is reported. The emulation is close to MLC's but not bit-exact.
--check-only stops after this report.
"""

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.model_adapters.hf_causal_lm_adapter import validate_checkpoint_dir  # noqa: E402

PROVENANCE_FILE = "stemma2a_bake.json"
GROUP_SIZE = 32
MAX_INT = 7
# Below this share of the bend surviving quantization (by cosine), the browser model barely differs
SURVIVAL_WARNING = 0.5


@dataclass
class TensorSurvival:
    name: str
    # Size of the bend relative to the weight it changes, ||delta|| / ||w||
    relative_change: float
    # Cosine similarity between the quantized bend and the true one (1 = fully kept)
    cosine: float
    # ||quantized delta|| / ||delta||
    magnitude: float


def quantize_q4f16_1(weight: torch.Tensor) -> torch.Tensor:
    """Returns the weight as q4f16_1 stores it (dequantized back to float32), approximating MLC LLM."""
    rows, cols = weight.shape
    pad = (-cols) % GROUP_SIZE
    w = torch.nn.functional.pad(weight.float(), (0, pad)).view(rows, -1, GROUP_SIZE)
    scale = (w.abs().amax(dim=-1, keepdim=True) / MAX_INT).half().float().clamp_min(1e-12)
    q = torch.clamp(torch.round(w / scale), -MAX_INT - 1, MAX_INT)
    return (q * scale).view(rows, -1)[:, :cols]


def read_tensors(folder: Path) -> dict[str, tuple[Path, str]]:
    """Maps every tensor name in a folder's safetensors files to (file, name)."""
    index: dict[str, tuple[Path, str]] = {}
    for path in sorted(folder.glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as f:
            for name in f.keys():
                index[name] = (path, name)
    return index


def load_tensor(entry: tuple[Path, str]) -> torch.Tensor:
    path, name = entry
    with safe_open(str(path), framework="pt") as f:
        return f.get_tensor(name).float()


def check_quantization(model_dir: Path, base_dir: Path) -> list[TensorSurvival]:
    """Measures, for every 2D weight the bake changed, how much of the change survives 4-bit quantization."""
    baked, base = read_tensors(model_dir), read_tensors(base_dir)
    results: list[TensorSurvival] = []
    for name in sorted(baked):
        if name not in base:
            # A tensor the base doesn't have (e.g. an untied lm_head) is compared with what it was tied to
            if name == "lm_head.weight" and "model.embed_tokens.weight" in base:
                w0 = load_tensor(base["model.embed_tokens.weight"])
            else:
                continue
        else:
            w0 = load_tensor(base[name])
        w1 = load_tensor(baked[name])
        if w1.ndim != 2 or w0.shape != w1.shape:
            continue
        delta = w1 - w0
        delta_norm = delta.norm().item()
        if delta_norm == 0.0:
            continue
        q_delta = quantize_q4f16_1(w1) - quantize_q4f16_1(w0)
        q_norm = q_delta.norm().item()
        cosine = (q_delta.flatten() @ delta.flatten()).item() / (q_norm * delta_norm) if q_norm > 0 else 0.0
        results.append(TensorSurvival(name, delta_norm / max(w0.norm().item(), 1e-12), cosine, q_norm / delta_norm))
    return results


def print_survival(results: list[TensorSurvival]) -> float:
    """Prints the per-tensor report and returns the median cosine."""
    if not results:
        print("No weight differs from the base model, so there's no bend to keep.")
        return 0.0
    print(f"\n{'tensor':<56} {'change':>8} {'kept':>6} {'size':>6}")
    for r in results:
        print(f"{r.name:<56} {r.relative_change:>8.4f} {r.cosine:>6.2f} {r.magnitude:>6.2f}")
    cosines = sorted(r.cosine for r in results)
    median = cosines[len(cosines) // 2]
    print(
        f"\n{len(results)} changed weights. Median share of the bend kept after 4-bit quantization "
        f"(cosine): {median:.2f}.\n'change' is the bend relative to the weight; 'size' is how large the "
        "quantized bend is relative to the true one."
    )
    if median < SURVIVAL_WARNING:
        print(
            "WARNING: most of the bend is lost to quantization, so the browser model will act much like the "
            "base model. Bake with a higher Strength, or evolve with a larger Mutation Strength."
        )
    return median


def mlc_command(args: argparse.Namespace) -> list[str]:
    """The command that runs MLC LLM, failing with install instructions if it can't be found."""
    if args.mlc_python:
        python = Path(args.mlc_python)
        if not python.is_file():
            raise SystemExit(f"--mlc-python '{python}' doesn't exist.")
        return [str(python), "-m", "mlc_llm"]
    exe = shutil.which(args.mlc_llm)
    if exe is None:
        raise SystemExit(
            f"MLC LLM ('{args.mlc_llm}') wasn't found. Install it in its own environment "
            "(https://llm.mlc.ai/docs/install/mlc_llm.html), then pass --mlc-llm <path to mlc_llm> "
            "or --mlc-python <that environment's python>."
        )
    return [exe]


def run(command: list[str]) -> None:
    print(f"\n> {' '.join(command)}")
    completed = subprocess.run(command)
    if completed.returncode != 0:
        raise SystemExit(f"MLC LLM failed (exit code {completed.returncode}).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("out_dir", type=Path, nargs="?")
    parser.add_argument("--base", type=Path, help="The model folder that was baked from, for the quantization check")
    parser.add_argument("--quantization", default="q4f16_1", help="Must match the prebuilt library's (default q4f16_1)")
    parser.add_argument("--conv-template", default="qwen2", help="MLC conversation template (qwen2 for Qwen2.5)")
    parser.add_argument("--webllm-base", default="Qwen2.5-0.5B-Instruct-q4f16_1-MLC",
                        help="The prebuilt WebLLM model whose library runs this one, for the printed snippet")
    parser.add_argument("--mlc-llm", default="mlc_llm", help="The mlc_llm executable")
    parser.add_argument("--mlc-python", help="A Python with mlc_llm installed, used instead of --mlc-llm")
    parser.add_argument("--allow-untied", action="store_true", help="Convert a bake that untied the output layer")
    parser.add_argument("--check-only", action="store_true", help="Only run the checks")
    args = parser.parse_args()

    model_dir: Path = args.model_dir
    validate_checkpoint_dir(model_dir)
    provenance_path = model_dir / PROVENANCE_FILE
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.is_file() else {}

    if provenance.get("untied_output") and not args.allow_untied:
        raise SystemExit(
            "This model was baked with Tied Output Layer set to Untie, so its output layer has its own weights. "
            "The prebuilt WebLLM library for the base model expects them shared and won't run it. Bake again "
            "with Bend Both or Drop, or pass --allow-untied and compile a model library yourself."
        )

    if args.base:
        validate_checkpoint_dir(args.base)
        print_survival(check_quantization(model_dir, args.base))
    else:
        print("Skipping the quantization check (pass --base <folder of the model that was baked from> to run it).")

    if args.check_only:
        return
    if args.out_dir is None:
        raise SystemExit("An output folder is required unless --check-only is given.")

    mlc = mlc_command(args)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    run([*mlc, "convert_weight", str(model_dir), "--quantization", args.quantization, "-o", str(out_dir)])
    run([*mlc, "gen_config", str(model_dir), "--quantization", args.quantization,
         "--conv-template", args.conv_template, "-o", str(out_dir)])
    if provenance:
        shutil.copyfile(provenance_path, out_dir / PROVENANCE_FILE)

    print(f"""
Converted to {out_dir}. Upload that folder as a Hugging Face model repo, then load it in webllm.js,
reusing the prebuilt library of the model it was baked from:

    import * as webllm from "https://esm.run/@mlc-ai/web-llm";
    const base = webllm.prebuiltAppConfig.model_list.find((m) => m.model_id === "{args.webllm_base}");
    const appConfig = {{
      model_list: [{{ ...base, model: "https://huggingface.co/<user>/<repo>", model_id: "bent-model" }}]
    }};
    const engine = await webllm.CreateMLCEngine("bent-model", {{ appConfig }});
""")


if __name__ == "__main__":
    main()
