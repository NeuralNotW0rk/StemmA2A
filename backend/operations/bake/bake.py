"""Bake: merges individuals and gratings into a base model's weights, producing a standalone model."""
from typing import Any, Callable, Optional
import asyncio
import contextvars
import json
import math
import shutil
import threading
import traceback
import uuid
from pathlib import Path

from diffracture.topology.grating import Grating as DiffractureGrating
from evolution.genome import LoRAGenome, express_to_grating
from param_graph.elements.artifacts.grating_element import Grating
from param_graph.elements.artifacts.individual_element import Individual
from param_graph.elements.base_elements import Asset
from param_graph.elements.models.base_model_element import Model
from utils.errors import job_traceback
from utils.filesystem import get_path_size
from utils.uid import XXH3_64, path_from_uid

from ..base import Operation
from ..evolution.resolution import reject_legacy_baseline
from ..registry import register
from .merge import TIED_OUTPUT_MODES, MergeReport

# Written into every baked folder, so the checkpoint records how it was made wherever it travels
PROVENANCE_FILE = "stemma2a_bake.json"


def _baker_for(adapter: str) -> Callable[[Path, list[tuple[DiffractureGrating, float]], str, Path], MergeReport]:
    """The adapter's function that writes a merged copy of a model folder."""
    if adapter == "hf_causal_lm":
        from engine.model_adapters.hf_causal_lm_adapter import bake_model_folder
        return bake_model_folder
    raise ValueError(f"Baking isn't supported for '{adapter}' models yet.")


def _source_ids(raw: Any) -> list[str]:
    """Node IDs from a node-list value: IDs, node dicts, or {id, node} list items."""
    items = raw if isinstance(raw, list) else [raw] if raw else []
    ids: list[str] = []
    for item in items:
        if isinstance(item, dict):
            item = item.get("node", item)
            item = item.get("id") if isinstance(item, dict) else item
        if isinstance(item, str) and item and item not in ids:
            ids.append(item)
    return ids


def _load_source(element: Individual | Grating, param_graph: Any) -> DiffractureGrating:
    """The grating a source applies at generation: an individual's expressed genome, or a grating's file."""
    if isinstance(element, Grating):
        return DiffractureGrating.load(param_graph.get_path_from_id(element.id) or element.file.path)

    reject_legacy_baseline(element)
    baseline_path = None
    if element.baseline_grating_id:
        baseline = param_graph.get_element(element.baseline_grating_id)
        if not isinstance(baseline, Grating):
            raise ValueError(f"Baseline grating '{element.baseline_grating_id}' of '{element.name}' is missing.")
        baseline_path = param_graph.get_path_from_id(baseline.id) or baseline.file.path
    genome = LoRAGenome.load(param_graph.get_path_from_id(element.id) or element.file.path)
    return express_to_grating(genome, baseline_path)


def baked_model_name(base_name: str, source_names: list[str], max_listed: int = 3) -> str:
    """The base model's name with the sources baked into it, e.g. 'Qwen2.5-0.5B-Instruct (large-wasp)'."""
    listed = " + ".join(source_names[:max_listed])
    if len(source_names) > max_listed:
        listed += f" +{len(source_names) - max_listed} more"
    return f"{base_name} ({listed})"


def _set_progress(local_jobs: Optional[dict[str, Any]], job_id: str, value: int, description: str) -> None:
    if local_jobs is not None and job_id in local_jobs:
        local_jobs[job_id]["progress"] = {"value": value, "total": 100, "description": description}


def bake_task(
    job_id: str,
    data: dict[str, Any],
    param_graph: Any,
    graph_lock: Optional[threading.Lock] = None,
    local_jobs: Optional[dict[str, Any]] = None,
    uid_generator: Optional[Any] = None,
) -> None:
    """Background job: merges the sources into their base model and adds the result as a new model node."""
    uid_gen = uid_generator or XXH3_64()
    staging_dir: Path | None = None
    try:
        if local_jobs is not None and job_id in local_jobs:
            local_jobs[job_id]["status"] = "running"
        _set_progress(local_jobs, job_id, 5, "Resolving sources...")

        params = data.get("params", {}) or {}
        def option(name: str, default: Any) -> Any:
            value = params.get(name, data.get(name))
            return default if value is None else value

        strength = float(option("strength", 1.0))
        if not math.isfinite(strength):
            raise ValueError(f"Invalid strength '{strength}'.")
        tied_output = str(option("tied_output", "untie"))
        if tied_output not in TIED_OUTPUT_MODES:
            raise ValueError(f"Tied Output must be one of {', '.join(TIED_OUTPUT_MODES)}, not '{tied_output}'.")
        custom_name = str(option("name", "")).strip()
        source_ids = _source_ids(params.get("sources") or data.get("sources") or data.get("initiator"))
        if not source_ids:
            raise ValueError("Choose at least one individual or grating to bake.")

        def _read_graph() -> tuple[Model, list[Individual | Grating], list[tuple[DiffractureGrating, float]]]:
            sources: list[Individual | Grating] = []
            for source_id in source_ids:
                element = param_graph.get_element(source_id) if param_graph.G.has_node(source_id) else None
                if not isinstance(element, (Individual, Grating)):
                    raise ValueError(f"Node '{source_id}' is not an individual or a grating, so it can't be baked.")
                sources.append(element)
            base_ids = {s.base_model_id for s in sources}
            if len(base_ids) != 1:
                raise ValueError("Every source must belong to the same base model.")
            base_id = base_ids.pop()
            base = param_graph.get_element(base_id) if base_id and param_graph.G.has_node(base_id) else None
            if not isinstance(base, Model):
                raise ValueError(f"The sources' base model '{base_id}' is not in the project.")
            gratings = [(_load_source(s, param_graph), strength) for s in sources]
            return base, sources, gratings

        if graph_lock is not None:
            with graph_lock:
                base, sources, gratings = _read_graph()
        else:
            base, sources, gratings = _read_graph()

        baker = _baker_for(base.adapter)
        if not base.checkpoint.path:
            raise FileNotFoundError(f"Base model '{base.name}' has no local folder to bake from.")

        _set_progress(local_jobs, job_id, 20, "Merging into the weights...")
        staging_dir = Path(param_graph.root) / "tmp" / f"bake_{job_id}"
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        report = baker(Path(base.checkpoint.path), gratings, tied_output, staging_dir)

        provenance = {
            "base_model_id": base.id,
            "sources": [{"id": s.id, "type": s.type, "name": s.name} for s in sources],
            "strength": strength,
            "tied_output": tied_output,
            "merged_layers": report.merged,
            "dropped_layers": report.dropped,
            "untied_output": report.untied,
        }
        (staging_dir / PROVENANCE_FILE).write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n")

        _set_progress(local_jobs, job_id, 75, "Hashing the baked model...")
        model_uid = uid_gen.from_directory(staging_dir)
        final_dir = Path(param_graph.root) / path_from_uid(model_uid)
        if final_dir.exists():
            # Content-addressed: the same bake was made before, so its folder is reused
            shutil.rmtree(staging_dir)
        else:
            final_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staging_dir), str(final_dir))
        staging_dir = None

        config = json.loads((final_dir / "config.json").read_text(encoding="utf-8"))
        baked = type(base)(
            id=model_uid,
            name=custom_name or baked_model_name(base.name, [s.name for s in sources]),
            # Baked into the project's own cache, unlike imported models, which stay where they are
            checkpoint=Asset(
                path=str(final_dir).replace("\\", "/"), uid=model_uid, size=get_path_size(final_dir),
                project_relative=True,
            ),
            config=config,
            context={"operation": "bake", **provenance},
            layers=base.layers,
        )

        _set_progress(local_jobs, job_id, 90, "Adding the baked model to the graph...")

        def _link_and_save() -> None:
            param_graph.add_element(baked, allow_duplicates=False)
            for source in sources:
                param_graph.link(source, baked, relation="baked_to")
            param_graph.save()

        if graph_lock is not None:
            with graph_lock:
                _link_and_save()
        else:
            _link_and_save()

        if local_jobs is not None and job_id in local_jobs:
            local_jobs[job_id]["status"] = "completed"
            local_jobs[job_id]["progress"] = {"value": 100, "total": 100, "description": "Model baked."}
            local_jobs[job_id]["result"] = {
                "message": f"Baked {len(report.merged)} layers into a new model",
                "model": baked.to_dict(),
                "node_id": baked.id,
                "id": baked.id,
                "merged_layers": report.merged,
                "dropped_layers": report.dropped,
                "untied_output": report.untied,
            }
    except Exception as e:
        print(f"Failed to bake: {e}")
        traceback.print_exc()
        if local_jobs is not None and job_id in local_jobs:
            local_jobs[job_id]["status"] = "failed"
            local_jobs[job_id]["progress"] = None
            local_jobs[job_id]["error"] = str(e)
            local_jobs[job_id]["traceback"] = job_traceback(e)
    finally:
        if staging_dir is not None and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


async def dispatch_bake_operation(
    data: dict[str, Any],
    param_graph: Any,
    graph_lock: Optional[threading.Lock] = None,
    local_jobs: Optional[dict[str, Any]] = None,
    uid_generator: Optional[Any] = None,
) -> tuple[dict[str, Any], int]:
    """Starts a bake job in the background and returns its job ID."""
    if param_graph is None:
        return {"error": "No project loaded"}, 400

    job_id = data.get("job_id") or f"bake_{uuid.uuid4().hex[:12]}"
    if local_jobs is not None:
        local_jobs[job_id] = {
            "status": "pending",
            "progress": {"value": 0, "total": 100, "description": "Starting bake..."},
            "result": None,
            "error": None,
            "traceback": None,
            "name": "Bake",
        }
    threading.Thread(
        target=contextvars.copy_context().run,
        args=(lambda: bake_task(job_id, data, param_graph, graph_lock, local_jobs, uid_generator),),
        daemon=True,
    ).start()
    # "pending" tells the client to poll the job, so it refreshes the graph once the model exists
    return {"success": True, "job_id": job_id, "status": "pending", "message": "Bake job started"}, 202


@register
class BakeOperation(Operation):
    @property
    def name(self) -> str:
        return "bake"

    @property
    def description(self) -> str:
        return "Merges individuals and gratings into their base model's weights, making a standalone model."

    @property
    def category(self) -> str:
        return "export"

    @property
    def execution(self) -> str:
        return "queued"

    def execute_task(self, job_id: str, **kwargs: Any) -> None:
        bake_task(
            job_id=job_id,
            data=kwargs,
            param_graph=kwargs.get("param_graph"),
            graph_lock=kwargs.get("graph_lock"),
            local_jobs=kwargs.get("local_jobs"),
            uid_generator=kwargs.get("uid_generator"),
        )


__all__ = ["BakeOperation", "bake_task", "dispatch_bake_operation", "PROVENANCE_FILE"]
