"""Export Model: copies a model's folder out of the project cache to a folder the user chooses."""
from typing import Any, Optional
import contextvars
import re
import shutil
import threading
import traceback
import uuid
from pathlib import Path

from param_graph.elements.base_elements import Asset
from param_graph.elements.models.base_model_element import Model
from utils.errors import job_traceback

from ..base import Operation
from ..registry import register

# Characters Windows doesn't allow in file names, plus control characters
_UNSAFE_NAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def export_folder_name(name: str) -> str:
    """A model name made safe as a folder name on every platform."""
    cleaned = _UNSAFE_NAME_CHARS.sub("_", name).strip().rstrip(". ")
    if not cleaned:
        raise ValueError(f"'{name}' can't be used as a folder name. Enter a Folder Name.")
    return cleaned


def _node_id(raw: Any) -> Optional[str]:
    """A node ID from a node field value: an ID, or a node dict."""
    if isinstance(raw, dict):
        raw = raw.get("node", raw)
        raw = raw.get("id") if isinstance(raw, dict) else raw
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def _set_progress(local_jobs: Optional[dict[str, Any]], job_id: str, value: int, description: str) -> None:
    if local_jobs is not None and job_id in local_jobs:
        local_jobs[job_id]["progress"] = {"value": value, "total": 100, "description": description}


def export_model_task(
    job_id: str,
    data: dict[str, Any],
    param_graph: Any,
    graph_lock: Optional[threading.Lock] = None,
    local_jobs: Optional[dict[str, Any]] = None,
) -> None:
    """Background job: copies the model's checkpoint folder to <destination>/<folder name>."""
    partial_dir: Path | None = None
    try:
        if local_jobs is not None and job_id in local_jobs:
            local_jobs[job_id]["status"] = "running"

        params = data.get("params", {}) or {}
        model_id = (
            _node_id(params.get("model"))
            or _node_id(data.get("model"))
            or _node_id(data.get("initiator") or params.get("initiator"))
        )
        if not model_id:
            raise ValueError("Choose a model to export.")
        destination_raw = str(params.get("destination") or data.get("destination") or "").strip()
        if not destination_raw:
            raise ValueError("Choose a Destination folder.")
        destination = Path(destination_raw)
        if not destination.is_dir():
            raise FileNotFoundError(f"Destination folder '{destination}' doesn't exist.")

        def _read_model() -> Model:
            element = param_graph.get_element(model_id) if param_graph.G.has_node(model_id) else None
            if not isinstance(element, Model):
                raise ValueError(f"Node '{model_id}' is not a model.")
            return element

        if graph_lock is not None:
            with graph_lock:
                model = _read_model()
        else:
            model = _read_model()

        checkpoint = getattr(model, "checkpoint", None)
        if not isinstance(checkpoint, Asset) or not checkpoint.path:
            raise FileNotFoundError(f"Model '{model.name}' has no local files to export.")
        source = Path(checkpoint.path)
        if not source.exists():
            raise FileNotFoundError(f"The files of model '{model.name}' are missing: '{source}'.")
        if not source.is_dir():
            raise ValueError(
                f"Export Model copies a model folder, but '{model.name}' is a single checkpoint file: '{source}'."
            )

        custom_name = str(params.get("folder_name") or data.get("folder_name") or "").strip()
        target = destination / export_folder_name(custom_name or model.name)
        if target.exists():
            raise FileExistsError(f"'{target}' already exists. Choose another Folder Name or Destination.")

        # Copied under a temporary name first, so a failed copy never looks like a finished export
        _set_progress(local_jobs, job_id, 10, "Copying the model folder...")
        partial_dir = destination / f".{target.name}.partial-{job_id}"
        shutil.copytree(source, partial_dir)
        partial_dir.rename(target)
        partial_dir = None

        if local_jobs is not None and job_id in local_jobs:
            local_jobs[job_id]["status"] = "completed"
            local_jobs[job_id]["progress"] = {"value": 100, "total": 100, "description": "Model exported."}
            local_jobs[job_id]["result"] = {
                "message": f"Exported '{model.name}' to {target}",
                "export_path": str(target),
            }
    except Exception as e:
        print(f"Failed to export model: {e}")
        traceback.print_exc()
        if local_jobs is not None and job_id in local_jobs:
            local_jobs[job_id]["status"] = "failed"
            local_jobs[job_id]["progress"] = None
            local_jobs[job_id]["error"] = str(e)
            local_jobs[job_id]["traceback"] = job_traceback(e)
    finally:
        if partial_dir is not None and partial_dir.exists():
            shutil.rmtree(partial_dir, ignore_errors=True)


async def dispatch_export_model_operation(
    data: dict[str, Any],
    param_graph: Any,
    graph_lock: Optional[threading.Lock] = None,
    local_jobs: Optional[dict[str, Any]] = None,
) -> tuple[dict[str, Any], int]:
    """Starts a model export job in the background and returns its job ID."""
    if param_graph is None:
        return {"error": "No project loaded"}, 400

    job_id = data.get("job_id") or f"export_model_{uuid.uuid4().hex[:12]}"
    if local_jobs is not None:
        local_jobs[job_id] = {
            "status": "pending",
            "progress": {"value": 0, "total": 100, "description": "Starting export..."},
            "result": None,
            "error": None,
            "traceback": None,
            "name": "Export Model",
        }
    threading.Thread(
        target=contextvars.copy_context().run,
        args=(lambda: export_model_task(job_id, data, param_graph, graph_lock, local_jobs),),
        daemon=True,
    ).start()
    return {"success": True, "job_id": job_id, "status": "pending", "message": "Export job started"}, 202


@register
class ExportModelOperation(Operation):
    @property
    def name(self) -> str:
        return "export_model"

    @property
    def description(self) -> str:
        return "Copies a model's folder out of the project to a folder you choose."

    @property
    def category(self) -> str:
        return "export"

    @property
    def execution(self) -> str:
        return "queued"

    def execute_task(self, job_id: str, **kwargs: Any) -> None:
        export_model_task(
            job_id=job_id,
            data=kwargs,
            param_graph=kwargs.get("param_graph"),
            graph_lock=kwargs.get("graph_lock"),
            local_jobs=kwargs.get("local_jobs"),
        )


__all__ = ["ExportModelOperation", "export_model_task", "dispatch_export_model_operation", "export_folder_name"]
