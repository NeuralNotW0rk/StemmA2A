# backend/app.py
import sys
from pathlib import Path

# Add sibling neutral-selection directory to sys.path dynamically
sibling_neutral_selection = Path(__file__).parent.parent.parent / "neutral-selection"
if sibling_neutral_selection.exists() and str(sibling_neutral_selection.resolve()) not in sys.path:
    sys.path.insert(0, str(sibling_neutral_selection.resolve()))

import io
import traceback
import os
import json
import random
import string
import logging
import shutil
import uuid
import copy
import contextvars
from dataclasses import replace

from dotenv import load_dotenv
# Load .env file from the project root (parent directory)
load_dotenv(Path(__file__).parent.parent / ".env")

import time
import threading
import asyncio
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import torch
import torchaudio
import numpy as np
from PIL import Image as PILImage
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_distances
from pydantic import ValidationError

from param_graph.graph import ParameterGraph
from param_graph.elements.models.base_model_element import Model
from param_graph.elements.models.stylegan_element import StyleGANModel
from param_graph.elements.artifacts.audio_element import Audio
from param_graph.elements.artifacts.image_element import Image
from param_graph.elements.artifacts.grating_element import Grating
from param_graph.elements.artifacts.latent_element import Latent
from param_graph.elements.artifacts.text_element import Text
from param_graph.elements.base_elements import Asset, Artifact, GraphElement
from param_graph.elements.collections.group_element import Group
from param_graph.elements.artifacts.bundle_element import Bundle
from param_graph.elements.collections.directory_element import Directory
from param_graph.elements.local_path import LocalPath
from param_graph.utils import save_artifact_asset, resolve_element
from param_graph.transfer import collect_subgraph, write_subgraph
from param_graph.rooms import placement_room, room_of, break_out, dissolve
from param_graph import cleanup
from coolname import generate_slug
from engine.engine_provider import EngineProvider
from engine.remote_engine import check_engine_service
from engine.results import is_multi_result, result_artifacts, root_ids
from engine.encoders.clap_encoder import CLAPEncoder
from engine.encoders.clip_encoder import CLIPEncoder
from utils.audio import load_audio, save_audio_to_buffer, save_audio
from utils.provenance import embed_provenance, read_provenance, restore_context, ORIGIN_KEY
from utils.form import create_dynamic_model
from utils.uid import XXH3_64, grating_uid, path_from_uid
from utils.errors import EngineUnreachableError, job_traceback
from utils.migrations import run_global_migrations, run_project_migrations
from utils.log_capture import start_log_capture
from utils.semantic_interrogation import SemanticInterrogator

from operations import (
    Operation,
    SyncOperation,
    OperationRegistry,
    SyncRegistry,
    operation_registry,
    sync_registry,
    TaskManager,
    task_manager,
    dispatch_operation,
)
from diffracture import Actant
from diffracture.topology.grating import Grating as DiffractureGrating, IncompatibleGratingError

from param_graph.elements.artifacts.individual_element import Individual
from param_graph.elements.artifacts.bundle_element import Bundle
from param_graph.elements.collections.group_element import Group

from operations.evolution import (
    wrap_precursor_as_individual,
    express_individual_to_grating_artifact,
    dispatch_scatter_operation,
    dispatch_recombine_operation,
    extract_individual_parent_ids,
    collect_exemplar_presets,
)
from operations.grating import dispatch_create_grating_operation

app = Flask(__name__)
CORS(app)

# Filter out health check and job status logs
class QuietLogFilter(logging.Filter):
    def filter(self, record):
        msg = record.getMessage()
        return msg.find('/health') == -1 and msg.find('/job_status') == -1

# Add the filter to the Werkzeug logger (used by Flask's dev server)
logging.getLogger('werkzeug').addFilter(QuietLogFilter())

# Add a unique ID for the server instance
SERVER_INSTANCE_ID = ''.join(random.choices(string.ascii_letters + string.digits, k=16))

is_container = os.environ.get("RUNNING_IN_CONTAINER") == "true"

if is_container:
    data_path_str = os.environ.get("CONTAINER_DATA_PATH")
    if not data_path_str:
        print("Warning: CONTAINER_DATA_PATH not set. Defaulting to /data")
        data_path_str = "/data"
else:
    data_path_str = os.environ.get("LOCAL_DATA_PATH")
    if not data_path_str:
        print("Warning: LOCAL_DATA_PATH not set. Defaulting to ~/.stemma2a_data")
        data_path_str = "~/.stemma2a_data"

data_cache_root = Path(data_path_str).expanduser()
data_cache_root.mkdir(parents=True, exist_ok=True)
run_global_migrations(data_cache_root)

# Set Hugging Face cache directory to a persistent location within the data cache.
hf_cache_dir = data_cache_root / "huggingface"
hf_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(hf_cache_dir)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

# Set Triton and PyTorch extensions cache directories to a persistent location within the data cache.
triton_cache_dir = data_cache_root / "triton"
triton_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ["TRITON_CACHE_DIR"] = str(triton_cache_dir)

torch_ext_dir = data_cache_root / "torch_extensions"
torch_ext_dir.mkdir(parents=True, exist_ok=True)
os.environ["TORCH_EXTENSIONS_DIR"] = str(torch_ext_dir)

# Global state
device_type_accelerator = "cuda" if torch.cuda.is_available() else "cpu"
device_accelerator = torch.device(device_type_accelerator)
# A default sample rate for processing and playback
APP_SAMPLE_RATE = 48000
SIMILARITY_GROUPS = {
    "audio": "clap",
    "image": "clip"
}

param_graph: ParameterGraph = None
# Active remote engine URL, or None for the local engine; switchable at runtime through /engine
execution_url = os.environ.get("ENGINE_URL") or None
# Remote URL used when switching back to remote, kept while the local engine is active
remote_engine_url = execution_url
uid_generator = XXH3_64()
sync_registry = operation_registry
# EngineProvider is now initialized after a project is loaded
engine_provider: EngineProvider = None

# Context storage for background jobs
active_jobs = {}
local_jobs = task_manager.jobs

# How long a remote job keeps being polled while the engine service can't be reached. A spotty connection
# shouldn't fail a job that is still running fine on the engine.
REMOTE_JOB_GRACE_SECONDS = float(os.environ.get("REMOTE_JOB_GRACE_SECONDS", 600))
# Per remote job: the last status and progress it reported, and when the engine service stopped answering
# (None while it answers)
_remote_poll_state: dict[str, dict] = {}
# Remote jobs cancelled while their engine couldn't be reached. They are reported as cancelled from then on,
# and anything they produce if the engine comes back is never fetched.
_locally_cancelled_jobs: set[str] = set()

graph_lock = threading.Lock()
# The room the frontend is viewing; new top-level elements are placed there (see param_graph.rooms)
view_room: str | None = None


@app.before_request
def set_placement_room():
    # Set on every request so a value never leaks between requests sharing a thread
    placement_room.set(view_room if param_graph is not None and param_graph.G.has_node(view_room or '') else None)


# --------------------
#  Health Check
# --------------------

@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint"""
    global param_graph
    return jsonify({
        "status": "healthy",
        "device": str(device_accelerator),
        "project_loaded": param_graph is not None,
        "server_instance_id": SERVER_INSTANCE_ID,
    })


# --------------------
#  Engine Selection
# --------------------

def _unfinished_job_ids() -> list[str]:
    """Jobs that would be lost by an engine switch: engine jobs not yet collected, and host jobs still running."""
    host_jobs = [k for k, v in local_jobs.items() if v.get("status") not in ("completed", "failed")]
    return list(active_jobs.keys()) + host_jobs


def _engine_state() -> dict:
    return {
        "mode": "remote" if execution_url else "local",
        "remote_url": remote_engine_url,
        "unfinished_jobs": len(_unfinished_job_ids()),
        "success": True,
    }


@app.route("/engine", methods=["GET"])
async def get_engine_state():
    """
    Reports whether the local or remote engine is active, and the remote URL used when switching to remote.
    With ?check=1 and the remote engine active, also probes the engine service and adds "connection".
    """
    state = _engine_state()
    if request.args.get("check") and execution_url:
        state["connection"] = await check_engine_service(execution_url)
    return jsonify(state)


@app.route("/transfers", methods=["GET"])
def get_transfers():
    """Uploads and downloads between this machine and the engine service, in flight or just finished."""
    engine = engine_provider.get_engine() if engine_provider else None
    transfers = engine.get_transfers() if hasattr(engine, "get_transfers") else []
    return jsonify({"transfers": transfers})


@app.route("/engine", methods=["POST"])
def set_engine():
    """
    Switches between the local and a remote engine without restarting.
    Body: {"mode": "local" | "remote", "remote_url": optional, "force": optional}
    Refused while jobs are unfinished unless force is set, since their results can't be collected
    from the other engine. With no project loaded, the choice applies when the next one loads.
    """
    global execution_url, remote_engine_url

    data = request.get_json() or {}
    mode = data.get("mode")
    if mode not in ("local", "remote"):
        return jsonify({"error": "mode must be 'local' or 'remote'"}), 400

    if mode == "remote":
        url = (data.get("remote_url") or remote_engine_url or "").strip().rstrip("/")
        if not url:
            return jsonify({"error": "remote_url is required; no ENGINE_URL is configured"}), 400
    else:
        url = None

    if url != execution_url and not data.get("force"):
        unfinished = _unfinished_job_ids()
        if unfinished:
            return jsonify({
                "error": f"{len(unfinished)} job(s) are still running. Wait for them to finish, or switch with force to abandon them.",
                "unfinished_jobs": len(unfinished),
            }), 409

    try:
        if engine_provider is not None:
            engine_provider.switch(url)
        if url:
            remote_engine_url = url
        execution_url = url
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Failed to switch engine: {e}"}), 500

    print(f"Engine: Switched to {f'remote engine at {url}' if url else 'local engine'}")
    return jsonify(_engine_state())


# --------------------
#  Project Management
# --------------------

def _project_switch_conflict(project_path: Path):
    """
    A 409 response if opening project_path would strand unfinished jobs, else None. Engines are reused across
    projects, so a job still running would write its output under the new project and its result would land
    in the new project's graph. Reopening the current project is always allowed.
    """
    if param_graph is None or Path(param_graph.root).resolve() == project_path.resolve():
        return None
    unfinished = _unfinished_job_ids()
    if not unfinished:
        return None
    return jsonify({
        "error": f"{len(unfinished)} job(s) are still running in this project. "
                 f"Wait for them to finish, or stop the generation jobs, before opening another project.",
        "unfinished_jobs": len(unfinished),
    }), 409


def initialize_engine(project_path: str):
    """Initializes the engine provider on the first project load, and retargets its engines on later ones."""
    global engine_provider, execution_url
    if engine_provider is None:
        engine_provider = EngineProvider(remote_url=execution_url, data_root=project_path)
    engine_provider.set_data_root(project_path)
    engine_provider.switch(execution_url)
    if execution_url:
        print(f"Engine: Using remote engine at {execution_url}")
    else:
        print(f"Engine: Using local engine with data root {project_path}")


@app.route("/load_project", methods=["POST"])
def load_project():
    """
    Load a project from an absolute path.
    """
    global param_graph, view_room
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Request body is required"}), 400

        project_path_str = data.get("project_path")
        if not project_path_str:
            return jsonify({"error": "project_path is required"}), 400
        
        project_path = Path(project_path_str)
        if not project_path.is_dir():
            return jsonify({"error": f"Project path '{project_path_str}' does not exist or is not a directory."}), 404

        with graph_lock:
            conflict = _project_switch_conflict(project_path)
            if conflict:
                return conflict
            run_project_migrations(project_path)
            param_graph = ParameterGraph(str(project_path))
            view_room = None
            initialize_engine(str(project_path))

            if param_graph.load():
                return jsonify({
                    "message": f"Project '{project_path.name}' loaded successfully.",
                    "project_name": project_path.name,
                    "project_path": str(project_path),
                    "origin": param_graph.origin,
                    "success": True
                })
            
            # If load fails, it is a new/uninitialized directory.
            # Initialize project_name and save initial graph.
            param_graph.project_name = project_path.name
            param_graph.save()

        return jsonify({
            "message": f"New project '{project_path.name}' created and loaded.",
            "project_name": project_path.name,
            "project_path": str(project_path),
            "success": True
        })
        
    except Exception as e:
        print(f"Failed to load project: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    
@app.route("/create_project", methods=["POST"])
def create_project():
    """
    Create a new project at a given absolute path.
    """
    global param_graph, view_room
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Request body is required"}), 400
            
        project_path_str = data.get("project_path")
        project_name = data.get("project_name") # Optional, can derive from path
        if not project_path_str:
            return jsonify({"error": "project_path is required"}), 400
        
        project_path = Path(project_path_str)
        final_project_name = project_name or project_path.name

        with graph_lock:
            conflict = _project_switch_conflict(project_path)
            if conflict:
                return conflict
            project_path.mkdir(parents=True, exist_ok=True)
            param_graph = ParameterGraph(str(project_path))
            param_graph.project_name = final_project_name
            view_room = None
            initialize_engine(str(project_path))
            param_graph.save()

        return jsonify({
            "message": f"Project '{final_project_name}' created successfully.",
            "project_name": final_project_name,
            "project_path": str(project_path),
            "success": True
        })
        
    except Exception as e:
        print(f"Failed to create project: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/project", methods=["GET"])
def get_project():
    """Get current project info"""
    global param_graph
    if param_graph is not None:
        return jsonify({
            "message": "success",
            "project_name": Path(param_graph.root).name,
            "project_path": str(param_graph.root),
            "origin": param_graph.origin,
            "success": True
        })
    else:
        return jsonify({
            "message": "no project selected",
            "success": False
        })


@app.route("/fork_project", methods=["POST"])
def fork_project():
    """
    Copies the given elements, with everything they depend on, into a new project next to the
    current one ("<project>-<slug>"), recording where it came from. The current project is left
    untouched and stays loaded; the caller decides when to switch.
    """
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    data = request.get_json() or {}
    element_ids = data.get("element_ids") or []
    include_lineage = data.get("include_lineage", True)
    if not element_ids:
        return jsonify({"error": "element_ids is required"}), 400

    try:
        # Snapshot under the lock; copying files and writing the fork happen outside it
        with graph_lock:
            subgraph = collect_subgraph(param_graph, element_ids, include_lineage=include_lineage)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    source_root = Path(param_graph.root)
    name = f"{source_root.name}-{generate_slug(2)}"
    while (source_root.parent / name).exists():
        name = f"{source_root.name}-{generate_slug(2)}"
    project_path = source_root.parent / name

    try:
        project_path.mkdir(parents=True)
        target = ParameterGraph(str(project_path))
        target.project_name = name
        target.origin = {
            "project_name": subgraph.source_name,
            "project_path": str(subgraph.source_root),
            "element_ids": subgraph.selected_ids,
            "created": int(time.time()),
        }
        report = write_subgraph(subgraph, target)
        # Detached exemplars are plain artifacts now, so their inputs get explicit edges
        for element_id in report["converted_exemplars"]:
            link_artifact_dependencies(target.get_element(element_id), target)
        target.save()
    except Exception as e:
        print(f"Failed to fork elements into a project: {e}")
        traceback.print_exc()
        shutil.rmtree(project_path, ignore_errors=True)
        return jsonify({"error": str(e)}), 500

    return jsonify({
        "message": f"Forked {report['element_count']} elements into '{name}'.",
        "project_name": name,
        "project_path": str(project_path),
        **report,
        "success": True
    })


# --------------------
#  Rooms
# --------------------

@app.route("/rooms", methods=["POST"])
def create_room():
    """Breaks the given elements out of their view into a new room, shown there as a box."""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    data = request.get_json() or {}
    element_ids = data.get("element_ids") or []
    if not element_ids:
        return jsonify({"error": "element_ids is required"}), 400

    try:
        with graph_lock:
            room_id = break_out(param_graph, element_ids, name=data.get("name") or generate_slug(2))
            param_graph.save()
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    return jsonify({"room_id": room_id, "success": True})


@app.route("/rooms/<room_id>/dissolve", methods=["POST"])
def dissolve_room(room_id):
    """Rejoins a room's members with the view the room sits in."""
    global view_room
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        with graph_lock:
            outer = param_graph.G.nodes[room_id].get("room") if param_graph.G.has_node(room_id) else None
            members = dissolve(param_graph, room_id)
            param_graph.save()
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    if view_room == room_id:
        view_room = outer
    return jsonify({"member_ids": members, "success": True})


@app.route("/rooms/view", methods=["POST"])
def set_view_room():
    """Records the room the frontend is viewing (None for the main graph) for placing new elements."""
    global view_room
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    room_id = (request.get_json() or {}).get("room_id")
    if room_id and param_graph.G.nodes.get(room_id, {}).get("type") != "room":
        return jsonify({"error": f"'{room_id}' is not a room."}), 400
    view_room = room_id
    return jsonify({"room_id": view_room, "success": True})


# --------------------
#  Graph Data
# --------------------

@app.route("/graph", methods=["GET"])
def get_graph():
    """Get graph data"""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400
    
    try:
        with graph_lock:
            graph_data = param_graph.to_json()
        return jsonify({
            "message": "success",
            "graph_data": graph_data,
            "success": True
        })
    except Exception as e:
        print(f"Failed to get graph data: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/graph/create_group", methods=["POST"])
def group_elements():
    """Create a group from a selection of nodes."""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        data = request.get_json() or {}
        member_ids = data.get("member_ids", [])

        # 1. Create a new collection element
        if member_ids:
            group_id = uid_generator.from_uids(member_ids)
            member_type = None
            for member_id in member_ids:
                member = param_graph.get_element(member_id)
                if member_type is None:
                    member_type = member.type
                elif member_type != member.type:
                    return jsonify({"error": "All members must be of the same type"}), 400
        else:
            import uuid
            group_id = uid_generator.from_string(str(uuid.uuid4()))
            member_type = None

        with graph_lock:
            group = Group(id=group_id, member_ids=member_ids, member_type=member_type)
            param_graph.add_element(group)

            # Update parents
            for member_id in member_ids:
                param_graph.update_element(member_id, {"parent": group_id})
            
            update_group_labels(group_id)
            param_graph.save()
            
            updated_group = param_graph.get_element(group_id).to_dict()

        return jsonify({
            "message": "Group created successfully",
            "collection": updated_group,
            "success": True
        })

    except Exception as e:
        print(f"Failed to create group: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/graph/update_group", methods=["PUT", "POST"])
@app.route("/graph/update_group/<group_id>", methods=["PUT", "POST"])
def update_group_endpoint(group_id=None):
    """Update an existing group with new members."""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        data = request.get_json()
        
        # Handle alternative route where group_id is in the body
        if group_id is None:
            group_id = data.get("group_id") or data.get("batch_id")
            
        if not group_id:
            return jsonify({"error": "group_id is required"}), 400
            
        new_member_ids = data.get("member_ids", [])

        with graph_lock:
            if not param_graph.G.has_node(group_id):
                return jsonify({"error": f"Group {group_id} not found"}), 404

            group_node_attrs = param_graph.G.nodes[group_id]
            if group_node_attrs.get('type') != 'group':
                return jsonify({"error": f"Node {group_id} is not a group"}), 400

            # Validate types of new members
            member_type = None
            for m_id in new_member_ids:
                member = param_graph.get_element(m_id)
                if member_type is None:
                    member_type = member.type
                elif member_type != member.type:
                    return jsonify({"error": "All members must be of the same type"}), 400

            old_member_ids = group_node_attrs.get('member_ids', [])

            # Unlink removed members
            for m_id in old_member_ids:
                if m_id not in new_member_ids:
                    param_graph.update_element(m_id, {"parent": None, "alias": None})

            # Link new members
            for m_id in new_member_ids:
                param_graph.update_element(m_id, {"parent": group_id})

            # Update group properties
            group_node_attrs['member_ids'] = new_member_ids
            group_node_attrs['member_type'] = member_type
            
            update_group_labels(group_id)
            param_graph.save()
            
            updated_group = param_graph.get_element(group_id).to_dict()

        return jsonify({
            "message": "Group updated successfully",
            "collection": updated_group,
            "success": True
        })

    except Exception as e:
        print(f"Failed to update group: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# --------------------
#  Model Operations
# --------------------

@app.route("/shared_models", methods=["GET"])
async def get_shared_models():
    """Exposes the shared models from the engine provider."""
    if engine_provider is None:
        return jsonify({"shared_models": [], "success": True})
    try:
        engine = engine_provider.get_engine()
        models = await engine.get_shared_models()
        return jsonify({"shared_models": models, "success": True})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/shared_models/<model_id>", methods=["DELETE"])
async def remove_shared_model(model_id):
    """
    Removes a shared model from the active engine's registry. Its files move back into the engine's
    cache, so projects that imported it keep working until those files are evicted.
    """
    if engine_provider is None:
        return jsonify({"error": "No engine is running yet; load a project first"}), 400
    try:
        await engine_provider.get_engine().remove_shared_model(model_id)
        return jsonify({"success": True})
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

async def _import_model_task(job_id: str, data: dict) -> None:
    try:
        local_jobs[job_id]["status"] = "running"
        local_jobs[job_id]["progress"] = {
            "value": 10,
            "total": 100,
            "description": "Validating model configuration..."
        }

        # Check if registering pre-constructed model element (e.g. shared model)
        if "model_element" in data:
            model_dict = data["model_element"]
            model_artifact = resolve_element(model_dict)

            local_jobs[job_id]["progress"] = {
                "value": 40,
                "total": 100,
                "description": "Extracting model layers..."
            }
            if not getattr(model_artifact, 'layers', None):
                try:
                    engine = engine_provider.get_engine()
                    layers = await engine.get_model_layers(model_artifact)
                    model_artifact.layers = layers
                except Exception as layer_err:
                    print(f"Warning: Failed to extract layers for shared model during registration: {layer_err}")

            local_jobs[job_id]["progress"] = {
                "value": 80,
                "total": 100,
                "description": "Registering model in graph..."
            }
            with graph_lock:
                param_graph.add_element(model_artifact)
                param_graph.save()

            local_jobs[job_id]["status"] = "completed"
            local_jobs[job_id]["progress"] = {
                "value": 100,
                "total": 100,
                "description": "Shared model registered successfully."
            }
            local_jobs[job_id]["result"] = {
                "message": "Shared model registered successfully",
                "model": model_artifact.to_dict(),
                "node_id": model_artifact.id,
                "id": model_artifact.id
            }
            return

        adapter_name = data.pop("adapter", None) or data.pop("model_type", None)
        if not adapter_name:
            raise ValueError("adapter (or model_type) is required")
        config_path = data.get("config_path", "")
        checkpoint_path = data.get("checkpoint_path", "")

        # Stable Audio needs its config file next to the checkpoint; other adapters validate their own inputs
        if adapter_name == "stable_audio_tools" and (not config_path or not checkpoint_path):
            raise ValueError("config_path and checkpoint_path are required")

        data["config_path"] = str(Path(config_path)) if config_path else ""
        data["checkpoint_path"] = str(Path(checkpoint_path)) if checkpoint_path else ""

        local_jobs[job_id]["progress"] = {
            "value": 30,
            "total": 100,
            "description": "Initializing model weights and adapter..."
        }
        engine = engine_provider.get_engine()
        model_artifact = await engine.register_model(adapter_name, **data)

        local_jobs[job_id]["progress"] = {
            "value": 60,
            "total": 100,
            "description": "Extracting parameter layer topology..."
        }
        try:
            layers = await engine.get_model_layers(model_artifact)
            model_artifact.layers = layers
        except Exception as layer_err:
            print(f"Warning: Failed to extract layers during model registration: {layer_err}")

        local_jobs[job_id]["progress"] = {
            "value": 85,
            "total": 100,
            "description": "Saving model to parameter graph..."
        }
        with graph_lock:
            param_graph.add_element(model_artifact)
            param_graph.save()

        local_jobs[job_id]["status"] = "completed"
        local_jobs[job_id]["progress"] = {
            "value": 100,
            "total": 100,
            "description": "Model registered successfully."
        }
        local_jobs[job_id]["result"] = {
            "message": "Model registered successfully",
            "model": model_artifact.to_dict(),
            "node_id": model_artifact.id,
            "id": model_artifact.id
        }

    except Exception as e:
        print(f"Failed in async model registration: {e}")
        traceback.print_exc()
        local_jobs[job_id]["status"] = "failed"
        local_jobs[job_id]["progress"] = None
        local_jobs[job_id]["error"] = str(e)
        local_jobs[job_id]["traceback"] = job_traceback(e)


@app.route("/register_model", methods=["POST"])
async def import_model():
    """Register a model asynchronously in a local background task."""
    if param_graph is None or engine_provider is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        data = request.get_json() or {}
        job_id = f"import_model_{uuid.uuid4().hex[:12]}"
        local_jobs[job_id] = {
            "status": "pending",
            "progress": {"value": 0, "total": 100, "description": "Starting model import..."},
            "result": None,
            "error": None,
            "traceback": None,
            "name": "Import Model"
        }

        threading.Thread(
            target=contextvars.copy_context().run,
            args=(lambda: asyncio.run(_import_model_task(job_id, data)),),
            daemon=True
        ).start()

        return jsonify({
            "success": True,
            "job_id": job_id,
            "message": "Model import job started"
        }), 202

    except Exception as e:
        print(f"Failed to initiate model import: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e), "traceback": job_traceback(e)}), 500


async def _export_shared_model_task(job_id: str, model_id: str) -> None:
    try:
        local_jobs[job_id]["status"] = "running"
        local_jobs[job_id]["progress"] = {
            "value": 10,
            "total": 100,
            "description": "Locating model in parameter graph..."
        }

        with graph_lock:
            model = param_graph.get_element(model_id)

        def file_ref(asset: Asset | None) -> dict | None:
            if not asset or not asset.uid:
                return None
            return {k: v for k, v in (("uid", asset.uid), ("path", asset.path), ("size", asset.size)) if v}

        checkpoint = getattr(model, "checkpoint", None)
        encoder = getattr(model, "encoder", None)
        entry = {
            "name": model.name,
            "adapter": model.adapter,
            "model_type": getattr(model, "model_type", None) or model.adapter,
            "checkpoint": file_ref(checkpoint),
            "config": model.config,
        }
        if file_ref(encoder):
            entry["encoder"] = file_ref(encoder)
        local_files = {a.uid: a.path for a in (checkpoint, encoder) if a and a.uid and a.path}

        engine = engine_provider.get_engine()
        where = f"the remote engine ({execution_url})" if execution_url else "the local engine"
        local_jobs[job_id]["progress"] = {
            "value": 30,
            "total": 100,
            # A remote engine may first need the model's files uploaded, which can take a while
            "description": f"Registering with {where}..."
        }
        shared = await engine.add_shared_model(entry, local_files, job_id)

        local_jobs[job_id]["status"] = "completed"
        local_jobs[job_id]["progress"] = {
            "value": 100,
            "total": 100,
            "description": "Shared model registered."
        }
        local_jobs[job_id]["result"] = {
            "message": f"'{model.name}' is now a shared model on {where}.",
            "shared_model_id": shared.get("id"),
            "node_id": model_id
        }

    except Exception as e:
        print(f"Failed to export shared model: {e}")
        traceback.print_exc()
        local_jobs[job_id]["status"] = "failed"
        local_jobs[job_id]["progress"] = None
        local_jobs[job_id]["error"] = str(e)
        local_jobs[job_id]["traceback"] = job_traceback(e)


@app.route("/export_shared_model", methods=["POST"])
async def export_shared_model():
    """Registers a project's model as a shared model on the active engine, as an async local job."""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        data = request.get_json() or {}
        model_id = data.get("model_id")
        if not model_id:
            return jsonify({"error": "model_id is required"}), 400

        job_id = f"export_model_{uuid.uuid4().hex[:12]}"
        local_jobs[job_id] = {
            "status": "pending",
            "progress": {"value": 0, "total": 100, "description": "Starting shared model export..."},
            "result": None,
            "error": None,
            "traceback": None,
            "name": "Export Shared Model"
        }

        threading.Thread(
            target=contextvars.copy_context().run,
            args=(lambda: asyncio.run(_export_shared_model_task(job_id, model_id)),),
            daemon=True
        ).start()

        return jsonify({
            "success": True,
            "job_id": job_id,
            "message": "Shared model export job started"
        }), 202

    except Exception as e:
        print(f"Failed to start shared model export: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e), "traceback": job_traceback(e)}), 500


async def _import_grating_task(
    job_id: str, name: str, path: Path, base_model: Model, graph: ParameterGraph, provider: EngineProvider
) -> None:
    """
    Checks a grating file against its base model and adds it to the graph. The graph and provider are
    those of the project the import was started in, as another may be opened while the check runs.
    """
    job = local_jobs[job_id]
    try:
        job["status"] = "running"
        job["progress"] = {"value": 10, "total": 100, "description": "Reading grating file..."}
        loaded_grating = DiffractureGrating.load(str(path))
        element_id = grating_uid(loaded_grating, uid_generator)
        grating_artifact = Grating(
            id=element_id,
            name=name,
            context={},
            file=Asset(path=str(path), uid=element_id, extension=path.suffix.lower()),
            base_model_id=base_model.id,
            elements=[{
                "address": element.address,
                "kernel_type": element.kernel_type,
                "metadata": element.metadata
            } for element in loaded_grating._nodes]
        )

        # No value/total: this may wait for other jobs and for the model to load
        job["progress"] = {"description": "Checking the grating against the model..."}
        problems = await provider.get_engine().check_grating(base_model, grating_artifact)
        if problems:
            raise IncompatibleGratingError(problems, f"Grating '{name}'")

        with graph_lock:
            if not graph.G.has_node(base_model.id):
                raise ValueError(f"Base model '{base_model.name}' was removed while the grating was being imported.")
            graph.add_element(grating_artifact)
            graph.link(base_model, grating_artifact, relation='binds_to')
            graph.save()

        job["result"] = {
            "message": "Grating registered successfully",
            "grating": grating_artifact.to_dict(),
            "node_id": grating_artifact.id,
            "id": grating_artifact.id
        }
        job["progress"] = {"value": 100, "total": 100, "description": "Grating imported successfully."}
        job["status"] = "completed"

    except Exception as e:
        print(f"Failed to import grating: {e}")
        traceback.print_exc()
        job["progress"] = None
        job["error"] = str(e)
        job["traceback"] = job_traceback(e)
        job["status"] = "failed"


@app.route("/register_grating", methods=["POST"])
def register_grating():
    """Starts a background job that imports a grating file and binds it to a base model it fits."""
    if param_graph is None or engine_provider is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        data = request.get_json() or {}
        checkpoint_path = data.get("checkpoint_path")
        base_model_id = data.get("base_model_id")

        if not checkpoint_path or not base_model_id:
            return jsonify({"error": "checkpoint_path and base_model_id are required"}), 400

        path_obj = Path(checkpoint_path)
        if not path_obj.is_file():
            return jsonify({"error": f"Grating path '{checkpoint_path}' does not exist or is not a file."}), 400

        with graph_lock:
            base_model = param_graph.get_element(base_model_id) if param_graph.G.has_node(base_model_id) else None
        if base_model is None:
            return jsonify({"error": f"Base model '{base_model_id}' not found."}), 404
        if not isinstance(base_model, Model):
            return jsonify({"error": f"Node '{base_model_id}' is not a valid model."}), 400

        job_id = f"import_grating_{uuid.uuid4().hex[:12]}"
        local_jobs[job_id] = {
            "status": "pending",
            "progress": {"value": 0, "total": 100, "description": "Starting grating import..."},
            "result": None,
            "error": None,
            "traceback": None,
            "name": "Import Grating"
        }

        task = _import_grating_task(
            job_id, data.get("name") or "New Grating", path_obj.resolve(), base_model, param_graph, engine_provider
        )
        threading.Thread(
            target=contextvars.copy_context().run,
            args=(asyncio.run, task),
            daemon=True
        ).start()

        return jsonify({"success": True, "job_id": job_id, "message": "Grating import job started"}), 202

    except Exception as e:
        print(f"Failed to start grating import: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e), "traceback": job_traceback(e)}), 500


@app.route("/model/<model_id>/layers", methods=["GET"])
async def get_model_layers(model_id):
    """Inspects a model node and returns a list of its candidate layers for bending."""
    if param_graph is None or engine_provider is None:
        return jsonify({"error": "No project loaded"}), 400
        
    try:
        model_element = param_graph.get_element(model_id)
        if not isinstance(model_element, Model):
            return jsonify({"error": f"Node '{model_id}' is not a valid model."}), 400
            
        # Return cached layers directly if they exist
        if hasattr(model_element, 'layers') and model_element.layers is not None:
            return jsonify({
                "success": True,
                "layers": model_element.layers
            }), 200
            
        engine = engine_provider.get_engine()
        layers = await engine.get_model_layers(model_element)
        
        # Cache the layers in the graph element
        with graph_lock:
            param_graph.update_element(model_id, {"layers": layers})
            param_graph.save()
            
        return jsonify({
            "success": True,
            "layers": layers
        }), 200
        
    except Exception as e:
        print(f"Failed to inspect model layers: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/create_grating", methods=["POST"])
async def create_grating():
    """Dynamically creates a new Bending Grating as an async local background job."""
    if param_graph is None or engine_provider is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        data = request.get_json() or {}
        resp, code = await dispatch_create_grating_operation(
            data=data,
            param_graph=param_graph,
            engine_provider=engine_provider,
            graph_lock=graph_lock,
            local_jobs=local_jobs,
        )
        return jsonify(resp), code

    except Exception as e:
        print(f"Failed to start grating creation: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e), "traceback": job_traceback(e)}), 500


@app.route("/wrap_individual", methods=["POST"])
async def wrap_individual():
    """
    Wraps a precursor artifact (such as an Audio node) into a baseline Individual node
    with generation 0 and zero/baseline LoRA weights, linking it to its base model and precursor.
    """
    if param_graph is None or engine_provider is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        data = request.get_json() or {}
        resp, code = await wrap_precursor_as_individual(
            data=data,
            param_graph=param_graph,
            engine_provider=engine_provider,
            graph_lock=graph_lock,
            uid_generator=uid_generator,
        )
        return jsonify(resp), code
    except Exception as e:
        print(f"Failed to wrap individual: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e), "traceback": job_traceback(e)}), 500


@app.route("/scatter_evolution", methods=["POST"])
async def scatter_evolution():
    """
    Scatters variant offspring around seed individuals.
    Genetics runs 100% locally on CPU without remote engine dependencies.
    """
    if param_graph is None or engine_provider is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        data = request.get_json() or {}
        resp, code = await dispatch_scatter_operation(
            data=data,
            param_graph=param_graph,
            graph_lock=graph_lock,
            engine_provider=engine_provider,
            local_jobs=local_jobs,
            active_jobs=active_jobs,
            uid_generator=uid_generator,
        )
        return jsonify(resp), code
    except Exception as e:
        print(f"Failed to start scatter: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e), "traceback": job_traceback(e)}), 500


@app.route("/recombine_evolution", methods=["POST"])
@app.route("/reproduce_evolution", methods=["POST"])
async def recombine_evolution():
    """
    Starts an evolutionary recombination (breeding) run.
    Selects, crosses over, and mutates parent individuals to produce a new generation.
    Genetics runs 100% locally on CPU without remote engine dependencies.
    """
    if param_graph is None or engine_provider is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        data = request.get_json() or {}
        resp, code = await dispatch_recombine_operation(
            data=data,
            param_graph=param_graph,
            graph_lock=graph_lock,
            engine_provider=engine_provider,
            local_jobs=local_jobs,
            active_jobs=active_jobs,
            uid_generator=uid_generator,
        )
        return jsonify(resp), code
    except Exception as e:
        print(f"Failed to start recombination: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e), "traceback": job_traceback(e)}), 500


@app.route("/express_individual", methods=["POST"])
async def express_individual():
    """
    Expresses the genome of an individual to a full Grating node in the parameter graph,
    linking it as a child of the individual.
    """
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        data = request.get_json() or {}
        individual_id = data.get("individual_id")

        if not individual_id:
            return jsonify({"error": "individual_id is required"}), 400

        resp, code = express_individual_to_grating_artifact(
            individual_id=individual_id,
            param_graph=param_graph,
            graph_lock=graph_lock,
            uid_generator=uid_generator,
        )
        return jsonify(resp), code
    except Exception as e:
        print(f"Failed to express individual: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e), "traceback": job_traceback(e)}), 500

@app.route("/exemplar_presets", methods=["POST"])
async def get_exemplar_presets():
    """
    Lists the distinct generation settings of the exemplars across the given individuals and their
    ancestors, so the same generations can be repeated on those individuals.
    Accepts individual and group IDs; groups are expanded to their member individuals.
    """
    if param_graph is None or engine_provider is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        data = request.get_json() or {}
        individual_ids = extract_individual_parent_ids(
            data.get("individual_ids") or [], param_graph=param_graph, graph_lock=graph_lock
        )
        if not individual_ids:
            return jsonify({"success": True, "individual_ids": [], "presets": []})

        with graph_lock:
            first_individual = param_graph.get_element(individual_ids[0])
            model_element = param_graph.get_element(first_individual.base_model_id)
        if not isinstance(model_element, Model):
            return jsonify({"error": f"Individual '{first_individual.id}' has no valid base model."}), 400

        engine = engine_provider.get_engine()
        adapter_config = await engine.get_adapter_config(model_element.adapter)
        form_config = adapter_config.get("generate", []) if isinstance(adapter_config, dict) else adapter_config

        presets = collect_exemplar_presets(individual_ids, param_graph, form_config, graph_lock=graph_lock)
        return jsonify({"success": True, "individual_ids": individual_ids, "presets": presets})
    except Exception as e:
        print(f"Failed to collect exemplar presets: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e), "traceback": job_traceback(e)}), 500

@app.route("/adapter_config/<adapter_name>", methods=["GET"])
async def get_adapter_config(adapter_name):
    """Get the form configuration for a specific adapter."""
    try:
        engine = engine_provider.get_engine()
        config = await engine.get_adapter_config(adapter_name)
        return jsonify(config)

    except Exception as e:
        print(f"Failed to get adapter config: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

DYNAMIC_LABELING_BLACKLIST = {
    "job_id",
    "batch_id",
    "group_id",
    "parent_id",
    "execution_mode",
    "operation",
    "is_baseline",
    "phenotype_status",
    "phenotype_duplicate_of",
    "engine_seconds",
    "shared_exemplar_id",
    ORIGIN_KEY,
    "file",
    "embeddings",
}

def link_artifact_dependencies(element: GraphElement, param_graph) -> int:
    """
    Deterministically extracts all declared source inputs, model bindings,
    and context references from an artifact and links them into param_graph.G.
    Correctly ignores spring edges and avoids phantom/blacklisted links.
    Returns the number of new edges created.
    """
    if param_graph is None or not param_graph.G.has_node(element.id):
        return 0
    # A generated exemplar's inputs are implied through its individual
    if param_graph.is_generated_exemplar(element.id):
        return 0

    edges_added = 0
    potential_source_ids: list[tuple[str, str]] = []

    if hasattr(element, 'base_model_id') and element.base_model_id:
        potential_source_ids.append((element.base_model_id, 'binds_to'))

    if hasattr(element, 'context') and isinstance(element.context, dict):
        op_name = element.context.get("operation")
        for key, value in element.context.items():
            # The baseline grating is reached through the individual, so it is not a direct source
            if key in ('job_id', 'group_id', 'batch_id', 'parent_id', 'execution_mode', 'baseline_grating_id'):
                continue
            if key.endswith('_id') and isinstance(value, str):
                if op_name == "generate" and key in ("source_audio_id", "source_audio"):
                    continue
                potential_source_ids.append((value, 'source'))
            elif key in ('init_audio', 'init_latent', 'init_image') and isinstance(value, str):
                potential_source_ids.append((value, 'source'))
            elif key in ('source_audio', 'precursor_audio') and op_name != "generate" and isinstance(value, str):
                potential_source_ids.append((value, 'source'))
            elif key == 'gratings' and isinstance(value, list):
                for grating_item in value:
                    g_id = grating_item.get('id') if isinstance(grating_item, dict) else grating_item
                    if g_id and isinstance(g_id, str):
                        potential_source_ids.append((g_id, 'source'))
            elif key == 'grating_ids' and isinstance(value, list):
                for g_id in value:
                    if g_id and isinstance(g_id, str):
                        potential_source_ids.append((g_id, 'source'))
            elif key == 'individuals' and isinstance(value, list):
                for ind_item in value:
                    ind_id = ind_item.get('id') if isinstance(ind_item, dict) else ind_item
                    if ind_id and isinstance(ind_id, str):
                        potential_source_ids.append((ind_id, 'source'))
            elif key == 'individual_ids' and isinstance(value, list):
                for ind_id in value:
                    if ind_id and isinstance(ind_id, str):
                        potential_source_ids.append((ind_id, 'source'))

    for source_id, relation in potential_source_ids:
        if source_id != element.id and param_graph.G.has_node(source_id):
            edge_exists = any(
                v == element.id and attrs.get('type') != 'spring'
                for _, v, attrs in param_graph.G.out_edges(source_id, data=True)
            )
            if not edge_exists:
                source_el = param_graph.get_element(source_id)
                param_graph.link(source_el, element, relation=relation)
                edges_added += 1

    return edges_added

@app.route("/job_status/<job_id>", methods=["GET"])
async def get_job_status(job_id):
    """Gets the status of a generation job and handles final artifact processing."""
    if engine_provider is None or param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    # Check for local backend jobs first
    if job_id in local_jobs:
        job_info = local_jobs[job_id]
        status = job_info.get("status")
        
        if status in ["completed", "failed"]:
            # Mark completed timestamp and clean up jobs older than 5 minutes to prevent leaking
            job_info["completed_at"] = job_info.get("completed_at", time.time())
            now = time.time()
            expired_keys = [k for k, v in local_jobs.items() if v.get("completed_at") and (now - v["completed_at"] > 300)]
            for k in expired_keys:
                local_jobs.pop(k, None)
            return jsonify(job_info), 200 if status == "completed" else 500
        return jsonify(job_info), 200

    if job_id in _locally_cancelled_jobs:
        return jsonify({"status": "cancelled"}), 200

    try:
        engine = engine_provider.get_engine()

        poll_state = _remote_poll_state.setdefault(
            job_id, {"status": "pending", "progress": None, "unreachable_since": None}
        )
        try:
            status_info = await engine.get_job_status(job_id)
        except EngineUnreachableError as e:
            now = time.time()
            since = poll_state["unreachable_since"] = poll_state["unreachable_since"] or now
            if now - since > REMOTE_JOB_GRACE_SECONDS:
                _remote_poll_state.pop(job_id, None)
                active_jobs.pop(job_id, None)
                return jsonify({
                    "status": "failed",
                    "error": f"Lost contact with the remote engine for over {REMOTE_JOB_GRACE_SECONDS / 60:g} minutes. {e}",
                    "traceback": None,
                }), 500
            # The job may still be queued or running on the engine, so it keeps its last known status until the
            # grace period ends
            progress = dict(poll_state["progress"] or {"value": 0, "total": 100})
            progress["description"] = (
                f"Connection to the remote engine lost {int(now - since)} s ago; retrying..."
            )
            return jsonify({"status": poll_state["status"], "progress": progress, "reconnecting": True}), 200

        poll_state["unreachable_since"] = None
        if status_info.get("progress"):
            poll_state["progress"] = status_info["progress"]
        status = status_info.get("status")
        if status in ("pending", "running"):
            poll_state["status"] = status

        if status not in ("pending", "running"):
            _remote_poll_state.pop(job_id, None)

        if status in ["completed", "failed", "not_found"]:
            job_context = active_jobs.pop(job_id, None)
            if job_context is not None:
                # Place the result in the room the job was started from, not the one viewed now
                placement_room.set(job_context.get("room"))

            if status == "completed":
                if job_context is None:
                    # Job artifact has already been processed and saved into the graph by a prior request
                    return jsonify(status_info), 200

                print(f"Job {job_id} completed. Processing artifact...")
                result_dict = status_info.get("result", {})
                # Multi-artifact operations (e.g. a StyleGAN inversion's pivot latent and its grating)
                # return several artifacts; the first is the primary one
                artifact_data, companion_data, result_links = result_artifacts(result_dict)

                if not artifact_data:
                    raise Exception("Completed job did not return a valid artifact.")

                # Artifacts that an internal link points to are reached through its source, not the job's inputs
                root_artifact_ids = set(root_ids(result_dict)) if is_multi_result(result_dict) else None

                with graph_lock:
                    output_dir = param_graph.root / "generate"
                    parent_id = job_context.get("parent_id")
                    group_id = job_context.get("group_id") or job_context.get("batch_id")

                    def _store(data):
                        temp_artifact = resolve_element(data) if isinstance(data, dict) else data
                        stored = save_artifact_asset(temp_artifact, output_dir, asset_name="file")

                        # Ensure context is populated for labelling, and merge job-level validated params (like model_id, operation, gratings)
                        if isinstance(stored, Artifact):
                            current_context = stored.context or {}
                            merged_context = {**job_context.get("validated_params", {}), **current_context}
                            merged_context.pop("job_id", None)
                            merged_context.pop("execution_mode", None)
                            # The engine's compute time for the job (shared by every artifact of a multi-artifact
                            # result). Engines from before this field existed don't report it.
                            if status_info.get("elapsed_seconds") is not None:
                                merged_context["engine_seconds"] = round(status_info["elapsed_seconds"], 2)
                            stored = replace(stored, context=merged_context)
                        return stored

                    def _add_to_group(artifact):
                        # The group may have been deleted while the job was running
                        if not param_graph.G.has_node(group_id):
                            return
                        param_graph.update_element(artifact.id, {"parent": group_id})
                        group_node_attrs = param_graph.G.nodes[group_id]
                        if 'member_ids' not in group_node_attrs or not isinstance(group_node_attrs['member_ids'], list):
                            group_node_attrs['member_ids'] = []
                        if artifact.id not in group_node_attrs['member_ids']:
                            group_node_attrs['member_ids'].append(artifact.id)
                        update_group_labels(group_id)

                    def _link_inputs(artifact):
                        if root_artifact_ids is not None and artifact.id not in root_artifact_ids:
                            return
                        is_exemplar = param_graph.is_generated_exemplar(artifact.id)
                        for element in job_context.get("linked_elements", []):
                            if is_exemplar or (parent_id and element.id == parent_id):
                                continue
                            edge_exists = any(
                                v == artifact.id and attrs.get('type') != 'spring'
                                for _, v, attrs in param_graph.G.out_edges(element.id, data=True)
                            )
                            if not edge_exists:
                                print(f"Linking {element.id} to {artifact.id}")
                                param_graph.link(element, artifact, relation='source')

                    final_artifact = _store(artifact_data)

                    existing_parent = (
                        param_graph.G.nodes[final_artifact.id].get("parent")
                        if param_graph.G.has_node(final_artifact.id)
                        else None
                    )

                    if parent_id and existing_parent and existing_parent != parent_id:
                        # Duplicate collision detected!
                        # The artifact already exists in the graph and is claimed by `existing_parent`.
                        # Preserve original parent's exemplar and flag the child individual (`parent_id`).
                        print(
                            f"[job_status] Phenotypic duplicate detected! "
                            f"Child individual '{parent_id}' generated exemplar '{final_artifact.id}' "
                            f"which is already claimed by ancestor '{existing_parent}'. "
                            f"Preserving original parentage and flagging child."
                        )
                        if param_graph.G.has_node(parent_id):
                            child_node = param_graph.get_element(parent_id)
                            child_ctx = copy.deepcopy(getattr(child_node, "context", {}) or {})
                            child_ctx["phenotype_status"] = "duplicate"
                            child_ctx["phenotype_duplicate_of"] = existing_parent
                            child_ctx["shared_exemplar_id"] = final_artifact.id
                            param_graph.update_element(parent_id, {
                                "context": child_ctx,
                                "phenotype_status": "duplicate",
                                "phenotype_duplicate_of": existing_parent,
                                "shared_exemplar_id": final_artifact.id
                            })
                            # Link child individual to the shared exemplar
                            param_graph.link(child_node, final_artifact, relation="shares_phenotype")
                    else:
                        param_graph.add_element(final_artifact)
                        if parent_id:
                            param_graph.update_element(final_artifact.id, {"parent": parent_id})
                        elif group_id:
                            _add_to_group(final_artifact)

                    _link_inputs(final_artifact)

                    # The rest of a multi-artifact result joins the batch group alongside the primary when it is a root
                    stored_artifacts = {final_artifact.id: final_artifact}
                    for data in companion_data:
                        companion = _store(data)
                        param_graph.add_element(companion)
                        if group_id and not parent_id and companion.id in root_artifact_ids:
                            _add_to_group(companion)
                        _link_inputs(companion)
                        stored_artifacts[companion.id] = companion

                    for link in result_links:
                        source = stored_artifacts.get(link.get("source"))
                        target = stored_artifacts.get(link.get("target"))
                        if source and target:
                            param_graph.link(source, target, relation=link.get("relation") or "source")

                    # Deterministically ensure all structural dependencies declared in context are linked
                    for artifact in stored_artifacts.values():
                        link_artifact_dependencies(artifact, param_graph)
                        # The readable copy carries its context, so it can be traced after leaving the project
                        embed_provenance(artifact)

                    param_graph.save()

                trigger_embedding_update()

                print("Artifact processed and saved to graph successfully.")
                response = {
                    "status": "completed",
                    "message": f"{final_artifact.type.capitalize()} generated and registered successfully.",
                    "artifact": final_artifact.to_dict(),
                    "node_id": final_artifact.id,
                    "validated_params": job_context.get("validated_params")
                }
                if companion_data:
                    response["artifacts"] = [artifact.to_dict() for artifact in stored_artifacts.values()]
                return jsonify(response), 200

            elif status == "failed":
                error_msg = status_info.get("error", "Unknown error during generation.")
                traceback_msg = status_info.get("traceback")
                print(f"Error: Job {job_id} failed: {error_msg}")
                if traceback_msg:
                    print(f"Traceback:\n{traceback_msg}")
                return jsonify({"status": "failed", "error": error_msg, "traceback": traceback_msg}), 500

            elif status == "not_found":
                return jsonify({"status": "not_found", "error": f"Job {job_id} was lost."}), 404

        # For 'pending' or 'running', just return the status info
        return jsonify(status_info), 200

    except Exception as e:
        print(f"Failed to get job status: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e), "traceback": job_traceback(e)}), 500


@app.route("/jobs/<job_id>/cancel", methods=["POST"])
async def cancel_job(job_id):
    """
    Requests cancellation of a specific job.
    """
    if engine_provider is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        engine = engine_provider.get_engine()
        try:
            await engine.cancel_job(job_id)
            message = f"Cancellation requested for job {job_id}."
        except EngineUnreachableError:
            # The engine can't be told, so the job is dropped here: whatever it produces is never fetched
            _locally_cancelled_jobs.add(job_id)
            message = (
                f"Job {job_id} was cancelled here, but the remote engine couldn't be reached to stop it. "
                f"If the engine comes back it may finish the job, and its result will be discarded."
            )
        active_jobs.pop(job_id, None)
        _remote_poll_state.pop(job_id, None)

        return jsonify({"message": message, "success": True}), 202
    except Exception as e:
        print(f"Failed to cancel job: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/sync_operations", methods=["GET"])
def get_sync_operations():
    """Returns a list of available Synchronous operations and their configurations."""
    try:
        operations = [op.to_dict() for op in sync_registry.get_all() if op.execution == "immediate" and op.category == "dsp"]
        return jsonify({"operations": operations, "success": True}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/operations", methods=["GET"])
async def get_all_operations():
    """Returns a unified list of operations across DSP, Evolution, and Generative Engine."""
    try:
        operations = []

        # 1. Registered Host Operations (DSP & Evolution)
        for op in operation_registry.get_all():
            operations.append(op.to_dict())

        # 2. Neural Engine Generative Operations (queued)
        if engine_provider is not None:
            engine = engine_provider.get_engine()
            if engine is not None:
                async_ops = await engine.get_supported_operations()
                for op in async_ops:
                    op_dict = dict(op)
                    if "category" not in op_dict:
                        op_dict["category"] = "generative"
                    if "execution" not in op_dict:
                        op_dict["execution"] = "queued"
                    if "execution_mode" not in op_dict:
                        op_dict["execution_mode"] = "async"
                    operations.append(op_dict)

        # Deduplicate by operation name, preserving local priority
        seen = set()
        deduped_operations = []
        for op in operations:
            if op["name"] not in seen:
                seen.add(op["name"])
                deduped_operations.append(op)

        return jsonify({"operations": deduped_operations, "success": True}), 200
    except Exception as e:
        print(f"Error getting operations: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/execute_operation", methods=["POST"])
async def execute_operation():
    """
    Unified Operation Dispatcher Endpoint.
    Auto-dispatches operations across DSP, Evolution, and Generative Engine.
    """
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400
        
    try:
        payload = request.get_json() or {}
        # Work started on an element inside a room stays in that room, whichever view it came from
        initiator = payload.get("initiator")
        initiator_id = initiator.get("id") if isinstance(initiator, dict) else None
        if initiator_id and param_graph.G.has_node(initiator_id):
            initiator_room = room_of(param_graph.G, initiator_id)
            if initiator_room:
                placement_room.set(initiator_room)
        resp_data, status_code = await dispatch_operation(
            payload=payload,
            param_graph=param_graph,
            engine_provider=engine_provider,
            graph_lock=graph_lock,
            uid_generator=uid_generator,
            device_accelerator=device_accelerator,
            sample_rate=APP_SAMPLE_RATE,
            active_jobs=active_jobs,
            local_jobs=local_jobs,
            task_mgr=task_manager,
            trigger_embedding_update_fn=lambda: trigger_embedding_update(background=True),
            cache_used_audio_fn=cache_used_audio,
            resolve_audio_path_fn=resolve_audio_path,
            update_group_labels_fn=update_group_labels,
            data_cache_root=data_cache_root,
        )
        return jsonify(resp_data), status_code
            
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e), "traceback": job_traceback(e)}), 500


# --------------------
#  External Sources
# --------------------

@app.route("/add_external_source", methods=["POST"])
def add_external_source():
    """
    Add external audio source.
    """
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400
    
    try:
        data = request.get_json()
        source_path = data.get('source_path')
        
        if not source_path:
            return jsonify({"error": "source_path is required"}), 400
            
        path_obj = Path(source_path)
        if not path_obj.exists():
            return jsonify({"error": f"Path '{source_path}' does not exist."}), 400
            
        element_id = uid_generator.from_string(str(path_obj.resolve()))
        path_node = LocalPath(id=element_id, name=path_obj.name, path=str(path_obj))
        
        with graph_lock:
            param_graph.add_element(path_node)
            param_graph.save()
        
        # Trigger an incremental embedding update
        trigger_embedding_update()
        
        return jsonify({
            "message": "External source added successfully",
            "success": True
        })
        
    except Exception as e:
        print(f"Failed to add external source: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

async def _rescan_source_task(job_id: str, source_name: str) -> None:
    try:
        local_jobs[job_id]["status"] = "running"
        local_jobs[job_id]["progress"] = {
            "value": 10,
            "total": 100,
            "description": f"Scanning external source '{source_name}'..."
        }

        path_node_id = None
        with graph_lock:
            for node_id, data in param_graph.G.nodes(data=True):
                if data.get("type") == "local_path" and (data.get("name") == source_name or node_id == source_name):
                    path_node_id = node_id
                    break
            if not path_node_id:
                for node_id, data in param_graph.G.nodes(data=True):
                    if data.get("type") == "local_path":
                        path_node_id = node_id
                        break

        if not path_node_id:
            raise ValueError(f"No source path matching '{source_name}' found.")

        await _expand_path_task(job_id, path_node_id)

    except Exception as e:
        print(f"Failed in async source rescan: {e}")
        traceback.print_exc()
        local_jobs[job_id]["status"] = "failed"
        local_jobs[job_id]["progress"] = None
        local_jobs[job_id]["error"] = str(e)
        local_jobs[job_id]["traceback"] = job_traceback(e)


@app.route("/rescan_source", methods=["POST"])
async def rescan_source():
    """Rescan external source asynchronously as a local background job."""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        data = request.get_json() or {}
        source_name = data.get('source_name')
        if not source_name:
            return jsonify({"error": "source_name is required"}), 400

        job_id = f"rescan_source_{uuid.uuid4().hex[:12]}"
        local_jobs[job_id] = {
            "status": "pending",
            "progress": {"value": 0, "total": 100, "description": "Starting source rescan..."},
            "result": None,
            "error": None,
            "traceback": None,
            "name": "Rescan Source"
        }

        threading.Thread(
            target=contextvars.copy_context().run,
            args=(lambda: asyncio.run(_rescan_source_task(job_id, source_name)),),
            daemon=True
        ).start()

        return jsonify({
            "success": True,
            "job_id": job_id,
            "message": "Source rescan job started"
        }), 202

    except Exception as e:
        print(f"Failed to start source rescan: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e), "traceback": job_traceback(e)}), 500


def _remove_with_expansions(node_id: str) -> set[str]:
    """Removes a node and its children, following 'expands' edges into nested directories. Caller holds graph_lock."""
    removed = set()
    frontier = [node_id]
    while frontier:
        current = frontier.pop()
        if current in removed or not param_graph.G.has_node(current):
            continue
        subtree = _collect_descendants(current)
        for n in subtree:
            for _, v, edge_data in param_graph.G.out_edges(n, data=True):
                if edge_data.get("relation") == "expands" and v not in subtree:
                    frontier.append(v)
        removed |= subtree
        param_graph.remove_element(current)
    return removed


def _collect_descendants(node_id: str) -> set[str]:
    """Mirrors ParamGraph.remove_element's parent cascade so callers know which ids went away."""
    found = {node_id}
    changed = True
    while changed:
        changed = False
        for n, d in param_graph.G.nodes(data=True):
            if n not in found and d.get("parent") in found:
                found.add(n)
                changed = True
    return found


async def _expand_path_task(job_id: str, path_node_id: str) -> None:
    try:
        local_jobs[job_id]["status"] = "running"
        local_jobs[job_id]["progress"] = {
            "value": 5,
            "total": 100,
            "description": "Locating path element..."
        }

        path_element = None
        with graph_lock:
            path_element = param_graph.get_element(path_node_id)
        if not path_element or not hasattr(path_element, "path"):
            raise ValueError("Invalid path element")

        dir_path = Path(path_element.path)
        if not dir_path.is_dir():
            raise ValueError(f"Path {dir_path} is not a valid directory")

        existing_dir_id = None
        new_dir_created = False
        new_dir = None
        new_edge = None
        with graph_lock:
            for u, v, edge_data in param_graph.G.out_edges(path_node_id, data=True):
                target_node = param_graph.get_element(v)
                if getattr(target_node, "type", None) == "directory":
                    existing_dir_id = v
                    break

            if not existing_dir_id:
                existing_dir_id = f"{path_node_id}.dir"
                new_dir = Directory(id=existing_dir_id, name=path_element.name, path=path_element.path)
                param_graph.add_element(new_dir)
                new_edge = param_graph.link(path_element, new_dir, relation='expands')
                new_dir_created = True

        existing_paths = set()
        missing_ids = []
        with graph_lock:
            for node_id, data in param_graph.G.nodes(data=True):
                if data.get("parent") == existing_dir_id:
                    el = param_graph.get_element(node_id)
                    if hasattr(el, "path"):
                        child_path = el.path
                    elif hasattr(el, "file") and hasattr(el.file, "path"):
                        child_path = el.file.path
                    else:
                        continue
                    # Content-addressed ids mean a returning file rejoins its lineage, so drop stale nodes
                    if Path(child_path).exists():
                        existing_paths.add(child_path)
                    else:
                        missing_ids.append(node_id)

            removed_ids = set()
            for node_id in missing_ids:
                removed_ids |= _remove_with_expansions(node_id)
            if removed_ids:
                param_graph.save()

        audio_exts = {'.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aiff'}
        image_exts = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif'}
        entries = [entry for entry in dir_path.iterdir() if not entry.name.startswith('.')]
        total_entries = len(entries)
        new_elements = []

        for idx, entry in enumerate(entries):
            local_jobs[job_id]["progress"] = {
                "value": int(10 + (idx / max(total_entries, 1)) * 75),
                "total": 100,
                "description": f"Scanning entry {idx + 1} of {total_entries}: {entry.name}"
            }

            entry_str = str(entry)
            if entry_str in existing_paths:
                continue

            if entry.is_dir():
                element_id = uid_generator.from_string(str(entry.resolve()))
                new_elements.append(LocalPath(id=element_id, name=entry.name, path=entry_str))
            elif entry.is_file() and entry.suffix.lower() in audio_exts:
                try:
                    audio_tensor = load_audio(device_accelerator, entry_str, APP_SAMPLE_RATE)
                    element_id = uid_generator.from_tensor(audio_tensor)
                    asset = Asset(path=entry_str, uid=element_id, extension=entry.suffix.lower())
                    duration = audio_tensor.shape[-1] / float(APP_SAMPLE_RATE)
                    payload = read_provenance(entry_str)
                    context = restore_context(payload, element_id) if payload else {}
                    new_elements.append(Audio(id=element_id, name=entry.name, context=context, file=asset, duration=duration))
                except Exception as e:
                    print(f"Failed to load audio for {entry.name} to generate UID: {e}")
            elif entry.is_file() and entry.suffix.lower() in image_exts:
                try:
                    with PILImage.open(entry_str) as pil_img:
                        pixels = np.asarray(pil_img.convert("RGB"))
                    element_id = uid_generator.from_tensor(torch.from_numpy(pixels))
                    asset = Asset(path=entry_str, uid=element_id, extension=entry.suffix.lower())
                    height, width = pixels.shape[:2]
                    payload = read_provenance(entry_str)
                    context = restore_context(payload, element_id) if payload else {}
                    new_elements.append(Image(id=element_id, name=entry.name, context=context, file=asset, width=width, height=height))
                except Exception as e:
                    print(f"Failed to load image for {entry.name} to generate UID: {e}")

        local_jobs[job_id]["progress"] = {
            "value": 90,
            "total": 100,
            "description": "Saving directory contents to parameter graph..."
        }
        with graph_lock:
            for el in new_elements:
                param_graph.add_element(el)
                param_graph.update_element(el.id, {"parent": existing_dir_id})
                # Files exported from a project bring their context back, so they rejoin its lineage
                if getattr(el, "context", None):
                    link_artifact_dependencies(el, param_graph)
            param_graph.save()

        # Trigger background incremental embedding updates
        trigger_embedding_update(background=True)

        result_payload = {
            "message": f"Successfully expanded path {path_element.name}",
            "directory_id": existing_dir_id,
            "node_id": existing_dir_id,
            "id": existing_dir_id,
            "elements": [el.to_dict() for el in new_elements],
            "removed_ids": sorted(removed_ids)
        }
        if new_dir_created and new_dir:
            result_payload["new_directory"] = new_dir.to_dict()
        if new_edge:
            result_payload["new_edge"] = new_edge

        local_jobs[job_id]["status"] = "completed"
        local_jobs[job_id]["progress"] = {
            "value": 100,
            "total": 100,
            "description": f"Expanded {len(new_elements)} items, removed {len(removed_ids)} missing."
        }
        local_jobs[job_id]["result"] = result_payload

    except Exception as e:
        print(f"Failed in async directory expansion: {e}")
        traceback.print_exc()
        local_jobs[job_id]["status"] = "failed"
        local_jobs[job_id]["progress"] = None
        local_jobs[job_id]["error"] = str(e)
        local_jobs[job_id]["traceback"] = job_traceback(e)


@app.route("/expand_path", methods=["POST"])
async def expand_path():
    """Reads a PathNode, creates a Directory compound node if needed, and populates it asynchronously."""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        data = request.get_json() or {}
        path_node_id = data.get("path_node_id")
        if not path_node_id:
            return jsonify({"error": "path_node_id is required"}), 400

        job_id = f"expand_path_{uuid.uuid4().hex[:12]}"
        local_jobs[job_id] = {
            "status": "pending",
            "progress": {"value": 0, "total": 100, "description": "Starting directory expansion..."},
            "result": None,
            "error": None,
            "traceback": None,
            "name": "Expand Directory"
        }

        threading.Thread(
            target=contextvars.copy_context().run,
            args=(lambda: asyncio.run(_expand_path_task(job_id, path_node_id)),),
            daemon=True
        ).start()

        return jsonify({
            "success": True,
            "job_id": job_id,
            "message": "Directory expansion job started"
        }), 202

    except Exception as e:
        print(f"Failed to start directory expansion: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e), "traceback": job_traceback(e)}), 500

def resolve_audio_path(audio_id):
    """Gets the audio path, falling back to the project cache if the original file was deleted."""
    if param_graph is None:
        return None
        
    path_str = param_graph.get_path_from_id(audio_id, relative=False)
    if not path_str:
        return None
        
    original_path = Path(path_str)
    if original_path.exists():
        return original_path
        
    # Check fallback cache
    cache_dir = Path(param_graph.root) / "cache"
    if cache_dir.exists():
        cached_files = list(cache_dir.glob(f"{audio_id}.*"))
        if cached_files:
            return cached_files[0]
            
    return None

def resolve_image_path(image_id):
    """Gets the image path, falling back to the project cache if the original file was deleted."""
    if param_graph is None:
        return None
        
    path_str = param_graph.get_path_from_id(image_id, relative=False)
    if not path_str:
        return None
        
    original_path = Path(path_str)
    if original_path.exists():
        return original_path
        
    # Check fallback cache
    cache_dir = Path(param_graph.root) / "cache"
    if cache_dir.exists():
        cached_files = list(cache_dir.glob(f"{image_id}.*"))
        if cached_files:
            return cached_files[0]
            
    return None

def cache_used_audio(audio_id):
    """Copies an external audio file to the local project cache if it's not already there."""
    if param_graph is None:
        return
        
    path_str = param_graph.get_path_from_id(audio_id, relative=False)
    if not path_str:
        return
        
    original_path = Path(path_str)
    if not original_path.exists():
        return  # Can't cache what doesn't exist
        
    # If the file is already inside the project directory, no need to cache
    if original_path.is_relative_to(Path(param_graph.root)):
        return
        
    cache_dir = Path(param_graph.root) / "cache"
    cache_dir.mkdir(exist_ok=True)
    
    cached_path = cache_dir / f"{audio_id}{original_path.suffix}"
    if not cached_path.exists():
        try:
            shutil.copy2(original_path, cached_path)
            print(f"Cached external audio file {audio_id} to {cached_path}")
        except Exception as e:
            print(f"Failed to cache audio {audio_id}: {e}")

def values_are_equal(v1, v2) -> bool:
    """Safe deep equality comparison supporting Python primitives, dicts, lists, numpy arrays, and torch tensors."""
    if v1 is v2:
        return True
    if v1 is None or v2 is None:
        return v1 is v2
    if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
        return v1 == v2
    if type(v1) != type(v2):
        return False
    if isinstance(v1, torch.Tensor) and isinstance(v2, torch.Tensor):
        return v1.shape == v2.shape and torch.equal(v1, v2)
    if isinstance(v1, np.ndarray) and isinstance(v2, np.ndarray):
        return v1.shape == v2.shape and np.array_equal(v1, v2)
    if isinstance(v1, dict) and isinstance(v2, dict):
        if set(v1.keys()) != set(v2.keys()):
            return False
        return all(values_are_equal(v1[k], v2[k]) for k in v1)
    if isinstance(v1, (list, tuple)) and isinstance(v2, (list, tuple)):
        if len(v1) != len(v2):
            return False
        return all(values_are_equal(a, b) for a, b in zip(v1, v2))
    try:
        return bool(v1 == v2)
    except Exception:
        return False

def update_group_labels(group_id: str):
    """
    Recalculates the shared parameters of a group and updates the group's alias,
    as well as the aliases of all its children (based on their unique parameters).
    Assumes caller holds `graph_lock`.
    """
    if param_graph is None or not param_graph.G.has_node(group_id):
        return

    group_node_attrs = param_graph.G.nodes[group_id]
    if group_node_attrs.get('type') != 'group':
        return
        
    member_ids = group_node_attrs.get('member_ids', [])
    if not member_ids:
        return

    # Evolution groups label themselves ("Scatter (Gen 2)") and their individuals ("Gen 2 #3") from the
    # lineage, which diffs of the individuals' scatter and recombination records would only obscure
    if group_node_attrs.get('member_type') == 'individual' or all(
        param_graph.G.nodes[m_id].get('type') == 'individual'
        for m_id in member_ids if param_graph.G.has_node(m_id)
    ):
        return

    shared_context = {}
    member_diffs = {m_id: {} for m_id in member_ids}
    
    # Extract contexts
    contexts = []
    for m_id in member_ids:
        try:
            el = param_graph.get_element(m_id)
            ctx = getattr(el, 'context', {})
            filtered_ctx = {
                k: v for k, v in (ctx.items() if isinstance(ctx, dict) else [])
                if k not in DYNAMIC_LABELING_BLACKLIST
            }
            contexts.append(filtered_ctx)
        except Exception:
            contexts.append({})
    
    def diff_recursive(vals: list):
        if not vals:
            return None, []
        if len(vals) == 1:
            return vals[0], [None]
        if all(values_are_equal(v, vals[0]) for v in vals):
            return vals[0], [None] * len(vals)
            
        if all(isinstance(v, dict) for v in vals if v is not None):
            shared_dict = {}
            diff_dicts = [{} for _ in vals]
            all_keys = set()
            for d in vals:
                if isinstance(d, dict):
                    all_keys.update(d.keys())
            
            for k in all_keys:
                if k in DYNAMIC_LABELING_BLACKLIST:
                    continue
                    
                present_indices = [idx for idx, d in enumerate(vals) if isinstance(d, dict) and k in d]
                if not present_indices:
                    continue
                    
                k_vals_present = [vals[idx][k] for idx in present_indices]
                
                # If present in all members and completely identical
                if len(present_indices) == len(vals) and all(values_are_equal(v, k_vals_present[0]) for v in k_vals_present):
                    shared_dict[k] = k_vals_present[0]
                    continue
                    
                # If all present members have dicts or lists for k, recurse
                if len(present_indices) == len(vals) and all(isinstance(v, (dict, list)) for v in k_vals_present):
                    k_vals = [d[k] for d in vals]
                    shared_k, diff_k = diff_recursive(k_vals)
                    if shared_k is not None:
                        shared_dict[k] = shared_k
                    has_any_diff = any(dk is not None and (not isinstance(dk, (dict, list)) or len(dk) > 0) for dk in diff_k)
                    if has_any_diff:
                        for idx, dk in enumerate(diff_k):
                            if dk is not None and (not isinstance(dk, (dict, list)) or len(dk) > 0):
                                diff_dicts[idx][k] = dk
                    continue

                # If all present members share the exact same value for k, treat as shared context
                if all(values_are_equal(v, k_vals_present[0]) for v in k_vals_present):
                    shared_dict[k] = k_vals_present[0]
                    continue
                    
                # Values actually differ among members
                for idx in present_indices:
                    diff_dicts[idx][k] = vals[idx][k]
                    
            has_diff = any(bool(d) for d in diff_dicts)
            return (shared_dict if shared_dict else None), (diff_dicts if has_diff else [None] * len(vals))
            
        if all(isinstance(v, list) for v in vals if v is not None) and all(len(v) == len(vals[0]) for v in vals if isinstance(v, list)):
            shared_list = []
            diff_lists = [[] for _ in vals]
            has_diff = False
            
            for i in range(len(vals[0])):
                i_vals = [v[i] if isinstance(v, list) else None for v in vals]
                shared_i, diff_i = diff_recursive(i_vals)
                
                shared_list.append(shared_i)
                for idx, di in enumerate(diff_i):
                    diff_lists[idx].append(di)
                if any(di is not None and (not isinstance(di, (dict, list)) or len(di) > 0) for di in diff_i):
                    has_diff = True
                    
            if has_diff:
                return (shared_list if any(x is not None for x in shared_list) else None), diff_lists
            else:
                return shared_list, [None] * len(vals)
                
        return None, vals

    def flatten_diff(val, path="") -> list[tuple[str, any]]:
        if isinstance(val, dict):
            items = []
            for k, v in val.items():
                if k in DYNAMIC_LABELING_BLACKLIST:
                    continue
                new_path = f"{path}.{k}" if path else k
                items.extend(flatten_diff(v, new_path))
            return items
        elif isinstance(val, list):
            items = []
            for i, v in enumerate(val):
                if v is not None and (not isinstance(v, (dict, list)) or len(v) > 0):
                    new_path = f"{path}[{i}]"
                    items.extend(flatten_diff(v, new_path))
            return items
        else:
            return [(path, val)]

    def clean_path(path: str, ctx: dict) -> str:
        import re
        def replace_override(match):
            g_idx = int(match.group(1))
            o_idx = int(match.group(2))
            try:
                return ctx["gratings"][g_idx]["overrides"][o_idx]["address"]
            except (KeyError, IndexError, TypeError):
                return f"grating[{g_idx}]"
                
        path = re.sub(r'gratings\[(\d+)\]\.overrides\[(\d+)\]', replace_override, path)
        path = path.replace('.metadata.', '.')
        path = re.sub(r'gratings\[(\d+)\]', r'grating[\1]', path)
        return path

    shared_context = {}
    member_diffs_list = [{} for _ in member_ids]
    
    if contexts:
        shared_res, diff_res = diff_recursive(contexts)
        shared_context = shared_res or {}
        member_diffs_list = [d or {} for d in diff_res]

    # Generate a label for the group based on the shared prompt/context
    full_group_alias = str(shared_context.get('prompt') or "Artifact Group")
    group_alias = full_group_alias
    if len(str(group_alias)) > 30:
        group_alias = str(group_alias)[:27] + "..."

    param_graph.update_element(group_id, {
        "shared_context": shared_context,
        "alias": group_alias,
        "full_alias": full_group_alias
    })

    # Update member aliases
    for member_id, ctx, diff_dict in zip(member_ids, contexts, member_diffs_list):
        flat_diff = flatten_diff(diff_dict)
        diff_items = []
        for path, val in flat_diff:
            cleaned = clean_path(path, ctx)
            parts = cleaned.split('.')
            if len(parts) > 1:
                param_name = parts[-1]
                prefix = ".".join(parts[:-1])
                prefix_parts = prefix.split('.')
                short_prefix = ".".join(prefix_parts[-3:])
                diff_items.append(f"{param_name}: {val} ({short_prefix})")
            else:
                diff_items.append(f"{cleaned}: {val}")
            
        full_diff_label = "\n".join(diff_items) if diff_items else None
        diff_label = full_diff_label
        if diff_label and len(diff_label) > 40:
            diff_label = diff_label[:37] + "..."
            
        param_graph.update_element(member_id, {
            "alias": diff_label,
            "full_alias": full_diff_label
        })

def trigger_labeling_update():
    """
    Forces a graph-wide recalculation of all group and node labels.
    """
    if param_graph is None:
        return

    with graph_lock:
        group_ids = [
            node for node, data in param_graph.G.nodes(data=True)
            if data.get('type') == 'group'
        ]
        for group_id in group_ids:
            update_group_labels(group_id)
            
        param_graph.save()
    print("Labeling update completed successfully.")

_shared_clap_encoder = None
_shared_clip_encoder = None
_shared_interrogator = None
_shared_encoder_lock = threading.Lock()

def get_shared_clap_encoder() -> CLAPEncoder:
    global _shared_clap_encoder
    with _shared_encoder_lock:
        if _shared_clap_encoder is None:
            _shared_clap_encoder = CLAPEncoder()
        return _shared_clap_encoder

def get_shared_clip_encoder() -> CLIPEncoder:
    global _shared_clip_encoder
    with _shared_encoder_lock:
        if _shared_clip_encoder is None:
            _shared_clip_encoder = CLIPEncoder()
        return _shared_clip_encoder

def get_shared_interrogator() -> SemanticInterrogator:
    global _shared_interrogator
    with _shared_encoder_lock:
        if _shared_interrogator is None:
            interrogator = SemanticInterrogator(device_accelerator)
            bank_path = Path(__file__).parent / "data" / "semantic_transitions_bank.pt"
            if bank_path.exists():
                interrogator.load_bank_from_disk(str(bank_path))
            _shared_interrogator = interrogator
        return _shared_interrogator

_embedding_worker_lock = threading.Lock()
_embedding_worker_running = False
_embedding_update_pending = False
_force_recalculate_pending = False
_pending_embedding_job_ids: list[str] = []

def _execute_embedding_pass(force_recalculate=False, job_ids=None):
    if job_ids is None:
        job_ids = []
        
    if param_graph is None or getattr(param_graph, "G", None) is None:
        return

    try:
        for j_id in job_ids:
            if j_id in local_jobs:
                local_jobs[j_id]["status"] = "running"
                local_jobs[j_id]["progress"] = {
                    "value": 10,
                    "total": 100,
                    "description": "Initializing CLAP/CLIP encoders..."
                }

        interrogator = get_shared_interrogator()
        bank_path = Path(__file__).parent / "data" / "semantic_transitions_bank.pt"
        has_label_bank = bank_path.exists()

        group_keys = list(SIMILARITY_GROUPS.items())
        for g_idx, (group_type, embedding_type) in enumerate(group_keys):
            for j_id in job_ids:
                if j_id in local_jobs:
                    local_jobs[j_id]["progress"] = {
                        "value": int(20 + (g_idx / max(len(group_keys), 1)) * 60),
                        "total": 100,
                        "description": f"Processing {group_type} embeddings..."
                    }

            if group_type == "audio":
                encoder = get_shared_clap_encoder()
                resolver = resolve_audio_path
            elif group_type == "image":
                encoder = get_shared_clip_encoder()
                resolver = resolve_image_path
            else:
                print(f"Unknown similarity group type: {group_type}")
                continue

            # 1. Compute embeddings ONLY for nodes that need them
            with graph_lock:
                if param_graph is None or getattr(param_graph, "G", None) is None:
                    return
                nodes_to_process = []
                for node in param_graph.G.nodes():
                    el = param_graph.get_element(node)
                    if el and getattr(el, 'type', None) == group_type:
                        emb_copy = getattr(el, 'embeddings', {}).copy()
                        nodes_to_process.append((node, emb_copy))
                    
            for node, embeddings in nodes_to_process:
                if not force_recalculate and embedding_type in embeddings:
                    continue

                try:
                    file_path = resolver(node)
                    if not file_path:
                        continue
                        
                    embedding = encoder.get_embedding(str(file_path))
                    
                    with graph_lock:
                        if param_graph is None or not param_graph.G.has_node(node):
                            continue
                        current_data = param_graph.G.nodes[node]
                        current_embeddings = current_data.get('embeddings', {})
                        current_embeddings[embedding_type] = embedding.tolist()
                        param_graph.update_element(node, {'embeddings': current_embeddings})
                        
                    print(f"Updated {embedding_type} embedding for node {node}")
                except Exception as e:
                    print(f"Could not update {embedding_type} embedding for node {node}. Error: {e}")

            with graph_lock:
                if param_graph is None or getattr(param_graph, "G", None) is None:
                    return
                # 2. Fast similarity edge rebuild based on cached embeddings (only remove spring edges)
                edges_to_remove = [
                    (u, v) for u, v, d in param_graph.G.edges(data=True) 
                    if d.get('type') == 'spring' and d.get('group') == group_type
                ]
                param_graph.G.remove_edges_from(edges_to_remove)

                group_nodes = {}
                for node in param_graph.G.nodes():
                    el = param_graph.get_element(node)
                    if el and getattr(el, 'type', None) == group_type:
                        if embedding_type in getattr(el, 'embeddings', {}):
                            group_nodes[node] = el.embeddings[embedding_type]

            if len(group_nodes) <= 1:
                with graph_lock:
                    if param_graph is not None:
                        param_graph.save()
                continue

            node_ids = list(group_nodes.keys())
            all_latents = np.array(list(group_nodes.values()))
            
            # L2 Normalize all latents to project them onto the unit hypersphere
            norms = np.linalg.norm(all_latents, axis=1, keepdims=True)
            all_latents = all_latents / np.where(norms == 0, 1e-10, norms)
            
            n_nodes = len(node_ids)
            
            # Dynamically scale k based on graph size (logarithmic scaling)
            safe_n = max(n_nodes, 1)
            k_near = max(2, min(7, int(np.log10(safe_n) * 2.5)))
            k_far = max(1, min(4, int(np.log10(safe_n) * 1.5)))

            # Build the nearest neighbors model
            nn = NearestNeighbors(n_neighbors=min(n_nodes, k_near), metric='cosine', algorithm='brute')
            nn.fit(all_latents)

            # Find neighbors for each node
            distances, indices = nn.kneighbors(all_latents)
            
            # Calculate full distance matrix for distant neighbors
            full_distances = cosine_distances(all_latents)
            k_furthest = min(n_nodes - 1, k_far)

            with graph_lock:
                if param_graph is None or getattr(param_graph, "G", None) is None:
                    return
                for i, node_id in enumerate(node_ids):
                    near_indices = set(indices[i])
                    emb_A = all_latents[i]
                    
                    # 1. Add nearest neighbors (similar nodes)
                    for j, neighbor_idx in enumerate(indices[i]):
                        if i == neighbor_idx:
                            continue
                            
                        target_id = node_ids[neighbor_idx]
                        # Never overwrite an existing structural (non-spring) edge!
                        if param_graph.G.has_edge(node_id, target_id):
                            existing_edge = param_graph.G[node_id][target_id]
                            if existing_edge.get('type') != 'spring':
                                continue
                            
                        source_label = ""
                        if has_label_bank and group_type == "audio":
                            emb_B = all_latents[neighbor_idx]
                            diff_A_to_B = torch.tensor(emb_B - emb_A, dtype=torch.float32)
                            res_A = interrogator.interrogate(diff_A_to_B, k=1)
                            source_label = res_A[0][0] if res_A else ""
                            
                        param_graph.G.add_edge(
                            node_id, 
                            target_id, 
                            id=f"edge-{node_id}-near-{target_id}",
                            type='spring', 
                            spring_type='near',
                            weight=float(1 - distances[i][j]),
                            group=group_type,
                            source_label=source_label
                        )
                        
                    # 2. Add furthest neighbors (ghost edges for separation)
                    furthest_indices = np.argsort(full_distances[i])[-k_furthest:]
                    
                    for neighbor_idx in furthest_indices:
                        if i == neighbor_idx or neighbor_idx in near_indices:
                            continue  # Prevent overlap on small graphs
                        
                        target_id = node_ids[neighbor_idx]
                        # Never overwrite an existing structural (non-spring) edge!
                        if param_graph.G.has_edge(node_id, target_id):
                            existing_edge = param_graph.G[node_id][target_id]
                            if existing_edge.get('type') != 'spring':
                                continue
                            
                        source_label = ""
                        if has_label_bank and group_type == "audio":
                            emb_B = all_latents[neighbor_idx]
                            diff_A_to_B = torch.tensor(emb_B - emb_A, dtype=torch.float32)
                            res_A = interrogator.interrogate(diff_A_to_B, k=1)
                            source_label = res_A[0][0] if res_A else ""
                        
                        param_graph.G.add_edge(
                            node_id, 
                            target_id, 
                            id=f"edge-{node_id}-dist-{target_id}",
                            type='spring', 
                            spring_type='distant',
                            weight=float(1 - full_distances[i][neighbor_idx]),
                            group=group_type,
                            source_label=source_label
                        )

                param_graph.save()
        print("Embeddings updated and similarity edges created successfully")
        for j_id in job_ids:
            if j_id in local_jobs:
                local_jobs[j_id]["status"] = "completed"
                local_jobs[j_id]["progress"] = {
                    "value": 100,
                    "total": 100,
                    "description": "Embeddings updated successfully."
                }
                local_jobs[j_id]["result"] = {
                    "message": "Embeddings updated successfully",
                    "success": True
                }

    except Exception as e:
        print(f"Failed to update embeddings: {e}")
        traceback.print_exc()
        for j_id in job_ids:
            if j_id in local_jobs:
                local_jobs[j_id]["status"] = "failed"
                local_jobs[j_id]["progress"] = None
                local_jobs[j_id]["error"] = str(e)
                local_jobs[j_id]["traceback"] = job_traceback(e)


def _run_embedding_worker_loop():
    global _embedding_worker_running, _embedding_update_pending, _force_recalculate_pending
    try:
        while True:
            with _embedding_worker_lock:
                force = _force_recalculate_pending
                _force_recalculate_pending = False
                _embedding_update_pending = False
                current_job_ids = list(_pending_embedding_job_ids)
                _pending_embedding_job_ids.clear()

            _execute_embedding_pass(force_recalculate=force, job_ids=current_job_ids)

            with _embedding_worker_lock:
                if not _embedding_update_pending and not _force_recalculate_pending and not _pending_embedding_job_ids:
                    _embedding_worker_running = False
                    break
    except Exception as e:
        print(f"Error in embedding worker loop: {e}")
        traceback.print_exc()
        with _embedding_worker_lock:
            _embedding_worker_running = False


def trigger_embedding_update(force_recalculate=False, background=True, job_id=None):
    """
    Thread-safe debounced task to compute missing embeddings and recalculate similarity edges.
    Coalesces concurrent requests to prevent parallel duplicate model loading and calculations.
    """
    global _embedding_worker_running, _embedding_update_pending, _force_recalculate_pending
    if param_graph is None:
        return

    if background:
        with _embedding_worker_lock:
            if job_id:
                _pending_embedding_job_ids.append(job_id)
            if force_recalculate:
                _force_recalculate_pending = True

            if _embedding_worker_running:
                _embedding_update_pending = True
                return

            _embedding_worker_running = True
            thread = threading.Thread(target=_run_embedding_worker_loop, daemon=True)
            thread.start()
    else:
        # Synchronous execution
        job_ids = [job_id] if job_id else []
        _execute_embedding_pass(force_recalculate=force_recalculate, job_ids=job_ids)

@app.route("/update_embeddings", methods=["POST"])
def update_embeddings():
    """Update all embeddings and create similarity edges asynchronously."""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    data = request.get_json(silent=True) or {}
    force = data.get("force", False)

    job_id = f"update_embeddings_{uuid.uuid4().hex[:12]}"
    local_jobs[job_id] = {
        "status": "pending",
        "progress": {"value": 0, "total": 100, "description": "Starting embeddings update..."},
        "result": None,
        "error": None,
        "traceback": None,
        "name": "Update Embeddings"
    }

    trigger_embedding_update(force_recalculate=force, background=True, job_id=job_id)

    return jsonify({
        "success": True,
        "job_id": job_id,
        "message": "Embeddings update started"
    }), 202

@app.route("/update_labels", methods=["POST"])
def update_labels():
    """Update all batch and node labels in the graph."""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        trigger_labeling_update()
        return jsonify({
            "message": "Labels updated successfully.",
            "success": True
        }), 200
    except Exception as e:
        print(f"Failed to update labels: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/repair_edges", methods=["POST"])
def repair_edges():
    """Rebuild missing structural edges based on node context."""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        with graph_lock:
            edges_added = 0
            
            for node_id in list(param_graph.G.nodes()):
                element = param_graph.get_element(node_id)
                if not element:
                    continue
                edges_added += link_artifact_dependencies(element, param_graph)

            if edges_added > 0:
                param_graph.save()

        return jsonify({
            "message": f"Graph repaired: {edges_added} missing edges restored.",
            "edges_added": edges_added,
            "success": True
        })

    except Exception as e:
        print(f"Failed to repair edges: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# --------------------
#  Audio Operations
# --------------------

@app.route("/audio_data/<string:audio_id>", methods=["GET"])
def serve_audio_data(audio_id):
    """
    Loads an audio file, processes it, and returns the raw audio data.
    This ensures a consistent format (stereo WAV) for playback.
    """
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400
    
    try:
        audio_path = resolve_audio_path(audio_id)
        if not audio_path:
            return jsonify({"error": "Audio file not found"}), 404

        # Load audio using the robust loader (converts to stereo, resamples)
        audio_tensor = load_audio(device_accelerator, str(audio_path), APP_SAMPLE_RATE)
        
        # Save the tensor to an in-memory buffer
        buffer = save_audio_to_buffer(audio_tensor, APP_SAMPLE_RATE, format="wav")
        
        return send_file(buffer, mimetype="audio/wav")
        
    except Exception as e:
        print(f"Failed to serve audio data: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/audio_path/<string:audio_id>", methods=["GET"])
def get_audio_path(audio_id):
    """Get the absolute path of an audio file"""
    print(f"get_audio_path called with id: {audio_id}")
    if param_graph is None:
        print("get_audio_path: param_graph is None. No project loaded.")
        return jsonify({"error": "No project loaded"}), 400
    
    try:
        audio_path = resolve_audio_path(audio_id)
        print(f"Path resolved for graph: {audio_path}")

        if not audio_path:
            print(f"Audio file not found for id: {audio_id}")
            return jsonify({"error": "Audio file not found"}), 404
        
        print(f"Returning audio path: {audio_path}")
        return jsonify({"path": str(audio_path)})
        
    except Exception as e:
        print(f"Failed to get audio path: {e}")
        traceback.print_exc()
        return jsonify({"error": f"An unexpected error occurred in get_audio_path: {str(e)}"}), 500

@app.route("/audio/<string:audio_id>", methods=["GET"])
def serve_audio(audio_id):
    """Serve audio files"""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400
    
    try:
        audio_path = resolve_audio_path(audio_id)
        if not audio_path:
            return jsonify({"error": "Audio file not found"}), 404
        
        return send_file(str(audio_path))
        
    except Exception as e:
        print(f"Failed to serve audio: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/image_path/<string:image_id>", methods=["GET"])
def get_image_path(image_id):
    """Get the absolute path of an image file"""
    print(f"get_image_path called with id: {image_id}")
    if param_graph is None:
        print("get_image_path: param_graph is None. No project loaded.")
        return jsonify({"error": "No project loaded"}), 400
    
    try:
        image_path = resolve_image_path(image_id)
        print(f"Path resolved for graph: {image_path}")

        if not image_path:
            print(f"Image file not found for id: {image_id}")
            return jsonify({"error": "Image file not found"}), 404
        
        print(f"Returning image path: {image_path}")
        return jsonify({"path": str(image_path)})
        
    except Exception as e:
        print(f"Failed to get image path: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/text_content/<string:text_id>", methods=["GET"])
def get_text_content(text_id):
    """Get the contents of a text artifact's file, so the client doesn't have to read it from disk"""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        if not param_graph.G.has_node(text_id):
            return jsonify({"error": f"Node '{text_id}' not found."}), 404
        element = param_graph.get_element(text_id)
        if not isinstance(element, Text):
            return jsonify({"error": f"Node '{text_id}' is not a text."}), 400

        text_path = resolve_image_path(text_id)
        if not text_path:
            return jsonify({"error": f"The file for text '{text_id}' is missing."}), 404

        return jsonify({"text": Path(text_path).read_text(encoding="utf-8")})

    except Exception as e:
        print(f"Failed to read text content: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/image/<string:image_id>", methods=["GET"])
def serve_image(image_id):
    """Serve image files"""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400
    
    try:
        image_path = resolve_image_path(image_id)
        if not image_path:
            return jsonify({"error": "Image file not found"}), 404
        
        return send_file(str(image_path))
        
    except Exception as e:
        print(f"Failed to serve image: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

def simplify_dynamic_label(label: str | None) -> str:
    """
    Simplifies a dynamic label or alias into a clean, filesystem-safe filename stem
    with ultra-compact abbreviations for bending parameters (e.g. c1_f1.5_c3_f-0.5).
    E.g.:
      'seed: 1001' -> 'seed_1001'
      'seed: 1001\ncfg_scale: 7.0' -> 'seed_1001_cfg_scale_7.0'
      'cluster: 1 (conv1.conv)' -> 'c1'
      'cluster: 1 (convs.2.conv)\nfactor: 1.5 (convs.2.conv)\ncluster: 3 (convs.4.conv)\nfactor: -0.5 (convs.4.conv)' -> 'c1_f1.5_c3_f-0.5'
      'prompt: ambient pad...' -> 'prompt_ambient_pad'
      'strength: 0.8 (layer4)' -> 's0.8'
    """
    if not label or not isinstance(label, str):
        return ""

    import re
    # Remove ellipsis
    cleaned = label.replace("...", "")

    # Process line-by-line / item-by-item to apply ultra-compact abbreviations
    lines = [l.strip() for l in cleaned.splitlines() if l.strip()]
    processed_parts = []

    for line in lines:
        # Check for bending cluster: e.g. "cluster: 1 (convs.2.conv)" or "cluster: 1"
        m_cluster = re.match(r'^(?:cluster|c):\s*([^\s\(\)]+)', line, re.IGNORECASE)
        if m_cluster:
            processed_parts.append(f"c{m_cluster.group(1)}")
            continue

        # Check for bending factor: e.g. "factor: 1.5 (convs.2.conv)" or "factor: -0.5"
        m_factor = re.match(r'^(?:factor|f):\s*([^\s\(\)]+)', line, re.IGNORECASE)
        if m_factor:
            processed_parts.append(f"f{m_factor.group(1)}")
            continue

        # Check for bending strength: e.g. "strength: 0.8 (layer4)"
        m_strength = re.match(r'^(?:strength|s):\s*([^\s\(\)]+)', line, re.IGNORECASE)
        if m_strength:
            processed_parts.append(f"s{m_strength.group(1)}")
            continue

        # Check for bending bias: e.g. "bias: 0.2 (layer4)"
        m_bias = re.match(r'^(?:bias|b):\s*([^\s\(\)]+)', line, re.IGNORECASE)
        if m_bias:
            processed_parts.append(f"b{m_bias.group(1)}")
            continue

        # General key-value or text: strip parenthesized addresses/comments
        line_no_parens = re.sub(r'\s*\([^\)]*\)', '', line)
        line_clean = re.sub(r':\s*', '_', line_no_parens)
        line_clean = re.sub(r'[\r\n\t\s\(\)\[\]\{\}]+', '_', line_clean)
        line_clean = re.sub(r'[<>:"/\\|?*+=,;`~!@#$%^&]', '_', line_clean)
        line_clean = re.sub(r'_+', '_', line_clean)
        line_clean = line_clean.strip(' _.-')
        if line_clean:
            processed_parts.append(line_clean)

    if not processed_parts:
        # Fallback if no lines matched
        res = re.sub(r'\s*\([^\)]*\)', '', cleaned)
        res = re.sub(r'[\r\n\t\s\(\)\[\]\{\}]+', '_', res)
        res = re.sub(r'[<>:"/\\|?*+=,;`~!@#$%^&]', '_', res)
        res = re.sub(r'_+', '_', res)
        return res.strip(' _.-')

    result = "_".join(processed_parts)
    # Collapse multiple underscores or dots
    result = re.sub(r'_+', '_', result)
    result = re.sub(r'\.+', '.', result)
    result = result.strip(' _.-')
    # Limit maximum length for filename safety (up to 220 characters)
    if len(result) > 220:
        result = result[:220].rstrip(' _.-')
    return result

async def _export_audio_task(job_id: str, names: list[str], export_dir_str: str | None) -> None:
    try:
        local_jobs[job_id]["status"] = "running"
        local_jobs[job_id]["progress"] = {
            "value": 5,
            "total": 100,
            "description": "Preparing export directory..."
        }

        # Resolve all elements and expand groups if present
        elements_to_export: list[tuple[GraphElement, str | None]] = []
        with graph_lock:
            for name in names:
                element = None
                node_data = None
                if param_graph.G.has_node(name):
                    element = param_graph.get_element(name)
                    node_data = param_graph.G.nodes[name]
                else:
                    for node_id, data in param_graph.G.nodes(data=True):
                        if data.get('name') == name:
                            element = param_graph.get_element(node_id)
                            node_data = data
                            break

                if not element:
                    raise ValueError(f"Element '{name}' not found")

                # If element is a Group, expand to its members
                if node_data.get('type') == 'group' or hasattr(element, 'member_ids'):
                    update_group_labels(element.id)
                    member_ids = getattr(element, 'member_ids', []) or node_data.get('member_ids', [])
                    for m_id in member_ids:
                        if param_graph.G.has_node(m_id):
                            m_element = param_graph.get_element(m_id)
                            elements_to_export.append((m_element, element.id))
                else:
                    parent_id = node_data.get('parent')
                    if parent_id and param_graph.G.has_node(parent_id):
                        p_data = param_graph.G.nodes[parent_id]
                        if p_data.get('type') == 'group':
                            update_group_labels(parent_id)
                    elements_to_export.append((element, parent_id))

        if not elements_to_export:
            raise ValueError("No elements found to export")

        is_file_target = False
        if export_dir_str:
            export_path_obj = Path(export_dir_str)
            if len(elements_to_export) == 1 and export_path_obj.suffix:
                export_dir = export_path_obj.parent
                is_file_target = True
            else:
                export_dir = export_path_obj
        else:
            export_dir = Path(param_graph.root) / "export"

        export_dir.mkdir(parents=True, exist_ok=True)

        exported_paths = []
        used_filenames = set()
        total_items = len(elements_to_export)

        for idx, (element, parent_id) in enumerate(elements_to_export):
            local_jobs[job_id]["progress"] = {
                "value": int(10 + (idx / max(total_items, 1)) * 85),
                "total": 100,
                "description": f"Exporting file {idx + 1} of {total_items}: {element.name}"
            }

            audio_path = resolve_audio_path(element.id)
            if not audio_path or not audio_path.exists():
                raise ValueError(f"Audio file for element '{element.name}' not found")

            if is_file_target:
                dest_path = export_path_obj
            else:
                ext = audio_path.suffix if audio_path.suffix else ".wav"
                
                # Check for untruncated dynamic label (full_alias) or fallback alias on the node
                node_alias = None
                with graph_lock:
                    if param_graph.G.has_node(element.id):
                        node_alias = (
                            param_graph.G.nodes[element.id].get('full_alias')
                            or param_graph.G.nodes[element.id].get('alias')
                        )

                if not node_alias and hasattr(element, 'full_alias'):
                    node_alias = getattr(element, 'full_alias')
                if not node_alias and hasattr(element, 'alias'):
                    node_alias = getattr(element, 'alias')

                simplified_alias = simplify_dynamic_label(node_alias) if node_alias else ""

                if simplified_alias:
                    stem = simplified_alias
                else:
                    name_stem = element.name
                    if name_stem.endswith(ext):
                        name_stem = name_stem[:-len(ext)]
                    stem = simplify_dynamic_label(name_stem) or name_stem or element.id

                dest_filename = f"{stem}{ext}"
                counter = 1
                while dest_filename in used_filenames or (export_dir / dest_filename).exists():
                    dest_filename = f"{stem}_{counter}{ext}"
                    counter += 1

                used_filenames.add(dest_filename)
                dest_path = export_dir / dest_filename

            shutil.copy2(audio_path, dest_path)
            embed_provenance(element, dest_path)
            exported_paths.append(dest_path)

        export_path = exported_paths[0] if len(exported_paths) == 1 else export_dir

        local_jobs[job_id]["status"] = "completed"
        local_jobs[job_id]["progress"] = {
            "value": 100,
            "total": 100,
            "description": "Export completed."
        }
        local_jobs[job_id]["result"] = {
            "message": "Export completed",
            "export_path": str(export_path),
            "exported_files": [str(p) for p in exported_paths]
        }

    except Exception as e:
        print(f"Failed in async audio export: {e}")
        traceback.print_exc()
        local_jobs[job_id]["status"] = "failed"
        local_jobs[job_id]["progress"] = None
        local_jobs[job_id]["error"] = str(e)
        local_jobs[job_id]["traceback"] = job_traceback(e)


@app.route("/export", methods=["POST"])
async def export_audio():
    """Export audio files asynchronously as a local background job."""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        data = request.get_json() or {}
        names = data.get('names', [])
        export_dir_str = data.get('export_dir') or data.get('custom_path')

        if not names:
            return jsonify({"error": "names list is required"}), 400

        job_id = f"export_{uuid.uuid4().hex[:12]}"
        local_jobs[job_id] = {
            "status": "pending",
            "progress": {"value": 0, "total": 100, "description": "Starting export..."},
            "result": None,
            "error": None,
            "traceback": None,
            "name": "Export Audio"
        }

        threading.Thread(
            target=contextvars.copy_context().run,
            args=(lambda: asyncio.run(_export_audio_task(job_id, names, export_dir_str)),),
            daemon=True
        ).start()

        return jsonify({
            "success": True,
            "job_id": job_id,
            "message": "Export job started"
        }), 202

    except Exception as e:
        print(f"Failed to start export: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e), "traceback": job_traceback(e)}), 500

# --------------------
#  Element Updates
# --------------------

@app.route("/update_element", methods=["POST"])
def update_element():
    """Update element attributes"""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400
    
    try:
        data = request.get_json() or {}
        element_name = data.get('id') or data.get('name')
        attributes = data.get('attributes', {})
        
        if not element_name:
            return jsonify({"error": "id or name is required"}), 400
        
        with graph_lock:
            param_graph.update_element(element_name, attributes)
            param_graph.save()
        
        return jsonify({
            "message": "Element updated successfully",
            "success": True
        })
        
    except Exception as e:
        print(f"Failed to update element: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/save_node_positions", methods=["POST"])
def save_node_positions():
    """Save the spatial positions of nodes."""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400
    
    try:
        data = request.get_json()
        positions = data.get('positions', {})
        
        if not positions:
            return jsonify({"error": "No positions provided"}), 400
        
        with graph_lock:
            for node_id, pos in positions.items():
                param_graph.update_element(node_id, {"position": pos})
                
            param_graph.save()
        
        return jsonify({
            "message": "Node positions saved successfully",
            "success": True
        })
        
    except Exception as e:
        print(f"Failed to save node positions: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/element/<element_id>", methods=["DELETE"])
def remove_element(element_id):
    """Remove an element from the graph"""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    keep_children = request.args.get('keep_children', 'false').lower() == 'true'

    try:
        with graph_lock:
            if keep_children and param_graph.G.has_node(element_id):
                node_attrs = param_graph.G.nodes[element_id]
                
                # Find and unlink any nodes specifying this element as their parent
                children = [n for n, d in param_graph.G.nodes(data=True) if d.get('parent') == element_id]
                for child_id in children:
                    param_graph.update_element(child_id, {"parent": None, "alias": None})

                if node_attrs.get('type') == 'batch':
                    member_ids = node_attrs.get('member_ids', [])
                    for m_id in member_ids:
                        param_graph.update_element(m_id, {"parent": None, "alias": None})
                    
                    # CRITICAL: strip the batch of its members so remove_element doesn't cascade
                    param_graph.update_element(element_id, {"member_ids": []})
                    node_attrs['member_ids'] = []

            param_graph.remove_element(element_id)
            param_graph.save()

        return jsonify({
            "message": "Element removed successfully",
            "success": True
        })

    except Exception as e:
        print(f"Failed to remove element: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/elements", methods=["DELETE"])
def remove_elements():
    """Remove multiple elements from the graph"""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        data = request.get_json()
        element_ids = data.get('element_ids', [])
        keep_children = data.get('keep_children', False)

        with graph_lock:
            for element_id in element_ids:
                if keep_children and param_graph.G.has_node(element_id):
                    node_attrs = param_graph.G.nodes[element_id]
                    
                    # Find and unlink any nodes specifying this element as their parent
                    children = [n for n, d in param_graph.G.nodes(data=True) if d.get('parent') == element_id]
                    for child_id in children:
                        param_graph.update_element(child_id, {"parent": None, "alias": None})

                    if node_attrs.get('type') == 'group':
                        member_ids = node_attrs.get('member_ids', [])
                        for m_id in member_ids:
                            param_graph.update_element(m_id, {"parent": None, "alias": None})
                        
                        # CRITICAL: strip the group of its members so remove_element doesn't cascade
                        param_graph.update_element(element_id, {"member_ids": []})
                        node_attrs['member_ids'] = []

                param_graph.remove_element(element_id)
            param_graph.save()

        return jsonify({
            "message": f"Successfully removed {len(element_ids)} elements",
            "success": True
        })

    except Exception as e:
        print(f"Failed to remove elements: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# --------------------
#  Project Cleanup
# --------------------

@app.route("/cleanup", methods=["GET"])
def get_cleanup_preview():
    """Lists project files no graph element references, and the batches already in the trash."""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    try:
        with graph_lock:
            refs = cleanup.collect_references(param_graph)
            orphans = cleanup.find_unreferenced(param_graph.root, refs)
            trash = cleanup.list_trash(param_graph.root)
        return jsonify({
            "orphans": [{"path": o.path, "size": o.size} for o in orphans],
            "orphan_bytes": sum(o.size for o in orphans),
            "trash": trash,
            "unfinished_jobs": len(_unfinished_job_ids()),
            "success": True
        })
    except Exception as e:
        print(f"Failed to scan project files: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/cleanup/quarantine", methods=["POST"])
def quarantine_unreferenced():
    """
    Moves unreferenced files into the project's .trash folder. Only files in the given list (what
    the user previewed) that are still unreferenced now are moved.
    """
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    data = request.get_json() or {}
    requested = data.get("paths")
    if not isinstance(requested, list) or not requested:
        return jsonify({"error": "paths is required"}), 400

    # A running job may have written files the graph doesn't reference yet
    unfinished = _unfinished_job_ids()
    if unfinished:
        return jsonify({
            "error": f"{len(unfinished)} job(s) still running. Wait for them to finish before cleaning up."
        }), 409

    try:
        with graph_lock:
            refs = cleanup.collect_references(param_graph)
            requested_set = set(requested)
            orphans = [
                o for o in cleanup.find_unreferenced(param_graph.root, refs)
                if o.path in requested_set
            ]
            batch = cleanup.quarantine(param_graph.root, orphans) if orphans else None
        skipped = len(requested) - len(orphans)
        return jsonify({
            "message": f"Moved {len(orphans)} file(s) to the project trash.",
            "batch": batch,
            "skipped": skipped,
            "success": True
        })
    except Exception as e:
        print(f"Failed to move files to trash: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/cleanup/restore", methods=["POST"])
def restore_trash_batch():
    """Moves a trash batch's files back to their original locations."""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    batch_id = (request.get_json() or {}).get("batch_id")
    try:
        with graph_lock:
            result = cleanup.restore(param_graph.root, batch_id)
        return jsonify({**result, "success": True})
    except (ValueError, FileNotFoundError) as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        print(f"Failed to restore trash batch: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/cleanup/purge", methods=["POST"])
def purge_trash_batch():
    """Permanently deletes a trash batch."""
    if param_graph is None:
        return jsonify({"error": "No project loaded"}), 400

    batch_id = (request.get_json() or {}).get("batch_id")
    try:
        with graph_lock:
            result = cleanup.purge(param_graph.root, batch_id)
        return jsonify({**result, "success": True})
    except (ValueError, FileNotFoundError) as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        print(f"Failed to delete trash batch: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# --------------------
#  Error Handlers
# --------------------

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

# --------------------
#  Main
# --------------------

if __name__ == "__main__":
    # Started here rather than at import so test runs do not write to the backend log
    start_log_capture(data_cache_root / "logs", "backend")
    print(f"Starting StemmA2A backend on device: {device_accelerator}")
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )