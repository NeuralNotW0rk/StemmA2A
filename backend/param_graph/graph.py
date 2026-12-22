import os
import json
from pathlib import Path
from time import time, sleep

import networkx as nx

from utils.filesystem import check_dir
from utils.project_paths import localize_nodes, to_stored
from .const import *
from .elements.base_elements import GraphElement
from .registry import resolve_element
from .rooms import placement_room, release_members


def _overwrite_in_place(path: Path, data: bytes, attempts: int = 6) -> None:
    """
    Writes data over a file's contents, keeping the file itself, and flushes it to disk.

    Project files are never swapped in by rename: a sync client (e.g. Proton Drive) that sees a file
    renamed away and a new one appear under its name while it is still syncing treats the new one as a
    conflict and renames it ("graph (# Name clash ...).json"). An in-place write is an ordinary edit.
    Retries while the sync client briefly holds the file without write sharing.
    """
    for attempt in range(attempts):
        try:
            with open(path, 'wb') as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            sleep(0.05 * 2 ** attempt)

DEFAULT_SR = 48000


def _safe_json_default(obj):
    """
    Fallback serializer for custom or non-standard objects in graph nodes.
    Converts NumPy types, Path objects, Sets, and PyTorch tensors safely.
    """
    if isinstance(obj, Path):
        return str(obj)
    
    if isinstance(obj, (set, frozenset)):
        return list(obj)
    
    try:
        import numpy as np
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
    except ImportError:
        pass
    
    try:
        import torch
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
        if isinstance(obj, torch.dtype):
            return str(obj)
    except ImportError:
        pass
    
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return obj.to_dict()
    
    if hasattr(obj, "__dict__"):
        return obj.__dict__
        
    return str(obj)


class ParameterGraph:
    def __init__(self, data_path, backend=None) -> None:
        self.root = Path(data_path)
        self.backend = backend
        self.G = nx.DiGraph()
        self.project_name = None
        # Where the project was broken out from, if it was ({project_name, project_path, element_ids, created})
        self.origin = None
        # Embeddings as of the last sidecar read/write, used to skip unchanged rewrites
        self._saved_embeddings = None
        # False once load() has found graph.json missing, empty or unreadable and used the backup instead
        self._graph_file_intact = True

    # IO functions
    def load(self) -> bool:
        check_dir(self.root)

        data_path = self.root / DICT_FILE
        bak_path = self.root / f"{DICT_FILE}.bak"

        target_path = None

        if os.path.exists(data_path) and os.path.getsize(data_path) > 0:
            target_path = data_path
        elif os.path.exists(bak_path) and os.path.getsize(bak_path) > 0:
            print(f"[ParameterGraph] Warning: '{data_path}' is missing or empty. Recovering from backup '{bak_path}'.")
            target_path = bak_path

        if not target_path:
            return False
        self._graph_file_intact = target_path == data_path

        try:
            with open(target_path, 'r', encoding='utf-8') as df:
                data = json.load(df)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            # If main file is corrupted (e.g. a write cut short, possibly mid-character), try backup if available
            if target_path != bak_path and os.path.exists(bak_path) and os.path.getsize(bak_path) > 0:
                print(f"[ParameterGraph] Warning: '{data_path}' is corrupted ({e}). Falling back to backup '{bak_path}'.")
                self._graph_file_intact = False
                try:
                    with open(bak_path, 'r', encoding='utf-8') as df:
                        data = json.load(df)
                except Exception as bak_err:
                    raise ValueError(f"Corrupted project graph file at '{data_path}' and backup at '{bak_path}': {bak_err}") from e
            else:
                raise ValueError(f"Corrupted project graph file at '{target_path}': {e}") from e

        self.project_name = data.get('project_name', self.root.name)
        self.origin = data.get('origin')
        self.G = nx.cytoscape.cytoscape_graph(data.get('graph', {}))

        # graph.json stores the project's own files relative to its root; in memory paths are absolute
        rebased = localize_nodes((d for _, d in self.G.nodes(data=True)), self.root)
        if rebased:
            print(f"[ParameterGraph] Rebased {rebased} file paths onto the project's current folder '{self.root}'.")

        # Clean up legacy edge nodes that were added as nodes
        legacy_edge_nodes = [
            n for n, d in self.G.nodes(data=True) if d.get('type') == 'edge'
        ]
        if legacy_edge_nodes:
            self.G.remove_nodes_from(legacy_edge_nodes)

        # Clean up legacy edges between compound parent and direct child
        legacy_parent_child_edges = [
            (u, v) for u, v in self.G.edges()
            if self.G.has_node(u) and self.G.has_node(v) and self.G.nodes[v].get('parent') == u
        ]
        if legacy_parent_child_edges:
            self.G.remove_edges_from(legacy_parent_child_edges)

        # Clean up legacy input edges into generated exemplars (their inputs are implied by the individual)
        legacy_exemplar_input_edges = [
            (u, v) for u, v, d in self.G.edges(data=True)
            if self.is_generated_exemplar(v) and self.is_implied_exemplar_input(d)
        ]
        if legacy_exemplar_input_edges:
            self.G.remove_edges_from(legacy_exemplar_input_edges)

        # Ensure all model nodes have output_type populated
        for node, d in self.G.nodes(data=True):
            if d.get('type') == 'model':
                if 'output_type' not in d:
                    adapter = d.get('adapter')
                    if adapter == 'stable_audio_tools':
                        d['output_type'] = 'audio'
                    elif adapter == 'stylegan2':
                        d['output_type'] = 'image'

        self._load_embeddings()
        return True

    def _load_embeddings(self) -> None:
        """
        Merges node embeddings from the sidecar file back into the in-memory graph. Embeddings still
        stored inline in graph.json (legacy projects) are kept, and move to the sidecar on next save.
        """
        self._saved_embeddings = None
        sidecar_path = self.root / EMBEDDINGS_FILE
        if not sidecar_path.exists():
            return

        from safetensors.numpy import load_file
        try:
            tensors = load_file(str(sidecar_path))
        except Exception as e:
            print(f"[ParameterGraph] Warning: Could not read embeddings file '{sidecar_path}': {e}")
            return

        for key, arr in tensors.items():
            node_id, _, embedding_type = key.rpartition(EMBEDDING_KEY_SEPARATOR)
            if self.G.has_node(node_id):
                node_embeddings = self.G.nodes[node_id].get('embeddings')
                if not isinstance(node_embeddings, dict):
                    node_embeddings = self.G.nodes[node_id]['embeddings'] = {}
                node_embeddings[embedding_type] = arr.tolist()
        self._saved_embeddings = self._collect_embeddings()

    def _collect_embeddings(self) -> dict[str, dict]:
        """Returns a {node_id: {embedding_type: vector}} snapshot of all numeric node embeddings."""
        collected = {}
        for node, d in self.G.nodes(data=True):
            embeddings = d.get('embeddings')
            if isinstance(embeddings, dict) and embeddings:
                collected[node] = dict(embeddings)
        return collected

    def _save_embeddings(self, embeddings: dict[str, dict]) -> None:
        """Writes node embeddings to the sidecar file as float32 vectors, skipping the write if unchanged."""
        sidecar_path = self.root / EMBEDDINGS_FILE
        if embeddings == self._saved_embeddings or (not embeddings and not sidecar_path.exists()):
            self._saved_embeddings = embeddings
            return

        import numpy as np
        from safetensors.numpy import save

        tensors = {
            f"{node}{EMBEDDING_KEY_SEPARATOR}{embedding_type}": np.ascontiguousarray(vector, dtype=np.float32)
            for node, node_embeddings in embeddings.items()
            for embedding_type, vector in node_embeddings.items()
        }
        try:
            _overwrite_in_place(sidecar_path, save(tensors))
        except OSError as e:
            # Leave _saved_embeddings stale so the next save() retries; the graph itself still saves. A
            # sidecar cut short by a crash is reported by _load_embeddings and skipped
            print(f"[ParameterGraph] Warning: Failed to write embeddings {sidecar_path}: {e}")
            return
        self._saved_embeddings = embeddings

    def save(self):
        check_dir(self.root)
        data_path = self.root / DICT_FILE
        bak_path = self.root / f"{DICT_FILE}.bak"

        graph_data = nx.cytoscape.cytoscape_data(self.G, ident='id')
        # Embeddings live in a binary sidecar file; cytoscape_data copies each node's dict, so this
        # leaves the in-memory graph untouched
        for node in graph_data['elements']['nodes']:
            if 'embeddings' in node['data']:
                node['data']['embeddings'] = {}
            # Copies whatever it changes, so the in-memory graph keeps its absolute paths
            node['data'] = to_stored(node['data'], self.root)
        data = {
            'project_name': self.project_name or self.root.name,
            'graph': graph_data,
        }
        if self.origin:
            data['origin'] = self.origin

        # 1. Serialize in memory first, so a serialization error leaves the files on disk untouched
        json_bytes = json.dumps(data, separators=(',', ':'), default=_safe_json_default).encode('utf-8')

        self._save_embeddings(self._collect_embeddings())

        # 2. Copy the current file into the backup, then overwrite it in place (see _overwrite_in_place
        # for why nothing is renamed). If the process stops mid-write, graph.json fails to parse and
        # load() falls back to the backup. A graph.json that was itself found broken on load is not
        # copied, so it can't replace the good backup it was recovered from
        if self._graph_file_intact and data_path.exists() and data_path.stat().st_size > 0:
            _overwrite_in_place(bak_path, data_path.read_bytes())
        _overwrite_in_place(data_path, json_bytes)
        self._graph_file_intact = True

    def to_json(self):
        """Returns the graph in Cytoscape format for the frontend, without node embedding vectors."""
        graph_data = nx.cytoscape.cytoscape_data(self.G, ident='id')

        # cytoscape_data copies each node's dict, so this leaves the graph untouched
        for node in graph_data['elements']['nodes']:
            if 'embeddings' in node['data']:
                node['data']['embeddings'] = {}
        return graph_data
        
    def add_element(self, ele: GraphElement, allow_duplicates: bool = True) -> bool:
        """
        Adds an element node to the parameter graph.

        If allow_duplicates is False and a node with the same ID already exists in the graph,
        the node is NOT added or overwritten, and False is returned.

        Returns:
            bool: True if the element was added/updated in the graph, False if blocked as duplicate.
        """
        ele_attrs = ele.to_dict()
        ele_id = ele_attrs.get('id', None)
        if not allow_duplicates and ele_id and self.G.has_node(ele_id):
            return False

        room = placement_room.get()
        if room and self.G.has_node(room) and not self.G.has_node(ele_id):
            ele_attrs.setdefault('room', room)

        if ele_attrs.get('type') == 'model' and not ele_attrs.get('output_type'):
            adapter = ele_attrs.get('adapter')
            if adapter == 'stable_audio_tools':
                ele_attrs['output_type'] = 'audio'
            elif adapter == 'stylegan2':
                ele_attrs['output_type'] = 'image'
        self.G.add_node(ele_id, **ele_attrs)
        return True

    def link(self, source: GraphElement, target: GraphElement, **kwargs):
        edge_id = f"{source.id}->{target.id}"
        edge_attrs = {"type": source.type, "id": edge_id}
        edge_attrs.update(kwargs)
        self.G.add_edge(source.id, target.id, **edge_attrs)
        return {
            "source": source.id,
            "target": target.id,
            **edge_attrs
        }

    def is_generated_exemplar(self, node_id: str) -> bool:
        """
        True for an artifact generated from the individual that contains it. Its generation inputs
        (model, latents, gratings, ...) are implied through that individual, so it takes no input edges.
        Precursor audio wrapped into an individual does not qualify: the individual derives from it.
        """
        if not self.G.has_node(node_id):
            return False
        attrs = self.G.nodes[node_id]
        parent_id = attrs.get('parent')
        if not parent_id or not self.G.has_node(parent_id) or self.G.nodes[parent_id].get('type') != 'individual':
            return False
        context = attrs.get('context')
        individuals = context.get('individuals') if isinstance(context, dict) else None
        if not isinstance(individuals, list):
            return False
        return any((ind.get('id') if isinstance(ind, dict) else ind) == parent_id for ind in individuals)

    @staticmethod
    def is_implied_exemplar_input(edge_attrs: dict) -> bool:
        """Whether an edge into a generated exemplar is an input edge (as opposed to spring or phenotype sharing)."""
        return edge_attrs.get('type') != 'spring' and edge_attrs.get('relation') != 'shares_phenotype'

    def get_element(self, id: str) -> GraphElement:
        """
        Retrieves a node's attributes from the graph and reconstructs
        its corresponding dataclass object using the central registry.
        """
        if not self.G.has_node(id):
            raise ValueError(f"Node '{id}' not found in the graph.")

        attrs = self.G.nodes[id].copy()
        return resolve_element(attrs)

    def get_path_from_id(self, id: str, relative=False):
        if self.G.has_node(id):
            node_data = self.G.nodes[id]
            file_info = node_data.get('file')
            if not file_info:
                return None
            
            path_str = file_info.get('path')
            if path_str:
                path = Path(path_str)
                if not path.is_absolute():
                    path = self.root / path
                
                # Check if the path exists, if not, try adding a .wav extension
                # for backwards compatibility with old projects.
                if not path.exists():
                    path_with_ext = path.with_suffix(".wav")
                    if path_with_ext.exists():
                        path = path_with_ext

                if relative:
                    # This is tricky because the "relative" path needs to be
                    # relative to the VFS root, not the graph's root.
                    # For now, we assume the graph root IS the VFS root.
                    return str(path)
                
                return str(path.resolve())
        return None

    # Simple element attribute update
    def update_element(self, id: str, attrs: dict):
        if self.G.has_node(id):
            node_attrs = self.G.nodes[id]
            node_attrs.update(attrs)

    # Remove element (and children recursively)
    def remove_element(self, id: str):
        to_remove = {id}
        
        while True:
            added = False
            for node, data in self.G.nodes(data=True):
                if node not in to_remove and data.get('parent') in to_remove:
                    to_remove.add(node)
                    added = True
            if not added:
                break

        # Removing a room rejoins its members with the room's view rather than deleting them
        for node in list(to_remove):
            if self.G.nodes[node].get('type') == 'room':
                release_members(self.G, node)
        self.G.remove_nodes_from(to_remove)
