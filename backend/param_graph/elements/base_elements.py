from __future__ import annotations
from dataclasses import dataclass, asdict, field, fields, replace
from pathlib import Path
from time import time
from typing import Iterator, Tuple

from utils.uid import path_from_uid

@dataclass(frozen=True)
class Asset:
    """
    A data container for a path, a UID, and an extension.

    project_relative marks a file the project owns: graph.json stores its path relative to the
    project root, so the project folder can be moved, renamed or copied. In memory the path is
    always absolute. Code that places a file in the project sets it; every other path (shared
    models, the user's own folders, engine-side paths) is stored as given. See utils/project_paths.
    """
    path: str
    uid: str
    extension: str = ""
    size: int | None = None
    project_relative: bool = False

    def moved_to(self, path: str, *, project_relative: bool = False) -> Asset:
        """
        This asset at another path. Whether the new path belongs to the project is stated afresh
        rather than carried over, since it depends on the path.
        """
        return replace(self, path=path, project_relative=project_relative)

@dataclass(kw_only=True)
class GraphElement:
    id: str
    type: str
    created: int = field(default_factory=lambda: int(time()))

    def to_dict(self):
        return asdict(self)

    def to_wire_dict(self) -> dict:
        """
        to_dict for sending across the host/engine boundary. project_relative is left out: it only
        means something inside a project's graph.json, and an engine or host on older code would
        fail to rebuild an Asset that carries it.
        """
        data = self.to_dict()
        for field_name, _ in self._iter_assets():
            data[field_name].pop("project_relative", None)
        return data

    def _iter_assets(self) -> Iterator[Tuple[str, Asset]]:
        """
        Automatically discovers fields of type Asset and yields their
        name and value.
        """
        for f in fields(self):
            field_value = getattr(self, f.name)
            if isinstance(field_value, Asset):
                yield f.name, field_value

    def get_local_assets(self) -> dict[str, str]:
        """Returns a mapping of {uid: local_path} for all discovered assets."""
        assets = {}
        for _, asset_obj in self._iter_assets():
            if asset_obj.path:
                assets[asset_obj.uid] = asset_obj.path
        return assets

    def get_assets(self) -> list[Asset]:
        """Returns all discovered Asset objects."""
        return [asset_obj for _, asset_obj in self._iter_assets()]

    def get_uids(self) -> list[str]:
        """Automatically derived from all discovered assets."""
        return [asset_obj.uid for _, asset_obj in self._iter_assets()]
    
    def de_anchor(self) -> GraphElement:
        """
        Removes local path information from all discovered assets.
        Keeps UIDs intact.
        """
        updates = {}
        for field_name, asset_obj in self._iter_assets():
            new_asset_obj = asset_obj.moved_to("")
            updates[field_name] = new_asset_obj
        return replace(self, **updates)
    
    def anchor(self, root: Path, with_extension: bool = True) -> GraphElement:
        """
        Constructs local paths for all discovered assets based on their UID
        and a given root directory.
        """
        updates = {}
        for field_name, asset_obj in self._iter_assets():
            base_path = path_from_uid(asset_obj.uid)
            
            if with_extension and hasattr(asset_obj, 'extension') and asset_obj.extension:
                ext = asset_obj.extension if asset_obj.extension.startswith('.') else '.' + asset_obj.extension
                final_path = base_path.with_suffix(ext)
            else:
                final_path = base_path

            new_path = str(Path(root) / final_path)
            # Anchoring is for engine-side and temporary roots, never a project's own files
            new_asset_obj = asset_obj.moved_to(new_path)
            updates[field_name] = new_asset_obj
        return replace(self, **updates)
    
@dataclass(kw_only=True)
class Artifact(GraphElement):
    name: str
    context: dict
    type: str = 'artifact'

@dataclass(kw_only=True)
class Collection(GraphElement):
    member_ids: list[str] = field(default_factory=list)
    type: str = 'collection'


@dataclass(kw_only=True)
class Edge(GraphElement):
    source: str
    target: str
    action: str
    type: str = 'edge'
