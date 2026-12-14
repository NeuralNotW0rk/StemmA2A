"""
How a project's graph.json refers to files.

An Asset whose project_relative flag is set is a file the project owns. graph.json stores its path
relative to the project root as a POSIX path ("generate/white-fox.wav"), alongside the flag, so the
project folder can be moved, renamed or copied. Every other path (shared models, the user's own
sample folders, exports) is stored exactly as given, even when it lies inside the project folder:
where those files live is the user's business.

The flag is set by the code that places a file in the project, and stored with the asset, so reading
a graph never depends on how the project folder is laid out. Graphs saved before the flag existed
are the exception: their assets get the flag inferred once, on load, from where the file is (in one
of the MANAGED_DIRS), and keep it from then on.

In memory every path is absolute. Conversion happens only when graph.json is read or written, so
code working with a loaded graph never sees a relative path.
"""
import os
from collections import Counter
from pathlib import Path, PurePath
from typing import Callable, Iterable

# Project subdirectories the app writes into. Only used to infer the flag for assets saved before it existed.
MANAGED_DIRS = ("generate", "process", "cache")

FLAG = "project_relative"


def is_asset(value: object) -> bool:
    """Whether value is a serialized Asset ({path, uid, ...})."""
    return isinstance(value, dict) and "path" in value and "uid" in value


def managed_relative(path: str, root: Path) -> str | None:
    """path relative to root, as POSIX, if it lies in one of root's managed directories; else None."""
    try:
        # relative_to compares case-insensitively on Windows
        relative = Path(os.path.abspath(path)).relative_to(os.path.abspath(root))
    except ValueError:
        return None
    if len(relative.parts) < 2 or relative.parts[0].lower() not in MANAGED_DIRS:
        return None
    return relative.as_posix()


def relative_to_project(path: str, root: Path) -> str:
    """
    An absolute path of a project_relative asset as graph.json stores it: relative to root, as POSIX.
    Raises if it lies outside root, since the flag would then make it unloadable after a move.
    """
    if not PurePath(path).is_absolute():
        raise ValueError(f"Project file path '{path}' should be absolute in memory.")
    try:
        # relative_to compares case-insensitively on Windows
        relative = Path(os.path.abspath(path)).relative_to(os.path.abspath(root))
    except ValueError:
        raise ValueError(
            f"'{path}' is marked as a project file (project_relative) but lies outside the project '{root}'."
        ) from None
    return relative.as_posix()


def map_assets(value: object, fn: Callable[[dict], dict]) -> object:
    """
    value (node data, or any part of it) with fn applied to every serialized asset. Containers are
    copied only where something changed, so an unchanged value is returned as is.
    """
    if is_asset(value):
        return fn(value)
    if isinstance(value, dict):
        mapped = {key: map_assets(item, fn) for key, item in value.items()}
        return mapped if any(mapped[key] is not value[key] for key in value) else value
    if isinstance(value, list):
        mapped_list = [map_assets(item, fn) for item in value]
        return mapped_list if any(new is not old for new, old in zip(mapped_list, value)) else value
    return value


def to_stored(node_data: dict, root: Path) -> dict:
    """Node data as written to graph.json: the paths of project_relative assets made relative to root."""
    def store(asset: dict) -> dict:
        path = asset["path"]
        if not asset.get(FLAG) or not path:
            return asset
        return {**asset, "path": relative_to_project(path, root)}

    return map_assets(node_data, store)


def _managed_prefix(path: str) -> tuple[str, PurePath] | None:
    """
    (normalized folder holding the managed directory, path from the managed directory onward) for an
    absolute path that passes through a managed directory, using the last one along the path.
    """
    pure = PurePath(path)
    if not pure.is_absolute():
        return None
    parts = pure.parts
    for i in range(len(parts) - 2, 0, -1):
        if parts[i].lower() in MANAGED_DIRS:
            return os.path.normcase(str(PurePath(*parts[:i]))), PurePath(*parts[i:])
    return None


class PathLocalizer:
    """
    Turns paths as stored in a project's graph.json into absolute paths under root, the folder the
    project is in now, and says whether each belongs to the project.

    A stored project_relative flag is followed as is. Assets saved before the flag existed have it
    inferred from where the file is: relative paths in managed directories are the project's, and so
    are absolute paths into its managed directories. Those absolute paths may point into the folder
    the project was saved in; if it has moved or been copied since, they are rebased onto root. That
    folder is taken to be the one holding the most managed-directory paths among such assets, so
    paths into other projects stay as they are.

    Built from the graph's node data, so code reading graph.json directly (migrations, scripts)
    resolves paths exactly as ParameterGraph.load does.
    """

    def __init__(self, nodes: Iterable[object], root: Path) -> None:
        self.root = Path(os.path.abspath(root))
        legacy_paths: list[str] = []

        def collect(asset: dict) -> dict:
            if FLAG not in asset and isinstance(asset["path"], str) and asset["path"]:
                legacy_paths.append(asset["path"])
            return asset

        for data in nodes:
            map_assets(data, collect)
        prefixes = Counter(found[0] for found in map(_managed_prefix, legacy_paths) if found)
        saved_root = prefixes.most_common(1)[0][0] if prefixes else None
        self.saved_root = None if saved_root == os.path.normcase(str(self.root)) else saved_root
        # How many paths have been rebased from the folder the project was saved in
        self.rebased = 0

    def resolve(self, path: str, project_relative: bool | None = None) -> tuple[str, bool]:
        """
        (absolute path, whether it is the project's) for a stored path. project_relative is the
        asset's stored flag, or None for an asset (or plain path string) saved before the flag existed.
        """
        if not isinstance(path, str) or not path:
            return path, bool(project_relative)
        pure = PurePath(path)
        if project_relative is True:
            if pure.is_absolute():
                raise ValueError(
                    f"graph.json marks '{path}' as a project file (project_relative) but stores it as an "
                    "absolute path; project files are stored relative to the project folder."
                )
            return str(self.root / pure), True
        if project_relative is False:
            return path, False

        if not pure.is_absolute():
            # Only what was written relative; other relative strings (e.g. an engine's "REMOTE") are not paths here
            if pure.parts and pure.parts[0].lower() in MANAGED_DIRS:
                return str(self.root / pure), True
            return path, False
        found = _managed_prefix(path) if self.saved_root else None
        if found and found[0] == self.saved_root:
            self.rebased += 1
            return str(self.root / found[1]), True
        return path, managed_relative(path, self.root) is not None

    def __call__(self, path: str, project_relative: bool | None = None) -> str:
        """The absolute path for a stored path; see resolve."""
        return self.resolve(path, project_relative)[0]

    def asset(self, asset: dict) -> dict:
        """A stored asset as held in memory: its path absolute and its flag stated."""
        path, flag = self.resolve(asset["path"], asset.get(FLAG))
        if path == asset["path"] and asset.get(FLAG) is flag:
            return asset
        return {**asset, "path": path, FLAG: flag}


def localize_nodes(nodes: Iterable[dict], root: Path) -> int:
    """
    Turns the assets of freshly loaded node data (modified in place) into their in-memory form, as
    PathLocalizer describes. Returns the number of paths rebased from a folder the project moved from.
    """
    nodes = list(nodes)
    localize = PathLocalizer(nodes, root)
    for data in nodes:
        for key, item in list(data.items()):
            data[key] = map_assets(item, localize.asset)
    return localize.rebased
