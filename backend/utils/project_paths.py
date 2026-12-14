"""
How a project's graph.json refers to files.

Files in the project's managed directories (generate/, process/, cache/) are written by the app and
belong to the project, so they are stored relative to the project root as POSIX paths
("generate/white-fox.wav"). The project folder can then be moved, renamed or copied. Every other
path (shared models, the user's own sample folders, exports) is stored exactly as given, even when
it lies inside the project folder: where those files live is the user's business.

In memory every path is absolute. Conversion happens only when graph.json is read or written, so
code working with a loaded graph never sees a relative path.
"""
import os
from collections import Counter
from pathlib import Path, PurePath
from typing import Callable, Iterable

# Project subdirectories that hold generated or cached files
MANAGED_DIRS = ("generate", "process", "cache")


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


def map_asset_paths(value: object, fn: Callable[[str], str]) -> object:
    """
    value (node data, or any part of it) with fn applied to every non-empty asset path. Containers
    are copied only where something changed, so an unchanged value is returned as is.
    """
    if is_asset(value):
        path = value["path"]
        if not isinstance(path, str) or not path:
            return value
        new_path = fn(path)
        return value if new_path == path else {**value, "path": new_path}
    if isinstance(value, dict):
        mapped = {key: map_asset_paths(item, fn) for key, item in value.items()}
        return mapped if any(mapped[key] is not value[key] for key in value) else value
    if isinstance(value, list):
        mapped_list = [map_asset_paths(item, fn) for item in value]
        return mapped_list if any(new is not old for new, old in zip(mapped_list, value)) else value
    return value


def store_path(path: str, root: Path) -> str:
    """A path as written to graph.json: relative to root if it lies in a managed directory, else as given."""
    relative = managed_relative(path, root)
    return relative if relative is not None else path


def to_stored(node_data: dict, root: Path) -> dict:
    """Node data as written to graph.json: paths in managed directories made relative to root."""
    return map_asset_paths(node_data, lambda path: store_path(path, root))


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


def _collect_paths(value: object, out: list[str]) -> None:
    def collect(path: str) -> str:
        out.append(path)
        return path

    map_asset_paths(value, collect)


class PathLocalizer:
    """
    Turns paths as stored in a project's graph.json into absolute paths under root, the folder the
    project is in now. Relative paths in managed directories are resolved against root. Graphs saved
    before paths were stored relative hold absolute paths into the folder the project was saved in;
    if the project has moved or been copied since, those are rebased onto root as if they had been
    stored relative. That folder is taken to be the one holding the most managed-directory paths
    among the graph's assets, so paths into other projects stay as they are.

    Built from the graph's node data, so code reading graph.json directly (migrations, scripts)
    resolves paths exactly as ParameterGraph.load does.
    """

    def __init__(self, nodes: Iterable[object], root: Path) -> None:
        self.root = Path(os.path.abspath(root))
        absolute: list[str] = []
        for data in nodes:
            _collect_paths(data, absolute)
        prefixes = Counter(found[0] for found in map(_managed_prefix, absolute) if found)
        saved_root = prefixes.most_common(1)[0][0] if prefixes else None
        self.saved_root = None if saved_root == os.path.normcase(str(self.root)) else saved_root
        # How many paths __call__ has rebased from the folder the project was saved in
        self.rebased = 0

    def __call__(self, path: str) -> str:
        pure = PurePath(path)
        if not pure.is_absolute():
            # Only what to_stored writes; other relative strings (e.g. an engine's "REMOTE") are not paths here
            return str(self.root / pure) if pure.parts and pure.parts[0].lower() in MANAGED_DIRS else path
        found = _managed_prefix(path) if self.saved_root else None
        if found and found[0] == self.saved_root:
            self.rebased += 1
            return str(self.root / found[1])
        return path


def localize_nodes(nodes: Iterable[dict], root: Path) -> int:
    """
    Turns the asset paths of freshly loaded node data (modified in place) into absolute paths under
    root, as PathLocalizer describes. Returns the number of paths rebased.
    """
    nodes = list(nodes)
    localize = PathLocalizer(nodes, root)
    for data in nodes:
        for key, item in list(data.items()):
            data[key] = map_asset_paths(item, localize)
    return localize.rebased
