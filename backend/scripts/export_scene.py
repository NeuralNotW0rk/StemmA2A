"""Export part of a StemmA2A project as a scene for the docs site's interactive examples.

Usage (from backend/):
    .\\.venv\\Scripts\\python.exe scripts\\export_scene.py <project_dir> --list
    .\\.venv\\Scripts\\python.exe scripts\\export_scene.py <project_dir> <out_dir>
        [--include REF[,REF...]] [--with-ancestors]
        [--name NAME] [--description TEXT] [--drop-types local_path,directory]
        [--max-seconds 20] [--quality 0.4]

--list prints the project's elements (ID, type, name, alias, room) to choose from.

Writes <out_dir>/scene.json (graph data in the shape the frontend's getGraphData
returns) and <out_dir>/audio/*.mp3 (each selected audio element's clip, transcoded
to MP3). It reads the project and never writes to it, and needs no GPU.

Selection: without --include, the whole project is exported. Each REF is an element
ID or an exact name or alias. Compounds bring their contents: a group or batch its
members, an individual its exemplars, and a room everything shown inside it (the room
itself is left out, so its contents become the scene's main view). --with-ancestors
adds every upstream element (models, parents, earlier generations) for lineage
examples; those come without their own compound's other members. Links to anything
not in the scene (edges, parent, room, member_ids) are cut.

Scenes are published on a public site, so file paths are reduced to their file
names, and the export fails if anything that looks like an absolute path is left.
Elements that point at folders outside the project (local_path, directory) carry
their folder names; drop them with --drop-types when those names are private.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path, PureWindowsPath
from typing import Any

import networkx as nx
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from param_graph.graph import ParameterGraph  # noqa: E402
from param_graph.rooms import enclosing_rooms, is_room  # noqa: E402

SCENE_VERSION = 1
PATH_KEYS = {"path", "checkpoint_path", "file_path", "root", "project_path"}
# Drive letters, UNC shares, and home directories on macOS and Linux
ABSOLUTE_PATH = re.compile(r"[A-Za-z]:[\\/]|\\\\[^\\]+\\|/Users/|/home/")


def scrub_paths(value: Any) -> Any:
    """Replaces every path-valued field with its file name, recursively."""
    if isinstance(value, dict):
        return {
            key: PureWindowsPath(item).name if key in PATH_KEYS and isinstance(item, str) else scrub_paths(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [scrub_paths(item) for item in value]
    return value


def find_absolute_paths(value: Any, where: str = "") -> list[str]:
    if isinstance(value, dict):
        return [hit for key, item in value.items() for hit in find_absolute_paths(item, f"{where}.{key}")]
    if isinstance(value, list):
        return [hit for i, item in enumerate(value) for hit in find_absolute_paths(item, f"{where}[{i}]")]
    if isinstance(value, str) and ABSOLUTE_PATH.search(value):
        return [f"{where}: {value[:120]}"]
    return []


def resolve_clip(graph: ParameterGraph, audio_id: str) -> Path:
    """Finds an audio element's file the way the backend's resolve_audio_path does."""
    path_str = graph.get_path_from_id(audio_id, relative=False)
    if path_str and Path(path_str).exists():
        return Path(path_str)
    cached = sorted((graph.root / "cache").glob(f"{audio_id}.*"))
    if cached:
        return cached[0]
    raise FileNotFoundError(f"No audio file found for element {audio_id} (recorded path: {path_str})")


# --- Selection ---


def resolve_ref(G: nx.DiGraph, ref: str) -> str:
    """An element ID, or the one element whose name or alias is exactly `ref`."""
    if G.has_node(ref):
        return ref
    matches = [n for n, d in G.nodes(data=True) if ref in (d.get("name"), d.get("alias"))]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(f'No element has the ID, name or alias "{ref}" (see --list)')
    raise ValueError(f'"{ref}" names {len(matches)} elements; use one of their IDs: {", ".join(sorted(matches))}')


def with_contents(G: nx.DiGraph, ids: set[str]) -> set[str]:
    """Adds compound children, collection members and room contents until nothing new is added."""
    children: dict[str, set[str]] = defaultdict(set)
    for node, data in G.nodes(data=True):
        parent = data.get("parent")
        if parent:
            children[parent].add(node)
        for member in data.get("member_ids") or []:
            if G.has_node(member):
                children[node].add(member)
        for room in enclosing_rooms(G, node):
            children[room].add(node)

    selected = set(ids)
    frontier = list(ids)
    while frontier:
        for child in children[frontier.pop()] - selected:
            selected.add(child)
            frontier.append(child)
    return selected


def select(G: nx.DiGraph, refs: list[str], with_ancestors: bool) -> tuple[set[str], set[str]]:
    """
    The IDs to export, and the selected rooms whose contents become the scene's main view.
    No refs means the whole project.
    """
    if not refs:
        return set(G.nodes), set()
    roots = {resolve_ref(G, ref) for ref in refs}
    flattened_rooms = {r for r in roots if is_room(G, r)}
    selected = with_contents(G, roots)
    if with_ancestors:
        # Only lineage counts as upstream: spring edges link similar clips for layout, and
        # phenotype sharing links individuals, so neither makes one element another's source
        lineage = nx.subgraph_view(
            G, filter_edge=lambda u, v: ParameterGraph.is_implied_exemplar_input(G.edges[u, v])
        )
        for node in list(selected):
            selected |= nx.ancestors(lineage, node)
    return selected - flattened_rooms, flattened_rooms


def cut_links(data: dict[str, Any], kept: set[str]) -> None:
    """Drops references to elements outside the scene, so it renders as a standalone graph."""
    if data.get("parent") and data["parent"] not in kept:
        del data["parent"]
    if data.get("room") and data["room"] not in kept:
        del data["room"]
    if isinstance(data.get("member_ids"), list):
        data["member_ids"] = [m for m in data["member_ids"] if m in kept]


# --- Commands ---


def list_elements(graph: ParameterGraph) -> None:
    G = graph.G
    rows = []
    for node, data in G.nodes(data=True):
        rooms = enclosing_rooms(G, node)
        room = G.nodes[rooms[0]].get("name", rooms[0]) if rooms else ""
        rows.append((room, data.get("type", ""), str(data.get("name", "")), str(data.get("alias") or ""), node))
    rows.sort()
    header = ("room", "type", "name", "alias", "id")
    widths = [min(max(len(r[i]) for r in [header, *rows]), 40) for i in range(4)]
    for row in [header, *rows]:
        print("  ".join(cell[:40].ljust(width) for cell, width in zip(row[:4], widths)) + "  " + row[4])
    print(f"\n{len(rows)} elements")


def export_scene(
    graph: ParameterGraph,
    out_dir: Path,
    name: str,
    description: str | None,
    refs: list[str],
    with_ancestors: bool,
    drop_types: set[str],
    max_seconds: float | None,
    quality: float,
) -> None:
    selected, flattened_rooms = select(graph.G, refs, with_ancestors)
    data = graph.to_json()

    nodes = [
        n for n in data["elements"]["nodes"]
        if n["data"]["id"] in selected and n["data"].get("type") not in drop_types
    ]
    if not nodes:
        raise ValueError("The selection is empty; nothing to export")
    kept = {n["data"]["id"] for n in nodes}
    edges = [e for e in data["elements"]["edges"] if e["data"]["source"] in kept and e["data"]["target"] in kept]
    for node in nodes:
        cut_links(node["data"], kept)

    elements = scrub_paths({"nodes": nodes, "edges": edges})
    leaks = find_absolute_paths(elements, "elements")
    if leaks:
        listing = "\n  ".join(leaks[:20])
        raise ValueError(
            f"Refusing to export: {len(leaks)} field(s) still hold absolute paths. "
            f"Add their keys to PATH_KEYS or drop their element types.\n  {listing}"
        )

    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    audio: dict[str, str] = {}
    for node in nodes:
        if node["data"].get("type") != "audio":
            continue
        audio_id = node["data"]["id"]
        clip, sample_rate = sf.read(resolve_clip(graph, audio_id), always_2d=True)
        if max_seconds is not None:
            clip = clip[: int(max_seconds * sample_rate)]
        clip_name = f"{audio_id.split('.')[0]}.mp3"
        sf.write(
            audio_dir / clip_name,
            clip,
            sample_rate,
            format="MP3",
            subtype="MPEG_LAYER_III",
            bitrate_mode="VARIABLE",
            # libsndfile's scale runs from 0 (best quality, largest) to 1 (smallest)
            compression_level=1.0 - quality,
        )
        audio[audio_id] = f"audio/{clip_name}"

    scene = {
        "version": SCENE_VERSION,
        "name": name,
        **({"description": description} if description else {}),
        "graph": {"elements": elements},
        "operations": [],
        "audio": audio,
    }
    (out_dir / "scene.json").write_text(json.dumps(scene, indent=1, default=str) + "\n", encoding="utf8", newline="\n")
    size = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
    flattened = f", flattened room(s): {', '.join(sorted(flattened_rooms))}" if flattened_rooms else ""
    print(
        f"Wrote {out_dir / 'scene.json'}: {len(nodes)} nodes, {len(edges)} edges, "
        f"{len(audio)} clips, {size / 2**20:.1f} MB{flattened}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project", type=Path)
    parser.add_argument("out_dir", type=Path, nargs="?")
    parser.add_argument("--list", action="store_true", help="print the project's elements and exit")
    parser.add_argument("--include", default="", help="comma-separated element IDs, names or aliases")
    parser.add_argument("--with-ancestors", action="store_true", help="also export everything upstream")
    parser.add_argument("--name", help="scene name (default: the project folder's name)")
    parser.add_argument("--description")
    parser.add_argument("--drop-types", default="", help="comma-separated element types to leave out")
    parser.add_argument("--max-seconds", type=float, help="trim each clip to this length (previews)")
    parser.add_argument("--quality", type=float, default=0.4, help="MP3 quality from 0 (smallest) to 1 (best)")
    args = parser.parse_args()
    if not 0.0 <= args.quality <= 1.0:
        parser.error("--quality must be between 0 and 1")
    if not args.list and args.out_dir is None:
        parser.error("out_dir is required unless --list is given")

    graph = ParameterGraph(args.project)
    if not graph.load():
        raise FileNotFoundError(f"{args.project} has no graph.json to export")

    if args.list:
        list_elements(graph)
        return

    def split(value: str) -> list[str]:
        return [part.strip() for part in value.split(",") if part.strip()]

    export_scene(
        graph,
        args.out_dir,
        args.name or args.project.name,
        args.description,
        split(args.include),
        args.with_ancestors,
        set(split(args.drop_types)),
        args.max_seconds,
        args.quality,
    )


if __name__ == "__main__":
    main()
