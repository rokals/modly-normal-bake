"""Normal Bake: a Modly process node.

Protocol: one JSON line on stdin { input, params, workspaceDir }, JSON lines on stdout
{ type: progress | log | done | error }.

A Modly node receives a single mesh, so the dense one is looked up in the workspace: the most recent GLB with the same
proportions, many more triangles, and a surface that really matches once aligned.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

import glb
from bake import align, bake

MAX_CANDIDATES = 6
MAX_GAP = 0.01  # share of the model's size


def emit(message: dict):
    print(json.dumps(message), flush=True)


def log(text: str):
    emit({"type": "log", "message": text})


def progress(percent: float, label: str):
    emit({"type": "progress", "percent": round(percent), "label": label})


def load(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(path), force="mesh", process=False)
    if not len(mesh.faces):
        raise ValueError(f"{path.name} has no triangles.")
    return mesh


def candidates(source: Path, workspace: Path) -> list:
    """GLB files that could be the dense version of source, most recent first."""
    count, size = glb.summary(source) or (None, None)
    if count is None:
        raise ValueError("Normal Bake needs a GLB mesh.")
    shape, found = size / size.max(), []
    for path in {*source.parent.glob("*.glb"), *workspace.glob("*/*.glb"), *workspace.glob("*.glb")}:
        info = None if path.resolve() == source.resolve() else glb.summary(path)
        # Loose bits removed by the decimation change the box a little, hence the tolerance.
        if info and info[0] >= 2 * count and np.abs(info[1] / info[1].max() - shape).max() < 0.15:
            found.append((path.stat().st_mtime, path))
    return [path for _, path in sorted(found, reverse=True)[:MAX_CANDIDATES]]


def find_dense(source: Path, light: trimesh.Trimesh, workspace: Path):
    for path in candidates(source, workspace):
        dense = load(path)
        scale, move, gap = align(np.asarray(light.vertices), np.asarray(dense.vertices))
        if gap <= MAX_GAP:
            log(f"Dense mesh: {path.name}, {len(dense.faces)} triangles (gap {gap:.2%})")
            return dense, scale, move
        log(f"{path.name} is another model (gap {gap:.2%})")
    raise FileNotFoundError(
        "No dense version of this model was found in the workspace. Run Generate Mesh, Clean Decimate and Texture Mesh "
        "in the same workflow, and do not delete the first mesh.")


def main():
    try:
        data = json.loads(sys.stdin.readline())
        source = (data.get("input") or {}).get("filePath")
        if not source or not Path(source).is_file():
            raise FileNotFoundError(f"Connect a mesh to this node (file not found: {source})")
        source, params = Path(source), data.get("params") or {}
        workspace = Path(data.get("workspaceDir") or os.environ["WORKSPACE_DIR"])
        progress(3, "Loading mesh…")
        light = load(source)
        uv = getattr(light.visual, "uv", None)
        if uv is None or len(uv) != len(light.vertices):
            raise ValueError("This mesh has no UVs: place Normal Bake after Texture Mesh.")
        progress(8, "Looking for the dense mesh…")
        dense, scale, move = find_dense(source, light, workspace)
        result = bake(np.asarray(light.vertices) * scale + move, np.asarray(light.faces), np.asarray(uv),
                      np.asarray(dense.vertices), np.asarray(dense.faces), size=int(params.get("size", 2048)),
                      distance=float(params.get("distance", 2.0)) / 100, smooth=int(params.get("smooth", 2)),
                      strength=float(params.get("strength", 1.0)),
                      progress=lambda share: progress(20 + 72 * share, "Baking the relief…"))
        if result["missed"] > 0.1:
            log(f"{result['missed']:.0%} of the surface found no relief: try a larger Search Distance")
        result["vertices"] = (result["vertices"] - move) / scale  # back to the place and size of the input
        progress(94, "Saving…")
        material = getattr(light.visual, "material", None)
        factors = {name: float(value) for name, value in (
            ("metallicFactor", getattr(material, "metallicFactor", None)),
            ("roughnessFactor", getattr(material, "roughnessFactor", None))) if value is not None}
        folder = workspace / "Workflows"
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / f"normal-bake-{int(time.time() * 1000)}.glb"
        glb.write(output, result, getattr(material, "baseColorTexture", None),
                  getattr(material, "metallicRoughnessTexture", None), factors)
        progress(100, "Done")
        emit({"type": "done", "result": {"filePath": str(output)}})
    except MemoryError:
        emit({"type": "error", "message": "Not enough RAM: generate the mesh with Remesh Resolution 512."})
    except Exception as error:
        emit({"type": "error", "message": str(error)})


if __name__ == "__main__":
    main()
