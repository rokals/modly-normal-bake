import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import glb  # noqa: E402
from bake import bake  # noqa: E402


def plane(n, height=lambda x, y: 0 * x):
    x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    index = np.arange(n * n).reshape(n, n)
    a, b, c, d = index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel(), index[:-1, 1:].ravel()
    points = np.column_stack([x.ravel(), y.ravel(), height(x, y).ravel()])
    return points, np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])]), points[:, :2].copy()


def test_slope_direction_and_mixed_faces():
    """A surface that climbs towards +X leans towards -X: red below the middle. Same for Y and green."""
    points, faces, uv = plane(2)
    for axis, channel in ((0, 0), (1, 1)):
        dense, dense_faces, _ = plane(60, lambda x, y: 0.1 * ((x, y)[axis] - 0.5))
        flip = np.random.default_rng(0).random(len(dense_faces)) < 0.5
        dense_faces[flip] = dense_faces[flip][:, ::-1]
        out = bake(points, faces, uv, dense, dense_faces, size=64, distance=0.1)
        middle = out["image"][20:44, 20:44].reshape(-1, 3) / 255 * 2 - 1
        expected = np.zeros(3)
        expected[channel], expected[2] = -0.1, 1
        assert np.abs(middle - expected / np.linalg.norm(expected)).max() < 0.02
        assert out["missed"] < 0.05


def run(workspace, source):
    request = {"input": {"filePath": str(source)}, "params": {"size": "256"}, "workspaceDir": str(workspace)}
    result = subprocess.run([sys.executable, str(ROOT / "processor.py")], input=json.dumps(request) + "\n",
                            capture_output=True, text=True, encoding="utf-8", timeout=300)
    return [json.loads(line) for line in result.stdout.splitlines()]


@pytest.fixture
def workspace(tmp_path):
    folder = tmp_path / "espace é" / "Workflows"
    folder.mkdir(parents=True)
    return folder.parent


def test_finds_the_dense_mesh_among_others(workspace):
    folder = workspace / "Workflows"
    dense = trimesh.creation.capsule(height=1.0, radius=0.4, count=[200, 200])
    dense.apply_scale(0.3)
    dense.apply_translation((3, 1, -2))
    dense.export(folder / "dense.glb")
    trimesh.creation.cylinder(radius=0.4, height=1.8, sections=4000).export(folder / "other.glb")
    points, faces, uv = plane(40)
    around, along = uv[:, 0] * 2 * np.pi, uv[:, 1] * np.pi
    light = np.column_stack([np.cos(around) * np.sin(along), np.sin(around) * np.sin(along), -np.cos(along)]) * 0.4
    light[:, 2] += np.sign(light[:, 2]) * 0.5
    mesh = trimesh.Trimesh(light, faces, process=False)
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGB", (8, 8), (200, 10, 10)))
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    source = folder / "light.glb"
    mesh.export(source)
    messages = run(workspace, source)
    assert messages[-1]["type"] == "done", messages[-1]
    assert any("dense.glb" in m.get("message", "") and "Dense mesh" in m["message"] for m in messages)
    output = Path(messages[-1]["result"]["filePath"])
    result = trimesh.load(output, force="mesh", process=False)
    assert np.abs(result.bounds - mesh.bounds).max() < 1e-4
    assert result.visual.material.normalTexture.size == (256, 256)
    assert result.visual.material.baseColorTexture is not None
    assert glb.summary(output)[0] == len(faces)


def test_clear_errors(workspace):
    source = workspace / "Workflows" / "box.glb"
    trimesh.creation.box().export(source)
    assert "after Texture Mesh" in run(workspace, source)[-1]["message"]
    assert "Connect a mesh" in run(workspace, workspace / "none.glb")[-1]["message"]
