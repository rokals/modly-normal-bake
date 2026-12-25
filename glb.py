"""Minimal GLB reading and writing: sizes without loading the mesh, and export with tangents (trimesh drops them)."""
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image


def summary(path: Path):
    """(triangle count, bounding box size) from the header alone, or None if this is not a simple GLB."""
    try:
        with open(path, "rb") as handle:
            magic, _, _, length, kind = struct.unpack("<4sIIII", handle.read(20))
            if magic != b"glTF" or kind != 0x4E4F534A:
                return None
            data = json.loads(handle.read(length))
        count, low, high = 0, np.full(3, np.inf), np.full(3, -np.inf)
        for mesh in data["meshes"]:
            for primitive in mesh["primitives"]:
                position = data["accessors"][primitive["attributes"]["POSITION"]]
                indices = primitive.get("indices")
                count += (position if indices is None else data["accessors"][indices])["count"] // 3
                low, high = np.minimum(low, position["min"]), np.maximum(high, position["max"])
        return count, high - low
    except (OSError, ValueError, KeyError, struct.error):
        return None


def png(image) -> bytes:
    buffer = io.BytesIO()
    (Image.fromarray(image) if isinstance(image, np.ndarray) else image).save(buffer, "PNG")
    return buffer.getvalue()


def write(path: Path, mesh: dict, base_color=None, metallic_roughness=None, factors=None):
    blob, views, accessors, images = bytearray(), [], [], []

    def add(data: bytes, target=None) -> int:
        while len(blob) % 4:
            blob.append(0)
        view = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        views.append({**view, "target": target} if target else view)
        blob.extend(data)
        return len(views) - 1

    def accessor(array, kind, component, target, bounds=False) -> int:
        entry = {"bufferView": add(array.tobytes(), target), "componentType": component, "count": len(array),
                 "type": kind}
        if bounds:
            entry |= {"min": array.min(0).tolist(), "max": array.max(0).tolist()}
        accessors.append(entry)
        return len(accessors) - 1

    def texture(image) -> dict:
        images.append({"bufferView": add(png(image)), "mimeType": "image/png"})
        return {"index": len(images) - 1}

    uv = mesh["uv"].astype(np.float32).copy()
    uv[:, 1] = 1 - uv[:, 1]
    attributes = {
        "POSITION": accessor(mesh["vertices"].astype("<f4"), "VEC3", 5126, 34962, True),
        "NORMAL": accessor(mesh["normals"].astype("<f4"), "VEC3", 5126, 34962),
        "TANGENT": accessor(mesh["tangents"].astype("<f4"), "VEC4", 5126, 34962),
        "TEXCOORD_0": accessor(uv.astype("<f4"), "VEC2", 5126, 34962)}
    indices = mesh["faces"].astype("<u4").reshape(-1, 1)
    accessors.append({"bufferView": add(indices.tobytes(), 34963), "componentType": 5125, "count": len(indices),
                      "type": "SCALAR"})
    index = len(accessors) - 1
    pbr = {"metallicFactor": 0.0, "roughnessFactor": 0.8, **(factors or {})}
    if base_color is not None:
        pbr["baseColorTexture"] = texture(base_color)
    if metallic_roughness is not None:
        pbr["metallicRoughnessTexture"] = texture(metallic_roughness)
    material = {"pbrMetallicRoughness": pbr, "normalTexture": texture(mesh["image"]), "doubleSided": True}
    while len(blob) % 4:
        blob.append(0)
    data = {"asset": {"version": "2.0", "generator": "modly-normal-bake"}, "scene": 0, "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": attributes, "indices": index, "material": 0}]}],
            "materials": [material], "textures": [{"source": i, "sampler": 0} for i in range(len(images))],
            "samplers": [{"magFilter": 9729, "minFilter": 9987}], "images": images, "accessors": accessors,
            "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    header = json.dumps(data, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<4sIIII", b"glTF", 2, 28 + len(header) + len(blob), len(header), 0x4E4F534A))
        handle.write(header)
        handle.write(struct.pack("<II", len(blob), 0x004E4942))
        handle.write(blob)
