# Normal Bake for Modly

A [Modly](https://github.com/lightningpixel/modly) process extension that bakes the relief of a dense AI mesh into a
normal map for the light, textured one: the details come back without adding a triangle. It runs on the CPU.

## Install

Modly > Models > *Install from GitHub*, with this repository's URL.

## Use

`Image -> Generate Mesh -> Clean Decimate -> Texture Mesh -> Normal Bake -> Add to Scene`

([Clean Decimate](https://github.com/rokals/modly-clean-decimate-extension) is a separate extension.)

There is no second wire to connect: the node finds the dense mesh in the workspace by its proportions, its triangle
count and its surface, then aligns it. Keep the mesh made by *Generate Mesh* until the bake is done.

| Setting | |
|---|---|
| Normal Map Size | 2048 suits a character. |
| Strength | 1 = the true relief. |
| Smoothing | Softens the small steps of the AI mesh. Raise it if flat areas look grainy. |
| Search Distance (%) | Raise it if parts of the relief are missing. |

## Unreal Engine

The GLB holds the normal map, the normals and the tangents. The map follows glTF (OpenGL, green up). If you extract the
PNG and import it alone, tick *Flip Green Channel* on the texture.

## Limits

A normal map changes the shading, not the outline. Where the light mesh lost a whole part, there is nothing to put the
relief on.

## Tests

`python -m pytest tests`

## License

GPL-3.0
