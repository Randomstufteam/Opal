"""Opal 3D engine: Microsoft TRELLIS.2-4B (MIT License) in 512 O-Voxel PBR mode.
Runs in tools/trellis2/.venv with lazy stage-by-stage GPU execution and Apache 2.0 rembg u2net
background removal so peak VRAM stays inside 8 GB. Exports UV-textured .glb with PBR maps.
Localhost only, port 8096. Saves .glb and preview .png files in Documents\\Opal 3D."""
from opal.trellis2_engine import serve

PORT = 8096
QUALITY_MAP = {
    "fast": (40_000, 1024, 32_768),
    "standard": (80_000, 1024, 32_768),
    "high": (120_000, 2048, 32_768),
}

if __name__ == "__main__":
    serve(PORT, "Opal 3D", "opal", "512", QUALITY_MAP, "opal_3d")
