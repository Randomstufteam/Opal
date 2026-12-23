"""Opal 3D Power engine: Microsoft TRELLIS.2-4B (MIT License) in 1024-cascade O-Voxel PBR mode.
Runs in tools/trellis2/.venv with lazy stage-by-stage GPU execution and Apache 2.0 rembg u2net
background removal so peak VRAM stays inside 8 GB. Exports high-detail 2K PBR-textured .glb files.
Localhost only, port 8097. Saves .glb and preview .png files in Documents\\Opal 3D."""
from opal.trellis2_engine import serve

PORT = 8097
QUALITY_MAP = {
    "fast": (50_000, 2048, 32_768),
    "standard": (100_000, 2048, 40_960),
    "high": (150_000, 2048, 49_152),
}

if __name__ == "__main__":
    serve(PORT, "Opal 3D Power", "power", "1024_cascade", QUALITY_MAP, "opal_3d_power")
