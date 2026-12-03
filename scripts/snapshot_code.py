"""Preserve exact source bytes corresponding to recorded run source hashes."""
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab3.common import source_manifest, write_json

manifest = source_manifest()
directory = ROOT / "results" / "source_snapshots" / manifest["combined_sha256"]
for relative in manifest["files"]:
    target = directory / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / relative, target)
write_json(directory / "manifest.json", manifest)
print(directory)
