"""CPU-only offline staging. Verifies packaged files and exact frozen patch coordinates."""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
RAW_SHA="7101e19598e2b7aacdbd5e6e7575057b9154a4aaec043e0f4e28902bf4e2e209"
def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",required=True,type=Path,help="New writable folder for regenerated inputs")
    args=a.parse_args()
    out=args.out.resolve()
    if out.exists():a.error("Output exists; choose a new folder. Nothing was overwritten.")
    manifest=json.loads((ROOT/"provenance/package_sha256.json").read_text())
    for name,digest in manifest.items():
        if sha(ROOT/name)!=digest:raise ValueError(f"Package checksum mismatch: {name}")
    if sha(ROOT/"drive_training_archive.bin")!=RAW_SHA:raise ValueError("Wrong DRIVE archive")
    subprocess.run([sys.executable,str(ROOT/"setup/build_baseline_inputs.py"),
        "--archive",str(ROOT/"drive_training_archive.bin"),
        "--inventory",str(ROOT/"provenance/DRIVE_inventory.json"),
        "--manifest",str(ROOT/"provenance/DRIVE_split_verified.csv"),"--out",str(out)],check=True)
    if sha(out/"patch_index.csv")!=sha(ROOT/"provenance/frozen_patch_index.csv"):
        raise ValueError("Patch index differs from the frozen coordinates; do not use these inputs.")
    print("CPU PREPARATION PASS | exact frozen patch index | no training")
if __name__=="__main__":main()
