"""Frozen, CPU-only input checks copied from the audited pilot bundle."""
import csv, hashlib, json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent

TRAIN={"22","23","24","26","28",*(f"{i:02d}" for i in range(30,41))}

VAL={"21","25","27","29"}

MODEL=dict(in_channels=3,features=[64,128,256,512],num_dim=256,dropout_p=0.2,
           dilation=2,se_reduction=16,expand_type=1,function="arctan")

STACK={"torch":"2.11.0+cu130","mamba-ssm":"2.3.2.post1+cu.13.0.torch.2.11",
       "causal-conv1d":"1.6.2.post1+cu.13.0.torch.2.11"}

def digest(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def check_inputs(src):
    import numpy as np
    idx=src/"patch_index.csv"
    if digest(idx)!=digest(ROOT/"provenance/frozen_patch_index.csv"):
        raise ValueError("Input coordinates do not match frozen split.")
    with idx.open() as f:rows=list(csv.DictReader(f))
    counts=Counter((r["split"],r["image_id"]) for r in rows)
    if counts!=Counter({**{("train",i):75 for i in TRAIN},
                        **{("validation_patches",i):75 for i in VAL},
                        **{("validation_grid",i):30 for i in VAL}}):
        raise ValueError("Unexpected image IDs, patch counts, or role.")
    audit=json.loads((src/"baseline_input_audit.json").read_text())
    if audit["official_test_images_read"]!=0 or audit["model_run"]:
        raise ValueError("Invalid data-only audit.")
    for role,ids,n in [("train",TRAIN,75),("validation_patches",VAL,75),("validation_grid",VAL,30)]:
        for kind,shape in [("images",(n,192,192,3)),("labels",(n,192,192)),("fov",(n,192,192))]:
            folder=src/role/kind
            if {p.stem for p in folder.glob("*.npz")}!=ids:
                raise ValueError(f"Unexpected image files in {folder}.")
            for p in sorted(folder.glob("*.npz")):
                key=str(p.relative_to(src))
                if digest(p)!=audit["file_checksums"][key]:
                    raise ValueError(f"Input hash mismatch: {key}")
                with np.load(p,allow_pickle=False) as z:
                    x=z["arr_0"]
                    if x.dtype!=np.uint8 or x.shape!=shape:
                        raise ValueError(f"Wrong shape or dtype: {key}")
                    if kind!="images" and not np.all((x==0)|(x==255)):
                        raise ValueError(f"Nonbinary mask: {key}")
    # The CPU builder independently verified full-image coverage for every validation ID.
    print("INPUT CHECK PASS | 1200 training patches | 300 validation patches | 120 validation tiles | 0 official test images",flush=True)
