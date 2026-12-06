"""Artifact helpers; no torch required."""
import hashlib, json, math, os, tempfile
from pathlib import Path

def fingerprint(config):
    return hashlib.sha256(json.dumps(config,sort_keys=True,allow_nan=False).encode()).hexdigest()

def validate_history(history, completed, best_epoch):
    if not 0 <= completed <= 60 or len(history)!=completed:
        raise ValueError("Checkpoint epoch count does not match its history.")
    if [x["epoch"] for x in history]!=list(range(1,completed+1)):
        raise ValueError("Checkpoint history is not contiguous.")
    if any(not math.isfinite(x["validation_loss"]) for x in history):
        raise ValueError("Checkpoint contains nonfinite validation losses.")
    expected=min(history,key=lambda x:(x["validation_loss"],x["epoch"]))["epoch"] if history else 0
    if best_epoch!=expected:raise ValueError(f"Best epoch must be {expected}, got {best_epoch}.")

def validate_resume(state, protocol):
    required={"schema","fingerprint","epoch","best_epoch","history","model","best_model",
              "optimizer","scheduler","scaler","rng_cpu","rng_cuda"}
    if not required<=set(state) or state["schema"]!=1 or state["fingerprint"]!=fingerprint(protocol):
        raise ValueError("Resume checkpoint protocol or schema mismatch.")
    if not 1<=state["epoch"]<=60:raise ValueError("No complete epoch in checkpoint.")
    validate_history(state["history"],state["epoch"],state["best_epoch"])
    return state["epoch"]+1

def atomic_write(path,writer):
    """Write to a new file, then replace only this run's named artifact."""
    path=Path(path);temp=None
    try:
        fd,name=tempfile.mkstemp(prefix="."+path.name+"_",dir=path.parent)
        temp=Path(name)
        with os.fdopen(fd,"wb") as f:
            writer(f);f.flush();os.fsync(f.fileno())
        os.replace(temp,path);temp=None
    finally:
        if temp is not None:temp.unlink(missing_ok=True)

def json_write(path,obj):
    atomic_write(path,lambda f:f.write((json.dumps(obj,indent=2,allow_nan=False)+"\n").encode()))
