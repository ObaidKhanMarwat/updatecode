"""Default: CPU input check only. The optional runner is limited to a separately approved pilot."""
import argparse, csv, hashlib, json, os, statistics, subprocess, sys, time
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent
TRAIN={"22","23","24","26","28",*(f"{i:02d}" for i in range(30,41))}
VAL={"21","25","27","29"}
CAP=30
WARMUP=5
BUDGET=900
APPROVAL="APPROVED_UPEN_BASELINE_PILOT_30"
MODEL=dict(in_channels=3,features=[64,128,256,512],num_dim=256,dropout_p=0.2,
           dilation=2,se_reduction=16,expand_type=1,function="arctan")
STACK={"torch":"2.11.0+cu130","mamba-ssm":"2.3.2.post1+cu.13.0.torch.2.11",
       "causal-conv1d":"1.6.2.post1+cu.13.0.torch.2.11"}

def digest(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def put(path,data):
    with path.open("x") as f:json.dump(data,f,indent=2);f.write("\n")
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

def fit_pilot(src,out,extensions):
    # Reached only in the explicitly authorized worker; imports are not used by the CPU check.
    import numpy as np
    import torch
    import torch.nn.functional as F
    from importlib.metadata import version
    import causal_conv1d, mamba_ssm
    from upen_compat.UPEN_net_model import UPEN_mamba
    for pkg,v in STACK.items():
        if version(pkg)!=v:raise RuntimeError(f"Unexpected {pkg}: {version(pkg)}")
    if not all(Path(m.__file__).resolve().is_relative_to(extensions) for m in (causal_conv1d,mamba_ssm)):
        raise RuntimeError("Extensions did not load from the isolated directory.")
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected exactly one visible Tesla T4.")
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    def load(kind):
        arr=[]
        for i in sorted(TRAIN):
            with np.load(src/"train"/kind/f"{i}.npz",allow_pickle=False) as z:arr.append(z["arr_0"])
        return np.concatenate(arr)
    images,masks=load("images"),load("labels")
    order=rng.permutation(len(images))[:CAP*8].reshape(CAP,8)
    model=UPEN_mamba(**MODEL).cuda().train()
    if sum(p.numel() for p in model.parameters())!=21651030:
        raise RuntimeError("Model parameter count differs from verified configuration.")
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-5)
    scaler=torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats()
    put(out/"config.json",dict(model=MODEL,seed=42,gpu=torch.cuda.get_device_name(0),
        torch_cuda=torch.version.cuda,stack=STACK,input_index_sha256=digest(src/"patch_index.csv"),
        source=json.loads((ROOT/"provenance/source.json").read_text()),
        steps_limit=CAP,seconds_limit=BUDGET,warmup=WARMUP,batch_size=8,
        augmentation="aligned random quarter-turn and horizontal flip",split="train-only",
        precision="FP16 autocast, FP32 Dice, GradScaler",lr=1e-4,weight_decay=1e-5,
        no_baseline_checkpoint=True,no_validation_or_test_scoring=True))
    start=time.monotonic()
    times=[]
    completed=0
    sampled_free=[]
    reason="batch_cap"
    fail=None
    def memory_gate():
        free,_=torch.cuda.mem_get_info()
        peak=torch.cuda.max_memory_reserved()
        sampled_free.append(free)
        if peak>12*2**30 or free<2*2**30:
            raise RuntimeError(f"Memory safeguard reached: reserved={peak/2**30:.2f} GiB, free={free/2**30:.2f} GiB")
        return int(free/2**20),round(peak/2**20,1)
    try:
        with (out/"batch_log.csv").open("x",newline="") as f:
            log=csv.writer(f);log.writerow(["step","warmup","loss","seconds","free_mib","peak_alloc_mib","peak_reserved_mib","scaler"])
            for n,ix in enumerate(order,1):
                if time.monotonic()-start>=BUDGET:
                    reason="time_cap";break
                step_start=time.perf_counter()
                memory_gate()
                xs,ys=[],[]
                for ix0 in ix:
                    k=int(rng.integers(4))
                    a,b=np.rot90(images[ix0],k),np.rot90(masks[ix0],k)
                    if rng.integers(2):a,b=a[:,::-1],b[:,::-1]
                    xs.append(a);ys.append(b)
                x=torch.from_numpy(np.stack(xs)).permute(0,3,1,2).cuda().float()/255
                y=torch.from_numpy(np.stack(ys)).unsqueeze(1).cuda().float()/255
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.float16):
                    out_maps=model(x)
                if [tuple(z.shape) for z in out_maps]!=[(8,1,192,192),(8,1,96,96),(8,1,48,48)]:
                    raise RuntimeError("Unexpected output dimensions.")
                terms=[]
                for logits in out_maps:
                    z=logits.float()
                    t=y if z.shape==y.shape else F.interpolate(y,size=z.shape[-2:],mode="bilinear",align_corners=True)
                    p=z.sigmoid()
                    dice=(2*(p*t).sum()+1e-7)/(p.sum()+t.sum()+1e-7)
                    terms.append(F.binary_cross_entropy_with_logits(z,t)+1-dice)
                loss=terms[0]+.5*terms[1]+.25*terms[2]
                if not torch.isfinite(loss).item():raise FloatingPointError("Nonfinite loss; no optimizer step on this batch.")
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                grads=[p.grad for p in model.parameters() if p.grad is not None]
                if not grads or not torch.stack([torch.isfinite(g).all() for g in grads]).all().item():
                    raise FloatingPointError("Missing or nonfinite gradients; stopped before update.")
                memory_gate()
                prior=scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                torch.cuda.synchronize()
                completed+=1
                if scaler.get_scale()<prior:raise FloatingPointError("Scaler skipped an update; pilot stopped.")
                if not torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all().item():
                    raise FloatingPointError("Nonfinite weights after update.")
                free,reserved=memory_gate()
                elapsed=time.perf_counter()-step_start
                log.writerow([n,n<=WARMUP,loss.item(),round(elapsed,4),free,
                  round(torch.cuda.max_memory_allocated()/2**20,1),reserved,scaler.get_scale()])
                f.flush()
                if n>WARMUP:times.append(elapsed)
                print(f"Pilot {n}/{CAP}: loss={loss.item():.5f} seconds={elapsed:.3f} free_MiB={free}",flush=True)
    except Exception as e:
        reason="stopped_on_error"
        fail=f"{type(e).__name__}: {e}"
    finally:
        info=dict(completed_updates=completed,exit_reason=reason,error=fail,
            timed_batches=len(times),enough_for_estimate=fail is None and len(times)>=10,
            median_step_s=statistics.median(times) if times else None,
            p90_step_s=sorted(times)[max(0,(9*len(times)+9)//10-1)] if times else None,
            min_sampled_free_mib=min(sampled_free)/2**20 if sampled_free else None,
            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
            pilot_only=True,checkpoint_saved=False,official_test_images_used=0)
        put(out/"pilot_summary.json",info)
        print(json.dumps(info,indent=2),flush=True)
    if fail:raise RuntimeError(fail)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--extensions",type=Path)
    p.add_argument("--execute")
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args()
    src=a.inputs.resolve()
    if a.execute is not None and a.execute!=APPROVAL:
        p.error("Execution requires separate explicit approval; no model or optimizer was touched.")
    if a.execute is None:
        if a.worker:p.error("Worker cannot start without the explicit approval token.")
        check_inputs(src)
        print("DRY RUN ONLY | no torch imported | no model or optimizer steps")
        return
    if a.out is None or a.extensions is None or not a.extensions.is_dir():
        p.error("Approved GPU run needs a fresh output folder and the checked isolated extension directory.")
    out,ext=a.out.resolve(),a.extensions.resolve()
    if a.worker:
        if os.environ.get("CUDA_VISIBLE_DEVICES")!="0" or not out.is_dir():p.error("Use the bounded launcher.")
        check_inputs(src)
        fit_pilot(src,out,ext)
        return
    out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="0",PYTHONPATH=os.pathsep.join([str(ROOT),str(ext)]))
    child=[sys.executable,"-u",str(Path(__file__).resolve()),"--inputs",str(src),"--out",str(out),
           "--extensions",str(ext),"--execute",APPROVAL,"--worker"]
    try:
        run=subprocess.run(child,cwd=out,env=env,timeout=BUDGET)
        put(out/"launcher_status.json",dict(returncode=run.returncode,timed_out=False))
        if run.returncode:raise SystemExit(run.returncode)
    except subprocess.TimeoutExpired:
        put(out/"launcher_status.json",dict(timed_out=True,seconds=BUDGET,partial_log_may_exist=True))
        raise SystemExit("Stopped only this pilot subprocess at the time limit; check the partial log.")
if __name__=="__main__":main()
