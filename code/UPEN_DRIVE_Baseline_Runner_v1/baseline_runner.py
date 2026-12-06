"""DRIVE baseline development runner. By default verifies inputs without importing torch."""
import argparse, csv, json, math, os, statistics, subprocess, sys, time
from pathlib import Path
from input_contract import ROOT, TRAIN, VAL, MODEL, STACK, check_inputs, digest
from checkpoint_contract import atomic_write, fingerprint, json_write, validate_history, validate_resume

EPOCHS=60
BATCH=8
SEED=42
APPROVAL="APPROVED_UPEN_FULL_BASELINE"

def protocol_for(src):
    source=json.loads((ROOT/"provenance/source.json").read_text())
    for file,sha in source["sha256"].items():
        if digest(ROOT/"upen_compat"/file)!=sha:raise ValueError(f"Model source mismatch: {file}")
    return dict(schema=1,source=source,model=MODEL,stack=STACK,
        input_index_sha256=digest(src/"patch_index.csv"),
        input_audit_sha256=digest(src/"baseline_input_audit.json"),
        archive_sha256="7101e19598e2b7aacdbd5e6e7575057b9154a4aaec043e0f4e28902bf4e2e209",
        epochs=EPOCHS,batch=BATCH,seed=SEED,train_ids=sorted(TRAIN),val_ids=sorted(VAL),
        val_batch_size=1,train_aug="aligned quarter-turn then optional horizontal flip",
        optimizer="AdamW",lr=1e-4,wd=1e-5,scheduler="ReduceLROnPlateau min factor .5 patience 2",
        precision="FP16 autocast, FP32 loss, GradScaler",loss_weights=[1,.5,.25],
        checkpoint_rule="lowest mean validation patch loss; earlier wins ties",
        official_test_images_used=0,method="baseline only, no proposed seam loss")

def gpu_worker(src,out,ext,resume,segment,protocol):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from importlib.metadata import version
    import causal_conv1d, mamba_ssm
    from upen_compat.UPEN_net_model import UPEN_mamba
    from metrics import counts, scores, stitch_uniform

    for pkg,expected in STACK.items():
        if version(pkg)!=expected:raise RuntimeError(f"Unexpected {pkg}: {version(pkg)}")
    if not all(Path(mod.__file__).resolve().is_relative_to(ext) for mod in (causal_conv1d,mamba_ssm)):
        raise RuntimeError("Extensions did not load from isolated folder.")
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected exactly one visible Tesla T4.")
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark=False
    model=UPEN_mamba(**MODEL).cuda()
    if sum(p.numel() for p in model.parameters())!=21651030:
        raise RuntimeError("Model parameter count did not match verified configuration.")
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-5)
    sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",factor=.5,patience=2)
    scaler=torch.amp.GradScaler("cuda")
    best_model=None
    best_epoch=0
    history=[]
    first=1
    state=None
    if resume is not None:
        state=torch.load(resume,map_location="cpu",weights_only=True)
        first=validate_resume(state,protocol)
        model.load_state_dict(state["model"],strict=True)
        opt.load_state_dict(state["optimizer"])
        sch.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state(state["rng_cuda"],device=0)
        history=list(state["history"])
        best_model,best_epoch=state["best_model"],state["best_epoch"]
    def load(role,kind,ids):
        parts=[]
        for i in sorted(ids):
            with np.load(src/role/kind/f"{i}.npz",allow_pickle=False) as z:parts.append(z["arr_0"])
        return np.concatenate(parts)
    xtrain=load("train","images",TRAIN);ytrain=load("train","labels",TRAIN)
    xval=load("validation_patches","images",VAL);yval=load("validation_patches","labels",VAL)
    def image(x):return torch.from_numpy(x).permute(0,3,1,2).cuda().float()/255
    def target(y):return torch.from_numpy(y).unsqueeze(1).cuda().float()/255
    def predict(x):
        with torch.autocast("cuda",dtype=torch.float16):return model(x)
    def loss_for(outputs,y):
        if [tuple(t.shape) for t in outputs]!=[(len(y),1,k,k) for k in (192,96,48)]:
            raise RuntimeError("Unexpected model output shapes.")
        losses=[]
        for logits,w in zip(outputs,(1,.5,.25)):
            z=logits.float()
            t=y if z.shape==y.shape else F.interpolate(y,size=z.shape[-2:],mode="bilinear",align_corners=True)
            p=z.sigmoid()
            dice=(2*(p*t).sum()+1e-7)/(p.sum()+t.sum()+1e-7)
            losses.append(w*(F.binary_cross_entropy_with_logits(z,t)+1-dice))
        return sum(losses)
    def mem_gate():
        free,_=torch.cuda.mem_get_info()
        if torch.cuda.max_memory_reserved()>12*2**30 or free<2*2**30:
            raise RuntimeError("GPU headroom safeguard reached. Preserve the last complete epoch.")
    def cpu_clone(state_dict):return {k:v.detach().cpu().clone() for k,v in state_dict.items()}
    def history_csv():
        import io
        s=io.StringIO()
        w=csv.DictWriter(s,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
        atomic_write(out/"history.csv",lambda f:f.write(s.getvalue().encode()))
    def best_file():
        atomic_write(out/"best.pt",lambda f:torch.save(
          dict(schema=1,fingerprint=fingerprint(protocol),epoch=best_epoch,model=best_model),f))
    json_write(out/"protocol.json",protocol)
    json_write(out/"environment.json",dict(gpu=torch.cuda.get_device_name(0),torch_cuda=torch.version.cuda,
        python=sys.version,first_epoch=first,epoch_cap=EPOCHS,requested_segment=segment))
    if state is not None:
        atomic_write(out/"latest.pt",lambda f:torch.save(state,f))
        best_file();history_csv()
        del state
    torch.cuda.reset_peak_memory_stats()
    last=min(EPOCHS,first+segment-1)
    for epoch in range(first,last+1):
        rng=np.random.default_rng(SEED+1000*epoch)
        model.train()
        start=time.monotonic()
        tr=[]
        for indices in rng.permutation(len(xtrain)).reshape(-1,BATCH):
            mem_gate()
            xs,ys=[],[]
            for i in indices:
                k=int(rng.integers(4))
                a,b=np.rot90(xtrain[i],k),np.rot90(ytrain[i],k)
                if rng.integers(2):a,b=a[:,::-1],b[:,::-1]
                xs.append(a);ys.append(b)
            opt.zero_grad(set_to_none=True)
            loss=loss_for(predict(image(np.stack(xs))),target(np.stack(ys)))
            if not torch.isfinite(loss).item():raise FloatingPointError("Nonfinite training loss.")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            grads=[p.grad for p in model.parameters() if p.grad is not None]
            if not grads or not torch.stack([torch.isfinite(g).all() for g in grads]).all().item():
                raise FloatingPointError("Missing or nonfinite gradients.")
            mem_gate()
            prior=scaler.get_scale()
            scaler.step(opt);scaler.update()
            if scaler.get_scale()<prior:raise FloatingPointError("Scaler skipped an update.")
            if not torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all().item():
                raise FloatingPointError("Nonfinite weights.")
            tr.append(loss.item())
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        train_seconds=time.monotonic()-start
        start=time.monotonic()
        model.eval()
        vals=[];pooled=np.zeros(3,dtype=np.int64)
        with torch.inference_mode():
            for i in range(len(xval)):
                outputs=predict(image(xval[i:i+1]))
                loss=loss_for(outputs,target(yval[i:i+1]))
                if not torch.isfinite(loss).item():raise FloatingPointError("Nonfinite validation loss.")
                vals.append(loss.item())
                pooled+=counts(outputs[0][0,0].float().sigmoid().cpu().numpy(),yval[i])
        vl=statistics.fmean(vals)
        patch_dice,_=scores(tuple(map(int,pooled)))
        validation_seconds=time.monotonic()-start
        old_lr=opt.param_groups[0]["lr"];sch.step(vl)
        improved=not history or vl<min(x["validation_loss"] for x in history)
        history.append(dict(epoch=epoch,train_loss=statistics.fmean(tr),validation_loss=vl,
            pooled_validation_patch_dice=patch_dice,train_seconds=round(train_seconds,3),
            validation_seconds=round(validation_seconds,3),lr=old_lr,next_lr=opt.param_groups[0]["lr"]))
        if improved:best_epoch,best_model=epoch,cpu_clone(model.state_dict())
        validate_history(history,epoch,best_epoch)
        state=dict(schema=1,fingerprint=fingerprint(protocol),epoch=epoch,best_epoch=best_epoch,
            history=history,model=cpu_clone(model.state_dict()),best_model=best_model,
            optimizer=opt.state_dict(),scheduler=sch.state_dict(),scaler=scaler.state_dict(),
            rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state(device=0))
        atomic_write(out/"latest.pt",lambda f:torch.save(state,f))
        del state
        if improved:best_file()
        history_csv()
        print(json.dumps(dict(history[-1],best_epoch=best_epoch)),flush=True)
    # Plan: whole-image validation only after the final fixed epoch, with the best saved weights.
    if len(history)==EPOCHS:
        model.load_state_dict(best_model,strict=True)
        model.eval()
        with (src/"patch_index.csv").open() as f:
            grid=[r for r in csv.DictReader(f) if r["split"]=="validation_grid"]
        result=[]
        with torch.inference_mode():
            for i in sorted(VAL):
                folder=src/"validation_grid"
                with np.load(folder/"images"/f"{i}.npz",allow_pickle=False) as z:tiles=z["arr_0"]
                with np.load(folder/f"{i}_full_reference.npz",allow_pickle=False) as z:
                    vessel,fov=z["vessel"],z["fov"]
                rows=sorted([r for r in grid if r["image_id"]==i],key=lambda r:int(r["patch_index"]))
                assert [int(r["patch_index"]) for r in rows]==list(range(len(tiles)))
                coords=[(int(r["top"]),int(r["left"])) for r in rows]
                probs=np.stack([predict(image(tile[None]))[0][0,0].float().sigmoid().cpu().numpy() for tile in tiles])
                if vessel.shape!=fov.shape or not set(np.unique(fov))<={0,255} or not set(np.unique(vessel))<={0,255}:
                    raise ValueError("Invalid original reference masks.")
                prob=stitch_uniform(probs,coords,vessel.shape)
                tp,fp,fn=counts(prob,vessel,fov)
                d,iou=scores((tp,fp,fn))
                result.append(dict(image_id=i,dice=d,foreground_iou=iou,tp=tp,fp=fp,fn=fn))
        valid=[r for r in result if r["dice"] is not None]
        json_write(out/"whole_image_validation.json",dict(
            best_epoch=best_epoch,dev_validation_only=True,blending="uniform probability averaging",
            threshold="strictly greater than .5",field_of_view=True,images=result,
            undefined=len(result)-len(valid),
            mean_dice=statistics.fmean(r["dice"] for r in valid) if valid else None,
            mean_foreground_iou=statistics.fmean(r["foreground_iou"] for r in valid) if valid else None))
    json_write(out/"segment_summary.json",dict(completed_epochs=len(history),best_epoch=best_epoch,
        protocol_fingerprint=fingerprint(protocol),training_finished=len(history)==EPOCHS,
        official_test_images_used=0,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--extensions",type=Path)
    p.add_argument("--resume-file",type=Path)
    p.add_argument("--epochs-this-session",type=int,default=5)
    p.add_argument("--execute")
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.execute!=APPROVAL and (a.worker or a.execute is not None):
        p.error("Separate explicit approval required. Nothing was run.")
    src=a.inputs.resolve()
    if a.execute is None:
        check_inputs(src);protocol_for(src)
        print("FULL BASELINE DRY RUN PASS | no torch imported, no training")
        return
    if not (1<=a.epochs_this_session<=EPOCHS) or a.out is None or a.extensions is None or not a.extensions.is_dir():
        p.error("Approved execution requires 1–60 segment epochs, isolated extensions, and fresh output folder.")
    out,ext=a.out.resolve(),a.extensions.resolve()
    resume=a.resume_file.resolve() if a.resume_file else None
    if resume is not None and not resume.is_file():p.error("Resume file not found.")
    if a.worker:
        if os.environ.get("CUDA_VISIBLE_DEVICES")!="0" or not out.is_dir():p.error("Use the one-GPU launcher.")
        check_inputs(src)
        gpu_worker(src,out,ext,resume,a.epochs_this_session,protocol_for(src))
        return
    out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="0",PYTHONPATH=os.pathsep.join([str(ROOT),str(ext)]))
    child=[sys.executable,"-u",str(Path(__file__).resolve()),"--inputs",str(src),"--out",str(out),
           "--extensions",str(ext),"--epochs-this-session",str(a.epochs_this_session),
           "--execute",APPROVAL,"--worker"]
    if resume is not None:child+=["--resume-file",str(resume)]
    run=subprocess.run(child,cwd=out,env=env)
    json_write(out/"launcher_status.json",dict(returncode=run.returncode))
    if run.returncode:raise SystemExit(run.returncode)
if __name__=="__main__":main()
