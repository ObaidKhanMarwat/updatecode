import base64,zlib,hashlib
from pathlib import Path
old=Path('../../UPEN_Local_Robustness_v1/UPEN_Local_Robustness_Kaggle_Cell.txt').read_text()
s=old.split('PAYLOADS={',1)[0].replace('DRIVE local contrast matched training pilot | No training','DRIVE matched hard-pair training pilot | 32 updates × 4 training arms').replace('upen_local_robustness_','upen_drive_hard_pair_').replace('Local robustness pilot folder','Hard-pair pilot folder')
# Use verified wheel restore for the current kernel instead of a stale session path.
i=s.index('extensions =')
s=s[:i]+"""offline = run / 'isolated_wheels'
subprocess.run([sys.executable,'-u',str(kit/'setup/restore_wheels.py'),'--out',str(offline)],
               check=True,timeout=360)
extensions = offline/'packages'
"""
names=['runner.py','pair_loss.py','fit_bank.json','source_bank.py','footprint.py','ridge_core.py','evaluate_gap.py',
       'photometry_core.py','photometry_reference.json','drive_gap_manifest.json','threshold_manifest.json','PROTOCOL.md']
raw={n:Path(n).read_bytes() for n in names}
s+='\nPAYLOADS = {\n'
for n,v in raw.items():
    b=base64.b64encode(zlib.compress(v,9)).decode()
    s+=f'{n!r}: (\n'+''.join(f'{b[i:i+110]!r}\n' for i in range(0,len(b),110))+'),\n'
s+='}\nSHA256 = '+repr({n:hashlib.sha256(b).hexdigest() for n,b in raw.items()})+'\n'
s+="""
for name, blob in PAYLOADS.items():
    data = zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(data).hexdigest() == SHA256[name]
    with (run/name).open('xb') as f:
        f.write(data)
env = dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',
           PYTHONPATH=os.pathsep.join((str(runner),str(extensions))))
cmd=[sys.executable,'-u',str(run/'runner.py'),'--archive',str(archive),
     '--checkpoint',str(best),'--extensions',str(extensions),'--out',str(run)]
subprocess.run(cmd,env=env,cwd=run,check=True,timeout=1200)
from zipfile import ZipFile,ZIP_DEFLATED
from IPython.display import FileLink,display
backup=run/'UPEN_DRIVE_Hard_Pair_Results.zip'
with ZipFile(backup,'x',ZIP_DEFLATED) as z:
    for name in [*PAYLOADS,'schedule.json','train_log.jsonl','drive_hard_pair_results.json']:
        z.write(run/name,name)
    for checkpoint in sorted(run.glob('*_032.pt')):
        z.write(checkpoint,checkpoint.name)
with ZipFile(backup) as z:
    assert z.testzip() is None
    assert len([n for n in z.namelist() if n.endswith('_032.pt')])==4
print('BACKUP READY | download the result ZIP')
display(FileLink(str(backup.relative_to(work))))
"""
compile(s,'Kaggle one cell','exec')
Path('UPEN_DRIVE_Hard_Pair_Kaggle_Cell.txt').write_text(s)
print('Kaggle launcher and 12 source files packaged')
