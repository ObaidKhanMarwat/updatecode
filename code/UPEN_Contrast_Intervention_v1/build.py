from pathlib import Path
import hashlib,zlib,base64
orig=Path('../UPEN_Source_Adapter_Design_v1/UPEN_DRIVE_Source_Bank_Kaggle_Cell.txt').read_text()
s=orig.split('PAYLOADS=',1)[0].replace('source prediction bank','controlled faint-vessel input check').replace('DRIVE source bank folder','Local contrast intervention folder').replace('upen_source_bank_','upen_path_training_')
s=s.replace('upen_path_training_', 'upen_contrast_intervention_')
s=s.replace("extensions = work / 'upen_baseline_epochs_1_5_2p3br6ii' / 'isolated_wheels' / 'packages'",
            "extensions = work / 'upen_path_training_rjcchc0h' / 'isolated_wheels' / 'packages'")
files=['intervene_upen.py','source_bank.py','ridge_core.py','footprint.py','evaluate_gap.py',
       'drive_gap_manifest.json','PROTOCOL.md','intervention_results.json']
raw={n:Path(n).read_bytes() for n in files};s+='PAYLOADS={\n'
for n,b in raw.items():
 e=base64.b64encode(zlib.compress(b,9)).decode()
 s+=repr(n)+':(\n'+''.join(repr(e[i:i+100])+'\n' for i in range(0,len(e),100))+'),\n'
s+='}\nHASHES='+repr({n:hashlib.sha256(b).hexdigest() for n,b in raw.items()})+'\n'
s+="""
for name,blob in PAYLOADS.items():
    b=zlib.decompress(base64.b64decode(blob));assert hashlib.sha256(b).hexdigest()==HASHES[name]
    with (run/name).open('xb') as f:f.write(b)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',PYTHONPATH=os.pathsep.join((str(runner),str(extensions))))
subprocess.run([sys.executable,'-u',str(run/'intervene_upen.py'),'--archive',str(archive),'--checkpoint',str(best),'--extensions',str(extensions),'--out',str(run)],env=env,cwd=run,check=True,timeout=750)
from zipfile import ZipFile, ZIP_DEFLATED
from IPython.display import FileLink,display
out=run/'UPEN_Local_Contrast_Results.zip'
with ZipFile(out,'x',ZIP_DEFLATED) as z:
    for file in [*(run/n for n in PAYLOADS),run/'upen_intervention_results.json']:z.write(file,file.name)
with ZipFile(out) as z:assert z.testzip() is None
print('BACKUP READY | small audit ZIP',flush=True)
display(FileLink(str(out.relative_to(work))))
"""
compile(s,'Kaggle paired path pilot','exec')
Path('UPEN_Local_Contrast_Kaggle_Cell.txt').write_text(s)
