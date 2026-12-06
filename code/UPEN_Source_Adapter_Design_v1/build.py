from pathlib import Path
import hashlib,base64,zlib
src=Path('../UPEN_Context_Factorial_v1/UPEN_Context_Factorial_Kaggle_Cell.txt').read_text()
pre=src.split('PAYLOADS = {',1)[0].replace('CHASE_DB1','DRIVE').replace('scale by tile footprint diagnostic','source prediction bank').replace('Tile footprint diagnostic folder','DRIVE source bank folder').replace('upen_context_factorial_','upen_source_bank_')
a=pre.index('archives =');b=pre.index('run =',a)
pre=pre[:a]+"""options=sorted(attached.rglob('drive_training_archive.bin'))
assert len(options)==1, 'Attach the private UPEN DRIVE Pilot Offline dataset with drive_training_archive.bin.'
archive=options[0]

"""+pre[b:]
files=['source_bank.py','ridge_core.py','source_reference.json','footprint.py','DESIGN.md']
raw={n:Path(n).read_bytes() for n in files}
s=pre+'PAYLOADS={\n'
for n,b in raw.items():
    e=base64.b64encode(zlib.compress(b,9)).decode()
    s+=repr(n)+':(\n'+''.join(repr(e[i:i+100])+'\n' for i in range(0,len(e),100))+'),\n'
s+='}\nHASHES='+repr({n:hashlib.sha256(v).hexdigest() for n,v in raw.items()})+'\n'
s+="""
for name,blob in PAYLOADS.items():
    b=zlib.decompress(base64.b64decode(blob));assert hashlib.sha256(b).hexdigest()==HASHES[name]
    with (run/name).open('xb') as f:f.write(b)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONPATH=os.pathsep.join((str(runner),str(extensions))))
subprocess.run([sys.executable,'-u',str(run/'source_bank.py'),'--archive',str(archive),'--checkpoint',str(best),'--extensions',str(extensions),'--out',str(run)],env=env,cwd=run,check=True,timeout=1200)
from zipfile import ZipFile,ZIP_STORED
from IPython.display import FileLink,display
out=run/'UPEN_DRIVE_Source_Bank.zip'
with ZipFile(out,'x',ZIP_STORED) as z:
    arrays=sorted(run.glob('eye_*.npz'))
    assert len(arrays)==20
    for file in [*(run/n for n in PAYLOADS),run/'bank_manifest.json',*arrays]:z.write(file,file.name)
with ZipFile(out) as z:assert z.testzip() is None
print('BACKUP READY |', round(out.stat().st_size/2**20,2),'MiB',flush=True)
display(FileLink(str(out.relative_to(work))))
"""
compile(s,'Kaggle source bank cell','exec')
Path('UPEN_DRIVE_Source_Bank_Kaggle_Cell.txt').write_text(s)
