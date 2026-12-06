from pathlib import Path
import hashlib,base64,zlib,ast
orig=Path('UPEN_DRIVE_Source_Bank_Kaggle_Cell.txt').read_text()
env={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(orig).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('HASHES','PAYLOADS')}
for n,s in env['PAYLOADS'].items():assert zlib.decompress(base64.b64decode(s))==Path(n).read_bytes(),n
files=['fit_screen.py','freeze_gap_paths.py','FIT_PROTOCOL.md',*env['PAYLOADS']]
raw={n:Path(n).read_bytes() for n in files}
s="""# U-PEN Mamba | CPU-only source adapter screen | no backbone training
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from IPython.display import FileLink, display
import base64, hashlib, os, subprocess, sys, tempfile, zlib, json
work=Path('/kaggle/working')
attached=Path('/kaggle/input')
bank=work/'upen_source_bank_w8xcyvd6/UPEN_DRIVE_Source_Bank.zip'
if not bank.is_file():
    candidates=sorted([*work.rglob('UPEN_DRIVE_Source_Bank.zip'),*attached.rglob('UPEN_DRIVE_Source_Bank.zip')])
    assert len(candidates)==1, 'The prediction bank is not in this Kaggle session. Do not rerun; send this error.'
    bank=candidates[0]
raw=sorted(attached.rglob('drive_training_archive.bin'))
assert len(raw)==1,'Keep the same UPEN DRIVE Pilot Offline input attached.'
run=Path(tempfile.mkdtemp(prefix='upen_source_adapter_',dir=work))
"""
s+='PAYLOADS={\n'
for n,b in raw.items():
    e=base64.b64encode(zlib.compress(b,9)).decode()
    s+=repr(n)+':(\n'+''.join(repr(e[i:i+100])+'\n' for i in range(0,len(e),100))+'),\n'
s+='}\nHASHES='+repr({n:hashlib.sha256(v).hexdigest() for n,v in raw.items()})+'\n'
s+="""
for name,blob in PAYLOADS.items():
    b=zlib.decompress(base64.b64decode(blob));assert hashlib.sha256(b).hexdigest()==HASHES[name]
    with (run/name).open('xb') as f:f.write(b)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
res=run/'source_adapter_results.json'
print('CPU fitting | validating saved Kaggle bank | 16 fit eyes and 4 development eyes',flush=True)
subprocess.run([sys.executable,'-u',str(run/'fit_screen.py'),'--bank',str(bank),'--raw',str(raw[0]),'--out',str(res)],env=env,cwd=run,check=True,timeout=300)
out=run/'UPEN_Source_Adapter_Results.zip'
with ZipFile(bank) as b, ZipFile(out,'x',ZIP_DEFLATED) as z:
    z.writestr('bank_manifest.json',b.read('bank_manifest.json'))
    for file in [res,*(run/n for n in PAYLOADS)]:z.write(file,file.name)
with ZipFile(out) as z:assert z.testzip() is None
print('BACKUP READY |', round(out.stat().st_size/1024,1), 'KiB | keep large prediction bank in Kaggle',flush=True)
display(FileLink(str(out.relative_to(work))))
"""
compile(s,'Kaggle adapter cell','exec')
Path('UPEN_Source_Adapter_Kaggle_Cell.txt').write_text(s)
