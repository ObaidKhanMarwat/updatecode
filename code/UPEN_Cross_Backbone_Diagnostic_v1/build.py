import hashlib,zlib,base64
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
old=Path('../UPEN_Two_Eye_Route_Pilot_v1/UPEN_Two_Eye_Route_Pilot_Kaggle_Cell.txt').read_text()
preamble=old.split('PAYLOADS = {',1)[0].replace('two-eye route pilot','cross-backbone pilot').replace('upen_chase_two_eye_route_pilot_','upen_cross_backbone_').replace('Two-eye pilot results folder','Cross-backbone folder')
files=['dual_screen.py','ridge_core.py','source_reference.json','prior_chase_pixels.json','chase_member_sha256.json','chase_paths_frozen.json','evaluate_chase.py','evaluate_gap.py','evaluate_threshold.py','chase_inputs.py','freeze_gap_paths.py','ridge_anchors.json','photometry_core.py','blue_proxy.py','photometry_reference.json','rgb_discovery_anchors.json','PROTOCOL.md','dual.py','lw_frozen.py','dual_anchors.json','get_model.py','res_unet_adrian.py','lwnet_checkpoint.pth','lwnet_LICENSE.txt']
raw={n:Path(n).read_bytes() for n in files}
payload='PAYLOADS = {\n'
for n,v in raw.items():
 s=base64.b64encode(zlib.compress(v,9)).decode()
 payload+=f'    {n!r}: (\n'+''.join(f'      {s[i:i+100]!r}\n' for i in range(0,len(s),100))+'    ),\n'
payload+='}\nSHA256 = '+repr({k:hashlib.sha256(v).hexdigest() for k,v in raw.items()})+'\n'
footer="""
for name, blob in PAYLOADS.items():
    data = zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(data).hexdigest() == SHA256[name]
    with (run / name).open('xb') as f:
        f.write(data)
env = dict(os.environ, CUDA_VISIBLE_DEVICES='0',
           PYTHONPATH=os.pathsep.join((str(runner), str(extensions))))
cmd = [sys.executable, '-u', str(run/'dual_screen.py'),
       '--dataset', str(dataset), '--checkpoint', str(best),
       '--extensions', str(extensions), '--out', str(run)]
try:
    subprocess.run(cmd, env=env, timeout=1800, check=True, cwd=run)
except subprocess.TimeoutExpired as e:
    raise RuntimeError(f'15 minute worker cap reached. Keep logs in {run}.') from e
except subprocess.CalledProcessError as e:
    raise RuntimeError('Pilot stopped. Send the first error above. Do not rerun blindly.') from e
from zipfile import ZipFile,ZIP_DEFLATED
from IPython.display import FileLink,display
backup=run/'UPEN_Cross_Backbone_Results.zip'
with ZipFile(backup,'x',compression=ZIP_DEFLATED) as z:
    for name in ['cross_backbone_results.json',*PAYLOADS]:
        z.write(run/name,name)
with ZipFile(backup) as z: assert z.testzip() is None
print('BACKUP READY | download this ZIP',flush=True)
display(FileLink(str(backup.relative_to(work))))
"""
cell=preamble+payload+footer
compile(cell,'Kaggle single code cell','exec')
assert 'CUDA_VISIBLE_DEVICES=\'0\'' in cell
Path('UPEN_Cross_Backbone_Kaggle_Cell.txt').write_text(cell)
with ZipFile('UPEN_Cross_Backbone_Protocol.zip','x',ZIP_DEFLATED) as z:
 for n in [*files]:z.write(n)
print('CELL COMPILES | protocol package complete')
