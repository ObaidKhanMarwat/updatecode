import json,hashlib,sys
from pathlib import Path
from zipfile import ZipFile
from factorial import load
from photometry_core import controls
D=Path('contrast_rescue_v1')
p=Path(sys.argv[1])
with ZipFile(p) as z:
    assert z.testzip() is None
    for n in ('contrast_runner.py','edit_recipe.json'):assert z.read(n)==(D/n).read_bytes()
    assert z.read('RESCUE_PROTOCOL.md')==(D/'PROTOCOL.md').read_bytes()
    assert z.read('anchor_paths.json')==Path('fusion_trial/anchor_paths.json').read_bytes()
    d=json.loads(z.read('reta_contrast_rescue.json'));rows=d['per_eye']
    assert rows==[json.loads(s) for s in z.read('per_eye.jsonl').splitlines()]
assert d['epoch']==19 and not d['training'] and d['official_test_images']==0
assert d['checkpoint_sha256']=='e69e4c454e0ac8b76b184745d43baa68f5d34977f9a0a7497c52ef5f014ae633'
assert d['protocol_fingerprint']=='91403937248807430e2b57cdeba17cd5e6736d3cf1693ec0875ff08e82dcad80'
ns={'__name__':'_verify'};exec((D/'contrast_runner.py').read_text(),ns)
bank=json.loads((D/'edit_recipe.json').read_text())
with ZipFile('UPEN_RETA_Development_Factorial.bin') as z:data,photo,_=load(z)
assert len(rows)==len(data)==12 and sum(len(r['paths']) for r in rows)==76
cpu=json.loads((D/'cpu_result.json').read_text())['per_eye']
cpu_support={(r['eye'],v['positive_index']) for r in cpu for v in r['regions'] if v['decisions']['on_vessel'][0]}
upen_support=set()
for (eye,x,f,y,paths),r in zip(data,rows):
    assert eye==r['eye']
    assert [j['index'] for j in r['paths']]==[j['index'] for j in bank[eye]]
    adj=controls(x,f,photo['rgb_reference'],photo['source_median'])['affine_rgb']
    assert ns['apply_edits'](adj,f,bank[eye])[2]==r['dose']
    for v in r['paths']:
        assert not v['clean'][0]
        for k in ('clean','positive_edit','negative_edit'):
            assert len(v[k])==2 and all(type(j) is bool for j in v[k])
        if v['positive_edit'][0]:
            upen_support.add((eye,v['index']))
S=ns['summarize_rescue'](rows);assert S==d['summary']
out=dict(verified=True,edits_recomputed_and_matched=True,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),pairs=76,decisions=456,
        summary=S,cross_model_path_overlap=len(upen_support&cpu_support),cross_model_path_union=len(upen_support|cpu_support),
         cross_model_comparison='Same locations; different models/preprocessing, descriptive only',
         scope='Annotator-guided RETA development diagnostic; no fitting or independent test')
with (D/'verified_upen_rescue.json').open('x') as f:json.dump(out,f,indent=2)
print(json.dumps(out,indent=2))
