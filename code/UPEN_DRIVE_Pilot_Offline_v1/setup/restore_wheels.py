"""Restore the two exact verified local wheels to a new directory; does not load a model."""
import argparse, hashlib, shutil, subprocess, sys
from importlib.metadata import version
from pathlib import Path
SUFFIX="-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl"
SPECS={
    "causal_conv1d-1.6.2.post1+cu.13.0.torch.2.11"+SUFFIX:
        "a28ef0c32dc21e8d28a96ea0b961dc65e6b4cee6f094fac6a623b67f2861c3cd",
    "mamba_ssm-2.3.2.post1+cu.13.0.torch.2.11"+SUFFIX:
        "f567c57fe4e51b109805b71292db04584899e76dbfe22c0582fef1785b14787f",
}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path("/kaggle/input"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if sys.version_info[:2]!=(3,13) or version("torch")!="2.11.0+cu130":
        p.error("Kaggle Python 3.13 and PyTorch 2.11.0+cu130 required.")
    available=list(a.input.rglob("*.whl"))
    verified=[]
    for name,digest in SPECS.items():
        matched=[x for x in available if x.name in {name,name.replace("+","")}]
        if len(matched)!=1:raise ValueError(f"Expected one wheel for {name}; found {len(matched)}")
        with matched[0].open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=digest:raise ValueError(f"Wrong wheel: {name}")
        verified.append((matched[0],name))
    a.out.mkdir(parents=True,exist_ok=False)
    wheels=[str(shutil.copyfile(src,a.out/name)) for src,name in verified]
    target=a.out/"packages"
    subprocess.run([sys.executable,"-m","pip","--isolated","install","--no-index","--no-deps","--target",str(target),*wheels],check=True)
    print("Verified isolated wheel path:",target.resolve())
if __name__=="__main__":main()
