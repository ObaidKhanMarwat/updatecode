# Official pretrained Little W-Net, frozen CHASE_DB1 transfer
Model source is from the authors' MIT-licensed repository, revision ce72ddabcf5fc9af14197ac0d43bd29000b17df2. The DRIVE checkpoint is not redistributed in this package; the evaluator obtains it from the pinned official URL, checks the SHA-256 and loads weights only. The model is not fine-tuned. The model recipe uses a 512×512 crop of the FOV bounding box, RGB /255, four-flip averaging at test time, and cubic restoration. To keep pixel evaluation comparable, the image-derived CHASE FOV matches the U-PEN audit. The U-PEN path results used layout-specific maps of the same paths, unlike this phase-agnostic W-Net readout. Within-model policy contrasts are fair; the model-to-model scores are not an equal-training comparison.

CPU rerun example (writable Python virtual environment, Linux, Python 3.12):
```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
python -m pip install 'scikit-image==0.26.0' 'numpy==2.5.5' 'scipy==1.18.1' 'pillow==13.0.0'
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python lwnet/reproduce.py --dataset /authorized/path/to/CHASEDB1.zip --out lwnet_rerun.json
```
The CHASE archive hash and annotated site geometry are verified before scoring. The JSON contains per-eye confusion counts and paths. Bootstrap intervals sample children, ten thousand replications with seed 42; interpret as exploratory. No STARE or official DRIVE test set was accessed.
