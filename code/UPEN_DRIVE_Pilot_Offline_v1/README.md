# U-PEN Mamba | DRIVE offline pilot kit
**Preparation only. No GPU training is authorized by this bundle.** The GPU
path has not been executed. This kit contains the 20 labeled DRIVE source
images and corresponding binary and field-of-view masks from the verified
training archive, not the official DRIVE test images. Keep the archive and
any notebook/dataset using it private and under the DRIVE research-use terms.

## Included
- Read-only copy of the SHA-256-pinned DRIVE training archive, named with
  a .bin extension to keep Kaggle from automatically unpacking it.
- Frozen image and patch manifests; source provenance; run plan.
- CPU-only input preparation and validation; isolated wheel restoration helper.
- Pinned model code copied from upstream, changing only the PE utility import.
- Pilot runner. Its default invocation inspects the generated inputs on CPU
  and does not import PyTorch, allocate GPU memory or run the model.

## CPU validation
The bundle can be uploaded as a private Kaggle Dataset (upload the ZIP as-is).
If Kaggle extracts it, use the folder containing prepare_inputs.py.
CPU preparations and input-only check, from the bundle directory:

    python prepare_inputs.py --out /path/to/new_baseline_inputs
    python pilot_runner.py --inputs /path/to/new_baseline_inputs

Neither command starts GPU work. The original patch coordinates and every
image/label field are checked. Read the plan before any later run.

## Later execution is gated
The GPU runner requires a separate explicit go-ahead, restored wheel packages,
a new output directory, and one visible T4. It is capped at 30 batch updates
and 900 seconds of subprocess time, excluding no work inside the subprocess.
An authorized pilot would update disposable weights but never save or reuse
them. It does not time validation or score either held-out split. GPU
configuration, finite loss/gradient/weights, CUDA headroom, timing and exit
reason are logged; a timeout may leave only partial batch logs. Turn off
Kaggle's GPU session when work is done. A successful dry run is not GPU
validation, a result, or permission to train.

Upstream: https://github.com/areyesan/UPEN_Mamba/tree/6de4e892140af468c7625ea111796160d52cec7c
DRIVE: https://drive.grand-challenge.org/DRIVE/
