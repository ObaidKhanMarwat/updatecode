# U-PEN Mamba retinal-vessel connectivity evaluation

Experimental and diagnostic course project for Research Methodology, FAST-NUCES Islamabad.
This is a documented evaluation, not an independently validated new segmentation method.

- code/: baseline compatibility, frozen dataset manifests and scripts for DRIVE, CHASE_DB1 and RETA. Read the experiment-specific README and protocol first. Original project-relative directories are maintained inside code/.
- data/DATASET_ACCESS.md: official dataset sources and their roles. Obtain data through the providers; retinal datasets, the base checkpoint and CUDA wheels are not distributed here.
- results/: audited outputs, including failed interventions and the completed matched-pair pilot. None is an official test result.
- data/ENVIRONMENT.md: GPU environment and CPU reference-model notes.

Reproducibility: use the pinned DRIVE archive and epoch-19 checkpoint where scripts require them; verify their checksums. Use the original split and the exact official RETA training-image allowlist. Kaggle input paths may need to be adjusted to the path where you have authorized data. Use the CPU and checksum checks before inference or training. Preserve upstream attribution and licensing notices. See the separately submitted course PDF for the evaluation protocol.

Do not bundle retinal image datasets, base or trained checkpoints, private Kaggle links, credentials, or local copies of the course PDF in this repository.
