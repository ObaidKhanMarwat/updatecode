# Official dataset access and split provenance
Obtain and use each dataset under the dataset provider's terms. The raw datasets are not included in this ZIP. The paper includes limited visual examples made from the experiments.

| Dataset | Official access | Role in this study |
|---|---|---|
| DRIVE (Digital Retinal Images for Vessel Extraction) | [DRIVE Grand Challenge](https://drive.grand-challenge.org/) | Of the 20 official training images, 16 fitted the baseline and four (21, 25, 27, 29) were reserved for internal development. The official test split was not opened or evaluated. |
| CHASE_DB1 | [Kingston University London, original CHASE_DB1](https://researchinnovation.kingston.ac.uk/en/datasets/chasedb1-retinal-vessel-reference-dataset-4/) | 28 eyes from 14 children, both provided reference observers as indicated in the paper. All used exploratorily; no claim of an uninspected external test. This is CHASE_DB1, not the later CHASE-AV release. |
| RETA | [Official benchmark](https://reta-benchmark.org/dataset/), [Figshare release](https://doi.org/10.6084/m9.figshare.16960855), [Scientific Data descriptor](https://doi.org/10.1038/s41597-022-01507-y) | Fixed 12-image subset of the public training members. The released color photographs originate from IDRiD; vessel references are from RETA. No official RETA test image or label was used. |

Model/source provenance: [U-PEN Mamba authors' repository](https://github.com/areyesan/UPEN_Mamba), revision `6de4e892140af468c7625ea111796160d52cec7c`; [Little W-Net article and data/code availability](https://doi.org/10.1038/s41598-022-09675-y), [authors' source](https://github.com/agaldran/lwnet), revision `ce72ddabcf5fc9af14197ac0d43bd29000b17df2` for the frozen comparison. Dataset links are official entry points, not mirrors or private Kaggle links.
