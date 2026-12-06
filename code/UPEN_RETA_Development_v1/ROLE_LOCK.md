# Role lock before reading RETA pixels
Source: https://doi.org/10.6084/m9.figshare.16960855 (version 1);
https://doi.org/10.1038/s41597-022-01507-y and verified Readme.md.
Use the published 54-image training split as a fresh development cohort,
not independent confirmation. Only deterministic 12-image subset for the
first screen, selected by SHA256("upen-reta-dev-v1:"+official image ID)
before opening any image or reference, using smallest sorted digests.
RETA 27 test images not decoded or scored; their masks are not public.
DRIVE official test, STARE, HRF and FIVES untouched. The image file archive
contains RGB for both RETA splits; verify names and read only labeled train
members. No models, external code, MAT archives or hidden test data opened.
RETA reuses IDRiD RGB images. Findings cannot be treated as independent from
IDRiD for any cross-project claim. Vessel annotation is a different task
from the user's other IDRiD lesion project. Single public vessel reference,
not a two-observer evaluation. No target-specific retraining or threshold fit
in this cohort audit.
