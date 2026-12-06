# CHASE_DB1 archive provenance
- CHASE_DB1 retinal vessel reference dataset (2012), Kingston University in collaboration with St George’s, University of London. Authors/creators: Sarah Barman, Andreas Hoppe, Paolo Remagnino, Muhammad Moazam Fraz, Bunyarit Uyyanonvara, Alicja R. Rudnicka, Christopher G. Owen.
- Official record and archive license (Creative Commons Attribution 4.0): https://researchinnovation.kingston.ac.uk/en/datasets/chasedb1-retinal-vessel-reference-dataset-4/
- Paper DOI: https://doi.org/10.1109/TBME.2012.2205687
- Official binary download was attempted, and returned HTTP 403 in the execution environment.
- Retrieved unmodified archive from https://raw.githubusercontent.com/playyalp1/CHASE_DB1/main/CHASEDB1.zip
- Actual SHA256 bb750b73633492d700e56d91578ee3cdb7e4dbd08279e7465583e9efd26790b6 matches the archived distribution checksum documented at https://huggingface.co/datasets/MedOtter/CHASE_DB1#provenance (not a checksum provided by Kingston’s current catalog).
- Verified ZIP CRC, raw file type and shape for each member, 28 RGB JPEG files, two 1-bit PNG vessel masks per eye, 14 paired children, all 999 px wide by 960 px high. No field-of-view masks in the archive. Array dimensions are not proof of anatomical co-registration.
- An image-only derived field of view (largest 4-connected component after max(RGB)>16, holes filled) contained at least 99.56% and 99.44% of marked vessel pixels for two observers, respectively, on every image. This is a preprocessing coverage check, not an official field-of-view annotation or segmentation result.
- External evaluation scope: the existing DRIVE-trained checkpoint only. Fixed thresholds 0.50 and 0.15, no target fitting or threshold retuning. Aggregate two eyes together by child. Data access and analysis were authorized; inference remains pending.
