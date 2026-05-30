# Data Directory

Place local HuBMAP data here when running inside the Docker/WSL workspace.

Expected files include:

- `train/`
- `test/`
- `polygons.jsonl`
- `sample_submission.csv`
- `dtrain0i.json`
- `dval0i.json`
- `dtrain1i.json`
- `dval1i.json`
- `dtrain_dataset2.json`
- `dtrain_dataset2_dropdup.json`

The data directory is intentionally git-ignored because it contains large
competition data and generated COCO annotations.
