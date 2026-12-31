# Phase 7.5 — Final validation and stabilization

This phase protects the completed experiment and makes its evaluation workflow safer and more reproducible.

## Changes in this patch

- LPIPS calibration loading now checks that all five AlexNet linear calibration layers are present and have compatible tensor shapes. The ImageNet AlexNet trunk is initialized by the LPIPS package.
- Per-image analysis rejects duplicate IDs, missing metric columns, mismatched image sets, and non-finite metric values. Optional missing LPIPS values are written consistently as blank cells.
- Limited or LPIPS-disabled evaluations require an explicit output directory.
- Evaluation refuses to write into a non-empty output directory unless `--overwrite` is explicitly supplied.
- Literature values are written to `results/literature/lim_2017_table3.csv`, separate from local measurements.
- CSV output uses a stable union of columns and refuses empty output.

## Verification still required on the original project machine

This patch does not reproduce the real DIV2K experiment. After applying it:

```powershell
python -m pip check
python -m pytest tests/ -v
```

Then re-run the full RGB and Y-channel evaluation into fresh `results/audit/` folders and compare the results against the committed CSVs. Do not overwrite the existing final results until the audit has been reviewed.

The project team should also record actual environment versions and complete the README contribution table with verified member names and work.
