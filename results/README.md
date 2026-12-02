# Results

Files in this folder are produced by the notebook (section 8 collects them).

- `analysis/` holds the per-run score tables and the summary tables behind the paper.
- `audit/` holds the perceptual hashes and the list of near-duplicate candidates found during the leakage audit.
- `runs/<run_id>/` holds `result.json` (configuration, best epoch, scores), `log.csv` (training log) and `per_image_*.csv` (scores for each test image) for every run.
- `environment.txt` lists the software versions of the original runs.

Checkpoints and raw predictions are not included. Rerunning the notebook recreates them.
