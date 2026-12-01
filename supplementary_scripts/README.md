# Supplementary scripts

PySen2Sem face-analysis pipeline: supplementary calculations and numerical evidence.

- `T22`, `T26`, `T30`, `T32`: supplementary result tables.
- `A01`–`A09`: numerical analyses and Figure 27.
- `D01`–`D06`: model, dataset, publication and repository documentation.
- `analysis_index.csv`: mapping to thesis sections, tables and scripts.

Install the numerical dependencies with `pip install -r requirements.txt`. Run `python run_numeric_checks.py` for the packaged record-based checks. Scripts accepting external input paths can be run with `--help`; use the original project validation archives, datasets, model weights and Git checkout as applicable. Image-based checks also require OpenCV, checkpoint comparison requires PyTorch, and tracking scene-score generation requires FFmpeg. The four mouth comparison inputs contain the original record keys and compared fields, stored without rounding in compressed CSV format. `source_manifest.json` records file fingerprints and input provenance.
