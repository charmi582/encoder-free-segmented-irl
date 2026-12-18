#!/usr/bin/env bash
# Full reproduction: download, prepare, features, selection on validation, test evaluation, IRL, figures.
set -euo pipefail
cd "$(dirname "$0")/scripts"
python 01_download.py
python 02_prepare_kitchen.py
python 03_features.py
python 04_r3m_embed.py
python 05_select_on_validation.py
python 06_eval_segmentation.py
python 07_irl_scorer.py
python 08_make_figures.py
python 09_tolerance.py
python 10_r3m_own_selection.py
