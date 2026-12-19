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
python 11_leave_group_out.py
python 12_multiscale_ablation.py
python 13_irl_granularity.py
python 14_uvd_sweep_runtime.py
python 15_fig_irl_granularity.py
python 16_foundation_embed.py
python 17_more_baselines.py
python 18_action_segmentation_baselines.py
python 19_encoder_cost.py
python 20_own_settings_per_episode.py
python 24_paper_figures.py
python 25_fig_architecture.py
python 21_libero_prepare.py
python 22_libero_features.py dwt clip r3m
python 23_libero_eval.py
python 26_libero_precision_recall.py
python 27_kitchen_precision_recall.py
python 28_kernel_block_ratio.py
