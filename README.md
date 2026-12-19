# Training-Free Multi-Scale Temporal Segmentation of Manipulation Demonstrations

Code for "Training-Free Multi-Scale Temporal Segmentation of Manipulation Demonstrations and Its Role in
Phase-Indexed Reward Learning" (Chia-Hsuan Chang, Hsien-Chu Wu), National Chin-Yi University of Technology.

Multi-step manipulation demonstrations consist of subtasks, and many learning-from-demonstration methods need their
boundaries. We find them without training any visual encoder: every frame is described by multi-scale statistics of
its 2D discrete wavelet transform, kernel temporal segmentation (KTS) finds the cut positions, and a penalty chosen on
held-out data sets the number of segments. We then analyze how these segments enter max-margin inverse reinforcement
learning (IRL) through a phase-indexed reward. Everything runs on a CPU.

<p align="center"><img src="assets/fig1_overview.png" alt="Overview of the pipeline" width="100%"></p>

### Highlights

- **Segmentation makes the IRL reward see order.** A pooled reward cannot tell an expert from the same demonstration with
  two subtasks swapped (AUC 0.492, chance). With 20 DWT-KTS phases the learned reward reaches **AUC 0.926**
  (+0.434 [0.393, 0.472], all 24 task groups); swaps at random positions give the same picture.
- **Time and content phases are complementary.** Uniform phases detect reordering best on Kitchen, where demonstrations
  of a task run at a similar pace; content-placed DWT-KTS phases hold up when the pace changes (+0.082 [0.041, 0.120] at
  20 phases). Concatenating both keeps the order sensitivity and adds pace robustness (+0.055 [0.026, 0.086]).
- **Accurate boundaries without a trained encoder.** Boundary F1 **0.401** (±5 frames). With settings selected on
  validation data for every representation, KTS on CLIP ViT-B/32, DINOv2 ViT-S/14 and R3M features reaches 0.377, 0.308
  and 0.276; on the wavelet features KTS also beats PELT, TW-FINCH and ABD. At UVD's own counts: 0.326 / 0.333 vs
  0.117 / 0.174 for UVD. The ranking holds for task groups unseen during selection, and other wavelets or multi-scale
  pyramids work as well. Everything runs on a CPU, no GPU at any stage: 7.5 ms per frame for the descriptor vs 32 ms (CLIP), 50 ms (R3M) and 59 ms (DINOv2) on two CPU threads (`scripts/19_encoder_cost.py`).

<p align="center"><a href="#segmentation-samples">Samples</a> · <a href="#results">Results</a> · <a href="#baselines">Baselines</a> · <a href="#usage">Usage</a> (<a href="#2-data">data</a>, <a href="#3-run-the-experiments">experiments</a>, <a href="#4-outputs">outputs</a>) · <a href="#citation">Citation</a></p>

## Segmentation samples

FrankaKitchen test demonstrations (never used for any choice of settings). The tracks show the reference subtask
boundaries, our cuts (DWT-KTS) and two comparisons at the same number of segments; the red line is the current frame.

**Median-F1 test demonstration**

<p align="center"><img src="assets/demo/kitchen_test_1.gif" alt="Median test demonstration" width="100%"></p>

**Best test demonstration**

<p align="center"><img src="assets/demo/kitchen_test_2.gif" alt="Best test demonstration" width="100%"></p>

<details>
<summary>Static view: subtask frames, cut tracks and the frame kernel that KTS partitions</summary>
<br>
<p align="center"><img src="assets/fig_example.png" alt="Static example" width="100%"></p>

Top: one frame from the middle of each reference subtask. Bottom: cut tracks (dashed lines: reference cuts). Right:
the RBF kernel between all pairs of frames of the same demonstration; DWT-KTS segments are outlined in white and the
reference cuts are marked in orange on the edges. Bright blocks on the diagonal are visually consistent phases.

</details>

## Results

All numbers are on the 113 FrankaKitchen test demonstrations (24 task groups). Every setting was chosen on the 100
validation demonstrations before the test split was scored. Boundary F1 uses a ±5-frame tolerance with one-to-one
matching and weights every task group equally; brackets are 95% paired bootstrap intervals over task groups.

**Boundary F1 at the segment count chosen by the penalty** (3.3 segments on average; the reference has 4)

<table>
  <tr><th width="300" align="left">Method</th><th width="140" align="center">Trained encoder</th><th width="110" align="center">Boundary F1</th><th width="260" align="center">Ours minus method</th></tr>
  <tr><td align="left"><b>DWT-KTS (ours)</b></td><td align="center">none</td><td align="center"><b>0.401</b></td><td align="center">–</td></tr>
  <tr><td align="left">R3M-KTS (same KTS on R3M features)</td><td align="center">ResNet-50, Ego4D</td><td align="center">0.206</td><td align="center">+0.194 [0.114, 0.277]</td></tr>
  <tr><td align="left">Uniform segmentation</td><td align="center">none</td><td align="center">0.215</td><td align="center">+0.186 [0.096, 0.282]</td></tr>
  <tr><td align="left">Random cuts (1,000 draws)</td><td align="center">none</td><td align="center">0.120</td><td align="center">+0.281 [0.207, 0.354]</td></tr>
</table>

**Boundary F1 at the segment counts produced by UVD**

<table>
  <tr><th width="300" align="left">Method</th><th width="250" align="center">UVD interval 18 (7.3 segments)</th><th width="250" align="center">UVD interval 3 (9.6 segments)</th></tr>
  <tr><td align="left"><b>DWT-KTS (ours)</b></td><td align="center"><b>0.326</b></td><td align="center"><b>0.333</b></td></tr>
  <tr><td align="left">R3M-KTS</td><td align="center">0.268 (+0.058 [0.030, 0.089])</td><td align="center">0.269 (+0.064 [0.033, 0.096])</td></tr>
  <tr><td align="left">UVD (R3M features)</td><td align="center">0.117 (+0.210 [0.148, 0.263])</td><td align="center">0.174 (+0.160 [0.103, 0.217])</td></tr>
  <tr><td align="left">Uniform segmentation</td><td align="center">0.193 (+0.133 [0.072, 0.190])</td><td align="center">0.282 (+0.052 [0.005, 0.094])</td></tr>
  <tr><td align="left">Random cuts</td><td align="center">0.176</td><td align="center">0.184</td></tr>
</table>

Brackets: ours minus the method. UVD is our re-implementation of the algorithm in Appendix A.1 of the UVD paper on the
official R3M weights (see [Baselines](#baselines)).

**Phase-indexed IRL reward.** For each task group, max-margin IRL learns a reward from its validation demonstrations
against a policy bank (the other 23 task orders and time-reversed demonstrations). On held-out test demonstrations we
measure how well the reward ranks the expert above (i) other task orders, (ii) the expert with two adjacent subtasks
swapped, the case in which a pooled reward cancels out, (iii) the same swap against an expert played at a changed pace,
and (iv, v) the same two perturbations on windows of a quarter of the demonstration at random positions, which do not
use the reference cuts. AUC, 24 task groups × 5 perturbation seeds, per-phase mean features
(`scripts/13_irl_granularity.py`).

<table>
  <tr><th width="230" align="left">Phases of the reward</th><th align="center">(i) other orders</th><th align="center">(ii) swapped</th><th align="center">(iii) paced vs swapped</th><th align="center">(iv) random swap</th><th align="center">(v) random pace vs swap</th></tr>
  <tr><td align="left">No segmentation (pooled)</td><td align="center">0.924</td><td align="center">0.492</td><td align="center">0.501</td><td align="center">0.507</td><td align="center">0.472</td></tr>
  <tr><td align="left">Uniform, 4</td><td align="center">0.996</td><td align="center">0.884</td><td align="center">0.752</td><td align="center">0.922</td><td align="center">0.809</td></tr>
  <tr><td align="left">Uniform, 20</td><td align="center">1.000</td><td align="center">0.961</td><td align="center">0.625</td><td align="center">0.970</td><td align="center">0.733</td></tr>
  <tr><td align="left">DWT-KTS, penalty-selected</td><td align="center">0.993</td><td align="center">0.749</td><td align="center">0.682</td><td align="center">0.726</td><td align="center">0.673</td></tr>
  <tr><td align="left">DWT-KTS, 4</td><td align="center">0.997</td><td align="center">0.788</td><td align="center">0.683</td><td align="center">0.754</td><td align="center">0.676</td></tr>
  <tr><td align="left">DWT-KTS, 20</td><td align="center">0.998</td><td align="center">0.926</td><td align="center">0.706</td><td align="center">0.904</td><td align="center">0.765</td></tr>
  <tr><td align="left"><b>Uniform + DWT-KTS, 20</b></td><td align="center">1.000</td><td align="center">0.952</td><td align="center">0.680</td><td align="center">0.958</td><td align="center"><b>0.774</b></td></tr>
  <tr><td align="left">Reference cuts, 4</td><td align="center">0.996</td><td align="center">0.882</td><td align="center">0.882</td><td align="center">1.000</td><td align="center">0.524</td></tr>
</table>

<p align="center"><img src="assets/fig_irl_granularity.png" alt="Reward AUC against the number of phases" width="100%"></p>

- Phase indexing removes the cancellation: DWT-KTS (20 phases) minus no segmentation is +0.434 [0.393, 0.472] against
  swapped subtasks (24 of 24 groups) and +0.397 against swaps at random positions.
- Uniform phases detect reordering better than DWT-KTS phases at every count: on Kitchen, demonstrations of a task run
  at a similar pace, and a content-placed segmentation is recomputed on the reordered demonstration.
- When the pace changes, content wins at fine granularity: DWT-KTS minus uniform at 20 phases is +0.082 [0.041, 0.120]
  in case (iii). Concatenating both phase features at 20 phases keeps the order sensitivity of uniform phases
  (−0.010 [−0.029, 0.006]) and adds pace robustness (+0.055 [0.026, 0.086] in (iii), +0.041 [0.008, 0.072] in (v)).
- Reference cuts reach 0.882 under a pace change, +0.199 [0.129, 0.276] above DWT-KTS with 4 phases: better boundaries
  are the most direct way to a better reward. Without time-reversed experts in the bank, AUCs in (ii)–(v) change by at
  most 0.03.

<details>
<summary>Figures: per-task-group distributions and the descriptor ablation</summary>
<br>
<p align="center"><img src="assets/fig_segmentation.png" alt="Boundary F1" width="100%"></p>

Boundary F1 on the test split. Large markers: mean over task groups with its 95% bootstrap interval; small points:
the 24 task-group means. (a) at the penalty-selected counts; (b) at UVD-matched counts; (c) other frame descriptors
segmented with the same KTS at the same counts.

<p align="center"><img src="assets/fig_irl.png" alt="IRL reward AUC" width="100%"></p>

AUC of the learned phase-indexed reward from `scripts/07_irl_scorer.py` (first version of the evaluation, three
negatives), same layout; the dashed line is chance.

</details>

**Descriptor ablation** (same KTS, same counts as the first table)

<table>
  <tr><th width="380" align="left">Frame descriptor</th><th width="110" align="center">Boundary F1</th><th width="250" align="center">Ours minus variant</th></tr>
  <tr><td align="left"><b>Wavelet descriptor, 501-D (ours)</b></td><td align="center"><b>0.401</b></td><td align="center">–</td></tr>
  <tr><td align="left">Wavelet sub-band statistics only, 438-D</td><td align="center">0.397</td><td align="center">+0.004 [−0.017, 0.030]</td></tr>
  <tr><td align="left">Histogram, gradient and colour moments only, 63-D</td><td align="center">0.390</td><td align="center">+0.010 [−0.108, 0.127]</td></tr>
  <tr><td align="left">Ours + KPCA (manuscript R1 front end)</td><td align="center">0.399</td><td align="center">+0.001 [−0.007, 0.010]</td></tr>
  <tr><td align="left">Ours + temporal differences, 1503-D</td><td align="center">0.350</td><td align="center">+0.051 [0.006, 0.096]</td></tr>
  <tr><td align="left">Haar / db2 / sym4 / coif1 / bior2.2 wavelet</td><td align="center">0.427 / 0.377 / 0.447 / 0.435 / 0.443</td><td align="center">all intervals include 0</td></tr>
  <tr><td align="left">Laplacian pyramid, 237-D</td><td align="center">0.441</td><td align="center">−0.040 [−0.103, 0.022]</td></tr>
  <tr><td align="left">Gaussian derivatives on a Gaussian pyramid, 501-D</td><td align="center">0.447</td><td align="center">−0.046 [−0.121, 0.021]</td></tr>
  <tr><td align="left">Raw pixels, 16 × 16</td><td align="center">0.181</td><td align="center">+0.220 [0.127, 0.320]</td></tr>
  <tr><td align="left">Raw pixels, 32 × 32</td><td align="center">0.183</td><td align="center">+0.217 [0.125, 0.315]</td></tr>
  <tr><td align="left">HOG</td><td align="center">0.087</td><td align="center">+0.314 [0.233, 0.392]</td></tr>
</table>

Any multi-scale band statistic works (db4 was fixed before any experiment; `scripts/12_multiscale_ablation.py`);
single-scale raw pixels do not.

**Further baselines** (`scripts/16_foundation_embed.py`, `17_more_baselines.py`, `18_action_segmentation_baselines.py`)

<table>
  <tr><th align="left">Representation (KTS, own validation-selected settings)</th><th align="center">F1 (segments)</th><th align="center">DWT-KTS minus</th></tr>
  <tr><td><b>2D-DWT, 501-D (ours)</b></td><td align="center"><b>0.401 (3.3)</b></td><td align="center">–</td></tr>
  <tr><td>CLIP ViT-B/32</td><td align="center">0.377 (9.1)</td><td align="center">+0.024 [−0.053, 0.100]</td></tr>
  <tr><td>DINOv2 ViT-S/14</td><td align="center">0.308 (8.4)</td><td align="center">+0.092 [−0.0004, 0.188]</td></tr>
  <tr><td>R3M ResNet-50</td><td align="center">0.276 (4.9)</td><td align="center">+0.125 [0.086, 0.167]</td></tr>
  <tr><td>Frame differences</td><td align="center">0.185 (6.9)</td><td align="center">+0.216 [0.134, 0.297]</td></tr>
  <tr><td>Optical flow (Farnebäck)</td><td align="center">0.141 (2.9)</td><td align="center">+0.260 [0.124, 0.383]</td></tr>
</table>

<table>
  <tr><th align="left">Criterion on the wavelet features</th><th align="center">F1</th><th align="center">KTS minus</th><th align="center">Boundary error (frames)</th></tr>
  <tr><td><b>KTS, penalty-selected (ours)</b></td><td align="center"><b>0.401</b></td><td align="center">–</td><td align="center">16.2</td></tr>
  <tr><td>PELT, own penalty</td><td align="center">0.379</td><td align="center">+0.022 [−0.032, 0.069]</td><td align="center">15.6</td></tr>
  <tr><td>TW-FINCH (CVPR 2021), same counts</td><td align="center">0.343</td><td align="center">+0.058 [−0.001, 0.118]</td><td align="center">17.7</td></tr>
  <tr><td>ABD (CVPR 2022), same counts</td><td align="center">0.338</td><td align="center">+0.063 [0.024, 0.103]</td><td align="center">18.3</td></tr>
  <tr><td>KTS / TW-FINCH / ABD / uniform with K = 4 given</td><td align="center">0.375 / 0.363 / 0.361 / 0.353</td><td align="center">all intervals include 0</td><td align="center">14.1 / 15.0 / 15.8 / 9.8</td></tr>
</table>

When the number of subtasks is known, equal-length cuts are never far from a transition on Kitchen (similar subtask
durations) and reach the lowest mean boundary distance; KTS places most cuts within a few frames but occasionally
misses one by a whole subtask, so its mean boundary error (16.2 frames) is similar to PELT (15.6) and uniform cuts at the same counts (15.4).

**Robustness checks**

- *Task groups unseen during selection* (`scripts/11_leave_group_out.py`). The 24 groups are split into 4 folds; c and λ
  are selected on the validation demonstrations of the other 18 groups. DWT-KTS 0.335 (5.0 segments), R3M-KTS with its
  own settings 0.271 (+0.064 [−0.002, 0.131], 17 of 24 groups higher), uniform at the same counts 0.181
  (+0.154 [0.079, 0.230]).
- *UVD over its own settings* (`scripts/14_uvd_sweep_runtime.py`). Over 9 minimum intervals × 5 smoothing bandwidths,
  the validation-selected UVD reaches 0.181 on test; the best setting chosen on test itself reaches 0.184.

- *Settings tuned for R3M.* Repeating the validation search on the R3M features selects c = 0.5, λ = 0.89; R3M-KTS
  then reaches 0.276 at its own counts (4.9 segments), still 0.125 [0.086, 0.167] below DWT-KTS
  (`scripts/10_r3m_own_selection.py`).
- *Wavelet part vs the rest of the descriptor.* The 438-D wavelet part stays within 0.05 of the full descriptor in
  17 of 24 task groups (SD of the difference 0.06); the 63-D histogram/gradient/colour part has a similar mean but
  is more than 0.1 off in 20 groups (SD 0.30).
- *Matching tolerance* (`scripts/09_tolerance.py`):

<table>
  <tr><th width="110" align="center">Tolerance</th><th width="110" align="center">DWT-KTS</th><th width="110" align="center">R3M-KTS</th><th width="110" align="center">Uniform</th><th width="200" align="center">Ours − R3M-KTS</th><th width="200" align="center">Ours − Uniform</th></tr>
  <tr><td align="center">±2</td><td align="center"><b>0.289</b></td><td align="center">0.102</td><td align="center">0.107</td><td align="center">+0.186 [0.108, 0.271]</td><td align="center">+0.182 [0.103, 0.260]</td></tr>
  <tr><td align="center">±3</td><td align="center"><b>0.357</b></td><td align="center">0.155</td><td align="center">0.152</td><td align="center">+0.202 [0.127, 0.283]</td><td align="center">+0.205 [0.127, 0.289]</td></tr>
  <tr><td align="center">±5</td><td align="center"><b>0.401</b></td><td align="center">0.206</td><td align="center">0.215</td><td align="center">+0.194 [0.114, 0.277]</td><td align="center">+0.186 [0.096, 0.282]</td></tr>
  <tr><td align="center">±7</td><td align="center"><b>0.438</b></td><td align="center">0.277</td><td align="center">0.304</td><td align="center">+0.161 [0.076, 0.248]</td><td align="center">+0.133 [0.020, 0.247]</td></tr>
  <tr><td align="center">±10</td><td align="center"><b>0.449</b></td><td align="center">0.345</td><td align="center">0.407</td><td align="center">+0.104 [0.002, 0.206]</td><td align="center">+0.042 [−0.082, 0.166]</td></tr>
  <tr><td align="center">±15</td><td align="center">0.478</td><td align="center">0.436</td><td align="center"><b>0.521</b></td><td align="center">+0.042 [−0.066, 0.154]</td><td align="center">−0.043 [−0.156, 0.072]</td></tr>
</table>

The lead is largest at strict tolerances: DWT-KTS places its cuts precisely, whereas at ±15 frames (about 7% of a
demonstration) roughly placed uniform cuts also count as hits.

### Second benchmark: CALVIN play recordings

The official [CALVIN](https://github.com/mees/calvin) debug split (two continuous play recordings in environment D,
fixed static camera, 2,771 + 1,675 frames) is cut into 21 non-overlapping clips of 200 frames. References come from
the recorded states: **object-state events** (completion of a change of the door, drawer, button, switch, lights or
a block; 2.8 per clip) and **gripper events** (each change of the gripper command; 4.9 per clip). Settings are
selected on one recording and applied to the other (two folds), separately for each reference type.

<table>
  <tr><th width="230" align="left">Method</th><th width="100" align="center">F1, object</th><th width="100" align="center">F1, gripper</th></tr>
  <tr><td>DWT-KTS (ours)</td><td align="center">0.143</td><td align="center">0.239</td></tr>
  <tr><td>CLIP-KTS</td><td align="center">0.179</td><td align="center">0.336</td></tr>
  <tr><td>DINOv2-KTS</td><td align="center">0.205</td><td align="center">0.321</td></tr>
  <tr><td>R3M-KTS</td><td align="center">0.193</td><td align="center">0.274</td></tr>
  <tr><td>TW-FINCH on DWT</td><td align="center">0.169</td><td align="center">0.270</td></tr>
  <tr><td>ABD on DWT</td><td align="center">0.109</td><td align="center">0.148</td></tr>
  <tr><td>Uniform, DWT-KTS counts</td><td align="center">0.160</td><td align="center"><b>0.405</b></td></tr>
  <tr><td>Random, DWT-KTS counts</td><td align="center">0.171</td><td align="center">0.284</td></tr>
</table>

On continuous play data, no representation is clearly above random cuts against object-state references, and the
nearly regular gripper rhythm (median 37–39 frames) favours equal-length cuts. The method is suited to demonstrations
made of discrete subtasks that each leave a visible change in the scene, as in FrankaKitchen.

<details>
<summary>Changes from the earlier manuscript version (R1)</summary>

- **Penalty chosen on validation data.** With the earlier fixed λ = 0.25, 110 of the 113 test demonstrations reached
  the cap of 20 segments (F1 0.255, uniform at the same counts 0.261; both reproduced exactly by
  `scripts/06_eval_segmentation.py`). Choosing λ on the validation split gives 3.3 segments on average and F1 0.401.
- **KPCA removed.** KTS already measures similarity with an RBF kernel; the extra KPCA step changes F1 by 0.001.
- **Optional feedback controller removed** from the method and the overview figure; it was never used in the
  evaluation.
- **Per-phase mean reward features** alongside the discounted feature expectation; they are less sensitive to the pace
  of a demonstration (AUC over all negatives +0.017 [0.009, 0.026]).

</details>

## Baselines

<table>
  <tr><th width="110" align="left">Method</th><th width="560" align="left">Paper</th><th width="170" align="center">Code</th></tr>
  <tr><td align="left">UVD</td><td align="left">Zhang et al., <a href="https://arxiv.org/abs/2310.08581">Universal Visual Decomposer: Long-Horizon Manipulation Made Easy</a>, ICRA 2024</td><td align="center"><a href="https://github.com/zcczhang/UVD">official</a> · <a href="wkirl/baselines.py">re-implemented</a></td></tr>
  <tr><td align="left">R3M</td><td align="left">Nair et al., <a href="https://arxiv.org/abs/2203.12601">R3M: A Universal Visual Representation for Robot Manipulation</a>, CoRL 2022</td><td align="center"><a href="https://github.com/facebookresearch/r3m">official</a> · <a href="https://huggingface.co/surajnair/r3m-50">weights</a></td></tr>
  <tr><td align="left">KTS</td><td align="left">Potapov et al., <a href="https://doi.org/10.1007/978-3-319-10599-4_35">Category-Specific Video Summarization</a>, ECCV 2014</td><td align="center"><a href="wkirl/segmentation.py">exact DP</a></td></tr>
  <tr><td align="left">Max-margin IRL</td><td align="left">Abbeel and Ng, <a href="https://doi.org/10.1145/1015330.1015430">Apprenticeship Learning via Inverse Reinforcement Learning</a>, ICML 2004</td><td align="center"><a href="wkirl/irl.py">projection method</a></td></tr>
</table>

UVD settings follow the official configuration: R3M ResNet-50 embeddings, Nadaraya–Watson smoothing with γ = 0.08,
`min_interval` 18 and 3, milestone t mapped to boundary t + 1. R3M-KTS runs our KTS front end on the same R3M
embeddings. The KTS dynamic program gives the same cuts as `ruptures.KernelCPD` and runs in about 2 ms per demonstration.

## Usage

### 1. Installation

```bash
pip install -r requirements.txt
```

Python ≥ 3.10. No GPU is needed; PyTorch is used only for the R3M baseline.

### 2. Data

<table>
  <tr><th width="210" align="left">Data set</th><th width="170" align="center">Source</th><th width="90" align="center">Size</th><th width="70" align="center">Dev</th><th width="70" align="center">Val</th><th width="70" align="center">Test</th><th width="160" align="center">Task groups</th></tr>
  <tr><td align="left">FrankaKitchen demonstrations</td><td align="center"><a href="https://huggingface.co/datasets/zcczhang/UVD">zcczhang/UVD</a></td><td align="center">10.9 GB</td><td align="center">300</td><td align="center">100</td><td align="center">113</td><td align="center">24 (4 subtasks each)</td></tr>
  <tr><td align="left">CALVIN debug recordings</td><td align="center"><a href="http://calvin.cs.uni-freiburg.de/dataset/calvin_debug_dataset.zip">calvin_debug_dataset.zip</a></td><td align="center">1.3 GB</td><td align="center" colspan="2">2 recordings (folds)</td><td align="center">21 clips</td><td align="center">play data</td></tr>
</table>

```bash
python scripts/01_download.py         # Kitchen archive (SHA-256 checked) + R3M weights
python scripts/02_prepare_kitchen.py  # validation/test episodes, 128x128 frames, reference cuts
```

The split is deterministic: within each task group, demonstrations are ranked by SHA256(`582:` + archive path) and
split 60 / 20 / 20 (floor). A reference cut is placed at t + 1 for every step t at which `completed_tasks` increases.
Every test demonstration has 3 reference cuts. Pickles are read with an allow-list unpickler.

### 3. Run the experiments

```bash
bash run_all.sh
```

<table>
  <tr><th width="300" align="left">Script</th><th width="420" align="left">What it does</th><th width="120" align="center">Time (2 CPU cores)</th></tr>
  <tr><td align="left"><code>03_features.py</code></td><td align="left">wavelet descriptor, raw pixels and HOG for every frame</td><td align="center">9 min</td></tr>
  <tr><td align="left"><code>04_r3m_embed.py</code></td><td align="left">R3M embeddings of the validation and test frames (baselines only)</td><td align="center">85 min</td></tr>
  <tr><td align="left"><code>05_select_on_validation.py</code></td><td align="left">grid search on the validation split → <code>configs/selected.json</code></td><td align="center">1 min</td></tr>
  <tr><td align="left"><code>06_eval_segmentation.py</code></td><td align="left">test boundary F1, UVD-matched counts, ablation, R1 reproduction</td><td align="center">9 min</td></tr>
  <tr><td align="left"><code>07_irl_scorer.py</code></td><td align="left">phase-indexed max-margin IRL reward evaluation</td><td align="center">2 min</td></tr>
  <tr><td align="left"><code>08_make_figures.py</code></td><td align="left">figures and GIFs in <code>assets/</code></td><td align="center">1 min</td></tr>
  <tr><td align="left"><code>09_tolerance.py</code></td><td align="left">boundary F1 at tolerances ±2 to ±15 frames</td><td align="center">&lt;1 min</td></tr>
  <tr><td align="left"><code>10_r3m_own_selection.py</code></td><td align="left">R3M-KTS with its own validation-selected settings</td><td align="center">&lt;1 min</td></tr>
  <tr><td align="left"><code>11_leave_group_out.py</code></td><td align="left">settings selected without the test task groups (4 folds)</td><td align="center">1 min</td></tr>
  <tr><td align="left"><code>12_multiscale_ablation.py</code></td><td align="left">other wavelets, Laplacian pyramid, Gaussian derivatives, raw 32 × 32</td><td align="center">25 min</td></tr>
  <tr><td align="left"><code>13_irl_granularity.py</code></td><td align="left">reward AUC vs number of phases, random-window perturbations, dual phases</td><td align="center">8 min</td></tr>
  <tr><td align="left"><code>14_uvd_sweep_runtime.py</code></td><td align="left">UVD over its settings; CPU time of descriptor, R3M and KTS</td><td align="center">3 min</td></tr>
  <tr><td align="left"><code>15_fig_irl_granularity.py</code></td><td align="left">figure of reward AUC against the number of phases</td><td align="center">&lt;1 min</td></tr>
  <tr><td align="left"><code>16_foundation_embed.py</code></td><td align="left">DINOv2 ViT-S/14 and CLIP ViT-B/32 embeddings (baselines only)</td><td align="center">90 min</td></tr>
  <tr><td align="left"><code>17_more_baselines.py</code></td><td align="left">KTS on CLIP, DINOv2, optical flow, frame differences; PELT</td><td align="center">20 min</td></tr>
  <tr><td align="left"><code>18_action_segmentation_baselines.py</code></td><td align="left">TW-FINCH and ABD; tolerance-free boundary error</td><td align="center">15 min</td></tr>
  <tr><td align="left"><code>19_encoder_cost.py</code>, <code>20_own_settings_per_episode.py</code></td><td align="left">CPU time per frame of each encoder; per-episode rows for the figures</td><td align="center">5 min</td></tr>
  <tr><td align="left"><code>21_calvin_prepare.py</code></td><td align="left">CALVIN debug recordings → 128 × 128 frames, object states, gripper commands</td><td align="center">&lt;1 min</td></tr>
  <tr><td align="left"><code>22_calvin_features.py</code></td><td align="left">wavelet descriptor, R3M, DINOv2 and CLIP features of the CALVIN frames</td><td align="center">12 min</td></tr>
  <tr><td align="left"><code>23_calvin_eval.py</code></td><td align="left">CALVIN boundary evaluation (two folds across recordings)</td><td align="center">&lt;1 min</td></tr>
  <tr><td align="left"><code>24_paper_figures.py</code>, <code>25_fig_architecture.py</code></td><td align="left">vector figures of the paper in <code>paper_figures/</code></td><td align="center">&lt;1 min</td></tr>
</table>

Data go to `./data` unless `WKIRL_DATA` points elsewhere. Using the method on your own frames:

```python
from wkirl import sequence_descriptor, segment
cuts = segment(sequence_descriptor(frames))   # frames: (N, H, W, 3) uint8 -> list of cut indices
```

### 4. Outputs

<table>
  <tr><th width="300" align="left">File in <code>results/</code></th><th width="540" align="left">Content</th></tr>
  <tr><td><code>validation_search.csv</code></td><td>every validation configuration and its F1</td></tr>
  <tr><td><code>segmentation_test.csv</code>, <code>uvd_matched_test.csv</code></td><td>test boundary F1 with paired bootstrap intervals</td></tr>
  <tr><td><code>ablation_test.csv</code>, <code>r1_reproduction.csv</code></td><td>descriptor ablation; the earlier fixed-λ setting</td></tr>
  <tr><td><code>per_episode_f1.csv</code>, <code>cuts_test.json</code></td><td>F1 and cut positions of every test demonstration</td></tr>
  <tr><td><code>irl_scorer.csv</code>, <code>irl_paired.csv</code>, <code>irl_scorer_per_group.csv</code></td><td>IRL reward AUC, paired comparisons, per task group</td></tr>
  <tr><td><code>tolerance_test.csv</code>, <code>r3m_own_selection.csv</code></td><td>tolerance sensitivity; R3M-KTS with its own settings</td></tr>
  <tr><td><code>leave_group_out.csv</code>, <code>multiscale_ablation.csv</code></td><td>unseen-task-group check; multi-scale decomposition ablation</td></tr>
  <tr><td><code>irl_granularity*.csv</code></td><td>reward AUC for 2–20 phases, random-window perturbations, bank without reversed experts</td></tr>
  <tr><td><code>uvd_sweep.csv</code>, <code>runtime.csv</code></td><td>UVD over its settings; CPU time</td></tr>
  <tr><td><code>calvin_eval.csv</code>, <code>calvin_clips.json</code></td><td>CALVIN boundary F1, boundary error, selected settings, cuts and references of every clip</td></tr>
</table>

```
wkirl/            descriptor.py  segmentation.py  irl.py  metrics.py  baselines.py  legacy.py  calvin_events.py  safe_npy.py
scripts/          01_download.py ... 25_fig_architecture.py
paper_figures/    vector figures of the paper (PDF)
configs/          selected.json (written by 05)
results/          CSV and JSON outputs
assets/           figures and GIFs used in this README
```

## Citation

```bibtex
@article{chang2027encoderfree,
  title   = {Encoder-Free Temporal Segmentation for Long-Horizon Inverse Reinforcement Learning},
  author  = {Chang, Chia-Hsuan and Wu, Hsien-Chu},
  year    = {2027},
  note    = {Manuscript}
}
```

## Acknowledgements

This work was supported by the National Science and Technology Council, Taiwan (NSTC 115-2813-C-167-008-E). The
FrankaKitchen demonstrations are those released with UVD (Zhang et al., 2024); the sample frames in this README come
from that release. R3M weights are from Nair et al. (2022). Claude (Anthropic) assisted with the organisation and
documentation of this repository.
