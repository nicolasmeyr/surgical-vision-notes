# Weakly supervised TCN for surgical step recognition

Simplified PyTorch implementation of the main ideas of
[Ramesh et al., IEEE TMI 2023](https://arxiv.org/abs/2302.10834).

**Idea:** Train on a few videos with costly step labels and many videos with
cheap phase labels only, using a step-to-phase matrix M in the loss. This idea is described
as *weak supervision*.

| File | Role |
|---|---|
| `data.py` | load phase and step labels |
| `build_M.py` | step-to-phase mapping matrix M |
| `weights.py` | median frequency class weights |
| `tcn.py`, `test_tcn.py` | causal dilated TCN and its shape and causality tests |
| `losses.py` | step loss and dependency loss introduced in the article |
| `metrics.py` | per-video accuracy, macro precision, recall, F1 |
| `train.py` | training and evaluation |

**Data:** Labels from [MultiBypass140](https://github.com/CAMMA-public/MultiBypass140)
(StrasBypass70, fold 0), not the paper's Bypass40.


28/12/26: No experiment has been run yet. 