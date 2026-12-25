# OD_Image_Adapt_TENT

**Phase 2 item `TestTimeAdaptation` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| TestTimeAdaptation | M01 perception.detection | unsupervised (test-time) | adapted | pass | 0.286 mean over 10 seeds (range 0.155 - 0.381) |

## Method

Offline TENT on the unlabelled FL36-C test images: one pass of entropy minimisation of the BN affine parameters (top-100 cells per image), then BN statistics re-estimated on the same images.

Paper: Wang et al., Tent: Fully Test-Time Adaptation by Entropy Minimization, ICLR 2021 (arXiv:2006.10726)

## Results (FL36 test, 1,024 images)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| tent_fl36c | 777 | pass | mAP50_FL36C | 0.267 | 2.609 -> 2.246 | 0.01 | map50_fl36c_no_adapt=0.000, map50_fl36c_bn_adapt=0.297, peak_vram_gb=0.890 |
| tent_fl36c_s778 | 778 | pass | mAP50_FL36C | 0.302 | 2.622 -> 1.801 | 0.01 | map50_fl36c_no_adapt=0.000, map50_fl36c_bn_adapt=0.322, peak_vram_gb=0.890 |
| tent_fl36c_s779 | 779 | pass | mAP50_FL36C | 0.266 | 2.568 -> 2.194 | 0.01 | map50_fl36c_no_adapt=0.000, map50_fl36c_bn_adapt=0.376, peak_vram_gb=0.890 |
| tent_fl36c_s780 | 780 | pass | mAP50_FL36C | 0.291 | 2.673 -> 2.135 | 0.01 | map50_fl36c_no_adapt=0.000, map50_fl36c_bn_adapt=0.315, peak_vram_gb=0.890 |
| tent_fl36c_s781 | 781 | pass | mAP50_FL36C | 0.376 | 2.458 -> 1.991 | 0.01 | map50_fl36c_no_adapt=0.000, map50_fl36c_bn_adapt=0.424, peak_vram_gb=0.890 |
| tent_fl36c_s782 | 782 | pass | mAP50_FL36C | 0.246 | 2.412 -> 1.973 | 0.01 | map50_fl36c_no_adapt=0.000, map50_fl36c_bn_adapt=0.333, peak_vram_gb=0.890 |
| tent_fl36c_s783 | 783 | pass | mAP50_FL36C | 0.291 | 2.566 -> 2.196 | 0.01 | map50_fl36c_no_adapt=0.000, map50_fl36c_bn_adapt=0.317, peak_vram_gb=0.890 |
| tent_fl36c_s784 | 784 | pass | mAP50_FL36C | 0.282 | 2.591 -> 2.025 | 0.01 | map50_fl36c_no_adapt=0.000, map50_fl36c_bn_adapt=0.292, peak_vram_gb=0.890 |
| tent_fl36c_s785 | 785 | pass | mAP50_FL36C | 0.155 | 2.708 -> 1.841 | 0.01 | map50_fl36c_no_adapt=0.000, map50_fl36c_bn_adapt=0.175, peak_vram_gb=0.890 |
| tent_fl36c_s786 | 786 | pass | mAP50_FL36C | 0.381 | 2.519 -> 2.118 | 0.01 | map50_fl36c_no_adapt=0.000, map50_fl36c_bn_adapt=0.378, peak_vram_gb=0.890 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

No trained weights for this item; it is applied to the fp32 reference CenterNet released in [OD_Wave1_FL36](https://github.com/Statera-Workshop/OD_Wave1_FL36).

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code && python data_prep.py fl36c && python data_prep.py semseg   # derived FL36-C / FL36_SemSeg
python det_train.py --method tent --name tent_fl36c --epochs 1 --lr 0.0001 --init $P2_ROOT/results/base_fp32/model.pth
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
