# Training and evaluation guide

This module trains the ten planned classifiers plus the H1 ablation models on the frozen
`data_v1` split, and turns the runs into report-ready tables, statistical tests and figures.
All models are scored by one function (`galaxy_eval.compute_metrics`), so numbers are comparable.

| File | Purpose |
| --- | --- |
| `galaxy_eval.py` | Shared metrics (macro F1, accuracy, balanced accuracy, per-class P/R/F1, ROC-AUC, PR-AUC, confusion matrix) and output writers |
| `train_classical.py` | LR, kNN, RBF SVM, random forest, XGBoost on handcrafted features; 5-fold stratified grid search |
| `galaxy_deep.py` | Image cache, dataset and augmentation, model zoo, local-attention mask |
| `train_deep.py` | Trains or fine-tunes one deep model for one seed |
| `eval_occlusion.py` | H1 ablation E: periphery occlusion test |
| `attention_distance.py` | H1 ablation F: mean attention distance per layer and class |
| `summarize_results.py` | Collects all runs and writes tables, H1 tests and figures to `results/summary/` |
| `download_weights.py` | Caches pretrained checkpoints (run where internet is available) |
| `configs/deep_runs.txt`, `configs/lr_sweep.txt` | Run lists for the Slurm job array |
| `scripts/kamiak/*` | Environment setup, training array and analysis jobs |
| `tests/test_models.py` | Unit tests for the metrics and the local-attention mask |

## 1. Classical models (CPU, about 1–2 hours)

```bash
python build_features.py               # if data/processed/features_v1/raw_features.npz does not exist yet
python train_classical.py              # all five models, full grids
python train_classical.py --unweighted # imbalance ablation (no class balancing)
```

Inputs are the raw descriptor rows. Every candidate is `make_model_pipeline(estimator)`, so imputation,
scaling and HOG PCA are refitted inside each CV fold (no leakage). Selection uses 5-fold stratified CV
macro F1 on the training partition only. The best setting is refitted on the full training set and then
scored once on validation and test.

| Model | Course link | Grid | Imbalance handling |
| --- | --- | --- | --- |
| Logistic regression | MLE, plus L2 penalty = MAP with a Gaussian prior | C ∈ {0.01, 0.1, 1, 10} | `class_weight=balanced` |
| k-NN | Geometry and nearest neighbours | k ∈ {5, 15, 31, 51} × {uniform, distance} | none available |
| RBF SVM | Soft margin and kernels | C ∈ {1, 10, 100} × γ ∈ {0.003, 0.01, 0.03} | `class_weight=balanced` |
| Random forest (500 trees) | Bagging and random feature subsets | depth {None, 20} × min leaf {1, 3} × max features {sqrt, 0.3} | `balanced_subsample` |
| XGBoost | Boosting | trees {300, 600} × depth {4, 6} × lr {0.05, 0.1} | balanced sample weights |

## 2. Deep models (GPU)

```bash
# once, on a Kamiak login node
bash scripts/kamiak/setup_env.sh
# phase 1: one seed of every main model + the H1 ablation pair (7 jobs)
sbatch --array=1-7  scripts/kamiak/train_array.sbatch configs/deep_runs.txt
# optional learning-rate sweep (selection by validation macro F1)
sbatch --array=1-10 scripts/kamiak/train_array.sbatch configs/lr_sweep.txt
# phase 2: seeds 1 and 2;  phase 3: size-scaling control
sbatch --array=8-21  scripts/kamiak/train_array.sbatch configs/deep_runs.txt
sbatch --array=22-27 scripts/kamiak/train_array.sbatch configs/deep_runs.txt
# after training
sbatch scripts/kamiak/analysis.sbatch
```

The first run copies the HDF5 images into `data/processed/images_v1_uint8.npy` (about 3.5 GB) for fast
random access. A single run on a local GPU is `python train_deep.py --model vit_s16 --seed 0`.

The recipe is shared by all pretrained models: 224 px input, ImageNet normalization, D4 augmentation
(random 90° rotation + flip), class-weighted cross-entropy, AdamW (weight decay 0.05),
1-epoch warm-up + cosine decay, lr 1e-4 (scratch CNN: 1e-3), at most 20 epochs (scratch: 40),
early stopping on validation macro F1 with patience 5, and mixed precision.

## 3. H1 design: isolating global attention

Reviewer question: a CNN-vs-ViT recall gap could come from model size, pretraining data or the
training recipe rather than global attention. The design controls these factors:

| Comparison | What is held fixed | What differs |
| --- | --- | --- |
| `vit_s16` vs `resnet50` | ≈22–24M params, ImageNet-1k pretraining, same recipe | attention vs convolution |
| `swin_t` vs `convnext_t` | ≈28M params, ImageNet-1k, same recipe | local-window attention vs convolution |
| `vit_s16` vs `swin_t` | both Transformers, ImageNet-1k, same recipe | global vs local-window attention |
| **`vit_s16_avg` vs `vit_s16_local3`** | **identical weights, parameter count, pooling and recipe** | **each patch attends to all 196 patches vs only its 3×3 neighbourhood** |
| `vit_ti16` vs `resnet18` | smaller matched pair | tests whether the gap persists across model size |
| Occlusion (`eval_occlusion.py`) | trained models | periphery hidden, so global context is removed at test time |
| Attention distance (`attention_distance.py`) | trained ViTs | measures how far each layer actually attends |

In both ablation ViTs the CLS token is isolated, so it cannot act as a global shortcut, and the
classifier reads mean-pooled patch tokens. The unit tests verify that, after one block, perturbing the
corner patch changes exactly 4 patch tokens in the local model and all 196 in the global model.

H1 is supported only if the global-attention model wins in the clean ablation as well as in the
cross-architecture pairs, and its advantage shrinks under periphery occlusion. Recall depends on
the decision threshold and class weights, so `summarize_results.py` also reports threshold-free
PR-AUC. For each pair it gives a paired t-test over seeds (T = c̄·√K / s, df = K − 1) and a paired
bootstrap 95% CI on the test set.

## 4. Outputs

```
results/classical/<model>/      cv_results.csv, best.json, {validation,test}_metrics.json, *_per_class.csv
results/deep/<model>/seed<k>/   run.json, history.csv, checkpoint.pt, {validation,test}_metrics.json, ...
results/summary/                main_table.csv, per_class_recall.csv, h1_tests.csv, occlusion_summary.csv,
                                attention_distance_summary.csv, figures/*.png
```

Checkpoints and per-image predictions are ignored by Git; the metric files are small and can be committed.

## Verification status

Every script was run end to end on a small synthetic dataset with the same HDF5 and feature schema,
using randomly initialized weights on CPU. The local-attention unit tests pass. No result on the real
Galaxy10 data has been produced yet.

## 5. Follow-up experiments: remaining confounders of H1

The first round left three alternative explanations open. `configs/extra_runs.txt` (14 GPU runs, about
1 hour) and `analyze_extra.py` test them:

| Open question | Experiment | Output in `results/summary/extra/` |
| --- | --- | --- |
| Were runs stopped before convergence? Several ViT runs peaked at the 20-epoch cap | Retrain the global/local ablation pair for up to 30 epochs (patience 8), 3 seeds | `ep30_models.csv`, `ep30_h1_tests.csv` |
| Did the shared lr = 1e-4 favour one architecture? | lr ∈ {3e-5, 1e-4, 3e-4} for the four pretrained models (seed 0), best chosen on validation macro F1 | `lr_sweep.csv`, `lr_selected.csv`, `lr_sweep.png` |
| Does global attention help on nearby, large galaxies, where outer structure spans more pixels? | Split test images into redshift tertiles and compare Disturbed/Merging recall; paired bootstrap per stratum | `redshift_strata.csv`, `redshift_tests.csv`, `redshift_strata.png` |

```bash
nohup bash scripts/run_extra.sh > logs/extra.log 2>&1 &
```

Redshift is used only to stratify the analysis; it is never a model input. Test images with a missing or
non-positive redshift are excluded from the stratified analysis.
