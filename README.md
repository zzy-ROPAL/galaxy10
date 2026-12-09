# Galaxy Morphology Classification

CPTS 570 Machine Learning final project (Washington State University, Fall 2026) by **Zhongyan Zhang**.

We compare classical classifiers on handcrafted features, a CNN trained from scratch, and pretrained CNNs and vision transformers on the ten-class Galaxy10 DECaLS image data set, and test whether **global self-attention** specifically helps the two classes defined by extended structure, *Disturbed* and *Merging*.

**Status: complete.** All experiments have been run on the real data (3 seeds per deep model) and every number below comes from the files in [`results/`](results/).

* 📄 **Final report (NeurIPS format):** [docs/report/Zhang_CPTS570_final_report.pdf](docs/report/Zhang_CPTS570_final_report.pdf) (LaTeX source in [docs/report/latex/](docs/report/latex/))
* 🎤 **Presentation slides:** [docs/report/Zhang_CPTS570_slides.pptx](docs/report/Zhang_CPTS570_slides.pptx)
* 📊 **Results + demo notebook:** [notebooks/03_results_demo.ipynb](notebooks/03_results_demo.ipynb)
* 🔮 **Prediction demo:** [predict.py](predict.py)

## Main results

Test set (2,646 images). Deep models: mean ± sd over seeds 0, 1, 2; classical models: one fit after 5-fold grid search on the training set.

| Model | Family | Params | Macro F1 | Accuracy | Disturbed recall | Merging recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| k-NN | handcrafted features | – | 0.484 | 0.528 | 0.167 | 0.449 |
| Logistic regression | handcrafted features | – | 0.612 | 0.641 | 0.364 | 0.703 |
| Random forest | handcrafted features | – | 0.623 | 0.649 | 0.253 | 0.823 |
| RBF SVM | handcrafted features | – | 0.642 | 0.676 | 0.210 | 0.750 |
| XGBoost | handcrafted features | – | 0.665 | 0.690 | 0.352 | 0.801 |
| Scratch CNN | CNN (no pretraining) | 2.4M | 0.781 ± 0.072 | 0.803 | 0.451 | 0.864 |
| ResNet-50 | CNN | 23.5M | 0.807 ± 0.002 | 0.828 | 0.523 | 0.835 |
| **ConvNeXt-T** | CNN | 27.8M | **0.851 ± 0.000** | **0.870** | **0.595** | **0.912** |
| ViT-S/16 | transformer, global attention | 21.7M | 0.836 ± 0.004 | 0.857 | 0.533 | 0.896 |
| Swin-T | transformer, window attention | 27.5M | 0.837 ± 0.003 | 0.858 | 0.568 | 0.901 |
| ViT-S global (ablation) | same ViT, global | 21.7M | 0.831 ± 0.005 | 0.851 | 0.547 | 0.873 |
| ViT-S local 3×3 (ablation) | same ViT, 3×3 window | 21.7M | 0.828 ± 0.004 | 0.845 | 0.523 | 0.867 |

Full table: [results/summary/main_table.csv](results/summary/main_table.csv) (also balanced accuracy, macro ROC-AUC and PR-AUC).

**RQ1 – deep vs. classical.** Every deep model beats every classical model. ConvNeXt-T improves macro F1 by **+0.19** over XGBoost; the largest recall gains are on classes defined by internal structure (barred spiral 0.55 → 0.89, loose spiral 0.49 → 0.77, *Disturbed* 0.35 → 0.59). *Disturbed* remains the hardest class for every model.

**H1 – does global attention help *Disturbed* / *Merging*?** Not supported.
* ViT-S/16 beats ResNet-50 on *Disturbed* PR-AUC (+0.10) and *Merging* recall (+0.06), both significant (paired t-test p < 0.05 **and** 95 % bootstrap CI excluding 0) — but this comparison changes much more than attention.
* Swin-T does not beat ConvNeXt-T on any H1 metric, and ResNet-50 matches ViT-S/16 (0.841 vs. 0.840 macro F1) once its learning rate is tuned.
* **Clean ablation** — the same pretrained ViT with global vs. 3×3 local attention, everything else identical: **0 of 4** H1 differences significant, also after training for 30 epochs, although attention distance drops from ~6 patches to ~1 patch.

Tests: [results/summary/h1_tests.csv](results/summary/h1_tests.csv); follow-up checks (learning-rate sweep, 30 epochs, redshift strata, model size, occlusion): [results/summary/extra/](results/summary/extra/) and [docs/TRAINING.md §5](docs/TRAINING.md).

## Demo

**1. See all results (no GPU, no data needed).** Open [notebooks/03_results_demo.ipynb](notebooks/03_results_demo.ipynb) on GitHub (already executed), or run it locally:

```bash
pip install pandas matplotlib jupyter
jupyter notebook notebooks/03_results_demo.ipynb
```

**2. Classify galaxy images with a trained model.**

```bash
python predict.py --run results/deep/convnext_t/seed0 --n 8            # 8 random test images: predicted vs. true class
python predict.py --run results/deep/convnext_t/seed0 --image my.png   # your own colour cutout
```

It prints the top-3 classes with probabilities and saves a figure to `results/demo/`. It needs the trained weights `checkpoint.pt` in the run folder, which `train_deep.py` writes but which are **not on GitHub** (about 100 MB per model), and, for test images, the Galaxy10 HDF5 file in `data/raw/`. Any run folder works, e.g. `results/deep/vit_s16/seed1` or `results/deep/vit_s16_local3/seed0`.

## Reproduce the experiments

Download `Galaxy10_DECals_NoDuplicated.h5` from [Zenodo](https://zenodo.org/records/10845026) into `data/raw/` (the file is not unzipped further). Install PyTorch with the CUDA build for your GPU, then:

```bash
pip install -r requirements-models.txt
bash scripts/setup_and_check.sh                                       # environment + data checks

# CPU track: handcrafted features, then the five classical models (5-fold grid search)
nohup bash scripts/run_cpu_phase.sh > logs/cpu_phase.log 2>&1 &

# GPU track: 7 models x 3 seeds (lines 1-21 of configs/deep_runs.txt), one run at a time
nohup bash scripts/run_gpu_phase.sh 1 21 > logs/gpu_phase.log 2>&1 &
nohup bash scripts/run_gpu_phase.sh 22 27 > logs/gpu_size.log 2>&1 &        # size control: ResNet-18 / ViT-Ti, 3 seeds

# analysis: occlusion, attention distance, summary tables and H1 tests -> results/summary/
bash scripts/run_analysis.sh 'seed*'

# follow-up checks: LR sweep, 30-epoch ablation, redshift strata -> results/summary/extra/
nohup bash scripts/run_extra.sh > logs/extra.log 2>&1 &
```

A single run can also be started directly, e.g. `python train_deep.py --model vit_s16_local3 --seed 0`. On our workstation (one NVIDIA RTX PRO 4500 GPU) a pretrained run takes 1–6 minutes and the whole study takes a few hours. Commands, grids, Kamiak (Slurm) scripts and the H1 design are documented in [docs/TRAINING.md](docs/TRAINING.md).

## Research questions

- **RQ1:** How does performance change from classical models on handcrafted features to a scratch CNN and fine-tuned pretrained models, and for which classes?
- **H1:** Do global-attention models achieve higher recall / PR-AUC on *Disturbed* and *Merging* galaxies than comparable local models (CNNs, window attention)?
- Which classes do the models confuse? (*Disturbed* is most often predicted as *Unbarred Loose Spiral*.)
- Does class-weighted training help minority classes? (For classical models it raises *Disturbed* recall but slightly lowers macro F1.)

## Models compared

| Family | Models |
| --- | --- |
| Handcrafted features | Multinomial logistic regression; k-nearest neighbors (kNN); RBF support vector machine; random forest; XGBoost |
| CNN trained from scratch | Custom network with five convolutional blocks |
| Pretrained CNNs (ImageNet-1k) | ResNet-50; ConvNeXt-Tiny (size control: ResNet-18) |
| Pretrained vision transformers (ImageNet-1k) | ViT-Small/16; Swin-Tiny (size control: ViT-Tiny/16) |
| H1 ablation | ViT-Small/16 with global vs. 3×3 local attention mask |

## Evaluation rules

Macro F1 on the test set is the primary metric, with accuracy, balanced accuracy, macro ROC-AUC, per-class recall and per-class PR-AUC also reported. All model selection used training-set cross-validation (classical) or the validation set (deep); the test set was only used to score the final models. Each deep model was run with seeds 0, 1 and 2.

For cross-validation, pass **raw descriptors** to `make_model_pipeline(estimator)` in `galaxy_features.py` and put the entire pipeline inside `GridSearchCV`, so that imputation, scaling and PCA are refitted in each fold (no leakage).

## Pipeline details

### Data preparation

Checked the source checksum, image dimensions, data types, and class labels; screened for unusable images and duplicates; and recorded exclusion reasons.

Excluded 20 images: one constant image, 17 redundant cutouts, and two overlapping cutouts with conflicting class labels. The retained dataset contains 17,655 images. The raw file is unchanged, and exclusions are recorded in the sample manifest. Duplicate screening has documented limits and cannot guarantee that every duplicate has been removed.

All models must use the same frozen split:

| Partition | Images | Original-row index file |
| --- | ---: | --- |
| Training | 12,359 | [train_indices.json](metadata/data_v1/train_indices.json) |
| Validation | 2,650 | [validation_indices.json](metadata/data_v1/validation_indices.json) |
| Test | 2,646 | [test_indices.json](metadata/data_v1/test_indices.json) |

The proportions are approximately 70/15/15, with random seed 42. These files contain zero-based row indices into the unchanged raw file. Images are read from that single file rather than copied into three image folders.

See [the data record](docs/DATA.md) for details and [sample_manifest.csv](metadata/data_v1/sample_manifest.csv) for each image's inclusion, exclusion, and partition assignment.

### Exploratory data analysis

Produced seven figures covering class counts, image examples, class-average images, stored-pixel intensity, stored-channel differences, redshift, and pixel scale. All image-derived statistics and gallery selections use training images only; full retained class counts come from the frozen sample manifest. Four examples per class were selected using a fixed random seed.

The largest class contains 2,640 images and the smallest 333, a ratio of about 7.93:1. Overall accuracy can therefore hide poor minority-class performance. Neighboring sources, background, and differences in target size can also affect whole-image statistics.

These figures describe the data and do not establish classification performance. See [the exploratory record](docs/eda/README.md) and the executed walkthrough in [01_exploration.ipynb](notebooks/01_exploration.ipynb).

### Handcrafted features

Extracted stored-channel statistics, morphology proxies, shape descriptors, quality flags, and Histogram of Oriented Gradients (HOG) from all 17,655 retained images.

Each image has 54 scalar/quality descriptors and 1,764 raw texture features. Imputation, standardization, and Principal Component Analysis (PCA) learn their parameters from training rows only. PCA reduces the texture block to 64 components, giving 118 processed inputs per image.

- Class labels, original row indices, redshift, pixel scale, and sky coordinates are excluded from input features.
- Training rows have zero undefined scalar entries; 2,082 target masks touch the fixed detection boundary, or 16.85% of training images.
- The fixed 64 principal components retain 42.03% of standardized training texture variance. This setting was chosen in advance and has not been evaluated through classification experiments.
- Morphology proxies are derived from display composites, not calibrated astronomical measurements.
- Uniform Manifold Approximation and Projection (UMAP) of training features is used only to inspect a two-dimensional distribution. Labels do not enter fitting, and the projection is not evidence of classification performance.

See [the feature record](docs/features/README.md), [fixed configuration](configs/features_v1.json), and [02_handcrafted_features.ipynb](notebooks/02_handcrafted_features.ipynb).

## Run locally

Use Python 3.12. Download `Galaxy10_DECals_NoDuplicated.h5` from [Zenodo](https://zenodo.org/records/10845026) and place it under `data/raw/`. Run the following commands from the repository root.

Check the raw file and saved split:

```powershell
python -m pip install -r requirements-data.txt
python check_data.py
python validate_data_preparation.py
```

`check_data.py` audits the unchanged raw file and will still report its recorded issues. `validate_data_preparation.py` checks cleaning records, the source checksum, and the frozen split, including complete/disjoint membership and separation of known duplicate candidates.

Rebuild exploratory analysis:

```powershell
python -m pip install -r requirements-eda.txt
python eda.py
python validate_eda.py
```

Extract and check handcrafted features:

```powershell
python -m pip install -r requirements-features.txt
python build_features.py
python validate_features.py
```

Run the existing test cases:

```powershell
python -m unittest discover -s tests -v
```

Feature extraction processes every retained image; runtime depends on the machine.

`prepare_data.py` rebuilds screening and preparation and refuses to overwrite a completed frozen version. To review again, use new output/cache directories, run `--scan-only`, record review decisions, and then run `--finalize`; see [the data record](docs/DATA.md).

## File locations

| Path | Contents |
| --- | --- |
| `data/raw/` | Raw image file, kept locally |
| `metadata/data_v1/` | Frozen split, sample manifest, cleaning decisions, and validation records |
| `data/processed/preparation_v1/` | Local thumbnail cache and visual review sheets |
| `docs/eda/` | Exploratory figures, aggregate tables, and interpretations |
| `data/processed/eda_v1/` | Local per-image diagnostics and cached arrays |
| `docs/features/` | Feature methods, diagnostic figures, and limitations |
| `metadata/features_v1/` | Feature definitions, configuration, fit indices, and validation records |
| `data/processed/features_v1/` | Local feature matrices and fitted preprocessor |
| `notebooks/` | Executed notebooks; [03_results_demo.ipynb](notebooks/03_results_demo.ipynb) shows all results and the prediction demo |
| `results/` | Committed metrics: `summary/` (report tables, H1 tests, figures), `deep/<model>/seed<k>/` (per-run config, history, metrics), `classical/` |
| `docs/report/` | Final report (PDF), presentation slides (PPTX) and the report's LaTeX source |
| [predict.py](predict.py) | Command-line prediction demo |
| [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md) | Planned methods, metrics, targets, and open decisions |
| [docs/ENVIRONMENT_PLAN.md](docs/ENVIRONMENT_PLAN.md) | Environment and compute plans |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Collaboration and experiment-recording conventions |
| [.github/ISSUE_TEMPLATE](.github/ISSUE_TEMPLATE) | Task and experiment templates |
| [.gitignore](.gitignore) | Exclusions for local environments, secrets, datasets, model artifacts, and `AGENTS.md` |

Under `metadata/data_v1/`, `review_decisions.json` records exclusions and review provenance; `summary.json` records counts, seed, file hashes, and screening limits.

Under `data/processed/features_v1/`, `raw_features.npz` contains raw descriptors; `train_features.npz`, `validation_features.npz`, and `test_features.npz` contain the processed 118-feature rows for each partition. Labels and original row indices are stored separately from the input array `X`. The scalar feature table's `original_index`, `label`, and `split` columns are also metadata, not model inputs.

Raw data, large matrices, and local environments are excluded by `.gitignore` and are not uploaded with the code. Small configurations, records, and curated figures are kept in version control.

## Author

Zhongyan Zhang, Washington State University.

## Data sources and licensing

Data come from [Galaxy10 DECaLS](https://zenodo.org/records/10845026), compiled by Leung and Bovy; images originate from DESI Legacy Imaging Surveys and class labels from Galaxy Zoo. The dataset is licensed under Creative Commons Attribution 4.0 International (CC BY 4.0); see [the data record](docs/DATA.md). No software license has been selected for this repository.

The selected deduplicated file contains 17,675 images, distinct from the original release's 17,736; cleaning retains 17,655 for comparison.

The research plan follows the revised proposal dated October 7, 2026, and the instructor's feedback on it.
