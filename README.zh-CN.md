# 星系形态分类（Galaxy Morphology Classification）

[English](README.md)

CPTS 570 机器学习课程期末项目（Washington State University，2026 年秋季），作者 **Zhongyan Zhang**。

在十类星系图片数据集 Galaxy10 DECaLS 上，比较基于手工特征（handcrafted features）的传统分类器、从头训练的 CNN，以及预训练的 CNN 和视觉变换器（vision transformers）；并检验**全局自注意力（global self-attention）**是否特别有助于由延展结构定义的两个类别：受扰动星系（*Disturbed*）和并合星系（*Merging*）。

**当前进度：已完成。** 全部实验已在真实数据上完成（每个深度模型 3 个随机种子），下面所有数字都来自 [`results/`](results/) 中的文件。

* 📄 **最终报告（NeurIPS 格式）：** [docs/report/Zhang_CPTS570_final_report.pdf](docs/report/Zhang_CPTS570_final_report.pdf)（LaTeX 源码见 [docs/report/latex/](docs/report/latex/)）
* 📊 **结果与演示笔记本：** [notebooks/03_results_demo.ipynb](notebooks/03_results_demo.ipynb)
* 🔮 **预测演示：** [predict.py](predict.py)

## 主要结果

测试集共 2,646 张图片。深度模型为种子 0、1、2 的平均值 ± 标准差；传统模型在训练集上做 5 折网格搜索后拟合一次。

| 模型 | 类型 | 参数量 | Macro F1 | 准确率 | Disturbed 召回率 | Merging 召回率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| k-NN | 手工特征 | – | 0.484 | 0.528 | 0.167 | 0.449 |
| 逻辑回归 | 手工特征 | – | 0.612 | 0.641 | 0.364 | 0.703 |
| 随机森林 | 手工特征 | – | 0.623 | 0.649 | 0.253 | 0.823 |
| RBF SVM | 手工特征 | – | 0.642 | 0.676 | 0.210 | 0.750 |
| XGBoost | 手工特征 | – | 0.665 | 0.690 | 0.352 | 0.801 |
| 从头训练 CNN | CNN（无预训练） | 2.4M | 0.781 ± 0.072 | 0.803 | 0.451 | 0.864 |
| ResNet-50 | CNN | 23.5M | 0.807 ± 0.002 | 0.828 | 0.523 | 0.835 |
| **ConvNeXt-T** | CNN | 27.8M | **0.851 ± 0.000** | **0.870** | **0.595** | **0.912** |
| ViT-S/16 | 变换器，全局注意力 | 21.7M | 0.836 ± 0.004 | 0.857 | 0.533 | 0.896 |
| Swin-T | 变换器，窗口注意力 | 27.5M | 0.837 ± 0.003 | 0.858 | 0.568 | 0.901 |
| ViT-S 全局（消融） | 同一 ViT，全局 | 21.7M | 0.831 ± 0.005 | 0.851 | 0.547 | 0.873 |
| ViT-S 局部 3×3（消融） | 同一 ViT，3×3 窗口 | 21.7M | 0.828 ± 0.004 | 0.845 | 0.523 | 0.867 |

完整表格（含平衡准确率、macro ROC-AUC 和 PR-AUC）：[results/summary/main_table.csv](results/summary/main_table.csv)。

**RQ1：深度模型 vs. 传统模型。** 所有深度模型都优于所有传统模型。ConvNeXt-T 的 macro F1 比 XGBoost 高 **+0.19**；召回率提升最大的是由内部结构定义的类别（棒旋星系 0.55 → 0.89，松散旋涡 0.49 → 0.77，*Disturbed* 0.35 → 0.59）。*Disturbed* 对所有模型都是最难的类别。

**H1：全局注意力是否有助于 *Disturbed* / *Merging*？** 结果不支持。
* ViT-S/16 在 *Disturbed* PR-AUC（+0.10）和 *Merging* 召回率（+0.06）上显著优于 ResNet-50（配对 t 检验 p < 0.05 **且** 95% bootstrap 置信区间不含 0），但这一比较改变的不只是注意力。
* Swin-T 在所有 H1 指标上都没有超过 ConvNeXt-T；ResNet-50 调好学习率后与 ViT-S/16 持平（macro F1 0.841 vs. 0.840）。
* **干净消融**：同一个预训练 ViT，只改变注意力范围（全局 vs. 3×3 局部），其他完全相同：4 个 H1 指标中 **0 个**显著，训练到 30 个 epoch 后仍然如此；而注意力距离确实从约 6 个 patch 降到约 1 个 patch。

检验结果：[results/summary/h1_tests.csv](results/summary/h1_tests.csv)；补充检查（学习率扫描、30 个 epoch、红移分层、模型规模、遮挡实验）：[results/summary/extra/](results/summary/extra/) 及 [docs/TRAINING.md 第 5 节](docs/TRAINING.md)。

## 演示（Demo）

**1. 查看全部结果（无需 GPU 和数据）。** 直接在 GitHub 上打开已执行的 [notebooks/03_results_demo.ipynb](notebooks/03_results_demo.ipynb)，或在本地运行：

```bash
pip install pandas matplotlib jupyter
jupyter notebook notebooks/03_results_demo.ipynb
```

**2. 用训练好的模型对星系图片分类。**

```bash
python predict.py --run results/deep/convnext_t/seed0 --n 8            # 随机 8 张测试图：预测类别 vs. 真实类别
python predict.py --run results/deep/convnext_t/seed0 --image my.png   # 自己的彩色星系图
```

程序会打印前 3 个类别及概率，并把图保存到 `results/demo/`。它需要运行目录中的模型权重 `checkpoint.pt`（由 `train_deep.py` 生成，每个模型约 100 MB，**不在 GitHub 上**）；使用测试图时还需要 `data/raw/` 中的 Galaxy10 HDF5 文件。任何运行目录都可以，例如 `results/deep/vit_s16/seed1` 或 `results/deep/vit_s16_local3/seed0`。

## 复现实验

从 [Zenodo](https://zenodo.org/records/10845026) 下载 `Galaxy10_DECals_NoDuplicated.h5` 放到 `data/raw/`（无需再解压）。安装与 GPU 匹配的 CUDA 版 PyTorch 后：

```bash
pip install -r requirements-models.txt
bash scripts/setup_and_check.sh                                       # 环境与数据检查

# CPU：手工特征，然后 5 个传统模型（5 折网格搜索）
nohup bash scripts/run_cpu_phase.sh > logs/cpu_phase.log 2>&1 &

# GPU：7 个模型 x 3 个种子（configs/deep_runs.txt 第 1-21 行），依次运行
nohup bash scripts/run_gpu_phase.sh 1 21 > logs/gpu_phase.log 2>&1 &
nohup bash scripts/run_gpu_phase.sh 22 27 > logs/gpu_size.log 2>&1 &        # 规模对照：ResNet-18 / ViT-Ti，3 个种子

# 分析：遮挡、注意力距离、汇总表和 H1 检验 -> results/summary/
bash scripts/run_analysis.sh 'seed*'

# 补充检查：学习率扫描、30 epoch 消融、红移分层 -> results/summary/extra/
nohup bash scripts/run_extra.sh > logs/extra.log 2>&1 &
```

也可以单独运行一次训练，例如 `python train_deep.py --model vit_s16_local3 --seed 0`。在我们的工作站（一块 NVIDIA RTX PRO 4500 GPU）上，每个预训练模型运行 1–6 分钟，全部实验约需几个小时。命令、超参数网格、Kamiak（Slurm）脚本和 H1 设计见 [docs/TRAINING.md](docs/TRAINING.md)。

## 研究问题

- **RQ1：** 从基于手工特征的传统模型，到从头训练的 CNN 和微调的预训练模型，分类效果如何变化？在哪些类别上变化最大？
- **H1：** 全局注意力模型在 *Disturbed* 和 *Merging* 上的召回率 / PR-AUC 是否高于可比的局部模型（CNN、窗口注意力）？
- 模型容易混淆哪些类别？（*Disturbed* 最常被预测为松散旋涡星系 *Unbarred Loose Spiral*。）
- 按类别加权训练能否改善少数类别？（对传统模型：提高了 *Disturbed* 召回率，但 macro F1 略有下降。）

## 比较的模型

| 类型 | 模型 |
| --- | --- |
| 基于手工特征 | 多项逻辑回归、k 近邻（kNN）、RBF 支持向量机、随机森林、XGBoost |
| 从头训练的 CNN | 包含五个卷积块的自定义网络 |
| 预训练 CNN（ImageNet-1k） | ResNet-50、ConvNeXt-Tiny（规模对照：ResNet-18） |
| 预训练视觉变换器（ImageNet-1k） | ViT-Small/16、Swin-Tiny（规模对照：ViT-Tiny/16） |
| H1 消融 | ViT-Small/16 的全局注意力 vs. 3×3 局部注意力掩码 |

## 评价规则

主要指标是测试集 macro F1，同时报告准确率、平衡准确率、macro ROC-AUC、各类召回率和各类 PR-AUC。所有模型选择只用训练集交叉验证（传统模型）或验证集（深度模型）；测试集只用于给最终模型打分。每个深度模型用种子 0、1、2 各运行一次。

交叉验证时，把**原始描述量**传给 `galaxy_features.py` 中的 `make_model_pipeline(estimator)`，并把整个管道放进 `GridSearchCV`，使缺失值填补、标准化和 PCA 在每一折中重新拟合，避免数据泄漏。

## 流程细节

### 数据准备（data preparation）

核对原始文件的校验值（checksum）、图片尺寸、数据类型（data types）及类别标注（class labels），检查异常图片和重复图片，并保存排除原因。

共排除 20 张图片：1 张所有像素值相同的图片、17 张冗余截图，以及 2 张相互重叠但类别标注冲突的图片。最终保留 17,655 张。原始文件保持不变，排除决定记录在样本清单（sample manifest）中。重复筛查有范围限制，不能保证所有重复情况均已消除。

所有方法必须使用同一份固定数据划分（data split）：

| 用途 | 图片数 | 原始行号文件（original-row index file） |
| --- | ---: | --- |
| 训练集（training set） | 12,359 | [train_indices.json](metadata/data_v1/train_indices.json) |
| 验证集（validation set） | 2,650 | [validation_indices.json](metadata/data_v1/validation_indices.json) |
| 测试集（test set） | 2,646 | [test_indices.json](metadata/data_v1/test_indices.json) |

比例约为 70/15/15，随机种子（random seed）为 42。上述文件保存的是从 0 开始的原始行号（original row indices），图片仍从同一个原始文件读取，没有复制成三个图片文件夹。

完整记录见[数据说明](docs/DATA.md)，逐张图片的保留、排除及划分记录见 [sample_manifest.csv](metadata/data_v1/sample_manifest.csv)。

### 探索性数据分析（EDA）

已生成七张图，涵盖类别数量、每类图片示例、类别平均图片、像素强度、图片通道差异，以及红移（redshift）和像素尺度（pixel scale）。所有基于图片的统计和示例选择只使用训练集（training set）；全体类别数量来自固定的样本清单（sample manifest）。每类使用固定随机种子（random seed）选取四张示例图片。

最多的类别有 2,640 张图片，最少的只有 333 张，相差约 7.93 倍。这种类别不平衡（class imbalance）意味着整体准确率（accuracy）可能掩盖少数类别的问题。图片中的邻近天体、背景和目标大小差异，也可能影响整张图片的统计值。

这些图描述数据特点，没有给出分类性能结论。记录见[探索性分析](docs/eda/README.md)，执行过程见 [01_exploration.ipynb](notebooks/01_exploration.ipynb)。

### 手工特征工程（handcrafted feature engineering）

已为全部 17,655 张保留图片提取颜色统计、形态代理量（morphology proxies）、形状描述量（shape descriptors）、质量标记（quality flags），以及方向梯度直方图（Histogram of Oriented Gradients, HOG）。

每张图片有 54 个数值及质量描述量、1,764 个原始纹理特征（texture features）。缺失值填补（imputation）、标准化（standardization）及主成分分析（Principal Component Analysis, PCA）只从训练数据学习处理参数，将纹理部分压缩为 64 个分量，最终得到每张图片 118 个输入特征（input features）。

- 类别标注（class labels）、原始行号（original row indices）、红移（redshift）、像素尺度（pixel scale）和天空坐标（sky coordinates）均不作为输入特征（input features）。
- 训练图片中没有出现无法计算的数值描述量；2,082 张图片的目标掩膜（target masks）触及预设检测边界，占 16.85%。
- 固定的 64 个主成分（principal components）保留了标准化纹理数据方差（variance）的 42.03%。这是预先固定的设置，尚未通过分类实验确定效果。
- 形态代理量（morphology proxies）来自显示合成图（display composites），不是经过天文标定的物理测量。
- 训练特征的统一流形逼近与投影（Uniform Manifold Approximation and Projection, UMAP）只用于观察二维分布，没有使用类别标注（class labels）参与拟合（fitting），不能作为分类性能证据。预训练表示（pretrained representations）的统一流形逼近与投影（UMAP）尚未完成。

记录见[特征说明](docs/features/README.md)、[固定配置](configs/features_v1.json)和 [02_handcrafted_features.ipynb](notebooks/02_handcrafted_features.ipynb)。

## 在本地运行

使用 Python 3.12。先从 [Zenodo](https://zenodo.org/records/10845026) 下载 `Galaxy10_DECals_NoDuplicated.h5`，放入 `data/raw/`。以下命令均在项目根目录执行。

检查原始文件与已保存的数据划分（data split）：

```powershell
python -m pip install -r requirements-data.txt
python check_data.py
python validate_data_preparation.py
```

`check_data.py` 检查未修改的原始文件，因此仍会报告已记录的原始问题。`validate_data_preparation.py` 检查清理记录、原始文件校验值（checksum）和固定数据划分（data split），包括是否完整、是否互不重叠，以及已知重复候选（duplicate candidates）是否跨越不同划分。

重新生成探索性分析（EDA）：

```powershell
python -m pip install -r requirements-eda.txt
python eda.py
python validate_eda.py
```

提取并检查手工特征（handcrafted features）：

```powershell
python -m pip install -r requirements-features.txt
python build_features.py
python validate_features.py
```

运行现有检查用例（test cases）：

```powershell
python -m unittest discover -s tests -v
```

特征提取（feature extraction）会处理全部保留图片，耗时取决于机器配置。

`prepare_data.py` 用于重建筛查和清理过程，默认拒绝覆盖已经完成的固定版本。若要重新检查，应使用新的输出和缓存目录（cache directories），先执行 `--scan-only`，记录复核决定后再执行 `--finalize`；具体说明见[数据记录](docs/DATA.md)。

## 文件位置

| 路径 | 内容 |
| --- | --- |
| `data/raw/` | 原始图片文件，仅保存在本地 |
| `metadata/data_v1/` | 固定数据划分（data split）、样本清单（sample manifest）、清理决定及校验记录 |
| `data/processed/preparation_v1/` | 本地缩略图缓存（thumbnail cache）及图片复核表 |
| `docs/eda/` | 探索性分析（EDA）的图表、统计表和解释 |
| `data/processed/eda_v1/` | 本地逐张图片诊断（per-image diagnostics）及缓存数组（cached arrays） |
| `docs/features/` | 特征提取（feature extraction）的方法、诊断图和限制 |
| `metadata/features_v1/` | 特征定义、处理配置、拟合行号（fit indices）及校验记录 |
| `data/processed/features_v1/` | 本地特征矩阵（feature matrices）及预处理器（preprocessor） |
| `notebooks/` | 已执行的交互式笔记本；[03_results_demo.ipynb](notebooks/03_results_demo.ipynb) 展示全部结果和预测演示 |
| `results/` | 已提交的结果：`summary/`（报告表格、H1 检验、图）、`deep/<model>/seed<k>/`（每次运行的配置、训练记录和指标）、`classical/` |
| `docs/report/` | 最终报告（PDF）及其 LaTeX 源码 |
| [predict.py](predict.py) | 命令行预测演示 |
| [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md) | 计划方法、评价指标（metrics）、目标和待定事项 |
| [docs/ENVIRONMENT_PLAN.md](docs/ENVIRONMENT_PLAN.md) | 运行环境和计算资源计划 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 协作与实验记录约定 |
| [.github/ISSUE_TEMPLATE](.github/ISSUE_TEMPLATE) | 任务和实验模板 |
| [.gitignore](.gitignore) | 本地环境、密钥、数据、模型产物（model artifacts）及 `AGENTS.md` 的忽略规则（ignore rules） |

`metadata/data_v1/` 中的 `review_decisions.json` 记录排除决定和复核来源；`summary.json` 记录数量、随机种子（random seed）、文件哈希值（file hashes）和筛查限制。

`data/processed/features_v1/` 中的 `raw_features.npz` 保存原始描述量（raw descriptors）；`train_features.npz`、`validation_features.npz`、`test_features.npz` 保存各部分已经处理的 118 维特征（features）。类别和原始行号另存，不包含在输入数组 `X` 中。标量特征表（scalar feature table）中的 `original_index`、`label` 和 `split` 同样只是附带信息，不是模型输入。

原始数据、大型矩阵和本地运行环境由 `.gitignore` 排除，不会随代码上传。小型配置、记录和整理后的图表保存在版本控制（version control）中。

## 作者

Zhongyan Zhang，Washington State University。

## 数据来源与许可

数据来自 Leung 和 Bovy 整理的 [Galaxy10 DECaLS](https://zenodo.org/records/10845026)，图片来自 DESI Legacy Imaging Surveys，类别标注（class labels）来自 Galaxy Zoo。数据采用知识共享署名 4.0 国际许可（Creative Commons Attribution 4.0 International, CC BY 4.0）；说明见[数据记录](docs/DATA.md)。项目尚未选择软件许可证（software license）。

本项目使用的去重版文件有 17,675 张图片，不能套用原始发布版的 17,736 张；清理后用于比较的是 17,655 张。

研究计划以 2026 年 10 月 7 日修订的提案及老师对提案的反馈为基础。
