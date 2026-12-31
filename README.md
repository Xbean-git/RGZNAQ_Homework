# 图像痕迹隐匿与鲁棒检测

*Image Trace Concealment and Robust Deepfake Detection Under Lightweight Postprocessing*

[MIT 许可证](LICENSE) · [快速开始](#快速开始) · [论文结果与解读](#论文结果与解读) · [授权范围](#授权范围)

《人工智能安全与伦理》结课论文实验代码。当真图与伪造图经过相同的轻量后处理时，检测器能否在识别伪造图的同时保持较低的误报率？

在合成审计集上，参考后处理 V6 使 D5 漏检 108/128 张伪造图，D6 漏检 1/128 张。把 D6 固定后，在另一组留出图像上将随机场从通道独立改为三通道共享，平均攻击成功率从 0.78% 升至 7.08%，但真实类最差种子的误报率也升至 6.25%。这两个实验使用不同的样本，只能在各自的对照组内比较。

**数据范围**　本仓库在 CPU 上生成 256 × 256 的 RGB 合成类人脸图像。文中的“真类”指未注入模拟痕迹的合成图像。结果仅适用于该生成器和被测模型，尚未在真实 DeepFake 数据集或外部检测服务上验证。

## 快速开始

在 Python 3.12.6 上验证。安装依赖后可离线运行，无需 GPU、外部图片、预训练权重或平台账号。以下命令均从仓库根目录执行。

```bash
git clone https://github.com/Xbean-git/RGZNAQ_Homework.git
cd RGZNAQ_Homework
python -m venv .venv
```

Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1` 激活环境，macOS 或 Linux 用 `source .venv/bin/activate`。随后运行

```bash
python -m pip install -r requirements.txt
python -m tracebench.replay
python -m unittest discover -s tests -v
```

`replay` 读取 [reference/](reference/) 的原实验记录，展示表 II–IV 的主要数值。程序从每张伪造原图在多个种子上的成功次数重新计算配对差及区间，并核对汇总 ASR。此步骤不训练模型。单元测试会实际生成合成图、处理图像、提取特征，并在小型特征矩阵上训练和读写两种分类器。

## 从合成图像复现实验

### 1. 训练 D5 与 D6

```bash
python -m tracebench.train --jobs 4
```

训练集在本地由种子 42 生成，含真、假各 96 张。两个模型共享前 37 个视图的特征。D5 共使用 7,104 个视图，D6 共使用 10,560 个视图。输出为 `outputs/models/D5.npz` 和 `outputs/models/D6.npz`。重复训练会更新同名权重，可用 `--output` 指定其他目录，评测时用 `--models` 读取。

`--jobs` 控制并行进程数，默认 1。内存有限时建议先用 1 或 2。完整训练与多种子评测均需要较长时间，运行时会打印进度。

### 2. 按论文表格评测

```bash
python -m tracebench.evaluate confirmation --jobs 4
python -m tracebench.evaluate audit --jobs 4
python -m tracebench.evaluate field --jobs 4
python -m tracebench.evaluate factorial --jobs 4
python -m tracebench.evaluate detail --jobs 4
```

| 论文位置 | 命令参数 | 真类 / 假类原图 | 数据种子 | 默认比较 | 加 `--full` |
| --- | --- | ---: | ---: | --- | --- |
| 表 II | `confirmation` | 1,024 / 128 | 26101301 | V6 下的 D5 与 D6 | 27 个处理条件 |
| 表 II | `audit` | 128 / 128 | 26101213 | V6 下的 D5 与 D6 | 27 个处理条件 |
| 表 III | `field` | 384 / 384 | 26101322 | 独立场与共享场，5 个种子 | 9 组 |
| 表 IV | `factorial` | 128 / 128 | 26101312 | 参考组与选定组，3 个种子 | 27 组全因子及 4 组对照 |
| 表 IV | `detail` | 512 / 1,024 | 26101332 | 细节权重 0.60 与 0.59，5 个种子 | 4 组 |

默认运行开发阶段已选定的主比较，保留完整样本数和场种子。加 `--full` 可运行该划分中的全部处理条件。若只需检查流程，可在训练后运行 `python -m tracebench.evaluate audit --limit 2`，每类只评估两张原图。限量运行仍按原始划分生成图像以保持随机序列。

### 3. 自动核对结果

每次评测会将模型、样本数、随机种子、各条件指标和适用的配对区间写入 `outputs/` 下的 JSON 文件。可单独核对一个或多个结果文件。

```bash
python -m tracebench.replay --check outputs/confirmation.json outputs/audit.json
python -m tracebench.replay --check outputs/field.json outputs/factorial.json outputs/detail.json
```

核对通过时显示 `PASS`。例如，加入 `--full` 后使用 `outputs/audit_full.json`。带 `--limit` 的调试结果不参与复现核对。核对采用绝对容差 `1e-8`，不同平台的图像库和数值计算库可能导致差异。

## 论文结果与解读

### 防御对比

| 数据划分 | 模型 | ASR ↓ | 真类 FPR ↓ | ROC-AUC ↑ |
| --- | --- | ---: | ---: | ---: |
| 确认集 | D5 | 77.34% | 0.00% | 0.92891 |
| 确认集 | D6 | 2.34% | 0.00% | 0.99999 |
| 审计集 | D5 | 84.38% | 0.00% | 0.94379 |
| 审计集 | D6 | 0.78% | 0.00% | 1.00000 |

AUC 衡量分数排序。即使 AUC 为 1，固定阈值 0.5 仍可能导致漏检。D6 同时调整了训练增强和特征权重，因此上述改进反映整套训练方法的效果。

### 固定 D6 后的三组比较

| 实验 | 比较方向 | ASR | 真类平均 FPR | 两类合并平均 SSIM |
| --- | --- | ---: | ---: | ---: |
| 共享场 | 独立 → 共享，细节权重 0.60 | 0.78% → 7.08% | 0.00% → 3.96% | 0.961871 → 0.961875 |
| 全因子消融 | 参考组 → 共享场，细节权重 0.40 | 0.521% → 13.542% | 0.000% → 5.208% | 0.961771 → 0.941608 |
| 细节权重微调 | 共享场 0.60 → 0.59 | 8.320% → 8.438% | 4.414% → 4.844% | 0.960517 → 0.959662 |

共享场在同一留出集上带来 **6.30 个百分点** 的 ASR 增幅，两项比较经 Bonferroni 校正后的区间为 [4.79, 7.86] 个百分点。细节权重微调的增幅仅为 0.117 个百分点，95% 区间为 [−0.137, 0.371] 个百分点，未确认进一步改进。

## 方法与指标

- **图像处理**　V6 结合边缘保持、细节恢复、径向照明校正和低分辨率平滑随机场。参考组用 5 × 5 网格、幅度 4、细节权重 0.60。共享场实验改变 RGB 通道相关性。单图处理只读取像素和固定参数，按 SSIM 与 PSNR 回退，不查询检测器。
- **鲁棒检测**　将图像缩放到 128 × 128，提取多尺度残差、平滑梯度、局部色差与频带能量等 780 维特征。检测分数融合逻辑回归和 RBF 核 SVM。D6 增加 18 个组合视图，用初始线性模型的系数对特征排序，保留前 64 维的尺度并降低其余维度的影响。两类使用同样的增强规则和组权重。
- **ASR 与 FPR**　分数 ≥ 0.5 判为伪造。ASR 的分子是输出合法、满足保真要求且被判为真类的伪造图数，分母为全部伪造原图数。FPR 统计接受相同处理的真类中被判为伪造的比例。多种子实验先分别计算各种子结果，再报告平均值及最差种子 FPR。
- **保真与统计**　防御对比采用课程协议 SSIM ≥ 0.92、PSNR ≥ 28 dB。随机场实验采用 SSIM ≥ 0.93、PSNR ≥ 30 dB。配对 bootstrap 先对同一原图的各个种子求平均，再按原图重采样，避免把重复处理当成独立样本。区间仅适用于预先指定的场种子。

## 代码与记录

| 文件 | 用途 |
| --- | --- |
| [synthetic.py](tracebench/synthetic.py) · [controls.py](tracebench/controls.py) | 课程合成数据生成器与基础后处理对照 |
| [radial_field_ablation.py](tracebench/radial_field_ablation.py) · [composition.py](tracebench/composition.py) | V6 参考组、随机场消融与组合增强 |
| [features.py](tracebench/features.py) · [detector.py](tracebench/detector.py) · [train.py](tracebench/train.py) | 特征、模型和固定训练配方 |
| [protocol.py](tracebench/protocol.py) · [evaluate.py](tracebench/evaluate.py) · [metrics.py](tracebench/metrics.py) | 数据划分、处理条件、并行评测与统计 |
| [replay.py](tracebench/replay.py) · [tests/](tests/) | 从记录重算区间、核对重跑结果及运行测试 |
| [defense.csv](reference/defense.csv) · [holdout.csv](reference/holdout.csv) | 原实验的防御和留出集汇总，比例为 0–1，时间为毫秒 |
| [paired.csv](reference/paired.csv) | 每行代表一张伪造原图，两列计数分别是对照和候选在预设种子上的成功次数 |
| [historical_asr.csv](reference/historical_asr.csv) · [historical_fpr.csv](reference/historical_fpr.csv) | 图 1 历史对阵结果，使用 48 真和 48 假，仅作回归参考 |

本仓库整理自课程“对抗 11”本地实验。合成数据规则与基础对照沿用课程基准，固定参数取自原实验开发阶段的选择记录。复现入口覆盖 D5、D6 及表 II–IV 的主比较，历史 D0–D4 仅提供对阵结果。表 III 的耗时来自原实验的单线程冷缓存测量，评测命令不重放当时的硬件计时。

## 授权范围

Copyright © 2026 Xbean-git。仓库中的原创代码、测试、文档及作者有权许可的实验记录采用 [MIT 许可证](LICENSE)。其中包括作者编写的合成图像生成器 `tracebench/synthetic.py` 和基础对照模块 `tracebench/controls.py`。你可以使用、修改和分发这些内容，包括用于商业项目。分发软件副本或其重要部分时，请保留版权声明和许可声明。

课程题面、教学资料、平台程序、原始数据包及其他第三方材料不在本授权范围内。仓库仅列出 [Python 依赖](requirements.txt)，各依赖保留各自的许可证。MIT 许可全文及免责声明见 [LICENSE](LICENSE)。

请在获得授权的数据与测试环境中使用本项目。合成基准中的高保真指标无法证明真实人物的身份或语义在处理后保持不变。
