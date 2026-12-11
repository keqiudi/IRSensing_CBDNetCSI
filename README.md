# 面向通感一体化的 WiFi 感知抗干扰设计：IRSensing 复现与 Preamble-CBDNet 创新代码

本代码仓库为《2026 计算机前沿技术》研究生课程期末提交代码，包含两部分完整实现：
1. **`Part1_IRSensing_Repro/`**：IEEE TMC 2025 论文 *Toward Integrated Sensing and Communication: Interference-Resistance Design for WiFi Sensing*（IRSensing，DOI: `10.1109/TMC.2025.3570752`）的严格数值等价复现代码；
2. **`Part2_Preamble_CBDNet/`**：面向商用 WiFi 网卡前导码 CSI 的轻量化全信干比盲去噪框架 **Preamble-CBDNet**（最终定型版，参数量 `3.80M`，全 `2–30 dB` 联合盲去噪）及全 7 档下游动作分类闭环评测代码。

> **合规声明**：按照课程提交规范，本压缩包**不包含任何原始数据集与模型权重文件**（无 `.dat / .mat / .npz / .pt / .pth / .png` 数据及权重）。数据集与预训练权重请通过下方链接获取。

---

## 一、数据集与预训练权重获取链接

- **USRP 实测多信干比（2–30 dB）WiFi Payload & Preamble CSI 数据集**：
  - 获取链接：xxx
  - 说明：包含 3 名志愿者（`test2 / test3 / test4`）7 类日常人体动作（下蹲、蹲起、坐下、起立、跌倒、跌倒起身、行走）在 2/5/10/15/20/25/30 dB 同频 WiFi 干扰下的 USRP 实测数据。
- **预训练模型权重（`Preamble-CBDNet`）**：
  - 获取链接：xxx
  - 包含：`v2_all7sinr.pt`（最终定型主力模型，参数量 `3.80M`）。

---

## 二、目录结构

```text
.
├── README.md
├── requirements.txt
├── Part1_IRSensing_Repro/                     # 第一部分：IRSensing 论文复现
│   ├── payload.py                             # 原始 Payload .dat 流式读取与四参 meanPos MRC
│   ├── mrc_batch.c / fast_mrc.py              # 批量加速 MRC 核心
│   ├── extract_actions.py / hampel_cache.py   # 动作窗口切片与 30 子载波 Hampel(5,3) 滤波
│   ├── check_mrc.m / check_hampel_parity.m    # 与原版 MATLAB 0.000000 数值一致性验证
│   ├── prepare_fig8.py / draw_fig8.m          # 图 8（10 dB / 2 dB 不同 K 值波形）复现
│   ├── prepare_classification_v4b.py          # 分类输入打包
│   ├── run_classification_v4f.m               # 10 折零泄漏 RF/KNN 评测
│   ├── run_classification_v4h.m               # 10 折零泄漏轻量 BN CNN 评测与导出（最终版）
│   ├── draw_fig15.m / save_checked_figure.m   # 图 15 分组柱状图与趋势图自动质检绘制
│   └── private/                               # MATLAB 内部辅助函数（划分、梯度、推理、导出）
└── Part2_Preamble_CBDNet/                     # 第二部分：Preamble-CBDNet 最终创新方案
    ├── 01_denoising_model/
    │   ├── 00_common/                         # 共享数据加载、评估脚本与路径配置模板
    │   └── A1_CBDNet/
    │       ├── README.md                      # 架构设计、训练命令与全 7 档实测指标汇总
    │       ├── code/                          # cbdnet_v2.py, train_v2_improved.py, eval_v2_test3_all7sinr.py, plot_two_rows_raw_vs_cbdnet.m
    │       └── configs/                       # v2_all7sinr.json（全 7 档联合训练配置）
    └── 02_classify_model/
        ├── README.md                          # 全 7 档无损 PNG 下游分类闭环流程说明
        └── 00_code/                           # A01_action_segmentation.m ~ A03 + CNN_lcy.m
```

---

## 三、运行环境

- **操作系统**：Windows 10/11 或 Linux
- **Python 环境**：Python 3.10+，PyTorch 2.1+（CUDA 11.8/12.x），安装依赖：
  ```bash
  pip install -r requirements.txt
  ```
- **MATLAB 环境**：MATLAB R2023b（含 Deep Learning Toolbox、Statistics and Machine Learning Toolbox、Signal Processing Toolbox）
- **参考硬件**：NVIDIA RTX A4000（16 GB 显存）

---

## 四、快速复现步骤

### Part 1：复现 IRSensing（图 8 波形 + 图 15 动作分类）

1. **下载原始 Payload 数据**并按 `Part1_IRSensing_Repro/payload.py` 中的 `payload_dir()` 与 `labels_path()` 配置本地路径。
2. **波形复现（Fig. 8）**：
   ```bash
   python Part1_IRSensing_Repro/prepare_fig8.py
   matlab -batch "addpath('Part1_IRSensing_Repro'); draw_fig8();"
   ```
3. **提取 12 组数据集并运行 10 折零泄漏分类评测（Fig. 15）**：
   ```bash
   python Part1_IRSensing_Repro/extract_actions.py
   python Part1_IRSensing_Repro/prepare_classification_v4b.py
   matlab -batch "addpath('Part1_IRSensing_Repro'); run_classification_v4f('full', 1:10);"
   matlab -batch "addpath('Part1_IRSensing_Repro'); run_classification_v4h('full', 1:10);"
   matlab -batch "addpath('Part1_IRSensing_Repro'); run_classification_v4h('export');"
   ```

### Part 2：训练与评测创新模型 Preamble-CBDNet

1. **配置数据路径**：复制 `Part2_Preamble_CBDNet/01_denoising_model/00_common/disk_paths.example.json` 为 `disk_paths.json`，填入本地前导码 CSI 数据集路径。
2. **训练 Preamble-CBDNet（全 2–30 dB 联合盲去噪，50 epochs）**：
   ```bash
   python Part2_Preamble_CBDNet/01_denoising_model/A1_CBDNet/code/train_v2_improved.py \
       --config Part2_Preamble_CBDNet/01_denoising_model/A1_CBDNet/configs/v2_all7sinr.json
   ```
3. **跨志愿者盲测（`test3` 全 7 档波形 MAE / RMSE 评测）**：
   ```bash
   python Part2_Preamble_CBDNet/01_denoising_model/A1_CBDNet/code/eval_v2_test3_all7sinr.py
   ```
4. **全 7 档下游 7 类人体动作分类闭环评测**：
   按 `Part2_Preamble_CBDNet/02_classify_model/README.md` 依次执行：
   `A01_action_segmentation.m` -> `A01c_denoise_models.py` -> `A02_csi_to_png52.m` -> `A03_split_and_52to30.m` -> `CNN_lcy.m`。

---

## 五、核心实验结果摘要

- **IRSensing 复现（10 折零泄漏均值）**：
  - `meanPos` MRC 与 `hampel(5,3)` 相对原版 MATLAB 最大绝对误差均为 `0.000000`。
  - `10 dB` 动作分类准确率（`K=1 → K=10 → K=35`）：RF `56.9% → 83.8% → 84.8%`，KNN `70.4% → 88.4% → 88.2%`，CNN `78.6% → 93.3% → 93.7%`。
  - `2 dB` 强干扰 CNN：`35.0% → 88.6% → 92.3%`；`30 dB` CNN：`93.4% → 94.0% → 93.9%`。
- **Preamble-CBDNet 创新结果（仅前导码 CSI、零 Payload、3.80M 参数、单窗 13.5–17.8 ms）**：
  - 跨志愿者 `test3` 全 7 档波形平均 MAE：`0.01045`（较原始含噪 `0.03828` 降低 **72.70%**，`30 dB` 干净信道 MAE 仅 `0.00064` 近零损）。
  - 下游全 7 档 7 类动作分类准确率：`2 dB` `64.77% → 85.95%`（**+21.18%**），`5 dB` `69.74% → 86.26%`（**+16.52%**），`10 dB` `75.45% → 87.20%`（**+11.75%**），`30 dB` `88.28% → 91.04%`（**+2.76%**）。
