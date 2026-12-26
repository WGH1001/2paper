# 04_数据集 —— 实验数据集详细说明

> 为控制 GitHub 仓库体积（原始数据集及压缩包合计超过 1.8 GB），本目录下的原始图像、XML 标注与 `.zip` 压缩包已通过根目录 `.gitignore` 忽略，**仅保留本说明文件以维持完整目录结构并清晰记录所使用的数据集**。

---

## 一、本地原始目录结构（复现时请按此结构解压放置）

```text
04_数据集/
├── README.md                    # 本说明文件（Git 跟踪）
├── NEU-DET/                     # 东北大学带钢表面缺陷数据集（1,800 张图像 + 1,800 份 XML，已忽略）
│   ├── train/
│   │   ├── annotations/         # 1,439 份 VOC XML 标注
│   │   └── images/
│   │       ├── crazing/         # 240 张（裂纹）
│   │       ├── inclusion/       # 240 张（夹杂）
│   │       ├── patches/         # 240 张（斑块）
│   │       ├── pitted_surface/  # 240 张（麻点面）
│   │       ├── rolled-in_scale/ # 240 张（氧化铁皮压入）
│   │       └── scratches/       # 240 张（划痕）
│   └── validation/
│       ├── annotations/         # 361 份 VOC XML 标注
│       └── images/              # 以上 6 类各 60 张（共 360 张）
├── NEU-DET.zip                  # 原始压缩包（~26.55 MB，已忽略）
├── GC10-DET/                    # 金属表面十类缺陷数据集（2,312 张图像 + 2,294 份 XML，已忽略）
│   ├── 1/ ~ 10/                 # 按类别编号分目录存放的原始图像
│   ├── label/                   # 2,294 份 VOC XML 标注文件
│   └── Defects Description.xlsx # 官方类别与样本数说明表
├── GC10-DET.zip                 # 原始压缩包（~925.81 MB，已忽略）
└── GC10-DET-CLAHE/              # （可选）由 02_代码/tools_preload_clahe.py 离线生成的 CLAHE 增强版
```

---

## 二、数据集详细信息与类别分布

### 1. NEU-DET（东北大学带钢表面缺陷数据集）
- **用途**：论文基础验证实验（图 1 收敛曲线、图 2 Grad-CAM 对比，对应 `02_代码/step2_neu_train_single.py`）。
- **来源**：Northeastern University (NEU) Surface Defect Database（公开基准数据集，可于官方渠道或 Kaggle `kaustubhdikshit/neu-surface-defect-database` 获取）。
- **规模与特性**：共 **1,800 张** `200×200` 灰度带钢图像（6 类完全均衡，每类 300 张：官方 `train` 240 张/类 + `validation` 60 张/类），配 1,800 份 VOC XML 标注（本论文用于图像级 6 分类任务）。
- **6 个缺陷类别**：`crazing`（裂纹）、`inclusion`（夹杂）、`patches`（斑块）、`pitted_surface`（麻点面）、`rolled-in_scale`（氧化铁皮压入）、`scratches`（划痕）。

### 2. GC10-DET（工业金属表面十类缺陷数据集）
- **用途**：论文核心实验数据集——从零训练 8 组消融（表 2 & 图 3）、ImageNet 预训练对比（表 3 & 图 4 & 图 5）、三骨架 × 三种子鲁棒性验证（表 4 & 图 6）、局部混淆矩阵与折痕召回率验证（图 7）。
- **来源**：Lv et al., *Sensors* 2020 — *Deep Metallic Surface Defect Detection: The New Benchmark and Detection Network*（公开基准数据集，可于 GitHub / Kaggle `alex000kim/gc10det` 获取）。
- **规模与特性**：真实产线钢板图像，存在**显著类别长尾不平衡**、低对比度与高噪声特征。本地文件夹统计共 **2,312 张** 图像（按类别子目录 `1..10` 存放）与 **2,294 份** XML 标注；代码中训练脚本将 `GC10-DET` 按 8:2 划分训练/验证集执行 10 类图像分类任务（支持通过 `tools_preload_clahe.py` 生成离线 CLAHE 对比度增强版本 `GC10-DET-CLAHE`）。

| 文件夹编号 | 中文缺陷名 | 英文名 | XML 标签名 | 本地目录图像数 |
| :---: | :--- | :--- | :--- | :---: |
| `1` | 换卷冲孔 | punching_hole | `1_chongkong` | 219 |
| `2` | 换卷焊缝 | welding_line | `2_hanfeng` | 273 |
| `3` | 换卷月牙弯 | crescent_gap | `3_yueyawan` | 226 |
| `4` | 斑迹-水斑 | water_spot | `4_shuiban` | 289 |
| `5` | 斑迹-油斑 | oil_spot | `5_youban` | 204 |
| `6` | 斑迹-丝斑 | silk_spot | `6_siban` | 651 |
| `7` | 异物压入 | inclusion | `7_yiwu` | 216 |
| `8` | 压痕 | rolled_pit | `8_yahen` | 31 |
| `9` | 严重折痕 | crease | `9_zhehen` | 53 |
| `10` | 腰折 | waist folding | `10_yaozhe` | 150 |
