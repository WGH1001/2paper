# 权重文件清单（已由 .gitignore 忽略，仅本地保留）

本目录在本地存放 GC10-DET ImageNet 预训练对比（表 3、图 4、图 5，SEED=42）对应的 2 个 ResNet18 最佳权重（单个 ~42.8 MB）：
- `weights_best_GC10_ResNet18_None_NoCLAHE_CE_Pretrained.pth`（验证集 Macro-F1 `74.94%`）
- `weights_best_GC10_ResNet18_CBAM_NoCLAHE_CE_Pretrained.pth`（验证集 Macro-F1 `80.59%`）

对应训练脚本：`02_代码/step2_gc10_train_focal_clahe.py`；对应日志与图表见同级 `日志/` 与 `图表/` 目录。
