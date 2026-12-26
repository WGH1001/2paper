# 权重文件清单（已由 .gitignore 忽略，仅本地保留）

本目录在本地存放 2026-06-10 本地同划分重跑得到的 GC10-DET 混淆矩阵（图 7）对应 2 个 ResNet18 最佳权重（单个 ~42.8 MB）：
- `2weights_best_GC10_ResNet18_None_NoCLAHE_CE_Pretrained.pth`（验证集 Macro-F1 `76.25%`，折痕召回率 `37.5%` = 3/8）
- `2weights_best_GC10_ResNet18_CBAM_NoCLAHE_CE_Pretrained.pth`（验证集 Macro-F1 `79.96%`，折痕召回率 `62.5%` = 5/8）

对应评测脚本：`02_代码/step3_eval_heatmaps.py`；对应混淆矩阵 CSV 与热力图见同级 `日志与矩阵/` 与 `图表/` 目录。
