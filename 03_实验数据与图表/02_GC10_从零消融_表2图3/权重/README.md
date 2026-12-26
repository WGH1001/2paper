# 权重文件清单（已由 .gitignore 忽略，仅本地保留）

本目录在本地存放 GC10-DET 从零训练 8 组消融（表 2、图 3）对应的 8 个 ResNet18 最佳权重（单个 ~42.8 MB）：
- `weights_best_GC10_ResNet18_None_NoCLAHE_CE.pth`
- `weights_best_GC10_ResNet18_None_NoCLAHE_Focal.pth`
- `weights_best_GC10_ResNet18_None_CLAHE_CE.pth`
- `weights_best_GC10_ResNet18_None_CLAHE_Focal.pth`
- `weights_best_GC10_ResNet18_CBAM_NoCLAHE_CE.pth`
- `weights_best_GC10_ResNet18_CBAM_NoCLAHE_Focal.pth`
- `weights_best_GC10_ResNet18_CBAM_CLAHE_CE.pth`
- `weights_best_GC10_ResNet18_CBAM_CLAHE_Focal.pth`

对应训练脚本：`02_代码/step2_gc10_train_focal_clahe.py`；对应训练日志与图表见同级 `日志/` 与 `图表/` 目录。
