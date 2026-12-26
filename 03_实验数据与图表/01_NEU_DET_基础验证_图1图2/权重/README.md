# 权重文件清单（已由 .gitignore 忽略，仅本地保留）

本目录在本地存放 NEU-DET 基础验证（图 1、图 2）对应的 4 个 ResNet18 最佳权重（单个 ~42.8 MB）：
- `weights_best_ResNet18_None.pth`
- `weights_best_ResNet18_Channel.pth`
- `weights_best_ResNet18_Spatial.pth`
- `weights_best_ResNet18_CBAM.pth`

对应训练脚本：`02_代码/step2_neu_train_single.py`；对应训练日志与图表见同级 `日志/` 与 `图表/` 目录。
