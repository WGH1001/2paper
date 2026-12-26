# -*- coding = utf-8 -*-
# Time : 2026/6/3
# Author: 魏光辉
# File : step4_visualize_neu.py
# Description: NEU-DET 自动多模式绘图引擎（支持双线主图与四线消融备用图一键同出）

import pandas as pd
import matplotlib.pyplot as plt
import os

# ==========================================
# 📊 1. 配置文件与学术配色大字典
# ==========================================
files = {
    'Baseline (ResNet18)': 'log_NEU_single_ResNet18_None.csv',
    'Spatial Attention': 'log_NEU_single_ResNet18_Spatial.csv',
    'Channel Attention': 'log_NEU_single_ResNet18_Channel.csv',
    'CBAM (Ours)': 'log_NEU_single_ResNet18_CBAM.csv'
}

colors = {
    'Baseline (ResNet18)': '#7f8c8d',  # 高级灰
    'Spatial Attention': '#3498db',  # 学术蓝
    'Channel Attention': '#f39c12',  # 活力橙
    'CBAM (Ours)': '#e74c3c'  # 强调红
}

# 智能安全读取数据
data = {}
for label, file_name in files.items():
    if os.path.exists(file_name):
        data[label] = pd.read_csv(file_name)
    else:
        print(f"⚠️ 提示: 本地未找到 {file_name}，生成相关图片时将自动略过该线条。")


def get_f1_col(df):
    return 'F1_Score' if 'F1_Score' in df.columns else 'F1-Score'


# ==========================================
# 🎨 2. 核心大一统绘图核心函数
# ==========================================
def draw_and_save_curves(selected_labels, save_path, is_dual_mode=False):
    """
    通用高阶绘图核心：根据传入的标签自动渲染学术双子图
    """
    plt.figure(figsize=(16, 6))

    # ---- 子图1：训练损失 (Train Loss) 曲线 ----
    plt.subplot(1, 2, 1)
    for label in selected_labels:
        if label in data:
            df = data[label]
            lw = 3.5 if 'Ours' in label else 2.0
            plt.plot(df['Epoch'], df['Train_Loss'], label=label, color=colors[label], linewidth=lw)
    plt.title('NEU-DET Training Loss Convergence', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)

    # ---- 子图2：验证集综合得分 (F1-Score) 曲线 ----
    plt.subplot(1, 2, 2)
    for label in selected_labels:
        if label in data:
            df = data[label]
            lw = 3.5 if 'Ours' in label else 2.0
            col_name = get_f1_col(df)
            plt.plot(df['Epoch'], df[col_name], label=label, color=colors[label], linewidth=lw)

    # 动态微调标题，让备用图更具消融分析性质
    title_str = 'NEU-DET Validation F1-Score (Main)' if is_dual_mode else 'NEU-DET Validation F1-Score (Ablation)'
    plt.title(title_str, fontsize=14, fontweight='bold')
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('F1-Score (%)', fontsize=12)
    plt.legend(fontsize=11, loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.6)

    # 极清无损导出
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()  # 及时释放内存，防止图层重叠
    print(f"✅ 图表成功导出至: {save_path}")


# ==========================================
# ⚙️ 3. 流水线点火主控
# ==========================================
if __name__ == '__main__':
    if len(data) == 0:
        print("❌ 错误：本地未检测到任何有效的 .csv 日志文件，请检查文件是否放置在脚本并列目录下！")
        exit()

    print("🚀 开始本地极限绘图流水线...")

    # 🎯 模式一：一键烘焙标准“双线对比主图”（正文一触即达，最直观）
    main_line_labels = ['Baseline (ResNet18)', 'CBAM (Ours)']
    draw_and_save_curves(main_line_labels, 'NEU_DET_收敛速度对比图_双线主图.png', is_dual_mode=True)

    # 🎯 模式二：一键烘焙完整“四线消融备用图”（防御审稿人，不时之需）
    all_line_labels = ['Baseline (ResNet18)', 'Spatial Attention', 'Channel Attention', 'CBAM (Ours)']
    draw_and_save_curves(all_line_labels, 'NEU_DET_收敛速度对比图_四线备用图.png', is_dual_mode=False)

    print("\n🎉 任务圆满完成！两套相互独立的学术高清配图已乖乖躺在你的文件夹里了。")