# -*- coding: utf-8 -*-
"""
Module đánh giá hiệu năng và trực quan hóa kết quả.

Metrics:
- Accuracy, Precision, Recall, F1-score
- Cost-Efficiency Ratio
- Data Efficiency

Visualizations:
- Learning curves, Heatmap, Bar chart, Confusion matrix, t-SNE
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.manifold import TSNE

# Cấu hình matplotlib cho tiếng Việt
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.dpi'] = 120


def tinh_metrics(y_true, y_pred):
    """
    Tính các chỉ số đánh giá phân loại.
    
    Args:
        y_true: Nhãn thực
        y_pred: Nhãn dự đoán
        
    Returns:
        dict: Các chỉ số đánh giá
    """
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }


def tinh_hieu_qua_chi_phi(accuracy, tong_chi_phi, tong_chi_phi_toan_bo):
    """
    Tính chỉ số hiệu quả chi phí.
    
    Args:
        accuracy: Độ chính xác đạt được
        tong_chi_phi: Tổng chi phí đã sử dụng
        tong_chi_phi_toan_bo: Tổng chi phí nếu dùng toàn bộ dữ liệu
        
    Returns:
        dict: Các chỉ số hiệu quả
    """
    ty_le_chi_phi = tong_chi_phi / max(tong_chi_phi_toan_bo, 1e-10)
    return {
        'cost_efficiency': accuracy / max(ty_le_chi_phi, 1e-10),
        'ty_le_chi_phi': ty_le_chi_phi,
        'data_efficiency': accuracy / max(ty_le_chi_phi, 1e-10),
    }


def ve_learning_curves(ket_qua_df, luu_file=None):
    """
    Vẽ learning curves: Accuracy vs. Budget cho mỗi chiến lược.
    
    Args:
        ket_qua_df: DataFrame kết quả thực nghiệm
        luu_file: Đường dẫn lưu file (tùy chọn)
        
    Returns:
        matplotlib.figure.Figure
    """
    classifiers = ket_qua_df['classifier'].unique()
    n_cls = len(classifiers)
    
    fig, axes = plt.subplots(1, n_cls, figsize=(5 * n_cls, 5), sharey=True)
    if n_cls == 1:
        axes = [axes]
    
    colors = plt.cm.Set1(np.linspace(0, 1, 8))
    markers = ['o', 's', '^', 'D', 'v', 'P']
    
    for ax, cls_name in zip(axes, classifiers):
        df_cls = ket_qua_df[ket_qua_df['classifier'] == cls_name]
        strategies = df_cls['strategy'].unique()
        
        for i, strat in enumerate(strategies):
            df_strat = df_cls[df_cls['strategy'] == strat].sort_values('budget')
            ax.plot(
                df_strat['budget'] * 100,
                df_strat['accuracy'],
                marker=markers[i % len(markers)],
                color=colors[i % len(colors)],
                label=strat,
                linewidth=2,
                markersize=6
            )
        
        ax.set_xlabel('Budget (%)', fontsize=11)
        ax.set_ylabel('Accuracy', fontsize=11)
        ax.set_title(f'{cls_name}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=8, loc='lower right')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
    
    fig.suptitle('Learning Curves: Accuracy theo Budget', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if luu_file:
        fig.savefig(luu_file, bbox_inches='tight', dpi=150)
    return fig


def ve_heatmap_f1(ket_qua_df, budget_level=0.3, luu_file=None):
    """
    Vẽ heatmap: Strategy × Classifier → F1-score.
    
    Args:
        ket_qua_df: DataFrame kết quả
        budget_level: Mức budget cần hiển thị
        luu_file: Đường dẫn lưu file
        
    Returns:
        matplotlib.figure.Figure
    """
    df = ket_qua_df[ket_qua_df['budget'] == budget_level]
    
    if df.empty:
        print(f"Không có dữ liệu ở budget = {budget_level}")
        return None
    
    pivot = df.pivot_table(values='f1', index='strategy', columns='classifier')
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        pivot, annot=True, fmt='.3f', cmap='YlOrRd',
        linewidths=0.5, ax=ax, vmin=0, vmax=1,
        cbar_kws={'label': 'F1-Score'}
    )
    ax.set_title(f'F1-Score Heatmap (Budget = {int(budget_level*100)}%)',
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Mô hình phân loại', fontsize=12)
    ax.set_ylabel('Chiến lược chọn dữ liệu', fontsize=12)
    plt.tight_layout()
    
    if luu_file:
        fig.savefig(luu_file, bbox_inches='tight', dpi=150)
    return fig


def ve_so_sanh_accuracy(ket_qua_df, classifier='svm', luu_file=None):
    """
    Vẽ bar chart so sánh accuracy ở các mức budget.
    
    Args:
        ket_qua_df: DataFrame kết quả
        classifier: Tên classifier để hiển thị
        luu_file: Đường dẫn lưu file
        
    Returns:
        matplotlib.figure.Figure
    """
    df = ket_qua_df[ket_qua_df['classifier'] == classifier]
    
    if df.empty:
        print(f"Không có dữ liệu cho classifier: {classifier}")
        return None
    
    budgets = sorted(df['budget'].unique())
    strategies = df['strategy'].unique()
    
    x = np.arange(len(budgets))
    width = 0.8 / len(strategies)
    colors = plt.cm.Set2(np.linspace(0, 1, len(strategies)))
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for i, strat in enumerate(strategies):
        df_strat = df[df['strategy'] == strat].sort_values('budget')
        accuracies = []
        for b in budgets:
            row = df_strat[df_strat['budget'] == b]
            accuracies.append(row['accuracy'].values[0] if len(row) > 0 else 0)
        
        ax.bar(x + i * width, accuracies, width,
               label=strat, color=colors[i], edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('Budget (%)', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title(f'So sánh Accuracy theo Budget - {classifier}',
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * len(strategies) / 2)
    ax.set_xticklabels([f'{int(b*100)}%' for b in budgets])
    ax.legend(fontsize=9, bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    
    if luu_file:
        fig.savefig(luu_file, bbox_inches='tight', dpi=150)
    return fig


def ve_cost_accuracy_tradeoff(ket_qua_df, classifier='svm', luu_file=None):
    """
    Vẽ scatter plot: Chi phí vs. Accuracy.
    
    Args:
        ket_qua_df: DataFrame kết quả
        classifier: Tên classifier
        luu_file: Đường dẫn lưu file
        
    Returns:
        matplotlib.figure.Figure
    """
    df = ket_qua_df[ket_qua_df['classifier'] == classifier]
    
    if df.empty:
        return None
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    strategies = df['strategy'].unique()
    colors = plt.cm.Set1(np.linspace(0, 1, len(strategies)))
    markers = ['o', 's', '^', 'D', 'v', 'P']
    
    for i, strat in enumerate(strategies):
        df_strat = df[df['strategy'] == strat]
        ax.scatter(
            df_strat['tong_chi_phi'], df_strat['accuracy'],
            c=[colors[i]], marker=markers[i % len(markers)],
            s=100, label=strat, edgecolors='black', linewidths=0.5,
            zorder=5
        )
        # Nối các điểm
        df_sorted = df_strat.sort_values('tong_chi_phi')
        ax.plot(df_sorted['tong_chi_phi'], df_sorted['accuracy'],
                color=colors[i], alpha=0.5, linestyle='--')
    
    ax.set_xlabel('Tổng chi phí', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title(f'Cost-Accuracy Tradeoff - {classifier}',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if luu_file:
        fig.savefig(luu_file, bbox_inches='tight', dpi=150)
    return fig


def ve_confusion_matrix_so_sanh(y_true, y_pred_best, y_pred_baseline,
                                 ten_best, ten_baseline, luu_file=None):
    """
    Vẽ confusion matrix so sánh strategy tốt nhất vs baseline.
    
    Args:
        y_true: Nhãn thực
        y_pred_best: Dự đoán của strategy tốt nhất
        y_pred_baseline: Dự đoán của baseline
        ten_best: Tên strategy tốt nhất
        ten_baseline: Tên baseline
        luu_file: Đường dẫn lưu file
        
    Returns:
        matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for ax, y_pred, ten in [(axes[0], y_pred_baseline, ten_baseline),
                             (axes[1], y_pred_best, ten_best)]:
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=range(10), yticklabels=range(10))
        acc = accuracy_score(y_true, y_pred)
        ax.set_title(f'{ten}\n(Accuracy: {acc:.3f})', fontsize=12, fontweight='bold')
        ax.set_xlabel('Dự đoán', fontsize=11)
        ax.set_ylabel('Thực tế', fontsize=11)
    
    fig.suptitle('So sánh Confusion Matrix', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if luu_file:
        fig.savefig(luu_file, bbox_inches='tight', dpi=150)
    return fig


def ve_tsne_chon_mau(X, y, indices_dict, luu_file=None):
    """
    Trực quan hóa t-SNE: các mẫu được chọn bởi mỗi strategy trên 2D.
    
    Args:
        X: Ma trận đặc trưng
        y: Nhãn
        indices_dict: Dict {tên strategy: indices được chọn}
        luu_file: Đường dẫn lưu file
        
    Returns:
        matplotlib.figure.Figure
    """
    # Giảm chiều bằng t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_2d = tsne.fit_transform(X)
    
    n_strat = len(indices_dict)
    cols = min(3, n_strat)
    rows = (n_strat + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    if n_strat == 1:
        axes = [axes]
    elif rows > 1:
        axes = axes.flatten()
    
    for ax, (ten, indices) in zip(axes, indices_dict.items()):
        # Vẽ tất cả mẫu (màu xám nhạt)
        ax.scatter(X_2d[:, 0], X_2d[:, 1], c='lightgray', s=5, alpha=0.3)
        # Highlight mẫu được chọn (theo màu lớp)
        ax.scatter(X_2d[indices, 0], X_2d[indices, 1],
                   c=y[indices], cmap='tab10', s=30, edgecolors='black',
                   linewidths=0.5, zorder=5)
        ax.set_title(f'{ten} ({len(indices)} mẫu)', fontsize=11, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])
    
    # Ẩn axes thừa
    for i in range(n_strat, len(axes) if isinstance(axes, np.ndarray) else 0):
        axes[i].set_visible(False)
    
    fig.suptitle('t-SNE: Mẫu được chọn bởi mỗi chiến lược',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if luu_file:
        fig.savefig(luu_file, bbox_inches='tight', dpi=150)
    return fig


def tao_bang_ket_qua(ket_qua_df, budget_level=0.3):
    """
    Tạo bảng kết quả tổng hợp dạng đẹp.
    
    Args:
        ket_qua_df: DataFrame kết quả
        budget_level: Mức budget cần hiển thị
        
    Returns:
        pandas.DataFrame: Bảng kết quả đã format
    """
    df = ket_qua_df[ket_qua_df['budget'] == budget_level].copy()
    
    if df.empty:
        return pd.DataFrame()
    
    bang = df.pivot_table(
        values=['accuracy', 'f1', 'so_mau_chon'],
        index='strategy',
        columns='classifier',
        aggfunc='first'
    )
    
    return bang
