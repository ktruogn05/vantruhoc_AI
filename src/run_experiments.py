# -*- coding: utf-8 -*-
"""
Script chạy toàn bộ thực nghiệm.

Thực hiện 6 chiến lược × 4 classifiers × 5 mức budget = 120 thí nghiệm.
Kết quả được lưu vào DataFrame và xuất ra file CSV + biểu đồ.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Thêm thư mục gốc vào path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import tai_du_lieu, chuan_bi_du_lieu
from src.cost_model import MoHinhChiPhi
from src.classifiers import lay_tat_ca_mo_hinh, huan_luyen_va_du_doan
from src.evaluation import (
    tinh_metrics, tinh_hieu_qua_chi_phi,
    ve_learning_curves, ve_heatmap_f1, ve_so_sanh_accuracy,
    ve_cost_accuracy_tradeoff, ve_confusion_matrix_so_sanh,
    ve_tsne_chon_mau, tao_bang_ket_qua
)
from src.optimization import ToiUuLuaChon
from src.selection_strategies import TAT_CA_CHIEN_LUOC


# ==================== CẤU HÌNH THỰC NGHIỆM ====================
CAC_MUC_BUDGET = [0.1, 0.2, 0.3, 0.5, 0.7]
LOAI_CHI_PHI = 'class_dependent'  # 'uniform', 'difficulty', 'class_dependent'
RANDOM_STATE = 42
THU_MUC_KET_QUA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')


def chay_thuc_nghiem():
    """
    Hàm chính chạy toàn bộ thực nghiệm.
    
    Returns:
        pandas.DataFrame: Kết quả toàn bộ thực nghiệm
    """
    # Tạo thư mục kết quả
    os.makedirs(THU_MUC_KET_QUA, exist_ok=True)
    
    print("=" * 70)
    print("  TỐI ƯU LỰA CHỌN TẬP DỮ LIỆU HUẤN LUYỆN DƯỚI RÀNG BUỘC CHI PHÍ")
    print("=" * 70)
    
    # ========== 1. TẢI VÀ CHUẨN BỊ DỮ LIỆU ==========
    print("\n[1/6] Tải và chuẩn bị dữ liệu...")
    data = tai_du_lieu()
    prepared = chuan_bi_du_lieu(data)
    
    X_train = prepared['X_train']
    X_test = prepared['X_test']
    y_train = prepared['y_train']
    y_test = prepared['y_test']
    
    # ========== 2. TÍNH CHI PHÍ ==========
    print(f"\n[2/6] Tính chi phí gán nhãn (loại: {LOAI_CHI_PHI})...")
    mo_hinh_chi_phi = MoHinhChiPhi(loai_chi_phi=LOAI_CHI_PHI, random_state=RANDOM_STATE)
    chi_phi = mo_hinh_chi_phi.tinh_chi_phi(X_train, y_train)
    mo_hinh_chi_phi.in_thong_ke()
    tong_chi_phi_toan_bo = np.sum(chi_phi)
    
    # ========== 3. BASELINE: TOÀN BỘ DỮ LIỆU ==========
    print("\n[3/6] Huấn luyện baseline (toàn bộ dữ liệu)...")
    mo_hinh_dict = lay_tat_ca_mo_hinh(RANDOM_STATE)
    
    print(f"\n{'Classifier':<25} {'Accuracy':>10} {'F1-Score':>10}")
    print(f"{'-'*50}")
    baseline_results = {}
    baseline_preds = {}
    for key, (model, ten) in mo_hinh_dict.items():
        y_pred = huan_luyen_va_du_doan(model, X_train, y_train, X_test)
        metrics = tinh_metrics(y_test, y_pred)
        baseline_results[key] = metrics
        baseline_preds[key] = y_pred
        print(f"{ten:<25} {metrics['accuracy']:>10.4f} {metrics['f1']:>10.4f}")
    
    # ========== 4. CHẠY THỰC NGHIỆM CHÍNH ==========
    print(f"\n[4/6] Chạy thực nghiệm chính...")
    print(f"  Chiến lược: {list(TAT_CA_CHIEN_LUOC.keys())}")
    print(f"  Budget: {[f'{b*100:.0f}%' for b in CAC_MUC_BUDGET]}")
    print(f"  Classifiers: {list(mo_hinh_dict.keys())}")
    
    tong_so = len(TAT_CA_CHIEN_LUOC) * len(CAC_MUC_BUDGET) * len(mo_hinh_dict)
    print(f"  Tổng số thí nghiệm: {tong_so}")
    
    ket_qua = []
    indices_by_strategy = {}  # Lưu indices cho t-SNE
    dem = 0
    
    for ten_chien_luoc, lop_chien_luoc in TAT_CA_CHIEN_LUOC.items():
        chien_luoc = lop_chien_luoc(random_state=RANDOM_STATE)
        ten_hien_thi = chien_luoc.TEN
        
        for budget in CAC_MUC_BUDGET:
            # Tính số mẫu và ngân sách
            so_mau = int(len(X_train) * budget)
            ngan_sach = mo_hinh_chi_phi.ngan_sach_toi_da(budget)
            
            # Chọn mẫu
            bat_dau = time.time()
            indices = chien_luoc.chon(
                X_train, y_train, so_mau,
                chi_phi=chi_phi, ngan_sach=ngan_sach
            )
            thoi_gian_chon = time.time() - bat_dau
            
            # Lưu indices cho budget = 0.3 (dùng cho t-SNE)
            if budget == 0.3:
                indices_by_strategy[ten_hien_thi] = indices
            
            # Tính chi phí thực tế
            chi_phi_thuc = np.sum(chi_phi[indices]) if len(indices) > 0 else 0
            
            # Huấn luyện và đánh giá với mỗi classifier
            for key_cls, (model, ten_cls) in mo_hinh_dict.items():
                dem += 1
                
                if len(indices) < 2:
                    metrics = {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1': 0}
                    y_pred = np.zeros_like(y_test)
                else:
                    try:
                        y_pred = huan_luyen_va_du_doan(
                            model, X_train[indices], y_train[indices], X_test
                        )
                        metrics = tinh_metrics(y_test, y_pred)
                    except Exception as e:
                        metrics = {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1': 0}
                        y_pred = np.zeros_like(y_test)
                
                hieu_qua = tinh_hieu_qua_chi_phi(
                    metrics['accuracy'], chi_phi_thuc, tong_chi_phi_toan_bo
                )
                
                ket_qua.append({
                    'strategy': ten_hien_thi,
                    'strategy_key': ten_chien_luoc,
                    'classifier': ten_cls,
                    'classifier_key': key_cls,
                    'budget': budget,
                    'so_mau_chon': len(indices),
                    'so_mau_tong': len(X_train),
                    'tong_chi_phi': chi_phi_thuc,
                    'ngan_sach': ngan_sach,
                    'accuracy': metrics['accuracy'],
                    'precision': metrics['precision'],
                    'recall': metrics['recall'],
                    'f1': metrics['f1'],
                    'cost_efficiency': hieu_qua['cost_efficiency'],
                    'thoi_gian_chon': thoi_gian_chon,
                })
                
                # In tiến trình
                if dem % 20 == 0 or dem == tong_so:
                    print(f"  Tiến trình: {dem}/{tong_so} "
                          f"({dem/tong_so*100:.0f}%)")
    
    # Tạo DataFrame
    df = pd.DataFrame(ket_qua)
    
    # ========== 5. LƯU KẾT QUẢ ==========
    print(f"\n[5/6] Lưu kết quả...")
    csv_path = os.path.join(THU_MUC_KET_QUA, 'ket_qua_thuc_nghiem.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"  Đã lưu: {csv_path}")
    
    # ========== 6. TRỰC QUAN HÓA ==========
    print(f"\n[6/6] Tạo biểu đồ...")
    
    # 6.1 Learning curves
    fig1 = ve_learning_curves(df, os.path.join(THU_MUC_KET_QUA, 'learning_curves.png'))
    print("  ✓ Learning curves")
    
    # 6.2 Heatmap F1 (budget = 30%)
    fig2 = ve_heatmap_f1(df, budget_level=0.3, luu_file=os.path.join(THU_MUC_KET_QUA, 'heatmap_f1.png'))
    print("  ✓ Heatmap F1-Score")
    
    # 6.3 Bar chart so sánh (SVM)
    fig3 = ve_so_sanh_accuracy(df, classifier='SVM (RBF, C=1.0)',
                                luu_file=os.path.join(THU_MUC_KET_QUA, 'so_sanh_accuracy_svm.png'))
    print("  ✓ Bar chart so sánh Accuracy")
    
    # 6.4 Cost-Accuracy tradeoff
    fig4 = ve_cost_accuracy_tradeoff(df, classifier='SVM (RBF, C=1.0)',
                                      luu_file=os.path.join(THU_MUC_KET_QUA, 'cost_accuracy_tradeoff.png'))
    print("  ✓ Cost-Accuracy Tradeoff")
    
    # 6.5 Confusion matrix (budget = 30%, SVM)
    # Tìm strategy tốt nhất ở budget 30%
    df_30_svm = df[(df['budget'] == 0.3) & (df['classifier_key'] == 'svm')]
    if not df_30_svm.empty:
        best_strat = df_30_svm.loc[df_30_svm['accuracy'].idxmax()]
        
        # Chạy lại để lấy predictions
        best_key = best_strat['strategy_key']
        best_cls = TAT_CA_CHIEN_LUOC[best_key](random_state=RANDOM_STATE)
        so_mau_30 = int(len(X_train) * 0.3)
        ngan_sach_30 = mo_hinh_chi_phi.ngan_sach_toi_da(0.3)
        best_indices = best_cls.chon(X_train, y_train, so_mau_30,
                                      chi_phi=chi_phi, ngan_sach=ngan_sach_30)
        
        random_cls = TAT_CA_CHIEN_LUOC['random'](random_state=RANDOM_STATE)
        rand_indices = random_cls.chon(X_train, y_train, so_mau_30,
                                        chi_phi=chi_phi, ngan_sach=ngan_sach_30)
        
        svm_model = mo_hinh_dict['svm'][0]
        y_pred_best = huan_luyen_va_du_doan(svm_model, X_train[best_indices], 
                                             y_train[best_indices], X_test)
        y_pred_rand = huan_luyen_va_du_doan(svm_model, X_train[rand_indices], 
                                             y_train[rand_indices], X_test)
        
        fig5 = ve_confusion_matrix_so_sanh(
            y_test, y_pred_best, y_pred_rand,
            best_strat['strategy'], 'Ngẫu nhiên (Random)',
            luu_file=os.path.join(THU_MUC_KET_QUA, 'confusion_matrix.png')
        )
        print("  ✓ Confusion Matrix so sánh")
    
    # 6.6 t-SNE visualization
    if indices_by_strategy:
        fig6 = ve_tsne_chon_mau(
            X_train, y_train, indices_by_strategy,
            luu_file=os.path.join(THU_MUC_KET_QUA, 'tsne_chon_mau.png')
        )
        print("  ✓ t-SNE visualization")
    
    # ========== 7. ĐÁNH GIÁ HÀM MỤC TIÊU TỐI ƯU ==========
    print(f"\n[BONUS] Đánh giá hàm mục tiêu tối ưu...")
    toi_uu = ToiUuLuaChon(alpha=0.4, beta=0.3, gamma=0.3, random_state=RANDOM_STATE)
    if indices_by_strategy:
        toi_uu.in_ket_qua_toi_uu(X_train, y_train, indices_by_strategy)
    
    # ========== 8. IN KẾT QUẢ TỔNG HỢP ==========
    print(f"\n{'='*70}")
    print(f"  KẾT QUẢ TỔNG HỢP (Budget = 30%)")
    print(f"{'='*70}")
    
    bang = tao_bang_ket_qua(df, budget_level=0.3)
    if not bang.empty:
        print(bang.to_string())
    
    # In top-3 kết hợp tốt nhất
    print(f"\n{'='*70}")
    print(f"  TOP-5 KẾT HỢP TỐT NHẤT (Budget = 30%)")
    print(f"{'='*70}")
    df_30 = df[df['budget'] == 0.3].sort_values('accuracy', ascending=False)
    for i, (_, row) in enumerate(df_30.head(5).iterrows()):
        print(f"  {i+1}. {row['strategy']:<30} + {row['classifier']:<25} "
              f"→ Acc: {row['accuracy']:.4f}, F1: {row['f1']:.4f}")
    
    plt.close('all')
    
    print(f"\n{'='*70}")
    print(f"  HOÀN TẤT! Kết quả đã lưu tại: {THU_MUC_KET_QUA}")
    print(f"{'='*70}")
    
    return df


if __name__ == '__main__':
    df = chay_thuc_nghiem()
