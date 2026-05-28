# -*- coding: utf-8 -*-
"""
Module tải và tiền xử lý dữ liệu Digits từ scikit-learn.

Dataset Digits:
- 1797 mẫu ảnh chữ số viết tay (0-9)
- Mỗi ảnh kích thước 8x8 pixel → 64 đặc trưng
- 10 lớp (chữ số 0 đến 9)
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def tai_du_lieu(random_state=42):
    """
    Tải dataset Digits từ scikit-learn.
    
    Returns:
        dict: Chứa dữ liệu gốc với các key:
            - 'data': Ma trận đặc trưng (1797, 64)
            - 'target': Nhãn (1797,)
            - 'images': Ảnh gốc (1797, 8, 8)
            - 'feature_names': Tên các đặc trưng
            - 'target_names': Tên các lớp (0-9)
    """
    digits = load_digits()
    print(f"=== THÔNG TIN DATASET DIGITS ===")
    print(f"Số lượng mẫu: {digits.data.shape[0]}")
    print(f"Số đặc trưng: {digits.data.shape[1]}")
    print(f"Số lớp: {len(digits.target_names)}")
    print(f"Các lớp: {digits.target_names}")
    print(f"Phân bố lớp:")
    for i in range(10):
        count = np.sum(digits.target == i)
        print(f"  Chữ số {i}: {count} mẫu ({count/len(digits.target)*100:.1f}%)")
    
    return {
        'data': digits.data,
        'target': digits.target,
        'images': digits.images,
        'feature_names': [f'pixel_{i}' for i in range(64)],
        'target_names': digits.target_names
    }


def chuan_bi_du_lieu(data_dict, test_size=0.2, random_state=42):
    """
    Chuẩn bị dữ liệu: chuẩn hóa và chia train/test.
    
    Args:
        data_dict: Dict chứa dữ liệu từ tai_du_lieu()
        test_size: Tỷ lệ tập test (mặc định 20%)
        random_state: Seed cho tái tạo kết quả
        
    Returns:
        dict: Chứa dữ liệu đã xử lý với các key:
            - 'X_train', 'X_test': Dữ liệu đã chuẩn hóa
            - 'y_train', 'y_test': Nhãn tương ứng
            - 'X_train_raw', 'X_test_raw': Dữ liệu chưa chuẩn hóa
            - 'scaler': Đối tượng StandardScaler đã fit
            - 'indices_train', 'indices_test': Chỉ số gốc
    """
    X = data_dict['data']
    y = data_dict['target']
    
    # Tạo chỉ số để theo dõi mẫu gốc
    indices = np.arange(len(X))
    
    # Chia dữ liệu train/test theo tỷ lệ phân tầng (stratified)
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, indices,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    
    # Chuẩn hóa dữ liệu bằng StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\n=== CHIA DỮ LIỆU ===")
    print(f"Tập huấn luyện: {X_train.shape[0]} mẫu")
    print(f"Tập kiểm tra:   {X_test.shape[0]} mẫu")
    print(f"Đã chuẩn hóa bằng StandardScaler")
    
    return {
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'X_train_raw': X_train,
        'X_test_raw': X_test,
        'scaler': scaler,
        'indices_train': idx_train,
        'indices_test': idx_test
    }


def truc_quan_hoa_dataset(data_dict, so_mau=20):
    """
    Trực quan hóa một số mẫu từ dataset Digits.
    
    Args:
        data_dict: Dict dữ liệu từ tai_du_lieu()
        so_mau: Số mẫu hiển thị (mặc định 20)
    """
    images = data_dict['images']
    labels = data_dict['target']
    
    fig, axes = plt.subplots(2, 10, figsize=(15, 4))
    fig.suptitle('Mẫu dữ liệu từ Dataset Digits', fontsize=14, fontweight='bold')
    
    for i, ax in enumerate(axes.flat):
        if i < so_mau:
            ax.imshow(images[i], cmap='gray_r', interpolation='nearest')
            ax.set_title(f'{labels[i]}', fontsize=10)
        ax.axis('off')
    
    plt.tight_layout()
    return fig


def truc_quan_hoa_phan_bo(data_dict):
    """
    Trực quan hóa phân bố các lớp trong dataset.
    
    Args:
        data_dict: Dict dữ liệu từ tai_du_lieu()
    """
    labels = data_dict['target']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Biểu đồ cột phân bố lớp
    unique, counts = np.unique(labels, return_counts=True)
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique)))
    axes[0].bar(unique, counts, color=colors, edgecolor='black', linewidth=0.5)
    axes[0].set_xlabel('Chữ số', fontsize=12)
    axes[0].set_ylabel('Số lượng mẫu', fontsize=12)
    axes[0].set_title('Phân bố các lớp trong Dataset Digits', fontsize=13, fontweight='bold')
    axes[0].set_xticks(unique)
    
    # Biểu đồ tròn
    axes[1].pie(counts, labels=[f'Số {i}' for i in unique], autopct='%1.1f%%',
                colors=colors, startangle=90)
    axes[1].set_title('Tỷ lệ phần trăm các lớp', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    return fig


if __name__ == '__main__':
    # Demo sử dụng module
    data = tai_du_lieu()
    prepared = chuan_bi_du_lieu(data)
    
    fig1 = truc_quan_hoa_dataset(data)
    fig2 = truc_quan_hoa_phan_bo(data)
    plt.show()
