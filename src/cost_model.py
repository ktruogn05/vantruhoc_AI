# -*- coding: utf-8 -*-
"""
Module mô hình hóa chi phí gán nhãn cho mỗi mẫu dữ liệu.

Trong thực tế, chi phí gán nhãn có thể khác nhau tùy thuộc vào:
- Độ phức tạp của mẫu (mẫu khó nhận dạng → chi phí cao hơn)
- Loại lớp (một số lớp khó phân biệt hơn)
- Thời gian cần thiết để chuyên gia xác nhận

Do dataset Digits đã có sẵn nhãn, ta mô phỏng chi phí để tạo bài toán
tối ưu có ý nghĩa.
"""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_predict


class MoHinhChiPhi:
    """
    Lớp mô hình hóa chi phí gán nhãn cho các mẫu dữ liệu.
    
    Hỗ trợ 3 loại chi phí:
    1. Đồng nhất (uniform): Mọi mẫu có chi phí bằng nhau
    2. Theo độ khó (difficulty): Chi phí dựa trên entropy dự đoán
    3. Theo lớp (class_dependent): Một số lớp khó gán nhãn hơn
    """
    
    # Chi phí cơ sở cho mỗi lớp chữ số (mô phỏng)
    # Các chữ số 3, 5, 8, 9 thường dễ nhầm lẫn → chi phí cao hơn
    CHI_PHI_THEO_LOP = {
        0: 1.0,  # Dễ nhận dạng
        1: 1.0,  # Dễ nhận dạng
        2: 1.2,  # Trung bình
        3: 1.5,  # Khó - dễ nhầm với 5, 8
        4: 1.1,  # Trung bình
        5: 1.5,  # Khó - dễ nhầm với 3, 6
        6: 1.2,  # Trung bình
        7: 1.1,  # Trung bình
        8: 1.8,  # Rất khó - dễ nhầm với 3, 5, 9
        9: 1.6,  # Khó - dễ nhầm với 4, 7
    }
    
    def __init__(self, loai_chi_phi='uniform', random_state=42):
        """
        Khởi tạo mô hình chi phí.
        
        Args:
            loai_chi_phi: Loại chi phí ('uniform', 'difficulty', 'class_dependent')
            random_state: Seed cho tái tạo kết quả
        """
        self.loai_chi_phi = loai_chi_phi
        self.random_state = random_state
        self.chi_phi_mau = None  # Sẽ được tính sau khi gọi tinh_chi_phi()
        
    def tinh_chi_phi(self, X, y):
        """
        Tính chi phí gán nhãn cho mỗi mẫu.
        
        Args:
            X: Ma trận đặc trưng (n_samples, n_features)
            y: Nhãn tương ứng (n_samples,)
            
        Returns:
            numpy.ndarray: Vector chi phí cho mỗi mẫu (n_samples,)
        """
        n = len(X)
        
        if self.loai_chi_phi == 'uniform':
            # Mọi mẫu có chi phí bằng 1.0
            self.chi_phi_mau = np.ones(n)
            
        elif self.loai_chi_phi == 'difficulty':
            # Chi phí dựa trên độ khó: dùng k-NN cross-validation
            # để ước lượng mẫu nào khó phân loại
            self.chi_phi_mau = self._tinh_chi_phi_theo_do_kho(X, y)
            
        elif self.loai_chi_phi == 'class_dependent':
            # Chi phí dựa trên lớp + nhiễu ngẫu nhiên nhỏ
            self.chi_phi_mau = self._tinh_chi_phi_theo_lop(y)
            
        else:
            raise ValueError(f"Loại chi phí không hợp lệ: {self.loai_chi_phi}")
        
        return self.chi_phi_mau
    
    def _tinh_chi_phi_theo_do_kho(self, X, y):
        """
        Tính chi phí dựa trên độ khó phân loại của mỗi mẫu.
        
        Sử dụng k-NN cross-validation để ước lượng xác suất dự đoán.
        Mẫu có entropy cao (khó phân loại) → chi phí cao hơn.
        
        Args:
            X: Ma trận đặc trưng
            y: Nhãn
            
        Returns:
            numpy.ndarray: Chi phí theo độ khó
        """
        # Dùng k-NN để ước lượng xác suất phân loại
        knn = KNeighborsClassifier(n_neighbors=5)
        # Cross-validation predict để tránh overfitting
        proba = cross_val_predict(knn, X, y, cv=3, method='predict_proba')
        
        # Tính entropy cho mỗi mẫu
        # Entropy cao = khó phân loại = chi phí cao
        epsilon = 1e-10  # Tránh log(0)
        entropy = -np.sum(proba * np.log(proba + epsilon), axis=1)
        
        # Chuẩn hóa entropy về khoảng [1.0, 2.0]
        if entropy.max() > entropy.min():
            chi_phi = 1.0 + (entropy - entropy.min()) / (entropy.max() - entropy.min())
        else:
            chi_phi = np.ones(len(X))
        
        return chi_phi
    
    def _tinh_chi_phi_theo_lop(self, y):
        """
        Tính chi phí dựa trên lớp của mẫu.
        
        Args:
            y: Nhãn
            
        Returns:
            numpy.ndarray: Chi phí theo lớp
        """
        rng = np.random.RandomState(self.random_state)
        chi_phi = np.array([self.CHI_PHI_THEO_LOP[label] for label in y])
        
        # Thêm nhiễu nhỏ để mô phỏng sự biến động tự nhiên
        nhieu = rng.uniform(-0.1, 0.1, size=len(y))
        chi_phi = np.clip(chi_phi + nhieu, 0.5, 3.0)
        
        return chi_phi
    
    def tong_chi_phi(self, indices):
        """
        Tính tổng chi phí cho một tập con mẫu được chọn.
        
        Args:
            indices: Chỉ số các mẫu được chọn
            
        Returns:
            float: Tổng chi phí
        """
        if self.chi_phi_mau is None:
            raise ValueError("Cần gọi tinh_chi_phi() trước!")
        return np.sum(self.chi_phi_mau[indices])
    
    def ngan_sach_toi_da(self, ty_le_budget):
        """
        Tính ngân sách tối đa dựa trên tỷ lệ budget.
        
        Args:
            ty_le_budget: Tỷ lệ budget (0.0 đến 1.0)
            
        Returns:
            float: Ngân sách tối đa cho phép
        """
        if self.chi_phi_mau is None:
            raise ValueError("Cần gọi tinh_chi_phi() trước!")
        return np.sum(self.chi_phi_mau) * ty_le_budget
    
    def in_thong_ke(self):
        """In thống kê chi phí."""
        if self.chi_phi_mau is None:
            print("Chưa tính chi phí. Hãy gọi tinh_chi_phi() trước.")
            return
        
        print(f"\n=== THỐNG KÊ CHI PHÍ ({self.loai_chi_phi}) ===")
        print(f"Số mẫu:        {len(self.chi_phi_mau)}")
        print(f"Chi phí TB:     {np.mean(self.chi_phi_mau):.3f}")
        print(f"Chi phí min:    {np.min(self.chi_phi_mau):.3f}")
        print(f"Chi phí max:    {np.max(self.chi_phi_mau):.3f}")
        print(f"Tổng chi phí:   {np.sum(self.chi_phi_mau):.3f}")
        print(f"Độ lệch chuẩn:  {np.std(self.chi_phi_mau):.3f}")


if __name__ == '__main__':
    from data_loader import tai_du_lieu, chuan_bi_du_lieu
    
    data = tai_du_lieu()
    prepared = chuan_bi_du_lieu(data)
    
    # Thử cả 3 loại chi phí
    for loai in ['uniform', 'difficulty', 'class_dependent']:
        model = MoHinhChiPhi(loai_chi_phi=loai)
        costs = model.tinh_chi_phi(prepared['X_train'], prepared['y_train'])
        model.in_thong_ke()
