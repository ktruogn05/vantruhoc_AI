# -*- coding: utf-8 -*-
"""
Chiến lược 6: Kết hợp Diversity + Uncertainty (Hybrid Selection).

Giai đoạn 1 (Diversity): Dùng K-Means clustering để chọn tập seed đa dạng
Giai đoạn 2 (Uncertainty): Active Learning để chọn mẫu thông tin nhất
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression


class ChonKetHop:
    """
    Kết hợp diversity (cluster-based) và uncertainty sampling.
    
    Ưu điểm:
    - Tránh cold-start problem của uncertainty sampling
    - Cân bằng giữa khám phá (exploration) và khai thác (exploitation)
    - Thường cho kết quả tốt nhất overall
    
    Nhược điểm:
    - Phức tạp hơn, nhiều hyperparameter hơn
    - Thời gian tính toán cao hơn
    """
    
    TEN = "Kết hợp (Hybrid)"
    TEN_NGAN = "Hybrid"
    
    def __init__(self, ty_le_diversity=0.4, random_state=42):
        """
        Khởi tạo.
        
        Args:
            ty_le_diversity: Tỷ lệ mẫu chọn bằng diversity (phần còn lại = uncertainty)
            random_state: Seed cho tái tạo kết quả
        """
        self.ty_le_diversity = ty_le_diversity
        self.random_state = random_state
    
    def chon(self, X, y, so_mau, chi_phi=None, ngan_sach=None):
        """
        Chọn mẫu kết hợp diversity + uncertainty.
        
        Args:
            X: Ma trận đặc trưng
            y: Nhãn
            so_mau: Số mẫu cần chọn
            chi_phi: Vector chi phí (tùy chọn)
            ngan_sach: Ngân sách tối đa (tùy chọn)
            
        Returns:
            numpy.ndarray: Chỉ số các mẫu được chọn
        """
        n = len(X)
        so_mau = min(so_mau, n)
        
        # Pha 1: Diversity - chọn bằng K-Means clustering
        so_diversity = max(10, int(so_mau * self.ty_le_diversity))
        so_diversity = min(so_diversity, so_mau)
        
        da_chon = self._chon_diversity(X, so_diversity)
        
        tong_chi_phi = 0.0
        if chi_phi is not None:
            tong_chi_phi = sum(chi_phi[i] for i in da_chon)
        
        # Pha 2: Uncertainty - chọn mẫu mô hình kém tự tin nhất
        so_uncertainty = so_mau - len(da_chon)
        if so_uncertainty > 0:
            them = self._chon_uncertainty(
                X, y, da_chon, so_uncertainty,
                chi_phi, ngan_sach, tong_chi_phi
            )
            da_chon = list(set(da_chon) | set(them))
        
        return np.sort(np.array(da_chon[:so_mau]))
    
    def _chon_diversity(self, X, so_mau):
        """
        Pha 1: Chọn mẫu đa dạng bằng K-Means.
        
        Args:
            X: Ma trận đặc trưng
            so_mau: Số mẫu cần chọn
            
        Returns:
            list: Chỉ số các mẫu diversity
        """
        so_cum = min(so_mau, len(X))
        kmeans = KMeans(
            n_clusters=so_cum,
            random_state=self.random_state,
            n_init=10
        )
        nhan_cum = kmeans.fit_predict(X)
        centroids = kmeans.cluster_centers_
        
        da_chon = []
        for i in range(so_cum):
            idx_cum = np.where(nhan_cum == i)[0]
            if len(idx_cum) == 0:
                continue
            khoang_cach = np.linalg.norm(X[idx_cum] - centroids[i], axis=1)
            da_chon.append(idx_cum[np.argmin(khoang_cach)])
        
        return da_chon
    
    def _chon_uncertainty(self, X, y, da_chon, so_them, chi_phi, ngan_sach, tong_cp):
        """
        Pha 2: Chọn mẫu theo uncertainty sampling.
        
        Args:
            X: Ma trận đặc trưng
            y: Nhãn
            da_chon: Chỉ số mẫu đã chọn
            so_them: Số mẫu cần thêm
            chi_phi: Chi phí mỗi mẫu
            ngan_sach: Ngân sách tối đa
            tong_cp: Tổng chi phí hiện tại
            
        Returns:
            list: Chỉ số các mẫu uncertainty
        """
        them = []
        da_chon_set = set(da_chon)
        chua_chon = list(set(range(len(X))) - da_chon_set)
        
        if not chua_chon:
            return them
        
        # Huấn luyện mô hình trên tập đã chọn
        idx_train = np.array(list(da_chon_set))
        model = LogisticRegression(
            max_iter=1000,
            random_state=self.random_state,
            multi_class='multinomial'
        )
        
        try:
            model.fit(X[idx_train], y[idx_train])
        except Exception:
            # Nếu không đủ dữ liệu, chọn ngẫu nhiên
            rng = np.random.RandomState(self.random_state)
            return list(rng.choice(chua_chon, size=min(so_them, len(chua_chon)), replace=False))
        
        # Tính entropy cho mẫu chưa chọn
        idx_pool = np.array(chua_chon)
        proba = model.predict_proba(X[idx_pool])
        epsilon = 1e-10
        entropy = -np.sum(proba * np.log(proba + epsilon), axis=1)
        
        # Sắp xếp theo entropy giảm dần
        thu_tu = np.argsort(entropy)[::-1]
        
        for rank in thu_tu:
            if len(them) >= so_them:
                break
            idx = idx_pool[rank]
            if chi_phi is not None and ngan_sach is not None:
                if tong_cp + chi_phi[idx] > ngan_sach:
                    continue
                tong_cp += chi_phi[idx]
            them.append(idx)
        
        return them
