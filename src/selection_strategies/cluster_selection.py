# -*- coding: utf-8 -*-
"""
Chiến lược 3: Chọn dựa trên phân cụm (Cluster-based Selection).

Sử dụng K-Means clustering trên không gian đặc trưng, sau đó chọn
các mẫu gần centroid nhất từ mỗi cụm. Đảm bảo tính đa dạng
(diversity) cao bằng cách bao phủ toàn bộ không gian dữ liệu.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances


class ChonTheoCum:
    """
    Chọn mẫu đại diện dựa trên phân cụm K-Means.
    
    Ưu điểm:
    - Đảm bảo tính đa dạng (diversity) cao
    - Bao phủ tốt không gian đặc trưng
    - Chọn mẫu đại diện (representative) từ mỗi vùng
    
    Nhược điểm:
    - Phụ thuộc vào số cụm (hyperparameter)
    - K-Means giả định cụm hình cầu
    - Không xét đến nhãn lớp trực tiếp
    """
    
    TEN = "Phân cụm (Cluster-based)"
    TEN_NGAN = "Cluster"
    
    def __init__(self, random_state=42):
        """
        Khởi tạo.
        
        Args:
            random_state: Seed cho tái tạo kết quả
        """
        self.random_state = random_state
    
    def chon(self, X, y, so_mau, chi_phi=None, ngan_sach=None):
        """
        Chọn mẫu đại diện bằng phân cụm K-Means.
        
        Quy trình:
        1. Phân cụm dữ liệu thành so_mau cụm bằng K-Means
        2. Từ mỗi cụm, chọn mẫu gần centroid nhất
        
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
        
        if chi_phi is not None and ngan_sach is not None:
            return self._chon_voi_ngan_sach(X, y, chi_phi, ngan_sach, so_mau)
        
        # Bước 1: Phân cụm K-Means
        so_cum = min(so_mau, n)
        kmeans = KMeans(
            n_clusters=so_cum,
            random_state=self.random_state,
            n_init=10,
            max_iter=300
        )
        nhan_cum = kmeans.fit_predict(X)
        centroids = kmeans.cluster_centers_
        
        # Bước 2: Từ mỗi cụm, chọn mẫu gần centroid nhất
        da_chon = []
        for i in range(so_cum):
            idx_cum = np.where(nhan_cum == i)[0]
            if len(idx_cum) == 0:
                continue
            
            # Tính khoảng cách từ mỗi mẫu trong cụm đến centroid
            khoang_cach = np.linalg.norm(X[idx_cum] - centroids[i], axis=1)
            # Chọn mẫu gần nhất
            mau_gan_nhat = idx_cum[np.argmin(khoang_cach)]
            da_chon.append(mau_gan_nhat)
        
        return np.sort(np.array(da_chon))
    
    def _chon_voi_ngan_sach(self, X, y, chi_phi, ngan_sach, so_mau_du_kien):
        """
        Chọn theo cụm dưới ràng buộc ngân sách.
        
        Ưu tiên chọn mẫu gần centroid nhất, bỏ qua mẫu quá đắt.
        
        Args:
            X: Ma trận đặc trưng
            y: Nhãn
            chi_phi: Chi phí mỗi mẫu
            ngan_sach: Ngân sách tối đa
            so_mau_du_kien: Số mẫu dự kiến (để xác định số cụm)
            
        Returns:
            numpy.ndarray: Chỉ số các mẫu được chọn
        """
        n = len(X)
        # Dùng nhiều cụm hơn để có backup khi mẫu gần nhất quá đắt
        so_cum = min(int(so_mau_du_kien * 1.5), n)
        
        kmeans = KMeans(
            n_clusters=so_cum,
            random_state=self.random_state,
            n_init=10,
            max_iter=300
        )
        nhan_cum = kmeans.fit_predict(X)
        centroids = kmeans.cluster_centers_
        
        # Sắp xếp mẫu ứng viên theo khoảng cách đến centroid
        ung_vien = []
        for i in range(so_cum):
            idx_cum = np.where(nhan_cum == i)[0]
            if len(idx_cum) == 0:
                continue
            khoang_cach = np.linalg.norm(X[idx_cum] - centroids[i], axis=1)
            # Lấy mẫu gần nhất trong mỗi cụm
            sap_xep = idx_cum[np.argsort(khoang_cach)]
            for idx in sap_xep:
                ung_vien.append((idx, khoang_cach[np.where(idx_cum == idx)[0][0]]))
                break  # Chỉ lấy mẫu gần nhất
        
        # Sắp xếp theo khoảng cách (ưu tiên đại diện tốt nhất)
        ung_vien.sort(key=lambda x: x[1])
        
        da_chon = []
        tong_chi_phi = 0.0
        for idx, _ in ung_vien:
            if tong_chi_phi + chi_phi[idx] <= ngan_sach:
                da_chon.append(idx)
                tong_chi_phi += chi_phi[idx]
        
        return np.sort(np.array(da_chon))
