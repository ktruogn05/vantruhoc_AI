# -*- coding: utf-8 -*-
"""
Chiến lược 5: Tối ưu Submodular - Facility Location.

Facility Location là hàm submodular đo mức độ đại diện của tập con S
cho toàn bộ dữ liệu D. Thuật toán greedy đạt tỷ lệ xấp xỉ (1-1/e).

f(S) = sum_{i in D} max_{j in S} sim(i, j)
"""

import numpy as np
from sklearn.metrics.pairwise import rbf_kernel


class ChonSubmodular:
    """
    Chọn mẫu tối ưu bằng Facility Location (submodular optimization).
    
    Ưu điểm:
    - Cơ sở lý thuyết vững chắc (submodular optimization)
    - Đảm bảo tính đại diện (representativeness) tối ưu
    - Greedy algorithm có approximation ratio (1 - 1/e) ≈ 0.632
    
    Nhược điểm:
    - Chi phí tính toán O(n²) cho ma trận similarity
    - Cần chọn kernel phù hợp
    """
    
    TEN = "Submodular (Facility Location)"
    TEN_NGAN = "Submodular"
    
    def __init__(self, gamma=None, random_state=42):
        """
        Khởi tạo.
        
        Args:
            gamma: Tham số kernel RBF (None = auto)
            random_state: Seed cho tái tạo kết quả
        """
        self.gamma = gamma
        self.random_state = random_state
    
    def chon(self, X, y, so_mau, chi_phi=None, ngan_sach=None):
        """
        Chọn mẫu bằng greedy Facility Location.
        
        f(S) = sum_i max_{j in S} sim(i, j)
        Greedy: mỗi bước chọn mẫu tối đa hóa lợi ích biên (marginal gain).
        
        Args:
            X: Ma trận đặc trưng
            y: Nhãn (không sử dụng trực tiếp)
            so_mau: Số mẫu cần chọn
            chi_phi: Vector chi phí (tùy chọn)
            ngan_sach: Ngân sách tối đa (tùy chọn)
            
        Returns:
            numpy.ndarray: Chỉ số các mẫu được chọn
        """
        n = len(X)
        so_mau = min(so_mau, n)
        
        # Tính ma trận similarity bằng RBF kernel
        sim_matrix = rbf_kernel(X, gamma=self.gamma)
        
        # Greedy Facility Location
        da_chon = []
        # max_sim[i] = max similarity giữa mẫu i và các mẫu đã chọn
        max_sim = np.zeros(n)
        tong_chi_phi = 0.0
        chua_chon = set(range(n))
        
        for _ in range(so_mau):
            if not chua_chon:
                break
            
            # Tính marginal gain cho mỗi ứng viên
            loi_ich_tot_nhat = -np.inf
            mau_tot_nhat = -1
            
            for j in chua_chon:
                # Marginal gain = sum of max(0, sim(i,j) - max_sim[i]) for all i
                gain = np.sum(np.maximum(0, sim_matrix[:, j] - max_sim))
                
                # Nếu có ràng buộc chi phí, tính cost-benefit ratio
                if chi_phi is not None and ngan_sach is not None:
                    if tong_chi_phi + chi_phi[j] > ngan_sach:
                        continue
                    # Greedy cost-benefit: gain / cost
                    gain = gain / max(chi_phi[j], 1e-10)
                
                if gain > loi_ich_tot_nhat:
                    loi_ich_tot_nhat = gain
                    mau_tot_nhat = j
            
            if mau_tot_nhat == -1:
                break
            
            # Thêm mẫu tốt nhất
            da_chon.append(mau_tot_nhat)
            chua_chon.discard(mau_tot_nhat)
            max_sim = np.maximum(max_sim, sim_matrix[:, mau_tot_nhat])
            
            if chi_phi is not None:
                tong_chi_phi += chi_phi[mau_tot_nhat]
        
        return np.sort(np.array(da_chon))
