# -*- coding: utf-8 -*-
"""
Chiến lược 1: Chọn ngẫu nhiên (Random Selection) - BASELINE.

Đây là chiến lược đơn giản nhất, chọn ngẫu nhiên một tập con từ tập huấn luyện.
Được sử dụng làm baseline để so sánh với các chiến lược phức tạp hơn.
"""

import numpy as np


class ChonNgauNhien:
    """
    Chọn ngẫu nhiên k mẫu từ tập dữ liệu.
    
    Ưu điểm:
    - Đơn giản, nhanh, không cần thông tin trước
    - Không thiên lệch (unbiased)
    
    Nhược điểm:
    - Không đảm bảo đại diện đều các lớp
    - Có thể bỏ sót các mẫu quan trọng
    """
    
    TEN = "Ngẫu nhiên (Random)"
    TEN_NGAN = "Random"
    
    def __init__(self, random_state=42):
        """
        Khởi tạo.
        
        Args:
            random_state: Seed cho tái tạo kết quả
        """
        self.random_state = random_state
    
    def chon(self, X, y, so_mau, chi_phi=None, ngan_sach=None):
        """
        Chọn ngẫu nhiên so_mau mẫu từ tập dữ liệu.
        
        Args:
            X: Ma trận đặc trưng (n_samples, n_features)
            y: Nhãn (n_samples,)
            so_mau: Số mẫu cần chọn
            chi_phi: Vector chi phí cho mỗi mẫu (tùy chọn)
            ngan_sach: Ngân sách tối đa (tùy chọn)
            
        Returns:
            numpy.ndarray: Chỉ số các mẫu được chọn
        """
        rng = np.random.RandomState(self.random_state)
        n = len(X)
        so_mau = min(so_mau, n)
        
        if chi_phi is not None and ngan_sach is not None:
            # Chọn dưới ràng buộc chi phí
            return self._chon_voi_ngan_sach(n, chi_phi, ngan_sach, rng)
        else:
            # Chọn đơn giản theo số lượng
            indices = rng.choice(n, size=so_mau, replace=False)
            return np.sort(indices)
    
    def _chon_voi_ngan_sach(self, n, chi_phi, ngan_sach, rng):
        """
        Chọn ngẫu nhiên các mẫu cho đến khi hết ngân sách.
        
        Args:
            n: Tổng số mẫu
            chi_phi: Chi phí mỗi mẫu
            ngan_sach: Ngân sách tối đa
            rng: Random state
            
        Returns:
            numpy.ndarray: Chỉ số các mẫu được chọn
        """
        thu_tu = rng.permutation(n)
        da_chon = []
        tong_chi_phi = 0.0
        
        for idx in thu_tu:
            if tong_chi_phi + chi_phi[idx] <= ngan_sach:
                da_chon.append(idx)
                tong_chi_phi += chi_phi[idx]
        
        return np.sort(np.array(da_chon))
