# -*- coding: utf-8 -*-
"""
Chiến lược 2: Chọn phân tầng (Stratified Selection).

Đảm bảo mỗi lớp (chữ số 0-9) được đại diện tỷ lệ trong tập con được chọn.
Đây là cải tiến so với chọn ngẫu nhiên, đặc biệt quan trọng khi budget nhỏ.
"""

import numpy as np


class ChonPhanTang:
    """
    Chọn mẫu phân tầng theo lớp, đảm bảo tỷ lệ đại diện.
    
    Ưu điểm:
    - Đảm bảo mỗi lớp được đại diện
    - Tránh trường hợp một số lớp bị bỏ sót
    
    Nhược điểm:
    - Không xét đến tính đa dạng trong cùng một lớp
    - Không tối ưu cho mẫu khó/dễ
    """
    
    TEN = "Phân tầng (Stratified)"
    TEN_NGAN = "Stratified"
    
    def __init__(self, random_state=42):
        """
        Khởi tạo.
        
        Args:
            random_state: Seed cho tái tạo kết quả
        """
        self.random_state = random_state
    
    def chon(self, X, y, so_mau, chi_phi=None, ngan_sach=None):
        """
        Chọn so_mau mẫu với phân bố tỷ lệ theo lớp.
        
        Args:
            X: Ma trận đặc trưng
            y: Nhãn
            so_mau: Số mẫu cần chọn
            chi_phi: Vector chi phí (tùy chọn)
            ngan_sach: Ngân sách tối đa (tùy chọn)
            
        Returns:
            numpy.ndarray: Chỉ số các mẫu được chọn
        """
        rng = np.random.RandomState(self.random_state)
        n = len(X)
        so_mau = min(so_mau, n)
        
        cac_lop = np.unique(y)
        da_chon = []
        
        if chi_phi is not None and ngan_sach is not None:
            return self._chon_voi_ngan_sach(X, y, chi_phi, ngan_sach, rng)
        
        # Tính số mẫu cần chọn từ mỗi lớp (tỷ lệ)
        for lop in cac_lop:
            idx_lop = np.where(y == lop)[0]
            ty_le = len(idx_lop) / n
            so_chon_lop = max(1, int(np.round(so_mau * ty_le)))
            so_chon_lop = min(so_chon_lop, len(idx_lop))
            
            chon_trong_lop = rng.choice(idx_lop, size=so_chon_lop, replace=False)
            da_chon.extend(chon_trong_lop)
        
        # Điều chỉnh nếu chọn thừa hoặc thiếu
        da_chon = np.array(da_chon)
        if len(da_chon) > so_mau:
            da_chon = rng.choice(da_chon, size=so_mau, replace=False)
        
        return np.sort(da_chon)
    
    def _chon_voi_ngan_sach(self, X, y, chi_phi, ngan_sach, rng):
        """
        Chọn phân tầng dưới ràng buộc ngân sách.
        Ưu tiên chọn đều từ mỗi lớp, ưu tiên mẫu chi phí thấp.
        
        Args:
            X: Ma trận đặc trưng
            y: Nhãn
            chi_phi: Chi phí mỗi mẫu
            ngan_sach: Ngân sách tối đa
            rng: Random state
            
        Returns:
            numpy.ndarray: Chỉ số các mẫu được chọn
        """
        cac_lop = np.unique(y)
        da_chon = []
        tong_chi_phi = 0.0
        
        # Tạo hàng đợi cho mỗi lớp (shuffle ngẫu nhiên)
        hang_doi = {}
        for lop in cac_lop:
            idx_lop = np.where(y == lop)[0]
            rng.shuffle(idx_lop)
            hang_doi[lop] = list(idx_lop)
        
        # Round-robin: chọn lần lượt từ mỗi lớp
        con_mau = True
        while con_mau:
            con_mau = False
            for lop in cac_lop:
                if hang_doi[lop]:
                    idx = hang_doi[lop].pop(0)
                    if tong_chi_phi + chi_phi[idx] <= ngan_sach:
                        da_chon.append(idx)
                        tong_chi_phi += chi_phi[idx]
                        con_mau = True
        
        return np.sort(np.array(da_chon))
