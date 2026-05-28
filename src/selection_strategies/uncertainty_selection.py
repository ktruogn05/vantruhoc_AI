# -*- coding: utf-8 -*-
"""
Chiến lược 4: Chọn dựa trên độ không chắc chắn (Uncertainty Sampling).
Active Learning: chọn mẫu mà mô hình ít tự tin nhất.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression


class ChonTheoDoKhongChacChan:
    """Chọn mẫu theo Uncertainty Sampling (Active Learning)."""
    
    TEN = "Uncertainty Sampling"
    TEN_NGAN = "Uncertainty"
    
    def __init__(self, tieu_chi='entropy', random_state=42):
        self.tieu_chi = tieu_chi
        self.random_state = random_state
    
    def chon(self, X, y, so_mau, chi_phi=None, ngan_sach=None):
        """Chọn mẫu theo uncertainty sampling."""
        rng = np.random.RandomState(self.random_state)
        n = len(X)
        so_mau = min(so_mau, n)
        
        # Bước 1: Khởi tạo tập seed (mỗi lớp ít nhất 2 mẫu)
        cac_lop = np.unique(y)
        seed_indices = []
        for lop in cac_lop:
            idx_lop = np.where(y == lop)[0]
            chon = rng.choice(idx_lop, size=min(2, len(idx_lop)), replace=False)
            seed_indices.extend(chon)
        seed_indices = list(set(seed_indices))
        
        if len(seed_indices) >= so_mau:
            return np.sort(np.array(seed_indices[:so_mau]))
        
        da_chon = set(seed_indices)
        chua_chon = set(range(n)) - da_chon
        tong_chi_phi = 0.0
        if chi_phi is not None:
            tong_chi_phi = sum(chi_phi[i] for i in da_chon)
        
        # Bước 2: Lặp chọn mẫu theo uncertainty
        while len(da_chon) < so_mau and chua_chon:
            idx_train = np.array(list(da_chon))
            model = LogisticRegression(max_iter=1000, random_state=self.random_state,
                                       multi_class='multinomial')
            model.fit(X[idx_train], y[idx_train])
            
            idx_pool = np.array(list(chua_chon))
            proba = model.predict_proba(X[idx_pool])
            diem = self._tinh_uncertainty(proba)
            
            batch_size = min(max(1, (so_mau - len(da_chon)) // 5 + 1), len(idx_pool))
            top_indices = np.argsort(diem)[-batch_size:]
            
            added = False
            for i in top_indices:
                idx = idx_pool[i]
                if chi_phi is not None and ngan_sach is not None:
                    if tong_chi_phi + chi_phi[idx] > ngan_sach:
                        continue
                    tong_chi_phi += chi_phi[idx]
                da_chon.add(idx)
                chua_chon.discard(idx)
                added = True
                if len(da_chon) >= so_mau:
                    break
            
            if not added:
                break
        
        return np.sort(np.array(list(da_chon)))
    
    def _tinh_uncertainty(self, proba):
        """Tính điểm uncertainty."""
        if self.tieu_chi == 'least_confidence':
            return 1.0 - np.max(proba, axis=1)
        elif self.tieu_chi == 'margin':
            sorted_p = np.sort(proba, axis=1)
            return 1.0 - (sorted_p[:, -1] - sorted_p[:, -2])
        elif self.tieu_chi == 'entropy':
            eps = 1e-10
            return -np.sum(proba * np.log(proba + eps), axis=1)
        else:
            raise ValueError(f"Tiêu chí không hợp lệ: {self.tieu_chi}")
