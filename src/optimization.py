# -*- coding: utf-8 -*-
"""
Module bài toán tối ưu tổng hợp.

Định nghĩa hàm mục tiêu kết hợp 3 yếu tố:
- Representativeness (Tính đại diện)
- Diversity (Tính đa dạng)
- Quality (Chất lượng mô hình dự kiến)

Giải bằng greedy search dưới ràng buộc budget.
"""

import numpy as np
from sklearn.metrics.pairwise import rbf_kernel, pairwise_distances
from sklearn.cluster import KMeans


class ToiUuLuaChon:
    """
    Bài toán tối ưu tổng hợp cho lựa chọn dữ liệu.
    
    max_{S} f(S) = alpha * Rep(S) + beta * Div(S) + gamma * Qual(S)
    s.t.   sum_{i in S} c_i <= Budget
    
    Trong đó:
    - Rep(S): Facility Location (tính đại diện)
    - Div(S): Determinantal diversity (tính đa dạng)
    - Qual(S): Ước lượng chất lượng mô hình
    """
    
    def __init__(self, alpha=0.4, beta=0.3, gamma=0.3, random_state=42):
        """
        Khởi tạo.
        
        Args:
            alpha: Trọng số cho representativeness
            beta: Trọng số cho diversity
            gamma: Trọng số cho quality
            random_state: Seed
        """
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.random_state = random_state
    
    def tinh_representativeness(self, X, indices):
        """
        Tính Facility Location value: f(S) = sum_i max_{j in S} sim(i, j).
        
        Args:
            X: Toàn bộ dữ liệu
            indices: Chỉ số mẫu được chọn
            
        Returns:
            float: Giá trị representativeness (chuẩn hóa [0, 1])
        """
        if len(indices) == 0:
            return 0.0
        
        sim_matrix = rbf_kernel(X, X[indices])
        fl_value = np.sum(np.max(sim_matrix, axis=1))
        
        # Chuẩn hóa bằng giá trị tối đa lý thuyết
        max_value = len(X)  # Khi sim = 1 cho mọi mẫu
        return fl_value / max_value
    
    def tinh_diversity(self, X, indices):
        """
        Tính tính đa dạng: trung bình khoảng cách giữa các mẫu được chọn.
        
        Args:
            X: Toàn bộ dữ liệu
            indices: Chỉ số mẫu được chọn
            
        Returns:
            float: Giá trị diversity (chuẩn hóa [0, 1])
        """
        if len(indices) < 2:
            return 0.0
        
        X_sub = X[indices]
        dist = pairwise_distances(X_sub)
        # Trung bình khoảng cách (bỏ đường chéo)
        n = len(indices)
        avg_dist = np.sum(dist) / (n * (n - 1))
        
        # Chuẩn hóa bằng khoảng cách trung bình toàn bộ dataset
        # (lấy mẫu ngẫu nhiên để ước lượng nếu dataset lớn)
        rng = np.random.RandomState(self.random_state)
        sample_size = min(200, len(X))
        sample_idx = rng.choice(len(X), size=sample_size, replace=False)
        dist_all = pairwise_distances(X[sample_idx])
        avg_dist_all = np.sum(dist_all) / (sample_size * (sample_size - 1))
        
        return min(avg_dist / max(avg_dist_all, 1e-10), 1.0)
    
    def tinh_class_coverage(self, y, indices):
        """
        Tính mức độ bao phủ lớp: tỷ lệ lớp có ít nhất 1 mẫu.
        
        Args:
            y: Nhãn toàn bộ
            indices: Chỉ số mẫu được chọn
            
        Returns:
            float: Tỷ lệ bao phủ lớp [0, 1]
        """
        if len(indices) == 0:
            return 0.0
        
        all_classes = set(np.unique(y))
        selected_classes = set(np.unique(y[indices]))
        return len(selected_classes) / len(all_classes)
    
    def ham_muc_tieu(self, X, y, indices):
        """
        Tính giá trị hàm mục tiêu tổng hợp.
        
        Args:
            X: Toàn bộ dữ liệu
            y: Nhãn
            indices: Chỉ số mẫu được chọn
            
        Returns:
            dict: Giá trị hàm mục tiêu và từng thành phần
        """
        rep = self.tinh_representativeness(X, indices)
        div = self.tinh_diversity(X, indices)
        qual = self.tinh_class_coverage(y, indices)
        
        tong = self.alpha * rep + self.beta * div + self.gamma * qual
        
        return {
            'tong_hop': tong,
            'representativeness': rep,
            'diversity': div,
            'class_coverage': qual,
            'alpha': self.alpha,
            'beta': self.beta,
            'gamma': self.gamma,
        }
    
    def greedy_toi_uu(self, X, y, chi_phi, ngan_sach):
        """
        Giải bài toán tối ưu bằng greedy search dưới ràng buộc budget.
        
        Mỗi bước chọn mẫu tối đa hóa marginal gain / cost.
        
        Args:
            X: Ma trận đặc trưng
            y: Nhãn
            chi_phi: Chi phí mỗi mẫu
            ngan_sach: Ngân sách tối đa
            
        Returns:
            tuple: (indices được chọn, giá trị hàm mục tiêu cuối cùng)
        """
        n = len(X)
        sim_matrix = rbf_kernel(X)
        
        da_chon = []
        max_sim = np.zeros(n)
        tong_chi_phi = 0.0
        chua_chon = set(range(n))
        
        while chua_chon:
            best_gain = -np.inf
            best_idx = -1
            
            for j in chua_chon:
                if tong_chi_phi + chi_phi[j] > ngan_sach:
                    continue
                
                # Marginal gain cho representativeness
                rep_gain = np.sum(np.maximum(0, sim_matrix[:, j] - max_sim)) / n
                
                # Marginal gain cho diversity (khoảng cách min đến tập đã chọn)
                if da_chon:
                    min_dist = np.min([np.linalg.norm(X[j] - X[k]) for k in da_chon])
                else:
                    min_dist = 1.0
                
                # Class coverage gain
                if da_chon:
                    current_classes = set(y[da_chon])
                    class_gain = 1.0 if y[j] not in current_classes else 0.0
                else:
                    class_gain = 1.0
                
                total_gain = (self.alpha * rep_gain +
                              self.beta * min_dist +
                              self.gamma * class_gain)
                
                # Cost-benefit ratio
                total_gain /= max(chi_phi[j], 1e-10)
                
                if total_gain > best_gain:
                    best_gain = total_gain
                    best_idx = j
            
            if best_idx == -1:
                break
            
            da_chon.append(best_idx)
            chua_chon.discard(best_idx)
            max_sim = np.maximum(max_sim, sim_matrix[:, best_idx])
            tong_chi_phi += chi_phi[best_idx]
        
        indices = np.array(da_chon)
        gia_tri = self.ham_muc_tieu(X, y, indices)
        
        return indices, gia_tri
    
    def in_ket_qua_toi_uu(self, X, y, indices_dict):
        """
        In bảng so sánh giá trị hàm mục tiêu cho các chiến lược.
        
        Args:
            X: Ma trận đặc trưng
            y: Nhãn
            indices_dict: Dict {tên strategy: indices}
        """
        print(f"\n{'='*80}")
        print(f"{'ĐÁNH GIÁ HÀM MỤC TIÊU TỐI ƯU':^80}")
        print(f"{'='*80}")
        print(f"{'Chiến lược':<25} {'Tổng hợp':>10} {'Rep.':>10} {'Div.':>10} {'Coverage':>10} {'#Mẫu':>6}")
        print(f"{'-'*80}")
        
        for ten, indices in indices_dict.items():
            gia_tri = self.ham_muc_tieu(X, y, indices)
            print(f"{ten:<25} {gia_tri['tong_hop']:>10.4f} "
                  f"{gia_tri['representativeness']:>10.4f} "
                  f"{gia_tri['diversity']:>10.4f} "
                  f"{gia_tri['class_coverage']:>10.4f} "
                  f"{len(indices):>6}")
