# -*- coding: utf-8 -*-
"""
Package chứa các chiến lược lựa chọn dữ liệu.

Các chiến lược:
1. Random: Chọn ngẫu nhiên (baseline)
2. Stratified: Chọn phân tầng theo lớp
3. Cluster-based: Chọn dựa trên phân cụm K-Means
4. Uncertainty: Chọn dựa trên độ không chắc chắn
5. Submodular: Facility Location (tối ưu submodular)
6. Hybrid: Kết hợp diversity + uncertainty
"""

from .random_selection import ChonNgauNhien
from .stratified_selection import ChonPhanTang
from .cluster_selection import ChonTheoCum
from .uncertainty_selection import ChonTheoDoKhongChacChan
from .submodular_selection import ChonSubmodular
from .hybrid_selection import ChonKetHop

# Mapping tên chiến lược → class
TAT_CA_CHIEN_LUOC = {
    'random': ChonNgauNhien,
    'stratified': ChonPhanTang,
    'cluster': ChonTheoCum,
    'uncertainty': ChonTheoDoKhongChacChan,
    'submodular': ChonSubmodular,
    'hybrid': ChonKetHop,
}

__all__ = [
    'ChonNgauNhien', 'ChonPhanTang', 'ChonTheoCum',
    'ChonTheoDoKhongChacChan', 'ChonSubmodular', 'ChonKetHop',
    'TAT_CA_CHIEN_LUOC',
]
