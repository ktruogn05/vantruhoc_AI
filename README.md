# Tối ưu lựa chọn tập dữ liệu huấn luyện dưới ràng buộc chi phí

## Mô tả

Nghiên cứu bài toán lựa chọn tập con dữ liệu tối ưu dưới ràng buộc chi phí, sử dụng dataset **Digits** (scikit-learn). So sánh 6 chiến lược chọn mẫu và đánh giá tác động đến hiệu năng phân loại.

## Bài toán tối ưu

```
max f(S) = α·Representativeness(S) + β·Diversity(S) + γ·Quality(S)
s.t. Σ cost(i) ≤ Budget,  ∀i ∈ S
```

## Chiến lược lựa chọn dữ liệu

| # | Chiến lược | Mô tả |
|---|-----------|-------|
| 1 | **Random** | Chọn ngẫu nhiên (baseline) |
| 2 | **Stratified** | Chọn phân tầng theo lớp |
| 3 | **Cluster-based** | K-Means clustering, chọn mẫu gần centroid |
| 4 | **Uncertainty Sampling** | Active Learning - chọn mẫu mô hình kém tự tin |
| 5 | **Submodular (Facility Location)** | Tối ưu submodular với greedy algorithm |
| 6 | **Hybrid** | Kết hợp Diversity + Uncertainty |

## Mô hình phân loại

- k-NN (k=5, distance weighting)
- Logistic Regression (multinomial)
- Decision Tree (max_depth=10)
- SVM (RBF kernel, C=1.0)

## Cấu trúc dự án

```
├── src/
│   ├── data_loader.py              # Tải & tiền xử lý dữ liệu
│   ├── cost_model.py               # Mô hình chi phí gán nhãn
│   ├── classifiers.py              # 4 mô hình phân loại
│   ├── evaluation.py               # Đánh giá & trực quan hóa
│   ├── optimization.py             # Bài toán tối ưu tổng hợp
│   ├── run_experiments.py          # Script chạy thực nghiệm
│   └── selection_strategies/
│       ├── random_selection.py
│       ├── stratified_selection.py
│       ├── cluster_selection.py
│       ├── uncertainty_selection.py
│       ├── submodular_selection.py
│       └── hybrid_selection.py
├── notebooks/
│   └── main_experiment.ipynb       # Notebook thực nghiệm
├── results/                        # Kết quả (tự động tạo)
└── requirements.txt
```

## Cài đặt & Chạy

```bash
# Cài dependencies
pip install -r requirements.txt

# Chạy script thực nghiệm
python -m src.run_experiments

# Hoặc mở Jupyter Notebook
jupyter notebook notebooks/main_experiment.ipynb
```

## Kết quả

Sau khi chạy, thư mục `results/` sẽ chứa:
- `ket_qua_thuc_nghiem.csv` - Bảng kết quả chi tiết
- `learning_curves.png` - Learning curves
- `heatmap_f1.png` - Heatmap F1-Score
- `so_sanh_accuracy_svm.png` - Bar chart so sánh
- `cost_accuracy_tradeoff.png` - Cost-Accuracy tradeoff
- `confusion_matrix.png` - Confusion matrix so sánh
- `tsne_chon_mau.png` - t-SNE visualization