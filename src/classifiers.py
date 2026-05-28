# -*- coding: utf-8 -*-
"""
Module chứa các mô hình phân loại cho thực nghiệm.

Các mô hình:
1. k-NN (k-Nearest Neighbors)
2. Logistic Regression
3. Decision Tree
4. SVM (Support Vector Machine)
"""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC


def lay_tat_ca_mo_hinh(random_state=42):
    """
    Trả về dict chứa tất cả mô hình phân loại đã cấu hình.
    
    Args:
        random_state: Seed cho tái tạo kết quả
        
    Returns:
        dict: Mapping tên → (mô hình, tên đầy đủ tiếng Việt)
    """
    return {
        'knn': (
            KNeighborsClassifier(n_neighbors=5, weights='distance'),
            'k-NN (k=5, distance)'
        ),
        'logistic': (
            LogisticRegression(
                max_iter=1000,
                random_state=random_state,
                multi_class='multinomial',
                solver='lbfgs'
            ),
            'Logistic Regression'
        ),
        'tree': (
            DecisionTreeClassifier(
                max_depth=10,
                criterion='gini',
                random_state=random_state
            ),
            'Decision Tree (depth=10)'
        ),
        'svm': (
            SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                random_state=random_state,
                probability=True
            ),
            'SVM (RBF, C=1.0)'
        ),
    }


def huan_luyen_va_du_doan(model, X_train, y_train, X_test):
    """
    Huấn luyện mô hình và đưa ra dự đoán.
    
    Args:
        model: Mô hình scikit-learn
        X_train: Dữ liệu huấn luyện
        y_train: Nhãn huấn luyện
        X_test: Dữ liệu kiểm tra
        
    Returns:
        numpy.ndarray: Dự đoán trên tập test
    """
    from sklearn.base import clone
    mo_hinh = clone(model)
    mo_hinh.fit(X_train, y_train)
    return mo_hinh.predict(X_test)
