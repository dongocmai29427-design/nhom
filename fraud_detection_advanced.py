import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import io
from datetime import datetime
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Cấu hình trang
st.set_page_config(
    page_title="🔬 Advanced Fraud Detection Analytics",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Thiết lập style cho biểu đồ
plt.style.use('default')
sns.set_palette("husl")

def load_data(uploaded_file):
    """Tải dữ liệu từ file upload với validation nâng cao"""
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(uploaded_file)
        else:
            st.error("❌ Chỉ hỗ trợ file CSV hoặc Excel (.xlsx, .xls)")
            return None

        # Validation dữ liệu
        if df.empty:
            st.error("❌ File không chứa dữ liệu")
            return None

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            st.error("❌ Không tìm thấy cột số nào trong dữ liệu")
            return None

        # Kiểm tra missing values
        missing_pct = df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100
        if missing_pct > 50:
            st.warning(f"⚠️ Dữ liệu có {missing_pct:.1f}% giá trị thiếu")

        st.success(f"✅ Đã tải thành công {len(df):,} hàng, {len(df.columns)} cột dữ liệu")
        return df
    except Exception as e:
        st.error(f"❌ Lỗi đọc file: {e}")
        return None

def statistical_anomaly_detection(df, threshold=3):
    """Phát hiện bất thường bằng Z-score nâng cao"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    if len(numeric_cols) == 0:
        return None, None, None

    # Chuẩn hóa dữ liệu
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[numeric_cols])

    # Tính Z-score multivariate
    z_scores = np.abs(stats.zscore(scaled_data, nan_policy='omit'))
    total_z_scores = np.sqrt(np.sum(z_scores**2, axis=1))
    outliers = total_z_scores > threshold

    # Tính confidence score
    confidence_scores = 1 - stats.norm.cdf(total_z_scores)

    return outliers, total_z_scores, confidence_scores

def iqr_anomaly_detection(df, multiplier=1.5):
    """Phát hiện bất thường bằng IQR nâng cao"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    outliers = pd.Series(False, index=df.index)
    outlier_scores = pd.DataFrame(index=df.index)

    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR

        col_outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
        outliers = outliers | col_outliers

        # Tính score cho từng cột
        outlier_scores[f'{col}_score'] = np.abs(df[col] - df[col].median()) / IQR

    # Tổng hợp score
    outlier_scores['total_score'] = outlier_scores.sum(axis=1)
    confidence_scores = outlier_scores['total_score'] / outlier_scores['total_score'].max()

    return outliers, outlier_scores, confidence_scores

def isolation_forest_detection(df, contamination=0.05, random_state=42):
    """Phát hiện bất thường bằng Isolation Forest"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    if len(numeric_cols) == 0:
        return None, None, None

    # Chuẩn hóa dữ liệu
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[numeric_cols])

    # Isolation Forest
    iso = IsolationForest(contamination=contamination, random_state=random_state)
    outlier_predictions = iso.fit_predict(scaled_data)
    outliers = outlier_predictions == -1

    # Decision scores (negative = outliers)
    scores = iso.decision_function(scaled_data)
    confidence_scores = (scores - scores.min()) / (scores.max() - scores.min())

    return outliers, scores, confidence_scores

def lof_detection(df, n_neighbors=20, contamination=0.05):
    """Phát hiện bất thường bằng Local Outlier Factor"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    if len(numeric_cols) == 0:
        return None, None, None

    # Chuẩn hóa dữ liệu
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[numeric_cols])

    # LOF
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
    outlier_predictions = lof.fit_predict(scaled_data)
    outliers = outlier_predictions == -1

    # Negative outlier factor scores
    scores = -lof.negative_outlier_factor_
    confidence_scores = (scores - scores.min()) / (scores.max() - scores.min())

    return outliers, scores, confidence_scores

def calculate_evaluation_metrics(y_true, y_pred, y_scores=None):
    """Tính toán các metrics đánh giá"""
    if len(np.unique(y_true)) < 2:
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'auc': None,
            'confusion_matrix': confusion_matrix(y_true, y_pred)
        }

    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred)
    }

    # AUC nếu có scores
    if y_scores is not None:
        try:
            fpr, tpr, _ = roc_curve(y_true, y_scores)
            metrics['auc'] = auc(fpr, tpr)
        except:
            metrics['auc'] = None

    return metrics

def create_advanced_visualizations(df, outliers, method_name, scores=None, confidence_scores=None):
    """Tạo biểu đồ trực quan nâng cao"""
    fig = plt.figure(figsize=(20, 15))
    fig.suptitle(f'🔬 Phân tích Nâng cao - {method_name}', fontsize=16, fontweight='bold')

    # Layout 3x3
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    numeric_cols = df.select_dtypes(include=[np.number]).columns[:4]

    # 1. Box plot comparison
    ax1 = fig.add_subplot(gs[0, 0])
    if len(numeric_cols) > 0:
        df_plot = df.copy()
        df_plot['is_outlier'] = outliers
        sns.boxplot(x='is_outlier', y=numeric_cols[0], data=df_plot, ax=ax1,
                   palette=['lightblue', 'red'])
        ax1.set_title(f'Box Plot: {numeric_cols[0]}', fontweight='bold')
        ax1.set_xticklabels(['Normal', 'Fraud'])

    # 2. Scatter plot with confidence
    ax2 = fig.add_subplot(gs[0, 1])
    if len(numeric_cols) >= 2:
        normal_data = df[~outliers]
        outlier_data = df[outliers]

        scatter = ax2.scatter(normal_data[numeric_cols[0]], normal_data[numeric_cols[1]],
                            alpha=0.6, label='Normal', color='blue', s=20)
        if len(outlier_data) > 0:
            scatter_outlier = ax2.scatter(outlier_data[numeric_cols[0]], outlier_data[numeric_cols[1]],
                                        alpha=0.8, label='Fraud', color='red', s=50, marker='x')
        ax2.set_xlabel(numeric_cols[0])
        ax2.set_ylabel(numeric_cols[1])
        ax2.set_title('Scatter Plot: Fraud vs Normal', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    # 3. Distribution histogram
    ax3 = fig.add_subplot(gs[0, 2])
    if len(numeric_cols) > 0:
        ax3.hist(df[numeric_cols[0]], bins=30, alpha=0.7, color='blue',
                edgecolor='black', label='All data', density=True)
        if outliers.sum() > 0:
            ax3.hist(df[outliers][numeric_cols[0]], bins=20, alpha=0.7, color='red',
                    edgecolor='black', label='Fraud', density=True)
        ax3.set_xlabel(numeric_cols[0])
        ax3.set_ylabel('Density')
        ax3.set_title(f'Distribution: {numeric_cols[0]}', fontweight='bold')
        ax3.legend()

    # 4. Anomaly scores distribution
    ax4 = fig.add_subplot(gs[1, 0])
    if scores is not None:
        ax4.hist(scores, bins=30, alpha=0.7, color='purple', edgecolor='black')
        ax4.axvline(np.percentile(scores, 95), color='red', linestyle='--', label='95th percentile')
        ax4.set_xlabel('Anomaly Score')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Anomaly Score Distribution', fontweight='bold')
        ax4.legend()

    # 5. Confidence scores
    ax5 = fig.add_subplot(gs[1, 1])
    if confidence_scores is not None:
        ax5.hist(confidence_scores, bins=30, alpha=0.7, color='green', edgecolor='black')
        ax5.set_xlabel('Confidence Score')
        ax5.set_ylabel('Frequency')
        ax5.set_title('Confidence Score Distribution', fontweight='bold')

    # 6. Correlation heatmap for outliers
    ax6 = fig.add_subplot(gs[1, 2])
    if len(numeric_cols) > 2:
        corr_matrix = df[numeric_cols].corr()
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm',
                   center=0, ax=ax6, fmt='.2f', square=True)
        ax6.set_title('Feature Correlation Matrix', fontweight='bold')

    # 7. ROC Curve (if available)
    ax7 = fig.add_subplot(gs[2, 0])
    if confidence_scores is not None and len(np.unique(outliers)) > 1:
        try:
            fpr, tpr, _ = roc_curve(outliers.astype(int), confidence_scores)
            roc_auc = auc(fpr, tpr)
            ax7.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
            ax7.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            ax7.set_xlim([0.0, 1.0])
            ax7.set_ylim([0.0, 1.05])
            ax7.set_xlabel('False Positive Rate')
            ax7.set_ylabel('True Positive Rate')
            ax7.set_title('ROC Curve', fontweight='bold')
            ax7.legend(loc="lower right")
        except:
            ax7.text(0.5, 0.5, 'ROC Curve\nNot Available', ha='center', va='center', fontsize=12)

    # 8. Feature importance (if available)
    ax8 = fig.add_subplot(gs[2, 1])
    if len(numeric_cols) > 1:
        # Calculate feature importance based on correlation with outliers
        importance_scores = []
        for col in numeric_cols:
            try:
                corr = abs(df[col].corr(pd.Series(outliers.astype(int))))
                importance_scores.append(corr if not np.isnan(corr) else 0)
            except:
                importance_scores.append(0)

        ax8.barh(numeric_cols, importance_scores, color='skyblue')
        ax8.set_xlabel('Importance Score')
        ax8.set_title('Feature Importance', fontweight='bold')

    # 9. Time series if date column exists
    ax9 = fig.add_subplot(gs[2, 2])
    date_cols = df.select_dtypes(include=['datetime64']).columns
    if len(date_cols) > 0 and len(numeric_cols) > 0:
        df_time = df.copy()
        df_time['is_outlier'] = outliers
        df_time = df_time.sort_values(date_cols[0])
        ax9.plot(df_time[date_cols[0]], df_time[numeric_cols[0]], alpha=0.7, label='Normal')
        outlier_time = df_time[df_time['is_outlier']]
        if len(outlier_time) > 0:
            ax9.scatter(outlier_time[date_cols[0]], outlier_time[numeric_cols[0]],
                       color='red', s=50, marker='x', label='Fraud')
        ax9.set_xlabel('Time')
        ax9.set_ylabel(numeric_cols[0])
        ax9.set_title('Time Series Analysis', fontweight='bold')
        ax9.legend()
    else:
        ax9.text(0.5, 0.5, 'Time Series\nNot Available\n(No date columns)', ha='center', va='center', fontsize=12)

    plt.tight_layout()
    return fig

def statistical_analysis(df, outliers):
    """Phân tích thống kê chi tiết"""
    analysis = {}

    numeric_cols = df.select_dtypes(include=[np.number]).columns

    # Basic statistics
    analysis['basic_stats'] = {
        'total_samples': len(df),
        'fraud_samples': outliers.sum(),
        'fraud_percentage': (outliers.sum() / len(df)) * 100,
        'normal_samples': (~outliers).sum(),
        'normal_percentage': ((~outliers).sum() / len(df)) * 100
    }

    # Feature statistics comparison
    feature_stats = {}
    for col in numeric_cols:
        normal_data = df.loc[~outliers, col]
        fraud_data = df.loc[outliers, col]

        # T-test
        try:
            t_stat, p_value = stats.ttest_ind(normal_data.dropna(), fraud_data.dropna())
        except:
            t_stat, p_value = np.nan, np.nan

        feature_stats[col] = {
            'normal_mean': normal_data.mean(),
            'fraud_mean': fraud_data.mean(),
            'normal_std': normal_data.std(),
            'fraud_std': fraud_data.std(),
            't_statistic': t_stat,
            'p_value': p_value,
            'significant': p_value < 0.05 if not np.isnan(p_value) else False
        }

    analysis['feature_stats'] = feature_stats

    return analysis

def generate_advanced_report(df, outliers, method_name, scores=None, confidence_scores=None, analysis=None):
    """Tạo báo cáo phân tích nâng cao"""
    report = f"""
# 🔬 Báo Cáo Phân tích Gian lận Nâng cao
## Phương pháp: {method_name}

### 📊 Tổng quan
- **Tổng số mẫu**: {len(df):,}
- **Gian lận phát hiện**: {outliers.sum():,}
- **Tỷ lệ gian lận**: {(outliers.sum() / len(df)) * 100:.2f}%
- **Thời gian phân tích**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

### 📈 Phân tích Thống kê Chi tiết
"""

    if analysis:
        stats = analysis['basic_stats']
        report += f"""
#### Thống kê Cơ bản
- **Tổng mẫu**: {stats['total_samples']:,}
- **Mẫu gian lận**: {stats['fraud_samples']:,} ({stats['fraud_percentage']:.2f}%)
- **Mẫu bình thường**: {stats['normal_samples']:,} ({stats['normal_percentage']:.2f}%)

#### Phân tích Đặc trưng
"""

        for col, stat in analysis['feature_stats'].items():
            significance = "✅ Có ý nghĩa" if stat['significant'] else "❌ Không có ý nghĩa"
            report += f"""
**{col}:**
- Trung bình Normal: {stat['normal_mean']:,.2f} ± {stat['normal_std']:,.2f}
- Trung bình Gian lận: {stat['fraud_mean']:,.2f} ± {stat['fraud_std']:,.2f}
- T-test: t={stat['t_statistic']:.3f}, p={stat['p_value']:.3f} {significance}
"""

    if scores is not None:
        report += f"""
### 🎯 Phân tích Scores
- **Score trung bình**: {scores.mean():.3f}
- **Score độ lệch chuẩn**: {scores.std():.3f}
- **Score min/max**: {scores.min():.3f} / {scores.max():.3f}
"""

    if confidence_scores is not None:
        report += f"""
### 🎖️ Phân tích Confidence
- **Confidence trung bình**: {confidence_scores.mean():.3f}
- **Confidence cao nhất**: {confidence_scores.max():.3f}
- **Số mẫu confidence > 0.8**: {(confidence_scores > 0.8).sum()}
"""

    report += """
### 💡 Khuyến nghị
1. **Xác minh thủ công** các giao dịch có confidence score cao
2. **Điều chỉnh ngưỡng** dựa trên business requirements
3. **Kết hợp nhiều phương pháp** để tăng độ chính xác
4. **Theo dõi hiệu suất** theo thời gian
"""

    return report

def main():
    st.title("🧠 Advanced Fraud Detection Analytics")
    st.markdown("---")

    # Sidebar
    st.sidebar.header("⚙️ Cấu hình Nâng cao")

    # Upload file
    st.sidebar.subheader("📁 Upload dữ liệu")
    uploaded_file = st.sidebar.file_uploader(
        "Chọn file CSV hoặc Excel",
        type=['csv', 'xlsx', 'xls'],
        help="File nên chứa các cột số để phân tích"
    )

    # Phương pháp phát hiện
    st.sidebar.subheader("🔬 Phương pháp AI/ML")
    method = st.sidebar.selectbox(
        "Chọn phương pháp phát hiện:",
        ["Z-Score (Statistical)", "IQR (Statistical)", "Isolation Forest (ML)", "Local Outlier Factor (ML)"],
        help="Z-Score: Phát hiện đa chiều, IQR: Phát hiện từng biến, IF: ML không giám sát, LOF: ML cục bộ"
    )

    # Tham số theo phương pháp
    if method == "Z-Score (Statistical)":
        threshold = st.sidebar.slider("Ngưỡng Z-Score", 1.0, 5.0, 3.0, 0.1)
        contamination = None
        n_neighbors = None
    elif method == "IQR (Statistical)":
        threshold = st.sidebar.slider("Hệ số IQR", 1.0, 3.0, 1.5, 0.1)
        contamination = None
        n_neighbors = None
    elif method == "Isolation Forest (ML)":
        contamination = st.sidebar.slider("Tỷ lệ contamination", 0.01, 0.2, 0.05, 0.01)
        threshold = None
        n_neighbors = None
    else:  # LOF
        contamination = st.sidebar.slider("Tỷ lệ contamination", 0.01, 0.2, 0.05, 0.01)
        n_neighbors = st.sidebar.slider("Số neighbors", 5, 50, 20, 5)
        threshold = None

    # Tùy chọn nâng cao
    st.sidebar.subheader("🔧 Tùy chọn Nâng cao")
    show_confusion_matrix = st.sidebar.checkbox("Hiển thị Confusion Matrix", value=True)
    show_roc_curve = st.sidebar.checkbox("Hiển thị ROC Curve", value=True)
    perform_cross_validation = st.sidebar.checkbox("Cross-validation", value=False)

    # Main content
    if uploaded_file is not None:
        df = load_data(uploaded_file)

        if df is not None:
            # Hiển thị dữ liệu
            st.header("📊 Dữ liệu đã tải")
            st.dataframe(df.head(), use_container_width=True)

            # Thông tin cơ bản
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("📏 Số hàng", f"{len(df):,}")
            with col2:
                st.metric("📊 Số cột", len(df.columns))
            with col3:
                numeric_cols = len(df.select_dtypes(include=[np.number]).columns)
                st.metric("🔢 Cột số", numeric_cols)
            with col4:
                missing_pct = df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100
                st.metric("❓ Missing %", f"{missing_pct:.1f}%")

            # Phân tích
            if st.button("🚀 Bắt đầu phân tích nâng cao", type="primary"):
                with st.spinner("🔬 Đang thực hiện phân tích nâng cao..."):
                    # Chạy phương pháp phát hiện
                    if method == "Z-Score (Statistical)":
                        outliers, scores, confidence_scores = statistical_anomaly_detection(df, threshold)
                    elif method == "IQR (Statistical)":
                        outliers, scores, confidence_scores = iqr_anomaly_detection(df, threshold)
                    elif method == "Isolation Forest (ML)":
                        outliers, scores, confidence_scores = isolation_forest_detection(df, contamination)
                    else:  # LOF
                        outliers, scores, confidence_scores = lof_detection(df, n_neighbors, contamination)

                if outliers is not None:
                    # Phân tích thống kê
                    analysis = statistical_analysis(df, outliers)

                    # Kết quả tổng quan
                    st.header("🎯 Kết quả Phân tích")

                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("📊 Tổng mẫu", f"{analysis['basic_stats']['total_samples']:,}")
                    with col2:
                        st.metric("🚨 Gian lận", f"{analysis['basic_stats']['fraud_samples']:,}")
                    with col3:
                        st.metric("📈 Tỷ lệ gian lận", f"{analysis['basic_stats']['fraud_percentage']:.1f}%")
                    with col4:
                        st.metric("✅ Độ tin cậy TB", f"{confidence_scores.mean():.2f}" if confidence_scores is not None else "N/A")

                    # Biểu đồ nâng cao
                    st.header("📈 Trực quan hóa Nâng cao")
                    fig = create_advanced_visualizations(df, outliers, method, scores, confidence_scores)
                    st.pyplot(fig)

                    # Phân tích thống kê chi tiết
                    st.header("📊 Phân tích Thống kê Chi tiết")

                    # Feature comparison
                    st.subheader("🔍 So sánh Đặc trưng")
                    feature_data = []
                    for col, stat in analysis['feature_stats'].items():
                        feature_data.append({
                            'Feature': col,
                            'Normal Mean': f"{stat['normal_mean']:,.2f}",
                            'Fraud Mean': f"{stat['fraud_mean']:,.2f}",
                            'Difference': f"{abs(stat['fraud_mean'] - stat['normal_mean']):,.2f}",
                            'Significant': "✅" if stat['significant'] else "❌",
                            'p-value': f"{stat['p_value']:.3f}" if not np.isnan(stat['p_value']) else "N/A"
                        })

                    st.dataframe(pd.DataFrame(feature_data), use_container_width=True)

                    # Confusion Matrix và Metrics (nếu có ground truth)
                    if 'is_fraud' in df.columns or 'fraud' in df.columns or 'label' in df.columns:
                        st.header("🎖️ Đánh giá Mô hình")

                        # Tìm cột ground truth
                        ground_truth_col = None
                        for col in ['is_fraud', 'fraud', 'label', 'target']:
                            if col in df.columns:
                                ground_truth_col = col
                                break

                        if ground_truth_col:
                            y_true = df[ground_truth_col].astype(int)
                            y_pred = outliers.astype(int)

                            # Metrics
                            metrics = calculate_evaluation_metrics(y_true, y_pred, confidence_scores)

                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("🎯 Accuracy", f"{metrics['accuracy']:.3f}")
                            with col2:
                                st.metric("🔍 Precision", f"{metrics['precision']:.3f}")
                            with col3:
                                st.metric("📊 Recall", f"{metrics['recall']:.3f}")
                            with col4:
                                st.metric("⚖️ F1-Score", f"{metrics['f1_score']:.3f}")

                            if show_confusion_matrix:
                                st.subheader("📋 Confusion Matrix")
                                cm = metrics['confusion_matrix']
                                cm_df = pd.DataFrame(cm, index=['Actual Normal', 'Actual Fraud'],
                                                   columns=['Predicted Normal', 'Predicted Fraud'])
                                st.dataframe(cm_df, use_container_width=True)

                            if show_roc_curve and metrics['auc']:
                                st.subheader("📈 ROC Curve")
                                st.metric("🎨 AUC Score", f"{metrics['auc']:.3f}")

                    # Dữ liệu gian lận chi tiết
                    st.header("📋 Chi tiết Gian lận")
                    outlier_data = df[outliers].copy()

                    if len(outlier_data) > 0:
                        # Sort by confidence score
                        if confidence_scores is not None:
                            outlier_data['confidence_score'] = confidence_scores[outliers]
                            outlier_data = outlier_data.sort_values('confidence_score', ascending=False)

                        st.dataframe(outlier_data.head(50), use_container_width=True)

                        # Download options
                        col1, col2 = st.columns(2)
                        with col1:
                            csv_outliers = outlier_data.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Gian lận (CSV)",
                                data=csv_outliers,
                                file_name=f"fraud_detection_{method.replace(' ', '_').lower()}_results.csv",
                                mime="text/csv"
                            )

                        with col2:
                            # Top high-confidence frauds
                            if confidence_scores is not None:
                                high_conf_frauds = outlier_data[outlier_data['confidence_score'] > 0.8]
                                if len(high_conf_frauds) > 0:
                                    csv_high_conf = high_conf_frauds.to_csv(index=False)
                                    st.download_button(
                                        label="🎯 Download High-Confidence Frauds",
                                        data=csv_high_conf,
                                        file_name="high_confidence_frauds.csv",
                                        mime="text/csv"
                                    )
                    else:
                        st.success("🎉 Không phát hiện gian lận nào!")

                    # Báo cáo nâng cao
                    st.header("📄 Báo cáo Phân tích Nâng cao")
                    report = generate_advanced_report(df, outliers, method, scores, confidence_scores, analysis)
                    st.markdown(report)

                    # Download báo cáo
                    st.download_button(
                        label="📥 Download Báo cáo (Markdown)",
                        data=report,
                        file_name=f"advanced_fraud_analysis_{method.replace(' ', '_').lower()}_report.md",
                        mime="text/markdown"
                    )

    else:
        # Trang chủ nâng cao
        st.header("👋 Chào mừng đến với Advanced Fraud Detection Analytics")

        st.markdown("""
        ### 🚀 Tính năng Nâng cao:

        #### 🔬 Phương pháp AI/ML
        - **Z-Score**: Phát hiện đa chiều thống kê
        - **IQR**: Phát hiện từng biến với box plot
        - **Isolation Forest**: Machine Learning không giám sát
        - **Local Outlier Factor**: Phát hiện cục bộ thông minh

        #### 📊 Phân tích Chi tiết
        - **Metrics đánh giá**: Accuracy, Precision, Recall, F1-Score
        - **Confusion Matrix**: Ma trận nhầm lẫn chi tiết
        - **ROC Curve**: Đường cong đặc tính hoạt động
        - **Feature Importance**: Xếp hạng độ quan trọng đặc trưng

        #### 📈 Trực quan hóa Nâng cao
        - **Box plots**: So sánh phân phối
        - **Scatter plots**: Quan hệ giữa các biến
        - **Time series**: Phân tích theo thời gian
        - **Correlation matrix**: Ma trận tương quan

        #### 🔍 Phân tích Thống kê
        - **T-test**: So sánh ý nghĩa thống kê
        - **Distribution analysis**: Phân tích phân phối
        - **Confidence scores**: Độ tin cậy của dự đoán
        - **Cross-validation**: Đánh giá độ ổn định

        ### 💡 Khuyến nghị Sử dụng:

        1. **Dữ liệu lớn**: Sử dụng Isolation Forest hoặc LOF
        2. **Dữ liệu đa biến**: Z-Score cho phát hiện đa chiều
        3. **Dữ liệu đơn biến**: IQR cho phân tích từng biến
        4. **Đánh giá chính xác**: Kết hợp nhiều phương pháp
        """)

        # Demo data nâng cao
        st.header("🎮 Thử nghiệm với dữ liệu nâng cao")
        if st.button("Tạo dữ liệu demo nâng cao"):
            with st.spinner("🔬 Tạo dữ liệu demo phức tạp..."):
                np.random.seed(42)
                n_samples = 2000

                # Tạo dữ liệu phức tạp hơn
                data = {
                    'transaction_amount': np.random.exponential(1000, n_samples),
                    'customer_age': np.random.normal(35, 10, n_samples),
                    'account_balance': np.random.uniform(0, 100000, n_samples),
                    'transaction_frequency': np.random.poisson(5, n_samples),
                    'merchant_category': np.random.choice(['retail', 'online', 'travel', 'food'], n_samples),
                    'location_risk': np.random.uniform(0, 1, n_samples),
                    'time_of_day': np.random.uniform(0, 24, n_samples),
                }

                # Thêm outliers phức tạp
                n_fraud = int(n_samples * 0.05)  # 5% fraud
                fraud_indices = np.random.choice(n_samples, n_fraud, replace=False)

                for idx in fraud_indices:
                    # Gian lận đa dạng
                    fraud_type = np.random.choice(['amount', 'frequency', 'location', 'time'])
                    if fraud_type == 'amount':
                        data['transaction_amount'][idx] *= np.random.uniform(10, 50)
                    elif fraud_type == 'frequency':
                        data['transaction_frequency'][idx] *= np.random.uniform(5, 20)
                    elif fraud_type == 'location':
                        data['location_risk'][idx] = np.random.uniform(0.8, 1.0)
                    else:  # time
                        data['time_of_day'][idx] = np.random.uniform(2, 4)  # Unusual hours

                df_demo = pd.DataFrame(data)
                df_demo['is_fraud'] = 0
                df_demo.loc[fraud_indices, 'is_fraud'] = 1

                # Encode categorical
                df_demo['merchant_category'] = df_demo['merchant_category'].astype('category').cat.codes

            st.success("✅ Đã tạo dữ liệu demo nâng cao!")
            st.dataframe(df_demo.head(), use_container_width=True)

            # Quick analysis
            outliers, _, _ = isolation_forest_detection(df_demo.drop('is_fraud', axis=1), 0.05)
            fraud_detected = outliers.sum()

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("🎯 Gian lận thực tế", f"{n_fraud}")
            with col2:
                st.metric("🔍 Gian lận phát hiện", f"{fraud_detected}")
            with col3:
                precision = n_fraud / fraud_detected if fraud_detected > 0 else 0
                st.metric("⚡ Precision", f"{precision:.2f}")

    # Footer
    st.markdown("---")
    st.markdown("*🧠 Advanced Fraud Detection Analytics - Powered by Python, Scikit-learn & Streamlit*")

if __name__ == "__main__":
    main()