import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import io
from datetime import datetime

# Cấu hình trang
st.set_page_config(
    page_title="🔍 Fraud Detection Web App",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Thiết lập style cho biểu đồ
plt.style.use('default')
sns.set_palette("husl")

def load_data(uploaded_file):
    """Tải dữ liệu từ file upload"""
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(uploaded_file)
        else:
            st.error("Chỉ hỗ trợ file CSV hoặc Excel (.xlsx, .xls)")
            return None

        st.success(f"✅ Đã tải thành công {len(df)} hàng dữ liệu")
        return df
    except Exception as e:
        st.error(f"Lỗi đọc file: {e}")
        return None

def statistical_anomaly_detection(df, threshold=3):
    """Phát hiện bất thường bằng Z-score"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    if len(numeric_cols) == 0:
        st.error("Không tìm thấy cột số trong dữ liệu")
        return None, None

    # Tính Z-score
    z_scores = np.abs(stats.zscore(df[numeric_cols], nan_policy='omit'))
    total_z_scores = np.sqrt(np.sum(z_scores**2, axis=1))
    outliers = total_z_scores > threshold

    return outliers, total_z_scores

def iqr_anomaly_detection(df, multiplier=1.5):
    """Phát hiện bất thường bằng IQR"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    outliers = pd.Series(False, index=df.index)

    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR

        col_outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
        outliers = outliers | col_outliers

    return outliers

def create_visualizations(df, outliers, method_name):
    """Tạo biểu đồ trực quan"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Phân tích Phát hiện Gian lận - {method_name}', fontsize=16)

    numeric_cols = df.select_dtypes(include=[np.number]).columns[:4]  # Top 4 columns

    # Box plot
    for i, col in enumerate(numeric_cols[:2]):
        ax = axes[0, i]
        df_plot = df.copy()
        df_plot['is_outlier'] = outliers
        sns.boxplot(x='is_outlier', y=col, data=df_plot, ax=ax,
                   palette=['lightblue', 'red'])
        ax.set_title(f'Box Plot: {col}')
        ax.set_xticklabels(['Normal', 'Outlier'])

    # Scatter plot
    if len(numeric_cols) >= 2:
        ax = axes[1, 0]
        normal_data = df[~outliers]
        outlier_data = df[outliers]

        ax.scatter(normal_data[numeric_cols[0]], normal_data[numeric_cols[1]],
                  alpha=0.6, label='Normal', color='blue', s=20)
        ax.scatter(outlier_data[numeric_cols[0]], outlier_data[numeric_cols[1]],
                  alpha=0.8, label='Outlier', color='red', s=50, marker='x')
        ax.set_xlabel(numeric_cols[0])
        ax.set_ylabel(numeric_cols[1])
        ax.set_title('Scatter Plot: Outliers vs Normal')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Histogram
    if len(numeric_cols) >= 1:
        ax = axes[1, 1]
        ax.hist(df[numeric_cols[0]], bins=30, alpha=0.7, color='blue', edgecolor='black', label='All data')
        ax.hist(df[outliers][numeric_cols[0]], bins=30, alpha=0.7, color='red', edgecolor='black', label='Outliers')
        ax.set_xlabel(numeric_cols[0])
        ax.set_ylabel('Frequency')
        ax.set_title(f'Distribution: {numeric_cols[0]}')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig

def generate_report(df, outliers, method_name):
    """Tạo báo cáo phân tích"""
    total_samples = len(df)
    n_outliers = outliers.sum()
    outlier_percentage = (n_outliers / total_samples) * 100

    report = f"""
# Báo Cáo Phát Hiện Gian Lận
## Phương pháp: {method_name}

### Tổng quan
- **Tổng số mẫu**: {total_samples:,}
- **Số gian lận phát hiện**: {n_outliers:,}
- **Tỷ lệ gian lận**: {outlier_percentage:.2f}%

### Chi tiết theo biến
"""

    numeric_cols = df.select_dtypes(include=[np.number]).columns[:5]
    for col in numeric_cols:
        normal_mean = df.loc[~outliers, col].mean()
        outlier_mean = df.loc[outliers, col].mean()
        report += f"""
#### {col}
- Trung bình Normal: {normal_mean:,.2f}
- Trung bình Gian lận: {outlier_mean:,.2f}
"""

    report += f"\n### Thời gian phân tích: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"

    return report

def main():
    st.title("🕵️ Web App Phát Hiện Gian Lận Tài Chính")
    st.markdown("---")

    # Sidebar
    st.sidebar.header("⚙️ Cấu hình")

    # Upload file
    st.sidebar.subheader("📁 Upload dữ liệu")
    uploaded_file = st.sidebar.file_uploader(
        "Chọn file CSV hoặc Excel",
        type=['csv', 'xlsx', 'xls'],
        help="File nên chứa các cột số để phân tích"
    )

    # Phương pháp phát hiện
    st.sidebar.subheader("🔍 Phương pháp")
    method = st.sidebar.selectbox(
        "Chọn phương pháp phát hiện gian lận:",
        ["Z-Score", "IQR"],
        help="Z-Score: Phát hiện đa chiều, IQR: Phát hiện từng biến"
    )

    # Tham số
    if method == "Z-Score":
        threshold = st.sidebar.slider(
            "Ngưỡng Z-Score",
            min_value=1.0,
            max_value=5.0,
            value=3.0,
            step=0.1,
            help="Giá trị Z-Score > ngưỡng được coi là gian lận"
        )
        multiplier = None
    else:  # IQR
        multiplier = st.sidebar.slider(
            "Hệ số IQR",
            min_value=1.0,
            max_value=3.0,
            value=1.5,
            step=0.1,
            help="IQR multiplier cho phát hiện outliers"
        )
        threshold = None

    # Main content
    if uploaded_file is not None:
        df = load_data(uploaded_file)

        if df is not None:
            # Hiển thị dữ liệu
            st.header("📊 Dữ liệu đã tải")
            st.dataframe(df.head(), use_container_width=True)

            # Thông tin cơ bản
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Số hàng", f"{len(df):,}")
            with col2:
                st.metric("Số cột", len(df.columns))
            with col3:
                numeric_cols = len(df.select_dtypes(include=[np.number]).columns)
                st.metric("Cột số", numeric_cols)

            # Phân tích
            if st.button("🚀 Bắt đầu phát hiện gian lận", type="primary"):
                with st.spinner("Đang phân tích..."):
                    if method == "Z-Score":
                        outliers, scores = statistical_anomaly_detection(df, threshold)
                    else:
                        outliers = iqr_anomaly_detection(df, multiplier)
                        scores = None

                if outliers is not None:
                    # Kết quả
                    st.header("🎯 Kết quả phát hiện")

                    col1, col2, col3 = st.columns(3)
                    total_samples = len(df)
                    n_outliers = outliers.sum()
                    outlier_percentage = (n_outliers / total_samples) * 100

                    with col1:
                        st.metric("Tổng mẫu", f"{total_samples:,}")
                    with col2:
                        st.metric("Gian lận phát hiện", f"{n_outliers:,}")
                    with col3:
                        st.metric("Tỷ lệ gian lận", f"{outlier_percentage:.1f}%")

                    # Biểu đồ
                    st.header("📈 Trực quan hóa")
                    fig = create_visualizations(df, outliers, method)
                    st.pyplot(fig)

                    # Dữ liệu outliers
                    st.header("📋 Chi tiết gian lận")
                    outlier_data = df[outliers].copy()
                    if len(outlier_data) > 0:
                        st.dataframe(outlier_data, use_container_width=True)

                        # Download outliers
                        csv_outliers = outlier_data.to_csv(index=False)
                        st.download_button(
                            label="📥 Download dữ liệu gian lận (CSV)",
                            data=csv_outliers,
                            file_name="fraud_detection_results.csv",
                            mime="text/csv"
                        )
                    else:
                        st.info("Không phát hiện gian lận nào!")

                    # Báo cáo
                    st.header("📄 Báo cáo")
                    report = generate_report(df, outliers, method)
                    st.markdown(report)

                    # Download báo cáo
                    st.download_button(
                        label="📥 Download báo cáo (Markdown)",
                        data=report,
                        file_name="fraud_detection_report.md",
                        mime="text/markdown"
                    )

    else:
        # Trang chủ
        st.header("👋 Chào mừng đến với Web App Phát Hiện Gian Lận")

        st.markdown("""
        ### Cách sử dụng:

        1. **Upload dữ liệu**: Chọn file CSV hoặc Excel chứa dữ liệu tài chính
        2. **Chọn phương pháp**:
           - **Z-Score**: Phát hiện gian lận đa chiều (khuyên dùng)
           - **IQR**: Phát hiện gian lận từng biến riêng lẻ
        3. **Điều chỉnh tham số**: Tùy chỉnh ngưỡng phát hiện
        4. **Chạy phân tích**: Nhấn nút "Bắt đầu phát hiện gian lận"
        5. **Xem kết quả**: Xem biểu đồ, bảng và báo cáo

        ### Dữ liệu mẫu hỗ trợ:
        - Giao dịch ngân hàng
        - Dữ liệu tín dụng
        - Báo cáo tài chính
        - Journal entries SAP
        """)

        # Demo data
        st.header("🎮 Thử nghiệm với dữ liệu mẫu")
        if st.button("Tạo dữ liệu mẫu"):
            # Tạo dữ liệu demo
            np.random.seed(42)
            n_samples = 1000

            data = {
                'transaction_amount': np.random.exponential(1000, n_samples),
                'customer_age': np.random.normal(35, 10, n_samples),
                'account_balance': np.random.uniform(0, 100000, n_samples),
                'transaction_frequency': np.random.poisson(5, n_samples),
            }

            # Thêm outliers
            n_fraud = int(n_samples * 0.03)
            fraud_indices = np.random.choice(n_samples, n_fraud, replace=False)

            for idx in fraud_indices:
                data['transaction_amount'][idx] *= 20  # Giao dịch lớn bất thường
                data['transaction_frequency'][idx] *= 10  # Tần suất cao

            df_demo = pd.DataFrame(data)
            df_demo['is_fraud'] = 0
            df_demo.loc[fraud_indices, 'is_fraud'] = 1

            st.success("Đã tạo dữ liệu mẫu!")
            st.dataframe(df_demo.head(), use_container_width=True)

            # Phân tích nhanh
            outliers, _ = statistical_anomaly_detection(df_demo.drop('is_fraud', axis=1), 3)
            fraud_detected = outliers.sum()

            st.metric("Gian lận thực tế", f"{n_fraud}")
            st.metric("Gian lận phát hiện", f"{fraud_detected}")
            st.metric("Độ chính xác", f"{min(fraud_detected, n_fraud)/max(fraud_detected, n_fraud)*100:.1f}%")

    # Footer
    st.markdown("---")
    st.markdown("*Web App phát hiện gian lận sử dụng phương pháp thống kê - Powered by Python & Streamlit*")

if __name__ == "__main__":
    main()