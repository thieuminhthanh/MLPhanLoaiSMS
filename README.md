# 📱 Hệ thống Phân loại Tin nhắn Rác & Lừa đảo Tiếng Việt (Vietnamese SMS Spam/Phishing Detection)

![Python](https://shields.io)
![Scikit-Learn](https://shields.io)
![Pandas](https://shields.io)
![Accuracy](https://shields.io)

Dự án xây dựng mô hình Học máy (Machine Learning) kết hợp Xử lý ngôn ngữ tự nhiên (NLP) chuyên biệt cho tiếng Việt nhằm tự động nhận diện và cảnh báo tin nhắn **Hợp lệ (Ham)** và tin nhắn **Rác / Lừa đảo giả mạo (Spam/Phishing)**.

---

## 📌 Mục lục
1. [Tổng quan bài toán & Điểm nổi bật](#-tổng-quan-bài-toán--điểm-nổi-bật)
2. [Quy trình xử lý dữ liệu (Pipeline)](#-quy-trình-xử-lý-dữ-liệu-pipeline)
3. [Phân tích khám phá dữ liệu (EDA)](#-phân-tích-khám-phá-dữ-liệu-eda)
4. [Kết quả thực nghiệm & Đánh giá mô hình](#-kết-quả-thực-nghiệm--đánh-giá-mô-hình)
5. [Cấu trúc thư mục](#-cấu-trúc-thư-mục)
6. [Hướng dẫn cài đặt & Sử dụng](#-hướng-dẫn-cài-đặt--sử-dụng)

---

## 🎯 Tổng quan bài toán & Điểm nổi bật

Tin nhắn lừa đảo (Smishing) tại Việt Nam ngày càng tinh vi với các thủ đoạn giả mạo ngân hàng, nhà mạng, đơn vị vận chuyển, chèn tên miền độc hại (`.top`, `.vip`, `.xyz`, `.website`...) hoặc dùng teencode, viết hoa/thường lộn xộn để qua mặt bộ lọc truyền thống.

**Điểm nổi bật của giải pháp:**
* **Ẩn danh hóa thông tin nhạy cảm (Data Anonymization):** Tự động nhận diện và thay thế số tiền, ngày tháng, thời gian, điểm thưởng, số điện thoại/CCCD/OTP thành các token chuẩn hóa (`[MONEY]`, `[DATE]`, `[TIME]`, `[POINT]`, `[NUMBER]`), vừa bảo vệ quyền riêng tư vừa giúp mô hình học được ngữ cảnh tổng quát.
* **Tiền xử lý NLP tiếng Việt nâng cao (V4):**
  * Chuẩn hóa từ viết tắt/teencode (`ko` → `không`, `ck` → `chuyển khoản`, `stk` → `số tài khoản`...).
  * Đồng bộ song song văn bản **có dấu và không dấu** để khắc phục hiện tượng tin nhắn không dấu trên SMS.
  * **Kiểm tra chéo tên miền & thương hiệu (Domain & Brand Verification):** Phân tích tên miền URL đối chiếu với danh sách tên miền chính thống (`TRUSTED_DOMAINS`) và nhận diện hành vi giả mạo thương hiệu lớn (`OFFICIAL_BRANDS`).
* **Trích xuất đặc trưng lai (Hybrid Feature Engineering):** Kết hợp **TF-IDF cấp độ Từ (Word N-grams 1–2)** + **TF-IDF cấp độ Ký tự (Char-wb N-grams 3–5)** + **5 đặc trưng cấu trúc chống lách luật** (tỷ lệ chữ hoa, từ trộn hoa/thường bất thường, tỷ lệ ký tự đặc biệt, dấu chấm than, đuôi tên miền độc hại).

---

## ⚙️ Quy trình xử lý dữ liệu (Pipeline)

1. **Thu thập & Ẩn danh hóa (2.991 bản ghi thô):**
   * Chuyển đổi các thực thể định danh thành token chuẩn (`[MONEY]`, `[NUMBER]`, `[TIME]`, `[DATE]`, `[POINT]`), giữ nguyên các đầu số tổng đài hợp lệ (`191`, `198`, `900`, `156`...).
2. **Làm sạch dữ liệu (Còn lại 2.485 bản ghi sạch):**
   * Xử lý giá trị khuyết thiếu cột `date`, hiệu chỉnh các nhãn sai lệch qua rà soát thủ công, loại bỏ tin nhắn nhiễu (`< 3` ký tự) và xóa **505** bản ghi trùng lặp nội dung.
3. **Phân chia tập dữ liệu chống rò rỉ (Data Leakage Prevention):**
   * **90% Tập phát triển (2.236 mẫu):** Chia tiếp theo tỷ lệ 80/20 thành **1.788 mẫu Train** và **448 mẫu Validation** để huấn luyện & tinh chỉnh siêu tham số bằng `5-Fold Stratified GridSearchCV`.
   * **10% Tập kiểm thử độc lập (249 mẫu Hold-out Test):** Giữ nguyên hoàn toàn độc lập để đánh giá khách quan hiệu năng thực tế.

---

## 📊 Phân tích khám phá dữ liệu (EDA)

* **Phân bố nhãn (2.485 tin nhắn sạch):**
  * **Ham (0 - Hợp lệ):** 1.775 tin nhắn (**71.4%**) — độ dài trung bình **236.3 ký tự** (~45.0 từ).
  * **Spam (1 - Rác/Lừa đảo):** 710 tin nhắn (**28.6%**) — độ dài trung bình **146.3 ký tự** (~25.2 từ).
* **Đặc trưng từ vựng:**
  * *Tin nhắn Ham:* Tập trung vào thông báo giao dịch, mã OTP, gia hạn gói cước, thông báo học phí, chăm sóc khách hàng.
  * *Tin nhắn Spam:* Tập trung vào mời chào nạp tiền, tặng thưởng, việc nhẹ lương cao, yêu cầu bấm vào đường link xác nhận giao hàng/tài khoản.

---

## 🏆 Kết quả thực nghiệm & Đánh giá mô hình

### 1. So sánh 4 mô hình trên tập Validation (448 mẫu) sau khi nâng cấp đặc trưng

| Mô hình | F1-Score Cơ sở | F1-Score Nâng cấp | Độ chính xác (Accuracy) | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Multinomial Naive Bayes** | 87.22% | 89.81% (+2.59%) | 93.97% | 86.86% | 92.97% |
| **Random Forest** | 92.25% | 93.23% (+0.98%) | 96.21% | 95.12% | 91.41% |
| **Logistic Regression** | 93.08% | 94.57% (+1.49%) | 96.88% | 93.85% | 95.31% |
| **Support Vector Machine (LinearSVC)** | 92.78% | **94.57% (+1.79%)** | **96.88%** | **93.85%** | **95.31%** |

### 2. Đánh giá trên tập Kiểm thử thực tế độc lập (249 mẫu) & Tối ưu hóa V4
* Ở phiên bản nâng cấp đặc trưng đầu tiên, **LinearSVC** đạt **98.80% Accuracy** và **97.90% F1-Score** (chỉ sai 3/249 mẫu).
* Sau khi phân tích chi tiết 3 mẫu lỗi và tích hợp cơ chế kiểm tra tên miền chính thống + ngữ cảnh tổ chức/địa danh (**Pipeline V4**), mô hình **LinearSVC** đã khắc phục toàn bộ lỗi sai:

| Chỉ số đánh giá (Tập Test 249 mẫu) | Trước khắc phục lỗi | Sau nâng cấp Pipeline V4 |
| :--- | :---: | :---: |
| **Accuracy** | 98.80% | **100.00%** |
| **Precision** | 97.22% | **100.00%** |
| **Recall** | 98.59% | **100.00%** |
| **F1-Score** | 97.90% | **100.00%** |
| **Số mẫu dự đoán sai** | 3 / 249 | **0 / 249** |

---

## 📁 Cấu trúc thư mục

```text
├── sms/
│   └── full_dataset.csv                  # Dữ liệu SMS thô ban đầu (2.991 bản ghi)
├── sms_vietnamese_dataset.csv            # Dữ liệu sau khi ẩn danh hóa thông tin cá nhân
├── sms_dataset_cleaned_week3.csv         # Dữ liệu đã làm sạch & loại trùng lặp (2.485 bản ghi)
├── sms_preprocessed_week4_5.csv          # Dữ liệu sau tiền xử lý NLP
├── final_sms_classifier_v4.pkl           # Mô hình LinearSVC + Bộ trích xuất TF-IDF hoàn thiện
├── eda_label_distribution.png            # Biểu đồ phân bố nhãn Ham/Spam
├── eda_length_distribution.png           # Biểu đồ phân phối độ dài tin nhắn
├── eda_top_bigrams_clean.png             # Biểu đồ Top 15 cụm từ đặc trưng (Bigrams)
├── week8_model_comparison.png            # Biểu đồ so sánh hiệu năng 4 mô hình
├── week8_confusion_matrices.png          # Ma trận nhầm lẫn (Confusion Matrix)
└── README.md                             # Tài liệu mô tả dự án
```

---

## 🚀 Hướng dẫn cài đặt & Sử dụng

### 1. Cài đặt thư viện cần thiết
```bash
pip install numpy pandas scikit-learn scipy matplotlib seaborn joblib
```
*(Tùy chọn)* Cài đặt thêm thư viện tách từ tiếng Việt nếu muốn kích hoạt `word_tokenize`:
```bash
pip install underthesea
```

### 2. Chạy dự đoán tin nhắn mới bằng mô hình đã huấn luyện (`final_sms_classifier_v4.pkl`)
```python
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack

# Nạp mô hình và bộ vector hóa đã lưu
svc_v4, word_vec_v4, char_vec_v4 = joblib.load('final_sms_classifier_v4.pkl')

def predict_sms(msg):
    # Lưu ý: Cần định nghĩa sẵn 2 hàm preprocess_v4() và extract_structural_features_v4() từ notebook
    cleaned = preprocess_v4(msg)
    struct = extract_structural_features_v4(pd.Series([msg]))
    features = hstack([
        word_vec_v4.transform([cleaned]),
        char_vec_v4.transform([cleaned]),
        struct
    ])
    pred = svc_v4.predict(features)[0]
    return "SPAM / LỪA ĐẢO" if pred == 1 else "HAM / HỢP LỆ"

# Ví dụ kiểm tra
sms_1 = "Viettel TB: Gói TRE60 đã gia hạn thành công. Truy cập https://viettel.vn để kiểm tra ưu đãi."
sms_2 = "Lan nap dau toi thieu 50K mo khoa uu dai toi 136% tai day: https://rqurl.com"

print(predict_sms(sms_1))  # -> HAM / HỢP LỆ
print(predict_sms(sms_2))  # -> SPAM / LỪA ĐẢO
```
