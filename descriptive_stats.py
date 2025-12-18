import pandas as pd

# === Input ===
input_file = "similarity_results.xlsx"
output_file = "similarity_descriptive_stats.xlsx"

# === Load ===
df = pd.read_excel(input_file)

# Các cột similarity cần phân tích
metrics = ["Levenshtein", "Jaccard", "Cosine_TFIDF", "Semantic_BERT"]

# === 1. Descriptive Statistics ===
desc_stats = df[metrics].describe().T
desc_stats = desc_stats.rename(columns={
    "count": "Số lượng",
    "mean": "Trung bình",
    "std": "Độ lệch chuẩn",
    "min": "Nhỏ nhất",
    "25%": "Q1",
    "50%": "Trung vị",
    "75%": "Q3",
    "max": "Lớn nhất"
})

# === 2. Tính mức độ tương quan (Correlation Matrix) ===
corr_matrix = df[metrics].corr(method="pearson")
corr_matrix = corr_matrix.round(4)

# === 3. Tổng hợp thành một file Excel nhiều sheet ===
with pd.ExcelWriter(output_file) as writer:
    desc_stats.to_excel(writer, sheet_name="Descriptive Stats")
    corr_matrix.to_excel(writer, sheet_name="Correlation Matrix")

print(f"📊 Đã tạo file thống kê mô tả: {output_file}")
print("Gồm: Descriptive Stats + Correlation Matrix")
