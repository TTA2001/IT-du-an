import pandas as pd

# === 1. File input–output ===
input_file = "similarity_results.xlsx"
output_file = "intertextuality_results.xlsx"

# === 2. Load similarity ===
df = pd.read_excel(input_file)

# === 3. Hybrid Rule-Based Classification ===
def classify_intertextuality(row):
    lev = row["Levenshtein"]
    bert = row["Semantic_BERT"]

    if pd.isna(lev) or pd.isna(bert):
        return "Không xác định"

    # Rule 1 — Quotation (rất gần nguyên văn)
    if lev >= 0.90:
        return "Quotation (Trích dẫn nguyên văn)"

    # Rule 2 — Paraphrase (diễn giải lại)
    if bert >= 0.70:
        return "Paraphrase (Diễn giải lại)"

    # Rule 3 — Transformation
    return "Transformation (Chuyển hóa sáng tạo)"

# === 4. Áp dụng phân loại ===
df["Phân loại liên văn bản"] = df.apply(classify_intertextuality, axis=1)

# === 5. Xuất file mới ===
df.to_excel(output_file, index=False)
print(f"✅ Đã phân loại liên văn bản. File lưu tại: {output_file}")
