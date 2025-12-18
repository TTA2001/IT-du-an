import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress, chi2

# === Đọc dữ liệu ===
file_path = "Mau-full-hoan-chinh.xlsx"
df = pd.read_excel(file_path)

print("🔍 Các cột có trong file Excel:")
for i, col in enumerate(df.columns):
    print(f"{i+1}. {col}")

import unicodedata
def normalize(s):
    s = str(s).lower().strip()
    s = ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn')
    s = s.replace(" ", "")
    return s

def find_col(df, keywords):
    normalized_cols = {normalize(c): c for c in df.columns}
    for k in keywords:
        nk = normalize(k)
        for nc, orig in normalized_cols.items():
            if nk in nc:
                return orig
    return None

col_work = find_col(df, ["tác phẩm", "tacpham", "work", "tac pham"])
col_author = find_col(df, ["tác giả", "tacgia", "author", "tac gia"])
col_keyword = find_col(df, ["từ khóa", "tukhoa", "keyword", "tu khoa"])

print(f"\n✅ Cột được phát hiện:")
print(f"- Tác phẩm: {col_work}")
print(f"- Tác giả: {col_author}")
print(f"- Từ khóa: {col_keyword}")

if not col_work or not col_author:
    raise ValueError("⚠️ Không tìm thấy cột 'Tên Tác phẩm' hoặc 'Tên Tác giả' trong file Excel. Hãy kiểm tra lại tên cột thực tế.")

# === 1. Bradford's Law ===
def bradford_law(df, col):
    work_counts = df[col].value_counts().reset_index()
    work_counts.columns = ['Work', 'Frequency']
    work_counts['Cumulative'] = work_counts['Frequency'].cumsum()
    total = work_counts['Frequency'].sum()
    work_counts['Cumulative%'] = work_counts['Cumulative'] / total * 100

    zone_size = total / 3
    work_counts['Zone'] = np.where(work_counts['Cumulative'] <= zone_size, 'Zone 1 (Core)',
                            np.where(work_counts['Cumulative'] <= 2*zone_size, 'Zone 2 (Middle)', 'Zone 3 (Peripheral)'))

    print("\n=== Bradford's Law ===")
    print(work_counts.head(10))

    plt.bar(work_counts['Work'][:20], work_counts['Frequency'][:20])
    plt.xticks(rotation=90)
    plt.title("Bradford Law: Top Works by Citation Frequency")
    plt.ylabel("Frequency")
    plt.show()
    return work_counts

# === 2. Lotka's Law ===
def lotka_law(df, col):
    author_counts = df[col].value_counts()

    freq_dist = author_counts.value_counts().sort_index()
    freq_dist = pd.DataFrame({
        'n': freq_dist.index,
        'y': freq_dist.values
    })

    log_n = np.log(freq_dist['n'])
    log_y = np.log(freq_dist['y'])

    slope, intercept, r, p, se = linregress(log_n, log_y)
    alpha = abs(slope)
    C = np.exp(intercept)

    print("\n=== Lotka's Law ===")
    print(f"α (alpha): {alpha:.3f}, C: {C:.3f}, R²: {r**2:.3f}")

    freq_dist['Expected'] = C / (freq_dist['n'] ** alpha)
    freq_dist['Expected'] *= freq_dist['y'].sum() / freq_dist['Expected'].sum()

    chi2_stat = ((freq_dist['y'] - freq_dist['Expected'])**2 / freq_dist['Expected']).sum()
    dfree = len(freq_dist) - 2
    p_value = 1 - chi2.cdf(chi2_stat, dfree)
    print(f"χ² = {chi2_stat:.3f}, df = {dfree}, p-value = {p_value:.4f}")

    plt.figure(figsize=(6,4))
    plt.scatter(log_n, log_y, label="Observed")
    plt.plot(log_n, intercept + slope * log_n, color='red', label="Fitted")
    plt.xlabel("ln(n) - số lượng công trình")
    plt.ylabel("ln(y) - số tác giả")
    plt.legend()
    plt.title("Lotka's Law - Phân bố năng suất tác giả")
    plt.show()

    return freq_dist

# === 3. Zipf's Law ===
def zipf_law(df, col):
    if col is None or col not in df.columns:
        print("\n⚠️ Không có cột từ khóa, bỏ qua phần Zipf.")
        return pd.DataFrame()

    keyword_counts = df[col].value_counts().reset_index()
    keyword_counts.columns = ['Keyword', 'Frequency']
    keyword_counts['Rank'] = range(1, len(keyword_counts)+1)

    log_r = np.log(keyword_counts['Rank'])
    log_f = np.log(keyword_counts['Frequency'])
    slope, intercept, r, p, se = linregress(log_r, log_f)
    s = abs(slope)
    C = np.exp(intercept)

    print("\n=== Zipf's Law ===")
    print(f"s: {s:.3f}, C: {C:.3f}, R²: {r**2:.3f}")

    plt.scatter(log_r, log_f)
    plt.plot(log_r, intercept + slope * log_r, color='red')
    plt.xlabel("ln(Rank)")
    plt.ylabel("ln(Frequency)")
    plt.title("Zipf's Law - Keyword Frequency")
    plt.show()
    return keyword_counts

works_zone = bradford_law(df, col_work)
authors_stats = lotka_law(df, col_author)
keywords_stats = zipf_law(df, col_keyword)

with pd.ExcelWriter("informetrics_results.xlsx") as writer:
    works_zone.to_excel(writer, sheet_name="Bradford", index=False)
    authors_stats.to_excel(writer, sheet_name="Lotka", index=False)
    if not keywords_stats.empty:
        keywords_stats.to_excel(writer, sheet_name="Zipf", index=False)

print("\n✅ Phân tích định lượng cốt lõi hoàn tất. File xuất: informetrics_results.xlsx")
