import pandas as pd
import itertools
import networkx as nx
import matplotlib.pyplot as plt

# ============================
# Hàm chuẩn hóa danh sách
# ============================
def split_clean(text):
    if pd.isna(text):
        return []
    text = str(text).replace("；", ";").replace(",", ";").replace("/", ";")
    return [t.strip() for t in text.split(";") if t.strip()]

# ============================
# 1️⃣ Phân tích Co-Citation
# ============================
def analyze_co_citation(excel_file, output_prefix="co_citation"):
    df = pd.read_excel(excel_file)
    # Cột "Văn bản được trích" có thể chứa nhiều tác phẩm
    df = df[["Mã", "Văn bản được trích"]].dropna()
    grouped = df.groupby("Mã")["Văn bản được trích"].apply(lambda x: "; ".join(x)).reset_index()

    pairs = []
    for _, row in grouped.iterrows():
        works = split_clean(row["Văn bản được trích"])
        for combo in itertools.combinations(sorted(set(works)), 2):
            pairs.append(combo)

    pair_df = pd.DataFrame(pairs, columns=["Work1", "Work2"])
    freq = pair_df.value_counts().reset_index(name="Frequency")

    works = sorted(set(freq["Work1"]) | set(freq["Work2"]))
    matrix = pd.DataFrame(0, index=works, columns=works)
    for _, r in freq.iterrows():
        matrix.loc[r["Work1"], r["Work2"]] = r["Frequency"]
        matrix.loc[r["Work2"], r["Work1"]] = r["Frequency"]

    matrix.to_csv(f"{output_prefix}_matrix.csv", encoding="utf-8-sig")

    # Vẽ mạng
    G = nx.Graph()
    for _, r in freq.iterrows():
        G.add_edge(r["Work1"], r["Work2"], weight=r["Frequency"])
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=42)
    weights = [G[u][v]['weight'] for u,v in G.edges()]
    nx.draw(G, pos, with_labels=True, width=[w/2 for w in weights],
             node_size=1800, node_color="#90caf9", font_family="Arial")
    plt.title("Co-Citation Network (Tác phẩm)", fontsize=14)
    plt.show()
    print("✅ Đã tạo co_citation_matrix.csv")


# ============================
# 2️⃣ Phân tích Co-Occurrence
# ============================
def analyze_co_occurrence(excel_file, output_prefix="co_occurrence"):
    df = pd.read_excel(excel_file)
    if "Keyword" not in df.columns:
        raise ValueError("❌ Không tìm thấy cột 'Keyword' trong file Excel.")
    grouped = df.groupby("Mã")["Keyword"].apply(lambda x: "; ".join(str(v) for v in x)).reset_index()

    pairs = []
    for _, row in grouped.iterrows():
        keys = split_clean(row["Keyword"])
        for combo in itertools.combinations(sorted(set(keys)), 2):
            pairs.append(combo)

    pair_df = pd.DataFrame(pairs, columns=["Key1", "Key2"])
    freq = pair_df.value_counts().reset_index(name="Frequency")

    keys = sorted(set(freq["Key1"]) | set(freq["Key2"]))
    matrix = pd.DataFrame(0, index=keys, columns=keys)
    for _, r in freq.iterrows():
        matrix.loc[r["Key1"], r["Key2"]] = r["Frequency"]
        matrix.loc[r["Key2"], r["Key1"]] = r["Frequency"]

    matrix.to_csv(f"{output_prefix}_matrix.csv", encoding="utf-8-sig")

    # Vẽ mạng
    G = nx.Graph()
    for _, r in freq.iterrows():
        G.add_edge(r["Key1"], r["Key2"], weight=r["Frequency"])
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=24)
    weights = [G[u][v]['weight'] for u,v in G.edges()]
    nx.draw(G, pos, with_labels=True, width=[w/2 for w in weights],
             node_size=1800, node_color="#ffcc80", font_family="Arial")
    plt.title("Co-Occurrence Network (Từ khóa)", fontsize=14)
    plt.show()
    print("✅ Đã tạo co_occurrence_matrix.csv")


# ============================
# 3️⃣ Chạy toàn bộ
# ============================
if __name__ == "__main__":
    excel_file = "Mau-full-hoan-chinh.xlsx"
    analyze_co_citation(excel_file)
    analyze_co_occurrence(excel_file)
