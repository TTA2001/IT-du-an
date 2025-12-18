import pandas as pd
import Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, util

input_file = "Mau-full-hoan-chinh.xlsx"
output_file = "similarity_results.xlsx"

df = pd.read_excel(input_file)

col_a = "Văn bản chuẩn (Sửa sai)"
col_b = "Văn bản được trích"

# Levenshtein 
def levenshtein_similarity(a, b):
    if pd.isna(a) or pd.isna(b):
        return None
    a, b = str(a), str(b)
    dist = Levenshtein.distance(a, b)
    max_len = max(len(a), len(b))
    if max_len == 0: return 1.0
    return round(1 - dist / max_len, 4)

# Jaccard 
def jaccard_similarity(a, b):
    if pd.isna(a) or pd.isna(b): return None
    set_a, set_b = set(str(a).split()), set(str(b).split())
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return round(inter / union, 4) if union != 0 else None

# Cosine TF-IDF 
def cosine_similarity_text(a, b):
    if pd.isna(a) or pd.isna(b): return None
    vect = TfidfVectorizer().fit([str(a), str(b)])
    tfidf = vect.transform([str(a), str(b)])
    return round(cosine_similarity(tfidf[0], tfidf[1])[0][0], 4)

# BERT Semantic 
model = SentenceTransformer("all-MiniLM-L6-v2")

def semantic_similarity(a, b):
    if pd.isna(a) or pd.isna(b): return None
    emb1 = model.encode(str(a), convert_to_tensor=True)
    emb2 = model.encode(str(b), convert_to_tensor=True)
    sim = util.cos_sim(emb1, emb2).item()
    return round(float(sim), 4)

# Tính toàn bộ similarity
df["Levenshtein"] = df.apply(lambda r: levenshtein_similarity(r[col_a], r[col_b]), axis=1)
df["Jaccard"] = df.apply(lambda r: jaccard_similarity(r[col_a], r[col_b]), axis=1)
df["Cosine_TFIDF"] = df.apply(lambda r: cosine_similarity_text(r[col_a], r[col_b]), axis=1)
df["Semantic_BERT"] = df.apply(lambda r: semantic_similarity(r[col_a], r[col_b]), axis=1)

df.to_excel(output_file, index=False)
print(f"✅ Đã tính xong similarity. File lưu tại: {output_file}")
