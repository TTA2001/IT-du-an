
import re
import pandas as pd
from docx import Document
from tqdm import tqdm

# --- Đọc file ---
path = "C:/Users/Admin/Desktop/IT du an/1_Nguyen Anh Tu_Phat tam luan_04.09.2025.docx"
doc = Document(path)

# --- Lấy tất cả dòng có chữ ---
paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

records = []

# --- Mẫu regex nhận diện chú thích ---
pattern = r"^([A-Za-zÀ-ỹ·\s\u4e00-\u9fff]+?)(?=[,:：])"

for para in tqdm(paragraphs):
    if re.search(r"[\u4e00-\u9fff]", para):
        match = re.match(pattern, para)
        if match:
            term = match.group(1).strip()
            term = re.sub(r"\s+", " ", term)
            records.append({
                "Từ chú thích (Hán – Việt)": term,
                "Ghi chú loại": "Chú thích dưới đoạn"
            })

# --- Loại trùng (nếu cần) ---
df = pd.DataFrame(records).drop_duplicates()
df.index += 1

# --- Xuất file Excel ---
output_path = "C:/Users/Admin/Desktop/IT du an/Chu_thich_Phat_tam_luan.xlsx"
df.to_excel(output_path, index_label="STT")

print(f"✅ Đã trích {len(df)} chú thích (Hán – Việt) và lưu thành công tại: {output_path}")
