import pandas as pd
import re
import opencc
import jieba
import pkuseg
from pathlib import Path

# ============================
# 1. OpenCC Converter
# ============================
converter = opencc.OpenCC('t2s.json')   # Convert Traditional → Simplified

# ============================
# 2. PKUSEG cho văn ngôn (Classical Chinese)
# ============================
seg = pkuseg.pkuseg(model_name='mixed')  
# model_name options: 'default', 'medicine', 'news', 'web', 'mixed'

# ============================
# 3. Load custom dict (nếu có)
# ============================
def load_custom_dict(path="dict_custom.txt"):
    if Path(path).exists():
        for line in open(path, "r", encoding="utf8"):
            word = line.strip()
            if word:
                jieba.add_word(word)
                seg = pkuseg.pkuseg(user_dict=path)
    else:
        print("⚠ No custom dictionary found.")
        
# ============================
# 4. Text normalization
# ============================
def normalize_text(text):
    if pd.isna(text):
        return ""
    text = str(text)

    # convert Traditional → Simplified
    text = converter.convert(text)

    # remove special symbols
    text = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9 ]", " ", text)

    # unify spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text

# ============================
# 5. Tokenization engine
# ============================
def tokenize(text, method="pkuseg"):
    text = normalize_text(text)

    if method == "jieba":
        return jieba.lcut(text)

    elif method == "pkuseg":
        return seg.cut(text)

    else:
        raise ValueError("Invalid method: choose 'jieba' or 'pkuseg'")

# ============================
# 6. Process Excel file
# ============================
def process_excel(input_file, text_column, output_file):
    df = pd.read_excel(input_file)

    df["normalized"] = df[text_column].apply(normalize_text)
    df["tokens_jieba"] = df["normalized"].apply(lambda x: " ".join(tokenize(x, "jieba")))
    df["tokens_pkuseg"] = df["normalized"].apply(lambda x: " ".join(tokenize(x, "pkuseg")))

    df.to_excel(output_file, index=False)
    print("✅ Process completed:", output_file)


# ============================
# 7. MAIN
# ============================
if __name__ == "__main__":
    load_custom_dict("dict_custom.txt")

    process_excel(
        input_file="input.xlsx",
        text_column="Văn bản trích",
        output_file="tokenized_output.xlsx"
    )
