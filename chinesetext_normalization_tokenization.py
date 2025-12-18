import unicodedata
import re
from typing import List, Dict, Tuple, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---- External NLP libs ----
try:
    from opencc import OpenCC
except ImportError:
    OpenCC = None

try:
    import hanlp
except ImportError:
    hanlp = None


class ClassicalChineseTextEngine:
    """
    Engine xử lý văn bản Hán / Trung (ưu tiên Hán cổ) với:
    - Chuẩn hoá Unicode, dấu câu, dị thể
    - Chuyển đổi giản thể <-> phồn thể bằng OpenCC
    - Tách từ bằng HanLP
    - Hỗ trợ từ điển tuỳ chỉnh
    - Tính nhiều loại độ tương đồng văn bản
    """

    def __init__(
        self,
        normalization_form: str = "NFC",
        target_script: str = "simplified",  # 'simplified' hoặc 'traditional'
        opencc_config: Optional[str] = None,  # ví dụ 't2s', 's2t'
        user_dict_path: Optional[str] = None,
    ):
        """
        Args:
            normalization_form: dạng chuẩn hoá Unicode (NFC, NFD, NFKC, NFKD)
            target_script: 'simplified' hoặc 'traditional'
            opencc_config: cấu hình OpenCC, nếu None sẽ chọn tự động theo target_script
            user_dict_path: đường dẫn tới file từ điển (mỗi dòng một cụm từ Hán)
        """
        self.norm_form = normalization_form
        self.target_script = target_script

        # --- OpenCC ---
        if OpenCC is None:
            print("[WARN] OpenCC chưa được cài. Hãy `pip install opencc-python-reimplemented`.")
            self.opencc = None
        else:
            if opencc_config:
                self.opencc = OpenCC(opencc_config)
            else:
                # mặc định: chuẩn hoá về giản thể để phân tích
                self.opencc = OpenCC("t2s") if target_script == "simplified" else OpenCC("s2t")

        # --- HanLP tokenizer ---
        if hanlp is None:
            print("[WARN] HanLP chưa được cài. Hãy `pip install hanlp`.")
            self.tokenizer = None
        else:
            # Bạn có thể thay mô hình segmentation cho phù hợp
            # Ví dụ: 'PKU_NAME_MERGED_SIX_MONTHS_CONVSEG' là mô hình segment tiếng Trung khá phổ biến
            try:
                self.tokenizer = hanlp.load("PKU_NAME_MERGED_SIX_MONTHS_CONVSEG")
            except Exception as e:
                print(f"[WARN] Không load được mô hình HanLP mặc định: {e}")
                print("       Sẽ fallback về tách theo ký tự.")
                self.tokenizer = None

        # --- Bộ từ hư Hán cổ (function words) để tham khảo ---
        self.function_words = {
            "之", "者", "也", "矣", "焉", "乎", "哉", "与", "而", "則", "所",
            "以", "於", "為", "其", "是", "非", "不", "無", "有", "若", "如"
        }

        # --- Ánh xạ dị thể (variant mappings) cơ bản ---
        # (Bạn có thể bổ sung theo corpus thực tế)
        self.variant_mappings = {
            "則": "则",
            "稱": "称",
            "遙": "遥",
            "爲": "为",
            "於": "于",
            "無": "无",
            "裡": "里",
        }

        # --- Từ điển tuỳ chỉnh (user dictionary) ---
        self.custom_terms: List[str] = []
        if user_dict_path:
            self.load_user_dictionary(user_dict_path)

    # ------------------------------------------------------------------
    # 1. NORMALIZATION
    # ------------------------------------------------------------------
    def normalize_unicode(self, text: str) -> str:
        """Chuẩn hoá Unicode (NFC/NFD/NFKC/NFKD)."""
        if not text:
            return ""
        return unicodedata.normalize(self.norm_form, text)

    def normalize_punctuation(self, text: str) -> str:
        """
        Chuẩn hoá một số dấu câu, xoá control chars, chuẩn hoá khoảng trắng.
        Không xoá dấu câu Hán, chỉ thống nhất.
        """
        if not text:
            return ""

        # Thay một số dạng dấu câu giống nhau về một chuẩn
        replacements = {
            "，": ",",
            "。": ".",
            "；": ";",
            "：": ":",
            "！": "!",
            "？": "?",
            "、": ",",
            "“": '"',
            "”": '"',
            "‘": "'",
            "’": "'",
            "「": '"',
            "」": '"',
            "『": '"',
            "』": '"',
            "《": "<",
            "》": ">",
        }
        for src, tgt in replacements.items():
            text = text.replace(src, tgt)

        # Xoá control chars
        text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C")

        # Chuẩn hoá khoảng trắng
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def normalize_variants(self, text: str) -> str:
        """
        Chuẩn hoá một số dị thể cơ bản.
        Lưu ý: xử lý nhẹ tay để không làm mất đặc trưng Hán cổ.
        """
        if not text:
            return ""
        for var, canon in self.variant_mappings.items():
            text = text.replace(var, canon)
        return text

    def convert_script(self, text: str) -> str:
        """Dùng OpenCC để chuyển giản/ phồn thể nếu có."""
        if not text:
            return ""
        if self.opencc is None:
            return text
        return self.opencc.convert(text)

    def full_normalize(self, text: str) -> str:
        """
        Chuẩn hoá đầy đủ:
        - Unicode
        - Dị thể
        - Giản thể / phồn thể (OpenCC)
        - Dấu câu & khoảng trắng
        """
        text = self.normalize_unicode(text)
        text = self.normalize_variants(text)
        text = self.convert_script(text)
        text = self.normalize_punctuation(text)
        return text

    # ------------------------------------------------------------------
    # 2. TOKENIZATION + USER DICTIONARY
    # ------------------------------------------------------------------
    def load_user_dictionary(self, path: str) -> None:
        """
        Load từ điển tuỳ chỉnh (mỗi dòng một cụm từ Hán).
        Dùng để:
        - Theo dõi coverage trong văn bản
        - (Tuỳ chọn) hậu xử lý segmentation
        """
        try:
            with open(path, "r", encoding="utf-8") as f:
                terms = [line.strip() for line in f if line.strip()]
            self.custom_terms = sorted(set(terms), key=len, reverse=True)
            print(f"[INFO] Đã load {len(self.custom_terms)} cụm từ từ từ điển tuỳ chỉnh.")
        except Exception as e:
            print(f"[WARN] Không load được user dictionary {path}: {e}")
            self.custom_terms = []

    def segment_with_hanlp(self, text: str) -> List[str]:
        """
        Tách từ bằng HanLP.
        Nếu model HanLP không khả dụng, fallback: tách theo ký tự.
        """
        text = self.full_normalize(text)
        if not text:
            return []

        # Lọc chỉ ký tự Hán + khoảng trắng để tránh noise
        han_text = "".join(ch if "\u4e00" <= ch <= "\u9fff" else " " for ch in text)
        han_text = re.sub(r"\s+", " ", han_text).strip()

        if not han_text:
            return []

        if self.tokenizer is None:
            # Fallback: tách theo từng ký tự Hán
            return list(han_text.replace(" ", ""))

        try:
            # Tuỳ phiên bản HanLP, kết quả có thể là list[str] hoặc dict.
            tokens = self.tokenizer(han_text)
            # Nếu là dict (pipeline): lấy key 'tok' hoặc tương tự
            if isinstance(tokens, dict):
                # cố gắng lấy bất kỳ key nào có 'tok' trong tên
                for k, v in tokens.items():
                    if "tok" in k and isinstance(v, list):
                        tokens = v
                        break
            if not isinstance(tokens, list):
                tokens = [str(tokens)]
        except Exception as e:
            print(f"[WARN] Lỗi HanLP segmentation: {e}. Fallback sang tách ký tự.")
            tokens = list(han_text.replace(" ", ""))

        tokens = [t for t in tokens if t.strip()]
        tokens = self._apply_user_dictionary(tokens)
        return tokens

    def _apply_user_dictionary(self, tokens: List[str]) -> List[str]:
        """
        Hậu xử lý segmentation dựa trên từ điển tuỳ chỉnh:
        - Nếu một chuỗi liên tiếp các token ghép lại trùng với term trong dictionary
          thì gộp chúng lại thành một token.
        Đây là heuristic đơn giản, có thể cải tiến sau.
        """
        if not self.custom_terms or not tokens:
            return tokens

        text = "".join(tokens)
        # Duyệt các term (sắp xếp theo độ dài giảm dần)
        for term in self.custom_terms:
            if term in text:
                # thay thế bằng placeholder đặc biệt để sau tách lại
                placeholder = f"¤{term}¤"
                text = text.replace(term, placeholder)

        # Sau khi xử lý, tách lại:
        merged_tokens: List[str] = []
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == "¤":
                # tìm vị trí kết thúc placeholder
                j = text.find("¤", i + 1)
                if j == -1:
                    break
                term = text[i + 1:j]
                merged_tokens.append(term)
                i = j + 1
            else:
                merged_tokens.append(ch)
                i += 1

        # Loại bỏ token trống
        return [t for t in merged_tokens if t.strip()]

    # ------------------------------------------------------------------
    # 3. SIMILARITY ENGINE
    # ------------------------------------------------------------------
    def _levenshtein_distance(self, s1: str, s2: str) -> int:
        """Levenshtein distance cơ bản giữa hai chuỗi."""
        if not s1:
            return len(s2)
        if not s2:
            return len(s1)

        m, n = len(s1), len(s2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                cost = 0 if s1[i - 1] == s2[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j] + 1,      # xoá
                    dp[i][j - 1] + 1,      # chèn
                    dp[i - 1][j - 1] + cost  # thay thế
                )
        return dp[m][n]

    def _lcs_length(self, s1: str, s2: str) -> int:
        """Độ dài Longest Common Subsequence."""
        m, n = len(s1), len(s2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if s1[i - 1] == s2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        return dp[m][n]

    def compute_similarity(
        self,
        text1: str,
        text2: str,
    ) -> Dict[str, float]:
        """
        Tính nhiều loại độ tương đồng giữa hai văn bản Hán / Hán cổ.

        Returns:
            dict gồm:
                - char_cosine
                - token_cosine
                - jaccard_char
                - jaccard_token
                - levenshtein_similarity
                - lcs_similarity
        """
        # Chuẩn hoá đầy đủ
        norm1 = self.full_normalize(text1)
        norm2 = self.full_normalize(text2)

        # ---- 1. Cosine theo ký tự (TF-IDF char n-gram) ----
        results: Dict[str, float] = {}
        try:
            vectorizer_char = TfidfVectorizer(
                analyzer="char",
                ngram_range=(1, 2)  # 1-gram và 2-gram ký tự
            )
            tfidf_char = vectorizer_char.fit_transform([norm1, norm2])
            char_cos = cosine_similarity(tfidf_char[0:1], tfidf_char[1:2])[0][0]
            results["char_cosine"] = float(char_cos)
        except Exception as e:
            print(f"[WARN] Lỗi char_cosine: {e}")
            results["char_cosine"] = 0.0

        # ---- 2. Cosine theo token (HanLP segmentation) ----
        tokens1 = self.segment_with_hanlp(norm1)
        tokens2 = self.segment_with_hanlp(norm2)

        if tokens1 and tokens2:
            try:
                seg1 = " ".join(tokens1)
                seg2 = " ".join(tokens2)
                vectorizer_tok = TfidfVectorizer(
                    analyzer="word",
                    token_pattern=r"[^\s]+"
                )
                tfidf_tok = vectorizer_tok.fit_transform([seg1, seg2])
                tok_cos = cosine_similarity(tfidf_tok[0:1], tfidf_tok[1:2])[0][0]
                results["token_cosine"] = float(tok_cos)
            except Exception as e:
                print(f"[WARN] Lỗi token_cosine: {e}")
                results["token_cosine"] = 0.0
        else:
            results["token_cosine"] = 0.0

        # ---- 3. Jaccard theo tập ký tự ----
        set1, set2 = set(norm1), set(norm2)
        inter = len(set1 & set2)
        union = len(set1 | set2) if set1 or set2 else 1
        results["jaccard_char"] = inter / union if union > 0 else 0.0

        # ---- 4. Jaccard theo tập token ----
        if tokens1 and tokens2:
            tset1, tset2 = set(tokens1), set(tokens2)
            t_inter = len(tset1 & tset2)
            t_union = len(tset1 | tset2) if tset1 or tset2 else 1
            results["jaccard_token"] = t_inter / t_union if t_union > 0 else 0.0
        else:
            results["jaccard_token"] = 0.0

        # ---- 5. Levenshtein-based similarity ----
        lev = self._levenshtein_distance(norm1, norm2)
        max_len = max(len(norm1), len(norm2))
        results["levenshtein_similarity"] = 1.0 - (lev / max_len) if max_len > 0 else 1.0

        # ---- 6. LCS similarity (trên độ dài ngắn hơn) ----
        lcs_len = self._lcs_length(norm1, norm2)
        min_len = min(len(norm1), len(norm2))
        results["lcs_similarity"] = lcs_len / min_len if min_len > 0 else 0.0

        return results

    # ------------------------------------------------------------------
    # 4. VÍ DỤ DEMO
    # ------------------------------------------------------------------
    def demo(self) -> None:
        """
        Chạy một số ví dụ nhỏ để kiểm tra engine.
        """

        # Ví dụ hai câu rất giống nhau
        t1 = "唯此一事實，餘二則非真。"
        t2 = "唯此一事實，余二則非真。"

        print("=== DEMO: ClassicalChineseTextEngine ===")
        print("Câu 1:", t1)
        print("Câu 2:", t2)

        sim = self.compute_similarity(t1, t2)
        print("\n[Độ tương đồng]")
        for k, v in sim.items():
            print(f"{k:22s}: {v:.4f}")

        print("\n[Segmentation với HanLP]")
        print("Tokens 1:", self.segment_with_hanlp(t1))
        print("Tokens 2:", self.segment_with_hanlp(t2))


def demo_engine():
    engine = ClassicalChineseTextEngine(
        normalization_form="NFC",
        target_script="simplified",      # Chuẩn hoá về giản thể để tính toán
        opencc_config="t2s",             # phồn -> giản
        user_dict_path=None              # nếu có từ điển, truyền path vào đây
    )
    engine.demo()
    return engine


if __name__ == "__main__":
    demo_engine()

