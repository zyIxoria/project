"""
teencode_normalize.py — Vietnamese social-media slang → standard form.
"""
import re

# ── Teencode dictionary ────────────────────────────────────────────────────────
TEENCODE_DICT = {
    # Negation / common
    "ko":  "không", "k":    "không", "kg":   "không", "hok":  "không",
    "khong": "không", "kh":  "không", "ko hề": "không hề",
    # Pronouns
    "mik": "mình",  "mk":   "mình",  "t":    "tôi",   "tui":  "tôi",
    "mình": "mình", "bạn":  "bạn",   "bn":   "bạn",   "bh":   "bây giờ",
    "ng":  "người",
    # Verbs / adj
    "dc":  "được",  "đc":   "được",  "dk":   "được",  "ok":   "ổn",
    "oke": "ổn",    "okey": "ổn",    "okay": "ổn",
    "cx":  "cũng",  "cg":   "cũng",
    "vs":  "với",   "voi":  "với",
    "r":   "rồi",   "rui":  "rồi",
    "j":   "gì",    "gi":   "gì",
    "vl":  "vãi lắm",
    "vcl": "vãi cả lắm",
    "wtf": "trời ơi",
    "omg": "trời ơi",
    "lol": "haha",
    "thik":"thích", "thích":"thích",
    "yeu": "yêu",   "iu":   "yêu",
    "buon":"buồn",
    "vui": "vui",
    "met": "mệt",
    "tuc": "tức",
    "gian":"giận",
    "so":  "sợ",
    "ngac nhiên": "ngạc nhiên",
    "sad": "buồn",
    "happy": "vui",
    "love": "yêu",
    "hate": "ghét",
    "af":  "",      # filler
    "kkk": "haha",  # laugh
    "hihi":"hehe",
    "hehe":"hehe",
    "haha":"haha",
    "huhu":"huhu",
    "lm":  "làm",
    "lam": "làm",
    "ntn": "như thế nào",
    "nma": "nhưng mà",
    "nhma":"nhưng mà",
    "đb":  "đặc biệt",
    "ht":  "hết",
    "sắp hết": "sắp hết",
    "btw": "nhân tiện",
    "imo": "theo tôi",
    "tbh": "thật ra",
    "ngl": "thật mà",
    "fr":  "thật",
    "rly": "thật sự",
    "tks": "cảm ơn",
    "thx": "cảm ơn",
    "ty":  "cảm ơn",
    "camon":"cảm ơn",
    "ck":  "chồng",
    "vk":  "vợ",
    "gf":  "bạn gái",
    "bf":  "bạn trai",
    "crush": "người thích",
    "fl":  "theo dõi",
    "unfl":"bỏ theo dõi",
    "dm":  "tin nhắn",
    "sp":  "ủng hộ",
    "rep": "trả lời",
    "cmt": "bình luận",
    "tag": "gắn thẻ",
    "share":"chia sẻ",
    "like":"thích",
    "tym": "tim",
    "nha": "nhé",
    "nh":  "nhé",
    "nhe": "nhé",
    "nè":  "này",
    "ne":  "này",
    "đây": "đây",
    "thui":"thôi",
    "thoy":"thôi",
    "luon":"luôn",
    "z":   "vậy",
    "v":   "vậy",
}

# Build regex: longest match first to avoid partial replacements
_SORTED_KEYS = sorted(TEENCODE_DICT.keys(), key=len, reverse=True)
_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in _SORTED_KEYS) + r")\b",
    flags=re.IGNORECASE | re.UNICODE,
)


def normalize_teencode(text: str) -> str:
    """Replace teencode tokens with their standard Vietnamese equivalent."""
    if not isinstance(text, str):
        return ""

    def _replace(m):
        key = m.group(0).lower()
        replacement = TEENCODE_DICT.get(key, m.group(0))
        return replacement

    return _PATTERN.sub(_replace, text).strip()
