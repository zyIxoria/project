"""
clean_text.py — Basic Vietnamese social-media text cleaning.
"""
import re
import unicodedata


# ── Regex patterns ────────────────────────────────────────────────────────────
_URL_RE   = re.compile(r"https?://\S+|www\.\S+")
_MENTION  = re.compile(r"@\w+")
_HASHTAG  = re.compile(r"#\w+")
_SPECIAL  = re.compile(r"[^\w\sáàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ]", re.UNICODE)
_SPACES   = re.compile(r"\s{2,}")
_EMOJI    = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]+", flags=re.UNICODE
)


def clean_text(text: str, remove_emoji: bool = True) -> str:
    """
    Full cleaning pipeline:
      1. NFC normalise unicode
      2. lowercase
      3. strip URLs / mentions / hashtags
      4. optionally strip emojis
      5. strip remaining special characters
      6. collapse whitespace
    """
    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _HASHTAG.sub(" ", text)

    if remove_emoji:
        text = _EMOJI.sub(" ", text)

    text = _SPECIAL.sub(" ", text)
    text = _SPACES.sub(" ", text).strip()
    return text
