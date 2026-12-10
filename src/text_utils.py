"""Reusable NLP text preprocessing and 20-feature Cybersecurity Domain Extractor.

Shared across Phase 3 (Feature Engineering), Phase 4 (Classical ML), Phase 5 (DL),
Phase 6 (Tuning & Evaluation), Phase 7 (XAI), and Phase 8 (Streamlit App) to guarantee
zero training-serving skew.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Iterable

from src.config import HF_CACHE_DIR  # noqa: F401 (sets NLTK_DATA env var)

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer
from sklearn.base import BaseEstimator, TransformerMixin

# Preserve security-critical negation & boundary qualifiers during stopword removal
SECURITY_KEEP_WORDS = {
    "not", "no", "nor", "without", "before", "through", "after",
    "all", "any", "only", "under", "above", "below", "between",
}

# Exact canonical NLTK English stopwords (198 terms) embedded as zero-I/O fallback so
# Streamlit Community Cloud never crashes with LookupError if nltk_data is unavailable.
_FALLBACK_ENGLISH_STOPWORDS: frozenset[str] = frozenset({
    "a", "about", "above", "after", "again", "against", "ain", "all", "am", "an", "and",
    "any", "are", "aren", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "couldn", "couldn't", "d", "did",
    "didn", "didn't", "do", "does", "doesn", "doesn't", "doing", "don", "don't", "down",
    "during", "each", "few", "for", "from", "further", "had", "hadn", "hadn't", "has",
    "hasn", "hasn't", "have", "haven", "haven't", "having", "he", "he'd", "he'll", "he's",
    "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "i'd", "i'll",
    "i'm", "i've", "if", "in", "into", "is", "isn", "isn't", "it", "it'd", "it'll", "it's",
    "its", "itself", "just", "ll", "m", "ma", "me", "mightn", "mightn't", "more", "most",
    "mustn", "mustn't", "my", "myself", "needn", "needn't", "no", "nor", "not", "now", "o",
    "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
    "over", "own", "re", "s", "same", "shan", "shan't", "she", "she'd", "she'll", "she's",
    "should", "should've", "shouldn", "shouldn't", "so", "some", "such", "t", "than",
    "that", "that'll", "the", "their", "theirs", "them", "themselves", "then", "there",
    "these", "they", "they'd", "they'll", "they're", "they've", "this", "those", "through",
    "to", "too", "under", "until", "up", "ve", "very", "was", "wasn", "wasn't", "we",
    "we'd", "we'll", "we're", "we've", "were", "weren", "weren't", "what", "when", "where",
    "which", "while", "who", "whom", "why", "will", "with", "won", "won't", "wouldn",
    "wouldn't", "y", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves",
})

_NLTK_CHECKED = False
_WORDNET_AVAILABLE = False
_STOPWORDS_CACHE: set[str] | None = None
_LEMMATIZER = WordNetLemmatizer()
_STEMMER = SnowballStemmer("english")


def _pick_writable_nltk_dir() -> Path | None:
    """Return the first guaranteed-writable directory for runtime NLTK downloads."""
    candidates = [
        Path(tempfile.gettempdir()) / "vulnguard_nltk_data",
        Path.home() / "nltk_data",
        HF_CACHE_DIR / "nltk_data",
    ]
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return cand
        except OSError:
            continue
    return None


def _wordnet_works() -> bool:
    try:
        return bool(_LEMMATIZER.lemmatize("vulnerabilities"))
    except LookupError:
        return False


def ensure_nltk_resources() -> None:
    """Ensure NLTK WordNet/stopwords are discoverable; never crash on read-only or offline hosts."""
    global _NLTK_CHECKED, _WORDNET_AVAILABLE
    if _NLTK_CHECKED:
        return

    # Always register local project cache & temp cache in nltk.data.path even if nltk was
    # imported before src.config set os.environ["NLTK_DATA"].
    for p in (
        HF_CACHE_DIR / "nltk_data",
        Path(tempfile.gettempdir()) / "vulnguard_nltk_data",
        Path.home() / "nltk_data",
    ):
        p_str = str(p)
        if p.exists() and p_str not in nltk.data.path:
            nltk.data.path.insert(0, p_str)

    if _wordnet_works():
        _WORDNET_AVAILABLE = True
        _NLTK_CHECKED = True
        return

    target_dir = _pick_writable_nltk_dir()
    if target_dir is not None:
        target_str = str(target_dir)
        if target_str not in nltk.data.path:
            nltk.data.path.insert(0, target_str)
        for pkg in ("wordnet", "stopwords"):
            try:
                nltk.download(pkg, download_dir=target_str, quiet=True)
            except Exception:
                pass

    _WORDNET_AVAILABLE = _wordnet_works()
    _NLTK_CHECKED = True


def _fallback_lemmatize(tok: str) -> str:
    """Lightweight rule-based noun singularizer used only if WordNet cannot be loaded."""
    if len(tok) <= 3:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith(("sses", "xes", "zes", "ches", "shes")) and len(tok) > 4:
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is", "xs")):
        return tok[:-1]
    return tok

URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
HEX_RE = re.compile(r"\b0x[0-9a-f]+\b|\b[0-9a-f]{12,}\b", flags=re.IGNORECASE)
VER_RE = re.compile(r"\bv?\d+(?:\.\d+){1,4}(?:[-_a-z0-9]*)?\b", flags=re.IGNORECASE)
CVE_REF_RE = re.compile(r"\bcve-\d{4}-\d{4,7}\b", flags=re.IGNORECASE)
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s_-]+")
WHITESPACE_RE = re.compile(r"\s+")
ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")
FUNC_OR_FILE_RE = re.compile(
    r"(?:\b\w+\.(?:php|js|py|c|cpp|h|java|jsp|asp|aspx|go|rb|sh|exe|dll|so|html|xml|json)\b|\b\w+\(\))",
    flags=re.IGNORECASE,
)


def get_security_stopwords() -> set[str]:
    global _STOPWORDS_CACHE
    if _STOPWORDS_CACHE is None:
        ensure_nltk_resources()
        try:
            base = set(stopwords.words("english"))
        except LookupError:
            base = set(_FALLBACK_ENGLISH_STOPWORDS)
        _STOPWORDS_CACHE = base - SECURITY_KEEP_WORDS
    return _STOPWORDS_CACHE


def clean_text_basic(text: str) -> str:
    """Normalize CVE text while retaining security-meaningful phrases & hyphenated terms."""
    s = str(text)
    s = s.replace("\\n", " ").replace("\n", " ").replace("\r", " ")
    s = URL_RE.sub(" urltoken ", s)
    s = CVE_REF_RE.sub(" cveref ", s)
    s = HEX_RE.sub(" hextoken ", s)
    s = VER_RE.sub(" vernum ", s)
    s = s.lower()
    # Keep hyphenated terms readable by turning hyphens into spaces after preserving key compounds
    s = s.replace("cross-site", "cross_site").replace("use-after-free", "use_after_free")
    s = s.replace("out-of-bounds", "out_of_bounds").replace("server-side", "server_side")
    s = s.replace("denial-of-service", "denial_of_service").replace("pre-auth", "pre_auth")
    s = s.replace("-", " ")
    s = NON_ALNUM_RE.sub(" ", s)
    s = WHITESPACE_RE.sub(" ", s).strip()
    return s


def preprocess_lemmatize(text: str) -> str:
    """Clean, tokenize, remove security-aware stopwords, and WordNet-lemmatize."""
    ensure_nltk_resources()
    sw = get_security_stopwords()
    cleaned = clean_text_basic(text)
    lem_fn = _LEMMATIZER.lemmatize if _WORDNET_AVAILABLE else _fallback_lemmatize
    tokens = [
        lem_fn(tok)
        for tok in cleaned.split()
        if len(tok) > 1 and tok not in sw and not tok.isdigit()
    ]
    return " ".join(tokens)


def preprocess_stem(text: str) -> str:
    """Clean, tokenize, remove security-aware stopwords, and Snowball-stem."""
    sw = get_security_stopwords()
    cleaned = clean_text_basic(text)
    tokens = [
        _STEMMER.stem(tok)
        for tok in cleaned.split()
        if len(tok) > 1 and tok not in sw and not tok.isdigit()
    ]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# 20 Domain-Specific Cybersecurity Features (Interpretable & CVSS-Aligned)
# ---------------------------------------------------------------------------
DOMAIN_FEATURE_NAMES = [
    "is_remote",
    "is_local",
    "is_unauthenticated",
    "requires_auth_or_priv",
    "requires_user_interaction",
    "has_rce_code_exec",
    "has_sqli",
    "has_xss",
    "has_csrf_ssrf",
    "has_buffer_memory",
    "has_dos_crash",
    "has_priv_escalation",
    "has_info_disclosure",
    "has_auth_bypass",
    "has_path_file_upload",
    "char_len_log",
    "word_count_log",
    "avg_word_len",
    "acronym_count",
    "has_version_or_func_ref",
]

_DOMAIN_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("is_remote", re.compile(r"\b(?:remote|remotely|network|internet|launched remotely|over the network)\b", re.I)),
    ("is_local", re.compile(r"\b(?:local|locally|physical access|adjacent network|local attacker|local user)\b", re.I)),
    ("is_unauthenticated", re.compile(r"\b(?:unauthenticated|without authentication|no authentication|pre[- ]?auth|anonymous|unprivileged remote)\b", re.I)),
    ("requires_auth_or_priv", re.compile(r"\b(?:authenticated|administrator|admin[- ]level|privileged|contributor|subscriber|editor|logged[- ]in|high privileges)\b", re.I)),
    ("requires_user_interaction", re.compile(r"\b(?:user interaction|trick(?:ing)?|victim|click(?:ing)?|visit(?:ing)?|social engineering|convince)\b", re.I)),
    ("has_rce_code_exec", re.compile(r"\b(?:remote code execution|rce|arbitrary code|execute arbitrary|command injection|os command|code execution|arbitrary command|deserialization|object injection)\b", re.I)),
    ("has_sqli", re.compile(r"\b(?:sql injection|sqli|sql command|sql query|improper neutralization of special elements used in an sql)\b", re.I)),
    ("has_xss", re.compile(r"\b(?:cross[- ]?site scripting|xss|web page generation|stored xss|reflected xss|dom[- ]based xss|arbitrary web script)\b", re.I)),
    ("has_csrf_ssrf", re.compile(r"\b(?:cross[- ]?site request forgery|csrf|ssrf|server[- ]?side request forgery)\b", re.I)),
    ("has_buffer_memory", re.compile(r"\b(?:buffer overflow|heap[- ]based|stack[- ]based|out[- ]of[- ]bounds|use[- ]after[- ]free|memory corruption|integer overflow|double free|type confusion)\b", re.I)),
    ("has_dos_crash", re.compile(r"\b(?:denial of service|dos|crash|infinite loop|resource exhaustion|null pointer|dereference|hang|panic|memory leak)\b", re.I)),
    ("has_priv_escalation", re.compile(r"\b(?:privilege escalation|escalat(?:e|ion) of privilege|gain.*privilege|root access|elevat(?:e|ion) of privilege|system privileges)\b", re.I)),
    ("has_info_disclosure", re.compile(r"\b(?:information disclosure|sensitive information|data exposure|arbitrary file read|unauthorized read|leak|cleartext|exposure of sensitive)\b", re.I)),
    ("has_auth_bypass", re.compile(r"\b(?:authentication bypass|bypass.*auth|missing authorization|improper access control|broken access|hardcoded cred|hard-coded password|backdoor)\b", re.I)),
    ("has_path_file_upload", re.compile(r"\b(?:path traversal|directory traversal|arbitrary file upload|unrestricted upload|file inclusion|local file inclusion|remote file inclusion|arbitrary file write|arbitrary file deletion)\b", re.I)),
]


def extract_domain_features_single(text: str) -> list[float]:
    raw = str(text)
    feats: list[float] = [1.0 if pat.search(raw) else 0.0 for _, pat in _DOMAIN_PATTERNS]
    words = raw.split()
    n_chars = len(raw)
    n_words = max(1, len(words))
    avg_wlen = sum(len(w) for w in words) / n_words
    acronyms = len(ACRONYM_RE.findall(raw))
    has_ver_or_fn = 1.0 if (VER_RE.search(raw) or FUNC_OR_FILE_RE.search(raw)) else 0.0

    feats.extend([
        float(np.log1p(n_chars)),
        float(np.log1p(n_words)),
        float(avg_wlen),
        float(min(acronyms, 15)),
        float(has_ver_or_fn),
    ])
    return feats


class CyberDomainFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible extractor producing 20 cybersecurity domain features."""

    def fit(self, X: Iterable[str], y=None):
        return self

    def transform(self, X: Iterable[str]) -> np.ndarray:
        return np.array([extract_domain_features_single(t) for t in X], dtype=np.float32)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(DOMAIN_FEATURE_NAMES, dtype=object)
