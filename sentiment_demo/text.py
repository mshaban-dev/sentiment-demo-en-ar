"""Text cleaning and tokenizing for English and Egyptian Arabic."""
import re
from nltk.tokenize import RegexpTokenizer

ARABIC_RANGE = re.compile(r"[\u0600-\u06FF]")
DIACRITICS = re.compile(r"[\u064B-\u0652\u0670]")   # tashkeel (fatha, damma, shadda ...)
TATWEEL = "\u0640"                                  # the stretching character in  حلــو
URL = re.compile(r"https?://\S+|www\.\S+")
REPEATS = re.compile(r"(.)\1{2,}")                  # sooooo  ->  soo
# keep letters, digits and the apostrophe (so "can't" stays one token)
TOKEN_RE = RegexpTokenizer(r"[\w']+")


def detect_language(text):
    """'ar' if most letters are Arabic script, else 'en'."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "en"
    arabic = sum(1 for c in letters if ARABIC_RANGE.match(c))
    return "ar" if arabic / len(letters) > 0.5 else "en"


def normalize_arabic(text):
    """Small, common normalization steps for Arabic spelling variants."""
    text = DIACRITICS.sub("", text)
    text = text.replace(TATWEEL, "")
    text = re.sub("[إأآ]", "ا", text)      # all alef forms -> ا
    text = text.replace("ى", "ي")           # alef maqsura -> ya
    text = text.replace("ة", "ه")           # ta marbuta -> ha (people mix these up a lot)
    return text


def clean(text):
    """Lowercase, drop URLs, normalize Arabic, squeeze repeated letters."""
    text = URL.sub(" ", text.lower())
    text = normalize_arabic(text)
    text = REPEATS.sub(r"\1\1", text)
    return text.strip()


def tokenize(text):
    """clean() then split into word tokens."""
    return TOKEN_RE.tokenize(clean(text))


def preprocess(text):
    """Cleaned tokens joined by spaces: the form the vectorizers get."""
    return " ".join(tokenize(text))
