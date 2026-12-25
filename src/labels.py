import re

FAKE_WORDS = ("fake", "artificial", "synthetic", "generated", "manipulated")
REAL_PREFIXES = ("real", "human", "authentic", "natural", "genuine")


def _is_fake_label(label):
    low = label.lower()
    if low.startswith(REAL_PREFIXES):
        return False
    if any(w in low for w in FAKE_WORDS):
        return True
    first = re.split(r"[^a-z0-9]+", low)[0]
    return first == "ai" or low.startswith("aiart")


def find_fake_index(id2label):
    """Return the output index that means 'fake / AI-generated'.

    Raises ValueError when the labels are ambiguous so we never
    silently invert the score.
    """
    fake = [int(i) for i, name in id2label.items() if _is_fake_label(str(name))]
    if len(fake) != 1:
        raise ValueError(f"Cannot decide which label means fake: {dict(id2label)}")
    return fake[0]