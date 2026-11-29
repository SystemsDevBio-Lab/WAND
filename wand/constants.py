"""Core constants for WAND multi-scale context encoding and weak supervision."""

LABEL_TO_CLASS = {
    "positive": 0,
    "negative": 1,
    "hard_negative": 2,
    "uncertain": 3,
}

SCALE_NAMES = ("center", "local", "near", "meso", "outer")

CONTEXT_ROLE_PADDING = 0
CONTEXT_ROLE_CORRELATION = 1
CONTEXT_ROLE_CONTRAST = 2
