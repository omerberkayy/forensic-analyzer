import hashlib
from pathlib import Path

IMAGE_EXT = {".jpg", ".jpeg", ".png"}
AUDIO_EXT = {".wav", ".mp3", ".flac", ".m4a"}
MAX_MB = 25


def detect_media_type(filename: str) -> str | None:
    ext = Path(filename).suffix.lower()
    if ext in IMAGE_EXT:
        return "image"
    if ext in AUDIO_EXT:
        return "audio"
    return None


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_size(data: bytes, max_mb: int = MAX_MB) -> bool:
    return len(data) <= max_mb * 1024 * 1024