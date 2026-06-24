from __future__ import annotations

import hashlib
import uuid


def new_dataset_id(filename: str, content: bytes) -> str:
    digest = hashlib.sha256(content[:1024 * 1024]).hexdigest()[:10]
    safe_name = "".join(ch.lower() if ch.isalnum() else "-" for ch in filename).strip("-")
    safe_name = "-".join(part for part in safe_name.split("-") if part)[:32] or "dataset"
    return f"{safe_name}-{digest}-{uuid.uuid4().hex[:8]}"
