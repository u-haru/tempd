"""Settings (environment variables) and where each daemon lives and keeps its key."""

from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path

WIN = os.name == "nt"
SERVING = os.environ.get("TEMPD_SERVING")  # デーモン側なら、担当しているスクリプトのパス
DISABLED = os.environ.get("TEMPD_DISABLE") == "1"
IDLE_ENV = os.environ.get("TEMPD_IDLE")
IDLE_DEFAULT = 900.0
DIR = Path(os.environ.get("TEMPD_DIR", Path.home() / ".cache" / "tempd"))
START_TIMEOUT = 30.0  # デーモンが listen を始めるまでの待ち時間（モデルロードは含まない）


def ident(script: str) -> tuple[str, str]:
    """Derive the daemon id and its address (socket or pipe name) from the script path."""
    path = str(Path(script).resolve())
    if WIN:
        path = path.lower()  # Windows のパスは大文字小文字を区別しない
    tag = hashlib.sha256(path.encode()).hexdigest()[:16]
    return tag, address(tag)


def address(tag: str) -> str:
    """The address (socket path or pipe name) of the daemon with this id."""
    if WIN:
        user = re.sub(r"[^A-Za-z0-9_-]", "_", os.environ.get("USERNAME", "user"))
        return rf"\\.\pipe\tempd-{user}-{tag}"
    sock = str(DIR / f"{tag}.sock")
    if len(sock.encode()) > 100:  # macOS は 104 バイト制限
        raise RuntimeError(f"socket path is too long: {sock} (set a shorter TEMPD_DIR)")
    return sock


def paths(tag: str) -> tuple[Path, Path]:
    DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    return DIR / f"{tag}.key", DIR / f"{tag}.log"


def authkey(tag: str) -> bytes:
    """Random key stored with mode 0600, so other local users cannot send pickles to the daemon."""
    key_path, _ = paths(tag)
    try:
        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(os.urandom(32))
    except FileExistsError:
        pass
    for _ in range(50):  # 他プロセスが書き込み中の可能性
        data = key_path.read_bytes()
        if len(data) == 32:
            return data
        time.sleep(0.02)
    raise RuntimeError(f"key file is corrupted: {key_path} (delete it and try again)")
