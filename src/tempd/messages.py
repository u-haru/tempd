"""Messages exchanged between the client and the daemon."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass
class Call:
    """A function call. With items, it is a map: the first argument takes each item in turn."""

    name: str
    args: tuple[object, ...]
    kwargs: Mapping[str, object]
    items: list[object] | None = None
    # 経由してきたデーモン（スクリプトのパス）。A → B → A のような循環呼び出しの検出用
    chain: tuple[str, ...] = ()


@dataclass
class Started:
    """Sent by the daemon just before it runs the call; the reply follows.

    If the connection drops after this, the function may have run (or crashed the daemon),
    so the client must not send the call again.
    """


@dataclass
class Item:
    """One value yielded by a generator function. Ok (its return value) or Err ends the stream."""

    value: object


@dataclass
class Ok:
    value: object


@dataclass
class Err:
    exc: BaseException
    traceback: str  # デーモン側のトレースバック


@dataclass
class Stale:
    """The code was updated. The client restarts the daemon and sends the request again."""

    changed: list[str] = field(default_factory=list)  # デーモン内部用: 更新されたファイル
