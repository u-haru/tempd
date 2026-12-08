"""Command line: tempd {list|status|stop}"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client
from typing import Literal

from tempd.config import DIR, address, authkey, ident
from tempd.messages import Err, Ok


def _send(tag: str, msg: Literal["status", "stop"]) -> Ok | Err | None:
    """Send msg to the daemon with this id. None if it is not running."""
    try:
        conn = Client(address(tag), authkey=authkey(tag))
    except (FileNotFoundError, ConnectionRefusedError):
        return None
    with conn:
        conn.send(msg)
        reply: Ok | Err = conn.recv()
        return reply


def _send_all(msg: Literal["status", "stop"]) -> Iterator[Ok | Err]:
    """Send msg to every running daemon."""
    # 鍵ファイルは一度でも起動したデーモンの分だけあるので、それを順に当たる
    for key_file in sorted(DIR.glob("*.key")):
        try:
            reply = _send(key_file.stem, msg)
        except (AuthenticationError, EOFError, OSError):
            continue  # 古い残骸など
        if reply is not None:
            yield reply


def _show(reply: Ok | Err) -> None:
    if isinstance(reply, Err):
        raise reply.exc
    v = reply.value
    # 古い版の tempd で起動したデーモンは script を返さないので、無くても落ちないようにする
    if isinstance(v, dict):  # status の返事
        script = v.get("script", "(started by an older tempd)")
        print(f"running  {script}  (pid {v.get('pid')}: {', '.join(v.get('functions', []))})")
    else:  # stop の返事（スクリプトのパス）
        print(f"stopped  {v or '(started by an older tempd)'}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tempd", description="Manage tempd daemons.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="show all running daemons")
    p_status = sub.add_parser("status", help="show the daemon of a script")
    p_status.add_argument("script")
    p_stop = sub.add_parser("stop", help="stop the daemon of a script")
    target = p_stop.add_mutually_exclusive_group(required=True)
    target.add_argument("script", nargs="?")
    target.add_argument("--all", action="store_true", help="stop all daemons")
    args = parser.parse_args(argv)

    if args.cmd == "list" or (args.cmd == "stop" and args.all):
        replies = list(_send_all("status" if args.cmd == "list" else "stop"))
        for r in replies:
            _show(r)
        if not replies:
            print("no daemons running")
        return

    reply = _send(ident(args.script)[0], args.cmd)
    if reply is None:
        print("not running")
    else:
        _show(reply)
