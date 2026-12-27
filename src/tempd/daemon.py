"""The daemon: loads the functions, serves calls (batching them), and exits when idle."""

from __future__ import annotations

import contextlib
import importlib.util
import logging
import os
import pickle
import queue
import sys
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from multiprocessing import AuthenticationError
from multiprocessing.connection import Connection, Listener
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from types import ModuleType
from typing import Literal, TextIO

from tempd.config import DIR, IDLE_DEFAULT, IDLE_ENV, WIN, authkey, paths
from tempd.decorator import REGISTRY, Spec, on_route
from tempd.messages import Call, Err, Ok, Stale, Started

log = logging.getLogger(__name__)


def _mtime(path: str) -> int | None:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None  # 削除された


class _Watcher:
    """Detect changes to the user's own modules loaded by the daemon.

    Watched: .py files under the script's folder, outside site-packages and virtualenvs.
    Modules imported lazily inside a function are added once they are loaded.
    """

    _SKIP = frozenset({"site-packages", "dist-packages", ".venv", "venv", "__pypackages__"})

    def __init__(self, script: str):
        self.root = Path(script).resolve().parent
        self.seen: set[str] = set()  # 判定済みの __file__（毎回 resolve しない）
        self.files: dict[str, int | None] = {}  # 監視対象 → 読み込み時の mtime
        self.files[str(Path(script).resolve())] = _mtime(script)

    def scan(self) -> None:
        """Add modules newly found in sys.modules to the watch list."""
        for m in list(sys.modules.values()):
            f = getattr(m, "__file__", None)
            if not f or f in self.seen:
                continue
            self.seen.add(f)
            try:
                p = Path(f).resolve()
                rel = p.relative_to(self.root)
            except (OSError, ValueError):
                continue  # プロジェクト外（標準ライブラリ等）
            if self._SKIP.isdisjoint(rel.parts):
                self.files.setdefault(str(p), _mtime(str(p)))

    def changed(self) -> list[str]:
        return [f for f, t in self.files.items() if _mtime(f) != t]


class _Req:
    __slots__ = ("args", "chain", "fut", "item", "key", "kwargs", "started", "t")

    def __init__(
        self,
        item: object,
        args: tuple[object, ...],
        kwargs: Mapping[str, object],
        chain: tuple[str, ...],
        started: Callable[[], None],
    ) -> None:
        self.item, self.args, self.kwargs, self.chain = item, args, kwargs, chain
        self.started = started  # 実行を始める直前に呼ぶ（クライアントに Started を送る）
        self.key = pickle.dumps((args, sorted(kwargs.items())))  # 同じ引数同士だけまとめる
        self.t = time.monotonic()
        self.fut: Future[Ok | Err | Stale] = Future()


class _Batcher:
    """Per-function queue. A batch closes max_wait seconds after its first item or when full."""

    def __init__(self, spec: Spec, run: Callable[[Spec, list[_Req]], None]):
        self.spec, self.run = spec, run
        self.q: queue.Queue[_Req] = queue.Queue()
        self.carry: list[_Req] = []  # 引数が違って今回のバッチに入れなかったもの
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(
        self,
        item: object,
        args: tuple[object, ...],
        kwargs: Mapping[str, object],
        chain: tuple[str, ...],
        started: Callable[[], None],
    ) -> Future[Ok | Err | Stale]:
        r = _Req(item, args, kwargs, chain, started)
        self.q.put(r)
        return r.fut

    def fail_all(self, result: Stale) -> None:
        pending = list(self.carry)
        while True:
            try:
                pending.append(self.q.get_nowait())
            except queue.Empty:
                break
        for r in pending:
            if not r.fut.done():
                r.fut.set_result(result)

    def _loop(self) -> None:
        size, wait = self.spec.batch_size or 1, self.spec.max_wait
        while True:
            first = self.carry.pop(0) if self.carry else self.q.get()
            batch: list[_Req] = [first]
            rest: list[_Req] = []
            for r in self.carry:
                (batch if r.key == first.key and len(batch) < size else rest).append(r)
            self.carry = rest
            deadline = first.t + wait  # 待ち時間は「最初の1件が届いた時刻」から数える
            while len(batch) < size:
                timeout = deadline - time.monotonic()
                try:  # 締め切り後も「もう届いている分」は batch_size まで詰める
                    r = self.q.get(timeout=timeout) if timeout > 0 else self.q.get_nowait()
                except queue.Empty:
                    break
                (batch if r.key == first.key else self.carry).append(r)
            self.run(self.spec, batch)


def _idle_seconds() -> float:
    """Seconds without calls before exiting: TEMPD_IDLE, else the largest idle, else default.

    0 means never.
    """
    if IDLE_ENV is not None:
        return float(IDLE_ENV)
    vals = [s.idle for s in REGISTRY.values() if s.idle is not None]
    if not vals:
        return IDLE_DEFAULT
    if any(v <= 0 for v in vals):
        return 0.0
    return float(max(vals))


class _Output:
    """An output stream that switches to the log file once the terminal is gone."""

    def __init__(self, stream: TextIO, fallback: Path) -> None:
        self.stream, self.fallback = stream, fallback

    def write(self, s: str) -> int:
        try:  # すぐ書き出す（溜めておくと、端末が消えたとき溜めた分が失われる）
            n = self.stream.write(s)
            self.stream.flush()
        except OSError:
            self._switch()
            n = self.stream.write(s)
        return n

    def flush(self) -> None:
        try:
            self.stream.flush()
        except OSError:
            self._switch()

    def _switch(self) -> None:
        self.stream = open(self.fallback, "a", encoding="utf-8", buffering=1)  # noqa: SIM115

    def __getattr__(self, name: str) -> object:  # isatty, fileno などは元の出力のもの
        return getattr(self.stream, name)


def _import_by_name(module_name: str, script: str) -> ModuleType | None:
    """Import a module in a package by name, so that relative imports in it work.

    None if that name cannot be imported: the caller loaded the file under a dotted name
    itself (a plugin loader, pytest's importlib mode, ...). It is then loaded from its file.
    """
    try:
        module = importlib.import_module(module_name)  # ← ここで @tempd が REGISTRY に登録される
    except ModuleNotFoundError as e:
        # 見つからないのがこのモジュール自身か親パッケージなら、ファイルから読む。
        # モジュールの中の import が失敗したのなら、そのままエラーにする
        if e.name and (module_name == e.name or module_name.startswith(e.name + ".")):
            return None
        raise
    # sys.path は呼んだ側と同じなので普通は同じファイルが読まれるが、
    # 別のコピーが sys.path の先にあれば止める
    loaded = getattr(module, "__file__", None)
    if loaded is None or Path(loaded).resolve() != Path(script).resolve():
        # 別のコピー（インストール済みのものなど）が読まれると、関数が登録されずに
        # 「未登録の関数」エラーになって分かりにくいので、起動時に止める
        raise RuntimeError(
            f"{module_name} was imported from {loaded}, not from {script} "
            "(another copy of the package comes first on sys.path)"
        )
    return module


def _add_missing_parents(module_name: str) -> None:
    """Put empty modules in sys.modules for the parents of module_name that are missing.

    pickle imports a class's module by its full name, which needs the parents too
    (pytest's importlib mode does the same).
    """
    parts = module_name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        sys.modules.setdefault(parent, ModuleType(parent))


def _package_root(module_name: str, script: str) -> Path:
    """The folder of the top-level package of module_name, which contains script."""
    top = sys.modules.get(module_name.partition(".")[0])
    target = Path(script).resolve()
    for p in getattr(top, "__path__", None) or ():  # 名前空間パッケージは複数ありうる
        root = Path(p).resolve()
        if target.is_relative_to(root):
            return root
    return target.parent


def _sendable(result: Ok | Err | Stale) -> Ok | Err | Stale:
    """Replace an exception the client could not unpickle with a RuntimeError.

    The message and the daemon's traceback are kept, so the cause can still be found.
    """
    if not isinstance(result, Err):
        return result
    try:  # 送れても、呼んだ側で復元できない例外がある（__init__ の引数が違うなど）
        ForkingPickler.loads(ForkingPickler.dumps(result.exc))
    except Exception:
        exc = result.exc
        try:
            text = str(exc)
        except Exception:
            text = repr(exc)
        name = type(exc).__qualname__
        return Err(RuntimeError(f"{name}: {text}" if text else name), result.traceback)
    return result


def serve(script: str, tag: str, address: str, module_name: str | None = None) -> None:
    """Serve the @tempd functions of script.

    module_name: the script's module name when it is in a package. It is then imported by
    that name, so relative imports work; otherwise the script is loaded from its file.
    """
    key = authkey(tag)
    _, log_path = paths(tag)
    sys.stdout = _Output(sys.stdout, log_path)
    sys.stderr = _Output(sys.stderr, log_path)
    if WIN:
        # 名前付きパイプは FILE_FLAG_FIRST_PIPE_INSTANCE 付きで作られるので、
        # 既に誰かが待ち受けていれば作成に失敗する → 二重起動しない
        try:
            listener = Listener(address, family="AF_PIPE", authkey=key)
        except OSError:
            return
    else:
        # ロックファイルで「生きているデーモンは1つだけ」を保証。
        # ロックはプロセス終了時に OS が自動で外すので、落ちても残らない
        import fcntl

        lock_fd = os.open(DIR / f"{tag}.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return  # 別デーモンが稼働中
        with contextlib.suppress(FileNotFoundError):
            os.unlink(address)  # 前のデーモンが残したソケットファイル
        listener = Listener(address, family="AF_UNIX", authkey=key)
        os.chmod(address, 0o600)

    watcher = _Watcher(script)
    if module_name is not None and (module := _import_by_name(module_name, script)) is not None:
        # 相対 import で読まれる兄弟モジュールも監視するよう、一番上のパッケージから見る
        watcher.root = _package_root(module_name, script)
    else:
        sys.path.insert(0, os.path.dirname(script))
        # スクリプトはファイル名のモジュールとして読み込む（ログの名前などに出る）。
        # __main__ にすると if __name__ == "__main__": の中まで動いてしまうので使えない
        if module_name is not None and module_name not in sys.modules:
            # 呼んだ側がファイルからドット付きの名前で読んだモジュール（プラグインローダーなど）。
            # そのクラスの値を受け渡しできるよう、呼んだ側と同じ名前で読む
            name = module_name
            _add_missing_parents(name)
        else:
            name = Path(script).stem
            if not name.isidentifier() or name in sys.modules:  # 読み込み済みの名前とかぶる
                name = "__tempd_target__"
        spec = importlib.util.spec_from_file_location(name, script)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)  # ← ここで @tempd が REGISTRY に登録される
    # 呼び出し側の __main__ で定義されたクラスの値を受け取れるよう、__main__ もこのスクリプトにする
    # （multiprocessing と同じやり方）
    sys.modules["__main__"] = module
    watcher.scan()
    # ログの設定。スクリプトが読み込み時に logging を設定していれば、そちらを優先する。
    # 全体は WARNING 以上（ライブラリの INFO は出さない）、tempd とスクリプト自身は INFO 以上
    if not logging.getLogger().handlers:
        logging.basicConfig(
            format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S"
        )
        for name in ("tempd", module.__name__):
            logging.getLogger(name).setLevel(logging.INFO)

    lock = threading.Lock()  # 関数の実行は（バッチ込みで）常に1つずつ
    last_used = [time.monotonic()]
    stopping = threading.Event()
    batchers: dict[str, _Batcher] = {}

    def shutdown(reason: str) -> None:
        log.info("exiting: %s", reason)
        if not WIN:
            with contextlib.suppress(OSError):
                os.unlink(address)
        os._exit(0)

    def go_stale(changed: list[str]) -> None:
        """Code was updated: answer every waiting call with Stale, then exit."""
        stopping.set()
        for b in batchers.values():
            b.fail_all(Stale())
        time.sleep(0.5)  # 各ハンドラが stale を送り終えるのを待つ
        shutdown(f"code updated: {changed}")

    def run_batch_locked(spec: Spec, batch: list[_Req]) -> None:
        with lock:
            if changed := watcher.changed():
                for r in batch:
                    r.fut.set_result(Stale())
                go_stale(changed)
            for r in batch:
                r.started()
            # まとめた呼び出しすべての経路に、自分を足したものを経路にする
            chain = [*(p for r in batch for p in r.chain), script]
            try:
                with on_route(chain):
                    outs = spec.run_batch([r.item for r in batch], batch[0].args, batch[0].kwargs)
                for r, o in zip(batch, outs, strict=True):
                    r.fut.set_result(Ok(o))
            except BaseException as e:
                res = Err(e, traceback.format_exc())
                for r in batch:
                    if not r.fut.done():
                        r.fut.set_result(res)
            finally:
                last_used[0] = time.monotonic()
                watcher.scan()

    for _name, _spec in REGISTRY.items():
        if _spec.batched:
            batchers[_name] = _Batcher(_spec, run_batch_locked)

    def run_here(spec: Spec, msg: Call, chain: tuple[str, ...]) -> Ok | Err:
        """Run the call in this thread, with chain as the route for calls it makes."""
        try:
            with on_route(chain):
                if msg.items is None:
                    return Ok(spec.local_call(*msg.args, **msg.kwargs))
                return Ok(spec.local_map(msg.items, *msg.args, **msg.kwargs))
        except BaseException as e:
            return Err(e, traceback.format_exc())

    def execute(msg: Call, started: Callable[[], None]) -> Ok | Err | Stale:
        """Run msg. started() is called just before the function starts running."""
        spec = REGISTRY[msg.name]
        args, kwargs = msg.args, msg.kwargs

        if script in msg.chain:
            # 自分が上流で結果待ち（A → B → A）。ロックやバッチを待つとデッドロックするので、
            # その場で実行する（同じプロセス内の再帰呼び出しと同じ）
            started()
            return run_here(spec, msg, msg.chain)

        if spec.batched:
            if msg.items is None:  # 1件: 第1引数がバッチ対象、残りはグループ分けのキー
                items, args = [args[0]], args[1:]
            else:
                items = msg.items
            args, kwargs = spec.normalize(args, kwargs)
            b = batchers[msg.name]
            futs = [b.submit(x, args, kwargs, msg.chain, started) for x in items]
            outs = []
            for f in futs:
                r = f.result()
                if not isinstance(r, Ok):
                    return r
                outs.append(r.value)
            return Ok(outs[0] if msg.items is None else outs)

        with lock:
            if changed := watcher.changed():
                # 呼んだ側の handle が go_stale する（ほかのスレッドも同じ変更を見て Stale を返す）
                return Stale(changed)
            started()
            try:
                return run_here(spec, msg, (*msg.chain, script))
            finally:
                last_used[0] = time.monotonic()
                watcher.scan()  # 関数内で遅延 import されたものを拾う

    def handle(conn: Connection) -> None:
        with conn:
            msg: Call | Literal["status", "stop"] = conn.recv()
            if msg == "status":
                conn.send(Ok({"script": script, "pid": os.getpid(), "functions": list(REGISTRY)}))
            elif msg == "stop":
                conn.send(Ok(script))
                shutdown("stop requested")
            else:
                if stopping.is_set():
                    conn.send(Stale())
                    return
                sent = threading.Lock()  # map が複数のバッチに分かれても Started は1回だけ

                def started() -> None:
                    if sent.acquire(blocking=False):
                        # 呼んだ側が切断済みでも実行はする（Ctrl+C で止めない、これまでどおり）
                        with contextlib.suppress(OSError, ValueError):
                            conn.send(Started())

                try:
                    result = execute(msg, started)
                except Exception as e:  # 未登録の関数名など
                    result = Err(e, traceback.format_exc())
                if isinstance(result, Stale) and result.changed:
                    conn.send(Stale())
                    go_stale(result.changed)
                    return
                result = _sendable(result)
                try:
                    conn.send(result)
                except Exception as e:  # 戻り値が pickle できない
                    conn.send(
                        Err(RuntimeError(f"cannot send the result: {e!r}"), traceback.format_exc())
                    )

    def safe_handle(conn: Connection) -> None:
        try:
            handle(conn)
        except (EOFError, ConnectionError):
            pass  # クライアントが途中で切断（Ctrl+C など）
        except Exception:
            log.exception("failed to handle a request")

    idle = _idle_seconds()
    until = f"exits after {idle:.0f}s without calls" if idle > 0 else "no idle timeout"
    log.info("started for %s (pid %d, %s)", os.path.basename(script), os.getpid(), until)

    def idle_watch() -> None:
        tick = min(5.0, idle / 4) if idle > 0 else 5.0
        while True:
            time.sleep(tick)
            if idle > 0 and time.monotonic() - last_used[0] > idle and lock.acquire(blocking=False):
                shutdown(f"idle {idle:.0f}s")

    threading.Thread(target=idle_watch, daemon=True).start()
    while True:
        try:
            conn = listener.accept()
        except (AuthenticationError, OSError, EOFError):
            continue
        threading.Thread(target=safe_handle, args=(conn,), daemon=True).start()
