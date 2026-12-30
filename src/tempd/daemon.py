"""The daemon: loads the functions, serves calls (batching them), and exits when idle."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import importlib.util
import logging
import os
import pickle
import queue
import sys
import threading
import time
import traceback
from collections.abc import AsyncGenerator, Callable, Coroutine, Generator, Mapping
from concurrent.futures import Future
from multiprocessing import AuthenticationError
from multiprocessing.connection import Connection, Listener
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from types import ModuleType
from typing import Literal, TextIO, TypeVar, cast

from tempd import decorator
from tempd.config import DIR, IDLE_DEFAULT, IDLE_ENV, WIN, authkey, paths
from tempd.decorator import REGISTRY, Spec, on_route
from tempd.messages import Call, Err, Item, Ok, Stale, Started

log = logging.getLogger(__name__)

T = TypeVar("T")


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


def _send_item(value: object, send: Callable[[Item], None], gone: Callable[[], bool]) -> None:
    if gone():
        raise ConnectionAbortedError("the client has stopped the call")
    try:
        send(Item(value))
    except ConnectionError:
        raise
    except Exception as e:
        raise RuntimeError(f"cannot send the yielded value: {e!r}") from e


def _send_items(
    gen: Generator[object, object, object],
    send: Callable[[Item], None],
    gone: Callable[[], bool],
) -> object:
    """Send each value of gen as it is yielded, and return gen's return value.

    If the client is gone, or the value cannot be pickled, gen is closed.
    """
    with contextlib.closing(gen):
        while True:
            try:
                value = next(gen)
            except StopIteration as e:
                return e.value
            _send_item(value, send, gone)


async def _asend_items(
    gen: AsyncGenerator[object, object],
    send: Callable[[Item], None],
    gone: Callable[[], bool],
    closing: threading.Event,
) -> None:
    """The same as _send_items, for an async generator. Sets closing before closing gen."""
    async with contextlib.aclosing(gen):
        async for value in gen:
            try:
                _send_item(value, send, gone)
            except BaseException:
                closing.set()
                raise


async def _watch(
    coro: Coroutine[object, object, object], gone: Callable[[], bool], closing: threading.Event
) -> asyncio.Task[object]:
    """Run coro and return its finished task.

    coro is cancelled once gone() is true (the client has stopped the call), unless it is already
    cleaning up (closing is set). Either way, this waits until it has finished.
    """
    task = asyncio.create_task(coro)
    while not task.done():
        await asyncio.wait({task}, timeout=0.1)
        if not task.done() and gone():
            if not closing.is_set():  # 後始末の途中でキャンセルすると、後始末が中断されてしまう
                task.cancel()
            await asyncio.wait({task})
    return task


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
    # 実行中の循環呼び出しの数。lock を取らずに動くので、idle で終了しないよう別に数える
    called_back = 0
    called_back_lock = threading.Lock()
    stopping = threading.Event()
    batchers: dict[str, _Batcher] = {}

    # 関数はメインスレッドで動かす（signal や Blender など、メインスレッドでしか動かないものがあり、
    # スクリプトの読み込みもメインスレッドなので、そこで作った sqlite3 の接続なども使える）。
    # メインスレッドは普段このループを回していて、async の関数はその上で動く。
    # 同期関数は、中で asyncio.run() を使えるよう、ループを一旦止めてから動かす。
    # ループを呼び出しごとに作り直さないのは、関数が使い回す非同期クライアントなどが、
    # 閉じたループに紐づいて使えなくなるため（循環呼び出しだけは別。run_here を参照）
    decorator.daemon_script = script
    loop = asyncio.new_event_loop()
    todo: list[Callable[[], None]] = []

    def on_main(f: Callable[[], T]) -> T:
        """Run f in the main thread, outside the event loop, and return its result.

        Hold lock while calling this.
        """
        fut: Future[T] = Future()

        def run() -> None:
            try:
                # コピーの中で動かし、関数が変えた ContextVar を次の呼び出しに残さない
                fut.set_result(contextvars.copy_context().run(f))
            except BaseException as e:
                fut.set_exception(e)

        def wake() -> None:
            todo.append(run)
            loop.stop()

        loop.call_soon_threadsafe(wake)
        return fut.result()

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
                    items, args, kwargs = [r.item for r in batch], batch[0].args, batch[0].kwargs
                    outs = on_main(lambda: spec.run_batch(items, args, kwargs))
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

    def run_here(
        spec: Spec,
        msg: Call,
        chain: tuple[str, ...],
        send: Callable[[Item], None],
        gone: Callable[[], bool],
        circular: bool = False,
    ) -> Ok | Err:
        """Run the call, with chain as the route for calls it makes.

        A normal function runs in this thread, an async one in loop unless circular.
        """

        def run_async(coro: Coroutine[object, object, object], closing: threading.Event) -> object:
            watch = _watch(coro, gone, closing)
            if circular:
                # 上流の async 関数が、同期呼び出しでループを止めたままこの結果を待つことがある。
                # 同じループでは永久に動けないので、別のループで動かす
                return asyncio.run(watch).result()
            return asyncio.run_coroutine_threadsafe(watch, loop).result().result()

        try:
            if (spec.streaming or spec.async_streaming or spec.coroutine) and gone():
                # 順番を待っている間に、呼んだ側がいなくなった
                raise ConnectionAbortedError("the client has stopped the call")
            with on_route(chain):
                if msg.items is None:
                    value = spec.local_call(*msg.args, **msg.kwargs)
                    if spec.streaming:
                        gen = cast("Generator[object, object, object]", value)
                        value = _send_items(gen, send, gone)
                    elif spec.async_streaming:
                        agen = cast("AsyncGenerator[object, object]", value)
                        closing = threading.Event()
                        value = run_async(_asend_items(agen, send, gone, closing), closing)
                    elif spec.coroutine:
                        coro = cast("Coroutine[object, object, object]", value)
                        value = run_async(coro, threading.Event())
                    return Ok(value)
                return Ok(spec.local_map(msg.items, *msg.args, **msg.kwargs))
        except BaseException as e:
            return Err(e, traceback.format_exc())

    def execute(
        msg: Call,
        started: Callable[[], None],
        send: Callable[[Item], None],
        gone: Callable[[], bool],
    ) -> Ok | Err | Stale:
        """Run msg. started() is called just before the function starts running.

        send() is called with each value of a generator function. An async function is
        cancelled once gone() is true.
        """
        nonlocal called_back
        spec = REGISTRY[msg.name]
        args, kwargs = msg.args, msg.kwargs

        if script in msg.chain:
            # 自分が上流で結果待ち（A → B → A）。ロックやバッチを待つとデッドロックするので、
            # その場で実行する（同じプロセス内の再帰呼び出しと同じ）
            with called_back_lock:
                called_back += 1
            try:
                started()
                return run_here(spec, msg, msg.chain, send, gone, circular=True)
            finally:
                last_used[0] = time.monotonic()
                with called_back_lock:
                    called_back -= 1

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
                chain = (*msg.chain, script)
                if spec.coroutine or spec.async_streaming:
                    return run_here(spec, msg, chain, send, gone)  # 本体は loop で動く
                return on_main(lambda: run_here(spec, msg, chain, send, gone))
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

                def gone() -> bool:
                    # 呼んだ側は Call のあと何も送らないので、読めるものがあれば切断
                    try:
                        return conn.poll()
                    except OSError:
                        return True

                def send(item: Item) -> None:
                    # conn.send() は、切断されていると Python 3.13 で BufferError の表示を残すので、
                    # 先に bytes にしてから送る
                    conn.send_bytes(bytes(ForkingPickler.dumps(item)))

                try:
                    result = execute(msg, started, send, gone)
                except Exception as e:  # 未登録の関数名など
                    result = Err(e, traceback.format_exc())
                if isinstance(result, Stale) and result.changed:
                    conn.send(Stale())
                    go_stale(result.changed)
                    return
                if gone():  # 結果を受け取る相手がいない
                    if isinstance(result, Err) and not isinstance(
                        result.exc, (ConnectionError, asyncio.CancelledError)
                    ):
                        log.warning(
                            "%s failed after its caller left:\n%s", msg.name, result.traceback
                        )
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

    def exit_if_idle() -> None:
        # メインスレッドのループで動くので、同期関数や、ループを止めているタスクの途中では終了しない
        if lock.acquire(blocking=False):
            with called_back_lock:  # 判定してから終了するまでに、循環呼び出しを始めさせない
                if not called_back and time.monotonic() - last_used[0] > idle:
                    shutdown(f"idle {idle:.0f}s")
            lock.release()
        loop.call_later(min(5.0, idle / 4), exit_if_idle)

    def accept() -> None:
        while True:
            try:
                conn = listener.accept()
            except (AuthenticationError, OSError, EOFError):
                continue
            try:
                threading.Thread(target=safe_handle, args=(conn,), daemon=True).start()
            except RuntimeError as e:
                # スレッドを作れない。受け付けられないまま残らないよう終了する
                shutdown(str(e))

    if idle > 0:
        loop.call_soon(exit_if_idle)
    threading.Thread(target=accept, daemon=True).start()
    while True:
        try:
            loop.run_forever()
        except (SystemExit, KeyboardInterrupt):
            # 関数の中の sys.exit() はループごと止めてしまうので、動かし直す
            # （例外そのものは、呼んだ側にも返る）
            log.warning("restarting the event loop after sys.exit() in an async function")
        while todo:
            todo.pop()()  # 変数に入れると、引数や戻り値が次の呼び出しまで解放されない
