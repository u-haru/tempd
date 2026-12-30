"""The @tempd decorator and the client side that calls the daemon."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import inspect
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import AsyncGenerator, Callable, Generator, Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client
from pathlib import Path
from typing import Concatenate, Generic, Literal, ParamSpec, Protocol, TypeVar, cast, overload

from tempd.config import DIR, DISABLED, SERVING, START_TIMEOUT, WIN, authkey, ident, paths
from tempd.messages import Call, Err, Item, Ok, Stale, Started

P = ParamSpec("P")
R = TypeVar("R")
T = TypeVar("T")
A = TypeVar("A")  # Tempd.map 用: 元の関数の第1引数
A_contra = TypeVar("A_contra", contravariant=True)
R_co = TypeVar("R_co", covariant=True)
Q = ParamSpec("Q")  # Tempd.map 用: 第1引数より後ろ

REGISTRY: dict[str, Spec] = {}  # 関数名 → Spec

# デーモンの中で今動いている呼び出しが経由してきたデーモン（スクリプトのパス → 呼び出しの数）。
# プロセス全体で1つ持つので、関数の中で作ったスレッドから呼んでも経路が途切れない
_route: collections.Counter[str] = collections.Counter()
_route_lock = threading.Lock()


@contextlib.contextmanager
def on_route(chain: Iterable[str]) -> Generator[None]:
    """Count chain as the route while the block runs; calls made meanwhile carry it."""
    paths = set(chain)
    with _route_lock:
        _route.update(paths)
    try:
        yield
    finally:
        with _route_lock:
            _route.subtract(paths)
            for p in paths:
                if _route[p] <= 0:
                    del _route[p]


# このプロセスがデーモンなら、そのスクリプトのパス（daemon.serve が入れる）
daemon_script: str | None = None


def route(blocking: bool = False) -> tuple[str, ...]:
    """The daemons a call made now goes through. blocking: this thread waits for the result."""
    with _route_lock:
        paths = set(_route)
    if blocking and daemon_script and threading.current_thread() is threading.main_thread():
        # 呼び出しが終わったあとに残ったタスクからでも、待つ間はデーモンのメインスレッドが止まる。
        # そこから呼び返されたときに順番待ちにならないよう、自分も経路に入れる
        paths.add(daemon_script)
    return tuple(paths)


def _spawn(
    script: str,
    tag: str,
    address: str,
    out: str | os.PathLike[str] | None,
    module: str | None = None,
) -> subprocess.Popen[bytes]:
    """Start the daemon. Its output goes to the file out, or to the terminal if out is None.

    module: the script's module name when it is in a package (see _package_module).
    """
    # sys.path の相対パス（"" も）は呼んだ側のカレントディレクトリから見たもの。
    # デーモンは別のディレクトリで動くので、絶対パスにして渡す
    path = [os.path.abspath(p) for p in sys.path]
    code = (
        f"import sys; sys.path[:] = {path!r}; "
        f"from tempd.daemon import serve; serve({script!r}, {tag!r}, {address!r}, {module!r})"
    )
    env = dict(os.environ, TEMPD_SERVING=script)
    flags = 0
    if WIN:  # コンソールを出さず、親とは別のプロセスグループで動かす
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
            subprocess, "CREATE_NO_WINDOW", 0
        )
    with open(out, "ab") if out is not None else contextlib.nullcontext() as f:
        return subprocess.Popen(
            [sys.executable, "-c", code],
            stdin=subprocess.DEVNULL,
            stdout=f if f is not None else sys.stderr.fileno(),  # 既定は端末
            stderr=subprocess.STDOUT,
            cwd=os.path.dirname(script),
            env=env,
            close_fds=True,
            creationflags=flags,
            start_new_session=not WIN,  # 親(uv run)が終わっても生き残る
        )


def _stderr_is_terminal() -> bool:
    try:
        return sys.stderr.isatty()
    except (AttributeError, ValueError):
        return False


def request(
    script: str,
    msg: Call | Literal["status", "stop"],
    *,
    autostart: bool = True,
    log: str | os.PathLike[str] | None = None,
    module: str | None = None,
    on_item: Callable[[Item], None] | None = None,
    cancelled: threading.Event | None = None,
) -> Ok | Err | None:
    """Send msg to the daemon and return its reply.

    Returns None if the daemon is not running and autostart is False, or if cancelled was set.
    log: where a daemon started by this call writes its output. None means the terminal.
    module: passed to a daemon started by this call (see _spawn).
    on_item: called with each value of a generator function, before the reply is returned.
    cancelled: setting it from another thread stops an async function or a generator.
    """
    tag, address = ident(script)
    key = authkey(tag)
    out = log
    if out is None and not _stderr_is_terminal():
        # パイプやファイルにつながっているときは既定のログファイルへ
        # （デーモンがパイプを掴んだままだと、読む側が終わらなくなる）
        out = paths(tag)[1]
    spawned_at: float | None = None
    proc: subprocess.Popen[bytes] | None = None
    drops = 0
    while cancelled is None or not cancelled.is_set():
        try:
            conn = Client(address, authkey=key)
        except (FileNotFoundError, ConnectionRefusedError):
            # FileNotFound: ソケット/パイプが無い  ConnectionRefused: 前のデーモンの残骸
            if not autostart:
                return None
            if proc is None:
                proc = _spawn(script, tag, address, out, module)
                spawned_at = spawned_at or time.monotonic()
            elif proc.poll() == 0:
                # ロックが取れずに身を引いた: 前のデーモンがまだ終了処理中（GPU メモリの解放など）。
                # 終わるまで起動し直す
                proc = None
            elif proc.poll() is not None:
                if out is None:
                    raise RuntimeError(
                        "tempd daemon failed to start (see the output above)"
                    ) from None
                tail = Path(out).read_text(encoding="utf-8", errors="replace")[-3000:]
                raise RuntimeError(f"tempd daemon failed to start ({out}):\n{tail}") from None
            if spawned_at is not None and time.monotonic() - spawned_at > START_TIMEOUT:
                raise TimeoutError(
                    f"tempd daemon did not start within {START_TIMEOUT:.0f}s"
                ) from None
            time.sleep(0.1)
            continue
        except AuthenticationError:
            raise RuntimeError(
                f"authentication failed for {address} (delete the .key files in {DIR} and retry)"
            ) from None
        except (EOFError, ConnectionError):
            # 接続して待っている間にデーモンが落ちた（スクリプトの import 中など）。
            # 次は接続を拒否されるので、上で起動に失敗したかを調べてログを出す
            drops += 1
            if drops > 3:
                raise RuntimeError("tempd daemon exited while handling the request") from None
            time.sleep(0.1)
            continue
        started = False
        try:
            with conn:
                conn.send(msg)
                while True:
                    # 中断されていないか、時々確かめながら待つ
                    while cancelled is not None:
                        ready = conn.poll(0.1)
                        if cancelled.is_set():
                            return None  # 切断すれば、デーモン側も止まる
                        if ready:
                            break
                    reply: Started | Item | Ok | Err | Stale = conn.recv()
                    if isinstance(reply, Started):
                        started = True
                    elif isinstance(reply, Item):
                        if on_item is not None:
                            on_item(reply)
                    else:
                        break
        except (EOFError, ConnectionError):
            if started:
                # 実行中に落ちた（segfault、OOM killer、tempd stop など）。
                # 送り直すと同じ処理を最初からやり直すことになるので、ここで諦める
                where = "see the output above" if out is None else f"see {out}"
                raise RuntimeError(
                    f"tempd daemon exited while running the call ({where})"
                ) from None
            # 実行前に切れた（デーモンが入れ替わり中 or 終了処理中）。無限リトライはしない
            drops += 1
            if drops > 3:
                raise RuntimeError("tempd daemon exited while handling the request") from None
            proc = spawned_at = None
            time.sleep(0.3)
            continue
        if isinstance(reply, Stale):  # コードが更新された → 古いデーモンは終了していく
            proc = spawned_at = None
            time.sleep(0.3)
            continue
        return reply
    return None


def _call(script: str, msg: Call, log: str | os.PathLike[str] | None, module: str | None) -> object:
    return _value(request(script, msg, log=log, module=module))


def _receive(
    script: str,
    msg: Call,
    log: str | os.PathLike[str] | None,
    module: str | None,
    put: Callable[[Item | Ok | Err | BaseException | None], None],
) -> threading.Event:
    """Send msg from a new thread and put() each yielded value, then the reply or an exception.

    The thread reads ahead of the caller. The daemon runs one call at a time, so a slow
    caller would otherwise block every other call until it has read the last value.

    Setting the returned event stops the function at its next yield.
    """
    cancelled = threading.Event()

    def run() -> None:
        try:
            put(request(script, msg, log=log, module=module, on_item=put, cancelled=cancelled))
        except BaseException as e:  # 呼んだ側で投げ直す
            put(e)

    threading.Thread(target=run, name="tempd-stream", daemon=True).start()
    return cancelled


def _stream(
    script: str,
    name: str,
    args: tuple[object, ...],
    kwargs: Mapping[str, object],
    log: str | os.PathLike[str] | None,
    module: str | None,
) -> Generator[object, object, object]:
    """Call a generator function in the daemon and yield its values as they arrive."""
    msg = Call(name, args, kwargs, chain=route(blocking=True))
    received: queue.SimpleQueue[Item | Ok | Err | BaseException | None] = queue.SimpleQueue()
    cancelled = _receive(script, msg, log, module, received.put)

    def get() -> Item | Ok | Err | BaseException | None:
        while True:
            # Windows では、時間制限なしの get() は Ctrl+C で中断できない
            with contextlib.suppress(queue.Empty):
                return received.get(timeout=0.2)

    try:
        while isinstance(got := get(), Item):
            try:
                sent = yield got.value
            except Exception as e:
                raise TypeError(f"{name}: throw() does not work through the tempd daemon") from e
            if sent is not None:
                raise TypeError(f"{name}: send() does not work through the tempd daemon")
    finally:
        cancelled.set()  # break などで途中でやめたとき、デーモン側も止める
    if isinstance(got, BaseException):
        raise got
    return _value(got)


async def _astream(
    script: str,
    name: str,
    args: tuple[object, ...],
    kwargs: Mapping[str, object],
    log: str | os.PathLike[str] | None,
    module: str | None,
) -> AsyncGenerator[object, object]:
    """Call an async generator function in the daemon and yield its values as they arrive."""
    msg = Call(name, args, kwargs, chain=route())
    loop = asyncio.get_running_loop()
    received: asyncio.Queue[Item | Ok | Err | BaseException | None] = asyncio.Queue()

    def put(got: Item | Ok | Err | BaseException | None) -> None:
        try:
            loop.call_soon_threadsafe(received.put_nowait, got)
        except RuntimeError:  # 読み終わる前にイベントループが閉じられた
            cancelled.set()

    cancelled = _receive(script, msg, log, module, put)
    try:
        while isinstance(got := await received.get(), Item):
            try:
                sent = yield got.value
            except Exception as e:
                raise TypeError(f"{name}: athrow() does not work through the tempd daemon") from e
            if sent is not None:
                raise TypeError(f"{name}: asend() does not work through the tempd daemon")
    finally:
        cancelled.set()
    if isinstance(got, BaseException):
        raise got
    _value(got)


def _value(reply: Ok | Err | None) -> object:
    if isinstance(reply, Ok):
        return reply.value
    if reply is None:  # autostart=True なので来ないはず
        raise RuntimeError("cannot connect to the tempd daemon")
    raise reply.exc from RemoteTraceback(reply.traceback)


class RemoteTraceback(Exception):
    """The traceback from the daemon, attached as the cause of the re-raised exception."""

    def __str__(self) -> str:
        return f'\n"""\n{self.args[0]}"""'


class Spec:
    """A registered function and its batch settings."""

    def __init__(
        self,
        fn: Callable[..., object],
        batch_size: int | None,
        max_wait: float,
        idle: float | None = None,
    ):
        self.fn, self.batch_size, self.max_wait = fn, batch_size, max_wait
        self.idle = idle
        self.name: str = getattr(fn, "__qualname__", repr(fn))
        # バッチの関数は yield で書かれていても、結果をリストにまとめて返す
        self.streaming = batch_size is None and inspect.isgeneratorfunction(fn)
        self.async_streaming = inspect.isasyncgenfunction(fn)
        self.coroutine = inspect.iscoroutinefunction(fn)

    def normalize(
        self, args: tuple[object, ...], kwargs: Mapping[str, object]
    ) -> tuple[tuple[object, ...], Mapping[str, object]]:
        """Fill in default arguments, so f(x) and f(x, opt=<default>) land in the same batch."""
        try:
            b = inspect.signature(self.fn).bind(None, *args, **kwargs)
        except TypeError:
            return args, kwargs  # 引数が合わない → そのまま実行させてエラーを返す
        b.apply_defaults()
        return b.args[1:], b.kwargs

    @property
    def batched(self) -> bool:
        return self.batch_size is not None

    def run_batch(
        self, items: list[object], args: tuple[object, ...], kwargs: Mapping[str, object]
    ) -> list[object]:
        res = self.fn(items, *args, **kwargs)
        if not isinstance(res, Iterable):
            raise TypeError(f"{self.name} must return a list (got {type(res).__name__})")
        out = list(res)
        if len(out) != len(items):
            raise ValueError(
                f"{self.name} returned {len(out)} results for {len(items)} inputs "
                "(it must return one result per input)"
            )
        return out

    # デーモンを使わないとき（TEMPD_DISABLE / デーモン内部からの呼び出し）用
    def local_call(self, *args: object, **kwargs: object) -> object:
        if not self.batched:
            return self.fn(*args, **kwargs)
        item, *rest = args
        return self.run_batch([item], tuple(rest), kwargs)[0]

    def local_map(self, items: Iterable[object], *args: object, **kwargs: object) -> list[object]:
        if not self.batched:
            return [self.fn(x, *args, **kwargs) for x in items]
        return self.run_batch(list(items), args, kwargs)


_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()


def _pool() -> ThreadPoolExecutor:
    """Shared thread pool for submit. TEMPD_INFLIGHT caps the calls in flight at once."""
    global _executor
    with _executor_lock:
        if _executor is None:
            n = int(os.environ.get("TEMPD_INFLIGHT", "64"))
            _executor = ThreadPoolExecutor(n, thread_name_prefix="tempd")
        return _executor


def _source(fn: Callable[..., object]) -> str:
    """The file that defines fn, looking through decorators such as functools.wraps."""
    # 別ファイルのデコレータ（torch.inference_mode など）で包まれていると、
    # 包んだ関数のファイルが返ってしまうので、元の関数までたどる
    return os.path.abspath(inspect.getfile(inspect.unwrap(fn)))


def _package_module(fn: Callable[..., object]) -> str | None:
    """fn's module name if the module is in a package, else None.

    The daemon imports such a module by name, so that relative imports in it work.
    Top-level scripts are loaded from their file, as before.
    """
    name = getattr(inspect.unwrap(fn), "__module__", None)
    if name == "__main__":  # python -m pkg.mod で実行された
        spec = getattr(sys.modules.get("__main__"), "__spec__", None)
        name = getattr(spec, "name", None)
    return name if name and "." in name else None


def _alias_main(script: str) -> None:
    """Make the script's module names point at __main__ in this process.

    The daemon loads the script under its file name (or __tempd_target__), so values of
    classes defined in the script come back as e.g. myscript.Point. With the alias they
    resolve to __main__.Point instead of importing the script a second time.
    """
    main = sys.modules["__main__"]
    names = [Path(script).stem, "__tempd_target__"]
    # python -m pkg.mod で実行されたときは、デーモンは pkg.mod という名前で読み込む
    spec_name = getattr(getattr(main, "__spec__", None), "name", None)
    if spec_name:
        names.append(spec_name)
    for name in names:
        if all(part.isidentifier() for part in name.split(".")):
            sys.modules.setdefault(name, main)


class _Handle:
    """Common part of a decorated function: calls go through the daemon or run directly."""

    def __init__(self, spec: Spec, script: str | None, log: str | os.PathLike[str] | None) -> None:
        # 元の関数の名前・docstring を引き継ぐ（help() や IDE で見えるように）
        for attr in ("__module__", "__name__", "__qualname__", "__doc__"):
            with contextlib.suppress(AttributeError):
                setattr(self, attr, getattr(spec.fn, attr))
        self.__wrapped__ = spec.fn
        self._spec = spec
        self._name = spec.name
        self._log = log
        self._script = script  # None ならデーモンを通さず、この場で実行する
        self._module = _package_module(spec.fn) if script is not None else None
        if self._script is not None and spec.fn.__module__ == "__main__":
            _alias_main(self._script)

    def _invoke(self, args: tuple[object, ...], kwargs: Mapping[str, object]) -> object:
        if self._script is None:
            return self._spec.local_call(*args, **kwargs)
        if self._spec.batched and not args:
            raise TypeError(f"{self._name}: pass the batch item as the first positional argument")
        if self._spec.streaming:
            return _stream(self._script, self._name, args, kwargs, self._log, self._module)
        if self._spec.async_streaming:
            return _astream(self._script, self._name, args, kwargs, self._log, self._module)
        if self._spec.coroutine:
            return self._await_call(self._script, args, kwargs)
        msg = Call(self._name, args, kwargs, chain=route(blocking=True))
        return _call(self._script, msg, self._log, self._module)

    async def _await_call(
        self, script: str, args: tuple[object, ...], kwargs: Mapping[str, object]
    ) -> object:
        cancelled = threading.Event()
        msg = Call(self._name, args, kwargs, chain=route())
        future = _pool().submit(
            request, script, msg, log=self._log, module=self._module, cancelled=cancelled
        )
        try:
            return _value(await asyncio.wrap_future(future))
        finally:
            cancelled.set()  # キャンセルされたとき、デーモン側も止める

    def _invoke_map(
        self, items: Iterable[object], args: tuple[object, ...], kwargs: Mapping[str, object]
    ) -> object:
        self._require_plain("map")
        if self._script is None:
            return self._spec.local_map(items, *args, **kwargs)
        msg = Call(self._name, args, kwargs, items=list(items), chain=route(blocking=True))
        return _call(self._script, msg, self._log, self._module)

    def _submit(self, args: tuple[object, ...], kwargs: Mapping[str, object]) -> Future[object]:
        self._require_plain("submit and acall")
        return _pool().submit(self._invoke, args, kwargs)

    def _require_plain(self, method: str) -> None:
        if self._spec.streaming or self._spec.async_streaming:
            raise TypeError(f"{self._name} is a generator function, which {method} cannot run")
        if self._spec.coroutine:
            raise TypeError(
                f"{self._name} is an async function, which {method} cannot run (await it instead)"
            )

    def _stop(self) -> bool:
        return request(_source(self._spec.fn), "stop", autostart=False) is not None

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self._name}>"


class _FirstArg(Protocol[A_contra, Q, R_co]):
    """A function whose first argument is A. Lets Tempd.map read that argument's type."""

    def __call__(self, first: A_contra, /, *args: Q.args, **kwargs: Q.kwargs) -> R_co: ...

    def _invoke_map(
        self, items: Iterable[object], args: tuple[object, ...], kwargs: Mapping[str, object]
    ) -> object: ...


class Tempd(_Handle, Generic[P, R]):
    """A function decorated with `@tempd`.

    Call it with the same arguments as the original. The call goes to the daemon of its
    script, which is started if it is not running, and the result comes back. An exception
    raised in the daemon is raised again here, with the daemon's traceback as its cause.

    Generators are read with `for`, `async def` functions are awaited, and async generators
    are read with `async for`, as without the decorator. Leaving a loop early stops the
    function at its next `yield`. If you keep the generator in a variable, close it yourself,
    for example with `contextlib.closing` or `contextlib.aclosing`; until then it can keep
    other calls waiting. Cancelling an `async def` call or leaving an async generator early
    also cancels what the function is awaiting, even in a `finally` block. Use
    `asyncio.shield` for cleanup that must finish.

    Async calls run one at a time too: `asyncio.gather` does not make them overlap.

    The function runs in the daemon's main thread, which also imported the script. Tasks that an
    async function leaves running continue between calls, but pause while a normal function
    runs, so a normal function that waits for one waits forever. In such a task, call functions
    of other scripts with `await` (`acall` for normal functions): a call that blocks the main
    thread can wait forever if the other script is calling back at the same time.

    If scripts call each other in a cycle (A calls B, which calls A), calls back into A do not
    wait their turn, and run in another thread. If B's function is a generator, they can run at
    the same time as the loop reading it, or as an unrelated function of A once that loop was
    left early. Async functions called back this way run in an event loop of their own, so they
    cannot use clients, locks or other objects tied to the usual one.

    The daemon does not wait for values to be read. While an endless generator is being read,
    unread values pile up in memory, and calling a function of the same script waits forever.

    `send` and `throw` raise a `TypeError`. `map`, `submit` and `acall` do too, for generators
    and async functions.

    With `TEMPD_DISABLE=1`, or when called inside its own daemon, it runs the function in
    this process instead.
    """

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return cast(R, self._invoke(args, kwargs))

    def map(
        self: _FirstArg[A, Q, R], items: Iterable[A], /, *args: Q.args, **kwargs: Q.kwargs
    ) -> list[R]:
        """Call once per item, passed as the first argument, in one round trip.

        The daemon runs the calls one after another. Results keep the input order.
        """
        return cast("list[R]", self._invoke_map(items, args, kwargs))

    def submit(self, *args: P.args, **kwargs: P.kwargs) -> Future[R]:
        """Start the call without waiting for it and return a `Future`.

        Calls run in a shared thread pool; `TEMPD_INFLIGHT` (default 64) caps how many are
        in flight at once.
        """
        return cast("Future[R]", self._submit(args, kwargs))

    async def acall(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Await the call from asyncio. It runs in the same thread pool as `submit`."""
        return cast(R, await asyncio.wrap_future(self._submit(args, kwargs)))

    def local(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Call the function in this process, without the daemon."""
        return cast(R, self._spec.local_call(*args, **kwargs))

    def stop(self) -> bool:
        """Stop the daemon of this function's script. Does not start one.

        The daemon serves every `@tempd` function in the script, so they all stop.

        Returns:
            False if the daemon was not running.
        """
        return self._stop()


class Batched(_Handle, Generic[T, P, R]):
    """A function decorated with `@tempd(batch_size=...)`.

    The original takes and returns a list, `(items: list[T], *rest) -> list[R]`; this one is
    called with a single item, `(item: T, *rest) -> R`. The daemon collects calls that arrive
    close together and runs them as one batch. Otherwise it behaves like `Tempd`.

    A batch closes when it has `batch_size` items, or `max_wait` seconds after its first item
    arrived; items that are already waiting by then still join it, up to `batch_size`. Only
    calls with the same `*rest` arguments share a batch.

    Calls made one after another, each waiting for the previous result, run as batches of
    one. To fill batches from one program, send the items together:

    ```python
    labels = classify.map(texts)  # one round trip
    labels = [f.result() for f in [classify.submit(t) for t in texts]]
    labels = await asyncio.gather(*(classify.acall(t) for t in texts))
    ```

    Calls from several processes at the same time are batched together too.
    """

    def __call__(self, item: T, /, *args: P.args, **kwargs: P.kwargs) -> R:
        return cast(R, self._invoke((item, *args), kwargs))

    def map(self, items: Iterable[T], /, *args: P.args, **kwargs: P.kwargs) -> list[R]:
        """Send many items in one round trip. Results keep the input order.

        The daemon splits them into batches of up to `batch_size`.
        """
        return cast("list[R]", self._invoke_map(items, args, kwargs))

    def submit(self, item: T, /, *args: P.args, **kwargs: P.kwargs) -> Future[R]:
        """Start the call without waiting for it and return a `Future`.

        Submitting in a loop and then collecting the results fills batches, because the calls
        reach the daemon together.
        """
        return cast("Future[R]", self._submit((item, *args), kwargs))

    async def acall(self, item: T, /, *args: P.args, **kwargs: P.kwargs) -> R:
        """Await the call from asyncio.

        Calls awaited together, for example with `asyncio.gather`, are batched together;
        awaiting them one by one is not.
        """
        return cast(R, await asyncio.wrap_future(self._submit((item, *args), kwargs)))

    def local(self, item: T, /, *args: P.args, **kwargs: P.kwargs) -> R:
        """Call the function in this process with this one item, without the daemon."""
        return cast(R, self._spec.local_call(item, *args, **kwargs))

    def stop(self) -> bool:
        """Stop the daemon of this function's script. Does not start one.

        The daemon serves every `@tempd` function in the script, so they all stop.

        Returns:
            False if the daemon was not running.
        """
        return self._stop()


@overload
def tempd(fn: Callable[P, R], /) -> Tempd[P, R]: ...
@overload
def tempd(
    *,
    batch_size: None = None,
    max_wait: float = 0.2,
    idle: float | None = None,
    log: str | os.PathLike[str] | None = None,
) -> Callable[[Callable[P, R]], Tempd[P, R]]: ...
@overload
def tempd(
    *,
    batch_size: int,
    max_wait: float = 0.2,
    idle: float | None = None,
    log: str | os.PathLike[str] | None = None,
) -> Callable[[Callable[Concatenate[list[T], P], Iterable[R]]], Batched[T, P, R]]: ...


def tempd(
    fn: Callable[..., object] | None = None,
    /,
    *,
    batch_size: int | None = None,
    max_wait: float = 0.2,
    idle: float | None = None,
    log: str | os.PathLike[str] | None = None,
) -> object:  # 型は上の overload
    """Run the decorated function in a daemon that stays alive between runs.

    Use it as `@tempd`, or with options as `@tempd(idle=300)`. The function must be defined
    at module level.

    Without `batch_size` you get a `Tempd`, called with the same arguments as the original.
    With it you get a `Batched`: write the function to take a list as its first argument and
    return a list of the same length, and callers pass one item at a time.

    Args:
        fn: The function, when used as `@tempd` without parentheses.
        batch_size: Enables batch mode, with up to this many items per batch.
        max_wait: In batch mode, seconds a batch waits for more calls after its first one
            arrives.
        idle: Seconds without calls before the daemon exits (0 = never, default 900).
            `TEMPD_IDLE` overrides it. If a script has several values, the longest is used.
        log: Where the daemon's output goes (model loading, `print` in the function, ...).
            Default is the terminal, or a log file under `TEMPD_DIR` when stderr is not a
            terminal. Pass a file path to write there, or `os.devnull` to hide it.

    Raises:
        TypeError: The function is a method or a nested function, or is async with `batch_size`.
    """

    def deco(f: Callable[..., object]) -> _Handle:
        name = getattr(f, "__qualname__", repr(f))
        if batch_size is not None and (
            inspect.iscoroutinefunction(f) or inspect.isasyncgenfunction(f)
        ):
            raise TypeError(f"@tempd(batch_size=...) does not support async functions: {name}")
        if name != getattr(f, "__name__", None):
            raise TypeError(
                f"@tempd only supports module-level functions, not methods or nested ones: {name}"
            )
        spec = Spec(f, batch_size, max_wait, idle)
        script = _source(f)
        # この場で実行するのは、このデーモンが担当するスクリプトの関数と、TEMPD_DISABLE のとき。
        # 別ファイルの @tempd 関数は、デーモンの中から呼ばれてもそのファイルのデーモンに頼む
        if DISABLED or script == SERVING:
            REGISTRY[spec.name] = spec
            return Batched(spec, None, log) if spec.batched else Tempd(spec, None, log)
        return Batched(spec, script, log) if spec.batched else Tempd(spec, script, log)

    return deco(fn) if fn is not None else deco


def stop(fn: _Handle) -> bool:
    """Stop the daemon of `fn`'s script, the same as `fn.stop()`. Does not start one.

    Args:
        fn: A function decorated with `@tempd`.

    Returns:
        False if the daemon was not running.
    """
    return fn._stop()
