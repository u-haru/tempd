"""End-to-end tests: each test writes small scripts and runs them as separate processes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator
from pathlib import Path

import pytest


class Env:
    """Scripts in a temporary folder, run with their own TEMPD_DIR."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.env = dict(os.environ, TEMPD_DIR=str(root / "d"))
        self.env.pop("TEMPD_DISABLE", None)

    def script(self, name: str, code: str) -> Path:
        path = self.root / name
        path.write_text(textwrap.dedent(code), encoding="utf-8")
        return path

    def run(self, path: Path, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(path), *args],
            env={**self.env, **env},
            capture_output=True,
            text=True,
            timeout=60,
        )

    def out(self, path: Path, *args: str, **env: str) -> str:
        r = self.run(path, *args, **env)
        assert r.returncode == 0, r.stderr
        return r.stdout

    def cli(self, *args: str) -> str:
        code = f"from tempd.cli import main; main({list(args)!r})"
        r = subprocess.run(
            [sys.executable, "-c", code], env=self.env, capture_output=True, text=True, timeout=60
        )
        assert r.returncode == 0, r.stderr
        return r.stdout


@pytest.fixture
def env(tmp_path: Path) -> Iterator[Env]:
    e = Env(tmp_path)
    yield e
    e.cli("stop", "--all")


PID = """
    import json, os, sys
    from tempd import tempd

    @tempd
    def pid(x: int) -> list[int]:
        return [os.getpid(), x * 2]

    if __name__ == "__main__":
        print(json.dumps([os.getpid(), *pid(int(sys.argv[1]))]))
"""


def test_runs_in_a_daemon_that_stays_alive(env: Env) -> None:
    s = env.script("pid.py", PID)
    me1, daemon1, out1 = json.loads(env.out(s, "1"))
    me2, daemon2, out2 = json.loads(env.out(s, "2"))
    assert (out1, out2) == (2, 4)
    assert daemon1 == daemon2  # 2回目は同じデーモン
    assert daemon1 not in (me1, me2)


def test_restarts_when_the_script_changes(env: Env) -> None:
    s = env.script("pid.py", PID)
    _, before, _ = json.loads(env.out(s, "1"))
    s.write_text(s.read_text() + "\n# changed\n")
    _, after, out = json.loads(env.out(s, "1"))
    assert after != before
    assert out == 2


def test_disable_runs_in_process(env: Env) -> None:
    s = env.script("pid.py", PID)
    me, daemon, _ = json.loads(env.out(s, "1", TEMPD_DISABLE="1"))
    assert me == daemon


def test_exception_is_raised_with_the_daemon_traceback(env: Env) -> None:
    s = env.script(
        "boom.py",
        """
        from tempd import tempd

        @tempd
        def boom(x: int) -> int:
            return 1 // x

        if __name__ == "__main__":
            boom(0)
        """,
    )
    r = env.run(s)
    assert r.returncode == 1
    assert "ZeroDivisionError" in r.stderr
    assert "RemoteTraceback" in r.stderr
    assert "return 1 // x" in r.stderr  # デーモン側の行


def test_batch(env: Env) -> None:
    s = env.script(
        "batch.py",
        """
        import json
        from tempd import tempd

        @tempd(batch_size=4)
        def double(xs: list[int], add: int = 0) -> list[int]:
            return [x * 2 + add for x in xs]

        @tempd(batch_size=4)
        def sizes(xs: list[int]) -> list[int]:
            return [len(xs)] * len(xs)

        if __name__ == "__main__":
            print(json.dumps({
                "one": double(3),
                "map": double.map(range(6), add=1),
                "submit": [f.result() for f in [double.submit(i) for i in range(3)]],
                "sizes": sizes.map(range(10)),
            }))
        """,
    )
    assert json.loads(env.out(s)) == {
        "one": 6,
        "map": [1, 3, 5, 7, 9, 11],
        "submit": [0, 2, 4],
        "sizes": [4, 4, 4, 4, 4, 4, 4, 4, 2, 2],  # batch_size 件ずつまとまる
    }


def test_batch_function_must_return_a_list_of_the_same_length(env: Env) -> None:
    s = env.script(
        "bad.py",
        """
        from tempd import tempd

        @tempd(batch_size=4)
        def bad(xs: list[int]) -> list[int]:
            return [1, 2, 3]

        if __name__ == "__main__":
            bad.map([1, 2])
        """,
    )
    r = env.run(s)
    assert "returned 3 results for 2 inputs" in r.stderr


def test_classes_from_main_round_trip(env: Env) -> None:
    s = env.script(
        "classes.py",
        """
        from dataclasses import dataclass
        from tempd import tempd

        @dataclass
        class Point:
            x: int
            y: int

        @tempd
        def shift(p: Point, dx: int) -> Point:
            return Point(p.x + dx, p.y)

        if __name__ == "__main__":
            q = shift(Point(1, 2), 10)
            print(q == Point(11, 2), isinstance(q, Point))
        """,
    )
    r = env.run(s)
    assert r.stdout.split() == ["True", "True"], r.stderr


def test_function_from_another_file_runs_in_its_own_daemon(env: Env) -> None:
    env.script(
        "helper.py",
        """
        import os
        from tempd import tempd

        @tempd
        def g() -> int:
            return os.getpid()
        """,
    )
    s = env.script(
        "main1.py",
        """
        import json, os
        from tempd import tempd
        import helper

        @tempd
        def f() -> list[int]:
            return [os.getpid(), helper.g()]

        if __name__ == "__main__":
            print(json.dumps([*f(), helper.g()]))
        """,
    )
    f_pid, g_via_f, g_direct = json.loads(env.out(s))
    assert g_via_f == g_direct != f_pid


def test_calls_back_into_a_waiting_daemon_do_not_deadlock(env: Env) -> None:
    env.script(
        "pb.py",
        """
        import os
        from tempd import tempd

        @tempd
        def pong(n: int) -> list[int]:
            import pa
            return [os.getpid(), *(pa.ping(n - 1) if n > 0 else [])]
        """,
    )
    s = env.script(
        "pa.py",
        """
        import json, os
        from tempd import tempd

        @tempd
        def ping(n: int) -> list[int]:
            import pb
            return [os.getpid(), *(pb.pong(n - 1) if n > 0 else [])]

        if __name__ == "__main__":
            print(json.dumps(ping(4)))
        """,
    )
    a, b, a2, b2, a3 = json.loads(env.out(s))
    assert a == a2 == a3 != b == b2  # A → B → A → B → A


def test_calls_back_from_a_users_own_thread_do_not_deadlock(env: Env) -> None:
    env.script(
        "qb.py",
        """
        import os
        from tempd import tempd

        @tempd
        def pong() -> list[int]:
            import qa
            return [os.getpid(), qa.me()]
        """,
    )
    s = env.script(
        "qa.py",
        """
        import json, os
        from concurrent.futures import ThreadPoolExecutor
        from tempd import tempd

        @tempd
        def ping() -> list[int]:
            import qb
            with ThreadPoolExecutor() as pool:  # 自分で作ったスレッドから B を呼ぶ
                return [os.getpid(), *pool.submit(qb.pong).result()]

        @tempd
        def me() -> int:
            return os.getpid()

        if __name__ == "__main__":
            print(json.dumps(ping()))
        """,
    )
    a, b, a2 = json.loads(env.out(s))
    assert a == a2 != b  # A → (thread) → B → A


def test_cli_list_status_stop(env: Env) -> None:
    s = env.script("pid.py", PID)
    assert env.cli("list").strip() == "no daemons running"
    env.out(s, "1")
    assert str(s) in env.cli("list")
    assert str(s) in env.cli("status", str(s))
    assert env.cli("stop", str(s)).startswith("stopped")
    assert env.cli("status", str(s)).strip() == "not running"


STOP = """
    import sys
    from tempd import stop
    from pid import pid

    if __name__ == "__main__":
        print(pid.stop() if sys.argv[1] == "method" else stop(pid))
"""


@pytest.mark.parametrize("how", ["method", "function"])
def test_stop_from_python(env: Env, how: str) -> None:
    s = env.script("pid.py", PID)
    stopper = env.script("stopper.py", STOP)
    env.out(s, "1")
    assert env.out(stopper, how).strip() == "True"
    assert env.cli("status", str(s)).strip() == "not running"
    assert env.out(stopper, how).strip() == "False"  # 止まっていれば何もしない（起動もしない）
    assert env.cli("status", str(s)).strip() == "not running"


RUNS = """
    import os, sys, time
    from pathlib import Path
    from tempd import tempd

    RUNS = Path(__file__).with_name("runs.txt")

    @tempd
    def work(how: str) -> None:
        with RUNS.open("a") as f:
            f.write("run\\n")
        if how == "crash":
            os._exit(1)
        time.sleep(30)

    @tempd(batch_size=4)
    def work_batch(items: list[str]) -> list[None]:
        return [work.local(x) for x in items]

    if __name__ == "__main__":
        (work_batch if sys.argv[2] == "batch" else work)(sys.argv[1])
"""


@pytest.mark.parametrize("kind", ["single", "batch"])
def test_a_call_that_crashes_the_daemon_is_not_sent_again(env: Env, kind: str) -> None:
    s = env.script("runs.py", RUNS)
    r = env.run(s, "crash", kind)
    assert r.returncode == 1
    assert "exited while running the call" in r.stderr
    assert (env.root / "runs.txt").read_text() == "run\n"


def test_stop_during_a_call_does_not_start_it_again(env: Env) -> None:
    s = env.script("runs.py", RUNS)
    runs = env.root / "runs.txt"
    p = subprocess.Popen(
        [sys.executable, str(s), "sleep", "single"],
        env=env.env,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 30
    while not runs.exists():
        assert time.monotonic() < deadline, "the call did not start"
        time.sleep(0.1)
    assert env.cli("stop", str(s)).startswith("stopped")
    _, err = p.communicate(timeout=30)
    assert p.returncode == 1
    assert "exited while running the call" in err
    assert runs.read_text() == "run\n"


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("@tempd(batch_size=2)\nasync def f(x) -> None: ...", "does not support async functions"),
        ("class C:\n    @tempd\n    def m(self) -> None: ...", "only supports module-level"),
        (
            "def outer():\n    @tempd\n    def inner() -> None: ...\nouter()",
            "only supports module-level",
        ),
    ],
)
def test_unsupported_functions_fail_at_decoration(env: Env, code: str, message: str) -> None:
    s = env.script("bad.py", "from tempd import tempd\n" + code + "\n")
    r = env.run(s)
    assert r.returncode == 1
    assert message in r.stderr


def test_works_under_other_decorators(env: Env) -> None:
    # functools.wraps を使うデコレータ（torch.inference_mode など）は別ファイルで定義されている
    env.script(
        "wrap.py",
        """
        import functools

        def passthrough(f):
            @functools.wraps(f)
            def wrapper(*args, **kwargs):
                return f(*args, **kwargs)
            return wrapper
        """,
    )
    s = env.script(
        "wrapped.py",
        """
        import functools, json, os
        from tempd import tempd
        from wrap import passthrough

        @tempd
        @passthrough
        def f(x: int) -> list[int]:
            return [os.getpid(), x * 2]

        @tempd
        @functools.cache
        def g(x: int) -> list[int]:
            return [os.getpid(), x * 3]

        if __name__ == "__main__":
            print(json.dumps([os.getpid(), *f(1), *g(1)]))
        """,
    )
    me, f_pid, f_out, g_pid, g_out = json.loads(env.out(s))
    assert (f_out, g_out) == (2, 3)
    assert f_pid == g_pid != me
    assert "wrap.py" not in env.cli("list")  # デコレータのファイル用のデーモンは立たない


@pytest.mark.parametrize(
    "exc",
    [
        # 引数の数が合わず、呼んだ側で復元できない
        """
        class Bad(Exception):
            def __init__(self, a, b):
                super().__init__(f"{a}/{b}")
        """,
        # pickle できない属性を持つ
        """
        import threading
        class Bad(Exception):
            def __init__(self, a, b):
                super().__init__(f"{a}/{b}")
                self.lock = threading.Lock()
        """,
    ],
    ids=["unpicklable-args", "unpicklable-attr"],
)
def test_exception_that_cannot_be_sent_keeps_its_message_and_traceback(env: Env, exc: str) -> None:
    s = env.script(
        "bad_exc.py",
        textwrap.dedent(exc)
        + textwrap.dedent(
            """
            from tempd import tempd

            @tempd
            def boom() -> None:
                raise Bad(1, 2)

            if __name__ == "__main__":
                boom()
            """
        ),
    )
    r = env.run(s)
    assert r.returncode == 1
    assert "RuntimeError: Bad: 1/2" in r.stderr
    assert "RemoteTraceback" in r.stderr
    assert "raise Bad(1, 2)" in r.stderr  # デーモン側の元のトレースバック


PKG_WORK = """
    import json, os
    from dataclasses import dataclass
    from tempd import tempd
    from .helper import VALUE

    @dataclass
    class Result:
        pid: int
        value: int

    @tempd
    def work(x: int) -> Result:
        return Result(os.getpid(), x + VALUE)

    if __name__ == "__main__":
        r = work(1)
        print(json.dumps([os.getpid(), r.pid, r.value, isinstance(r, Result)]))
"""


@pytest.mark.parametrize("how", ["import", "-m"])
def test_module_in_a_package_with_relative_imports(env: Env, how: str) -> None:
    (env.root / "pkg").mkdir()
    env.script("pkg/__init__.py", "")
    env.script("pkg/helper.py", "VALUE = 41\n")
    env.script("pkg/work.py", PKG_WORK)
    if how == "import":
        s = env.script(
            "main_pkg.py",
            """
            import json, os
            from pkg.work import Result, work

            if __name__ == "__main__":
                r = work(1)
                print(json.dumps([os.getpid(), r.pid, r.value, isinstance(r, Result)]))
            """,
        )
        out = env.out(s)
    else:
        r = subprocess.run(
            [sys.executable, "-m", "pkg.work"],
            cwd=env.root,
            env=env.env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r.returncode == 0, r.stderr
        out = r.stdout
    me, daemon, value, same_class = json.loads(out)
    assert daemon != me
    assert value == 42
    assert same_class


def test_package_module_restarts_when_a_sibling_module_changes(env: Env) -> None:
    # pkg/sub/work.py から ..shared を読む: 監視はパッケージ全体が対象
    (env.root / "pkg" / "sub").mkdir(parents=True)
    env.script("pkg/__init__.py", "")
    env.script("pkg/sub/__init__.py", "")
    env.script("pkg/shared.py", "VALUE = 1\n")
    env.script(
        "pkg/sub/work.py",
        """
        import os
        from tempd import tempd
        from ..shared import VALUE

        @tempd
        def work() -> list[int]:
            return [os.getpid(), VALUE]
        """,
    )
    s = env.script(
        "main_sub.py",
        """
        import json
        from pkg.sub.work import work

        if __name__ == "__main__":
            print(json.dumps(work()))
        """,
    )
    before, value1 = json.loads(env.out(s))
    # 長さを変える（同じ秒・同じ長さだと Python が古い .pyc を使う）
    (env.root / "pkg" / "shared.py").write_text("VALUE = 20\n")
    after, value2 = json.loads(env.out(s))
    assert (value1, value2) == (1, 20)
    assert after != before


def test_package_module_imported_from_another_file_fails_clearly(env: Env) -> None:
    # 呼んだ側が読み込んだ後に sys.path が変わり、デーモンでは別のコピーが読まれる
    for copy in ("a", "b"):
        (env.root / copy / "pkg").mkdir(parents=True)
        env.script(f"{copy}/pkg/__init__.py", "")
        env.script(
            f"{copy}/pkg/work.py",
            """
            from tempd import tempd

            @tempd
            def work() -> int:
                return 1
            """,
        )
    s = env.script(
        "main_copy.py",
        """
        import sys
        from pathlib import Path

        here = Path(__file__).parent
        sys.path.insert(0, str(here / "a"))
        from pkg.work import work
        sys.path.insert(0, str(here / "b"))

        if __name__ == "__main__":
            work()
        """,
    )
    r = env.run(s)
    assert r.returncode == 1
    assert "daemon failed to start" in r.stderr
    assert str(env.root / "b" / "pkg" / "work.py") in r.stderr
    assert str(env.root / "a" / "pkg" / "work.py") in r.stderr


def test_daemon_that_crashes_during_a_slow_import_reports_its_error(env: Env) -> None:
    # 呼んだ側はすでに接続して待っている（重いモデルの import など）ところで、デーモンが落ちる
    s = env.script(
        "slow_crash.py",
        """
        import os, time
        from tempd import tempd

        if os.environ.get("TEMPD_SERVING"):
            time.sleep(1.5)
            raise ValueError("broken at import")

        @tempd
        def f() -> int:
            return 1

        if __name__ == "__main__":
            f()
        """,
    )
    r = env.run(s)
    assert r.returncode == 1
    assert "daemon failed to start" in r.stderr
    assert "broken at import" in r.stderr


def _run_in(env: Env, cwd: Path, *args: str) -> str:
    r = subprocess.run(
        [sys.executable, *args], cwd=cwd, env=env.env, capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_package_found_through_a_relative_sys_path_entry(env: Env) -> None:
    (env.root / "lib" / "pkg").mkdir(parents=True)
    env.script("lib/pkg/__init__.py", "")
    env.script("lib/pkg/helper.py", "VALUE = 41\n")
    env.script("lib/pkg/work.py", PKG_WORK)
    env.script(
        "main_rel.py",
        """
        import json, os, sys
        sys.path.insert(0, "lib")  # 相対パス（カレントディレクトリから）
        from pkg.work import work

        if __name__ == "__main__":
            r = work(1)
            print(json.dumps([os.getpid(), r.pid, r.value]))
        """,
    )
    me, daemon, value = json.loads(_run_in(env, env.root, "main_rel.py"))
    assert daemon != me
    assert value == 42


def test_module_loaded_from_a_file_under_a_dotted_name(env: Env) -> None:
    # プラグインローダーや pytest の importlib モードのように、import できない名前で読み込む
    (env.root / "plugins").mkdir()
    env.script(
        "plugins/myplugin.py",
        """
        import os
        from tempd import tempd

        @tempd
        def work(x: int) -> list[int]:
            return [os.getpid(), x * 2]
        """,
    )
    s = env.script(
        "loader.py",
        """
        import importlib.util, json, os, sys
        from pathlib import Path

        if __name__ == "__main__":
            path = Path(__file__).with_name("plugins") / "myplugin.py"
            spec = importlib.util.spec_from_file_location("plugins_ns.myplugin", path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            print(json.dumps([os.getpid(), *mod.work(1)]))
        """,
    )
    me, daemon, value = json.loads(env.out(s))
    assert daemon != me
    assert value == 2


def test_values_of_a_module_loaded_under_a_dotted_name_round_trip(env: Env) -> None:
    # pytest の importlib モードのように、親パッケージは空のモジュールで済ませて、
    # ファイルを import できない名前で読み込む。そのモジュールのクラスの値も受け渡しできる
    (env.root / "plugins").mkdir()
    env.script(
        "plugins/myplugin.py",
        """
        import os
        from dataclasses import dataclass
        from tempd import tempd

        @dataclass
        class Point:
            x: int
            pid: int = 0

        @tempd
        def work(p: Point) -> Point:
            return Point(p.x * 2, os.getpid())
        """,
    )
    s = env.script(
        "loader.py",
        """
        import importlib.util, json, os, sys, types
        from pathlib import Path

        if __name__ == "__main__":
            sys.modules["plugins_ns"] = types.ModuleType("plugins_ns")
            path = Path(__file__).with_name("plugins") / "myplugin.py"
            spec = importlib.util.spec_from_file_location("plugins_ns.myplugin", path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            r = mod.work(mod.Point(1))
            print(json.dumps([os.getpid(), r.pid, r.x, isinstance(r, mod.Point)]))
        """,
    )
    me, daemon, value, same_class = json.loads(env.out(s))
    assert daemon != me
    assert value == 2
    assert same_class


GEN = """
    import json, os, sys, time
    from collections.abc import Generator, Iterator
    from pathlib import Path
    from tempd import tempd

    LOG = Path(__file__).with_name("log.txt")

    @tempd
    def count(n: int, delay: float = 0.0) -> Generator[int, None, str]:
        try:
            for i in range(n):
                yield i
                time.sleep(delay)
        finally:
            LOG.write_text("closed")
        return f"done in {os.getpid()}"

    @tempd
    def pid() -> int:
        return os.getpid()

    @tempd
    def bad(kind: str) -> Iterator[object]:
        yield 1
        if kind == "raise":
            raise ValueError("boom")
        if kind == "exit":
            os._exit(3)
        yield lambda: None
"""


def test_generator_values_arrive_as_they_are_yielded(env: Env) -> None:
    s = env.script(
        "gen.py",
        GEN
        + """
    def collect():
        times = []
        for _ in count(3, 0.5):
            times.append(time.monotonic())
        ret = yield from count(2)
        print(json.dumps([times[-1] - times[0], ret, pid()]))

    if __name__ == "__main__":
        print(json.dumps(list(collect())))
    """,
    )
    timing, values = env.out(s).splitlines()
    spread, ret, daemon = json.loads(timing)
    assert spread > 0.7  # まとめて届くと 0 に近くなる
    assert ret == f"done in {daemon}"
    assert json.loads(values) == [0, 1]


def test_generator_runs_ahead_so_the_loop_can_call_the_same_daemon(env: Env) -> None:
    s = env.script(
        "gen.py",
        GEN
        + """
    if __name__ == "__main__":
        print(json.dumps([[i, pid() == pid()] for i in count(3)]))
    """,
    )
    assert json.loads(env.out(s)) == [[0, True], [1, True], [2, True]]


def test_leaving_the_loop_early_closes_the_generator(env: Env) -> None:
    s = env.script(
        "gen.py",
        GEN
        + """
    if __name__ == "__main__":
        for i in count(10**9, 0.05):
            if i == 2:
                break
        pid()  # ロックが外れるまで待つ
        print(LOG.read_text())
    """,
    )
    assert env.out(s).strip() == "closed"


@pytest.mark.parametrize(
    ("kind", "error"),
    [
        ("raise", "ValueError: boom"),
        ("lambda", "RuntimeError: cannot send the yielded value"),
        ("exit", "RuntimeError: tempd daemon exited while running the call"),
    ],
)
def test_generator_error_comes_after_the_values_before_it(env: Env, kind: str, error: str) -> None:
    s = env.script(
        "gen.py",
        GEN
        + """
    if __name__ == "__main__":
        for x in bad(sys.argv[1]):
            print(x, flush=True)
    """,
    )
    r = env.run(s, kind)
    assert r.returncode == 1
    assert r.stdout == "1\n"
    assert error in r.stderr


@pytest.mark.parametrize("disable", ["", "1"])
def test_generator_functions_reject_map_and_submit(env: Env, disable: str) -> None:
    s = env.script(
        "gen.py",
        GEN
        + """
    if __name__ == "__main__":
        for call in (lambda: count.map([1]), lambda: count.submit(1)):
            try:
                call()
            except TypeError as e:
                print(e)
    """,
    )
    out = env.out(s, **({"TEMPD_DISABLE": disable} if disable else {}))
    assert out.count("is a generator function") == 2


def test_generator_send_and_throw_are_errors(env: Env) -> None:
    s = env.script(
        "gen.py",
        GEN
        + """
    if __name__ == "__main__":
        for use in (lambda g: g.send(1), lambda g: g.throw(ValueError("x"))):
            g = count(3)
            next(g)
            try:
                use(g)
            except TypeError as e:
                print(e)
    """,
    )
    out = env.out(s)
    assert "send() does not work" in out
    assert "throw() does not work" in out


ASYNC = """
    import asyncio, contextlib, functools, json, os, sys, time
    from collections.abc import AsyncIterator
    from pathlib import Path
    from tempd import tempd

    LOG = Path(__file__).with_name("log.txt")

    @functools.cache
    def loop_id(_: None = None) -> int:
        return id(asyncio.get_running_loop())

    @tempd
    async def work(x: int) -> list[object]:
        await asyncio.sleep(0.01)
        # 前の呼び出しと同じループで動いているか
        return [os.getpid(), x * 2, loop_id() == id(asyncio.get_running_loop())]

    @tempd
    async def fail(kind: str) -> None:
        await asyncio.sleep(0)
        if kind == "exit":
            sys.exit(3)
        raise ValueError("boom")

    @tempd
    async def count(n: int, delay: float = 0.0) -> AsyncIterator[int]:
        try:
            for i in range(n):
                yield i
                await asyncio.sleep(delay)
        finally:
            LOG.write_text("closed")

    @tempd
    async def bad() -> AsyncIterator[object]:
        yield 1
        yield lambda: None
"""


@pytest.mark.parametrize("disable", ["", "1"])
def test_async_function_is_awaited(env: Env, disable: str) -> None:
    s = env.script(
        "a.py",
        ASYNC
        + """
    async def main():
        return [os.getpid(), await asyncio.gather(work(1), work(2)), await work(3)]

    if __name__ == "__main__":
        print(json.dumps(asyncio.run(main())))
    """,
    )
    me, both, last = json.loads(env.out(s, **({"TEMPD_DISABLE": disable} if disable else {})))
    assert [r[1:] for r in [*both, last]] == [[2, True], [4, True], [6, True]]
    assert (last[0] == me) == bool(disable)


def test_async_function_errors_do_not_stop_the_event_loop(env: Env) -> None:
    s = env.script(
        "a.py",
        ASYNC
        + """
    async def main():
        for kind in ("raise", "exit"):
            try:
                await fail(kind)
            except (ValueError, SystemExit) as e:
                print(repr(e))
        print((await work(1))[1:])

    if __name__ == "__main__":
        asyncio.run(main())
    """,
    )
    assert env.out(s).splitlines() == ["ValueError('boom')", "SystemExit(3)", "[2, True]"]


def test_async_generator_streams_without_blocking_the_event_loop(env: Env) -> None:
    s = env.script(
        "a.py",
        ASYNC
        + """
    async def main():
        ticks = 0

        async def tick():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.05)
                ticks += 1

        task = asyncio.create_task(tick())
        await work(0)  # デーモンの起動を済ませておく
        times, seen, ticks = [], [], 0
        async for i in count(3, 0.5):
            times.append(time.monotonic())
            seen.append(ticks)
        task.cancel()
        inner = [[i, (await work(i))[1]] async for i in count(3)]
        print(json.dumps([times[-1] - times[0], seen[-1] - seen[0], inner]))

    if __name__ == "__main__":
        asyncio.run(main())
    """,
    )
    spread, ticks, inner = json.loads(env.out(s))
    assert spread > 0.7
    assert ticks > 5
    assert inner == [[0, 0], [1, 2], [2, 4]]


def test_async_generator_stops_when_closed_early(env: Env) -> None:
    s = env.script(
        "a.py",
        ASYNC
        + """
    async def main():
        async with contextlib.aclosing(count(10**9, 0.05)) as it:
            async for i in it:
                if i == 2:
                    break
        await work(1)  # ロックが外れるまで待つ
        print(LOG.read_text())

    if __name__ == "__main__":
        asyncio.run(main())
    """,
    )
    assert env.out(s).strip() == "closed"


def test_async_generator_errors(env: Env) -> None:
    s = env.script(
        "a.py",
        ASYNC
        + """
    async def main():
        try:
            async for x in bad():
                print(x)
        except RuntimeError as e:
            print(e)
        for use in (lambda g: g.asend(1), lambda g: g.athrow(ValueError("x"))):
            g = count(3)
            await anext(g)
            try:
                await use(g)
            except TypeError as e:
                print(e)
        for f in (work, count):
            for call in (lambda: f.map([1]), lambda: f.submit(1)):
                try:
                    call()
                except TypeError as e:
                    print(e)

    if __name__ == "__main__":
        asyncio.run(main())
    """,
    )
    out = env.out(s)
    assert out.startswith("1\ncannot send the yielded value")
    assert "asend() does not work" in out
    assert "athrow() does not work" in out
    assert out.count("cannot run") == 4


def test_cancelling_an_async_call_cancels_the_function(env: Env) -> None:
    s = env.script(
        "a.py",
        ASYNC
        + """
    @tempd
    async def slow(name: str) -> None:
        with LOG.open("a") as f:
            f.write(f"{name} started\\n")
        try:
            await asyncio.sleep(30)
        finally:
            await asyncio.sleep(0.3)  # 後始末が終わるまで、次の呼び出しは待つ
            with LOG.open("a") as f:
                f.write(f"{name} cleaned up\\n")

    @tempd
    async def slow_items() -> AsyncIterator[int]:
        yield 1
        await slow("generator")

    async def main():
        await work(0)
        running = asyncio.create_task(slow("running"))
        await asyncio.sleep(0.5)
        waiting = asyncio.create_task(slow("waiting"))  # ロック待ち。実行されないまま終わる
        await asyncio.sleep(0.3)
        waiting.cancel()
        await asyncio.sleep(0.3)
        running.cancel()
        print(await asyncio.gather(running, waiting, return_exceptions=True))
        await work(1)
        print(LOG.read_text())
        async for _ in slow_items():
            break
        await work(1)
        print(LOG.read_text())

    if __name__ == "__main__":
        start = time.monotonic()
        asyncio.run(main())
        assert time.monotonic() - start < 20
    """,
    )
    out = env.out(s)
    assert out.count("CancelledError") == 2
    assert "waiting started" not in out
    running = "running started\nrunning cleaned up\n"
    assert out.split("\n", 1)[1].startswith(running)
    assert out.rstrip().endswith("generator started\ngenerator cleaned up")


def test_async_generator_cleanup_is_not_cancelled(env: Env) -> None:
    s = env.script(
        "a.py",
        ASYNC
        + """
    @tempd
    async def items() -> AsyncIterator[int]:
        try:
            while True:
                yield 1
                await asyncio.sleep(0.001)
        finally:
            await asyncio.sleep(0.5)
            LOG.write_text("cleaned up")

    async def main():
        async with contextlib.aclosing(items()) as it:
            async for _ in it:
                break
        await work(1)
        print(LOG.read_text())

    if __name__ == "__main__":
        asyncio.run(main())
    """,
    )
    assert env.out(s).strip() == "cleaned up"


def test_generator_abandoned_while_queued_does_not_run(env: Env) -> None:
    s = env.script(
        "gen.py",
        """
        import subprocess, sys, time
        from pathlib import Path
        from tempd import tempd

        LOG = Path(__file__).with_name("log.txt")

        @tempd
        def slow() -> None:
            time.sleep(2)

        @tempd
        def items():
            LOG.write_text("ran")
            yield 1

        @tempd
        def ping() -> None: ...

        if __name__ == "__main__":
            if len(sys.argv) > 1:
                list(items())
                sys.exit()
            ping()
            running = slow.submit()
            time.sleep(0.2)
            p = subprocess.Popen([sys.executable, __file__, "child"])
            time.sleep(1)
            assert p.poll() is None and not running.done()  # 順番待ちの間に止める
            p.kill()
            p.wait()
            running.result()
            ping()
            print(LOG.exists())
        """,
    )
    assert env.out(s).strip() == "False"


def test_circular_call_to_an_async_function_while_the_loop_is_blocked(env: Env) -> None:
    env.script(
        "b.py",
        """
        import asyncio
        from tempd import tempd

        @tempd
        def back() -> str:
            import a
            return asyncio.run(a.inner())

        @tempd
        async def aback() -> str:
            import a
            return await a.inner()
        """,
    )
    s = env.script(
        "a.py",
        """
        import asyncio
        import b
        from tempd import tempd

        @tempd
        async def outer(blocking: bool) -> str:
            return b.back() if blocking else await b.aback()

        @tempd
        async def inner() -> str:
            await asyncio.sleep(0)
            return "inner"

        async def main():
            for blocking in (True, False, True):
                print(await asyncio.wait_for(outer(blocking), 20))

        if __name__ == "__main__":
            asyncio.run(main())
        """,
    )
    assert env.out(s).split() == ["inner"] * 3


@pytest.mark.parametrize("way", ["break", "raise", "variable", "submit", "cancel"])
def test_abandoned_circular_calls_do_not_deadlock(env: Env, way: str) -> None:
    env.script(
        "b.py",
        """
        import asyncio
        from tempd import tempd

        @tempd
        def items():
            import a
            for i in range(10**9):
                yield a.leaf(i)

        @tempd
        def work() -> None:
            import a
            for i in range(20):
                a.leaf(i)
            with open("done.txt", "a") as f:
                f.write("x")

        @tempd
        async def awork() -> None:
            while True:
                await asyncio.to_thread(leaf)
                await asyncio.sleep(0)

        def leaf():
            import a
            return a.leaf(0)
        """,
    )
    s = env.script(
        "a.py",
        """
        import asyncio, os, sys, time
        import b
        from tempd import tempd

        os.chdir(os.path.dirname(os.path.abspath(__file__)))

        @tempd
        def leaf(x: int) -> int:
            time.sleep(0.01)
            return x

        @tempd
        def first(way: str) -> int:
            if way == "submit":
                b.work.submit()
                return 0
            if way == "variable":  # 例外が変数を掴んだままでも閉じられるか
                it = b.items()
                for x in it:
                    raise ValueError(x)
            for x in b.items():
                if way == "raise":
                    raise ValueError(x)
                break
            return x

        @tempd
        async def cancel() -> int:
            try:
                await asyncio.wait_for(b.awork(), 0.3)
            except asyncio.TimeoutError:
                return 0

        if __name__ == "__main__":
            for _ in range(4):
                try:
                    x = asyncio.run(cancel()) if sys.argv[1] == "cancel" else first(sys.argv[1])
                except ValueError as e:
                    x = e.args[0]
                print(x)
            print(leaf(5))
            while sys.argv[1] == "submit":  # 終わる前に止めると、デーモンがまた起動してしまう
                if os.path.exists("done.txt") and os.path.getsize("done.txt") == 4:
                    break
                time.sleep(0.05)
        """,
    )
    assert env.out(s, way).split() == ["0"] * 4 + ["5"]


def test_circular_async_call_when_the_loop_is_blocked_later(env: Env) -> None:
    env.script(
        "b.py",
        """
        import asyncio
        from tempd import tempd

        @tempd
        def items(n: int):
            import a
            for i in range(n):
                yield asyncio.run(a.inner(i))
        """,
    )
    s = env.script(
        "a.py",
        """
        import asyncio
        import b
        from tempd import tempd

        @tempd
        async def outer() -> list[int]:
            out = []
            for x in b.items(3):
                out.append(x)
                await asyncio.sleep(0.1)  # この間はループが動いている
            return out

        @tempd
        async def inner(i: int) -> int:
            await asyncio.sleep(0.2)
            return i

        if __name__ == "__main__":
            print(asyncio.run(outer()))
        """,
    )
    assert env.out(s).strip() == "[0, 1, 2]"


def test_leaving_loops_early_prints_nothing_in_the_daemon(env: Env) -> None:
    s = env.script(
        "gen.py",
        GEN
        + """
    if __name__ == "__main__":
        for _ in range(60):
            for _ in count(10**9):
                break
        pid()
    """,
    )
    env.out(s)
    logs = "".join(p.read_text() for p in (env.root / "d").glob("*.log"))
    assert "started for" in logs
    assert "Error" not in logs


def test_cancelled_await_does_not_delay_exit(env: Env) -> None:
    s = env.script(
        "a.py",
        ASYNC
        + """
    @tempd
    async def busy() -> None:
        time.sleep(8)  # await しないので、キャンセルしても止まらない

    async def main():
        await work(1)
        try:
            await asyncio.wait_for(busy(), 0.5)
        except asyncio.TimeoutError:
            print("timeout")

    if __name__ == "__main__":
        asyncio.run(main())
    """,
    )
    start = time.monotonic()
    assert env.out(s).strip() == "timeout"
    assert time.monotonic() - start < 6


def test_exiting_while_a_generator_runs_prints_nothing_in_the_daemon(env: Env) -> None:
    s = env.script(
        "gen.py",
        GEN
        + """
    @tempd
    def collect() -> None:
        import gc
        gc.collect()

    if __name__ == "__main__":
        if len(sys.argv) > 1:
            collect()
        else:
            for _ in count(10**9):
                break
    """,
    )
    for _ in range(10):
        env.out(s)
    env.out(s, "collect")
    logs = "".join(p.read_text() for p in (env.root / "d").glob("*.log"))
    assert "started for" in logs
    assert "Error" not in logs


def test_error_after_the_caller_left_is_logged(env: Env) -> None:
    s = env.script(
        "gen.py",
        """
        from tempd import tempd

        @tempd
        def items():
            try:
                while True:
                    yield 1
            finally:
                raise ValueError("cleanup failed")

        @tempd
        def ping() -> None: ...

        if __name__ == "__main__":
            for _ in items():
                break
            ping()
        """,
    )
    env.out(s)
    logs = "".join(p.read_text() for p in (env.root / "d").glob("*.log"))
    assert "items failed after its caller left" in logs
    assert "ValueError: cleanup failed" in logs


def test_functions_run_in_the_main_thread(env: Env) -> None:
    s = env.script(
        "a.py",
        """
        import asyncio, signal, sqlite3, threading
        from tempd import tempd

        db = sqlite3.connect(":memory:")  # 作ったスレッドでしか使えない

        def on_main() -> bool:
            return threading.current_thread() is threading.main_thread()

        @tempd
        def plain() -> bool:
            signal.signal(signal.SIGINT, signal.default_int_handler)
            db.execute("select 1")
            return on_main()

        @tempd
        def nested() -> bool:
            async def f() -> bool:
                return on_main()
            return asyncio.run(f())

        @tempd
        def gen():
            yield on_main()

        @tempd(batch_size=4)
        def batch(xs: list[int]) -> list[bool]:
            return [on_main() for _ in xs]

        @tempd
        async def coro() -> bool:
            return on_main()

        @tempd
        async def agen():
            yield on_main()

        async def main():
            return [await coro(), *[x async for x in agen()]]

        if __name__ == "__main__":
            for _ in range(2):
                print(plain(), nested(), *gen(), batch(1), *batch.map([1, 2]), *asyncio.run(main()))
        """,
    )
    assert env.out(s).split() == ["True"] * 16


def test_context_variables_do_not_leak_into_the_next_call(env: Env) -> None:
    s = env.script(
        "a.py",
        """
        from contextvars import ContextVar
        from tempd import tempd

        user: ContextVar[str] = ContextVar("user")
        user.set("loaded")

        @tempd
        def swap(name: str) -> str:
            before = user.get()
            user.set(name)
            return before

        if __name__ == "__main__":
            print(swap("a"), swap("b"))
        """,
    )
    assert env.out(s).split() == ["loaded", "loaded"]


BACKGROUND = """
    import asyncio, sys, time
    from tempd import tempd

    ticks = 0
    tasks = []

    async def tick():
        global ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    async def leave():
        await asyncio.sleep(0.1)
        sys.exit(7)

    @tempd
    async def start(name: str) -> None:
        tasks.append(asyncio.create_task(globals()[name]()))

    @tempd
    async def work() -> str:
        tasks.append(asyncio.create_task(leave()))
        await asyncio.sleep(0.5)
        return "done"

    @tempd
    def count(delay: float) -> int:
        before = ticks
        time.sleep(delay)
        return ticks if delay == 0 else ticks - before
"""


def test_background_tasks_run_between_calls(env: Env) -> None:
    s = env.script(
        "a.py",
        BACKGROUND
        + """
    def wait_past(n: int) -> int:
        while (now := count(0)) <= n:
            time.sleep(0.05)
        return now

    if __name__ == "__main__":
        asyncio.run(start("tick"))
        now = wait_past(0)
        paused = count(0.3)  # 同期関数の間は止まる
        wait_past(now + 5)
        print(paused)
    """,
    )
    assert env.out(s).strip() == "0"


def test_sys_exit_in_a_background_task_does_not_end_the_running_call(env: Env) -> None:
    s = env.script(
        "a.py",
        BACKGROUND
        + """
    if __name__ == "__main__":
        print(asyncio.run(work()), count(0))
    """,
    )
    assert env.out(s).split() == ["done", "0"]


@pytest.mark.parametrize(
    ("call", "on_main"),
    [("b.back()", False), ("await b.back.acall()", True), ("await b.aback()", True)],
)
def test_circular_call_from_a_background_task(env: Env, call: str, on_main: bool) -> None:
    env.script(
        "b.py",
        """
        from tempd import tempd

        @tempd
        def back() -> bool:
            import a
            return a.leaf()

        @tempd
        async def aback() -> bool:
            import a
            return a.leaf()
        """,
    )
    s = env.script(
        "a.py",
        f"""
        import asyncio, threading, time
        from pathlib import Path
        import b
        from tempd import tempd

        OUT = Path(__file__).with_name("out.txt")
        tasks = []

        async def later():
            await asyncio.sleep(0.3)  # start が終わってから呼ぶ
            OUT.write_text(str({call}))

        @tempd
        async def start() -> None:
            tasks.append(asyncio.create_task(later()))

        @tempd
        def leaf() -> bool:
            return threading.current_thread() is threading.main_thread()

        if __name__ == "__main__":
            asyncio.run(start())
            deadline = time.monotonic() + 20
            while not OUT.exists() and time.monotonic() < deadline:
                time.sleep(0.1)
            time.sleep(0.1)
            print(OUT.read_text())
        """,
    )
    assert env.out(s).strip() == str(on_main)


def test_daemon_does_not_exit_while_it_is_called_back(env: Env) -> None:
    env.script(
        "b.py",
        """
        from tempd import tempd

        @tempd
        def items():
            import a
            yield 1
            yield a.leaf()
        """,
    )
    s = env.script(
        "a.py",
        """
        import asyncio, time
        from pathlib import Path
        import b
        from tempd import tempd

        OUT = Path(__file__).with_name("out.txt")
        tasks = []

        async def later():
            for _ in b.items():
                await asyncio.sleep(10)  # この間に leaf が呼び返される

        @tempd(idle=1)
        async def start() -> None:
            tasks.append(asyncio.create_task(later()))

        @tempd
        def leaf() -> None:
            time.sleep(2)  # idle より長い
            OUT.write_text("done")

        if __name__ == "__main__":
            asyncio.run(start())
            deadline = time.monotonic() + 10
            while not OUT.exists() and time.monotonic() < deadline:
                time.sleep(0.1)
            print(OUT.exists())
        """,
    )
    assert env.out(s).strip() == "True"
