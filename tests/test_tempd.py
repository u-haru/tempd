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
        ("@tempd\nasync def f() -> None: ...", "does not support async functions"),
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
