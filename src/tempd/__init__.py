"""Keep heavy functions warm in a temporary daemon so repeated runs are fast.

Add `@tempd` to a module-level function. The first call starts a daemon that imports the
script and runs the function there. Later calls, from the same run or the next one, go to
that daemon, so a model loaded once stays loaded. The daemon exits after `idle` seconds
without calls, or when the script's code changes; the next call starts a new one.

```python
import functools
import sys
from tempd import tempd

@functools.cache
def model():
    from transformers import pipeline  # import heavy modules inside the function
    return pipeline("text-generation", model="google/gemma-4-E2B-it", device_map="auto")

@tempd(idle=300)
def ask(prompt: str) -> str:
    out = model()([{"role": "user", "content": prompt}], max_new_tokens=256)
    return out[0]["generated_text"][-1]["content"]

if __name__ == "__main__":
    print(ask(sys.argv[1]))
```

Put the main code under `if __name__ == "__main__":`, because the daemon imports the script
and code outside the guard would run there too. Arguments, return values and yielded values
must be picklable.

A function that uses `yield` streams its values: iterate over the call to get each one as soon
as the daemon yields it. `async def` functions and async generators work too (see `Tempd`).

The `tempd` command manages the daemons: `tempd list`, `tempd status script.py` and
`tempd stop script.py` (or `--all`).

Environment variables:

- `TEMPD_DISABLE=1`: run the functions in the calling process, without a daemon.
- `TEMPD_IDLE`: seconds without calls before a daemon exits, overriding `idle`.
- `TEMPD_DIR`: where sockets, keys and logs go (default `~/.cache/tempd`).
- `TEMPD_INFLIGHT`: how many `submit`, `acall` and `async def` calls run at once (default 64).
"""

from tempd.decorator import Batched, Tempd, stop, tempd

__all__ = ["tempd", "stop", "Tempd", "Batched"]  # noqa: RUF022 (ドキュメントはこの順に並べる)
