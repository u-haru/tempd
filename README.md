# tempd

[![PyPI](https://img.shields.io/pypi/v/tempd)](https://pypi.org/project/tempd/)
[![Docs](https://img.shields.io/badge/docs-pages.u--haru.com%2Ftempd-blue)](https://pages.u-haru.com/tempd/)

Add `@tempd` to your function to make it temporarily run as a daemon.

## Usage

```python
# example.py
import functools
import sys
from tempd import tempd

@functools.cache
def model():
    from transformers import pipeline
    return pipeline("text-generation", model="google/gemma-4-E2B-it", device_map="auto")

@tempd(idle=300)  # 5 min
def ask(prompt: str) -> str:
    out = model()([{"role": "user", "content": prompt}], max_new_tokens=256)
    return out[0]["generated_text"][-1]["content"]

if __name__ == "__main__":
    print(ask(sys.argv[1]))
```

```console
$ time python example.py "Why is the sky blue?"  # 10.1s
$ time python example.py "Why is the sky blue?"  #  0.7s
```

For more examples, see the [examples](https://github.com/u-haru/tempd/tree/develop/examples) directory.

## Installation

```bash
pip install tempd
# or uv add tempd
```

## Commands

```bash
tempd list                         # list all running daemons
tempd status example.py
tempd stop example.py              # or --all
TEMPD_DISABLE=1 python example.py  # run without the daemon
```

## Options

```python
@tempd(
    idle=300,         # exit after N seconds without calls (default 900)
    log="tempd.log",  # where the output goes (default: the terminal)
    batch_size=32     # batch calls; the function takes and returns a list
)
```

## Generators

A function that uses `yield` streams its values to the caller:

```python
@tempd
def tokens(prompt: str) -> Iterator[str]:
    for token in generate(prompt):
        yield token

for token in tokens("Why is the sky blue?"):
    print(token, end="", flush=True)
```

The daemon does not wait for values to be read; unread ones are kept in the caller's memory. Inside a loop over an endless generator, do not call functions of the same script: they wait until the generator ends. Leaving the loop early stops the function at its next `yield`.

`async def` functions and async generators work too: use `await` and `async for` as usual. The daemon still runs one call at a time, so `asyncio.gather` does not make them overlap.

## Notes

- Put your main code inside `if __name__ == "__main__":`. The daemon imports your script, so code outside the guard would also run there.
- Arguments, return values and yielded values must be picklable.
