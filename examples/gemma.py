# /// script
# requires-python = ">=3.10"
# dependencies = ["tempd", "transformers>=4.57", "torch", "accelerate"]
#
# [tool.uv.sources]
# tempd = { path = "..", editable = true }  # use the tempd in this repository
# ///
import functools
import sys

from tempd import tempd


@functools.cache
def model():
    from transformers import pipeline  # import heavy modules inside the function

    return pipeline("text-generation", model="google/gemma-4-E2B-it", device_map="auto")


@tempd(idle=300)  # exit after 5 min without calls
def ask(prompt: str) -> str:
    out = model()([{"role": "user", "content": prompt}], max_new_tokens=256)
    return out[0]["generated_text"][-1]["content"]


if __name__ == "__main__":  # required
    print(ask(sys.argv[1]))
