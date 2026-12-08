# /// script
# requires-python = ">=3.10"
# dependencies = ["tempd", "transformers>=4.57", "torch", "accelerate"]
#
# [tool.uv.sources]
# tempd = { path = "..", editable = true }  # use the tempd in this repository
# ///
import functools

from tempd import tempd

PROMPT = "Classify the sentiment as positive or negative. Answer with the label only.\n\n"


@functools.cache
def model():
    from transformers import pipeline  # import heavy modules inside the function

    return pipeline("text-generation", model="google/gemma-4-E2B-it", device_map="auto")


@tempd(batch_size=16, idle=300)  # up to 16 texts per batch, exit after 5 min without calls
def classify(texts: list[str]) -> list[str]:
    chats = [[{"role": "user", "content": PROMPT + t}] for t in texts]
    outs = model()(chats, max_new_tokens=8, batch_size=len(chats), return_full_text=False)
    # Answers that end early are padded with <pad>, so cut at <turn|> (end of turn)
    return [o[0]["generated_text"].split("<turn|>")[0].strip() for o in outs]


if __name__ == "__main__":
    reviews = ["Loved it!", "The food was cold.", "The staff were kind.", "Never again."]
    for text, label in zip(reviews, classify.map(reviews), strict=True):
        print(label, text)
