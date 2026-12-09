#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "tempd",
#     # Cohere Transcribe 2 is supported from the next release of transformers
#     "transformers[torch,audio] @ git+https://github.com/huggingface/transformers@a1cb35ed6e4f49ff107f37a796857be3d49a94cc",
#     "accelerate",
# ]
# ///
"""Cohere Transcribe 2で音声を文字起こしする。

    ./transcribe.py hello.wav
    ./transcribe.py *.wav --language ja  # 複数のファイルはまとめて処理する
    ./transcribe.py meeting.mp3 --clean  # 「えー」などの言いよどみを除く
    ./transcribe.py meeting.mp3 --model 2b  # 大きいモデルで、より正確に
    ./transcribe.py --stop  # 待機中のモデルを止めて、メモリを空ける

言語は14言語（ja, en, zh, ko, fr, de, ...）。指定しなければ自動で判定する。
4秒より短い音声は、言語を指定したほうが正確になる。
"""

import argparse
import functools
from pathlib import Path

from tempd import tempd

MODELS = {
    "nano": "CohereLabs/cohere-transcribe-2.0-nano",  # 450M
    "2b": "CohereLabs/cohere-transcribe-2.0",
}


@functools.lru_cache(maxsize=1)  # keep only the model in use; switching frees the other
def model(name: str):
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor  # import heavy modules here

    model_id = MODELS[name]
    processor = AutoProcessor.from_pretrained(model_id)
    return processor, AutoModelForSpeechSeq2Seq.from_pretrained(model_id, device_map="auto")


@tempd(batch_size=8, idle=600)  # up to 8 files per batch, exit after 10 min without calls
def transcribe(
    paths: list[str], language: str | None = None, clean: bool = False, model_name: str = "nano"
) -> list[str]:
    processor, m = model(model_name)
    inputs = processor.apply_transcription_request(
        paths, language=language, transcript_mode="clean" if clean else "verbatim"
    ).to(m.device, dtype=m.dtype)
    outputs = m.generate(**inputs)
    # Long audio is split into chunks; audio_chunk_index joins them back into one text per file
    return processor.decode(
        outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
    )


if __name__ == "__main__":  # required
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("files", nargs="*", help="文字起こしする音声ファイル（WAV、MP3、FLACなど）")
    parser.add_argument("-l", "--language", help="言語コード。例: ja（既定: 自動判定）")
    parser.add_argument("--clean", action="store_true", help="言いよどみや繰り返しを除く")
    parser.add_argument(
        "-m", "--model", choices=MODELS, default="nano", help="使うモデル（既定: nano）"
    )
    parser.add_argument("--stop", action="store_true", help="待機中のモデルを止める")
    args = parser.parse_args()
    if args.stop:
        parser.exit(message="停止した\n" if transcribe.stop() else "起動していない\n")
    if not args.files:
        parser.error("音声ファイルを指定する")
    if missing := [f for f in args.files if not Path(f).is_file()]:
        parser.error(f"ファイルがない: {', '.join(missing)}")

    # The daemon may run in another directory, so pass absolute paths
    paths = [str(Path(f).resolve()) for f in args.files]
    texts = transcribe.map(paths, args.language, args.clean, args.model)
    for f, text in zip(args.files, texts, strict=True):
        print(f"{f}: {text}" if len(args.files) > 1 else text)
