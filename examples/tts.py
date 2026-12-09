#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["tempd", "irodori-tts", "soundfile", "pasimple"]
#
# [tool.uv.sources]
# irodori-tts = { git = "https://github.com/Aratako/Irodori-TTS" }
# ///
"""Irodori-TTSで音声合成する。

    ./tts.py "こんにちは。" -o hello.wav
    ./tts.py "こんにちは。" --voice "落ち着いた低めの声の男性" --style "穏やかに"
    ./tts.py "こんにちは。" --ref speaker.wav
    ./tts.py "こんにちは。" --play  # ファイルに書かず、PulseAudioで再生する
    ./tts.py "[gentle, reassuring]大丈夫だよ。[pause]<whisper>ここだけの話ね。</whisper>"
    ./tts.py --stop  # 待機中のモデルを止めて、メモリを空ける

生成の指示（詳しくはAratako/Irodori-TTS-v5-Smallのモデルカード）:
    --voice  誰が話すか。性別・年齢・声の高さ・声質など。日本語でも英語でもよい。
             --refの代わりに使うもので、両方は指定できない。
    --style  文全体をどう話すか。感情・速さ・声の大きさ・抑揚など。
    text（読み上げる文）に書くタグ。書いた位置から効く:
      [calm, matter-of-fact]
          そこから先の話し方。英語の小文字で数語。
      [pause] [long pause] [soft inhale] [breathy sigh]
          その位置に入る間や音。
      <whisper>...</whisper>
          囲んだ範囲だけ。<soft> <slow> <fast> <forceful> <emphasis> <stress>も同じ
    タグが無いと平板な読みになりやすいので、
    [calm, measured narration]のようなタグを先頭に付けるとよい。
"""

import argparse
import functools
import io
from pathlib import Path

from tempd import tempd


@functools.cache
def runtime():
    import torch  # import heavy modules inside the function
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, download_hf_checkpoint

    checkpoint = download_hf_checkpoint("Aratako/Irodori-TTS-v5-Small")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return InferenceRuntime.from_key(RuntimeKey(checkpoint=checkpoint, model_device=device))


@tempd(idle=600)  # exit after 10 min without calls
def synthesize(
    text: str,
    voice: str | None = None,
    style: str | None = None,
    ref: str | None = None,
    seed: int | None = None,
) -> bytes:
    import soundfile
    from irodori_tts.inference_runtime import SamplingRequest

    request = SamplingRequest(
        text=text, voice_caption=voice, style_caption=style, ref_wav=ref, seed=seed
    )
    result = runtime().synthesize(request)
    buf = io.BytesIO()
    soundfile.write(buf, result.audio[0].float().cpu().numpy(), result.sample_rate, format="WAV")
    return buf.getvalue()


def play(wav: bytes) -> None:
    import pasimple
    import soundfile

    data, sample_rate = soundfile.read(io.BytesIO(wav), dtype="int16", always_2d=True)
    channels = data.shape[1]
    with pasimple.PaSimple(
        pasimple.PA_STREAM_PLAYBACK, pasimple.PA_SAMPLE_S16LE, channels, sample_rate
    ) as pa:
        pa.write(data.tobytes())
        pa.drain()


if __name__ == "__main__":  # required
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("text", nargs="?", help="読み上げる文。タグも書ける")
    parser.add_argument(
        "-o", "--output", help="出力するWAV（既定: output.wav、--playのときは書かない）"
    )
    parser.add_argument("--play", action="store_true", help="PulseAudioで再生する")
    speaker = parser.add_mutually_exclusive_group()  # v5 takes the voice from one of them
    speaker.add_argument("--voice", help="声の説明。例: 落ち着いた低めの声の男性")
    speaker.add_argument("--ref", help="この話者の声で読む参照音声")
    parser.add_argument("--style", help="話し方の説明。例: 穏やかに、ゆっくりと話す")
    parser.add_argument("--seed", type=int, help="乱数のシード（同じ値なら同じ音声）")
    parser.add_argument("--stop", action="store_true", help="待機中のモデルを止める")
    args = parser.parse_args()
    if args.stop:
        parser.exit(message="停止した\n" if synthesize.stop() else "起動していない\n")
    if args.text is None:
        parser.error("読み上げる文を指定する")

    # The daemon may run in another directory, so pass an absolute path
    ref = str(Path(args.ref).resolve()) if args.ref else None
    wav = synthesize(args.text, args.voice, args.style, ref, args.seed)
    output = args.output or (None if args.play else "output.wav")
    if output:
        Path(output).write_bytes(wav)
        print(output)
    if args.play:
        play(wav)
