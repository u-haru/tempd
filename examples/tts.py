#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["tempd", "irodori-tts", "soundfile", "pasimple"]
#
# [tool.uv.sources]
# tempd = { path = "..", editable = true }  # use the tempd in this repository
# irodori-tts = { git = "https://github.com/Aratako/Irodori-TTS" }
# dacvae = { git = "https://github.com/facebookresearch/dacvae" }  # needed by irodori-tts
# ///
"""Text-to-speech with Irodori-TTS, kept loaded in a daemon between calls.

    ./tts.py "こんにちは。" -o hello.wav
    ./tts.py "こんにちは。" --voice "落ち着いた低めの声の男性" --style "穏やかに"
    ./tts.py "こんにちは。" --ref speaker.wav
    ./tts.py "こんにちは。" --play  # play through PulseAudio instead of writing a file
    ./tts.py "[gentle, reassuring]大丈夫だよ。[pause]<whisper>ここだけの話ね。</whisper>"

How to direct the delivery in v5 (details: the Aratako/Irodori-TTS-v5-Small model card):
    --voice   who speaks: gender, age, pitch, timbre (Japanese or English).
              Takes the place of --ref: give one of the two, not both.
    --style   how the whole text is spoken: emotion, pace, volume, intonation.
    Tags written in the text act from where they are:
      [calm, matter-of-fact]   delivery from here on: a few English words in lower case
      [pause] [long pause] [soft inhale] [breathy sigh]   a pause or sound at that point
      <whisper>...</whisper>   a span; also <soft> <slow> <fast> <forceful> <emphasis> <stress>
    Emoji no longer control the delivery (they did up to v4). Text with no tags tends to
    sound flat, so start with a delivery tag such as [calm, measured narration].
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
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("-o", "--output", help="default: output.wav, or none with --play")
    parser.add_argument("--play", action="store_true", help="play the audio through PulseAudio")
    speaker = parser.add_mutually_exclusive_group()  # v5 takes the voice from one of them
    speaker.add_argument("--voice", help="caption of the voice, e.g. 落ち着いた低めの声の男性")
    speaker.add_argument("--ref", help="reference audio of the speaker to clone")
    parser.add_argument("--style", help="caption of the delivery, e.g. 穏やかに、ゆっくりと話す")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    # The daemon may run in another directory, so pass an absolute path
    ref = str(Path(args.ref).resolve()) if args.ref else None
    wav = synthesize(args.text, args.voice, args.style, ref, args.seed)
    output = args.output or (None if args.play else "output.wav")
    if output:
        Path(output).write_bytes(wav)
        print(output)
    if args.play:
        play(wav)
