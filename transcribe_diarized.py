# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#   "whisperx==3.8.6",
# ]
# ///
"""Transcribe a call with speaker labels and word-level timestamps.

Writes two files next to the audio:
  <stem>.words.json      full result (every word with start/end/speaker); the
                         source of truth, never edit by hand
  <stem>.transcript.txt  readable speaker turns: [HH:MM:SS] SPEAKER_00: text

Speaker separation needs a Hugging Face token in the HF_TOKEN environment
variable, from an account that has accepted the terms of
https://huggingface.co/pyannote/speaker-diarization-community-1
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# A turn longer than this is split at the next sentence end, so that every
# timestamp in the transcript stays close to the words it labels.
MAX_TURN_SECONDS = 45.0


def fmt_ts(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def build_turns(segments: list[dict]) -> list[dict]:
    """Group words into speaker turns: {"start", "speaker", "text"}."""
    turns: list[dict] = []
    current = None
    speaker = None
    clock = 0.0

    for seg in segments:
        words = seg.get("words") or [
            {"word": seg["text"].strip(), "start": seg["start"], "speaker": seg.get("speaker")}
        ]
        for w in words:
            # Words the aligner could not place (often numbers) have no time or
            # speaker of their own: they inherit from the word before.
            clock = w.get("start", clock)
            speaker = w.get("speaker") or seg.get("speaker") or speaker or "SPEAKER_??"

            too_long = (
                current is not None
                and clock - current["start"] > MAX_TURN_SECONDS
                and current["words"][-1].rstrip().endswith((".", "?", "!"))
            )
            if current is None or speaker != current["speaker"] or too_long:
                current = {"start": clock, "speaker": speaker, "words": []}
                turns.append(current)
            current["words"].append(w["word"].strip())

    return [
        {"start": t["start"], "speaker": t["speaker"], "text": " ".join(t["words"])}
        for t in turns
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", default="large-v3")
    parser.add_argument("--language", default=None, help="e.g. en; detected if omitted")
    parser.add_argument("--num-speakers", type=int, default=2)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--no-diarize",
        action="store_true",
        help="skip speaker separation (no Hugging Face token needed)",
    )
    args = parser.parse_args()

    audio_path = args.audio.expanduser().resolve()
    if not audio_path.exists():
        print(f"error: file not found: {audio_path}", file=sys.stderr)
        return 1

    token = os.environ.get("HF_TOKEN")
    if not args.no_diarize and not token:
        print(
            "error: HF_TOKEN is not set; it is needed for speaker separation "
            "(or pass --no-diarize)",
            file=sys.stderr,
        )
        return 1

    import whisperx
    from whisperx.diarize import DiarizationPipeline

    out_json = audio_path.with_name(f"{audio_path.stem}.words.json")
    out_txt = audio_path.with_name(f"{audio_path.stem}.transcript.txt")
    compute_type = "float16" if args.device == "cuda" else "int8"
    started = time.time()

    print("loading audio...", flush=True)
    audio = whisperx.load_audio(str(audio_path))
    print(f"audio duration: {fmt_ts(len(audio) / 16000)}", flush=True)

    print(f"transcribing with {args.model}...", flush=True)
    model = whisperx.load_model(
        args.model, args.device, compute_type=compute_type, language=args.language
    )
    result = model.transcribe(audio, batch_size=args.batch_size, print_progress=True)
    language = result["language"]
    del model

    print(f"aligning words (language={language})...", flush=True)
    align_model, metadata = whisperx.load_align_model(language_code=language, device=args.device)
    result = whisperx.align(
        result["segments"], align_model, metadata, audio, args.device, print_progress=True
    )
    del align_model

    if not args.no_diarize:
        print("separating speakers...", flush=True)
        diarizer = DiarizationPipeline(token=token, device=args.device)
        diarization = diarizer(audio, num_speakers=args.num_speakers)
        result = whisperx.assign_word_speakers(diarization, result, fill_nearest=True)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {"source": audio_path.name, "language": language, "segments": result["segments"]},
            f,
            ensure_ascii=False,
            indent=1,
        )

    turns = build_turns(result["segments"])
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(f"# source={audio_path.name}\n# language={language}\n\n")
        for t in turns:
            f.write(f"[{fmt_ts(t['start'])}] {t['speaker']}: {t['text']}\n")

    minutes = (time.time() - started) / 60
    print(f"done in {minutes:.1f} minutes: {len(turns)} turns", flush=True)
    print(f"  {out_txt}\n  {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
