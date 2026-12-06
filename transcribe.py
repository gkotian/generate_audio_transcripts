# /// script
# dependencies = [
#   "faster-whisper==1.2.1",
#   "av==18.1.1",
#   "ctranslate2==4.9.2",
#   "tqdm==4.70.1",
#   "nvidia-cublas-cu12==12.9.3.13",
#   "nvidia-cudnn-cu12==9.29.0.40",
# ]
# ///

import shutil
import subprocess
import sys
import time
from pathlib import Path

from faster_whisper import WhisperModel
from tqdm import tqdm


def fmt_ts(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def get_duration_seconds(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(result.stdout.strip())


def main() -> int:
    if len(sys.argv) < 2:
        print(f"usage: {sys.argv[0]} /path/to/audio-file", file=sys.stderr)
        return 2

    audio = Path(sys.argv[1]).expanduser().resolve()
    if not audio.exists():
        print(f"error: file not found: {audio}", file=sys.stderr)
        return 1

    out_txt = audio.with_name(f"{audio.stem}.transcript.txt")
    total_duration = get_duration_seconds(audio)

    print("loading model...", flush=True)
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")

    print(f"starting transcription: {audio}", flush=True)
    print(f"transcript output: {out_txt}", flush=True)
    print(f"audio duration: {fmt_ts(total_duration)}", flush=True)

    start_time = time.time()
    segments, info = model.transcribe(
        str(audio),
        beam_size=5,
        vad_filter=True,
        word_timestamps=False,
    )

    print(
        f"detected language={info.language} probability={info.language_probability:.4f}",
        flush=True,
    )

    term_width = shutil.get_terminal_size((120, 20)).columns
    pbar = tqdm(
        total=total_duration,
        unit="s",
        dynamic_ncols=True,
        ncols=min(term_width, 140),
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}s [{elapsed}<{remaining}]",
    )

    segment_count = 0
    last_end = 0.0

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(f"# source={audio}\n")
        f.write(f"# language={info.language} probability={info.language_probability:.4f}\n\n")

        for seg in segments:
            segment_count += 1
            text = seg.text.strip()
            f.write(f"[{seg.start:8.2f} --> {seg.end:8.2f}] {text}\n")
            f.flush()

            advance = max(0.0, seg.end - last_end)
            if advance:
                pbar.update(advance)
                last_end = seg.end

            pbar.set_postfix_str(fmt_ts(seg.end))

    if last_end < total_duration:
        pbar.update(total_duration - last_end)
    pbar.close()

    elapsed = time.time() - start_time
    print(
        f"done: wrote {out_txt} with {segment_count} segments in {elapsed/60:.1f} minutes",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
