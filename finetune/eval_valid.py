"""Score a SAM Audio model on the stem-separation validation set, locally (MPS) or on a GPU.

The validation set is the 20 snippets of magenta-realtime-offline/stem_data.py
(VALIDATION): one stem of one 10 s window each, read from VALIDATION_AUDIO as
<window>/mixture.flac and <window>/<stem>.flac. The prompt is the stem's
original name ("drum set"), lower-cased.

SAM Audio is mono: the mixture is downmixed, and the mono output is scored on
both channels against the stereo stem with the same metrics as the Magenta
RealTime runs (log-mel distance, SI-SDR). Reference points per snippet: the
mixture untouched, and the real stem through SAM Audio's codec alone.

    finetune/download_weights.sh
    uv run finetune/eval_valid.py --run small_t5 --model finetune/outputs/weights/sam-audio-small --t5 finetune/outputs/weights/t5-base
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
MAGENTA_OFFLINE = HERE.parent.parent / "magenta-realtime-offline"
sys.path.insert(0, str(MAGENTA_OFFLINE))

from stem_data import VALIDATION, prompt_for, scores, write_flac  # noqa: E402

from sam_audio import SamAudioModelTextOnlyOptimized, SAMAudioProcessor  # noqa: E402

VALIDATION_AUDIO = MAGENTA_OFFLINE / "outputs" / "validation_audio"
NOISE_SEED = 0


def stereo(mono: np.ndarray) -> np.ndarray:
    return np.repeat(mono[:, None], 2, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="facebook/sam-audio-small", help="Hugging Face repository, or a folder with config.json and checkpoint.pt")
    parser.add_argument("--t5", default=None, help="Folder with the T5 text encoder, to load it from disk (see download_weights.sh)")
    parser.add_argument("--run", required=True, help="Name of the output folder under finetune/outputs/eval/")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda")
    args = parser.parse_args()
    out_dir = HERE / "outputs" / "eval" / args.run

    started = time.monotonic()
    processor = SAMAudioProcessor.from_pretrained(args.model)
    overrides = {"transformer": {"use_sageattention": False}}
    if args.t5 is not None:
        overrides["text_encoder"] = {"name": args.t5}
    model = SamAudioModelTextOnlyOptimized.from_pretrained(args.model, **overrides)
    model = model.to(args.device).eval()
    transformer_weights = sum(p.numel() for p in model.transformer.parameters())
    print(f"Loaded {args.model} on {args.device} in {time.monotonic() - started:.0f} s; transformer {transformer_weights / 1e6:.0f}M weights")

    rows = []
    for snippet in tqdm(VALIDATION, desc="snippets", unit="snippet"):
        window = VALIDATION_AUDIO / snippet.window
        mixture, sample_rate = sf.read(window / "mixture.flac", dtype="float32", always_2d=True)
        reference, _ = sf.read(window / f"{snippet.stem}.flac", dtype="float32", always_2d=True)
        assert sample_rate == model.sample_rate, sample_rate
        prompt = prompt_for(snippet.stem).lower()

        batch = processor(descriptions=[prompt], audios=[torch.from_numpy(mixture.mean(axis=1))[None]]).to(args.device)
        frames = int(batch.sizes[0])
        # The model's input is three equal blocks per frame: the noisy latents of target and
        # residual side by side, a zero block, and the mixture latents twice.
        noise = torch.randn(1, frames, model.proj.in_features // 3, generator=torch.Generator().manual_seed(NOISE_SEED))
        step_started = time.monotonic()
        with torch.inference_mode():
            result = model.separate(batch, noise=noise.to(args.device), predict_spans=False, reranking_candidates=1)
            seconds = time.monotonic() - step_started
            output = result.target[0].float().cpu().numpy().reshape(-1)
            mono_reference = torch.from_numpy(reference.mean(axis=1))[None, None].to(args.device)
            codec_only = model.audio_codec.decode(model.audio_codec(mono_reference)).float().cpu().numpy().reshape(-1)

        length = min(len(reference), len(output), len(codec_only))
        write_flac(out_dir / snippet.window / f"{snippet.stem}.flac", stereo(output[:length]))
        row = {"window": snippet.window, "stem": snippet.stem, "prompt": prompt, "seconds": seconds}
        for name, estimate in (("model", stereo(output)), ("mixture", mixture), ("codec", stereo(codec_only))):
            for metric, value in scores(reference[:length], estimate[:length]).items():
                row[f"{metric}_{name}"] = value
        rows.append(row)

    metrics = [f"{metric}_{name}" for metric in ("mel", "si_sdr") for name in ("model", "mixture", "codec")]
    mean = {metric: float(np.mean([row[metric] for row in rows])) for metric in metrics}
    (out_dir / "results.json").write_text(json.dumps({"model": args.model, "rows": rows, "mean": mean}, indent=1))

    print(f"\n{'stem':28s} {'mel':>6s} {'mel mix':>8s} {'mel codec':>10s} {'si-sdr':>7s} {'s':>5s}  window")
    for row in rows:
        print(f"{row['prompt']:28s} {row['mel_model']:6.1f} {row['mel_mixture']:8.1f} {row['mel_codec']:10.1f} {row['si_sdr_model']:7.1f} {row['seconds']:5.1f}  {row['window'][:44]}")
    print(f"{'MEAN':28s} {mean['mel_model']:6.1f} {mean['mel_mixture']:8.1f} {mean['mel_codec']:10.1f} {mean['si_sdr_model']:7.1f}")
    print(f"SI-SDR: mixture untouched {mean['si_sdr_mixture']:.1f} dB, codec only {mean['si_sdr_codec']:.1f} dB. Audio in {out_dir}")


if __name__ == "__main__":
    main()
