"""Frozen IID observation-noise interface shared by training and evaluation."""
from pathlib import Path
import json
import numpy as np
SPEC_PATH = Path(__file__).resolve().parent / "noise_spec.json"
SPEC = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
def make_noise_rng(noise_seed, episode_or_case_id):
    return np.random.default_rng(np.random.SeedSequence([int(noise_seed), int(episode_or_case_id)]))
def corrupt_observation(raw, rng, level="N0"):
    out = np.asarray(raw, dtype=np.float32).copy()
    factor = SPEC["noise_levels"][level] if isinstance(level, str) else float(level)
    if factor:
        sigma = np.asarray(SPEC["base_sigma_by_index"],dtype=np.float64) * factor
        out[..., :24] += rng.normal(0.,sigma,size=out[..., :24].shape).astype(np.float32)
        for index in SPEC["postprocessing"]["distance_indices"]:
            out[...,index] = np.maximum(out[...,index],0.)
    return out
