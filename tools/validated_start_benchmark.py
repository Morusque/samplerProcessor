"""
Benchmark zone start detection (start/end refinement) against validated ADV presets.

For each zone of a validated preset, the validated SampleStart is the reference.
Two scenarios are measured:
- "preroll": the analysed slice starts `--preroll-ms` before the validated start
  (bounded by the end of the previous material), like a rough split zone.
- "tight": the analysed slice starts exactly at the validated start, so the attack
  sits at the very beginning of the slice. A good detector must not cut it.

Errors are detected - validated, in milliseconds (negative = earlier than validated).
"""
import argparse
import importlib.util
import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "sampler_adv_processor.py"
SPEC = importlib.util.spec_from_file_location("sampler_adv_processor", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

ADV_DIR = ROOT / "testPresets01 Project" / "adv presets"


def detect_start(samples):
    start, _end = MODULE.AudioAnalysis.detect_activity_bounds(samples, release_threshold=0.0005)
    return int(start)


def percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def zone_cases(adv_path, preroll_ms, cache):
    model = MODULE.SamplerAdvModel(MODULE.AdvCodec.load(adv_path), source_path=adv_path)
    zones = []
    for index in range(model.zone_count()):
        zone = model.get_zone(index)
        try:
            audio = cache.get_zone_audio(model, zone)
        except Exception:
            continue
        zones.append((index, audio))

    by_file = {}
    for index, audio in zones:
        by_file.setdefault(str(audio.sample_path), []).append((index, audio))

    for _path, items in by_file.items():
        for index, audio in items:
            full = audio.audio
            start, end = int(audio.zone_start), int(audio.zone_end)
            if end - start < MODULE.MIN_ZONE_ANALYSIS_SAMPLES:
                continue
            # Previous material: the latest zone end at or before this start, in the same file.
            previous_end = max([int(other.zone_end) for _i, other in items if int(other.zone_end) <= start] + [0])
            preroll = int(audio.sample_rate * preroll_ms / 1000.0)
            yield {
                "zone": index,
                "sample_rate": audio.sample_rate,
                "full": full,
                "start": start,
                "end": end,
                "preroll_start": max(previous_end, start - preroll),
            }


def evaluate_preset(adv_path, preroll_ms, detector):
    cache = MODULE.ZoneAudioCache()
    rows = {"preroll": [], "tight": []}
    for case in zone_cases(adv_path, preroll_ms, cache):
        sr = case["sample_rate"]
        for scenario, slice_start in (("preroll", case["preroll_start"]), ("tight", case["start"])):
            samples = case["full"][slice_start:case["end"]]
            detected = slice_start + detector(samples)
            rows[scenario].append({"zone": case["zone"], "error_ms": (detected - case["start"]) * 1000.0 / sr})
    return rows


def summarize(errors):
    abs_errors = [abs(e) for e in errors]
    return {
        "n": len(errors),
        "median_ms": statistics.median(errors) if errors else None,
        "median_abs_ms": statistics.median(abs_errors) if errors else None,
        "p90_abs_ms": percentile(abs_errors, 90),
        "late_gt_2ms": sum(1 for e in errors if e > 2.0),
        "early_gt_20ms": sum(1 for e in errors if e < -20.0),
    }


def run(names, preroll_ms, detector=detect_start):
    results = []
    for name in names:
        rows = evaluate_preset(ADV_DIR / name, preroll_ms, detector)
        results.append({
            "preset": name,
            "preroll": summarize([r["error_ms"] for r in rows["preroll"]]),
            "tight": summarize([r["error_ms"] for r in rows["tight"]]),
            "worst_tight": sorted(rows["tight"], key=lambda r: -r["error_ms"])[:3],
        })
    return results


def format_summary(label, s):
    if not s["n"]:
        return "{}: no zones".format(label)
    return "{}: n={n} median={median_ms:+.1f}ms |med|={median_abs_ms:.1f} p90={p90_abs_ms:.1f} late>2ms={late_gt_2ms} early>20ms={early_gt_20ms}".format(label, **s)


def main():
    parser = argparse.ArgumentParser(description="Benchmark zone start detection against validated ADV presets.")
    parser.add_argument("--preset", action="append", default=[], help="Preset filename inside testPresets01 Project/adv presets. Can be repeated.")
    parser.add_argument("--preroll-ms", type=float, default=300.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    names = args.preset or sorted(p.name for p in ADV_DIR.glob("*.adv"))
    results = run(names, args.preroll_ms)
    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return
    for r in results:
        print(r["preset"])
        print("  " + format_summary("preroll", r["preroll"]))
        print("  " + format_summary("tight  ", r["tight"]))


if __name__ == "__main__":
    main()
