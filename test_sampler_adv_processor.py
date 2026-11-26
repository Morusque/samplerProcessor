import importlib.util
import copy
import tempfile
import unittest
import wave
import statistics
from pathlib import Path
from types import SimpleNamespace


MODULE_PATH = Path(__file__).with_name("sampler_adv_processor.py")
SPEC = importlib.util.spec_from_file_location("sampler_adv_processor", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FakeVelocityModel:
    def __init__(self, amplitudes):
        self.zones = []
        self.audio_map = {}
        for index, amplitude in enumerate(amplitudes):
            zone = {
                "RootKey": str(60 + index),
                "KeyRange": {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"},
                "SelectorRange": {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"},
                "VelocityRange": {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"},
            }
            self.zones.append(zone)
            samples = MODULE.np.concatenate([
                MODULE.np.zeros(800, dtype=MODULE.np.float32),
                MODULE.np.full(2400, amplitude, dtype=MODULE.np.float32),
                MODULE.np.zeros(400, dtype=MODULE.np.float32),
            ])
            self.audio_map[id(zone)] = SimpleNamespace(samples=samples, sample_rate=48000)

    def zone_count(self):
        return len(self.zones)

    def get_zone(self, index):
        return self.zones[index]

    def read_range(self, zone, tag):
        values = zone[tag]
        return dict(values)

    def write_range(self, zone, tag, vals):
        zone[tag] = dict(vals)


class FakeVelocityAudioCache:
    def __init__(self, model):
        self.model = model

    def get_zone_audio(self, _model, zone):
        return self.model.audio_map[id(zone)]


class FakeRangeModel:
    def __init__(self, ranges):
        self.zones = []
        for index, (key_range, velocity_range, selector_range) in enumerate(ranges):
            zone = {
                "RootKey": str(60 + index),
                "KeyRange": dict(key_range),
                "VelocityRange": dict(velocity_range),
                "SelectorRange": dict(selector_range),
            }
            self.zones.append(zone)

    def zone_count(self):
        return len(self.zones)

    def get_zone(self, index):
        return self.zones[index]

    def read_range(self, zone, tag):
        return dict(zone[tag])

    def write_range(self, zone, tag, vals):
        zone[tag] = dict(vals)

    def refresh(self):
        pass

    def validate_range(self, vals, lo, hi):
        mn = MODULE.clamp_int(vals["min"], lo, hi)
        mx = MODULE.clamp_int(vals["max"], lo, hi)
        xmn = MODULE.clamp_int(vals["xfade_min"], lo, hi)
        xmx = MODULE.clamp_int(vals["xfade_max"], lo, hi)
        if mn > mx:
            mn, mx = mx, mn
        xmn = max(mn, min(xmn, mx))
        xmx = max(mn, min(xmx, mx))
        return {
            "min": str(mn),
            "max": str(mx),
            "xfade_min": str(xmn),
            "xfade_max": str(xmx),
        }


class FakeSortableModel:
    def __init__(self, zone_specs):
        self.zones = []
        for spec in zone_specs:
            self.zones.append({
                "Name": spec.get("name", ""),
                "RootKey": str(spec.get("root_key", 60)),
                "SampleStart": str(spec.get("sample_start", 0)),
                "KeyRange": dict(spec.get("key_range", {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"})),
                "VelocityRange": dict(spec.get("velocity_range", {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"})),
                "SelectorRange": dict(spec.get("selector_range", {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"})),
                "_sample_path": spec.get("sample_path", ""),
                "_relative_path": spec.get("relative_path", ""),
            })

    def zone_count(self):
        return len(self.zones)

    def get_zone(self, index):
        return self.zones[index]

    def read_range(self, zone, tag):
        return dict(zone[tag])

    def write_range(self, zone, tag, vals):
        zone[tag] = dict(vals)

    def reorder_zones(self, ordered_indices):
        self.zones = [self.zones[i] for i in ordered_indices]

    def extract_sample_path(self, zone):
        return zone.get("_sample_path", ""), zone.get("_relative_path", "")

    def refresh(self):
        pass


class FakeMidiModel:
    def __init__(self, zone_specs, round_robin=False, round_robin_mode="0"):
        self.zones = []
        self.audio_map = {}
        for index, spec in enumerate(zone_specs):
            zone = {
                "Name": spec.get("name", "zone{}".format(index)),
                "RootKey": str(spec.get("root_key", 60)),
                "KeyRange": dict(spec.get("key_range", {"min": "60", "max": "60", "xfade_min": "60", "xfade_max": "60"})),
                "VelocityRange": dict(spec.get("velocity_range", {"min": "100", "max": "100", "xfade_min": "100", "xfade_max": "100"})),
                "SelectorRange": dict(spec.get("selector_range", {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"})),
                "SustainLoop": dict(spec.get("sustain_loop", {"start": "0", "end": "1000", "mode": "0", "crossfade": "0", "detune": "0"})),
                "ReleaseLoop": dict(spec.get("release_loop", {"start": "0", "end": "1000", "mode": "0", "crossfade": "0", "detune": "0"})),
            }
            self.zones.append(zone)
            self.audio_map[id(zone)] = SimpleNamespace(
                zone_start=int(spec.get("zone_start", 0)),
                zone_end=int(spec.get("zone_end", 1000)),
                sample_rate=int(spec.get("sample_rate", 48000)),
            )
        self.summary = {
            "round_robin": "true" if round_robin else "false",
            "round_robin_mode": str(round_robin_mode),
        }

    def zone_count(self):
        return len(self.zones)

    def get_zone(self, index):
        return self.zones[index]

    def read_range(self, zone, tag):
        return dict(zone[tag])

    def read_loop(self, zone, tag):
        return dict(zone[tag])

    def read_global_summary(self):
        return dict(self.summary)


class FakeMidiAudioCache:
    def __init__(self, model):
        self.model = model

    def get_zone_audio(self, _model, zone):
        return self.model.audio_map[id(zone)]


def make_loop_node(tag, start, end, mode="0", crossfade="0", detune="0"):
    loop = MODULE.ET.Element(tag)
    for child_tag, value in (
        ("Start", start),
        ("End", end),
        ("Mode", mode),
        ("Crossfade", crossfade),
        ("Detune", detune),
    ):
        node = MODULE.ET.SubElement(loop, child_tag)
        node.set("Value", str(value))
    return loop


def make_fake_zone_with_loops(sample_count):
    zone = MODULE.ET.Element("MultiSamplePart")
    for tag, value in (
        ("Name", "loop-zone"),
        ("RootKey", "60"),
        ("SampleStart", "0"),
        ("SampleEnd", str(sample_count)),
    ):
        node = MODULE.ET.SubElement(zone, tag)
        node.set("Value", str(value))

    zone.append(make_loop_node("SustainLoop", 0, 1))
    zone.append(make_loop_node("ReleaseLoop", 0, 1))
    return zone


class FakeLoopModel:
    def __init__(self, samples):
        self.zone = make_fake_zone_with_loops(len(samples))
        self.audio = SimpleNamespace(
            samples=samples,
            sample_rate=48000,
            zone_start=0,
            zone_end=len(samples),
        )

    def zone_count(self):
        return 1

    def get_zone(self, index):
        if index != 0:
            raise IndexError(index)
        return self.zone

    def read_loop(self, zone, tag):
        loop = MODULE.child(zone, tag)
        return {
            "start": MODULE.get_value(loop, "Start", ""),
            "end": MODULE.get_value(loop, "End", ""),
            "mode": MODULE.get_value(loop, "Mode", ""),
            "crossfade": MODULE.get_value(loop, "Crossfade", ""),
            "detune": MODULE.get_value(loop, "Detune", ""),
        }

    def write_loop(self, zone, tag, vals):
        loop = MODULE.child(zone, tag)
        MODULE.set_value(loop, "Start", vals["start"])
        MODULE.set_value(loop, "End", vals["end"])
        MODULE.set_value(loop, "Mode", vals["mode"])
        MODULE.set_value(loop, "Crossfade", vals["crossfade"])
        MODULE.set_value(loop, "Detune", vals["detune"])

    def clamp_loops_to_sample_bounds(self, zone):
        sample_start = int(float(MODULE.get_value(zone, "SampleStart", "0")))
        sample_end = int(float(MODULE.get_value(zone, "SampleEnd", "0")))
        for loop_tag in ("SustainLoop", "ReleaseLoop"):
            loop = MODULE.child(zone, loop_tag)
            start_node = MODULE.child(loop, "Start")
            end_node = MODULE.child(loop, "End")
            start_value = max(sample_start, min(int(float(start_node.attrib["Value"])), sample_end - 1))
            end_value = max(sample_start + 1, min(int(float(end_node.attrib["Value"])), sample_end))
            if start_value >= end_value:
                start_value = max(sample_start, end_value - 1)
            start_node.set("Value", str(start_value))
            end_node.set("Value", str(end_value))


class FakeLoopAudioCache:
    def __init__(self, model):
        self.model = model

    def get_zone_audio(self, _model, _zone):
        return self.model.audio


class FakeVar:
    def __init__(self, value=None):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class FakeNormalizeModel:
    def __init__(self, samples, volume="1.0"):
        self.zone = MODULE.ET.Element("MultiSamplePart")
        for tag, value in (
            ("Name", "normalize-zone"),
            ("Volume", volume),
            ("SampleStart", "0"),
            ("SampleEnd", str(len(samples))),
        ):
            node = MODULE.ET.SubElement(self.zone, tag)
            node.set("Value", str(value))
        self.audio = SimpleNamespace(
            samples=samples,
            sample_rate=48000,
            zone_start=0,
            zone_end=len(samples),
        )

    def zone_count(self):
        return 1

    def get_zone(self, index):
        if index != 0:
            raise IndexError(index)
        return self.zone


class FakeMultiNormalizeModel:
    def __init__(self, sample_sets, volume="1.0"):
        self.zones = []
        self.audio_map = {}
        for index, samples in enumerate(sample_sets):
            zone = MODULE.ET.Element("MultiSamplePart")
            for tag, value in (
                ("Name", "normalize-zone-{}".format(index)),
                ("Volume", volume),
                ("SampleStart", "0"),
                ("SampleEnd", str(len(samples))),
            ):
                node = MODULE.ET.SubElement(zone, tag)
                node.set("Value", str(value))
            self.zones.append(zone)
            self.audio_map[id(zone)] = SimpleNamespace(
                samples=samples,
                sample_rate=48000,
                zone_start=0,
                zone_end=len(samples),
            )

    def zone_count(self):
        return len(self.zones)

    def get_zone(self, index):
        return self.zones[index]


class FakeNormalizeAudioCache:
    def __init__(self, model):
        self.model = model

    def get_zone_audio(self, _model, _zone):
        if hasattr(self.model, "audio_map"):
            return self.model.audio_map[id(_zone)]
        return self.model.audio


def write_test_wav(path, frame_count=256, sample_rate=48000):
    path = Path(path)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"\x00\x00" * frame_count)


class SamplerAdvProcessorTests(unittest.TestCase):
    def approved_preset_paths(self):
        root = Path(__file__).with_name("testPresets01 Project") / "adv presets"
        return sorted(root.glob("*.adv"))

    def split_detection_metrics(self, model, sample_data, sample_rate, mode):
        zone_starts = [
            int(MODULE.parse_number_from_text(MODULE.get_value(model.get_zone(i), "SampleStart", "0"), 0))
            for i in range(model.zone_count())
        ]
        zone_ends = [
            int(MODULE.parse_number_from_text(MODULE.get_value(model.get_zone(i), "SampleEnd", "0"), 0))
            for i in range(model.zone_count())
        ]
        zone_start = min(zone_starts)
        zone_end = max(zone_ends)
        samples = sample_data[zone_start:zone_end]
        if mode == "gate":
            onsets = MODULE.AudioAnalysis.detect_gate_onsets(
                samples,
                sample_rate,
                sensitivity=float(MODULE.DEFAULT_GATE_SPLIT_SENSITIVITY),
                min_duration_samples=int(MODULE.DEFAULT_GATE_SPLIT_MIN_DURATION),
                profile_compression_pct=float(MODULE.DEFAULT_GATE_PROFILE_COMPRESSION),
                stop_hysteresis_pct=float(MODULE.DEFAULT_GATE_STOP_HYSTERESIS_PCT),
                start_placement=MODULE.DEFAULT_GATE_START_PLACEMENT,
            )
        else:
            onsets = MODULE.AudioAnalysis.detect_onsets(
                samples,
                sample_rate,
                sensitivity=float(MODULE.DEFAULT_DETECTION_SPLIT_SENSITIVITY),
                min_duration_samples=int(MODULE.DEFAULT_DETECTION_SPLIT_MIN_DURATION),
                profile_compression_pct=float(MODULE.DEFAULT_DETECTION_PROFILE_COMPRESSION),
            )

        predicted = [zone_start + int(onset) for onset in onsets]
        manual = sorted(set(zone_starts))
        remaining = predicted[:]
        errors = []
        for manual_start in manual:
            if not remaining:
                break
            best = min(range(len(remaining)), key=lambda idx: abs(remaining[idx] - manual_start))
            errors.append(remaining.pop(best) - manual_start)
        abs_median = statistics.median([abs(err) for err in errors]) if errors else float("inf")
        return {
            "count_error": abs(len(predicted) - len(manual)),
            "abs_median_error": float(abs_median),
        }

    def load_model(self, filename):
        path = Path(__file__).with_name(filename)
        if not path.exists():
            if filename == "test02.adv":
                return self.build_test02_model()
            if filename == "test03.adv":
                path = Path(__file__).with_name("test01.adv")
        tree = MODULE.AdvCodec.load(path)
        return MODULE.SamplerAdvModel(tree, source_path=path)

    def build_test02_model(self):
        base_path = Path(__file__).with_name("test01.adv")
        tree = MODULE.AdvCodec.load(base_path)
        model = MODULE.SamplerAdvModel(tree, source_path=base_path)
        first_zone = model.get_zone(0)
        root_keys = ("48", "66", "72")
        container = model.sample_parts_container()
        while model.zone_count() > 1:
            container.remove(model.get_zone(model.zone_count() - 1))
            model.refresh()
        for _ in range(len(root_keys) - 1):
            container.append(copy.deepcopy(first_zone))
        model.refresh()
        for index, root_key in enumerate(root_keys):
            zone = model.get_zone(index)
            MODULE.set_value(zone, "RootKey", root_key)
            model.write_range(zone, "KeyRange", {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"})
            model.write_range(zone, "VelocityRange", {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"})
            model.write_range(zone, "SelectorRange", {"min": "0", "max": "0", "xfade_min": "0", "xfade_max": "0"})
        return model

    def test_adv_roundtrip_preserves_zone_count(self):
        model = self.load_model("test01.adv")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "roundtrip.adv"
            MODULE.AdvCodec.write(model.tree, out_path)
            reloaded = MODULE.SamplerAdvModel(MODULE.AdvCodec.load(out_path), source_path=out_path)

        self.assertEqual(reloaded.zone_count(), 1)
        self.assertEqual(reloaded.read_zone_summary(0)["name"], "testSample01")

    def test_hardcoded_scratch_defaults_match_typical_values(self):
        model = MODULE.SamplerAdvModel(MODULE.AdvCodec.load_default_scaffold())
        MODULE.apply_hardcoded_scratch_preset_defaults(model)

        self.assertEqual(model.zone_count(), 1)
        self.assertEqual(model.read_global_summary()["voices"], "32")
        self.assertEqual(MODULE.get_value_by_path(model.root, "Player/InterpolationMode"), "1")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Volume"), "-12")
        self.assertEqual(MODULE.find_first_value_node_by_tag(model.root, "UserName").attrib.get("Value"), "")
        self.assertEqual(model.read_global_summary()["round_robin"], "false")
        self.assertEqual(model.read_global_summary()["env_attack_ms"], "0.2")

    def test_create_model_from_audio_file_uses_hardcoded_scratch_defaults(self):
        gui = MODULE.SamplerAdvGui.__new__(MODULE.SamplerAdvGui)
        gui.model = None
        gui.adv_path = None

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "fresh.wav"
            write_test_wav(wav_path, frame_count=512, sample_rate=44100)

            MODULE.SamplerAdvGui.create_model_from_audio_file(gui, wav_path)

        self.assertIsNotNone(gui.model)
        self.assertEqual(gui.model.zone_count(), 1)
        self.assertEqual(gui.model.read_global_summary()["voices"], "32")
        self.assertEqual(MODULE.get_value_by_path(gui.model.root, "Player/InterpolationMode"), "1")
        self.assertEqual(MODULE.find_first_value_node_by_tag(gui.model.root, "UserName").attrib.get("Value"), "fresh")
        zone = gui.model.get_zone(0)
        self.assertEqual(MODULE.get_value(zone, "Name", ""), "fresh")
        self.assertEqual(MODULE.get_value(zone, "SampleStart", ""), "0")
        self.assertEqual(MODULE.get_value(zone, "SampleEnd", ""), "511")
        self.assertEqual(MODULE.get_value(zone, "SustainLoop/End", ""), "511")
        self.assertEqual(MODULE.get_value(zone, "ReleaseLoop/End", ""), "511")
        self.assertEqual(MODULE.get_value(zone, "SampleRef/DefaultDuration", ""), "512")
        self.assertEqual([child.tag for child in gui.model.root], ["MultiSampler"])
        self.assertIsNone(gui.model.root.find("MultiSampler/AuxEnv/Slot/Value/SimplerAuxEnvelope"))
        self.assertIsNone(gui.model.root.find("MultiSampler/Pitch/Envelope/Slot/Value/SimplerPitchEnvelope"))
        self.assertIsNone(gui.model.root.find("MultiSampler/Player/SubOsc/Slot/Value/SimplerSubOsc"))
        self.assertIsNone(gui.model.root.find("MultiSampler/Filter/Slot/Value/SimplerFilter"))
        self.assertIsNone(gui.model.root.find("MultiSampler/AuxLfos.0/Slot/Value/SimplerAuxLfo"))

    def test_templates_ignore_zone_specific_state(self):
        gui = MODULE.SamplerAdvGui.__new__(MODULE.SamplerAdvGui)
        gui.zone_vars = {"name": FakeVar("zone-a"), "root_key": FakeVar("60")}
        gui.range_vars = {"key_min": FakeVar("0")}
        gui.loop_vars = {"sustain_start": FakeVar("10")}
        gui.template_comments_var = FakeVar("keep me")
        gui.global_vars = {"param_split_mode": FakeVar("gate"), "pitch_transpose_key": FakeVar("0")}
        gui.global_update = {"split_zones": FakeVar(False), "pitch_transpose_key": FakeVar(False)}
        gui.processing_update = {"split_zones": FakeVar(False)}
        gui._set_split_mode_visibility = lambda: None
        gui._refresh_visibility_rules = lambda: None
        gui.schedule_waveform_refresh = lambda: None

        data = MODULE.SamplerAdvGui.collect_template(gui)
        self.assertNotIn("zone_values", data)
        self.assertNotIn("range_values", data)
        self.assertNotIn("loop_values", data)
        self.assertEqual(data.get("comments"), "keep me")

        MODULE.SamplerAdvGui.apply_template(
            gui,
            {
                "comments": "useful for recorder fixes",
                "zone_values": {"name": "zone-b", "root_key": "72"},
                "range_values": {"key_min": "24"},
                "loop_values": {"sustain_start": "999"},
                "global_values": {"param_split_mode": "detection", "pitch_transpose_key": "12"},
                "global_update": {"pitch_transpose_key": True},
                "processing_update": {"split_zones": True},
            },
        )

        self.assertEqual(gui.zone_vars["name"].get(), "zone-a")
        self.assertEqual(gui.zone_vars["root_key"].get(), "60")
        self.assertEqual(gui.range_vars["key_min"].get(), "0")
        self.assertEqual(gui.loop_vars["sustain_start"].get(), "10")
        self.assertEqual(gui.template_comments_var.get(), "useful for recorder fixes")
        self.assertEqual(gui.global_vars["param_split_mode"].get(), "detect")
        self.assertEqual(gui.global_vars["pitch_transpose_key"].get(), "12")
        self.assertTrue(gui.global_update["pitch_transpose_key"].get())
        self.assertTrue(gui.processing_update["split_zones"].get())

    def test_scratch_audio_preset_synthesized_nodes_stay_under_multisampler(self):
        model = MODULE.SamplerAdvModel(MODULE.AdvCodec.load_default_scaffold())
        model.apply_global_values(
            {
                "param_lfo_manual::AuxLfos.0/Slot/Value/SimplerAuxLfo/Frequency": "6.25",
                "param_lfo_value::MidiCtrl.7/Feedback": "1",
                "param_filter_manual::Filter/Slot/Value/SimplerFilter/Freq": "987.6",
                "param_filter_manual::Shaper/Slot/Value/SimplerShaper/Amount": "23",
                "param_aux_env_manual::AuxEnv/Slot/Value/SimplerAuxEnvelope/AttackTime": "12.5",
                "param_pitch_env_manual::Pitch/Envelope/Slot/Value/SimplerPitchEnvelope/Amount": "-7",
                "param_sub_osc_manual::Player/SubOsc/Slot/Value/SimplerSubOsc/Type": "5",
            },
            {
                "param_lfo_manual::AuxLfos.0/Slot/Value/SimplerAuxLfo/Frequency": True,
                "param_lfo_value::MidiCtrl.7/Feedback": True,
                "param_filter_manual::Filter/Slot/Value/SimplerFilter/Freq": True,
                "param_filter_manual::Shaper/Slot/Value/SimplerShaper/Amount": True,
                "param_aux_env_manual::AuxEnv/Slot/Value/SimplerAuxEnvelope/AttackTime": True,
                "param_pitch_env_manual::Pitch/Envelope/Slot/Value/SimplerPitchEnvelope/Amount": True,
                "param_sub_osc_manual::Player/SubOsc/Slot/Value/SimplerSubOsc/Type": True,
            },
        )

        self.assertEqual([child.tag for child in model.root], ["MultiSampler"])
        self.assertIsNone(model.root.find("Lfo"))
        self.assertIsNone(model.root.find("AuxEnv"))
        self.assertIsNone(model.root.find("Pitch"))
        self.assertIsNone(model.root.find("Player"))
        self.assertIsNotNone(model.root.find("MultiSampler/Lfo"))
        self.assertIsNotNone(model.root.find("MultiSampler/AuxEnv"))
        self.assertIsNotNone(model.root.find("MultiSampler/Pitch"))
        self.assertIsNotNone(model.root.find("MultiSampler/Player"))

    def test_spread_key_zones_legacy_one_note_per_key_maps_to_interval_mode(self):
        model = FakeRangeModel([
            ({"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"},
             {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"},
             {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"}),
            ({"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"},
             {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"},
             {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"}),
            ({"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"},
             {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"},
             {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"}),
        ])
        for index, zone in enumerate(model.zones):
            zone["RootKey"] = str(70 + index)

        MODULE.SamplerProcessors.spread_key_zones(
            model,
            {"param_key_spread_mode": "one note per key", "param_key_spread_first_note": "60"},
        )

        ranges = [model.read_range(zone, "KeyRange") for zone in model.zones]
        self.assertEqual(ranges[0]["min"], "0")
        self.assertEqual(ranges[0]["max"], "60")
        self.assertEqual(ranges[1]["min"], "61")
        self.assertEqual(ranges[1]["max"], "61")
        self.assertEqual(ranges[2]["min"], "62")
        self.assertEqual(ranges[2]["max"], "127")

    def test_waveform_display_points_switches_to_samples_when_zoomed_in(self):
        np = MODULE.np
        kind, columns = MODULE.waveform_display_points(np.sin(np.arange(10000) / 10.0), 500)
        self.assertEqual(kind, "columns")
        self.assertEqual(len(columns), 500)
        self.assertTrue(all(mn <= mx for _x, mn, mx in columns))

        kind, points = MODULE.waveform_display_points(np.array([0.0, 0.5, -0.5, 0.25]), 300)
        self.assertEqual(kind, "samples")
        self.assertEqual([x for x, _v in points], [0.0, 100.0, 200.0, 300.0])
        self.assertEqual([v for _x, v in points], [0.0, 0.5, -0.5, 0.25])

    def test_zoomed_view_goes_down_to_min_samples_and_stays_in_bounds(self):
        start, end = 0, 1_000_000
        for _ in range(200):
            start, end = MODULE.zoomed_view(start, end, 1_000_000, 0.5, 0.8)
        self.assertEqual(end - start, MODULE.WAVEFORM_MIN_VIEW_SAMPLES)
        self.assertAlmostEqual((start + end) / 2.0, 500_000, delta=MODULE.WAVEFORM_MIN_VIEW_SAMPLES)

        # Zooming in at the far left keeps the left edge in place.
        start, end = MODULE.zoomed_view(0, 1000, 1_000_000, 0.0, 0.5)
        self.assertEqual((start, end), (0, 500))
        # Zooming out past the file length shows the whole file.
        self.assertEqual(MODULE.zoomed_view(100, 900, 1000, 0.5, 10.0), (0, 1000))

    def test_panned_view_moves_by_a_fraction_and_clamps(self):
        self.assertEqual(MODULE.panned_view(1000, 2000, 10000, +1), (1200, 2200))
        self.assertEqual(MODULE.panned_view(1000, 2000, 10000, -1), (800, 1800))
        self.assertEqual(MODULE.panned_view(100, 1100, 10000, -1), (0, 1000))
        self.assertEqual(MODULE.panned_view(8900, 9900, 10000, +1), (9000, 10000))

    def test_duration_text_to_beats_handles_units_and_raw_numbers(self):
        self.assertEqual(MODULE.duration_text_to_beats("2 bar(s)"), 8.0)
        self.assertEqual(MODULE.duration_text_to_beats("3 beat(s)"), 3.0)
        self.assertEqual(MODULE.duration_text_to_beats("1.5"), 1.5)
        self.assertEqual(MODULE.duration_text_to_beats("2 unknown"), 2.0)

    def test_grid_end_after_percent_is_relative_to_spacing(self):
        # 120 BPM at 48 kHz: one beat = 24000 samples, one bar = 96000 samples.
        step, duration = MODULE.grid_step_and_duration_samples(48000, 120.0, "1", "bar(s)", "50", "%")
        self.assertEqual(step, 96000)
        self.assertEqual(duration, 48000)
        step, duration = MODULE.grid_step_and_duration_samples(48000, 120.0, "1", "bar(s)", "3", "beat(s)")
        self.assertEqual((step, duration), (96000, 72000))
        with self.assertRaises(ValueError):
            MODULE.grid_step_and_duration_samples(48000, 120.0, "1", "bar(s)", "0", "%")

    def test_grid_split_with_percent_end_after_gives_contiguous_zones(self):
        model = self.load_model("test01.adv")
        MODULE.SamplerProcessors.split_selected_zone_by_grid(
            model,
            0,
            {
                "param_grid_tempo": "100",
                "param_grid_every_number": "1",
                "param_grid_every_unit": "bar(s)",
                "param_grid_end_after_number": "100",
                "param_grid_end_after_unit": "%",
            },
        )
        zones = [model.get_zone(i) for i in range(model.zone_count())]
        self.assertGreater(len(zones), 1)
        for previous, current in zip(zones[:-1], zones[1:-1]):
            prev_start = int(float(MODULE.get_value(previous, "SampleStart", "0")))
            prev_end = int(float(MODULE.get_value(previous, "SampleEnd", "0")))
            next_start = int(float(MODULE.get_value(current, "SampleStart", "0")))
            # 100% of the spacing: each zone lasts exactly one grid step.
            self.assertEqual(prev_end - prev_start, next_start - prev_start)

    def test_scratch_preset_defaults_keep_volume_envelope_loop_off(self):
        model = MODULE.SamplerAdvModel(MODULE.AdvCodec.load_default_scaffold())
        MODULE.apply_hardcoded_scratch_preset_defaults(model)
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Envelope/LoopMode"), "0")

    def test_snap_start_to_zero_crossing_prefers_earlier_crossing(self):
        values = MODULE.np.array([0.5, 0.4, -0.2, -0.6, -0.8, -0.7, 0.3, 0.9])
        # Index 4 is mid-negative: nearest earlier crossing is between 1 (0.4) and 2 (-0.2) -> 2.
        self.assertEqual(MODULE.AudioAnalysis.snap_start_to_zero_crossing(values, 4, 10), 2)
        # Already on a crossing: unchanged.
        self.assertEqual(MODULE.AudioAnalysis.snap_start_to_zero_crossing(values, 6, 10), 6)
        # Window of 2 misses the earlier crossing: falls back to the forward one (5 -> 6, 0.3 closer to zero).
        self.assertEqual(MODULE.AudioAnalysis.snap_start_to_zero_crossing(values, 4, 2), 6)
        # Window of 1 reaches no crossing either way: unchanged.
        self.assertEqual(MODULE.AudioAnalysis.snap_start_to_zero_crossing(values, 4, 1), 4)
        # No crossing at all: unchanged.
        self.assertEqual(MODULE.AudioAnalysis.snap_start_to_zero_crossing(MODULE.np.ones(8), 3, 10), 3)

    def test_set_manual_value_also_updates_live9_default_automation_event(self):
        model = self.load_model("test01.adv")
        MODULE.ensure_manual_group_template(model.root, "AuxLfos.0/Slot/Value/SimplerAuxLfo")
        holder = MODULE.find_node_by_path(model.multisampler, "AuxLfos.0/IsOn")
        automation = MODULE.ET.SubElement(holder, "ArrangerAutomation")
        events = MODULE.ET.SubElement(automation, "Events")
        event = MODULE.ET.SubElement(events, "BoolEvent")
        event.set("Time", "-63072000")
        event.set("Value", "true")

        MODULE.set_manual_value_by_path(model.multisampler, "AuxLfos.0/IsOn", "false")
        self.assertEqual(MODULE.get_manual_value_by_path(model.multisampler, "AuxLfos.0/IsOn"), "false")
        self.assertEqual(event.get("Value"), "false")

        # Real automation (several events) is left alone.
        second = MODULE.ET.SubElement(events, "BoolEvent")
        second.set("Time", "4")
        second.set("Value", "true")
        MODULE.set_manual_value_by_path(model.multisampler, "AuxLfos.0/IsOn", "true")
        self.assertEqual((event.get("Value"), second.get("Value")), ("false", "true"))

    def test_grid_split_count_matches_expected(self):
        model = self.load_model("test01.adv")

        count = MODULE.SamplerProcessors.split_selected_zone_by_grid(
            model,
            0,
            {
                "param_grid_tempo": "100",
                "param_grid_every_number": "1",
                "param_grid_every_unit": "bar(s)",
                "param_grid_end_after_number": "3",
                "param_grid_end_after_unit": "beat(s)",
            },
        )

        self.assertEqual(count, 38)
        self.assertEqual(model.zone_count(), 38)

    def test_run_enabled_processors_grid_splits_all_zones(self):
        model = self.load_model("test02.adv")

        count = MODULE.SamplerProcessors.run_enabled_processors(
            model,
            None,
            {
                "param_split_mode": "grid",
                "param_grid_tempo": "100",
                "param_grid_every_number": "1",
                "param_grid_every_unit": "bar(s)",
                "param_grid_end_after_number": "3",
                "param_grid_end_after_unit": "beat(s)",
            },
            {"split_zones": True},
        )

        self.assertEqual(count, 114)
        self.assertEqual(model.zone_count(), 114)

    def test_spread_around_root_updates_expected_ranges(self):
        model = self.load_model("test02.adv")

        count = MODULE.SamplerProcessors.spread_around_root(model)
        self.assertEqual(count, 3)

        ranges = [model.read_range(model.get_zone(i), "KeyRange") for i in range(model.zone_count())]
        self.assertEqual(ranges[0]["min"], "0")
        self.assertEqual(ranges[0]["max"], "57")
        self.assertEqual(ranges[1]["min"], "58")
        self.assertEqual(ranges[1]["max"], "69")
        self.assertEqual(ranges[2]["min"], "70")
        self.assertEqual(ranges[2]["max"], "127")

    def test_spread_evenly_updates_expected_ranges(self):
        model = self.load_model("test02.adv")

        count = MODULE.SamplerProcessors.spread_evenly(model, key_min=24, key_max=95)
        self.assertEqual(count, 3)

        ranges = [model.read_range(model.get_zone(i), "KeyRange") for i in range(model.zone_count())]
        self.assertEqual((ranges[0]["min"], ranges[0]["max"]), ("24", "47"))
        self.assertEqual((ranges[1]["min"], ranges[1]["max"]), ("48", "71"))
        self.assertEqual((ranges[2]["min"], ranges[2]["max"]), ("72", "95"))

    def test_full_key_ranges_write_same_span_to_every_zone(self):
        model = self.load_model("test02.adv")

        count = MODULE.SamplerProcessors.spread_key_zones(
            model,
            {"param_key_spread_mode": "full", "param_key_range_min": "12", "param_key_range_max": "96"},
        )

        self.assertEqual(count, 3)
        ranges = [model.read_range(model.get_zone(i), "KeyRange") for i in range(model.zone_count())]
        self.assertTrue(all((vals["min"], vals["max"], vals["xfade_min"], vals["xfade_max"]) == ("12", "96", "12", "96") for vals in ranges))

    def test_spread_one_note_per_key_updates_expected_ranges(self):
        model = self.load_model("test02.adv")

        count = MODULE.SamplerProcessors.spread_one_note_per_key(model)
        self.assertEqual(count, 3)

        ranges = [model.read_range(model.get_zone(i), "KeyRange") for i in range(model.zone_count())]
        roots = [MODULE.get_value(model.get_zone(i), "RootKey", "") for i in range(model.zone_count())]
        self.assertEqual((ranges[0]["min"], ranges[0]["max"]), (roots[0], roots[0]))
        self.assertEqual((ranges[1]["min"], ranges[1]["max"]), (roots[1], roots[1]))
        self.assertEqual((ranges[2]["min"], ranges[2]["max"]), (roots[2], roots[2]))

    def test_spread_first_note_interval_updates_expected_ranges(self):
        model = self.load_model("test02.adv")

        count = MODULE.SamplerProcessors.spread_first_note_interval(model, first_note=36, interval=12)
        self.assertEqual(count, 3)

        ranges = [model.read_range(model.get_zone(i), "KeyRange") for i in range(model.zone_count())]
        self.assertEqual((ranges[0]["min"], ranges[0]["max"]), ("0", "42"))
        self.assertEqual((ranges[1]["min"], ranges[1]["max"]), ("43", "54"))
        self.assertEqual((ranges[2]["min"], ranges[2]["max"]), ("55", "127"))

    def test_spread_first_note_interval_repeat_count_repeats_centers(self):
        full_velocity = {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"}
        full_selector = {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"}
        model = FakeRangeModel([
            ({"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"}, full_velocity, full_selector),
            ({"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"}, full_velocity, full_selector),
            ({"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"}, full_velocity, full_selector),
            ({"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"}, full_velocity, full_selector),
        ])

        count = MODULE.SamplerProcessors.spread_first_note_interval(model, first_note=36, interval=12, repeat_count=2)
        self.assertEqual(count, 4)

        ranges = [model.read_range(model.get_zone(i), "KeyRange") for i in range(model.zone_count())]
        self.assertEqual((ranges[0]["min"], ranges[0]["max"]), ("0", "42"))
        self.assertEqual((ranges[1]["min"], ranges[1]["max"]), ("0", "42"))
        self.assertEqual((ranges[2]["min"], ranges[2]["max"]), ("43", "127"))
        self.assertEqual((ranges[3]["min"], ranges[3]["max"]), ("43", "127"))

    def test_velocity_distribution_linear_ranges(self):
        model = self.load_model("test02.adv")

        count = MODULE.SamplerProcessors.distribute_velocity_by_play_area(model, gamma=1.0)
        self.assertEqual(count, 3)

        ranges = [model.read_range(model.get_zone(i), "VelocityRange") for i in range(model.zone_count())]
        self.assertEqual((ranges[0]["min"], ranges[0]["max"]), ("1", "42"))
        self.assertEqual((ranges[1]["min"], ranges[1]["max"]), ("43", "85"))
        self.assertEqual((ranges[2]["min"], ranges[2]["max"]), ("86", "127"))

    def test_velocity_ranges_from_scores_uses_detected_gaps(self):
        ranges = MODULE.SamplerProcessors.velocity_ranges_from_scores([0.1, 0.3, 0.8])
        self.assertEqual(ranges, [(1, 18), (19, 82), (83, 127)])

    def test_spread_velocity_single_zone_covers_full_range(self):
        model = FakeVelocityModel([0.15])
        zone = model.get_zone(0)
        model.write_range(zone, "VelocityRange", {"min": "40", "max": "50", "xfade_min": "40", "xfade_max": "50"})

        count = MODULE.SamplerProcessors.distribute_velocity_by_play_area(model, gamma=1.0)

        self.assertEqual(count, 1)
        vel = model.read_range(zone, "VelocityRange")
        self.assertEqual((vel["min"], vel["max"]), ("1", "127"))

    def test_detect_velocity_assigns_lower_ranges_to_quieter_zones(self):
        model = FakeVelocityModel([0.15, 0.35, 0.75])
        audio_cache = FakeVelocityAudioCache(model)

        count = MODULE.SamplerProcessors.detect_velocity_by_play_area(model, audio_cache)

        self.assertEqual(count, 3)
        ranges = [model.read_range(model.get_zone(i), "VelocityRange") for i in range(model.zone_count())]
        self.assertEqual(ranges[0]["min"], "1")
        self.assertEqual(ranges[2]["max"], "127")
        self.assertEqual(int(ranges[0]["max"]) + 1, int(ranges[1]["min"]))
        self.assertEqual(int(ranges[1]["max"]) + 1, int(ranges[2]["min"]))
        self.assertLess(int(ranges[0]["max"]), int(ranges[1]["max"]))
        self.assertLess(int(ranges[1]["max"]), int(ranges[2]["max"]))

    def test_detect_velocity_single_zone_covers_full_range(self):
        model = FakeVelocityModel([0.15])
        zone = model.get_zone(0)
        model.write_range(zone, "VelocityRange", {"min": "40", "max": "50", "xfade_min": "40", "xfade_max": "50"})
        audio_cache = FakeVelocityAudioCache(model)

        count = MODULE.SamplerProcessors.detect_velocity_by_play_area(model, audio_cache)

        self.assertEqual(count, 1)
        vel = model.read_range(zone, "VelocityRange")
        self.assertEqual((vel["min"], vel["max"]), ("1", "127"))

    def test_sort_velocity_spreads_ranges_by_detected_loudness_order(self):
        model = FakeVelocityModel([0.75, 0.15, 0.35])
        audio_cache = FakeVelocityAudioCache(model)

        count = MODULE.SamplerProcessors.sort_velocity_by_play_area(model, audio_cache, gamma=1.0)

        self.assertEqual(count, 3)
        ranges = [model.read_range(model.get_zone(i), "VelocityRange") for i in range(model.zone_count())]
        self.assertEqual((ranges[1]["min"], ranges[1]["max"]), ("1", "42"))
        self.assertEqual((ranges[2]["min"], ranges[2]["max"]), ("43", "85"))
        self.assertEqual((ranges[0]["min"], ranges[0]["max"]), ("86", "127"))

    def test_sort_velocity_single_zone_covers_full_range(self):
        model = FakeVelocityModel([0.15])
        zone = model.get_zone(0)
        model.write_range(zone, "VelocityRange", {"min": "40", "max": "50", "xfade_min": "40", "xfade_max": "50"})
        audio_cache = FakeVelocityAudioCache(model)

        count = MODULE.SamplerProcessors.sort_velocity_by_play_area(model, audio_cache, gamma=1.0)

        self.assertEqual(count, 1)
        vel = model.read_range(zone, "VelocityRange")
        self.assertEqual((vel["min"], vel["max"]), ("1", "127"))

    def test_sort_velocity_round_robin_assigns_selector_alternatives(self):
        model = FakeVelocityModel([0.80, 0.10, 0.40, 0.20])
        audio_cache = FakeVelocityAudioCache(model)

        count = MODULE.SamplerProcessors.sort_velocity_round_robin_by_play_area(
            model,
            audio_cache,
            alternatives=2,
            gamma=1.0,
        )

        self.assertEqual(count, 4)
        ranges = [model.read_range(model.get_zone(i), "VelocityRange") for i in range(model.zone_count())]
        selectors = [model.read_range(model.get_zone(i), "SelectorRange") for i in range(model.zone_count())]
        # Zones sharing a velocity layer keep one VelocityRange so Ableton's native
        # Sampler round-robin can cycle between them; SelectorRange/chain is left
        # untouched (the dedicated "Chain ranges" mapping owns that).
        self.assertEqual((ranges[1]["min"], ranges[1]["max"]), ("1", "64"))
        self.assertEqual((ranges[3]["min"], ranges[3]["max"]), ("1", "64"))
        self.assertEqual((ranges[2]["min"], ranges[2]["max"]), ("65", "127"))
        self.assertEqual((ranges[0]["min"], ranges[0]["max"]), ("65", "127"))
        self.assertTrue(all((selector["min"], selector["max"]) == ("0", "127") for selector in selectors))

    def test_sort_velocity_round_robin_one_alternative_matches_plain_sort(self):
        model = FakeVelocityModel([0.75, 0.15, 0.35])
        for zone in model.zones:
            zone["SelectorRange"] = {"min": "10", "max": "20", "xfade_min": "10", "xfade_max": "20"}
        audio_cache = FakeVelocityAudioCache(model)

        count = MODULE.SamplerProcessors.sort_velocity_round_robin_by_play_area(
            model,
            audio_cache,
            alternatives=1,
            gamma=1.0,
        )

        self.assertEqual(count, 3)
        ranges = [model.read_range(model.get_zone(i), "VelocityRange") for i in range(model.zone_count())]
        selectors = [model.read_range(model.get_zone(i), "SelectorRange") for i in range(model.zone_count())]
        self.assertEqual((ranges[1]["min"], ranges[1]["max"]), ("1", "42"))
        self.assertEqual((ranges[2]["min"], ranges[2]["max"]), ("43", "85"))
        self.assertEqual((ranges[0]["min"], ranges[0]["max"]), ("86", "127"))
        self.assertTrue(all((selector["min"], selector["max"]) == ("10", "20") for selector in selectors))

    def test_apply_gamma_to_existing_velocity_ranges_reshapes_in_place(self):
        model = FakeVelocityModel([0.1, 0.2, 0.3, 0.4])
        existing = [("1", "32"), ("33", "64"), ("65", "96"), ("97", "127")]
        for zone, (mn, mx) in zip(model.zones, existing):
            model.write_range(zone, "VelocityRange", {"min": mn, "max": mx, "xfade_min": mn, "xfade_max": mx})

        count = MODULE.SamplerProcessors.apply_gamma_to_existing_velocity_ranges(model, gamma=2.0)

        self.assertEqual(count, 4)
        ranges = [model.read_range(model.get_zone(i), "VelocityRange") for i in range(model.zone_count())]
        # gamma > 1 gives higher velocities more range: zones shrink near the
        # bottom and grow near the top, but stay contiguous across 1..127 and
        # keep their original order/count.
        self.assertEqual((ranges[0]["min"], ranges[0]["max"]), ("1", "8"))
        self.assertEqual((ranges[1]["min"], ranges[1]["max"]), ("9", "32"))
        self.assertEqual((ranges[2]["min"], ranges[2]["max"]), ("33", "73"))
        self.assertEqual((ranges[3]["min"], ranges[3]["max"]), ("74", "127"))

    def test_apply_gamma_to_existing_velocity_ranges_skips_single_zone_groups(self):
        model = FakeVelocityModel([0.1])
        original = model.read_range(model.get_zone(0), "VelocityRange")

        count = MODULE.SamplerProcessors.apply_gamma_to_existing_velocity_ranges(model, gamma=2.0)

        self.assertEqual(count, 0)
        self.assertEqual(model.read_range(model.get_zone(0), "VelocityRange"), original)

    def test_full_velocity_and_chain_ranges_write_same_span_to_every_zone(self):
        model = FakeRangeModel([
            (
                {"min": "60", "max": "60", "xfade_min": "60", "xfade_max": "60"},
                {"min": "10", "max": "20", "xfade_min": "10", "xfade_max": "20"},
                {"min": "0", "max": "10", "xfade_min": "0", "xfade_max": "10"},
            ),
            (
                {"min": "62", "max": "62", "xfade_min": "62", "xfade_max": "62"},
                {"min": "30", "max": "40", "xfade_min": "30", "xfade_max": "40"},
                {"min": "20", "max": "30", "xfade_min": "20", "xfade_max": "30"},
            ),
        ])

        count = MODULE.SamplerProcessors.run_enabled_processors(
            model,
            None,
            {
                "param_velocity_range_method": "full",
                "param_velocity_range_min": "7",
                "param_velocity_range_max": "120",
                "param_chain_range_method": "full",
                "param_chain_range_min": "2",
                "param_chain_range_max": "99",
            },
            {"velocity_range_mapping": True, "chain_range_mapping": True},
        )

        self.assertEqual(count, 4)
        self.assertEqual([model.read_range(model.get_zone(i), "VelocityRange") for i in range(model.zone_count())], [
            {"min": "7", "max": "120", "xfade_min": "7", "xfade_max": "120"},
            {"min": "7", "max": "120", "xfade_min": "7", "xfade_max": "120"},
        ])
        self.assertEqual([model.read_range(model.get_zone(i), "SelectorRange") for i in range(model.zone_count())], [
            {"min": "2", "max": "99", "xfade_min": "2", "xfade_max": "99"},
            {"min": "2", "max": "99", "xfade_min": "2", "xfade_max": "99"},
        ])

    def test_split_boundaries_from_onsets_can_skip_first_lead_in_zone(self):
        onsets = [1000, 3000, 5000]

        with_first = MODULE.SamplerProcessors.split_boundaries_from_onsets(
            0,
            7000,
            onsets,
            500,
            include_first_zone=True,
        )
        without_first = MODULE.SamplerProcessors.split_boundaries_from_onsets(
            0,
            7000,
            onsets,
            500,
            include_first_zone=False,
        )

        self.assertEqual(with_first, [(0, 1000), (1000, 3000), (3000, 5000), (5000, 7000)])
        self.assertEqual(without_first, [(1000, 3000), (3000, 5000), (5000, 7000)])

    def test_filtered_split_markers_merges_manual_additions_and_exclusions(self):
        markers = [1000, 3000, 5000]
        params = {
            "manual_split_additions": {0: {"detection": {2000}}},
            "manual_split_exclusions": {0: {"detection": {3000}}},
        }

        result = MODULE.SamplerProcessors.filtered_split_markers(markers, params, 0, "detection")

        self.assertEqual(result, [1000, 2000, 5000])

    def test_filtered_split_markers_addition_does_not_duplicate_existing_marker(self):
        markers = [1000, 3000]
        params = {"manual_split_additions": {0: {"detection": {1000}}}}

        result = MODULE.SamplerProcessors.filtered_split_markers(markers, params, 0, "detection")

        self.assertEqual(result, [1000, 3000])

    def test_filtered_split_markers_with_no_manual_state_returns_markers_unchanged(self):
        markers = [1000, 3000]

        result = MODULE.SamplerProcessors.filtered_split_markers(markers, {}, 0, "detection")

        self.assertEqual(result, [1000, 3000])

    def test_crossfade_between_zones_expands_key_ranges_around_boundaries(self):
        full_velocity = {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"}
        full_selector = {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"}
        model = FakeRangeModel([
            ({"min": "0", "max": "57", "xfade_min": "0", "xfade_max": "57"}, full_velocity, full_selector),
            ({"min": "58", "max": "69", "xfade_min": "58", "xfade_max": "69"}, full_velocity, full_selector),
            ({"min": "70", "max": "127", "xfade_min": "70", "xfade_max": "127"}, full_velocity, full_selector),
        ])

        count = MODULE.SamplerProcessors.crossfade_between_zones(
            model,
            {"param_zone_crossfade_mode": "notes", "param_zone_crossfade_amount": "50"},
        )

        self.assertEqual(count, 3)
        ranges = [model.read_range(model.get_zone(i), "KeyRange") for i in range(model.zone_count())]
        self.assertEqual(ranges[0], {"min": "0", "max": "60", "xfade_min": "0", "xfade_max": "54"})
        self.assertEqual(ranges[1], {"min": "55", "max": "72", "xfade_min": "61", "xfade_max": "66"})
        self.assertEqual(ranges[2], {"min": "67", "max": "127", "xfade_min": "73", "xfade_max": "127"})

    def test_crossfade_between_zones_supports_steps_unit(self):
        full_velocity = {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"}
        full_selector = {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"}
        model = FakeRangeModel([
            ({"min": "0", "max": "39", "xfade_min": "0", "xfade_max": "39"}, full_velocity, full_selector),
            ({"min": "40", "max": "79", "xfade_min": "40", "xfade_max": "79"}, full_velocity, full_selector),
        ])

        count = MODULE.SamplerProcessors.crossfade_between_zones(
            model,
            {"param_zone_crossfade_mode": "notes", "param_zone_crossfade_amount": "8", "param_zone_crossfade_unit": "steps"},
        )

        self.assertEqual(count, 2)
        ranges = [model.read_range(model.get_zone(i), "KeyRange") for i in range(model.zone_count())]
        self.assertEqual(ranges[0], {"min": "0", "max": "43", "xfade_min": "0", "xfade_max": "35"})
        self.assertEqual(ranges[1], {"min": "36", "max": "79", "xfade_min": "44", "xfade_max": "79"})

    def test_chain_mode_assigns_selector_ranges_by_key_and_velocity_area(self):
        full_key = {"min": "60", "max": "72", "xfade_min": "60", "xfade_max": "72"}
        full_velocity = {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"}
        full_selector = {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"}
        model = FakeRangeModel([
            (full_key, full_velocity, full_selector),
            (full_key, full_velocity, full_selector),
            (full_key, full_velocity, full_selector),
        ])

        count = MODULE.SamplerProcessors.chain_by_play_area(model)

        self.assertEqual(count, 3)
        ranges = [model.read_range(model.get_zone(i), "SelectorRange") for i in range(model.zone_count())]
        self.assertEqual(ranges[0], {"min": "0", "max": "42", "xfade_min": "0", "xfade_max": "42"})
        self.assertEqual(ranges[1], {"min": "43", "max": "84", "xfade_min": "43", "xfade_max": "84"})
        self.assertEqual(ranges[2], {"min": "85", "max": "127", "xfade_min": "85", "xfade_max": "127"})

    def test_extend_key_ranges_only_fills_uncovered_gaps(self):
        full_velocity = {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"}
        full_selector = {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"}
        model = FakeRangeModel([
            ({"min": "20", "max": "30", "xfade_min": "20", "xfade_max": "30"}, full_velocity, full_selector),
            ({"min": "40", "max": "50", "xfade_min": "40", "xfade_max": "50"}, full_velocity, full_selector),
            ({"min": "45", "max": "60", "xfade_min": "45", "xfade_max": "60"}, full_velocity, full_selector),
        ])

        count = MODULE.SamplerProcessors.spread_key_zones(model, {"param_key_spread_mode": "extend"})

        self.assertEqual(count, 3)
        ranges = [model.read_range(model.get_zone(i), "KeyRange") for i in range(model.zone_count())]
        self.assertEqual(ranges[0], {"min": "0", "max": "35", "xfade_min": "0", "xfade_max": "35"})
        self.assertEqual(ranges[1], {"min": "36", "max": "50", "xfade_min": "36", "xfade_max": "50"})
        self.assertEqual(ranges[2], {"min": "45", "max": "127", "xfade_min": "45", "xfade_max": "127"})

    def test_extend_velocity_and_chain_ranges_fill_gaps_by_area(self):
        full_key = {"min": "60", "max": "72", "xfade_min": "60", "xfade_max": "72"}
        selector_a = {"min": "0", "max": "0", "xfade_min": "0", "xfade_max": "0"}
        selector_b = {"min": "8", "max": "8", "xfade_min": "8", "xfade_max": "8"}
        velocity_a = {"min": "20", "max": "30", "xfade_min": "20", "xfade_max": "30"}
        velocity_b = {"min": "50", "max": "60", "xfade_min": "50", "xfade_max": "60"}
        velocity_model = FakeRangeModel([
            (full_key, velocity_a, selector_a),
            (full_key, velocity_b, selector_a),
            (full_key, velocity_a, selector_b),
        ])

        velocity_count = MODULE.SamplerProcessors.extend_range_gaps(
            velocity_model,
            "VelocityRange",
            1,
            127,
            grouping_fields=("KeyRange", "SelectorRange"),
        )

        self.assertEqual(velocity_count, 3)
        self.assertEqual(velocity_model.read_range(velocity_model.get_zone(0), "VelocityRange"), {"min": "1", "max": "40", "xfade_min": "1", "xfade_max": "40"})
        self.assertEqual(velocity_model.read_range(velocity_model.get_zone(1), "VelocityRange"), {"min": "41", "max": "127", "xfade_min": "41", "xfade_max": "127"})
        self.assertEqual(velocity_model.read_range(velocity_model.get_zone(2), "VelocityRange"), {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"})

        chain_model = FakeRangeModel([
            (full_key, velocity_a, selector_a),
            (full_key, velocity_b, selector_a),
            (full_key, velocity_a, selector_b),
        ])
        chain_count = MODULE.SamplerProcessors.extend_range_gaps(
            chain_model,
            "SelectorRange",
            0,
            127,
            grouping_fields=("KeyRange", "VelocityRange"),
        )

        self.assertEqual(chain_count, 3)
        self.assertEqual(chain_model.read_range(chain_model.get_zone(0), "SelectorRange"), {"min": "0", "max": "4", "xfade_min": "0", "xfade_max": "4"})
        self.assertEqual(chain_model.read_range(chain_model.get_zone(1), "SelectorRange"), {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"})
        self.assertEqual(chain_model.read_range(chain_model.get_zone(2), "SelectorRange"), {"min": "5", "max": "127", "xfade_min": "5", "xfade_max": "127"})

    def test_auto_volume_velocity_scale_sets_global_amount_from_average_layers(self):
        model = self.load_model("test02.adv")

        count = MODULE.SamplerProcessors.auto_volume_velocity_scale(model)

        self.assertEqual(count, 1)
        self.assertAlmostEqual(float(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/VolumeVelScale")), 1.0 / 3.0, places=6)

    def test_sort_zones_reorders_with_successive_criteria(self):
        model = FakeSortableModel([
            {
                "name": "zone-a",
                "root_key": 60,
                "key_range": {"min": "10", "max": "20", "xfade_min": "10", "xfade_max": "20"},
                "velocity_range": {"min": "40", "max": "50", "xfade_min": "40", "xfade_max": "50"},
                "selector_range": {"min": "10", "max": "20", "xfade_min": "10", "xfade_max": "20"},
                "sample_path": "zeta.wav",
            },
            {
                "name": "zone-b",
                "root_key": 60,
                "key_range": {"min": "0", "max": "9", "xfade_min": "0", "xfade_max": "9"},
                "velocity_range": {"min": "80", "max": "90", "xfade_min": "80", "xfade_max": "90"},
                "selector_range": {"min": "0", "max": "9", "xfade_min": "0", "xfade_max": "9"},
                "sample_path": "beta.wav",
            },
            {
                "name": "zone-c",
                "root_key": 60,
                "key_range": {"min": "10", "max": "20", "xfade_min": "10", "xfade_max": "20"},
                "velocity_range": {"min": "10", "max": "20", "xfade_min": "10", "xfade_max": "20"},
                "selector_range": {"min": "0", "max": "9", "xfade_min": "0", "xfade_max": "9"},
                "sample_path": "alpha.wav",
            },
        ])

        count = MODULE.SamplerProcessors.sort_zones(
            model,
            {
                "param_sort_zones_1": "keys",
                "param_sort_zones_2": "velocity",
                "param_sort_zones_3": "file name",
            },
        )

        self.assertEqual(count, 3)
        self.assertEqual([zone["Name"] for zone in model.zones], ["zone-b", "zone-c", "zone-a"])

    def test_sort_zones_supports_sample_start_timing(self):
        model = FakeSortableModel([
            {"name": "zone-a", "sample_start": 3000},
            {"name": "zone-b", "sample_start": 1000},
            {"name": "zone-c", "sample_start": 2000},
        ])

        count = MODULE.SamplerProcessors.sort_zones(
            model,
            {
                "param_sort_zones_1": "start timing in audio file",
                "param_sort_zones_2": "none",
                "param_sort_zones_3": "none",
            },
        )

        self.assertEqual(count, 3)
        self.assertEqual([zone["Name"] for zone in model.zones], ["zone-b", "zone-c", "zone-a"])

    def test_filename_mapping_applies_p_v_c_d_tokens(self):
        model = FakeSortableModel([
            {
                "name": "zone-a",
                "root_key": 60,
                "key_range": {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"},
                "velocity_range": {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"},
                "selector_range": {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"},
                "sample_path": "pad P064 extra V110 foo C001 D-12.wav",
            }
        ])
        zone = model.get_zone(0)
        zone["Detune"] = "0"

        count = MODULE.SamplerProcessors.apply_filename_mapping(model)

        self.assertEqual(count, 1)
        self.assertEqual(zone["RootKey"], "64")
        self.assertEqual(zone["Detune"], "-12")
        self.assertEqual(model.read_range(zone, "VelocityRange"), {"min": "110", "max": "110", "xfade_min": "110", "xfade_max": "110"})
        self.assertEqual(model.read_range(zone, "SelectorRange"), {"min": "1", "max": "1", "xfade_min": "1", "xfade_max": "1"})

    def test_filename_mapping_uses_zone_name_when_paths_are_empty(self):
        model = FakeSortableModel([
            {
                "name": "hit p072 v090 c004 d+7",
                "root_key": 60,
                "key_range": {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"},
                "velocity_range": {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"},
                "selector_range": {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"},
                "sample_path": "",
                "relative_path": "",
            }
        ])
        zone = model.get_zone(0)
        zone["Detune"] = "0"

        count = MODULE.SamplerProcessors.apply_filename_mapping(model)

        self.assertEqual(count, 1)
        self.assertEqual(zone["RootKey"], "72")
        self.assertEqual(zone["Detune"], "7")
        self.assertEqual(model.read_range(zone, "VelocityRange")["min"], "90")
        self.assertEqual(model.read_range(zone, "SelectorRange")["min"], "4")

    def test_filename_mapping_clamps_values(self):
        model = FakeSortableModel([
            {
                "name": "zone-b",
                "root_key": 60,
                "key_range": {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"},
                "velocity_range": {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"},
                "selector_range": {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"},
                "sample_path": "pad p999 v999 c999 d-999.wav",
            }
        ])
        zone = model.get_zone(0)
        zone["Detune"] = "0"

        count = MODULE.SamplerProcessors.apply_filename_mapping(model)

        self.assertEqual(count, 1)
        self.assertEqual(zone["RootKey"], "127")
        self.assertEqual(zone["Detune"], "-50")
        self.assertEqual(model.read_range(zone, "VelocityRange")["min"], "127")
        self.assertEqual(model.read_range(zone, "SelectorRange")["min"], "127")

    def test_run_enabled_processors_routes_filename_mapping_per_field(self):
        model = FakeSortableModel([
            {
                "name": "sample P064 V110 C004 D-12",
                "root_key": 60,
                "key_range": {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"},
                "velocity_range": {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"},
                "selector_range": {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"},
            }
        ])
        zone = model.get_zone(0)
        zone["Detune"] = "0"

        MODULE.SamplerProcessors.run_enabled_processors(
            model,
            None,
            {
                "param_root_key_method": "from filename",
                "param_detune_method": "from filename",
                "param_velocity_range_method": "from filename",
                "param_chain_range_method": "spread",
            },
            {
                "pitch_detection_root": True,
                "pitch_detection_detune": True,
                "velocity_range_mapping": True,
                "chain_range_mapping": False,
            },
        )

        self.assertEqual(zone["RootKey"], "64")
        self.assertEqual(zone["Detune"], "-12")
        self.assertEqual(model.read_range(zone, "VelocityRange"), {"min": "110", "max": "110", "xfade_min": "110", "xfade_max": "110"})
        self.assertEqual(model.read_range(zone, "SelectorRange"), {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"})

    def test_filename_mapping_accepts_custom_prefixes(self):
        model = FakeSortableModel([
            {
                "name": "sample key064 vel110 chain04 fine-12",
                "root_key": 60,
                "key_range": {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"},
                "velocity_range": {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"},
                "selector_range": {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"},
            }
        ])
        zone = model.get_zone(0)
        zone["Detune"] = "0"

        count = MODULE.SamplerProcessors.apply_filename_mapping(
            model,
            {
                "param_filename_root_key_prefix": "key",
                "param_filename_velocity_prefix": "vel",
                "param_filename_chain_prefix": "chain",
                "param_filename_detune_prefix": "fine",
            },
        )

        self.assertEqual(count, 1)
        self.assertEqual(zone["RootKey"], "64")
        self.assertEqual(zone["Detune"], "-12")
        self.assertEqual(model.read_range(zone, "VelocityRange")["min"], "110")
        self.assertEqual(model.read_range(zone, "SelectorRange")["min"], "4")

    def test_run_enabled_processors_sets_fixed_detune(self):
        model = FakeSortableModel([
            {"name": "zone-a", "root_key": 60},
            {"name": "zone-b", "root_key": 62},
        ])
        for i in range(model.zone_count()):
            model.get_zone(i)["Detune"] = "0"

        count = MODULE.SamplerProcessors.run_enabled_processors(
            model,
            None,
            {"param_detune_method": "fixed value", "param_fixed_detune": "-18"},
            {"pitch_detection_detune": True},
        )

        self.assertEqual(count, 2)
        self.assertEqual([model.get_zone(i)["Detune"] for i in range(model.zone_count())], ["-18", "-18"])

    def test_generate_root_keys_interval_writes_rootkey_not_keyrange(self):
        model = FakeRangeModel([
            (
                {"min": "10", "max": "20", "xfade_min": "10", "xfade_max": "20"},
                {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"},
                {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"},
            ),
            (
                {"min": "30", "max": "40", "xfade_min": "30", "xfade_max": "40"},
                {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"},
                {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"},
            ),
        ])
        before_ranges = [model.read_range(model.get_zone(i), "KeyRange") for i in range(model.zone_count())]

        count = MODULE.SamplerProcessors.run_enabled_processors(
            model,
            None,
            {"param_root_key_method": "generate interval", "param_key_spread_first_note": "48", "param_key_spread_interval": "7", "param_key_spread_repeat_count": "1"},
            {"pitch_detection_root": True},
        )

        self.assertEqual(count, 2)
        self.assertEqual([model.get_zone(i)["RootKey"] for i in range(model.zone_count())], ["48", "55"])
        self.assertEqual([model.read_range(model.get_zone(i), "KeyRange") for i in range(model.zone_count())], before_ranges)

    @staticmethod
    def full_range_model(zone_count):
        full = {"min": "0", "max": "127", "xfade_min": "0", "xfade_max": "127"}
        velocity = {"min": "1", "max": "127", "xfade_min": "1", "xfade_max": "127"}
        return FakeRangeModel([(dict(full), dict(velocity), dict(full)) for _ in range(zone_count)])

    def test_interval_pattern_parsing_and_notes(self):
        self.assertEqual(MODULE.interval_pattern_from_text("7"), [7])
        self.assertEqual(MODULE.interval_pattern_from_text("+7 +5"), [7, 5])
        self.assertEqual(MODULE.interval_pattern_from_text("7,5"), [7, 5])
        self.assertEqual(MODULE.interval_pattern_from_text(""), [1])
        self.assertEqual(MODULE.interval_pattern_from_text("0"), [1])
        notes = [MODULE.interval_pattern_note(36, [7, 5], i) for i in range(6)]
        self.assertEqual(notes, [36, 43, 48, 55, 60, 67])  # C2 G2 C3 G3 C4 G4

    def test_generate_root_keys_interval_follows_pattern(self):
        model = self.full_range_model(6)
        MODULE.SamplerProcessors.run_enabled_processors(
            model,
            None,
            {"param_root_key_method": "generate interval", "param_key_spread_first_note": "36", "param_key_spread_interval": "+7 +5", "param_key_spread_repeat_count": "1"},
            {"pitch_detection_root": True},
        )
        self.assertEqual([model.get_zone(i)["RootKey"] for i in range(6)], ["36", "43", "48", "55", "60", "67"])

    def test_generate_root_keys_interval_pattern_with_repeat_count(self):
        model = self.full_range_model(4)
        MODULE.SamplerProcessors.generate_root_keys_interval(model, first_note=36, interval="7 5", repeat_count=2)
        self.assertEqual([model.get_zone(i)["RootKey"] for i in range(4)], ["36", "36", "43", "43"])

    def test_spread_first_note_interval_follows_pattern(self):
        model = self.full_range_model(3)
        MODULE.SamplerProcessors.spread_first_note_interval(model, first_note=36, interval="7 5")
        ranges = [model.read_range(model.get_zone(i), "KeyRange") for i in range(3)]
        # Centers 36, 43, 48: boundaries at the midpoints.
        self.assertEqual([(r["min"], r["max"]) for r in ranges], [("0", "39"), ("40", "45"), ("46", "127")])

    def range_model_with_roots(self, roots, velocity_ranges=None):
        model = self.full_range_model(len(roots))
        for i, root in enumerate(roots):
            model.get_zone(i)["RootKey"] = str(root)
            if velocity_ranges:
                lo, hi = velocity_ranges[i]
                model.get_zone(i)["VelocityRange"] = {"min": str(lo), "max": str(hi), "xfade_min": str(lo), "xfade_max": str(hi)}
        return model

    def key_ranges(self, model):
        return [(model.read_range(model.get_zone(i), "KeyRange")["min"], model.read_range(model.get_zone(i), "KeyRange")["max"]) for i in range(model.zone_count())]

    def test_one_sample_per_note_splits_shared_root(self):
        model = self.range_model_with_roots([60, 60, 64])
        MODULE.SamplerProcessors.spread_around_root_one_sample_per_note(model)
        self.assertEqual(self.key_ranges(model), [("0", "60"), ("61", "62"), ("63", "127")])

    def test_one_sample_per_note_pushes_following_zones(self):
        # 60, 60, 61: the second 60 takes 61, so the 61 zone is pushed to 62.
        model = self.range_model_with_roots([60, 60, 61])
        MODULE.SamplerProcessors.spread_around_root_one_sample_per_note(model)
        self.assertEqual(self.key_ranges(model), [("0", "60"), ("61", "61"), ("62", "127")])

    def test_one_sample_per_note_keeps_velocity_layers_on_the_same_note(self):
        model = self.range_model_with_roots([60, 60, 64, 64], velocity_ranges=[(1, 63), (64, 127), (1, 63), (64, 127)])
        MODULE.SamplerProcessors.spread_around_root_one_sample_per_note(model)
        self.assertEqual(self.key_ranges(model), [("0", "62"), ("0", "62"), ("63", "127"), ("63", "127")])

    def test_one_sample_per_note_pushes_down_at_top_of_keyboard(self):
        model = self.range_model_with_roots([127, 127, 127])
        MODULE.SamplerProcessors.spread_around_root_one_sample_per_note(model)
        self.assertEqual(self.key_ranges(model), [("0", "125"), ("126", "126"), ("127", "127")])

    def test_around_root_key_uses_one_sample_per_note_only_when_enabled(self):
        calls = []
        processors = MODULE.SamplerProcessors
        original_plain = processors.__dict__["spread_around_root"]
        original_unique = processors.__dict__["spread_around_root_one_sample_per_note"]
        processors.spread_around_root = staticmethod(lambda model, log_func=None: calls.append("plain") or 0)
        processors.spread_around_root_one_sample_per_note = staticmethod(lambda model, log_func=None: calls.append("unique") or 0)
        try:
            processors.spread_key_zones(None, {"param_key_spread_mode": "around RootKey"})
            processors.spread_key_zones(None, {"param_key_spread_mode": "around RootKey", "param_key_spread_one_sample_per_note": True})
        finally:
            processors.spread_around_root = original_plain
            processors.spread_around_root_one_sample_per_note = original_unique
        self.assertEqual(calls, ["plain", "unique"])

    def test_migrate_mapping_method_flags_maps_legacy_template_keys(self):
        global_vars = {
            "param_root_key_method": FakeVar("detect pitch"),
            "param_detune_method": FakeVar("detect pitch"),
            "param_key_range_method": FakeVar("around RootKey"),
            "param_velocity_range_method": FakeVar("spread"),
            "param_chain_range_method": FakeVar("spread"),
        }
        processing_update = {
            "pitch_detection_root": FakeVar(False),
            "pitch_detection_detune": FakeVar(False),
            "key_range_mapping": FakeVar(False),
            "velocity_range_mapping": FakeVar(False),
            "chain_range_mapping": FakeVar(False),
        }

        MODULE.migrate_mapping_method_flags(
            {
                "global_values": {
                    "param_key_spread_mode": "first note + interval",
                    "param_multiple_notes_mode": "sort velocity",
                },
                "processing_update": {
                    "filename_mapping": True,
                    "spread_root": True,
                    "multiple_notes_case": True,
                },
            },
            global_vars,
            processing_update,
        )

        self.assertTrue(processing_update["pitch_detection_root"].get())
        self.assertTrue(processing_update["pitch_detection_detune"].get())
        self.assertTrue(processing_update["key_range_mapping"].get())
        self.assertTrue(processing_update["velocity_range_mapping"].get())
        self.assertTrue(processing_update["chain_range_mapping"].get())
        self.assertEqual(global_vars["param_root_key_method"].get(), "generate interval")
        self.assertEqual(global_vars["param_detune_method"].get(), "from filename")
        self.assertEqual(global_vars["param_key_range_method"].get(), "around RootKey")
        self.assertEqual(global_vars["param_velocity_range_method"].get(), "sort by loudness")
        self.assertEqual(global_vars["param_chain_range_method"].get(), "from filename")

    def test_run_enabled_processors_spreads_key_before_velocity(self):
        model = self.load_model("test02.adv")

        count = MODULE.SamplerProcessors.run_enabled_processors(
            model,
            None,
            {"param_multiple_notes_mode": "spread velocity", "param_velocity_gamma": "1.0"},
            {"multiple_notes_case": True, "spread_root": True},
        )

        self.assertEqual(count, 6)
        vel_ranges = [model.read_range(model.get_zone(i), "VelocityRange") for i in range(model.zone_count())]
        key_ranges = [model.read_range(model.get_zone(i), "KeyRange") for i in range(model.zone_count())]
        self.assertEqual((vel_ranges[0]["min"], vel_ranges[0]["max"]), ("1", "127"))
        self.assertEqual((vel_ranges[1]["min"], vel_ranges[1]["max"]), ("1", "127"))
        self.assertEqual((vel_ranges[2]["min"], vel_ranges[2]["max"]), ("1", "127"))
        self.assertEqual((key_ranges[0]["min"], key_ranges[0]["max"]), ("0", "57"))
        self.assertEqual((key_ranges[1]["min"], key_ranges[1]["max"]), ("58", "69"))
        self.assertEqual((key_ranges[2]["min"], key_ranges[2]["max"]), ("70", "127"))

    def test_parse_offset_samples_supports_units(self):
        self.assertEqual(MODULE.AudioAnalysis.parse_offset_samples("250 ms", 48000, 10000), 12000)
        self.assertEqual(MODULE.AudioAnalysis.parse_offset_samples("-100 samples", 48000, 10000), -100)
        self.assertEqual(MODULE.AudioAnalysis.parse_offset_samples("10 %", 48000, 5000), 500)

    def test_parse_number_unit_samples_supports_beats(self):
        self.assertEqual(MODULE.AudioAnalysis.parse_number_unit_samples("250", "ms", 48000, 10000), 12000)
        self.assertEqual(MODULE.AudioAnalysis.parse_number_unit_samples("10", "%", 48000, 5000), 500)
        self.assertEqual(MODULE.AudioAnalysis.parse_number_unit_samples("2", "beat(s)", 48000, 5000, tempo_bpm="120"), 48000)

    def test_loop_mode_labels_match_validated_adv_values(self):
        self.assertEqual(MODULE.loop_mode_value_from_label("sustain", "on"), "0")
        self.assertEqual(MODULE.loop_mode_value_from_label("sustain", "loop"), "1")
        self.assertEqual(MODULE.loop_mode_value_from_label("sustain", "back and forth"), "2")
        self.assertEqual(MODULE.loop_mode_value_from_label("release", "on"), "0")
        self.assertEqual(MODULE.loop_mode_value_from_label("release", "loop"), "1")
        self.assertEqual(MODULE.loop_mode_value_from_label("release", "back-and-forth"), "2")
        self.assertEqual(MODULE.loop_mode_value_from_label("release", "off"), "3")
        self.assertEqual(MODULE.loop_mode_value_from_label("sustain", "forward"), "1")
        self.assertEqual(MODULE.loop_mode_value_from_label("release", "forward"), "1")
        self.assertEqual(MODULE.loop_mode_label_from_value("sustain", "0"), "on")
        self.assertEqual(MODULE.loop_mode_label_from_value("sustain", "1"), "loop")
        self.assertEqual(MODULE.loop_mode_label_from_value("sustain", "2"), "back-and-forth")
        self.assertEqual(MODULE.loop_mode_label_from_value("release", "0"), "on")
        self.assertEqual(MODULE.loop_mode_label_from_value("release", "1"), "loop")
        self.assertEqual(MODULE.loop_mode_label_from_value("release", "2"), "back-and-forth")
        self.assertEqual(MODULE.loop_mode_label_from_value("release", "3"), "off")

    def test_loop_mode_labels_match_example_adv_filenames(self):
        examples = {
            "example_sustain_on.adv": ("SustainLoop", "on"),
            "example_sustain_loop.adv": ("SustainLoop", "loop"),
            "example_sustain_back-and-forth.adv": ("SustainLoop", "back-and-forth"),
            "example_release_on.adv": ("ReleaseLoop", "on"),
            "example_release_loop.adv": ("ReleaseLoop", "loop"),
            "example_release_back-and-forth.adv": ("ReleaseLoop", "back-and-forth"),
            "example_release_off.adv": ("ReleaseLoop", "off"),
        }
        for filename, (loop_tag, label) in examples.items():
            with self.subTest(filename=filename):
                if not Path(__file__).with_name(filename).exists():
                    self.skipTest("Loop mode example ADV files are not present in this checkout.")
                model = self.load_model(filename)
                mode = model.read_loop(model.get_zone(0), loop_tag)["mode"]
                prefix = "release" if loop_tag == "ReleaseLoop" else "sustain"
                self.assertEqual(mode, MODULE.loop_mode_value_from_label(prefix, label))

    def test_migrate_loop_write_flags_preserves_old_loop_templates(self):
        processing_update = {
            "loop_write_start": FakeVar(False),
            "loop_write_end": FakeVar(False),
            "loop_write_mode": FakeVar(False),
            "loop_write_crossfade": FakeVar(False),
            "release_loop_write_start": FakeVar(False),
            "release_loop_write_end": FakeVar(False),
            "release_loop_write_mode": FakeVar(False),
            "release_loop_write_crossfade": FakeVar(False),
        }

        MODULE.migrate_loop_write_flags(
            {"processing_update": {"loop_detection": True, "release_loop_detection": True}},
            processing_update,
        )

        self.assertTrue(all(var.get() for var in processing_update.values()))

        processing_update["loop_write_start"].set(False)
        MODULE.migrate_loop_write_flags(
            {"processing_update": {"loop_detection": True, "loop_write_start": False}},
            processing_update,
        )
        self.assertFalse(processing_update["loop_write_start"].get())

    def test_waveform_loop_overlay_flags_show_open_panels_without_write_flags(self):
        gui = MODULE.SamplerAdvGui.__new__(MODULE.SamplerAdvGui)
        gui.processing_update = {
            "split_zones": FakeVar(False),
            "loop_detection": FakeVar(True),
            "release_loop_detection": FakeVar(True),
            "loop_write_start": FakeVar(False),
            "loop_write_end": FakeVar(False),
            "loop_write_crossfade": FakeVar(False),
            "release_loop_write_start": FakeVar(False),
            "release_loop_write_end": FakeVar(False),
            "release_loop_write_crossfade": FakeVar(False),
            "start_end_refine": FakeVar(False),
        }
        gui.global_vars = {"param_split_mode": FakeVar("detect")}

        flags = gui.current_waveform_overlay_flags()

        self.assertTrue(flags["sustain_loop"])
        self.assertTrue(flags["release_loop"])
        self.assertFalse(flags["sustain_loop_predict"])
        self.assertFalse(flags["release_loop_predict"])
        self.assertFalse(flags["sustain_crossfade"])
        self.assertFalse(flags["release_crossfade"])

    def test_frequency_to_midi_parts_respects_diapason(self):
        _midi_float, root_key, cents = MODULE.AudioAnalysis.frequency_to_midi_parts(432.0, diapason_hz=432.0)
        self.assertEqual(root_key, 69)
        self.assertAlmostEqual(cents, 0.0, delta=0.01)
        self.assertAlmostEqual(MODULE.AudioAnalysis.midi_key_to_frequency(69, diapason_hz=432.0), 432.0, delta=0.01)

    def test_detect_zone_pitch_uses_configured_tune_window(self):
        zone = MODULE.ET.Element("MultiSamplePart")
        for tag, value in (
            ("Name", "pitch-window"),
            ("RootKey", "60"),
            ("Detune", "0"),
            ("SampleStart", "0"),
            ("SampleEnd", "1000"),
        ):
            MODULE.ET.SubElement(zone, tag).set("Value", str(value))
        samples = MODULE.np.arange(1000, dtype=MODULE.np.float32)
        audio = SimpleNamespace(samples=samples, sample_rate=1000)

        class PitchWindowModel:
            def zone_count(self_nonlocal):
                return 1

            def get_zone(self_nonlocal, index):
                if index != 0:
                    raise IndexError(index)
                return zone

        class PitchWindowAudioCache:
            def get_zone_audio(self_nonlocal, _model, _zone):
                return audio

        model = PitchWindowModel()
        audio_cache = PitchWindowAudioCache()
        captured = {}
        original = MODULE.AudioAnalysis.detect_pitch_hz

        def fake_detect_pitch_hz(window_samples, sample_rate, min_hz=24.0, max_hz=2000.0, **_kwargs):
            captured["samples"] = MODULE.np.asarray(window_samples).copy()
            captured["sample_rate"] = sample_rate
            return 440.0

        MODULE.AudioAnalysis.detect_pitch_hz = fake_detect_pitch_hz
        try:
            count = MODULE.SamplerProcessors.detect_zone_pitch(
                model,
                {
                    "pitch_detection_root": True,
                    "pitch_detection_detune": False,
                    "param_diapason_hz": "440",
                    "param_pitch_window_start_number": "250",
                    "param_pitch_window_start_unit": "samples",
                    "param_pitch_window_stop_number": "750",
                    "param_pitch_window_stop_unit": "samples",
                },
                audio_cache,
            )
        finally:
            MODULE.AudioAnalysis.detect_pitch_hz = original

        self.assertEqual(count, 1)
        self.assertEqual(captured["sample_rate"], 1000)
        self.assertEqual(len(captured["samples"]), 500)
        self.assertEqual(float(captured["samples"][0]), 250.0)
        self.assertEqual(float(captured["samples"][-1]), 749.0)
        self.assertEqual(MODULE.get_value(zone, "RootKey", ""), "69")

    def test_detect_zone_pitch_detune_only_keeps_rootkey_and_accepts_octave_equivalent_pitch(self):
        sr = 48000

        def run(sounding_midi, cents):
            zone = MODULE.ET.Element("MultiSamplePart")
            for tag, value in (("Name", "octave-detune"), ("RootKey", "60"), ("Detune", "0"), ("SampleStart", "0"), ("SampleEnd", str(sr))):
                MODULE.ET.SubElement(zone, tag).set("Value", str(value))
            freq = 440.0 * 2.0 ** ((sounding_midi - 69) / 12.0) * 2.0 ** (cents / 1200.0)
            audio = SimpleNamespace(samples=self.harmonic_tone(freq, sr=sr), sample_rate=sr)

            class PitchModel:
                def zone_count(self_nonlocal):
                    return 1

                def get_zone(self_nonlocal, index):
                    return zone

            class PitchAudioCache:
                def get_zone_audio(self_nonlocal, _model, _zone):
                    return audio

            MODULE.SamplerProcessors.detect_zone_pitch(
                PitchModel(),
                {"pitch_detection_root": False, "pitch_detection_detune": True, "param_diapason_hz": "440"},
                PitchAudioCache(),
            )
            return MODULE.get_value(zone, "RootKey", ""), int(MODULE.get_value(zone, "Detune", "0"))

        for sounding_midi in (60, 72, 48):  # on the RootKey, an octave above, an octave below
            with self.subTest(sounding_midi=sounding_midi):
                root, detune = run(sounding_midi, 17.0)
                self.assertEqual(root, "60")
                self.assertAlmostEqual(detune, 17, delta=2)

        # A different note entirely: RootKey and Detune are left alone.
        root, detune = run(64, 0.0)
        self.assertEqual((root, detune), ("60", 0))

    def test_detect_pitch_hz_corrects_subharmonic_on_flute_zone(self):
        adv_path = Path(__file__).with_name("testPresets01 Project") / "adv presets" / "acoustic wood recorder flute 01.adv"
        wav_path = Path(__file__).with_name("testPresets01 Project") / "Samples" / "Imported" / "2024 12 09 flute 01.wav"
        model = MODULE.SamplerAdvModel(MODULE.AdvCodec.load(adv_path), source_path=adv_path)
        zone = model.get_zone(6)
        audio, sample_rate = MODULE.sf.read(str(wav_path), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        start = int(MODULE.parse_number_from_text(MODULE.get_value(zone, "SampleStart", "0"), 0))
        end = int(MODULE.parse_number_from_text(MODULE.get_value(zone, "SampleEnd", str(len(mono))), len(mono)))
        hz = MODULE.AudioAnalysis.detect_pitch_hz(mono[start:end], sample_rate)
        midi_float, _root, _cents = MODULE.AudioAnalysis.frequency_to_midi_parts(hz, diapason_hz=440.0)
        stored_root = int(MODULE.parse_number_from_text(MODULE.get_value(zone, "RootKey", "0"), 0))
        stored_detune = float(MODULE.parse_number_from_text(MODULE.get_value(zone, "Detune", "0"), 0))
        self.assertLess(abs(midi_float - (stored_root + (stored_detune / 100.0))), 2.0)

    def test_detect_pitch_hz_validated_recorder_flute_corpus_has_no_large_outliers(self):
        corpus = [
            ("adv presets/acoustic wood recorder flute 01.adv", "Samples/Imported/2024 12 09 flute 01.wav"),
            ("adv presets/tenor plastic recorder 01.adv", "Samples/Imported/tenor recorder 01.wav"),
        ]
        project_root = Path(__file__).with_name("testPresets01 Project")
        max_abs_errors = []
        for adv_rel, wav_rel in corpus:
            adv_path = project_root / adv_rel
            wav_path = project_root / wav_rel
            model = MODULE.SamplerAdvModel(MODULE.AdvCodec.load(adv_path), source_path=adv_path)
            audio, sample_rate = MODULE.sf.read(str(wav_path), dtype="float32", always_2d=True)
            mono = audio.mean(axis=1)
            errors = []
            for index in range(model.zone_count()):
                zone = model.get_zone(index)
                start = int(MODULE.parse_number_from_text(MODULE.get_value(zone, "SampleStart", "0"), 0))
                end = int(MODULE.parse_number_from_text(MODULE.get_value(zone, "SampleEnd", str(len(mono))), len(mono)))
                hz = MODULE.AudioAnalysis.detect_pitch_hz(mono[start:end], sample_rate)
                if hz is None:
                    continue
                midi_float, _root, _cents = MODULE.AudioAnalysis.frequency_to_midi_parts(hz, diapason_hz=440.0)
                stored_root = int(MODULE.parse_number_from_text(MODULE.get_value(zone, "RootKey", "0"), 0))
                stored_detune = float(MODULE.parse_number_from_text(MODULE.get_value(zone, "Detune", "0"), 0))
                errors.append(midi_float - (stored_root + (stored_detune / 100.0)))
            max_abs_errors.append(max(abs(err) for err in errors))
        self.assertLess(max(max_abs_errors), 1.25)

    def test_detect_pitch_hz_sustained_validated_examples_avoid_octave_outliers(self):
        corpus = [
            ("cello arco vib backForthLoop MS 01.adv", "standard", None),
            ("shruti box looping MS 01.adv", "extended", {127}),
        ]
        project_root = Path(__file__).with_name("testPresets01 Project") / "adv presets"
        cache = MODULE.ZoneAudioCache()
        for filename, correction, skip_roots in corpus:
            with self.subTest(filename=filename, correction=correction):
                model = MODULE.SamplerAdvModel(MODULE.AdvCodec.load(project_root / filename), source_path=project_root / filename)
                errors = []
                for index in range(model.zone_count()):
                    zone = model.get_zone(index)
                    stored_root = int(MODULE.parse_number_from_text(MODULE.get_value(zone, "RootKey", "0"), 0))
                    if skip_roots and stored_root in skip_roots:
                        continue
                    audio = cache.get_zone_audio(model, zone)
                    hz = MODULE.AudioAnalysis.detect_pitch_hz(
                        audio.samples,
                        audio.sample_rate,
                        harmonic_correction=correction,
                    )
                    if hz is None:
                        continue
                    midi_float, _root, _cents = MODULE.AudioAnalysis.frequency_to_midi_parts(hz, diapason_hz=440.0)
                    stored_detune = float(MODULE.parse_number_from_text(MODULE.get_value(zone, "Detune", "0"), 0))
                    errors.append(midi_float - (stored_root + (stored_detune / 100.0)))
                self.assertTrue(errors)
                self.assertLess(max(abs(err) for err in errors), 0.75)

    def test_find_loop_points_snaps_flute_zone_to_zero_crossings(self):
        adv_path = Path(__file__).with_name("testPresets01 Project") / "adv presets" / "acoustic wood recorder flute 01.adv"
        wav_path = Path(__file__).with_name("testPresets01 Project") / "Samples" / "Imported" / "2024 12 09 flute 01.wav"
        model = MODULE.SamplerAdvModel(MODULE.AdvCodec.load(adv_path), source_path=adv_path)
        audio, sample_rate = MODULE.sf.read(str(wav_path), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        found = False
        for zone_index in range(model.zone_count()):
            zone = model.get_zone(zone_index)
            zone_start = int(MODULE.parse_number_from_text(MODULE.get_value(zone, "SampleStart", "0"), 0))
            zone_end = int(MODULE.parse_number_from_text(MODULE.get_value(zone, "SampleEnd", str(len(mono))), len(mono)))
            slice_samples = mono[zone_start:zone_end]
            loop_vals = model.read_loop(zone, "SustainLoop")
            target_start = int(loop_vals["start"]) - zone_start
            target_end = int(loop_vals["end"]) - zone_start
            search_range = int((target_end - target_start) * 0.10)
            loop_info = MODULE.AudioAnalysis.find_loop_points(
                slice_samples,
                sample_rate,
                target_start_sample=target_start,
                target_end_sample=target_end,
                search_range_samples=search_range,
                fade_policy="No fade",
                fade_custom_number="0",
                fade_custom_unit="%",
            )
            if loop_info is None:
                continue
            start_cross = MODULE.AudioAnalysis.nearest_zero_crossing(slice_samples, loop_info["start"])
            end_cross = MODULE.AudioAnalysis.nearest_zero_crossing(slice_samples, loop_info["end"] - 1)
            if start_cross is None or end_cross is None:
                continue
            self.assertLessEqual(start_cross["distance"], 1.0)
            self.assertLessEqual(end_cross["distance"], 1.0)
            found = True
            break
        self.assertTrue(found)

    def test_gate_detection_beats_detection_on_approved_single_sample_presets(self):
        cache = MODULE.ZoneAudioCache()
        better_or_equal = []
        for adv_path in self.approved_preset_paths():
            model = MODULE.SamplerAdvModel(MODULE.AdvCodec.load(adv_path), source_path=adv_path)
            sample_paths = {
                str(model.resolve_sample_file(model.get_zone(i)))
                for i in range(model.zone_count())
            }
            if len(sample_paths) != 1:
                continue
            zone_audio = cache.get_zone_audio(model, model.get_zone(0))
            detection_metrics = self.split_detection_metrics(model, zone_audio.audio, zone_audio.sample_rate, "detection")
            gate_metrics = self.split_detection_metrics(model, zone_audio.audio, zone_audio.sample_rate, "gate")
            better_or_equal.append(
                gate_metrics["count_error"] <= detection_metrics["count_error"]
                and gate_metrics["abs_median_error"] <= detection_metrics["abs_median_error"]
            )
        self.assertTrue(better_or_equal)
        self.assertTrue(all(better_or_equal))

    def test_build_midi_test_plan_repeats_non_random_round_robin_and_uses_selector_cc(self):
        model = FakeMidiModel(
            [
                {
                    "name": "rr_a",
                    "key_range": {"min": "60", "max": "60", "xfade_min": "60", "xfade_max": "60"},
                    "velocity_range": {"min": "40", "max": "40", "xfade_min": "40", "xfade_max": "40"},
                    "selector_range": {"min": "10", "max": "10", "xfade_min": "10", "xfade_max": "10"},
                },
                {
                    "name": "rr_b",
                    "key_range": {"min": "60", "max": "60", "xfade_min": "60", "xfade_max": "60"},
                    "velocity_range": {"min": "40", "max": "40", "xfade_min": "40", "xfade_max": "40"},
                    "selector_range": {"min": "10", "max": "10", "xfade_min": "10", "xfade_max": "10"},
                },
                {
                    "name": "other",
                    "key_range": {"min": "62", "max": "62", "xfade_min": "62", "xfade_max": "62"},
                    "velocity_range": {"min": "90", "max": "90", "xfade_min": "90", "xfade_max": "90"},
                    "selector_range": {"min": "80", "max": "80", "xfade_min": "80", "xfade_max": "80"},
                },
            ],
            round_robin=True,
            round_robin_mode="0",
        )
        plan = MODULE.build_midi_test_plan(model, FakeMidiAudioCache(model), tempo_bpm=100.0, selector_cc=1)
        self.assertTrue(plan["use_selector_cc"])
        self.assertFalse(plan["round_robin_random"])
        self.assertEqual(len(plan["events"]), 3)
        self.assertEqual([(item["note"], item["velocity"], item["selector"]) for item in plan["events"]], [(60, 40, 10), (60, 40, 10), (62, 90, 80)])

    def test_build_midi_test_plan_uses_root_note_clamped_inside_key_range(self):
        model = FakeMidiModel(
            [
                {
                    "name": "zone",
                    "root_key": 72,
                    "key_range": {"min": "60", "max": "67", "xfade_min": "60", "xfade_max": "67"},
                    "velocity_range": {"min": "80", "max": "100", "xfade_min": "80", "xfade_max": "100"},
                    "selector_range": {"min": "0", "max": "0", "xfade_min": "0", "xfade_max": "0"},
                }
            ]
        )
        plan = MODULE.build_midi_test_plan(model, FakeMidiAudioCache(model), tempo_bpm=100.0, selector_cc=1)
        self.assertEqual(len(plan["events"]), 1)
        self.assertEqual(plan["events"][0]["note"], 67)

    def test_build_midi_test_plan_release_loop_extends_gap_not_note_length(self):
        model = FakeMidiModel(
            [
                {
                    "name": "release_loop_at_start",
                    "zone_start": 0,
                    "zone_end": 48000,
                    "sample_rate": 48000,
                    "release_loop": {"start": "0", "end": "12000", "mode": "1", "crossfade": "0", "detune": "0"},
                }
            ]
        )

        plan = MODULE.build_midi_test_plan(model, FakeMidiAudioCache(model), tempo_bpm=100.0, selector_cc=1)

        self.assertEqual(len(plan["events"]), 1)
        self.assertAlmostEqual(plan["events"][0]["hold_seconds"], 1.0, places=3)
        self.assertAlmostEqual(plan["events"][0]["tail_seconds"], 0.35, places=3)

    def test_build_midi_test_plan_sustain_loop_holds_one_loop_plus_margin(self):
        model = FakeMidiModel(
            [
                {
                    "name": "sustain_loop",
                    "zone_start": 0,
                    "zone_end": 48000,
                    "sample_rate": 48000,
                    "sustain_loop": {"start": "12000", "end": "24000", "mode": "1", "crossfade": "0", "detune": "0"},
                }
            ]
        )

        plan = MODULE.build_midi_test_plan(model, FakeMidiAudioCache(model), tempo_bpm=100.0, selector_cc=1)

        self.assertEqual(len(plan["events"]), 1)
        self.assertAlmostEqual(plan["events"][0]["hold_seconds"], 0.55, places=3)

    def test_write_midi_file_creates_valid_header(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "midi_test.mid"
            events = MODULE.build_midi_test_events(
                [
                    {"note": 60, "velocity": 90, "selector": 10, "hold_seconds": 0.25, "tail_seconds": 0.10, "use_selector_cc": True},
                    {"note": 62, "velocity": 100, "selector": 80, "hold_seconds": 0.25, "tail_seconds": 0.10, "use_selector_cc": True},
                ],
                tempo_bpm=100.0,
                selector_cc=1,
            )
            MODULE.write_midi_file(out_path, events, tempo_bpm=100.0, track_name="MIDI_test")
            data = out_path.read_bytes()

        self.assertTrue(data.startswith(b"MThd"))
        self.assertIn(b"MTrk", data)

    def test_parse_filename_mapping_tokens_is_case_insensitive_and_last_token_wins(self):
        tokens = MODULE.SamplerProcessors.parse_filename_mapping_tokens("take_p064-V110_c001 d+12 other P065")
        self.assertEqual(tokens, {"P": 65, "V": 110, "C": 1, "D": 12})

    def test_detect_onsets_finds_multiple_bursts(self):
        sr = 48000
        gap = MODULE.np.zeros(sr // 4, dtype=MODULE.np.float32)
        burst = 0.7 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * MODULE.np.arange(sr // 8) / sr)
        samples = MODULE.np.concatenate([gap, burst, gap, burst, gap, burst, gap]).astype(MODULE.np.float32)

        onsets = MODULE.AudioAnalysis.detect_onsets(samples, sr, sensitivity=0.3, min_duration_samples=sr // 8)

        self.assertGreaterEqual(len(onsets), 2)

    def test_detect_onsets_profile_compression_reaches_quieter_triggers(self):
        sr = 48000
        gap = MODULE.np.zeros(sr // 6, dtype=MODULE.np.float32)
        burst_len = sr // 14

        def make_burst(amplitude):
            t = MODULE.np.arange(burst_len, dtype=MODULE.np.float32) / sr
            return (amplitude * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * t)).astype(MODULE.np.float32)

        samples = MODULE.np.concatenate([
            gap,
            make_burst(0.95),
            gap,
            make_burst(0.16),
            gap,
            make_burst(0.38),
            gap,
        ]).astype(MODULE.np.float32)

        linear_onsets = MODULE.AudioAnalysis.detect_onsets(
            samples,
            sr,
            sensitivity=0.45,
            min_duration_samples=sr // 10,
            profile_compression_pct=0.0,
        )
        log_onsets = MODULE.AudioAnalysis.detect_onsets(
            samples,
            sr,
            sensitivity=0.45,
            min_duration_samples=sr // 10,
            profile_compression_pct=100.0,
        )

        self.assertGreater(len(log_onsets), len(linear_onsets))

    def test_detect_gate_onsets_ignores_internal_sustain_motion(self):
        sr = 48000
        samples = MODULE.np.zeros(26000, dtype=MODULE.np.float32)

        note1_len = 8000
        note1 = 0.45 + (0.08 * MODULE.np.sin(MODULE.np.linspace(0, 16 * MODULE.np.pi, note1_len, dtype=MODULE.np.float32)))
        samples[4000:4000 + note1_len] = note1

        note2_len = 5000
        note2 = 0.38 + (0.05 * MODULE.np.sin(MODULE.np.linspace(0, 10 * MODULE.np.pi, note2_len, dtype=MODULE.np.float32)))
        samples[17000:17000 + note2_len] = note2

        onsets = MODULE.AudioAnalysis.detect_gate_onsets(samples, sr, sensitivity=0.35, min_duration_samples=1000)

        self.assertEqual(len(onsets), 2)
        self.assertTrue(abs(onsets[0] - 4000) < 1500)
        self.assertTrue(abs(onsets[1] - 17000) < 1500)

    def test_detect_gate_onsets_local_attack_starts_later_than_threshold(self):
        sr = 48000
        samples = MODULE.np.zeros(18000, dtype=MODULE.np.float32)

        ramp_start = 4000
        ramp_len = 1600
        hold_len = 700
        attack_start = ramp_start + ramp_len + hold_len
        ramp = MODULE.np.linspace(0.0, 0.28, ramp_len, dtype=MODULE.np.float32)
        samples[ramp_start:ramp_start + ramp_len] = ramp
        samples[ramp_start + ramp_len:attack_start] = 0.30
        t = MODULE.np.arange(3600, dtype=MODULE.np.float32) / sr
        samples[attack_start:attack_start + len(t)] = 0.75 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * t)

        threshold_onsets = MODULE.AudioAnalysis.detect_gate_onsets(
            samples,
            sr,
            sensitivity=0.20,
            min_duration_samples=1000,
            start_placement="threshold",
        )
        attack_onsets = MODULE.AudioAnalysis.detect_gate_onsets(
            samples,
            sr,
            sensitivity=0.20,
            min_duration_samples=1000,
            start_placement="local attack",
        )

        self.assertEqual(len(threshold_onsets), 1)
        self.assertEqual(len(attack_onsets), 1)
        self.assertGreater(attack_onsets[0], threshold_onsets[0] + 300)
        self.assertTrue(abs(attack_onsets[0] - attack_start) < 1500)

    def test_detect_gate_onsets_stop_hysteresis_changes_region_split(self):
        sr = 48000
        samples = MODULE.np.zeros(26000, dtype=MODULE.np.float32)
        start = 4000
        samples[start:start + 5000] = 0.60
        samples[start + 5000:start + 7600] = 0.15
        samples[start + 7600:start + 12200] = 0.58

        loose_onsets = MODULE.AudioAnalysis.detect_gate_onsets(
            samples,
            sr,
            sensitivity=0.35,
            min_duration_samples=1200,
            stop_hysteresis_pct=20.0,
        )
        tight_onsets = MODULE.AudioAnalysis.detect_gate_onsets(
            samples,
            sr,
            sensitivity=0.35,
            min_duration_samples=1200,
            stop_hysteresis_pct=90.0,
        )

        self.assertEqual(len(loose_onsets), 1)
        self.assertGreaterEqual(len(tight_onsets), 2)

    def test_detect_activity_bounds_keeps_tail_but_stops_before_next_activity(self):
        sr = 8000
        samples = MODULE.np.concatenate([
            MODULE.np.zeros(800, dtype=MODULE.np.float32),
            MODULE.np.full(800, 0.4, dtype=MODULE.np.float32),
            MODULE.np.zeros(500, dtype=MODULE.np.float32),
            MODULE.np.full(220, 0.12, dtype=MODULE.np.float32),
            MODULE.np.zeros(800, dtype=MODULE.np.float32),
        ])

        start, end = MODULE.AudioAnalysis.detect_activity_bounds(
            samples,
            release_threshold=0.05,
            tail_margin_samples=260,
            next_activity_threshold=0.10,
            quiet_hold_samples=140,
        )

        second_activity_start = 800 + 800 + 500
        self.assertGreaterEqual(start, 700)
        self.assertLessEqual(start, 900)
        self.assertGreater(end, 1600)
        self.assertLessEqual(end, second_activity_start)

    def test_suggest_onset_sensitivity_returns_midrange_value(self):
        sr = 48000
        base = MODULE.np.zeros(sr * 2, dtype=MODULE.np.float32)
        rng = MODULE.np.random.default_rng(0)
        noise = rng.normal(0.0, 0.002, size=base.shape[0]).astype(MODULE.np.float32)
        samples = base + noise

        for offset, amp in [(sr // 3, 0.08), (sr, 0.03), (sr + sr // 3, 0.12)]:
            tone = amp * MODULE.np.sin(2.0 * MODULE.np.pi * 330.0 * MODULE.np.arange(sr // 10) / sr)
            samples[offset:offset + len(tone)] += tone.astype(MODULE.np.float32)

        suggestion = MODULE.AudioAnalysis.suggest_onset_sensitivity(samples, sr)

        self.assertIsNotNone(suggestion)
        self.assertGreater(suggestion["quietest_clear"], suggestion["noise_floor"])
        self.assertGreaterEqual(suggestion["sensitivity"], 0.02)
        self.assertLess(suggestion["sensitivity"], 0.95)

    def test_detect_pitch_hz_reports_440ish(self):
        sr = 48000
        duration = 1.0
        t = MODULE.np.arange(int(sr * duration), dtype=MODULE.np.float64) / sr
        samples = 0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 440.0 * t)

        freq_hz = MODULE.AudioAnalysis.detect_pitch_hz(samples, sr)
        _midi_float, root_key, cents = MODULE.AudioAnalysis.frequency_to_midi_parts(freq_hz)

        self.assertIsNotNone(freq_hz)
        self.assertAlmostEqual(freq_hz, 440.0, delta=2.0)
        self.assertEqual(root_key, 69)
        self.assertAlmostEqual(cents, 0.0, delta=5.0)

    @staticmethod
    def decaying_tone(gain, sr=8000, seconds=2.0, tau=0.1, noise_std=0.0):
        np = MODULE.np
        t = np.arange(int(sr * seconds), dtype=np.float64) / sr
        samples = gain * np.exp(-t / tau) * np.sin(2.0 * np.pi * 200.0 * t)
        if noise_std > 0.0:
            samples = samples + np.random.default_rng(0).normal(0.0, noise_std, len(samples))
        return samples

    def test_release_threshold_relative_to_peak_ends_loud_and_soft_hits_alike(self):
        loud = self.decaying_tone(1.0)
        soft = self.decaying_tone(0.1)
        bounds = MODULE.AudioAnalysis.detect_activity_bounds

        _s, loud_abs = bounds(loud, release_threshold=0.001, quiet_hold_samples=200)
        _s, soft_abs = bounds(soft, release_threshold=0.001, quiet_hold_samples=200)
        self.assertGreater(loud_abs - soft_abs, 1000)  # absolute: the loud hit keeps a much longer tail

        _s, loud_rel = bounds(loud, release_threshold_db_re_peak=40, quiet_hold_samples=200)
        _s, soft_rel = bounds(soft, release_threshold_db_re_peak=40, quiet_hold_samples=200)
        self.assertLess(abs(loud_rel - soft_rel), 40)

    def test_noise_floor_guard_stops_noisy_tail_from_keeping_whole_zone(self):
        noisy = self.decaying_tone(0.5, noise_std=0.002)
        bounds = MODULE.AudioAnalysis.detect_activity_bounds

        _s, end_plain = bounds(noisy, release_threshold=0.001, quiet_hold_samples=200)
        self.assertGreater(end_plain, int(0.95 * len(noisy)))

        details = {}
        _s, end_guarded = bounds(noisy, release_threshold=0.001, quiet_hold_samples=200, noise_floor_margin_db=6.0, details=details)
        self.assertLess(end_guarded, int(0.5 * len(noisy)))
        self.assertGreater(details["release_threshold"], 0.001)
        self.assertGreater(details["next_activity_threshold"], details["noise_floor"])

    def test_onset_start_does_not_wait_for_slow_attack(self):
        np = MODULE.np
        sr = 8000
        silence = np.zeros(int(0.2 * sr))
        t = np.arange(int(1.0 * sr)) / sr
        swell = np.clip(t / 0.3, 0.0, 1.0) * np.sin(2.0 * np.pi * 200.0 * t)  # 300 ms fade-in
        samples = np.concatenate([silence, swell])

        start, _end = MODULE.AudioAnalysis.detect_activity_bounds(samples, release_threshold=0.0005)
        onset = len(silence)
        self.assertGreaterEqual(start, onset)
        self.assertLess(start - onset, int(0.01 * sr))  # within 10 ms of the real onset

    def test_onset_start_keeps_attack_at_first_sample(self):
        np = MODULE.np
        sr = 48000
        t = np.arange(int(1.0 * sr)) / sr
        # Sharp transient right at sample 0 over a much quieter body, like a chime with a click.
        samples = 0.05 * np.exp(-t / 0.3) * np.sin(2.0 * np.pi * 800.0 * t)
        samples[:20] += np.hanning(40)[20:] * 0.9

        start, _end = MODULE.AudioAnalysis.detect_activity_bounds(samples, release_threshold=0.0005)
        self.assertLessEqual(start, int(np.argmax(np.abs(samples))))

    def test_onset_start_ignores_noise_before_attack(self):
        np = MODULE.np
        sr = 8000
        rng = np.random.default_rng(1)
        noise = rng.normal(0.0, 0.003, int(0.3 * sr))
        hit = self.decaying_tone(0.8, sr=sr, seconds=1.0) + rng.normal(0.0, 0.003, sr)
        samples = np.concatenate([noise, hit])

        start, _end = MODULE.AudioAnalysis.detect_activity_bounds(samples, release_threshold=0.0005)
        self.assertGreater(start, len(noise) - int(0.005 * sr))
        self.assertLess(start, len(noise) + int(0.005 * sr))

    def test_release_detection_options_reads_unit_and_guard(self):
        options = MODULE.release_detection_options({}.get)
        self.assertIsNone(options["release_threshold_db_re_peak"])
        self.assertIsNone(options["noise_floor_margin_db"])
        self.assertAlmostEqual(options["release_threshold"], 0.0005)

        options = MODULE.release_detection_options({
            "param_release_threshold": "-60",
            "param_release_threshold_unit": "dB re peak",
            "param_release_noise_floor_guard": True,
        }.get)
        self.assertEqual(options["release_threshold_db_re_peak"], 60.0)
        self.assertEqual(options["noise_floor_margin_db"], MODULE.RELEASE_NOISE_FLOOR_MARGIN_DB)

    @staticmethod
    def harmonic_tone(freq_hz, sr=48000, seconds=1.0, weights=(1.0, 0.5, 0.3)):
        np = MODULE.np
        t = np.arange(int(sr * seconds), dtype=np.float64) / sr
        return sum(w * np.sin(2.0 * np.pi * freq_hz * (k + 1) * t) for k, w in enumerate(weights))

    def test_refine_pitch_near_hz_finds_small_detune_around_expected_note(self):
        sr = 48000
        expected = 440.0
        for cents in (-37.0, -8.0, 0.0, 12.0, 41.0):
            with self.subTest(cents=cents):
                tone = self.harmonic_tone(expected * 2.0 ** (cents / 1200.0), sr=sr)
                freq, confidence = MODULE.AudioAnalysis.refine_pitch_near_hz(tone, sr, expected)
                self.assertIsNotNone(freq)
                self.assertGreater(confidence, 0.5)
                self.assertAlmostEqual(1200.0 * MODULE.math.log2(freq / expected), cents, delta=1.5)

    def test_refine_pitch_near_hz_ignores_strong_upper_harmonic(self):
        # Weak fundamental, strong 3rd harmonic (octave + fifth): the guided search must
        # stay on the expected note.
        sr = 48000
        tone = self.harmonic_tone(220.0 * 2.0 ** (15.0 / 1200.0), sr=sr, weights=(0.15, 0.2, 1.0, 0.1))
        freq, _confidence = MODULE.AudioAnalysis.refine_pitch_near_hz(tone, sr, 220.0)
        self.assertIsNotNone(freq)
        self.assertAlmostEqual(1200.0 * MODULE.math.log2(freq / 220.0), 15.0, delta=2.0)

    def test_refine_pitch_near_hz_rejects_pitch_outside_range(self):
        sr = 48000
        tone = self.harmonic_tone(440.0 * 2.0 ** (300.0 / 1200.0), sr=sr)  # 3 semitones above
        freq, _confidence = MODULE.AudioAnalysis.refine_pitch_near_hz(tone, sr, 440.0)
        self.assertIsNone(freq)

    def test_refine_detune_around_root_uses_spectral_partial_for_inharmonic_sound(self):
        np = MODULE.np
        sr = 48000
        t = np.arange(sr, dtype=np.float64) / sr
        base = 440.0 * 2.0 ** (-27.0 / 1200.0)  # heard partial, 27 ct flat of A4 (RootKey 69)
        # Bell-like: non-integer partial ratios of similar strength, so there is no clear period.
        tone = sum(w * np.sin(2.0 * np.pi * base * r * t) for r, w in ((1.0, 1.0), (1.41, 0.9), (2.31, 0.9), (3.73, 0.8), (0.53, 0.7)))
        tone = tone * np.exp(-t / 0.6)

        cents, _freq, confidence, method = MODULE.AudioAnalysis.refine_detune_around_root(tone, sr, 69)
        self.assertEqual(method, "spectral partial")
        self.assertAlmostEqual(cents, -27.0, delta=2.0)
        self.assertGreaterEqual(confidence, MODULE.SPECTRAL_PARTIAL_MIN_PROMINENCE_DB)

    def test_refine_detune_around_root_rejects_noise(self):
        noise = MODULE.np.random.default_rng(5).normal(0.0, 0.3, 48000)
        cents, _freq, _confidence, method = MODULE.AudioAnalysis.refine_detune_around_root(noise, 48000, 69)
        self.assertIsNone(cents)
        self.assertIsNone(method)

    def test_refine_pitch_near_hz_rejects_noise(self):
        sr = 48000
        noise = MODULE.np.random.default_rng(3).normal(0.0, 0.3, sr)
        freq, confidence = MODULE.AudioAnalysis.refine_pitch_near_hz(noise, sr, 440.0)
        self.assertIsNone(freq)
        self.assertLess(confidence, 0.3)

    def test_estimate_loop_detune_info_uses_loop_length_for_short_loops(self):
        sr = 48000
        duration = 1.0
        t = MODULE.np.arange(int(sr * duration), dtype=MODULE.np.float64) / sr
        zone_samples = 0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 440.0 * t)
        loop_samples = zone_samples[:100]

        info = MODULE.AudioAnalysis.estimate_loop_detune_info(zone_samples, loop_samples, sr, fallback_root_key=69)

        self.assertIsNotNone(info)
        self.assertEqual(info["method"], "loop_length")
        self.assertAlmostEqual(info["loop_hz"], 480.0, delta=0.5)
        self.assertAlmostEqual(info["detune_cents"], -151.32, delta=3.0)

    def test_estimate_loop_detune_info_uses_autocorr_for_long_loops(self):
        sr = 48000
        duration = 1.0
        t = MODULE.np.arange(int(sr * duration), dtype=MODULE.np.float64) / sr
        zone_samples = 0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 440.0 * t)
        loop_samples = 0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 460.0 * t)

        info = MODULE.AudioAnalysis.estimate_loop_detune_info(zone_samples, loop_samples, sr, fallback_root_key=69)

        self.assertIsNotNone(info)
        self.assertEqual(info["method"], "autocorr")
        self.assertAlmostEqual(info["loop_hz"], 460.0, delta=3.0)
        self.assertAlmostEqual(info["detune_cents"], -76.96, delta=5.0)

    def test_find_loop_points_returns_candidate_for_periodic_audio(self):
        sr = 48000
        t = MODULE.np.arange(sr * 2, dtype=MODULE.np.float64) / sr
        samples = 0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * t)

        loop_info = MODULE.AudioAnalysis.find_loop_points(samples, sr, start_pct=20, end_pct=80, shift_pct=10)

        self.assertIsNotNone(loop_info)
        self.assertLess(loop_info["start"], loop_info["end"])

    def test_find_loop_points_zero_search_range_stays_on_targets(self):
        sr = 48000
        t = MODULE.np.arange(sr * 2, dtype=MODULE.np.float64) / sr
        samples = 0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * t)

        loop_info = MODULE.AudioAnalysis.find_loop_points(
            samples,
            sr,
            start_pct=20,
            end_pct=80,
            search_range_samples=0,
            fade_policy="No fade",
        )

        self.assertIsNotNone(loop_info)
        self.assertEqual(loop_info["start"], int(len(samples) * 0.20))
        self.assertEqual(loop_info["end"], int(len(samples) * 0.80))

    def test_loop_candidate_score_prefers_same_direction_zero_crossings(self):
        values = MODULE.np.array([
            -0.3, -0.1, 0.1, 0.3, 0.2, 0.1, 0.0, -0.1, -0.3,
            -0.2, -0.1, 0.1, 0.3, 0.2, 0.1, 0.0, -0.1, -0.3,
        ], dtype=MODULE.np.float64)
        same_dir = MODULE.AudioAnalysis.loop_candidate_score(values, 2, 12, 4, fade_samples=0)
        opposite_dir = MODULE.AudioAnalysis.loop_candidate_score(values, 2, 8, 4, fade_samples=0)

        self.assertIsNotNone(same_dir)
        self.assertIsNotNone(opposite_dir)
        self.assertLess(same_dir, opposite_dir)

    def test_find_loop_points_accepts_direct_sample_targets(self):
        sr = 48000
        t = MODULE.np.arange(sr * 2, dtype=MODULE.np.float64) / sr
        samples = 0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * t)

        loop_info = MODULE.AudioAnalysis.find_loop_points(
            samples,
            sr,
            target_start_sample=12000,
            target_end_sample=36000,
            search_range_samples=0,
            fade_policy="No fade",
        )

        self.assertIsNotNone(loop_info)
        self.assertEqual(loop_info["start"], 12000)
        self.assertEqual(loop_info["end"], 36000)

    def test_clamp_loop_crossfade_limits_to_available_pre_roll(self):
        self.assertEqual(MODULE.clamp_loop_crossfade(1000, 1100, 2100, 500), 100)

    def test_clamp_loop_crossfade_allows_full_loop_length(self):
        self.assertEqual(MODULE.clamp_loop_crossfade(0, 1000, 2000, 1500), 1000)

    def test_apply_zone_values_clamps_loop_detune_and_crossfade(self):
        model = self.load_model("test01.adv")
        summary = model.read_zone_summary(0)
        ranges = {}
        for prefix in ("key", "vel", "sel"):
            for sub in ("min", "max", "xfade_min", "xfade_max"):
                ranges[f"{prefix}_{sub}"] = summary[{"key": "key_range", "vel": "velocity_range", "sel": "selector_range"}[prefix]][sub]
        loops = {}
        for prefix, src in (("sustain", summary["sustain_loop"]), ("release", summary["release_loop"])):
            for sub in ("start", "end", "mode", "crossfade", "detune"):
                loops[f"{prefix}_{sub}"] = src[sub]
        zone = model.get_zone(0)
        sample_start = int(MODULE.get_value(zone, "SampleStart", "0"))
        loops["sustain_start"] = str(sample_start + 20)
        loops["sustain_end"] = str(sample_start + 200)
        loops["sustain_crossfade"] = "500"
        loops["sustain_detune"] = "2400"
        zone_values = {
            "name": summary["name"],
            "volume_db": summary["volume_db"],
            "root_key": summary["root_key"],
            "detune": "80",
            "tune_scale": summary["tune_scale"],
            "sample_start": summary["sample_start"],
            "sample_end": summary["sample_end"],
        }
        model.apply_zone_values(0, zone_values, ranges, loops)
        self.assertEqual(MODULE.get_value(zone, "Detune", "0"), "50")
        sustain = model.read_loop(zone, "SustainLoop")
        self.assertEqual(sustain["crossfade"], "20")
        self.assertEqual(sustain["detune"], "1200")

    def test_zone_detune_is_direct_signed_cents(self):
        model = self.load_model("test01.adv")
        zone = model.get_zone(0)
        MODULE.set_value(zone, "Detune", 0)
        summary = model.read_zone_summary(0)
        self.assertEqual(summary["detune"], "0")

        range_values = {}
        for prefix, source_key in (("key", "key_range"), ("vel", "velocity_range"), ("sel", "selector_range")):
            for sub in ("min", "max", "xfade_min", "xfade_max"):
                range_values[f"{prefix}_{sub}"] = summary[source_key][sub]
        loop_values = {}
        for prefix, source_key in (("sustain", "sustain_loop"), ("release", "release_loop")):
            for sub in ("start", "end", "mode", "crossfade", "detune"):
                loop_values[f"{prefix}_{sub}"] = summary[source_key][sub]

        zone_values = {
            "name": summary["name"],
            "volume_db": summary["volume_db"],
            "root_key": summary["root_key"],
            "detune": "11",
            "tune_scale": summary["tune_scale"],
            "sample_start": summary["sample_start"],
            "sample_end": summary["sample_end"],
        }
        model.apply_zone_values(0, zone_values, range_values, loop_values)
        self.assertEqual(MODULE.get_value(model.get_zone(0), "Detune", ""), "11")

    def test_resolve_crossfade_samples_supports_new_policies(self):
        sr = 48000
        loop_length = 12000
        self.assertEqual(MODULE.AudioAnalysis.resolve_crossfade_samples(sr, loop_length, "No fade", "25", "%", pitch_hz=220.0), 0)
        self.assertAlmostEqual(
            MODULE.AudioAnalysis.resolve_crossfade_samples(sr, loop_length, "One waveform", "25", "%", pitch_hz=240.0),
            200,
            delta=1,
        )
        self.assertEqual(MODULE.AudioAnalysis.resolve_crossfade_samples(sr, loop_length, "Longest possible", "25", "%", pitch_hz=220.0), loop_length)
        self.assertEqual(MODULE.AudioAnalysis.resolve_crossfade_samples(sr, loop_length, "Custom", "100", "%", pitch_hz=220.0), loop_length)

    def test_normalize_zone_volumes_respects_amount_parameter(self):
        samples = MODULE.np.full(4096, 0.2, dtype=MODULE.np.float32)
        model = FakeNormalizeModel(samples, volume="1.0")
        audio_cache = FakeNormalizeAudioCache(model)

        count = MODULE.SamplerProcessors.normalize_zone_volumes(
            model,
            {"param_normalize_mode": "peak", "param_normalize_amount_pct": "50"},
            audio_cache,
        )

        self.assertEqual(count, 1)
        new_volume = float(MODULE.get_value(model.get_zone(0), "Volume", "0"))
        self.assertAlmostEqual(new_volume, 2.95, places=2)

    def test_normalize_zone_volumes_supports_lufs_mode(self):
        sr = 48000
        t = MODULE.np.arange(sr, dtype=MODULE.np.float64) / sr
        samples = (0.08 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * t)).astype(MODULE.np.float32)
        model = FakeNormalizeModel(samples, volume="1.0")
        audio_cache = FakeNormalizeAudioCache(model)

        count = MODULE.SamplerProcessors.normalize_zone_volumes(
            model,
            {"param_normalize_mode": "LUFS", "param_normalize_amount_pct": "100"},
            audio_cache,
        )

        self.assertEqual(count, 1)
        self.assertGreater(float(MODULE.get_value(model.get_zone(0), "Volume", "0")), 1.0)

    def test_normalize_zone_volumes_caps_sampler_volume_at_24_db(self):
        samples = MODULE.np.full(4096, 0.001, dtype=MODULE.np.float32)
        model = FakeNormalizeModel(samples, volume="1.0")
        audio_cache = FakeNormalizeAudioCache(model)

        count = MODULE.SamplerProcessors.normalize_zone_volumes(
            model,
            {"param_normalize_mode": "peak", "param_normalize_amount_pct": "100"},
            audio_cache,
        )

        self.assertEqual(count, 1)
        new_volume = float(MODULE.get_value(model.get_zone(0), "Volume", "0"))
        self.assertAlmostEqual(new_volume, MODULE.db_to_linear(24.0), places=6)

    def test_normalize_zone_volumes_shifts_all_targets_under_24_db(self):
        desired_a_db = 26.0
        desired_b_db = 22.0
        sample_a = MODULE.np.full(4096, 0.99 / MODULE.db_to_linear(desired_a_db), dtype=MODULE.np.float32)
        sample_b = MODULE.np.full(4096, 0.99 / MODULE.db_to_linear(desired_b_db), dtype=MODULE.np.float32)
        model = FakeMultiNormalizeModel([sample_a, sample_b], volume="1.0")
        audio_cache = FakeNormalizeAudioCache(model)

        count = MODULE.SamplerProcessors.normalize_zone_volumes(
            model,
            {"param_normalize_mode": "peak", "param_normalize_amount_pct": "100"},
            audio_cache,
        )

        self.assertEqual(count, 2)
        volume_a = float(MODULE.get_value(model.get_zone(0), "Volume", "0"))
        volume_b = float(MODULE.get_value(model.get_zone(1), "Volume", "0"))
        self.assertAlmostEqual(MODULE.linear_to_db(volume_a), 24.0, places=4)
        self.assertAlmostEqual(MODULE.linear_to_db(volume_b), 20.0, places=4)

    def test_detect_zone_loops_updates_sustain_and_release(self):
        sr = 48000
        t = MODULE.np.arange(sr * 2, dtype=MODULE.np.float64) / sr
        samples = (0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * t)).astype(MODULE.np.float32)
        model = FakeLoopModel(samples)
        audio_cache = FakeLoopAudioCache(model)

        count = MODULE.SamplerProcessors.detect_zone_loops(
            model,
            {
                "loop_detection": True,
                "release_loop_detection": True,
                "param_sustain_loop_start_pct": "20",
                "param_sustain_loop_end_pct": "80",
                "param_sustain_loop_search_number": "10",
                "param_sustain_loop_search_unit": "%",
                "param_sustain_crossfade_policy": "Custom",
                "param_sustain_crossfade_custom_number": "25",
                "param_sustain_crossfade_custom_unit": "%",
                "param_release_loop_start_pct": "20",
                "param_release_loop_search_number": "10",
                "param_release_loop_search_unit": "%",
                "param_release_crossfade_policy": "Custom",
                "param_release_crossfade_custom_number": "25",
                "param_release_crossfade_custom_unit": "%",
            },
            audio_cache,
        )

        self.assertEqual(count, 1)
        sustain = model.read_loop(model.get_zone(0), "SustainLoop")
        release = model.read_loop(model.get_zone(0), "ReleaseLoop")
        self.assertNotEqual(sustain["start"], release["start"])
        self.assertEqual(int(release["end"]), len(samples))
        self.assertEqual(sustain["mode"], MODULE.SUSTAIN_MODE_VALUES["loop"])
        self.assertEqual(release["mode"], MODULE.RELEASE_MODE_VALUES["loop"])
        self.assertGreater(int(sustain["end"]), int(sustain["start"]))

    def refine_existing_loop_params(self):
        return {
            "loop_write_start": False,
            "loop_write_end": False,
            "loop_write_mode": False,
            "loop_write_crossfade": False,
            "loop_write_search": False,
            "loop_refine_existing": True,
            "param_sustain_loop_start_pct": "20",
            "param_sustain_loop_end_pct": "80",
            "param_sustain_loop_search_number": "5",
            "param_sustain_loop_search_unit": "ms",
        }

    def test_detect_zone_loops_refine_existing_points_stays_near_current_loop(self):
        sr = 48000
        t = MODULE.np.arange(sr * 2, dtype=MODULE.np.float64) / sr
        samples = (0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * t)).astype(MODULE.np.float32)
        model = FakeLoopModel(samples)
        zone = model.get_zone(0)
        vals = model.read_loop(zone, "SustainLoop")
        vals.update({"start": "30000", "end": "70000"})
        model.write_loop(zone, "SustainLoop", vals)

        MODULE.SamplerProcessors.detect_zone_loops(model, self.refine_existing_loop_params(), FakeLoopAudioCache(model))

        sustain = model.read_loop(zone, "SustainLoop")
        tolerance = int(0.005 * sr) + 64  # search range + zero-crossing snap
        self.assertLessEqual(abs(int(sustain["start"]) - 30000), tolerance)
        self.assertLessEqual(abs(int(sustain["end"]) - 70000), tolerance)
        # 220 Hz: a clean seam spans a whole number of periods.
        period = sr / 220.0
        cycles = (int(sustain["end"]) - int(sustain["start"])) / period
        self.assertAlmostEqual(cycles, round(cycles), delta=0.05)

    def test_detect_zone_loops_refine_existing_points_leaves_zone_without_loop(self):
        sr = 48000
        t = MODULE.np.arange(sr * 2, dtype=MODULE.np.float64) / sr
        samples = (0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * t)).astype(MODULE.np.float32)
        model = FakeLoopModel(samples)  # default loop 0..1 = no loop yet
        logs = []

        count = MODULE.SamplerProcessors.detect_zone_loops(model, self.refine_existing_loop_params(), FakeLoopAudioCache(model), log_func=logs.append)

        sustain = model.read_loop(model.get_zone(0), "SustainLoop")
        self.assertEqual(count, 0)
        self.assertTrue(any("no sustain loop to refine" in line for line in logs))
        self.assertEqual((sustain["start"], sustain["end"]), ("0", "1"))

        # With Start and Stop also checked, zones without a loop get one from the targets.
        params = self.refine_existing_loop_params()
        params.update({"loop_write_start": True, "loop_write_end": True, "loop_write_search": True})
        MODULE.SamplerProcessors.detect_zone_loops(model, params, FakeLoopAudioCache(model))
        sustain = model.read_loop(model.get_zone(0), "SustainLoop")
        self.assertLessEqual(abs(int(sustain["start"]) - int(0.2 * len(samples))), int(0.005 * sr) + 64)

    def test_detect_zone_loops_respects_loop_mode_labels(self):
        sr = 48000
        t = MODULE.np.arange(sr * 2, dtype=MODULE.np.float64) / sr
        samples = (0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * t)).astype(MODULE.np.float32)
        model = FakeLoopModel(samples)
        audio_cache = FakeLoopAudioCache(model)

        count = MODULE.SamplerProcessors.detect_zone_loops(
            model,
            {
                "loop_detection": True,
                "release_loop_detection": True,
                "param_sustain_loop_start_pct": "20",
                "param_sustain_loop_end_pct": "80",
                "param_sustain_loop_search_number": "10",
                "param_sustain_loop_search_unit": "%",
                "param_sustain_crossfade_policy": "Custom",
                "param_sustain_crossfade_custom_number": "25",
                "param_sustain_crossfade_custom_unit": "%",
                "param_sustain_loop_mode": "back and forth",
                "param_release_loop_start_pct": "20",
                "param_release_loop_search_number": "10",
                "param_release_loop_search_unit": "%",
                "param_release_crossfade_policy": "Custom",
                "param_release_crossfade_custom_number": "25",
                "param_release_crossfade_custom_unit": "%",
                "param_release_loop_mode": "off",
            },
            audio_cache,
        )

        self.assertEqual(count, 1)
        zone = model.get_zone(0)
        self.assertEqual(model.read_loop(zone, "SustainLoop")["mode"], MODULE.SUSTAIN_MODE_VALUES["back-and-forth"])
        self.assertEqual(model.read_loop(zone, "ReleaseLoop")["mode"], MODULE.RELEASE_MODE_VALUES["off"])

    def test_detect_zone_loops_respects_per_field_write_flags(self):
        sr = 48000
        t = MODULE.np.arange(sr * 2, dtype=MODULE.np.float64) / sr
        samples = (0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * t)).astype(MODULE.np.float32)
        model = FakeLoopModel(samples)
        audio_cache = FakeLoopAudioCache(model)

        count = MODULE.SamplerProcessors.detect_zone_loops(
            model,
            {
                "loop_detection": True,
                "loop_write_start": False,
                "loop_write_end": False,
                "loop_write_mode": True,
                "loop_write_crossfade": False,
                "param_sustain_loop_start_pct": "20",
                "param_sustain_loop_end_pct": "80",
                "param_sustain_loop_search_number": "10",
                "param_sustain_loop_search_unit": "%",
                "param_sustain_crossfade_policy": "Custom",
                "param_sustain_crossfade_custom_number": "25",
                "param_sustain_crossfade_custom_unit": "%",
                "param_sustain_loop_mode": "back and forth",
            },
            audio_cache,
        )

        self.assertEqual(count, 1)
        sustain = model.read_loop(model.get_zone(0), "SustainLoop")
        self.assertEqual(sustain["start"], "0")
        self.assertEqual(sustain["end"], "1")
        self.assertEqual(sustain["mode"], MODULE.SUSTAIN_MODE_VALUES["back-and-forth"])
        self.assertEqual(sustain["crossfade"], "0")

    def test_detect_zone_loops_ignores_unchecked_parameter_values(self):
        sr = 48000
        t = MODULE.np.arange(sr * 2, dtype=MODULE.np.float64) / sr
        samples = (0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * t)).astype(MODULE.np.float32)
        model = FakeLoopModel(samples)
        zone = model.get_zone(0)
        sustain_loop = MODULE.child(zone, "SustainLoop")
        MODULE.set_value(sustain_loop, "Start", 12000)
        MODULE.set_value(sustain_loop, "End", 36000)
        MODULE.set_value(sustain_loop, "Mode", "1")
        MODULE.set_value(sustain_loop, "Crossfade", "123")
        audio_cache = FakeLoopAudioCache(model)

        count = MODULE.SamplerProcessors.detect_zone_loops(
            model,
            {
                "loop_detection": True,
                "loop_write_start": False,
                "loop_write_end": False,
                "loop_write_mode": False,
                "loop_write_crossfade": False,
                "param_sustain_loop_start_pct": "99",
                "param_sustain_loop_end_pct": "100",
                "param_sustain_loop_search_number": "0",
                "param_sustain_loop_search_unit": "%",
                "param_sustain_crossfade_policy": "Longest possible",
                "param_sustain_loop_mode": "back-and-forth",
            },
            audio_cache,
        )

        self.assertEqual(count, 0)
        sustain = model.read_loop(zone, "SustainLoop")
        self.assertEqual(sustain["start"], "12000")
        self.assertEqual(sustain["end"], "36000")
        self.assertEqual(sustain["mode"], "1")
        self.assertEqual(sustain["crossfade"], "123")

    def test_detect_zone_loops_search_checked_optimizes_from_existing_anchors(self):
        sr = 48000
        t = MODULE.np.arange(sr * 2, dtype=MODULE.np.float64) / sr
        samples = (0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * t)).astype(MODULE.np.float32)
        model = FakeLoopModel(samples)
        zone = model.get_zone(0)
        sustain_loop = MODULE.child(zone, "SustainLoop")
        MODULE.set_value(sustain_loop, "Start", 12345)
        MODULE.set_value(sustain_loop, "End", 35555)
        MODULE.set_value(sustain_loop, "Mode", "1")
        MODULE.set_value(sustain_loop, "Crossfade", "123")
        audio_cache = FakeLoopAudioCache(model)

        count = MODULE.SamplerProcessors.detect_zone_loops(
            model,
            {
                "loop_detection": True,
                "loop_write_start": False,
                "loop_write_end": False,
                "loop_write_mode": False,
                "loop_write_crossfade": False,
                "loop_write_search": True,
                "param_sustain_loop_start_pct": "99",
                "param_sustain_loop_end_pct": "100",
                "param_sustain_loop_search_number": "50",
                "param_sustain_loop_search_unit": "%",
                "param_sustain_crossfade_policy": "Longest possible",
                "param_sustain_loop_mode": "back-and-forth",
            },
            audio_cache,
        )

        self.assertEqual(count, 1)
        sustain = model.read_loop(zone, "SustainLoop")
        self.assertNotEqual((sustain["start"], sustain["end"]), ("12345", "35555"))
        self.assertEqual(sustain["mode"], "1")
        self.assertEqual(sustain["crossfade"], "123")

    def test_detect_zone_loops_keeps_locked_anchors_when_only_crossfade_is_checked(self):
        sr = 48000
        t = MODULE.np.arange(sr * 2, dtype=MODULE.np.float64) / sr
        samples = (0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * t)).astype(MODULE.np.float32)
        model = FakeLoopModel(samples)
        zone = model.get_zone(0)
        sustain_loop = MODULE.child(zone, "SustainLoop")
        MODULE.set_value(sustain_loop, "Start", 12000)
        MODULE.set_value(sustain_loop, "End", 36000)
        MODULE.set_value(sustain_loop, "Crossfade", "0")
        audio_cache = FakeLoopAudioCache(model)

        count = MODULE.SamplerProcessors.detect_zone_loops(
            model,
            {
                "loop_detection": True,
                "loop_write_start": False,
                "loop_write_end": False,
                "loop_write_mode": False,
                "loop_write_crossfade": True,
                "param_sustain_loop_start_pct": "99",
                "param_sustain_loop_end_pct": "100",
                "param_sustain_loop_search_number": "50",
                "param_sustain_loop_search_unit": "%",
                "param_sustain_crossfade_policy": "Custom",
                "param_sustain_crossfade_custom_number": "25",
                "param_sustain_crossfade_custom_unit": "%",
            },
            audio_cache,
        )

        self.assertEqual(count, 1)
        sustain = model.read_loop(zone, "SustainLoop")
        self.assertEqual(sustain["start"], "12000")
        self.assertEqual(sustain["end"], "36000")
        self.assertGreater(int(sustain["crossfade"]), 0)

    def test_detect_release_loops_keeps_locked_stop_when_only_crossfade_is_checked(self):
        sr = 48000
        t = MODULE.np.arange(sr * 2, dtype=MODULE.np.float64) / sr
        samples = (0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * t)).astype(MODULE.np.float32)
        model = FakeLoopModel(samples)
        zone = model.get_zone(0)
        release_loop = MODULE.child(zone, "ReleaseLoop")
        MODULE.set_value(release_loop, "Start", 12000)
        MODULE.set_value(release_loop, "End", 36000)
        MODULE.set_value(release_loop, "Crossfade", "0")
        audio_cache = FakeLoopAudioCache(model)

        count = MODULE.SamplerProcessors.detect_zone_loops(
            model,
            {
                "release_loop_detection": True,
                "release_loop_write_start": False,
                "release_loop_write_end": False,
                "release_loop_write_mode": False,
                "release_loop_write_crossfade": True,
                "param_release_loop_start_pct": "99",
                "param_release_loop_start_unit": "%",
                "param_release_loop_search_number": "50",
                "param_release_loop_search_unit": "%",
                "param_release_crossfade_policy": "Custom",
                "param_release_crossfade_custom_number": "25",
                "param_release_crossfade_custom_unit": "%",
                "param_release_threshold": "0.08",
                "param_next_activity_threshold": "0.08",
            },
            audio_cache,
        )

        self.assertEqual(count, 1)
        release = model.read_loop(zone, "ReleaseLoop")
        self.assertEqual(release["start"], "12000")
        self.assertEqual(release["end"], "36000")
        self.assertGreater(int(release["crossfade"]), 0)

    def test_detect_release_loops_prefers_stable_tail_after_note_end(self):
        sr = 48000
        note_t = MODULE.np.arange(sr, dtype=MODULE.np.float64) / sr
        tail_t = MODULE.np.arange(sr // 2, dtype=MODULE.np.float64) / sr
        note = 0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * note_t)
        tail = 0.04 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * tail_t)
        samples = MODULE.np.concatenate([note, tail]).astype(MODULE.np.float32)
        model = FakeLoopModel(samples)
        audio_cache = FakeLoopAudioCache(model)

        count = MODULE.SamplerProcessors.detect_zone_loops(
            model,
            {
                "release_loop_detection": True,
                "param_release_loop_start_pct": "20",
                "param_release_loop_search_number": "10",
                "param_release_loop_search_unit": "%",
                "param_release_crossfade_policy": "Custom",
                "param_release_crossfade_custom_number": "25",
                "param_release_crossfade_custom_unit": "%",
                "param_release_threshold": "0.08",
                "param_next_activity_threshold": "0.08",
            },
            audio_cache,
        )

        self.assertEqual(count, 1)
        release = model.read_loop(model.get_zone(0), "ReleaseLoop")
        self.assertGreaterEqual(int(release["start"]), sr)
        self.assertEqual(int(release["end"]), len(samples))

    def test_detect_release_loops_supports_negative_offset_from_note_end(self):
        sr = 48000
        note_t = MODULE.np.arange(sr, dtype=MODULE.np.float64) / sr
        tail_t = MODULE.np.arange(sr // 2, dtype=MODULE.np.float64) / sr
        note = 0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * note_t)
        tail = 0.04 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * tail_t)
        samples = MODULE.np.concatenate([note, tail]).astype(MODULE.np.float32)
        model = FakeLoopModel(samples)
        audio_cache = FakeLoopAudioCache(model)

        count = MODULE.SamplerProcessors.detect_zone_loops(
            model,
            {
                "release_loop_detection": True,
                "param_release_loop_start_reference": "offset from note end",
                "param_release_loop_start_pct": "-80",
                "param_release_loop_start_unit": "ms",
                "param_release_loop_search_number": "0",
                "param_release_loop_search_unit": "%",
                "param_release_crossfade_policy": "No fade",
                "param_release_threshold": "0.08",
                "param_next_activity_threshold": "0.08",
            },
            audio_cache,
        )

        self.assertEqual(count, 1)
        release = model.read_loop(model.get_zone(0), "ReleaseLoop")
        self.assertLess(int(release["start"]), sr)
        self.assertEqual(int(release["end"]), len(samples))

    def test_optimize_zone_crossfades_updates_release_loop_too(self):
        sr = 48000
        t = MODULE.np.arange(sr * 2, dtype=MODULE.np.float64) / sr
        samples = (0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * t)).astype(MODULE.np.float32)
        model = FakeLoopModel(samples)
        zone = model.get_zone(0)
        for loop_tag in ("SustainLoop", "ReleaseLoop"):
            loop = MODULE.child(zone, loop_tag)
            MODULE.set_value(loop, "Start", 9600)
            MODULE.set_value(loop, "End", 38400)
            MODULE.set_value(loop, "Mode", "1")
            MODULE.set_value(loop, "Crossfade", "0")
        audio_cache = FakeLoopAudioCache(model)

        count = MODULE.SamplerProcessors.optimize_zone_crossfades(
            model,
            {
                "loop_detection": True,
                "release_loop_detection": True,
                "crossfade_optimization": True,
                "release_crossfade_optimization": True,
                "param_sustain_crossfade_min_number": "500",
                "param_sustain_crossfade_min_unit": "samples",
                "param_sustain_crossfade_max_number": "50",
                "param_sustain_crossfade_max_unit": "%",
                "param_sustain_crossfade_penalty": "0.35",
                "param_release_crossfade_min_number": "500",
                "param_release_crossfade_min_unit": "samples",
                "param_release_crossfade_max_number": "50",
                "param_release_crossfade_max_unit": "%",
                "param_release_crossfade_penalty": "0.35",
            },
            audio_cache,
        )

        self.assertEqual(count, 1)
        sustain = model.read_loop(zone, "SustainLoop")
        release = model.read_loop(zone, "ReleaseLoop")
        self.assertGreater(int(sustain["crossfade"]), 0)
        self.assertEqual(sustain["crossfade"], release["crossfade"])

    def test_optimize_zone_crossfades_clamps_to_loop_start_preroll(self):
        sr = 48000
        t = MODULE.np.arange(sr, dtype=MODULE.np.float64) / sr
        samples = (0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 220.0 * t)).astype(MODULE.np.float32)
        model = FakeLoopModel(samples)
        zone = model.get_zone(0)
        sustain_loop = MODULE.child(zone, "SustainLoop")
        MODULE.set_value(sustain_loop, "Start", 100)
        MODULE.set_value(sustain_loop, "End", 2000)
        MODULE.set_value(sustain_loop, "Crossfade", "0")
        audio_cache = FakeLoopAudioCache(model)
        original_optimizer = MODULE.AudioAnalysis.optimize_crossfade_samples
        MODULE.AudioAnalysis.optimize_crossfade_samples = staticmethod(lambda *args, **kwargs: 500)
        try:
            count = MODULE.SamplerProcessors.optimize_zone_crossfades(
                model,
                {
                    "loop_detection": True,
                    "crossfade_optimization": True,
                    "param_sustain_crossfade_min_number": "500",
                    "param_sustain_crossfade_min_unit": "samples",
                    "param_sustain_crossfade_max_number": "500",
                    "param_sustain_crossfade_max_unit": "samples",
                },
                audio_cache,
            )
        finally:
            MODULE.AudioAnalysis.optimize_crossfade_samples = original_optimizer

        self.assertEqual(count, 1)
        sustain = model.read_loop(zone, "SustainLoop")
        self.assertEqual(sustain["crossfade"], "100")

    def test_detect_zone_loop_detunes_updates_sustain_and_release(self):
        sr = 48000
        duration = 1.0
        t = MODULE.np.arange(int(sr * duration), dtype=MODULE.np.float64) / sr
        samples = (0.4 * MODULE.np.sin(2.0 * MODULE.np.pi * 440.0 * t)).astype(MODULE.np.float32)
        model = FakeLoopModel(samples)
        zone = model.get_zone(0)
        sustain = MODULE.child(zone, "SustainLoop")
        release = MODULE.child(zone, "ReleaseLoop")
        MODULE.set_value(sustain, "Start", 0)
        MODULE.set_value(sustain, "End", 100)
        MODULE.set_value(release, "Start", len(samples) - 100)
        MODULE.set_value(release, "End", len(samples))
        audio_cache = FakeLoopAudioCache(model)

        count = MODULE.SamplerProcessors.detect_zone_loop_detunes(
            model,
            {"loop_detune_detection": True, "release_loop_detune_detection": True},
            audio_cache,
        )

        self.assertEqual(count, 1)
        self.assertNotEqual(model.read_loop(zone, "SustainLoop")["detune"], "0")
        self.assertNotEqual(model.read_loop(zone, "ReleaseLoop")["detune"], "0")

    def test_apply_global_values_updates_envelope(self):
        model = self.load_model("test01.adv")

        model.apply_global_values(
            {
                "param_env_attack_ms": "12.5",
                "param_env_decay_ms": "345",
                "param_env_sustain": "0.8",
                "param_env_release_ms": "67",
                "param_env_attack_shape": "25",
                "param_env_decay_shape": "-50",
                "param_env_release_shape": "75",
            },
            {
                "planned_envelope_time": True,
                "planned_envelope_shape": True,
            },
        )

        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Envelope/AttackTime"), "12.5")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Envelope/DecayTime"), "345")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Envelope/SustainLevel"), "0.8")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Envelope/ReleaseTime"), "67")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Envelope/AttackSlope"), "0.25")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Envelope/DecaySlope"), "-0.5")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Envelope/ReleaseSlope"), "0.75")

    def test_apply_global_values_updates_generic_lfo_manual_nodes(self):
        model = self.load_model("test01.adv")

        model.apply_global_values(
            {
                "param_lfo_manual::Lfo/IsOn": "false",
                "param_lfo_manual::Lfo/Slot/Value/SimplerLfo/Frequency": "7.5",
                "param_lfo_manual::AuxLfos.0/IsOn": "true",
                "param_lfo_value::VelDst/ModConnections.0/Amount": "77",
                "param_lfo_value::MidiCtrl.0/Feedback": "1",
            },
            {
                "param_lfo_manual::Lfo/IsOn": True,
                "param_lfo_manual::Lfo/Slot/Value/SimplerLfo/Frequency": True,
                "param_lfo_manual::AuxLfos.0/IsOn": True,
                "param_lfo_value::VelDst/ModConnections.0/Amount": True,
                "param_lfo_value::MidiCtrl.0/Feedback": True,
            },
        )

        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Lfo/IsOn"), "false")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Lfo/Slot/Value/SimplerLfo/Frequency"), "7.5")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "AuxLfos.0/IsOn"), "true")
        self.assertEqual(MODULE.get_value_by_path(model.root, "VelDst/ModConnections.0/Amount"), "77")
        self.assertEqual(MODULE.get_value_by_path(model.root, "MidiCtrl.0/Feedback"), "1")

    def test_apply_global_values_creates_aux_lfo_but_skips_optional_missing_routing_nodes(self):
        model = self.load_model("test01.adv")

        model.apply_global_values(
            {
                "param_lfo_manual::AuxLfos.0/Slot/Value/SimplerAuxLfo/Frequency": "6.25",
                "param_lfo_value::AuxLfos.0/Slot/Value/SimplerAuxLfo/ModDst/ModConnections.0/Amount": "17",
                "param_lfo_value::MidiCtrl.7/Feedback": "1",
            },
            {
                "param_lfo_manual::AuxLfos.0/Slot/Value/SimplerAuxLfo/Frequency": True,
                "param_lfo_value::AuxLfos.0/Slot/Value/SimplerAuxLfo/ModDst/ModConnections.0/Amount": True,
                "param_lfo_value::MidiCtrl.7/Feedback": True,
            },
        )

        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "AuxLfos.0/Slot/Value/SimplerAuxLfo/Frequency"), "6.25")
        self.assertIsNone(MODULE.get_value_by_path(model.root, "AuxLfos.0/Slot/Value/SimplerAuxLfo/ModDst/ModConnections.0/Amount"))
        self.assertIsNone(MODULE.get_value_by_path(model.root, "MidiCtrl.7/Feedback"))

    def test_apply_global_values_updates_generic_midi_routing_nodes(self):
        model = self.load_model("test01.adv")

        model.apply_global_values(
            {
                "param_midi_value::KeyDst/ModConnections.0/Connection": "Off",
                "param_midi_value::VelDst/ModConnections.0/Connection": "Sample Selector (M)",
                "param_midi_value::MidiCtrl.0/Feedback": "1",
            },
            {
                "param_midi_value::KeyDst/ModConnections.0/Connection": True,
                "param_midi_value::VelDst/ModConnections.0/Connection": True,
                "param_midi_value::MidiCtrl.0/Feedback": True,
            },
        )

        self.assertEqual(MODULE.get_value_by_path(model.root, "KeyDst/ModConnections.0/Connection"), "0")
        self.assertEqual(MODULE.get_value_by_path(model.root, "VelDst/ModConnections.0/Connection"), "1")
        self.assertEqual(MODULE.get_value_by_path(model.root, "MidiCtrl.0/Feedback"), "1")

    def test_friendly_parameter_label_simplifies_internal_paths(self):
        self.assertEqual(
            MODULE.friendly_parameter_label("Filter/Slot/Value/SimplerFilter/Type", "Filter"),
            "Filter type",
        )
        self.assertEqual(
            MODULE.friendly_parameter_label("Filter/Slot/Value/SimplerFilter/Envelope/AttackTime", "Filter"),
            "Envelope attack time",
        )
        self.assertEqual(
            MODULE.friendly_parameter_label("KeyDst/ModConnections.0/Connection", "KeyDst"),
            "Mod connection 0 connection",
        )

    def test_apply_global_values_updates_generic_filter_manual_nodes(self):
        model = self.load_model("test01.adv")

        model.apply_global_values(
            {
                "param_filter_manual::Filter/IsOn": "false",
                "param_filter_manual::Filter/Slot/Value/SimplerFilter/Freq": "1234.5",
                "param_filter_manual::Filter/Slot/Value/SimplerFilter/Envelope/Amount": "0.25",
                "param_filter_manual::Shaper/Slot/Value/SimplerShaper/Amount": "42",
            },
            {
                "param_filter_manual::Filter/IsOn": True,
                "param_filter_manual::Filter/Slot/Value/SimplerFilter/Freq": True,
                "param_filter_manual::Filter/Slot/Value/SimplerFilter/Envelope/Amount": True,
                "param_filter_manual::Shaper/Slot/Value/SimplerShaper/Amount": True,
            },
        )

        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Filter/IsOn"), "false")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Filter/Slot/Value/SimplerFilter/Freq"), "1234.5")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Filter/Slot/Value/SimplerFilter/Envelope/Amount"), "0.25")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Shaper/Slot/Value/SimplerShaper/Amount"), "42")

    def test_apply_global_values_synthesizes_missing_filter_and_shaper_nodes(self):
        model = self.load_model("test01.adv")

        model.apply_global_values(
            {
                "param_filter_manual::Filter/Slot/Value/SimplerFilter/Freq": "987.6",
                "param_filter_manual::Filter/Slot/Value/SimplerFilter/Envelope/Amount": "12",
                "param_filter_manual::Shaper/Slot/Value/SimplerShaper/Amount": "23",
            },
            {
                "param_filter_manual::Filter/Slot/Value/SimplerFilter/Freq": True,
                "param_filter_manual::Filter/Slot/Value/SimplerFilter/Envelope/Amount": True,
                "param_filter_manual::Shaper/Slot/Value/SimplerShaper/Amount": True,
            },
        )

        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Filter/Slot/Value/SimplerFilter/Freq"), "987.6")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Filter/Slot/Value/SimplerFilter/Envelope/Amount"), "12")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Shaper/Slot/Value/SimplerShaper/Amount"), "23")

    def test_apply_global_values_updates_default_preset_simple_fields(self):
        model = self.load_model("test01.adv")

        model.apply_global_values(
            {
                "player_loopmod_sample_start": "0.25",
                "player_loopmod_loop_on": True,
                "player_reverse": True,
                "pitch_transpose_key": "12",
                "pitch_transpose_fine": "-7",
                "globals_pitch_bend_range": "3",
                "globals_mpe_pitch_bend_range": "24",
                "amp_panorama": "0.4",
                "env_attack_level": "0.5",
                "oneshot_sustain_mode": "1",
                "globals_portamento_time": "120",
                "globals_env_include_attack": False,
                "mmap_load_in_ram": True,
                "mmap_layer_crossfade": "0.35",
                "view_zone_editor_visible": False,
                "preset_user_name": "renamed preset",
                "preset_creator": "Codex Test",
            },
            {
                "player_loopmod_sample_start": True,
                "player_loopmod_loop_on": True,
                "player_reverse": True,
                "pitch_transpose_key": True,
                "pitch_transpose_fine": True,
                "globals_pitch_bend_range": True,
                "globals_mpe_pitch_bend_range": True,
                "amp_panorama": True,
                "env_attack_level": True,
                "oneshot_sustain_mode": True,
                "globals_portamento_time": True,
                "globals_env_include_attack": True,
                "mmap_load_in_ram": True,
                "mmap_layer_crossfade": True,
                "view_zone_editor_visible": True,
                "preset_user_name": True,
                "preset_creator": True,
            },
        )

        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Player/LoopModulators/SampleStart"), "0.25")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Player/LoopModulators/LoopOn"), "true")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Player/Reverse"), "true")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Pitch/TransposeKey"), "12")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Pitch/TransposeFine"), "-7")
        self.assertEqual(MODULE.get_value_by_path(model.root, "Globals/PitchBendRange"), "3")
        self.assertEqual(MODULE.get_value_by_path(model.root, "Globals/MpePitchBendRange"), "24")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Panorama"), "0.4")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Envelope/AttackLevel"), "0.5")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/OneShotEnvelope/SustainMode"), "1")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "AuxEnv/IsOn"), "false")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Globals/PortamentoTime"), "120")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Globals/EnvScale/EnvTimeIncludeAttack"), "false")
        self.assertEqual(MODULE.get_value_by_path(model.root, "MultiSampleMap/LoadInRam"), "true")
        self.assertEqual(MODULE.get_value_by_path(model.root, "MultiSampleMap/LayerCrossfade"), "0.35")
        self.assertEqual(MODULE.get_value_by_path(model.root, "ViewSettings/ZoneEditorVisible"), "false")
        self.assertEqual(MODULE.find_first_value_node_by_tag(model.root, "UserName").attrib.get("Value"), "renamed preset")
        self.assertEqual(model.creator(), "Codex Test")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Player/SubOsc/IsOn"), "false")

    def test_apply_global_values_updates_individual_envelope_parameters(self):
        model = self.load_model("test01.adv")

        model.apply_global_values(
            {
                "param_env_attack_ms": "3.5",
                "param_env_decay_ms": "999",
                "param_env_sustain": "0.25",
                "param_env_release_ms": "44",
                "param_env_attack_shape": "25",
                "param_env_decay_shape": "-50",
                "param_env_release_shape": "75",
            },
            {
                "param_env_attack_ms": True,
                "param_env_decay_ms": False,
                "param_env_sustain": True,
                "param_env_release_ms": False,
                "param_env_attack_shape": True,
                "param_env_decay_shape": False,
                "param_env_release_shape": True,
            },
        )

        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Envelope/AttackTime"), "3.5")
        self.assertNotEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Envelope/DecayTime"), "999")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Envelope/SustainLevel"), "0.25")
        self.assertNotEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Envelope/ReleaseTime"), "44")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Envelope/AttackSlope"), "0.25")
        self.assertNotEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Envelope/DecaySlope"), "-0.5")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "VolumeAndPan/Envelope/ReleaseSlope"), "0.75")

    def test_rewrite_relative_sample_paths_recomputes_relative_path(self):
        model = self.load_model("test01.adv")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            adv_dir = tmp / "preset_dir"
            adv_dir.mkdir()
            sample_dir = tmp / "samples"
            sample_dir.mkdir()
            sample_path = sample_dir / "sample.wav"
            sample_path.write_bytes(b"RIFFTEST")
            model.source_path = adv_dir / "preset.adv"
            model.set_zone_sample_reference(model.get_zone(0), absolute_path=str(sample_path), relative_path="")

            count = MODULE.SamplerProcessors.rewrite_relative_sample_paths(model, {})

            self.assertEqual(count, 1)
            self.assertEqual(
                model.extract_sample_path(model.get_zone(0))[1],
                MODULE.os.path.relpath(str(sample_path), str(adv_dir)).replace("\\", "/"),
            )

    def test_extract_sample_path_supports_relative_path_elements(self):
        zone = MODULE.ET.Element("MultiSamplePart")
        sample_ref = MODULE.ET.SubElement(zone, "SampleRef")
        file_ref = MODULE.ET.SubElement(sample_ref, "FileRef")
        rel = MODULE.ET.SubElement(file_ref, "RelativePath")
        MODULE.ET.SubElement(rel, "RelativePathElement", Dir="Samples")
        MODULE.ET.SubElement(rel, "RelativePathElement", Dir="Imported")
        MODULE.ET.SubElement(rel, "RelativePathElement", Dir="Scc1t2")
        name = MODULE.ET.SubElement(file_ref, "Name")
        name.set("Value", "SYNVX70.aif")
        data = MODULE.ET.SubElement(file_ref, "Data")
        data.text = "43003A005C0064006100740061005C00550073006500720020004C006900620072006100720079005C00530059004E0056005800370030002E006100690066000000"
        search_hint = MODULE.ET.SubElement(file_ref, "SearchHint")
        path_hint = MODULE.ET.SubElement(search_hint, "PathHint")
        MODULE.ET.SubElement(path_hint, "RelativePathElement", Dir="data")
        MODULE.ET.SubElement(path_hint, "RelativePathElement", Dir="ableton 9 library")
        MODULE.ET.SubElement(path_hint, "RelativePathElement", Dir="User Library")
        MODULE.ET.SubElement(path_hint, "RelativePathElement", Dir="Samples")
        MODULE.ET.SubElement(path_hint, "RelativePathElement", Dir="Imported")
        MODULE.ET.SubElement(path_hint, "RelativePathElement", Dir="Scc1t2")
        model = MODULE.SamplerAdvModel.__new__(MODULE.SamplerAdvModel)

        sample_path, relative_path = model.extract_sample_path(zone)

        self.assertEqual(relative_path, "Samples/Imported/Scc1t2/SYNVX70.aif")
        self.assertEqual(sample_path, "C:\\data\\User Library\\SYNVX70.aif")

    def test_resolve_sample_file_falls_back_to_basename_search(self):
        zone = MODULE.ET.Element("MultiSamplePart")
        sample_ref = MODULE.ET.SubElement(zone, "SampleRef")
        file_ref = MODULE.ET.SubElement(sample_ref, "FileRef")
        path = MODULE.ET.SubElement(file_ref, "Path")
        path.set("Value", "C:\\missing\\SYNVX70.aif")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            adv_dir = tmp / "Presets"
            sample_dir = tmp / "Samples" / "Imported"
            adv_dir.mkdir()
            sample_dir.mkdir(parents=True)
            sample_path = sample_dir / "SYNVX70.aif"
            sample_path.write_bytes(b"AIFF")

            model = MODULE.SamplerAdvModel.__new__(MODULE.SamplerAdvModel)
            model.source_path = adv_dir / "preset.adv"

            self.assertEqual(model.resolve_sample_file(zone), sample_path.resolve())

    def test_app_backup_dir_is_next_to_processor_script(self):
        self.assertEqual(MODULE.app_backup_dir(), Path(MODULE.__file__).resolve().parent / "_adv_backups")
        self.assertEqual(MODULE.next_backup_path(Path("somewhere") / "preset.adv").parent, MODULE.app_backup_dir())

    def test_relink_samples_from_folder_matches_by_basename(self):
        model = self.load_model("test01.adv")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            adv_dir = tmp / "preset_dir"
            adv_dir.mkdir()
            old_dir = tmp / "old"
            old_dir.mkdir()
            new_dir = tmp / "new"
            new_dir.mkdir()
            old_path = old_dir / "sample.wav"
            new_path = new_dir / "sample.wav"
            old_path.write_bytes(b"OLD")
            new_path.write_bytes(b"NEW")
            model.source_path = adv_dir / "preset.adv"
            model.set_zone_sample_reference(model.get_zone(0), absolute_path=str(old_path), relative_path="")

            count = MODULE.SamplerProcessors.relink_samples_from_folder(
                model,
                {"param_sample_relink_folder": str(new_dir), "param_sample_relink_relative": True},
            )

            self.assertEqual(count, 1)
            self.assertEqual(model.extract_sample_path(model.get_zone(0))[0], str(new_path.resolve()))

    def test_copy_rename_relink_samples_copies_and_updates_reference(self):
        model = self.load_model("test01.adv")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            adv_dir = tmp / "preset_dir"
            adv_dir.mkdir()
            source_dir = tmp / "source"
            source_dir.mkdir()
            out_dir = tmp / "copied"
            sample_path = source_dir / "tone.wav"
            sample_path.write_bytes(b"TONE")
            model.source_path = adv_dir / "preset.adv"
            model.set_zone_sample_reference(model.get_zone(0), absolute_path=str(sample_path), relative_path="")

            count = MODULE.SamplerProcessors.copy_rename_relink_samples(
                model,
                {
                    "param_sample_copy_folder": str(out_dir),
                    "param_sample_copy_pattern": "[preset]_[sample]",
                    "param_sample_copy_relative": True,
                },
            )

            self.assertEqual(count, 1)
            abs_path, rel_path = model.extract_sample_path(model.get_zone(0))
            self.assertTrue(Path(abs_path).exists())
            self.assertTrue(Path(abs_path).name.endswith(".wav"))
            self.assertIn("tone", Path(abs_path).stem.lower())
            self.assertTrue(rel_path)

    def test_zone_summary_and_apply_zone_values_support_tune_scale(self):
        model = self.load_model("test01.adv")
        summary = model.read_zone_summary(0)
        self.assertNotEqual(summary["tune_scale"], "")

        zone_values = {
            "name": summary["name"],
            "volume_db": "{:.4f}".format(summary["volume_db"]),
            "root_key": summary["root_key"],
            "detune": summary["detune"],
            "tune_scale": "87.5",
            "sample_start": summary["sample_start"],
            "sample_end": summary["sample_end"],
        }
        range_values = {}
        for prefix, source_key in (("key", "key_range"), ("vel", "velocity_range"), ("sel", "selector_range")):
            for sub in ("min", "max", "xfade_min", "xfade_max"):
                range_values["{}_{}".format(prefix, sub)] = summary[source_key][sub]
        loop_values = {}
        for prefix, source_key in (("sustain", "sustain_loop"), ("release", "release_loop")):
            for sub in ("start", "end", "mode", "crossfade", "detune"):
                loop_values["{}_{}".format(prefix, sub)] = summary[source_key][sub]

        model.apply_zone_values(0, zone_values, range_values, loop_values)

        self.assertEqual(MODULE.get_value(model.get_zone(0), "TuneScale", ""), "87.5")

    def test_read_global_summary_and_apply_global_values_support_globals_num_voices(self):
        model = self.load_model("test01.adv")

        self.assertEqual(model.read_global_summary()["voices"], "7")

        model.apply_global_values({"voices": "9"}, {"voices": True})

        self.assertEqual(MODULE.get_value_by_path(model.root, "Globals/NumVoices"), "9")

    def test_apply_global_values_updates_interpolation_and_pitch_bend_ranges(self):
        model = self.load_model("test01.adv")

        model.apply_global_values(
            {
                "player_interpolation_mode": "1",
                "globals_pitch_bend_range": "24",
                "globals_mpe_pitch_bend_range": "48",
            },
            {
                "player_interpolation_mode": True,
                "globals_pitch_bend_range": True,
                "globals_mpe_pitch_bend_range": True,
            },
        )

        self.assertEqual(MODULE.get_value_by_path(model.root, "Player/InterpolationMode"), "1")
        self.assertEqual(MODULE.get_value_by_path(model.root, "Globals/PitchBendRange"), "24")
        self.assertEqual(MODULE.get_value_by_path(model.root, "Globals/MpePitchBendRange"), "48")

    def test_apply_global_values_updates_default_tune_scale_for_all_zones(self):
        model = self.load_model("test02.adv")

        model.apply_global_values(
            {"param_default_tune_scale": "-200"},
            {"default_tune_scale": True},
        )

        values = [MODULE.get_value(model.get_zone(i), "TuneScale", "") for i in range(model.zone_count())]
        self.assertEqual(values, ["-200", "-200", "-200"])

    def test_apply_global_values_synthesizes_aux_env_pitch_env_and_sub_osc_nodes(self):
        model = self.load_model("test01.adv")

        model.apply_global_values(
            {
                "param_aux_env_manual::AuxEnv/Slot/Value/SimplerAuxEnvelope/AttackTime": "12.5",
                "param_aux_env_value::AuxEnv/Slot/Value/SimplerAuxEnvelope/ModDst/ModConnections.0/Amount": "33",
                "param_pitch_env_manual::Pitch/Envelope/Slot/Value/SimplerPitchEnvelope/Amount": "-7",
                "param_sub_osc_manual::Player/SubOsc/Slot/Value/SimplerSubOsc/Type": "5",
            },
            {
                "param_aux_env_manual::AuxEnv/Slot/Value/SimplerAuxEnvelope/AttackTime": True,
                "param_aux_env_value::AuxEnv/Slot/Value/SimplerAuxEnvelope/ModDst/ModConnections.0/Amount": True,
                "param_pitch_env_manual::Pitch/Envelope/Slot/Value/SimplerPitchEnvelope/Amount": True,
                "param_sub_osc_manual::Player/SubOsc/Slot/Value/SimplerSubOsc/Type": True,
            },
        )

        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "AuxEnv/Slot/Value/SimplerAuxEnvelope/AttackTime"), "12.5")
        self.assertEqual(MODULE.get_value_by_path(model.root, "AuxEnv/Slot/Value/SimplerAuxEnvelope/ModDst/ModConnections.0/Amount"), "33")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Pitch/Envelope/Slot/Value/SimplerPitchEnvelope/Amount"), "-7")
        self.assertEqual(MODULE.get_manual_value_by_path(model.root, "Player/SubOsc/Slot/Value/SimplerSubOsc/Type"), "5")

        self.assertEqual(model.root.find("MultiSampler/AuxEnv/Slot/Value/SimplerAuxEnvelope").attrib.get("Id"), "0")
        self.assertEqual(model.root.find("MultiSampler/Pitch/Envelope/Slot/Value/SimplerPitchEnvelope").attrib.get("Id"), "0")
        self.assertEqual(model.root.find("MultiSampler/Player/SubOsc/Slot/Value/SimplerSubOsc").attrib.get("Id"), "0")


if __name__ == "__main__":
    unittest.main()
