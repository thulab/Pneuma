import importlib.util
import json
import os
import random
import subprocess
import tempfile
import unittest
import struct
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from data_provider.data_loader import (QARCompactAnomalyDataset, QARCompactForecastDataset, QARFlightDataset,
                                       QARForecastAnomalyDataset, qar_time_sort_key, qar_time_key_int)
from data_provider.pneuma_files import SUBSETS, list_flights
from data_provider.pneuma_tsfile import classification_protocol, feature_names, read_pneuma, window_spec, with_history
from utils.benchmark_metrics import precision_at_recall
from utils.run_metadata import seed_everything

ROOT = Path(__file__).resolve().parents[1]


def load_script(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RankingTests(unittest.TestCase):
    def test_first_recall_crossing_is_not_envelope(self):
        result = precision_at_recall([0, 1, 1, 1], [4, 3, 2, 1])
        self.assertEqual(result['precision'], 0.5)
        self.assertEqual(result['max_precision_at_recall_ge_target'], 0.75)

    def test_best_precision_reports_its_own_threshold_and_counts(self):
        result = precision_at_recall([0, 1, 1, 0, 1], [5, 4, 3, 2, 1], rule='best_precision')
        self.assertEqual(result['first_crossing_precision'], 0.5)
        self.assertEqual(result['precision'], 2 / 3)
        self.assertEqual((result['threshold'], result['tp'], result['fp']), (3, 2, 1))
        tied = precision_at_recall([1, 1, 0], [3, 2, 1], rule='best_precision')
        self.assertEqual((tied['precision'], tied['threshold']), (1, 3))

    def test_include_tied_scores(self):
        result = precision_at_recall([1, 0, 1], [0.9, 0.9, 0.1])
        self.assertEqual((result['tp'], result['fp']), (1, 1))

    def test_perfect_low_recall_does_not_mean_perfect_accuracy(self):
        result = precision_at_recall([1, 0, 0, 1], [0.9, 0.8, 0.7, 0.1])
        self.assertEqual(result['precision'], 1.0)
        self.assertEqual(result['achieved_recall'], 0.5)

    def test_no_positive_is_undefined(self):
        self.assertIsNone(precision_at_recall([0, 0], [1, 2])['precision'])

    def test_invalid_inputs(self):
        for labels, scores in [([], []), ([1], [float('nan')]), ([2], [1]), ([0, 1], [1])]:
            with self.assertRaises(ValueError):
                precision_at_recall(labels, scores)


class SubsetNamingTests(unittest.TestCase):
    SUBSETS = ['320-DIFF', '320-HPV', '320-PRV', '320-WEAV', '320-LOW',
               '321-DIFF', '321-WEAV', '787-CAC', '777-PRSOV']

    def test_archive_parsers_recognize_every_subset(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'pneuma.zip'
            with zipfile.ZipFile(archive, 'w') as output:
                for subset in self.SUBSETS:
                    for label in ['normal', 'fault_warning']:
                        output.writestr(f'Pneuma/{subset}/{label}/sample_000001.tsfile', b'sample')
                output.writestr('Pneuma/manifest.json', '{}')
                output.writestr('Pneuma/unknown/normal/sample.tsfile', b'ignored')
            for subset in self.SUBSETS:
                flights = list_flights(archive, subset)
                self.assertEqual({f.label for f in flights}, {0, 1})
                self.assertEqual(len(flights), 2)
            selection = load_script('subset_selection', 'tools/prepare/make_tsfile_subset.py')
            self.assertEqual(len(selection.scan_zip(archive, set(self.SUBSETS))), 18)

    def test_aircraft_specific_preprocessing_modes(self):
        self.assertEqual(tuple(self.SUBSETS), SUBSETS)
        for subset, length, channels in [('320-DIFF', 2235, 16), ('787-CAC', 2920, 20), ('777-PRSOV', 2235, 8)]:
            self.assertEqual(len(feature_names(subset)), channels)
            self.assertEqual(sum(p+q for _, _, p, q in window_spec(subset)), length)
            self.assertEqual(window_spec(subset, 'predict_2_3'), ((2, 3, 30, 50),))

    def test_directory_input_keeps_archive_order_and_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            raw = directory / 'raw'
            archive = directory / 'pneuma.zip'
            with zipfile.ZipFile(archive, 'w') as output:
                for subset in self.SUBSETS:
                    for label in ['normal', 'fault_warning']:
                        for ordinal in [3, 1, 2]:
                            relative = f'{subset}/{label}/sample_{ordinal:06d}.tsfile'
                            path = raw / relative
                            path.parent.mkdir(parents=True, exist_ok=True)
                            path.write_bytes(b'sample')
                            output.writestr('Pneuma/' + relative, b'sample')
            for subset in self.SUBSETS:
                identity = lambda f: (f.source, f.time, f.label)
                self.assertEqual(list(map(identity, list_flights(raw, subset))),
                                 list(map(identity, list_flights(archive, subset))))

    def test_numbered_samples_preserve_order_across_labels_and_splits(self):
        selection = load_script('numbered_selection', 'tools/prepare/make_tsfile_subset.py')
        sources = [f'Pneuma/320-DIFF/{["normal", "fault_warning"][i % 2]}/sample_{i:06d}.tsfile' for i in range(1, 31)]
        shuffled = sources[::2][::-1] + sources[1::2][::-1]
        for key in [selection.time_key_from_source,
                    qar_time_key_int, qar_time_sort_key]:
            self.assertEqual(sorted(shuffled, key=key), sources)
        self.assertEqual([qar_time_key_int(s) for s in sources], list(range(1, 31)))
        for flag in ['TRAIN', 'VAL', 'TEST']:
            expected = QARFlightDataset._split_by_flag_per_class(
                sources, flag, label_fn=lambda s: {'normal': 0, 'fault_warning': 1}[s.split('/')[2]])
            actual = QARFlightDataset._split_by_flag_per_class(
                shuffled, flag, label_fn=lambda s: {'normal': 0, 'fault_warning': 1}[s.split('/')[2]], key_fn=qar_time_key_int)
            self.assertEqual(actual, sorted(expected, key=qar_time_key_int))

    def test_native_classification_splits_cover_each_flight_once(self):
        from data_provider.data_factory import data_dict

        archive = ROOT / 'examples/qar_context60/data/synthetic_flights.zip'
        args = SimpleNamespace(pneuma_subset='320-DIFF', qar_split_strategy='per_class_chrono')
        self.assertIs(data_dict['QAR'], data_dict['QAR_shift'])
        partitions = []
        for flag in ('TRAIN', 'VAL', 'TEST'):
            dataset = QARFlightDataset(args, archive, flag=flag)
            self.assertEqual(dataset.class_names, ['normal', 'fault_warning'])
            self.assertEqual(set(dataset._compact_labels[dataset.samples]), {0, 1})
            for i, row in enumerate(dataset.samples):
                sequence, label, mask = dataset[i]
                self.assertEqual(sequence.shape[0], len(mask))
                self.assertEqual(label.item(), dataset._compact_labels[row])
            partitions.append(set(dataset.samples))
        self.assertEqual(set.union(*partitions), set(range(24)))
        self.assertEqual(sum(map(len, partitions)), 24)

    def test_seed_repeats_and_changes_initialization(self):
        def sample(seed):
            seed_everything(seed)
            return random.random(), np.random.rand(), torch.rand(3)
        a, b, c = sample(2021), sample(2021), sample(2022)
        self.assertEqual(a[:2], b[:2])
        self.assertTrue(torch.equal(a[2], b[2]))
        self.assertFalse(torch.equal(a[2], c[2]))

    def test_split_boundary_modes_are_explicit(self):
        with patch.dict(os.environ, QAR_SPLIT_BOUNDARY='integer'):
            self.assertEqual(QARFlightDataset._split_bounds_keep_test(10), (7, 8))
        with patch.dict(os.environ, QAR_SPLIT_BOUNDARY='legacy_float'):
            self.assertEqual(QARFlightDataset._split_bounds_keep_test(20), (14, 15))
        with patch.dict(os.environ, QAR_SPLIT_BOUNDARY='floor_sum'):
            self.assertEqual(QARFlightDataset._split_bounds_keep_test(19), (13, 14))

    def test_a321_weav_preprocessing_mode(self):
        self.assertEqual(classification_protocol('321-WEAV'), ('predict_2_3', 'best_precision'))
        self.assertEqual(classification_protocol('320-WEAV'), (None, 'first_crossing'))
        archive = ROOT / 'examples/qar_context60/data/synthetic_flights.zip'
        args = SimpleNamespace(pneuma_subset='321-WEAV', qar_split_strategy='per_class_chrono')
        with zipfile.ZipFile(archive) as source, tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / 'flights.zip'
            with zipfile.ZipFile(fixture, 'w') as dest:
                for member in source.namelist():
                    if '/320-DIFF/' in member and member.endswith('.tsfile'):
                        dest.writestr(member.replace('/320-DIFF/', '/321-WEAV/'), source.read(member))
            expected = read_pneuma(fixture, '321-WEAV', anchor='predict_2_3')
            for flag in ('TRAIN', 'VAL', 'TEST'):
                data = QARFlightDataset(args, fixture, flag=flag)
                self.assertEqual((data.max_seq_len, data.ranking_rule), (80, 'best_precision'))
                self.assertEqual(set(data._compact_labels[data.samples]), {0, 1})
                np.testing.assert_array_equal(data._x, expected['x'])

    def test_anomaly_anchor_reads_the_transition_before_sampling(self):
        archive = ROOT / 'examples/qar_context60/data/synthetic_flights.zip'
        args = SimpleNamespace(pneuma_subset='320-DIFF', pneuma_anomaly_anchor='predict_2_3')
        data = QARCompactAnomalyDataset(args, archive, win_size=80, flag='test')
        expected = read_pneuma(archive, '320-DIFF', anchor='predict_2_3')
        sequence, labels = data[0]
        row = data.samples[0]
        np.testing.assert_array_equal(sequence, expected['x'][row])
        np.testing.assert_array_equal(labels, np.full(80, expected['labels'][row]))

    def test_forecasting_splits_and_histories_contain_only_normal_flights(self):
        archive = ROOT / 'examples/qar_context60/data/synthetic_flights.zip'
        args = SimpleNamespace(pneuma_subset='320-DIFF', pneuma_anchor='predict_2_3')
        raw = read_pneuma(archive, '320-DIFF', anchor=args.pneuma_anchor)
        normal = raw['labels'] == 0
        windows, sources = raw['x'][normal], raw['sources'][normal]
        for count in (0, 5):
            args.pneuma_history = count
            seq_len = 80 * count + 60
            seen = []
            for split in ('train', 'val', 'test'):
                dataset = QARCompactForecastDataset(args, archive, flag=split, size=(seq_len, 20, 20))
                np.testing.assert_array_equal(dataset._sources, sources[count:])
                self.assertTrue((dataset._all_labels == 0).all())
                for i, index in enumerate(dataset.samples):
                    context, target, _, _ = dataset[i]
                    expected = np.concatenate(windows[index:index + count + 1])
                    np.testing.assert_array_equal(context, expected[:seq_len])
                    np.testing.assert_array_equal(target[-20:], expected[-20:])
                    seen.append(index)
            self.assertCountEqual(seen, range(len(sources) - count))

        args.pneuma_history = 0
        anomaly = QARForecastAnomalyDataset(args, archive, flag='test', size=(60, 20, 20))
        self.assertEqual(set(anomaly._all_labels[anomaly.samples]), {0, 1})

    def test_xpatch_point_level_patch(self):
        from models.xPatch import Model
        model = Model(SimpleNamespace(seq_len=60, pred_len=20, enc_in=2, patch_len=1, stride=1))
        self.assertEqual(model.net.patch_len, 1)
        prediction = model(torch.randn(2, 60, 2))
        self.assertEqual(tuple(prediction.shape), (2, 20, 2))
        self.assertTrue(torch.isfinite(prediction).all())
        prediction.square().mean().backward()
        self.assertTrue(torch.isfinite(model.net.fc1.weight.grad).all())

    def test_anomaly_launcher_preserves_flight_length(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            capture = directory / 'arguments.json'
            python = directory / 'python-shim'
            python.write_text(
                f'#!{sys.executable}\n'
                'import json, os, sys\n'
                'if "run.py" in sys.argv[1:]:\n'
                '    with open(os.environ["PNEUMA_TEST_ARGUMENTS"], "w") as f:\n'
                '        json.dump(sys.argv[sys.argv.index("run.py") + 1:], f)\n'
                'else:\n'
                f'    os.execv({sys.executable!r}, [{sys.executable!r}] + sys.argv[1:])\n'
            )
            python.chmod(0o755)
            generic = 'scripts/anomaly_detection/run_QAR_anomaly_shiftN80.sh'
            paper = 'scripts/reproduce/run_current_anomaly.sh'
            scenarios = [
                (generic, '321-WEAV', 'TranAD', 2235, 4, {}),
                (generic, '787-CAC', 'TranAD', 2920, 4, {}),
                (paper, '320-DIFF', 'TranAD', 200, 128, {}),
                (paper, '320-DIFF', 'AnomalyTransformer', 200, 32, {}),
                (paper, '321-WEAV', 'TranAD', 80, 32, {}),
                (paper, '321-WEAV', 'AnomalyTransformer', 80, 32, {}),
                (paper, '787-CAC', 'AnomalyTransformer', 80, 16, {'SEQ_LEN': '80', 'BATCH_SIZE': '16'}),
                (paper, '320-DIFF', 'AnomalyTransformer', 200, 8,
                 {'BATCH_SIZE': '16', 'ANOMALY_TRANSFORMER_BATCH_SIZE': '8'}),
            ]
            for launcher, dataset, model, length, batch, overrides in scenarios:
                with self.subTest(launcher=launcher, dataset=dataset, model=model, overrides=overrides):
                    data = ROOT / 'examples/qar_context60/data/synthetic_flights.zip'
                    env = os.environ.copy()
                    for key in ('SEQ_LEN', 'RAW_ROOT', 'ANOMALY_ANCHOR', 'ANOMALY_RECALL_RULE',
                                'SEED', 'TRAIN_EPOCHS', 'BATCH_SIZE', 'ANOMALY_TRANSFORMER_BATCH_SIZE'):
                        env.pop(key, None)
                    env.update(PROJECT_ROOT=str(ROOT), ZIP_PATH=str(data),
                               DATASETS=dataset, MODELS=model, PYTHON_BIN=str(python),
                               SUMMARY_DIR=str(directory / 'logs'), CHECKPOINTS=str(directory / 'checkpoints'),
                               PNEUMA_TEST_ARGUMENTS=str(capture))
                    env.update(overrides)
                    subprocess.run(['bash', str(ROOT / launcher)],
                                   cwd=ROOT, env=env, check=True, capture_output=True, text=True)
                    arguments = json.loads(capture.read_text())
                    self.assertEqual(arguments[arguments.index('--root_path') + 1], str(data))
                    self.assertEqual(arguments[arguments.index('--pneuma_subset') + 1], dataset)
                    self.assertEqual(arguments[arguments.index('--seq_len') + 1], str(length))
                    self.assertEqual(arguments[arguments.index('--batch_size') + 1], str(batch))
                    self.assertEqual(arguments[arguments.index('--seed') + 1], '2021')
                    if launcher == paper and dataset == '321-WEAV':
                        self.assertEqual(arguments[arguments.index('--pneuma_anomaly_anchor') + 1], 'predict_2_3')
                        self.assertEqual(arguments[arguments.index('--train_epochs') + 1], '5')
                        self.assertEqual(arguments[arguments.index('--anomaly_recall_rule') + 1], 'best_precision')
                    else:
                        self.assertNotIn('--pneuma_anomaly_anchor', arguments)
                        self.assertEqual(arguments[arguments.index('--anomaly_recall_rule') + 1], 'first_crossing')

    def test_rocket_split_variants(self):
        rocket = load_script('rocket_release', 'scripts/classification/run_qar_rocket_classifiers.py')
        for mode, expected in [('legacy_float', (14, 15)), ('rocket_float', (14, 16)),
                               ('integer', (14, 16)), ('floor_sum', (14, 16))]:
            with patch.dict(os.environ, QAR_SPLIT_BOUNDARY=mode):
                self.assertEqual(rocket.split_bounds_keep_test(20), expected)

    def test_history_shapes_and_normal_only(self):
        batch = dict(x=np.arange(8*80*2, dtype=np.float32).reshape(8, 80, 2),
                     mask=np.ones((8, 80)), labels=np.array([0, 1, 0, 1, 0, 0, 0, 0]),
                     sources=np.array([f'flight{i}' for i in range(8)]), time_keys=np.arange(8))
        for count in [2, 3, 5]:
            data = with_history(batch, count)
            self.assertEqual(data['x'].shape, (8-count, count*80+80, 2))
            self.assertEqual(int(data['seq_len'][0]), count*80+60)
            np.testing.assert_array_equal(data['x'][0], batch['x'][:count+1].reshape(-1, 2))
        data = with_history(batch, 2, normal_only=True)
        self.assertTrue(np.all(data['labels'] == 0))
        self.assertFalse(any('flight1' in s or 'flight3' in s for s in data['history_sources']))
        with self.assertRaises(ValueError):
            with_history(batch, 8)

    def test_mamba_name_points_to_state_space_implementation(self):
        code = (ROOT / 'models/MambaSL.py').read_text()
        self.assertIn('from layers.MambaBlock import Mamba_TimeVariant', code)
        self.assertNotIn('class GatedTemporalBlock', code)
        self.assertFalse((ROOT / 'models/MambaSingleLayer.py').exists())


class DeidentificationMetadataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / 'tools/prepare'))
        cls.module = load_script('deidentification_release', 'tools/prepare/deidentify_tsfile_archive.py')
        sys.path.pop(0)

    def test_new_zip64_offsets_are_allowed(self):
        for offset in [0, 2**31 + 123, 2**32 + 123]:
            info = zipfile.ZipInfo('sample.tsfile', date_time=(1980, 1, 1, 0, 0, 0))
            info.header_offset = offset
            if offset >= 2**31:
                info.extra = struct.pack('<HHQ', 1, 8, offset)
            self.assertTrue(self.module.neutral_zip_metadata(info))

    def test_original_timestamp_extra_is_rejected(self):
        info = zipfile.ZipInfo('sample.tsfile', date_time=(1980, 1, 1, 0, 0, 0))
        info.extra = struct.pack('<HHI', 0x5455, 4, 1234567890)
        self.assertFalse(self.module.neutral_zip_metadata(info))
        info.extra = b''
        info.comment = b'original flight metadata'
        self.assertFalse(self.module.neutral_zip_metadata(info))


if __name__ == '__main__':
    unittest.main()
