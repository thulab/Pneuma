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

from data_provider.data_loader import QARFlightDataset, qar_time_sort_key, qar_time_key_int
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
            for name in ['prepare_tsfile_compact_custom_conditions',
                         'prepare_tsfile_compact_from_zip', 'prepare_tsfile_compact_b787']:
                with self.subTest(parser=name):
                    module = load_script(name, f'tools/prepare/{name}.py')
                    groups = module.scan_zip(archive)
                    self.assertEqual(set(groups), set(self.SUBSETS))
                    for subset in self.SUBSETS:
                        self.assertEqual(set(groups[subset]), {'normal', 'fault_warning'})
            selection = load_script('subset_selection', 'tools/prepare/make_tsfile_subset.py')
            self.assertEqual(len(selection.scan_zip(archive, set(self.SUBSETS))), 18)

    def test_aircraft_specific_preprocessing_modes(self):
        prepare = load_script('subset_modes', 'tools/prepare/prepare_tsfile_compact_custom_conditions.py')
        self.assertEqual(prepare.DEFAULT_DATASETS, self.SUBSETS)
        self.assertEqual(prepare.classification_mode('787-CAC'), 'b787_anchors')
        self.assertEqual(prepare.classification_mode('777-PRSOV'), 'b777_anchors')
        self.assertEqual(prepare.forecast_mode('787-CAC', 'predict_2_3'), 'b787_predict_2_3')
        self.assertEqual(prepare.forecast_mode('777-PRSOV', 'predict_2_3'), 'b777_predict_2_3')

    def test_directory_input_keeps_archive_order_and_sources(self):
        prepare = load_script('directory_input', 'tools/prepare/prepare_tsfile_compact_custom_conditions.py')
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
            self.assertEqual(prepare.scan_directory(raw), prepare.scan_zip(archive))

    def test_numbered_samples_preserve_order_across_labels_and_splits(self):
        prepare = load_script('numbered_order', 'tools/prepare/prepare_tsfile_compact_custom_conditions.py')
        selection = load_script('numbered_selection', 'tools/prepare/make_tsfile_subset.py')
        sources = [f'Pneuma/320-DIFF/{["normal", "fault_warning"][i % 2]}/sample_{i:06d}.tsfile' for i in range(1, 31)]
        shuffled = sources[::2][::-1] + sources[1::2][::-1]
        for key in [prepare.time_key_from_source, selection.time_key_from_source,
                    qar_time_key_int, qar_time_sort_key]:
            self.assertEqual(sorted(shuffled, key=key), sources)
        self.assertEqual([prepare.time_key_from_source(s) for s in sources], list(range(1, 31)))
        for flag in ['TRAIN', 'VAL', 'TEST']:
            expected = QARFlightDataset._split_by_flag_per_class(
                sources, flag, label_fn=lambda s: {'normal': 0, 'fault_warning': 1}[s.split('/')[2]])
            actual = QARFlightDataset._split_by_flag_per_class(
                shuffled, flag, label_fn=lambda s: {'normal': 0, 'fault_warning': 1}[s.split('/')[2]], key_fn=qar_time_key_int)
            self.assertEqual(actual, sorted(expected, key=qar_time_key_int))

    def test_csv_archive_parts_keep_subset_names(self):
        prepare = load_script('csv_subset_archives', 'tools/prepare/prepare_qar_compact_from_zips.py')
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / '320-PRV-normal.zip'
            with zipfile.ZipFile(archive, 'w') as output:
                output.writestr('normal/flight.csv', 'Time,FLIGHT_PHASE,N21\n0,2,1\n')
            self.assertEqual(prepare.dataset_name_for_zip(archive), '320-PRV')
            archive = Path(directory) / '320-LOW.zip'
            with zipfile.ZipFile(archive, 'w') as output:
                for label in ['normal', 'fault_warning']:
                    output.writestr(f'{label}/flight.csv', 'Time,FLIGHT_PHASE,N21\n0,2,1\n')
            self.assertEqual(prepare.dataset_name_for_zip(archive), '320-LOW')

    def test_named_csv_directories_keep_targets_and_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = {}
            for class_name, target in [('normal', 0), ('fault_warning', 1)]:
                folder = root / class_name
                folder.mkdir()
                for index in range(20):
                    path = folder / f'flight_{index:06d}.csv'
                    path.write_text('Time,FLIGHT_PHASE,N21,N22\n0,2,1,2\n1,3,2,3\n')
                    expected[str(path)] = target
            (root / '.cache').mkdir()
            partitions = []
            for flag in ['TRAIN', 'VAL', 'TEST']:
                dataset = QARFlightDataset(
                    SimpleNamespace(qar_split_strategy='per_class_chrono'), str(root), flag=flag)
                self.assertEqual(dataset.class_names, ['normal', 'fault_warning'])
                self.assertTrue(dataset.samples)
                for path, target in dataset.samples:
                    self.assertEqual(target, expected[path])
                partitions.append({path for path, _ in dataset.samples})
            self.assertEqual(set.union(*partitions), set(expected))
            for index, partition in enumerate(partitions):
                for other in partitions[index + 1:]:
                    self.assertTrue(partition.isdisjoint(other))


class ProtocolTests(unittest.TestCase):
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

    def test_a321_weav_preprocessing_mode(self):
        prepare = load_script('prepare_release', 'tools/prepare/prepare_tsfile_compact_custom_conditions.py')
        self.assertEqual(prepare.classification_mode('321-WEAV'), 'standard_anchors')
        self.assertEqual(prepare.classification_mode('320-DIFF'), 'standard_anchors')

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
            for dataset, length, override in [('321-WEAV', 2235, None),
                                               ('787-CAC', 2920, None),
                                               ('787-CAC', 2920, '80')]:
                with self.subTest(dataset=dataset, override=override):
                    cache = directory / 'compact' / dataset
                    cache.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(cache / 'qar_compact_shiftN80.npz',
                                        x=np.zeros((2, length, 2), dtype=np.float32))
                    env = os.environ.copy()
                    env.pop('SEQ_LEN', None)
                    env.update(PROJECT_ROOT=str(ROOT), COMPACT_ROOT=str(directory / 'compact'),
                               DATASETS=dataset, MODELS='DLinear', PYTHON_BIN=str(python),
                               SUMMARY_DIR=str(directory / 'logs'), CHECKPOINTS=str(directory / 'checkpoints'),
                               PNEUMA_TEST_ARGUMENTS=str(capture))
                    if override is not None:
                        env['SEQ_LEN'] = override
                    subprocess.run(['bash', str(ROOT / 'scripts/anomaly_detection/run_QAR_anomaly_shiftN80.sh')],
                                   cwd=ROOT, env=env, check=True, capture_output=True, text=True)
                    arguments = json.loads(capture.read_text())
                    self.assertEqual(arguments[arguments.index('--seq_len') + 1], override or str(length))

    def test_rocket_split_variants(self):
        rocket = load_script('rocket_release', 'scripts/classification/run_qar_rocket_classifiers.py')
        for mode, expected in [('legacy_float', (14, 15)), ('rocket_float', (14, 16)),
                               ('integer', (14, 16)), ('floor_sum', (14, 16))]:
            with patch.dict(os.environ, QAR_SPLIT_BOUNDARY=mode):
                self.assertEqual(rocket.split_bounds_keep_test(20), expected)

    def test_history_shapes_and_normal_only(self):
        history = load_script('history_release', 'scripts/long_term_forecast/build_qar_history_forecast_compacts.py')
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / 'source.npz'
            np.savez_compressed(source, x=np.arange(8 * 80 * 2, dtype=np.float32).reshape(8, 80, 2),
                                labels=np.array([0, 1, 0, 1, 0, 0, 0, 0]),
                                sources=np.array([f'flight{i}' for i in range(8)]), time_keys=np.arange(8))
            for count in [2, 3, 5]:
                target = directory / f'hist{count}.npz'
                history.build_one(source, target, count, 80, 60, 20)
                with np.load(target) as cache:
                    self.assertEqual(cache['x'].shape, (8-count, count*80+80, 2))
                    self.assertEqual(int(cache['seq_len'][0]), count*80+60)
            normal = directory / 'normal.npz'
            history.build_one(source, normal, 2, 80, 60, 20, normal_only=True)
            with np.load(normal) as cache:
                self.assertTrue(np.all(cache['labels'] == 0))
                self.assertEqual(cache['class_names'].tolist(), ['normal', 'fault_warning'])
                self.assertFalse(any('flight1' in s or 'flight3' in s for s in cache['history_sources']))
            before = normal.read_bytes()
            with self.assertRaises(ValueError):
                history.build_one(source, normal, 2, 80, 40, 20)
            self.assertEqual(normal.read_bytes(), before)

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
