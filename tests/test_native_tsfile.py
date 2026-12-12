"""Exercise the public Apache binary format without distributing any flight records."""
import csv
import tempfile
import unittest
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from tsfile import (ColumnSchema, DeviceSchema, TableSchema, Tablet, TSDataType, TimeseriesSchema,
                    TsFileTableWriter, TsFileWriter)

from data_provider.pneuma_files import ARCHIVE_DIRS, list_flights
from data_provider.pneuma_tsfile import _read_measurements, read_pneuma
from tools.finetune.pneuma_input import context_scaler


def write_device(writer, device, values):
    names = list(values)
    types = [TSDataType.FLOAT] * len(names)
    writer.register_device(DeviceSchema(device, [TimeseriesSchema(n, t) for n, t in zip(names, types)]))
    times = sorted(set().union(*(series.keys() for series in values.values())))
    tablet = Tablet(names, types, len(times))
    tablet.set_table_name(device)
    for row, timestamp in enumerate(times):
        tablet.add_timestamp(row, timestamp)
        for col, name in enumerate(names):
            if timestamp in values[name]:
                tablet.add_value_by_index(col, row, float(values[name][timestamp]))
    writer.write_tablet(tablet)


class NativeTsFileTests(unittest.TestCase):
    def test_distributed_example_uses_binary_flights_for_every_task(self):
        archive = Path(__file__).resolve().parents[1] / "examples/qar_context60/data/synthetic_flights.zip"
        with tempfile.TemporaryDirectory() as tmp, ZipFile(archive) as zipped:
            expected = {f'Pneuma/320-DIFF/{"normal" if i % 2 else "fault_warning"}/sample_{i:06d}.tsfile'
                        for i in range(1, 25)}
            self.assertCountEqual(zipped.namelist(), expected)
            for member in zipped.namelist():
                content = zipped.read(member)
                self.assertEqual(content[:6], b"TsFile")
                path = Path(tmp) / member
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            for settings, length, count in [({}, 2235, 24), ({"anchor": "predict_2_3"}, 80, 24),
                                           ({"anchor": "predict_2_3", "history": 5, "normal_history": True}, 480, 7)]:
                direct = read_pneuma(archive, "320-DIFF", **settings)
                extracted = read_pneuma(Path(tmp) / "Pneuma", "320-DIFF", **settings)
                self.assertEqual(direct["x"].shape, (count, length, 16))
                for key in direct:
                    np.testing.assert_array_equal(direct[key], extracted[key])

    def test_balanced_training_loss_reads_tsfile_split_labels(self):
        from types import SimpleNamespace
        from data_provider.data_loader import QARFlightDatasetShift
        from exp.exp_classification import Exp_Classification

        archive = Path(__file__).resolve().parents[1] / "examples/qar_context60/data/synthetic_flights.zip"
        flights = list_flights(archive, "320-DIFF")
        with tempfile.TemporaryDirectory() as tmp:
            selection = Path(tmp) / "flights.csv"
            with selection.open("w", newline="") as handle:
                rows = csv.writer(handle)
                rows.writerow(["source", "label"])
                rows.writerows((f.source, f.label) for f in flights if f.label == 0 or f.time <= 8)
            args = SimpleNamespace(pneuma_subset="320-DIFF", pneuma_selection=selection,
                                   qar_split_strategy="per_class_chrono", class_weight="balanced", num_class=2)
            dataset = QARFlightDatasetShift(args, archive, flag="TRAIN")
            experiment = object.__new__(Exp_Classification)
            experiment.args, experiment.device = args, "cpu"
            labels = np.array([int(dataset[i][1].item()) for i in range(len(dataset))])
            counts = np.bincount(labels, minlength=2)
            self.assertGreater(counts[0], counts[1])
            weights = experiment._select_criterion(dataset).weight
            self.assertIsNotNone(weights)
            np.testing.assert_allclose(weights.numpy(), len(labels) / (2 * counts))

    def test_array_archive_is_not_an_experiment_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "windows.npz"
            np.savez(old, x=np.ones((6, 80, 16)))
            with self.assertRaisesRegex(ValueError, "no .tsfile flights"):
                read_pneuma(old, "320-DIFF", anchor="predict_2_3")

    def test_binary_directory_archive_selection_and_short_window(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "raw"
            archive = base / "flights.zip"
            template = base / "flight.tsfile"
            n = 96
            signal = np.arange(1, n+1, dtype=np.float32)
            signal[48] = 0
            with TsFileWriter(str(template)) as writer:
                write_device(writer, "root.pneuma.test", {"flight_phase": dict(enumerate([2]*40+[3]*56)),
                                                         "n21": dict(enumerate(signal))})
            content = template.read_bytes()
            self.assertEqual(content[:6], b"TsFile")
            with ZipFile(archive, "w", ZIP_DEFLATED) as zipped:
                for i in range(8):
                    label = "normal" if i % 2 == 0 else "fault_warning"
                    relative = f"320-DIFF/{label}/sample_{i+1:06d}.tsfile"
                    path = root / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content)
                    zipped.writestr("Pneuma/" + relative, content)
            data = read_pneuma(root, "320-DIFF", anchor="predict_2_3", normalize=False)
            zipped = read_pneuma(archive, "320-DIFF", anchor="predict_2_3", normalize=False)
            for k in data:
                np.testing.assert_array_equal(data[k], zipped[k])
            np.testing.assert_array_equal(data["x"][0, :, 0], np.arange(11, 91))
            self.assertEqual(data["x"].shape, (8, 80, 16))
            self.assertFalse(data["x"][:, :, 1:].any())
            single = read_pneuma(archive, "320-DIFF", anchor="predict_2_3", history=2,
                                 channel="n21", normal_history=True, normalize=False)
            self.assertEqual(single["x"].shape, (2, 240, 1))
            self.assertEqual(single["time_keys"].tolist(), [5, 7])
            selection = base / "flights.csv"
            with selection.open("w", newline="") as handle:
                rows = csv.writer(handle)
                rows.writerow(["source", "label"])
                for i in [1, 4]:
                    rows.writerow([data["sources"][i], data["labels"][i]])
            selected = read_pneuma(root, "320-DIFF", anchor="predict_2_3", selection=selection)
            self.assertEqual(selected["time_keys"].tolist(), [2, 5])
            with self.assertRaisesRegex(ValueError, "No eligible"):
                read_pneuma(root, "320-DIFF")
            with self.assertRaisesRegex(ValueError, "No eligible"):
                read_pneuma(root, "320-DIFF", anchor="predict_4_5")

    def test_multiple_devices_align_measurements_by_time(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "two.tsfile"
            with TsFileWriter(str(path)) as writer:
                write_device(writer, "root.flight.phases", {"flight_phase": {10: 2, 20: 3}})
                write_device(writer, "root.flight.engine", {"n21": {10: 1, 15: 2, 20: 3}})
            data = _read_measurements(str(path), ["N21", "N22"])
            np.testing.assert_array_equal(data, [[2, 1, 0], [0, 2, 0], [3, 3, 0]])

    def test_numeric_table_id_uses_literal_table_query(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "flight.tsfile"
            name = "320_test_flight"
            columns = ["flight_phase", "n21"]
            schema = TableSchema(name, [ColumnSchema(s, TSDataType.FLOAT) for s in columns])
            with TsFileTableWriter(str(path), schema) as writer:
                tablet = Tablet(columns, [TSDataType.FLOAT]*2, 2)
                tablet.set_table_name(name)
                for i in range(2):
                    tablet.add_timestamp(i, 10+i)
                    tablet.add_value_by_index(0, i, float(2+i))
                    tablet.add_value_by_index(1, i, float(10+i))
                writer.write_table(tablet)
            data = _read_measurements(str(path), ["N21"])
            np.testing.assert_array_equal(data, [[2, 10], [3, 11]])

    def test_archive_subset_names_and_member_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "distribution.zip"
            with ZipFile(path, "w") as writer:
                for folder in ARCHIVE_DIRS.values():
                    for i in [5, 2, 1, 3]:
                        writer.writestr(f"tsfile_datasets/{folder}/{i%2}/sample_{i:06d}.tsfile", b"x")
            for subset in ARCHIVE_DIRS:
                rows = list_flights(path, subset, max_per_class=1)
                self.assertEqual([(r.time,r.label) for r in rows], [(1,1),(2,0)])

    def test_strict_scaler_uses_only_training_context(self):
        x = np.arange(12*80*2, dtype=np.float32).reshape(12, 80, 2)
        train = np.array([1, 3, 5])
        expected = x[train, :60].reshape(-1, 2)
        m, sd = context_scaler(x, train, 60)
        np.testing.assert_allclose(m, expected.mean(axis=0))
        np.testing.assert_allclose(sd, expected.std(axis=0), rtol=1e-6)
        x[:, 60:] = -1234
        x[[0,2,4,6,7,8,9,10,11]] = 999
        m2, sd2 = context_scaler(x, train, 60)
        np.testing.assert_array_equal(m, m2)
        np.testing.assert_array_equal(sd, sd2)


if __name__ == "__main__":
    unittest.main()
