#!/usr/bin/env python3
"""Generate the small, synthetic Apache TsFile archive distributed with the examples."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from tsfile import ColumnSchema, TableSchema, Tablet, TSDataType, TsFileTableWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_provider.pneuma_tsfile import feature_names


def write_flight(path, flight_id, warning):
    sensors = [s.lower() for s in feature_names("320-DIFF")]
    names = ["flight_phase", *sensors]
    types = [TSDataType.INT32] + [TSDataType.FLOAT] * len(sensors)
    schema = TableSchema("synthetic", [ColumnSchema(name, t) for name, t in zip(names, types)])
    phase = np.repeat(np.arange(14), [48, 32, 64, 80, 128, 96, 96, 96, 110, 105, 90, 70, 80, 240])
    time = np.arange(len(phase))
    signals = []
    for channel in range(len(sensors)):
        values = 10 + phase + channel + ((time // (5 + channel) + flight_id) % 23) / 8
        if warning and sensors[channel] == "precool_press1":
            values = values + np.maximum(phase - 3, 0) * 0.8
        signals.append(values.astype(np.float32))

    tablet = Tablet(names, types, len(time))
    tablet.set_table_name("synthetic")
    for row in range(len(time)):
        tablet.add_timestamp(row, row)
        tablet.add_value_by_index(0, row, int(phase[row]))
        for column, values in enumerate(signals, start=1):
            tablet.add_value_by_index(column, row, float(values[row]))
    with TsFileTableWriter(str(path), schema) as writer:
        writer.write_table(tablet)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("data") / "synthetic_flights.zip")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        work = Path(tmp)
        archive = work / "synthetic_flights.zip"
        with ZipFile(archive, "w") as zipped:
            for i in range(1, 25):
                warning = i % 2 == 0
                name = f"sample_{i:06d}.tsfile"
                path = work / name
                write_flight(path, i, warning)
                label = "fault_warning" if warning else "normal"
                member = ZipInfo(f"Pneuma/320-DIFF/{label}/{name}")
                member.compress_type = ZIP_DEFLATED
                zipped.writestr(member, path.read_bytes())
        archive.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
