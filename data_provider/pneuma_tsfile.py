"""Apache TsFile input for Pneuma experiments. Only selected windows stay in memory."""
import csv
import hashlib
from contextlib import nullcontext
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data_provider.pneuma_files import FORECAST_ANCHORS, SUBSETS, list_flights, select_flights
from utils.qar_labels import CLASS_LABELS


_AIRBUS = (
    'N21', 'N22', 'BMPS1', 'BMPS2', 'PRECOOL_PRESS1', 'PRECOOL_PRESS2',
    'PRV_ENG1_R', 'PRV_ENG2_R', 'HPV_ENG1_R', 'HPV_ENG2_R',
    'PRECOOL_TEMP1', 'PRECOOL_TEMP2', 'PACK1_RAM_I_DR', 'PACK1_RAM_O_DR',
    'PACK2_RAM_I_DR', 'PACK2_RAM_O_DR',
)
_B787 = (
    'caslcac1outempmp_01', 'casrcac2outempmp_01', 'casrcac2surgemp_c_01',
    'caslcac2rpmpm_ctl_01', 'caslcac1rpmpm_ctl_01', 'casrcac1oupresmp_01',
    'casrcac1rpmpm_ctl_01', 'casrcac2rpmpm_ctl_01', 'caslcac1oupresmp_01',
    'caslcac2outempmp_01', 'casrcac1outempmp_01', 'caslcac2oupresmp_01',
    'casrcac1surgemp_c_01', 'casrpackcotempmp_01', 'alt_std', 'caslcac2surgemp_c_01',
    'casrcac2oupresmp_01', 'ias', 'caslcac1surgemp_c_01', 'caslpackcotempmp_01',
)
_B777 = ('n21', 'n22', 'e60031500l', 'e60031500r', 'e60041500l', 'e60041500r',
         'e60091515l', 'e60091515r')
_STANDARD_WINDOWS = ((0, 1, 30, 100), (1, 2, 30, 80), (2, 3, 30, 30), (4, 5, 30, 500),
                     (5, 6, 200, 200), (8, 9, 200, 250), (9, 11, 200, 80),
                     (11, 12, 5, 40), (12, 13, 30, 200))
_B787_WINDOWS = ((0, 1, 30, 100), (1, 2, 30, 80), (2, 3, 30, 80), (3, 4, 30, 80),
                 (4, 5, 100, 500), (5, 6, 200, 200), (8, 9, 200, 300), (9, 10, 200, 300),
                 (10, 11, 80, 80), (11, 12, 80, 80), (12, 13, 80, 60))


def classification_protocol(subset):
    """Return the flight window and ranking rule used by the classification benchmark."""
    if subset == '321-WEAV':
        return 'predict_2_3', 'best_precision'
    return None, 'first_crossing'


@lru_cache(maxsize=1)
def _excluded_checksums():
    """Identify records absent from the training cohort by released TsFile content."""
    by_size = {}
    with Path(__file__).with_name('flight_cohort_exclusions.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            by_size.setdefault((row['subset'], int(row['bytes'])), set()).add(row['sha256'])
    return by_size


def feature_names(subset):
    if subset not in SUBSETS:
        raise ValueError(f'Unknown Pneuma subset: {subset}')
    return {'787-CAC': _B787, '777-PRSOV': _B777}.get(subset, _AIRBUS)


def window_spec(subset, anchor=None):
    if anchor is None:
        return _B787_WINDOWS if subset == '787-CAC' else _STANDARD_WINDOWS
    if anchor not in FORECAST_ANCHORS:
        raise ValueError(f'Unknown forecasting anchor {anchor!r}')
    _, before, after = anchor.split('_')
    return ((int(before), int(after), 30, 50),)


def _read_frame(result):
    frames = []
    with result:
        while True:
            frame = result.read_data_frame(65536)
            if not len(frame):
                break
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else frame


def _read_measurements(stream, features):
    from tsfile import TsFileReader

    wanted = ['flight_phase', *(s.lower() for s in features)]
    with TsFileReader(stream) as reader:
        schemas = reader.get_all_timeseries_schemas()
        sensors = {s.timeseries_name.lower(): (device, s.timeseries_name)
                   for device, schema in schemas.items() for s in schema.timeseries_list}
        if 'flight_phase' not in sensors:
            return None
        found = [sensors[name] for name in wanted if name in sensors]
        device = next(iter(schemas))
        names = [s for _, s in found]
        if len(schemas) == 1 and device in reader.get_all_table_schemas():
            # Original archives register the whole flight ID as a table name.
            # Some start with digits and cannot be parsed as a tree path.
            frame = _read_frame(reader.query_table(device, names, -(2**63), 2**63-1))
        elif len(schemas) == 1 and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*', device):
            frame = _read_frame(reader.query_table_on_tree(names))
        else:
            # Resolve each device independently and align sparse readings by timestamp.
            parts = []
            for device in dict.fromkeys(d for d, _ in found):
                names = [s for d, s in found if d == device]
                block = _read_frame(reader.query_timeseries(device, names, -(2**63), 2**63-1))
                block = block.set_index('time')
                block.columns = [c.rsplit('.', 1)[-1] for c in block.columns]
                parts.append(block)
            frame = pd.concat(parts, axis=1).sort_index()
    frame.columns = frame.columns.str.lower()
    data = frame.reindex(columns=wanted, fill_value=0)
    for name in data.select_dtypes(exclude='number'):
        data[name] = pd.to_numeric(data[name], errors='coerce')
    values = data.to_numpy(dtype=np.float32, copy=True, na_value=0)
    np.nan_to_num(values, copy=False, nan=0, posinf=0, neginf=0)
    return values


def _flight_window(data, features, windows, normalize):
    if data is None or len(data) == 0:
        return None
    phase = np.floor(data[:, 0].astype(np.float64) + 0.5)
    changes = np.flatnonzero(phase[1:] != phase[:-1]) + 1
    first = {}
    for i in changes:
        first.setdefault((phase[i-1], phase[i]), i)
    segments = []
    for a, b, pre, post in windows:
        i = first.get((a, b))
        if i is None and (a, b) == (9, 11):
            i = first.get((10, 11))
        if i is None or i < pre or len(data) - i < post:
            return None
        segments.append((i, slice(i-pre, i+post)))

    values = data[:, 1:]
    for col, name in enumerate(features):
        if name.lower() in ('n21', 'n22'):
            v = values[:, col]
            zeros = np.flatnonzero((v[1:-1] == 0) & (v[:-2] != 0) & (v[2:] != 0)) + 1
            v[zeros] = (v[zeros-1] + v[zeros+1]) * np.float32(0.5)
    x = np.ascontiguousarray(np.concatenate([values[span] for _, span in sorted(segments, key=lambda p: p[0])]))
    if normalize:
        # Preserve the released float32 summation order and window-wide statistics.
        n = np.float32(len(x))
        x -= np.add.accumulate(x, axis=0)[-1] / n
        sd = np.sqrt(np.add.accumulate(x*x, axis=0)[-1] / n)
        x /= sd + np.float32(1e-5)
    return x


@lru_cache(maxsize=1)
def _segments(root, subset, records, anchor, normalize):
    features, windows = feature_names(subset), window_spec(subset, anchor)
    length = sum(pre+post for _, _, pre, post in windows)
    x = np.empty((len(records), length, len(features)), dtype=np.float32)
    accepted = []
    excluded = _excluded_checksums()
    with (ZipFile(root) if root.is_file() else nullcontext(None)) as archive:
        for flight in records:
            try:
                stream = BytesIO(archive.read(flight.location)) if archive else flight.location
                checksums = excluded.get((subset, flight.revision[1]))
                if checksums:
                    content = stream.getbuffer() if archive else Path(stream).read_bytes()
                    if hashlib.sha256(content).hexdigest() in checksums:
                        continue
                window = _flight_window(_read_measurements(stream, features), features, windows, normalize)
            except Exception as exc:
                raise RuntimeError(f'Cannot read Apache TsFile {flight.source}: {exc}') from exc
            if window is not None:
                x[len(accepted)] = window
                accepted.append(flight)
    if not accepted:
        raise ValueError(f'No eligible flights for {subset} and {anchor or "classification"} in {root}')
    n = len(accepted)
    return dict(x=x[:n], mask=np.ones((n, length), dtype=np.float32),
                labels=np.array([f.label for f in accepted], dtype=np.int64),
                sources=np.array([f.source for f in accepted]),
                time_keys=np.array([f.time for f in accepted], dtype=np.int64),
                feature_cols=np.asarray(features), class_names=np.asarray(list(CLASS_LABELS)),
                phase_a_shift=np.array([-80], dtype=np.int64))


def with_history(batch, count, normal_only=False):
    """Join consecutive accepted 80-point segments in chronological order, in RAM."""
    if count < 1 or batch['x'].shape[1] != 80:
        raise ValueError('History needs a positive count and 80-point flight segments')
    order = np.lexsort((batch['sources'], batch['time_keys']))
    if normal_only:
        order = order[batch['labels'][order] == 0]
    if len(order) <= count:
        raise ValueError(f'Need more than {count} eligible flights to build history, got {len(order)}')
    ordered = np.array_equal(order, np.arange(len(batch['labels'])))
    def windows(array):
        selected = array if ordered else array[order]
        view = np.lib.stride_tricks.sliding_window_view(selected, count+1, axis=0)
        view = np.moveaxis(view, -1, 1)
        return view.reshape(len(order)-count, (count+1)*80, *array.shape[2:])
    targets = order[count:]
    sources = batch['sources'][order]
    return dict(batch, x=windows(batch['x']), mask=windows(batch['mask']),
                labels=batch['labels'][targets], time_keys=batch['time_keys'][targets],
                sources=sources[count:],
                history_sources=np.asarray([' | '.join(sources[i:i+count]) for i in range(len(targets))]),
                history_count=np.array([count]), seq_len=np.array([count*80+60]),
                pred_len=np.array([20]), segment_len=np.array([80]),
                current_context_len=np.array([60]), target_len=np.array([20]),
                normal_only=np.array([normal_only]))


def read_pneuma(root, subset, *, anchor=None, history=0, channel=None, max_per_class=0,
                normal_history=False, normalize=True, selection=None, normal_only=False):
    """Read flight windows, optionally restricting the source cohort to normal flights."""
    root = Path(root).resolve()
    if history < 0 or (history and anchor is None):
        raise ValueError('History requires a forecasting anchor and a nonnegative length')
    records = list_flights(root, subset, max_per_class)
    if selection is not None:
        records = select_flights(records, selection, subset)
    if normal_only:
        records = tuple(flight for flight in records if flight.label == CLASS_LABELS['normal'])
        if not records:
            raise ValueError(f'No normal flights selected for {subset} in {root}')
    batch = _segments(root, subset, records, anchor, normalize)
    if history:
        batch = with_history(batch, history, normal_only or normal_history)
    return select_channel(batch, channel)


def select_channel(batch, channel):
    if channel is None or channel == '':
        return batch
    from data_provider.pneuma_files import feature_index
    names = batch.get('feature_cols')
    if names is None:
        names = np.asarray([f'var_{i}' for i in range(batch['x'].shape[-1])])
    idx = feature_index(names.tolist(), str(channel))
    return dict(batch, x=batch['x'][:, :, idx:idx+1], feature_cols=names[idx:idx+1])
