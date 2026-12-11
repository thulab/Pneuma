"""File discovery and chronological IDs for Pneuma flight records."""
import csv
import re
from pathlib import Path, PurePosixPath
from typing import NamedTuple
from zipfile import ZipFile

from utils.qar_labels import CLASS_LABELS


SUBSETS = ('320-DIFF', '320-HPV', '320-PRV', '320-WEAV', '320-LOW',
           '321-DIFF', '321-WEAV', '787-CAC', '777-PRSOV')
ARCHIVE_DIRS = dict(zip(SUBSETS, ('dataset5_tsfile', 'dataset6_tsfile', 'dataset7_tsfile',
                                  'dataset8_tsfile', 'dataset8-1_tsfile', 'dataset10_tsfile',
                                  'dataset11_tsfile', 'dataset13_tsfile', 'dataset14_tsfile')))
FORECAST_ANCHORS = ('predict_2_3', 'predict_4_5', 'predict_5_6', 'predict_8_9')
DATASET_RE = re.compile(r'^Pneuma/(' + '|'.join(SUBSETS) + r')/(normal|fault_warning)/(.+\.tsfile)$')


class Flight(NamedTuple):
    source: str
    label: int
    time: int
    location: str
    revision: tuple


def qar_time_sort_key(value):
    """Historical ordering, including sample ordinals and private/archive dates."""
    base = str(value).replace('\\', '/').rsplit('/', 1)[-1]
    ordinal = re.fullmatch(r'sample_(\d+)\.tsfile', base)
    if ordinal:
        return 0, (int(ordinal[1]),), base
    dates = []
    for pattern in (r'(20\d{2})[-_](\d{2})[-_](\d{2})[ T_](\d{2})[-_:](\d{2})[-_:](\d{2})',
                    r'(20\d{2})(\d{2})(\d{2})[_-](\d{2})(\d{2})(\d{2})',
                    r'(20\d{2})[-_](\d{2})[-_](\d{2})', r'(20\d{2})(\d{2})(\d{2})'):
        for match in re.finditer(pattern, base):
            parts = tuple(map(int, match.groups()))
            if 1 <= parts[1] <= 12 and 1 <= parts[2] <= 31:
                dates.append(parts + (0,) * (6 - len(parts)))
    if dates:
        return 0, min(dates), base
    return 1, (9999, 12, 31, 23, 59, 59), base


def qar_time_key_int(value):
    unknown, parts, _ = qar_time_sort_key(value)
    if unknown:
        return 99999999999999
    if len(parts) == 1:
        return parts[0]
    return int(''.join(f'{v:02d}' for v in parts))


def _layout(subset):
    if subset not in ARCHIVE_DIRS:
        raise ValueError(f'Unknown Pneuma subset {subset!r}. Choose one of {SUBSETS}.')
    for label, code in CLASS_LABELS.items():
        yield subset, label, code, f'Pneuma/{subset}/{label}'
        legacy = ARCHIVE_DIRS[subset]
        yield legacy, str(code), code, f'tsfile_datasets/{legacy}/{code}'


def pneuma_subset(args, root_path):
    requested = getattr(args, 'pneuma_subset', None)
    if requested:
        return requested
    root = Path(root_path)
    if root.name in SUBSETS and (root / 'normal').is_dir():
        return root.name
    if (root / '0').is_dir():
        return next((name for name, folder in ARCHIVE_DIRS.items() if root.name == folder), None)
    return None


def _label_directory(root, folder, label, prefix):
    if root.name == folder:
        return root / label
    directory = root / folder / label
    return directory if directory.is_dir() else root / prefix


def has_flight_directories(root, subset):
    return root.is_dir() and any(_label_directory(root, folder, label, prefix).is_dir()
                                 for folder, label, _, prefix in _layout(subset))


def list_flights(root, subset, max_per_class=0):
    """Return selected members in benchmark order, before window eligibility checks."""
    root = Path(root).resolve()
    if max_per_class < 0:
        raise ValueError('max_per_class must be nonnegative')
    layouts = list(_layout(subset))
    records = []
    if root.is_file():
        lookup = {(folder, label): (code, prefix) for folder, label, code, prefix in layouts}
        with ZipFile(root) as archive:
            for info in archive.infolist():
                path = PurePosixPath(info.filename.replace('\\', '/'))
                if path.suffix.lower() != '.tsfile' or len(path.parts) < 3:
                    continue
                match = lookup.get((path.parts[-3], path.parts[-2]))
                if match is not None:
                    code, prefix = match
                    records.append(Flight(f'{prefix}/{path.name}', code, qar_time_key_int(path.name),
                                          info.filename, (info.CRC, info.file_size)))
    elif root.is_dir():
        for folder, label, code, prefix in layouts:
            directory = _label_directory(root, folder, label, prefix)
            for path in directory.glob('*.tsfile'):
                if not path.is_file():
                    continue
                if not path.resolve().is_relative_to(root):
                    raise ValueError(f'Flight path is outside the data directory: {path}')
                stat = path.stat()
                records.append(Flight(f'{prefix}/{path.name}', code, qar_time_key_int(path.name),
                                      str(path), (stat.st_mtime_ns, stat.st_size)))
    else:
        raise FileNotFoundError(f'Pneuma data root or ZIP does not exist: {root}')
    if len({r.source for r in records}) != len(records):
        raise ValueError(f'Duplicate flight paths for {subset} in {root}')
    selected = []
    for label in CLASS_LABELS.values():
        group = sorted((r for r in records if r.label == label), key=lambda r: (r.time, r.source))
        selected.extend(group[:max_per_class] if max_per_class else group)
    if not selected:
        raise ValueError(f'{root}: no .tsfile flights for subset {subset}')
    return tuple(sorted(selected, key=lambda r: (r.time, r.source)))



def select_flights(records, selection, subset):
    """Apply the source/label CSV emitted by the annotation-window experiments."""
    path = Path(selection)
    if path.is_dir():
        path = path / subset / 'flights.csv'
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = csv.DictReader(handle)
        if not {'source', 'label'}.issubset(rows.fieldnames or ()):
            raise ValueError(f'{path}: selection needs source and label columns')
        wanted = {}
        for row in rows:
            source = row['source']
            if source in wanted:
                raise ValueError(f'{path}: duplicate flight {source}')
            wanted[source] = int(row['label'])
    chosen = tuple(r for r in records if r.source in wanted and wanted[r.source] == r.label)
    if not chosen or len(chosen) != len(wanted):
        raise ValueError(f'{path}: selection contains missing flights or incorrect labels for {subset}')
    return chosen


def feature_index(feature_cols: list[str], target: str) -> int:
    if target.isdigit():
        idx = int(target)
        if 0 <= idx < len(feature_cols):
            return idx
        raise ValueError(f"target index {idx} out of range for {len(feature_cols)} features")
    normalized = {name.lower(): i for i, name in enumerate(feature_cols)}
    key = target.lower()
    if key in normalized:
        return normalized[key]
    # Useful aliases for QAR pressure-like variables.
    aliases = {
        "manifold_pressure": [
            "PRECOOL_PRESS1", "PRECOOL_PRESS2", "BMPS1", "BMPS2",
            "casrcac1oupresmp_01", "caslcac1oupresmp_01",
            "casrcac2oupresmp_01", "caslcac2oupresmp_01",
        ],
        "precool_press": ["PRECOOL_PRESS1", "PRECOOL_PRESS2"],
        "bmps": ["BMPS1", "BMPS2"],
        "cac_out_pressure": [
            "casrcac1oupresmp_01", "caslcac1oupresmp_01",
            "casrcac2oupresmp_01", "caslcac2oupresmp_01",
        ],
    }
    for name in aliases.get(key, []):
        if name.lower() in normalized:
            return normalized[name.lower()]
    if key == "manifold_pressure":
        for i, name in enumerate(feature_cols):
            low = name.lower()
            if "press" in low or "pres" in low or "oupres" in low:
                return i
        for i, name in enumerate(feature_cols):
            low = name.lower()
            if low not in {"n21", "n22", "alt_std", "ias"}:
                return i
    raise ValueError(f"target {target!r} not found. Available: {feature_cols}")
