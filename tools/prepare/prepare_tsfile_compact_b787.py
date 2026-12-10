#!/usr/bin/env python
"""Build a 787-CAC-native QAR compact cache from the tsfile zip.

This script is separate from ``prepare_tsfile_compact_from_zip.py`` because
787-CAC uses a different measurement naming scheme.  It keeps the 787-CAC
measurement names as feature names instead of forcing the old 16 QAR names.

Default output:

    data/compact/b787_native/787-CAC/qar_compact_shiftN80.npz
"""

import argparse
import sys
import csv
import json
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.qar_labels import CLASS_LABELS

import numpy as np


DATASET_RE = re.compile('^Pneuma/(320-DIFF|320-HPV|320-PRV|320-WEAV|320-LOW|321-DIFF|321-WEAV|787-CAC|777-PRSOV)/(normal|fault_warning)/(.+\\.tsfile)$')


def scan_zip(zip_path):
    entries = {}
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename.replace('\\', '/')
            match = DATASET_RE.match(name)
            if not match:
                continue
            dataset, label, _ = match.groups()
            entries.setdefault(dataset, {}).setdefault(label, []).append(name)
    for dataset in entries:
        for label in entries[dataset]:
            entries[dataset][label].sort()
    return entries


def safe_extract_member(zf, member, output_file):
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(member) as src, output_file.open('wb') as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)


def compile_java(java_src, java_class, class_dir, lib_dir):
    class_dir.mkdir(parents=True, exist_ok=True)
    class_file = class_dir / f'{java_class}.class'
    if class_file.exists() and class_file.stat().st_mtime >= java_src.stat().st_mtime:
        return
    classpath = str(lib_dir / '*')
    cmd = ['javac', '-encoding', 'UTF-8', '-cp', classpath, '-d', str(class_dir), str(java_src)]
    subprocess.run(cmd, check=True)


def run_java(manifest, raw_out_dir, class_dir, lib_dir, java_class, shift, java_xmx):
    classpath = os.pathsep.join([str(class_dir), str(lib_dir / '*')])
    cmd = [
        'java',
        f'-Xmx{java_xmx}',
        '-cp', classpath,
        java_class,
        '--manifest', str(manifest),
        '--out', str(raw_out_dir),
        '--shift', str(shift),
        '--skip_errors', 'true',
    ]
    subprocess.run(cmd, check=True)


def write_npz(raw_out_dir, compact_path, dataset, shift):
    meta = json.loads((raw_out_dir / 'meta.json').read_text(encoding='utf-8'))
    n = int(meta['samples'])
    seq_len = int(meta['seq_len'])
    feature_count = int(meta['feature_count'])
    feature_cols = np.array(meta['feature_cols'])

    x = np.fromfile(raw_out_dir / 'x.bin', dtype='>f4').astype(np.float32)
    mask = np.fromfile(raw_out_dir / 'mask.bin', dtype='>f4').astype(np.float32)
    labels = np.fromfile(raw_out_dir / 'labels.bin', dtype='>i4').astype(np.int64)

    expected_x = n * seq_len * feature_count
    expected_mask = n * seq_len
    if x.size != expected_x:
        raise ValueError(f'{dataset}: x size mismatch, expected {expected_x}, got {x.size}')
    if mask.size != expected_mask:
        raise ValueError(f'{dataset}: mask size mismatch, expected {expected_mask}, got {mask.size}')
    if labels.size != n:
        raise ValueError(f'{dataset}: labels size mismatch, expected {n}, got {labels.size}')

    x = x.reshape(n, seq_len, feature_count)
    mask = mask.reshape(n, seq_len)
    compact_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        compact_path,
        x=x,
        mask=mask,
        labels=labels,
        class_names=np.array(list(CLASS_LABELS)),
        feature_cols=feature_cols,
        phase_a_shift=np.array([shift], dtype=np.int64),
    )


def build_b787(zf, entries, output_root, work_root, class_dir, lib_dir, java_src,
                    java_class, shift, max_per_class, keep_extracted, java_xmx):
    dataset = '787-CAC'
    labels = entries.get(dataset)
    if labels is None:
        raise ValueError(f'{dataset} not found in zip')
    missing = [label for label in CLASS_LABELS if label not in labels]
    if missing:
        raise ValueError(f'{dataset}: missing label dirs {missing}')

    dataset_work = work_root / dataset
    extract_root = dataset_work / 'extract'
    raw_out_dir = dataset_work / 'raw'
    manifest = dataset_work / 'manifest.tsv'
    if dataset_work.exists():
        shutil.rmtree(dataset_work)
    extract_root.mkdir(parents=True)
    raw_out_dir.mkdir(parents=True)

    rows = []
    for label in CLASS_LABELS:
        members = labels[label]
        if max_per_class:
            members = members[:max_per_class]
        for member in members:
            rel_name = '/'.join(member.split('/')[2:])
            local_path = extract_root / rel_name
            safe_extract_member(zf, member, local_path)
            rows.append((CLASS_LABELS[label], local_path.resolve(), member))

    with manifest.open('w', encoding='utf-8', newline='') as handle:
        for label, local_path, source in rows:
            handle.write(f'{label}\t{local_path}\t{source}\n')

    compile_java(java_src, java_class, class_dir, lib_dir)
    run_java(manifest, raw_out_dir, class_dir, lib_dir, java_class, shift, java_xmx)

    compact_path = output_root / dataset / f'qar_compact_shiftN{abs(shift)}.npz'
    write_npz(raw_out_dir, compact_path, dataset, shift)
    shutil.copy2(raw_out_dir / 'stats.tsv', output_root / dataset / 'tsfile_conversion_stats.tsv')

    if not keep_extracted:
        shutil.rmtree(dataset_work)
    return compact_path


def write_manifest(output_root, compact_path):
    with np.load(compact_path, allow_pickle=False) as cache:
        labels = cache['labels']
        x = cache['x']
        zero = (np.abs(x).sum(axis=(1, 2)) == 0)
        row = {
            'dataset': '787-CAC',
            'samples': int(labels.shape[0]),
            'class0': int((labels == 0).sum()),
            'class1': int((labels == 1).sum()),
            'feature_count': int(x.shape[2]),
            'zero_window_count': int(zero.sum()),
            'zero_window_rate': float(zero.mean()),
            'cache_file': str(compact_path.relative_to(output_root.parent)),
        }

    path = output_root / 'b787_native_manifest.csv'
    with path.open('w', encoding='utf-8', newline='') as handle:
        fieldnames = list(row.keys())
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description='Prepare 787-CAC-native compact QAR cache from tsfile dataset zip.')
    parser.add_argument('--zip_path', default='data/pneuma.zip')
    parser.add_argument('--output_root', default='data/compact/b787_native')
    parser.add_argument('--work_root', default='data/work/b787_native')
    parser.add_argument('--iotdb_lib', default='data/iotdb-2.0.2-lib')
    parser.add_argument('--java_src', default='tools/tsfile/TsFileWindowDumperB787.java')
    parser.add_argument('--java_class', default='TsFileWindowDumperB787')
    parser.add_argument('--java_class_dir', default='.cache/tsfile_java_classes')
    parser.add_argument('--shift', type=int, default=-80)
    parser.add_argument('--max_per_class', type=int, default=0,
                        help='debug: limit files per class; 0 means all')
    parser.add_argument('--keep_extracted', action='store_true')
    parser.add_argument('--java_xmx', default='4g')
    args = parser.parse_args()

    zip_path = Path(args.zip_path).resolve()
    output_root = Path(args.output_root).resolve()
    work_root = Path(args.work_root).resolve()
    lib_dir = Path(args.iotdb_lib).resolve()
    java_src = Path(args.java_src).resolve()
    class_dir = Path(args.java_class_dir).resolve()

    if not zip_path.exists():
        raise FileNotFoundError(zip_path)
    if not lib_dir.exists():
        raise FileNotFoundError(f'IoTDB lib dir not found: {lib_dir}')
    if not java_src.exists():
        raise FileNotFoundError(java_src)

    entries = scan_zip(zip_path)
    output_root.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        compact_path = build_b787(
            zf=zf,
            entries=entries,
            output_root=output_root,
            work_root=work_root,
            class_dir=class_dir,
            lib_dir=lib_dir,
            java_src=java_src,
            java_class=args.java_class,
            shift=args.shift,
            max_per_class=int(args.max_per_class),
            keep_extracted=bool(args.keep_extracted),
            java_xmx=args.java_xmx,
        )
    write_manifest(output_root, compact_path)
    print(compact_path)


if __name__ == '__main__':
    main()
