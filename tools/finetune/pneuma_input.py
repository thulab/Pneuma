"""Flight histories and their chronological partitions for the Moirai LoRA runners."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from data_provider.pneuma_tsfile import read_npz, read_pneuma
from data_provider.data_loader import QARFlightDataset


def index_digest(indices):
    buffer = BytesIO()
    np.save(buffer, indices, allow_pickle=False)
    return sha256(buffer.getvalue()).hexdigest()


def context_scaler(x, train, length):
    """Fit per-channel population moments to training contexts in bounded memory."""
    n = 0
    mean = np.zeros(x.shape[-1], dtype=np.float64)
    m2 = np.zeros_like(mean)
    for start in range(0, len(train), 64):
        part = x[train[start:start+64], :length].reshape(-1, x.shape[-1])
        size = len(part)
        center = part.mean(axis=0, dtype=np.float64)
        delta = center - mean
        m2 += part.var(axis=0, dtype=np.float64) * size + delta**2 * n * size / (n + size)
        mean += delta * size / (n + size)
        n += size
    scale = np.sqrt(m2 / n)
    return mean.astype(np.float32), np.where(scale > 0, scale, 1).astype(np.float32)


def load_finetune_data(args, causal=False):
    train, val, test, inventory = [], {}, {}, {}
    total = args.seq_len + args.pred_len
    for anchor in args.anchors:
        saved = args.raw_root / anchor / args.dataset / "qar_compact_shiftN80.npz"
        is_saved = saved.is_file()
        if is_saved:
            data = read_npz(saved)
        else:
            if args.pred_len != 20 or args.seq_len < 60 or (args.seq_len - 60) % 80:
                raise ValueError("TsFile input expects 80 × history + 60 context points and 20 targets")
            data = read_pneuma(args.raw_root, args.dataset, anchor=anchor, history=(args.seq_len-60)//80,
                               normalize=not causal, normal_history=args.normal_history)
        x, labels = data["x"], data["labels"]
        if x.shape[1] < total:
            raise ValueError(f"{anchor}: window length {x.shape[1]} is shorter than {total}")
        if is_saved and causal:
            if (int(data["seq_len"][0]), int(data["pred_len"][0])) != (args.seq_len, args.pred_len):
                raise ValueError(f"{saved}: incompatible stored window lengths")
            if str(data["normalization"][0]) != "train_context_global" or str(data["source_normalization"][0]) not in {"none", "raw"}:
                raise ValueError(f"{saved}: expected raw source windows with train-context-global scaling")
        if args.aligned_index_root:
            ixroot = args.aligned_index_root / anchor / args.dataset
            splits = {s: np.load(ixroot / f"{s}_indices.npy", allow_pickle=False) for s in ("train", "val", "test")}
        else:
            order = lambda i: (int(data["time_keys"][i]), str(data["sources"][i]), i)
            splits = {name: np.asarray(QARFlightDataset._split_by_flag_per_class(
                range(len(labels)), name.upper(), label_fn=labels.__getitem__, key_fn=order
            ), dtype=np.int64) for name in ("train", "val", "test")}
        for name, indices in splits.items():
            if indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices) or indices.min() < 0 or indices.max() >= len(x):
                raise ValueError(f"{anchor}: invalid {name} indices")
        all_indices = np.concatenate(list(splits.values()))
        if len(np.unique(all_indices)) != len(all_indices):
            raise ValueError(f"{anchor}: duplicate or overlapping split indices")
        scaler = context_scaler(x, splits["train"], args.seq_len) if causal and not is_saved else None
        chosen = {}
        for name, limit in (("train", args.train_per_anchor), ("val", args.val_per_anchor)):
            ids = splits[name]
            chosen[name] = ids[np.linspace(0, len(ids)-1, limit, dtype=np.int64)] if 0 < limit < len(ids) else ids
        chosen["test"] = splits["test"][:args.max_test_samples or None]
        arrays = {}
        for name, ids in chosen.items():
            values = np.ascontiguousarray(x[ids, :total], dtype=np.float32)
            if scaler is not None:
                values -= scaler[0]
                values /= scaler[1]
            arrays[name] = values
        train.append(arrays["train"].transpose(0, 2, 1).reshape(-1, total))
        val[anchor], test[anchor] = arrays["val"], arrays["test"]
        info = dict(n_features=x.shape[2], cache_path=str(saved if is_saved else args.raw_root),
                    counts={s: len(v) for s, v in chosen.items()},
                    indices_sha256={s: index_digest(ids) for s, ids in splits.items()})
        if causal:
            info.update(seq_len=args.seq_len, pred_len=args.pred_len, normalization="train_context_global",
                        source_normalization="raw" if not is_saved else str(data["source_normalization"][0]),
                        label_counts={s: {"normal": int((labels[v] == 0).sum()), "fault": int((labels[v] != 0).sum())}
                                      for s, v in chosen.items()})
        inventory[anchor] = info
        out = args.output_dir / "indices" / anchor
        out.mkdir(parents=True, exist_ok=True)
        for name, ids in chosen.items():
            np.save(out / f"{name}.npy", ids)
    return np.concatenate(train), val, test, inventory
