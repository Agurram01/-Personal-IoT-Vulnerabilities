"""
CICIoT2023 data engineering pipeline (data engineering only: no models, no ML scoring).

Stages : ingest -> quality checks -> label mapping -> stratified split -> rebalance
         -> feature reduction (variance + correlation) -> storage benchmark (CSV vs Parquet)
Reports: numbered CSV tables written to --out, ready for the paper.

Usage:
    pip install pandas numpy pyarrow
    python ciciot2023_pipeline_de.py --raw ./CICIoT2023 --out ./outputs
Data: https://www.unb.ca/cic/datasets/iotdataset-2023.html
"""
import argparse, glob, os, time
import numpy as np
import pandas as pd

SEED = 42
PER_FILE_CAP = 10_000         # max rows kept per fine label per file (memory control; set with --cap)
TRAIN_MAX_PER_CLASS = 100_000  # undersample cap
TRAIN_MIN_PER_CLASS = 50_000   # oversample floor
VAR_THRESHOLD = 1e-8
CORR_THRESHOLD = 0.95


def map_category(label: str) -> str:
    l = str(label).lower()
    if l.startswith("benign"): return "Benign"
    if l.startswith("ddos"): return "DDoS"
    if l.startswith("dos"): return "DoS"
    if l.startswith("mirai"): return "Mirai"
    if l.startswith("recon") or l == "vulnerabilityscan": return "Recon"
    if "spoofing" in l: return "Spoofing"
    if "bruteforce" in l: return "BruteForce"
    return "Web"  # SqlInjection, XSS, CommandInjection, BrowserHijacking, Backdoor_Malware, Uploading_Attack


def stratified_split(df, test_size=0.2, seed=SEED):
    """80/20 split that keeps each category's share (pandas only)."""
    test = df.groupby("Category", group_keys=False).sample(frac=test_size, random_state=seed)
    return df.drop(test.index), test


def save_table(df, base):
    """Save as Parquet if possible, otherwise fall back to CSV."""
    try:
        df.to_parquet(base + ".parquet", index=False)
    except Exception as e:
        print(f"[warn] Parquet not available ({type(e).__name__}); saving CSV instead")
        df.to_csv(base + ".csv", index=False)


def mb(df): return round(df.memory_usage(deep=True).sum() / 1e6, 1)


def ingest(raw_dir, out, max_files=None):
    files = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    assert files, f"No CSV files found in {raw_dir}"
    if max_files:
        files = files[:max_files]
    print(f"[ingest] {len(files)} files, cap per label per file = {PER_FILE_CAP}")
    frames, file_log, label_raw = [], [], {}
    q = {}  # per category quality counters
    expected_cols = None
    for f in files:
        t0 = time.perf_counter()
        df = pd.read_csv(f)
        df.columns = df.columns.str.strip()
        if expected_cols is None:
            expected_cols = list(df.columns)
        schema_ok = list(df.columns) == expected_cols          # schema check
        n_raw = len(df)
        feats = [c for c in df.columns if c != "Label"]
        df[feats] = df[feats].apply(pd.to_numeric, errors="coerce").astype("float32")  # dtype enforcement
        df["Category"] = df["Label"].map(map_category)
        for k, v in df["Label"].value_counts().items():
            label_raw[k] = label_raw.get(k, 0) + int(v)

        bad = df[feats].isin([np.inf, -np.inf]).any(axis=1) | df[feats].isna().any(axis=1)
        for c, g in df.groupby("Category"):
            d = q.setdefault(c, {"raw": 0, "nan_inf": 0, "duplicates": 0, "kept_after_clean": 0})
            d["raw"] += len(g); d["nan_inf"] += int(bad[g.index].sum())
        df = df[~bad]
        dup = df.duplicated(subset=feats + ["Label"])
        for c, g in df[dup].groupby("Category"):
            q[c]["duplicates"] += len(g)
        df = df[~dup]
        for c, g in df.groupby("Category"):
            q[c]["kept_after_clean"] += len(g)

        # cap per fine label per file
        df = df.groupby("Label", group_keys=False).apply(
            lambda g: g.sample(min(len(g), PER_FILE_CAP), random_state=SEED))
        frames.append(df)
        sec = time.perf_counter() - t0
        file_log.append({"file": os.path.basename(f), "rows_raw": n_raw, "rows_kept": len(df),
                         "schema_ok": schema_ok, "seconds": round(sec, 2),
                         "rows_per_sec": int(n_raw / max(sec, 1e-9))})
        print(f"[ingest] {os.path.basename(f)}: {n_raw} -> {len(df)} rows ({sec:.1f}s)")
    data = pd.concat(frames, ignore_index=True)
    data = data.drop_duplicates(subset=[c for c in data.columns if c != "Category"])

    pd.DataFrame(file_log).to_csv(f"{out}/01_ingestion_per_file.csv", index=False)
    raw_df = pd.Series(label_raw, name="raw_rows").rename_axis("Label").reset_index()
    raw_df["Category"] = raw_df["Label"].map(map_category)
    raw_df.to_csv(f"{out}/02_raw_label_counts.csv", index=False)
    qdf = pd.DataFrame(q).T.rename_axis("Category").reset_index()
    qdf["pct_removed"] = ((qdf["raw"] - qdf["kept_after_clean"]) / qdf["raw"] * 100).round(2)
    qdf.to_csv(f"{out}/03_quality_by_category.csv", index=False)
    return data, feats


def rebalance(train):
    parts = []
    for _, g in train.groupby("Category"):
        if len(g) > TRAIN_MAX_PER_CLASS:
            g = g.sample(TRAIN_MAX_PER_CLASS, random_state=SEED)
        elif len(g) < TRAIN_MIN_PER_CLASS:
            g = g.sample(TRAIN_MIN_PER_CLASS, replace=True, random_state=SEED)
        parts.append(g)
    return pd.concat(parts, ignore_index=True).sample(frac=1, random_state=SEED)


def reduce_features(train, feats):
    steps = [("start", len(feats), None)]
    X = train[feats]
    keep = [c for c in feats if X[c].var() > VAR_THRESHOLD]
    steps.append(("after_variance_filter", len(keep), [c for c in feats if c not in keep]))
    corr = X[keep].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    drop = [c for c in upper.columns if (upper[c] > CORR_THRESHOLD).any()]
    keep = [c for c in keep if c not in drop]
    steps.append(("after_correlation_filter", len(keep), drop))
    return keep, steps


def storage_benchmark(df, out, repeats=3):
    """Compare CSV vs Parquet. One warm-up run, then the median of several runs."""
    rows = []
    for fmt in ["csv", "parquet"]:
        path = f"{out}/_bench.{fmt}"
        try:
            def write():
                t = time.perf_counter()
                df.to_csv(path, index=False) if fmt == "csv" else df.to_parquet(path, index=False)
                return time.perf_counter() - t
            def read():
                t = time.perf_counter()
                _ = pd.read_csv(path) if fmt == "csv" else pd.read_parquet(path)
                return time.perf_counter() - t
            write(); read()  # warm-up (ignored): removes one-time start-up costs
            w = float(np.median([write() for _ in range(repeats)]))
            r = float(np.median([read() for _ in range(repeats)]))
            rows.append({"format": fmt, "size_MB": round(os.path.getsize(path) / 1e6, 1),
                         "write_seconds": round(w, 2), "read_seconds": round(r, 2), "runs": repeats})
            os.remove(path)
        except Exception as e:
            print(f"[warn] {fmt} benchmark skipped: {type(e).__name__}")
    return pd.DataFrame(rows)


def main(raw, out, cap=None, max_files=None):
    global PER_FILE_CAP
    if cap: PER_FILE_CAP = cap
    os.makedirs(out, exist_ok=True)
    runtime = []
    def stage(name, t0): runtime.append({"stage": name, "seconds": round(time.perf_counter() - t0, 2)})

    t = time.perf_counter(); data, feats = ingest(raw, out, max_files); stage("ingest_and_quality", t)

    t = time.perf_counter()
    train, test = stratified_split(data)
    stage("stratified_split", t)

    t = time.perf_counter(); balanced = rebalance(train); stage("rebalance", t)
    before, after = train["Category"].value_counts(), balanced["Category"].value_counts()
    imb = pd.DataFrame({"train_before": before, "train_after": after})
    imb["imbalance_ratio_before"] = (before.max() / before).round(1)
    imb["imbalance_ratio_after"] = (after.max() / after).round(1)
    imb["after_over_before"] = (after / before).round(2)   # >1 = oversampled copies per original row
    imb.rename_axis("Category").to_csv(f"{out}/04_imbalance_before_after.csv")

    t = time.perf_counter(); keep, steps = reduce_features(balanced, feats); stage("feature_reduction", t)
    pd.DataFrame([{"step": s, "n_features": n, "dropped": ", ".join(d) if d else ""} for s, n, d in steps]
                 ).to_csv(f"{out}/05_feature_reduction_steps.csv", index=False)

    full_cols, red_cols = feats + ["Category"], keep + ["Category"]
    cost = pd.DataFrame([
        {"feature_set": "full", "n_features": len(feats), "rows": len(balanced), "memory_MB": mb(balanced[full_cols])},
        {"feature_set": "reduced", "n_features": len(keep), "rows": len(balanced), "memory_MB": mb(balanced[red_cols])},
    ])
    cost.to_csv(f"{out}/06_memory_full_vs_reduced.csv", index=False)

    t = time.perf_counter()
    bench = storage_benchmark(balanced[red_cols].sample(min(len(balanced), 200_000), random_state=SEED), out)
    bench.to_csv(f"{out}/07_storage_csv_vs_parquet.csv", index=False); stage("storage_benchmark", t)

    save_table(balanced[full_cols], f"{out}/train_full")
    save_table(balanced[red_cols], f"{out}/train_reduced")
    save_table(test[full_cols], f"{out}/test_full")
    save_table(test[red_cols], f"{out}/test_reduced")
    pd.DataFrame(runtime).to_csv(f"{out}/08_pipeline_runtime.csv", index=False)
    pd.Series({"per_file_cap": PER_FILE_CAP, "max_files": max_files or "all", "n_features_start": len(feats),
               "train_max_per_class": TRAIN_MAX_PER_CLASS, "train_min_per_class": TRAIN_MIN_PER_CLASS,
               "corr_threshold": CORR_THRESHOLD, "rows_after_cleaning_and_cap": len(data)}
              ).to_csv(f"{out}/09_run_settings.csv", header=["value"])
    print("Done. Reports in", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default="./outputs")
    ap.add_argument("--cap", type=int, default=None, help="max rows per label per file (default 10000)")
    ap.add_argument("--max-files", type=int, default=None, help="only use the first N files")
    a = ap.parse_args()
    main(a.raw, a.out, a.cap, a.max_files)
