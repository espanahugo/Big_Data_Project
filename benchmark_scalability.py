"""ExoLab AI: Pandas vs DuckDB scalability benchmark.

Usage (from Big_Data_Project/):
    python benchmark_scalability.py
    python benchmark_scalability.py --sizes 100000,1000000 --repeats 3

The larger datasets are SYNTHETIC row-replicated stress tests, not new planets.
Input:  data/nasa_planets.csv
Output: data/benchmarks/{benchmark.duckdb, *.csv, results.json,
                         results.csv, performance.png, memory.png}
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "nasa_planets.csv"
OUT = ROOT / "data" / "benchmarks"
DB = OUT / "benchmark.duckdb"
MIB = 1024 * 1024
TASKS = ("lookup", "count_valid", "top10_density")


def benchmark_query_pandas(df, task):
    if task == "lookup":
        found = df.loc[df["pl_name"].eq("55 Cnc e"), ["pl_name", "pl_orbper"]].head(1)
        if found.empty:
            return None
        row = found.iloc[0]
        return [str(row["pl_name"]), None if math.isnan(float(row["pl_orbper"])) else float(row["pl_orbper"])]

    mask = (
        df["pl_bmasse"].gt(0)
        & df["pl_rade"].gt(0)
        & df["pl_bmassprov"].eq("Mass")
    )
    if task == "count_valid":
        return int(mask.sum())
    if task == "top10_density":
        m = df.loc[mask]
        densities = (5.51 * m["pl_bmasse"] / m["pl_rade"].pow(3)).round(3)
        return [float(x) for x in densities.nlargest(10).tolist()]
    raise ValueError(task)


def benchmark_query_duckdb(conn, table, task):
    if task == "lookup":
        row = conn.execute(
            f"SELECT pl_name, pl_orbper FROM {table} "
            "WHERE pl_name = '55 Cnc e' LIMIT 1"
        ).fetchone()
        return [str(row[0]), None if row[1] is None else float(row[1])] if row else None
    if task == "count_valid":
        return int(conn.execute(
            f"SELECT COUNT(*) FROM {table} "
            "WHERE pl_bmasse > 0 AND pl_rade > 0 AND pl_bmassprov = 'Mass'"
        ).fetchone()[0])
    if task == "top10_density":
        rows = conn.execute(
            f"SELECT ROUND(5.51 * pl_bmasse / POWER(pl_rade, 3), 3) AS density "
            f"FROM {table} "
            "WHERE pl_bmasse > 0 AND pl_rade > 0 AND pl_bmassprov = 'Mass' "
            "ORDER BY density DESC LIMIT 10"
        ).fetchall()
        return [float(row[0]) for row in rows]
    raise ValueError(task)


def run_worker(engine: str, n: int, repeats: int):
    # This subprocess keeps each engine's peak RSS separately measurable.
    import psutil

    if engine == "pandas":
        import pandas as pd
    else:
        import duckdb

    proc = psutil.Process(os.getpid())
    baseline = proc.memory_info().rss
    peak = [baseline]
    stopped = threading.Event()

    def sample_memory():
        while not stopped.is_set():
            try:
                peak[0] = max(peak[0], proc.memory_info().rss)
            except psutil.Error:
                return
            stopped.wait(0.01)

    watcher = threading.Thread(target=sample_memory, daemon=True)
    watcher.start()
    try:
        start = time.perf_counter()
        if engine == "pandas":
            obj = pd.read_csv(OUT / f"planets_{n}.csv", low_memory=False)
        else:
            obj = duckdb.connect(str(DB), read_only=True)
        open_sec = time.perf_counter() - start
        peak[0] = max(peak[0], proc.memory_info().rss)

        timings = {}
        outputs = {}
        for task in TASKS:
            def one_run():
                if engine == "pandas":
                    return benchmark_query_pandas(obj, task)
                return benchmark_query_duckdb(obj, f"planets_{n}", task)

            # One warm-up, then take the median of repeated query runs.
            one_run()
            times = []
            for _ in range(repeats):
                t = time.perf_counter()
                result = one_run()
                times.append(time.perf_counter() - t)
            timings[task] = round(statistics.median(times), 6)
            outputs[task] = result

        peak[0] = max(peak[0], proc.memory_info().rss)
        if engine == "duckdb":
            obj.close()
    finally:
        stopped.set()
        watcher.join(timeout=1)

    return {
        "engine": engine,
        "rows": n,
        "open_seconds": round(open_sec, 6),
        "query_median_seconds": timings,
        "peak_rss_mib": round(peak[0] / MIB, 2),
        "extra_peak_rss_mib": round(max(0, peak[0] - baseline) / MIB, 2),
        "results": outputs,
    }


def prepare_dataset(sizes):
    import duckdb

    OUT.mkdir(parents=True, exist_ok=True)
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Missing NASA catalog: {SOURCE}")

    conn = duckdb.connect(str(DB))
    try:
        conn.execute("DROP TABLE IF EXISTS base_catalog")
        conn.execute(
            "CREATE TABLE base_catalog AS SELECT * "
            "FROM read_csv(?, header=true, sample_size=-1)", [str(SOURCE)]
        )
        actual = int(conn.execute("SELECT COUNT(*) FROM base_catalog").fetchone()[0])
        if actual <= 0:
            raise RuntimeError("NASA catalog is empty")
        sizes = sorted(set([actual, *sizes]))
        setup = []
        for n in sizes:
            if n < actual:
                raise ValueError(f"Size {n} must be >= original {actual}")
            table = f"planets_{n}"
            replications = math.ceil(n / actual)
            start = time.perf_counter()
            conn.execute(f"DROP TABLE IF EXISTS {table}")
            conn.execute(
                f"CREATE TABLE {table} AS "
                f"SELECT b.* FROM base_catalog AS b "
                f"CROSS JOIN range({replications}) AS r(i) LIMIT {n}"
            )
            import_sec = time.perf_counter() - start
            csv_path = OUT / f"planets_{n}.csv"
            p = str(csv_path).replace("'", "''")
            conn.execute(f"COPY {table} TO '{p}' (FORMAT CSV, HEADER TRUE)")
            real_rows = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            if real_rows != n:
                raise AssertionError(f"Prepared {real_rows}, expected {n}")
            setup.append({
                "rows": n,
                "row_replication_synthetic": n > actual,
                "duckdb_table_build_seconds": round(import_sec, 4),
                "csv_mib": round(csv_path.stat().st_size / MIB, 2),
            })
            print(f"Prepared {n:,} rows; CSV size = {setup[-1]['csv_mib']} MiB", flush=True)
        return actual, sizes, setup
    finally:
        conn.close()


def verify(a, b, n):
    for task in TASKS:
        x, y = a["results"][task], b["results"][task]
        if task == "lookup":
            if x is None or y is None or x[0] != y[0] or (
                x[1] is not None and y[1] is not None and abs(x[1] - y[1]) > 1e-7
            ):
                raise AssertionError(f"Lookup mismatch at n={n}: {x} versus {y}")
        elif task == "count_valid":
            if x != y:
                raise AssertionError(f"Count mismatch at n={n}: {x} versus {y}")
        else:
            if len(x) != len(y) or any(abs(u - v) > 0.002 for u, v in zip(x, y)):
                raise AssertionError(f"Density mismatch at n={n}: {x} versus {y}")


def plot_results(runs, sizes):
    import matplotlib.pyplot as plt

    def series(engine, key):
        return [next(r for r in runs if r["engine"] == engine and r["rows"] == n)[key]
                for n in sizes]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for engine in ("pandas", "duckdb"):
        vals = [sum(v.values()) for v in series(engine, "query_median_seconds")]
        ax.plot(sizes, vals, marker="o", label=engine.capitalize())
    ax.set(xlabel="Rows (original + synthetic replications)",
           ylabel="Sum of median query times (s)", title="Three analytical queries: warm runs")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "performance.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for engine in ("pandas", "duckdb"):
        ax.plot(sizes, series(engine, "peak_rss_mib"), marker="o", label=engine.capitalize())
    ax.set(xlabel="Rows (original + synthetic replications)",
           ylabel="Peak process resident memory (MiB)", title="Memory usage per isolated worker")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "memory.png", dpi=160)
    plt.close(fig)


def run_main(args):
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")
    requested_sizes = [int(s.strip()) for s in args.sizes.split(",") if s.strip()]
    actual, sizes, setup = prepare_dataset(requested_sizes)
    runs = []
    for n in sizes:
        pair = {}
        for engine in ("pandas", "duckdb"):
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker",
                   "--engine", engine, "--rows", str(n), "--repeats", str(args.repeats)]
            finished = subprocess.run(cmd, check=True, text=True, capture_output=True)
            result = json.loads(finished.stdout.strip())
            runs.append(result)
            pair[engine] = result
            qtotal = sum(result["query_median_seconds"].values())
            print(f"{n:,} | {engine:6s}: open {result['open_seconds']:.3f}s; "
                  f"3 queries {qtotal:.3f}s; peak {result['peak_rss_mib']:.1f} MiB",
                  flush=True)
        verify(pair["pandas"], pair["duckdb"], n)

    payload = {
        "source": str(SOURCE),
        "original_catalog_rows": actual,
        "important_limitation": "All larger datasets are synthetic repetitions of the same catalog rows; not additional exoplanets.",
        "comparison_limitation": "Pandas loads CSV on each worker run; DuckDB uses a previously built persistent table. Table-building time reported separately; warm query timings exclude initial import.",
        "setup": setup,
        "runs": runs,
    }
    (OUT / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with (OUT / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["rows", "engine", "csv_mib",
             "db_import_seconds", "open_seconds", "lookup_seconds",
             "count_valid_seconds", "top10_density_seconds", "peak_rss_mib", "extra_peak_rss_mib"])
        writer.writeheader()
        for run in runs:
            s = next(x for x in setup if x["rows"] == run["rows"])
            writer.writerow({"rows": run["rows"], "engine": run["engine"],
                "csv_mib": s["csv_mib"],
                "db_import_seconds": s["duckdb_table_build_seconds"],
                "open_seconds": run["open_seconds"],
                "lookup_seconds": run["query_median_seconds"]["lookup"],
                "count_valid_seconds": run["query_median_seconds"]["count_valid"],
                "top10_density_seconds": run["query_median_seconds"]["top10_density"],
                "peak_rss_mib": run["peak_rss_mib"],
                "extra_peak_rss_mib": run["extra_peak_rss_mib"]})
    plot_results(runs, sizes)
    print("\nBenchmark complete. Results saved to:", OUT)
    print("Files: results.csv, results.json, performance.png, memory.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="100000,1000000")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--engine", choices=("pandas", "duckdb"), help=argparse.SUPPRESS)
    parser.add_argument("--rows", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(run_worker(args.engine, args.rows, args.repeats)))
    else:
        run_main(args)


if __name__ == "__main__":
    main()
