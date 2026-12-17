#!/usr/bin/env python
"""Reproducible micro-benchmarks for BCI Motor Control (no network, no hardware needed).

Usage (from BCI_Motor_Control/):
    python benchmarks/bench.py [--repeat N] [--out results.json]
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Set headless mode before importing pygame
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["HEADLESS"] = "true"


def bench(fn, repeat, warmup=5):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    ms = [t * 1000 for t in times]
    return {
        "mean_ms": round(statistics.mean(ms), 4),
        "median_ms": round(statistics.median(ms), 4),
        "p95_ms": round(sorted(ms)[max(0, int(len(ms) * 0.95) - 1)], 4),
        "ops_per_sec": round(1000 / statistics.mean(ms), 1) if statistics.mean(ms) else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=200)
    ap.add_argument("--out")
    args = ap.parse_args()
    r = args.repeat
    out = {}

    # Import time
    t0 = time.perf_counter()
    from src.config import get_settings, reset_settings
    from src.acquire_data import EEGDataAcquisition
    from src.preprocess import EEGPreprocessor
    from src.feature_extraction import FeatureExtractor
    from src.classify import EEGClassifier
    from src.visualize import CursorVisualizer
    out["import_s"] = round(time.perf_counter() - t0, 4)

    # Config load
    def load_config():
        reset_settings()
        get_settings()
    out["config_load"] = bench(load_config, r)

    # Acquisition
    acquisition = EEGDataAcquisition(use_simulated=True)
    def acquire():
        acquisition.acquire()
    out["acquire_simulated"] = bench(acquire, r)

    # Preprocess
    preprocessor = EEGPreprocessor()
    synth_data = __import__("numpy").random.default_rng(42).normal(size=(2, 250))
    def preprocess():
        preprocessor.preprocess(synth_data)
    out["preprocess_2ch_250"] = bench(preprocess, r)

    # Feature extraction
    extractor = FeatureExtractor()
    def extract():
        extractor.extract_features(synth_data)
    out["feature_extraction"] = bench(extract, r)

    # Classification
    classifier = EEGClassifier()
    X_train = __import__("numpy").array([[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]])
    y_train = __import__("numpy").array([0, 1])
    classifier.train(X_train, y_train)
    test_feature = __import__("numpy").array([1.0, 2.0, 3.0, 4.0])
    def predict():
        classifier.predict(test_feature)
    out["svm_predict"] = bench(predict, r)

    # Visualization
    visualizer = CursorVisualizer(headless=True)
    def viz_update():
        visualizer.update(0)
        visualizer.update(1)
    out["visualize_update"] = bench(viz_update, r)

    # Pipeline dry run (config only)
    def pipeline_dry():
        from src.main import main
        import sys
        sys.argv = ["bci-motor-control", "--help"]
        try:
            main()
        except SystemExit:
            pass
    out["pipeline_dry_run"] = bench(pipeline_dry, min(r, 50))

    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()