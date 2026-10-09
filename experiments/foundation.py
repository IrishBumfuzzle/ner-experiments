#!/usr/bin/env python
"""Phase 1 foundation measurements -> data_processed/experiments/foundation.json.

    python experiments/foundation.py --models models/ner_latest models/ner_gold --calibrate models/ner_gold \\
        [--score-pool models/ner_gold]

* gold-test evaluation (detailed) of each model -- silver-vs-gold gap
* confidence calibration of one model on gold dev (saved as calibration.json
  next to it) with the KG gate tau for 0.9 precision
* optional batch doubt scoring of the whole corpus (``score_pool_csv``)
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["models/ner_latest"])
    p.add_argument("--calibrate", default=None, help="model dir to calibrate on gold dev")
    p.add_argument("--target-precision", type=float, default=0.9)
    p.add_argument("--score-pool", default=None, help="model dir to score products.csv with")
    p.add_argument("--csv", default="products.csv")
    p.add_argument("--output", default=str(ROOT / "data_processed" / "experiments" / "foundation.json"))
    args = p.parse_args()

    from ecommerce_ner.calibration import calibrate_model
    from ecommerce_ner.evaluation import evaluate_detailed, load_gold_split
    from ecommerce_ner.model import EcommerceNERModel
    from ecommerce_ner.simulation import GoldData

    out_path = Path(args.output)
    result = json.loads(out_path.read_text()) if out_path.exists() else {}
    data = GoldData.load()
    demand = data.demand()
    evals = result.get("gold_test_evaluation", {})
    for m in args.models:
        model = EcommerceNERModel.load(m)
        ev = evaluate_detailed(model, data.test, demand=demand)
        evals[Path(m).name] = {k: ev[k] for k in ("ents_p", "ents_r", "ents_f", "macro_f", "category_f_std",
                                                  "category_f_min", "demand_weighted_f", "per_label")}
        print(Path(m).name, ev["ents_f"], ev["macro_f"])
    result["gold_test_evaluation"] = evals

    if args.calibrate:
        model = EcommerceNERModel.load(args.calibrate)
        cal = calibrate_model(model, load_gold_split("dev"), target_precision=args.target_precision)
        cal.save(Path(args.calibrate))
        result["calibration"] = {"model": Path(args.calibrate).name, **{k: v for k, v in cal.report.items()}}
        print("calibration", cal.report["ece_raw"], "->", cal.report["ece_calibrated"], cal.report["threshold"])

    if args.score_pool:
        from ecommerce_ner.uncertainty import score_pool_csv
        t0 = time.time()
        summary = score_pool_csv(EcommerceNERModel.load(args.score_pool), args.csv,
                                 ROOT / "data_processed" / "pool_scores.npz")
        summary["wall_time_s"] = round(time.time() - t0, 1)
        summary["model"] = Path(args.score_pool).name
        result["pool_scoring"] = summary
        print("pool scoring", summary)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
