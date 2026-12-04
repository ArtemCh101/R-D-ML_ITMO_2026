import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from src.data import load_folds, load_train
from src.utils import compute_metrics, load_config, resolve

FINAL_CONFIG = "configs/final/final.yaml"


def load_final(path=FINAL_CONFIG):
    return load_config(path)


def config_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def load_data(cfg):
    train = load_train(cfg)
    folds = load_folds(cfg)
    assert (folds["id"].values == train["id"].values).all(), "folds.csv does not match train.csv"
    return train, folds


def fold_iter(cfg, folds, split_seeds=None):
    for seed in split_seeds or cfg["cv"]["seeds"]:
        fold_col = folds[f"fold_{seed}"].values
        for k in sorted(np.unique(fold_col)):
            yield int(seed), int(k), np.where(fold_col != k)[0], np.where(fold_col == k)[0]


def typo_texts(train, rates, analysis_config):
    from src.robustness import add_typos
    rcfg = load_config(analysis_config)["robustness"]
    out = {}
    for rate in rates:
        res = [add_typos(t, i, rate, rcfg) for t, i in zip(train["excerpt"], train["id"])]
        out[rate] = [r[0] for r in res]
    return out


def experiment_cfg(cfg, name, model, title, hypothesis):
    out = dict(cfg)
    out["experiment"] = name
    out["model"] = model
    out["model_defaults"] = {"backbone": cfg["backbone"], **({"finetune": cfg["finetune"]} if model.get("type") == "finetune" else {}),
                             **({"frozen": cfg["frozen"]} if model.get("type") == "frozen_ridge" else {})}
    out["improvement"] = {"parent": cfg["models"]["reference"]}
    out["title"] = title
    out["hypothesis"] = hypothesis
    return out


def oof_frame(train):
    oof = train[["id", "target", "standard_error"]].copy()
    oof["has_url"] = train["url_legal"].notna()
    return oof


def summarize(cfg, oof, fold_df, seeds):
    metric_cols = ["rmse", "mae", "r2", "pearson", "spearman"]
    per_fold = {c: {"mean": float(fold_df[c].mean()), "std": float(fold_df[c].std(ddof=1))} for c in metric_cols}
    per_seed = {str(s): compute_metrics(oof["target"], oof[f"pred_{s}"]) for s in seeds}
    seed_rmse = [per_seed[str(s)]["rmse"] for s in seeds]
    return {
        "experiment": cfg["experiment"],
        "model": cfg["model"],
        "cv": {"seeds": seeds, "n_splits": cfg["cv"]["n_splits"]},
        "n_samples": int(len(oof)),
        "per_fold": per_fold,
        "oof_per_seed": per_seed,
        "oof_rmse_across_seeds": {"mean": float(np.mean(seed_rmse)),
                                  "std": float(np.std(seed_rmse, ddof=1)) if len(seed_rmse) > 1 else 0.0},
    }


def save_run(cfg, name, oof, oof_typos, fold_df, summary, extra=None):
    from src.tracking import log_run, run_info
    out = resolve(cfg["paths"]["reports"]) / name
    out.mkdir(parents=True, exist_ok=True)
    for old in out.iterdir():
        if old.is_file():
            old.unlink()
    oof.to_csv(out / "oof.csv", index=False)
    if oof_typos is not None:
        oof_typos.to_csv(out / "oof_typos.csv", index=False)
    info = run_info(cfg)
    summary["run_info"] = info
    summary["folds"] = json.loads(fold_df.to_json(orient="records"))
    summary.update(extra or {})
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    ecfg = experiment_cfg(cfg, name, summary["model"], summary.get("title", name), summary.get("hypothesis", ""))
    if log_run(ecfg, summary, fold_df, out, info):
        print(f"Logged to MLflow: {cfg['tracking']['experiment_name']} / {name}")
    return out


def base_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=FINAL_CONFIG)
    parser.add_argument("--smoke", action="store_true")
    return parser


def apply_smoke(cfg):
    out = json.loads(json.dumps(cfg))
    sm = cfg["smoke"]
    out["paths"]["reports"] = f"{sm['output']}/runs"
    out["paths"]["fold_cache"] = f"{sm['output']}/fold_cache"
    out["finetune"]["epochs"] = sm["epochs"]
    out["tracking"]["enabled"] = False
    out["output"] = sm["output"]
    return out


def smoke_indices(cfg, folds):
    seed = cfg["cv"]["seeds"][0]
    _, k, tr, va = next(fold_iter(cfg, folds, [seed]))
    return seed, k, tr[: cfg["smoke"]["n_train"]], va[: cfg["smoke"]["n_val"]]
