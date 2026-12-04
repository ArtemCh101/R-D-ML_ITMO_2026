import json
import math
import time

import numpy as np
import pandas as pd

from src.final_common import (apply_smoke, base_parser, config_hash, fold_iter, load_data, load_final, oof_frame,
                              save_run, smoke_indices, summarize, typo_texts)
from src.tracking import file_sha256
from src.utils import compute_metrics, resolve


def make_backend(cfg):
    from src.torch_backend import TorchBackend
    return TorchBackend(cfg)


def cache_dir(cfg):
    key = config_hash({"backbone": cfg["backbone"], "finetune": cfg["finetune"], "rates": cfg["typos"]["rates"],
                       "folds_sha256": file_sha256(resolve(cfg["paths"]["folds"])),
                       "train_sha256": file_sha256(resolve(cfg["paths"]["train"])),
                       "code_sha256": file_sha256(resolve("src/torch_backend.py"))})
    return resolve(cfg["paths"]["fold_cache"]) / key


def save_fold(path, res, va):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"rate_{r}": p for r, p in res["preds"].items()}
    meta = {k: v for k, v in res.items() if k != "preds"}
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, va=np.asarray(va), meta=json.dumps(meta), **arrays)
    tmp.replace(path)


def load_fold(path, rates):
    data = np.load(path, allow_pickle=False)
    res = json.loads(str(data["meta"]))
    res["preds"] = {r: data[f"rate_{r}"] for r in rates}
    return res, data["va"]


def abort(cfg, name, seed, k, init, res):
    out = resolve(cfg["paths"]["reports"]) / name
    out.mkdir(parents=True, exist_ok=True)
    report = {"status": "diverged", "rule": cfg["finetune"]["divergence"], "split_seed": seed, "fold": k,
              "init_seed": init, **{key: v for key, v in res.items() if key != "preds"}}
    (out / "DIVERGED.json").write_text(json.dumps(report, indent=2))
    raise SystemExit(f"[abort] {name}: split {seed} fold {k} init {init} diverged ({res['reason']}). "
                     f"By the pre-registered rule the run is stopped and reported, not re-tuned. See {out / 'DIVERGED.json'}")


def run_folds(cfg, name, jobs, backend=None):
    rates = cfg["typos"]["rates"]
    train, folds = load_data(cfg)
    y = train["target"].values
    texts = typo_texts(train, rates, cfg["analysis_config"])
    backend = backend or make_backend(cfg)
    enc, token_stats = backend.encode(texts)
    cdir = cache_dir(cfg)
    print(f"{name}: {len(jobs)} fold trainings, cache {cdir}")
    print(f"tokens: mean {token_stats['token_len_mean']:.1f}, p95 {token_stats['token_len_p95']:.0f}, "
          f"max {token_stats['token_len_max']}, truncated at {token_stats['max_length']}: {token_stats['truncated_share']:.2%}")
    results = {}
    start = time.time()
    for n, (seed, k, tr, va, init) in enumerate(jobs, 1):
        path = cdir / f"split{seed}_fold{k}_init{init}.npz"
        if path.exists():
            res, cached_va = load_fold(path, rates)
            assert np.array_equal(cached_va, va), f"{path}: cached validation indices differ"
            print(f"[{n}/{len(jobs)}] split {seed} fold {k} init {init}: cached")
        else:
            res = backend.train_fold(enc, y, tr, va, init, cfg["finetune"]["epochs"])
            if res["diverged"]:
                abort(cfg, name, seed, k, init, res)
            save_fold(path, res, va)
            done = time.time() - start
            print(f"[{n}/{len(jobs)}] split {seed} fold {k} init {init}: train loss "
                  f"{' -> '.join(f'{v:.3f}' for v in res['train_loss'])}, val RMSE "
                  f"{compute_metrics(y[va], res['preds'][0.0])['rmse']:.4f}, {res['seconds_train']:.0f}s train, "
                  f"elapsed {done / 60:.1f} min")
        results[(seed, k, init)] = (res, tr, va)
    return train, y, results, token_stats, backend


def assemble(cfg, train, y, results, column):
    rates = cfg["typos"]["rates"]
    oof = oof_frame(train)
    typos = train[["id", "target"]].copy()
    rows = []
    for (seed, k, init), (res, tr, va) in sorted(results.items()):
        col = column(seed, init)
        if f"pred_{col}" not in oof:
            oof[f"pred_{col}"] = np.nan
        oof.loc[va, f"pred_{col}"] = res["preds"][0.0]
        for r in rates:
            if f"pred_{col}_r{r}" not in typos:
                typos[f"pred_{col}_r{r}"] = np.nan
            typos.loc[va, f"pred_{col}_r{r}"] = res["preds"][r]
        m = compute_metrics(y[va], res["preds"][0.0])
        row = {"seed": seed, "fold": k, "init_seed": init, "column": col, **m, "n_train": len(tr), "n_val": len(va),
               "seconds_train": res.get("seconds_train"), "peak_memory_gb": res.get("peak_memory_gb")}
        for e, v in enumerate(res["train_loss"], 1):
            row[f"train_loss_epoch_{e}"] = v
        for r in rates:
            mr = compute_metrics(y[va], res["preds"][r])
            row[f"rmse_typo_{r}"] = mr["rmse"]
            row[f"spearman_typo_{r}"] = mr["spearman"]
        rows.append(row)
    fold_df = pd.DataFrame(rows)
    assert not oof.filter(like="pred_").isna().any().any(), "OOF has missing predictions"
    assert not typos.filter(like="pred_").isna().any().any(), "typo OOF has missing predictions"
    return oof, typos, fold_df


def nodropout_cfg(cfg):
    out = json.loads(json.dumps(cfg))
    out["finetune"]["dropout"] = cfg["exploratory_nodropout"]["dropout"]
    return out


def finetune_main(cfg, name=None, title="RoBERTa-base fine-tune", hypothesis=None):
    name = name or cfg["models"]["finetuned"]
    _, folds = load_data(cfg)
    jobs = [(s, k, tr, va, s) for s, k, tr, va in fold_iter(cfg, folds)]
    train, y, results, token_stats, backend = run_folds(cfg, name, jobs)
    oof, typos, fold_df = assemble(cfg, train, y, results, lambda s, i: s)
    seeds = cfg["cv"]["seeds"]
    summary = summarize({**cfg, "experiment": name}, oof, fold_df, seeds)
    summary.update({"model": {"type": "finetune", **cfg["backbone"], **cfg["finetune"]}, "title": title,
                    "hypothesis": hypothesis or cfg["hypothesis"]})
    extra = {"tokens": token_stats, "environment": backend.info()}
    out = save_run(cfg, name, oof, typos, fold_df, summary, extra)
    print(f"{name}: fold RMSE {summary['per_fold']['rmse']['mean']:.4f} ± {summary['per_fold']['rmse']['std']:.4f}, "
          f"OOF RMSE by seed " + ", ".join(f"{s}: {summary['oof_per_seed'][str(s)]['rmse']:.4f}" for s in seeds))
    print(f"saved to {out}")


def seed_study_main(cfg):
    name = cfg["models"]["seed_study"]
    st = cfg["seed_study"]
    split = st["split_seed"]
    inits = [split] + [i for i in st["init_seeds"] if i != split]
    _, folds = load_data(cfg)
    jobs = [(s, k, tr, va, i) for i in inits for s, k, tr, va in fold_iter(cfg, folds, [split])]
    train, y, results, token_stats, backend = run_folds(cfg, name, jobs)
    oof, typos, fold_df = assemble(cfg, train, y, results, lambda s, i: i)
    summary = summarize({**cfg, "experiment": name}, oof, fold_df, inits)
    summary.update({"model": {"type": "finetune", **cfg["backbone"], **cfg["finetune"]}, "title": "RoBERTa-base init-seed study",
                    "hypothesis": "variance across initialization seeds on a fixed split"})
    summary["cv"] = {"split_seed": split, "init_seeds": inits, "n_splits": cfg["cv"]["n_splits"]}
    out = save_run(cfg, name, oof, typos, fold_df, summary, {"tokens": token_stats, "environment": backend.info()})
    print(f"{name}: OOF RMSE by init seed " + ", ".join(f"{i}: {summary['oof_per_seed'][str(i)]['rmse']:.4f}" for i in inits))
    print(f"saved to {out}")


def smoke_main(cfg, backend=None):
    scfg = apply_smoke(cfg)
    train, folds = load_data(scfg)
    seed, k, tr, va = smoke_indices(scfg, folds)
    y = train["target"].values
    rates = scfg["typos"]["rates"]
    texts = typo_texts(train, rates, scfg["analysis_config"])
    backend = backend or make_backend(scfg)
    enc, token_stats = backend.encode(texts)
    runs = [backend.train_fold(enc, y, tr, va, seed, scfg["finetune"]["epochs"], check_divergence=False) for _ in range(2)]
    for r in runs:
        if r["diverged"]:
            print(f"[info] divergence rule would trigger here: {r['reason']} – expected on {len(tr)} texts and "
                  f"{scfg['finetune']['epochs']} epoch, the rule is meant for the full run")
    ok = all("preds" in r for r in runs)
    det = float(np.max(np.abs(runs[0]["preds"][0.0] - runs[1]["preds"][0.0]))) if ok else None
    full_tr = len(train) * (cfg["cv"]["n_splits"] - 1) / cfg["cv"]["n_splits"]
    bs, acc = cfg["finetune"]["batch_size"], cfg["finetune"]["grad_accumulation"]
    per_text_epoch = runs[-1].get("seconds_train", float("nan")) / (len(tr) * scfg["finetune"]["epochs"])
    per_fold = per_text_epoch * full_tr * cfg["finetune"]["epochs"]
    report = {
        "split_seed": seed, "fold": k, "n_train": len(tr), "n_val": len(va), "epochs": scfg["finetune"]["epochs"],
        "train_loss": [r["train_loss"] for r in runs], "train_var": runs[0].get("train_var"),
        "divergence_rule_triggered": [r["diverged"] for r in runs],
        "val_rmse": [compute_metrics(y[va], r["preds"][0.0])["rmse"] if "preds" in r else None for r in runs],
        "val_rmse_constant_train_mean": float(np.sqrt(np.mean((y[va] - y[tr].mean()) ** 2))),
        "val_pred_std": [float(np.std(r["preds"][0.0])) if "preds" in r else None for r in runs],
        "val_target_std": float(np.std(y[va])),
        "determinism_max_abs_pred_diff": det,
        "typo_rates_predicted": sorted(runs[0]["preds"]) if ok else None,
        "peak_memory_gb": runs[1].get("peak_memory_gb"), "tokens": token_stats, "environment": backend.info(),
        "estimated_minutes_per_fold": per_fold / 60,
        "estimated_minutes_main_run": per_fold * len(cfg["cv"]["seeds"]) * cfg["cv"]["n_splits"] / 60,
        "estimated_minutes_seed_study": per_fold * len(cfg["seed_study"]["init_seeds"]) * cfg["cv"]["n_splits"] / 60,
        "steps_per_fold_full": math.ceil(math.ceil(full_tr / bs) / acc) * cfg["finetune"]["epochs"],
    }
    out = resolve(scfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "smoke_finetune.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("train_loss", "val_rmse", "val_rmse_constant_train_mean", "val_pred_std", "val_target_std", "determinism_max_abs_pred_diff",
                                             "peak_memory_gb", "estimated_minutes_main_run", "estimated_minutes_seed_study")}, indent=2))
    if det is not None:
        print("determinism: " + ("identical predictions on rerun" if det < 1e-6 else
                                 f"rerun differs by up to {det:.2e} (GPU nondeterminism; report it, results are averaged over folds and seeds)"))
    print(f"smoke report saved to {out / 'smoke_finetune.json'}")
    return report


if __name__ == "__main__":
    parser = base_parser()
    parser.add_argument("--seed-study", action="store_true")
    parser.add_argument("--no-dropout", action="store_true")
    args = parser.parse_args()
    cfg = load_final(args.config)
    if args.no_dropout:
        finetune_main(nodropout_cfg(cfg), cfg["models"]["finetuned_nodropout"], "RoBERTa-base fine-tune without dropout (exploratory)",
                      "exploratory, post hoc: dropout disabled after the eval-mode prediction offset was diagnosed")
    elif args.smoke:
        smoke_main(cfg)
    elif args.seed_study:
        seed_study_main(cfg)
    else:
        finetune_main(cfg)
