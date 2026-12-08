import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import embeddings
from src.final_common import base_parser, fold_iter, load_data, load_final, oof_frame, save_run, summarize
from src.utils import compute_metrics


def alpha_grid(cfg):
    g = cfg["frozen"]["alpha_grid"]
    return np.logspace(g["log10_start"], g["log10_stop"], g["num"])


def build(cfg):
    return make_pipeline(StandardScaler(), RidgeCV(alphas=alpha_grid(cfg)))


def main(cfg):
    name = cfg["models"]["frozen"]
    train, folds = load_data(cfg)
    ids, emb, meta = embeddings.load(cfg)
    assert (ids == train["id"].values).all(), "embedding ids differ from train ids"
    rates = cfg["typos"]["rates"]
    y = train["target"].values
    seeds = cfg["cv"]["seeds"]
    grid = alpha_grid(cfg)
    oof = oof_frame(train)
    typos = train[["id", "target"]].copy()
    rows = []
    for seed, k, tr, va in fold_iter(cfg, folds):
        model = build(cfg).fit(emb[0.0][tr], y[tr])
        alpha = float(model[-1].alpha_)
        row = {"seed": seed, "fold": k, "n_train": len(tr), "n_val": len(va), "alpha": alpha}
        for r in rates:
            pred = model.predict(emb[r][va])
            col = f"pred_{seed}_r{r}"
            if col not in typos:
                typos[col] = np.nan
            typos.loc[va, col] = pred
            m = compute_metrics(y[va], pred)
            row[f"rmse_typo_{r}"] = m["rmse"]
            row[f"spearman_typo_{r}"] = m["spearman"]
            if r == 0.0:
                if f"pred_{seed}" not in oof:
                    oof[f"pred_{seed}"] = np.nan
                oof.loc[va, f"pred_{seed}"] = pred
                row.update(m)
        rows.append(row)
    fold_df = pd.DataFrame(rows)
    edge = float(np.mean(np.isclose(fold_df["alpha"], grid[0]) | np.isclose(fold_df["alpha"], grid[-1])))
    summary = summarize({**cfg, "experiment": name}, oof, fold_df, seeds)
    summary.update({"model": {"type": "frozen_ridge", **cfg["backbone"], **cfg["frozen"]}, "title": "Frozen RoBERTa embeddings + RidgeCV",
                    "hypothesis": "pretrained representations without fine-tuning"})
    extra = {"alphas": fold_df[["seed", "fold", "alpha"]].to_dict("records"), "alpha_edge_share": edge,
             "alpha_boundary_rule_triggered": edge > cfg["frozen"]["alpha_boundary_max_share"],
             "embeddings": {k: meta[k] for k in ("backbone", "model_commit", "environment")}}
    save_run(cfg, name, oof, typos, fold_df, summary, extra)
    print(f"{name}: fold RMSE {summary['per_fold']['rmse']['mean']:.4f} ± {summary['per_fold']['rmse']['std']:.4f}, "
          f"alpha median {fold_df['alpha'].median():.3g}, on grid edge in {edge:.0%} of folds")
    if extra["alpha_boundary_rule_triggered"]:
        print("[warn] alpha on the grid edge in more than the allowed share of folds – extend the grid by 2 decades and rerun")


if __name__ == "__main__":
    args = base_parser().parse_args()
    main(load_final(args.config))
