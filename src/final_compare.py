import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.compare import check_alignment, check_folds_hash, fold_rmse, model_summary, paired_bootstrap, verdict
from src.error_analysis import error_types, load_context, range_labels, rmse_of_res
from src.final_common import base_parser, load_final
from src.tracking import file_sha256
from src.utils import resolve, rmse

COLORS = {"e0_baseline": "#8a8a8a", "e2_ridgecv_features": "#257de0", "t0_frozen_roberta": "#f47230",
          "t1_roberta_finetune": "#00a888", "t1b_roberta_nodropout": "#a14fd1"}
LABELS = {"e0_baseline": "E0 TF-IDF + Ridge (бейзлайн)", "e2_ridgecv_features": "E2 TF-IDF + признаки + RidgeCV",
          "t0_frozen_roberta": "T0 замороженный RoBERTa + Ridge", "t1_roberta_finetune": "T1 RoBERTa fine-tune",
          "t1b_roberta_nodropout": "T1b fine-tune без dropout (разведочный)"}
SHORT = {"e0_baseline": "E0", "e2_ridgecv_features": "E2", "t0_frozen_roberta": "T0", "t1_roberta_finetune": "T1",
         "t1b_roberta_nodropout": "T1b"}


def load_run(d, seeds):
    if not (d / "oof.csv").exists():
        return None, None
    oof = pd.read_csv(d / "oof.csv")
    missing = [f"pred_{s}" for s in seeds if f"pred_{s}" not in oof]
    if missing:
        raise ValueError(f"{d}: missing columns {missing}")
    return oof, json.loads((d / "metrics.json").read_text())


def load_models(cfg):
    seeds = cfg["cv"]["seeds"]
    m = cfg["models"]
    hw2, final = resolve(cfg["hw2_runs"]), resolve(cfg["paths"]["reports"])
    sources = {m["reference"]: hw2, m["classical_best"]: hw2, m["frozen"]: final, m["finetuned"]: final,
               m["finetuned_nodropout"]: final}
    oofs, metrics = {}, {}
    for name, root in sources.items():
        oof, met = load_run(root / name, seeds)
        if oof is None:
            if name in (m["frozen"], m["finetuned_nodropout"]):
                print(f"[warn] {name} not found – comparison continues without it")
                continue
            hint = "scripts/run_experiments.sh" if root == hw2 else "scripts/run_final.sh"
            raise FileNotFoundError(f"{root / name / 'oof.csv'} not found – run {hint} first")
        oofs[name], metrics[name] = oof, met
    return oofs, metrics


def bootstrap_pair(cfg, y, a, b, seeds, mask=None):
    boot = cfg["comparison"]["bootstrap"]
    rows = []
    for s in seeds:
        pa, pb, yy = a[f"pred_{s}"].values, b[f"pred_{s}"].values, y
        if mask is not None:
            pa, pb, yy = pa[mask], pb[mask], y[mask]
        rows.append({"seed": s, "n": int(len(yy)), **paired_bootstrap(yy, pa, pb, boot["iters"], boot["ci"], boot["seed"] + s)})
    return rows


def pair_table(cfg, oofs, folds, seeds):
    m = cfg["models"]
    y = oofs[m["reference"]]["target"].values
    url = oofs[m["reference"]]["has_url"].astype(bool).values
    specs = [("primary", m["finetuned"], m["reference"], "all", None),
             ("primary", m["finetuned"], m["reference"], "has_url", url),
             ("secondary", m["finetuned"], m["classical_best"], "all", None),
             ("secondary", m["finetuned"], m["frozen"], "all", None),
             ("secondary", m["frozen"], m["reference"], "all", None),
             ("secondary", m["frozen"], m["classical_best"], "all", None),
             ("secondary", m["classical_best"], m["reference"], "all", None),
             ("exploratory", m["finetuned_nodropout"], m["reference"], "all", None),
             ("exploratory", m["finetuned_nodropout"], m["reference"], "has_url", url),
             ("exploratory", m["finetuned_nodropout"], m["finetuned"], "all", None),
             ("exploratory", m["finetuned_nodropout"], m["frozen"], "all", None),
             ("exploratory", m["finetuned_nodropout"], m["classical_best"], "all", None)]
    rows = []
    for kind, a, b, subset, mask in specs:
        if a not in oofs or b not in oofs:
            continue
        seed_rows = bootstrap_pair(cfg, y, oofs[a], oofs[b], seeds, mask)
        v = verdict(seed_rows, cfg["comparison"]["min_effect"])
        fa, fb = fold_rmse(oofs[a], folds, seeds), fold_rmse(oofs[b], folds, seeds)
        better = int((fa["rmse"].values < fb["rmse"].values).sum())
        for r in seed_rows:
            rows.append({"kind": kind, "model": a, "ref": b, "subset": subset, **r, "verdict": v,
                         "folds_better": better if subset == "all" else None, "n_folds": len(fa)})
    return pd.DataFrame(rows)


def aggregate_pairs(pairs):
    out = []
    for (kind, a, b, subset), g in pairs.groupby(["kind", "model", "ref", "subset"], sort=False):
        out.append({"kind": kind, "model": a, "ref": b, "subset": subset, "n": int(g["n"].iloc[0]),
                    "delta_mean": float(g["delta"].mean()),
                    "delta_per_seed": ", ".join(f"{d:+.4f}" for d in g["delta"]),
                    "ci_per_seed": ", ".join(f"[{lo:+.4f}, {hi:+.4f}]" for lo, hi in zip(g["ci_low"], g["ci_high"])),
                    "folds_better": None if pd.isna(g["folds_better"].iloc[0]) else f"{int(g['folds_better'].iloc[0])}/{g['n_folds'].iloc[0]}",
                    "verdict": g["verdict"].iloc[0]})
    return pd.DataFrame(out)


def criteria(cfg, summaries, pairs, model, kind):
    m, h = cfg["models"], cfg["hypothesis"]
    t = summaries[model]
    sel = pairs[(pairs["kind"] == kind) & (pairs["model"] == model) & (pairs["ref"] == m["reference"])]
    main, url = sel[sel["subset"] == "all"], sel[sel["subset"] == h["slice"]]
    conds = {
        "rmse_threshold": {"value": t["fold_rmse_mean"], "threshold": h["max_rmse"], "ok": t["fold_rmse_mean"] <= h["max_rmse"]},
        "significant_vs_baseline": {"verdict": main["verdict"].iloc[0], "ci_high_per_seed": main["ci_high"].tolist(),
                                    "ok": main["verdict"].iloc[0] == "значимо лучше"},
        "significant_on_slice": {"slice": h["slice"], "n": int(url["n"].iloc[0]), "verdict": url["verdict"].iloc[0],
                                 "ci_high_per_seed": url["ci_high"].tolist(), "ok": url["verdict"].iloc[0] == "значимо лучше"},
    }
    ok = [c["ok"] for c in conds.values()]
    status = "подтверждена" if all(ok) else "не подтверждена (не выполнены: " + ", ".join(k for k, c in conds.items() if not c["ok"]) + ")"
    return {"model": model, "conditions": conds, "status": status, "fold_rmse": t["fold_rmse_mean"], "fold_rmse_std": t["fold_rmse_std"]}


def hypothesis(cfg, summaries, pairs):
    m, h = cfg["models"], cfg["hypothesis"]
    out = {"statement": f"{m['finetuned']} снижает RMSE относительно {m['reference']} до <= {h['max_rmse']} "
                        f"(среднее по 15 фолдам), значимо на всех сидах разбиения и на срезе {h['slice']}",
           "baseline_fold_rmse": summaries[m["reference"]]["fold_rmse_mean"],
           "confirmatory": criteria(cfg, summaries, pairs, m["finetuned"], "primary")}
    out["status"] = out["confirmatory"]["status"]
    if m["finetuned_nodropout"] in summaries:
        out["exploratory_nodropout"] = {**criteria(cfg, summaries, pairs, m["finetuned_nodropout"], "exploratory"),
                                        "note": "post hoc: проверка тех же критериев для варианта без dropout, выбранного после "
                                                "диагностики сдвига предсказаний T1; не подтверждает и не опровергает "
                                                "заранее заданную гипотезу"}
    return out


def swap_selected(ctx, oof):
    out = dict(ctx)
    df = ctx["df"].copy()
    thr = ctx["acfg"]["errors"]["large_error_threshold"]
    for s in ctx["seeds"]:
        df[f"pred_sel_{s}"] = oof[f"pred_{s}"].values
        df[f"res_sel_{s}"] = df[f"pred_sel_{s}"] - df["target"]
    df["res"] = df[f"res_sel_{ctx['acfg']['analysis_seed']}"]
    df["large"] = df["res"].abs() >= thr
    df["large_all_seeds"] = np.all([df[f"res_sel_{s}"].abs() >= thr for s in ctx["seeds"]], axis=0)
    out["df"] = df
    return out


def finetuned_present(cfg, oofs):
    m = cfg["models"]
    return [n for n in (m["finetuned"], m["finetuned_nodropout"]) if n in oofs]


def error_type_tables(cfg, ctx, oofs, seeds):
    m = cfg["models"]
    tables, masks = [], None
    for name in [m["classical_best"], m["frozen"]] + finetuned_present(cfg, oofs):
        if name not in oofs:
            continue
        t, _, mk = error_types(swap_selected(ctx, oofs[name]))
        t.insert(0, "model", name)
        tables.append(t)
        if name == m["finetuned"]:
            masks = mk
    types = pd.concat(tables, ignore_index=True)
    y = ctx["df"]["target"].values
    rows = []
    for tname, tcfg in ctx["acfg"]["errors"]["types"].items():
        if tname == "label_noise":
            continue
        g = masks[tname][0].values if hasattr(masks[tname][0], "values") else masks[tname][0]
        row = {"type": tname, "title": tcfg["title"], "n_group": int(g.sum())}
        for name in [m["reference"], m["classical_best"]] + finetuned_present(cfg, oofs):
            res = [oofs[name][f"pred_{s}"].values[g] - y[g] for s in seeds]
            key = SHORT[name].lower()
            row[f"rmse_{key}"] = float(np.mean([rmse_of_res(r) for r in res]))
            row[f"bias_{key}"] = float(np.mean([r.mean() for r in res]))
        for name in finetuned_present(cfg, oofs):
            key = SHORT[name].lower()
            seed_rows = bootstrap_pair(cfg, y, oofs[name], oofs[m["classical_best"]], seeds, g)
            row[f"delta_{key}_minus_e2"] = float(np.mean([r["delta"] for r in seed_rows]))
            row[f"ci_{key}_minus_e2_per_seed"] = ", ".join(f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]" for r in seed_rows)
            row[f"verdict_{key}"] = verdict(seed_rows, cfg["comparison"]["min_effect"])
        rows.append(row)
    return types, pd.DataFrame(rows)


def slice_labels(ctx):
    df, scfg = ctx["df"], ctx["acfg"]["slices"]
    counts = df["domain"].value_counts()
    big = set(counts[counts >= scfg["min_domain_size"]].index)
    source = np.where(~df["has_url"], "без URL", np.where(df["domain"].isin(big), df["domain"].fillna(""), "другие с URL"))
    return {"target_quintile": range_labels(df["target"], scfg["target_bins"], "Q"),
            "length_tercile": range_labels(df["n_chars"], scfg["length_bins"], "L"),
            "has_url": pd.Series(np.where(df["has_url"], "с URL", "без URL"), index=df.index),
            "source_domain": pd.Series(source, index=df.index)}


def slice_table(cfg, ctx, oofs, seeds):
    m = cfg["models"]
    y = ctx["df"]["target"].values
    rows = []
    for sname, labels in slice_labels(ctx).items():
        for group in sorted(labels.unique()):
            mask = (labels == group).values
            row = {"slice": sname, "group": group, "n": int(mask.sum()), "target_mean": float(y[mask].mean())}
            for name, oof in oofs.items():
                row[f"rmse_{name}"] = float(np.mean([rmse(y[mask], oof[f"pred_{s}"].values[mask]) for s in seeds]))
                row[f"bias_{name}"] = float(np.mean([np.mean(oof[f"pred_{s}"].values[mask] - y[mask]) for s in seeds]))
            for model in finetuned_present(cfg, oofs):
                mk = SHORT[model].lower()
                for ref in (m["reference"], m["classical_best"]):
                    sr = bootstrap_pair(cfg, y, oofs[model], oofs[ref], seeds, mask)
                    key = SHORT[ref].lower()
                    row[f"delta_{mk}_vs_{key}"] = float(np.mean([r["delta"] for r in sr]))
                    row[f"ci_low_{mk}_vs_{key}_seed{seeds[0]}"] = sr[0]["ci_low"]
                    row[f"ci_high_{mk}_vs_{key}_seed{seeds[0]}"] = sr[0]["ci_high"]
                    row[f"verdict_{mk}_vs_{key}"] = verdict(sr, cfg["comparison"]["min_effect"])
            row["small_group"] = row["n"] < ctx["acfg"]["slices"]["min_domain_size"]
            if sname == "source_domain" and group == "без URL":
                continue
            rows.append(row)
    return pd.DataFrame(rows)


def classical_typos(ctx):
    from src.robustness import typos
    folds_df, summary, oofs, _ = typos(ctx)
    return summary, oofs


def typo_tables(cfg, ctx, oofs, metrics, seeds):
    m = cfg["models"]
    rates = cfg["typos"]["rates"]
    y = ctx["df"]["target"].values
    cls_summary, cls_oofs = classical_typos(ctx)
    role_name = {"selected": m["classical_best"], "reference": m["reference"]}
    preds = {(role_name[role], r): v for (role, r), v in cls_oofs.items()}
    rows = []
    for _, r in cls_summary.iterrows():
        rows.append({"model": role_name[r["model"]], "typo_rate": r["typo_rate"], "rmse_mean": r["rmse_mean"],
                     "rmse_std": r["rmse_std"], "spearman_mean": r["spearman_mean"], "oof_rmse": r["oof_rmse"],
                     "bias": r["bias"], "std_ratio": r["std_ratio"], "realized_word_typo_share": r["realized_word_typo_share"]})
    for name in [m["frozen"]] + finetuned_present(cfg, oofs):
        if name not in oofs:
            continue
        typo_oof = pd.read_csv(resolve(cfg["paths"]["reports"]) / name / "oof_typos.csv")
        fold_df = pd.DataFrame(metrics[name]["folds"])
        real = cls_summary.set_index("typo_rate")["realized_word_typo_share"].groupby(level=0).first()
        for rate in rates:
            p = {s: typo_oof[f"pred_{s}_r{rate}"].values for s in seeds}
            preds[(name, rate)] = p
            rows.append({"model": name, "typo_rate": rate, "rmse_mean": float(fold_df[f"rmse_typo_{rate}"].mean()),
                         "rmse_std": float(fold_df[f"rmse_typo_{rate}"].std(ddof=1)),
                         "spearman_mean": float(fold_df[f"spearman_typo_{rate}"].mean()),
                         "oof_rmse": float(np.mean([rmse(y, v) for v in p.values()])),
                         "bias": float(np.mean([np.mean(v - y) for v in p.values()])),
                         "std_ratio": float(np.mean([np.std(v) / np.std(y) for v in p.values()])),
                         "realized_word_typo_share": float(real.get(rate, np.nan))})
    t = pd.DataFrame(rows)
    clean = t[t["typo_rate"] == 0].set_index("model")["rmse_mean"]
    t["delta_vs_clean"] = t.apply(lambda r: r["rmse_mean"] - clean[r["model"]], axis=1)
    t["relative_delta"] = t["delta_vs_clean"] / t["model"].map(clean)

    boot = cfg["comparison"]["bootstrap"]
    tests = []
    for rate in rates:
        if rate == 0:
            continue
        for a, b in [(f, r) for f in finetuned_present(cfg, oofs) for r in (m["classical_best"], m["reference"])]:
            seed_rows = []
            for s in seeds:
                rng = np.random.default_rng([boot["seed"], s, int(rate * 1000)])
                da = (y - preds[(a, rate)][s]) ** 2, (y - preds[(a, 0.0)][s]) ** 2
                db = (y - preds[(b, rate)][s]) ** 2, (y - preds[(b, 0.0)][s]) ** 2
                point = (np.sqrt(da[0].mean()) - np.sqrt(da[1].mean())) - (np.sqrt(db[0].mean()) - np.sqrt(db[1].mean()))
                samples = np.empty(boot["iters"])
                for i in range(boot["iters"]):
                    idx = rng.integers(0, len(y), len(y))
                    samples[i] = (np.sqrt(da[0][idx].mean()) - np.sqrt(da[1][idx].mean())) - (np.sqrt(db[0][idx].mean()) - np.sqrt(db[1][idx].mean()))
                lo, hi = np.quantile(samples, [(1 - boot["ci"]) / 2, 1 - (1 - boot["ci"]) / 2])
                seed_rows.append({"seed": s, "delta": float(point), "ci_low": float(lo), "ci_high": float(hi)})
            tests.append({"typo_rate": rate, "model": a, "ref": b,
                          "degradation_diff_mean": float(np.mean([r["delta"] for r in seed_rows])),
                          "ci_per_seed": ", ".join(f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]" for r in seed_rows),
                          "verdict": verdict(seed_rows, cfg["comparison"]["min_effect"]).replace("лучше", "устойчивее").replace("хуже", "менее устойчив")})
    hw3 = resolve(cfg["hw3_typos_table"])
    repro = None
    if hw3.exists():
        old = pd.read_csv(hw3)
        old["model"] = old["model"].map(role_name)
        merged = old.merge(t, on=["model", "typo_rate"], suffixes=("_hw3", ""))
        repro = float((merged["rmse_mean_hw3"] - merged["rmse_mean"]).abs().max()) if len(merged) else None
    clean_check = {}
    for name in [m["frozen"]] + finetuned_present(cfg, oofs):
        if (name, 0.0) in preds:
            clean_check[name] = float(max(np.max(np.abs(preds[(name, 0.0)][s] - oofs[name][f"pred_{s}"].values)) for s in seeds))
    return t, pd.DataFrame(tests), {"hw3_typos_table_max_abs_rmse_diff": repro, "typo_rate_0_equals_clean_oof_max_abs_diff": clean_check}


def seed_study(cfg, oofs, seeds):
    m, st = cfg["models"], cfg["seed_study"]
    d = resolve(cfg["paths"]["reports"]) / m["seed_study"]
    if not (d / "oof.csv").exists():
        return None, None
    oof = pd.read_csv(d / "oof.csv")
    split = st["split_seed"]
    inits = [split] + [i for i in st["init_seeds"] if i != split]
    y = oof["target"].values
    ref, cb = oofs[m["reference"]][f"pred_{split}"].values, oofs[m["classical_best"]][f"pred_{split}"].values
    boot = cfg["comparison"]["bootstrap"]
    rows = []
    for i in inits:
        p = oof[f"pred_{i}"].values
        b = paired_bootstrap(y, p, ref, boot["iters"], boot["ci"], boot["seed"] + split)
        rows.append({"split_seed": split, "init_seed": i, "oof_rmse": rmse(y, p), "delta_vs_e0": b["delta"],
                     "ci_low_vs_e0": b["ci_low"], "ci_high_vs_e0": b["ci_high"], "delta_vs_e2": rmse(y, p) - rmse(y, cb)})
    t = pd.DataFrame(rows)
    main_equal = float(np.max(np.abs(oof[f"pred_{split}"].values - oofs[m["finetuned"]][f"pred_{split}"].values)))
    info = {"init_std_oof_rmse": float(t["oof_rmse"].std(ddof=1)), "init_range_oof_rmse": float(t["oof_rmse"].max() - t["oof_rmse"].min()),
            "all_inits_significant_vs_e0": bool((t["ci_high_vs_e0"] < 0).all()),
            "main_run_init_equals_seed_study_max_abs_diff": main_equal}
    return t, info


def error_examples(cfg, ctx, oofs, n=5):
    m = cfg["models"]
    s = ctx["acfg"]["analysis_seed"]
    parts = []
    for model in finetuned_present(cfg, oofs):
        tag = SHORT[model]
        df = ctx["df"][["id", "excerpt", "target", "standard_error", "domain"]].copy()
        df["pred_model"] = oofs[model][f"pred_{s}"].values
        df["pred_e2"] = oofs[m["classical_best"]][f"pred_{s}"].values
        df["res_model"], df["res_e2"] = df["pred_model"] - df["target"], df["pred_e2"] - df["target"]
        df["gain"] = df["res_e2"].abs() - df["res_model"].abs()
        df["excerpt"] = df["excerpt"].map(lambda t: " ".join(str(t).split())[:300])
        parts += [df.nlargest(n, "res_model").assign(kind=f"{tag}: предсказал слишком легким"),
                  df.nsmallest(n, "res_model").assign(kind=f"{tag}: предсказал слишком сложным"),
                  df.nlargest(n, "gain").assign(kind=f"{tag} сильнее всего лучше E2"),
                  df.nsmallest(n, "gain").assign(kind=f"{tag} сильнее всего хуже E2")]
        parts[-4:] = [p.assign(model=model) for p in parts[-4:]]
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "seed", s)
    return out


def names_present(cfg, oofs):
    m = cfg["models"]
    return [n for n in (m["reference"], m["classical_best"], m["frozen"], m["finetuned"], m["finetuned_nodropout"]) if n in oofs]


def plot_rmse(cfg, summaries, oofs, folds, seeds, path):
    names = names_present(cfg, oofs)[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.7 * len(names) + 1.8))
    for i, n in enumerate(names):
        s = summaries[n]
        ax.errorbar(s["fold_rmse_mean"], i, xerr=s["fold_rmse_std"], fmt="s", ms=7, capsize=4, color=COLORS[n], lw=2)
        vals = [rmse(oofs[n]["target"], oofs[n][f"pred_{sd}"]) for sd in seeds]
        ax.scatter(vals, [i + 0.22] * len(vals), s=14, color="#333333", zorder=3, label="OOF RMSE по сидам" if i == 0 else None)
        ax.annotate(f"{s['fold_rmse_mean']:.3f} ± {s['fold_rmse_std']:.3f}", (s["fold_rmse_mean"] + s["fold_rmse_std"], i),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color="#333333")
    ax.axvline(cfg["hypothesis"]["max_rmse"], color="#333333", ls=":", lw=1.2, label=f"порог гипотезы {cfg['hypothesis']['max_rmse']}")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([LABELS[n] for n in names])
    ax.set_xlabel("RMSE, mean ± std по 15 фолдам (меньше – лучше)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title("Качество моделей на одних и тех же фолдах")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_forest(cfg, pairs, path):
    keys = pairs[["kind", "model", "ref", "subset"]].drop_duplicates().values.tolist()
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(keys) + 1.6))
    markers = ["o", "s", "D"]
    for i, (kind, a, b, subset) in enumerate(keys):
        g = pairs[(pairs["kind"] == kind) & (pairs["model"] == a) & (pairs["ref"] == b) & (pairs["subset"] == subset)]
        for j, r in enumerate(g.itertuples(index=False)):
            y = i + (j - (len(g) - 1) / 2) * 0.2
            ax.errorbar(r.delta, y, xerr=[[r.delta - r.ci_low], [r.ci_high - r.delta]], fmt=markers[j % 3], ms=5,
                        capsize=3, color=COLORS[a])
    for j, s in enumerate(sorted(pairs["seed"].unique())):
        ax.errorbar([], [], xerr=[], fmt=markers[j % 3], ms=5, color="#666666", label=f"сид разбиения {s}")
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(range(len(keys)))
    tags = {"primary": "[осн.] ", "exploratory": "[разв.] "}
    ax.set_yticklabels([f"{tags.get(k, '')}{SHORT[a]} − {SHORT[b]}"
                        f"{'' if s == 'all' else f' ({s})'}" for k, a, b, s in keys], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Δ RMSE = RMSE(модель) − RMSE(референс), 95% ДИ парного бутстрепа")
    ax.set_title("Парные сравнения (левее нуля – модель лучше)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_quintiles(cfg, oofs, seeds, path):
    bins = cfg["eval"]["target_bins"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for n in names_present(cfg, oofs):
        oof = oofs[n]
        y = oof["target"].values
        q = pd.qcut(y, bins, labels=False)
        r = [np.mean([rmse(y[q == k], oof[f"pred_{s}"].values[q == k]) for s in seeds]) for k in range(bins)]
        b = [np.mean([np.mean(oof[f"pred_{s}"].values[q == k] - y[q == k]) for s in seeds]) for k in range(bins)]
        x = [f"Q{k + 1}" for k in range(bins)]
        axes[0].plot(x, r, marker="o", lw=2, ms=6, color=COLORS[n], label=LABELS[n])
        axes[1].plot(x, b, marker="o", lw=2, ms=6, color=COLORS[n], label=LABELS[n])
    axes[0].set_title("RMSE по квинтилям таргета (среднее по 3 сидам)")
    axes[1].set_title("bias = mean(pred − target) по квинтилям")
    axes[1].axhline(0, color="black", lw=1)
    for ax in axes:
        ax.set_xlabel("квинтиль таргета (Q1 – самые сложные тексты)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_residuals(cfg, oofs, seeds, path):
    m = cfg["models"]
    s = seeds[0]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    t1 = oofs[m["finetuned"]]
    y = t1["target"].values
    ax.scatter(y, t1[f"pred_{s}"].values - y, s=3, alpha=0.15, color=COLORS[m["finetuned"]])
    q = pd.qcut(y, 10, labels=False)
    for n in [m["reference"], m["classical_best"]] + finetuned_present(cfg, oofs):
        p = oofs[n][f"pred_{s}"].values
        ax.plot([y[q == k].mean() for k in range(10)], [np.mean(p[q == k] - y[q == k]) for k in range(10)], marker="o", lw=2,
                color=COLORS[n], label=f"{LABELS[n]}: std(pred)/std(y) = {np.std(p) / np.std(y):.2f}")
    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("target")
    ax.set_ylabel("pred − target (точки – T1, линии – средние по децилям)")
    ax.set_title(f"Сжатие к среднему (seed {s})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_fold_pairs(cfg, oofs, folds, seeds, path, model):
    m = cfg["models"]
    tag = SHORT[model]
    t1 = fold_rmse(oofs[model], folds, seeds)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, ref in zip(axes, (m["reference"], m["classical_best"])):
        r = fold_rmse(oofs[ref], folds, seeds)
        better = int((t1["rmse"].values < r["rmse"].values).sum())
        for a, b in zip(r["rmse"].values, t1["rmse"].values):
            ax.plot([0, 1], [a, b], marker="o", ms=4, color=COLORS[model] if b < a else "#ec4647", alpha=0.8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([SHORT[ref], tag])
        ax.set_title(f"{tag} лучше {SHORT[ref]} на {better}/{len(r)} фолдах")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("RMSE на фолде")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_typos(cfg, t, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for n in [x for x in COLORS if x in set(t["model"])]:
        s = t[t["model"] == n].sort_values("typo_rate")
        x = s["typo_rate"] * 100
        axes[0].errorbar(x, s["rmse_mean"], yerr=s["rmse_std"], fmt="o-", ms=6, lw=2, capsize=3, color=COLORS[n], label=LABELS[n])
        axes[1].plot(x, s["relative_delta"] * 100, "o-", ms=6, lw=2, color=COLORS[n], label=LABELS[n])
    axes[0].set_ylabel("RMSE (mean ± std по 15 фолдам)")
    axes[0].set_title("Опечатки в валидации, обучение на чистом тексте")
    axes[1].set_ylabel("рост RMSE относительно чистого текста, %")
    axes[1].set_title("Относительная деградация")
    for ax in axes:
        ax.set_xlabel("доля слов с опечаткой, %")
        ax.grid(alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="lower center", ncol=4)
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    plt.savefig(path, dpi=130)
    plt.close()


def plot_slices(cfg, sl, seeds, path, model):
    tag = SHORT[model]
    mk = tag.lower()
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(sl) + 1.6))
    y = np.arange(len(sl))[::-1]
    for key, color, off in (("e0", COLORS[cfg["models"]["reference"]], 0.15), ("e2", COLORS[cfg["models"]["classical_best"]], -0.15)):
        d = sl[f"delta_{mk}_vs_{key}"].values
        lo, hi = sl[f"ci_low_{mk}_vs_{key}_seed{seeds[0]}"].values, sl[f"ci_high_{mk}_vs_{key}_seed{seeds[0]}"].values
        ax.errorbar(d, y + off, xerr=[np.maximum(d - lo, 0), np.maximum(hi - d, 0)], fmt="o", ms=5, capsize=2, color=color,
                    label=f"{tag} − {key.upper()} (ДИ для сида {seeds[0]})")
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{s}: {g} (n={n})" for s, g, n in zip(sl["slice"], sl["group"], sl["n"])], fontsize=8)
    ax.set_xlabel(f"Δ RMSE на срезе (левее нуля – {tag} лучше)")
    ax.set_title(f"{LABELS[model]}: срезы данных")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_error_types(cfg, et, oofs, path):
    m = cfg["models"]
    models = [m["reference"], m["classical_best"]] + finetuned_present(cfg, oofs)
    h = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(9, 0.25 * len(models) * len(et) + 1.8))
    y = np.arange(len(et))[::-1].astype(float)
    for j, n in enumerate(models):
        col = f"rmse_{SHORT[n].lower()}"
        off = 0.4 - h / 2 - j * h
        ax.barh(y + off, et[col], height=h * 0.92, color=COLORS[n], label=LABELS[n])
        for yi, v in zip(y + off, et[col]):
            ax.text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=7, color="#333333")
    labels = []
    for _, r in et.iterrows():
        verdicts = "; ".join(f"{SHORT[n]} vs E2: {r[f'verdict_{SHORT[n].lower()}']}" for n in finetuned_present(cfg, oofs))
        labels.append(f"{r['title']} (n={r['n_group']})\n{verdicts}")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("RMSE на группе ошибок из ДЗ 3 (среднее по 3 сидам)")
    ax.set_title("Типы ошибок из ДЗ 3: что исправляет fine-tune")
    ax.set_xlim(0, et[[f"rmse_{SHORT[n].lower()}" for n in models]].values.max() * 1.15)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_train_loss(cfg, metrics, path, model):
    folds = pd.DataFrame(metrics[model]["folds"])
    cols = sorted([c for c in folds if c.startswith("train_loss_epoch_")], key=lambda c: int(c.rsplit("_", 1)[1]))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = range(1, len(cols) + 1)
    for _, r in folds.iterrows():
        ax.plot(x, r[cols].values, color=COLORS[model], alpha=0.35, lw=1)
    ax.plot(x, folds[cols].mean().values, color="#191919", lw=2, marker="o", label="среднее по 15 фолдам")
    ax.scatter([len(cols)], [float((folds["rmse"] ** 2).mean())], marker="D", s=50, color="#ec4647", zorder=3,
               label="val MSE после обучения (eval-режим)")
    ax.set_xticks(list(x))
    ax.set_xlabel("эпоха")
    ax.set_ylabel("MSE")
    ax.set_title(f"{SHORT[model]}: train loss по эпохам")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_seed_study(cfg, st, summaries, path):
    m = cfg["models"]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.scatter(st["init_seed"].astype(str), st["oof_rmse"], s=60, color=COLORS[m["finetuned"]], zorder=3, label="T1, разные сиды инициализации")
    split = cfg["seed_study"]["split_seed"]
    for n in (m["reference"], m["classical_best"]):
        ax.axhline(summaries[n][f"seed_{split}_rmse"], color=COLORS[n], ls="--", lw=1.5, label=f"{LABELS[n]}")
    ax.set_xlabel(f"сид инициализации (разбиение фиксировано: seed {split})")
    ax.set_ylabel("OOF RMSE")
    ax.set_title("Чувствительность fine-tune к сиду инициализации")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def main(cfg):
    seeds = cfg["cv"]["seeds"]
    m = cfg["models"]
    folds_path = resolve(cfg["paths"]["folds"])
    folds = pd.read_csv(folds_path)
    oofs, metrics = load_models(cfg)
    check_alignment(oofs, folds)
    folds_hash = file_sha256(folds_path)
    hash_problems = check_folds_hash(metrics, folds_hash)
    if hash_problems:
        raise ValueError("folds consistency check failed:\n  " + "\n  ".join(hash_problems))

    summaries = {}
    for n, oof in oofs.items():
        summaries[n], _ = model_summary(oof, folds, seeds, cfg["eval"]["target_bins"])
        for s in seeds:
            summaries[n][f"seed_{s}_rmse"] = rmse(oof["target"], oof[f"pred_{s}"])
    pairs = pair_table(cfg, oofs, folds, seeds)
    comp = aggregate_pairs(pairs)
    hyp = hypothesis(cfg, summaries, pairs)

    ctx = load_context(cfg["analysis_config"])
    assert (ctx["df"]["id"].values == oofs[m["finetuned"]]["id"].values).all()
    types, types_vs = error_type_tables(cfg, ctx, oofs, seeds)
    sl = slice_table(cfg, ctx, oofs, seeds)
    typos, typo_tests, typo_checks = typo_tables(cfg, ctx, oofs, metrics, seeds)
    st, st_info = seed_study(cfg, oofs, seeds)
    examples = error_examples(cfg, ctx, oofs)

    out = resolve(cfg["output"])
    tdir, fdir = out / "tables", out / "figures"
    for d in (tdir, fdir):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.iterdir():
            if old.is_file():
                old.unlink()
    models = pd.DataFrame([{"model": n, "label": LABELS[n], **summaries[n]} for n in names_present(cfg, oofs)])
    models.to_csv(tdir / "models.csv", index=False)
    pairs.to_csv(tdir / "paired_bootstrap.csv", index=False)
    comp.to_csv(tdir / "comparisons.csv", index=False)
    types.to_csv(tdir / "error_types_by_model.csv", index=False)
    types_vs.to_csv(tdir / "error_types_finetune_vs_e2.csv", index=False)
    sl.to_csv(tdir / "slices.csv", index=False)
    typos.to_csv(tdir / "typos.csv", index=False)
    typo_tests.to_csv(tdir / "typos_degradation_tests.csv", index=False)
    examples.to_csv(tdir / "error_examples_finetune.csv", index=False)
    if st is not None:
        st.to_csv(tdir / "seed_study.csv", index=False)
    (tdir / "hypothesis.json").write_text(json.dumps(hyp, indent=2, ensure_ascii=False))

    t1m = metrics[m["finetuned"]]
    smoke = resolve(cfg["smoke"]["output"]) / "smoke_finetune.json"
    checks = {
        "folds_sha256": folds_hash, "folds_hash_consistent": True, "oof_alignment": True,
        "runs": {n: {k: metrics[n]["run_info"].get(k) for k in ("git_commit", "git_dirty", "timestamp_utc")} for n in oofs},
        "t1_tokens": t1m.get("tokens"), "t1_environment": t1m.get("environment"),
        "t0_alpha_edge_share": metrics.get(m["frozen"], {}).get("alpha_edge_share"),
        "t0_alpha_boundary_rule_triggered": metrics.get(m["frozen"], {}).get("alpha_boundary_rule_triggered"),
        **typo_checks, "seed_study": st_info,
        "smoke_determinism_max_abs_pred_diff": json.loads(smoke.read_text()).get("determinism_max_abs_pred_diff") if smoke.exists() else None,
        "bootstrap": cfg["comparison"]["bootstrap"], "decision_rule": cfg["comparison"]["decision_rule"],
        "min_effect": cfg["comparison"]["min_effect"],
    }
    diag = resolve(cfg["output"]) / "diagnostics" / "t1_fold_diagnostics.json"
    checks["t1_eval_offset_diagnostics"] = json.loads(diag.read_text()) if diag.exists() else None
    checks["mean_bias"] = {n: float(np.mean([np.mean(oofs[n][f"pred_{sd}"] - oofs[n]["target"]) for sd in seeds])) for n in oofs}
    (tdir / "checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False))

    plot_rmse(cfg, summaries, oofs, folds, seeds, fdir / "01_rmse_by_model.png")
    plot_forest(cfg, pairs, fdir / "02_paired_deltas.png")
    plot_quintiles(cfg, oofs, seeds, fdir / "03_quintiles.png")
    plot_residuals(cfg, oofs, seeds, fdir / "04_residuals.png")
    for model, suffix in zip(finetuned_present(cfg, oofs), ("", "b")):
        plot_fold_pairs(cfg, oofs, folds, seeds, fdir / f"05{suffix}_fold_pairs_{SHORT[model].lower()}.png", model)
        plot_slices(cfg, sl, seeds, fdir / f"07{suffix}_slices_{SHORT[model].lower()}.png", model)
        plot_train_loss(cfg, metrics, fdir / f"09{suffix}_train_loss_{SHORT[model].lower()}.png", model)
    plot_typos(cfg, typos, fdir / "06_typos.png")
    plot_error_types(cfg, types_vs, oofs, fdir / "08_error_types.png")
    if st is not None:
        plot_seed_study(cfg, st, summaries, fdir / "10_seed_study.png")

    pd.set_option("display.width", 220)
    print("--- models")
    print(models[["model", "fold_rmse_mean", "fold_rmse_std", "rmse", "oof_rmse_seed_std", "spearman", "std_ratio", "rmse_url"]].round(4).to_string(index=False))
    print("--- comparisons")
    print(comp[["kind", "model", "ref", "subset", "delta_mean", "ci_per_seed", "folds_better", "verdict"]].to_string(index=False))
    print(f"--- hypothesis (confirmatory, {m['finetuned']}): {hyp['status']}")
    blocks = [("confirmatory", hyp["confirmatory"])] + ([("exploratory_nodropout", hyp["exploratory_nodropout"])] if "exploratory_nodropout" in hyp else [])
    for title, block in blocks:
        if title != "confirmatory":
            print(f"--- same criteria, exploratory {block['model']}: {block['status']}")
        for k, c in block["conditions"].items():
            print(f"  {k}: {'OK' if c['ok'] else 'FAIL'} {json.dumps({x: y for x, y in c.items() if x != 'ok'}, ensure_ascii=False)}")
    print(f"--- mean bias (pred - target): {json.dumps({SHORT[n]: round(v, 4) for n, v in checks['mean_bias'].items()})}")
    print("--- error types (fine-tune vs E2 on the same texts)")
    print(types_vs[[c for c in types_vs if not c.startswith("ci_") and c != "title"]].round(4).to_string(index=False))
    print("--- slices")
    print(sl[["slice", "group", "n"] + [c for c in sl if c.startswith(("delta_", "verdict_"))]].round(4).to_string(index=False))
    print("--- typos")
    print(typos[["model", "typo_rate", "rmse_mean", "rmse_std", "delta_vs_clean", "relative_delta", "spearman_mean"]].round(4).to_string(index=False))
    print(typo_tests.to_string(index=False))
    if st is not None:
        print("--- seed study")
        print(st.round(4).to_string(index=False))
        print(json.dumps(st_info, indent=2))
    print(f"checks: {json.dumps(typo_checks)}")
    print(f"Saved tables to {tdir} and figures to {fdir}")


if __name__ == "__main__":
    args = base_parser().parse_args()
    main(load_final(args.config))
