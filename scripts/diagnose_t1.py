import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.final_common import fold_iter, load_data, load_final, typo_texts
from src.utils import resolve


def stats(y, p):
    bias = float(np.mean(p - y))
    return {"rmse": float(np.sqrt(np.mean((p - y) ** 2))), "bias": bias,
            "rmse_minus_bias": float(np.sqrt(np.mean((p - bias - y) ** 2))),
            "pearson": float(np.corrcoef(y, p)[0, 1]), "std_ratio": float(np.std(p) / np.std(y))}


def offline(cfg):
    train, folds = load_data(cfg)
    y = train["target"].values
    rows = []
    runs = {"e2": resolve(cfg["hw2_runs"]) / cfg["models"]["classical_best"],
            "t0": resolve(cfg["paths"]["reports"]) / cfg["models"]["frozen"],
            "t1": resolve(cfg["paths"]["reports"]) / cfg["models"]["finetuned"]}
    oofs = {k: pd.read_csv(v / "oof.csv") for k, v in runs.items()}
    for seed, k, tr, va in fold_iter(cfg, folds):
        for name, oof in oofs.items():
            rows.append({"model": name, "seed": seed, "fold": k, **stats(y[va], oof[f"pred_{seed}"].values[va])})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("--- per-fold validation stats (bias = mean(pred - target))")
    print(df.pivot_table(index=["seed", "fold"], columns="model", values=["rmse", "bias", "rmse_minus_bias"]).round(3).to_string())
    print("--- mean over folds")
    print(df.groupby("model")[["rmse", "bias", "rmse_minus_bias", "pearson", "std_ratio"]].mean().round(4).to_string())
    return df


class DiagBackend:
    def __new__(cls, cfg, y, tr, n_train_sample):
        from src.torch_backend import TorchBackend

        class _Diag(TorchBackend):
            def predict(self, model, enc, idx):
                if not self.done:
                    self.done = True
                    self.report = self.diagnose(model, idx)
                return super().predict(model, enc, idx)

            def run(self, model, enc, idx, bs, train_mode, passes=1):
                import torch
                from src.torch_utils import autocast, batches
                model.train(train_mode)
                out = np.zeros((passes, len(idx)))
                pos = {i: j for j, i in enumerate(idx)}
                with torch.no_grad():
                    for p in range(passes):
                        for b_idx, batch in batches(enc, list(idx), bs, self.tokenizer):
                            batch = {k: v.to(self.device) for k, v in batch.items()}
                            with autocast(self.device, self.cfg["finetune"]["precision"]):
                                pred = model(**batch)
                            out[p, [pos[i] for i in b_idx]] = pred.float().cpu().numpy()
                model.eval()
                return out.mean(axis=0)

            def diagnose(self, model, va):
                enc = self.enc_clean
                rng = np.random.default_rng(0)
                trs = np.sort(rng.choice(self.tr, size=min(self.n_train_sample, len(self.tr)), replace=False))
                checks = {
                    "val | eval mode | batch 32": (va, 32, False, 1),
                    "val | eval mode | batch 8": (va, 8, False, 1),
                    "val | eval mode | batch 1 (no padding)": (va, 1, False, 1),
                    "val | train mode (dropout on) | batch 8 | mean of 5 passes": (va, 8, True, 5),
                    "train sample | eval mode | batch 32": (trs, 32, False, 1),
                    "train sample | train mode (dropout on) | batch 8 | mean of 5 passes": (trs, 8, True, 5),
                }
                report = {}
                for name, (idx, bs, mode, passes) in checks.items():
                    p = self.run(model, enc, idx, bs, mode, passes)
                    report[name] = {k: round(v, 4) for k, v in stats(self.y[idx], p).items()}
                    print(f"{name:70s} {report[name]}")
                return report

        obj = _Diag(cfg)
        obj.done, obj.y, obj.tr, obj.n_train_sample = False, y, tr, n_train_sample
        return obj


def online(cfg, n_train_sample):
    train, folds = load_data(cfg)
    y = train["target"].values
    seed, k, tr, va = next(fold_iter(cfg, folds, [cfg["cv"]["seeds"][0]]))
    texts = typo_texts(train, [0.0], cfg["analysis_config"])
    backend = DiagBackend(cfg, y, tr, n_train_sample)
    enc, _ = backend.encode(texts)
    backend.enc_clean = enc[0.0]
    print(f"--- retraining split {seed} fold {k} with the committed code and config (~1-2 min)")
    res = backend.train_fold(enc, y, tr, va, seed, cfg["finetune"]["epochs"], check_divergence=False)
    print(f"train loss by epoch: {[round(v, 4) for v in res['train_loss']]}; val RMSE as in the main run: "
          f"{np.sqrt(np.mean((res['preds'][0.0] - y[va]) ** 2)):.4f}")
    out = resolve(cfg["output"]) / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    (out / "t1_fold_diagnostics.json").write_text(json.dumps({"split_seed": seed, "fold": k, "train_loss": res["train_loss"],
                                                              "checks": backend.report}, indent=2))
    print(f"saved to {out / 't1_fold_diagnostics.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--n-train-sample", type=int, default=567)
    args = parser.parse_args()
    cfg = load_final()
    offline(cfg)
    if not args.offline:
        online(cfg, args.n_train_sample)
