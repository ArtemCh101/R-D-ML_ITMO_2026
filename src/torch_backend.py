import math
import time

import numpy as np

from src.torch_utils import (autocast, batches, environment_info, get_device, load_encoder, load_tokenizer, mean_pool,
                             model_commit, set_determinism, token_lengths, tokenize)

import torch
from torch import nn
from transformers import get_linear_schedule_with_warmup


class Regressor(nn.Module):
    def __init__(self, encoder, bias_init, init_std):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.config.hidden_size, 1)
        nn.init.normal_(self.head.weight, mean=0.0, std=init_std)
        nn.init.constant_(self.head.bias, bias_init)

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = mean_pool(hidden.float(), attention_mask)
        with torch.autocast(device_type=pooled.device.type, enabled=False):
            return self.head(pooled).squeeze(-1)


def param_groups(model, weight_decay):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "LayerNorm" in name or name.endswith(".bias") else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


class TorchBackend:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = get_device()
        if self.device.type != "cuda":
            print("[warn] CUDA is not available – training on CPU will be extremely slow")
        self.tokenizer = load_tokenizer(cfg["backbone"])
        self.commit = None

    def encode(self, texts_by_rate):
        ml = self.cfg["backbone"]["max_length"]
        enc = {r: tokenize(self.tokenizer, t, ml) for r, t in texts_by_rate.items()}
        lengths = token_lengths(self.tokenizer, texts_by_rate[0.0])
        stats = {"max_length": ml, "token_len_mean": float(lengths.mean()), "token_len_p95": float(np.quantile(lengths, 0.95)),
                 "token_len_max": int(lengths.max()), "truncated_share": float(np.mean(lengths > ml))}
        return enc, stats

    def info(self):
        return {**environment_info(), "model_commit": self.commit}

    def predict(self, model, enc, idx):
        model.eval()
        out = np.zeros(len(idx), dtype=np.float64)
        pos = {i: j for j, i in enumerate(idx)}
        with torch.no_grad():
            for b_idx, batch in batches(enc, list(idx), self.cfg["finetune"]["eval_batch_size"], self.tokenizer):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                with autocast(self.device, self.cfg["finetune"]["precision"]):
                    pred = model(**batch)
                out[[pos[i] for i in b_idx]] = pred.float().cpu().numpy()
        return out

    def train_fold(self, enc, y, tr, va, init_seed, epochs, check_divergence=True):
        ft = self.cfg["finetune"]
        set_determinism(init_seed)
        encoder = load_encoder(self.cfg["backbone"], ft.get("dropout"))
        self.commit = model_commit(encoder)
        model = Regressor(encoder, float(y[tr].mean()), ft["head_init_std"]).to(self.device)
        optimizer = torch.optim.AdamW(param_groups(model, ft["weight_decay"]), lr=ft["lr"])
        bs, acc = ft["batch_size"], ft["grad_accumulation"]
        n_batches = math.ceil(len(tr) / bs)
        steps_per_epoch = math.ceil(n_batches / acc)
        total = steps_per_epoch * epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, int(round(ft["warmup_ratio"] * total)), total)
        y_t = torch.tensor(y, dtype=torch.float32)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        losses, var = [], float(np.var(y[tr]))
        for epoch in range(epochs):
            model.train()
            order = np.random.default_rng([init_seed, epoch]).permutation(tr)
            total_loss, n_seen = 0.0, 0
            optimizer.zero_grad(set_to_none=True)
            for i, (b_idx, batch) in enumerate(batches(enc[0.0], list(order), bs, self.tokenizer)):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                target = y_t[torch.as_tensor(np.asarray(b_idx))].to(self.device)
                with autocast(self.device, ft["precision"]):
                    pred = model(**batch)
                loss = nn.functional.mse_loss(pred.float(), target)
                if not torch.isfinite(loss):
                    return {"diverged": True, "reason": f"non-finite loss at epoch {epoch + 1}, batch {i}", "train_loss": losses}
                (loss * len(b_idx) / (bs * acc)).backward()
                total_loss += float(loss.detach()) * len(b_idx)
                n_seen += len(b_idx)
                if (i + 1) % acc == 0 or i + 1 == n_batches:
                    nn.utils.clip_grad_norm_(model.parameters(), ft["max_grad_norm"])
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
            losses.append(total_loss / n_seen)
        result = {"train_loss": losses, "train_var": var, "seconds_train": time.time() - start, "steps": total}
        result["diverged"] = False
        if losses[-1] >= ft["divergence_max_loss_ratio"] * var:
            result.update({"diverged": True, "reason": f"last-epoch train MSE {losses[-1]:.4f} >= "
                                                       f"{ft['divergence_max_loss_ratio']} * var(y_train) = {ft['divergence_max_loss_ratio'] * var:.4f}"})
            if check_divergence:
                return result
        start = time.time()
        result["preds"] = {r: self.predict(model, e, va) for r, e in enc.items()}
        result["seconds_predict"] = time.time() - start
        result["peak_memory_gb"] = float(torch.cuda.max_memory_allocated() / 2 ** 30) if self.device.type == "cuda" else None
        del model, optimizer
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return result
