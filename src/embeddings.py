import json

import numpy as np

from src.final_common import base_parser, config_hash, load_data, load_final, typo_texts
from src.utils import resolve


def embeddings_path(cfg, smoke=False):
    key = config_hash({"backbone": cfg["backbone"], "rates": cfg["typos"]["rates"], "smoke": smoke})
    return resolve(cfg["paths"]["embeddings"]) / f"{cfg['backbone']['name'].split('/')[-1]}_{key}.npz"


def encode(texts, model, tokenizer, cfg, device):
    import torch
    from src.torch_utils import autocast, batches, mean_pool, tokenize
    enc = tokenize(tokenizer, texts, cfg["backbone"]["max_length"])
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for idx, batch in batches(enc, list(range(len(texts))), cfg["frozen"]["batch_size"], tokenizer):
            batch = {k: v.to(device) for k, v in batch.items()}
            with autocast(device, cfg["finetune"]["precision"]):
                hidden = model(**batch).last_hidden_state
            out[idx] = mean_pool(hidden.float(), batch["attention_mask"]).cpu().numpy()
    return out


def compute(cfg, smoke=False):
    from src.torch_utils import environment_info, get_device, load_encoder, load_tokenizer, model_commit, set_determinism
    path = embeddings_path(cfg, smoke)
    if path.exists():
        print(f"embeddings cache exists: {path}")
        return path
    train, _ = load_data(cfg)
    if smoke:
        train = train.iloc[: cfg["smoke"]["n_train"] + cfg["smoke"]["n_val"]].reset_index(drop=True)
    set_determinism(0)
    device = get_device()
    tokenizer = load_tokenizer(cfg["backbone"])
    model = load_encoder(cfg["backbone"]).to(device)
    texts = typo_texts(train, cfg["typos"]["rates"], cfg["analysis_config"])
    arrays = {f"rate_{r}": encode(texts[r], model, tokenizer, cfg, device) for r in cfg["typos"]["rates"]}
    meta = {"ids": list(train["id"]), "backbone": cfg["backbone"], "model_commit": model_commit(model),
            "rates": cfg["typos"]["rates"], "environment": environment_info()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, ids=np.array(train["id"], dtype=str), meta=json.dumps(meta), **arrays)
    print(f"saved embeddings {arrays['rate_0.0'].shape} for rates {cfg['typos']['rates']} to {path}")
    return path


def load(cfg, smoke=False):
    data = np.load(embeddings_path(cfg, smoke), allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    return data["ids"], {r: data[f"rate_{r}"] for r in meta["rates"]}, meta


if __name__ == "__main__":
    args = base_parser().parse_args()
    compute(load_final(args.config), smoke=args.smoke)
