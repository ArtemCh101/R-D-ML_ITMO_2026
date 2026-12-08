import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import contextlib
import random

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_determinism(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def autocast(device, precision):
    if device.type == "cuda" and precision == "bf16" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def load_tokenizer(backbone):
    return AutoTokenizer.from_pretrained(backbone["name"], revision=backbone["revision"])


def load_encoder(backbone, dropout=None):
    kwargs = {} if dropout is None else {"hidden_dropout_prob": dropout, "attention_probs_dropout_prob": dropout}
    return AutoModel.from_pretrained(backbone["name"], revision=backbone["revision"], **kwargs)


def model_commit(model):
    return getattr(model.config, "_commit_hash", None)


def mean_pool(hidden, mask):
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


def tokenize(tokenizer, texts, max_length):
    return tokenizer(list(texts), truncation=True, max_length=max_length)


def token_lengths(tokenizer, texts):
    return np.array([len(ids) for ids in tokenizer(list(texts), truncation=False)["input_ids"]])


def batches(encodings, indices, batch_size, tokenizer):
    for start in range(0, len(indices), batch_size):
        idx = indices[start:start + batch_size]
        feats = [{"input_ids": encodings["input_ids"][i], "attention_mask": encodings["attention_mask"][i]} for i in idx]
        yield idx, tokenizer.pad(feats, return_tensors="pt")


def environment_info():
    import transformers
    info = {"torch": torch.__version__, "transformers": transformers.__version__, "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda"] = torch.version.cuda
        info["bf16_supported"] = torch.cuda.is_bf16_supported()
    return info
