import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.final_common import load_data, load_final
from src.utils import resolve


def main():
    cfg = load_final()
    from src.torch_utils import environment_info, get_device, load_encoder, load_tokenizer, model_commit, token_lengths
    import torch
    from src.torch_backend import Regressor

    info = environment_info()
    print(json.dumps(info, indent=2))
    if not info["cuda_available"]:
        raise SystemExit("CUDA is not available: install the CUDA build of torch (see README) before the main run")
    device = get_device()
    tokenizer = load_tokenizer(cfg["backbone"])
    encoder = load_encoder(cfg["backbone"])
    train, _ = load_data(cfg)
    lengths = token_lengths(tokenizer, train["excerpt"])
    ml = cfg["backbone"]["max_length"]
    bs = cfg["finetune"]["batch_size"]
    model = Regressor(encoder, 0.0, 0.02).to(device)
    batch = tokenizer(["word " * 400] * bs, truncation=True, max_length=ml, padding=True, return_tensors="pt").to(device)
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=info.get("bf16_supported", False)):
        out = model(**batch)
    out.float().pow(2).mean().backward()
    torch.cuda.synchronize()
    report = {**info, "model": cfg["backbone"]["name"], "model_commit": model_commit(encoder),
              "token_len_mean": float(lengths.mean()), "token_len_max": int(lengths.max()),
              "truncated_share": float((lengths > ml).mean()), "max_length": ml,
              "train_step_peak_memory_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
              "gpu_total_memory_gb": torch.cuda.get_device_properties(0).total_memory / 2 ** 30,
              "first_step_seconds": time.time() - start}
    out_dir = resolve(cfg["smoke"]["output"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "check_gpu.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("model_commit", "token_len_mean", "token_len_max", "truncated_share",
                                             "train_step_peak_memory_gb", "gpu_total_memory_gb")}, indent=2))
    if not info.get("bf16_supported"):
        print("[warn] bf16 is not supported on this GPU – training falls back to fp32 (slower, more memory)")
    if report["train_step_peak_memory_gb"] > 0.85 * report["gpu_total_memory_gb"]:
        print("[warn] a full-length batch uses more than 85% of GPU memory – close other GPU programs")
    print("GPU check OK")


if __name__ == "__main__":
    main()
