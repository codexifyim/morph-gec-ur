"""Improved GECToR trainer for Urdu.
"""

import argparse, json, os, random, sys, time
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_scheduler
from accelerate import Accelerator
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from gector import (
    GECToR,
    GECToRConfig,
    load_dataset,
    load_vocab_from_config,
    predict as gector_predict,
)
from gector.utils import has_args_add_pooling

sys.path.insert(0, str(ROOT / "scripts"))
import score as scorer


def collate(batch):
    keys = batch[0].keys()
    out = {k: torch.stack([b[k] for b in batch]) for k in keys}
    L = int(out["attention_mask"].sum(1).max())
    return {k: (v[:, :L] if v.dim() == 2 else v) for k, v in out.items()}


@torch.no_grad()
def dev_f05(model, tokenizer, src_lines, tgt_lines, n_iter, kc, bs):
    model.eval()
    hyp = gector_predict(
        model,
        tokenizer,
        src_lines,
        {},
        {},
        keep_confidence=kc,
        min_error_prob=0.0,
        batch_size=bs,
        n_iteration=n_iter,
    )
    r = scorer.score(src_lines, hyp, [tgt_lines])
    model.train()
    return r


def main():
    a = get_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    acc = Accelerator(
        gradient_accumulation_steps=a.accumulation, mixed_precision=a.precision
    )
    if a.restore_dir:
        tok = AutoTokenizer.from_pretrained(a.restore_dir)
    else:
        tok = AutoTokenizer.from_pretrained(a.model_id, add_prefix_space=True)
        tok.add_special_tokens({"additional_special_tokens": ["$START"]})
    kw = dict(tokenizer=tok, max_length=a.max_len)
    train_ds = load_dataset(input_file=a.train_file, **kw)
    valid_ds = load_dataset(input_file=a.valid_file, **kw)
    if a.restore_dir:
        model = GECToR.from_pretrained(a.restore_dir)
        model.set_loss_options(a.fam_loss_weight, a.keep_weight)
    else:
        label2id, d_label2id = load_vocab_from_config(a.restore_vocab)
        cfg = GECToRConfig(
            model_id=a.model_id,
            label2id=label2id,
            id2label={v: k for k, v in label2id.items()},
            d_label2id=d_label2id,
            p_dropout=a.p_dropout,
            max_length=a.max_len,
            label_smoothing=a.label_smoothing,
            fam_loss_weight=a.fam_loss_weight if a.fam_loss_weight is not None else 0.3,
            keep_weight=a.keep_weight if a.keep_weight is not None else 1.0,
            has_add_pooling_layer=has_args_add_pooling(a.model_id),
        )
        model = GECToR(config=cfg)
    train_ds.append_vocab(model.config.label2id, model.config.d_label2id)
    valid_ds.append_vocab(model.config.label2id, model.config.d_label2id)
    tl = DataLoader(
        train_ds,
        batch_size=a.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=2,
    )
    vl = DataLoader(
        valid_ds, batch_size=a.batch_size, shuffle=False, collate_fn=collate
    )

    head = [p for n, p in model.named_parameters() if not n.startswith("bert.")]
    body = [p for n, p in model.named_parameters() if n.startswith("bert.")]
    opt = torch.optim.AdamW(
        [
            {"params": head, "lr": a.cold_lr if a.n_cold_epochs else a.lr},
            {"params": body, "lr": a.lr},
        ],
        weight_decay=a.weight_decay,
    )
    warm_epochs = a.n_epochs - a.n_cold_epochs
    total_steps = max(1, len(tl) * warm_epochs // a.accumulation)
    sched = get_scheduler(
        "linear",
        optimizer=opt,
        num_warmup_steps=int(a.warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )
    model, opt, tl, vl, sched = acc.prepare(model, opt, tl, vl, sched)

    dev_src = Path(a.dev_src).read_text(encoding="utf-8").split("\n")
    dev_tgt = Path(a.dev_tgt).read_text(encoding="utf-8").split("\n")
    dev_src, dev_tgt = (
        [l for l in dev_src if l][: a.dev_eval_n],
        [l for l in dev_tgt if l][: a.dev_eval_n],
    )

    best, patience, logs = -1.0, 0, {"args": vars(a)}
    save = Path(a.save_dir)
    (save / "best").mkdir(parents=True, exist_ok=True)
    (save / "last").mkdir(exist_ok=True)
    tok.save_pretrained(save / "best")
    tok.save_pretrained(save / "last")
    for ep in range(a.n_epochs):
        core = acc.unwrap_model(model)
        cold = ep < a.n_cold_epochs
        core.tune_bert(not cold)
        if cold:
            for g in opt.param_groups:
                g["lr"] = a.cold_lr
        elif ep == a.n_cold_epochs:
            opt.param_groups[0]["lr"] = a.lr
        model.train()
        tot = 0.0
        t0 = time.time()
        for batch in tqdm(
            tl,
            disable=not acc.is_main_process,
            desc=f"ep{ep}{' (cold)' if cold else ''}",
        ):
            with acc.accumulate(model):
                loss = model(**batch).loss
                acc.backward(loss)
                if acc.sync_gradients:
                    acc.clip_grad_norm_(model.parameters(), a.max_grad_norm)
                opt.step()
                opt.zero_grad()
                if not cold and acc.sync_gradients:
                    sched.step()
            tot += loss.item()
        if acc.is_main_process:
            core = acc.unwrap_model(model)
            r = dev_f05(core, tok, dev_src, dev_tgt, a.dev_iters, a.dev_kc, 64)
            logs[f"epoch{ep}"] = {
                "train_loss": tot / len(tl),
                "dev": r,
                "sec": time.time() - t0,
            }
            print(
                f"[epoch {ep}] loss={tot / len(tl):.4f} dev P={r['precision']:.1f} R={r['recall']:.1f} F0.5={r['f05']:.2f}"
            )
            core.save_pretrained(save / "last")
            if r["f05"] > best:
                best, patience = r["f05"], 0
                core.save_pretrained(save / "best")
            elif not cold:
                patience += 1
            (save / "log.json").write_text(
                json.dumps(logs, indent=1, default=str), encoding="utf-8"
            )
            if patience >= a.patience:
                print("early stop")
                break
        acc.wait_for_everyone()
    print("best dev F0.5:", best)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_file", required=True)
    p.add_argument("--valid_file", required=True)
    p.add_argument("--dev_src", required=True)
    p.add_argument("--dev_tgt", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--model_id", default="xlm-roberta-large")
    p.add_argument("--restore_vocab")
    p.add_argument("--restore_dir")
    p.add_argument("--max_len", type=int, default=160)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--accumulation", type=int, default=4)
    p.add_argument("--n_epochs", type=int, default=12)
    p.add_argument("--n_cold_epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--cold_lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--p_dropout", type=float, default=0.1)
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--fam_loss_weight", type=float, default=None, help="aux edit-family head weight (stage1 default 0.3; 0 disables)")
    p.add_argument("--keep_weight", type=float, default=None, help="CE weight of $KEEP (<1 trades precision for recall)")
    p.add_argument("--precision", default="bf16", choices=["no", "fp16", "bf16"])
    p.add_argument("--dev_eval_n", type=int, default=1500)
    p.add_argument("--dev_iters", type=int, default=3)
    p.add_argument("--dev_kc", type=float, default=0.2)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--seed", type=int, default=10)
    a = p.parse_args()
    assert a.restore_dir or a.restore_vocab, (
        "need --restore_vocab (stage 1) or --restore_dir (stage 2+)"
    )
    return a


if __name__ == "__main__":
    main()
