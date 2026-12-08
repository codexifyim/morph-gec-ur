"""Per-word top-K label distributions from a trained GECToR model (feeds the reranker)."""
import torch


@torch.no_grad()
def predict_topk(model, tokenizer, sents, K=5, batch_size=64, bf16=True):
    """sents: list of token lists (no $START). Returns, per sentence, a list over positions
    0..n (0 = $START) of (keep_prob, [(label, prob), ...]) with KEEP/<OOV>/<PAD> removed."""
    cfg = model.config
    id2label = {int(k): v for k, v in cfg.id2label.items()}
    keep_id = cfg.label2id[cfg.keep_label]
    skip = {keep_id} | {cfg.label2id[x] for x in ("<OOV>", "<PAD>") if x in cfg.label2id}
    dev = next(model.parameters()).device
    use_amp = bf16 and dev.type == "cuda"
    order = sorted(range(len(sents)), key=lambda i: len(sents[i]))
    res = [None] * len(sents)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tokenizer([["$START"] + sents[i] for i in idx], return_tensors="pt", padding=True,
                        max_length=cfg.max_length, truncation=True, is_split_into_words=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev))
        pl = torch.softmax(out.logits_labels.float(), -1)
        kp = pl[..., keep_id].cpu()
        k = min(K + len(skip), pl.size(-1))
        tv, ti = pl.topk(k, -1)
        tv, ti = tv.cpu(), ti.cpu()
        for b, i in enumerate(idx):
            n = len(sents[i]) + 1
            pos = [(1.0, [])] * n
            seen = set()
            for j, w in enumerate(enc.word_ids(b)):
                if w is None or w in seen or w >= n:
                    continue
                seen.add(w)
                tops = [(id2label[t], float(v)) for v, t in zip(tv[b, j].tolist(), ti[b, j].tolist()) if t not in skip][:K]
                pos[w] = (float(kp[b, j]), tops)
            res[i] = pos
    return res
