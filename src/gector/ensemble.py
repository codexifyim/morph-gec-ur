import torch
from .modeling import GECToRPredictionOutput


class EnsembleGECToR:
    def __init__(self, models, weights=None):
        assert models, "need at least one model"
        for m in models[1:]:
            assert m.config.label2id == models[0].config.label2id, "ensemble members must share the label vocab"
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)
        self.config = models[0].config

    @property
    def device(self):
        return self.models[0].device

    def eval(self):
        for m in self.models:
            m.eval()
        return self

    def predict(self, input_ids, attention_mask, word_masks, keep_confidence=0.0, min_error_prob=0.0):
        pl = pd = None
        for m, w in zip(self.models, self.weights):
            o = m.predict(input_ids.to(m.device), attention_mask.to(m.device), word_masks.to(m.device), 0.0, 0.0)
            a, b = o.probability_labels.to(self.device) * w, o.probability_d.to(self.device) * w
            pl = a if pl is None else pl + a
            pd = b if pd is None else pd + b
        keep = self.config.label2id[self.config.keep_label]
        pl = pl.clone()
        pl[:, :, keep] += keep_confidence                      # may be negative -> more recall
        ids = torch.argmax(pl, dim=-1)
        inc = self.config.d_label2id[self.config.incorrect_label]
        wm = word_masks.to(self.device)
        max_err = torch.max(pd[:, :, inc] * wm, dim=-1)[0]
        ids[max_err < min_error_prob, :] = keep
        ids[torch.max(pl, dim=-1)[0] < min_error_prob] = keep
        id2label = self.config.id2label
        labels = [[id2label[i] for i in row] for row in ids.tolist()]
        return GECToRPredictionOutput(probability_labels=pl, probability_d=pd, pred_labels=labels,
                                      pred_label_ids=ids, max_error_probability=max_err)
