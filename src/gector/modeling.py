from transformers import AutoModel, AutoTokenizer, AutoConfig, PreTrainedModel
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from dataclasses import dataclass
from .configuration import GECToRConfig
from typing import List, Union, Optional, Tuple
from .vocab import load_vocab_from_official
from .utils import has_args_add_pooling
from .families import FAMILIES, family_id
import pprint

@dataclass
class GECToROutput:
    loss: torch.Tensor = None
    loss_d: torch.Tensor = None
    loss_labels: torch.Tensor = None
    loss_fam: torch.Tensor = None
    logits_d: torch.Tensor = None
    logits_labels: torch.Tensor = None
    accuracy: torch.Tensor = None
    accuracy_d: torch.Tensor = None

@dataclass
class GECToRPredictionOutput:
    probability_labels: torch.Tensor = None
    probability_d: torch.Tensor = None
    pred_labels: List[List[str]] = None
    pred_label_ids: torch.Tensor = None
    max_error_probability: torch.Tensor = None

class GECToR(PreTrainedModel):
    config_class = GECToRConfig
    def __init__(self, config: GECToRConfig):
        super().__init__(config)
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_id)
        if self.config.has_add_pooling_layer:
            self.bert = AutoModel.from_pretrained(self.config.model_id, add_pooling_layer=False)
        else:
            self.bert = AutoModel.from_pretrained(self.config.model_id)
        # +1 is for $START token.
        # Transformers >= 4.49 supports mean_resizing; older versions do not.
        # Keep this vendored GECToR compatible with both, especially offline
        # Python 3.10 environments where upgrading Transformers is not desired.
        try:
            self.bert.resize_token_embeddings(
                self.bert.config.vocab_size + 1,
                mean_resizing=False
            )
        except TypeError as exc:
            if "mean_resizing" not in str(exc):
                raise
            self.bert.resize_token_embeddings(
                self.bert.config.vocab_size + 1
            )
        self.label_proj_layer = nn.Linear(
            self.bert.config.hidden_size,
            self.config.num_labels - 1
        )
        self.d_proj_layer = nn.Linear(
            self.bert.config.hidden_size,
            self.config.d_num_labels - 1
        )
        self.dropout = nn.Dropout(self.config.p_dropout)
        # ---- v3: auxiliary edit-family head + (optionally) down-weighted $KEEP ----
        self.fam_proj_layer = nn.Linear(self.bert.config.hidden_size, len(FAMILIES))
        n_out = max(self.config.label2id.values()) + 1
        self.register_buffer(
            "fam_map",
            torch.tensor([family_id(self.config.id2label.get(i, "<OOV>")) for i in range(n_out)], dtype=torch.long),
            persistent=False,
        )
        w = torch.ones(self.config.num_labels - 1)
        w[self.config.label2id[self.config.keep_label]] = float(getattr(self.config, "keep_weight", 1.0))
        self.loss_fn = CrossEntropyLoss(weight=w, label_smoothing=self.config.label_smoothing)
        self.loss_fn_d = CrossEntropyLoss(label_smoothing=self.config.label_smoothing)  # detection head: unweighted
        self.fam_loss_fn = CrossEntropyLoss()
        self.post_init()
        self.tune_bert(False)

    def init_weight(self) -> None:
        self._init_weights(self.label_proj_layer)
        self._init_weights(self.d_proj_layer)

    def _init_weights(self, module) -> None:
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        return

    def tune_bert(self, tune=True):
        for param in self.bert.parameters():
            param.requires_grad = tune
        return

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        d_labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        word_masks: Optional[torch.Tensor] = None,
    ) -> GECToROutput:
        bert_logits = self.bert(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        ).last_hidden_state
        logits_d = self.d_proj_layer(bert_logits)
        logits_labels = self.label_proj_layer(self.dropout(bert_logits))
        loss_d, loss_labels, loss, loss_fam = None, None, None, None
        accuracy, accuracy_d = None, None
        if d_labels is not None and labels is not None:
            pad_id = self.config.label2id[self.config.label_pad_token]
            labels[labels == pad_id] = -100
            d_labels[labels == -100] = -100
            loss_d = self.loss_fn_d(
                logits_d.view(-1, self.config.d_num_labels - 1),
                d_labels.view(-1)
            )
            loss_labels = self.loss_fn(
                logits_labels.view(-1, self.config.num_labels - 1),
                labels.view(-1)
            )
            loss = loss_d + loss_labels
            # always part of the graph (weight may be 0) so DDP never sees unused params
            fw = float(getattr(self.config, "fam_loss_weight", 0.0))
            fam_t = self.fam_map.to(labels.device)[labels.clamp(min=0)]
            fam_t = torch.where(labels == -100, torch.full_like(fam_t, -100), fam_t)
            loss_fam = self.fam_loss_fn(self.fam_proj_layer(self.dropout(bert_logits)).view(-1, len(FAMILIES)), fam_t.view(-1))
            loss = loss + fw * loss_fam
            pred_labels = torch.argmax(logits_labels, dim=-1)
            accuracy = torch.sum((labels == pred_labels) * word_masks) / torch.sum(word_masks)
            pred_d = torch.argmax(logits_d, dim=-1)
            accuracy_d = torch.sum((d_labels == pred_d) * word_masks) / torch.sum(word_masks)
        return GECToROutput(
            loss=loss,
            loss_d=loss_d,
            loss_labels=loss_labels,
            loss_fam=loss_fam,
            logits_d=logits_d,
            logits_labels=logits_labels,
            accuracy=accuracy,
            accuracy_d=accuracy_d
        )

    def set_loss_options(self, fam_loss_weight=None, keep_weight=None):
        """Change aux-loss weight / $KEEP weight after from_pretrained (stage 2/3 may differ from stage 1)."""
        if fam_loss_weight is not None:
            self.config.fam_loss_weight = float(fam_loss_weight)
        if keep_weight is not None:
            self.config.keep_weight = float(keep_weight)
            w = torch.ones(self.config.num_labels - 1)
            w[self.config.label2id[self.config.keep_label]] = float(keep_weight)
            self.loss_fn = CrossEntropyLoss(weight=w, label_smoothing=self.config.label_smoothing)

    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        word_masks: torch.Tensor,
        keep_confidence: float=0,
        min_error_prob: float=0
    ):
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
            probability_labels = F.softmax(outputs.logits_labels, dim=-1)
            probability_d = F.softmax(outputs.logits_d, dim=-1)
            keep_index = self.config.label2id[self.config.keep_label]
            probability_labels[:, :, keep_index] += keep_confidence
            pred_label_ids = torch.argmax(probability_labels, dim=-1)
            incor_idx = self.config.d_label2id[self.config.incorrect_label]
            probability_d_incor = probability_d[:, :, incor_idx]
            max_error_probability = torch.max(probability_d_incor * word_masks, dim=-1)[0]
            pred_label_ids[max_error_probability < min_error_prob, :] = keep_index
            pred_label_ids[torch.max(probability_labels, dim=-1)[0] < min_error_prob] = keep_index
            def convert_ids_to_labels(ids, id2label):
                labels = []
                for id in ids.tolist():
                    labels.append(id2label[id])
                return labels
            pred_labels = []
            for ids in pred_label_ids:
                labels = convert_ids_to_labels(ids, self.config.id2label)
                pred_labels.append(labels)
        return GECToRPredictionOutput(
            probability_labels=probability_labels,
            probability_d=probability_d,
            pred_labels=pred_labels,
            pred_label_ids=pred_label_ids,
            max_error_probability=max_error_probability
        )

    @classmethod
    def from_official_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        special_tokens_fix: int,
        transformer_model: str,
        vocab_path: str,
        p_dropout: float=0.0,
        max_length=80,
        label_smoothing=0.0,
    ) -> "GECToR":
        label2id, d_label2id = load_vocab_from_official(vocab_path)
        for l in label2id.keys():
            label2id[l] = label2id[l] - 1
        label2id['<OOV>'] = len(label2id) - 2
        label2id['<PAD>'] = len(label2id) - 1
        config = GECToRConfig(
            model_id=transformer_model,
            label2id=label2id,
            id2label={v: k for k, v in label2id.items()},
            d_label2id=d_label2id,
            p_dropout=p_dropout,
            max_length=max_length,
            label_smoothing=label_smoothing,
            has_add_pooling_layer=has_args_add_pooling(transformer_model),
            is_official_model=True
        )
        model = GECToR(config=config)
        official_state_dict = torch.load(pretrained_model_name_or_path)
        new_state_dict = dict()
        for k, v in official_state_dict.items():
            if 'pool' in k:
                continue
            if 'position_id' in k:
                continue
            k = k.replace('text_field_embedder.token_embedder_bert.bert_model.', 'bert.') \
                .replace('tag_labels_projection_layer._module', 'label_proj_layer') \
                .replace('tag_detect_projection_layer._module', 'd_proj_layer')
            if not special_tokens_fix and 'word_embedding' in k:
                v = torch.cat([v, torch.zeros_like(v[0:1])], dim=0)
            if 'd_proj_layer' in k:
                v = v[:2]
            if 'label_proj_layer' in k:
                v = v[:-1]
            new_state_dict[k] = v
        model.load_state_dict(new_state_dict)
        return model
