import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
from torchcrf import CRF


class DeBERTaSpanDetector(nn.Module):
    """DeBERTa-v3-large + CRF for span-level hallucination detection (BIO tagging)."""

    LABEL2ID = {"O": 0, "B-HALLUC": 1, "I-HALLUC": 2}
    ID2LABEL = {v: k for k, v in LABEL2ID.items()}

    def __init__(self, model_name: str, num_labels: int = 3, dropout: float = 0.1, use_crf: bool = True):
        super().__init__()
        self.num_labels = num_labels
        self.use_crf = use_crf

        config = AutoConfig.from_pretrained(model_name)
        self.deberta = AutoModel.from_pretrained(model_name, config=config)
        hidden_size = config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

        if use_crf:
            self.crf = CRF(num_labels, batch_first=True)

    def forward(self, input_ids, attention_mask, labels=None, label_mask=None):
        """
        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len)
            labels: (batch, seq_len) — BIO tag ids, -100 for ignored tokens
            label_mask: (batch, seq_len) — boolean, True for tokens that should be predicted
        Returns:
            dict with 'loss' (if labels provided) and 'predictions'
        """
        outputs = self.deberta(input_ids=input_ids, attention_mask=attention_mask)
        hidden = self.dropout(outputs.last_hidden_state)  # (batch, seq_len, hidden)
        emissions = self.classifier(hidden)  # (batch, seq_len, num_labels)

        result = {}

        if label_mask is None:
            # Default: predict all tokens with attention
            label_mask = attention_mask.bool()

        if self.use_crf:
            # CRF requires fp32 emissions
            emissions_fp32 = emissions.float()

            # CRF requires first timestep mask=True, so extract only response tokens
            # Find max response length across batch
            resp_lengths = label_mask.sum(dim=1)  # (batch,)
            max_resp_len = resp_lengths.max().item()

            if max_resp_len == 0:
                # No response tokens (shouldn't happen), fallback
                result["loss"] = torch.tensor(0.0, device=emissions.device, requires_grad=True)
                result["predictions"] = [[] for _ in range(emissions.size(0))]
            else:
                batch_size = emissions.size(0)
                # Extract response-only emissions and labels
                resp_emissions = torch.zeros(batch_size, max_resp_len, self.num_labels,
                                            device=emissions.device, dtype=emissions_fp32.dtype)
                resp_labels = torch.zeros(batch_size, max_resp_len,
                                         device=emissions.device, dtype=torch.long)
                resp_mask = torch.zeros(batch_size, max_resp_len,
                                       device=emissions.device, dtype=torch.bool)

                for i in range(batch_size):
                    indices = label_mask[i].nonzero(as_tuple=True)[0]
                    length = indices.size(0)
                    if length > 0:
                        resp_emissions[i, :length] = emissions_fp32[i, indices]
                        if labels is not None:
                            lbl = labels[i, indices]
                            lbl[lbl == -100] = 0
                            resp_labels[i, :length] = lbl
                        resp_mask[i, :length] = True

                if labels is not None:
                    log_likelihood = self.crf(
                        resp_emissions, resp_labels, mask=resp_mask, reduction="mean"
                    )
                    result["loss"] = -log_likelihood

                # Viterbi decoding
                with torch.no_grad():
                    pred_tags = self.crf.decode(resp_emissions, mask=resp_mask)
                result["predictions"] = pred_tags  # list of lists, each only response tokens
        else:
            # Simple softmax classification
            if labels is not None:
                loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
                loss = loss_fn(emissions.view(-1, self.num_labels), labels.view(-1))
                result["loss"] = loss

            result["predictions"] = emissions.argmax(dim=-1)  # (batch, seq_len)

        result["emissions"] = emissions
        return result

    def get_param_groups(self, backbone_lr: float, crf_lr: float, weight_decay: float = 0.01):
        """Return parameter groups with different learning rates."""
        no_decay = {"bias", "LayerNorm.weight", "LayerNorm.bias"}

        backbone_params_decay = []
        backbone_params_no_decay = []
        head_params = []
        crf_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("crf."):
                crf_params.append(param)
            elif name.startswith("classifier."):
                head_params.append(param)
            elif any(nd in name for nd in no_decay):
                backbone_params_no_decay.append(param)
            else:
                backbone_params_decay.append(param)

        param_groups = [
            {"params": backbone_params_decay, "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": backbone_params_no_decay, "lr": backbone_lr, "weight_decay": 0.0},
            {"params": head_params, "lr": crf_lr, "weight_decay": 0.0},
        ]
        if self.use_crf and crf_params:
            param_groups.append({"params": crf_params, "lr": crf_lr, "weight_decay": 0.0})

        return param_groups
