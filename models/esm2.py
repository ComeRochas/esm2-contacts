"""Frozen ESM-2 on a single unpadded sequence. One forward serves both experiments."""

from pathlib import Path

import numpy as np
import torch


def correct_attention(attention):
    """Symmetrize by addition, then apply APC per head on the entire residue square."""
    symmetric = attention + attention.transpose(-2, -1)
    row = symmetric.sum(dim=-1, keepdim=True)
    col = symmetric.sum(dim=-2, keepdim=True)
    total = row.sum(dim=-2, keepdim=True).clamp_min(torch.finfo(symmetric.dtype).tiny)
    # Peak memory is limited by processing one layer at a time.
    return symmetric - row * col / total


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select a GPU runtime or --device cpu.")
    return torch.device(name)


class FrozenESM:
    def __init__(self, path: Path, device):
        from transformers import EsmForMaskedLM, EsmTokenizer

        self.device = torch.device(device)
        self.tokenizer = EsmTokenizer(vocab_file=str(path / "vocab.txt"))
        model, info = EsmForMaskedLM.from_pretrained(
            str(path),
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="eager",
            output_loading_info=True,
        )
        if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
            raise ValueError(f"Incomplete ESM checkpoint: {info}")
        self.model = model.esm.requires_grad_(False).eval().to(self.device)
        self.layers = model.config.num_hidden_layers
        self.heads = model.config.num_attention_heads
        self.dim = self.layers * self.heads

    def _tokens(self, seq):
        tokens = self.tokenizer(seq, return_tensors="pt", add_special_tokens=True)
        if (
            tokens.input_ids.shape[1] != len(seq) + 2
            or (tokens.input_ids == self.tokenizer.unk_token_id).any()
        ):
            raise ValueError("Token/residue misalignment or unknown amino acid")
        return tokens.to(self.device)

    @torch.inference_mode()
    def features(self, seq, i, j):
        """Return [pairs, layers * heads] with layer-major columns, in float32."""
        batch = self._tokens(seq)
        attentions = self.model(**batch, output_attentions=True, return_dict=True).attentions
        if attentions is None or len(attentions) != self.layers:
            raise RuntimeError("Missing attentions. Check Transformers version and eager mode.")
        i = torch.as_tensor(i, device=self.device)
        j = torch.as_tensor(j, device=self.device)
        selected = torch.empty((self.layers, self.heads, i.numel()), device=self.device)
        for layer, a in enumerate(attentions):
            # One protein at a time. Strip CLS and EOS before APC, never before ESM.
            corrected = correct_attention(a[0, :, 1:-1, 1:-1].float())
            selected[layer] = corrected[:, i, j]
        features = selected.reshape(self.dim, -1).T.contiguous().cpu().numpy()
        if not np.isfinite(features).all():
            raise FloatingPointError("Non-finite attention features")
        return features

    @torch.inference_mode()
    def check_reference(self, seq):
        """P0 only. Compare our feature order and APC with HF's shipped contact head."""
        ids = self._tokens(seq)
        reference = self.model.predict_contacts(ids.input_ids, ids.attention_mask)[0]
        i, j = np.indices((len(seq), len(seq))).reshape(2, -1)
        features = self.features(seq, i, j)
        linear = self.model.contact_head.regression
        if linear.weight.abs().max().item() == 0:
            raise RuntimeError("Reference readout is empty")
        ours = linear(torch.from_numpy(features).to(self.device)).sigmoid().reshape_as(reference)
        max_abs = (ours - reference).abs().max().item()
        torch.testing.assert_close(ours, reference, atol=2e-5, rtol=2e-5)
        return max_abs
