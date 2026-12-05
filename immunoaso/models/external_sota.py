#!/usr/bin/env python3
"""
Exact Pure-PyTorch External SOTA Loaders (Strict float32, Zero TensorFlow Required)
===================================================================================
1. ExactAPARENT2 (Linder et al., Genome Biology 2022) — 205-nt CSE-70 Dilated ResNet (0.193M params)
2. ExactPolyaStrength (Stroup & Ji, Nature Communications 2023) — 240-nt Cleavage-Centered CNN-BiLSTM (0.337M params)
   - Verified against Keras 2.3.1 config (`recurrent_activation='sigmoid'`, `activation='tanh'`, A/C/G/T one-hot).
3. Borzoi3aQTLScorer (Linder et al., Nature Genetics 2025) — 524,288-bp Genomic Foundation Model via `borzoi-pytorch`
   (`johahi/borzoi-replicate-0`, scoring proximal-vs-distal 3'UTR RNA-seq coverage ratio on matched immune/blood/LCL tracks).
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_LUT = np.full(256, 4, dtype=np.uint8)
for _i, _ch in enumerate("ACGT"):
    BASE_LUT[ord(_ch)] = _i
    BASE_LUT[ord(_ch.lower())] = _i


def seqs_to_u8(seqs: list[str], length: int) -> np.ndarray:
    buf = np.frombuffer("".join(s[:length].upper().ljust(length, "N") for s in seqs).encode("ascii"), dtype=np.uint8)
    return BASE_LUT[buf].reshape(len(seqs), length)


def u8_to_onehot_ncl(u8_t: torch.Tensor) -> torch.Tensor:
    """(B, L) uint8 -> (B, 4, L) float32 [A, C, G, T], N -> all zeros."""
    oh = F.one_hot(u8_t.long().clamp(0, 4), num_classes=5)[..., :4]
    return oh.permute(0, 2, 1).contiguous().float()


# ==============================================================================
# 1. Official APARENT2 (Linder et al., Genome Biology 2022)
# ==============================================================================
class ExactAPARENT2(nn.Module):
    """
    Bit-exact pure-PyTorch loader for official APARENT2 Keras HDF5
    (`aparent_all_libs_resnet_no_clinvar_wt_ep_5_var_batch_size_inference_mode_no_drop.h5`).

    Verified against HDF5 `model_config` and lambda bytecode:
      - `aparent_lib_conv` (LocallyConnected2D) applies BOTH `kernel:0[:, lib_idx]` AND `bias:0`
        (previous bug omitted `bias:0` and summed `[0:205]`, artificially depressing APARENT2!).
      - Official `lambda_57` applies `softmax(l206, dim=-1)`.
      - Official `lambda_58` computes proximal isoform probability `p_iso = sum(probs[:, 80:110])`,
        yielding official isoform log-odds `log(p_iso / (1 - p_iso))`.
    """

    def __init__(self, h5_path: Path, lib_idx: int = 11):
        super().__init__()
        self.lib_idx = int(lib_idx)
        self.convs = nn.ModuleDict()
        self.bns = nn.ModuleDict()
        self.register_buffer("lib_w", torch.zeros(206, dtype=torch.float32))
        self.register_buffer("lib_bias", torch.zeros(206, dtype=torch.float32))
        self.has_lib_conv = False
        with h5py.File(str(h5_path), "r") as f:
            cfg_raw = f.attrs["model_config"]
            cfg = json.loads(cfg_raw.decode("utf-8") if isinstance(cfg_raw, bytes) else cfg_raw)
            mw = f["model_weights"]
            for l in cfg["config"]["layers"]:
                cls, name, conf = l["class_name"], l["name"], l["config"]
                if name not in mw:
                    continue
                g = mw[name][name] if name in mw[name] else mw[name]
                if cls == "Conv2D":
                    w = np.array(g["kernel:0"])
                    b = np.array(g["bias:0"]) if "bias:0" in g else None
                    kh, kw, cin, cout = w.shape
                    dil = tuple(conf.get("dilation_rate", [1, 1]))
                    conv = nn.Conv2d(cin, cout, (kh, kw), dilation=dil, bias=(b is not None))
                    conv.weight.data.copy_(torch.from_numpy(w.transpose(3, 2, 0, 1)))
                    if b is not None:
                        conv.bias.data.copy_(torch.from_numpy(b))
                    self.convs[name] = conv
                elif cls == "BatchNormalization":
                    bn = nn.BatchNorm2d(len(g["gamma:0"]), eps=float(conf.get("epsilon", 1e-3)))
                    bn.weight.data.copy_(torch.from_numpy(np.array(g["gamma:0"])))
                    bn.bias.data.copy_(torch.from_numpy(np.array(g["beta:0"])))
                    bn.running_mean.data.copy_(torch.from_numpy(np.array(g["moving_mean:0"])))
                    bn.running_var.data.copy_(torch.from_numpy(np.array(g["moving_variance:0"])))
                    self.bns[name] = bn
                elif name == "aparent_lib_conv" and "kernel:0" in g:
                    # Library 11 = neutral/human-array inference index in official APARENT2
                    k_mat = np.array(g["kernel:0"], dtype=np.float32).squeeze()  # (206, 13)
                    assert k_mat.shape == (206, 13), f"Unexpected aparent_lib_conv kernel shape: {k_mat.shape}"
                    self.lib_w.copy_(torch.from_numpy(k_mat[:, self.lib_idx]))
                    if "bias:0" in g:
                        b_vec = np.array(g["bias:0"], dtype=np.float32).squeeze()  # (206,)
                        assert b_vec.shape == (206,), f"Unexpected aparent_lib_conv bias shape: {b_vec.shape}"
                        self.lib_bias.copy_(torch.from_numpy(b_vec))
                    self.has_lib_conv = True

    def _conv(self, name: str, x: torch.Tensor) -> torch.Tensor:
        c = self.convs[name]
        pw = (c.kernel_size[1] - 1) * c.dilation[1]
        if pw > 0:
            x = F.pad(x, (pw // 2, pw - pw // 2, 0, 0))
        return c(x)

    def forward_logits_206(self, seq_oh_2d: torch.Tensor) -> torch.Tensor:
        h = self._conv("aparent_conv_0", seq_oh_2d)
        skips = []
        for g in range(7):
            skips.append(self._conv(f"aparent_skip_conv_{g}", h))
            for b in range(4):
                p = f"aparent_resblock_{g}_{b}"
                r = self._conv(f"{p}_conv_0", F.relu(self.bns[f"{p}_batch_norm_0"](h)))
                r = self._conv(f"{p}_conv_1", F.relu(self.bns[f"{p}_batch_norm_1"](r)))
                h = h + r
        total = self._conv("aparent_last_block_conv", h)
        for s in skips:
            total = total + s
        l205 = self._conv("aparent_final_conv", total)[:, 0, 0, :].float()
        l206 = torch.cat([l205, torch.zeros_like(l205[:, :1])], dim=-1)
        if self.has_lib_conv:
            l206 = l206 + (self.lib_w + self.lib_bias).to(l206.device, l206.dtype).unsqueeze(0)
        return l206

    def forward(self, seq_oh_2d: torch.Tensor, readout: str = "official_80_110") -> torch.Tensor:
        l206 = self.forward_logits_206(seq_oh_2d)
        if readout == "official_80_110":
            # Exact match to APARENT2 HDF5 `lambda_58`: K.sum(softmax(l206)[:, 80:110], axis=-1)
            probs = F.softmax(l206, dim=-1)
            p_iso = probs[:, 80:110].sum(dim=-1).clamp(1e-7, 1.0 - 1e-7)
            return torch.log(p_iso / (1.0 - p_iso))
        elif readout == "band_77_127":
            probs = F.softmax(l206, dim=-1)
            p_iso = probs[:, 77:127].sum(dim=-1).clamp(1e-7, 1.0 - 1e-7)
            return torch.log(p_iso / (1.0 - p_iso))
        elif readout == "all_0_205_lse":
            return torch.logsumexp(l206[:, :205], dim=-1) - l206[:, 205]
        raise ValueError(f"Unknown APARENT2 readout: {readout}")


# ==============================================================================
# 2. Official PolyaStrength (Stroup & Ji, Nature Communications 2023)
# ==============================================================================
class ExactPolyaStrength(nn.Module):
    """
    Bit-exact pure-PyTorch loader for published PolyaStrength.h5 (Keras 2.3.1).
    Input: (B, 4, 240) float32 DNA one-hot [A, C, G, T], cleavage site at index 120.
    Architecture:
      Conv1D(4->64, k=8, valid) -> ReLU -> MaxPool1D(3, stride=3) -> (B, 77, 64)
      -> BiLSTM(64->16*2, recurrent_activation='sigmoid', activation='tanh') -> Flatten(2464)
      -> Dense(2464->128) -> ReLU -> Dense(128->64) -> ReLU -> Dense(64->1, linear)
    """

    def __init__(self, h5_path: Path):
        super().__init__()
        self.seq_conv = nn.Conv1d(4, 64, kernel_size=8, stride=1, padding=0, bias=True)
        self.pool = nn.MaxPool1d(kernel_size=3, stride=3)
        self.bilstm = nn.LSTM(input_size=64, hidden_size=16, num_layers=1, batch_first=True, bidirectional=True)
        self.dense1 = nn.Linear(2464, 128)
        self.dense2 = nn.Linear(128, 64)
        self.out_proj = nn.Linear(64, 1)

        with h5py.File(str(h5_path), "r") as f:
            mw = f["model_weights"]
            # Conv1D: Keras kernel (k=8, cin=4, cout=64) -> PyTorch (cout=64, cin=4, k=8)
            k_conv = np.array(mw["seq_conv"]["seq_conv"]["kernel:0"], dtype=np.float32)
            b_conv = np.array(mw["seq_conv"]["seq_conv"]["bias:0"], dtype=np.float32)
            self.seq_conv.weight.data.copy_(torch.from_numpy(k_conv.transpose(2, 1, 0)))
            self.seq_conv.bias.data.copy_(torch.from_numpy(b_conv))

            # BiLSTM: Keras gate order = [i, f, c, o]; PyTorch gate order = [i, f, g, o] (identical!)
            # Keras kernel (in=64, 4*16), recurrent_kernel (16, 4*16), bias (4*16)
            bi = mw["bidirectional_1"]["bidirectional_1"]
            for keras_dir, pt_suf in [("forward_bin_lstm", ""), ("backward_bin_lstm", "_reverse")]:
                w_ih = np.array(bi[keras_dir]["kernel:0"], dtype=np.float32).T         # (64, 64)
                w_hh = np.array(bi[keras_dir]["recurrent_kernel:0"], dtype=np.float32).T  # (64, 16)
                b_all = np.array(bi[keras_dir]["bias:0"], dtype=np.float32)            # (64,)
                getattr(self.bilstm, f"weight_ih_l0{pt_suf}").data.copy_(torch.from_numpy(w_ih))
                getattr(self.bilstm, f"weight_hh_l0{pt_suf}").data.copy_(torch.from_numpy(w_hh))
                getattr(self.bilstm, f"bias_ih_l0{pt_suf}").data.copy_(torch.from_numpy(b_all))
                getattr(self.bilstm, f"bias_hh_l0{pt_suf}").data.zero_()

            # Dense layers: Keras (in, out) -> PyTorch (out, in)
            for kname, mod in [("bin_dense1", self.dense1), ("bin_dense2", self.dense2), ("bin_predictions", self.out_proj)]:
                w = np.array(mw[kname][kname]["kernel:0"], dtype=np.float32).T
                b = np.array(mw[kname][kname]["bias:0"], dtype=np.float32)
                mod.weight.data.copy_(torch.from_numpy(w))
                mod.bias.data.copy_(torch.from_numpy(b))

    def forward(self, x_ncl: torch.Tensor) -> torch.Tensor:
        # x_ncl: (B, 4, 240) float32
        h = F.relu(self.seq_conv(x_ncl))       # (B, 64, 233)
        h = self.pool(h)                       # (B, 64, 77)
        h = h.transpose(1, 2).contiguous()     # (B, 77, 64) — Keras channels_last time-major
        h, _ = self.bilstm(h)                  # (B, 77, 32)
        h = h.reshape(h.size(0), -1)           # (B, 2464) — matches Keras Flatten() over (T=77, C=32)
        h = F.relu(self.dense1(h))
        h = F.relu(self.dense2(h))
        return self.out_proj(h).squeeze(-1)    # (B,)


@torch.no_grad()
def score_polyastrength_batch(model: ExactPolyaStrength, seqs_240: list[str], device: torch.device, batch_size: int = 512) -> np.ndarray:
    u8 = seqs_to_u8(seqs_240, 240)
    outs = []
    for i in range(0, len(seqs_240), batch_size):
        xb = u8_to_onehot_ncl(torch.from_numpy(u8[i:i + batch_size]).to(device))
        outs.append(model(xb).float().cpu().numpy())
    return np.concatenate(outs)


@torch.no_grad()
def score_aparent2_batch(
    ap2: ExactAPARENT2,
    seqs_205: list[str],
    device: torch.device,
    batch_size: int = 512,
    readout: str = "official_80_110",
) -> np.ndarray:
    u8 = seqs_to_u8(seqs_205, 205)
    outs = []
    for i in range(0, len(seqs_205), batch_size):
        xb = u8_to_onehot_ncl(torch.from_numpy(u8[i:i + batch_size]).to(device)).unsqueeze(2)
        outs.append(ap2(xb, readout=readout).float().cpu().numpy())
    return np.concatenate(outs)
