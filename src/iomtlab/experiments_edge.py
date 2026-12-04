"""Lab 5 tools: compressed models as rows of the Lab 4 log (iomtlab.experiments_nn).

Lab 4 writes a row with run(...), which trains a model. A compressed model is not trained by run:
it is made from a trained one (rounded, distilled, given early exits). One function writes its row,
with the same columns, so the two labs share one log:

    add_row(name, model, technique, kib=None, macs=None, ram_kib=None)

The technique of each row is kept in TECHNIQUE (rows written by run are "none"); table(),
show_log() and plot_pareto() show it as a column.

    distill(teacher, model, T, alpha, ...)  step 4 of run (experiments_nn.fit) with a teacher:
                                            the same batches, rotations and standardisation, and
                                            kd_loss in place of the cross-entropy
    EarlyExit(model, tau), train_exits()    two extra exits on the model of Lab 4: a window leaves at the
                                            first exit whose highest score is >= tau
    exit_macs(), exit_shares()              MACs to each exit; share of the windows leaving at each one
    pareto_front(), plot_pareto()           the rows no other row beats on both F1 and cost
    break_even_rate(macs)                   the channel rate at which sending the window costs as
                                            much energy as computing it
    NODE_SOURCES                            where each constant of the node comes from
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from iomtlab import experiments_nn as en
from iomtlab.config import ENERGY, LABEL_NAMES
from iomtlab.models import layer_profile, count_parameters
from iomtlab.models.memory import peak_activation_bytes
from iomtlab.train import set_seed, make_loader, inverse_freq_weights
from iomtlab.edge.compress import kd_loss

try:
    from IPython.display import display
except ImportError:                      # outside a notebook: print instead
    display = print

__all__ = ["TECHNIQUE", "add_row", "table", "show_log", "distill", "EarlyExit", "train_exits", "exit_macs", "exit_shares",
           "pareto_front", "plot_pareto", "break_even_rate", "NODE_SOURCES"]

#: name of a row -> technique; rows written by run(...) are "none".
TECHNIQUE = {}
#: colour of each technique in plot_pareto.
COLOURS = {"none": "tab:blue", "quantisation": "tab:green", "distillation": "tab:purple", "early exit": "tab:brown",
           "forest": "tab:olive"}

#: Where each constant of the node of the four tests comes from (edge.compress.NODE, projects/_template/node.py).
#: «assumption» means a value declared by the course, with no datasheet behind it.
NODE_SOURCES = {
    "flash_B": "250 KiB: class 2 of RFC 7228 (Bormann et al., 2014), Table 1: about 250 KiB of code",
    "ram_B": "50 KiB: class 2 of RFC 7228, Table 1: about 50 KiB of data",
    "macs_per_s": "40 M MAC/s: assumption of the course, not a datasheet",
    "e_mac_J": "0.6 nJ per MAC: kappa f^2 gamma with Table II of Li et al. (2025), QPART, arXiv:2506.23934",
    "e_bit_J": "240 nJ per bit: 60 mW of radio over 250 kbit/s; the rate is IEEE 802.15.4 at 2.4 GHz, the 60 mW an assumption",
    "rate_bps": "250 kbit/s: IEEE 802.15.4, O-QPSK PHY at 2.4 GHz",
    "usable_fraction": "0.60: assumption of the course (share of the channel really usable)",
    "sensor_W": "0.5 mW for 0.5 s per decision: assumption of the course",
    "battery_J": "10.8 kJ: assumption of the course (it equals 1000 mAh at 3 V)",
    "deadline_s": "100 ms: requirement of the use case, declared",
    "decisions_per_s": "2 per second: one 1 s window every 0.5 s (step 25 samples at 50 Hz)",
}


def _rows(rows):
    return en.D["train"] if rows == "train" else en.D["val"]


def add_row(name, model, technique, scaling="standard", kib=None, macs=None, ram_kib=None, parameters=None,
            source="standard + rotate"):
    """Score a model that is already made and write its row in the log of Lab 4.

    model     an nn.Module that takes the input of run (scaling "full scale" or "standard") and returns logits.
    technique a word for the colour and the guide: "quantisation", "distillation", "early exit", ...
    kib, macs, ram_kib, parameters  the cost, when it is not the cost of float32 weights: for example
              int8 weights (1 byte each) or the mean MACs of an early exit. By default they are counted on
              the model as run does: 4 bytes per parameter, layer_profile, peak_activation_bytes.
    source    the «input» column: by default the input of the model of Lab 4 that Lab 5 compresses.
    Returns the row.
    """
    if scaling not in en.D.get("inputs", {}):
        raise ValueError("call experiments_nn.setup(...) first; scaling is 'full scale' or 'standard'")
    if name in en.log.index:
        print(f"note: «{name}» was already in the log; its row is replaced")
    a = {"scaling": scaling}
    t0 = time.perf_counter()
    f1_train = en.macro_f1(model, en.D["train"], a).mean()
    per_class = en.macro_f1(model, en.D["val"], a)
    params = count_parameters(model) if parameters is None else parameters
    kib = params * 4 / 1024 if kib is None else kib
    macs = layer_profile(model).macs if macs is None else macs
    ram_kib = peak_activation_bytes(model) / 1024 if ram_kib is None else ram_kib
    family = type(model).__name__
    en.log.loc[name] = [family, source, f1_train, per_class.mean(), f1_train - per_class.mean(),
                        LABEL_NAMES[int(per_class.argmin())], kib, params, macs, ram_kib, np.nan, np.nan, np.nan,
                        time.perf_counter() - t0]
    TECHNIQUE[name] = technique
    print(f"{name} [{technique}]: macro-F1 training {f1_train:.3f} · validation {per_class.mean():.3f} · "
          f"{kib:.1f} KiB · " + f"{macs:,.0f}".replace(",", " ") + " MACs")
    return en.log.loc[name]


def table():
    """The log of Lab 4 with the column «technique» («none» for the rows written by run)."""
    tech = [TECHNIQUE.get(n, "forest" if m in ("forest", "tree") else "none")
            for n, m in zip(en.log.index, en.log["model"])]
    return en.log.assign(technique=tech)


def show_log(technique=None, columns=("technique", "model", "input", "F1 training", "F1 validation", "gap",
                                      "KiB", "MACs", "RAM KiB")):
    """The log with «technique» and «fits the node», best validation macro-F1 first."""
    t = table()
    if technique is not None:
        t = t[t["technique"].isin([technique] if isinstance(technique, str) else technique)]
    t = t.assign(**{"fits the node": t.apply(en.fits, axis=1) if len(t) else []})
    display(t[list(columns) + ["fits the node"]].sort_values("F1 validation", ascending=False).round(3))


# ══════════════════════════════════════════════════════════ distillation
def distill(teacher, model, T=4.0, alpha=0.5, epochs=15, lr=1e-3, batch=64, seed=0, augment=("rotate",),
            **parameters):
    """A student trained with a teacher: experiments_nn.fit with three lines changed (marked «new»).

    teacher  a trained network on standardised input (the row «cnn, standard + rotate»)
    model    the class of the student, built with **parameters after set_seed(seed), as build() does
    T, alpha the temperature and the weight of the teacher's term in kd_loss (alpha = 0: labels only,
             which gives exactly run(..., scaling="standard", augment=augment))
    Returns the trained student, in eval mode.
    """
    rows = en.D["train"]
    set_seed(seed)                                                       # 3 build: the seed, then the class
    student = model(**parameters)
    loader = make_loader(en.D["inputs"]["full scale"][rows], en.D["y"][rows], batch=batch, seed=seed)
    w = inverse_freq_weights(en.D["y"][rows])                            # the class weights of run
    opt = torch.optim.Adam(student.parameters(), lr=lr)                  # only the student's weights
    teacher.eval()                                                       # new: the teacher only answers
    for epoch in range(epochs):
        student.train()
        for xb, yb in loader:
            xb = en.augment_batch(xb, augment)                           # turn at full scale ...
            xb = (xb - en.D["mean"]) / en.D["std"]                       # ... then standardise
            with torch.no_grad():                                        # new: no gradient through the teacher
                z_teacher = teacher(xb)
            opt.zero_grad()
            loss = kd_loss(student(xb), z_teacher, yb, T=T, alpha=alpha, weight=w)   # new: in place of the CE
            loss.backward()
            opt.step()
    return student.eval()


# ══════════════════════════════════════════════════════════ early exit
class EarlyExit(nn.Module):
    """A trained MyCNN with two extra exits: after block 1 and after block 2 of model.features.

    Each exit is a head: mean over time (AdaptiveAvgPool1d) → Linear(channels → 5). The backbone is
    frozen: only the heads are trained (train_exits), so the last exit is the model of Lab 4 as it is.
    A window leaves at the first exit whose highest score is at least tau; otherwise it goes on to the
    next block. On a node the later blocks run only for the windows that go on; here every block runs
    on every window and forward keeps, window by window, the scores of the exit that decided.
    """

    def __init__(self, backbone, tau=0.7, classes=5):
        super().__init__()
        f = backbone.features
        self.backbone, self.tau = backbone, tau
        self.blocks = nn.ModuleList([f[0:3], f[3:6], f[6:9]])          # conv → ReLU → max-pool, three times
        self.heads = nn.ModuleList([nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                                  nn.Linear(f[i].out_channels, classes)) for i in (0, 3)])

    def exits(self, x):
        """The logits of the three exits: [exit 1, exit 2, the final output of the backbone]."""
        h1 = self.blocks[0](x)
        h2 = self.blocks[1](h1)
        return [self.heads[0](h1), self.heads[1](h2), self.backbone.classifier(self.blocks[2](h2))]

    def which_exit(self, x):
        """0, 1 or 2 for every window: the first exit whose highest score is >= tau (2 if none)."""
        z = self.exits(x)
        out = torch.full((x.shape[0],), 2, dtype=torch.long)
        for k in (1, 0):                                              # the earliest sure exit wins
            out[torch.softmax(z[k], 1).max(1).values >= self.tau] = k
        return out, z

    def forward(self, x):
        k, z = self.which_exit(x)
        scores = torch.stack([torch.softmax(zk, 1) for zk in z])      # (3, B, 5)
        return torch.log(scores[k, torch.arange(x.shape[0])].clamp_min(1e-12))


def train_exits(model, epochs=30, lr=1e-2, batch=64, seed=0, augment=("rotate",)):
    """Train the two heads of an EarlyExit with the recipe of run; the backbone does not change.

    The loop of experiments_nn.fit: the same loader, rotations, standardisation and class weights;
    the loss is the sum of the cross-entropies of exit 1 and exit 2. The heads have 250 weights:
    with the step of run (lr 1e-3, 15 epochs) they stay under-trained and give low scores, so few
    windows leave early; lr 1e-2 for 30 epochs trains them. Returns model, in eval mode.
    """
    rows = en.D["train"]
    set_seed(seed)
    for p in model.backbone.parameters():                            # frozen: no gradient, no step
        p.requires_grad_(False)
    model.heads.apply(lambda m: m.reset_parameters() if isinstance(m, nn.Linear) else None)
    loader = make_loader(en.D["inputs"]["full scale"][rows], en.D["y"][rows], batch=batch, seed=seed)
    loss_fn = nn.CrossEntropyLoss(weight=inverse_freq_weights(en.D["y"][rows]))
    opt = torch.optim.Adam(model.heads.parameters(), lr=lr)          # only the heads learn
    model.backbone.eval()
    for epoch in range(epochs):
        model.heads.train()
        for xb, yb in loader:
            xb = en.augment_batch(xb, augment)
            xb = (xb - en.D["mean"]) / en.D["std"]
            z1, z2, _ = model.exits(xb)
            opt.zero_grad()
            loss = loss_fn(z1, yb) + loss_fn(z2, yb)
            loss.backward()
            opt.step()
    return model.eval()


def exit_macs(model):
    """MACs to reach each exit: [exit 1, exit 2, final], each including the heads computed before it."""
    p = layer_profile(model.backbone).layers
    heads = [h[2].in_features * h[2].out_features for h in model.heads]   # the Linear of each head
    b1 = sum(l.macs for l in p[:3])                                       # block 1
    b2 = sum(l.macs for l in p[3:6])                                      # block 2
    total = sum(l.macs for l in p) + sum(heads)
    return [b1 + heads[0], b1 + heads[0] + b2 + heads[1], total]


@torch.no_grad()
def exit_shares(model, rows="val", scaling="standard"):
    """Share of the windows of rows that leave at each exit, overall and per phase; and the mean MACs."""
    model.eval()
    k, _ = model.which_exit(en.D["inputs"][scaling][_rows(rows)])
    k, y = k.numpy(), en.D["y"][_rows(rows)]
    share = np.bincount(k, minlength=3) / len(k)
    per_phase = {LABEL_NAMES[c]: np.bincount(k[y == c], minlength=3) / max((y == c).sum(), 1)
                 for c in range(len(LABEL_NAMES))}
    per_phase = pd.DataFrame(per_phase, index=["exit 1", "exit 2", "final"]).T
    mean_macs = float(share @ np.array(exit_macs(model)))
    return {"share": share, "per phase": per_phase, "mean MACs": mean_macs}


# ══════════════════════════════════════════════════════════ Pareto
def pareto_front(t=None, x="KiB", y="F1 validation"):
    """Names of the rows that no other row dominates: none has x <= and y >=, with at least one strict.

    Returned from the cheapest to the most expensive: along the front, every step to the
    right buys some y.
    """
    t = table() if t is None else t
    v = t[[x, y]].astype(float)
    front = []
    for n, (cx, cy) in v.iterrows():
        dominated = ((v[x] <= cx) & (v[y] >= cy) & ((v[x] < cx) | (v[y] > cy))).any()
        if not dominated:
            front.append(n)
    return list(v.loc[front].sort_values(x).index)


def plot_pareto(x="KiB", limit=None, label="front", ax=None):
    """Validation macro-F1 against x ("KiB" or "MACs", log scale), coloured by technique, with the front and the limit.

    limit: the node limit on x, a vertical dashed line; by default LIMITS of Lab 4.
    label: "front" names only the rows on the front, "all" every row, None none.
    """
    from matplotlib.ticker import FuncFormatter
    t = table()
    t = t[t[x].notna()]
    limit = limit or en.LIMITS[x]
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))
    for tech, rows in t.groupby("technique"):
        ax.scatter(rows[x].astype(float), rows["F1 validation"].astype(float), s=36, zorder=3,
                   color=COLOURS.get(tech, "tab:gray"), label=tech)
    front = pareto_front(t, x=x)
    fx, fy = t.loc[front, x].astype(float).values, t.loc[front, "F1 validation"].astype(float).values
    right = max(float(t[x].max()), limit) * 1.15
    ax.step(np.r_[fx, right], np.r_[fy, fy[-1]], where="post", color="black", lw=1.2, zorder=2, label="Pareto front")
    names = {"front": front, "all": list(t.index)}.get(label, [])
    for k, n in enumerate(names):
        r = t.loc[n]                                         # above and below in turn: close dots do not overlap
        ax.annotate(n, (float(r[x]), float(r["F1 validation"])), fontsize=8, xytext=(4, 6 if k % 2 else -12),
                    textcoords="offset points")
    unit = "KiB" if x == "KiB" else "MACs"
    ax.axvline(limit, color="tab:red", ls="--", label=f"node limit: {limit:,.0f} {unit}".replace(",", " "))
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    if x == "KiB":
        ax.set_xticks([2, 4, 8, 16, 32, 64])
    ax.set_xlim(right=right)
    ax.set(xlabel=f"{'memory of the model, KiB' if x == 'KiB' else 'MACs per window'} (log scale)",
           ylabel="macro-F1, validation people",
           title=f"every dot is one row of the log; the black steps are the Pareto front in {unit}")
    ax.grid(alpha=0.4, which="both")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return ax


# ══════════════════════════════════════════════════════════ break-even
def break_even_rate(macs, window_bits=6 * 50 * 16, radio_W=60e-3, e_mac_J=ENERGY["e_mac_J"]):
    """r* = pi Z / E_local (block 0.4 «Continuum», «Break-even channel capacity», after Li et al. 2025).

    pi = radio_W, the transmit power; Z = window_bits, the bits of the raw window
    (6 channels x 50 samples x 16 bits); E_local = macs x e_mac_J, the energy of one
    inference on the node. Below r*, computing on the node costs less energy than
    sending the window. Returns r* in bit/s.
    """
    return radio_W * window_bits / (macs * e_mac_J)
