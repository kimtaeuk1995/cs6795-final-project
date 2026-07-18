"""Runs experiments E1-E4 and writes figures/ and results.txt.
Seed is fixed (6795); all reported numbers reproduce exactly."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import AdjustmentModel, SelectiveAccessibilityModel, anchoring_index

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})

rng = np.random.default_rng(6795)
out = []


def log(s):
    print(s)
    out.append(s)


# ---------------------------------------------------------------- E1
MU, SIG = 30.0, 12.0
A_LO, A_HI = 10.0, 65.0
T_K_MEDIANS = (25.0, 45.0)

model = AdjustmentModel()

est_lo = model.simulate(A_LO, MU, SIG, rng=rng)
est_hi = model.simulate(A_HI, MU, SIG, rng=rng)
med_lo, med_hi = np.median(est_lo), np.median(est_hi)
ai_e1 = anchoring_index(est_hi, est_lo, A_HI, A_LO)

log("E1  Calibration against Tversky & Kahneman (1974), UN question")
log(f"    anchors 10/65 -> model medians {med_lo:.1f} / {med_hi:.1f} "
    f"(target 25 / 45)")
log(f"    model anchoring index = {ai_e1:.2f} (T&K implied 0.36)")

# Figure 1: adjustment trajectories, full capacity vs time pressure
fig, ax = plt.subplots(figsize=(5.6, 3.2))
for pressure, color, label in [(False, "#1a4d7a", "full capacity (k = 10)"),
                               (True, "#b3452c", "time pressure (k = 3)")]:
    for i in range(14):
        _, path = model.estimate(A_HI, MU, SIG, pressure=pressure,
                                 rng=np.random.default_rng(100 + i),
                                 return_path=True)
        ax.plot(range(len(path)), path, color=color, alpha=0.35, lw=1)
    ax.plot([], [], color=color, lw=2, label=label)
ax.axhline(MU, color="gray", ls=":", lw=1)
ax.text(9.6, MU + 0.6, "prior belief", color="gray", fontsize=8, ha="right")
ax.axhspan(MU - 0.4 * SIG, MU + 0.4 * SIG, color="gray", alpha=0.08)
ax.set_xlabel("System 2 adjustment iteration")
ax.set_ylabel("Estimate (%)")
ax.set_title("Adjustment trajectories from a high anchor (A = 65)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("figures/fig1_trajectories.png")
plt.close(fig)

# Figure 2: estimate vs anchor, model curve + empirical calibration points
anchors = np.linspace(0, 90, 19)
med_by_anchor = [np.median(model.simulate(a, MU, SIG, n_agents=2000, rng=rng))
                 for a in anchors]
fig, ax = plt.subplots(figsize=(5.6, 3.2))
ax.plot(anchors, med_by_anchor, color="#1a4d7a", lw=2, label="model median")
ax.plot([A_LO, A_HI], T_K_MEDIANS, "o", color="#b3452c", ms=7,
        label="Tversky & Kahneman (1974)")
ax.plot(anchors, anchors, ls=":", color="gray", lw=1, label="estimate = anchor")
ax.axhline(MU, ls="--", color="gray", lw=1)
ax.set_xlabel("Anchor value")
ax.set_ylabel("Median estimate (%)")
ax.set_title("Calibration: median estimate as a function of anchor")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("figures/fig2_calibration.png")
plt.close(fig)

# ---------------------------------------------------------------- E2
log("")
log("E2  Anchoring index across anchor distances (full capacity)")
dists = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0])  # in prior SDs
ais = []
for d in dists:
    a_hi, a_lo = MU + d * SIG, MU - d * SIG
    ai = anchoring_index(model.simulate(a_hi, MU, SIG, n_agents=2000, rng=rng),
                         model.simulate(a_lo, MU, SIG, n_agents=2000, rng=rng),
                         a_hi, a_lo)
    ais.append(ai)
    log(f"    anchor distance {d:.1f} SD -> AI = {ai:.2f}")
log(f"    mean AI = {np.mean(ais):.2f}  (Jacowitz & Kahneman 1995: 0.49)")

# ---------------------------------------------------------------- E3
log("")
log("E3  Anchor magnitude x processing capacity grid")
ks = [2, 3, 4, 6, 8, 10]
grid = np.zeros((len(ks), len(dists)))
for i, k in enumerate(ks):
    m = AdjustmentModel(k_full=k, k_pressure=k)
    for j, d in enumerate(dists):
        a_hi, a_lo = MU + d * SIG, MU - d * SIG
        grid[i, j] = anchoring_index(
            m.simulate(a_hi, MU, SIG, n_agents=1500, rng=rng),
            m.simulate(a_lo, MU, SIG, n_agents=1500, rng=rng),
            a_hi, a_lo)

fig, ax = plt.subplots(figsize=(5.8, 3.4))
im = ax.imshow(grid, aspect="auto", origin="lower", cmap="RdYlBu_r",
               vmin=0, vmax=1)
ax.set_xticks(range(len(dists)))
ax.set_xticklabels([f"{d:g}" for d in dists])
ax.set_yticks(range(len(ks)))
ax.set_yticklabels(ks)
ax.set_xlabel("Anchor distance from prior (prior SDs)")
ax.set_ylabel("Iteration budget k (capacity)")
ax.set_title("Anchoring index across anchor magnitude and capacity")
for i in range(len(ks)):
    for j in range(len(dists)):
        ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                fontsize=6.5,
                color="white" if grid[i, j] > 0.65 or grid[i, j] < 0.2 else "black")
fig.colorbar(im, ax=ax, label="anchoring index")
fig.tight_layout()
fig.savefig("figures/fig3_grid.png")
plt.close(fig)

log(f"    near anchor (1 SD): AI k=10 -> {grid[-1,1]:.2f}, k=2 -> {grid[0,1]:.2f} "
    f"(delta {grid[0,1]-grid[-1,1]:+.2f})")
log(f"    far  anchor (4 SD): AI k=10 -> {grid[-1,6]:.2f}, k=2 -> {grid[0,6]:.2f} "
    f"(delta {grid[0,6]-grid[-1,6]:+.2f})")

# ---------------------------------------------------------------- E4
log("")
log("E4  Adjustment vs selective accessibility under time pressure")
sa = SelectiveAccessibilityModel(access_bias=0.45, noise=0.15)
a_hi, a_lo = MU + 2 * SIG, MU - 2 * SIG
res = {}
for name, m in [("adjustment", model), ("selective accessibility", sa)]:
    ai_full = anchoring_index(
        m.simulate(a_hi, MU, SIG, pressure=False, n_agents=3000, rng=rng),
        m.simulate(a_lo, MU, SIG, pressure=False, n_agents=3000, rng=rng),
        a_hi, a_lo)
    ai_press = anchoring_index(
        m.simulate(a_hi, MU, SIG, pressure=True, n_agents=3000, rng=rng),
        m.simulate(a_lo, MU, SIG, pressure=True, n_agents=3000, rng=rng),
        a_hi, a_lo)
    res[name] = (ai_full, ai_press)
    log(f"    {name:24s} AI full = {ai_full:.2f}, AI pressure = {ai_press:.2f}")

fig, ax = plt.subplots(figsize=(5.2, 3.2))
x = np.arange(2)
w = 0.32
ax.bar(x - w / 2, [res["adjustment"][0], res["selective accessibility"][0]],
       w, color="#1a4d7a", label="full capacity")
ax.bar(x + w / 2, [res["adjustment"][1], res["selective accessibility"][1]],
       w, color="#b3452c", label="time pressure")
ax.set_xticks(x)
ax.set_xticklabels(["Adjustment model", "Selective-accessibility model"])
ax.set_ylabel("Anchoring index")
ax.set_title("Capacity manipulation dissociates the two accounts")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("figures/fig4_model_comparison.png")
plt.close(fig)

with open("results.txt", "w") as f:
    f.write("\n".join(out) + "\n")
print("\nAll figures written to ./figures, summary in results.txt")
