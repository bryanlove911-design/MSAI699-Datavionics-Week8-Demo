import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
BLUE, ORANGE, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#9aa5b1", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
import os
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
R6 = json.load(open(f"{P}/week6/week6_report.json")); RT = json.load(open(f"{P}/week7/retrieval_report.json"))

def box(ax, x, y, w, h, text, fc, ec, tc=INK, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", wrap=True)

def arrow(ax, p, q, color=INK2, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, color=color, lw=1.1, connectionstyle=f"arc3,rad={rad}"))

# ---------------- Figure 1: evolutionary framework cycle
stages = [("What-if / Why", "H"), ("Organizational\nGoals", "H"), ("Hyper-\nPersonalization", "A"), ("Customized\nSolutions", "A"),
          ("Evaluation,\nPrediction &\nImprovement", "A"), ("Evolved\nWhat-if / Why", "H"), ("Evolved\nGoals", "H"), ("Evolved Hyper-\nPersonalization", "A")]
fig, ax = plt.subplots(figsize=(6.5, 3.5)); ax.set_xlim(-3.6, 3.6); ax.set_ylim(-2.0, 1.75); ax.axis("off"); ax.set_aspect("equal")
n = len(stages); pts = []
for i, (s, who) in enumerate(stages):
    ang = np.pi/2 - i * 2*np.pi/n
    x, y = 2.55*np.cos(ang), 1.32*np.sin(ang); pts.append((x, y))
    if who == "H": box(ax, x, y, 1.35, 0.52, s, "#fff3ec", ORANGE, fs=7.6)
    else: box(ax, x, y, 1.35, 0.52, s, "#e9f2fc", BLUE, fs=7.6)
for i in range(n):
    (x1, y1), (x2, y2) = pts[i], pts[(i+1) % n]
    v = np.array([x2-x1, y2-y1]); u = v/np.linalg.norm(v)
    arrow(ax, (x1+u[0]*0.62, y1+u[1]*0.3), (x2-u[0]*0.62, y2-u[1]*0.3), rad=-0.15)
ax.text(0, 0.18, "Continuous loop", ha="center", fontsize=9, color=INK, fontweight="bold")
ax.text(0, -0.15, "Humans set purpose and goals;\nAI makes hyper-personalization possible", ha="center", va="center", fontsize=7.8, color=INK2)
ax.add_patch(FancyBboxPatch((-3.5, -1.98), 0.18, 0.13, boxstyle="round,pad=0.01", fc="#fff3ec", ec=ORANGE)); ax.text(-3.25, -1.915, "Human-led stage", va="center", fontsize=7.5, color=INK2)
ax.add_patch(FancyBboxPatch((-1.6, -1.98), 0.18, 0.13, boxstyle="round,pad=0.01", fc="#e9f2fc", ec=BLUE)); ax.text(-1.35, -1.915, "AI-enabled stage", va="center", fontsize=7.5, color=INK2)
fig.tight_layout(pad=0.2); fig.savefig(os.path.join(P, "week7", "figures", "fig1_framework.png"), dpi=220); plt.close(fig)

# ---------------- Figure 2: system architecture (what was built), snake layout
fig, ax = plt.subplots(figsize=(6.5, 3.0)); ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis("off")
top = [(2.0, "FAA SDR narratives\n2023–2025", "#f5f5f5", GRAY),
       (6.5, "Cleaning and leakage\nmasking (Week 3)", "#f5f5f5", GRAY),
       (11.0, "TF-IDF + cross-aircraft\nlinear SVM (Week 4)", "#e9f2fc", BLUE)]
bot = [(11.0, "Referral rule R3 +\nretrieval (Weeks 6–7)", "#e9f2fc", BLUE),
       (6.5, "FastAPI advisory\nservice (Week 5)", "#e9f2fc", BLUE),
       (2.0, "Technician reviews\nand decides", "#fff3ec", ORANGE)]
for x, t, fc, ec in top: box(ax, x, 5.05, 3.7, 1.15, t, fc, ec, fs=7.6)
for x, t, fc, ec in bot: box(ax, x, 2.75, 3.7, 1.15, t, fc, ec, fs=7.6)
arrow(ax, (3.9, 5.05), (4.6, 5.05)); arrow(ax, (8.4, 5.05), (9.1, 5.05))
arrow(ax, (11.0, 4.45), (11.0, 3.35))
arrow(ax, (9.1, 2.75), (8.4, 2.75)); arrow(ax, (4.6, 2.75), (3.9, 2.75))
ax.text(6.5, 1.35, "Testing (Week 6): grouped validation · McNemar test · error taxonomy · robustness · 42 checks", ha="center", fontsize=7.3, color=INK2)
ax.text(6.5, 0.55, "Output: chapter, top three, evidence, similar cases, referral flag; never a diagnosis or approval", ha="center", fontsize=7.3, color=INK)
fig.tight_layout(pad=0.1); fig.savefig(os.path.join(P, "week7", "figures", "fig2_architecture.png"), dpi=220); plt.close(fig)

# ---------------- Figure 3: results (a) model progression, (b) validation schemes
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.7), gridspec_kw={"width_ratios": [1, 1.25]})
names = ["E0\nbase", "E1\nLR", "E2\nSVM", "E3\nchar", "E4\nmask", "E5\ncross-\naircraft"]
f25 = [0.773, 0.786, 0.798, 0.808, 0.794, 0.861]
cols = [GRAY]*5 + [BLUE]
a1.bar(range(6), f25, width=0.6, color=cols)
for i, v in enumerate(f25):
    if i in (0, 5): a1.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=7.5, color=INK)
a1.set_ylim(0.70, 0.89); a1.set_xticks(range(6), names, fontsize=6.6); a1.set_ylabel("Macro-F1, 2025 test year")
a1.yaxis.grid(True, color=GRID, lw=0.8); a1.set_axisbelow(True); a1.set_title("(a) Week 4 model progression", fontsize=8.5, color=INK, loc="left")
cv = R6["cross_validation"]; order = ["random_stratified_5fold", "tail_grouped_5fold", "leave_one_operator_out", "time_2023_to_2024"]
lab = ["Random\n5-fold", "Aircraft\ngrouped", "Operator\nheld out", "2023 →\n2024"]
A = [cv[k]["pooled_A_macro_f1"] for k in order]; B = [cv[k]["pooled_B_macro_f1"] for k in order]
x = np.arange(4); w = 0.34
a2.bar(x - w/2 - 0.01, A, w, color=GRAY, label="Week 3 baseline"); a2.bar(x + w/2 + 0.01, B, w, color=BLUE, label="Selected SVM")
for i in range(4): a2.text(x[i] + w/2, B[i] + 0.01, f"{B[i]:.2f}", ha="center", fontsize=7.2, color=INK)
a2.set_ylim(0.5, 0.95); a2.set_xticks(x, lab, fontsize=7); a2.set_ylabel("Pooled macro-F1, 2023–2024")
a2.yaxis.grid(True, color=GRID, lw=0.8); a2.set_axisbelow(True); a2.legend(fontsize=7, frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.02))
a2.set_title("(b) Week 6 validation by split", fontsize=8.5, color=INK, loc="left")
fig.tight_layout(pad=0.4); fig.savefig(os.path.join(P, "week7", "figures", "fig3_results.png"), dpi=220); plt.close(fig)

# ---------------- Figure 4: (a) referral trade-off, (b) retrieval vs random
fig, (b1, b2) = plt.subplots(1, 2, figsize=(6.5, 2.6))
rt = R6["rules_test_2025"]; rules = ["R0", "R1", "R2", "R3"]
cov = [rt[r]["coverage"]*100 for r in rules]; miss = [rt[r]["errors_not_referred"] for r in rules]
b1.scatter(cov, miss, s=46, color=[GRAY, GRAY, GRAY, BLUE], edgecolor="white", linewidth=2, zorder=3)
off = {"R0": (7, 3), "R1": (-14, 6), "R2": (7, -11), "R3": (7, -4)}
labels = {"R0": "R0 Week 5", "R1": "R1", "R2": "R2", "R3": "R3 (chosen)"}
for r, c, m in zip(rules, cov, miss):
    if r == "R2": continue
    b1.annotate(labels[r] if r != "R0" else "R0 / R2 (≈ same point)", (c, m), xytext=off[r], textcoords="offset points", fontsize=7.4, color=INK)
b1.set_xlabel("Reports suggested without referral (%)"); b1.set_ylabel("Errors missed by referral")
b1.yaxis.grid(True, color=GRID, lw=0.8); b1.set_axisbelow(True); b1.set_xlim(72, 92); b1.set_ylim(10, 36)
b1.set_title("(a) Referral rules, 2025 (retrospective)", fontsize=8.5, color=INK, loc="left")
m = RT["retrieval"]; rnd = RT["random_baseline"]; keys = ["hit@1", "hit@5", "precision@5"]; kl = ["Top-1 match", "Any of top 5", "Precision@5"]
x = np.arange(3); w = 0.34
b2.bar(x - w/2 - 0.01, [rnd[k]*100 for k in keys], w, color=GRAY, label="Random cases")
b2.bar(x + w/2 + 0.01, [m[k]*100 for k in keys], w, color=BLUE, label="TF-IDF retrieval")
for i, k in enumerate(keys): b2.text(x[i] + w/2, m[k]*100 + 1.5, f"{m[k]*100:.0f}%", ha="center", fontsize=7.2, color=INK)
b2.set_xticks(x, kl, fontsize=7.4); b2.set_ylim(0, 125); b2.set_yticks([0,20,40,60,80,100]); b2.set_ylabel("Same recorded chapter (%)")
b2.yaxis.grid(True, color=GRID, lw=0.8); b2.set_axisbelow(True); b2.legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
b2.set_title("(b) Similar-case retrieval, 2025 queries", fontsize=8.5, color=INK, loc="left")
fig.tight_layout(pad=0.4); fig.savefig(os.path.join(P, "week7", "figures", "fig4_reliability.png"), dpi=220); plt.close(fig)
print("ok", cov, miss)
