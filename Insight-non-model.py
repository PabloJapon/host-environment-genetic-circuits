# Simulations behind Figures 2 and 3 of "Integrating host and environmental contexts
# in genetic circuit design". Run the cells in order; everything is saved to ./figures
# (svg, pdf and png).
#
#   layer_overview                            Fig. 2A top row (circuit, host), Fig. 3A top right (environment)
#   application1_digitalization_host          Fig. 2A bottom left
#   application3_noise_host                   Fig. 2A bottom right
#   application2_bistability_host             Fig. 2B
#   application1b_digitalization_environment  Fig. 3A bottom left
#   application3b_noise_environment           Fig. 3A bottom right
#   application2b_bistability_environment     Fig. 3B
#
# Each circuit parameter k is multiplied by a host factor and an environment factor
# (g = k * alpha * beta, Eqs. 1-3). Here a factor multiplies K directly (K_eff = K * factor);
# Eq. 4 of the paper writes the same effect as an input rescaling, K_eff = K / alpha_1.

#%% Setup
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import norm

OUTDIR = Path("figures")
OUTDIR.mkdir(exist_ok=True)

def savefig(name):
    plt.savefig(OUTDIR / f"{name}.svg", bbox_inches="tight", pad_inches=0.01)
    plt.savefig(OUTDIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.01)
    plt.savefig(OUTDIR / f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.01)

c1 = "#C8B400"   # circuit
c2 = "#67C5FF"   # host
c3 = "orchid"    # environment

FIG_W = 3.35     # single-column width
FIG_H = 2.6

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 13,
    "axes.labelsize": 14,
    "axes.titlesize": 15,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "axes.linewidth": 1,
    "xtick.major.width": 1,
    "ytick.major.width": 1,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "lines.linewidth": 1.4,
    "savefig.transparent": True,
})

x = np.linspace(0, 10, 500)

def NOT_gate(x, kmax, K, n, delta=0.05):
    # Hill repression. kmax = maximal output, K = threshold, n = Hill coefficient,
    # delta = leakage. These are circuit parameters (the k_i of the paper).
    return kmax / (1 + (x / K)**n) + delta

def scale(p, f_max=1.0, f_K=1.0, f_n=1.0):
    # host or environment factors applied to the NOT gate parameters
    return dict(kmax=p['kmax'] * f_max, K=p['K'] * f_K, n=p['n'] * f_n)

#%% Layers: circuit alone, then host, then environment
L1_params = [
    dict(kmax=1.4, K=1.2, n=2.3),
    dict(kmax=1.1, K=1.6, n=2.0),   # reference circuit
    dict(kmax=0.8, K=2.4, n=1.7),
]
L1_curves = [NOT_gate(x, **p) for p in L1_params]
ref_p = L1_params[1]
ref = L1_curves[1]

# host: one common factor on kmax, K and n
L2_params = [scale(ref_p, h, h, h) for h in (0.7, 1.5)]
L2_curves = [NOT_gate(x, **p) for p in L2_params]
host_p = L2_params[0]
host = L2_curves[0]

# environment: one common factor, applied on top of the first host
L3_curves = [NOT_gate(x, **scale(host_p, e, e, e)) for e in (0.6, 1.6)]

ymax = max(c.max() for c in L1_curves + L2_curves + L3_curves) * 1.08

fig, axes = plt.subplots(1, 3, figsize=(10.2, FIG_H), sharex=True, sharey=True)

for c in L1_curves:
    axes[0].plot(x, c, color=c1, linewidth=2)

axes[1].plot(x, ref, color=c1, linestyle="--", linewidth=2, alpha=0.8)
for c in L2_curves:
    axes[1].plot(x, c, color=c2, linewidth=2)

axes[2].plot(x, ref, color=c1, linestyle="--", linewidth=2, alpha=0.8)
axes[2].plot(x, host, color=c2, linestyle="--", linewidth=2, alpha=0.8)
for c in L3_curves:
    axes[2].plot(x, c, color=c3, linewidth=2)

for ax in axes:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Input")
    ax.grid(False)

axes[0].set_ylabel("Output")
fig.set_constrained_layout(True)
savefig("layer_overview")
plt.show()

#%% Fig. 2A bottom left: the host sharpens the response (n x4, kmax and K unchanged)
y_digital = NOT_gate(x, **scale(ref_p, f_n=4.0))

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

ax.plot(x, ref, color=c1, linestyle="--", linewidth=2)
ax.plot(x, y_digital, color=c2, linewidth=2)

ax.set_xlabel("Input")
ax.set_ylabel("Output")
ax.set_ylim(0, max(ref.max(), y_digital.max()) * 1.1)
ax.set_xlim(0, 10)
ax.grid(False)
fig.set_constrained_layout(True)
savefig("application1_digitalization_host")
plt.show()

#%% Fig. 2B: the host raises the Hill coefficients of the toggle (monostable -> bistable)
u = np.linspace(0.01, 6, 5000)

def nullcline_v_from_u(u, k1, n):
    ratio = k1 / u
    with np.errstate(invalid='ignore'):
        return np.where(ratio > 1, (ratio - 1)**(1/n), np.nan)

def nullcline_v_from_v(u, k2, m):
    return k2 / (1 + u**m)

def find_crossings(u, d1, d2):
    diff = np.where(np.isnan(d1) | np.isnan(d2), np.nan, d1 - d2)
    crossings = []
    for i in range(len(diff) - 1):
        if np.isnan(diff[i]) or np.isnan(diff[i+1]):
            continue
        if diff[i] * diff[i+1] < 0:
            u_cross = u[i] - diff[i] * (u[i+1] - u[i]) / (diff[i+1] - diff[i])
            crossings.append(u_cross)
    return crossings

k1, k2 = 3.0, 3.0             # production rates
n_c, m_c = 0.6, 0.6           # circuit alone
host_f = 5.6                  # host factor on both Hill coefficients
n_h, m_h = n_c * host_f, m_c * host_f

vu_c = nullcline_v_from_u(u, k1, n_c)
vv_c = nullcline_v_from_v(u, k2, m_c)
vu_h = nullcline_v_from_u(u, k1, n_h)
vv_h = nullcline_v_from_v(u, k2, m_h)

cross_c = find_crossings(u, vu_c, vv_c)
cross_h = find_crossings(u, vu_h, vv_h)

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

# circuit alone (faded)
ax.plot(u, vu_c, color=c1, linewidth=1.4, linestyle="--", alpha=0.6)
ax.plot(u, vv_c, color=c1, linewidth=1.4, linestyle=":", alpha=0.6)

# host
ax.plot(u, vu_h, color=c2, linewidth=2, linestyle="-")
ax.plot(u, vv_h, color=c2, linewidth=2, linestyle=":")

# circuit: one steady state
for uc in cross_c:
    vc = nullcline_v_from_v(np.array([uc]), k2, m_c)[0]
    ax.scatter(uc, vc, color=c1, s=60, zorder=6, edgecolors="white", linewidths=1.5)

# host: two stable states (filled) and one saddle (open)
stable = [cross_h[0], cross_h[2]]
saddle = [cross_h[1]]

for uc in stable:
    vc = nullcline_v_from_v(np.array([uc]), k2, m_h)[0]
    ax.scatter(uc, vc, color=c2, s=60, zorder=6, edgecolors="white", linewidths=1.5)

for uc in saddle:
    vc = nullcline_v_from_v(np.array([uc]), k2, m_h)[0]
    ax.scatter(uc, vc, color="white", s=60, zorder=6, edgecolors=c2, linewidths=2.2)

ax.set_xlim(0, 3.5)
ax.set_ylim(0, 3.5)
ax.set_xlabel("u  (Repressor 1)")
ax.set_ylabel("v  (Repressor 2)")
ax.grid(False)
fig.set_constrained_layout(True)
savefig("application2_bistability_host")
plt.show()

#%% Fig. 2A bottom right: the host reduces the burst size b (mean fixed)
mu = 16.0
b, K = 5.0, 5.5
host_b = 0.05                 # host factor on b

eta1 = 1 + b / (1 + mu / K)
eta2 = 1 + (b * host_b) / (1 + mu / K)

sigma1 = np.sqrt(eta1 * mu)
sigma2 = np.sqrt(eta2 * mu)

x_noise = np.linspace(0, mu * 3, 500)

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

ax.plot(x_noise, norm.pdf(x_noise, mu, sigma1), color=c1, linewidth=2, linestyle="--", alpha=0.8)
ax.fill_between(x_noise, norm.pdf(x_noise, mu, sigma1), color=c1, alpha=0.12)

ax.plot(x_noise, norm.pdf(x_noise, mu, sigma2), color=c2, linewidth=2)
ax.fill_between(x_noise, norm.pdf(x_noise, mu, sigma2), color=c2, alpha=0.15)

ax.axvline(mu, color="gray", linewidth=1, linestyle="--", alpha=0.5)

ax.set_xlabel("Expression level")
ax.set_ylabel("Probability density")
ax.set_xlim(0, mu * 2)
ax.grid(False)
fig.set_constrained_layout(True)
savefig("application3_noise_host")
plt.show()

#%% Fig. 3A bottom left: the environment sharpens the response (n x4)
# reference here is the circuit with host factor 1
y_host_flat = NOT_gate(x, **scale(ref_p))
y_env_digital = NOT_gate(x, **scale(ref_p, f_n=4.0))

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

ax.plot(x, y_host_flat, color=c2, linestyle="--", linewidth=2)
ax.plot(x, y_env_digital, color=c3, linewidth=2)

ax.set_xlabel("Input")
ax.set_ylabel("Output")
ax.set_ylim(0, max(y_host_flat.max(), y_env_digital.max()) * 1.1)
ax.set_xlim(0, 10)
ax.grid(False)
fig.set_constrained_layout(True)
savefig("application1b_digitalization_environment")
plt.show()

#%% Fig. 3B: the environment raises the Hill coefficients (monostable -> bistable)
n_h2, m_h2 = 1.2, 1.2         # host alone: monostable
env_f = 2.5                   # environment factor on both Hill coefficients
n_e, m_e = n_h2 * env_f, m_h2 * env_f

vu_h2 = nullcline_v_from_u(u, k1, n_h2)
vv_h2 = nullcline_v_from_v(u, k2, m_h2)
vu_e = nullcline_v_from_u(u, k1, n_e)
vv_e = nullcline_v_from_v(u, k2, m_e)

cross_h2 = find_crossings(u, vu_h2, vv_h2)
cross_e = find_crossings(u, vu_e, vv_e)
print(f"host={len(cross_h2)}, env={len(cross_e)}")

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

# host (faded)
ax.plot(u, vu_h2, color=c2, linewidth=1.4, linestyle="--", alpha=0.6)
ax.plot(u, vv_h2, color=c2, linewidth=1.4, linestyle="--", alpha=0.6)

# environment
ax.plot(u, vu_e, color=c3, linewidth=2, linestyle="-")
ax.plot(u, vv_e, color=c3, linewidth=2, linestyle=":")

for uc in cross_h2:
    vc = nullcline_v_from_v(np.array([uc]), k2, m_h2)[0]
    ax.scatter(uc, vc, color=c2, s=60, zorder=6, edgecolors="white", linewidths=1.3)

if len(cross_e) == 3:
    for uc in [cross_e[0], cross_e[2]]:
        vc = nullcline_v_from_v(np.array([uc]), k2, m_e)[0]
        ax.scatter(uc, vc, color=c3, s=60, zorder=7, edgecolors="white", linewidths=1.5)
    vc = nullcline_v_from_v(np.array([cross_e[1]]), k2, m_e)[0]
    ax.scatter(cross_e[1], vc, color="white", s=60, zorder=7, edgecolors=c3, linewidths=2.2)

ax.set_xlim(0, 3.5)
ax.set_ylim(0, 3.5)
ax.set_xlabel("u  (Repressor 1)")
ax.set_ylabel("v  (Repressor 2)")
ax.grid(False)
fig.set_constrained_layout(True)
savefig("application2b_bistability_environment")
plt.show()

#%% Fig. 3A bottom right: the environment reduces the burst size b
env_b = 0.05                  # environment factor on b

# host alone: same noise as the circuit
eta_host = 1 + b / (1 + mu / K)
sigma_host = np.sqrt(eta_host * mu)

eta_env = 1 + (b * env_b) / (1 + mu / K)
sigma_env = np.sqrt(eta_env * mu)

print(f"sigma_host={sigma_host:.2f}, sigma_env={sigma_env:.2f}")

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

ax.plot(x_noise, norm.pdf(x_noise, mu, sigma_host), color=c2, linewidth=2, linestyle="--", alpha=0.8)
ax.fill_between(x_noise, norm.pdf(x_noise, mu, sigma_host), color=c2, alpha=0.12)

ax.plot(x_noise, norm.pdf(x_noise, mu, sigma_env), color=c3, linewidth=2)
ax.fill_between(x_noise, norm.pdf(x_noise, mu, sigma_env), color=c3, alpha=0.15)

ax.axvline(mu, color="gray", linewidth=1, linestyle="--", alpha=0.5)

ax.set_xlabel("Expression level")
ax.set_ylabel("Probability density")
ax.set_xlim(0, mu * 2)
ax.grid(False)
fig.set_constrained_layout(True)
savefig("application3b_noise_environment")
plt.show()