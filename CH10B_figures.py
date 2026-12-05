# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Water-level changes in a well in Long Valley Caldera, eastern California, induced by teleseismic waves
#
# Figures and analysis for the paper and its Supporting Information.
#
# The water level in well CH-10B drops by centimeters to about a meter within minutes of the arrival of
# seismic waves from distant earthquakes and recovers over tens of minutes. This notebook draws the data
# and model figures of the paper from a bundle of prepared files (the earthquake table with the drops
# verified by hand, the water-level and ground-velocity record for each earthquake, and the saved model
# fits). It does not collect data and it does not search for model parameters; it reads the fitted values.
#
# **Part 1** is the model of Section 5.5 (Equations 1-7) and Figures 9 and 10, which need no data.
# **Part 2** reads the data and draws the figures of the Supporting Information (Figures S1 to S15).
# **Part 3** draws Figures 1, 4, 5, 6, 7 and 11 of the main text.

# %%
import os
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.linalg import solve_banded

DATA = os.environ.get("CH10B_DATA", "data")          # the data bundle archived with this notebook
FIGS = os.environ.get("CH10B_FIGS", "figures"); os.makedirs(FIGS, exist_ok=True)

def save(fig, name):
    path = os.path.join(FIGS, name); fig.savefig(path, dpi=200, bbox_inches="tight"); print("saved:", path); plt.show()

# %% [markdown]
# ## 1. The model (Section 5.5)
#
# A one-dimensional aquifer (the network of smaller fractures between the well and a large fracture zone)
# occupies x > 0. The fracture zone is at x = 0. Extension is positive, so dilatation is positive
# volumetric strain ε and lowers the pore pressure. Pressures are changes from the state before the
# earthquake.
#
# | | | |
# |---|---|---|
# | aquifer | α_B ∂ε/∂t + S ∂P/∂t = (k/μ) ∂²P/∂x² | (1) |
# | boundary | P(x = 0, t) = P_f(t) | (2) |
# | flux into the fracture zone | Q = (k/μ) ∂P/∂x at x = 0 | (3) |
# | fracture zone | dP_f/dt = −(1/β) ∂ε/∂t + Q/(β l) | (4) |
# | strain | ε = 0.46 v / c | (5) |
# | sinusoidal wave | v = v₀ sin(ωt) | (6) |
# | permeability | k(t) = k₀ exp(A ε(t)) | (7) |
#
# The well is a passive sensor of the pore pressure at distance L from the fracture zone, h = P/ρg.

# %%
# Table 2. Values marked "fitted" are those chosen for the Ridgecrest record (Section 5.6).
TABLE2 = dict(rho_g=9810.0,        # Pa per meter of water (ρ = 1000 kg/m³)
              mu=3.0e-4,           # Pa s, viscosity of water near boiling
              alpha_B=1.0,         # Biot coefficient
              c=3500.0,            # m/s, Rayleigh-wave phase velocity (Equation 5)
              L=10.0,              # m, distance from the fracture zone to the well
              k0=8.0e-16,          # m², permeability before shaking                      (fitted)
              S=4.4e-11,           # 1/Pa, aquifer storage at constant strain             (fitted)
              inv_beta=7.1e11,     # Pa, fracture-zone stiffness 1/β                      (fitted)
              l=380.0,             # m, fracture-zone width                               (fitted)
              A_eps0=3.5)          # A times the peak strain of the Ridgecrest record     (fitted)

# Figures 9 and 10 use round values to show the process (caption of Figure 9).
FIG9 = dict(rho_g=9810.0, mu=1.0e-3, alpha_B=1.0, c=3500.0, L=1.0, k0=1.0e-15, S=1.0e-9, inv_beta=2.0e10, l=10.0)


def strain_from_velocity(v, c=3500.0):
    """Equation 5: volumetric strain of a Rayleigh wave from the vertical ground velocity v (m/s)."""
    return 0.46*np.asarray(v, float)/c


def permeability_exponent(p, eps):
    """A ε in Equation 7, k = k0 exp(A ε). If p has "eps_sat", the exponent saturates at strains above
    eps_sat (the test of Text S7): A eps_sat tanh(ε/eps_sat), which equals A ε at small strain."""
    es = p.get("eps_sat")
    return p["A"]*eps if not es else p["A"]*es*np.tanh(np.asarray(eps, float)/es)


def model_grid(p, eps_peak, k_time, T_total, T_wave=20.0, n_max=260):
    """Widths (m) of the aquifer cells: smallest next to the fracture zone and growing by 6% per cell,
    out to well past both the well and the distance pressure can diffuse during the calculation."""
    D_open = p["k0"]*np.exp(min(abs(float(permeability_exponent(p, eps_peak))), 3.0))/(p["mu"]*p["S"])   # diffusivity, fractures open
    D0 = p["k0"]/(p["mu"]*p["S"])                                                                       # diffusivity before shaking
    dx0 = min(max(0.2*np.sqrt(D_open*T_wave/np.pi), 1e-4), p["L"]/8.0)       # a fifth of the distance pressure diffuses in one wave period
    reach = max(4.0*p["L"], 6.0*np.sqrt(D_open*max(T_total, 1.0)), 6.0*np.sqrt(D0*max(k_time, 1.0)))
    dx = [dx0]
    while sum(dx) < reach and len(dx) < n_max:
        dx.append(dx[-1]*1.06)
    return np.array(dx)


def model_run(eps, dt, p, x_out=None, keep_field=0):
    """Solve Equations 1-4 and 7 for a strain history eps (dilatation positive) sampled every dt seconds
    (dt may be an array of step lengths). p holds mu, alpha_B, S, k0, A, inv_beta, l and L.
    Returns the time, the pressure in the fracture zone P_f, the pressure at each distance in x_out
    (default: the well, at L), the cell centers x, and, if keep_field = n, the aquifer pressure every n steps.

    Node 0 is the fracture zone and nodes 1..N are aquifer cells. Each node i has a storage C_i per unit
    area of fracture wall (m/Pa) and a strain source s_i:
        fracture zone   C_0 = β l          s_0 = −l            (Equation 4 multiplied by β l)
        aquifer cell    C_i = S Δx_i       s_i = −α_B Δx_i     (Equation 1 integrated over the cell)
    Neighboring nodes exchange water with conductance g = k(t)/(μ Δ), Δ the distance between them, so
        C_i dP_i/dt = s_i dε/dt + g_(i-1/2) (P_(i-1) − P_i) + g_(i+1/2) (P_(i+1) − P_i).
    The first conductance is Equation 3, and the fracture zone and the first cell share the boundary of
    Equation 2. The far end is closed. Time stepping is backward Euler: every pressure on the right is taken
    at the new time, which gives one tridiagonal system per step. k(t) uses the strain at the middle of the step."""
    eps = np.asarray(eps, float); n = len(eps)
    dts = np.full(n, float(dt)) if np.ndim(dt) == 0 else np.asarray(dt, float)
    eps_peak = float(np.nanmax(np.abs(eps))) if n else 0.0
    k_time = float(np.sum(dts*np.exp(np.clip(np.abs(permeability_exponent(p, eps)), 0, 50))))   # ∫ k/k0 dt
    dx = model_grid(p, eps_peak, k_time, float(dts.sum())); N = len(dx)
    xc = np.cumsum(dx) - dx/2.0                                       # cell centers
    x_out = [p["L"]] if x_out is None else list(x_out)
    C = np.r_[p["l"]/p["inv_beta"], p["S"]*dx]                        # storage of each node (m/Pa)
    src = np.r_[-p["l"], -p["alpha_B"]*dx]                            # strain source of each node (m)
    dist = np.r_[dx[0]/2.0, 0.5*(dx[:-1] + dx[1:])]                   # distance between neighboring nodes (m)
    P = np.zeros(N + 1); Pf = np.zeros(n); Px = {x: np.zeros(n) for x in x_out}
    cell = {x: int(np.searchsorted(xc, x)) for x in x_out}
    field = [] if keep_field else None; e_prev = 0.0
    for j in range(n):
        h_, e = dts[j], eps[j]
        g = p["k0"]*np.exp(permeability_exponent(p, 0.5*(e + e_prev)))/p["mu"]/dist      # Equation 7 in the conductance
        ab = np.zeros((3, N + 1)); ab[1] = C/h_
        ab[1, :-1] += g; ab[1, 1:] += g; ab[0, 1:] = -g; ab[2, :-1] = -g
        P = solve_banded((1, 1), ab, C*P/h_ + src*(e - e_prev)/h_); e_prev = e
        Pf[j] = P[0]
        for x in x_out:
            i = cell[x]
            if i <= 0: Px[x][j] = P[1]
            elif i >= N: Px[x][j] = P[N]
            else:
                w = (x - xc[i-1])/(xc[i] - xc[i-1]); Px[x][j] = (1 - w)*P[i] + w*P[i+1]
        if keep_field and j % keep_field == 0: field.append(P[1:].copy())
    return dict(t=np.cumsum(dts), P_f=Pf, P_x=Px, x=xc, field=(np.array(field) if keep_field else None))


def cycle_mean(y, n_per):
    """Mean over the wave period that just ended (removes the oscillation, keeps the net change)."""
    n_per = max(int(n_per), 1); y = np.asarray(y, float)
    cs = np.cumsum(np.r_[0.0, y]); i = np.arange(1, len(y) + 1); j = np.maximum(i - n_per, 0)
    return (cs[i] - cs[j])/(i - j)

# %% [markdown]
# ## Figure 9
# Model results for six cycles of a sinusoidal seismic wave (period 20 s, peak strain 10⁻⁶) where
# permeability does not change with time (left, Aε₀ = 0) and where permeability follows strain (right, Aε₀ = 4).

# %%
def figure9(eps0=1e-6, T=20.0, ncyc=6, A_eps0=(0.0, 4.0), relax_cyc=30, show_after=3.0, saturate=0.45):
    spc = 80; dt = T/spc; n = (ncyc + relax_cyc)*spc; t = np.arange(1, n + 1)*dt     # 80 steps per wave period
    eps = eps0*np.sin(2*np.pi*t/T)*(t <= ncyc*T)                                     # Equations 5 and 6
    rg, L = FIG9["rho_g"], FIG9["L"]
    runs = [model_run(eps, dt, dict(FIG9, A=ae/eps0), x_out=[L], keep_field=2) for ae in A_eps0]
    fig, ax = plt.subplots(2, 2, figsize=(11.2, 7.0), constrained_layout=True)
    x_hi = 2.0*L; tz = ncyc + show_after
    vmax = max(float(np.nanmax(np.abs(r["field"][(r["t"][::2]/T) <= tz][:, r["x"] <= x_hi]/rg))) for r in runs)
    v = saturate*vmax                                                               # colors saturate at 45% of the largest value
    for c, (ae, r) in enumerate(zip(A_eps0, runs)):
        F = r["field"]/rg; tt = r["t"][::2]/T; keep = r["x"] <= x_hi; sel = tt <= tz
        m = ax[0, c].pcolormesh(tt[sel], r["x"][keep], F[sel][:, keep].T, cmap="RdBu_r", vmin=-v, vmax=v, shading="gouraud", rasterized=True)
        ax[0, c].contour(tt[sel], r["x"][keep], F[sel][:, keep].T, levels=[-0.5*v, -0.2*v], colors="k", linewidths=0.5, linestyles="dashed")
        ax[0, c].contour(tt[sel], r["x"][keep], F[sel][:, keep].T, levels=[0.2*v, 0.5*v], colors="k", linewidths=0.5, linestyles="solid")
        ax[0, c].axhline(L, color="k", lw=0.8, ls=":"); ax[0, c].axvline(ncyc, color="k", lw=0.6)
        ax[0, c].text(tz*0.99, L*1.03, "well", ha="right", fontsize=8)
        ax[0, c].set_ylim(0, x_hi); ax[0, c].set_xlim(0, tz); ax[0, c].set_xlabel("time (wave periods)")
        ax[0, c].text(0.02, 0.97, f"Aε₀ = {ae:g}" + (", constant permeability" if ae == 0 else ", permeability follows strain"),
                      transform=ax[0, c].transAxes, va="top", fontsize=9, bbox=dict(fc="w", ec="none", alpha=0.8, pad=1.5))
        ax[0, c].text(-0.08, 1.02, "ac"[c], transform=ax[0, c].transAxes, fontweight="bold", fontsize=12)
        ax[1, c].text(-0.08, 1.02, "bd"[c], transform=ax[1, c].transAxes, fontweight="bold", fontsize=12)
        h = r["P_x"][L]/rg; tc = r["t"]/T
        ax[1, c].plot(tc, h, color="0.6", lw=0.8, label=f"well, {L:g} m from the fracture zone")
        ax[1, c].plot(tc, cycle_mean(h, spc), color="k", lw=1.4, label="well, mean over one cycle")
        fm = cycle_mean(r["P_f"]/rg, spc); fm[(tc < 1.0) | ((tc > ncyc) & (tc < ncyc + 1.0))] = np.nan   # mean undefined across the start and end of the waves
        ax[1, c].plot(tc, fm, color="k", lw=1.4, ls="--", label="fracture zone, mean over one cycle")
        ax[1, c].axvline(ncyc, color="k", lw=0.6); ax[1, c].axhline(0, color="0.6", lw=0.5)
        ax[1, c].axvspan(0, tz, color="0.93", lw=0, zorder=0); ax[1, c].set_xlabel("time (wave periods)")
    lim = [min(a.get_ylim()[0] for a in ax[1]), max(a.get_ylim()[1] for a in ax[1])]
    for a in ax[1]: a.set_ylim(lim)
    fig.colorbar(m, ax=list(ax[0]), label="pressure change in the aquifer (m of water)\ncontours: dashed = down, solid = up", extend="both", pad=0.02)
    ax[0, 0].set_ylabel("distance from the fracture zone (m)"); ax[1, 0].set_ylabel("water-level change (m)")
    ax[1, 0].legend(fontsize=7, frameon=False, loc="lower right")
    save(fig, "Figure09.png"); return runs

fig9_runs = figure9()

# %% [markdown]
# ## Figure 10
# Solutions to Equations 1-7 for six cycles of a sinusoidal Rayleigh wave with the parameters of Figure 9,
# as a function of Aε₀ and the distance L between the well and the fracture zone.

# %%
def figure10(eps0=1e-6, T=20.0, ncyc=6, n_grid=25):
    A_eps0 = np.linspace(0, 8, n_grid); Ls = np.logspace(-1, 1, n_grid)
    spc = 60; dt = T/spc; n = (ncyc + 6)*spc; t = np.arange(1, n + 1)*dt
    eps = eps0*np.sin(2*np.pi*t/T)*(t <= ncyc*T); rg = FIG9["rho_g"]
    drop = np.zeros((len(Ls), len(A_eps0))); osc = np.zeros_like(drop)
    for j, ae in enumerate(A_eps0):
        r = model_run(eps, dt, dict(FIG9, A=ae/eps0, L=float(np.median(Ls))), x_out=list(Ls))
        for i, L in enumerate(Ls):
            h = r["P_x"][L]/rg
            drop[i, j] = -np.mean(h[ncyc*spc:(ncyc + 1)*spc])                       # mean over the first period after the waves
            last = h[(ncyc - 1)*spc: ncyc*spc]; osc[i, j] = 0.5*(last.max() - last.min())   # half the range over the last wave
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
    vd = float(np.nanmax(np.abs(drop)))
    for a, Z, lab, cmap, lev in ((ax[0], drop, "water-level drop at the well (m)\n(negative = the level rises)", "RdBu", np.linspace(-vd, vd, 25)),
                                 (ax[1], osc, "oscillation amplitude at the well (m)", "viridis", np.linspace(0, float(np.nanmax(osc)), 25))):
        m = a.contourf(A_eps0, Ls, Z, levels=lev, cmap=cmap, extend="both")
        cs = a.contour(A_eps0, Ls, Z, levels=lev[::4], colors="k", linewidths=0.5); a.clabel(cs, fmt="%.2f", fontsize=7)
        a.set_yscale("log"); a.set_xlabel("Aε₀"); a.set_ylabel("distance L from the fracture zone to the well (m)")
        cb = fig.colorbar(m, ax=a, label=lab); cb.set_ticks(lev[::4]); cb.ax.set_yticklabels([f"{x:.2f}" for x in lev[::4]])
    ax[0].contour(A_eps0, Ls, drop, levels=[0.0], colors="k", linewidths=1.4)       # no net change
    for a, lab in zip(ax, "ab"): a.text(-0.12, 1.02, lab, transform=a.transAxes, fontweight="bold", fontsize=12)
    save(fig, "Figure10.png")
    return pd.DataFrame(drop, index=pd.Index(Ls, name="L_m"), columns=pd.Index(A_eps0, name="A_eps0"))

fig10_drop = figure10()

# %% [markdown]
# ## 2. The data bundle
#
# The files are in `data/` of the repository and archived with it. `events.csv` is the earthquake table (one row per
# earthquake, with the water-level drop, the verdict of the check by hand and the peak ground velocity).
# `records/` holds, for each earthquake with a model run, the vertical ground velocity (0.01-0.1 Hz,
# every second, shifted in time for the distance between the seismometer and the well) and the
# water-level change. `fits/` holds the saved parameter searches.

# %%
import json, urllib.request, zipfile

REPO_ZIP = "https://github.com/nrflagg/CH10B-seismic-water-level/archive/refs/heads/main.zip"
if not os.path.exists(os.path.join(DATA, "events.csv")):          # not run from a copy of the repository (e.g., opened in Colab): fetch the data
    print("downloading the data ..."); urllib.request.urlretrieve(REPO_ZIP, "repo.zip")
    with zipfile.ZipFile("repo.zip") as z:
        for n in z.namelist():
            if "/data/" in n and not n.endswith("/"):
                out = os.path.join(DATA, n.split("/data/", 1)[1]); os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
                with open(out, "wb") as f: f.write(z.read(n))

CONST = json.load(open(os.path.join(DATA, "constants.json")))
EVENTS = pd.read_csv(os.path.join(DATA, "events.csv")); EVENTS["time"] = pd.to_datetime(EVENTS["time"], utc=True, format="ISO8601")
FIT_WINDOW = tuple(CONST["MODEL_FIT_MIN"])       # minutes around the Rayleigh arrival over which the misfit is measured
WL_FLOOR = float(CONST["WL_FLOOR"])              # m, smallest change the gauge resolves
RIDGECREST = "comcat:ci38457511"

def fits(name):
    return pd.read_csv(os.path.join(DATA, "fits", name))

def load_record(event_id):
    """Record of one earthquake: time in minutes since the Rayleigh arrival, strain (Equation 5) every
    second, and the water-level change at the gauge's own sample times."""
    d = np.load(os.path.join(DATA, "records", event_id.replace(":", "_") + ".npz"), allow_pickle=True)
    dt = float(d["dt"]); t = (int(d["t0"]) + np.arange(len(d["v"]))*dt*1e9 - int(d["rayleigh"]))/6e10
    row = EVENTS[EVENTS["event_id"] == event_id].iloc[0]
    return dict(event_id=event_id, row=row, dt=dt, t=t, v=d["v"], eps=strain_from_velocity(d["v"]),
                obs_t=(d["obs_t"] - int(d["rayleigh"]))/6e10, obs_h=d["obs_h"], station=str(d["station"]))

def gauge_resolution(rec):
    """Step size of the water-level record (m), read from the record."""
    d = np.abs(np.diff(rec["obs_h"])); d = d[d > 1e-6]
    if not len(d): return None
    r = float(np.percentile(d, 5)); return r if 2e-4 <= r <= 2e-2 else None

def as_recorded(rec, h):
    """A modeled water level h (on the one-second time base) as the gauge would store it: one value at
    each of the gauge's sample times, rounded to its resolution."""
    y = np.interp(rec["obs_t"], rec["t"], h); res = gauge_resolution(rec)
    return np.round(y/res)*res if res else y

def misfit(rec, h_recorded):
    """Mean absolute difference between modeled and observed water level in the fitting window (m)."""
    w = (rec["obs_t"] >= FIT_WINDOW[0]) & (rec["obs_t"] <= FIT_WINDOW[1])
    return float(np.nanmean(np.abs(h_recorded[w] - rec["obs_h"][w])))

def params_for(rec_or_eps0, base=None):
    """Table 2 with A set from Aε₀ and the peak strain of the Ridgecrest record."""
    p = dict(base or TABLE2); p["A"] = p["A_eps0"]/EPS0_RIDGECREST; return p

def model_water_level(rec, p):
    """Water-level change at the well (m) for one record."""
    return model_run(rec["eps"], rec["dt"], p)["P_x"][p["L"]]/p["rho_g"]

def drop_as_recorded(rec, h):
    """The drop measured as the observed one is: the deepest value the gauge would have stored."""
    return float(max(0.0, -np.nanmin(as_recorded(rec, h))))

REC0 = load_record(RIDGECREST)
EPS0_RIDGECREST = float(np.abs(REC0["eps"]).max())
# The Table 2 values at full precision (one row of the saved search, converted to L = 10 m and the hot-water viscosity)
_f = fits("model_fit.csv"); _r = _f.iloc[(np.log(_f["l"]/37.761174).abs() + np.log(_f["S"]/4.35843e-11).abs()).values.argmin()]
TABLE2.update(k0=float(_r["k0"])*(TABLE2["L"]/1.0)**2*TABLE2["mu"]/1e-3, S=float(_r["S"]), inv_beta=float(_r["K_f"]),
              l=float(_r["l"])*TABLE2["L"]/1.0, A_eps0=float(_r["A_eps0"]))
P_BEST = params_for(REC0)
H0 = model_water_level(REC0, P_BEST)
print({k: f"{v:.3g}" for k, v in TABLE2.items()}); print(f"Ridgecrest: peak strain {EPS0_RIDGECREST:.2e}, misfit of the Table 2 set {misfit(REC0, as_recorded(REC0, H0)):.3f} m, "
      f"best misfit in the search {_f['L1'].min():.3f} m")

# %% [markdown]
# ## Figure S1. Can the gauge alone produce the record?
# The water level is read by a gas-purge (bubbler) line. A line follows a falling level at once and a rising
# level no faster than the gas feed allows. The test: a true level that only oscillates with the waves,
# h = −G ε (G in meters of water per unit strain), read by a line that rises no faster than R. G and R are
# fitted to the Ridgecrest record, then applied unchanged to the other earthquakes.

# %%
def gauge_record(h, dt, rate):
    """What a gas-purge line records of a true level h: falls followed at once, rises no faster than rate (m/s)."""
    out = np.empty(len(h)); out[0] = h[0]; step = rate*dt
    for k in range(1, len(h)):
        out[k] = h[k] if h[k] <= out[k-1] else min(h[k], out[k-1] + step)
    return out

def gauge_fit(rec, gains=np.logspace(5, 7.7, 28), rates=np.logspace(np.log10(0.002/60), np.log10(1.0/60), 28)):
    """G and R that best fit one record, by the misfit and window used for the model."""
    best = (np.inf, None, None)
    for G in gains:
        for R in rates:
            y = gauge_record(-G*rec["eps"], rec["dt"], R); m = misfit(rec, as_recorded(rec, y - y[0]))
            if m < best[0]: best = (m, G, R)
    return best

GAUGE_MISFIT, GAUGE_G, GAUGE_R = gauge_fit(REC0)
P_MIN = dict(TABLE2); _b = _f.sort_values("L1").iloc[0]           # the set with the smallest misfit in the search
P_MIN.update(k0=float(_b["k0"])*100*0.3, S=float(_b["S"]), inv_beta=float(_b["K_f"]), l=float(_b["l"])*10, A=float(_b["A"]))
print(f"gauge alone: G = {GAUGE_G:.2e} m per unit strain, R = {GAUGE_R*6000:.1f} cm/min, misfit {GAUGE_MISFIT:.3f} m")

def arrow_note(ax, x, y0, y1, text, va="top"):
    ax.annotate("", xy=(x, y1), xytext=(x, y0), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color="0.3", lw=1))
    ax.text(x + 0.02, y1 if va == "bottom" else y0, text, transform=ax.transAxes, fontsize=8, color="0.3", va=va)

def figure_s1():
    B = fits("bubbler_test.csv")       # one row per verified drop: observed drop, drop the gauge alone would record, recovery times
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4.2))
    w = (REC0["obs_t"] >= FIT_WINDOW[0]) & (REC0["obs_t"] <= FIT_WINDOW[1]); t = REC0["obs_t"][w]
    yg = gauge_record(-GAUGE_G*REC0["eps"], REC0["dt"], GAUGE_R); hg = as_recorded(REC0, yg - yg[0])
    hm = as_recorded(REC0, model_water_level(REC0, P_MIN))
    a.plot(t, REC0["obs_h"][w], color="k", lw=1.3); a.plot(t, hg[w], color="0.5", lw=1.2, ls="--"); a.plot(t, hm[w], color="k", lw=0.8, ls=":")
    a.text(0.97, 0.26, "——  observed", transform=a.transAxes, ha="right", fontsize=8.5)
    a.text(0.97, 0.19, "best-fit models:", transform=a.transAxes, ha="right", fontsize=8.5)
    a.text(0.97, 0.12, f"– –  gauge (misfit {GAUGE_MISFIT:.3f} m)", transform=a.transAxes, ha="right", fontsize=8.5, color="0.4")
    a.text(0.97, 0.05, f"· · ·  fracture (misfit {misfit(REC0, hm):.3f} m)", transform=a.transAxes, ha="right", fontsize=8.5)
    a.set_xlabel("minutes after the Rayleigh arrival"); a.set_ylabel("water-level change (m)")
    lo, hi = WL_FLOOR, 2.0
    b.loglog(B["obs_drop_m"], B["artifact_drop_m"].clip(lower=lo*1.08), "o", color="0.5", mec="k", mew=0.4)
    b.plot([lo, hi], [lo, hi], "k-", lw=0.8); b.set_xlim(0.03, hi); b.set_ylim(lo, hi)
    b.set_xlabel("observed drop (m)"); b.set_ylabel("drop the gauge alone would record (m)")
    arrow_note(b, 0.60, 0.30, 0.10, "below the line: not consistent\nwith the gauge model")
    ok = B["t90_min"].notna() & (B["t90_min"] > 0)
    c.loglog(B.loc[ok, "depth_m"], B.loc[ok, "t90_min"], "o", color="k", ms=5)
    xs = np.array([0.03, 1.2]); c.plot(xs, 0.9*xs/GAUGE_R/60.0, color="0.5", ls="--", lw=1.0)
    c.text(0.03, 0.04, f"dashed: gauge, fixed rate {GAUGE_R*6000:.1f} cm/min", transform=c.transAxes, ha="left", fontsize=8, color="0.4")
    c.set_xlim(0.03, 1.2); c.set_ylim(0.6, 40)
    c.set_xlabel("depth of the drop (m)"); c.set_ylabel("time to regain 90% of the drop (min)")
    arrow_note(c, 0.06, 0.62, 0.80, "above the line: slower than\nthe gauge model predicts", va="bottom")
    arrow_note(c, 0.60, 0.28, 0.08, "below the line: faster than\nthe gauge model allows")
    for ax, s in zip((a, b, c), "abc"): ax.set_title(s, loc="left", fontsize=11)
    fig.tight_layout(); save(fig, "FigureS01.png")

figure_s1()

# %% [markdown]
# ## Figure S2. Recovery of the 30 largest verified drops on the high-frequency record
# Gray: what a gauge with one fixed gas feed predicts (the rate fitted to Ridgecrest).

# %%
def figure_s2():
    B = fits("bubbler_test.csv"); B = B[B["t90_min"].notna() & (B["t90_min"] > 0)]
    d, rate, t90, shape = B["obs_drop_m"].values, B["rate_cm_min"].values, B["t90_min"].values, B["shape"].values
    fig, ax = plt.subplots(1, 3, figsize=(13, 4)); xs = np.array([0.07, 1.1]); R = GAUGE_R*6000; band = 1.15
    a = ax[0]; a.fill_between(xs, R/band, R*band, color="0.85", lw=0); a.text(0.03, 0.94, "gray: gauge, one fixed rate", transform=a.transAxes, fontsize=8, color="0.35")
    a.loglog(d, rate, "o", color="k", ms=5); s = np.polyfit(np.log10(d), np.log10(rate), 1)
    a.plot(xs, 10**np.polyval(s, np.log10(xs)), "k--", lw=1); a.text(0.97, 0.05, f"dashed: rate $\\propto$ drop$^{{{s[0]:.2f}}}$", transform=a.transAxes, ha="right", fontsize=8)
    a.set_xlabel("drop (m)"); a.set_ylabel("recovery rate (cm/min)")
    a = ax[1]; tg = 0.9*xs*100/R; a.fill_between(xs, tg/band, tg*band, color="0.85", lw=0); a.text(0.03, 0.94, "gray: gauge, time proportional to drop", transform=a.transAxes, fontsize=8, color="0.35")
    a.loglog(d, t90, "o", color="k", ms=5); s = np.polyfit(np.log10(d), np.log10(t90), 1)
    a.plot(xs, 10**np.polyval(s, np.log10(xs)), "k--", lw=1); a.text(0.97, 0.05, f"dashed: time $\\propto$ drop$^{{{s[0]:.2f}}}$", transform=a.transAxes, ha="right", fontsize=8)
    a.set_xlabel("drop (m)"); a.set_ylabel("time to regain 90% of the drop (min)")
    a = ax[2]; a.axhspan(0.5/0.9 - 0.04, 0.72, color="0.85", lw=0); a.axhline(0.5/0.9, color="0.4", lw=0.8, ls="--"); a.axhline(np.log(2)/np.log(10), color="0.4", lw=0.8, ls=":")
    a.semilogx(d, shape, "o", color="k", ms=5); a.set_ylim(0.05, 0.72)
    a.text(0.075, 0.69, "gray: gauge, constant rate", fontsize=8, color="0.35"); a.text(0.075, 0.312, "exponential", fontsize=8, color="0.35")
    a.set_xlabel("drop (m)"); a.set_ylabel("time to regain 50% ÷ time to regain 90%")
    for x, s_ in zip(ax, "abc"): x.set_title(s_, loc="left", fontsize=11)
    fig.tight_layout(); save(fig, "FigureS02.png")

figure_s2()

# % [markdown]
# ## Text S2. Storage and drainage time from Earth tides (Figures S3 to S5, Table S1)
# The water level and the barometer every 15 minutes are fitted, in independent 30-day windows, with a constant,
# five tidal lines and the barometer. The theoretical tidal volume strain is fitted with the same lines at the
# same instants. The ratio of the two, pooled over the windows, is the response of the well to tidal contraction.

# %
import warnings
TIDE_RESAMPLE = "900s"; TIDE_WINDOW_D = 30.0; TIDE_MIN_COVER = 0.6; TIDE_HP_DAYS = 2.0; TIDE_POISSON = 0.25; TIDE_NBOOT = 1000
TIDE_CONST = dict(O1=0.03873065, K1=0.04178075, N2=0.07899925, M2=0.08051140, S2=0.08333333)   # cycles per hour
TIDE_CLEAN = ("O1", "N2", "M2")          # no atmospheric tide at these; K1 and S2 carry heating and pressure
TIDE_QUIET = dict(D=(0.0330, 0.0352, 0.0462, 0.0485),          # frequencies beside the tides with no tidal
                  S=(0.0740, 0.0762, 0.0855, 0.0877))          # line: what the fit returns there is noise
TIDE_MARK_EVENTS = {"Solomon Is.": "2016-12-08", "Chiapas": "2017-09-08", "Ridgecrest": "2019-07-06"}
TIDE_EPOCH = pd.Timestamp("2000-01-01", tz="UTC"); RHO_G = TABLE2["rho_g"]; ALPHA_B = TABLE2["alpha_B"]


def tide_volume_strain(index, lat=None, lon=None, nu=None):
    """Theoretical tidal volume strain (dimensionless, dilation positive) at the well."""
    lat = CONST["WELL"]["lat"] if lat is None else lat; lon = CONST["WELL"]["lon"] if lon is None else lon
    nu = TIDE_POISSON if nu is None else nu
    idx = pd.DatetimeIndex(index)
    grid = pd.date_range(idx.min().floor("h"), idx.max().ceil("h"), freq="30min")
    if True:
        from astropy.time import Time
        from astropy.coordinates import get_body, ITRS, solar_system_ephemeris
        import astropy.units as u
        a, g, h2, l2 = 6.371e6, 9.80, 0.6032, 0.0839
        phi = np.arctan((1 - 1/298.257)**2*np.tan(np.radians(lat))); lam = np.radians(lon)
        n = np.array([np.cos(phi)*np.cos(lam), np.cos(phi)*np.sin(lam), np.sin(phi)])
        W = np.zeros(len(grid))
        for i0 in range(0, len(grid), 200000):
            sl = slice(i0, i0 + 200000)
            t = Time(grid[sl].tz_convert(None).to_pydatetime(), scale="utc")
            with solar_system_ephemeris.set("builtin"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for body, GM in (("moon", 4.9028e12), ("sun", 1.32712440018e20)):
                    b = get_body(body, t).transform_to(ITRS(obstime=t)).cartesian
                    xyz = np.vstack([b.x.to_value(u.m), b.y.to_value(u.m), b.z.to_value(u.m)])
                    r = np.sqrt((xyz**2).sum(0)); c = (n[:, None]*xyz).sum(0)/r
                    W[sl] += GM*a**2/r**3*0.5*(3*c**2 - 1)
        ev = (2*h2 - 6*l2)*W/(a*g)*(1 - 2*nu)/(1 - nu); 
    s = pd.Series(ev, index=grid)
    out = s.reindex(grid.union(idx)).interpolate("time").reindex(idx)
    return out



def tide_prepare(d):
    """Add the tidal strain, mask every column where any is missing, and remove a running mean.
    The same filter goes on every column, so ratios between them are not changed by it."""
    d = d.copy(); d["eps"] = tide_volume_strain(d.index)
    have_b = d["baro_m"].notna().sum() > 100
    m = d["wl_m"].notna() & d["eps"].notna()
    if have_b: m &= d["baro_m"].notna()
    X = d.where(m)
    n = int(pd.Timedelta(days=TIDE_HP_DAYS)/pd.Timedelta(TIDE_RESAMPLE))
    def hp(Y): return Y - Y.rolling(n, center=True, min_periods=n//2).mean()
    H = hp(X)
    r = H["wl_m"]; mad = 1.4826*np.nanmedian(np.abs(r - np.nanmedian(r)))
    bad = (r.abs() > 6*mad)                     # earthquake oscillations, steps, logger faults
    bad = bad.rolling(n//4, center=True, min_periods=1).max().astype(bool)
    X = X.where(~bad); H = hp(X)
    print(f"prepared: {int(H['wl_m'].notna().sum())} samples used "
          f"({100*bad.sum()/max(m.sum(),1):.1f} % set aside as outliers), barometer {'yes' if have_b else 'no'}")
    H["th"] = (H.index - TIDE_EPOCH)/pd.Timedelta(hours=1)
    return H, have_b


# ---------------------------------------------------------------- harmonic fits
def harmonic_fit(th, y, extra=None):
    cols = [np.ones(len(th))]; fq = list(TIDE_CONST.values()) + list(TIDE_QUIET["D"]) + list(TIDE_QUIET["S"])
    for f in fq:
        cols += [np.cos(2*np.pi*f*th), np.sin(2*np.pi*f*th)]
    if extra is not None: cols.append(extra)
    A = np.column_stack(cols); c, *_ = np.linalg.lstsq(A, y, rcond=None)
    Z = [complex(c[1 + 2*i], -c[2 + 2*i]) for i in range(len(fq))]                  # y = Re[X e^{iwt}]
    X = dict(zip(TIDE_CONST, Z)); nt = len(TIDE_CONST)
    X["_qD"] = float(np.mean(np.abs(Z[nt:nt + 4])**2)); X["_qS"] = float(np.mean(np.abs(Z[nt + 4:])**2))
    cq = c.copy(); cq[1 + 2*nt:1 + 2*len(fq)] = 0.0                                 # the quiet lines are not removed
    return X, (c[-1] if extra is not None else np.nan), A @ cq, A, cq


def tide_window_fits(H, have_b):
    """Independent windows. In each: water level = constant + 5 tidal lines + b*barometer, and the
    tidal strain = constant + 5 lines at the same instants. Returns one row per window."""
    step = pd.Timedelta(days=TIDE_WINDOW_D); rows = []; fitted = pd.Series(np.nan, index=H.index)
    tide_only = pd.Series(np.nan, index=H.index)
    t = H.index.min().floor("D")
    while t + step <= H.index.max():
        w = H.loc[t:t + step - pd.Timedelta(TIDE_RESAMPLE)]; t += step
        ok = w["wl_m"].notna()
        if ok.sum() < TIDE_MIN_COVER*len(w) or ok.sum() < 500: continue
        v = w[ok]; th = v["th"].values; y = v["wl_m"].values
        ex = v["baro_m"].values if have_b else None
        Xw, be, fit, A, c = harmonic_fit(th, y, ex)
        res = y - fit; s = 1.4826*np.median(np.abs(res - np.median(res)))
        keep = np.abs(res) < 5*s
        if keep.sum() > 500 and keep.sum() < len(y):
            Xw, be, _, _, c = harmonic_fit(th[keep], y[keep], None if ex is None else ex[keep])
            fit = A @ c; res = y - fit
        Xe, *_ = harmonic_fit(th[keep], v["eps"].values[keep])
        fitted.loc[v.index] = fit - c[0]
        ct = c.copy(); ct[0] = 0.0
        if ex is not None: ct[-1] = 0.0
        tide_only.loc[v.index] = A @ ct
        row = dict(t_mid=w.index[0] + step/2, n=int(keep.sum()), baro_coef=be,
                   rms_before=float(np.std(y[keep])), rms_after=float(np.std(res[keep])),
                   noise_D=Xw["_qD"], noise_S=Xw["_qS"])
        for k in TIDE_CONST:
            row[f"w_{k}"] = Xw[k]; row[f"e_{k}"] = Xe[k]
        rows.append(row)
    W = pd.DataFrame(rows)
    print(f"{len(W)} windows of {TIDE_WINDOW_D:.0f} d fitted")
    return W, fitted, tide_only


def pooled_response(xw, xe):
    """Response of the well to CONTRACTION (so 0 deg = confined, undrained), m per unit strain."""
    return np.sum(xw*np.conj(-xe))/np.sum(np.abs(xe)**2)


def tide_response(W, rng=None):
    """Pooled response per constituent with bootstrap ranges and a no-signal test."""
    rng = np.random.default_rng(0) if rng is None else rng; rows = []; boot = {}
    for k, f in TIDE_CONST.items():
        xw = W[f"w_{k}"].values.astype(complex); xe = W[f"e_{k}"].values.astype(complex); n = len(W)
        R = pooled_response(xw, xe)
        ii = rng.integers(0, n, (TIDE_NBOOT, n))
        Rb = np.array([pooled_response(xw[i], xe[i]) for i in ii]); boot[k] = Rb
        dph = np.degrees(np.angle(Rb*np.conj(R)))
        strain_amp = float(np.sqrt(np.mean(np.abs(xe)**2)))
        # noise: the same fit at quiet frequencies beside the tide. Averaged over n windows the
        # noise amplitude is Rayleigh with this scale (m of water level).
        sg = np.sqrt(np.mean(W["noise_D" if 1/f > 18 else "noise_S"].values)/2.0/n)
        amp = abs(R)*strain_amp
        rows.append(dict(constituent=k, period_h=1/f, R=R, amp_m_per_strain=abs(R),
                         amp_lo=np.percentile(np.abs(Rb), 16), amp_hi=np.percentile(np.abs(Rb), 84),
                         phase_deg=np.degrees(np.angle(R)), phase_lo=np.degrees(np.angle(R)) + np.percentile(dph, 16),
                         phase_hi=np.degrees(np.angle(R)) + np.percentile(dph, 84),
                         strain_nstr=strain_amp*1e9, wl_mm=abs(R)*strain_amp*1e3,
                         null95_mm=2.448*sg*1e3, null50_mm=1.177*sg*1e3,
                         p_null=float(np.exp(-amp**2/(2*sg**2))), clean=k in TIDE_CLEAN))
    T = pd.DataFrame(rows); T["detected"] = T["p_null"] < 0.01
    T["S_apparent"] = ALPHA_B/(RHO_G*T["amp_m_per_strain"])            # upper bound on S
    T["S_app_lo"] = ALPHA_B/(RHO_G*T["amp_hi"]); T["S_app_hi"] = ALPHA_B/(RHO_G*T["amp_lo"])
    w = 2*np.pi/(T["period_h"]*3600.0); lead = np.radians(T["phase_deg"])
    okl = (T["phase_deg"] > 2) & (T["phase_deg"] < 88)
    T["tau_h"] = np.where(okl, 1/(w*np.tan(lead))/3600.0, np.nan)
    T["S_leak"] = np.where(okl, T["S_apparent"]*np.cos(lead), np.nan)
    T["S_detect_limit"] = ALPHA_B*T["strain_nstr"]*1e-9/(RHO_G*T["null95_mm"]*1e-3)   # a larger S gives no visible tide
    return T, boot


def drainage_response(w, tau): return 1j*w*tau/(1 + 1j*w*tau)


def tide_leak_fit(T, boot, keys=None):
    """One undrained sensitivity G (m per unit strain) and one drainage time tau for the clean
    constituents together: R(w) = G*F(w). Returns best values and bootstrap ranges."""
    keys = [k for k in (keys or TIDE_CLEAN) if bool(T.set_index("constituent").loc[k, "detected"])]
    if not keys or not any(1/TIDE_CONST[k] > 18 for k in keys) or not any(1/TIDE_CONST[k] < 18 for k in keys):
        if keys: print("drainage fit needs a diurnal and a semidiurnal line; only", keys, "detected")
        if not keys: return None
    Ti = T.set_index("constituent"); w = np.array([2*np.pi/(Ti.loc[k, "period_h"]*3600) for k in keys])
    sig = np.array([max(np.std(boot[k].real), np.std(boot[k].imag), 1e-12) for k in keys])
    taus = np.logspace(2, 8, 361)
    F = drainage_response(w[None, :], taus[:, None])
    def solve(Rv):
        G = np.maximum((np.conj(F)*Rv[None, :]/sig**2).real.sum(1)/((np.abs(F)**2)/sig**2).sum(1), 0)
        chi = (np.abs(Rv[None, :] - G[:, None]*F)**2/sig**2).sum(1); j = int(np.argmin(chi))
        return G[j], taus[j], chi[j]
    G, tau, chi = solve(np.array([Ti.loc[k, "R"] for k in keys]))
    B = np.array([solve(np.array([boot[k][i] for k in keys]))[:2] for i in range(0, TIDE_NBOOT, 2)])
    out = dict(keys=keys, G=G, tau_s=tau, chi2=chi, n=len(keys),
               G_lo=np.percentile(B[:, 0], 16), G_hi=np.percentile(B[:, 0], 84),
               tau_lo=np.percentile(B[:, 1], 16), tau_hi=np.percentile(B[:, 1], 84))
    out["S"] = ALPHA_B/(RHO_G*G) if G > 0 else np.nan
    out["S_lo"] = ALPHA_B/(RHO_G*out["G_hi"]) if out["G_hi"] > 0 else np.nan
    out["S_hi"] = ALPHA_B/(RHO_G*out["G_lo"]) if out["G_lo"] > 0 else np.inf
    out["edge"] = tau <= taus[1] or tau >= taus[-2]
    return out


# ---------------------------------------------------------------- spectra
def amplitude_spectrum(s):
    """Amplitude spectrum of an hourly series with gaps (gaps set to zero, Hann window)."""
    v = s.values.astype(float); ok = np.isfinite(v); v = np.where(ok, v - np.nanmean(v), 0.0)
    w = np.hanning(len(v)); A = 2*np.abs(np.fft.rfft(v*w))/np.sum(w*ok)
    return np.fft.rfftfreq(len(v), 1/24.0), A                      # cycles per day


def tide_barometric_response(d, tide_only=None, nseg_h=512):
    """Gain and phase of water level against the barometer by frequency (segment-averaged cross
    spectra, hourly data). Phase is relative to the INVERTED barometer: 0 deg and gain BE is the
    classic confined response; positive = the well leads."""
    dd = d[["wl_m", "baro_m"]].copy(); to = tide_only
    if to is not None: dd["wl_m"] = dd["wl_m"] - to.reindex(dd.index).fillna(0.0)      # fitted Earth tide taken out first
    h = dd.resample("1h").mean().interpolate(limit=3)
    if h["baro_m"].notna().sum() < 4*nseg_h: return None
    v = h.values; ok = np.isfinite(v).all(1); w = np.hanning(nseg_h); tt = np.arange(nseg_h)
    Pbb = Pww = 0.0; Pbw = 0.0j; n = 0
    for i in range(0, len(h) - nseg_h, nseg_h//2):
        if not ok[i:i + nseg_h].all(): continue
        seg = v[i:i + nseg_h]
        if np.ptp(seg[:, 0]) > 1.0: continue                        # a step or a large drop in the segment
        seg = seg - np.column_stack([np.polyval(np.polyfit(tt, seg[:, j], 1), tt) for j in (0, 1)])
        Wf = np.fft.rfft(seg[:, 0]*w); Bf = np.fft.rfft(seg[:, 1]*w)
        Pbb = Pbb + np.abs(Bf)**2; Pww = Pww + np.abs(Wf)**2; Pbw = Pbw + np.conj(Bf)*Wf; n += 1
    if n < 4: return None
    f = np.fft.rfftfreq(nseg_h, 1/24.0); Hc = Pbw/Pbb; coh = np.abs(Pbw)**2/(Pbb*Pww)
    err = np.sqrt(np.clip(1 - coh, 0, 1)/(2*n*np.clip(coh, 1e-6, 1)))
    out = pd.DataFrame(dict(f_cpd=f, gain=np.abs(Hc), phase_deg=np.degrees(np.angle(-Hc)), coh=coh,
                            rel_err=err, Hre=(-Hc).real, Him=(-Hc).imag))[1:]
    out.attrs["n"] = n
    use = out[(out.f_cpd >= 0.1) & (out.f_cpd <= 6) & (out.coh > 0.3)]
    for fc in (TIDE_CONST[k]*24 for k in TIDE_CLEAN): use = use[np.abs(use.f_cpd - fc) > 0.03]
    fit = None
    if len(use) >= 6:
        w_ = 2*np.pi*use.f_cpd.values/86400.0; Rv = use.Hre.values + 1j*use.Him.values
        sg = np.maximum(use.gain.values*use.rel_err.values, 1e-4); best = (np.inf, 0, 0)
        for tau in np.logspace(2, 8, 241):
            F = drainage_response(w_, tau); G = max((np.conj(F)*Rv/sg**2).real.sum()/((np.abs(F)**2)/sg**2).sum(), 0)
            chi = (np.abs(Rv - G*F)**2/sg**2).sum()
            if chi < best[0]: best = (chi, G, tau)
        flat = (np.abs(Rv - np.sum(Rv/sg**2)/np.sum(1/sg**2))**2/sg**2).sum()
        fit = dict(BE0=best[1], tau_s=best[2], chi2=best[0], chi2_flat=flat, npts=len(use))
    out.attrs["fit"] = fit
    return out

# %%
TIDE_SERIES = pd.read_csv(os.path.join(DATA, "tide_series.csv.gz"), index_col=0)
TIDE_SERIES.index = pd.to_datetime(TIDE_SERIES.index, utc=True, format="ISO8601")
_first = TIDE_SERIES["wl_m"][TIDE_SERIES.index > pd.Timestamp("1990-01-01", tz="UTC")].first_valid_index()
_origin = pd.Timestamp("1970-01-01", tz="UTC"); _step = pd.Timedelta(days=TIDE_WINDOW_D)       # the windows are counted from this date
TIDE_SERIES = TIDE_SERIES.loc[_origin + _step*int((_first - _origin)/_step):TIDE_SERIES["wl_m"].last_valid_index()]
_strain_file = os.path.join(DATA, "tide_strain.csv.gz")       # the theoretical strain, saved because the ephemeris takes minutes
if os.path.exists(_strain_file):
    _e = pd.read_csv(_strain_file, index_col=0)["eps"]; _e.index = pd.to_datetime(_e.index, utc=True, format="ISO8601")
    _saved_strain = _e; tide_volume_strain_computed = tide_volume_strain
    def tide_volume_strain(index, **kw):
        return _saved_strain.reindex(pd.DatetimeIndex(index))
TIDE_H, _have_baro = tide_prepare(TIDE_SERIES)
TIDE_W, _fitted, TIDE_ONLY = tide_window_fits(TIDE_H, _have_baro)
TIDE_T, TIDE_BOOT = tide_response(TIDE_W)
TIDE_LEAK = tide_leak_fit(TIDE_T, TIDE_BOOT)
TIDE_BARO = tide_barometric_response(TIDE_SERIES, TIDE_ONLY)
print(TIDE_T[["constituent", "period_h", "amp_m_per_strain", "phase_deg", "wl_mm", "detected", "S_apparent"]].round(3).to_string(index=False))
print(f"drainage fit to {TIDE_LEAK['keys']}: S = {TIDE_LEAK['S']:.1e} /Pa, drainage time {TIDE_LEAK['tau_s']/3600:.1f} h")

# %% [markdown]
# ## Figure S3. Spectra near the diurnal and semidiurnal tides

# %%
def figure_s3():
    H = TIDE_H; hh = H[["wl_m", "baro_m", "eps"]].resample("1h").mean(); Ti = TIDE_T.set_index("constituent")
    rows = [("wl_m", "water level (mm)", 1e3), ("baro_m", "barometer (mm of water)", 1e3), ("eps", "tidal volume strain (nanostrain)", 1e9)]
    fig, ax = plt.subplots(3, 2, figsize=(10, 7.5), sharex="col")
    bands = ((0.86, 1.08), (1.86, 2.08)); marks = ((1e-10, "v", "S = 10$^{-10}$ Pa$^{-1}$"), (1e-9, "^", "S = 10$^{-9}$ Pa$^{-1}$"))
    for i, (col, lab, sc) in enumerate(rows):
        f, A = amplitude_spectrum(hh[col]); A = A*sc
        for j, (f0, f1) in enumerate(bands):
            m = (f >= f0) & (f <= f1); a = ax[i, j]; a.plot(f[m], A[m], color="k", lw=0.8)
            lines = [k for k in TIDE_CONST if f0 < TIDE_CONST[k]*24 < f1]; quiet = m.copy()
            for k in lines: quiet &= np.abs(f - TIDE_CONST[k]*24) > 0.012
            if col != "eps": a.axhline(np.median(A[quiet]), color="0.5", ls="--", lw=0.8)
            for k in lines:
                fk = TIDE_CONST[k]*24; a.axvline(fk, color="0.75", lw=0.6, zorder=0)
                if i == 0: a.text(fk, 1.02, k, transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=9)
                if col == "wl_m" and k in TIDE_CLEAN:              # where an undrained tide would sit
                    for S_, mk, lb in marks:
                        y = Ti.loc[k, "strain_nstr"]*1e-9*ALPHA_B/(S_*RHO_G)*1e3
                        a.plot(fk, y, mk, mfc="none", mec="k", ms=7)
                        if k in ("O1", "M2"): a.text(fk + 0.006, y, lb, fontsize=7.5, va="center")
            a.set_ylim(0, None); a.tick_params(labelsize=8)
            if j == 0: a.set_ylabel(lab, fontsize=9)
            if i == 2: a.set_xlabel("frequency (cycles per day)")
    ax[1, 1].text(0.98, 0.9, "dashed: median between the tidal lines (noise)", transform=ax[1, 1].transAxes, ha="right", fontsize=7.5, color="0.35")
    for a, s in zip(ax.ravel(), "abcdef"): a.text(0.015, 0.9, s, transform=a.transAxes, fontsize=11)
    fig.tight_layout(); save(fig, "FigureS03.png")

figure_s3()

# %% [markdown]
# ## Figure S4. Response of the water level to atmospheric pressure

# %%
def figure_s4():
    H, d, B, W = TIDE_H, TIDE_SERIES, TIDE_BARO, TIDE_W
    fig = plt.figure(figsize=(10, 7.5)); gs = fig.add_gridspec(3, 1, height_ratios=(1.25, 1, 1), hspace=0.3)
    a = fig.add_subplot(gs[0])
    best = W.assign(gain=W["rms_before"] - W["rms_after"]).sort_values("gain", ascending=False)
    t0 = best.iloc[len(best)//4]["t_mid"] - pd.Timedelta(days=6)
    w = H.loc[t0:t0 + pd.Timedelta(days=12)]; be = np.nanmedian(W["baro_coef"])
    a.plot(w.index, (w["wl_m"] - w["wl_m"].mean())*1e3, color="k", lw=0.9, label="water level")
    a.plot(w.index, be*(w["baro_m"] - w["baro_m"].mean())*1e3, color="0.55", lw=1.6, label=f"barometer × {be:.2f}")
    Rm = np.nanmedian(TIDE_T.loc[TIDE_T["clean"], "amp_m_per_strain"])
    a.plot(w.index, -Rm*(w["eps"] - w["eps"].mean())*1e3, color="k", lw=0.8, ls=":", label="tidal contraction × fitted response")
    a.set_ylabel("mm"); a.legend(fontsize=8, frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1.0, 1.0)); a.tick_params(labelsize=8)
    m = (B.f_cpd >= 0.05) & (B.f_cpd <= 8); good = m & (B.coh > 0.3); fit = B.attrs.get("fit"); weak = m & ~good
    b = fig.add_subplot(gs[1]); c = fig.add_subplot(gs[2], sharex=b)
    b.plot(B.f_cpd[weak], B.gain[weak], ".", color="0.8", ms=3, label="coherence under 0.3")
    from matplotlib.colors import LinearSegmentedColormap
    grays = LinearSegmentedColormap.from_list("grays", plt.cm.Greys(np.linspace(0.3, 1, 256)))
    b.scatter(B.f_cpd[good], B.gain[good], c=B.coh[good], cmap=grays, vmin=0, vmax=1, s=16, edgecolor="none")
    sc = c.scatter(B.f_cpd[good], B.phase_deg[good], c=B.coh[good], cmap=grays, vmin=0, vmax=1, s=14, edgecolor="none")
    if fit and fit["BE0"] > 0:
        ff = np.logspace(np.log10(0.05), np.log10(8), 200); F = fit["BE0"]*drainage_response(2*np.pi*ff/86400, fit["tau_s"])
        b.plot(ff, np.abs(F), "k-", lw=1, label=f"drainage: gain {fit['BE0']:.2f} when undrained, drainage time {fit['tau_s']/3600:.1f} h")
        c.plot(ff, np.degrees(np.angle(F)), "k-", lw=1)
    b.legend(fontsize=8, frameon=False)
    for k in TIDE_CONST:
        for x in (b, c): x.axvline(TIDE_CONST[k]*24, color="0.8", lw=0.6, zorder=0)
    b.set_xscale("log"); b.set_ylabel("gain (m of water level\nper m of barometer)", fontsize=9); b.set_ylim(0, None)
    c.set_ylabel("phase against the inverted\nbarometer (°); positive: well leads", fontsize=9); c.axhline(0, color="0.5", lw=0.6)
    c.set_xlabel("frequency (cycles per day)"); c.set_ylim(-90, 90)
    fig.colorbar(sc, ax=[b, c], label="coherence", fraction=0.025, pad=0.02)
    for x, s in zip((a, b, c), "abc"): x.set_title(s, loc="left", fontsize=11)
    save(fig, "FigureS04.png")

figure_s4()

# %% [markdown]
# ## Figure S5. The tidal response and the storage it allows

# %%
def figure_s5():
    T, boot, W, leak = TIDE_T, TIDE_BOOT, TIDE_W, TIDE_LEAK
    fig = plt.figure(figsize=(11, 8)); gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.28); Ti = T.set_index("constituent")
    sub = gs[0, 0].subgridspec(2, 1, hspace=0.08); a = fig.add_subplot(sub[0]); a2 = fig.add_subplot(sub[1], sharex=a)
    for i, (k, r) in enumerate(Ti.iterrows()):
        fc = "k" if r["clean"] else "w"; al = 1.0 if r["detected"] else 0.3
        a.errorbar(i, r["amp_m_per_strain"]/1e5, yerr=[[(r["amp_m_per_strain"] - r["amp_lo"])/1e5], [(r["amp_hi"] - r["amp_m_per_strain"])/1e5]],
                   fmt="o", mfc=fc, mec="k", ecolor="k", ms=7, capsize=3, alpha=al)
        if r["detected"]:
            a2.errorbar(i, r["phase_deg"], yerr=[[r["phase_deg"] - r["phase_lo"]], [r["phase_hi"] - r["phase_deg"]]], fmt="o", mfc=fc, mec="k", ecolor="k", ms=7, capsize=3)
        F = leak["G"]*drainage_response(2*np.pi/(r["period_h"]*3600), leak["tau_s"])
        a.plot(i + 0.22, abs(F)/1e5, "_", color="k", ms=14, mew=1.5); a2.plot(i + 0.22, np.degrees(np.angle(F)), "_", color="k", ms=14, mew=1.5)
    a2.set_xticks(range(len(Ti))); a2.set_xticklabels([f"{k}\n{Ti.loc[k, 'period_h']:.1f} h" for k in Ti.index], fontsize=8)
    plt.setp(a.get_xticklabels(), visible=False); a.set_xlim(-0.5, len(Ti) - 0.3)
    a.set_ylabel("water level per unit\ncontraction (10⁵ m)", fontsize=9); a.set_ylim(0, None)
    a2.set_ylabel("phase (°)\npositive: well leads", fontsize=9); a2.axhline(0, color="0.7", lw=0.6)
    lo_, hi_ = a2.get_ylim(); a2.set_ylim(min(lo_, -10), max(hi_, 10))
    from matplotlib.lines import Line2D
    a.legend(handles=[Line2D([], [], marker="o", mfc="k", mec="k", ls="", label="no atmospheric tide"),
                      Line2D([], [], marker="o", mfc="w", mec="k", ls="", label="atmospheric tide at this period"),
                      Line2D([], [], marker="_", color="k", ls="", ms=12, mew=1.5, label="drainage model")], fontsize=7.5, frameon=False, loc="upper right")
    b = fig.add_subplot(gs[0, 1]); b2 = b.twinx(); k = "M2"; nrun = 6
    xw = W[f"w_{k}"].values.astype(complex); xe = W[f"e_{k}"].values.astype(complex); tm = pd.DatetimeIndex(W["t_mid"])
    b.plot(tm, np.abs(xw*np.conj(-xe)/np.abs(xe)**2)/1e5, ".", color="0.75", ms=4)
    Rr = np.array([pooled_response(xw[i:i + nrun], xe[i:i + nrun]) for i in range(len(W) - nrun + 1)])
    tr = tm[nrun//2: nrun//2 + len(Rr)]; gap = np.r_[False, np.diff(tm[:len(Rr)].values).astype("timedelta64[D]").astype(int) > 3*TIDE_WINDOW_D]
    A_ = np.abs(Rr)/1e5; P_ = np.degrees(np.angle(Rr)); A_[gap] = np.nan; P_[gap] = np.nan
    b.plot(tr, A_, "k-", lw=1.2); b2.plot(tr, P_, color="0.5", lw=1.0, ls="--")
    for name, day in TIDE_MARK_EVENTS.items():
        td = pd.Timestamp(day, tz="UTC")
        if tm.min() < td < tm.max():
            b.axvline(td, color="k", lw=0.6, ls=":"); b.text(td, 0.98, " " + name, transform=b.get_xaxis_transform(), rotation=90, va="top", fontsize=7)
    b.set_ylabel("M2 response (10⁵ m), black"); b2.set_ylabel("M2 phase lead (°), gray dashed"); b2.set_ylim(-90, 90); b.set_ylim(0, None); b.tick_params(labelsize=8)
    import matplotlib.dates as mdates
    loc = mdates.AutoDateLocator(maxticks=7); b.xaxis.set_major_locator(loc); b.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    c = fig.add_subplot(gs[1, 0])
    for k_, col in (("M2", "k"), ("O1", "0.55")):
        Rb = boot[k_]/1e5; c.plot(Rb.real[::4], Rb.imag[::4], ".", color=col, ms=2, alpha=0.4)
        R = Ti.loc[k_, "R"]/1e5; c.plot([0, R.real], [0, R.imag], color=col, lw=1.5); c.text(R.real*1.1, R.imag*1.1 + (0.02 if k_ == "M2" else -0.07), k_, color=col, fontsize=9)
    lim = 1.3*max(abs(Ti.loc["M2", "R"]), abs(Ti.loc["O1", "R"]))/1e5
    c.set_xlim(-lim, lim); c.set_ylim(-lim, lim); c.set_aspect("equal"); c.axhline(0, color="0.8", lw=0.6); c.axvline(0, color="0.8", lw=0.6)
    c.set_xlabel("in phase with contraction (10⁵ m)"); c.set_ylabel("a quarter cycle ahead (10⁵ m)")
    # d) storage: what the tides allow against what the Ridgecrest fit accepts
    d = fig.add_subplot(gs[1, 1]); F = fits("model_fit.csv"); acc = F[F["accepted"].astype(bool)]; y = 0
    def row(lo, hi, text, mark=None, right=False, **kw):
        nonlocal y
        d.plot([lo, hi], [y, y], **kw)
        if mark is not None: d.plot(mark[0], y, mark[1], color="k", ms=mark[2], mew=2)
        d.text(8e-8 if right else 1.2e-11, y - (0.32 if not right else 0.36), text, fontsize=8, va="center", ha="right" if right else "left"); y += 1
    r_ = CONST["MODEL_FIT_RANGES"]["S"]
    row(r_[0], r_[1], "range searched", right=True, color="0.8", lw=7, solid_capstyle="butt")
    row(acc["S"].min(), acc["S"].max(), "accepted by the Ridgecrest fit (tick: Table 2)", mark=(TABLE2["S"], "|", 14), right=True, color="0.45", lw=7, solid_capstyle="butt")
    for k_ in TIDE_CLEAN:
        r = Ti.loc[k_]
        if r["detected"]:
            d.annotate("", xy=(r["S_apparent"]/8, y), xytext=(r["S_apparent"], y), arrowprops=dict(arrowstyle="->", color="k"))
            row(r["S_app_lo"], r["S_app_hi"], f"{k_}: upper bound", mark=(r["S_apparent"], "<", 8), color="k", lw=1.5)
        else:
            row(r["S_detect_limit"], r["S_detect_limit"], f"{k_} not detected", mark=(r["S_detect_limit"], "x", 8), color="k")
    hi = leak["S_hi"] if np.isfinite(leak["S_hi"]) else leak["S"]*30
    row(leak["S_lo"], hi, "tides with drainage", mark=(leak["S"], "o", 8), color="k", lw=3)
    d.set_xscale("log"); d.set_yticks([]); d.set_ylim(-0.75, y - 0.5); d.invert_yaxis(); d.set_xlim(1e-11, 1e-7)
    d.set_xlabel("aquifer storage S (Pa$^{-1}$)"); d.grid(axis="x", color="0.9", lw=0.5)
    for x, s in zip((a, b, c, d), "abcd"): x.set_title(s, loc="left", fontsize=11)
    save(fig, "FigureS05.png")

figure_s5()

# %% [markdown]
# ## Text S3. How well the parameters are determined (Figures S6 to S8)
# The saved search for the Ridgecrest record: every parameter set tried, with its misfit. Values are drawn
# for L = 10 m and the hot-water viscosity (Table 2).

# %%
ACCEPT = float(CONST["MODEL_ACCEPT"])        # sets with a misfit within this factor of the best count as fitting equally well
L_SEARCH, MU_SEARCH = float(CONST["MODEL_P"]["L"]), float(CONST["MODEL_P"]["mu"])     # the search was run for L = 1 m and μ = 10⁻³ Pa s

def reported(tab):
    """A table of searched sets converted to the reported L and viscosity. A solution for one L is a solution
    for any other with k0 scaled by (L/L')², and l by L/L'; the viscosity enters only through k/μ."""
    t = tab.copy(); f = TABLE2["L"]/L_SEARCH
    t["k0"] = t["k0"]*f**2*TABLE2["mu"]/MU_SEARCH; t["l"] = t["l"]*f
    return t.rename(columns={"K_f": "inv_beta"})

def to_params(row):
    """One row of a search table (reported units) as model parameters."""
    return dict(TABLE2, k0=float(row["k0"]), S=float(row["S"]), inv_beta=float(row["inv_beta"]), l=float(row["l"]), A=float(row["A"]))

CORNER = (("k0", "log₁₀ k₀ (m²)", True), ("A_eps0", "Aε₀", False), ("inv_beta", "log₁₀ 1/β (Pa)", True),
          ("l", "log₁₀ l (m)", True), ("S", "log₁₀ S (Pa⁻¹)", True))

def figure_s6():
    tab = reported(fits("model_fit.csv")).sort_values("L1").reset_index(drop=True); L0 = float(tab["L1"].iloc[0])
    X = {k: (np.log10(tab[k]) if lg else tab[k]).to_numpy() for k, _, lg in CORNER}
    near = (tab["L1"] <= 2.0*L0).to_numpy(); acc = (tab["L1"] <= ACCEPT*L0).to_numpy(); order = np.argsort(-tab["L1"].to_numpy())
    n = len(CORNER); fig, ax = plt.subplots(n, n, figsize=(2.5*n, 2.4*n))
    for i, (ki, li, _) in enumerate(CORNER):
        for j, (kj, lj, _) in enumerate(CORNER):
            a = ax[i, j]
            if j > i: a.axis("off"); continue
            if i == j:
                x = X[ki]; edges = np.linspace(np.nanmin(x), np.nanmax(x), 26); mid = 0.5*(edges[:-1] + edges[1:])
                idx = np.clip(np.digitize(x, edges) - 1, 0, len(mid) - 1)
                prof = np.array([tab["L1"].to_numpy()[idx == b].min() if (idx == b).any() else np.nan for b in range(len(mid))])
                a.step(mid, prof, where="mid", color="k", lw=1.2); a.axhline(ACCEPT*L0, color="0.4", ls="--", lw=0.8)
                lo_, hi_ = float(np.nanmin(x[acc])), float(np.nanmax(x[acc]))
                a.axvspan(lo_, hi_, color="0.85", lw=0, zorder=0); a.axvline(x[0], color="k", lw=0.8)
                a.set_ylim(L0*0.9, min(np.nanmax(prof), 4*L0)); a.set_yticks([])
                a.set_title(f"{li.split(' (')[0]} = {x[0]:.2f}\n({lo_:.2f} to {hi_:.2f})", fontsize=8)
            else:
                a.scatter(X[kj][~near], X[ki][~near], s=3, color="0.82", lw=0, rasterized=True)
                o = order[near[order]]
                sc = a.scatter(X[kj][o], X[ki][o], s=12, c=tab["L1"].to_numpy()[o], cmap="viridis_r", vmin=L0, vmax=2*L0, lw=0, rasterized=True)
                a.scatter(X[kj][acc], X[ki][acc], s=26, facecolors="none", edgecolors="k", lw=0.5)
                a.plot(X[kj][0], X[ki][0], "*", color="w", mec="k", ms=12)
            if i == n - 1: a.set_xlabel(lj, fontsize=9)
            else: a.set_xticklabels([])
            if j == 0 and i > 0: a.set_ylabel(li, fontsize=9)
            elif i != j: a.set_yticklabels([])
            a.tick_params(labelsize=7)
    cax = fig.add_axes([0.62, 0.80, 0.25, 0.015]); cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label("misfit (m)", fontsize=8); cb.ax.tick_params(labelsize=7)
    fig.text(0.62, 0.72, f"Colored: within 2× of the best misfit.\nRinged: within {ACCEPT:g}×. Star: best.\n"
             "Diagonal: best misfit reached at each value.\nGray band: values the record allows\n"
             f"(misfit within {ACCEPT:g}× of the best).", fontsize=8, va="top")
    fig.subplots_adjust(wspace=0.08, hspace=0.08); save(fig, "FigureS06.png")

figure_s6()

# %% [markdown]
# ## Figure S7. Six earthquakes fitted with one parameter set

# %%
JOINT = fits("model_joint.csv")                                    # the six earthquakes and their own best misfits
_x = json.load(open(os.path.join(DATA, "fits", "joint.json")))["x"]   # log₁₀ of k0, A, 1/β, l, S for the shared set (search units)
P_SHARED = to_params(reported(pd.DataFrame([dict(k0=10**_x[0], A=10**_x[1], K_f=10**_x[2], l=10**_x[3], S=10**_x[4])])).iloc[0])

def own_fit(event_id):
    """The saved search for one earthquake fitted by itself (reported units, best first)."""
    return reported(fits(os.path.join("own", event_id.replace(":", "_") + ".csv"))).sort_values("L1").reset_index(drop=True)

def figure_s7():
    n = len(JOINT); nc = 3; nr = int(np.ceil(n/nc)); keys = [("k0", "log₁₀ k₀ (m²)"), ("A", "log₁₀ A"), ("inv_beta", "log₁₀ 1/β (Pa)"), ("l", "log₁₀ l (m)"), ("S", "log₁₀ S (Pa⁻¹)")]
    fig = plt.figure(figsize=(13, 2.6*nr + 3.4))
    gs = fig.add_gridspec(nr + 1, 5, height_ratios=[2.6]*nr + [3.0], hspace=0.55, wspace=0.12)
    top = fig.add_gridspec(nr + 1, nc, height_ratios=[2.6]*nr + [3.0], hspace=0.55, wspace=0.25)
    recs = [load_record(e) for e in JOINT["event_id"]]; tabs = [own_fit(e) for e in JOINT["event_id"]]; ratios = []
    for j, (rec, tab, name) in enumerate(zip(recs, tabs, JOINT["event"])):
        a = fig.add_subplot(top[j // nc, j % nc]); w = (rec["obs_t"] >= -5) & (rec["obs_t"] <= 60)
        a.plot(rec["obs_t"][w], rec["obs_h"][w], ".", color="0.55", ms=2.5, label="recorded")
        h_own = as_recorded(rec, model_water_level(rec, to_params(tab.iloc[0]))); h_sh = as_recorded(rec, model_water_level(rec, P_SHARED))
        a.plot(rec["obs_t"][w], h_own[w], color="0.25", lw=0.9, ls="--", label="own best fit")
        a.plot(rec["obs_t"][w], h_sh[w], color="k", lw=1.3, label="shared set")
        ratios.append(misfit(rec, h_sh)/misfit(rec, h_own))
        a.text(0.97, 0.06, f"{name}\nshared misfit {JOINT['joint_ratio'].iloc[j]:.1f}× the best for this record", transform=a.transAxes, ha="right", fontsize=8)
        a.set_title("abcdef"[j], loc="left", fontsize=11); a.tick_params(labelsize=7); a.set_xlim(-5, 60)
        if j % nc == 0: a.set_ylabel("water level (m)", fontsize=8)
        if j == 0: a.legend(fontsize=7, frameon=False, loc="upper right")
        if j // nc == nr - 1: a.set_xlabel("minutes after the Rayleigh arrival", fontsize=8)
    for i, (k, lab) in enumerate(keys):
        a = fig.add_subplot(gs[nr, i]); y = np.arange(n)[::-1]
        for yi, tab in zip(y, tabs):
            acc = tab[tab["L1"] <= ACCEPT*tab["L1"].iloc[0]]; v = np.log10(acc[k])
            a.plot([v.min(), v.max()], [yi, yi], color="0.7", lw=4, solid_capstyle="butt"); a.plot(np.log10(tab[k].iloc[0]), yi, "o", color="w", mec="k", ms=5)
        a.axvline(np.log10(P_SHARED[k]), color="k", lw=1.2); a.set_xlabel(lab, fontsize=8); a.tick_params(labelsize=7); a.set_ylim(-0.6, n - 0.4)
        a.set_yticks(y); a.set_yticklabels(list(JOINT["event"]) if i == 0 else [], fontsize=7)
        if i == 0: a.set_title("g", loc="left", fontsize=11)
    save(fig, "FigureS07.png"); return ratios

JOINT_RATIOS = figure_s7(); print("shared-set misfit ÷ misfit of the own best fit:", np.round(JOINT_RATIOS, 2))

# %% [markdown]
# ## Figure S8. What has to vary between earthquakes

# %%
def figure_s8():
    free = fits("model_joint_free.csv"); f_ = TABLE2["L"]/L_SEARCH
    keys = [k for k in ("k0", "A", "K_f", "l", "S") if k in set(free["param"])]; names = dict(k0="k₀", A="A", K_f="1/β", l="l", S="S")
    M = np.c_[JOINT["joint_ratio"].values, np.column_stack([free[free.param == k].set_index("event_id")["ratio"].reindex(JOINT["event_id"]).values for k in keys])]
    fig, ax = plt.subplots(1, 5, figsize=(15, 3.6), gridspec_kw=dict(width_ratios=[1.6, 1, 1, 1, 1])); a = ax[0]
    for row in M: a.plot(range(M.shape[1]), row, "-o", color="0.6", ms=3, lw=0.7)
    a.plot(range(M.shape[1]), M.mean(0), "-s", color="k", ms=6, lw=1.5); a.axhline(1, color="k", lw=0.6, ls=":")
    a.set_xticks(range(M.shape[1])); a.set_xticklabels(["shared"] + [f"{names[k]} free" for k in keys], fontsize=8, rotation=30)
    a.set_ylabel("misfit ÷ best misfit for that record", fontsize=8); a.tick_params(labelsize=7)
    f = free[free.param == "A"].set_index("event_id").reindex(JOINT["event_id"]); t = pd.to_datetime(JOINT["event"].str[:10])
    cov = (("date", (t.dt.year + t.dt.dayofyear/365.25).values), ("back azimuth (°)", JOINT["back_azimuth"].values),
           ("peak strain (µε)", JOINT["peak_strain"].values*1e6), ("dominant period (s)", JOINT["period_s"].values))
    for a, (lab, x) in zip(ax[1:], cov):
        a.plot(x, f["log10_value"].values, "o", color="k", ms=5); a.axhline(f["log10_joint"].iloc[0], color="0.5", lw=0.8, ls="--")
        for xi, yi, nm in zip(x, f["log10_value"].values, JOINT["event"]): a.annotate(nm[:4], (xi, yi), xytext=(3, 3), textcoords="offset points", fontsize=6, color="0.4")
        if "peak strain" in lab: a.set_xscale("log")
        a.set_xlabel(lab, fontsize=8); a.tick_params(labelsize=7)
    ax[1].set_ylabel("log₁₀ A (freed)", fontsize=8)
    for a, s in zip(ax, "abcde"): a.set_title(s, loc="left", fontsize=11)
    fig.tight_layout(); save(fig, "FigureS08.png")

figure_s8()

# %% [markdown]
# ## Text S4. Other earthquakes (Figure S9)
# The model with the Table 2 parameters, unchanged, driven by the strain of each of the 30 largest verified
# drops on the high-frequency record.

# %%
M7 = EVENTS[(EVENTS["mag"] >= 7) & (EVENTS["time"] >= CONST["PAPER_START"]) & (EVENTS["time"] < CONST["PAPER_END"])]
VERIFIED = M7[M7["responder"].astype(bool) & M7["is_highrate"].astype(bool)]            # verified drop on the high-frequency record
NO_DROP = M7[~M7["responder"].astype(bool) & M7["is_highrate"].astype(bool)]            # high-frequency record, no drop found
TABLE1 = fits("Table1_paper.csv")
TABLE1_NUMBER = {pd.Timestamp(t, tz="UTC"): int(r) for t, r in zip(TABLE1["date_time_utc"], TABLE1["rank"])}

def table1_number(time):
    for t, r in TABLE1_NUMBER.items():
        if abs((time - t).total_seconds()) < 120: return r
    return None

def running_mean(y, n):
    """Centered running mean over n samples (the window shrinks at the ends)."""
    y = np.asarray(y, float); cs = np.cumsum(np.r_[0.0, y]); i = np.arange(len(y))
    lo = np.maximum(i - n//2, 0); hi = np.minimum(i + n//2 + 1, len(y)); return (cs[hi] - cs[lo])/(hi - lo)

def net_change(y, dt, win_s=120.0):
    """A pressure or level with the oscillation removed: two passes of a running mean over win_s."""
    n = max(int(win_s/dt), 1); return running_mean(running_mean(y, n), n)

def strain_at_depth(eps, dt, z_km, c=3500.0):
    """Strain history at depth z_km. The dilatation of a Rayleigh wave in a uniform half-space (Poisson solid)
    decays as exp(−0.8475 · 2πf z/c), so short periods decay faster."""
    E = np.fft.rfft(np.asarray(eps, float)); f = np.fft.rfftfreq(len(eps), dt)
    return np.fft.irfft(E*np.exp(-0.8475*2*np.pi*f*(z_km*1e3)/c), n=len(eps))

def model_all_events(p, depth_km=float(CONST["MODEL_DEPTH_KM"])):
    rows = []
    for eid in fits("model_vs_obs.csv")["event_id"]:
        rec = load_record(eid); r = model_run(rec["eps"], rec["dt"], p); h = r["P_x"][p["L"]]/p["rho_g"]
        deep = model_run(strain_at_depth(rec["eps"], rec["dt"], depth_km), rec["dt"], p)["P_f"]
        rows.append(dict(event_id=eid, time=rec["row"]["time"], mag=float(rec["row"]["mag"]), eps0=float(np.abs(rec["eps"]).max()),
                         obs_drop_m=float(rec["row"]["drop"]), model_drop_m=drop_as_recorded(rec, h),
                         fracture_rise_m=float(cycle_mean(r["P_f"]/p["rho_g"], 60.0/rec["dt"]).max()),
                         fault_rise_kPa=float(net_change(deep, rec["dt"]).max()/1e3)))
    return pd.DataFrame(rows)

def prediction_summary(T):
    T = T.sort_values("obs_drop_m", ascending=False); r = (T["model_drop_m"]/T["obs_drop_m"]).values; top = r[:15]
    return (f"15 largest drops: {((top < 2) & (top > 0.5)).sum()} within a factor of 2, overpredicted by {np.round(top[top >= 2], 1).tolist()}, "
            f"underpredicted by {np.round(1/top[top <= 0.5], 1).tolist()}; all {len(r)}: {((r < 2) & (r > 0.5)).sum()} within a factor of 2, "
            f"{(r <= 0.5).sum()} underpredicted; typical factor {10**np.sqrt(np.mean(np.log10(r)**2)):.1f}")

def power_law_left_out(T):
    """Typical factor by which a power law in peak strain, fitted by least squares with each earthquake left out in turn, misses the drops."""
    x, y = np.log10(T["eps0"].values), np.log10(T["obs_drop_m"].values); e = []
    for i in range(len(x)):
        k = np.arange(len(x)) != i; e.append(np.polyval(np.polyfit(x[k], y[k], 1), x[i]) - y[i])
    return float(10**np.sqrt(np.mean(np.square(e))))

MODELED = model_all_events(P_BEST)
print(prediction_summary(MODELED)); print(f"power law in peak strain, each earthquake left out: typical factor {power_law_left_out(MODELED):.1f}")

def figure_s9():
    T = MODELED; lo = WL_FLOOR; fig, (a, b, c) = plt.subplots(1, 3, figsize=(17, 5)); blue, red = "#3b78c4", "#c0392b"
    below = T["model_drop_m"] < lo; hi_ = max(T["obs_drop_m"].max(), T["model_drop_m"].max())*2
    a.loglog(T.loc[~below, "obs_drop_m"], T.loc[~below, "model_drop_m"], "o", color=blue, mec="k", mew=0.4)
    if below.any(): a.loglog(T.loc[below, "obs_drop_m"], np.full(int(below.sum()), lo*1.08), "v", mfc="none", mec=blue)
    a.plot([lo, hi_], [lo, hi_], color="k", lw=0.8); a.set_xlim(0.05, hi_); a.set_ylim(lo, hi_)
    for _, r in T.iterrows():
        n = table1_number(r["time"])
        if n: a.annotate(str(n), (r["obs_drop_m"], max(r["model_drop_m"], lo*1.08)), fontsize=7, xytext=(4, 3), textcoords="offset points")
    a.set_xlabel("observed drop (m)"); a.set_ylabel("modeled drop as the gauge would record it (m)")
    # b) against peak strain. Earthquakes without a model run have no strain history; their peak strain is the peak velocity
    # (0.01-0.1 Hz) times the median ratio of strain to velocity of the modeled ones.
    k = float((T.set_index("event_id")["eps0"]/EVENTS.set_index("event_id")["PGV_band"].reindex(T["event_id"])).median())
    rest = VERIFIED[~VERIFIED["event_id"].isin(T["event_id"])]; nd = NO_DROP[NO_DROP["PGV_band"] > 0]
    floor = float(VERIFIED["drop"].min())
    b.loglog(k*nd["PGV_band"]*1e6, np.full(len(nd), floor), "v", mfc="none", mec="k", ms=5, mew=0.7)
    b.loglog(k*rest["PGV_band"]*1e6, rest["drop"], "o", color="k", ms=4); b.loglog(T["eps0"]*1e6, T["obs_drop_m"], "o", color="k", ms=4)
    b.loglog(T.loc[~below, "eps0"]*1e6, T.loc[~below, "model_drop_m"], "s", color=blue, ms=4)
    b.loglog(T["eps0"]*1e6, T["fracture_rise_m"].where(T["fracture_rise_m"] >= lo), "^", color=red, ms=4)
    x0, x1 = b.get_xlim(); y0, y1 = b.get_ylim(); b.set_xlim(x0, x1); b.set_ylim(y0, y1)
    rot = np.degrees(np.arctan2(np.log10(y1/y0)/5.0, np.log10(x1/x0)/5.4))*1.0       # one rotation for every label: a slope of one on this panel
    for txt, col, fx, fy in (("modeled rise in fracture pressure", red, 0.40, 0.74), ("observed water-level drop", "k", 0.33, 0.47),
                             ("modeled water-level drop", blue, 0.84, 0.30)):
        b.text(fx, fy, txt, color=col, rotation=rot, transform=b.transAxes, fontsize=8.5, ha="center", va="center", rotation_mode="anchor")
    b.text(0.03, 0.085, "no response", color="k", transform=b.transAxes, fontsize=8.5)
    b.set_xlabel("peak strain (microstrain)"); b.set_ylabel("meters of water")
    # c) pressure in a fault zone at depth, and what the local catalog shows
    tt = fits("trigger_test_li2021.csv").set_index("name"); kp = T["fault_rise_kPa"].clip(lower=1e-3)
    st = [("onset" if str(tt.loc[e, "onset"]) == "True" else "swarm" if str(tt.loc[e, "swarm_before"]) == "True" else "none")
          if (e in tt.index and str(tt.loc[e, "in_catalog"]) == "True") else "after" for e in T["event_id"]]
    st = np.array(st)
    for key, kw, lab in (("after", dict(marker="o", mfc="none", mec="0.6", ms=6), "after the catalog ends (July 2019)"),
                         ("none", dict(marker="o", mfc="0.55", mec="k", mew=0.3, ms=6), "no increase in earthquake rate"),
                         ("swarm", dict(marker="s", mfc="#e0a030", mec="k", mew=0.4, ms=7), "swarm already under way"),
                         ("onset", dict(marker="*", mfc=red, mec="k", mew=0.4, ms=15), "earthquake rate increased")):
        m = st == key
        if m.any(): c.loglog(T.loc[m, "obs_drop_m"], kp[m], ls="", label=lab, **kw)
    for _, r in T[st == "onset"].iterrows():
        n = table1_number(r["time"]); c.annotate(str(n) if n else str(r["time"])[:10], (r["obs_drop_m"], max(r["fault_rise_kPa"], 1e-3)), fontsize=7, xytext=(-10, 6), textcoords="offset points")
    c.axhline(5.0, color="k", lw=0.8, ls="--"); c.text(0.055, 5.0*1.15, "5 kPa (Brodsky & Prejean, 2005)", fontsize=7)
    c.set_xlim(0.05, 2); c.set_xlabel("observed water-level drop (m)"); c.set_ylabel(f"modeled pressure rise in a fault zone at {CONST['MODEL_DEPTH_KM']:g} km (kPa)")
    c.legend(fontsize=7, frameon=False, loc="lower right")
    for x, s in zip((a, b, c), "abc"): x.set_title(s, loc="left", fontsize=11)
    fig.tight_layout(); save(fig, "FigureS09.png")
    return dict(floor=floor, n_no_drop=len(nd), n_rest=len(rest), status=pd.Series(st).value_counts().to_dict())

print(figure_s9())

# %% [markdown]
# ## Which properties of an earthquake matter for the size of the drop (Figure S10)
# A random forest is fitted to log₁₀(drop) of the 59 verified drops on the high-frequency record, and each
# property is scored by how much the error on held-out earthquakes grows when that property is shuffled
# (permutation importance, 5-fold, repeated with 10 splits). The same is done for the residual about the
# power law in peak ground velocity, without the peak ground velocity. This is a screen for what matters,
# not a model of the response. The forest takes about ten minutes; the saved result is read unless
# RUN_FOREST is True.

# %%
RUN_FOREST = False
FOREST_FEATURES = (("PGV, 0.01–0.1 Hz", "PGV_band", "log"), ("PGV, all frequencies", "PGV_v_all", "log"),
                   ("duration of shaking", "duration_5_95_s", "log"), ("magnitude", "mag", None),
                   ("distance", "distance_km", "log"), ("depth", "depth_km", "log"),
                   ("back azimuth (north)", "back_azimuth", "cos"), ("back azimuth (east)", "back_azimuth", "sin"),
                   ("year", "time", "year"), ("season (cos)", "time", "cosdoy"), ("season (sin)", "time", "sindoy"))

def forest_importance(T, seeds=10):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold
    from sklearn.inspection import permutation_importance
    t = T["time"]; doy = 2*np.pi*t.dt.dayofyear/365.25; cols = {}
    for lab, col, how in FOREST_FEATURES:
        v = pd.to_numeric(T[col], errors="coerce") if col != "time" else None
        cols[lab] = (np.log10(v) if how == "log" else np.cos(np.deg2rad(v)) if how == "cos" else np.sin(np.deg2rad(v)) if how == "sin"
                     else t.dt.year + t.dt.dayofyear/365.25 if how == "year" else np.cos(doy) if how == "cosdoy"
                     else np.sin(doy) if how == "sindoy" else v)
    X = pd.DataFrame(cols); y = np.log10(pd.to_numeric(T["drop"], errors="coerce")); ok = X.notna().all(axis=1) & np.isfinite(y)
    X = X[ok].reset_index(drop=True); y = y[ok].to_numpy(); n = len(y)
    forest = lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=0)
    k0 = FOREST_FEATURES[0][0]; x0 = X[k0].to_numpy(); res = y - np.polyval(np.polyfit(x0, y, 1), x0)    # residual about the least-squares power law
    def score(Xm, yy):
        imp = []; r2 = []
        for sd in range(seeds):
            p = np.empty(len(yy))
            for tr, te in KFold(5, shuffle=True, random_state=sd).split(Xm):
                m = forest().fit(Xm[tr], yy[tr]); p[te] = m.predict(Xm[te])
                imp.append(permutation_importance(m, Xm[te], yy[te], n_repeats=20, random_state=sd, scoring="neg_mean_squared_error").importances_mean)
            r2.append(1 - ((yy - p)**2).sum()/((yy - yy.mean())**2).sum())
        imp = np.array(imp); return imp.mean(0), imp.std(0), float(np.mean(r2)), float(np.std(r2))
    lin = []
    for sd in range(seeds):                                    # the power law alone, held out the same way
        p = np.empty(n)
        for tr, te in KFold(5, shuffle=True, random_state=sd).split(x0):
            p[te] = np.polyval(np.polyfit(x0[tr], y[tr], 1), x0[te])
        lin.append(1 - ((y - p)**2).sum()/((y - y.mean())**2).sum())
    i1, s1, r1, e1 = score(X.to_numpy(), y); Xo = X.drop(columns=[k0]); i2, s2, r2_, e2 = score(Xo.to_numpy(), res)
    out = pd.concat([pd.DataFrame(dict(panel="drop", feature=list(X.columns), importance=i1, sd=s1)),
                     pd.DataFrame(dict(panel="residual", feature=list(Xo.columns), importance=i2, sd=s2))])
    return out, dict(n=n, r2_power_law=float(np.mean(lin)), r2_forest=r1, r2_forest_sd=e1, r2_residual=r2_, r2_residual_sd=e2)

if RUN_FOREST:
    FOREST, FOREST_R2 = forest_importance(VERIFIED)
    FOREST.to_csv(os.path.join(DATA, "fits", "forest.csv"), index=False); json.dump(FOREST_R2, open(os.path.join(DATA, "fits", "forest_r2.json"), "w"))
else:
    FOREST = fits("forest.csv"); FOREST_R2 = json.load(open(os.path.join(DATA, "fits", "forest_r2.json")))
print(FOREST_R2)

def figure_s10():
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a, panel, s in zip(ax, ("drop", "residual"), "ab"):
        F = FOREST[FOREST["panel"] == panel].sort_values("importance")
        a.barh(range(len(F)), F["importance"], xerr=F["sd"], color="0.6", ecolor="k", error_kw=dict(lw=0.8))
        a.set_yticks(range(len(F))); a.set_yticklabels(F["feature"], fontsize=8); a.axvline(0, color="k", lw=0.6)
        a.set_xlabel("increase in held-out squared error when shuffled (log₁₀ units²)", fontsize=8); a.set_title(s, loc="left", fontsize=11)
    fig.tight_layout(); save(fig, "FigureS10.png")

figure_s10()

# %% [markdown]
# ## Which part of the dynamic strain matters (Figures S11 and S12)
# The strain of the main text is Equation 5 with the vertical velocity between 0.01 and 0.1 Hz. Here the three
# components (vertical Z, radial R, transverse T) give two other estimates over 0.01 to 1 Hz: the volumetric
# strain of a plane wave at a free surface, and the strain normal to a vertical fracture of a given strike.

# %%
WAVES_BROAD = (0.01, 1.0); WAVES_STRIKES = np.arange(0, 180, 20); POISSON = 0.25
VOL_FACTOR = (1 - 2*POISSON)/(1 - POISSON)          # volumetric strain ÷ horizontal strain along the path, at a free surface

def bandpass(x, dt, band):
    from scipy.signal import butter, sosfiltfilt
    ny = 0.5/dt; sos = butter(4, [band[0]/ny, min(band[1], 0.45/dt)/ny], btype="band", output="sos"); return sosfiltfilt(sos, x)

def load_waves(event_id):
    """Three-component velocity every 0.1 s, the horizontal slowness p(t) of the wave then arriving (P, S, surface),
    and the phase windows (1 P, 2 S, 3 surface)."""
    z = np.load(os.path.join(DATA, "waves", event_id.replace(":", "_") + ".npz"), allow_pickle=True); return {k: z[k] for k in z.files}

def wave_strains(S, band):
    """Equation 5, the volumetric strain from all waves, and the strain normal to a vertical fracture for each strike.
    For a plane wave of slowness p traveling along the radial direction the strain along the path is −p v_R."""
    vz, vr, vt = (bandpass(S[k], 0.1, band) for k in "ZRT"); p = S["p"]
    out = dict(eq5=strain_from_velocity(vz), vol=VOL_FACTOR*(-p*vr)); prop = (float(S["baz"]) + 180.0) % 360.0
    for s in WAVES_STRIKES:
        th = np.deg2rad((s + 90.0) - prop); out[f"nn{s}"] = -p*(vr*np.cos(th)**2 + vt*np.sin(th)*np.cos(th))
    return out

WAVES = fits("waves_test.csv")        # the model driven by each estimate, for every earthquake with three components (saved runs)
_lr = lambda c: np.log10(WAVES[c].clip(lower=WL_FLOOR/10)/WAVES["obs_drop_m"].clip(lower=WL_FLOOR/10))
STRIKE_SCORE = {int(s): float(np.nanmedian(np.abs(_lr(f"nn{s}_broad")))) for s in WAVES_STRIKES}
BEST_STRIKE = min(STRIKE_SCORE, key=STRIKE_SCORE.get); print("median |log₁₀ model/observed| by strike:", STRIKE_SCORE)

def figure_s11(events=("comcat:nn00570744", "comcat:ak0219neiszm")):
    fig, ax = plt.subplots(3, len(events), figsize=(6.5*len(events), 7.5), squeeze=False); letters = iter("abcdef")
    for j, eid in enumerate(events):
        S = load_waves(eid); rec = load_record(eid)
        tm = (S["t"] - S["t"][0])/6e10 + rec["t"][0]          # minutes since the Rayleigh arrival (the waves file starts with the record)
        eN = wave_strains(S, tuple(CONST["MODEL_BAND"])); eB = wave_strains(S, WAVES_BROAD)
        a = ax[0, j]
        for k, off in zip("ZRT", (0, 1, 2)):
            v = bandpass(S[k], 0.1, WAVES_BROAD); a.plot(tm, v/(np.abs(v).max() or 1) - 2.2*off, color="k", lw=0.5); a.text(-4.8, -2.2*off + 0.4, k, fontsize=8)
        for k_, nm in ((1, "P"), (2, "S"), (3, "surface")):
            m = S["phase"] == k_
            if m.any() and -5 < tm[np.argmax(m)] < 15: a.axvline(tm[np.argmax(m)], color="0.6", ls="--", lw=0.7); a.text(tm[np.argmax(m)], 1.2, nm, fontsize=7)
        a.set_yticks([]); r = rec["row"]
        a.text(0.98, 0.04, f"{str(r['time'])[:16]} M{float(r['mag']):.1f}, {float(r['distance_km']):,.0f} km\nvelocity, 0.01–1 Hz, each trace scaled", transform=a.transAxes, ha="right", fontsize=8)
        a = ax[1, j]; a.plot(tm, eN["eq5"]*1e6, color="0.6", lw=0.8, label="Equation 5, 0.01–0.1 Hz (main text)")
        a.plot(tm, eB["vol"]*1e6, color="k", lw=0.6, label="volumetric, all waves, 0.01–1 Hz"); a.set_ylabel("strain (µε)", fontsize=8); a.legend(fontsize=7, frameon=False)
        a = ax[2, j]; a.plot(tm, eB[f"nn{BEST_STRIKE}"]*1e6, color="k", lw=0.6, label=f"normal to a vertical fracture striking {BEST_STRIKE}°")
        a.set_ylabel("strain (µε)", fontsize=8); a.legend(fontsize=7, frameon=False); a.set_xlabel("minutes after the Rayleigh arrival", fontsize=8)
        for a in ax[:, j]: a.set_xlim(-5, 15); a.tick_params(labelsize=7)
    for a, s in zip(ax.T.ravel(), "abcdef"): a.set_title(s, loc="left", fontsize=11)
    fig.tight_layout(); save(fig, "FigureS11.png")

figure_s11()

def figure_s12():
    F = (("eq5_band", "Equation 5, 0.01–0.1 Hz (main text)"), ("eq5_broad", "Equation 5, 0.01–1 Hz"),
         ("vol_broad", "volumetric, all waves, 0.01–1 Hz"), (f"nn{BEST_STRIKE}_broad", f"normal to a fracture striking {BEST_STRIKE}°, 0.01–1 Hz"))
    fig, ax = plt.subplots(1, 5, figsize=(20, 3.9))
    for a, (c, lab) in zip(ax, F):
        y = WAVES[c].clip(lower=WL_FLOOR/10)/WAVES["obs_drop_m"].clip(lower=WL_FLOOR/10)
        a.scatter(WAVES["distance_km"], y, s=18, c="k"); a.axhline(1, color="0.5", lw=0.8)
        for v in (0.5, 2): a.axhline(v, color="0.8", lw=0.6, ls="--")
        for v in (150.0, 2000.0): a.axvline(v, color="0.85", lw=0.6)
        a.set_xscale("log"); a.set_yscale("log"); a.tick_params(labelsize=7); a.set_xlabel("distance (km)", fontsize=8)
    ax[0].set_ylabel("modeled drop ÷ observed drop", fontsize=8)
    a = ax[-1]; a.plot(list(STRIKE_SCORE), list(STRIKE_SCORE.values()), "-o", color="k", ms=3)
    a.set_xlabel("strike of the fracture (° east of north)", fontsize=8); a.set_ylabel("median |log₁₀ modeled ÷ observed|", fontsize=8); a.tick_params(labelsize=7)
    for a, s, lab in zip(ax, "abcde", [f[1] for f in F] + [""]): a.set_title(s, loc="left", fontsize=11); a.text(0.09, 1.025, lab, transform=a.transAxes, fontsize=8.5)
    fig.tight_layout(); save(fig, "FigureS12.png")
    return {lab: round(float(np.nanmedian(np.abs(_lr(c)))), 2) for c, lab in F}

print("median |log₁₀ modeled ÷ observed|:", figure_s12())

# %% [markdown]
# ## Text S5. Pressure in a fault zone at depth (Figure S13)
# The fracture zone of the model, run with the strain that a Rayleigh wave has at depth, for the Ridgecrest
# earthquake: the waves on one-second steps, then three days on one-minute steps with no forcing.

# %%
FAULT_DEPTH_KM = 6.0; POST_HOURS = 72.0; LONG_DT = 60.0

def fault_zone_pressure(rec, p, z_km=FAULT_DEPTH_KM, strain=1.0, k0=1.0, A=1.0, fractured_m=None, k_host=1e-20):
    """Pressure rise (kPa) in a fault zone at depth z_km, and hours since the Rayleigh arrival. strain, k0 and A multiply
    the wave strain at that depth and the Table 2 values. If fractured_m is given, the rock has the fitted properties out
    to that distance and beyond it a fixed permeability k_host that does not change with strain."""
    n0 = len(rec["eps"]); nt = int(POST_HOURS*3600.0/LONG_DT); dts = np.r_[np.full(n0, rec["dt"]), np.full(nt, LONG_DT)]
    eps = np.r_[strain_at_depth(rec["eps"], rec["dt"], z_km)*strain, np.zeros(nt)]; q = dict(p, k0=p["k0"]*k0, A=p["A"]*A)
    hours = np.cumsum(dts)/3600.0 + rec["t"][0]/60.0
    if fractured_m is None:
        P0 = model_run(eps, dts, q)["P_f"]
    else:                                              # the solver of model_run with two kinds of rock
        k_time = float(np.sum(dts*np.exp(np.clip(np.abs(q["A"]*eps), 0, 50))))
        dx = model_grid(q, float(np.abs(eps).max()), k_time, float(dts.sum())); N = len(dx)
        host = np.r_[0.0, np.cumsum(dx)[:-1]] >= fractured_m; km = np.where(host, k_host/q["k0"], 1.0); Am = np.where(host, 0.0, 1.0)
        C = np.r_[q["l"]/q["inv_beta"], q["S"]*dx]; src = np.r_[-q["l"], -q["alpha_B"]*dx]; dist = np.r_[dx[0]/2.0, 0.5*(dx[:-1] + dx[1:])]
        P = np.zeros(N + 1); P0 = np.zeros(len(eps)); e_prev = 0.0
        for j in range(len(eps)):
            h_, e = dts[j], eps[j]; g = q["k0"]*km*np.exp(np.clip(Am*q["A"]*0.5*(e + e_prev), -50, 50))/q["mu"]/dist
            ab = np.zeros((3, N + 1)); ab[1] = C/h_; ab[1, :-1] += g; ab[1, 1:] += g; ab[0, 1:] = -g; ab[2, :-1] = -g
            P = solve_banded((1, 1), ab, C*P/h_ + src*(e - e_prev)/h_); e_prev = e; P0[j] = P[0]
    return hours, np.r_[net_change(P0[:n0], rec["dt"]), P0[n0:]]/1e3, dts

def figure_s13():
    cube = lambda f: dict(k0=1.0/f, A=f**(1.0/3.0))             # cubic law: k ∝ b³, so A ∝ k0^(−1/3) at fixed spacing
    cases = [("a", "well's properties", {}, ("k", "-", 2.0)), ("a", "k₀ ÷ 10, A × 2.2", cube(10.0), ("k", "--", 1.4)),
             ("a", "k₀ ÷ 100, A × 4.6", cube(100.0), ("k", ":", 1.6)), ("a", "k₀ ÷ 1,000, A × 10", cube(1000.0), ("0.5", "-", 1.4)),
             ("b", "A × 1", dict(strain=1.0), ("k", "-", 1.6)), ("b", "A × 1", dict(strain=2.0), ("#3b78c4", "-", 1.6)), ("b", "A × 1", dict(strain=3.0), ("#c0392b", "-", 1.6)),
             ("b", "A × 2.2", dict(cube(10.0), strain=2.0), ("#3b78c4", "--", 1.4)), ("b", "A × 4.6", dict(cube(100.0), strain=2.0), ("#3b78c4", ":", 1.6)),
             ("c", "open to the wall rock", dict(strain=2.0), ("k", "-", 2.0)), ("c", "10 m of fractured rock,\nthen tight rock", dict(strain=2.0, fractured_m=10.0), ("k", "--", 1.4)),
             ("c", "100 m", dict(strain=2.0, fractured_m=100.0), ("k", ":", 1.6)), ("c", "1,000 m", dict(strain=2.0, fractured_m=1000.0), ("0.5", "-", 1.2))]
    where = {"a": (0.4, 0.4, 0.4, 0.4), "b": (0.03, 0.03, 0.03, 0.5, 3.0), "c": (None, 0.012, None, None)}      # hours at which each line is labeled
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True); rows = []; count = dict(a=0, b=0, c=0)
    for pan, lab, kw, (col, ls, lw) in cases:
        t, y, dts = fault_zone_pressure(REC0, P_BEST, **kw); m = t > 0; a = ax["abc".index(pan)]
        rows.append(dict(panel=pan, case=lab + (f", strain × {kw['strain']:g}" if "strain" in kw else ""), peak_kPa=float(y[m].max()),
                         min_above_5=float(dts[m & (y > 5)].sum()/60.0), min_above_1=float(dts[m & (y > 1)].sum()/60.0)))
        mm = t >= 1/60.0; a.plot(t[mm], np.where(y[mm] > 0, y[mm], np.nan), color=col, ls=ls, lw=lw)
        tl = where[pan][count[pan]]; count[pan] += 1
        if tl is not None:
            yl = float(np.interp(tl, t, y))
            if yl > 0.12: a.text(tl, yl*(1.18 if pan != "c" else 0.28), lab, fontsize=8, color=col, ha="left", va="bottom")
    ax[1].text(0.97, 0.95, "strain × 1", color="k", transform=ax[1].transAxes, ha="right", fontsize=8.5)
    ax[1].text(0.97, 0.89, "strain × 2", color="#3b78c4", transform=ax[1].transAxes, ha="right", fontsize=8.5)
    ax[1].text(0.97, 0.83, "strain × 3", color="#c0392b", transform=ax[1].transAxes, ha="right", fontsize=8.5)
    ax[2].text(0.97, 0.95, "strain × 2 in every case", transform=ax[2].transAxes, ha="right", fontsize=8.5)
    ax[2].text(0.30, 0.52, "open to the wall rock, and 100 m and 1,000 m of\nfractured rock then tight rock: the three lines coincide", transform=ax[2].transAxes, fontsize=8)
    for a, pan in zip(ax, "abc"):
        a.axhline(5.0, color="0.5", lw=0.6); a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(0.1, 300); a.set_xlim(1/60.0, POST_HOURS)
        a.set_xticks([1/60, 1/6, 1, 10, 24, 72]); a.set_xticklabels(["1 min", "10 min", "1 h", "10 h", "1 d", "3 d"]); a.minorticks_off()
        a.set_title(pan, fontsize=11, loc="left"); a.set_xlabel("time since the Rayleigh arrival")
        for s_ in ("top", "right"): a.spines[s_].set_visible(False)
    ax[0].set_ylabel(f"modeled pore-pressure rise\nin a fault zone at {FAULT_DEPTH_KM:g} km (kPa)"); fig.tight_layout(); save(fig, "FigureS13.png")
    return pd.DataFrame(rows)

TABLE_S5 = figure_s13(); print(TABLE_S5.round(1).to_string(index=False))
for z in (2.0, 6.0):
    t, y, dts = fault_zone_pressure(REC0, P_BEST, z_km=z); m = t > 0
    print(f"well's properties at {z:g} km: peak {y[m].max():.1f} kPa, above 1 kPa for {dts[m & (y > 1)].sum()/60:.0f} min")
t, y, dts = fault_zone_pressure(REC0, P_BEST, strain=2.0, k0=0.1, A=10**(1/3)); m = t > 0
print(f"Figure 11c dashed case (strain × 2, k0 ÷ 10, A × 2.2): peak {y[m].max():.0f} kPa, above 5 kPa for {dts[m & (y > 5)].sum()/3600:.1f} h, above 1 kPa for {dts[m & (y > 1)].sum()/3600:.1f} h")

# %% [markdown]
# ## Text S6. Earthquake rates in the caldera after the arrivals (Figure S14)
# Are small earthquakes missing from the catalog right after the surface waves arrive? For the earthquakes
# followed by an increase in rate: magnitudes against time since the arrival with a running estimate of the
# completeness magnitude, and the rate relative to the 30 days before for three magnitude cuts.

# %%
CALDERA = dict(lat=37.70, lon=-118.87); TRIGGER_RADIUS_KM = float(CONST["LI_RADIUS_KM"]); SURFACE_KM_S = 4.5; BACKGROUND_DAYS = 30.0
EVENT_NAMES = {"comcat:ci38457511": "Ridgecrest", "comcat:us6000417i": "Kermadec Islands", "comcat:usp000hmbq": "Papua, Indonesia",
               "comcat:ci14607652": "El Mayor–Cucapah", "comcat:usp000jeag": "Vanuatu", "comcat:usp000gcjg": "Honshu, Japan", "comcat:usp000jq9h": "Sea of Okhotsk"}

def distance_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1)/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(np.radians(lon2 - lon1)/2)**2; return 2*6371.0*np.arcsin(np.sqrt(a))

def completeness_magnitude(m, nmin=20):
    """Completeness magnitude of a small set by maximum curvature (the most common magnitude, plus 0.2)."""
    m = np.asarray(m, float); m = m[np.isfinite(m)]
    if len(m) < nmin: return np.nan
    v, c = np.unique(np.round(m, 1), return_counts=True); return float(v[np.argmax(c)] + 0.2)

def figure_s14(n_events=4, cuts=(0.0, 0.5, 1.0)):
    tab = fits("trigger_test_li2021.csv"); ok = tab[tab["in_catalog"].astype(bool) & ~tab["name"].str.startswith("CONTROL")]
    sel = ok[ok["onset"].astype(bool)].sort_values("beta_24h", ascending=False).head(n_events)
    cat = pd.read_csv(os.path.join(DATA, "catalog_li2021.csv.gz"))
    cat = cat[distance_km(CALDERA["lat"], CALDERA["lon"], cat["lat"].values, cat["lon"].values) <= TRIGGER_RADIUS_KM]
    tc = pd.to_datetime(cat["time"], utc=True, format="ISO8601").dt.tz_convert(None).values.astype("datetime64[ns]"); mg = cat["mag"].values.astype(float)
    o = np.argsort(tc); tc, mg = tc[o], mg[o]; edges = np.logspace(np.log10(60.0), np.log10(3*86400.0), 13); mid = np.sqrt(edges[:-1]*edges[1:])
    fig, ax = plt.subplots(len(sel), 2, figsize=(11.5, 2.9*len(sel)), squeeze=False); styles = {0.0: ("k", "-", "o"), 0.5: ("0.45", "--", "s"), 1.0: ("0.65", ":", "^")}
    for i, (_, e) in enumerate(sel.iterrows()):
        t = pd.Timestamp(e["time"]); a0 = np.datetime64((t + pd.Timedelta(seconds=float(e["distance_km"])/SURFACE_KM_S)).tz_convert(None), "ns"); mc0 = float(e["Mc"])
        before = (tc >= a0 - np.timedelta64(int(BACKGROUND_DAYS*86400), "s")) & (tc < a0); after = (tc >= a0 + np.timedelta64(60, "s")) & (tc <= a0 + np.timedelta64(3*86400, "s"))
        ts = ((tc[after] - a0)/np.timedelta64(1, "s")).astype(float); ms = mg[after]
        A = ax[i, 0]; A.semilogx(ts/3600.0, ms, ".", color="k", ms=3); A.axhline(mc0, color="0.4", ls="--", lw=0.8)
        A.text(edges[0]/3600*1.1, mc0, f" catalog completeness {mc0:.1f}", va="bottom", fontsize=7)
        if len(ms) >= 25:                                           # running completeness, 25 earthquakes at a time
            tt_, mm_ = zip(*[(np.median(ts[j:j + 25]), completeness_magnitude(ms[j:j + 25], 25)) for j in range(0, len(ms) - 24, 5)])
            A.semilogx(np.array(tt_)/3600.0, mm_, "-", color="k", lw=1.4)
        A.set_ylabel("magnitude"); A.set_xlim(edges[0]/3600, edges[-1]/3600)
        A.set_title(f"{'aceg'[i]}   {EVENT_NAMES.get(e['name'], e['name'])}, {t.strftime('%-d %B %Y')}, M{float(e['mag']):.1f}", loc="left", fontsize=10)
        B = ax[i, 1]
        for cut in cuts:
            mc = mc0 + cut; rate0 = max((before & (mg >= mc)).sum(), 1.0)/(BACKGROUND_DAYS*24.0)
            s = ((tc[after & (mg >= mc)] - a0)/np.timedelta64(1, "s")).astype(float); n, _ = np.histogram(s, edges); r = n/(np.diff(edges)/3600.0)/rate0
            col, ls, mk = styles[cut]; good = n > 0; B.loglog(mid[good]/3600, r[good], ls=ls, marker=mk, color=col, ms=4, lw=1.0, label=f"M ≥ {mc:.1f}")
        B.axhline(1.0, color="0.6", lw=0.8); B.set_ylabel("rate ÷ rate before"); B.set_xlim(edges[0]/3600, edges[-1]/3600)
        B.legend(fontsize=7, frameon=False, loc="upper right"); B.set_title("bdfh"[i], loc="left", fontsize=10)
    for A in ax[-1]: A.set_xlabel("hours since the surface waves arrived")
    fig.tight_layout(); save(fig, "FigureS14.png"); return list(sel["name"])

print(figure_s14())

# %% [markdown]
# ## Text S8. Water temperature (Figure S15)
# Temperature at 140 ft (43 m) and 160 ft (49 m) in the well, from 30 minutes before to 90 minutes after the
# arrival of the Rayleigh waves, for the earthquakes of Table 1. Each curve is the change from its median
# before the arrival.

# %%
def figure_s15():
    C = pd.read_csv(os.path.join(DATA, "temperature_clips.csv.gz")); ranks = sorted(C["rank"].unique()); step = 1.0
    fig, ax = plt.subplots(1, 2, figsize=(11, 0.45*len(ranks) + 2.2), sharey=True)
    for a, col, depth in zip(ax, ("Temp_140ft_degC", "Temp_160ft_degC"), ("43 m", "49 m")):
        for i, k in enumerate(ranks):
            c = C[C["rank"] == k].drop_duplicates("minutes").sort_values("minutes"); y = c[col] - c.loc[c["minutes"] < 0, col].median()
            a.plot(c["minutes"], y - i*step, color="k", lw=0.7); a.text(91, -i*step, f"{k}", fontsize=8, va="center")
        a.axvline(0, color="0.5", lw=0.8); a.set_xlim(-30, 96); a.set_xlabel("minutes since the Rayleigh wave arrived")
        a.text(0.02, 0.97, f"temperature at {depth}", transform=a.transAxes, va="top", fontsize=9)
    ax[0].set_ylabel(f"change in temperature (°C); curves offset by {step:g} °C")
    for a, s in zip(ax, "ab"): a.set_title(s, loc="left", fontsize=11)
    fig.tight_layout(); save(fig, "FigureS15.png")
    return C.groupby("rank").apply(lambda c: pd.Series({d: float((c.loc[c["minutes"] > 0, d].agg(["min", "max"]) - c.loc[c["minutes"] < 0, d].median()).abs().max())
                                                        for d in ("Temp_140ft_degC", "Temp_160ft_degC")}), include_groups=False).round(2)

print(figure_s15())

# %% [markdown]
# ## Figure 1
# Earthquakes of M ≥ 7 between 2008 and 2024 with a water-level record at CH-10B: those followed by a verified
# drop and those without. The coastlines need the cartopy package; without it the points are drawn alone.

# %%
def figure1():
    rec = M7[M7["drop"].notna() & M7["lat"].notna()]; resp = rec[rec["responder"].astype(bool)]; none = rec[~rec["responder"].astype(bool)]
    try:
        import cartopy.crs as ccrs, cartopy.feature as cfeature
        fig = plt.figure(figsize=(11, 6)); ax = plt.axes(projection=ccrs.Robinson(central_longitude=-150)); ax.set_global()
        ax.add_feature(cfeature.LAND, facecolor="0.84", edgecolor="none"); kw = dict(transform=ccrs.PlateCarree()); fig.canvas.draw()
    except Exception as e:
        plt.close("all"); print("drawn without coastlines:", type(e).__name__)
        fig, ax = plt.subplots(figsize=(11, 6)); ax.set_xlim(-180, 180); ax.set_ylim(-90, 90); kw = {}
    ax.scatter(none["lon"], none["lat"], s=28, c="#1a9850", edgecolor="none", zorder=3, label=f"M ≥ 7, no drop detected (n={len(none)})", **kw)
    ax.scatter(resp["lon"], resp["lat"], s=110, c="#3b4cc0", edgecolor="none", zorder=4, label=f"M ≥ 7, verified drop (n={len(resp)})", **kw)
    ax.scatter([CONST["WELL"]["lon"]], [CONST["WELL"]["lat"]], marker="s", s=120, c="#d62728", edgecolor="w", lw=1.2, zorder=5, label="Long Valley Caldera", **kw)
    ax.legend(loc="lower left", fontsize=8, frameon=False); save(fig, "Figure01.png")

figure1()

# %% [markdown]
# ## Figure 4
# Water level and earthquakes during two swarms in 2014. Earthquakes are from the relocated catalog of Shelly
# et al. (2016); distance is from the first earthquakes of the swarm, with the distance pressure would diffuse,
# r = √(4πDt).

# %%
import matplotlib.dates as mdates
SERIES = pd.read_csv(os.path.join(DATA, "series.csv"))
SWARMS = (("2014-07-07 00:00", "2014-07-10 12:00"), ("2014-09-25 00:00", "2014-09-30 00:00")); SWARM_RADIUS_KM = 4.0

def load_series(name):
    """A saved window: water level as a pandas Series, or velocity as (times, m/s, station)."""
    z = np.load(os.path.join(DATA, "series", name), allow_pickle=True)
    if "y" in z.files: return pd.Series(z["y"], index=pd.to_datetime(z["t"]))
    return pd.to_datetime(int(z["t0"]) + (np.arange(len(z["v"]))*float(z["delta"])*1e9).astype("int64")), z["v"].astype(float), str(z["station"])

def swarm(cat, w0, w1):
    """Earthquakes of one swarm: time, distance from its first earthquakes (km), depth, magnitude. The swarm starts when
    five earthquakes come within an hour; distance is from the median position of those five."""
    t = pd.to_datetime(cat["time"], utc=True, format="ISO8601").dt.tz_convert(None); m = (t >= w0) & (t <= w1); c = cat[m].copy(); c["t"] = t[m]
    la0, lo0, z0 = c["lat"].median(), c["lon"].median(), c["depth"].median(); kx = 111.19*np.cos(np.radians(la0))
    r0 = np.sqrt(((c["lat"] - la0)*111.19)**2 + ((c["lon"] - lo0)*kx)**2 + (c["depth"] - z0)**2)
    c = c[r0 <= SWARM_RADIUS_KM].sort_values("t").reset_index(drop=True); ts = c["t"].values.astype("datetime64[s]").astype(float)
    nxt = np.searchsorted(ts, ts + 3600.0) - np.arange(len(ts)); i0 = int(np.argmax(nxt >= 5)) if (nxt >= 5).any() else 0
    f = c.iloc[i0:i0 + 5]; la, lo, z = f["lat"].median(), f["lon"].median(), f["depth"].median(); c = c.iloc[i0:]
    d = np.sqrt(((c["lat"] - la)*111.19)**2 + ((c["lon"] - lo)*kx)**2 + (c["depth"] - z)**2)
    return dict(t=c["t"].values, d=d.values, z=c["depth"].values, mag=c["mag"].values, t0=c["t"].iloc[0])

def figure4():
    cat = pd.read_csv(os.path.join(DATA, "shelly2016.csv.gz"))
    fig, ax = plt.subplots(3, 2, figsize=(10, 7.2), gridspec_kw=dict(hspace=0.12, wspace=0.16, height_ratios=[0.8, 1, 1]))
    for j, (w0, w1) in enumerate(SWARMS):
        w0, w1 = pd.Timestamp(w0), pd.Timestamp(w1); a, b, c = ax[:, j]; seg = load_series(f"fig4_wl_{j}.npz")
        a.plot(seg.index, seg.values, color="#3b78c4", lw=0.9); a.set_ylim(np.nanmedian(seg.values) - 0.6, np.nanmedian(seg.values) + 0.6)
        S = swarm(cat, w0, w1); big = S["mag"] >= 1.0
        for x, y in ((b, S["d"]), (c, S["z"])):
            x.plot(S["t"][~big], y[~big], ".", color="0.6", ms=2, rasterized=True); x.plot(S["t"][big], y[big], ".", color="k", ms=3, rasterized=True)
        tt = pd.date_range(S["t0"], w1, periods=300); sec = (tt - S["t0"]).total_seconds().values
        for D, ls in ((1.0, "-"), (2.0, "--")): b.plot(tt, np.sqrt(4*np.pi*D*sec)/1e3, color="k", lw=1.0, ls=ls, label=f"{D:g} m²/s")
        b.set_ylim(0, max(np.nanpercentile(S["d"], 99)*1.1, 1.0)); c.set_ylim(np.nanpercentile(S["z"], 99.5) + 0.2, np.nanpercentile(S["z"], 0.5) - 0.2)
        if j == 0: b.legend(fontsize=7, frameon=False, loc="upper right", title="r = √(4πDt)", title_fontsize=7)
        for x, lab in zip((a, b, c), ("ab"[j], "cd"[j], "ef"[j])):
            x.set_xlim(w0, w1); x.xaxis.set_major_locator(mdates.DayLocator()); x.grid(color="0.85", lw=0.6); x.text(0.02, 0.93, lab, transform=x.transAxes, fontweight="bold", va="top")
        a.tick_params(labelbottom=False); b.tick_params(labelbottom=False); c.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d")); c.set_xlabel("Date (UTC), 2014")
    ax[0, 0].set_ylabel("Water Level (m)"); ax[1, 0].set_ylabel("Distance from first event (km)"); ax[2, 0].set_ylabel("Depth (km)"); save(fig, "Figure04.png")

figure4()

# %% [markdown]
# ## Figures 5 and 6
# Water level and vertical ground velocity for the 17 December 2016 M7.9 Papua New Guinea earthquake (Figure 5)
# and for three earthquakes of 4 to 6 July 2019 (Figure 6).

# %%
def beachball(ax, event_id, box):
    """Focal mechanism (lower hemisphere), if the obspy package is installed."""
    try:
        from obspy.imaging.beachball import beach
        mt = json.load(open(os.path.join(DATA, "fits", "focal_mechanisms.json")))[event_id.split(":")[-1]]
        b = ax.inset_axes(box); b.set_aspect("equal"); b.axis("off"); b.add_collection(beach(mt, xy=(0, 0), width=1.8, facecolor="k")); b.set_xlim(-1, 1); b.set_ylim(-1, 1)
    except Exception as e:
        print("focal mechanism not drawn:", type(e).__name__)

def surface_wave_arrival(t, v, t_event, distance_km, band=(0.01, 0.1), speeds=(5.0, 2.5), smooth_s=30.0, frac=0.2):
    """When the long-period surface waves arrive, read from the seismogram: the last time before the peak of the smoothed
    envelope (0.01-0.1 Hz, between the arrival times for 5 and 2.5 km/s) that the envelope is below a fifth of that peak."""
    from scipy.signal import hilbert
    dt = (t[1] - t[0]).total_seconds(); env = np.abs(hilbert(bandpass(v, dt, band))); k = max(int(smooth_s/dt), 1); env = np.convolve(env, np.ones(k)/k, mode="same")
    ts = (t - t_event).total_seconds().values; w = (ts >= distance_km/speeds[0]) & (ts <= distance_km/speeds[1] + 60.0)
    i0 = np.where(w)[0][0]; ip = i0 + int(np.argmax(env[w])); below = np.where(env[i0:ip + 1] < frac*env[w].max())[0]
    return t[i0 + (below[-1] + 1 if len(below) else 0)]

def figure5():
    from scipy.signal import spectrogram, resample_poly
    s = SERIES.iloc[:2]; wl = load_series(s["file"].iloc[0]); t, v, sta = load_series(s["file"].iloc[1]); eid = s["event_id"].iloc[1]
    row = EVENTS[EVENTS["event_id"] == eid].iloc[0]; t_ev = row["time"].tz_convert(None); dt = (t[1] - t[0]).total_seconds()
    fig, ax = plt.subplots(3, 1, figsize=(7.5, 6.5), sharex=True, gridspec_kw=dict(hspace=0))
    ax[0].plot(wl.index, wl.values, color="#3b78c4", lw=0.8); ax[0].set_ylabel("Water Level (m)")
    ax[1].plot(t, bandpass(v, dt, (0.01, 0.1))*1e3, color="k", lw=0.5); ax[1].set_ylabel("Velocity (mm/s)"); beachball(ax[1], eid, (0.83, 0.04, 0.15, 0.42))
    q = int(round(1.0/dt)); v1 = resample_poly(v, 1, q) if q > 1 else v                     # one sample per second is enough for 0 to 0.3 Hz
    f, tt, S = spectrogram(v1, fs=1.0, nperseg=128, noverlap=112, scaling="density"); keep = (f >= 0.02) & (f <= 0.30)
    ax[2].pcolormesh(t[0] + pd.to_timedelta(tt, unit="s"), f[keep], 10*np.log10(S[keep] + 1e-30), cmap="viridis", shading="auto", rasterized=True); ax[2].set_ylabel("Frequency (Hz)")
    marks = [(t_ev + pd.Timedelta(seconds=float(row["arr_P_s"])), "p"), (t_ev + pd.Timedelta(seconds=float(row["arr_S_s"])), "s"),
             (surface_wave_arrival(t, v, t_ev, float(row["distance_km"])), "surface")]
    for ta, lab in marks:
        for a in ax: a.axvline(ta, color="k", lw=1.2)
        ax[0].text(ta, 0.04, lab + " ", rotation=90, va="bottom", ha="right", style="italic", fontsize=9, transform=ax[0].get_xaxis_transform())
    ax[2].set_xlim(pd.to_datetime(int(s["t0"].iloc[0])), pd.to_datetime(int(s["t1"].iloc[0]))); ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M")); ax[2].set_xlabel("Time (hh:mm, UTC)")
    for a, lab in zip(ax, "abc"): a.text(-0.11, 0.97, lab, transform=a.transAxes, fontweight="bold", va="top")
    save(fig, "Figure05.png")

figure5()

def figure6():
    s = SERIES.iloc[2:9]; n = 3; fig = plt.figure(figsize=(11, 8.2)); gs = fig.add_gridspec(3, n, height_ratios=[1.0, 1.25, 1.25], hspace=0.0, wspace=0.28)
    top = fig.add_subplot(gs[0, :]); pos = top.get_position(); top.set_position([pos.x0, pos.y0 + 0.075, pos.width, pos.height - 0.03]); times = []
    for j in range(n):
        a = fig.add_subplot(gs[1, j]); b = fig.add_subplot(gs[2, j]); w = s.iloc[2*j]; z = s.iloc[2*j + 1]; lab = "bcd"[j]
        wl = load_series(w["file"]); t, v, sta = load_series(z["file"]); row = EVENTS[EVENTS["event_id"] == z["event_id"]].iloc[0]; times.append(row["time"].tz_convert(None))
        a.plot(wl.index, wl.values, color="#3b4cc0", lw=1.0, marker="o", ms=3); b.plot(t, v*1e3, color="k", lw=0.5); beachball(b, z["event_id"], (0.62, 0.05, 0.36, 0.36))
        for x in (a, b): x.set_xlim(pd.to_datetime(int(w["t0"])), pd.to_datetime(int(w["t1"]))); x.xaxis.set_major_locator(mdates.MinuteLocator(interval=5))
        a.tick_params(labelbottom=False); b.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M")); b.set_xlabel("Time (hh:mm, UTC)")
        a.text(0.03, 0.05, f"{lab}   M{float(row['mag']):.1f}  {times[-1]:%m/%d/%y}", transform=a.transAxes, fontsize=10, fontweight="bold", va="bottom")
        if j == 0: a.set_ylabel("Water Level (m)"); b.set_ylabel("Vertical Velocity (mm/s)")
    w = s.iloc[6]; wl = load_series(w["file"]); top.plot(wl.index, wl.values, color="#3b4cc0", lw=0.8)
    for lab, te in zip("bcd", times): top.axvline(te, color="0.6", lw=0.6, zorder=0); top.text(te, 0.04, " " + lab, transform=top.get_xaxis_transform(), fontweight="bold", fontsize=10)
    top.set_xlim(pd.to_datetime(int(w["t0"])), pd.to_datetime(int(w["t1"]))); top.set_ylabel("Water Level (m)")
    top.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M")); top.set_xlabel("Date and time (UTC), 2019"); top.text(0.01, 0.05, "a", transform=top.transAxes, fontweight="bold", fontsize=10)
    save(fig, "Figure06.png")

figure6()

# %% [markdown]
# ## Figure 7
# Water-level drop against peak vertical ground velocity of the surface waves (0.01–0.1 Hz) for the earthquakes
# of M ≥ 7 whose response was verified by hand. The solid line is a least-squares fit in logarithms to the
# drops on the high-frequency record, with a band from bootstrap resamples; the dashed line is the same fit
# to the drops the model predicts with the Table 2 parameters.

# %%
def power_law_fit(x, y, n_boot=2000, seed=0):
    """Least squares of log₁₀ y on log₁₀ x, with the earthquakes resampled with replacement.
    Returns the exponent, its 95% range, the coefficient, and the fitted curve with its 95% band."""
    lx, ly = np.log10(x), np.log10(y); rng = np.random.default_rng(seed); b0, a0 = np.polyfit(lx, ly, 1)
    gx = np.linspace(lx.min(), lx.max(), 60); B = []; C = []
    for _ in range(n_boot):
        i = rng.integers(0, len(lx), len(lx)); b, a = np.polyfit(lx[i], ly[i], 1); B.append(b); C.append(10**(a + b*gx))
    lo, hi = np.percentile(B, [2.5, 97.5]); C = np.array(C)
    return b0, lo, hi, 10**a0, 10**gx, 10**(a0 + b0*gx), np.percentile(C, 2.5, axis=0), np.percentile(C, 97.5, axis=0)

LABEL_OFFSET = {1: (-13, 3), 2: (7, -2), 3: (7, 3), 4: (-13, 3), 5: (7, -4), 6: (7, 3), 7: (-13, 3), 8: (-16, 3), 9: (8, 5), 10: (-17, 2),
                11: (-17, 4), 12: (9, -9), 13: (-17, -8), 14: (7, 3), 15: (7, 3)}      # where the Table 1 numbers sit (points)

def figure7():
    from matplotlib.lines import Line2D
    d = M7[M7["responder"].astype(bool) & (M7["PGV_band"] > 0)]; hi = d["is_highrate"].astype(bool); f = d[hi]
    b, blo, bhi, a, gx, gy, glo, ghi = power_law_fit(f["PGV_band"].values, f["drop"].values)
    mv = MODELED.merge(EVENTS[["event_id", "PGV_band"]], on="event_id"); bm, am = np.polyfit(np.log10(mv["PGV_band"]), np.log10(mv["model_drop_m"]), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.scatter(d["PGV_band"][~hi], d["drop"][~hi], s=44, c="0.55", edgecolor="none", zorder=3); ax.scatter(d["PGV_band"][hi], d["drop"][hi], s=44, c="k", edgecolor="none", zorder=4)
    g_ = d[~hi].sort_values("drop"); e_ = g_.iloc[-3]
    ax.annotate("10- to 20-minute\nrecord", (e_["PGV_band"], e_["drop"]), xytext=(34, -18), textcoords="offset points", fontsize=7.5, ha="center", va="top",
                color="0.35", arrowprops=dict(arrowstyle="-", color="0.5", lw=0.5, shrinkA=0, shrinkB=3))
    ax.fill_between(gx, glo, ghi, color="0.82", lw=0, zorder=1); ax.plot(gx, gy, color="k", lw=1.4, zorder=2)
    ax.plot(gx, 10**am*gx**bm, color="k", lw=1.1, ls="--", zorder=2)
    for _, r in d.iterrows():
        k = table1_number(r["time"])
        if k: ax.annotate(f"{k}", (r["PGV_band"], r["drop"]), xytext=LABEL_OFFSET.get(k, (6, 3)), textcoords="offset points", fontweight="bold", style="italic", fontsize=8.5)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.005, 2.2); ax.set_xlim(0.012, 9); ax.grid(color="0.88", lw=0.5, which="both")
    ax.set_xlabel("Rayleigh Peak Ground Velocity (mm/s)"); ax.set_ylabel("Water Level Drop (m)")
    rose = ax.inset_axes([0.035, 0.69, 0.26, 0.29], projection="polar"); rose.set_theta_zero_location("N"); rose.set_theta_direction(-1)
    bins = np.arange(0, 361, 10); th = np.deg2rad(bins[:-1] + 5.0); everyone = M7[M7["drop"].notna()]
    rose.bar(th, np.histogram(everyone["back_azimuth"], bins)[0], width=np.deg2rad(10), color="0.78", edgecolor="none")
    rose.bar(th, np.histogram(d["back_azimuth"], bins)[0], width=np.deg2rad(10), color="k", edgecolor="none")
    rose.set_xticks(np.deg2rad([0, 90, 180, 270])); rose.set_xticklabels(["N", "E", "S", "W"]); rose.tick_params(labelsize=7, pad=-3); rose.set_yticklabels([]); rose.grid(color="0.88", lw=0.4)
    ax.text(0.165, 0.632, "water level change", transform=ax.transAxes, ha="center", va="top", fontsize=7.5); ax.text(0.165, 0.598, "no response", transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color="0.5")
    ax.legend(handles=[Line2D([], [], color="k", lw=1.4, label="observed"), Line2D([], [], color="k", lw=1.1, ls="--", label="model")], fontsize=8, frameon=False, loc="lower right", bbox_to_anchor=(0.97, 0.08), handlelength=2.6)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); save(fig, "Figure07.png")
    print(f"{len(d)} verified drops ({int(hi.sum())} on the high-frequency record) of {len(everyone)} earthquakes with a record")
    print(f"observed: drop = {a:.2f} PGV^{b:.2f} (m, mm/s), exponent {blo:.2f} to {bhi:.2f};  model: drop = {10**am:.2f} PGV^{bm:.2f}")

figure7()

# %% [markdown]
# ## Figure 11
# The model fitted to the 2019 M7.1 Ridgecrest earthquake.

# %%
def figure11(n_sets=40):
    rec = REC0; fig, (a, b, c) = plt.subplots(3, 1, figsize=(6.5, 6.5), gridspec_kw=dict(height_ratios=[1, 1.8, 2.1]))
    w = (rec["t"] >= -2) & (rec["t"] <= 30); a.plot(rec["t"][w], rec["eps"][w]*1e6, color="k", lw=0.6); a.set_xlim(-2, 30); a.set_xticklabels([]); a.set_ylabel("strain (µε)")
    wo = (rec["obs_t"] >= -2) & (rec["obs_t"] <= 30); b.axhline(0, color="0.7", lw=0.6)
    b.step(rec["obs_t"][wo], as_recorded(rec, H0)[wo], where="mid", color="0.45", lw=1.3); b.plot(rec["obs_t"][wo], rec["obs_h"][wo], ".", color="k", ms=4)
    b.text(0.98, 0.20, "observed", transform=b.transAxes, ha="right", fontsize=8.5); b.text(0.98, 0.08, "model", transform=b.transAxes, ha="right", fontsize=8.5, color="0.45")
    b.set_xlim(-2, 30); b.set_xlabel("minutes since the Rayleigh wave arrived"); b.set_ylabel("water level change (m)")
    # c) a fault zone at 2 km with the well's properties; the band is the range over the sets that fit within 25% of the best misfit
    t, y, _ = fault_zone_pressure(rec, P_BEST, z_km=2.0); m = t >= 1/60.0
    acc = reported(fits("model_fit.csv")); acc = acc[acc["accepted"].astype(bool)].drop_duplicates(subset=["k0", "S"]).sort_values("L1")
    acc = acc.iloc[np.unique(np.linspace(0, len(acc) - 1, n_sets).astype(int))]
    Y = np.array([fault_zone_pressure(rec, to_params(r), z_km=2.0)[1] for _, r in acc.iterrows()])
    Y = np.vstack([Y, y]); c.fill_between(t[m], np.clip(Y.min(0)[m], 1e-3, None), Y.max(0)[m], color="0.82", lw=0); c.plot(t[m], np.where(y[m] > 0, y[m], np.nan), color="k", lw=2)
    t6, y6, _ = fault_zone_pressure(rec, P_BEST, z_km=6.0, strain=2.0, k0=0.1, A=10**(1/3)); c.plot(t6[m], y6[m], color="k", lw=1.2, ls="--")
    c.axhline(5.0, color="0.5", lw=0.7); c.text(70, 5.6, "5 kPa", ha="right", fontsize=8, color="0.4")
    c.set_xscale("log"); c.set_yscale("log"); c.set_ylim(0.1, 300); c.set_xlim(1/60.0, 72)
    c.set_xticks([1/60, 1/6, 1, 10, 24, 72]); c.set_xticklabels(["1 min", "10 min", "1 h", "10 h", "1 d", "3 d"]); c.minorticks_off()
    c.set_xlabel("time since the Rayleigh wave arrived (log scale)"); c.set_ylabel("modeled pore-pressure rise\nin a fault zone (kPa)")
    for x, s in zip((a, b, c), "abc"):
        x.text(-0.12, 1.02, s, transform=x.transAxes, fontweight="bold", fontsize=11)
        for sp in ("top", "right"): x.spines[sp].set_visible(False)
    fig.tight_layout(); save(fig, "Figure11.png")
    print(f"2 km: peak {y[t > 0].max():.1f} kPa (range over {len(acc)} accepted sets {Y[:, t > 0].max(1).min():.0f} to {Y[:, t > 0].max(1).max():.0f} kPa)")

figure11()
