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
# # CH-10B: water-level drops after distant earthquakes
#
# This notebook draws Figures 1, 4, 5, 6, 7, 9, 10 and 11 of the paper.
#
# Run the cells from top to bottom. The first run installs two packages and takes a few minutes.


# %%
import importlib.util, subprocess, sys
for pkg in ("cartopy", "obspy"):           # coastlines for Figure 1, focal mechanisms for Figures 5 and 6
    if importlib.util.find_spec(pkg) is None:
        print("installing", pkg); subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)

import os, json, urllib.request, zipfile
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.dates as mdates
from scipy.linalg import solve_banded

DATA = os.environ.get("CH10B_DATA", "data")          # the data archived with this notebook
FIGS = os.environ.get("CH10B_FIGS", "figures"); os.makedirs(FIGS, exist_ok=True)

def save(fig, name):
    path = os.path.join(FIGS, name); fig.savefig(path, dpi=200, bbox_inches="tight"); print("saved:", path); plt.show()

# %% [markdown]
# ## The model
#
# The model has two parts: a fracture zone at $x = 0$, and the rock between it and the well, which fills $x > 0$. The well sits at distance $L$.
#
# Pressure in the rock follows a diffusion equation with a source from the strain of the passing wave:
#
# $$\alpha_B \frac{\partial \varepsilon}{\partial t} + S \frac{\partial P}{\partial t} = \frac{k}{\mu} \frac{\partial^2 P}{\partial x^2} \qquad (1)$$
#
# At $x = 0$ the pressure equals the pressure in the fracture zone, $P(0,t) = P_f(t)$ (2). Water flows into the fracture zone at the rate $Q = \frac{k}{\mu} \frac{\partial P}{\partial x}\big|_{x=0}$ (3), and the fracture zone's pressure changes with strain and with that flow:
#
# $$\frac{dP_f}{dt} = -\frac{1}{\beta} \frac{\partial \varepsilon}{\partial t} + \frac{Q}{\beta l} \qquad (4)$$
#
# The strain comes from the measured vertical ground velocity $v$ and the wave speed $c$:
#
# $$\varepsilon = 0.46 \, \frac{v}{c} \qquad (5)$$
#
# The idea of the paper is that permeability rises when the rock is stretched and falls when it is squeezed:
#
# $$k(t) = k_0 \, e^{A \varepsilon(t)} \qquad (7)$$
#
# Because water flows faster while the fracture zone is open, each cycle of the wave pumps a little water from the rock into the fracture zone, and the water level at the well drops. The well just reads the pressure: $h = P/\rho g$.
#
# The code solves these equations on a grid that is fine near the fracture zone and coarser away from it, one time step at a time (backward Euler).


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
    """A ε in Equation 7, k = k0 exp(A ε)."""
    return p["A"]*eps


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
# ## The data
#
# `events.csv` lists every earthquake, its water-level drop, and whether the drop was checked by hand. `records/` holds the ground velocity and water level for each earthquake that was modeled. `series/` holds the windows drawn in Figures 4 to 6. `fits/` holds the saved fit to the Ridgecrest record.
#
# If the folder is missing (for example, in Colab), the next cell downloads it from this repository.
#
# A modeled water level is compared with the record as the gauge would have stored it: at the gauge's own sample times, rounded to its step size.


# %%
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

M7 = EVENTS[(EVENTS["mag"] >= 7) & (EVENTS["time"] >= CONST["PAPER_START"]) & (EVENTS["time"] < CONST["PAPER_END"])]

TABLE1 = fits("Table1_paper.csv")
TABLE1_NUMBER = {pd.Timestamp(t, tz="UTC"): int(r) for t, r in zip(TABLE1["date_time_utc"], TABLE1["rank"])}

def table1_number(time):
    for t, r in TABLE1_NUMBER.items():
        if abs((time - t).total_seconds()) < 120: return r
    return None

def bandpass(x, dt, band):
    from scipy.signal import butter, sosfiltfilt
    ny = 0.5/dt; sos = butter(4, [band[0]/ny, min(band[1], 0.45/dt)/ny], btype="band", output="sos"); return sosfiltfilt(sos, x)

# %% [markdown]
# ## Running the model for the other earthquakes
#
# The same parameters (Table 2) are used, unchanged, for the 30 largest drops. This gives the dashed line in Figure 7.
#
# For Figure 11c the model is run with the strain a fault zone at depth would feel. Rayleigh-wave strain fades with depth $z$, faster for higher frequencies $f$:
#
# $$\varepsilon(z) = \varepsilon(0)\, e^{-0.8475 \cdot 2\pi f z / c}$$


# %%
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

# %% [markdown]
# ## Figure 1
#
# Where the earthquakes were. Large blue dots had a drop that was checked by hand; small green dots had no drop.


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
#
# Two earthquake swarms in 2014 (Shelly et al., 2016). The curves show how far a pressure pulse would spread by diffusion:
#
# $$r = \sqrt{4 \pi D t}$$
#
# for $D = 1$ and $2$ m²/s.


# %%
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
# ## Figure 5
#
# One earthquake in detail: the 2016 M7.9 Papua New Guinea earthquake. The water level starts to fall when the long-period surface waves arrive. The arrival is picked from the seismogram itself, where its smoothed envelope first rises above a fifth of its peak.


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

# %% [markdown]
# ## Figure 6
#
# Three earthquakes from 4 to 6 July 2019, including Ridgecrest. Panel a shows the days around them.


# %%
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
#
# Water-level drop against peak ground velocity. The solid line is a least-squares fit of $\log_{10}$ drop against $\log_{10}$ PGV:
#
# $$\text{drop} = a \, \text{PGV}^{\,b}$$
#
# The gray band comes from refitting 2,000 times with the earthquakes resampled. The dashed line is the same fit to the drops the model predicts.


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
# ## Figure 9
#
# The model with a simple wave: six cycles of $v = v_0 \sin(\omega t)$ (6), period 20 s, peak strain $10^{-6}$. On the left permeability is constant ($A\varepsilon_0 = 0$): the water level just goes up and down. On the right it follows strain ($A\varepsilon_0 = 4$): the water level ends lower than it started.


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
#
# The same wave, run for many values of $A\varepsilon_0$ and of the distance $L$ between the well and the fracture zone.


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
# ## Figure 11
#
# The model fitted to the 2019 M7.1 Ridgecrest earthquake: (a) the strain, (b) the modeled and observed water level, (c) the pressure the same model gives in a fault zone 2 km down. The gray band in (c) covers the parameter sets that fit the record about as well as the best one.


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
