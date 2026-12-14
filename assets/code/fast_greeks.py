"""Monte-Carlo Greeks of an Asian basket call: finite differences vs.
tangent-mode and adjoint-mode algorithmic differentiation.

Model: N correlated assets under Black-Scholes, observed at M dates.
Payoff: exp(-rT) * max(A - K, 0), where A is the average of all N*M
observations X_j(T_l). We want all deltas dV/dS0_j and vegas dV/dsigma_j.

Run `python fast_greeks.py` for the accuracy check and the benchmark.
Needs numpy; jax is optional (used only as an independent cross-check).
"""

import time

import numpy as np


def make_market(n_assets, rho=0.3, seed=0):
    rng = np.random.default_rng(seed)
    s0 = rng.uniform(80.0, 120.0, n_assets)
    sigma = rng.uniform(0.15, 0.35, n_assets)
    corr = np.full((n_assets, n_assets), rho) + (1.0 - rho) * np.eye(n_assets)
    return s0, sigma, np.linalg.cholesky(corr)


def draw_normals(n_paths, n_dates, chol, seed=1):
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((n_paths, n_dates, chol.shape[0]))
    return eps @ chol.T  # correlated N(0, 1) increments, shape (n_paths, M, N)


# ---------------------------------------------------------------- pricing ---

def price(s0, sigma, z, r=0.02, T=1.0, K=100.0):
    """Plain Monte-Carlo price. Reusing the same z for every call gives
    common random numbers, which finite differences need."""
    n_paths, M, N = z.shape
    dt = T / M
    g = np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)  # (n_paths, M, N)
    x = s0 * np.cumprod(g, axis=1)  # X_j(T_l), l = 1..M
    a = x.mean(axis=(1, 2))
    return np.exp(-r * T) * np.maximum(a - K, 0.0).mean()


# ----------------------------------------------------- finite differences ---

def greeks_fd(s0, sigma, z, rel_bump=1e-4, **kw):
    """Central differences: 2 extra pricings per sensitivity, 4N in total."""
    N = len(s0)
    delta, vega = np.empty(N), np.empty(N)
    for j in range(N):
        h = rel_bump * s0[j]
        up, dn = s0.copy(), s0.copy()
        up[j] += h
        dn[j] -= h
        delta[j] = (price(up, sigma, z, **kw) - price(dn, sigma, z, **kw)) / (2 * h)

        h = rel_bump * sigma[j]
        up, dn = sigma.copy(), sigma.copy()
        up[j] += h
        dn[j] -= h
        vega[j] = (price(s0, up, z, **kw) - price(s0, dn, z, **kw)) / (2 * h)
    return delta, vega


# ------------------------------------------------------ tangent (forward) ---

def _tangent_sweep(s0, sigma, z, ds0, dsigma, r=0.02, T=1.0, K=100.0):
    """One forward sweep: carries (value, derivative) through the program for
    a single input direction (ds0, dsigma). Returns dV in that direction."""
    n_paths, M, N = z.shape
    dt = T / M
    sqdt = np.sqrt(dt)
    x, dx = np.broadcast_to(s0, (n_paths, N)), np.broadcast_to(ds0, (n_paths, N))
    a, da = np.zeros(n_paths), np.zeros(n_paths)
    for l in range(M):
        g = np.exp((r - 0.5 * sigma**2) * dt + sigma * sqdt * z[:, l])
        dg = g * (-sigma * dt + sqdt * z[:, l]) * dsigma
        x, dx = x * g, dx * g + x * dg  # product rule, in this order
        a, da = a + x.sum(axis=1), da + dx.sum(axis=1)
    a, da = a / (M * N), da / (M * N)
    return np.exp(-r * T) * ((a > K) * da).mean()


def greeks_tangent(s0, sigma, z, **kw):
    """Tangent mode: one sweep per input, 2N sweeps in total."""
    N = len(s0)
    eye, zero = np.eye(N), np.zeros(N)
    delta = np.array([_tangent_sweep(s0, sigma, z, eye[j], zero, **kw) for j in range(N)])
    vega = np.array([_tangent_sweep(s0, sigma, z, zero, eye[j], **kw) for j in range(N)])
    return delta, vega


# ------------------------------------------------------ adjoint (reverse) ---

def greeks_adjoint(s0, sigma, z, r=0.02, T=1.0, K=100.0):
    """Adjoint mode: one forward sweep that records the intermediates, then
    one backward sweep that returns every delta and vega at once."""
    n_paths, M, N = z.shape
    dt = T / M
    sqdt = np.sqrt(dt)

    # Forward sweep, keeping what the backward sweep needs.
    g = np.exp((r - 0.5 * sigma**2) * dt + sigma * sqdt * z)  # (n_paths, M, N)
    x = s0 * np.cumprod(g, axis=1)                             # (n_paths, M, N)
    a = x.mean(axis=(1, 2))

    # Backward sweep. A bar is d(payoff)/d(that variable), per path.
    a_bar = np.exp(-r * T) * (a > K) / n_paths  # 1/n_paths folds in the Monte-Carlo average
    x_bar = np.zeros((n_paths, N))              # adjoint of X(T_l), carried backwards
    sigma_bar = np.zeros(N)
    for l in reversed(range(M)):
        x_bar += a_bar[:, None] / (M * N)            # X(T_l) feeds the average A
        x_prev = x[:, l - 1] if l > 0 else s0         # X(T_{l-1})
        g_bar = x_bar * x_prev                        # from X(T_l) = X(T_{l-1}) * g_l
        sigma_bar += (g_bar * g[:, l] * (-sigma * dt + sqdt * z[:, l])).sum(axis=0)
        x_bar = x_bar * g[:, l]                       # now the adjoint of X(T_{l-1})
    s0_bar = x_bar.sum(axis=0)
    return s0_bar, sigma_bar


# ------------------------------------------------------------- benchmark ---

def timed(fn, *args, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn(*args)
        best = min(best, time.perf_counter() - t0)
    return out, best


def accuracy_check(n_assets=5, n_paths=100_000, n_dates=12):
    s0, sigma, chol = make_market(n_assets)
    z = draw_normals(n_paths, n_dates, chol)
    results = {
        "finite diff": greeks_fd(s0, sigma, z),
        "tangent": greeks_tangent(s0, sigma, z),
        "adjoint": greeks_adjoint(s0, sigma, z),
    }
    try:
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)

        def jprice(s0, sigma, z, r=0.02, T=1.0, K=100.0):
            M = z.shape[1]
            dt = T / M
            g = jnp.exp((r - 0.5 * sigma**2) * dt + sigma * jnp.sqrt(dt) * z)
            x = s0 * jnp.cumprod(g, axis=1)
            return jnp.exp(-r * T) * jnp.maximum(x.mean(axis=(1, 2)) - K, 0.0).mean()

        results["jax.grad"] = tuple(np.asarray(v) for v in jax.grad(jprice, argnums=(0, 1))(s0, sigma, z))
    except ImportError:
        pass

    print(f"price = {price(s0, sigma, z):.6f}  (N={n_assets}, {n_paths:,} paths, {n_dates} dates)")
    ref_d, ref_v = results["adjoint"]
    for name, (d, v) in results.items():
        err = max(np.abs(d - ref_d).max(), np.abs(v - ref_v).max())
        print(f"{name:>12}  delta[0]={d[0]:.8f}  vega[0]={v[0]:.8f}  max |diff vs adjoint| = {err:.1e}")


def benchmark(asset_counts=(1, 5, 10, 25, 50, 100), n_paths=20_000, n_dates=12):
    print(f"\n{n_paths:,} paths, {n_dates} dates; seconds, best of 3 runs (1 run for FD and tangent above 10 assets)")
    print(f"{'N':>4} {'price':>8} {'FD':>9} {'tangent':>9} {'adjoint':>9} {'FD/adj':>8} {'adj/price':>10}")
    for n in asset_counts:
        s0, sigma, chol = make_market(n)
        z = draw_normals(n_paths, n_dates, chol)
        _, t_p = timed(price, s0, sigma, z)
        _, t_fd = timed(greeks_fd, s0, sigma, z, repeat=1 if n > 10 else 3)
        _, t_tg = timed(greeks_tangent, s0, sigma, z, repeat=1 if n > 10 else 3)
        _, t_ad = timed(greeks_adjoint, s0, sigma, z)
        print(f"{n:>4} {t_p:>8.4f} {t_fd:>9.3f} {t_tg:>9.3f} {t_ad:>9.4f} {t_fd / t_ad:>7.0f}x {t_ad / t_p:>9.1f}x")


if __name__ == "__main__":
    accuracy_check()
    benchmark()
