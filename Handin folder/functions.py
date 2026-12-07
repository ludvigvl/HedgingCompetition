"""Calibration, pricing, Greeks, and hedging backtest utilities for ICE Brent Asian collars."""

import numpy as np
import pandas as pd
from scipy.stats import norm
import math
from scipy.interpolate import PchipInterpolator



def black_76(F, K, sigma, t, T, option_type='call'):
    """Black-76 formula for pricing European Call or Put options (interest rate r = 0)."""
    d1 = (np.log(F / K) + 0.5 * sigma ** 2 * (T - t)) / (sigma * np.sqrt(T - t))
    d2 = d1 - sigma * np.sqrt(T - t)

    if option_type == 'call':
        return F * norm.cdf(d1) - K * norm.cdf(d2)
    elif option_type == 'put':
        return K * norm.cdf(-d2) - F * norm.cdf(-d1)
    else:
        raise ValueError("Invalid option type")

def vol_implicite(prix, F, K, T):
    """Extracts the implied volatility of an option using the bisection method."""
    bas, haut = 0.0001, 5.0
    for _ in range(100):  # Safety iteration limit to prevent infinite loops
        milieu = (bas + haut) / 2
        if black_76(F, K, milieu, 0, T, option_type='call') < prix:
            bas = milieu
        else:
            haut = milieu
        if haut - bas < 1e-6:
            break
    return (bas + haut) / 2







MONTH_CODES = {'F': 1, 'G': 2, 'H': 3, 'J': 4, 'K': 5, 'M': 6,
               'N': 7, 'Q': 8, 'U': 9, 'V': 10, 'X': 11, 'Z': 12}

def futures_expiry(contract):
    """ICE Brent futures expire on the last business day of the second month preceding delivery."""
    code = contract.split()[0]                      # 'COJ21 Comdty' -> 'COJ21'
    delivery = pd.Timestamp(2000 + int(code[3:5]), MONTH_CODES[code[2]], 1)
    return delivery - pd.DateOffset(months=1) - pd.offsets.BDay(1)

def build_fixing_schedule(year, month, front_contract):
    """Business days of the averaging month and number of fixings on the front / next contract."""
    start = pd.Timestamp(year, month, 1)
    fixing_dates = pd.bdate_range(start, start + pd.offsets.MonthEnd(0))

    # The front contract fixes up to and including the second-to-last fixing day before its expiry
    before_expiry = fixing_dates[fixing_dates <= futures_expiry(front_contract)]
    last_front_fixing = before_expiry[-2]

    n1 = int((fixing_dates <= last_front_fixing).sum())
    return fixing_dates, n1, len(fixing_dates) - n1

def fixing_thetas(fixing_dates, n1, day):
    """Year fractions from `day` to each fixing, split by leg."""
    thetas = ((fixing_dates - pd.Timestamp(day)).days / 365.0).to_numpy()
    return list(thetas[:n1]), list(thetas[n1:])

def get_smile(day_data, contract, max_rel_spread=0.5, min_mid=0.05):
    """Implied vols from liquid out-of-the-money quotes, interpolated with PCHIP."""
    quotes = day_data[day_data['underlying_ticker'] == contract]
    quotes = quotes[quotes[['option_bid', 'option_ask']].notna().all(axis=1) | quotes['settlement_price'].notna()]
    if quotes.empty:
        return None
    F = quotes['underlying_settlement'].iloc[0]
    if pd.isna(F) or not np.isfinite(F) or F <= 0:
        return None

    strikes, vols = [], []
    for _, ligne in quotes.iterrows():
        bid, ask, K = ligne['option_bid'], ligne['option_ask'], ligne['strike']
        if pd.isna(K) or not np.isfinite(K) or K <= 0:
            continue

        if pd.notna(bid) and pd.notna(ask):
            prix = (bid + ask) / 2
            # Liquidity filter
            if bid <= 0 or ask <= bid or prix < min_mid or (ask - bid) / prix > max_rel_spread:
                continue
        else:
            # From June 2020 the file only has settlement prices (settlement = mid when both exist)
            prix = ligne['settlement_price']
            if pd.isna(prix) or prix < min_mid:
                continue

        # Out-of-the-money only: calls above F, puts below F
        if ligne['option_type'] == 'Call' and K >= F:
            prix_call = prix
        elif ligne['option_type'] == 'Put' and K < F:
            prix_call = prix + F - K        # put-call parity with r = 0
        else:
            continue

        T_days = ligne['time_to_expiry_days']
        if pd.isna(T_days) or not np.isfinite(T_days) or T_days <= 0:
            continue
        T = float(T_days) / 365.0
        vol = vol_implicite(prix_call, F, K, T)
        if 0.01 < vol < 4.9:                # drop vols stuck on the bisection bounds
            strikes.append(float(K))
            vols.append(float(vol))

    if len(strikes) < 3:
        return None
    curve = pd.Series(vols, index=strikes).groupby(level=0).median().sort_index()
    if len(curve) < 3:
        return None
    strikes, vols = curve.index.to_numpy(dtype=float), curve.to_numpy(dtype=float)
    return {'F': float(F), 'strikes': strikes, 'vols': vols,
            'pchip': PchipInterpolator(strikes, vols, extrapolate=False)}

def read_vol(smile, K):
    """Smile volatility at strike K, flat outside the quoted range."""
    K = min(max(K, smile['strikes'][0]), smile['strikes'][-1])
    return float(smile['pchip'](K))

def basket_variance(sigma1, sigma2, theta_1, theta_2, f1, f2, w1, w2, n1, n2, rho):
    """Same formulas as variance_totale, with rho passed explicitly (safe when n1==0 or n2==0)."""
    if n1 > 0:
        var_A1 = sum((2 * (n1 - k) + 1) * (math.exp(sigma1**2 * theta_1[k-1]) - 1) for k in range(1, n1 + 1))
        var_A1 *= (f1**2 / n1**2)
    else:
        var_A1 = 0.0

    if n2 > 0:
        var_A2 = sum((2 * (n2 - j) + 1) * (math.exp(sigma2**2 * theta_2[j-1]) - 1) for j in range(1, n2 + 1))
        var_A2 *= (f2**2 / n2**2)
    else:
        var_A2 = 0.0

    if n1 > 0 and n2 > 0:
        cov = sum(math.exp(rho * sigma1 * sigma2 * theta_1[k-1]) - 1 for k in range(1, n1 + 1))
        cov *= (f1 * f2 / n1)
    else:
        cov = 0.0

    return (w1**2 * var_A1) + (w2**2 * var_A2) + (2 * w1 * w2 * cov)

def price_asian(K, option_type, f1, f2, smile1, smile2, rho, theta_1, theta_2, D=1.0,
                realized_sum=0.0, n_total=None):
    """Moment-matching price of the Asian basket call/put, per barrel.

    Supports both pre-fixing valuation (`realized_sum=0.0, n_total=None`) and mid/end fixing-month
    valuation where `theta_1` and `theta_2` hold only the remaining future fixings (> 0) and
    `realized_sum` is the sum of already-observed fixing settlement prices out of `n_total`.
    """
    option_type = option_type.lower()
    n1, n2 = len(theta_1), len(theta_2)
    R = n1 + n2
    N = R if n_total is None else int(n_total)

    if R == 0:
        A = realized_sum / N
        payoff = max(A - K, 0.0) if option_type == 'call' else max(K - A, 0.0)
        return D * payoff

    w1, w2 = n1 / R, n2 / R
    f1_val = float(f1) if n1 > 0 else 0.0
    f2_val = float(f2) if n2 > 0 else 0.0
    F_rem = w1 * f1_val + w2 * f2_val
    F_avg = (realized_sum + n1 * f1_val + n2 * f2_val) / N
    K_eff = (N * K - realized_sum) / R

    if K_eff <= 0.0:
        return D * (F_avg - K) if option_type == 'call' else 0.0

    sigma1 = read_vol(smile1, f1_val * K / F_avg) if (n1 > 0 and smile1 is not None) else 0.0
    sigma2 = read_vol(smile2, f2_val * K / F_avg) if (n2 > 0 and smile2 is not None) else 0.0

    var = basket_variance(sigma1, sigma2, theta_1, theta_2, f1_val, f2_val, w1, w2, n1, n2, rho)
    if var <= 0.0 or F_rem <= 0.0:
        payoff = max(F_rem - K_eff, 0.0) if option_type == 'call' else max(K_eff - F_rem, 0.0)
        return D * (R / N) * payoff

    v = math.sqrt(math.log(1.0 + var / (F_rem ** 2)))
    if v <= 1e-12:
        payoff = max(F_rem - K_eff, 0.0) if option_type == 'call' else max(K_eff - F_rem, 0.0)
        return D * (R / N) * payoff

    return D * (R / N) * float(black_76(F_rem, K_eff, v, 0, 1.0, option_type))

def solve_put_strike(call_price, f1, f2, smile1, smile2, rho, theta_1, theta_2, D=1.0, K_call=78.0):
    """Bisection on K_put such that Put(K_put) = Call(K_call)."""
    bas, haut = 1.0, K_call
    for _ in range(100):
        K_put = (bas + haut) / 2
        prix_put = price_asian(K_put, 'put', f1, f2, smile1, smile2, rho, theta_1, theta_2, D)
        if prix_put > call_price:
            haut = K_put
        else:
            bas = K_put
        if haut - bas < 1e-8:
            break
    return K_put

def discount_factor(day_data, day, payment_date):
    """SOFR discount factor (the dataset gives one overnight rate per day, in %)."""
    r = day_data['sofr_rate'].iloc[0] / 100
    return math.exp(-r * (pd.Timestamp(payment_date) - pd.Timestamp(day)).days / 365)

def estimate_rho_rolling(log_returns, tickers, day, window=60, min_obs=20, default=0.99):
    """Correlation of daily log-returns over the last `window` days up to `day`."""
    r = log_returns.loc[:day].dropna().tail(window)
    if len(r) < min_obs:
        return default
    return r[tickers[0]].corr(r[tickers[1]])


def collar_value(f1, f2, smile1, smile2, rho, theta_1, theta_2, D, K_put, K_call=78.0, notional=1_000_000,
                 realized_sum=0.0, n_total=None):
    """Market maker's position in $: long Put(K_put), short Call(K_call)."""
    put = price_asian(K_put, 'put', f1, f2, smile1, smile2, rho, theta_1, theta_2, D,
                      realized_sum=realized_sum, n_total=n_total)
    call = price_asian(K_call, 'call', f1, f2, smile1, smile2, rho, theta_1, theta_2, D,
                       realized_sum=realized_sum, n_total=n_total)
    return notional * (put - call)

def collar_greeks(f1, f2, smile1, smile2, rho, theta_1, theta_2, D, K_put, bump=0.01, K_call=78.0, notional=1_000_000,
                  realized_sum=0.0, n_total=None):
    """Value, delta (bbl) and gamma (bbl per $) for a parallel move of both futures, by bump and reprice."""
    kw = dict(K_call=K_call, notional=notional, realized_sum=realized_sum, n_total=n_total)
    V = collar_value(f1, f2, smile1, smile2, rho, theta_1, theta_2, D, K_put, **kw)
    if len(theta_1) + len(theta_2) == 0:
        return V, 0.0, 0.0
    ref_f = float(f1) if (len(theta_1) > 0 and np.isfinite(f1)) else float(f2)
    h = bump * ref_f
    f1_up = (f1 + h) if (len(theta_1) > 0 and np.isfinite(f1)) else f1
    f1_dn = (f1 - h) if (len(theta_1) > 0 and np.isfinite(f1)) else f1
    f2_up = (f2 + h) if (len(theta_2) > 0 and np.isfinite(f2)) else f2
    f2_dn = (f2 - h) if (len(theta_2) > 0 and np.isfinite(f2)) else f2
    V_up = collar_value(f1_up, f2_up, smile1, smile2, rho, theta_1, theta_2, D, K_put, **kw)
    V_down = collar_value(f1_dn, f2_dn, smile1, smile2, rho, theta_1, theta_2, D, K_put, **kw)
    delta = (V_up - V_down) / (2 * h)
    gamma = (V_up - 2 * V + V_down) / h**2
    return V, delta, gamma


def collar_leg_deltas(f1, f2, smile1, smile2, rho, theta_1, theta_2, D, K_put, bump=0.01, K_call=78.0, notional=1_000_000,
                      realized_sum=0.0, n_total=None):
    """Separate deltas (bbl) wrt leg-1 future (f1) and leg-2 future (f2), by central finite differences."""
    kw = dict(K_call=K_call, notional=notional, realized_sum=realized_sum, n_total=n_total)
    if len(theta_1) > 0 and np.isfinite(f1):
        h1 = bump * float(f1)
        d1 = (collar_value(f1 + h1, f2, smile1, smile2, rho, theta_1, theta_2, D, K_put, **kw)
              - collar_value(f1 - h1, f2, smile1, smile2, rho, theta_1, theta_2, D, K_put, **kw)) / (2 * h1)
    else:
        d1 = 0.0
    if len(theta_2) > 0 and np.isfinite(f2):
        h2 = bump * float(f2)
        d2 = (collar_value(f1, f2 + h2, smile1, smile2, rho, theta_1, theta_2, D, K_put, **kw)
              - collar_value(f1, f2 - h2, smile1, smile2, rho, theta_1, theta_2, D, K_put, **kw)) / (2 * h2)
    else:
        d2 = 0.0
    return d1, d2

def black_76_greeks(F, K, sigma, T, option_type='call'):
    """Closed-form Black-76 delta, gamma and vega per barrel (r = 0)."""
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    delta = norm.cdf(d1) if option_type == 'call' else norm.cdf(d1) - 1
    gamma = norm.pdf(d1) / (F * sigma * np.sqrt(T))
    vega = F * norm.pdf(d1) * np.sqrt(T)
    return delta, gamma, vega


def option_quote(day_data, contract, option_type, strike):
    """Price (mid, or settlement when there is no bid/ask), half bid-ask spread and time to expiry of a listed option."""
    q = day_data[(day_data['underlying_ticker'] == contract)
                 & (day_data['option_type'] == option_type)
                 & (day_data['strike'] == strike)]
    if q.empty:
        return None
    ligne = q.iloc[0]
    T = ligne['time_to_expiry_days'] / 365
    if pd.notna(ligne['option_bid']) and pd.notna(ligne['option_ask']):
        return (ligne['option_bid'] + ligne['option_ask']) / 2, (ligne['option_ask'] - ligne['option_bid']) / 2, T
    return ligne['settlement_price'], np.nan, T


def backtest_delta_gamma(greeks, df, smiles_by_day, futures_prices, contract, hedge_option,
                         use_gamma=True, half_spread_opt=0.12, half_spread_fut=0.03, band=0.0,
                         K_put=None, K_call=78.0, max_option_position=3e6):
    """Daily delta (and gamma) hedge of the collar with one futures contract and one listed option.
    hedge_option: ('Put', 45.0) for a fixed option, or 'auto' for the listed call closest to K_call when
    the collar is short gamma and the listed put closest to K_put when it is long gamma (round strikes,
    kept as long as the sign of the gamma does not change).
    half_spread_* are used on days without bid/ask quotes. Options are only traded when the position
    is more than `band` (in % of the target) away from the gamma-neutral quantity, or when the hedging
    option changes; futures are rebalanced daily."""
    days = greeks.index
    data_by_day = dict(tuple(df[df['date'].isin(days)].groupby('date')))

    held, n_opt, q_fut, cash = None, 0.0, 0.0, 0.0
    rows = []
    for i, day in enumerate(days):
        day_data = data_by_day[day]
        quotes = day_data[day_data['underlying_ticker'] == contract]
        smile = smiles_by_day[day][contract]
        F = futures_prices.at[day, contract]
        t_vals = quotes['time_to_expiry_days'].dropna()
        T = float(t_vals.iloc[0]) / 365.0 if not t_vals.empty else 1.0 / 365.0
        if not np.isfinite(T) or T <= 0:
            T = 1.0 / 365.0
        half_fut = (quotes['underlying_ask'].iloc[0] - quotes['underlying_bid'].iloc[0]) / 2
        if pd.isna(half_fut) or not np.isfinite(float(half_fut)) or float(half_fut) < 0:
            half_fut = half_spread_fut
        else:
            half_fut = float(half_fut)

        def quote(option):
            """Price and half spread of an option; model price if the strike is not listed today."""
            q = option_quote(day_data, contract, *option)
            if q is None or not np.isfinite(q[0]):
                return float(black_76(F, option[1], read_vol(smile, option[1]), 0, T, option[0].lower())), half_spread_opt
            prix, half, _ = q
            return prix, (half_spread_opt if np.isnan(half) else half)

        # 1. P&L of the positions held since yesterday (futures and options are settled daily in cash)
        pnl_collar = pnl_opt = pnl_fut = interest = 0.0
        if i > 0:
            pnl_collar = greeks.at[day, 'value'] - greeks.at[prev_day, 'value']
            if held is not None:
                pnl_opt = n_opt * (quote(held)[0] - prev_opt)
            pnl_fut = q_fut * (F - prev_F)
            interest = cash * prev_r * (day - prev_day).days / 365

        # 2. Hedging option of the day
        gamma_c = greeks.at[day, 'gamma']
        if hedge_option == 'auto':
            option_type, K_target = ('Call', K_call) if gamma_c < 0 else ('Put', K_put)
            # Round strikes only: they stay listed over the whole sample
            listed = quotes[(quotes['option_type'] == option_type) & (quotes['strike'] % 5 == 0)].dropna(subset=['settlement_price'])
            if listed.empty:
                listed = quotes[quotes['option_type'] == option_type].dropna(subset=['settlement_price'])
            if listed.empty:
                listed = quotes[quotes['option_type'] == option_type]
            if held is not None and held[0] == option_type and held[1] in listed['strike'].values:
                target = held                      # same gamma sign: keep the option already held
            elif listed.empty:
                target = (option_type, float(round(K_target / 5.0) * 5.0))
            else:
                target = (option_type, float(listed['strike'].iloc[(listed['strike'] - K_target).abs().argmin()]))
        else:
            target = hedge_option
        delta_o, gamma_o, _ = black_76_greeks(F, target[1], read_vol(smile, target[1]), T, target[0].lower())
        if use_gamma:
            raw_n = -gamma_c / gamma_o if gamma_o > 1e-12 else np.sign(-gamma_c) * max_option_position
            n_target = float(np.clip(raw_n, -max_option_position, max_option_position))
        else:
            n_target = 0.0

        # 3. Option trades: a new option means closing the old position and opening the new one
        cost = 0.0
        if target != held:
            if held is not None:
                cost += abs(n_opt) * quote(held)[1]
            new_n = n_target
            cost += abs(new_n) * quote(target)[1]
            rebalance = True
        else:
            rebalance = abs(n_target - n_opt) > band * abs(n_target)
            new_n = n_target if rebalance else n_opt
            cost += abs(new_n - n_opt) * quote(target)[1]

        # 4. Futures cancel the remaining delta
        new_q = -(greeks.at[day, 'delta'] + new_n * delta_o)
        cost += abs(new_q - q_fut) * half_fut

        cash += pnl_opt + pnl_fut + interest - cost
        rows.append({'date': day, 'collar': greeks.at[day, 'value'], 'cash': cash,
                     'portfolio': greeks.at[day, 'value'] + cash,
                     'pnl': pnl_collar + pnl_opt + pnl_fut + interest - cost,
                     'pnl_collar': pnl_collar, 'pnl_options': pnl_opt, 'pnl_futures': pnl_fut,
                     'interest': interest, 'cost': cost,
                     'option': f"{target[0]} {target[1]:g}", 'n_options': new_n, 'q_futures': new_q,
                     'options_traded': rebalance and new_n != 0,
                     'residual_gamma': gamma_c + new_n * gamma_o})

        held, n_opt, q_fut = target, new_n, new_q
        prev_day, prev_opt, prev_F = day, quote(held)[0], F
        prev_r = day_data['sofr_rate'].iloc[0] / 100

    return pd.DataFrame(rows).set_index('date')

def minimum_variance_position(
    futures_changes, collar_changes, delta_target,
    active, window=60, min_obs=20,
):
    """Return rolling OLS minimum-variance hedge positions (bbl), sample size, and method."""
    active = np.asarray(active, dtype=bool)
    positions = np.zeros(2)

    if not active.any():
        return positions, 0, "settled"

    X = np.asarray(futures_changes, dtype=float).reshape(-1, 2)[:, active]
    y = np.asarray(collar_changes, dtype=float)

    valid = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[valid][-window:], y[valid][-window:]

    if len(y) >= min_obs:
        X_centered = X - X.mean(axis=0)
        beta, _, rank, _ = np.linalg.lstsq(
            X_centered, y - y.mean(), rcond=1e-8
        )
        if rank == X_centered.shape[1]:
            positions[active] = -beta
            return positions, len(y), "minimum_variance"

    positions[active] = np.asarray(delta_target)[active]
    return positions, len(y), "delta_fallback"

def build_hedge_option_marks(df, option_specs):
    """Build daily market marks and half-spreads for selected listed hedge options."""
    marks = {}

    for ticker, option_type, strike, fallback_half_spread in option_specs:
        rows = df.loc[
            df["underlying_ticker"].eq(ticker)
            & df["option_type"].str.lower().eq(option_type.lower())
            & df["strike"].eq(strike)
        ].copy()

        expiries = pd.to_datetime(rows["expiration"]).dropna().dt.normalize().unique()
        if len(expiries) != 1:
            raise ValueError(
                f"Expected a single option expiry for {ticker} {option_type} {strike}, "
                f"found {len(expiries)}."
            )

        expiry = pd.Timestamp(expiries[0])
        bid = rows["option_bid"]
        ask = rows["option_ask"]
        valid_quote = np.isfinite(bid) & np.isfinite(ask) & bid.ge(0) & ask.ge(bid)
        settlement = rows["settlement_price"]
        valid_settlement = np.isfinite(settlement) & settlement.ge(0)

        rows["mark"] = settlement.where(valid_settlement).fillna(
            ((bid + ask) / 2).where(valid_quote)
        )
        rows["half_spread"] = ((ask - bid) / 2).where(
            valid_quote, fallback_half_spread
        )
        rows["date"] = pd.to_datetime(rows["date"]).dt.normalize()

        name = f"{ticker} {option_type} {strike:g}"
        daily_marks = (
            rows.dropna(subset=["mark"])
            .drop_duplicates("date")
            .set_index("date")[["mark", "half_spread"]]
            .sort_index()
        )

        # Close at the latest on the trading day prior to option expiry
        close_by = expiry - pd.offsets.BDay(1)
        marks[name] = (daily_marks, close_by)

    return marks


def residual_minvar_position(
    instrument_changes, delta_residuals, baseline, eligible,
    window=60, min_obs=20, ridge=0.1,
):
    """Add a ridge-regularized minimum-variance correction on top of the delta hedge."""
    baseline = np.asarray(baseline, dtype=float)
    eligible = np.asarray(eligible, dtype=bool)
    target = baseline.copy()

    if not eligible.any():
        return target, 0, "delta_only"

    X = np.asarray(instrument_changes, dtype=float).reshape(-1, baseline.size)
    X = X[:, eligible]
    y = np.asarray(delta_residuals, dtype=float)

    # Restrict to rolling calendar window, then keep complete observations
    X, y = X[-window:], y[-window:]
    valid = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[valid], y[valid]

    if len(y) < min_obs:
        return target, len(y), "delta_fallback"

    X = X - X.mean(axis=0)
    y = y - y.mean()
    covariance = X.T @ X / len(y)
    cross_covariance = X.T @ y / len(y)
    scale = np.trace(covariance) / covariance.shape[0]

    if scale <= 0:
        return target, len(y), "delta_fallback"

    penalty = ridge * scale * np.eye(covariance.shape[0])
    correction = np.linalg.solve(covariance + penalty, cross_covariance)
    target[eligible] -= correction

    return target, len(y), "residual_minvar"

# ---------------------------------------------------------------------------
# Vega of the collar
# ---------------------------------------------------------------------------
def shift_smile(smile, dvol):
    """Parallel shift of a smile dict (same strikes, vols + dvol)."""
    vols = np.maximum(np.asarray(smile['vols'], float) + dvol, 1e-4)
    out = dict(smile)
    out['vols'] = vols
    out['pchip'] = PchipInterpolator(smile['strikes'], vols, extrapolate=False)
    return out


def collar_vega(f1, f2, smile1, smile2, rho, theta_1, theta_2, D, K_put, dvol=0.01, K_call=78.0, notional=1_000_000):
    """Collar vega in $ per unit of volatility (divide by 100 for one volatility point).

    Parallel shift of both smiles by +/- dvol, bump and reprice with the collar pricer.
    """
    args = (rho, theta_1, theta_2, D, K_put, K_call, notional)
    up = collar_value(f1, f2, shift_smile(smile1, dvol), shift_smile(smile2, dvol), *args)
    dn = collar_value(f1, f2, shift_smile(smile1, -dvol), shift_smile(smile2, -dvol), *args)
    return (up - dn) / (2 * dvol)


def add_vega(greeks, calibration, smiles_by_day, tickers, fixing_dates, n1, K_put, dvol=0.01, K_call=78.0, notional=1_000_000):
    """Return a copy of the daily `greeks` table with a 'vega' column and 'vega_pnl'.

    vega_pnl = vega * (next-day change of the Apr21 ATM volatility): the P&L left by a hedge that
    is not vega-hedged (the analogue of 1/2 Gamma dF^2 for gamma).
    """
    out = greeks.copy()
    vega = []
    for day in out.index:
        sm = smiles_by_day[day]
        th1, th2 = fixing_thetas(fixing_dates, n1, day)
        vega.append(collar_vega(calibration.at[day, 'f1'], calibration.at[day, 'f2'],
                                sm[tickers[0]], sm[tickers[1]], calibration.at[day, 'rho'],
                                th1, th2, calibration.at[day, 'D'], K_put, dvol,
                                K_call=K_call, notional=notional))
    out['vega'] = vega
    dsig = calibration['atm_vol_1'].shift(-1).reindex(out.index) - calibration['atm_vol_1'].reindex(out.index)
    out['vega_pnl'] = out['vega'] * dsig
    return out


# ---------------------------------------------------------------------------
# Backtest: delta hedge with futures + vega (or gamma and vega) hedge with listed options
# ---------------------------------------------------------------------------
def backtest_delta_vega(greeks, df, smiles_by_day, futures_prices, contract, hedge_options,
                        neutralize=('vega',), half_spread_opt=0.12, half_spread_fut=0.03,
                        band=0.0, roll_band=0.10, max_option_position=3e6,
                        K_put=None, K_call=78.0):
    """Daily hedge of the collar: futures for the delta, listed options for the vega (and the gamma).

    hedge_options : list of options, each ('Put', 45.0) / ('Call', 80.0) (fixed), 'atm' (a call on the
                    contract whose strike is the round strike, multiple of 5, closest to the futures price,
                    kept while |ln(K/F)| <= roll_band), or 'auto' (round Call closest to K_call when collar
                    vega < 0 and round Put closest to K_put when collar vega >= 0); a string alone means [s].
    neutralize    : greeks set to zero with the options, one option per greek:
                    ('vega',) with one option, ('gamma', 'vega') with two options (2x2 linear system),
                    () for a delta-only hedge.
    band          : an option position is changed only if it differs from its target by more than
                    band * |target| (in %), or if the option itself changes.
    max_option_position : cap on each option position (barrels). An option whose greeks are close to zero
                    (e.g. a far out-of-the-money call after a crash) would otherwise get an explosive
                    vega-neutral quantity; when the cap binds the residual greek is not zero (see
                    'residual_vega', 'residual_gamma').
    The option greeks use the smile volatility at the option strike (Black-76), as in functions.py.
    """
    slots = [hedge_options] if isinstance(hedge_options, str) else list(hedge_options)
    if len(slots) != len(neutralize):
        raise ValueError("One hedging option per neutralised greek.")
    days = greeks.index
    data_by_day = dict(tuple(df[df['date'].isin(days)].groupby('date')))
    n_opt_slots = len(slots)

    held = [None] * n_opt_slots              # options held (type, strike)
    n_opt = np.zeros(n_opt_slots)            # positions in barrels
    prev_opt_price = [np.nan] * n_opt_slots
    q_fut, rows = 0.0, []
    for i, day in enumerate(days):
        day_data = data_by_day[day]
        quotes = day_data[day_data['underlying_ticker'] == contract]
        smile = smiles_by_day[day][contract]
        F = futures_prices.at[day, contract]
        t_vals = quotes['time_to_expiry_days'].dropna()
        T = float(t_vals.iloc[0]) / 365.0 if not t_vals.empty else 1.0 / 365.0
        if not np.isfinite(T) or T <= 0:
            T = 1.0 / 365.0
        half_fut = (quotes['underlying_ask'].iloc[0] - quotes['underlying_bid'].iloc[0]) / 2
        if pd.isna(half_fut) or not np.isfinite(float(half_fut)) or float(half_fut) < 0:
            half_fut = half_spread_fut
        else:
            half_fut = float(half_fut)

        def quote(option):
            """Price and half spread of an option; model price if the strike is not listed today."""
            q = option_quote(day_data, contract, *option)
            if q is None or not np.isfinite(q[0]):
                return float(black_76(F, option[1], read_vol(smile, option[1]), 0, T, option[0].lower())), half_spread_opt
            prix, half, _ = q
            return prix, (half_spread_opt if np.isnan(half) else half)

        # 1. P&L of the positions held since yesterday
        pnl_collar = pnl_opt = pnl_fut = interest = 0.0
        if i > 0:
            pnl_collar = greeks.at[day, 'value'] - greeks.at[prev_day, 'value']
            for j, opt in enumerate(held):
                if opt is not None and n_opt[j] != 0.0:
                    pnl_opt += n_opt[j] * (quote(opt)[0] - prev_opt_price[j])
            pnl_fut = q_fut * (F - prev_F)
            interest = cash * prev_r * (day - prev_day).days / 365 if i > 0 else 0.0

        # 2. Hedging options of the day
        listed = quotes[(quotes['option_type'] == 'Call') & (quotes['strike'] % 5 == 0)].dropna(subset=['settlement_price'])
        if listed.empty:
            listed = quotes[quotes['option_type'] == 'Call'].dropna(subset=['settlement_price'])
        if listed.empty:
            listed = quotes[quotes['option_type'] == 'Call']
        targets = []
        fixed_strikes = {spec[1] for spec in slots if not isinstance(spec, str)}
        # a call and a put with the same strike have the same gamma and vega: avoid a singular system
        candidates = listed[~listed['strike'].isin(fixed_strikes)]
        if candidates.empty:
            candidates = listed
        for j, spec in enumerate(slots):
            if spec == 'auto':
                opt_type, K_tgt = ('Call', K_call) if greeks.at[day, 'vega'] < 0 else ('Put', K_put)
                auto_list = quotes[(quotes['option_type'] == opt_type) & (quotes['strike'] % 5 == 0)].dropna(subset=['settlement_price'])
                if auto_list.empty:
                    auto_list = quotes[quotes['option_type'] == opt_type].dropna(subset=['settlement_price'])
                if auto_list.empty:
                    auto_list = quotes[quotes['option_type'] == opt_type]
                cur = held[j]
                if cur is not None and cur[0] == opt_type and cur[1] in auto_list['strike'].values:
                    targets.append(cur)
                elif auto_list.empty:
                    targets.append((opt_type, float(round(K_tgt / 5.0) * 5.0)))
                else:
                    targets.append((opt_type, float(auto_list['strike'].iloc[(auto_list['strike'] - K_tgt).abs().argmin()])))
                continue
            if spec != 'atm':
                targets.append(spec)
                continue
            cur = held[j]
            if cur is not None and cur[1] in candidates['strike'].values and abs(np.log(cur[1] / F)) <= roll_band:
                targets.append(cur)
            elif candidates.empty:
                targets.append(('Call', float(round(F / 5.0) * 5.0)))
            else:
                targets.append(('Call', float(candidates['strike'].iloc[(candidates['strike'] - F).abs().argmin()])))
        if targets:
            g = np.array([black_76_greeks(F, o[1], read_vol(smile, o[1]), T, o[0].lower()) for o in targets])
            delta_o, gamma_o, vega_o = g[:, 0], g[:, 1], g[:, 2]
        else:                                    # delta-only hedge: no option
            delta_o = gamma_o = vega_o = np.zeros(0)
        collar_g = {'gamma': greeks.at[day, 'gamma'], 'vega': greeks.at[day, 'vega']}
        if len(neutralize) == 0:
            n_target = np.zeros(n_opt_slots)
        else:
            col = {'gamma': gamma_o, 'vega': vega_o}
            A = np.array([col[name] for name in neutralize])
            b = -np.array([collar_g[name] for name in neutralize])
            if len(neutralize) > 1:
                n_target = np.linalg.lstsq(A, b, rcond=1e-10)[0]
            else:
                denom = A[0, 0]
                n_target = b / denom if abs(denom) > 1e-12 else np.sign(b) * max_option_position
            n_target = np.clip(n_target, -max_option_position, max_option_position)

        # 3. Option trades: a new option means closing the old position and opening the new one
        cost, new_n, traded = 0.0, n_opt.copy(), False
        for j, target in enumerate(targets):
            if target != held[j]:
                if held[j] is not None:
                    cost += abs(n_opt[j]) * quote(held[j])[1]
                new_n[j] = n_target[j]
                cost += abs(new_n[j]) * quote(target)[1]
                traded = traded or new_n[j] != 0
            else:
                if abs(n_target[j] - n_opt[j]) > band * abs(n_target[j]):
                    new_n[j] = n_target[j]
                    traded = traded or new_n[j] != n_opt[j]
                cost += abs(new_n[j] - n_opt[j]) * quote(target)[1]

        # 4. Futures cancel the remaining delta
        new_q = -(greeks.at[day, 'delta'] + float(np.dot(new_n, delta_o)))
        cost += abs(new_q - q_fut) * half_fut

        cash = (cash if i > 0 else 0.0) + pnl_opt + pnl_fut + interest - cost
        rows.append({'date': day, 'collar': greeks.at[day, 'value'], 'cash': cash,
                     'portfolio': greeks.at[day, 'value'] + cash,
                     'pnl': pnl_collar + pnl_opt + pnl_fut + interest - cost,
                     'pnl_collar': pnl_collar, 'pnl_options': pnl_opt, 'pnl_futures': pnl_fut,
                     'interest': interest, 'cost': cost,
                     'option': ' + '.join(f"{t[0]} {t[1]:g}" for t in targets),
                     'n_options': new_n[0] if n_opt_slots else 0.0, 'n_options_2': new_n[1] if n_opt_slots > 1 else 0.0,
                     'q_futures': new_q, 'options_traded': traded,
                     'residual_vega': collar_g['vega'] + float(np.dot(new_n, vega_o)),
                     'residual_gamma': collar_g['gamma'] + float(np.dot(new_n, gamma_o))})

        held, n_opt, q_fut = list(targets), new_n, new_q
        prev_day, prev_F = day, F
        prev_opt_price = [quote(o)[0] for o in held]
        prev_r = day_data['sofr_rate'].iloc[0] / 100

    return pd.DataFrame(rows).set_index('date')


# ---------------------------------------------------------------------------
# Backtest: delta-only hedge with rebalancing band + unified strategy runners
# ---------------------------------------------------------------------------
def backtest_delta(greeks, df, smiles_by_day, futures_prices, contract,
                   half_spread_fut=0.03, band=0.0, tickers=None):
    """Daily delta-only hedge of the collar with front-month (or 2-leg) futures and a rebalancing band.

    Same P&L accounting, cash interest, and spread conventions as `backtest_delta_gamma` and
    `backtest_delta_vega`. Futures are opened on day 0 and rebalanced only when the position
    is more than `band` (in % of the target) away from `-delta`. Setting `band=0.0` rebalances
    daily and reproduces `backtest_delta_gamma(..., use_gamma=False)`.
    When `tickers=(leg1, leg2)` and `delta_1`/`delta_2` are in `greeks`, hedges both legs separately
    (supporting full-horizon backtests through the final fixing month).
    """
    days = greeks.index
    data_by_day = dict(tuple(df[df['date'].isin(days)].groupby('date')))
    two_legs = (
        tickers is not None
        and len(tickers) == 2
        and 'delta_1' in greeks.columns
        and 'delta_2' in greeks.columns
    )
    leg1 = tickers[0] if two_legs else contract
    leg2 = tickers[1] if two_legs else None

    q1, q2, cash = 0.0, 0.0, 0.0
    prev_day = prev_F1 = prev_F2 = prev_r = None
    rows = []
    for i, day in enumerate(days):
        day_data = data_by_day[day]
        quotes1 = day_data[day_data['underlying_ticker'] == leg1]
        F1 = float(futures_prices.at[day, leg1]) if (day in futures_prices.index and leg1 in futures_prices.columns) else np.nan
        half_fut1 = np.nan
        if not quotes1.empty:
            hf1 = (quotes1['underlying_ask'].iloc[0] - quotes1['underlying_bid'].iloc[0]) / 2.0
            if pd.notna(hf1) and np.isfinite(float(hf1)) and float(hf1) >= 0:
                half_fut1 = float(hf1)
        if pd.isna(half_fut1):
            half_fut1 = half_spread_fut

        F2 = np.nan
        half_fut2 = half_spread_fut
        if two_legs:
            F2 = float(futures_prices.at[day, leg2]) if (day in futures_prices.index and leg2 in futures_prices.columns) else np.nan
            quotes2 = day_data[day_data['underlying_ticker'] == leg2]
            if not quotes2.empty:
                hf2 = (quotes2['underlying_ask'].iloc[0] - quotes2['underlying_bid'].iloc[0]) / 2.0
                if pd.notna(hf2) and np.isfinite(float(hf2)) and float(hf2) >= 0:
                    half_fut2 = float(hf2)

        # 1. P&L of the positions held since yesterday
        pnl_collar = pnl_fut = interest = 0.0
        if i > 0:
            pnl_collar = greeks.at[day, 'value'] - greeks.at[prev_day, 'value']
            if q1 != 0.0 and np.isfinite(F1) and np.isfinite(prev_F1):
                pnl_fut += q1 * (F1 - prev_F1)
            if two_legs and q2 != 0.0 and np.isfinite(F2) and np.isfinite(prev_F2):
                pnl_fut += q2 * (F2 - prev_F2)
            interest = cash * prev_r * (day - prev_day).days / 365.0

        # 2. Target delta-neutral futures quantity with relative rebalancing band
        if two_legs:
            d1 = float(greeks.at[day, 'delta_1'])
            d2 = float(greeks.at[day, 'delta_2'])
            q1_target = -d1 if np.isfinite(F1) else 0.0
            q2_target = -d2 if np.isfinite(F2) else 0.0
        else:
            d1 = float(greeks.at[day, 'delta'])
            d2 = 0.0
            q1_target = -d1 if np.isfinite(F1) else 0.0
            q2_target = 0.0

        if i == 0:
            rebal1, new_q1 = True, q1_target
            rebal2, new_q2 = two_legs, q2_target
        else:
            rebal1 = (q1_target == 0.0 and q1 != 0.0) or (abs(q1_target - q1) > band * abs(q1_target))
            new_q1 = q1_target if rebal1 else q1
            if two_legs:
                rebal2 = (q2_target == 0.0 and q2 != 0.0) or (abs(q2_target - q2) > band * abs(q2_target))
                new_q2 = q2_target if rebal2 else q2
            else:
                rebal2, new_q2 = False, 0.0

        traded = bool((rebal1 and (new_q1 != q1)) or (rebal2 and (new_q2 != q2)))
        cost = abs(new_q1 - q1) * half_fut1 + (abs(new_q2 - q2) * half_fut2 if two_legs else 0.0)

        cash += pnl_fut + interest - cost
        rows.append({
            'date': day,
            'collar': float(greeks.at[day, 'value']),
            'cash': cash,
            'portfolio': float(greeks.at[day, 'value']) + cash,
            'pnl': pnl_collar + pnl_fut + interest - cost,
            'pnl_collar': pnl_collar,
            'pnl_options': 0.0,
            'pnl_futures': pnl_fut,
            'interest': interest,
            'cost': cost,
            'option': 'none',
            'n_options': 0.0,
            'q_futures': new_q1,
            'q_futures_2': new_q2,
            'futures_traded': traded,
            'options_traded': False,
            'residual_delta': (d1 + d2) + (new_q1 + new_q2),
            'residual_gamma': float(greeks.at[day, 'gamma']),
        })

        q1, q2 = new_q1, new_q2
        prev_day, prev_F1, prev_F2 = day, F1, F2
        r_val = day_data['sofr_rate'].iloc[0]
        prev_r = 0.0 if pd.isna(r_val) else float(r_val) / 100.0

    return pd.DataFrame(rows).set_index('date')


def backtest_static_collar(greeks, df, smiles_by_day, futures_prices, contract,
                           K_put, K_call=78.0, hedge_ratio=1.0, notional=1_000_000,
                           half_spread_opt=0.12, half_spread_fut=0.03, band_fut=0.0,
                           tickers=None, fixing_dates=None, n1=None, unwind_in_fixing=True):
    """Static listed-collar hedge (Short listed Put + Long listed Call) + daily Delta hedge in futures.

    Replicates the OTC Asian collar leg-by-leg using the listed round-strike Put closest to `K_put`
    and listed round-strike Call closest to `K_call` on `contract`.
    - Before the fixing month, option positions are opened once on day 0 and never rebalanced.
    - When `fixing_dates` is provided (full-horizon backtest through the averaging month), the listed
      collar is unwound linearly in proportion to remaining fixings (`rem_total / total_fixings`)
      during the fixing month and closed completely at the latest on the last trading day before the
      listed options expire.
    - If `tickers` is None (or `delta_1`/`delta_2` absent from `greeks`), neutralizes the parallel
      residual Delta with front-month futures `contract` only.
    - If `tickers=(front, next)` and `delta_1`, `delta_2` are in `greeks`, neutralizes leg-1 Delta
      (plus listed options Delta) with `tickers[0]` and leg-2 Delta separately with `tickers[1]`.
    """
    days = greeks.index
    data_by_day = dict(tuple(df[df['date'].isin(days)].groupby('date')))
    two_legs = (
        tickers is not None
        and len(tickers) == 2
        and 'delta_1' in greeks.columns
        and 'delta_2' in greeks.columns
    )
    leg1 = tickers[0] if two_legs else contract
    leg2 = tickers[1] if two_legs else None

    # Pick nearest listed round strikes on day 0
    q0 = data_by_day[days[0]]
    q0 = q0[q0['underlying_ticker'] == leg1]

    def nearest_strike(opt_type, K_tgt):
        sub = q0[(q0['option_type'] == opt_type) & (q0['strike'] % 5 == 0)].dropna(subset=['settlement_price'])
        if sub.empty:
            sub = q0[q0['option_type'] == opt_type].dropna(subset=['settlement_price'])
        if sub.empty:
            sub = q0[q0['option_type'] == opt_type]
        if sub.empty:
            return float(round(K_tgt / 5.0) * 5.0)
        return float(sub['strike'].iloc[(sub['strike'] - K_tgt).abs().argmin()])

    put_opt = ('Put', nearest_strike('Put', K_put))
    call_opt = ('Call', nearest_strike('Call', K_call))

    # Listed option expiry date (used when running through the fixing month)
    opt_expiry = None
    if 'expiration' in q0.columns and q0['expiration'].notna().any():
        opt_expiry = pd.Timestamp(q0['expiration'].dropna().iloc[0])
        if opt_expiry.tzinfo is not None:
            opt_expiry = opt_expiry.tz_localize(None)
        opt_expiry = opt_expiry.normalize()
    elif fixing_dates is not None:
        opt_expiry = futures_expiry(leg1)

    total_fixings = len(fixing_dates) if fixing_dates is not None else None
    n1_fix = int(n1) if n1 is not None else total_fixings

    cur_n_put, cur_n_call = 0.0, 0.0
    q1, q2, cash = 0.0, 0.0, 0.0
    prev_day = prev_F1 = prev_F2 = prev_r = prev_p = prev_c = None
    rows = []

    for i, day in enumerate(days):
        day_data = data_by_day[day]
        quotes1 = day_data[day_data['underlying_ticker'] == leg1]
        smile = smiles_by_day[day].get(leg1)
        F1 = float(futures_prices.at[day, leg1]) if (day in futures_prices.index and leg1 in futures_prices.columns) else np.nan
        has_leg1_quotes = (not quotes1.empty) and np.isfinite(F1)
        t_vals = quotes1['time_to_expiry_days'].dropna() if has_leg1_quotes else pd.Series(dtype=float)
        T = float(t_vals.iloc[0]) / 365.0 if not t_vals.empty else 0.0
        if not np.isfinite(T) or T < 0.0:
            T = 0.0
        half_fut1 = half_spread_fut
        if has_leg1_quotes:
            hf1 = (quotes1['underlying_ask'].iloc[0] - quotes1['underlying_bid'].iloc[0]) / 2.0
            if pd.notna(hf1) and np.isfinite(float(hf1)) and float(hf1) >= 0:
                half_fut1 = float(hf1)

        F2 = np.nan
        half_fut2 = half_spread_fut
        if two_legs:
            F2 = float(futures_prices.at[day, leg2]) if (day in futures_prices.index and leg2 in futures_prices.columns) else np.nan
            quotes2 = day_data[day_data['underlying_ticker'] == leg2]
            if not quotes2.empty:
                hf2 = (quotes2['underlying_ask'].iloc[0] - quotes2['underlying_bid'].iloc[0]) / 2.0
                if pd.notna(hf2) and np.isfinite(float(hf2)) and float(hf2) >= 0:
                    half_fut2 = float(hf2)

        def quote(option):
            q = option_quote(day_data, leg1, *option)
            if q is None or pd.isna(q[0]) or not np.isfinite(float(q[0])):
                if smile is not None and T > 1e-6 and np.isfinite(F1):
                    return float(black_76(F1, option[1], read_vol(smile, option[1]), 0, T, option[0].lower())), half_spread_opt
                intr = max(F1 - option[1], 0.0) if option[0].lower() == 'call' else max(option[1] - F1, 0.0)
                return float(intr) if np.isfinite(F1) else 0.0, half_spread_opt
            prix, half, _ = q
            return float(prix), (half_spread_opt if pd.isna(half) else float(half))

        # Target option scale: 1.0 before fixing month; linear unwind during fixing month; 0 before expiry
        if fixing_dates is None:
            rem_total = 1
            rem_leg1 = 1
            target_scale = 1.0
        else:
            next_day = days[i + 1] if (i + 1) < len(days) else None
            rem_total = int((fixing_dates > day).sum())
            rem_leg1 = int((fixing_dates[:n1_fix] > day).sum())
            if i == len(days) - 1 or rem_total == 0 or rem_leg1 == 0:
                target_scale = 0.0
            elif next_day is not None and opt_expiry is not None and next_day >= opt_expiry:
                target_scale = 0.0
            elif not has_leg1_quotes or T <= 2.0 / 365.0:
                target_scale = 0.0
            elif day < fixing_dates[0]:
                target_scale = 1.0
            else:
                target_scale = (rem_total / total_fixings) if unwind_in_fixing else 1.0

        tgt_n_put = -hedge_ratio * notional * target_scale
        tgt_n_call = +hedge_ratio * notional * target_scale

        need_opt_quotes = (cur_n_put != 0.0) or (cur_n_call != 0.0) or (tgt_n_put != 0.0) or (tgt_n_call != 0.0)
        if need_opt_quotes:
            p_price, p_hs = quote(put_opt)
            c_price, c_hs = quote(call_opt)
        else:
            p_price = c_price = 0.0
            p_hs = c_hs = half_spread_opt

        # 1. P&L from yesterday's positions
        pnl_collar = pnl_opt = pnl_fut = interest = 0.0
        if i > 0:
            pnl_collar = float(greeks.at[day, 'value'] - greeks.at[prev_day, 'value'])
            if cur_n_put != 0.0 or cur_n_call != 0.0:
                pnl_opt = cur_n_put * (p_price - prev_p) + cur_n_call * (c_price - prev_c)
            if q1 != 0.0 and np.isfinite(F1) and np.isfinite(prev_F1):
                pnl_fut += q1 * (F1 - prev_F1)
            if two_legs and q2 != 0.0 and np.isfinite(F2) and np.isfinite(prev_F2):
                pnl_fut += q2 * (F2 - prev_F2)
            interest = cash * prev_r * (day - prev_day).days / 365.0

        # 2. Option transaction costs (day 0 opening + gradual fixing-month unwind if enabled)
        opt_traded = bool((tgt_n_put != cur_n_put) or (tgt_n_call != cur_n_call))
        opt_cost = abs(tgt_n_put - cur_n_put) * p_hs + abs(tgt_n_call - cur_n_call) * c_hs

        # 3. Residual Delta neutralized with 1 future (leg1) or 2 futures (leg1 & leg2 separately)
        if (tgt_n_put != 0.0 or tgt_n_call != 0.0) and smile is not None and T > 1e-6 and np.isfinite(F1):
            d_put, g_put, _ = black_76_greeks(F1, put_opt[1], read_vol(smile, put_opt[1]), T, 'put')
            d_call, g_call, _ = black_76_greeks(F1, call_opt[1], read_vol(smile, call_opt[1]), T, 'call')
            opt_delta = tgt_n_put * d_put + tgt_n_call * d_call
            opt_gamma = tgt_n_put * g_put + tgt_n_call * g_call
        else:
            opt_delta = 0.0
            opt_gamma = 0.0

        if two_legs:
            q1_tgt = 0.0 if (rem_leg1 == 0 and opt_delta == 0.0) or not np.isfinite(F1) else -(float(greeks.at[day, 'delta_1']) + opt_delta)
            q2_tgt = 0.0 if (rem_total == 0) or not np.isfinite(F2) else -float(greeks.at[day, 'delta_2'])
        else:
            close_leg1 = (rem_total == 0) or (not np.isfinite(F1))
            if fixing_dates is not None and not close_leg1:
                next_day = days[i + 1] if (i + 1) < len(days) else None
                if next_day is not None and next_day > futures_expiry(leg1):
                    close_leg1 = True
            q1_tgt = 0.0 if close_leg1 else -(float(greeks.at[day, 'delta']) + opt_delta)
            q2_tgt = 0.0

        if i == 0:
            rebal1, new_q1 = True, q1_tgt
            rebal2, new_q2 = two_legs, q2_tgt
        else:
            rebal1 = (q1_tgt == 0.0 and q1 != 0.0) or (abs(q1_tgt - q1) > band_fut * abs(q1_tgt))
            new_q1 = q1_tgt if rebal1 else q1
            if two_legs:
                rebal2 = (q2_tgt == 0.0 and q2 != 0.0) or (abs(q2_tgt - q2) > band_fut * abs(q2_tgt))
                new_q2 = q2_tgt if rebal2 else q2
            else:
                rebal2, new_q2 = False, 0.0

        cost = opt_cost + abs(new_q1 - q1) * half_fut1 + (abs(new_q2 - q2) * half_fut2 if two_legs else 0.0)
        cash += pnl_opt + pnl_fut + interest - cost

        rows.append({
            'date': day,
            'collar': float(greeks.at[day, 'value']),
            'cash': cash,
            'portfolio': float(greeks.at[day, 'value']) + cash,
            'pnl': pnl_collar + pnl_opt + pnl_fut + interest - cost,
            'pnl_collar': pnl_collar,
            'pnl_options': pnl_opt,
            'pnl_futures': pnl_fut,
            'interest': interest,
            'cost': cost,
            'option': f"Put {put_opt[1]:g} + Call {call_opt[1]:g}",
            'n_options': tgt_n_put,
            'n_options_2': tgt_n_call,
            'q_futures': new_q1,
            'q_futures_2': new_q2,
            'futures_traded': bool((rebal1 and (new_q1 != q1)) or (rebal2 and (new_q2 != q2))),
            'options_traded': opt_traded,
            'residual_gamma': float(greeks.at[day, 'gamma']) + opt_gamma,
        })

        cur_n_put, cur_n_call = tgt_n_put, tgt_n_call
        q1, q2 = new_q1, new_q2
        prev_day, prev_F1, prev_F2, prev_p, prev_c = day, F1, F2, p_price, c_price
        r_val = day_data['sofr_rate'].iloc[0]
        prev_r = 0.0 if pd.isna(r_val) else float(r_val) / 100.0

    return pd.DataFrame(rows).set_index('date')


def backtest_minimum_variance(
    greeks,
    df,
    smiles_by_day,
    futures_prices,
    contract,
    *,
    tickers,
    fixing_dates,
    n1_sched,
    residual=False,
    option_specs=None,
    pricing="shared",
    K_call=78.0,
    notional=1_000_000,
    window=60,
    min_obs=20,
    ridge=0.1,
    half_spread_fut=0.03,
    half_spread_opt=0.12,
):
    """
    Minimum Variance and Residual Minimum Variance backtest.

    Pricing:
        Uses shared Moment Matching collar values and leg deltas.

    Minimum Variance:
        Rolling OLS regression using available futures.

    Residual Minimum Variance:
        Delta hedge with a ridge-regularized correction
        using available futures and listed options.

    Positions are measured in barrels.
    """

    # ------------------------------------------------------
    # 1. Validate inputs
    # ------------------------------------------------------

    contracts = list(tickers)

    if len(contracts) != 2 or contracts[0] != contract:
        raise ValueError("Provide tickers=(front, next).")

    if pricing not in ("shared", "moment_matching"):
        raise ValueError(
            "This backtest uses Moment Matching pricing only."
        )

    greeks = greeks.sort_index().copy()

    days = pd.DatetimeIndex(greeks.index)
    fixing_dates = pd.DatetimeIndex(fixing_dates)

    if days.empty or days.has_duplicates:
        raise ValueError("Invalid backtest dates.")

    if fixing_dates.empty:
        raise ValueError("Empty fixing schedule.")

    if not 0 <= n1_sched <= len(fixing_dates):
        raise ValueError("Invalid fixing allocation.")

    payment_date = fixing_dates[-1]

    required_columns = ["value", "delta_1", "delta_2"]

    if not np.isfinite(
        greeks[required_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite collar values or deltas.")

    if days[-1] > payment_date:
        raise ValueError("Backtest extends beyond payment date.")

    futures_prices = (
        futures_prices
        .reindex(columns=contracts)
        .sort_index()
    )

    data_by_day = dict(
        tuple(df.groupby("date", sort=True))
    )

    # ------------------------------------------------------
    # 2. Trading cutoffs
    # ------------------------------------------------------
    # The supplied dataset contains futures prices only
    # until the corresponding options expire.
    #
    # Close futures positions no later than this date.

    close_dates = (
        df.loc[df["underlying_ticker"].isin(contracts)]
        .groupby("underlying_ticker")["expiration"]
        .max()
        .reindex(contracts)
    )

    close_dates = pd.to_datetime(close_dates)

    if close_dates.isna().any():
        raise ValueError("Missing trading cutoff.")

    close_dates = close_dates.to_numpy()

    # ------------------------------------------------------
    # 3. Prepare listed hedge options
    # ------------------------------------------------------

    if residual:

        if option_specs is None:
            option_specs = [
                (contracts[0], "Call", 80.0, half_spread_opt)
            ]

        option_specs = list(option_specs)

        option_marks = build_hedge_option_marks(
            df,
            option_specs
        )

        option_names = list(option_marks.keys())

        if len(option_names) != len(option_specs):
            raise ValueError("Duplicate hedge option specifications.")

    else:

        option_specs = []
        option_marks = {}
        option_names = []

    n_options = len(option_specs)
    n_instruments = 2 + n_options

    instrument_names = contracts + option_names

    # ------------------------------------------------------
    # 4. Initialize portfolio and regression history
    # ------------------------------------------------------

    position = np.zeros(n_instruments)

    previous_delta_position = np.zeros(2)

    previous_marks = None
    previous_value = None
    previous_day = None
    previous_rate = None

    cash = 0.0

    futures_changes = []
    instrument_changes = []

    collar_changes = []
    delta_residuals = []

    rows = []

    # ------------------------------------------------------
    # 5. Daily hedging loop
    # ------------------------------------------------------

    for day in days:

        day_data = data_by_day[day]

        # --------------------------------------------------
        # 5.1 Moment Matching collar value and leg deltas
        # --------------------------------------------------

        collar_value_today = float(
            greeks.at[day, "value"]
        )

        delta_target = -greeks.loc[
            day, ["delta_1", "delta_2"]
        ].to_numpy(dtype=float)

        remaining = fixing_dates > day

        has_remaining_fixings = bool(remaining.any())

        # No exposure to a leg after its final fixing.

        fixing_active = np.array([
            (fixing_dates[:n1_sched] > day).any(),
            (fixing_dates[n1_sched:] > day).any()
        ])

        delta_target[~fixing_active] = 0.0

        # --------------------------------------------------
        # 5.2 Observe futures prices
        # --------------------------------------------------

        futures_today = (
            futures_prices
            .reindex([day])
            .iloc[0]
            .to_numpy(dtype=float)
        )

        valid_futures = (
            np.isfinite(futures_today)
            & (futures_today > 0)
        )

        futures_today[~valid_futures] = np.nan

        # Instruments eligible for positions carried
        # beyond today's close.

        futures_eligible = (
            valid_futures
            & (day < close_dates)
            & has_remaining_fixings
            & (day < days[-1])
        )

        # --------------------------------------------------
        # 5.3 Cross-hedge unavailable delta exposure
        # --------------------------------------------------
        # Transfer delta from unavailable futures to an
        # available contract using a unit cross-hedge ratio.

        unavailable_delta = delta_target[
            ~futures_eligible
        ].sum()

        delta_target[~futures_eligible] = 0.0

        if futures_eligible.any():

            available_leg = np.flatnonzero(
                futures_eligible
            )[-1]

            delta_target[available_leg] += (
                unavailable_delta
            )

        # --------------------------------------------------
        # 5.4 Futures transaction costs
        # --------------------------------------------------

        futures_half_spreads = np.full(
            2,
            half_spread_fut
        )

        for leg, ticker in enumerate(contracts):

            quotes = day_data.loc[
                day_data["underlying_ticker"].eq(ticker)
            ]

            spread = (
                quotes["underlying_ask"]
                - quotes["underlying_bid"]
            ) / 2.0

            valid_spread = spread[
                np.isfinite(spread)
                & spread.ge(0)
            ]

            if not valid_spread.empty:

                futures_half_spreads[leg] = float(
                    valid_spread.iloc[0]
                )

        # --------------------------------------------------
        # 5.5 Observe listed option prices
        # --------------------------------------------------

        option_prices = np.full(n_options, np.nan)

        option_half_spreads = np.array([
            spec[3] for spec in option_specs
        ], dtype=float)

        option_eligible = np.zeros(
            n_options,
            dtype=bool
        )

        for i, (name, mark_data) in enumerate(
            option_marks.items()
        ):

            marks, close_by = mark_data

            market_mark_available = False

            if day in marks.index:

                price = float(
                    marks.at[day, "mark"]
                )

                if np.isfinite(price) and price >= 0:

                    option_prices[i] = price

                    market_mark_available = True

                    spread = float(
                        marks.at[day, "half_spread"]
                    )

                    if np.isfinite(spread) and spread >= 0:

                        option_half_spreads[i] = spread

            # Black-76 fallback for valuation of an
            # existing option position with missing mark.

            if (
                not market_mark_available
                and position[2 + i] != 0
            ):

                ticker, option_type, strike, _ = (
                    option_specs[i]
                )

                leg = contracts.index(ticker)

                F = futures_today[leg]

                expiry = (
                    close_by + pd.offsets.BDay(1)
                )

                T = (expiry - day).days / 365.0

                smile = (
                    smiles_by_day
                    .get(day, {})
                    .get(ticker)
                )

                if (
                    smile is not None
                    and np.isfinite(F)
                    and F > 0
                    and T > 0
                ):

                    sigma = read_vol(smile, strike)

                    if np.isfinite(sigma) and sigma > 0:

                        option_prices[i] = black_76(
                            F,
                            strike,
                            sigma,
                            0,
                            T,
                            option_type.lower()
                        )

            # Only open or retain options with
            # observed market marks.

            option_eligible[i] = (
                market_mark_available
                and day < close_by
                and has_remaining_fixings
                and day < days[-1]
            )

        # --------------------------------------------------
        # 5.6 Combine instruments and availability
        # --------------------------------------------------

        instrument_marks_today = np.r_[
            futures_today,
            option_prices
        ]

        half_spreads = np.r_[
            futures_half_spreads,
            option_half_spreads
        ]

        eligible = np.r_[
            futures_eligible,
            option_eligible
        ]

        # --------------------------------------------------
        # 5.7 P&L of yesterday's positions
        # --------------------------------------------------

        pnl_collar = 0.0
        pnl_futures = 0.0
        pnl_options = 0.0
        pnl_delta = 0.0
        interest = 0.0

        if previous_day is not None:

            held = position != 0

            delta_held = (
                previous_delta_position != 0
            )

            # Require prices only for open positions.

            invalid_held = held & (
                ~np.isfinite(instrument_marks_today)
                | ~np.isfinite(previous_marks)
            )

            if invalid_held.any():

                missing_names = np.asarray(
                    instrument_names
                )[invalid_held]

                raise ValueError(
                    f"Missing mark on {day.date()} "
                    f"for held instruments: "
                    f"{missing_names.tolist()}"
                )

            mark_change = (
                instrument_marks_today
                - previous_marks
            )

            futures_change = mark_change[:2]

            invalid_delta = (
                delta_held
                & ~np.isfinite(futures_change)
            )

            if invalid_delta.any():

                raise ValueError(
                    f"Missing delta hedge mark "
                    f"on {day.date()}."
                )

            pnl_collar = (
                collar_value_today
                - previous_value
            )

            # Mask unheld instruments to avoid 0 * NaN.

            held_futures = held[:2]
            held_options = held[2:]

            pnl_futures = float(
                position[:2][held_futures]
                @ futures_change[held_futures]
            )

            pnl_options = float(
                position[2:][held_options]
                @ mark_change[2:][held_options]
            )

            pnl_delta = float(
                previous_delta_position[delta_held]
                @ futures_change[delta_held]
            )

            year_fraction = (
                day - previous_day
            ).days / 365.0

            interest = (
                cash
                * previous_rate
                * year_fraction
            )

            # ----------------------------------------------
            # Regression observations known at time t.
            # ----------------------------------------------

            futures_changes.append(
                futures_change.copy()
            )

            instrument_changes.append(
                mark_change.copy()
            )

            collar_changes.append(pnl_collar)

            delta_residuals.append(
                pnl_collar + pnl_delta
            )

        # --------------------------------------------------
        # 5.8 Estimate new hedge positions
        # --------------------------------------------------

        if not residual:

            # Standard Minimum Variance:
            # regress changes in collar value on changes
            # in the available futures prices.

            target, n_obs, method = (
                minimum_variance_position(
                    futures_changes,
                    collar_changes,
                    delta_target,
                    futures_eligible,
                    window=window,
                    min_obs=min_obs
                )
            )

        else:

            # Delta hedge baseline.

            baseline = np.r_[
                delta_target,
                np.zeros(n_options)
            ]

            # Ridge correction based on historical
            # residual P&L after the delta hedge.

            target, n_obs, method = (
                residual_minvar_position(
                    instrument_changes,
                    delta_residuals,
                    baseline,
                    eligible,
                    window=window,
                    min_obs=min_obs,
                    ridge=ridge
                )
            )

        target = np.asarray(
            target,
            dtype=float
        ).copy()

        # Enforce trading restrictions regardless of
        # the regression result.

        target[~eligible] = 0.0

        if not np.isfinite(target).all():

            raise ValueError(
                f"Invalid hedge position "
                f"on {day.date()}."
            )

        # --------------------------------------------------
        # 5.9 Execute trades and calculate costs
        # --------------------------------------------------

        trades = target - position

        traded = trades != 0

        # A trade requires a valid valuation mark.
        # Model-priced option liquidation is an
        # approximation, not an observed execution.

        if (
            traded
            & ~np.isfinite(instrument_marks_today)
        ).any():

            raise ValueError(
                f"Attempted trade without valid mark "
                f"on {day.date()}."
            )

        cost = float(
            np.abs(trades[traded])
            @ half_spreads[traded]
        )

        # --------------------------------------------------
        # 5.10 Update cash and portfolio value
        # --------------------------------------------------

        cash += (
            pnl_futures
            + pnl_options
            + interest
            - cost
        )

        pnl = (
            pnl_collar
            + pnl_futures
            + pnl_options
            + interest
            - cost
        )

        # --------------------------------------------------
        # 5.11 Save results and diagnostics
        # --------------------------------------------------

        rows.append({

            "date": day,

            "collar": collar_value_today,

            "cash": cash,

            "portfolio": collar_value_today + cash,

            "pnl": pnl,

            "pnl_collar": pnl_collar,

            "pnl_futures": pnl_futures,

            "pnl_options": pnl_options,

            "interest": interest,

            "cost": cost,

            "q_futures": target[0],

            "q_futures_2": target[1],

            "option": (
                " + ".join(option_names)
                if residual else "none"
            ),

            "n_options": (
                target[2]
                if n_options > 0 else 0.0
            ),

            "n_options_2": (
                target[3]
                if n_options > 1 else 0.0
            ),

            "futures_traded": bool(
                traded[:2].any()
            ),

            "options_traded": bool(
                traded[2:].any()
            ),

            "n_obs": n_obs,

            "method": method,

            "positions_bbl": target.copy(),

            # Additional diagnostics

            "front_eligible": futures_eligible[0],

            "next_eligible": futures_eligible[1],

            "front_price": futures_today[0],

            "next_price": futures_today[1],

            "delta_target_1": delta_target[0],

            "delta_target_2": delta_target[1],

            "delta_residual": (
                pnl_collar + pnl_delta
            ),

            "n_remaining": int(remaining.sum()),

        })

        # --------------------------------------------------
        # 5.12 Carry positions into next trading day
        # --------------------------------------------------

        position = target.copy()

        previous_delta_position = delta_target.copy()

        previous_marks = instrument_marks_today.copy()

        previous_value = collar_value_today

        previous_day = day

        rate = day_data["sofr_rate"].iloc[0]

        previous_rate = (
            float(rate) / 100.0
            if pd.notna(rate) else 0.0
        )

    # ------------------------------------------------------
    # 6. Return backtest results
    # ------------------------------------------------------

    result = pd.DataFrame(rows).set_index("date")

    result.attrs["pricing"] = "moment_matching"

    result.attrs["strategy"] = (
        "residual_minvar"
        if residual else "minimum_variance"
    )

    return result


def run_strategy(strategy, greeks, df, smiles_by_day, futures_prices, contract,
                 band=0.0, hedge_option=('Put', 45.0), hedge_options=None,
                 half_spread_opt=0.12, half_spread_fut=0.03,
                 K_put=None, K_call=78.0, **kwargs):
    """Run one hedging strategy according to `strategy` and the provided parameters.

    Parameters
    ----------
    strategy : str
        `'unhedged'`, `'delta'`, `'delta_gamma'`, `'delta_vega'`,
        `'delta_gamma_vega'`, `'static_collar'`, `'static_collar_2f'`,
        `'minimum_variance'`, or `'residual_minvar'`.
    band : float
        Relative rebalancing band (e.g. `0.0`, `0.05`, `0.10`).
    """
    name = strategy.lower().strip()

    if name in ('minimum_variance', 'residual_minvar'):
        if band != 0.0:
            raise ValueError("Minimum-variance strategies rebalance daily (band=0).")
        return backtest_minimum_variance(
            greeks, df, smiles_by_day, futures_prices, contract,
            residual=(name == 'residual_minvar'), K_call=K_call, **kwargs,
        )

    if name == 'unhedged':
        v = greeks['value'].astype(float)
        pnl = v.diff().fillna(0.0)
        return pd.DataFrame({
            'collar': v, 'cash': 0.0, 'portfolio': v, 'pnl': pnl,
            'pnl_collar': pnl, 'pnl_options': 0.0, 'pnl_futures': 0.0,
            'interest': 0.0, 'cost': 0.0, 'option': 'none', 'n_options': 0.0,
            'q_futures': 0.0, 'futures_traded': False, 'options_traded': False,
        }, index=greeks.index)

    if name in ('delta', 'delta_only'):
        return backtest_delta(
            greeks, df, smiles_by_day, futures_prices, contract,
            half_spread_fut=half_spread_fut, band=band,
        )

    if name == 'delta_gamma':
        return backtest_delta_gamma(
            greeks, df, smiles_by_day, futures_prices, contract,
            hedge_option=hedge_option,
            use_gamma=kwargs.pop('use_gamma', True),
            half_spread_opt=half_spread_opt,
            half_spread_fut=half_spread_fut,
            band=band, K_put=K_put, K_call=K_call, **kwargs,
        )

    if name == 'delta_vega':
        opts = [hedge_option] if hedge_options is None else hedge_options
        return backtest_delta_vega(
            greeks, df, smiles_by_day, futures_prices, contract,
            hedge_options=opts,
            neutralize=kwargs.pop('neutralize', ('vega',)),
            half_spread_opt=half_spread_opt,
            half_spread_fut=half_spread_fut,
            band=band, K_put=K_put, K_call=K_call, **kwargs,
        )

    if name in ('delta_gamma_vega', 'gamma_vega'):
        opts = [hedge_option, 'atm'] if hedge_options is None else hedge_options
        return backtest_delta_vega(
            greeks, df, smiles_by_day, futures_prices, contract,
            hedge_options=opts,
            neutralize=kwargs.pop('neutralize', ('gamma', 'vega')),
            half_spread_opt=half_spread_opt,
            half_spread_fut=half_spread_fut,
            band=band, K_put=K_put, K_call=K_call, **kwargs,
        )

    if name in ('static_collar', 'static_collar_2f'):
        return backtest_static_collar(
            greeks, df, smiles_by_day, futures_prices, contract,
            K_put=K_put, K_call=K_call,
            hedge_ratio=kwargs.pop('hedge_ratio', 1.0),
            half_spread_opt=half_spread_opt,
            half_spread_fut=half_spread_fut,
            band_fut=band,
            tickers=kwargs.pop('tickers', None) if name == 'static_collar_2f' else None,
            **kwargs,
        )

    raise ValueError(
        f"Unknown strategy '{strategy}'. Choose from: "
        "'unhedged', 'delta', 'delta_gamma', 'delta_vega', 'delta_gamma_vega', "
        "'static_collar', 'static_collar_2f', 'minimum_variance', 'residual_minvar'."
    )


def run_all_strategies(greeks, df, smiles_by_day, futures_prices, contract,
                       hedge_option=('Put', 45.0), half_spread_opt=0.12,
                       half_spread_fut=0.03, K_put=None, K_call=78.0,
                       bands=(0.0, 0.05, 0.10), strategies=None, tickers=None,
                       fixing_dates=None, n1_sched=None,  minvar_pricing='moment_matching',
                       minvar_option_specs=None):
    """Run all hedging strategies simultaneously and return `(results, summary)`.

    If `strategies` is None, runs Unhedged, Delta, Delta-Gamma (fixed & auto),
    Delta-Vega (fixed, auto & ATM), Delta-Gamma-Vega, Static Listed Collar + 1-leg Delta,
    Static Listed Collar + 2-leg Delta, and (when `tickers`, `fixing_dates`, and `n1_sched`
    are provided) Minimum Variance and Residual Minimum Variance.
    """
    if strategies is None:
        opt_label = f"{hedge_option[0]} {hedge_option[1]:g}" if isinstance(hedge_option, tuple) else str(hedge_option)
        strategies = {'Unhedged': dict(strategy='unhedged')}
        for b in bands:
            strategies[f'Delta, band {b:.0%}'] = dict(strategy='delta', band=b)
        for b in bands:
            strategies[f'Delta-Gamma {opt_label}, band {b:.0%}'] = dict(
                strategy='delta_gamma', hedge_option=hedge_option, band=b
            )
        if K_put is not None:
            for b in bands:
                strategies[f'Delta-Gamma auto, band {b:.0%}'] = dict(
                    strategy='delta_gamma', hedge_option='auto', band=b
                )
        if 'vega' in greeks.columns:
            for b in bands:
                strategies[f'Delta-Vega {opt_label}, band {b:.0%}'] = dict(
                    strategy='delta_vega', hedge_options=[hedge_option], band=b
                )
            if K_put is not None:
                for b in bands:
                    strategies[f'Delta-Vega auto, band {b:.0%}'] = dict(
                        strategy='delta_vega', hedge_options='auto', band=b
                    )
            strategies['Delta-Vega ATM, band 10%'] = dict(
                strategy='delta_vega', hedge_options='atm', band=0.10
            )
            strategies[f'Delta-Gamma-Vega ({opt_label} + ATM), band 10%'] = dict(
                strategy='delta_gamma_vega', hedge_options=[hedge_option, 'atm'], band=0.10
            )
        if K_put is not None:
            strategies['Static Collar + Delta'] = dict(strategy='static_collar', hedge_ratio=1.0, band=0.0)
            if tickers is not None and 'delta_1' in greeks.columns and 'delta_2' in greeks.columns:
                strategies['Static Collar + 2-Leg Delta'] = dict(
                    strategy='static_collar_2f', hedge_ratio=1.0, band=0.0, tickers=tickers
                )
        if tickers is not None and fixing_dates is not None and n1_sched is not None:
            minvar_args = dict(tickers=tickers, fixing_dates=fixing_dates,
                               n1_sched=n1_sched, pricing=minvar_pricing)
            strategies['Minimum Variance'] = dict(strategy='minimum_variance', **minvar_args)
            strategies['Residual Minimum Variance'] = dict(
                strategy='residual_minvar', option_specs=minvar_option_specs, **minvar_args,
            )

    results = {}
    rows = {}
    for label, spec in strategies.items():
        params = dict(spec)
        strat = params.pop('strategy')
        bt = run_strategy(
            strat, greeks, df, smiles_by_day, futures_prices, contract,
            half_spread_opt=half_spread_opt, half_spread_fut=half_spread_fut,
            K_put=K_put, K_call=K_call, **params,
        )
        results[label] = bt
        pnl = bt['pnl'].iloc[1:]
        mean_pnl2 = float((pnl ** 2).mean())
        fut_trades = int(bt['futures_traded'].sum()) if 'futures_traded' in bt.columns else len(bt)
        opt_trades = int(bt['options_traded'].sum()) if 'options_traded' in bt.columns else 0
        rows[label] = {
            'mean P&L^2 ($^2)': mean_pnl2,
            'RMS daily P&L ($)': float(np.sqrt(mean_pnl2)),
            'worst day ($)': float(bt['pnl'].min()),
            'best day ($)': float(bt['pnl'].max()),
            'futures trades': fut_trades,
            'option trades': opt_trades,
            'total costs ($)': float(bt['cost'].sum()),
            'final portfolio ($)': float(bt['portfolio'].iloc[-1]),
        }

    summary = pd.DataFrame(rows).T
    return results, summary



def run_all_datasets(df, datasets, bands=(0.0, 0.05, 0.10), call_moneyness=1.27,
                     notional=1_000_000, bump=0.01, dvol=0.01, minvar_pricing='moment_matching'):
    """Run all hedging strategies in a for-loop across multiple shifted-date / contract datasets.

    Parameters
    ----------
    df : pd.DataFrame
        Full market dataset (e.g. `unpivoted_bid_offer_train_clean.parquet`).
    datasets : list[dict]
        List of dataset specs built from `df`, each dict containing:
        - `name` : label for the dataset (str)
        - `tickers` : `(front_contract, next_contract)`, e.g. `('COJ21 Comdty', 'COK21 Comdty')`
        - `avg_year`, `avg_month` : averaging month of the Asian collar
        - `valuation_date` : start date (shifted date) for inception & backtest
        - `end_date` (optional) : optional upper cut-off date before the fixing month
        - `K_call` (optional) : fixed call strike; if omitted, set to `round(call_moneyness * F_avg_0)`

    Returns
    -------
    dict with keys:
        - `'info'` : DataFrame summarising each dataset (dates, days, K_call, K_put, hedge put strike)
        - `'mse_table'` : pivot table `strategy x dataset` of mean squared daily P&L ($^2)
        - `'rms_table'` : pivot table `strategy x dataset` of RMS daily P&L ($)
        - `'cost_table'` : pivot table `strategy x dataset` of total transaction costs ($)
        - `'rank_table'` : average rank, mean RMS, and mean costs across all datasets
        - `'results'` : nested dict `{dataset_name: {strategy_name: backtest_df}}`
    """
    base = df.copy()
    base['date'] = pd.to_datetime(base['date']).dt.normalize()
    base = base.sort_values(['date', 'underlying_ticker', 'option_type', 'strike'])
    sofr_all = base.groupby('date')['sofr_rate'].first().ffill().bfill()
    base['sofr_rate'] = base['date'].map(sofr_all)

    info_rows, all_rows = [], []
    all_results = {}
    dataset_names = []
    strategy_order = None

    for cfg in datasets:
        name = cfg['name']
        tickers = list(cfg['tickers'])
        avg_year, avg_month = cfg['avg_year'], cfg['avg_month']
        val_start = pd.Timestamp(cfg['valuation_date']).normalize()
        end_cut = pd.Timestamp(cfg['end_date']).normalize() if cfg.get('end_date') else None

        fixing_dates, n1_s, n2_s = build_fixing_schedule(avg_year, avg_month, tickers[0])
        payment_date = fixing_dates[-1]

        if cfg.get('df') is not None:
            cur_base = cfg['df'].copy()
            cur_base['date'] = pd.to_datetime(cur_base['date']).dt.normalize()
            cur_base = cur_base.sort_values(['date', 'underlying_ticker', 'option_type', 'strike'])
            sofr_cur = cur_base.groupby('date')['sofr_rate'].first().ffill().bfill()
            cur_base['sofr_rate'] = cur_base['date'].map(sofr_cur)
        else:
            cur_base = base

        sub_full = cur_base[cur_base['underlying_ticker'].isin(tickers)]
        if end_cut is not None:
            sub_full = sub_full[sub_full['date'] <= end_cut]

        futures_prices = (
            sub_full[['date', 'underlying_ticker', 'underlying_settlement']]
            .drop_duplicates(subset=['date', 'underlying_ticker'])
            .pivot(index='date', columns='underlying_ticker', values='underlying_settlement')
            .sort_index()
        )
        futures_prices.index = pd.to_datetime(futures_prices.index)
        log_returns = np.log(futures_prices[tickers]).diff()

        sub = sub_full[sub_full['date'] >= val_start]

        # First valid inception day >= valuation_date where both legs have liquid smiles
        inception_day = smile1_0 = smile2_0 = None
        for day, day_data in sub.groupby('date', sort=True):
            day = pd.Timestamp(day)
            if day >= fixing_dates[0] or day not in futures_prices.index:
                continue
            f1_0, f2_0 = futures_prices.at[day, tickers[0]], futures_prices.at[day, tickers[1]]
            if not (np.isfinite(f1_0) and np.isfinite(f2_0)):
                continue
            s1, s2 = get_smile(day_data, tickers[0]), get_smile(day_data, tickers[1])
            if s1 is not None and s2 is not None:
                inception_day, smile1_0, smile2_0 = day, s1, s2
                break
        if inception_day is None:
            raise ValueError(f"No valid inception day with smiles found for dataset '{name}'.")

        sub = sub[sub['date'] >= inception_day]
        d0 = sub[sub['date'] == inception_day]
        f1_0 = float(futures_prices.at[inception_day, tickers[0]])
        f2_0 = float(futures_prices.at[inception_day, tickers[1]])
        F_avg_0 = (n1_s * f1_0 + n2_s * f2_0) / (n1_s + n2_s)
        rho_0 = estimate_rho_rolling(log_returns, tickers, inception_day)
        D_0 = discount_factor(d0, inception_day, payment_date)
        th1_0, th2_0 = fixing_thetas(fixing_dates, n1_s, inception_day)

        K_call = float(cfg['K_call']) if cfg.get('K_call') is not None else float(round(call_moneyness * F_avg_0))
        call_0 = price_asian(K_call, 'call', f1_0, f2_0, smile1_0, smile2_0, rho_0, th1_0, th2_0, D_0)
        K_put_0 = solve_put_strike(call_0, f1_0, f2_0, smile1_0, smile2_0, rho_0, th1_0, th2_0, D_0, K_call=K_call)

        # Daily calibration on this dataset
        cal_rows, last_smiles, smiles_by_day = [], {}, {}
        for day, day_data in sub.groupby('date', sort=True):
            day = pd.Timestamp(day)
            if day >= fixing_dates[0] or day not in futures_prices.index:
                break
            f1_t, f2_t = futures_prices.at[day, tickers[0]], futures_prices.at[day, tickers[1]]
            if not (np.isfinite(f1_t) and np.isfinite(f2_t)):
                continue
            smiles = {}
            for contract in tickers:
                sm = get_smile(day_data, contract)
                if sm is None:
                    sm = last_smiles.get(contract)
                last_smiles[contract] = sm
                smiles[contract] = sm
            if smiles[tickers[0]] is None or smiles[tickers[1]] is None:
                continue
            smiles_by_day[day] = smiles
            rho_t = estimate_rho_rolling(log_returns, tickers, day)
            D_t = discount_factor(day_data, day, payment_date)
            cal_rows.append({
                'date': day, 'f1': float(f1_t), 'f2': float(f2_t),
                'rho': float(rho_t), 'D': float(D_t),
                'atm_vol_1': read_vol(smiles[tickers[0]], f1_t),
            })

        cal = pd.DataFrame(cal_rows).set_index('date')

        # Daily Greeks (delta, delta_1, delta_2, gamma, vega)
        g_rows = []
        for day in cal.index:
            sm = smiles_by_day[day]
            th1, th2 = fixing_thetas(fixing_dates, n1_s, day)
            V, d_c, g_c = collar_greeks(
                cal.at[day, 'f1'], cal.at[day, 'f2'], sm[tickers[0]], sm[tickers[1]],
                cal.at[day, 'rho'], th1, th2, cal.at[day, 'D'], K_put_0,
                bump=bump, K_call=K_call, notional=notional,
            )
            d1_c, d2_c = collar_leg_deltas(
                cal.at[day, 'f1'], cal.at[day, 'f2'], sm[tickers[0]], sm[tickers[1]],
                cal.at[day, 'rho'], th1, th2, cal.at[day, 'D'], K_put_0,
                bump=bump, K_call=K_call, notional=notional,
            )
            g_rows.append({'date': day, 'value': V, 'delta': d_c, 'delta_1': d1_c, 'delta_2': d2_c, 'gamma': g_c})
        greeks_ds = pd.DataFrame(g_rows).set_index('date')
        greeks_ds = add_vega(
            greeks_ds, cal, smiles_by_day, tickers, fixing_dates, n1_s,
            K_put_0, dvol=dvol, K_call=K_call, notional=notional,
        )

        # Nearest listed round Put strike to K_put_0 & fallback median spreads
        front_q = sub[sub['underlying_ticker'] == tickers[0]]
        puts = front_q[(front_q['option_type'] == 'Put') & (front_q['strike'] % 5 == 0)]['strike'].dropna().unique()
        if len(puts) == 0:
            puts = front_q[front_q['option_type'] == 'Put']['strike'].dropna().unique()
        put_strike = float(puts[np.argmin(np.abs(puts - K_put_0))])
        hedge_opt = ('Put', put_strike)

        pq = front_q[(front_q['option_type'] == 'Put') & (front_q['strike'] == put_strike)].dropna(subset=['option_bid', 'option_ask'])
        hs_opt = float(((pq['option_ask'] - pq['option_bid']) / 2).median()) if not pq.empty else 0.12
        if not np.isfinite(hs_opt):
            hs_opt = 0.12
        fq = front_q.drop_duplicates('date').dropna(subset=['underlying_bid', 'underlying_ask'])
        hs_fut = float(((fq['underlying_ask'] - fq['underlying_bid']) / 2).median()) if not fq.empty else 0.03
        if not np.isfinite(hs_fut):
            hs_fut = 0.03

        # Portable strategy labels so columns align cleanly across datasets
        strat_specs = {'Unhedged': dict(strategy='unhedged')}
        for b in bands:
            strat_specs[f'Delta, band {b:.0%}'] = dict(strategy='delta', band=b)
        for b in bands:
            strat_specs[f'Delta-Gamma Put, band {b:.0%}'] = dict(strategy='delta_gamma', hedge_option=hedge_opt, band=b)
        for b in bands:
            strat_specs[f'Delta-Gamma auto, band {b:.0%}'] = dict(strategy='delta_gamma', hedge_option='auto', band=b)
        for b in bands:
            strat_specs[f'Delta-Vega Put, band {b:.0%}'] = dict(strategy='delta_vega', hedge_options=[hedge_opt], band=b)
        for b in bands:
            strat_specs[f'Delta-Vega auto, band {b:.0%}'] = dict(strategy='delta_vega', hedge_options='auto', band=b)
        strat_specs['Delta-Vega ATM, band 10%'] = dict(strategy='delta_vega', hedge_options='atm', band=0.10)
        strat_specs['Delta-Gamma-Vega, band 10%'] = dict(strategy='delta_gamma_vega', hedge_options=[hedge_opt, 'atm'], band=0.10)
        strat_specs['Static Collar + Delta'] = dict(strategy='static_collar', hedge_ratio=1.0, band=0.0)
        strat_specs['Static Collar + 2-Leg Delta'] = dict(strategy='static_collar_2f', hedge_ratio=1.0, band=0.0, tickers=tickers)

        minvar_args = dict(tickers=tickers, fixing_dates=fixing_dates,
                           n1_sched=n1_s, pricing=minvar_pricing, notional=notional)
        strat_specs['Minimum Variance'] = dict(strategy='minimum_variance', **minvar_args)
        strat_specs['Residual Minimum Variance'] = dict(
            strategy='residual_minvar', option_specs=cfg.get('minvar_option_specs'),
            **minvar_args,
        )

        res, summ = run_all_strategies(
            greeks_ds, sub, smiles_by_day, futures_prices, tickers[0],
            hedge_option=hedge_opt, half_spread_opt=hs_opt, half_spread_fut=hs_fut,
            K_put=K_put_0, K_call=K_call, bands=bands, strategies=strat_specs,
        )

        dataset_names.append(name)
        all_results[name] = res
        if strategy_order is None:
            strategy_order = list(strat_specs.keys())

        info_rows.append({
            'dataset': name,
            'contracts': f"{tickers[0].split()[0]}/{tickers[1].split()[0]}",
            'start_date': inception_day.date(),
            'end_date': greeks_ds.index[-1].date(),
            'n_days': len(greeks_ds),
            'F_avg_0': round(F_avg_0, 2),
            'K_call': K_call,
            'K_put': round(K_put_0, 2),
            'put_hedge': f"Put {put_strike:g}",
        })
        for strat_label, row in summ.iterrows():
            all_rows.append({'dataset': name, 'strategy': strat_label, **row.to_dict()})

    summary_long = pd.DataFrame(all_rows)
    mse_table = summary_long.pivot(index='strategy', columns='dataset', values='mean P&L^2 ($^2)').loc[strategy_order, dataset_names]
    rms_table = summary_long.pivot(index='strategy', columns='dataset', values='RMS daily P&L ($)').loc[strategy_order, dataset_names]
    worst_table = summary_long.pivot(index='strategy', columns='dataset', values='worst day ($)').loc[strategy_order, dataset_names]
    cost_table = summary_long.pivot(index='strategy', columns='dataset', values='total costs ($)').loc[strategy_order, dataset_names]
    final_portfolio_table = summary_long.pivot(index='strategy', columns='dataset', values='final portfolio ($)').loc[strategy_order, dataset_names]

    ranks = mse_table.rank(axis=0, method='average')
    rank_table = pd.DataFrame({
        'avg_rank': ranks.mean(axis=1),
        'mean_RMS ($)': rms_table.mean(axis=1),
        'mean_worst_day ($)': worst_table.mean(axis=1),
        'mean_costs ($)': cost_table.mean(axis=1),
    }).sort_values('avg_rank')

    return {
        'info': pd.DataFrame(info_rows).set_index('dataset'),
        'summary': summary_long,
        'mse_table': mse_table,
        'rms_table': rms_table,
        'worst_table': worst_table,
        'cost_table': cost_table,
        'final_portfolio_table': final_portfolio_table,
        'rank_table': rank_table,
        'results': all_results,
    }


def run_full_horizon_backtest(
    df,
    tickers=('COJ21 Comdty', 'COK21 Comdty'),
    avg_year=2021,
    avg_month=2,
    valuation_date='2020-01-06',
    K_call=78.0,
    notional=1_000_000,
    bump=0.01,
    half_spread_opt=0.12,
    half_spread_fut=0.03,
    unwind_in_fixing=True, selected_only=False
):
    """Full-horizon backtest from `valuation_date` through the final fixing day of `(avg_year, avg_month)`.

    100% generic — works identically on:
    - Training set (Task 7): `tickers=('COJ21 Comdty', 'COK21 Comdty'), avg_year=2021, avg_month=2, valuation_date='2020-01-06', K_call=78.0`
    - Out-of-sample test set (Section 2): `tickers=('COZ22 Comdty', 'COF23 Comdty'), avg_year=2022, avg_month=10, valuation_date='2021-04-06', K_call=78.0`
    """
    tickers = list(tickers)
    base = df.copy()
    base['date'] = pd.to_datetime(base['date']).dt.normalize()
    base = base.sort_values(['date', 'underlying_ticker', 'option_type', 'strike'])
    sofr_all = base.groupby('date')['sofr_rate'].first().ffill().bfill()
    base['sofr_rate'] = base['date'].map(sofr_all)

    fixing_dates, n1_s, n2_s = build_fixing_schedule(avg_year, avg_month, tickers[0])
    n_total = len(fixing_dates)
    payment_date = fixing_dates[-1]
    val_start = pd.Timestamp(valuation_date).normalize()

    sub_full = base[base['underlying_ticker'].isin(tickers)]
    futures_prices = (
        sub_full[['date', 'underlying_ticker', 'underlying_settlement']]
        .drop_duplicates(subset=['date', 'underlying_ticker'])
        .pivot(index='date', columns='underlying_ticker', values='underlying_settlement')
        .sort_index()
    )
    futures_prices.index = pd.to_datetime(futures_prices.index)
    log_returns = np.log(futures_prices[tickers]).diff()

    sub = sub_full[(sub_full['date'] >= val_start) & (sub_full['date'] <= payment_date)]

    # 1. Inception day: first valid date >= valuation_date where both legs have liquid smiles
    inception_day = smile1_0 = smile2_0 = None
    for day, day_data in sub.groupby('date', sort=True):
        day = pd.Timestamp(day)
        if day >= fixing_dates[0] or day not in futures_prices.index:
            continue
        f1_0, f2_0 = futures_prices.at[day, tickers[0]], futures_prices.at[day, tickers[1]]
        if not (np.isfinite(f1_0) and np.isfinite(f2_0)):
            continue
        s1, s2 = get_smile(day_data, tickers[0]), get_smile(day_data, tickers[1])
        if s1 is not None and s2 is not None:
            inception_day, smile1_0, smile2_0 = day, s1, s2
            break
    if inception_day is None:
        raise ValueError("No valid inception day with liquid smiles found.")

    sub = sub[sub['date'] >= inception_day]
    d0 = sub[sub['date'] == inception_day]
    f1_0 = float(futures_prices.at[inception_day, tickers[0]])
    f2_0 = float(futures_prices.at[inception_day, tickers[1]])
    rho_0 = estimate_rho_rolling(log_returns, tickers, inception_day)
    D_0 = discount_factor(d0, inception_day, payment_date)
    th1_0, th2_0 = fixing_thetas(fixing_dates, n1_s, inception_day)

    call_0 = price_asian(K_call, 'call', f1_0, f2_0, smile1_0, smile2_0, rho_0, th1_0, th2_0, D_0)
    K_put = solve_put_strike(call_0, f1_0, f2_0, smile1_0, smile2_0, rho_0, th1_0, th2_0, D_0, K_call=K_call)

    # Pre-compute the settlement price of each fixing date using its designated leg
    fixing_rows = []
    for k, fixing_date in enumerate(fixing_dates):
        ticker = tickers[0] if k < n1_s else tickers[1]
        settlements = futures_prices.loc[:fixing_date, ticker].dropna()
        fixing_rows.append({
            "fixing_date": fixing_date,
            "contract": ticker,
            "settlement_date": settlements.index[-1] if len(settlements) else pd.NaT,
            "settlement": float(settlements.iloc[-1]) if len(settlements) else np.nan,
        })

    fixing_table = pd.DataFrame(fixing_rows).set_index("fixing_date")
    fixing_prices = fixing_table["settlement"].to_numpy()
    # 2. Daily calibration & exact Greeks from inception_day all the way through payment_date
    cal_rows, g_rows, last_smiles, smiles_by_day = [], [], {}, {}
    for day, day_data in sub.groupby('date', sort=True):
        day = pd.Timestamp(day)
        if day > payment_date or day not in futures_prices.index:
            continue
        f1_t = float(futures_prices.at[day, tickers[0]]) if tickers[0] in futures_prices.columns else np.nan
        f2_t = float(futures_prices.at[day, tickers[1]]) if tickers[1] in futures_prices.columns else np.nan

        rem1_mask = fixing_dates[:n1_s] > day
        rem2_mask = fixing_dates[n1_s:] > day
        need_leg1 = bool(rem1_mask.any())
        need_leg2 = bool(rem2_mask.any())
        if (need_leg1 and not np.isfinite(f1_t)) or (need_leg2 and not np.isfinite(f2_t)):
            continue

        smiles = {}
        for contract in tickers:
            sm = get_smile(day_data, contract)
            if sm is None:
                sm = last_smiles.get(contract)
            last_smiles[contract] = sm
            smiles[contract] = sm
        if (need_leg1 and smiles[tickers[0]] is None) or (need_leg2 and smiles[tickers[1]] is None):
            continue
        smiles_by_day[day] = smiles

        rho_t = estimate_rho_rolling(log_returns, tickers, day)
        D_t = discount_factor(day_data, day, payment_date)

        # Split already-observed fixings (<= day) vs remaining future fixings (> day)
        obs_vals = [fixing_prices[k] for k, fd in enumerate(fixing_dates) if fd <= day and np.isfinite(fixing_prices[k])]
        realized_sum = float(sum(obs_vals)) if obs_vals else 0.0
        th1_rem = [float((fd - day).days / 365.0) for fd in fixing_dates[:n1_s] if fd > day]
        th2_rem = [float((fd - day).days / 365.0) for fd in fixing_dates[n1_s:] if fd > day]

        V, d_c, g_c = collar_greeks(
            f1_t, f2_t, smiles[tickers[0]], smiles[tickers[1]],
            rho_t, th1_rem, th2_rem, D_t, K_put,
            bump=bump, K_call=K_call, notional=notional,
            realized_sum=realized_sum, n_total=n_total,
        )
        d1_c, d2_c = collar_leg_deltas(
            f1_t, f2_t, smiles[tickers[0]], smiles[tickers[1]],
            rho_t, th1_rem, th2_rem, D_t, K_put,
            bump=bump, K_call=K_call, notional=notional,
            realized_sum=realized_sum, n_total=n_total,
        )

        cal_rows.append({
            'date': day, 'f1': f1_t, 'f2': f2_t, 'rho': float(rho_t), 'D': float(D_t),
            'n_fixed': len(obs_vals), 'n_remaining': len(th1_rem) + len(th2_rem),
            'realized_avg': (realized_sum / len(obs_vals)) if obs_vals else np.nan,
        })
        g_rows.append({
            'date': day, 'value': V, 'delta': d_c, 'delta_1': d1_c, 'delta_2': d2_c, 'gamma': g_c,
        })

    calibration = pd.DataFrame(cal_rows).set_index('date')
    greeks = pd.DataFrame(g_rows).set_index('date')

    # 3. Estimate fallback half-spreads from inception/pre-fixing data
    q_front = sub[sub['underlying_ticker'] == tickers[0]]
    fut_hs = ((q_front['underlying_ask'] - q_front['underlying_bid']) / 2.0).dropna()
    hs_fut = float(fut_hs[fut_hs >= 0].median()) if len(fut_hs[fut_hs >= 0]) else half_spread_fut
    opt_hs_series = ((q_front['option_ask'] - q_front['option_bid']) / 2.0).dropna()
    hs_opt = float(opt_hs_series[opt_hs_series > 0].median()) if len(opt_hs_series[opt_hs_series > 0]) else half_spread_opt
    selected = {
        "Static Collar + 2-Leg Delta (full)": backtest_static_collar(
            greeks, sub, smiles_by_day, futures_prices, tickers[0],
            K_put=K_put, K_call=K_call, hedge_ratio=1.0, notional=notional,
            half_spread_opt=hs_opt, half_spread_fut=hs_fut, band_fut=0.0,
            tickers=tickers, fixing_dates=fixing_dates, n1=n1_s,
            unwind_in_fixing=unwind_in_fixing,
        ),
    }
    if selected_only:
        results = selected
    else:
        # Include all strategies    
        v_series = greeks['value'].astype(float)
        unhedged_pnl = v_series.diff().fillna(0.0)
        results = {
            'Unhedged': pd.DataFrame({
                'collar': v_series, 'cash': 0.0, 'portfolio': v_series, 'pnl': unhedged_pnl,
                'pnl_collar': unhedged_pnl, 'pnl_options': 0.0, 'pnl_futures': 0.0,
                'interest': 0.0, 'cost': 0.0, 'option': 'none', 'n_options': 0.0,
                'q_futures': 0.0, 'q_futures_2': 0.0, 'futures_traded': False, 'options_traded': False,
            }, index=greeks.index),
            'Delta (2-Leg), band 0%': backtest_delta(
                greeks, sub, smiles_by_day, futures_prices, tickers[0],
                half_spread_fut=hs_fut, band=0.0, tickers=tickers,
            ),
            'Delta (2-Leg), band 10%': backtest_delta(
                greeks, sub, smiles_by_day, futures_prices, tickers[0],
                half_spread_fut=hs_fut, band=0.10, tickers=tickers,
            ),
            'Static Collar + Delta (full)': backtest_static_collar(
                greeks, sub, smiles_by_day, futures_prices, tickers[0],
                K_put=K_put, K_call=K_call, hedge_ratio=1.0, notional=notional,
                half_spread_opt=hs_opt, half_spread_fut=hs_fut, band_fut=0.0,
                tickers=None, fixing_dates=fixing_dates, n1=n1_s, unwind_in_fixing=unwind_in_fixing,
            ),
            **selected,
            'Minimum Variance (full)': backtest_minimum_variance(
                greeks, sub, smiles_by_day, futures_prices, tickers[0],
                tickers=tickers, fixing_dates=fixing_dates, n1_sched=n1_s,
                residual=False, pricing='shared', K_call=K_call, notional=notional,
            ),
        }
    
        # Add Residual Minimum Variance (full) using nearest listed round Call strike to K_call
        call_strikes = q_front[(q_front['option_type'] == 'Call') & (q_front['strike'] % 5 == 0)]['strike'].dropna().unique()
        if len(call_strikes) == 0:
            call_strikes = q_front[q_front['option_type'] == 'Call']['strike'].dropna().unique()
        if len(call_strikes) > 0:
            mv_call_strike = float(call_strikes[np.argmin(np.abs(call_strikes - K_call))])
            try:
                results['Residual Minimum Variance (full)'] = backtest_minimum_variance(
                    greeks, sub, smiles_by_day, futures_prices, tickers[0],
                    tickers=tickers, fixing_dates=fixing_dates, n1_sched=n1_s,
                    residual=True, option_specs=[(tickers[0], 'Call', mv_call_strike, hs_opt)],
                    pricing='shared', K_call=K_call, notional=notional,
                )
            except ValueError:
                pass

    summary_rows = {}
    for label, bt in results.items():
        bt['pnl_sq'] = bt['pnl'] ** 2
        pnl = bt['pnl'].iloc[1:]
        pre_pnl = pnl[pnl.index < fixing_dates[0]]
        fix_pnl = pnl[pnl.index >= fixing_dates[0]]
        mse_all = float((pnl ** 2).mean())
        summary_rows[label] = {
            'mean P&L^2 ($^2)': mse_all,
            'RMS daily P&L ($)': float(np.sqrt(mse_all)),
            'RMS pre-fixing ($)': float(np.sqrt((pre_pnl ** 2).mean())) if len(pre_pnl) else np.nan,
            'RMS fixing month ($)': float(np.sqrt((fix_pnl ** 2).mean())) if len(fix_pnl) else np.nan,
            'worst day ($)': float(pnl.min()),
            'best day ($)': float(pnl.max()),
            'futures trades': int(bt['futures_traded'].sum()),
            'option trades': int(bt['options_traded'].sum()),
            'total costs ($)': float(bt['cost'].sum()),
            'final portfolio ($)': float(bt['portfolio'].iloc[-1]),
        }

    return {
        'K_call': K_call,
        'K_put': K_put,
        'fixing_dates': fixing_dates,
        "fixing_table": fixing_table,
        'n1': n1_s,
        'n2': n2_s,
        'start_date': greeks.index[0],
        'end_date': greeks.index[-1],
        'calibration': calibration,
        'greeks': greeks,
        'results': results,
        'summary': pd.DataFrame(summary_rows).T,
    }


def resample_blocks(df, required_tickers, rng, block_size=10):
    """Generate a synthetic market path via non-overlapping uniform block resampling."""
    days = list(df.groupby("date", sort=True))
    target_dates = [date for date, _ in days]
    n_days = len(days)

    if not 1 <= block_size <= n_days:
        raise ValueError("block_size must be between 1 and the number of trading days.")

    required_tickers = set(required_tickers)
    prices = df.loc[
        df["underlying_ticker"].isin(required_tickers)
        & df["underlying_settlement"].notna()
    ]

    coverage = prices.groupby("date")["underlying_ticker"].nunique()
    valid_dates = set(coverage[coverage.eq(len(required_tickers))].index)

    # A block is valid if all required tickers have settlement prices on every day
    valid_starts = [
        start
        for start in range(n_days - block_size + 1)
        if all(date in valid_dates for date in target_dates[start:start + block_size])
    ]

    if not valid_starts:
        raise ValueError("No complete blocks with settlement prices for all required tickers.")

    n_blocks = (n_days + block_size - 1) // block_size
    starts = rng.choice(valid_starts, size=n_blocks, replace=True)

    sampled_days = []
    for block_id, start in enumerate(starts):
        for offset, (source_date, day) in enumerate(days[start:start + block_size]):
            step = block_id * block_size + offset
            if step >= n_days:
                break

            sampled_days.append(
                day.assign(
                    source_date=source_date,
                    date=target_dates[step],
                    block_id=block_id,
                    step=step,
                )
            )

    return pd.concat(sampled_days, ignore_index=True)


def block_size_scenarios(df, contracts, rng, block_sizes):
    """Build a dictionary of block-resampled datasets keyed by block size."""
    return {
        block_size: resample_blocks(df, contracts, rng, block_size=block_size)
        for block_size in block_sizes
    }
