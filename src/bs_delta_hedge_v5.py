# bs_delta_hedge_v5.py
import os
import math
import argparse
import datetime as dt

import numpy as np
import pandas as pd

# ----------------------------
# Normal CDF backend (scipy优先；否则用math.erf向量化)
# ----------------------------
try:
    from scipy.stats import norm as _scipy_norm

    def norm_cdf(x: np.ndarray) -> np.ndarray:
        return _scipy_norm.cdf(x)
    CDF_BACKEND = "scipy.stats.norm.cdf"
except Exception:
    def _erf_vec(x: np.ndarray) -> np.ndarray:
        # numpy.vectorize 封装 math.erf
        v = np.vectorize(math.erf, otypes=[float])
        return v(x)

    def norm_cdf(x: np.ndarray) -> np.ndarray:
        return 0.5 * (1.0 + _erf_vec(x / math.sqrt(2.0)))
    CDF_BACKEND = "math.erf (numpy-vectorized)"


# ----------------------------
# I/O & 数据预处理
# ----------------------------
def load_paths(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path, sep=None, engine="python")
    # 去掉非数值列/“Unnamed”列
    if df.dtypes.iloc[0] == "object" or str(df.columns[0]).lower().startswith("unnamed"):
        df = df.iloc[:, 1:]
    df = df.apply(pd.to_numeric, errors="coerce")

    # 丢掉全是 NaN 的列（例如文件末尾空列）
    df = df.dropna(axis=1, how="all")

    # 行内若有极少数 NaN，用前向/后向填充兜底（避免一条好路径被整行丢掉）
    df = df.ffill(axis=1).bfill(axis=1)

    return df


def normalize_to_S0(S_df: pd.DataFrame, S0_target: float | None) -> np.ndarray:
    """把每条路径的 t=0（第一列）缩放到 S0_target；若 S0_target 为 None 则只返回 numpy。"""
    S = S_df.to_numpy(copy=True)
    if S0_target is None:
        return S

    s0_col = S[:, 0]
    med = np.nanmedian(s0_col)
    if np.isnan(med) or med <= 0:
        raise ValueError("首列中位数无效，无法缩放到 S0。")
    scale = float(S0_target) / med
    S *= scale
    return S


def estimate_sigma_from_paths(S: np.ndarray, Tdays: int, annual_days: int) -> float:
    """由路径估计年化波动率：sigma ≈ median( std(diff(log S_path)) ) * sqrt(annual_days)"""
    # 防止 0 或负数（极少见），加一个极小值
    eps = 1e-12
    logS = np.log(np.clip(S, eps, None))
    lr = np.diff(logS, axis=1)               # (n_paths, n_steps-1)
    per_path_sigma = np.nanstd(lr, axis=1)   # 每条路径的日度波动
    sigma_ann = np.nanmedian(per_path_sigma) * math.sqrt(annual_days)
    return float(sigma_ann)


# ----------------------------
# Black–Scholes 工具函数
# ----------------------------
def _d1_d2(S: float, K: float, r: float, sigma: float, tau: float) -> tuple[float, float]:
    if tau <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0, 0.0
    vol = sigma * math.sqrt(tau)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * tau) / vol
    d2 = d1 - vol
    return d1, d2


def bs_call_price(S: float, K: float, r: float, sigma: float, tau: float) -> float:
    if tau <= 0:
        return max(S - K, 0.0)
    d1, d2 = _d1_d2(S, K, r, sigma, tau)
    return S * norm_cdf(np.array(d1)) - K * math.exp(-r * tau) * norm_cdf(np.array(d2))


def bs_put_price(S: float, K: float, r: float, sigma: float, tau: float) -> float:
    if tau <= 0:
        return max(K - S, 0.0)
    d1, d2 = _d1_d2(S, K, r, sigma, tau)
    return K * math.exp(-r * tau) * norm_cdf(np.array(-d2)) - S * norm_cdf(np.array(-d1))


def bs_delta_call(S: float, K: float, r: float, sigma: float, tau: float) -> float:
    if tau <= 0:
        return 1.0 if S > K else 0.0
    d1, _ = _d1_d2(S, K, r, sigma, tau)
    return float(norm_cdf(np.array(d1)))


def bs_delta_put(S: float, K: float, r: float, sigma: float, tau: float) -> float:
    if tau <= 0:
        return -1.0 if S < K else 0.0
    d1, _ = _d1_d2(S, K, r, sigma, tau)
    return float(norm_cdf(np.array(d1)) - 1.0)


# ----------------------------
# Delta hedge（离散：每日调仓）
# ----------------------------
def delta_hedge_pnl(
    S, K: float, r: float, sigma: float,
    option_type: str = "call",
    position: str = "short",
    Tdays: int = 72,
    annual_days: int = 252,
) -> np.ndarray:
    """
    返回：每条路径的PnL（卖方为“short”时：卖期权并用delta对冲的盈亏；“long”则买期权并对冲）
    """
    # 统一 numpy，避免 DataFrame 的列选择语义
    if hasattr(S, "to_numpy"):
        S = S.to_numpy()
    else:
        S = np.asarray(S)

    n_paths, n_steps = S.shape
    assert n_steps >= 2, "路径至少需要两个时间点"

    dt = 1.0 / annual_days                 # 每步时间长度（年）
    # 若有偏差（Tdays != n_steps-1），tau以“剩余步数*dt”为准
    tau0 = (n_steps - 1) * dt

    # pay/receive 符号：卖方(short) 初始收到权利金，买方(long) 初始支付权利金
    pos_sign_cash = +1.0 if position == "short" else -1.0
    # hedge 持仓方向：卖方为 +delta（买入标的对冲），买方为 -delta（卖出标的对冲）
    hedge_sign = +1.0 if position == "short" else -1.0

    # 期权初值
    S0 = float(S[0, 0])
    if option_type == "call":
        V0 = bs_call_price(S0, K, r, sigma, tau0)
        delta_func = bs_delta_call
    else:
        V0 = bs_put_price(S0, K, r, sigma, tau0)
        delta_func = bs_delta_put

    pnl = np.zeros(n_paths, dtype=float)

    for i in range(n_paths):
        path = S[i]
        # 初始
        tau = tau0
        St = float(path[0])
        delta = delta_func(St, K, r, sigma, tau)
        cash = pos_sign_cash * V0 - hedge_sign * delta * St  # 初始收/付权利金 & 建立对冲仓位

        # 逐日调仓
        for t in range(1, n_steps):
            # 现金记利息
            cash *= math.exp(r * dt)

            St_next = float(path[t])
            tau = max(0.0, tau0 - t * dt)
            delta_next = delta_func(St_next, K, r, sigma, tau)

            # 调整对冲仓位（买入/卖出股票）
            d_delta = delta_next - delta
            cash -= hedge_sign * d_delta * St_next

            delta = delta_next

        # 到期：平掉对冲仓，并结算期权payoff
        ST = float(path[-1])
        cash += hedge_sign * delta * ST

        payoff = (max(ST - K, 0.0) if option_type == "call" else max(K - ST, 0.0))
        cash += (+payoff if position == "long" else -payoff)

        pnl[i] = cash

    return pnl


# ----------------------------
# 风险指标表 & 绘图
# ----------------------------
def risk_table(pnl: np.ndarray) -> pd.DataFrame:
    def _es(x: np.ndarray, alpha: float) -> float:
        var = np.quantile(x, 1.0 - alpha)
        tail = x[x < var]
        return float(tail.mean()) if tail.size else float("nan")

    out = {
        "Mean": float(np.mean(pnl)),
        "Std": float(np.std(pnl, ddof=0)),
    }
    # 偏度/峰度（若有 scipy 则更准确；这里只给简单实现）
    try:
        from scipy.stats import skew, kurtosis
        out["Skew"] = float(skew(pnl, bias=False))
        out["Kurtosis"] = float(kurtosis(pnl, fisher=False, bias=False))
    except Exception:
        m = out["Mean"]
        s = out["Std"] if out["Std"] > 0 else 1.0
        c3 = np.mean((pnl - m) ** 3)
        c4 = np.mean((pnl - m) ** 4)
        out["Skew"] = float(c3 / (s ** 3))
        out["Kurtosis"] = float(c4 / (s ** 4))

    for a in (0.99, 0.95, 0.90, 0.80, 0.50):
        out[f"VaR{int(a*100)}"] = float(np.quantile(pnl, 1.0 - a))
        out[f"ES{int(a*100)}"] = _es(pnl, a)

    df = pd.DataFrame({"Metric": list(out.keys()), "Value": list(out.values())})
    return df


def plot_hist(pnl: np.ndarray, path: str):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5))
    plt.hist(pnl, bins=50)
    plt.title("Delta-hedge PnL (discrete daily)")
    plt.xlabel("PnL"); plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ----------------------------
# CLI
# ----------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BS delta hedge runner (discrete)")
    p.add_argument("--data", type=str, required=True, help="路径文件（.txt/.csv）")
    p.add_argument("--outdir", type=str, default="outputs")
    p.add_argument("--S0", type=float, default=None, help="将首日中位数缩放到该值（可选）")
    p.add_argument("--K", type=float, default=100.0)
    p.add_argument("--r", type=float, default=0.0)
    p.add_argument("--Tdays", type=int, default=72)
    p.add_argument("--annual_days", type=int, default=252)
    p.add_argument("--sigma_mode", choices=["infer", "fixed"], default="infer")
    p.add_argument("--sigma", type=float, default=None, help="sigma_mode=fixed 时使用")
    p.add_argument("--option", choices=["call", "put"], default="call")
    p.add_argument("--position", choices=["long", "short"], default="short")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    np.random.seed(args.seed)

    # 带时间戳的输出目录
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    outdir = os.path.join(args.outdir, f"BShedge_{args.option}_{args.position}_{args.sigma_mode}_{stamp}")
    os.makedirs(outdir, exist_ok=True)
    print(f"🗂 Output folder created: {outdir}")

    # 读取与归一化
    S_df = load_paths(args.data)
    print(f"✅ Loaded {S_df.shape[0]:,} paths × {S_df.shape[1]} cols from {args.data}")
    print(f"🧪 Using normal CDF backend: {CDF_BACKEND}")

    S = normalize_to_S0(S_df, args.S0)
    s0_med = float(np.median(S[:, 0]))
    sT_med = float(np.median(S[:, -1]))
    print(f"🔧 After normalize: S0 median≈{s0_med:.4f}   ST median≈{sT_med:.4f}")

    # sigma
    if args.sigma_mode == "infer":
        sigma = estimate_sigma_from_paths(S, args.Tdays, args.annual_days)
        print(f"📉 Estimated annual volatility σ ≈ {sigma:.6f}  (from paths)")
    else:
        if args.sigma is None or args.sigma <= 0:
            raise ValueError("sigma_mode=fixed 时必须提供正的 --sigma")
        sigma = float(args.sigma)
        print(f"🧷 Using fixed annual volatility σ = {sigma:.6f}")

    # 跑对冲
    pnl = delta_hedge_pnl(
        S, K=args.K, r=args.r, sigma=sigma,
        option_type=args.option, position=args.position,
        Tdays=args.Tdays, annual_days=args.annual_days,
    )
    print("✅ Delta hedge simulation completed.")
    
    # 展示对冲逻辑的符号方向
    pos_sign_cash = +1.0 if args.position == "short" else -1.0
    hedge_sign = +1.0 if args.position == "short" else -1.0
    cashflow_desc = (
        "卖方(short)：初始收到期权费(+V₀)，买入标的(+Δ)对冲"
        if args.position == "short"
        else "买方(long)：初始支付期权费(-V₀)，卖出标的(-Δ)对冲"
        )
    
    print(f"💰 Cash sign: {pos_sign_cash:+}, Hedge sign: {hedge_sign:+}")
    print(f"🧭 Strategy logic: {cashflow_desc}")

    # 表格 + 图
    tbl = risk_table(pnl)
    fig_path = os.path.join(outdir, "figure3_1.png")
    plot_hist(pnl, fig_path)
    csv_path = os.path.join(outdir, "table3_1_metrics.csv")
    tbl.to_csv(csv_path, index=False)

    print("💾 Saved results:")
    print("   ", csv_path)
    print("   ", fig_path)
    print("🎉 All steps completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())