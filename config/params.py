"""
On-chain parameters for wstETH/ETH looping strategy.
All values sourced from real protocol data with citations.
Uses data/fetcher.py for live data with cache fallback.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import os

import numpy as np
from config.time_grid import (
    LEGACY_PROFILE_NAME,
    LEGACY_TIMESTEP_DAYS,
    OPERATIONAL_PROFILE_NAME,
    DEFAULT_TIMESTEP_MINUTES,
    build_simulation_grid,
)

DEFAULT_GAS_PRICE_GWEI = 30.0
STAKING_APY_METHOD_LATEST = "latest"
STAKING_APY_METHOD_TRAILING_7D_AVG = "trailing_7d_avg"
STAKING_APY_METHOD_OPTIONS = {
    STAKING_APY_METHOD_LATEST,
    STAKING_APY_METHOD_TRAILING_7D_AVG,
}
STAKING_APY_SHORT_HORIZON_DAYS = 30
STAKING_APY_SHORT_HORIZON_DEFAULT = STAKING_APY_METHOD_TRAILING_7D_AVG
STAKING_APY_LONG_HORIZON_DEFAULT = STAKING_APY_METHOD_LATEST
DEFAULT_STAKING_APY_LOOKBACK_DAYS = 7

# Maximum yearly growth of the wstETH/stETH ratio accepted by Aave's wstETH
# CAPO oracle adapter. Fallback only: data.fetcher.fetch_wsteth_capo_params
# reads the live value and load_params passes it to the simulation.
# Source: AaveOracle 0x54586be62e3c3580375ae3723c145253060ca0c2
#   getSourceOfAsset(wstETH) = 0xe1d97bf61901b075e9626c8a2340a7de385861ef,
#   getMaxYearlyGrowthRatePercent() = 880 (8.80 %/yr),
#   Ethereum mainnet block 26,528,942 (2026-11-30 15:18:47 UTC).
#   It was 968 (9.68 %/yr) at blocks 20,460,558 (2024-08-05),
#   22,930,655 (2025-07-16) and 23,549,973 (2025-10-10).
DEFAULT_CAPO_MAX_GROWTH_ANNUAL = 0.088


@dataclass(frozen=True)
class AaveEModeParams:
    """Aave V3 Ethereum mainnet — wstETH/WETH eMode parameters."""
    ltv: float = 0.93
    # Source: Aave V3 Pool 0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2
    # getEModeCategoryCollateralConfig(1) = (9300, 9500, 10100), block
    # 26,528,942. Categories 1 "ETH correlated" and 3
    # "rsETH_wstETH_weETH_cbETH__WETH_ETHx" both list wstETH as collateral and
    # WETH as borrowable at these values. Live values: data.fetcher
    # _resolve_wsteth_weth_emode.
    liquidation_threshold: float = 0.95
    # Source: same call, liquidationThreshold = 9500
    liquidation_bonus: float = 0.01
    # Source: same call, liquidationBonus = 10100 (1% over par)
    close_factor_normal: float = 0.50
    # Source: Aave V3.3 — applies when HF > 0.95
    close_factor_full: float = 1.00
    # Source: Aave V3.3 — applies when HF <= 0.95


@dataclass(frozen=True)
class WETHRateParams:
    """Aave V3 WETH interest rate strategy (DefaultReserveInterestRateStrategyV2).

    Fallbacks only: the live curve is read on-chain by data.fetcher.
    Source for the curve: WETH strategy
    0x9ec6f08190dea04a54f8afc53db96134e5e3fdfb (Pool getReserveData(WETH)
    word 11) getInterestRateData(WETH) = (optimalUsageRatio 0.92,
    baseVariableBorrowRate 0, variableRateSlope1 0.021, variableRateSlope2
    0.06) in RAY, Ethereum mainnet block 26,528,942 (2026-11-30). The curve
    was 0.90 / 0.027 / 0.80 at blocks 20,460,558 (2024-08-05) and
    22,930,655 (2025-07-16), and 0.92 / 0.026 / 0.08 at block 23,549,973
    (2025-10-10).
    """
    base_rate: float = 0.0
    # Source: getInterestRateData(WETH).baseVariableBorrowRate = 0, block 26,528,942
    slope1: float = 0.021
    # Source: getInterestRateData(WETH).variableRateSlope1 = 0.021e27, block 26,528,942
    slope2: float = 0.06
    # Source: getInterestRateData(WETH).variableRateSlope2 = 0.06e27, block 26,528,942
    optimal_utilization: float = 0.92
    # Source: getInterestRateData(WETH).optimalUsageRatio = 0.92e27, block 26,528,942
    reserve_factor: float = 0.15
    # Source: Pool getReserveData(WETH) configuration bits 64-79 = 1500, block 26,528,942


@dataclass(frozen=True)
class StablecoinReserveParams:
    """Aave V3 stablecoin reserve snapshot and variable-rate strategy."""

    symbol: str = "USDC"
    address: str = ""
    decimals: int = 6
    current_utilization: float = 0.0
    current_variable_borrow_rate: float = 0.0
    total_supply: float = 0.0
    total_borrows: float = 0.0
    rate_params: WETHRateParams = field(default_factory=WETHRateParams)
    source: str = "unavailable"
    available: bool = False


@dataclass(frozen=True)
class WstETHParams:
    """wstETH and Lido staking parameters."""
    wsteth_steth_rate: float = 1.225
    # Source: Lido wstETH contract stEthPerToken() at 0x7f39C581F595B53c5cb19bD0b3f8dA6c935E2Ca0
    staking_apy: float = 0.025
    # Source: Lido Finance / StakingRewards (~2.5%)
    steth_supply_apy: float = 0.001
    # Source: Aave V3 wstETH reserve — supply APY from stETH borrowers (~0.1%)


@dataclass(frozen=True)
class MarketParams:
    """Current market state observations."""
    current_weth_utilization: float = 0.78
    # Source: Aavescan
    steth_eth_price: float = 1.0
    # Source: CoinGecko stETH/ETH market price
    eth_usd_price: float = 2500.0
    # Source: CoinGecko ETH/USD price
    gas_price_gwei: float = DEFAULT_GAS_PRICE_GWEI
    # Source: Etherscan proxy API eth_gasPrice
    eth_collateral_fraction: float = 0.0
    # Source: Aave subgraph ETH-symbol collateral share


@dataclass(frozen=True)
class CurvePoolParams:
    """Curve stETH/ETH pool parameters."""
    amplification_factor: int = 50
    # Source: Curve stETH/ETH pool A factor
    pool_depth_eth: float = 100_000.0
    # Source: Curve API — approximate total pool liquidity in ETH terms per side


@dataclass(frozen=True)
class VolatilityParams:
    """Calibrated volatility parameters for simulation."""
    baseline_annual_vol: float = 0.60
    # 60% annualized — typical ETH volatility
    crisis_annual_vol: float = 1.20
    # 120% annualized — crisis regime
    ewma_lambda: float = 0.94
    # EWMA decay factor (RiskMetrics standard)


@dataclass(frozen=True)
class DepegParams:
    """stETH/ETH depeg jump-diffusion parameters."""
    mean_reversion_speed: float = 5.0
    # κ: speed of reversion to peg (annualized)
    normal_vol: float = 0.02
    # σ_p in normal regime (annualized)
    stress_vol: float = 0.10
    # σ_p in stress regime (annualized)
    normal_jump_intensity: float = 0.5
    # λ: expected jumps per year in normal regime
    stress_jump_intensity: float = 5.0
    # λ: expected jumps per year in stress regime
    jump_mean: float = -0.03
    # Average jump size (negative = depeg)
    jump_std: float = 0.02
    # Jump size standard deviation
    vol_threshold: float = 0.80
    # Annualized ETH vol above which stress regime activates


@dataclass(frozen=True)
class DepegFeedbackParams:
    """Configuration for rate-driven reflexive unwind pressure."""

    unwind_sensitivity: float = 2.0
    max_daily_unwind_frac: float = 0.05
    total_looped_tvl_eth: float = 500_000.0
    available_liquidity_eth: float = 100_000.0


@dataclass(frozen=True)
class UtilizationParams:
    """WETH utilization Ornstein-Uhlenbeck process parameters."""
    mean_reversion_speed: float = 10.0
    # κ_u: annualized mean reversion
    base_target: float = 0.78
    # Long-run utilization target
    vol: float = 0.08
    # σ_u: annualized diffusion
    beta_vol: float = 0.10
    # Sensitivity of target to ETH vol
    beta_price: float = -0.05
    # Sensitivity of target to ETH price changes
    clip_min: float = 0.40
    clip_max: float = 0.99


@dataclass(frozen=True)
class WETHExecutionParams:
    """Execution-cost assumptions for WETH liquidation flow."""

    adv_weth: float = 2_000_000.0
    # Conservative baseline daily WETH ADV proxy (CEX + DEX arb bandwidth)
    k_bps: float = 50.0
    # Quadratic impact coefficient in basis points
    min_bps: float = 0.0
    max_bps: float = 500.0
    k_vol: float = 1.0
    # Volatility-uplift coefficient for liquidation execution costs
    kyle_k: float = 3.2
    # Kyle (1985) depth coefficient used to derive permanent impact lambda from sigma
    sigma_lookback_days: int = 7
    # Rolling-sigma lookback used for per-step volatility paths
    sigma_base_annualized: float = 0.60
    # Baseline annualized sigma used in volatility multiplier normalization


@dataclass(frozen=True)
class SpreadModelParams:
    """Stochastic spread model controls."""

    shock_vol_annual: float = 0.10
    # Annualized spread-shock sigma (Normal innovations)
    mean_reversion_speed: float = 8.0
    # Reversion toward carry-implied spread baseline
    corr_eth_return_default: float = -0.35
    # Conservative default: spread widens less / tightens under ETH upside
    corr_eth_vol_default: float = -0.20
    # Conservative default: higher vol tends to compress spread
    use_realized_exchange_yield: bool = False
    # If True, use realized d(exchange_rate)/dt as staking-yield proxy in spread paths
    realized_yield_abs_cap_annual: float = 0.50
    # Symmetric annualized cap applied when realized exchange-yield mode is enabled


@dataclass(frozen=True)
class ABMConfig:
    """Agent-based cascade simulation controls."""

    enabled: bool = False
    mode: str = "off"  # off | surrogate | full
    max_paths: int = 256
    max_accounts: int = 5_000
    projection_method: str = "terminal_price_interp"
    liquidator_competition: float = 0.35
    arb_enabled: bool = True
    lp_response_strength: float = 0.50
    random_seed_offset: int = 10_000


@dataclass(frozen=True)
class SimulationConfig:
    """Default simulation configuration."""
    n_simulations: int = 10_000
    horizon_days: float = 1.0
    timestep_minutes: float | None = DEFAULT_TIMESTEP_MINUTES
    timestep_days: float | None = None
    allow_step_cap_override: bool = False
    profile_name: str = OPERATIONAL_PROFILE_NAME
    seed: int = 42

    @classmethod
    def operational_profile(
        cls,
        *,
        n_simulations: int = 10_000,
        seed: int = 42,
        horizon_days: float = 1.0,
        timestep_minutes: float | None = DEFAULT_TIMESTEP_MINUTES,
    ) -> "SimulationConfig":
        return cls(
            n_simulations=n_simulations,
            horizon_days=horizon_days,
            timestep_minutes=timestep_minutes,
            timestep_days=None,
            allow_step_cap_override=False,
            profile_name=OPERATIONAL_PROFILE_NAME,
            seed=seed,
        )

    @classmethod
    def legacy_profile(
        cls,
        *,
        n_simulations: int = 10_000,
        seed: int = 42,
        horizon_days: float = 30.0,
    ) -> "SimulationConfig":
        return cls(
            n_simulations=n_simulations,
            horizon_days=horizon_days,
            timestep_minutes=None,
            timestep_days=LEGACY_TIMESTEP_DAYS,
            allow_step_cap_override=False,
            profile_name=LEGACY_PROFILE_NAME,
            seed=seed,
        )

    @property
    def grid(self):
        return build_simulation_grid(
            horizon_days=self.horizon_days,
            timestep_minutes=self.timestep_minutes,
            timestep_days=self.timestep_days,
            allow_step_cap_override=self.allow_step_cap_override,
        )

    @property
    def dt(self) -> float:
        """Compatibility accessor: timestep in year fractions."""
        return float(self.grid.dt_years)


def _clean_series(values: list[float] | np.ndarray | None, min_points: int = 1) -> np.ndarray:
    """Convert input to finite float array and enforce a minimum length."""
    if values is None:
        return np.array([], dtype=float)
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < min_points:
        return np.array([], dtype=float)
    return arr


def _rolling_annualized_vol(prices: np.ndarray, window: int = 7) -> np.ndarray:
    """Compute rolling annualized vol from a price series."""
    if prices.size < 2:
        return np.array([], dtype=float)
    log_returns = np.diff(np.log(prices))
    if log_returns.size == 0:
        return np.array([], dtype=float)
    vol = np.zeros_like(log_returns)
    for i in range(log_returns.size):
        start = max(0, i - window + 1)
        vol[i] = np.std(log_returns[start:i + 1]) * np.sqrt(365.0)
    return vol


def _calibrate_depeg_params(
    steth_eth_price_history: list[float] | None,
    eth_price_history: list[float] | None,
    historical_stress_data: list[dict] | None,
    defaults: DepegParams | None = None,
) -> tuple[DepegParams, dict]:
    """
    Calibrate jump-diffusion depeg parameters from historical price data.

    Uses:
    - stETH/ETH history for OU drift, diffusion, and jump statistics
    - ETH history for stress-regime split
    - historical stress snapshots for jump-size tail enrichment
    """
    base = defaults or DepegParams()
    dt = 1.0 / 365.0
    eps = np.finfo(float).eps

    steth_hist = _clean_series(steth_eth_price_history, min_points=60)
    steth_hist = steth_hist[steth_hist > 0.0]
    if steth_hist.size < 60:
        return base, {
            "method": "fallback (insufficient stETH/ETH history)",
            "n_steth_obs": int(steth_hist.size),
        }

    p = steth_hist
    dp = np.diff(p)
    lag_dev = 1.0 - p[:-1]

    # OU drift term: dp_t = kappa*(1-p_{t-1})*dt + epsilon_t
    denom = float(np.sum(lag_dev * lag_dev))
    if denom > eps:
        kappa = float(np.sum(lag_dev * dp) / denom / dt)
    else:
        kappa = base.mean_reversion_speed
    kappa = float(np.clip(kappa, 0.25, 25.0))

    drift = kappa * lag_dev * dt
    residuals = dp - drift

    # Stress regime split from ETH vol; fallback to residual-magnitude proxy.
    eth_hist = _clean_series(eth_price_history, min_points=30)
    eth_hist = eth_hist[eth_hist > 0.0]
    eth_vol = _rolling_annualized_vol(eth_hist, window=7)
    if eth_vol.size == 0:
        eth_vol = _rolling_annualized_vol(p, window=7)

    if eth_vol.size > 0:
        if eth_vol.size >= residuals.size:
            eth_vol = eth_vol[-residuals.size:]
        else:
            residuals = residuals[-eth_vol.size:]
            dp = dp[-eth_vol.size:]
        vol_threshold = float(np.clip(np.percentile(eth_vol, 80), 0.20, 2.50))
        stress_mask = eth_vol > vol_threshold
    else:
        vol_threshold = base.vol_threshold
        proxy = np.abs(residuals)
        proxy_cut = np.percentile(proxy, 80) if proxy.size > 0 else 0.0
        stress_mask = proxy > proxy_cut

    if stress_mask.sum() < 5:
        stress_mask = np.zeros_like(residuals, dtype=bool)
    if (~stress_mask).sum() < 5:
        stress_mask = np.ones_like(residuals, dtype=bool)

    # Jump detection using robust residual scale.
    resid_center = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - resid_center)))
    robust_sigma = 1.4826 * mad
    if robust_sigma <= eps:
        robust_sigma = float(np.std(residuals))
    if robust_sigma <= eps:
        robust_sigma = 0.001

    jump_cut = max(3.0 * robust_sigma, 0.0015)
    jump_mask = np.abs(residuals) > jump_cut
    if int(np.sum(jump_mask)) < 3 and residuals.size >= 20:
        tail_cut = float(np.percentile(residuals, 5))
        jump_mask = residuals <= tail_cut

    non_jump = ~jump_mask

    def _annualized_vol(mask: np.ndarray) -> float | None:
        vals = residuals[mask]
        if vals.size < 5:
            return None
        return float(np.std(vals) / np.sqrt(dt))

    normal_vol = _annualized_vol(non_jump & ~stress_mask)
    stress_vol = _annualized_vol(non_jump & stress_mask)
    overall_vol = _annualized_vol(non_jump)

    if normal_vol is None:
        normal_vol = overall_vol if overall_vol is not None else base.normal_vol
    if stress_vol is None:
        stress_vol = (overall_vol * 1.6) if overall_vol is not None else base.stress_vol

    normal_vol = float(np.clip(normal_vol, 0.005, 0.30))
    stress_vol = float(np.clip(max(stress_vol, normal_vol * 1.15), 0.01, 0.60))

    regime_normal = ~stress_mask
    regime_stress = stress_mask
    years_normal = max(float(regime_normal.sum()) * dt, dt)
    years_stress = max(float(regime_stress.sum()) * dt, dt)

    jumps_normal = int(np.sum(jump_mask & regime_normal))
    jumps_stress = int(np.sum(jump_mask & regime_stress))
    total_jump_rate = float(np.sum(jump_mask)) / max(float(residuals.size) * dt, dt)

    normal_jump_intensity = jumps_normal / years_normal if jumps_normal > 0 else max(total_jump_rate * 0.4, 0.05)
    stress_jump_intensity = jumps_stress / years_stress if jumps_stress > 0 else max(total_jump_rate * 1.8, normal_jump_intensity * 1.5)

    normal_jump_intensity = float(np.clip(normal_jump_intensity, 0.05, 10.0))
    stress_jump_intensity = float(np.clip(max(stress_jump_intensity, normal_jump_intensity * 1.25), 0.10, 25.0))

    jump_samples = residuals[jump_mask]
    if historical_stress_data:
        for row in historical_stress_data:
            if not isinstance(row, dict):
                continue
            try:
                steth_eth = float(row.get("steth_eth_price", 1.0))
            except (TypeError, ValueError):
                continue
            if 0.0 < steth_eth < 1.0:
                jump_samples = np.append(jump_samples, steth_eth - 1.0)

    if jump_samples.size < 2 and residuals.size >= 10:
        tail_cut = float(np.percentile(residuals, 10))
        jump_samples = residuals[residuals <= tail_cut]

    if jump_samples.size > 0:
        jump_mean = float(np.mean(jump_samples))
        jump_std = float(np.std(jump_samples))
    else:
        jump_mean = base.jump_mean
        jump_std = base.jump_std

    if jump_mean >= 0.0:
        jump_mean = -max(abs(jump_mean), 0.002)
    jump_mean = float(np.clip(jump_mean, -0.20, -0.001))
    jump_std = float(np.clip(max(jump_std, 0.001), 0.001, 0.10))

    calibrated = DepegParams(
        mean_reversion_speed=kappa,
        normal_vol=normal_vol,
        stress_vol=stress_vol,
        normal_jump_intensity=normal_jump_intensity,
        stress_jump_intensity=stress_jump_intensity,
        jump_mean=jump_mean,
        jump_std=jump_std,
        vol_threshold=vol_threshold,
    )
    return calibrated, {
        "method": "historical stETH/ETH + ETH regime calibration",
        "n_steth_obs": int(p.size),
        "n_jump_samples": int(jump_samples.size),
    }


def _extract_event_timestamps(historical_stress_data: list[dict] | None) -> np.ndarray:
    """Extract Unix timestamps from historical stress records."""
    if not historical_stress_data:
        return np.array([], dtype=float)
    timestamps = []
    for row in historical_stress_data:
        if not isinstance(row, dict):
            continue
        raw = row.get("timestamp")
        if raw is None:
            continue
        try:
            ts = float(raw)
        except (TypeError, ValueError):
            continue
        if ts > 0:
            timestamps.append(ts)
    if not timestamps:
        return np.array([], dtype=float)
    return np.sort(np.asarray(timestamps, dtype=float))


def _calibrate_governance_and_slashing(
    weth_borrow_apy_history: list[float] | None,
    weth_borrow_apy_timestamps: list[int] | None,
    steth_eth_price_history: list[float] | None,
    historical_stress_data: list[dict] | None,
) -> tuple[dict, dict]:
    """
    Calibrate governance/slashing tail parameters from observed historical data.

    Governance shocks:
    - hazard from structural upward jumps in borrow APY history
    - IR spread from jump magnitudes
    - LT haircut from depeg stress tail depth

    Slashing tails:
    - intensity from extreme downside jumps in stETH/ETH history
    - severity from extreme downside jump magnitudes
    """
    defaults = {
        "governance_shock_prob_annual": 0.20,
        "governance_ir_spread": 0.04,
        "governance_lt_haircut": 0.02,
        "slashing_intensity_annual": 0.02,
        "slashing_severity": 0.08,
    }

    rates = _clean_series(weth_borrow_apy_history, min_points=10)
    rate_ts = _clean_series(weth_borrow_apy_timestamps, min_points=10)
    if rates.size > 0 and rate_ts.size == rates.size:
        order = np.argsort(rate_ts)
        rates = rates[order]
        rate_ts = rate_ts[order]

    governance_prob = defaults["governance_shock_prob_annual"]
    governance_ir_spread = defaults["governance_ir_spread"]

    if rates.size >= 30:
        deltas = np.diff(rates)
        pos_deltas = deltas[deltas > 0.0]
        if pos_deltas.size >= 5:
            jump_cut = max(float(np.percentile(pos_deltas, 95)), 0.01)
        else:
            jump_cut = 0.01
        gov_jump_mask = deltas >= jump_cut

        if rate_ts.size == rates.size:
            span_seconds = max(float(rate_ts[-1] - rate_ts[0]), 86400.0)
            span_years = span_seconds / (365.0 * 86400.0)
        else:
            span_years = max(float(deltas.size) / 365.0, 1.0 / 365.0)

        jump_count = int(np.sum(gov_jump_mask))
        if jump_count > 0:
            governance_prob = jump_count / max(span_years, 1.0 / 365.0)
            governance_ir_spread = float(np.median(deltas[gov_jump_mask]))
        else:
            governance_prob = 0.0
            governance_ir_spread = float(np.percentile(np.abs(deltas), 90))

    # Fallback governance hazard from explicit historical stress events.
    if governance_prob <= 0.0:
        event_ts = _extract_event_timestamps(historical_stress_data)
        if event_ts.size >= 1:
            now_ts = datetime.now(timezone.utc).timestamp()
            span_years = max((now_ts - event_ts[0]) / (365.0 * 86400.0), 1.0 / 365.0)
            governance_prob = float(event_ts.size) / span_years

    governance_prob = float(np.clip(governance_prob, 0.0, 2.0))
    governance_ir_spread = float(np.clip(governance_ir_spread, 0.0025, 0.20))

    steth_hist = _clean_series(steth_eth_price_history, min_points=10)
    steth_hist = steth_hist[steth_hist > 0.0]
    event_depegs = []
    if historical_stress_data:
        for row in historical_stress_data:
            if not isinstance(row, dict):
                continue
            try:
                steth_eth = float(row.get("steth_eth_price", 1.0))
            except (TypeError, ValueError):
                continue
            if 0.0 < steth_eth < 1.0:
                event_depegs.append(1.0 - steth_eth)

    if steth_hist.size >= 30:
        depeg_depth = np.maximum(1.0 - steth_hist, 0.0)
        lt_haircut = 0.5 * float(np.percentile(depeg_depth, 95))
    elif event_depegs:
        lt_haircut = 0.5 * float(np.percentile(np.asarray(event_depegs), 75))
    else:
        lt_haircut = defaults["governance_lt_haircut"]
    governance_lt_haircut = float(np.clip(lt_haircut, 0.0025, 0.15))

    slashing_intensity = defaults["slashing_intensity_annual"]
    slashing_severity = defaults["slashing_severity"]
    if steth_hist.size >= 60:
        downside = np.maximum(-(np.diff(steth_hist)), 0.0)
        if downside.size > 0:
            event_cut = max(float(np.percentile(downside, 99)), 0.001)
            slash_mask = downside >= event_cut
            slash_events = downside[slash_mask]
            years = max(float(steth_hist.size - 1) / 365.0, 1.0 / 365.0)
            slashing_intensity = float(slash_events.size) / years
            if slash_events.size > 0:
                slashing_severity = float(np.percentile(slash_events, 75))
            else:
                slashing_severity = event_cut
    elif event_depegs:
        depeg_arr = np.asarray(event_depegs, dtype=float)
        years = max(float(len(depeg_arr)) / 3.0, 1.0 / 365.0)
        slashing_intensity = float(np.sum(depeg_arr > 0.01)) / years
        slashing_severity = float(np.percentile(depeg_arr, 75))

    if event_depegs:
        slashing_severity = max(slashing_severity, float(np.percentile(np.asarray(event_depegs), 75)))

    slashing_intensity = float(np.clip(slashing_intensity, 0.0, 1.0))
    slashing_severity = float(np.clip(slashing_severity, 0.0025, 0.25))

    return {
        "governance_shock_prob_annual": governance_prob,
        "governance_ir_spread": governance_ir_spread,
        "governance_lt_haircut": governance_lt_haircut,
        "slashing_intensity_annual": slashing_intensity,
        "slashing_severity": slashing_severity,
    }, {
        "method": "historical borrow-rate + stETH/ETH tail calibration",
        "n_borrow_rate_obs": int(rates.size),
        "n_steth_obs": int(steth_hist.size),
        "n_historical_stress_events": len(event_depegs),
    }


def _infer_utilization_from_borrow_rates(
    borrow_rates: list[float] | np.ndarray | None,
    rate_params: WETHRateParams,
) -> np.ndarray:
    """Invert Aave's two-slope variable-borrow curve into utilization samples."""
    rates = _clean_series(borrow_rates, min_points=1)
    if rates.size == 0:
        return np.array([], dtype=float)

    base = float(rate_params.base_rate)
    slope1 = max(float(rate_params.slope1), 0.0)
    slope2 = max(float(rate_params.slope2), 0.0)
    u_opt = float(np.clip(rate_params.optimal_utilization, np.finfo(float).eps, 0.999999))
    kink_rate = base + slope1

    inferred = np.zeros_like(rates, dtype=float)
    below = rates <= kink_rate
    if slope1 > np.finfo(float).eps:
        inferred[below] = (rates[below] - base) * u_opt / slope1
    else:
        inferred[below] = 0.0

    if slope2 > np.finfo(float).eps:
        inferred[~below] = u_opt + (rates[~below] - kink_rate) * (1.0 - u_opt) / slope2
    else:
        inferred[~below] = u_opt

    return np.clip(inferred, 0.0, 0.99)


def _median_timestep_years(timestamps: list[int] | list[float] | np.ndarray | None) -> float:
    """Resolve a representative timestep from Unix timestamps, falling back to daily."""
    ts = _clean_series(timestamps, min_points=2)
    if ts.size < 2:
        return 1.0 / 365.0
    diffs = np.diff(np.sort(ts))
    diffs = diffs[np.isfinite(diffs) & (diffs > 0.0)]
    if diffs.size == 0:
        return 1.0 / 365.0
    return float(np.clip(np.median(diffs) / (365.0 * 86400.0), 1.0 / (24.0 * 365.0), 30.0 / 365.0))


def _calibrate_utilization_params(
    weth_borrow_apy_history: list[float] | None,
    weth_borrow_apy_timestamps: list[int] | None,
    rate_params: WETHRateParams,
    current_utilization: float,
    defaults: UtilizationParams | None = None,
) -> tuple[UtilizationParams, dict]:
    """
    Calibrate WETH utilization dynamics from historical Aave borrow rates.

    The fetcher already collects WETH variable-borrow APY history. Because the
    Aave rate curve is deterministic for a given strategy, we invert that curve
    into utilization observations, then fit an AR(1)/OU process.
    """
    base = defaults or UtilizationParams(base_target=float(current_utilization))
    inferred = _infer_utilization_from_borrow_rates(weth_borrow_apy_history, rate_params)
    if inferred.size < 30:
        return base, {
            "method": "fallback (insufficient WETH borrow APY history)",
            "n_rate_obs": int(inferred.size),
            "base_target": float(base.base_target),
        }

    dt_years = _median_timestep_years(weth_borrow_apy_timestamps)
    x = inferred[:-1]
    y = inferred[1:]
    if x.size < 2 or float(np.std(x)) <= np.finfo(float).eps:
        target = float(np.clip(np.mean(inferred), base.clip_min, base.clip_max))
        calibrated = UtilizationParams(
            mean_reversion_speed=base.mean_reversion_speed,
            base_target=target,
            vol=base.vol,
            beta_vol=base.beta_vol,
            beta_price=base.beta_price,
            clip_min=base.clip_min,
            clip_max=base.clip_max,
        )
        return calibrated, {
            "method": "fallback (flat inferred utilization history)",
            "n_rate_obs": int(inferred.size),
            "dt_years": dt_years,
            "inferred_utilization_mean": float(np.mean(inferred)),
        }

    design = np.column_stack([np.ones_like(x), x])
    intercept, phi = np.linalg.lstsq(design, y, rcond=None)[0]
    phi = float(np.clip(phi, 0.01, 0.999))
    target = float(intercept / max(1.0 - phi, np.finfo(float).eps))
    target = float(np.clip(target, base.clip_min, base.clip_max))
    kappa = float(np.clip(-np.log(phi) / max(dt_years, np.finfo(float).eps), 0.25, 50.0))

    fitted = intercept + phi * x
    residuals = y - fitted
    resid_std = float(np.std(residuals))
    sigma = float(np.clip(resid_std / np.sqrt(max(dt_years, np.finfo(float).eps)), 0.005, 0.50))
    rmse = float(np.sqrt(np.mean(np.square(residuals))))

    calibrated = UtilizationParams(
        mean_reversion_speed=kappa,
        base_target=target,
        vol=sigma,
        beta_vol=base.beta_vol,
        beta_price=base.beta_price,
        clip_min=base.clip_min,
        clip_max=base.clip_max,
    )
    return calibrated, {
        "method": "borrow-rate inverse + OU(AR1) calibration",
        "n_rate_obs": int(inferred.size),
        "dt_years": dt_years,
        "rate_curve": {
            "base_rate": float(rate_params.base_rate),
            "slope1": float(rate_params.slope1),
            "slope2": float(rate_params.slope2),
            "optimal_utilization": float(rate_params.optimal_utilization),
        },
        "inferred_utilization": {
            "mean": float(np.mean(inferred)),
            "p5": float(np.percentile(inferred, 5.0)),
            "p50": float(np.percentile(inferred, 50.0)),
            "p95": float(np.percentile(inferred, 95.0)),
            "latest": float(inferred[-1]),
            "current_onchain": float(current_utilization),
        },
        "ar1_phi": phi,
        "residual_rmse": rmse,
        "residual_std": resid_std,
        "calibrated": {
            "mean_reversion_speed": float(calibrated.mean_reversion_speed),
            "base_target": float(calibrated.base_target),
            "vol": float(calibrated.vol),
            "clip_min": float(calibrated.clip_min),
            "clip_max": float(calibrated.clip_max),
        },
    }


def _normalize_staking_apy_method(method: str) -> str:
    """Validate and normalize staking APY method selection."""
    normalized = str(method).strip().lower()
    if normalized not in STAKING_APY_METHOD_OPTIONS:
        valid = ", ".join(sorted(STAKING_APY_METHOD_OPTIONS))
        raise ValueError(f"Invalid staking_apy_method '{method}'. Expected one of: {valid}")
    return normalized


def _resolve_staking_apy_method(
    *,
    staking_apy_method: str | None,
    horizon_days: int,
) -> str:
    """Resolve default staking APY methodology from horizon unless explicitly set."""
    if staking_apy_method is not None:
        return _normalize_staking_apy_method(staking_apy_method)
    if int(horizon_days) <= STAKING_APY_SHORT_HORIZON_DAYS:
        return STAKING_APY_SHORT_HORIZON_DEFAULT
    return STAKING_APY_LONG_HORIZON_DEFAULT


def _resolve_staking_apy_metadata(
    fetched: object,
    *,
    resolved_method: str,
    resolved_lookback_days: int,
) -> dict:
    """Extract staking APY provenance metadata from fetched payload."""
    metadata = getattr(fetched, "staking_apy_metadata", None)
    if isinstance(metadata, dict) and metadata:
        return dict(metadata)

    legacy_entry = None
    for entry in reversed(getattr(fetched, "params_log", [])):
        if isinstance(entry, dict) and entry.get("name") == "staking_apy":
            legacy_entry = entry
            break

    if legacy_entry is not None:
        source_ts = legacy_entry.get("fetched_at")
        source_ts = source_ts if isinstance(source_ts, str) else None
        source_text = str(legacy_entry.get("source", "")).lower()
        inferred_method = (
            STAKING_APY_METHOD_TRAILING_7D_AVG
            if "trailing average" in source_text
            else STAKING_APY_METHOD_LATEST
        )
        lookback = (
            DEFAULT_STAKING_APY_LOOKBACK_DAYS
            if inferred_method == STAKING_APY_METHOD_TRAILING_7D_AVG
            else 1
        )
        return {
            "method": inferred_method,
            "lookback_window_days": lookback,
            "sample_count": 1,
            "source_type": "params_log_legacy",
            "source_timestamp": source_ts,
        }

    return {
        "method": resolved_method,
        "lookback_window_days": (
            resolved_lookback_days
            if resolved_method == STAKING_APY_METHOD_TRAILING_7D_AVG
            else 1
        ),
        "sample_count": 0,
        "source_type": "unavailable",
        "source_timestamp": None,
    }


def _stablecoin_reserves_from_fetched(fetched: object) -> dict[str, StablecoinReserveParams]:
    """Convert fetched stablecoin reserve payloads into typed params."""
    raw_reserves = getattr(fetched, "stablecoin_reserves", {})
    if not isinstance(raw_reserves, dict):
        return {}

    reserves: dict[str, StablecoinReserveParams] = {}
    for raw_symbol, row in raw_reserves.items():
        if not isinstance(row, dict):
            continue
        symbol = str(row.get("symbol") or raw_symbol).strip().upper()
        if not symbol:
            continue
        try:
            rate_params = WETHRateParams(
                base_rate=float(row["base_rate"]),
                slope1=float(row["slope1"]),
                slope2=float(row["slope2"]),
                optimal_utilization=float(row["optimal_utilization"]),
                reserve_factor=float(row["reserve_factor"]),
            )
            reserve = StablecoinReserveParams(
                symbol=symbol,
                address=str(row.get("address", "")),
                decimals=int(row.get("decimals", 6)),
                current_utilization=float(row["current_utilization"]),
                current_variable_borrow_rate=float(row["current_variable_borrow_rate"]),
                total_supply=float(row["total_supply"]),
                total_borrows=float(row["total_borrows"]),
                rate_params=rate_params,
                source=str(row.get("source", "Aave V3 on-chain stablecoin reserve")),
                available=True,
            )
        except (KeyError, TypeError, ValueError):
            continue
        reserves[symbol] = reserve
    return reserves


def load_params(
    force_refresh: bool = False,
    strict_aave: bool = True,
    staking_apy_method: str | None = None,
    staking_apy_lookback_days: int = DEFAULT_STAKING_APY_LOOKBACK_DAYS,
    horizon_days: int | None = None,
    cohort_analytics_override: dict | None = None,
) -> dict:
    """
    Load parameters from on-chain data via fetcher.

    In strict mode (default), critical Aave fields must come from live
    on-chain calls. Cohort/cascade calibration is loaded from the Aave
    subgraph. Cache/default fallback for critical Aave fields is disabled.

    staking_apy_method:
        Optional explicit APY methodology override (`latest` or
        `trailing_7d_avg`). If omitted, short horizons default to
        trailing 7d average.
    staking_apy_lookback_days:
        Lookback window used by trailing-average staking APY method.
    horizon_days:
        Optional horizon used for method default resolution.

    Returns dict with all parameter dataclass instances plus metadata.
    """
    resolved_horizon_days = int(
        horizon_days if horizon_days is not None else SimulationConfig.horizon_days
    )
    resolved_staking_method = _resolve_staking_apy_method(
        staking_apy_method=staking_apy_method,
        horizon_days=resolved_horizon_days,
    )
    resolved_staking_lookback_days = max(int(staking_apy_lookback_days), 1)

    try:
        from data.fetcher import (
            _is_stale,
            _load_cache,
            fetch_all,
            fetch_historical_stress_data,
        )

        fetched = None
        sandbox_network_disabled = str(
            os.getenv("CODEX_SANDBOX_NETWORK_DISABLED", "")
        ).strip().lower() in {"1", "true", "yes", "on"}

        # Sandbox sessions may block all external network access. In that case,
        # prefer real cached protocol data over repeated failed live fetches.
        if sandbox_network_disabled:
            if force_refresh:
                print(
                    "  [WARN] Sandbox blocks external network access; "
                    "ignoring force refresh."
                )
            cached = _load_cache()
            if cached is not None:
                freshness = "fresh" if not _is_stale(cached) else "stale"
                cached.data_source = (
                    f"cache ({freshness} — sandbox network disabled)"
                )
                fetched = cached
                print("  [INFO] Sandbox network disabled — using cached data")
            else:
                raise RuntimeError(
                    "External network access is disabled by sandbox and no "
                    "cached protocol data is available."
                )

        if fetched is None:
            try:
                fetched = fetch_all(
                    use_cache=True,
                    force_refresh=force_refresh,
                    strict_aave=strict_aave,
                    staking_apy_method=resolved_staking_method,
                    staking_apy_lookback_days=resolved_staking_lookback_days,
                )
            except RuntimeError as exc:
                if strict_aave and "Strict Aave fetch failed" in str(exc):
                    print(
                        "  [WARN] Strict live Aave fetch failed — retrying "
                        "with cache-enabled fallback."
                    )
                    fetched = fetch_all(
                        use_cache=True,
                        force_refresh=False,
                        strict_aave=False,
                        staking_apy_method=resolved_staking_method,
                        staking_apy_lookback_days=resolved_staking_lookback_days,
                    )
                else:
                    raise

        if cohort_analytics_override is not None:
            cohort_analytics = dict(cohort_analytics_override)
            cohort_source = "aave_subgraph_preloaded"
        else:
            from data.subgraph_fetcher import fetch_subgraph_cohort_analytics_from_env

            cohort_analytics = fetch_subgraph_cohort_analytics_from_env()
            cohort_source = "aave_subgraph"
        subgraph_eth_collateral_fraction = cohort_analytics.get("eth_collateral_fraction")
        if subgraph_eth_collateral_fraction is not None:
            try:
                fetched.eth_collateral_fraction = float(subgraph_eth_collateral_fraction)
                fetched.log_param(
                    "eth_collateral_fraction",
                    fetched.eth_collateral_fraction,
                    "Aave subgraph borrower/collateral positions — ETH-symbol collateral share",
                )
            except (TypeError, ValueError):
                pass

        historical_stress_data = []
        try:
            historical_stress_data = fetch_historical_stress_data()
        except Exception:
            historical_stress_data = []

        emode = AaveEModeParams(
            ltv=fetched.ltv,
            liquidation_threshold=fetched.liquidation_threshold,
            liquidation_bonus=fetched.liquidation_bonus,
        )
        weth_rates = WETHRateParams(
            base_rate=fetched.base_rate,
            slope1=fetched.slope1,
            slope2=fetched.slope2,
            optimal_utilization=fetched.optimal_utilization,
            reserve_factor=fetched.reserve_factor,
        )
        wsteth = WstETHParams(
            wsteth_steth_rate=fetched.wsteth_steth_rate,
            staking_apy=fetched.staking_apy,
            steth_supply_apy=fetched.steth_supply_apy,
        )
        market = MarketParams(
            current_weth_utilization=fetched.current_weth_utilization,
            steth_eth_price=fetched.steth_eth_price,
            eth_usd_price=fetched.eth_usd_price,
            gas_price_gwei=fetched.gas_price_gwei,
            eth_collateral_fraction=fetched.eth_collateral_fraction,
        )
        curve_pool = CurvePoolParams(
            amplification_factor=fetched.curve_amp_factor,
            pool_depth_eth=fetched.curve_pool_depth_eth,
        )
        stablecoin_reserves = _stablecoin_reserves_from_fetched(fetched)
        depeg_params, depeg_calibration = _calibrate_depeg_params(
            steth_eth_price_history=getattr(fetched, "steth_eth_price_history", []),
            eth_price_history=fetched.eth_price_history,
            historical_stress_data=historical_stress_data,
        )
        tail_params, tail_calibration = _calibrate_governance_and_slashing(
            weth_borrow_apy_history=getattr(fetched, "weth_borrow_apy_history", []),
            weth_borrow_apy_timestamps=getattr(fetched, "weth_borrow_apy_timestamps", []),
            steth_eth_price_history=getattr(fetched, "steth_eth_price_history", []),
            historical_stress_data=historical_stress_data,
        )
        utilization_params, utilization_calibration = _calibrate_utilization_params(
            weth_borrow_apy_history=getattr(fetched, "weth_borrow_apy_history", []),
            weth_borrow_apy_timestamps=getattr(fetched, "weth_borrow_apy_timestamps", []),
            rate_params=weth_rates,
            current_utilization=fetched.current_weth_utilization,
        )
        staking_apy_metadata = _resolve_staking_apy_metadata(
            fetched,
            resolved_method=resolved_staking_method,
            resolved_lookback_days=resolved_staking_lookback_days,
        )
        adv_has_provenance = any(
            isinstance(entry, dict) and entry.get("name") == "adv_weth"
            for entry in getattr(fetched, "params_log", [])
        )
        capo_has_provenance = any(
            isinstance(entry, dict) and entry.get("name") == "capo_max_growth_annual"
            for entry in getattr(fetched, "params_log", [])
        )
        resolved_capo_max_growth = _clean_series(
            [getattr(fetched, "capo_max_growth_annual", DEFAULT_CAPO_MAX_GROWTH_ANNUAL)],
            min_points=1,
        )
        if (
            resolved_capo_max_growth.size == 0
            or not 0.0 < resolved_capo_max_growth[0] < 1.0
            or not capo_has_provenance
        ):
            print(
                "  [WARN] Missing on-chain wstETH CAPO max-growth provenance — "
                f"using fallback {DEFAULT_CAPO_MAX_GROWTH_ANNUAL:.2%}/yr "
                "(config.params DEFAULT_CAPO_MAX_GROWTH_ANNUAL, read at block "
                "26,528,942)"
            )
            capo_max_growth_annual = DEFAULT_CAPO_MAX_GROWTH_ANNUAL
        else:
            capo_max_growth_annual = float(resolved_capo_max_growth[0])

        default_adv_weth = float(WETHExecutionParams.adv_weth)
        fetched_adv_weth = _clean_series(
            [getattr(fetched, "adv_weth", default_adv_weth)],
            min_points=1,
        )
        if (
            fetched_adv_weth.size == 0
            or fetched_adv_weth[0] <= 0.0
            or not adv_has_provenance
        ):
            print(
                "  [WARN] Missing/invalid on-chain WETH ADV provenance — using "
                f"default ADV={default_adv_weth:,.0f} WETH/day"
            )
            resolved_adv_weth = default_adv_weth
        else:
            resolved_adv_weth = float(fetched_adv_weth[0])

        return {
            "emode": emode,
            "weth_rates": weth_rates,
            "wsteth": wsteth,
            "market": market,
            "curve_pool": curve_pool,
            "stablecoin_reserves": stablecoin_reserves,
            "weth_execution": WETHExecutionParams(adv_weth=resolved_adv_weth),
            "spread_model": SpreadModelParams(),
            "depeg_feedback": DepegFeedbackParams(),
            "abm": ABMConfig(),
            "weth_total_supply": fetched.weth_total_supply,
            "weth_total_borrows": fetched.weth_total_borrows,
            "aave_oracle_address": fetched.aave_oracle_address,
            "emode_category": dict(getattr(fetched, "emode_category", {}) or {}),
            "capo_max_growth_annual": capo_max_growth_annual,
            "volatility": VolatilityParams(),
            "depeg": depeg_params,
            "utilization": utilization_params,
            "sim_config": SimulationConfig(),
            "eth_price_history": fetched.eth_price_history,
            "steth_eth_price_history": getattr(fetched, "steth_eth_price_history", []),
            "weth_borrow_apy_history": getattr(fetched, "weth_borrow_apy_history", []),
            "weth_borrow_apy_timestamps": getattr(fetched, "weth_borrow_apy_timestamps", []),
            "historical_stress_data": historical_stress_data,
            "depeg_calibration": depeg_calibration,
            "tail_risk_calibration": tail_calibration,
            "utilization_calibration": utilization_calibration,
            "cohort_source": cohort_source,
            "cohort_analytics": cohort_analytics,
            "cascade_avg_ltv": cohort_analytics.get("avg_ltv_weighted"),
            "cascade_avg_lt": cohort_analytics.get("avg_lt_weighted"),
            "staking_apy_method": staking_apy_metadata.get("method", resolved_staking_method),
            "staking_apy_metadata": staking_apy_metadata,
            **tail_params,
            "last_updated": fetched.last_updated,
            "data_source": fetched.data_source,
            "params_log": fetched.params_log,
        }
    except ImportError:
        return {}


# Convenient default instances (used throughout codebase)
EMODE = AaveEModeParams()
WETH_RATES = WETHRateParams()
WSTETH = WstETHParams()
MARKET = MarketParams()
CURVE_POOL = CurvePoolParams()
VOLATILITY = VolatilityParams()
DEPEG = DepegParams()
DEPEG_FEEDBACK = DepegFeedbackParams()
UTILIZATION = UtilizationParams()
WETH_EXECUTION = WETHExecutionParams()
SPREAD_MODEL = SpreadModelParams()
ABM = ABMConfig()
SIM_CONFIG = SimulationConfig()
