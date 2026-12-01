"""Tests for Aave V3 interest rate model and liquidation engine."""

import numpy as np
import pytest

from config.params import WETHRateParams
from models.aave_model import InterestRateModel, LiquidationEngine, PoolState


class TestInterestRateModel:
    """
    Default curve = Aave V3 WETH strategy
    0x9ec6f08190dea04a54f8afc53db96134e5e3fdfb getInterestRateData(WETH) at
    Ethereum mainnet block 26,528,942: U_opt 0.92, base 0, slope1 0.021,
    slope2 0.06.
    """

    def setup_method(self):
        self.model = InterestRateModel()

    def test_zero_utilization(self):
        rate = float(self.model.borrow_rate(0.0))
        assert rate == pytest.approx(0.0, abs=1e-10)

    def test_50pct_utilization(self):
        # Below kink: R = 0 + 0.021 * (0.50 / 0.92) ≈ 0.0114
        rate = float(self.model.borrow_rate(0.50))
        assert rate == pytest.approx(0.021 * 0.50 / 0.92, rel=1e-6)

    def test_78pct_utilization(self):
        # R = 0.021 * (0.78 / 0.92) ≈ 0.0178
        rate = float(self.model.borrow_rate(0.78))
        expected = 0.021 * 0.78 / 0.92
        assert rate == pytest.approx(expected, rel=1e-6)

    def test_optimal_utilization(self):
        # At kink: R = 0 + 0.021 = 0.021
        rate = float(self.model.borrow_rate(0.92))
        assert rate == pytest.approx(0.021, rel=1e-6)

    def test_95pct_utilization(self):
        # Above kink: R = 0.021 + 0.06 * (0.95 - 0.92) / (1 - 0.92) = 0.021 + 0.0225 = 0.0435
        rate = float(self.model.borrow_rate(0.95))
        expected = 0.021 + 0.06 * (0.03 / 0.08)
        assert rate == pytest.approx(expected, rel=1e-6)

    def test_100pct_utilization(self):
        # Max: R = 0.021 + 0.06 = 0.081
        rate = float(self.model.borrow_rate(1.0))
        assert rate == pytest.approx(0.081, rel=1e-6)

    def test_vectorized(self):
        utils = np.array([0.0, 0.50, 0.78, 0.92, 0.95, 1.0])
        rates = self.model.borrow_rate(utils)
        assert rates.shape == (6,)
        assert float(rates[3]) == pytest.approx(0.021, rel=1e-6)
        assert float(rates[5]) == pytest.approx(0.081, rel=1e-6)

    def test_august_2024_and_july_2025_curve(self):
        # WETH curve at blocks 20,460,558 (2024-08-05) and 22,930,655
        # (2025-07-16): U_opt 0.90, slope1 0.027, slope2 0.80.
        model = InterestRateModel(WETHRateParams(
            base_rate=0.0, slope1=0.027, slope2=0.80,
            optimal_utilization=0.90, reserve_factor=0.15,
        ))
        assert float(model.borrow_rate(0.50)) == pytest.approx(0.027 * 0.50 / 0.90, rel=1e-6)
        assert float(model.borrow_rate(0.90)) == pytest.approx(0.027, rel=1e-6)
        assert float(model.borrow_rate(0.95)) == pytest.approx(0.027 + 0.80 * 0.5, rel=1e-6)
        assert float(model.borrow_rate(1.0)) == pytest.approx(0.827, rel=1e-6)

    def test_supply_rate(self):
        # supply = borrow * utilization * (1 - reserve_factor)
        u = 0.78
        borrow = float(self.model.borrow_rate(u))
        supply = float(self.model.supply_rate(u))
        assert supply == pytest.approx(borrow * u * (1 - 0.15), rel=1e-6)

    def test_monotonic(self):
        utils = np.linspace(0, 1, 100)
        rates = self.model.borrow_rate(utils)
        assert np.all(np.diff(rates) >= 0)


class TestPoolState:
    def test_utilization(self):
        pool = PoolState(total_deposits=1000, total_borrows=780)
        assert pool.utilization == pytest.approx(0.78, rel=1e-6)

    def test_zero_deposits(self):
        pool = PoolState(total_deposits=0, total_borrows=0)
        assert pool.utilization == 0.0


class TestLiquidationEngine:
    def setup_method(self):
        self.engine = LiquidationEngine(price_mode="market")
        self.oracle_engine = LiquidationEngine()

    def test_health_factor_at_peg(self):
        # 60.16 wstETH collateral, 63.7 WETH debt, stETH/ETH = 1.0
        # HF = (60.16 * 1.225 * 1.0 * 0.95) / 63.7 ≈ 1.099
        hf = self.engine.health_factor(60.16, 63.7, 1.0)
        assert hf == pytest.approx(1.099, rel=0.01)

    def test_health_factor_no_debt(self):
        hf = self.engine.health_factor(100.0, 0.0, 1.0)
        assert hf == float('inf')

    def test_health_factor_with_depeg(self):
        # Same position but stETH/ETH = 0.94
        hf = self.engine.health_factor(60.16, 63.7, 0.94)
        # HF = (60.16 * 1.225 * 0.94 * 0.95) / 63.7 ≈ 1.033
        assert hf < 1.10
        assert hf > 1.0

    def test_oracle_mode_ignores_market_depeg(self):
        hf_peg = self.oracle_engine.health_factor(60.16, 63.7, 1.0)
        hf_depeg = self.oracle_engine.health_factor(60.16, 63.7, 0.88)
        assert hf_peg == pytest.approx(hf_depeg, rel=1e-12)

    def test_liquidation_threshold(self):
        # Find stETH/ETH price where HF = 1.0
        # 1.0 = (60.16 * 1.225 * p * 0.95) / 63.7
        # p = 63.7 / (60.16 * 1.225 * 0.95) ≈ 0.909
        p_liq = 63.7 / (60.16 * 1.225 * 0.95)
        hf = self.engine.health_factor(60.16, 63.7, p_liq)
        assert hf == pytest.approx(1.0, abs=1e-6)

    def test_close_factor_healthy(self):
        assert self.engine.close_factor(1.05) == 0.0

    def test_close_factor_normal(self):
        assert self.engine.close_factor(0.98) == 0.50

    def test_close_factor_full(self):
        assert self.engine.close_factor(0.94) == 1.0

    def test_no_liquidation_when_healthy(self):
        result = self.engine.simulate_liquidation(60.16, 63.7, 1.0)
        assert result is None

    def test_liquidation_at_depeg(self):
        # Force HF < 1.0 with severe depeg
        result = self.engine.simulate_liquidation(60.16, 63.7, 0.90)
        assert result is not None
        assert result.debt_repaid > 0
        assert result.collateral_seized > 0
        assert result.remaining_debt < 63.7
        assert result.remaining_collateral < 60.16

    def test_full_liquidation_deep_underwater(self):
        # HF <= 0.95 triggers 100% close factor, but collateral may still cap repayment.
        result = self.engine.simulate_liquidation(20.0, 20.0, 0.80)
        assert result is not None
        hf_before = self.engine.health_factor(20.0, 20.0, 0.80)
        assert hf_before <= 0.95
        assert self.engine.close_factor(hf_before) == 1.0
        assert result.debt_repaid < 20.0
        assert result.remaining_debt > 0.0

    def test_insufficient_collateral_caps_debt_repaid(self):
        # Collateral is far too small to repay all debt even with full close factor.
        result = self.engine.simulate_liquidation(1.0, 100.0, 0.80)
        assert result is not None
        max_repay = 1.0 * self.engine.wsteth_steth_rate * 0.80 / (1.0 + self.engine.bonus)
        assert result.debt_repaid == pytest.approx(max_repay, rel=1e-6)
        assert result.collateral_seized == pytest.approx(1.0, rel=1e-6)
        assert result.remaining_debt > 0

    def test_vectorized_health_factor(self):
        collateral = np.array([60.16, 60.16, 60.16])
        debt = np.array([63.7, 63.7, 63.7])
        prices = np.array([1.0, 0.94, 0.90])
        hfs = self.engine.health_factor_vectorized(collateral, debt, prices)
        assert hfs.shape == (3,)
        assert float(hfs[0]) > float(hfs[1]) > float(hfs[2])
