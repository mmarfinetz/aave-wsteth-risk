"""
On-chain and API data fetcher for Aave V3, wstETH, Curve, and ETH market data.

Sources:
- Aave V3 PoolDataProvider: 0x7B4EB56E7CD4b454BA8ff71E4518426369a138a3
- wstETH contract: 0x7f39C581F595B53c5cb19bD0b3f8dA6c935E2Ca0
- Aave subgraph: borrower/cohort analytics and ETH-collateral share
- CoinGecko API: https://api.coingecko.com/api/v3
- Curve stETH/ETH pool: 0xDC24316b9AE028F1497c275EB9192a3Ea0f67022

All fetched parameters are logged with source and timestamp.
Fallback: timestamped JSON cache with stale-data warnings.
"""

import copy
import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from eth_abi import decode as abi_decode
from eth_abi import encode as abi_encode
from eth_abi.exceptions import DecodingError

from config.params import (
    DEFAULT_CAPO_MAX_GROWTH_ANNUAL,
    DEFAULT_GAS_PRICE_GWEI,
    WETHRateParams,
)

CACHE_DIR = Path(__file__).parent / "cache"
CACHE_FILE = CACHE_DIR / "params_cache.json"

# Stale threshold: 24 hours
STALE_THRESHOLD_SECONDS = 86400
ADV_CACHE_REUSE_SECONDS = 6 * 3600
_LAST_HTTP_ERROR_CODE: int | None = None
STAKING_APY_METHOD_LATEST = "latest"
STAKING_APY_METHOD_TRAILING_7D_AVG = "trailing_7d_avg"
STAKING_APY_METHOD_OPTIONS = {
    STAKING_APY_METHOD_LATEST,
    STAKING_APY_METHOD_TRAILING_7D_AVG,
}
DEFAULT_STAKING_APY_LOOKBACK_DAYS = 7

# Aave V3 Ethereum mainnet addresses
AAVE_V3_POOL_DATA_PROVIDER = "0x7B4EB56E7CD4b454BA8ff71E4518426369a138a3"
AAVE_V3_POOL = "0x87870Bca3F3fD6335C3f4ce8392D69350B4fa4E2"
AAVE_V3_ADDRESSES_PROVIDER = "0x2f39d218133AFaB8F2B819B1066c7E434Ad94E9e"
WETH_ADDRESS = "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2"
WSTETH_ADDRESS = "0x7f39C581F595B53c5cb19bD0b3f8dA6c935E2Ca0"
STABLECOIN_RESERVES = {
    "USDC": {
        "address": "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48",
        "decimals": 6,
    },
    "USDT": {
        "address": "0xdAC17F958D2ee523a2206206994597C13D831ec7",
        "decimals": 6,
    },
    "DAI": {
        "address": "0x6B175474E89094C44Da98b954EedeAC495271d0F",
        "decimals": 18,
    },
}
# eMode category ids are uint8 and id 0 means "no eMode", so every possible
# category lies in 1..255 (Aave V3 Pool setEModeCategory(uint8, ...)).
MAX_EMODE_CATEGORY_ID = 255
# Multicall3 (github.com/mds1/multicall3), same address on every EVM chain.
# Verified on Ethereum mainnet at block 26,528,942: eth_getCode returns 3,808
# bytes and aggregate3 answered the 510-call eMode bitmap scan.
MULTICALL3_ADDRESS = "0xcA11bde05977b3631167028862bE2a173976CA11"
ERC20_TRANSFER_TOPIC = (
    "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4d"
    "f523b3ef"
)
ESTIMATED_BLOCKS_PER_DAY = 7_200

# Curve stETH/ETH pool
CURVE_STETH_POOL = "0xDC24316b9AE028F1497c275EB9192a3Ea0f67022"

# Public Ethereum JSON-RPC endpoints (free, no auth required)
DEFAULT_RPC_ENDPOINTS = [
    "https://ethereum-rpc.publicnode.com",  # PublicNode — free, no auth
    "https://1rpc.io/eth",                  # 1RPC — free, no auth
    "https://eth.drpc.org",                 # dRPC — free, no auth
    "https://cloudflare-eth.com",           # Cloudflare — free, no auth
]

# Function selectors (first 4 bytes of keccak256(signature))
SEL_GET_EMODE_CATEGORY_DATA = "6c6f6ae1"  # getEModeCategoryData(uint8) — V3.0/3.1, deprecated
SEL_GET_EMODE_CATEGORY_COLLATERAL_CONFIG = "b286f467"  # getEModeCategoryCollateralConfig(uint8) — V3.2+
SEL_GET_EMODE_CATEGORY_LABEL = "2083e183"  # getEModeCategoryLabel(uint8) — V3.2+
SEL_GET_EMODE_CATEGORY_COLLATERAL_BITMAP = "b0771dba"  # getEModeCategoryCollateralBitmap(uint8) — V3.2+
SEL_GET_EMODE_CATEGORY_BORROWABLE_BITMAP = "903a2c71"  # getEModeCategoryBorrowableBitmap(uint8) — V3.2+
SEL_MULTICALL3_AGGREGATE3 = "82ad56cb"  # aggregate3((address,bool,bytes)[])
SEL_GET_SOURCE_OF_ASSET = "92bf2be0"  # AaveOracle getSourceOfAsset(address)
SEL_GET_MAX_YEARLY_GROWTH_RATE_PERCENT = "caa4cdcf"  # CAPO adapter getMaxYearlyGrowthRatePercent()
SEL_GET_RESERVE_CONFIGURATION_DATA = "3e150141"  # getReserveConfigurationData(address)
SEL_GET_INTEREST_RATE_STRATEGY_ADDRESS = "6744362a"  # getInterestRateStrategyAddress(address)
SEL_GET_PRICE_ORACLE = "fca513a8"  # getPriceOracle()
SEL_OPTIMAL_USAGE_RATIO = "54c365c6"  # OPTIMAL_USAGE_RATIO()
SEL_OPTIMAL_USAGE_RATIO_BY_ASSET = "7191ef16"  # OPTIMAL_USAGE_RATIO(address)
SEL_GET_OPTIMAL_USAGE_RATIO = "aa33f063"  # getOptimalUsageRatio(address) — V3.1
SEL_GET_BASE_VARIABLE_BORROW_RATE = "34762ca5"  # getBaseVariableBorrowRate()
SEL_GET_BASE_VARIABLE_BORROW_RATE_BY_ASSET = "cca22ea1"  # getBaseVariableBorrowRate(address)
SEL_GET_VARIABLE_RATE_SLOPE1 = "0b3429a2"  # getVariableRateSlope1()
SEL_GET_VARIABLE_RATE_SLOPE1_BY_ASSET = "5b651bae"  # getVariableRateSlope1(address)
SEL_GET_VARIABLE_RATE_SLOPE2 = "f4202409"  # getVariableRateSlope2()
SEL_GET_VARIABLE_RATE_SLOPE2_BY_ASSET = "8f4b0d5d"  # getVariableRateSlope2(address)
SEL_STETH_PER_TOKEN = "035faf82"  # stEthPerToken()
SEL_CURVE_A = "f446c1d0"              # A()
SEL_CURVE_BALANCES = "4903b0d1"       # balances(uint256)
SEL_GET_RESERVE_DATA = "35ea6a75"     # getReserveData(address)
SEL_TOTAL_SUPPLY = "18160ddd"         # totalSupply()

STRICT_AAVE_REQUIRED_PARAMS = {
    "ltv",
    "liquidation_threshold",
    "liquidation_bonus",
    "base_rate",
    "slope1",
    "slope2",
    "optimal_utilization",
    "reserve_factor",
    "current_weth_utilization",
    "weth_total_supply",
    "weth_total_borrows",
    "steth_supply_apy",
    "aave_oracle_address",
}


@dataclass
class FetchedParam:
    """A single parameter with provenance."""
    name: str
    value: Any
    source: str
    fetched_at: str
    block_number: int | None = None


@dataclass
class FetchedData:
    """All fetched protocol data with timestamps."""
    # Aave V3 WETH pool
    ltv: float = 0.93
    liquidation_threshold: float = 0.95
    liquidation_bonus: float = 0.01
    # Rate-curve fallbacks share the cited defaults in config.params.WETHRateParams.
    base_rate: float = WETHRateParams.base_rate
    slope1: float = WETHRateParams.slope1
    slope2: float = WETHRateParams.slope2
    optimal_utilization: float = WETHRateParams.optimal_utilization
    reserve_factor: float = WETHRateParams.reserve_factor
    current_weth_utilization: float = 0.78
    weth_total_supply: float = 3_200_000.0
    weth_total_borrows: float = 2_496_000.0
    adv_weth: float = 2_000_000.0
    eth_collateral_fraction: float = 0.30

    # wstETH
    wsteth_steth_rate: float = 1.225
    staking_apy: float = 0.025
    staking_apy_metadata: dict[str, Any] = field(default_factory=dict)
    steth_supply_apy: float = 0.001
    # Aave wstETH CAPO oracle adapter: maximum yearly growth of the ratio
    capo_max_growth_annual: float = DEFAULT_CAPO_MAX_GROWTH_ANNUAL
    wsteth_capo_adapter: str = ""

    # Market
    steth_eth_price: float = 1.0
    eth_usd_price: float = 2500.0
    gas_price_gwei: float = DEFAULT_GAS_PRICE_GWEI
    aave_oracle_address: str = ""
    # eMode category used for wstETH-collateral / WETH-debt risk parameters
    emode_category: dict[str, Any] = field(default_factory=dict)

    # Curve pool
    curve_amp_factor: int = 50
    curve_pool_depth_eth: float = 100_000.0

    # ETH price history (daily closes, last 90 days)
    eth_price_history: list[float] = field(default_factory=list)
    steth_eth_price_history: list[float] = field(default_factory=list)
    weth_borrow_apy_history: list[float] = field(default_factory=list)
    weth_borrow_apy_timestamps: list[int] = field(default_factory=list)
    stablecoin_reserves: dict[str, dict[str, Any]] = field(default_factory=dict)

    # Metadata
    last_updated: str = ""
    data_source: str = "cache"
    params_log: list[dict] = field(default_factory=list)

    def log_param(self, name: str, value: Any, source: str,
                  block: int | None = None) -> None:
        """Log a fetched parameter with provenance."""
        entry = {
            "name": name,
            "value": value if not isinstance(value, (list, np.ndarray)) else f"[{len(value)} values]",
            "source": source,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }
        if block is not None:
            entry["block_number"] = block
        self.params_log.append(entry)


def _coingecko_api_key() -> str | None:
    """Read CoinGecko API key from environment, if provided."""
    return os.getenv("COINGECKO_API_KEY") or os.getenv("COINGECKO_DEMO_API_KEY")


def _etherscan_api_key() -> str | None:
    """Read Etherscan API key from environment, if provided."""
    return os.getenv("ETHERSCAN_API_KEY") or os.getenv("ETHERSCAN_KEY")


def _with_coingecko_api_key(url: str) -> str:
    """Attach CoinGecko demo API key query param when available."""
    if "api.coingecko.com" not in url:
        return url
    key = _coingecko_api_key()
    if not key:
        return url

    parsed = urllib.parse.urlparse(url)
    query = urllib.parse.parse_qs(parsed.query)
    if "x_cg_demo_api_key" not in query:
        query["x_cg_demo_api_key"] = [key]
    new_query = urllib.parse.urlencode(query, doseq=True)
    return urllib.parse.urlunparse(parsed._replace(query=new_query))


def _with_etherscan_api_key(url: str) -> str:
    """Attach Etherscan API key query param when available."""
    if "api.etherscan.io" not in url:
        return url
    key = _etherscan_api_key()
    if not key:
        return url

    parsed = urllib.parse.urlparse(url)
    query = urllib.parse.parse_qs(parsed.query)
    if "apikey" not in query:
        query["apikey"] = [key]
    new_query = urllib.parse.urlencode(query, doseq=True)
    return urllib.parse.urlunparse(parsed._replace(query=new_query))


def _redact_url(url: str) -> str:
    """Redact sensitive query values from URLs before logging."""
    parsed = urllib.parse.urlparse(url)
    query = urllib.parse.parse_qs(parsed.query)
    if "x_cg_demo_api_key" in query:
        query["x_cg_demo_api_key"] = ["***"]
    if "apikey" in query:
        query["apikey"] = ["***"]
    safe_query = urllib.parse.urlencode(query, doseq=True)
    return urllib.parse.urlunparse(parsed._replace(query=safe_query))


def _http_get_json(url: str, timeout: int = 15) -> dict | list | None:
    """Fetch JSON from URL using stdlib. Returns None on failure."""
    global _LAST_HTTP_ERROR_CODE
    _LAST_HTTP_ERROR_CODE = None
    url = _with_coingecko_api_key(url)
    url = _with_etherscan_api_key(url)
    retries = 2
    backoff = 1.0
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "aave-risk-dashboard/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            _LAST_HTTP_ERROR_CODE = e.code
            should_retry = e.code == 429 and attempt < retries
            if should_retry:
                time.sleep(backoff * (2 ** attempt))
                continue
            if e.code == 401 and "api.coingecko.com" in url and _coingecko_api_key() is None:
                print(
                    "  [WARN] CoinGecko returned 401. Set COINGECKO_API_KEY "
                    "or COINGECKO_DEMO_API_KEY to enable authenticated fetches."
                )
            print(f"  [WARN] HTTP fetch failed for {_redact_url(url)}: {e}")
            return None
        except (urllib.error.URLError, json.JSONDecodeError, OSError, TimeoutError) as e:
            _LAST_HTTP_ERROR_CODE = -1
            print(f"  [WARN] HTTP fetch failed for {_redact_url(url)}: {e}")
            return None
    return None


def _abi_encode_uint256(value: int) -> str:
    """Encode uint256 as 32-byte hex (without 0x)."""
    return f"{int(value):064x}"


def _abi_encode_address(address: str) -> str:
    """Encode address as 32-byte ABI word (without 0x)."""
    clean = address.lower().replace("0x", "")
    return clean.rjust(64, "0")


def _decode_abi_words(result_hex: str | None) -> list[int]:
    """Decode ABI-encoded uint256 words from an eth_call hex payload."""
    if not result_hex or not isinstance(result_hex, str) or not result_hex.startswith("0x"):
        return []
    payload = result_hex[2:]
    if len(payload) == 0 or len(payload) % 64 != 0:
        return []
    words = []
    for i in range(0, len(payload), 64):
        words.append(int(payload[i:i + 64], 16))
    return words


def _decode_first_word(result_hex: str | None) -> int | None:
    """Decode the first ABI uint256 word from an eth_call result."""
    words = _decode_abi_words(result_hex)
    if not words:
        return None
    return words[0]


def _decode_address_word(result_hex: str | None) -> str | None:
    """Decode an ABI address (right-most 20 bytes of first return word)."""
    value = _decode_first_word(result_hex)
    if value is None:
        return None
    return f"0x{value:040x}"


def _ray_to_float(raw_value: int | None) -> float | None:
    """Convert Aave RAY (1e27) fixed-point values to floats."""
    if raw_value is None:
        return None
    return raw_value / 1e27


def _positive_float(value: Any) -> float | None:
    """Parse positive numeric values, returning None for blanks/invalids."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if numeric <= 0.0:
        return None
    return numeric


def _timestamp_to_unix_seconds(value: Any) -> int | None:
    """Parse timestamps from external payloads into Unix seconds."""
    if value is None:
        return None
    if isinstance(value, (int, np.integer)):
        ts = int(value)
        # Some APIs return milliseconds.
        if ts > 10**12:
            ts //= 1000
        if ts > 0:
            return ts
        return None
    if isinstance(value, float):
        ts = int(value)
        if ts > 10**12:
            ts //= 1000
        if ts > 0:
            return ts
        return None
    if isinstance(value, str):
        # Numeric string.
        try:
            return _timestamp_to_unix_seconds(float(value))
        except ValueError:
            pass
        # ISO-8601 timestamp.
        iso = value.strip()
        if iso.endswith("Z"):
            iso = iso[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(iso)
        except ValueError:
            return None
        return int(parsed.timestamp())
    return None


def _unix_seconds_to_iso8601(value: int | None) -> str | None:
    """Convert Unix timestamp seconds to UTC ISO-8601 string."""
    if value is None:
        return None
    try:
        return datetime.fromtimestamp(int(value), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OSError):
        return None


def _nonnegative_float(value: Any) -> float | None:
    """Parse non-negative numeric values, returning None for invalid entries."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if numeric < 0.0:
        return None
    return numeric


def _normalize_staking_apy_method(method: str | None) -> str:
    """Normalize staking APY methodology selection."""
    normalized = str(method or STAKING_APY_METHOD_LATEST).strip().lower()
    if normalized not in STAKING_APY_METHOD_OPTIONS:
        valid = ", ".join(sorted(STAKING_APY_METHOD_OPTIONS))
        raise ValueError(f"Invalid staking_apy_method '{method}'. Expected one of: {valid}")
    return normalized


def _staking_apy_method_from_metadata(metadata: Any) -> str | None:
    """Return normalized staking APY method from metadata dict if present."""
    if not isinstance(metadata, dict):
        return None
    method = metadata.get("method")
    if not isinstance(method, str):
        return None
    method = method.strip().lower()
    if method in STAKING_APY_METHOD_OPTIONS:
        return method
    return None


def _has_logged_param(data: FetchedData, name: str) -> bool:
    """Return True if a parameter was logged in the current fetch run."""
    return any(
        isinstance(entry, dict) and entry.get("name") == name
        for entry in data.params_log
    )


def _is_live_aave_source(source: str) -> bool:
    """Return True when source provenance is on-chain Aave/wstETH or subgraph."""
    lower = source.lower()
    return (
        "aave" in lower
        or "on-chain" in lower
        or "onchain" in lower
        or "subgraph" in lower
        or "wsteth contract" in lower
    )


def _validate_strict_aave_sources(data: FetchedData) -> tuple[bool, list[str]]:
    """
    Validate strict Aave sourcing for critical fields.

    In strict mode, every critical Aave field must be fetched in the current run
    and sourced from Aave/wstETH on-chain calls or subgraph inputs.
    """
    latest_source_by_name: dict[str, str] = {}
    for entry in data.params_log:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        source = entry.get("source")
        if isinstance(name, str) and isinstance(source, str):
            latest_source_by_name[name] = source

    errors = []
    for name in sorted(STRICT_AAVE_REQUIRED_PARAMS):
        source = latest_source_by_name.get(name)
        if source is None:
            errors.append(f"{name}: missing live value")
            continue
        if not _is_live_aave_source(source):
            errors.append(f"{name}: invalid source '{source}'")

    return (len(errors) == 0, errors)


def _fetch_eth_usd_spot_from_coingecko(data: FetchedData) -> bool:
    """Fetch ETH/USD spot from CoinGecko simple price endpoint."""
    url = "https://api.coingecko.com/api/v3/simple/price?ids=ethereum&vs_currencies=usd"
    result = _http_get_json(url, timeout=20)
    if not isinstance(result, dict):
        return False

    eth_entry = result.get("ethereum")
    if not isinstance(eth_entry, dict):
        return False

    price = _positive_float(eth_entry.get("usd"))
    if price is None:
        return False

    data.eth_usd_price = float(price)
    data.log_param(
        "eth_usd_price",
        round(data.eth_usd_price, 2),
        "CoinGecko ETH/USD simple price",
    )
    return True
def _get_rpc_url() -> str | None:
    """Read optional user-provided Ethereum RPC URL from environment."""
    return os.getenv("ETH_RPC_URL") or None


def _rpc_endpoints() -> list[str]:
    """Return RPC endpoint preference order."""
    endpoints = []
    user_rpc = _get_rpc_url()
    if user_rpc:
        endpoints.append(user_rpc)
    endpoints.extend(DEFAULT_RPC_ENDPOINTS)
    return endpoints


def _rpc_json_request(endpoint: str, payload: dict,
                      timeout: int = 10) -> dict | None:
    """Send a JSON-RPC POST request. Returns parsed JSON on success, else None."""
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "aave-risk-dashboard/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError,
            http.client.HTTPException, OSError, TimeoutError):
        # http.client.HTTPException covers truncated bodies (IncompleteRead).
        return None


def _rpc_eth_call(to_address: str, call_data: str,
                  timeout: int = 10) -> str | None:
    """
    Execute eth_call via public JSON-RPC endpoints.

    Tries ETH_RPC_URL first (if set), then DEFAULT_RPC_ENDPOINTS in order.
    Returns raw hex payload on success, else None.
    """
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "eth_call",
        "params": [{"to": to_address, "data": call_data}, "latest"],
    }
    for endpoint in _rpc_endpoints():
        result = _rpc_json_request(endpoint, payload, timeout=timeout)
        if result and isinstance(result.get("result"), str):
            value = result["result"]
            if value.startswith("0x") and len(value) > 2:
                return value
    return None


def _rpc_gas_price(timeout: int = 10) -> str | None:
    """
    Execute eth_gasPrice via public JSON-RPC endpoints.

    Returns raw hex gas price on success, else None.
    """
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "eth_gasPrice",
        "params": [],
    }
    for endpoint in _rpc_endpoints():
        result = _rpc_json_request(endpoint, payload, timeout=timeout)
        if result and isinstance(result.get("result"), str):
            value = result["result"]
            if value.startswith("0x"):
                return value
    return None


def _rpc_block_number(timeout: int = 10) -> int | None:
    """Fetch latest Ethereum block number from RPC endpoints."""
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "eth_blockNumber",
        "params": [],
    }
    for endpoint in _rpc_endpoints():
        result = _rpc_json_request(endpoint, payload, timeout=timeout)
        if result and isinstance(result.get("result"), str):
            raw = result["result"]
            if isinstance(raw, str) and raw.startswith("0x"):
                try:
                    return int(raw, 16)
                except ValueError:
                    continue
    return None


def _rpc_get_logs(
    address: str,
    from_block: int,
    to_block: int,
    *,
    topics: list[str] | None = None,
    timeout: int = 20,
) -> list[dict] | None:
    """Fetch Ethereum logs over a block range via eth_getLogs."""
    params: dict[str, Any] = {
        "address": address,
        "fromBlock": hex(max(int(from_block), 0)),
        "toBlock": hex(max(int(to_block), 0)),
    }
    if topics:
        params["topics"] = topics

    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "eth_getLogs",
        "params": [params],
    }
    for endpoint in _rpc_endpoints():
        result = _rpc_json_request(endpoint, payload, timeout=timeout)
        logs = result.get("result") if isinstance(result, dict) else None
        if isinstance(logs, list):
            return logs
    return None


def _etherscan_eth_call_direct(to_address: str, call_data: str,
                               timeout: int = 15) -> str | None:
    """
    Execute eth_call via Etherscan proxy API.

    Returns raw hex payload on success, else None.
    """
    query = urllib.parse.urlencode(
        {
            "module": "proxy",
            "action": "eth_call",
            "to": to_address,
            "data": call_data,
            "tag": "latest",
        }
    )
    url = f"https://api.etherscan.io/api?{query}"
    result = _http_get_json(url, timeout=timeout)
    if not isinstance(result, dict):
        return None
    payload = result.get("result")
    if isinstance(payload, str) and payload.startswith("0x"):
        return payload
    return None


def _eth_call(to_address: str, call_data: str,
              timeout: int = 15) -> str | None:
    """
    Execute eth_call with public RPC as primary, Etherscan as fallback.

    1. Try public JSON-RPC endpoints (free, no auth)
    2. Fall back to Etherscan proxy API
    """
    result = _rpc_eth_call(to_address, call_data, timeout=timeout)
    if result is not None:
        return result
    return _etherscan_eth_call_direct(to_address, call_data, timeout=timeout)


def _valid_bps(value: int, lo: int = 0, hi: int = 10000) -> bool:
    return lo <= value <= hi


def _decode_emode_category_bps(result_hex: str | None) -> tuple[int, int, int] | None:
    """
    Decode (ltv, liquidation_threshold, liquidation_bonus) from eMode call result.

    Supports both layouts seen across tooling/providers:
    - Static tuple head starts at word 0
    - ABI dynamic top-level tuple where word 0 is an offset (typically 0x20)
      and tuple head starts at that offset.
    """
    words = _decode_abi_words(result_hex)
    if len(words) < 3:
        return None

    candidate_starts: list[int] = []
    first_word = words[0]
    if first_word % 32 == 0:
        offset_start = first_word // 32
        if offset_start + 2 < len(words):
            candidate_starts.append(offset_start)
    candidate_starts.append(0)

    for start in candidate_starts:
        ltv_bps = words[start]
        lt_bps = words[start + 1]
        bonus_bps = words[start + 2]
        if (
            _valid_bps(ltv_bps, 1, 10000)
            and _valid_bps(lt_bps, 1, 10000)
            and _valid_bps(bonus_bps, 10000, 13000)
        ):
            return int(ltv_bps), int(lt_bps), int(bonus_bps)
    return None


MULTICALL_BATCH_SIZE = 128


def _eth_call_many(calls: list[tuple[str, str]]) -> list[str | None]:
    """
    Execute many read-only calls through Multicall3 aggregate3.

    Calls go out in batches of MULTICALL_BATCH_SIZE so each request and
    response stays small. Every sub-call is sent with allowFailure=true, so a
    reverting call yields None in its slot instead of failing the batch.
    """
    results: list[str | None] = []
    for start in range(0, len(calls), MULTICALL_BATCH_SIZE):
        results.extend(_eth_call_batch(calls[start:start + MULTICALL_BATCH_SIZE]))
    return results


def _eth_call_batch(calls: list[tuple[str, str]]) -> list[str | None]:
    """
    One Multicall3 aggregate3 eth_call for a batch of calls.

    The batch goes to the JSON-RPC endpoints only (its calldata is too large
    for the Etherscan GET proxy). If the multicall cannot be executed or
    decoded, each call is sent separately via _eth_call, which keeps the
    Etherscan fallback.
    """
    if not calls:
        return []
    encoded = abi_encode(
        ["(address,bool,bytes)[]"],
        [[(to, True, bytes.fromhex(call_data[2:])) for to, call_data in calls]],
    )
    multicall_data = "0x" + SEL_MULTICALL3_AGGREGATE3 + encoded.hex()
    # Two passes over the endpoint list: public endpoints intermittently
    # truncate large response bodies.
    for _attempt in range(2):
        raw = _rpc_eth_call(MULTICALL3_ADDRESS, multicall_data, timeout=30)
        if not raw:
            continue
        try:
            decoded = abi_decode(["(bool,bytes)[]"], bytes.fromhex(raw[2:]))[0]
        except (DecodingError, ValueError):
            continue
        if len(decoded) == len(calls):
            return [
                "0x" + bytes(ret).hex() if success and ret else None
                for success, ret in decoded
            ]
    print(
        "  [WARN] Multicall3 aggregate3 failed; sending "
        f"{len(calls)} eth_calls individually"
    )
    return [_eth_call(to, call_data) for to, call_data in calls]


def _decode_reserve_configuration(config: int) -> dict[str, int]:
    """Decode the Aave V3 ReserveConfiguration bitmap (ReserveConfiguration.sol)."""
    return {
        "ltv_bps": config & 0xFFFF,
        "liquidation_threshold_bps": (config >> 16) & 0xFFFF,
        "liquidation_bonus_bps": (config >> 32) & 0xFFFF,
        # Aave V3.0/3.1 only: the asset's eMode category (bits 168-175).
        # From V3.2 on, membership lives in per-category bitmaps instead.
        "emode_category_legacy": (config >> 168) & 0xFF,
    }


def _fetch_reserve_config_and_id(asset_address: str) -> tuple[int, int] | None:
    """
    Read (configuration bitmap, reserve id) from Pool.getReserveData(asset).

    Word 0 is the configuration bitmap and word 7 the reserve id in both the
    V3.0/3.1 ReserveData and the V3.2+ ReserveDataLegacy layouts.
    """
    raw = _eth_call(
        AAVE_V3_POOL,
        "0x" + SEL_GET_RESERVE_DATA + _abi_encode_address(asset_address),
    )
    words = _decode_abi_words(raw)
    if len(words) < 8 or words[0] == 0:
        return None
    return words[0], words[7]


def _valid_emode_bps(ltv_bps: int, lt_bps: int, bonus_bps: int) -> bool:
    """Sanity bounds for eMode / reserve risk parameters in basis points."""
    return (
        _valid_bps(ltv_bps, 1, 10000)
        and _valid_bps(lt_bps, 1, 10000)
        and _valid_bps(bonus_bps, 10000, 13000)
    )


def _emode_category_arg(category_id: int) -> str:
    return _abi_encode_uint256(category_id)


def _read_wsteth_weth_emode_categories_v32(
    wsteth_id: int,
    weth_id: int,
) -> list[dict[str, Any]] | None:
    """
    Aave V3.2+: every eMode category with wstETH collateral and WETH borrowable.

    Scans ids 1..255 with getEModeCategoryCollateralBitmap and
    getEModeCategoryBorrowableBitmap (bit i = reserve id i), then reads
    getEModeCategoryCollateralConfig and getEModeCategoryLabel for each
    eligible category. Returns None if any membership read failed, because
    an unread category could be the one the position uses.
    """
    category_ids = list(range(1, MAX_EMODE_CATEGORY_ID + 1))
    bitmap_calls: list[tuple[str, str]] = []
    for category_id in category_ids:
        arg = _emode_category_arg(category_id)
        bitmap_calls.append(
            (AAVE_V3_POOL, "0x" + SEL_GET_EMODE_CATEGORY_COLLATERAL_BITMAP + arg)
        )
        bitmap_calls.append(
            (AAVE_V3_POOL, "0x" + SEL_GET_EMODE_CATEGORY_BORROWABLE_BITMAP + arg)
        )
    bitmap_results = _eth_call_many(bitmap_calls)

    eligible_ids: list[int] = []
    for index, category_id in enumerate(category_ids):
        collateral_bitmap = _decode_first_word(bitmap_results[2 * index])
        borrowable_bitmap = _decode_first_word(bitmap_results[2 * index + 1])
        if collateral_bitmap is None or borrowable_bitmap is None:
            return None
        if (collateral_bitmap >> wsteth_id) & 1 and (borrowable_bitmap >> weth_id) & 1:
            eligible_ids.append(category_id)
    if not eligible_ids:
        return []

    detail_calls: list[tuple[str, str]] = []
    for category_id in eligible_ids:
        arg = _emode_category_arg(category_id)
        detail_calls.append(
            (AAVE_V3_POOL, "0x" + SEL_GET_EMODE_CATEGORY_COLLATERAL_CONFIG + arg)
        )
        detail_calls.append((AAVE_V3_POOL, "0x" + SEL_GET_EMODE_CATEGORY_LABEL + arg))
    detail_results = _eth_call_many(detail_calls)

    categories: list[dict[str, Any]] = []
    for index, category_id in enumerate(eligible_ids):
        config_words = _decode_abi_words(detail_results[2 * index])
        if len(config_words) < 3:
            return None
        ltv_bps, lt_bps, bonus_bps = (int(v) for v in config_words[:3])
        if not _valid_emode_bps(ltv_bps, lt_bps, bonus_bps):
            return None
        label = ""
        label_raw = detail_results[2 * index + 1]
        if label_raw:
            try:
                label = str(abi_decode(["string"], bytes.fromhex(label_raw[2:]))[0])
            except (DecodingError, ValueError):
                label = ""
        categories.append(
            {
                "id": category_id,
                "label": label,
                "ltv_bps": ltv_bps,
                "liquidation_threshold_bps": lt_bps,
                "liquidation_bonus_bps": bonus_bps,
                "source": (
                    f"Aave V3 Pool getEModeCategoryCollateralConfig({category_id})"
                ),
            }
        )
    return categories


def _read_wsteth_weth_emode_categories_legacy(
    wsteth_config: int,
    weth_config: int,
) -> list[dict[str, Any]] | None:
    """
    Aave V3.0/3.1: an asset belongs to the eMode category stored in bits
    168-175 of its own configuration, and a category's parameters come from
    getEModeCategoryData(uint8). wstETH collateral and WETH debt share an
    eMode only if both reserves carry the same non-zero category.
    """
    wsteth_category = _decode_reserve_configuration(wsteth_config)["emode_category_legacy"]
    weth_category = _decode_reserve_configuration(weth_config)["emode_category_legacy"]
    if wsteth_category == 0 or wsteth_category != weth_category:
        return []
    raw = _eth_call(
        AAVE_V3_POOL,
        "0x" + SEL_GET_EMODE_CATEGORY_DATA + _emode_category_arg(wsteth_category),
    )
    decoded = _decode_emode_category_bps(raw)
    if decoded is None:
        return None
    ltv_bps, lt_bps, bonus_bps = decoded
    return [
        {
            "id": int(wsteth_category),
            "label": "",
            "ltv_bps": ltv_bps,
            "liquidation_threshold_bps": lt_bps,
            "liquidation_bonus_bps": bonus_bps,
            "source": f"Aave V3 Pool getEModeCategoryData({wsteth_category})",
        }
    ]


def _resolve_wsteth_weth_emode() -> dict[str, Any] | None:
    """
    Resolve the risk parameters of a wstETH-collateral / WETH-debt loop.

    Returns a dict describing the eMode category the loop uses (id 0 =
    reserve-level wstETH parameters when no category admits the pair), or
    None when membership could not be read on-chain. A position can enter
    any eligible category; the one with the highest liquidation threshold
    (then LTV, then lowest id) is chosen, which is what a leveraged loop
    selects. All eligible ids are reported so the choice is auditable.
    """
    wsteth_reserve = _fetch_reserve_config_and_id(WSTETH_ADDRESS)
    weth_reserve = _fetch_reserve_config_and_id(WETH_ADDRESS)
    if wsteth_reserve is None or weth_reserve is None:
        return None
    wsteth_config, wsteth_id = wsteth_reserve
    weth_config, weth_id = weth_reserve

    # The V3.2+ bitmap getters revert on V3.0/3.1 pools.
    probe = _eth_call(
        AAVE_V3_POOL,
        "0x" + SEL_GET_EMODE_CATEGORY_COLLATERAL_BITMAP + _emode_category_arg(1),
    )
    if _decode_first_word(probe) is not None:
        membership_source = (
            "Aave V3 Pool getEModeCategoryCollateralBitmap/"
            f"getEModeCategoryBorrowableBitmap(1..{MAX_EMODE_CATEGORY_ID}) "
            f"(wstETH reserve id {wsteth_id} collateral, WETH reserve id "
            f"{weth_id} borrowable)"
        )
        eligible = _read_wsteth_weth_emode_categories_v32(wsteth_id, weth_id)
    else:
        membership_source = (
            "Aave V3 Pool getReserveData(wstETH/WETH) configuration bits "
            "168-175 (V3.0/3.1 eMode membership)"
        )
        eligible = _read_wsteth_weth_emode_categories_legacy(wsteth_config, weth_config)
    if eligible is None:
        return None

    if eligible:
        chosen = max(
            eligible,
            key=lambda c: (
                c["liquidation_threshold_bps"],
                c["ltv_bps"],
                -c["id"],
            ),
        )
        resolved = dict(chosen)
    else:
        reserve = _decode_reserve_configuration(wsteth_config)
        if not _valid_emode_bps(
            reserve["ltv_bps"],
            reserve["liquidation_threshold_bps"],
            reserve["liquidation_bonus_bps"],
        ):
            return None
        resolved = {
            "id": 0,
            "label": "no eMode (reserve-level wstETH parameters)",
            "ltv_bps": reserve["ltv_bps"],
            "liquidation_threshold_bps": reserve["liquidation_threshold_bps"],
            "liquidation_bonus_bps": reserve["liquidation_bonus_bps"],
            "source": "Aave V3 Pool getReserveData(wstETH) configuration (eMode 0)",
        }
    resolved["eligible_ids"] = [int(c["id"]) for c in eligible]
    resolved["eligible_categories"] = [
        {
            "id": int(c["id"]),
            "label": c["label"],
            "ltv": round(c["ltv_bps"] / 10_000.0, 4),
            "liquidation_threshold": round(c["liquidation_threshold_bps"] / 10_000.0, 4),
            "liquidation_bonus": round((c["liquidation_bonus_bps"] - 10_000) / 10_000.0, 6),
        }
        for c in eligible
    ]
    resolved["membership_source"] = membership_source
    return resolved


def _fetch_aave_onchain_pool_params(data: FetchedData) -> bool:
    """
    Fetch live Aave V3 pool parameters from on-chain contracts via Etherscan.

    Covers:
    - LTV / liquidation threshold / liquidation bonus of the eMode category a
      wstETH-collateral / WETH-debt loop uses (wstETH reserve-level values
      when no category admits the pair)
    - WETH reserve factor
    - WETH interest rate strategy parameters (base, slopes, kink)
    - Oracle contract address

    If eMode membership cannot be read, LTV / LT / bonus are left unlogged so
    strict mode fails instead of using another reserve's parameters.
    """
    fetched_any = False

    emode = _resolve_wsteth_weth_emode()
    if emode is None:
        print(
            "  [WARN] Could not read Aave eMode membership for wstETH/WETH; "
            "LTV / liquidation threshold / bonus not refreshed"
        )
    else:
        data.ltv = round(emode["ltv_bps"] / 10_000.0, 4)
        data.liquidation_threshold = round(
            emode["liquidation_threshold_bps"] / 10_000.0, 4
        )
        data.liquidation_bonus = round(
            (emode["liquidation_bonus_bps"] - 10_000) / 10_000.0, 6
        )
        for name in ("ltv", "liquidation_threshold", "liquidation_bonus"):
            data.log_param(name, getattr(data, name), emode["source"])
        data.log_param(
            "emode_category_id",
            emode["id"],
            (
                f"{emode['membership_source']}; eligible ids "
                f"{emode['eligible_ids']}"
            ),
        )
        data.emode_category = {
            "id": int(emode["id"]),
            "label": emode["label"],
            "ltv": data.ltv,
            "liquidation_threshold": data.liquidation_threshold,
            "liquidation_bonus": data.liquidation_bonus,
            "source": emode["source"],
            "membership_source": emode["membership_source"],
            "eligible_categories": emode["eligible_categories"],
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }
        if emode["id"] == 0:
            print(
                "  [WARN] No Aave eMode category lists wstETH as collateral and "
                "WETH as borrowable; using reserve-level wstETH parameters"
            )
        else:
            distinct = {
                (c["ltv"], c["liquidation_threshold"], c["liquidation_bonus"])
                for c in emode["eligible_categories"]
            }
            if len(distinct) > 1:
                print(
                    "  [WARN] eMode categories "
                    f"{emode['eligible_ids']} admit wstETH/WETH with different "
                    f"parameters; using category {emode['id']} (highest "
                    "liquidation threshold)"
                )
        fetched_any = True

    # Global price oracle address from addresses provider.
    oracle_raw = _eth_call(
        AAVE_V3_ADDRESSES_PROVIDER,
        "0x" + SEL_GET_PRICE_ORACLE,
    )
    oracle_addr = _decode_address_word(oracle_raw)
    if oracle_addr:
        data.aave_oracle_address = oracle_addr
        data.log_param(
            "aave_oracle_address",
            oracle_addr,
            "Aave V3 PoolAddressesProvider getPriceOracle()",
        )
        fetched_any = True

    # WETH reserve configuration (includes reserve factor).
    reserve_cfg_call = (
        "0x"
        + SEL_GET_RESERVE_CONFIGURATION_DATA
        + _abi_encode_address(WETH_ADDRESS)
    )
    reserve_cfg_raw = _eth_call(AAVE_V3_POOL_DATA_PROVIDER, reserve_cfg_call)
    reserve_words = _decode_abi_words(reserve_cfg_raw)
    if len(reserve_words) >= 5:
        # Layout: decimals, ltv, lt, bonus, reserveFactor, ... The WETH
        # reserve's own LTV / LT / bonus are not used: WETH is the debt asset,
        # and collateral risk comes from the wstETH eMode resolution above.
        reserve_factor_bps = reserve_words[4]
        if _valid_bps(reserve_factor_bps, 0, 10000):
            data.reserve_factor = round(reserve_factor_bps / 10_000.0, 6)
            data.log_param(
                "reserve_factor",
                data.reserve_factor,
                "Aave V3 PoolDataProvider getReserveConfigurationData(WETH)",
            )
            fetched_any = True

    # Get strategy contract for WETH.
    strategy_addr_call = (
        "0x"
        + SEL_GET_INTEREST_RATE_STRATEGY_ADDRESS
        + _abi_encode_address(WETH_ADDRESS)
    )
    strategy_addr_raw = _eth_call(AAVE_V3_POOL_DATA_PROVIDER, strategy_addr_call)
    strategy_addr = _decode_address_word(strategy_addr_raw)
    if strategy_addr:
        data.log_param(
            "weth_interest_rate_strategy",
            strategy_addr,
            "Aave V3 PoolDataProvider getInterestRateStrategyAddress(WETH)",
        )

        def _read_strategy_rate(selector_with_asset: str,
                                selector_no_arg: str) -> float | None:
            raw = _eth_call(
                strategy_addr,
                "0x" + selector_with_asset + _abi_encode_address(WETH_ADDRESS),
            )
            value = _decode_first_word(raw)
            if value is None:
                raw = _eth_call(strategy_addr, "0x" + selector_no_arg)
                value = _decode_first_word(raw)
            return _ray_to_float(value)

        base_rate = _read_strategy_rate(
            SEL_GET_BASE_VARIABLE_BORROW_RATE_BY_ASSET,
            SEL_GET_BASE_VARIABLE_BORROW_RATE,
        )
        slope1 = _read_strategy_rate(
            SEL_GET_VARIABLE_RATE_SLOPE1_BY_ASSET,
            SEL_GET_VARIABLE_RATE_SLOPE1,
        )
        slope2 = _read_strategy_rate(
            SEL_GET_VARIABLE_RATE_SLOPE2_BY_ASSET,
            SEL_GET_VARIABLE_RATE_SLOPE2,
        )

        optimal_raw = _eth_call(
            strategy_addr,
            "0x" + SEL_OPTIMAL_USAGE_RATIO_BY_ASSET + _abi_encode_address(WETH_ADDRESS),
        )
        optimal_u = _ray_to_float(_decode_first_word(optimal_raw))
        if optimal_u is None:
            optimal_raw = _eth_call(strategy_addr, "0x" + SEL_OPTIMAL_USAGE_RATIO)
            optimal_u = _ray_to_float(_decode_first_word(optimal_raw))
        if optimal_u is None:
            # V3.1 DefaultReserveInterestRateStrategyV2 uses getOptimalUsageRatio(address)
            optimal_raw = _eth_call(
                strategy_addr,
                "0x" + SEL_GET_OPTIMAL_USAGE_RATIO + _abi_encode_address(WETH_ADDRESS),
            )
            optimal_u = _ray_to_float(_decode_first_word(optimal_raw))

        if base_rate is not None:
            data.base_rate = float(base_rate)
            data.log_param(
                "base_rate",
                round(data.base_rate, 6),
                "Aave V3 strategy getBaseVariableBorrowRate(WETH)",
            )
            fetched_any = True
        if slope1 is not None:
            data.slope1 = float(slope1)
            data.log_param(
                "slope1",
                round(data.slope1, 6),
                "Aave V3 strategy getVariableRateSlope1(WETH)",
            )
            fetched_any = True
        if slope2 is not None:
            data.slope2 = float(slope2)
            data.log_param(
                "slope2",
                round(data.slope2, 6),
                "Aave V3 strategy getVariableRateSlope2(WETH)",
            )
            fetched_any = True
        if optimal_u is not None and 0.0 < optimal_u < 1.0:
            data.optimal_utilization = float(optimal_u)
            data.log_param(
                "optimal_utilization",
                round(data.optimal_utilization, 6),
                "Aave V3 strategy optimal usage ratio on-chain (WETH)",
            )
            fetched_any = True

    return fetched_any


def _fetch_weth_reserve_data_onchain(data: FetchedData) -> bool:
    """
    Fetch WETH supply/borrows from Aave V3 Pool getReserveData(WETH) on-chain.

    getReserveData returns ReserveDataLegacy struct (ABI-encoded as a tuple of
    15 static fields, each padded to 32 bytes):
      [0] configuration, [1] liquidityIndex, [2] currentLiquidityRate,
      [3] variableBorrowIndex, [4] currentVariableBorrowRate,
      [5] currentStableBorrowRate, [6] lastUpdateTimestamp, [7] id,
      [8] aTokenAddress, [9] stableDebtTokenAddress,
      [10] variableDebtTokenAddress, [11] interestRateStrategyAddress,
      [12] accruedToTreasury, [13] unbacked, [14] isolationModeTotalDebt

    We extract aToken (word 8) and variableDebtToken (word 10), then call
    totalSupply() on each to get actual WETH supply and borrows in wei.
    """
    reserve_call = "0x" + SEL_GET_RESERVE_DATA + _abi_encode_address(WETH_ADDRESS)
    reserve_raw = _eth_call(AAVE_V3_POOL, reserve_call)
    words = _decode_abi_words(reserve_raw)
    if len(words) < 11:
        return False

    atoken_addr = f"0x{words[8]:040x}"
    debt_token_addr = f"0x{words[10]:040x}"

    # Sanity: addresses should be non-zero
    if words[8] == 0 or words[10] == 0:
        return False

    supply_call = "0x" + SEL_TOTAL_SUPPLY
    supply_raw = _eth_call(atoken_addr, supply_call)
    supply_wei = _decode_first_word(supply_raw)

    borrow_call = "0x" + SEL_TOTAL_SUPPLY
    borrow_raw = _eth_call(debt_token_addr, borrow_call)
    borrow_wei = _decode_first_word(borrow_raw)

    if supply_wei is None or borrow_wei is None or supply_wei == 0:
        return False

    supply_eth = supply_wei / 1e18
    borrow_eth = borrow_wei / 1e18
    utilization = borrow_eth / supply_eth

    data.weth_total_supply = round(supply_eth, 2)
    data.weth_total_borrows = round(borrow_eth, 2)
    data.current_weth_utilization = round(min(max(utilization, 0.0), 1.0), 4)
    data.log_param(
        "weth_total_supply", data.weth_total_supply,
        "Aave V3 Pool getReserveData(WETH) → aToken.totalSupply()",
    )
    data.log_param(
        "weth_total_borrows", data.weth_total_borrows,
        "Aave V3 Pool getReserveData(WETH) → variableDebtToken.totalSupply()",
    )
    data.log_param(
        "current_weth_utilization", data.current_weth_utilization,
        "On-chain WETH borrows / supply",
    )
    return True


def _fetch_asset_rate_strategy(
    asset_address: str,
    symbol: str,
) -> tuple[dict[str, float], str | None]:
    """Fetch Aave variable-rate strategy parameters for one reserve."""
    strategy_addr_call = (
        "0x"
        + SEL_GET_INTEREST_RATE_STRATEGY_ADDRESS
        + _abi_encode_address(asset_address)
    )
    strategy_addr_raw = _eth_call(AAVE_V3_POOL_DATA_PROVIDER, strategy_addr_call)
    strategy_addr = _decode_address_word(strategy_addr_raw)
    if not strategy_addr:
        return {}, None

    def _read_strategy_rate(selector_with_asset: str,
                            selector_no_arg: str) -> float | None:
        raw = _eth_call(
            strategy_addr,
            "0x" + selector_with_asset + _abi_encode_address(asset_address),
        )
        value = _decode_first_word(raw)
        if value is None:
            raw = _eth_call(strategy_addr, "0x" + selector_no_arg)
            value = _decode_first_word(raw)
        return _ray_to_float(value)

    params = {
        "base_rate": _read_strategy_rate(
            SEL_GET_BASE_VARIABLE_BORROW_RATE_BY_ASSET,
            SEL_GET_BASE_VARIABLE_BORROW_RATE,
        ),
        "slope1": _read_strategy_rate(
            SEL_GET_VARIABLE_RATE_SLOPE1_BY_ASSET,
            SEL_GET_VARIABLE_RATE_SLOPE1,
        ),
        "slope2": _read_strategy_rate(
            SEL_GET_VARIABLE_RATE_SLOPE2_BY_ASSET,
            SEL_GET_VARIABLE_RATE_SLOPE2,
        ),
    }

    optimal_raw = _eth_call(
        strategy_addr,
        "0x" + SEL_OPTIMAL_USAGE_RATIO_BY_ASSET + _abi_encode_address(asset_address),
    )
    optimal_u = _ray_to_float(_decode_first_word(optimal_raw))
    if optimal_u is None:
        optimal_raw = _eth_call(strategy_addr, "0x" + SEL_OPTIMAL_USAGE_RATIO)
        optimal_u = _ray_to_float(_decode_first_word(optimal_raw))
    if optimal_u is None:
        optimal_raw = _eth_call(
            strategy_addr,
            "0x" + SEL_GET_OPTIMAL_USAGE_RATIO + _abi_encode_address(asset_address),
        )
        optimal_u = _ray_to_float(_decode_first_word(optimal_raw))
    params["optimal_utilization"] = optimal_u

    finite_params = {
        key: float(value)
        for key, value in params.items()
        if value is not None and np.isfinite(float(value))
    }
    if "optimal_utilization" in finite_params:
        if not 0.0 < finite_params["optimal_utilization"] < 1.0:
            finite_params.pop("optimal_utilization")
    return finite_params, strategy_addr


def _fetch_stablecoin_reserve_onchain(
    data: FetchedData,
    symbol: str,
    asset_address: str,
    decimals: int,
) -> bool:
    """
    Fetch an Aave stablecoin reserve snapshot and its variable-rate strategy.

    The dashboard uses this for stablecoin debt paths instead of requiring a
    manually supplied constant borrow APY.
    """
    reserve_call = "0x" + SEL_GET_RESERVE_DATA + _abi_encode_address(asset_address)
    reserve_raw = _eth_call(AAVE_V3_POOL, reserve_call)
    reserve_words = _decode_abi_words(reserve_raw)
    if len(reserve_words) < 11:
        return False

    current_variable_borrow_rate = _ray_to_float(reserve_words[4])
    atoken_addr = f"0x{reserve_words[8]:040x}"
    debt_token_addr = f"0x{reserve_words[10]:040x}"
    if (
        current_variable_borrow_rate is None
        or reserve_words[8] == 0
        or reserve_words[10] == 0
    ):
        return False

    supply_raw = _eth_call(atoken_addr, "0x" + SEL_TOTAL_SUPPLY)
    borrow_raw = _eth_call(debt_token_addr, "0x" + SEL_TOTAL_SUPPLY)
    supply_units = _decode_first_word(supply_raw)
    borrow_units = _decode_first_word(borrow_raw)
    if supply_units is None or borrow_units is None or supply_units <= 0:
        return False

    scale = 10 ** int(decimals)
    supply = supply_units / scale
    borrows = borrow_units / scale
    utilization = borrows / supply

    reserve_cfg_call = (
        "0x"
        + SEL_GET_RESERVE_CONFIGURATION_DATA
        + _abi_encode_address(asset_address)
    )
    reserve_cfg_raw = _eth_call(AAVE_V3_POOL_DATA_PROVIDER, reserve_cfg_call)
    reserve_cfg_words = _decode_abi_words(reserve_cfg_raw)
    reserve_factor = None
    if len(reserve_cfg_words) >= 5:
        reserve_factor_bps = reserve_cfg_words[4]
        if _valid_bps(reserve_factor_bps, 0, 10000):
            reserve_factor = reserve_factor_bps / 10_000.0

    strategy_params, strategy_addr = _fetch_asset_rate_strategy(asset_address, symbol)
    required = {"base_rate", "slope1", "slope2", "optimal_utilization"}
    if not required.issubset(strategy_params) or reserve_factor is None:
        return False

    symbol_lower = symbol.lower()
    source = f"Aave V3 on-chain {symbol} reserve + variable rate strategy"
    data.stablecoin_reserves[symbol] = {
        "symbol": symbol,
        "address": asset_address,
        "decimals": int(decimals),
        "current_utilization": round(float(np.clip(utilization, 0.0, 1.0)), 6),
        "current_variable_borrow_rate": float(current_variable_borrow_rate),
        "total_supply": round(float(supply), 6),
        "total_borrows": round(float(borrows), 6),
        "base_rate": float(strategy_params["base_rate"]),
        "slope1": float(strategy_params["slope1"]),
        "slope2": float(strategy_params["slope2"]),
        "optimal_utilization": float(strategy_params["optimal_utilization"]),
        "reserve_factor": float(reserve_factor),
        "interest_rate_strategy": strategy_addr,
        "source": source,
    }

    data.log_param(
        f"{symbol_lower}_current_utilization",
        data.stablecoin_reserves[symbol]["current_utilization"],
        source,
    )
    data.log_param(
        f"{symbol_lower}_current_variable_borrow_rate",
        round(float(current_variable_borrow_rate), 6),
        source,
    )
    data.log_param(
        f"{symbol_lower}_total_supply",
        data.stablecoin_reserves[symbol]["total_supply"],
        f"Aave V3 Pool getReserveData({symbol}) → aToken.totalSupply()",
    )
    data.log_param(
        f"{symbol_lower}_total_borrows",
        data.stablecoin_reserves[symbol]["total_borrows"],
        f"Aave V3 Pool getReserveData({symbol}) → variableDebtToken.totalSupply()",
    )
    data.log_param(
        f"{symbol_lower}_interest_rate_strategy",
        strategy_addr,
        f"Aave V3 PoolDataProvider getInterestRateStrategyAddress({symbol})",
    )
    for key in ["base_rate", "slope1", "slope2", "optimal_utilization", "reserve_factor"]:
        data.log_param(
            f"{symbol_lower}_{key}",
            round(float(data.stablecoin_reserves[symbol][key]), 6),
            source,
        )
    return True


def fetch_aave_stablecoin_params(data: FetchedData) -> bool:
    """Fetch Aave stablecoin reserve state used by stablecoin debt simulations."""
    fetched_any = False
    for symbol, meta in STABLECOIN_RESERVES.items():
        ok = _fetch_stablecoin_reserve_onchain(
            data,
            symbol=symbol,
            asset_address=str(meta["address"]),
            decimals=int(meta["decimals"]),
        )
        fetched_any = fetched_any or ok
    if fetched_any:
        suffix = " + on-chain stablecoin APIs"
        if data.data_source and suffix not in data.data_source:
            data.data_source = f"{data.data_source}{suffix}"
    return fetched_any


def fetch_aave_weth_params(data: FetchedData) -> bool:
    """
    Fetch Aave WETH market state + core risk params.

    Live sources (in priority order):
    - On-chain via public RPC (fallback: Etherscan proxy) eth_call:
      eMode LTV/LT/bonus, reserve factor, rate strategy params, oracle address,
      WETH supply/borrows via getReserveData + totalSupply
    """
    onchain_ok = _fetch_aave_onchain_pool_params(data)
    reserve_ok = _fetch_weth_reserve_data_onchain(data)
    any_ok = onchain_ok or reserve_ok
    if any_ok:
        sources = []
        if onchain_ok or reserve_ok:
            sources.append("on-chain")
        data.data_source = " + ".join(sources) + " APIs"
    return any_ok


def _parse_gas_hex(raw: str, source: str, data: FetchedData) -> bool:
    """Parse hex gas price string to gwei and store in data. Returns True on success."""
    try:
        gas_wei = int(raw, 16)
        gas_gwei = gas_wei / 1e9
        if gas_gwei > 0:
            data.gas_price_gwei = round(gas_gwei, 3)
            data.log_param("gas_price_gwei", data.gas_price_gwei, source)
            return True
    except ValueError:
        pass
    return False


def fetch_eth_gas_price(data: FetchedData) -> bool:
    """
    Fetch current Ethereum gas price (gwei).
    Source 1: Public RPC eth_gasPrice. Source 2: Etherscan proxy.
    """
    # Try public RPC first
    rpc_raw = _rpc_gas_price()
    if rpc_raw and _parse_gas_hex(rpc_raw, "Public RPC eth_gasPrice", data):
        return True

    # Fallback to Etherscan proxy
    url = "https://api.etherscan.io/api?module=proxy&action=eth_gasPrice"
    result = _http_get_json(url)
    if result and isinstance(result, dict):
        raw = result.get("result")
        if isinstance(raw, str):
            return _parse_gas_hex(raw, "Etherscan proxy API eth_gasPrice", data)
    return False


def fetch_wsteth_exchange_rate(data: FetchedData) -> bool:
    """
    Fetch wstETH/stETH exchange rate.
    Source: on-chain stEthPerToken() via public RPC (fallback: Etherscan proxy).
    """
    call_data = "0x" + SEL_STETH_PER_TOKEN
    raw = _eth_call(WSTETH_ADDRESS, call_data)
    steth_per_token_raw = _decode_first_word(raw)
    if steth_per_token_raw is None:
        return False

    # stEthPerToken() is a 1e18-scaled exchange rate.
    rate = steth_per_token_raw / 1e18
    if 1.0 < rate < 2.0:
        data.wsteth_steth_rate = round(float(rate), 6)
        data.log_param(
            "wsteth_steth_rate",
            data.wsteth_steth_rate,
            "wstETH contract stEthPerToken() via Etherscan proxy eth_call",
        )
        return True

    return False


def fetch_wsteth_capo_params(data: FetchedData) -> bool:
    """
    Fetch the maximum yearly growth rate of Aave's wstETH CAPO oracle adapter.

    Path: PoolAddressesProvider.getPriceOracle() -> AaveOracle
    .getSourceOfAsset(wstETH) -> adapter.getMaxYearlyGrowthRatePercent().
    The getter returns percent with two decimals (880 = 8.80 %/yr).
    """
    oracle_addr = _decode_address_word(
        _eth_call(AAVE_V3_ADDRESSES_PROVIDER, "0x" + SEL_GET_PRICE_ORACLE)
    )
    if not oracle_addr or int(oracle_addr, 16) == 0:
        return False
    adapter_addr = _decode_address_word(
        _eth_call(
            oracle_addr,
            "0x" + SEL_GET_SOURCE_OF_ASSET + _abi_encode_address(WSTETH_ADDRESS),
        )
    )
    if not adapter_addr or int(adapter_addr, 16) == 0:
        return False
    growth_raw = _decode_first_word(
        _eth_call(adapter_addr, "0x" + SEL_GET_MAX_YEARLY_GROWTH_RATE_PERCENT)
    )
    if growth_raw is None:
        return False
    growth = growth_raw / 10_000.0
    if not 0.0 < growth < 1.0:
        return False

    data.capo_max_growth_annual = round(float(growth), 6)
    data.wsteth_capo_adapter = adapter_addr
    data.log_param(
        "wsteth_capo_adapter",
        adapter_addr,
        f"Aave V3 AaveOracle {oracle_addr} getSourceOfAsset(wstETH)",
    )
    data.log_param(
        "capo_max_growth_annual",
        data.capo_max_growth_annual,
        f"Aave wstETH CAPO adapter {adapter_addr} getMaxYearlyGrowthRatePercent()",
    )
    return True


def fetch_weth_adv_onchain(
    data: FetchedData,
    *,
    lookback_days: int = 7,
    blocks_per_day: int = ESTIMATED_BLOCKS_PER_DAY,
    chunk_blocks: int = ESTIMATED_BLOCKS_PER_DAY,
    min_chunk_blocks: int = 64,
    min_coverage_ratio: float = 0.25,
) -> bool:
    """
    Estimate WETH ADV from on-chain ERC-20 Transfer logs.

    ADV is computed as trailing mean daily transfer volume across lookback days.
    """
    latest_block = _rpc_block_number(timeout=15)
    if latest_block is None or latest_block <= 0:
        return False

    lookback_days = max(int(lookback_days), 1)
    blocks_per_day = max(int(blocks_per_day), 1)
    chunk_blocks = max(int(chunk_blocks), 1)
    daily_volumes: list[float] = []
    partial_days = 0

    for day_idx in range(lookback_days):
        day_to = max(latest_block - day_idx * blocks_per_day, 0)
        day_from = max(day_to - blocks_per_day + 1, 0)

        day_volume_weth = 0.0
        covered_blocks = 0
        cursor = day_from
        active_chunk = max(chunk_blocks, min_chunk_blocks)
        while cursor <= day_to:
            chunk_to = min(cursor + active_chunk - 1, day_to)
            logs = _rpc_get_logs(
                WETH_ADDRESS,
                cursor,
                chunk_to,
                topics=[ERC20_TRANSFER_TOPIC],
                timeout=20,
            )
            if logs is None:
                if active_chunk > min_chunk_blocks:
                    active_chunk = max(active_chunk // 2, min_chunk_blocks)
                    continue
                # Give up on this sub-range if even the smallest chunk fails.
                break

            for entry in logs:
                if not isinstance(entry, dict):
                    continue
                raw_value = entry.get("data")
                if not isinstance(raw_value, str) or not raw_value.startswith("0x"):
                    continue
                try:
                    day_volume_weth += int(raw_value, 16) / 1e18
                except ValueError:
                    continue

            covered_blocks += (chunk_to - cursor + 1)
            cursor = chunk_to + 1

        if covered_blocks <= 0:
            continue

        coverage_ratio = covered_blocks / max(blocks_per_day, 1)
        if coverage_ratio < max(float(min_coverage_ratio), 0.0):
            continue

        if covered_blocks < blocks_per_day:
            day_volume_weth *= (blocks_per_day / covered_blocks)
            partial_days += 1
        daily_volumes.append(day_volume_weth)

    if not daily_volumes:
        return False

    adv_estimate = float(np.mean(np.asarray(daily_volumes, dtype=float)))
    if not np.isfinite(adv_estimate) or adv_estimate <= 0.0:
        return False

    data.adv_weth = round(adv_estimate, 2)
    source = (
        "On-chain WETH Transfer logs via eth_getLogs "
        f"({len(daily_volumes)}d trailing average"
        f"{', partial-window scaled' if partial_days > 0 else ''})"
    )
    data.log_param("adv_weth", data.adv_weth, source)
    if len(daily_volumes) < lookback_days:
        print(
            "  [WARN] WETH ADV computed from partial on-chain log windows; "
            f"used {len(daily_volumes)}/{lookback_days} days."
        )
    return True


def fetch_steth_eth_price(data: FetchedData) -> bool:
    """
    Fetch stETH/ETH market price from CoinGecko.
    This is the DEX/market price, NOT the Aave oracle rate.
    """
    url = "https://api.coingecko.com/api/v3/simple/price?ids=staked-ether&vs_currencies=eth"
    result = _http_get_json(url)
    if result and "staked-ether" in result:
        price = result["staked-ether"].get("eth")
        if price and 0.5 < price < 1.1:
            data.steth_eth_price = round(float(price), 6)
            data.log_param("steth_eth_price", data.steth_eth_price,
                           "CoinGecko stETH/ETH market price")
            return True
    return False


def fetch_eth_price_history(data: FetchedData, days: int = 90) -> bool:
    """
    Fetch ETH/USD daily price history from CoinGecko.
    Used for EWMA volatility calibration.
    """
    url = (f"https://api.coingecko.com/api/v3/coins/ethereum/market_chart"
           f"?vs_currency=usd&days={days}&interval=daily")
    result = _http_get_json(url, timeout=20)
    if result and "prices" in result:
        prices = [p[1] for p in result["prices"]]
        if len(prices) >= 30:
            data.eth_price_history = [round(p, 2) for p in prices]
            data.eth_usd_price = prices[-1]
            data.log_param("eth_price_history",
                           f"{len(prices)} daily prices over {days}d",
                           f"CoinGecko ETH/USD market chart ({days}d)")
            data.log_param("eth_usd_price", round(data.eth_usd_price, 2),
                           "CoinGecko current ETH/USD")
            return True
    return False


def fetch_steth_eth_price_history(data: FetchedData, days: int = 365) -> bool:
    """
    Fetch stETH/ETH daily price history from CoinGecko.

    Used to calibrate depeg jump-diffusion and slashing tail severity from data.
    """
    url = (
        "https://api.coingecko.com/api/v3/coins/staked-ether/market_chart"
        f"?vs_currency=eth&days={days}&interval=daily"
    )
    result = _http_get_json(url, timeout=20)
    if result and "prices" in result:
        prices = [float(p[1]) for p in result["prices"] if isinstance(p, (list, tuple)) and len(p) >= 2]
        if len(prices) >= 30:
            data.steth_eth_price_history = [round(p, 6) for p in prices]
            # Keep spot aligned to latest history point if available.
            data.steth_eth_price = round(prices[-1], 6)
            data.log_param(
                "steth_eth_price_history",
                f"{len(prices)} daily prices over {days}d",
                f"CoinGecko stETH/ETH market chart ({days}d)",
            )
            return True
    return False


def fetch_weth_borrow_apy_history(data: FetchedData, min_points: int = 30) -> bool:
    """
    No live borrow-APY history source is wired in the fetcher.

    Runtime falls back to cache when available; otherwise downstream calibration
    code uses its internal default correlations/priors.
    """
    _ = (data, min_points)
    return False


def _set_staking_apy_with_metadata(
    data: FetchedData,
    *,
    apy_decimal: float,
    method: str,
    lookback_window_days: int,
    sample_count: int,
    source_type: str,
    source_timestamp: int | None,
    source_label: str,
) -> None:
    """Store staking APY and provenance metadata."""
    data.staking_apy = round(float(apy_decimal), 6)
    data.staking_apy_metadata = {
        "method": method,
        "lookback_window_days": max(int(lookback_window_days), 1),
        "sample_count": max(int(sample_count), 0),
        "source_type": str(source_type),
        "source_timestamp": _unix_seconds_to_iso8601(source_timestamp),
    }
    data.log_param("staking_apy", data.staking_apy, source_label)


def fetch_staking_apy(
    data: FetchedData,
    *,
    method: str = STAKING_APY_METHOD_LATEST,
    lookback_days: int = DEFAULT_STAKING_APY_LOOKBACK_DAYS,
) -> bool:
    """
    No direct live staking-APY source is wired in the fetcher.

    Runtime falls back to cached staking APY when available; otherwise the
    default parameter surface remains in effect.
    """
    _ = (data, _normalize_staking_apy_method(method), max(int(lookback_days), 1))
    return False


def fetch_steth_supply_apy(data: FetchedData) -> bool:
    """
    Fetch stETH supply APY on Aave.

    Source:
    1) On-chain Aave getReserveData(wstETH).currentLiquidityRate
    """
    return _fetch_steth_supply_apy_onchain(data)


def _fetch_steth_supply_apy_onchain(data: FetchedData) -> bool:
    """
    Fetch wstETH supply APY from Aave on-chain liquidity rate.

    Uses Aave V3 Pool getReserveData(wstETH) and reads field [2]
    currentLiquidityRate (RAY, 1e27).
    """
    reserve_call = "0x" + SEL_GET_RESERVE_DATA + _abi_encode_address(WSTETH_ADDRESS)
    reserve_raw = _eth_call(AAVE_V3_POOL, reserve_call)
    words = _decode_abi_words(reserve_raw)
    if len(words) < 3:
        return False

    liquidity_rate = _ray_to_float(words[2])
    if liquidity_rate is None or liquidity_rate < 0.0:
        return False

    data.steth_supply_apy = round(float(liquidity_rate), 6)
    data.log_param(
        "steth_supply_apy",
        data.steth_supply_apy,
        "Aave V3 Pool getReserveData(wstETH) currentLiquidityRate",
    )
    return True


def _fetch_curve_pool_onchain(data: FetchedData) -> bool:
    """
    Fetch Curve stETH/ETH pool parameters directly from on-chain contracts.

    Calls A() for amplification coefficient and balances(0)/balances(1) for
    ETH and stETH reserves. Pool depth = (ETH + stETH) / 2.
    """
    # A() — amplification coefficient
    a_raw = _eth_call(CURVE_STETH_POOL, "0x" + SEL_CURVE_A)
    a_value = _decode_first_word(a_raw)

    # balances(0) — ETH balance, balances(1) — stETH balance
    bal0_raw = _eth_call(CURVE_STETH_POOL,
                         "0x" + SEL_CURVE_BALANCES + _abi_encode_uint256(0))
    bal0 = _decode_first_word(bal0_raw)

    bal1_raw = _eth_call(CURVE_STETH_POOL,
                         "0x" + SEL_CURVE_BALANCES + _abi_encode_uint256(1))
    bal1 = _decode_first_word(bal1_raw)

    if a_value is None or bal0 is None or bal1 is None:
        return False

    if a_value <= 0 or bal0 == 0 or bal1 == 0:
        return False

    data.curve_amp_factor = int(a_value)
    eth_balance = bal0 / 1e18
    steth_balance = bal1 / 1e18
    data.curve_pool_depth_eth = round((eth_balance + steth_balance) / 2, 0)

    data.log_param("curve_amp_factor", data.curve_amp_factor,
                   f"Curve stETH pool A() on-chain ({CURVE_STETH_POOL})")
    data.log_param("curve_pool_depth_eth", data.curve_pool_depth_eth,
                   f"Curve stETH pool balances() on-chain ({CURVE_STETH_POOL})")
    return True


def fetch_curve_pool_params(data: FetchedData) -> bool:
    """
    Fetch Curve stETH/ETH pool parameters.
    Source 1: Curve API. Source 2: On-chain A() + balances().
    Pool: 0xDC24316b9AE028F1497c275EB9192a3Ea0f67022
    """
    url = "https://api.curve.fi/api/getPools/ethereum/main"
    result = _http_get_json(url, timeout=15)
    if result and "data" in result:
        pool_data = result["data"].get("poolData", [])
        for pool in pool_data:
            if "steth" in pool.get("id", "").lower():
                coins = pool.get("coins", [])
                if len(coins) >= 2:
                    total_tvl = sum(
                        float(c.get("usdPrice", 0)) * float(c.get("poolBalance", 0)) / 1e18
                        for c in coins
                    )
                    if total_tvl > 0 and data.eth_usd_price > 0:
                        data.curve_pool_depth_eth = round(total_tvl / data.eth_usd_price / 2, 0)
                        data.log_param("curve_pool_depth_eth", data.curve_pool_depth_eth,
                                       "Curve API stETH/ETH pool")
                amp = pool.get("amplificationCoefficient")
                if amp:
                    data.curve_amp_factor = int(float(amp))
                    data.log_param("curve_amp_factor", data.curve_amp_factor,
                                   "Curve API amplification factor")
                return True

    # Curve API failed — try on-chain fallback
    return _fetch_curve_pool_onchain(data)


def _save_cache(data: FetchedData) -> None:
    """Save fetched data to JSON cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_dict = {
        "ltv": data.ltv,
        "liquidation_threshold": data.liquidation_threshold,
        "liquidation_bonus": data.liquidation_bonus,
        "base_rate": data.base_rate,
        "slope1": data.slope1,
        "slope2": data.slope2,
        "optimal_utilization": data.optimal_utilization,
        "reserve_factor": data.reserve_factor,
        "current_weth_utilization": data.current_weth_utilization,
        "weth_total_supply": data.weth_total_supply,
        "weth_total_borrows": data.weth_total_borrows,
        "adv_weth": data.adv_weth,
        "eth_collateral_fraction": data.eth_collateral_fraction,
        "wsteth_steth_rate": data.wsteth_steth_rate,
        "staking_apy": data.staking_apy,
        "staking_apy_metadata": data.staking_apy_metadata,
        "steth_supply_apy": data.steth_supply_apy,
        "steth_eth_price": data.steth_eth_price,
        "eth_usd_price": data.eth_usd_price,
        "gas_price_gwei": data.gas_price_gwei,
        "aave_oracle_address": data.aave_oracle_address,
        "emode_category": data.emode_category,
        "capo_max_growth_annual": data.capo_max_growth_annual,
        "wsteth_capo_adapter": data.wsteth_capo_adapter,
        "curve_amp_factor": data.curve_amp_factor,
        "curve_pool_depth_eth": data.curve_pool_depth_eth,
        "eth_price_history": data.eth_price_history,
        "steth_eth_price_history": data.steth_eth_price_history,
        "weth_borrow_apy_history": data.weth_borrow_apy_history,
        "weth_borrow_apy_timestamps": data.weth_borrow_apy_timestamps,
        "stablecoin_reserves": data.stablecoin_reserves,
        "last_updated": data.last_updated,
        "data_source": data.data_source,
        "params_log": data.params_log,
    }
    with open(CACHE_FILE, "w") as f:
        json.dump(cache_dict, f, indent=2)


def _backfill_legacy_staking_apy_metadata(data: FetchedData) -> None:
    """Backfill staking APY metadata for older cache schemas."""
    if _staking_apy_method_from_metadata(getattr(data, "staking_apy_metadata", None)):
        return

    latest_staking_entry = None
    for entry in reversed(getattr(data, "params_log", [])):
        if isinstance(entry, dict) and entry.get("name") == "staking_apy":
            latest_staking_entry = entry
            break
    if latest_staking_entry is None:
        return

    source_text = str(latest_staking_entry.get("source", "")).lower()
    method = (
        STAKING_APY_METHOD_TRAILING_7D_AVG
        if "trailing average" in source_text
        else STAKING_APY_METHOD_LATEST
    )
    lookback_window_days = (
        DEFAULT_STAKING_APY_LOOKBACK_DAYS
        if method == STAKING_APY_METHOD_TRAILING_7D_AVG
        else 1
    )
    source_timestamp = latest_staking_entry.get("fetched_at")
    data.staking_apy_metadata = {
        "method": method,
        "lookback_window_days": lookback_window_days,
        "sample_count": 1,
        "source_type": "cache_legacy_params_log",
        "source_timestamp": source_timestamp if isinstance(source_timestamp, str) else None,
    }


def _cached_staking_apy_matches_request(
    cached: FetchedData | None,
    *,
    method: str,
    lookback_days: int,
) -> bool:
    """Check whether cached staking APY metadata matches the requested method."""
    if cached is None:
        return False

    _backfill_legacy_staking_apy_metadata(cached)
    metadata = getattr(cached, "staking_apy_metadata", {})
    cached_method = _staking_apy_method_from_metadata(metadata)
    if cached_method is None:
        has_legacy_log = any(
            isinstance(entry, dict) and entry.get("name") == "staking_apy"
            for entry in getattr(cached, "params_log", [])
        )
        if not has_legacy_log:
            return False
        cached_method = STAKING_APY_METHOD_LATEST

    if cached_method != method:
        return False

    if (
        method == STAKING_APY_METHOD_TRAILING_7D_AVG
        and isinstance(metadata, dict)
        and "lookback_window_days" in metadata
    ):
        try:
            cached_lookback = int(metadata.get("lookback_window_days"))
        except (TypeError, ValueError):
            return False
        if cached_lookback != int(lookback_days):
            return False

    return True


def _cached_staking_apy_value(cached: FetchedData | None) -> float | None:
    """Return cached staking APY if provenance is available."""
    if cached is None:
        return None

    _backfill_legacy_staking_apy_metadata(cached)
    has_provenance = bool(
        _staking_apy_method_from_metadata(getattr(cached, "staking_apy_metadata", {}))
        or any(
            isinstance(entry, dict) and entry.get("name") == "staking_apy"
            for entry in getattr(cached, "params_log", [])
        )
    )
    if not has_provenance:
        return None
    return _nonnegative_float(getattr(cached, "staking_apy", None))


def _load_cache() -> FetchedData | None:
    """Load cached data if available."""
    if not CACHE_FILE.exists():
        return None
    try:
        with open(CACHE_FILE) as f:
            cache = json.load(f)
        data = FetchedData()
        for key, val in cache.items():
            if hasattr(data, key):
                setattr(data, key, val)
        _backfill_legacy_staking_apy_metadata(data)

        # Backfill derived utilization for older cache schemas where it may be 0.0.
        if (data.current_weth_utilization <= 0.0
                and data.weth_total_supply > 0
                and data.weth_total_borrows > 0):
            util = data.weth_total_borrows / data.weth_total_supply
            data.current_weth_utilization = round(min(max(util, 0.0), 1.0), 4)
        if data.gas_price_gwei <= 0.0:
            data.gas_price_gwei = DEFAULT_GAS_PRICE_GWEI

        return data
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def _needs_refresh(data: FetchedData) -> bool:
    """Check for missing critical fields in cache that require refetch."""
    if data.current_weth_utilization <= 0.0:
        return True
    if not (0.0 < data.ltv <= 1.0):
        return True
    if not (0.0 < data.liquidation_threshold <= 1.0):
        return True
    if not (0.0 <= data.liquidation_bonus <= 0.5):
        return True
    if not (0.0 < data.optimal_utilization < 1.0):
        return True

    required_pool_params = {
        "ltv",
        "liquidation_threshold",
        "liquidation_bonus",
        "base_rate",
        "slope1",
        "slope2",
        "optimal_utilization",
        "reserve_factor",
        "weth_total_supply",
        "weth_total_borrows",
    }
    fetched_names = {
        entry.get("name")
        for entry in data.params_log
        if isinstance(entry, dict)
    }
    if not required_pool_params.issubset(fetched_names):
        return True
    return False


def _is_stale(data: FetchedData) -> bool:
    """Check if cached data is stale (> 24h old)."""
    if not data.last_updated:
        return True
    try:
        updated = datetime.fromisoformat(data.last_updated)
        age = (datetime.now(timezone.utc) - updated).total_seconds()
        return age > STALE_THRESHOLD_SECONDS
    except (ValueError, TypeError):
        return True


def _cached_recent_onchain_adv(
    cached: FetchedData | None,
    *,
    max_age_seconds: int = ADV_CACHE_REUSE_SECONDS,
) -> float | None:
    """Return recently cached on-chain ADV if available and provenance-backed."""
    if cached is None:
        return None

    cached_adv = _positive_float(getattr(cached, "adv_weth", None))
    if cached_adv is None:
        return None

    has_onchain_adv_provenance = any(
        isinstance(entry, dict)
        and entry.get("name") == "adv_weth"
        and (
            "on-chain" in str(entry.get("source", "")).lower()
            or "eth_getlogs" in str(entry.get("source", "")).lower()
        )
        for entry in getattr(cached, "params_log", [])
    )
    if not has_onchain_adv_provenance:
        return None

    try:
        updated = datetime.fromisoformat(str(getattr(cached, "last_updated", "")))
        age = (datetime.now(timezone.utc) - updated).total_seconds()
        if age <= max(int(max_age_seconds), 0):
            return float(cached_adv)
    except (TypeError, ValueError):
        return None
    return None


def fetch_all(
    use_cache: bool = True,
    force_refresh: bool = False,
    strict_aave: bool = True,
    staking_apy_method: str = STAKING_APY_METHOD_LATEST,
    staking_apy_lookback_days: int = DEFAULT_STAKING_APY_LOOKBACK_DAYS,
) -> FetchedData:
    """
    Fetch all protocol parameters from on-chain/API sources.

    Strategy:
    1. Try to fetch from live APIs
    2. In strict mode, require live Aave fields from on-chain/subgraph only
    3. Outside strict mode, fall back to cache with stale-data warning
    4. Cache successful fetches with timestamps

    Parameters:
        use_cache: If True, use cache as fallback when APIs fail
        force_refresh: If True, skip cache and always try APIs first
        strict_aave: If True, do not allow cache/defaults for critical Aave
            fields. Require live values from on-chain (preferred) or
            subgraph inputs.
        staking_apy_method: APY methodology: latest | trailing_7d_avg
        staking_apy_lookback_days: lookback used by trailing-average method

    Returns:
        FetchedData with all parameters and provenance log
    """
    resolved_staking_method = _normalize_staking_apy_method(staking_apy_method)
    resolved_staking_lookback_days = max(int(staking_apy_lookback_days), 1)
    cached = _load_cache() if use_cache else None

    # In non-strict mode, try cache first if not forcing refresh.
    if use_cache and not force_refresh and not strict_aave:
        if cached and not _is_stale(cached):
            method_matches = _cached_staking_apy_matches_request(
                cached,
                method=resolved_staking_method,
                lookback_days=resolved_staking_lookback_days,
            )
            if _needs_refresh(cached):
                print(
                    "  [INFO] Cache is fresh but missing critical fields; "
                    "attempting live refresh."
                )
            elif not method_matches:
                print(
                    "  [INFO] Cache is fresh but staking APY method does not "
                    "match request; attempting live refresh."
                )
            else:
                cached.data_source = "cache (fresh)"
                print(f"  [INFO] Using cached data from {cached.last_updated}")
                return cached

    # In strict mode, start from clean defaults so stale cache values cannot
    # silently satisfy critical Aave fields.
    data = FetchedData() if strict_aave else (copy.deepcopy(cached) if cached else FetchedData())
    # Fresh provenance for this fetch attempt.
    data.params_log = []
    fetch_succeeded = False

    print("  [INFO] Fetching live protocol data...")

    # Fetch each data source, track successes
    sources = [
        ("ETH price history", fetch_eth_price_history),
        ("stETH/ETH price history", fetch_steth_eth_price_history),
        ("Aave WETH params", fetch_aave_weth_params),
        ("Aave stablecoin params", fetch_aave_stablecoin_params),
        ("WETH ADV (on-chain)", fetch_weth_adv_onchain),
        ("ETH gas price", fetch_eth_gas_price),
        ("wstETH exchange rate", fetch_wsteth_exchange_rate),
        ("wstETH CAPO oracle params", fetch_wsteth_capo_params),
        ("stETH/ETH market price", fetch_steth_eth_price),
        ("WETH borrow APY history", fetch_weth_borrow_apy_history),
        ("stETH supply APY", fetch_steth_supply_apy),
        (
            "wstETH staking APY",
            lambda d: fetch_staking_apy(
                d,
                method=resolved_staking_method,
                lookback_days=resolved_staking_lookback_days,
            ),
        ),
        ("Curve pool params", fetch_curve_pool_params),
    ]

    for name, fetcher in sources:
        try:
            if (
                name == "WETH ADV (on-chain)"
                and not force_refresh
                and cached is not None
            ):
                recent_adv = _cached_recent_onchain_adv(cached)
                if recent_adv is not None:
                    data.adv_weth = round(float(recent_adv), 2)
                    data.log_param(
                        "adv_weth",
                        data.adv_weth,
                        (
                            "cache reuse — recent on-chain WETH ADV "
                            f"({cached.last_updated})"
                        ),
                    )
                    print(
                        "  [INFO] Reusing recent cached on-chain WETH ADV "
                        f"({data.adv_weth:,.0f} WETH/day)"
                    )
                    success = True
                else:
                    success = fetcher(data)
            else:
                success = fetcher(data)
            if (
                not success
                and name == "WETH ADV (on-chain)"
                and cached is not None
            ):
                cached_adv = _positive_float(getattr(cached, "adv_weth", None))
                cached_has_adv_provenance = any(
                    isinstance(entry, dict) and entry.get("name") == "adv_weth"
                    for entry in getattr(cached, "params_log", [])
                )
                if cached_adv is not None and cached_has_adv_provenance:
                    data.adv_weth = round(float(cached_adv), 2)
                    data.log_param(
                        "adv_weth",
                        data.adv_weth,
                        (
                            "cache fallback — prior on-chain WETH ADV "
                            f"({cached.last_updated})"
                        ),
                    )
                    print(
                        "  [INFO] Using cached on-chain WETH ADV fallback "
                        f"({data.adv_weth:,.0f} WETH/day)"
                    )
                    success = True
            if (
                not success
                and name == "wstETH staking APY"
                and cached is not None
            ):
                cached_staking_apy = _cached_staking_apy_value(cached)
                cached_method_matches = _cached_staking_apy_matches_request(
                    cached,
                    method=resolved_staking_method,
                    lookback_days=resolved_staking_lookback_days,
                )
                if cached_staking_apy is not None and cached_method_matches:
                    data.staking_apy = round(float(cached_staking_apy), 6)
                    if isinstance(getattr(cached, "staking_apy_metadata", None), dict):
                        data.staking_apy_metadata = dict(cached.staking_apy_metadata)
                    data.log_param(
                        "staking_apy",
                        data.staking_apy,
                        (
                            "cache fallback — prior wstETH staking APY "
                            f"({cached.last_updated})"
                        ),
                    )
                    print(
                        "  [INFO] Using cached wstETH staking APY fallback "
                        f"({data.staking_apy:.4%}, {resolved_staking_method})"
                    )
                    success = True
            if success:
                print(f"  [OK] Fetched {name}")
                fetch_succeeded = True
            else:
                print(f"  [WARN] Could not fetch {name} — using default")
        except Exception as e:
            print(f"  [WARN] Error fetching {name}: {e}")

    data.last_updated = datetime.now(timezone.utc).isoformat()

    if strict_aave:
        strict_ok, strict_errors = _validate_strict_aave_sources(data)
        if not strict_ok:
            print("  [ERROR] Strict Aave sourcing check failed:")
            for err in strict_errors:
                print(f"    - {err}")
            if use_cache and cached:
                print(
                    "  [WARN] Strict mode forbids using cached Aave values; "
                    "not falling back to cache."
                )
            raise RuntimeError(
                "Strict Aave fetch failed: missing/invalid live sources for "
                "critical Aave fields."
            )

    if fetch_succeeded:
        if strict_aave:
            data.data_source = "live API (Aave strict: on-chain + subgraph)"
        else:
            data.data_source = "live API"
        _save_cache(data)
    elif use_cache:
        # Fall back to cache
        if cached:
            print(f"  [WARN] All API calls failed. Using STALE cache from {cached.last_updated}")
            cached.data_source = "cache (stale — API fetch failed)"
            return cached
        else:
            print("  [WARN] No cache available. Using built-in defaults.")
            data.data_source = "built-in defaults (no cache, APIs unavailable)"
    else:
        data.data_source = "partial live + defaults"

    return data


HISTORICAL_STRESS_DATES = [
    {"name": "Terra May 2022", "timestamp": 1652313600},   # 2022-05-12 00:00 UTC
    {"name": "3AC June 2022", "timestamp": 1655510400},    # 2022-06-18 00:00 UTC
    {"name": "FTX Nov 2022", "timestamp": 1667952000},     # 2022-11-09 00:00 UTC
]

HISTORICAL_STRESS_CACHE_FILE = CACHE_DIR / "historical_stress_cache.json"


def _load_historical_stress_cache() -> dict | None:
    """Load cached historical stress data if available."""
    if not HISTORICAL_STRESS_CACHE_FILE.exists():
        return None
    try:
        with open(HISTORICAL_STRESS_CACHE_FILE) as f:
            return json.load(f)
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def _save_historical_stress_cache(data: dict) -> None:
    """Save historical stress data to JSON cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(HISTORICAL_STRESS_CACHE_FILE, "w") as f:
        json.dump(data, f, indent=2)


def _historical_cache_complete(cache: dict | None) -> bool:
    """Check whether cache includes all configured historical stress dates."""
    if not cache or not isinstance(cache, dict):
        return False
    required_names = {entry["name"] for entry in HISTORICAL_STRESS_DATES}
    return all(name in cache for name in required_names)


_SECONDS_PER_WEEK = 7 * 86400


def fetch_historical_stress_data() -> list[dict]:
    """
    Load historical stress records from cache.

    Live historical stress fetching was removed to keep runtime fast and avoid
    external dependencies beyond the core on-chain/subgraph/CoinGecko path.

    Returns list of dicts:
        [{"name": ..., "steth_eth_price": ..., "eth_usd_price": ...,
          "eth_usd_price_7d_prior": ..., "source": ...}, ...]
    """
    cache = _load_historical_stress_cache()
    timestamp_by_name = {entry["name"]: int(entry["timestamp"]) for entry in HISTORICAL_STRESS_DATES}
    if _historical_cache_complete(cache):
        cached_results = []
        for entry in HISTORICAL_STRESS_DATES:
            name = entry["name"]
            cached_record = dict(cache[name])
            cached_record["name"] = name
            cached_record["timestamp"] = int(cached_record.get("timestamp", timestamp_by_name.get(name, 0)))
            source = str(cached_record.get("source", "historical cache"))
            if "cache" not in source:
                cached_record["source"] = f"cache — {source}"
            cached_results.append(cached_record)
        return cached_results

    print("  [WARN] Historical stress cache unavailable — skipping historical stress scenarios")
    return []


def print_params_log(data: FetchedData) -> None:
    """Print all fetched parameters with sources for manual verification."""
    print("\n  === Fetched Parameters ===")
    print(f"  Data source: {data.data_source}")
    print(f"  Last updated: {data.last_updated}")
    print()
    for entry in data.params_log:
        block_str = f" (block {entry['block_number']})" if entry.get("block_number") else ""
        print(f"  {entry['name']}: {entry['value']}")
        print(f"    Source: {entry['source']}{block_str}")
        print(f"    Fetched: {entry['fetched_at']}")
    print()
