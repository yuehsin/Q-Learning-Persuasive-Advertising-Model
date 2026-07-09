"""Economic primitives for multiplicative-demand advertising problems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class EconomicParams:
    """Shared parameters for the multiplicative demand model."""

    beta: float = 10.0
    ad_elasticity: float = 0.5
    price_elasticity: float = -1.5
    unit_cost: float = 2.0
    supplier_ad_elasticity: float = 0.25
    retailer_ad_elasticity: float = 0.25


@dataclass(frozen=True)
class CaseOutcome:
    """A fully evaluated Stackelberg or integrated-firm outcome."""

    case: str
    supplier_profit: float
    retailer_profit: float
    total_profit: float
    demand: float
    price: float | None = None
    advertising: float | None = None
    wholesale_price: float | None = None
    supplier_advertising: float | None = None
    retailer_advertising: float | None = None

    def as_dict(self) -> dict[str, float | str | None]:
        return {
            "case": self.case,
            "supplier_profit": self.supplier_profit,
            "retailer_profit": self.retailer_profit,
            "total_profit": self.total_profit,
            "demand": self.demand,
            "price": self.price,
            "advertising": self.advertising,
            "wholesale_price": self.wholesale_price,
            "supplier_advertising": self.supplier_advertising,
            "retailer_advertising": self.retailer_advertising,
        }


def demand_single_ad(advertising: float, price: float, params: EconomicParams) -> float:
    return params.beta * advertising**params.ad_elasticity * price**params.price_elasticity


def demand_dual_ad(
    supplier_advertising: float,
    retailer_advertising: float,
    price: float,
    params: EconomicParams,
) -> float:
    return (
        params.beta
        * supplier_advertising**params.supplier_ad_elasticity
        * retailer_advertising**params.retailer_ad_elasticity
        * price**params.price_elasticity
    )


def integrated_profit(advertising: float, price: float, params: EconomicParams) -> float:
    demand = demand_single_ad(advertising, price, params)
    return (price - params.unit_cost) * demand - advertising


def optimal_markup_price(cost_like_value: float, params: EconomicParams) -> float:
    """Best response price under iso-elastic demand."""

    elasticity = params.price_elasticity
    if elasticity >= -1:
        raise ValueError("The price elasticity must be less than -1 for a finite optimum.")
    return elasticity * cost_like_value / (elasticity + 1.0)


def optimal_single_advertising(
    margin: float,
    price: float,
    params: EconomicParams,
    min_advertising: float,
) -> float:
    """Closed-form advertising best response for one advertising decision."""

    elasticity = params.ad_elasticity
    scale = params.beta * elasticity * margin * price**params.price_elasticity
    if scale <= 0:
        return min_advertising
    return max(min_advertising, scale ** (1.0 / (1.0 - elasticity)))


def case_i_outcome(advertising: float, price: float, params: EconomicParams) -> CaseOutcome:
    demand = demand_single_ad(advertising, price, params)
    profit = (price - params.unit_cost) * demand - advertising
    return CaseOutcome(
        case="case_i",
        supplier_profit=profit,
        retailer_profit=0.0,
        total_profit=profit,
        demand=demand,
        price=price,
        advertising=advertising,
    )


def case_ii_1_outcome(
    wholesale_price: float,
    params: EconomicParams,
    min_advertising: float,
) -> CaseOutcome:
    price = optimal_markup_price(wholesale_price, params)
    advertising = optimal_single_advertising(
        margin=price - wholesale_price,
        price=price,
        params=params,
        min_advertising=min_advertising,
    )
    demand = demand_single_ad(advertising, price, params)
    retailer_profit = (price - wholesale_price) * demand - advertising
    supplier_profit = (wholesale_price - params.unit_cost) * demand
    return CaseOutcome(
        case="case_ii_1",
        supplier_profit=supplier_profit,
        retailer_profit=retailer_profit,
        total_profit=supplier_profit + retailer_profit,
        demand=demand,
        price=price,
        advertising=advertising,
        wholesale_price=wholesale_price,
    )


def case_ii_2_outcome(
    supplier_advertising: float,
    wholesale_price: float,
    params: EconomicParams,
) -> CaseOutcome:
    price = optimal_markup_price(wholesale_price, params)
    demand = demand_single_ad(supplier_advertising, price, params)
    retailer_profit = (price - wholesale_price) * demand
    supplier_profit = (wholesale_price - params.unit_cost) * demand - supplier_advertising
    return CaseOutcome(
        case="case_ii_2",
        supplier_profit=supplier_profit,
        retailer_profit=retailer_profit,
        total_profit=supplier_profit + retailer_profit,
        demand=demand,
        price=price,
        wholesale_price=wholesale_price,
        supplier_advertising=supplier_advertising,
    )


def retailer_best_response_dual_ad(
    supplier_advertising: float,
    wholesale_price: float,
    retailer_ad_grid: np.ndarray,
    params: EconomicParams,
) -> tuple[float, float, float, float]:
    """Return retailer ad, retail price, demand, and retailer profit."""

    price = optimal_markup_price(wholesale_price, params)
    demand = demand_dual_ad(supplier_advertising, retailer_ad_grid, price, params)
    profits = (price - wholesale_price) * demand - retailer_ad_grid
    best_idx = int(np.argmax(profits))
    best_retailer_ad = float(retailer_ad_grid[best_idx])
    best_demand = float(demand[best_idx])
    best_profit = float(profits[best_idx])
    return best_retailer_ad, price, best_demand, best_profit


def case_ii_3_outcome(
    supplier_advertising: float,
    wholesale_price: float,
    retailer_ad_grid: np.ndarray,
    params: EconomicParams,
) -> CaseOutcome:
    retailer_ad, price, demand, retailer_profit = retailer_best_response_dual_ad(
        supplier_advertising=supplier_advertising,
        wholesale_price=wholesale_price,
        retailer_ad_grid=retailer_ad_grid,
        params=params,
    )
    supplier_profit = (wholesale_price - params.unit_cost) * demand - supplier_advertising
    return CaseOutcome(
        case="case_ii_3",
        supplier_profit=supplier_profit,
        retailer_profit=retailer_profit,
        total_profit=supplier_profit + retailer_profit,
        demand=demand,
        price=price,
        wholesale_price=wholesale_price,
        supplier_advertising=supplier_advertising,
        retailer_advertising=retailer_ad,
    )


def analytical_case_i(params: EconomicParams, min_advertising: float) -> CaseOutcome:
    price = optimal_markup_price(params.unit_cost, params)
    advertising = optimal_single_advertising(
        margin=price - params.unit_cost,
        price=price,
        params=params,
        min_advertising=min_advertising,
    )
    return case_i_outcome(advertising, price, params)


def analytical_case_ii_1(params: EconomicParams, min_advertising: float) -> CaseOutcome:
    retailer_ad_exponent = (
        params.ad_elasticity * (params.price_elasticity + 1.0)
        / (1.0 - params.ad_elasticity)
    )
    demand_exponent = retailer_ad_exponent + params.price_elasticity
    wholesale_price = demand_exponent * params.unit_cost / (1.0 + demand_exponent)
    return case_ii_1_outcome(wholesale_price, params, min_advertising)


def analytical_case_ii_2(params: EconomicParams, min_advertising: float) -> CaseOutcome:
    wholesale_price = optimal_markup_price(params.unit_cost, params)
    supplier_advertising = optimal_single_advertising(
        margin=wholesale_price - params.unit_cost,
        price=optimal_markup_price(wholesale_price, params),
        params=params,
        min_advertising=min_advertising,
    )
    return case_ii_2_outcome(supplier_advertising, wholesale_price, params)


def make_positive_grid(low: float, high: float, points: int) -> np.ndarray:
    if low <= 0:
        raise ValueError("Decision grids must be strictly positive.")
    if high <= low:
        raise ValueError("Grid high must be greater than grid low.")
    if points < 2:
        raise ValueError("A decision grid needs at least two points.")
    return np.linspace(low, high, points)


def build_reward_grid(
    grids: tuple[np.ndarray, ...],
    objective: Callable[..., float],
) -> np.ndarray:
    shape = tuple(len(grid) for grid in grids)
    reward_grid = np.empty(shape, dtype=float)
    for index in np.ndindex(shape):
        values = [float(grids[axis][i]) for axis, i in enumerate(index)]
        reward_grid[index] = objective(*values)
    return reward_grid
