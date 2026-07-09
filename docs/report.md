# Persuasive Advertising Q-learning Report

## 1. Objective

The purpose of this project is to use reinforcement learning to solve a
persuasive advertising decision problem. The project studies how firms should
choose advertising expenditure and price when advertising affects demand.

The original assignment considers four cases:

- Case i: one firm chooses price and advertising.
- Case ii.1: a supplier chooses wholesale price first, then a retailer chooses
  retail price and advertising.
- Case ii.2: a supplier chooses advertising and wholesale price first, then a
  retailer chooses retail price.
- Case ii.3: a supplier chooses supplier advertising and wholesale price first,
  then a retailer chooses retailer advertising and retail price.

## 2. Demand Model

The project uses multiplicative demand:

```text
D = beta * A^eta_A * p^eta_p
```

The parameter values are:

```text
beta = 10
eta_A = 0.5
eta_p = -1.5
c = 2
```

The positive advertising elasticity means advertising increases demand. The
negative price elasticity means price decreases demand. Since the advertising
elasticity is below 1, advertising has diminishing marginal returns.

## 3. Case i: Integrated Firm

In the integrated-firm case, the firm chooses both advertising expenditure and
retail price.

The profit function is:

```text
pi = (p - c) * D - A
```

The firm earns margin `(p - c)` on each unit sold, but it must pay the
advertising cost `A`.

The analytical benchmark is:

```text
A = 1.8519
p = 6.0000
pi = 1.8519
```

This matches the original project result, where the final learned result was
approximately:

```text
A around 2
p around 6
profit around 1.84
```

## 4. Stackelberg Cases

Cases ii.1 to ii.3 are modeled as sequential decisions.

In these cases, the supplier moves first, and the retailer responds afterward.
This creates a Stackelberg game.

### Case ii.1

The supplier first chooses wholesale price `w`. Then the retailer chooses retail
price `p` and advertising `A`.

The supplier's profit is:

```text
pi_supplier = (w - c) * D
```

The retailer's profit is:

```text
pi_retailer = (p - w) * D - A
```

Benchmark result:

```text
w = 4.0000
p = 12.0000
A = 0.9259
supplier profit = 0.4630
retailer profit = 0.9259
```

### Case ii.2

The supplier first chooses advertising `A` and wholesale price `w`. Then the
retailer chooses retail price `p`.

The supplier's profit is:

```text
pi_supplier = (w - c) * D - A
```

The retailer's profit is:

```text
pi_retailer = (p - w) * D
```

Benchmark result:

```text
A = 0.0686
w = 6.0000
p = 18.0000
supplier profit = 0.0686
retailer profit = 0.4115
```

### Case ii.3

The supplier chooses supplier advertising `As` and wholesale price `w`. The
retailer then chooses retailer advertising `Ar` and retail price `p`.

Demand is adjusted to:

```text
D = beta * As^0.25 * Ar^0.25 * p^-1.5
```

This keeps the total advertising elasticity equal to 0.5, while allowing both
firms to contribute to demand expansion.

## 5. Q-learning Method

The Q-learning agent searches over a positive decision grid.

Each state represents a decision combination. For example, in Case i, one state
corresponds to a specific pair:

```text
(A, p)
```

The agent can move locally by increasing, decreasing, or keeping each decision
variable unchanged.

The reward is based on profit. A decision with higher profit gives a better
reward, which increases the corresponding Q-value. After many episodes, the
agent learns which decision combinations are more profitable.

## 6. Exploration and Learning Rate Decay

The project uses two types of decay:

```text
epsilon decay: exploration gradually decreases
alpha decay: learning rate gradually decreases
```

This structure allows the agent to explore widely at the beginning and then
gradually stabilize around better decisions.

## 7. Termination Condition

The termination condition is based on both policy stability and value stability.

Policy stability:

```text
abs(profit_new - profit_old) < 1e-4
```

Value stability:

```text
average_delta_Q < 5e-3
```

Persistence requirement:

```text
Both conditions must hold for 50 consecutive episodes.
```

This prevents the learning process from stopping just because one episode
happened to look stable.

## 8. Validation

The assignment requires:

1. Report the optimal price and advertising level.
2. Keep all decision variables strictly positive.
3. Clearly specify the termination condition.
4. Ensure the final profit is not negative.

The project satisfies these requirements as follows:

| Requirement | Explanation |
| --- | --- |
| Optimal price and advertising are reported | Final learned decisions are recorded for each case |
| Strictly positive actions | Decision grids start above zero |
| Explicit termination condition | Profit and Q-value stability are both checked |
| Non-negative final profit | Negative-profit decisions are penalized |

## 9. Economic Interpretation

The main result is that advertising is useful, but only up to a point. Because
advertising has diminishing returns, excessive advertising does not maximize
profit.

Price also has a trade-off. A higher price increases unit margin, but it lowers
demand. The optimal price balances these two effects.

The Stackelberg cases show that the timing and ownership of decisions matter.
When the supplier and retailer optimize separately, the outcome can differ from
the integrated-firm case because each party maximizes its own profit rather than
the total channel profit.
