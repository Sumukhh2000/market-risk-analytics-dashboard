# Market Risk Analytics & Limit Monitoring Dashboard

## Overview

A Python-based market risk analytics framework developed to measure, monitor and communicate portfolio market risk using quantitative risk measures and scenario analysis.

The project combines traditional and model-based volatility estimation, Value at Risk (VaR), Expected Shortfall, stress testing, risk decomposition and risk-limit monitoring into a single analytical framework.

---

## Objectives

- Measure portfolio market risk using multiple VaR methodologies
- Estimate volatility using Historical, EWMA and GARCH models
- Evaluate tail risk using Expected Shortfall
- Identify major contributors to portfolio risk
- Assess portfolio resilience under adverse market scenarios
- Monitor risk utilization against predefined limits

---

## Risk Analytics Framework
## Visual Risk Analysis

### Value at Risk Comparison

Comparison of Historical, Parametric and Monte Carlo VaR estimates.

![VaR Comparison](var_comparison.png)

### Volatility Model Comparison

Comparison of Historical, EWMA and GARCH volatility estimates.

![Volatility Comparison](volatility_comparison.png)

### Risk Contribution

Risk contribution across individual portfolio holdings.

![Risk Contribution](risk_contribution.png)

### Stress Testing

Portfolio losses under adverse market scenarios.

![Stress Testing](stress_testing.png)

### 1. Volatility Modelling

Three approaches were used to estimate portfolio volatility:

- Historical Volatility
- EWMA Volatility
- GARCH Volatility

| Model | Latest Volatility |
|------|------------------:|
| Historical | 15.27% |
| EWMA | 17.25% |
| GARCH | 21.74% |

GARCH produced the highest volatility estimate, indicating greater sensitivity to recent market dynamics and volatility clustering.

---

### 2. Value at Risk

The portfolio was evaluated using multiple VaR methodologies:

- Historical VaR
- Parametric VaR
- Monte Carlo VaR

| Risk Measure | Risk | Potential Loss |
|-------------|-----:|---------------:|
| Historical VaR | 3.20% | ₹319,963 |
| Parametric VaR | 3.38% | ₹337,591 |
| Monte Carlo VaR | 3.24% | ₹323,935 |

These measures provide alternative views of potential portfolio losses under normal market conditions.

---

### 3. Expected Shortfall

Expected Shortfall was used to estimate the average loss beyond the VaR threshold.

**Portfolio Expected Shortfall: 4.57%**

**Potential Loss: approximately ₹457,256**

ES provides additional tail-risk information that is not captured by VaR alone.

---

## Risk Decomposition

Portfolio risk was decomposed using:

- Marginal VaR
- Component VaR
- Risk Contribution

The analysis identified **NVDA as the highest risk contributor**, accounting for approximately **36.08% of total portfolio risk**, despite having a 25% portfolio weight.

This demonstrates the importance of looking beyond portfolio weights when assessing risk concentration.

---

## Stress Testing

The portfolio was subjected to adverse market scenarios to evaluate potential losses under extreme conditions.

Example scenarios included:

- Mild Downturn
- Moderate Downturn
- Severe Downturn
- Extreme Downturn
- Technology Shock
- Stock-specific shocks

Stress testing complements VaR by evaluating portfolio behaviour under predefined extreme market conditions.

---

## Risk Limit Monitoring

A risk-monitoring framework was developed to compare risk metrics against predefined thresholds.

The framework tracks:

- VaR utilization
- Expected Shortfall utilization
- Volatility utilization
- Stress-loss utilization
- Risk concentration
- Other portfolio risk indicators

Risk indicators are classified as:

- **NORMAL**
- **WARNING**
- **BREACH**

This provides a simple framework for escalation and enhanced risk monitoring.

---

## Key Findings

- GARCH generated the highest volatility estimate at **21.74%**
- Portfolio Historical VaR was approximately **₹3.20 lakh**
- Portfolio Expected Shortfall was approximately **₹4.57 lakh**
- **NVDA was the largest risk contributor at 36.08%**
- Risk decomposition showed that portfolio risk is not proportional to portfolio weights
- Stress testing demonstrated significantly higher potential losses under severe market conditions
- Risk-limit monitoring can be used to identify areas requiring enhanced monitoring before an actual limit breach occurs

---

## Technologies Used

- Python
- Pandas
- NumPy
- SciPy
- Matplotlib
- yfinance
- ARCH / GARCH modelling

---

## Market Risk Concepts Demonstrated

**Market Risk**

- Value at Risk (VaR)
- Expected Shortfall
- Volatility
- Stress Testing
- Scenario Analysis
- Risk Limits
- Risk Utilization

**Risk Decomposition**

- Marginal VaR
- Component VaR
- Risk Contribution
- Risk Concentration

**Volatility Modelling**

- Historical Volatility
- EWMA
- GARCH

---

## Project Structure

```text
market-risk-analytics-dashboard/
│
├── market_risk_analytics_dashboard.py
├── README.md
├── charts/
└── requirements.txt
