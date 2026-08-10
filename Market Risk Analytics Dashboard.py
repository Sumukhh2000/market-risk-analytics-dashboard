#!/usr/bin/env python
# coding: utf-8

# **Objective**
# 
# Build a Python application that can analyze any equity portfolio and generate a professional market risk report.
# *Portfolio performance
# *Volatility analysis
# *VaR
# *Expected Shortfall
# *GARCH Forecast
# *Stress Testing
# *Backtesting
# *Risk Attribution
# *Factor Exposure
# *Executive Summary

# # Enterprise Market Risk Dashboard
# 
# ## Project Overview
# 
# This project develops an enterprise market-risk dashboard for a diversified equity portfolio consisting of Apple (AAPL), Microsoft (MSFT), and NVIDIA (NVDA).
# 
# The objective is to quantify and communicate portfolio market risk using multiple complementary risk-management techniques.
# 
# ### Risk Measures Covered
# 
# - Historical Volatility
# - EWMA Volatility
# - GARCH Volatility
# - Historical VaR
# - Parametric VaR
# - Monte Carlo VaR
# - Expected Shortfall
# - Marginal VaR
# - Component VaR
# - Risk Contribution
# - Correlation Analysis
# - Diversification Analysis
# - Stress Testing
# 
# ### Portfolio
# 
# | Stock | Weight |
# |-------|--------|
# | AAPL | 40% |
# | MSFT | 35% |
# | NVDA | 25% |
# 
# **Portfolio Value:** ₹1 Crore  
# **VaR Confidence Level:** 95%

# ## Methodology
# 
# The analysis follows a multi-layered market-risk framework:
# 
# **Market Data**
# ↓
# **Daily Returns**
# ↓
# **Volatility Estimation**
# ↓
# Historical / EWMA / GARCH
# ↓
# **Downside Risk**
# ↓
# Historical VaR / Parametric VaR / Monte Carlo VaR
# ↓
# **Tail Risk**
# ↓
# Expected Shortfall
# ↓
# **Portfolio Risk Attribution**
# ↓
# Marginal VaR / Component VaR / Risk Contribution
# ↓
# **Diversification**
# ↓
# Correlation / Diversification Ratio
# ↓
# **Extreme Scenario Analysis**
# ↓
# Stress Testing

# In[1]:


import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

import yfinance as yf

from scipy.stats import norm

import statsmodels.api as sm

from arch import arch_model


# In[2]:


portfolio = pd.read_csv(r"C:\Users\sumuk\OneDrive\Desktop\Enterprise Market Risk Dashboard\data\portfolio.csv")

portfolio


# In[3]:


print(portfolio)

print()

print("Total Weight =", portfolio["Weight"].sum())


# In[4]:


tickers = portfolio["Ticker"].tolist()

print(tickers)


# In[5]:


start_date = "2020-01-01"
end_date = "2025-01-01"

prices = yf.download(
    tickers,
    start=start_date,
    end=end_date,
    auto_adjust=True
)["Close"]


# In[6]:


prices.head()


# In[7]:


prices.isnull().sum()


# In[8]:


returns = prices.pct_change()

returns.head()


# In[9]:


returns = returns.dropna()

returns.head()


# In[10]:


print(returns.shape)


# In[11]:


weights = portfolio["Weight"].values

portfolio_returns = returns.dot(weights)

portfolio_returns.head()


# In[12]:


portfolio_returns = pd.DataFrame(
    portfolio_returns,
    columns=["Portfolio Return"]
)

portfolio_returns.head()


# In[13]:


# Historical Volatility


# In[14]:


window = 30

historical_vol = (
    portfolio_returns["Portfolio Return"]
    .rolling(window)
    .std()
)


# In[15]:


historical_vol = historical_vol * np.sqrt(252)


# In[16]:


portfolio_returns["Historical Volatility"] = historical_vol


# In[17]:


portfolio_returns.tail()


# In[18]:


# Comparing Historical Volatility with EWMA


# In[19]:


lambda_ = 0.94

ewma_var = np.zeros(len(portfolio_returns))

returns = portfolio_returns["Portfolio Return"].values

ewma_var[0] = np.var(returns[:30])

for i in range(1, len(returns)):
    ewma_var[i] = (
        lambda_ * ewma_var[i-1]
        + (1-lambda_) * returns[i-1]**2
    )


# In[20]:


ewma_vol = np.sqrt(ewma_var) * np.sqrt(252)


# In[21]:


portfolio_returns["EWMA Volatility"] = ewma_vol


# In[22]:


import matplotlib.pyplot as plt

plt.figure(figsize=(14,6))

plt.plot(
    portfolio_returns.index,
    portfolio_returns["Historical Volatility"],
    label="Historical Volatility"
)

plt.plot(
    portfolio_returns.index,
    portfolio_returns["EWMA Volatility"],
    label="EWMA Volatility"
)

plt.title("Historical vs EWMA Volatility")
plt.xlabel("Date")
plt.ylabel("Annualized Volatility")
plt.legend()
plt.grid(True)

plt.show()


# In[23]:


# GARCH Volatility


# In[24]:


from arch import arch_model


# In[25]:


model = arch_model(
    portfolio_returns["Portfolio Return"],
    vol="GARCH",
    p=1,
    q=1,
    mean="Constant"
)


# In[26]:


result = model.fit(disp="off")


# In[27]:


print(result.summary())


# In[28]:


garch_vol = result.conditional_volatility * np.sqrt(252)


# In[29]:


portfolio_returns["GARCH Volatility"] = garch_vol


# In[30]:


portfolio_returns.tail()


# In[31]:


plt.figure(figsize=(15,6))

plt.plot(
    portfolio_returns.index,
    portfolio_returns["Historical Volatility"],
    label="Historical Volatility"
)

plt.plot(
    portfolio_returns.index,
    portfolio_returns["EWMA Volatility"],
    label="EWMA Volatility"
)

plt.plot(
    portfolio_returns.index,
    portfolio_returns["GARCH Volatility"],
    label="GARCH Volatility"
)

plt.title("Volatility Comparison")
plt.xlabel("Date")
plt.ylabel("Annualized Volatility")
plt.legend()

plt.grid(True)

plt.show()


# In[32]:


confidence_level = 0.95

historical_var = np.percentile(
    portfolio_returns["Portfolio Return"],
    (1 - confidence_level) * 100
)

print("Historical VaR (95%):", historical_var)


# In[33]:


portfolio_value = 10_000_000


# In[34]:


portfolio_value = 10000000

historical_var_rupees = abs(historical_var) * portfolio_value

print("Historical VaR (₹):", historical_var_rupees)


# In[35]:


portfolio_std = portfolio_returns["Portfolio Return"].std()

print("Daily Portfolio Volatility:", portfolio_std)


# In[36]:


confidence_level = 0.95


# In[37]:


z_score = norm.ppf(confidence_level)

print("Z-score:", z_score)


# In[38]:


parametric_var = z_score * portfolio_std

print("Parametric VaR (%):", parametric_var)


# In[39]:


portfolio_value = 10000000


# In[40]:


parametric_var_rupees = parametric_var * portfolio_value

print("Parametric VaR (₹):", parametric_var_rupees)


# In[41]:


portfolio_mean = portfolio_returns["Portfolio Return"].mean()
portfolio_std = portfolio_returns["Portfolio Return"].std()

print("Mean Return:", portfolio_mean)
print("Std Dev:", portfolio_std)


# In[42]:


num_simulations = 10000

simulated_returns = np.random.normal(
    loc=portfolio_mean,
    scale=portfolio_std,
    size=num_simulations
)

print(simulated_returns[:10])


# In[43]:


plt.figure(figsize=(12,6))

plt.hist(
    simulated_returns,
    bins=50,
    edgecolor="black"
)

plt.title("Monte Carlo Simulated Portfolio Returns")
plt.xlabel("Portfolio Return")
plt.ylabel("Frequency")

plt.show()


# In[44]:


monte_carlo_var = np.percentile(
    simulated_returns,
    5
)

print("Monte Carlo VaR (%):", monte_carlo_var)


# In[45]:


monte_carlo_var_rupees = abs(monte_carlo_var) * portfolio_value

print("Monte Carlo VaR (₹):", monte_carlo_var_rupees)


# In[46]:


print("Historical VaR (%):", historical_var)
print("Parametric VaR (%):", parametric_var)
print("Monte Carlo VaR (%):", monte_carlo_var)


# In[47]:


historical_es = portfolio_returns[
    portfolio_returns["Portfolio Return"] <= historical_var
]["Portfolio Return"].mean()

print("Historical Expected Shortfall (%):", historical_es)


# In[48]:


historical_es = portfolio_returns[
    portfolio_returns["Portfolio Return"] <= historical_var
]["Portfolio Return"].mean()

print("Historical Expected Shortfall (%):", historical_es)


# In[49]:


historical_es_rupees = abs(historical_es) * portfolio_value

print("Historical Expected Shortfall (₹):", historical_es_rupees)


# ## Utility Functions

# In[50]:


#Test Function 1

def download_prices(tickers, start_date, end_date):
    """
    Downloads historical adjusted closing prices.
    """

    prices = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True
    )["Close"]

    return prices


# In[51]:


prices_test = download_prices(
    tickers,
    start_date,
    end_date
)

prices_test.head()


# In[52]:


print(prices_test.shape)


# In[53]:


print(prices_test.isnull().sum())


# In[54]:


print(prices_test.columns)


# In[55]:


#Test Function 2: Returns
def calculate_returns(prices):
    """
    Calculates daily percentage returns.
    """

    returns = prices.pct_change().dropna()

    return returns


# In[56]:


returns_test = calculate_returns(prices_test)

returns_test.head()


# In[57]:


print(returns_test.isnull().sum())


# In[58]:


print(returns_test.shape)


# In[59]:


#Create Function #3: Portfolio Returns
def calculate_portfolio_returns(returns, weights):
    """
    Calculates daily portfolio returns
    using weighted stock returns.
    """

    portfolio_return = returns.dot(weights)

    return portfolio_return


# In[60]:


portfolio_returns_test = calculate_portfolio_returns(
    returns_test,
    weights
)


# In[61]:


portfolio_returns_test.head()


# In[62]:


def calculate_portfolio_returns(returns, weights):
    """
    Calculates daily portfolio returns
    using weighted stock returns.
    """

    portfolio_return = returns.dot(weights)

    portfolio_return = pd.DataFrame(
        portfolio_return,
        columns=["Portfolio Return"]
    )

    return portfolio_return


# In[63]:


portfolio_returns_test = calculate_portfolio_returns(
    returns_test,
    weights
)

portfolio_returns_test.head()


# In[64]:


comparison = pd.concat(
    [
        portfolio_returns["Portfolio Return"].rename("Original"),
        portfolio_returns_test["Portfolio Return"].rename("New")
    ],
    axis=1
)

comparison.head(10)


# In[65]:


np.allclose(
    portfolio_returns["Portfolio Return"],
    portfolio_returns_test["Portfolio Return"]
)


# ## Volatility Models

# In[66]:


portfolio_returns["Historical Volatility"] = (
    portfolio_returns["Portfolio Return"]
    .rolling(30)
    .std()
    * np.sqrt(252)
)


# In[67]:


def calculate_historical_volatility(
    portfolio_returns,
    window=30
):
    """
    Calculates rolling historical volatility
    and annualizes it.
    """

    volatility = (
        portfolio_returns["Portfolio Return"]
        .rolling(window)
        .std()
        * np.sqrt(252)
    )

    return volatility


# In[68]:


historical_volatility_test = calculate_historical_volatility(
    portfolio_returns_test,
    window=30
)

historical_volatility_test.tail()


# In[69]:


portfolio_returns["Historical Volatility"]


# In[70]:


np.allclose(
    portfolio_returns["Historical Volatility"].dropna(),
    historical_volatility_test.dropna()
)


# In[71]:


def calculate_ewma_volatility(
    portfolio_returns,
    decay=0.94
):
    """
    Calculates EWMA volatility and annualizes it.
    """

    volatility = (
        portfolio_returns["Portfolio Return"]
        .ewm(alpha=1 - decay)
        .std(bias=True)
        * np.sqrt(252)
    )

    return volatility


# In[72]:


ewma_volatility_test = calculate_ewma_volatility(
    portfolio_returns_test,
    decay=0.94
)

ewma_volatility_test.tail()


# In[73]:


np.allclose(
    portfolio_returns["EWMA Volatility"].dropna(),
    ewma_volatility_test.dropna()
)


# In[74]:


print("Lambda:", lambda_)


# In[75]:


def calculate_ewma_volatility(
    portfolio_returns,
    decay=0.94,
    initial_window=30
):
    """
    Calculates EWMA volatility using the same
    recursive methodology as the original model.
    """

    returns = portfolio_returns["Portfolio Return"].values

    ewma_var = np.zeros(len(returns))

    # Initial variance
    ewma_var[0] = np.var(returns[:initial_window])

    # Recursive EWMA variance
    for i in range(1, len(returns)):
        ewma_var[i] = (
            decay * ewma_var[i - 1]
            + (1 - decay) * returns[i - 1] ** 2
        )

    # Annualized volatility
    ewma_volatility = (
        np.sqrt(ewma_var) * np.sqrt(252)
    )

    return pd.Series(
        ewma_volatility,
        index=portfolio_returns.index
    )


# In[76]:


ewma_volatility_test = calculate_ewma_volatility(
    portfolio_returns_test,
    decay=lambda_
)

ewma_volatility_test.tail()


# In[77]:


np.allclose(
    portfolio_returns["EWMA Volatility"].dropna(),
    ewma_volatility_test.dropna()
)


# In[78]:


from arch import arch_model


# In[79]:


def calculate_garch_volatility(
    portfolio_returns
):
    """
    Fits a GARCH(1,1) model and returns
    annualized conditional volatility.
    """

    returns = (
        portfolio_returns["Portfolio Return"]
        .dropna()
        * 100
    )

    model = arch_model(
        returns,
        vol="Garch",
        p=1,
        q=1,
        mean="Constant",
        dist="normal"
    )

    fitted_model = model.fit(
        disp="off"
    )

    volatility = (
        fitted_model.conditional_volatility
        / 100
        * np.sqrt(252)
    )

    return volatility


# In[80]:


garch_volatility_test = calculate_garch_volatility(
    portfolio_returns_test
)

garch_volatility_test.tail()


# In[81]:


np.allclose(
    portfolio_returns["GARCH Volatility"].dropna(),
    garch_volatility_test.dropna(),
    atol=1e-6
)


# In[82]:


volatility_test = pd.DataFrame(index=portfolio_returns_test.index)

volatility_test["Portfolio Return"] = (
    portfolio_returns_test["Portfolio Return"]
)

volatility_test["Historical Volatility"] = (
    historical_volatility_test
)

volatility_test["EWMA Volatility"] = (
    ewma_volatility_test
)

volatility_test["GARCH Volatility"] = (
    garch_volatility_test
)

volatility_test.tail()


# In[83]:


volatility_test = pd.DataFrame(index=portfolio_returns_test.index)

volatility_test["Portfolio Return"] = (
    portfolio_returns_test["Portfolio Return"]
)

volatility_test["Historical Volatility"] = (
    historical_volatility_test
)

volatility_test["EWMA Volatility"] = (
    ewma_volatility_test
)

volatility_test["GARCH Volatility"] = (
    garch_volatility_test
)

volatility_test.tail()


# In[84]:


np.allclose(
    portfolio_returns["Historical Volatility"].dropna(),
    historical_volatility_test.dropna()
)


# In[85]:


np.allclose(
    portfolio_returns["EWMA Volatility"].dropna(),
    ewma_volatility_test.dropna()
)


# In[86]:


np.allclose(
    portfolio_returns["EWMA Volatility"].dropna(),
    ewma_volatility_test.dropna()
)


# ## Value at Risk (VaR)

# In[87]:


def calculate_historical_var(
    portfolio_returns,
    confidence_level=0.95
):
    """
    Calculates Historical VaR from the empirical
    distribution of portfolio returns.
    """

    returns = portfolio_returns["Portfolio Return"].dropna()

    var = returns.quantile(1 - confidence_level)

    return var


# In[88]:


historical_var_test = calculate_historical_var(
    portfolio_returns_test,
    confidence_level=0.95
)

print("Historical VaR:", historical_var_test)


# In[89]:


np.isclose(
    historical_var,
    historical_var_test
)


# In[90]:


parametric_var = z_score * portfolio_std


# In[91]:


from scipy.stats import norm

def calculate_parametric_var(
    portfolio_returns,
    confidence_level=0.95
):
    """
    Calculates Parametric VaR assuming normally
    distributed portfolio returns.
    """

    returns = portfolio_returns["Portfolio Return"].dropna()

    portfolio_std = returns.std()

    z_score = norm.ppf(confidence_level)

    var = z_score * portfolio_std

    return var


# In[92]:


parametric_var_test = calculate_parametric_var(
    portfolio_returns_test,
    confidence_level=0.95
)

print("Parametric VaR:", parametric_var_test)


# In[93]:


np.isclose(
    parametric_var,
    parametric_var_test
)


# In[94]:


def calculate_monte_carlo_var(
    portfolio_returns,
    confidence_level=0.95,
    simulations=10000,
    random_seed=42
):
    """
    Calculates Monte Carlo VaR by simulating portfolio
    returns from a normal distribution.
    """

    returns = portfolio_returns["Portfolio Return"].dropna()

    mean_return = returns.mean()
    portfolio_std = returns.std()

    np.random.seed(random_seed)

    simulated_returns = np.random.normal(
        mean_return,
        portfolio_std,
        simulations
    )

    var = np.quantile(
        simulated_returns,
        1 - confidence_level
    )

    return var


# In[95]:


monte_carlo_var_test = calculate_monte_carlo_var(
    portfolio_returns_test,
    confidence_level=0.95,
    simulations=10000,
    random_seed=42
)

print("Monte Carlo VaR:", monte_carlo_var_test)


# In[96]:


np.isclose(
    historical_var,
    historical_var_test
)


# In[97]:


np.isclose(
    parametric_var,
    parametric_var_test
)


# In[98]:


print("Original Monte Carlo VaR:", monte_carlo_var)
print("New Monte Carlo VaR:", monte_carlo_var_test)


# # Expected Shortfall

# In[99]:


def calculate_historical_es(
    portfolio_returns,
    confidence_level=0.95
):
    """
    Calculates Historical Expected Shortfall (ES).

    ES is the average portfolio return in the
    worst (1 - confidence_level) portion of returns.
    """

    returns = portfolio_returns["Portfolio Return"].dropna()

    var = returns.quantile(1 - confidence_level)

    worst_returns = returns[returns <= var]

    es = worst_returns.mean()

    return es


# In[100]:


historical_es_test = calculate_historical_es(
    portfolio_returns_test,
    confidence_level=0.95
)

print("Historical Expected Shortfall:", historical_es_test)


# In[101]:


np.isclose(
    historical_es,
    historical_es_test
)


# In[102]:


def calculate_risk_metrics(
    portfolio_returns,
    portfolio_value=10_000_000,
    confidence_level=0.95,
    monte_carlo_simulations=10000,
    random_seed=42
):

    # --------------------------------
    # 1. Basic portfolio statistics
    # --------------------------------

    returns = portfolio_returns["Portfolio Return"].dropna()

    daily_return = returns.mean()
    daily_volatility = returns.std()

    # --------------------------------
    # 2. Historical Volatility
    # --------------------------------

    historical_volatility = returns.rolling(30).std() * np.sqrt(252)

    # --------------------------------
    # 3. EWMA Volatility
    # --------------------------------

    lambda_ = 0.94

    ewma_var = np.zeros(len(returns))
    return_values = returns.values

    ewma_var[0] = np.var(return_values[:30])

    for i in range(1, len(return_values)):
        ewma_var[i] = (
            lambda_ * ewma_var[i-1]
            + (1 - lambda_) * return_values[i-1]**2
        )

    ewma_volatility = (
        np.sqrt(ewma_var) * np.sqrt(252)
    )

    # --------------------------------
    # 4. Historical VaR
    # --------------------------------

    historical_var = returns.quantile(
        1 - confidence_level
    )

    # --------------------------------
    # 5. Parametric VaR
    # --------------------------------

    z_score = norm.ppf(confidence_level)

    parametric_var = (
        z_score * daily_volatility
    )

    # --------------------------------
    # 6. Monte Carlo VaR
    # --------------------------------

    np.random.seed(random_seed)

    simulated_returns = np.random.normal(
        daily_return,
        daily_volatility,
        monte_carlo_simulations
    )

    monte_carlo_var = np.quantile(
        simulated_returns,
        1 - confidence_level
    )

    # --------------------------------
    # 7. Historical Expected Shortfall
    # --------------------------------

    worst_returns = returns[
        returns <= historical_var
    ]

    historical_es = worst_returns.mean()

    # --------------------------------
    # 8. Convert percentage risks
    #    into rupee amounts
    # --------------------------------

    historical_var_rupees = (
        abs(historical_var) * portfolio_value
    )

    parametric_var_rupees = (
        abs(parametric_var) * portfolio_value
    )

    monte_carlo_var_rupees = (
        abs(monte_carlo_var) * portfolio_value
    )

    historical_es_rupees = (
        abs(historical_es) * portfolio_value
    )

    # --------------------------------
    # 9. Return everything
    # --------------------------------

    return {
        "daily_return": daily_return,
        "daily_volatility": daily_volatility,
        "historical_volatility": historical_volatility,
        "ewma_volatility": ewma_volatility,
        "historical_var": historical_var,
        "parametric_var": parametric_var,
        "monte_carlo_var": monte_carlo_var,
        "historical_es": historical_es,
        "historical_var_rupees": historical_var_rupees,
        "parametric_var_rupees": parametric_var_rupees,
        "monte_carlo_var_rupees": monte_carlo_var_rupees,
        "historical_es_rupees": historical_es_rupees
    }


# In[103]:


risk_metrics = calculate_risk_metrics(
    portfolio_returns
)


# In[104]:


print("Daily Return:",
      risk_metrics["daily_return"])

print("Daily Volatility:",
      risk_metrics["daily_volatility"])

print("Historical VaR:",
      risk_metrics["historical_var"])

print("Parametric VaR:",
      risk_metrics["parametric_var"])

print("Monte Carlo VaR:",
      risk_metrics["monte_carlo_var"])

print("Historical ES:",
      risk_metrics["historical_es"])


# In[105]:


print(
    "Historical VaR (₹):",
    risk_metrics["historical_var_rupees"]
)

print(
    "Parametric VaR (₹):",
    risk_metrics["parametric_var_rupees"]
)

print(
    "Monte Carlo VaR (₹):",
    risk_metrics["monte_carlo_var_rupees"]
)

print(
    "Historical ES (₹):",
    risk_metrics["historical_es_rupees"]
)


# In[106]:


risk_summary = pd.DataFrame({
    "Metric": [
        "Portfolio Value",
        "Daily Return",
        "Daily Volatility",
        "Historical VaR",
        "Parametric VaR",
        "Monte Carlo VaR",
        "Historical Expected Shortfall"
    ],

    "Value": [
        10_000_000,
        risk_metrics["daily_return"],
        risk_metrics["daily_volatility"],
        risk_metrics["historical_var"],
        risk_metrics["parametric_var"],
        risk_metrics["monte_carlo_var"],
        risk_metrics["historical_es"]
    ]
})

risk_summary


# In[107]:


from arch import arch_model
import numpy as np

# Convert returns to percentage terms for GARCH
returns_pct = portfolio_returns["Portfolio Return"] * 100

# Fit GARCH(1,1) model
garch_model = arch_model(
    returns_pct,
    vol="Garch",
    p=1,
    q=1,
    mean="Constant"
)

garch_result = garch_model.fit(disp="off")

# Conditional volatility from GARCH
garch_volatility = garch_result.conditional_volatility / 100

# Annualize volatility
garch_volatility = garch_volatility * np.sqrt(252)

garch_volatility.tail()


# In[108]:


portfolio_returns["GARCH Volatility"] = garch_volatility

portfolio_returns.tail()


# In[109]:


volatility_summary = pd.DataFrame({
    "Model": [
        "Historical",
        "EWMA",
        "GARCH"
    ],

    "Latest Volatility": [
        portfolio_returns["Historical Volatility"].dropna().iloc[-1],
        portfolio_returns["EWMA Volatility"].dropna().iloc[-1],
        portfolio_returns["GARCH Volatility"].dropna().iloc[-1]
    ]
})

volatility_summary


# In[110]:


portfolio_value = 10_000_000

risk_summary_rupees = pd.DataFrame({
    "Risk Measure": [
        "Historical VaR",
        "Parametric VaR",
        "Monte Carlo VaR",
        "Expected Shortfall"
    ],

    "Risk (%)": [
        abs(historical_var),
        abs(parametric_var),
        abs(monte_carlo_var),
        abs(historical_es)
    ]
})

risk_summary_rupees["Potential Loss (₹)"] = (
    risk_summary_rupees["Risk (%)"] * portfolio_value
)

risk_summary_rupees


# In[111]:


dashboard_metrics = pd.DataFrame({
    "Metric": [
        "Portfolio Value",
        "Daily Return",
        "Daily Volatility",
        "Historical Volatility",
        "EWMA Volatility",
        "GARCH Volatility",
        "Historical VaR",
        "Parametric VaR",
        "Monte Carlo VaR",
        "Expected Shortfall"
    ],

    "Value": [
        portfolio_value,
        portfolio_returns["Portfolio Return"].mean(),
        portfolio_std,
        portfolio_returns["Historical Volatility"].dropna().iloc[-1],
        portfolio_returns["EWMA Volatility"].dropna().iloc[-1],
        portfolio_returns["GARCH Volatility"].dropna().iloc[-1],
        abs(historical_var) * portfolio_value,
        abs(parametric_var) * portfolio_value,
        abs(monte_carlo_var) * portfolio_value,
        abs(historical_es) * portfolio_value
    ]
})

dashboard_metrics


# In[112]:


dashboard_timeseries = portfolio_returns[
    [
        "Portfolio Return",
        "Historical Volatility",
        "EWMA Volatility",
        "GARCH Volatility"
    ]
].copy()

dashboard_timeseries.tail()


# In[113]:


dashboard_timeseries.isna().sum()


# In[114]:


portfolio_allocation = pd.DataFrame({
    "Stock": [
        "Apple",
        "Microsoft",
        "NVIDIA"
    ],

    "Weight": [
        0.40,
        0.35,
        0.25
    ]
})

portfolio_allocation


# In[115]:


dashboard_timeseries.tail()


# In[116]:


dashboard_timeseries.isna().sum()


# In[117]:


portfolio_allocation


# In[118]:


volatility_chart_data = dashboard_timeseries[
    [
        "Historical Volatility",
        "EWMA Volatility",
        "GARCH Volatility"
    ]
].dropna()

volatility_chart_data.head()


# In[119]:


volatility_chart_data.shape


# In[120]:


import matplotlib.pyplot as plt

plt.figure(figsize=(14, 6))

plt.plot(
    volatility_chart_data.index,
    volatility_chart_data["Historical Volatility"],
    label="Historical"
)

plt.plot(
    volatility_chart_data.index,
    volatility_chart_data["EWMA Volatility"],
    label="EWMA"
)

plt.plot(
    volatility_chart_data.index,
    volatility_chart_data["GARCH Volatility"],
    label="GARCH"
)

plt.title("Portfolio Volatility — Model Comparison")

plt.xlabel("Date")
plt.ylabel("Annualized Volatility")

plt.legend()

plt.grid(True)

plt.show()


# In[121]:


volatility_chart_data = dashboard_timeseries[
    [
        "Historical Volatility",
        "EWMA Volatility",
        "GARCH Volatility"
    ]
].dropna()


# In[122]:


volatility_chart_data.shape


# In[123]:


volatility_chart_data.tail()


# In[124]:


volatility_chart_data.count()


# In[125]:


var_chart_data = pd.DataFrame({
    "Method": [
        "Historical VaR",
        "Parametric VaR",
        "Monte Carlo VaR"
    ],
    "Potential Loss": [
        abs(historical_var) * portfolio_value,
        abs(parametric_var) * portfolio_value,
        abs(monte_carlo_var) * portfolio_value
    ]
})

var_chart_data


# In[126]:


plt.figure(figsize=(10, 6))

plt.bar(
    var_chart_data["Method"],
    var_chart_data["Potential Loss"]
)

plt.title("Value at Risk Comparison")
plt.xlabel("VaR Method")
plt.ylabel("Potential Loss (₹)")

plt.grid(axis="y")

plt.show()


# In[127]:


tail_risk_data = pd.DataFrame({
    "Risk Measure": [
        "Historical VaR",
        "Expected Shortfall"
    ],
    "Potential Loss": [
        abs(historical_var) * portfolio_value,
        abs(historical_es) * portfolio_value
    ]
})

tail_risk_data


# In[128]:


plt.figure(figsize=(8, 6))

plt.bar(
    tail_risk_data["Risk Measure"],
    tail_risk_data["Potential Loss"]
)

plt.title("VaR vs Expected Shortfall")
plt.ylabel("Potential Loss (₹)")

plt.grid(axis="y")

plt.show()


# In[129]:


portfolio_allocation = pd.DataFrame({
    "Stock": [
        "Apple",
        "Microsoft",
        "NVIDIA"
    ],
    "Weight": [
        0.40,
        0.35,
        0.25
    ]
})

portfolio_allocation


# In[130]:


portfolio_allocation["Weight"].sum()


# In[131]:


plt.figure(figsize=(7, 7))

plt.pie(
    portfolio_allocation["Weight"],
    labels=portfolio_allocation["Stock"],
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Portfolio Allocation")

plt.show()


# # Enterprise Market Risk Dashboard
# 
# ### AAPL • MSFT • NVIDIA | Market Risk & Tail Risk Analysis

# In[132]:


# Dashboard KPI values

portfolio_value_display = f"₹{portfolio_value/10_000_000:.2f} Cr"

daily_return_display = (
    f"{risk_metrics['daily_return'] * 100:.3f}%"
)

daily_volatility_display = (
    f"{risk_metrics['daily_volatility'] * 100:.2f}%"
)

garch_volatility_display = (
    f"{portfolio_returns['GARCH Volatility'].dropna().iloc[-1] * 100:.2f}%"
)

historical_var_display = (
    f"₹{abs(historical_var) * portfolio_value:,.0f}"
)

parametric_var_display = (
    f"₹{abs(parametric_var) * portfolio_value:,.0f}"
)

monte_carlo_var_display = (
    f"₹{abs(monte_carlo_var) * portfolio_value:,.0f}"
)

es_display = (
    f"₹{abs(historical_es) * portfolio_value:,.0f}"
)


# In[133]:


from IPython.display import HTML, display

display(HTML(f"""
<div style="
    display:grid;
    grid-template-columns:repeat(4, 1fr);
    gap:15px;
    margin:20px 0;
">

    <div style="
        padding:20px;
        border-radius:12px;
        background:#f5f5f5;
        text-align:center;
        border:1px solid #ddd;
    ">
        <div style="font-size:14px;color:#666;">
            PORTFOLIO VALUE
        </div>
        <div style="font-size:28px;font-weight:bold;">
            {portfolio_value_display}
        </div>
    </div>

    <div style="
        padding:20px;
        border-radius:12px;
        background:#f5f5f5;
        text-align:center;
        border:1px solid #ddd;
    ">
        <div style="font-size:14px;color:#666;">
            DAILY RETURN
        </div>
        <div style="font-size:28px;font-weight:bold;">
            {daily_return_display}
        </div>
    </div>

    <div style="
        padding:20px;
        border-radius:12px;
        background:#f5f5f5;
        text-align:center;
        border:1px solid #ddd;
    ">
        <div style="font-size:14px;color:#666;">
            DAILY VOLATILITY
        </div>
        <div style="font-size:28px;font-weight:bold;">
            {daily_volatility_display}
        </div>
    </div>

    <div style="
        padding:20px;
        border-radius:12px;
        background:#f5f5f5;
        text-align:center;
        border:1px solid #ddd;
    ">
        <div style="font-size:14px;color:#666;">
            GARCH VOLATILITY
        </div>
        <div style="font-size:28px;font-weight:bold;">
            {garch_volatility_display}
        </div>
    </div>

</div>
"""))


# ## Risk Assessment

# In[134]:


display(HTML(f"""
<div style="
    display:grid;
    grid-template-columns:repeat(4, 1fr);
    gap:15px;
    margin:20px 0;
">

    <div style="
        padding:20px;
        border-radius:12px;
        background:#f5f5f5;
        text-align:center;
        border:1px solid #ddd;
    ">
        <div style="font-size:14px;color:#666;">
            HISTORICAL VaR
        </div>
        <div style="font-size:26px;font-weight:bold;">
            {historical_var_display}
        </div>
        <div style="font-size:13px;color:#666;">
            95% confidence
        </div>
    </div>

    <div style="
        padding:20px;
        border-radius:12px;
        background:#f5f5f5;
        text-align:center;
        border:1px solid #ddd;
    ">
        <div style="font-size:14px;color:#666;">
            PARAMETRIC VaR
        </div>
        <div style="font-size:26px;font-weight:bold;">
            {parametric_var_display}
        </div>
        <div style="font-size:13px;color:#666;">
            95% confidence
        </div>
    </div>

    <div style="
        padding:20px;
        border-radius:12px;
        background:#f5f5f5;
        text-align:center;
        border:1px solid #ddd;
    ">
        <div style="font-size:14px;color:#666;">
            MONTE CARLO VaR
        </div>
        <div style="font-size:26px;font-weight:bold;">
            {monte_carlo_var_display}
        </div>
        <div style="font-size:13px;color:#666;">
            95% confidence
        </div>
    </div>

    <div style="
        padding:20px;
        border-radius:12px;
        background:#f5f5f5;
        text-align:center;
        border:1px solid #ddd;
    ">
        <div style="font-size:14px;color:#666;">
            EXPECTED SHORTFALL
        </div>
        <div style="font-size:26px;font-weight:bold;">
            {es_display}
        </div>
        <div style="font-size:13px;color:#666;">
            Worst 5% average loss
        </div>
    </div>

</div>
"""))


# ## Volatility Model Comparison

# In[135]:


plt.figure(figsize=(14, 6))

plt.plot(
    volatility_chart_data.index,
    volatility_chart_data["Historical Volatility"] * 100,
    label="Historical"
)

plt.plot(
    volatility_chart_data.index,
    volatility_chart_data["EWMA Volatility"] * 100,
    label="EWMA"
)

plt.plot(
    volatility_chart_data.index,
    volatility_chart_data["GARCH Volatility"] * 100,
    label="GARCH"
)

plt.title("Portfolio Volatility — Model Comparison")
plt.xlabel("Date")
plt.ylabel("Annualized Volatility (%)")

plt.legend()
plt.grid(True, alpha=0.3)

plt.show()


# ### Key Risk Insight

# In[136]:


latest_historical = (
    portfolio_returns["Historical Volatility"]
    .dropna()
    .iloc[-1]
)

latest_ewma = (
    portfolio_returns["EWMA Volatility"]
    .dropna()
    .iloc[-1]
)

latest_garch = (
    portfolio_returns["GARCH Volatility"]
    .dropna()
    .iloc[-1]
)

print(
    f"GARCH estimates the highest current volatility "
    f"at {latest_garch*100:.2f}%, compared with "
    f"{latest_ewma*100:.2f}% under EWMA and "
    f"{latest_historical*100:.2f}% under Historical Volatility."
)


# ## Portfolio Composition

# In[137]:


plt.figure(figsize=(7, 7))

plt.pie(
    portfolio_allocation["Weight"],
    labels=portfolio_allocation["Stock"],
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Portfolio Allocation")

plt.show()


# ## Value at Risk Comparison

# In[138]:


plt.figure(figsize=(9, 6))

plt.bar(
    var_chart_data["Method"],
    var_chart_data["Potential Loss"]
)

plt.title("Value at Risk Comparison")
plt.xlabel("Method")
plt.ylabel("Potential Loss (₹)")

plt.grid(axis="y", alpha=0.3)

plt.show()


# ## Tail Risk Analysis

# In[139]:


plt.figure(figsize=(8, 6))

plt.bar(
    tail_risk_data["Risk Measure"],
    tail_risk_data["Potential Loss"]
)

plt.title("VaR vs Expected Shortfall")
plt.ylabel("Potential Loss (₹)")

plt.grid(axis="y", alpha=0.3)

plt.show()


# In[140]:


es_var_ratio = (
    abs(historical_es) /
    abs(historical_var)
)

print(f"ES / Historical VaR ratio: {es_var_ratio:.2f}")


# In[141]:


fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

# -------------------------
# Portfolio Allocation
# -------------------------

axes[0].pie(
    portfolio_allocation["Weight"],
    labels=portfolio_allocation["Stock"],
    autopct="%1.1f%%",
    startangle=90
)

axes[0].set_title("Portfolio Allocation")


# -------------------------
# VaR Comparison
# -------------------------

axes[1].bar(
    var_chart_data["Method"],
    var_chart_data["Potential Loss"]
)

axes[1].set_title("VaR Comparison")
axes[1].set_ylabel("Potential Loss (₹)")
axes[1].tick_params(axis="x", rotation=15)

axes[1].grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()
plt.show()


# In[142]:


plt.figure(figsize=(10, 5))

plt.bar(
    tail_risk_data["Risk Measure"],
    tail_risk_data["Potential Loss"]
)

plt.title("Tail Risk: VaR vs Expected Shortfall")
plt.ylabel("Potential Loss (₹)")

plt.grid(
    axis="y",
    alpha=0.3
)

plt.show()


# ## Risk Interpretation

# In[143]:


print(
    "The portfolio has an estimated daily volatility of "
    f"{daily_volatility_display}. "
    f"Current annualized volatility ranges from "
    f"{latest_historical*100:.2f}% under the Historical model "
    f"to {latest_garch*100:.2f}% under GARCH. "
    f"At the 95% confidence level, VaR estimates range from "
    f"₹{abs(historical_var)*portfolio_value:,.0f} to "
    f"₹{abs(parametric_var)*portfolio_value:,.0f}. "
    f"Expected Shortfall is approximately "
    f"₹{abs(historical_es)*portfolio_value:,.0f}, "
    "indicating that losses in the extreme tail can "
    "substantially exceed the VaR threshold."
)


# In[144]:


print("Portfolio columns:")
print(portfolio_returns.columns.tolist())

print("\nAvailable covariance-related variables:")
print([
    name for name in globals()
    if "cov" in name.lower()
])


# In[145]:


print("Available weight-related variables:")
print([
    name for name in globals()
    if "weight" in name.lower()
])


# In[146]:


print("All DataFrame variables in the notebook:")

for name, obj in globals().items():
    if isinstance(obj, pd.DataFrame):
        print(name, "→", obj.shape, "→", obj.columns.tolist())


# In[ ]:


cov_matrix = returns_test.cov()

cov_matrix


# In[ ]:


print(weights)
print("Sum of weights:", weights.sum())


# In[ ]:


import numpy as np

portfolio_variance = weights.T @ cov_matrix.values @ weights

portfolio_volatility = np.sqrt(portfolio_variance)

print("Portfolio daily volatility:", portfolio_volatility)


# In[ ]:


from scipy.stats import norm

confidence_level = 0.95
z_score = norm.ppf(confidence_level)

marginal_var = (
    cov_matrix.values @ weights
    / portfolio_volatility
) * z_score

marginal_var


# In[ ]:


component_var = weights * marginal_var

component_var


# In[ ]:


risk_contribution = component_var / component_var.sum()

risk_contribution


# In[ ]:


component_var_df = pd.DataFrame({
    "Stock": ["AAPL", "MSFT", "NVDA"],
    "Weight": weights,
    "Marginal VaR": marginal_var,
    "Component VaR": component_var,
    "Risk Contribution": risk_contribution
})

component_var_df


# In[ ]:


component_var = weights * marginal_var

print(component_var)


# In[ ]:


risk_contribution = component_var / component_var.sum()

print(risk_contribution)


# In[ ]:


component_var_df = pd.DataFrame({
    "Stock": ["AAPL", "MSFT", "NVDA"],
    "Weight": weights,
    "Marginal VaR": marginal_var,
    "Component VaR": component_var,
    "Risk Contribution": risk_contribution
})

component_var_df


# ## Portfolio Risk Contribution

# In[ ]:


plt.figure(figsize=(9, 6))

plt.bar(
    component_var_df["Stock"],
    component_var_df["Risk Contribution"] * 100
)

plt.title("Portfolio Risk Contribution by Stock")
plt.xlabel("Stock")
plt.ylabel("Risk Contribution (%)")

plt.grid(
    axis="y",
    alpha=0.3
)

plt.show()


# In[ ]:


comparison_data = component_var_df[
    ["Stock", "Weight", "Risk Contribution"]
].copy()

comparison_data["Weight"] *= 100
comparison_data["Risk Contribution"] *= 100

comparison_data


# In[ ]:


plt.figure(figsize=(10, 6))

x = np.arange(len(comparison_data))
width = 0.35

plt.bar(
    x - width/2,
    comparison_data["Weight"],
    width,
    label="Portfolio Weight"
)

plt.bar(
    x + width/2,
    comparison_data["Risk Contribution"],
    width,
    label="Risk Contribution"
)

plt.xticks(
    x,
    comparison_data["Stock"]
)

plt.ylabel("Percentage (%)")
plt.title("Portfolio Weight vs Risk Contribution")

plt.legend()
plt.grid(
    axis="y",
    alpha=0.3
)

plt.show()


# ### Risk Contribution Insight

# In[ ]:


highest_risk_stock = component_var_df.loc[
    component_var_df["Risk Contribution"].idxmax(),
    "Stock"
]

highest_risk_contribution = component_var_df[
    "Risk Contribution"
].max()

highest_risk_weight = component_var_df.loc[
    component_var_df["Risk Contribution"].idxmax(),
    "Weight"
]

print(
    f"{highest_risk_stock} contributes "
    f"{highest_risk_contribution*100:.2f}% of total portfolio risk "
    f"despite having a portfolio weight of "
    f"{highest_risk_weight*100:.2f}%."
)


# # Stress Testing

# In[ ]:


stress_shock = -0.10

stress_returns = pd.Series(
    stress_shock,
    index=["AAPL", "MSFT", "NVDA"]
)

portfolio_stress_return = (
    weights * stress_returns
).sum()

stress_loss = (
    portfolio_stress_return * portfolio_value
)

print(f"Portfolio stress return: {portfolio_stress_return:.2%}")
print(f"Potential stress loss: ₹{abs(stress_loss):,.2f}")


# In[ ]:


stress_scenarios = {
    "Mild Downturn": -0.05,
    "Moderate Downturn": -0.10,
    "Severe Downturn": -0.15,
    "Extreme Downturn": -0.20
}

stress_results = []

for scenario, shock in stress_scenarios.items():

    scenario_returns = pd.Series(
        shock,
        index=["AAPL", "MSFT", "NVDA"]
    )

    portfolio_return = (
        weights * scenario_returns
    ).sum()

    loss = abs(portfolio_return * portfolio_value)

    stress_results.append({
        "Scenario": scenario,
        "Portfolio Return": portfolio_return,
        "Potential Loss (₹)": loss
    })

stress_test_data = pd.DataFrame(stress_results)

stress_test_data


# In[ ]:


plt.figure(figsize=(10, 6))

plt.bar(
    stress_test_data["Scenario"],
    stress_test_data["Potential Loss (₹)"]
)

plt.title("Portfolio Stress Test")
plt.xlabel("Stress Scenario")
plt.ylabel("Potential Loss (₹)")

plt.xticks(rotation=15)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.show()


# In[ ]:


stress_10_loss = (
    stress_test_data.loc[
        stress_test_data["Scenario"] == "Moderate Downturn",
        "Potential Loss (₹)"
    ].iloc[0]
)

historical_var_rupees = abs(historical_var) * portfolio_value

stress_to_var = (
    stress_10_loss / historical_var_rupees
)

print(
    f"Stress Loss / Historical VaR: "
    f"{stress_to_var:.2f}x"
)


# In[ ]:


stock_stress_scenarios = {
    "Technology Shock": {
        "AAPL": -0.08,
        "MSFT": -0.10,
        "NVDA": -0.20
    },

    "NVIDIA Specific Shock": {
        "AAPL": 0.00,
        "MSFT": 0.00,
        "NVDA": -0.25
    },

    "Apple Specific Shock": {
        "AAPL": -0.20,
        "MSFT": 0.00,
        "NVDA": 0.00
    }
}

stock_stress_results = []

for scenario, shocks in stock_stress_scenarios.items():

    scenario_returns = pd.Series(shocks)

    portfolio_return = (
        weights * scenario_returns
    ).sum()

    loss = abs(portfolio_return * portfolio_value)

    stock_stress_results.append({
        "Scenario": scenario,
        "Portfolio Return": portfolio_return,
        "Potential Loss (₹)": loss
    })

stock_stress_data = pd.DataFrame(stock_stress_results)

stock_stress_data


# In[ ]:


all_stress_data = pd.concat(
    [
        stress_test_data,
        stock_stress_data
    ],
    ignore_index=True
)

all_stress_data


# In[ ]:


plt.figure(figsize=(12, 6))

plt.bar(
    all_stress_data["Scenario"],
    all_stress_data["Potential Loss (₹)"]
)

plt.title("Portfolio Stress Test - Potential Loss")
plt.xlabel("Stress Scenario")
plt.ylabel("Potential Loss (₹)")

plt.xticks(rotation=30, ha="right")

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()
plt.show()


# In[ ]:


plt.figure(figsize=(12, 6))

bars = plt.bar(
    all_stress_data["Scenario"],
    all_stress_data["Potential Loss (₹)"]
)

plt.title("Portfolio Stress Test - Potential Loss")
plt.xlabel("Stress Scenario")
plt.ylabel("Potential Loss (₹)")

plt.xticks(rotation=30, ha="right")

for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"₹{height/100000:.2f}L",
        ha="center",
        va="bottom"
    )

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()
plt.show()


# In[ ]:


worst_scenario = all_stress_data.loc[
    all_stress_data["Potential Loss (₹)"].idxmax()
]

print("Worst-Case Scenario:")
print("Scenario:", worst_scenario["Scenario"])
print(
    "Potential Loss: ₹"
    f"{worst_scenario['Potential Loss (₹)']:,.2f}"
)
print(
    "Portfolio Return:"
    f" {worst_scenario['Portfolio Return']:.2%}"
)


# ## Correlation

# In[ ]:


stock_returns = prices.pct_change().dropna()

correlation_matrix = stock_returns.corr()

correlation_matrix


# In[ ]:


import matplotlib.pyplot as plt

plt.figure(figsize=(7, 5))

plt.imshow(
    correlation_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns
)

plt.yticks(
    range(len(correlation_matrix.index)),
    correlation_matrix.index
)

# Add correlation values inside the cells
for i in range(len(correlation_matrix.index)):
    for j in range(len(correlation_matrix.columns)):
        plt.text(
            j,
            i,
            f"{correlation_matrix.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.title("Portfolio Stock Correlation Matrix")
plt.tight_layout()
plt.show()


# ## Measuring the Portfolio's diversification benefit

# In[ ]:


annual_stock_volatility = stock_returns.std() * np.sqrt(252)

annual_stock_volatility


# In[ ]:


weighted_average_volatility = (
    annual_stock_volatility["AAPL"] * weights[0]
    + annual_stock_volatility["MSFT"] * weights[1]
    + annual_stock_volatility["NVDA"] * weights[2]
)

print(
    "Weighted Average Individual Volatility:",
    weighted_average_volatility
)


# In[ ]:


annual_covariance_matrix = stock_returns.cov() * 252

annual_covariance_matrix


# In[ ]:


weights_array = np.array(weights)

portfolio_variance = (
    weights_array.T
    @ annual_covariance_matrix.values
    @ weights_array
)

portfolio_volatility = np.sqrt(portfolio_variance)

print(
    "Annualized Portfolio Volatility:",
    portfolio_volatility
)


# In[ ]:


diversification_ratio = (
    weighted_average_volatility
    / portfolio_volatility
)

print(
    "Diversification Ratio:",
    diversification_ratio
)


# ## Management Risk Summary
# 
# How risky is the portfolio currently?
# Which volatility estimate should management pay attention to?
# How large could a normal adverse loss be?
# Which stock is contributing the most risk?
# How does the portfolio behave under extreme stress?

# In[ ]:


parametric_var_rupees = parametric_var * portfolio_value

historical_var_rupees = abs(historical_var) * portfolio_value

monte_carlo_var_rupees = abs(monte_carlo_var) * portfolio_value

expected_shortfall_rupees = abs(historical_es) * portfolio_value

print("Historical VaR: ₹", historical_var_rupees)
print("Parametric VaR: ₹", parametric_var_rupees)
print("Monte Carlo VaR: ₹", monte_carlo_var_rupees)
print("Expected Shortfall: ₹", expected_shortfall_rupees)


# In[ ]:


# Step 26B: Management Risk Summary

management_risk_summary = pd.DataFrame({
    "Risk Indicator": [
        "Portfolio Value",
        "Daily Return",
        "Daily Volatility",
        "Historical Volatility",
        "EWMA Volatility",
        "GARCH Volatility",
        "Historical VaR",
        "Parametric VaR",
        "Monte Carlo VaR",
        "Expected Shortfall",
        "Highest Risk Contributor",
        "Diversification Ratio",
        "Extreme Stress Loss"
    ],

    "Value": [
        portfolio_value,
        portfolio_returns["Portfolio Return"].iloc[-1],
        portfolio_std,
        portfolio_returns["Historical Volatility"].iloc[-1],
        portfolio_returns["EWMA Volatility"].iloc[-1],
        portfolio_returns["GARCH Volatility"].iloc[-1],
        historical_var_rupees,
        parametric_var_rupees,
        monte_carlo_var_rupees,
        expected_shortfall_rupees,
        "NVDA",
        diversification_ratio,
        2000000
    ]
})

management_risk_summary


# In[ ]:


# Step 27: Clean Management Dashboard

final_dashboard = pd.DataFrame({
    "Metric": [
        "Portfolio Value",
        "Daily Return",
        "Daily Volatility",
        "Historical Volatility",
        "EWMA Volatility",
        "GARCH Volatility",
        "Historical VaR",
        "Parametric VaR",
        "Monte Carlo VaR",
        "Expected Shortfall",
        "Highest Risk Contributor",
        "Diversification Ratio",
        "Extreme Stress Loss"
    ],

    "Value": [
        f"₹{portfolio_value:,.0f}",
        f"{portfolio_returns['Portfolio Return'].iloc[-1] * 100:.2f}%",
        f"{portfolio_std * 100:.2f}%",
        f"{portfolio_returns['Historical Volatility'].iloc[-1] * 100:.2f}%",
        f"{portfolio_returns['EWMA Volatility'].iloc[-1] * 100:.2f}%",
        f"{portfolio_returns['GARCH Volatility'].iloc[-1] * 100:.2f}%",
        f"₹{historical_var_rupees:,.0f}",
        f"₹{parametric_var_rupees:,.0f}",
        f"₹{monte_carlo_var_rupees:,.0f}",
        f"₹{expected_shortfall_rupees:,.0f}",
        "NVDA",
        f"{diversification_ratio:.2f}",
        "₹2,000,000"
    ]
})

final_dashboard


# In[ ]:


# Step 28: Management Interpretation

risk_interpretation = pd.DataFrame({
    "Risk Area": [
        "Current Volatility",
        "Volatility Model",
        "VaR",
        "Expected Shortfall",
        "Risk Concentration",
        "Diversification",
        "Stress Risk"
    ],

    "Key Finding": [
        "Daily portfolio volatility is approximately 2.05%.",
        "GARCH produces the highest volatility estimate at approximately 21.74%.",
        "VaR estimates range from approximately ₹3.20 lakh to ₹3.38 lakh.",
        "Expected Shortfall indicates an average tail loss of approximately ₹4.57 lakh.",
        "NVDA is the largest contributor to portfolio risk at approximately 36.08%.",
        "The diversification ratio of 1.13 indicates a diversification benefit.",
        "An extreme downturn scenario produces a potential loss of ₹20 lakh."
    ],

    "Management Interpretation": [
        "The portfolio experiences meaningful day-to-day price fluctuations.",
        "GARCH indicates elevated conditional volatility and should receive particular attention for risk monitoring.",
        "Normal adverse-market losses could be approximately ₹3.2–₹3.4 lakh at the selected confidence level.",
        "Tail losses can materially exceed VaR, highlighting the need for additional risk buffers.",
        "NVDA should receive greater monitoring because it contributes the largest share of portfolio risk.",
        "Portfolio volatility is lower than the weighted-average standalone volatility of the constituent stocks.",
        "The portfolio remains exposed to significant downside under severe market conditions."
    ]
})

risk_interpretation


# In[ ]:


# Step 29: Extreme Stress Loss Percentage

extreme_stress_loss = 2000000

extreme_stress_percentage = (
    extreme_stress_loss / portfolio_value
) * 100

print(
    f"Extreme Stress Loss: ₹{extreme_stress_loss:,.0f}"
)

print(
    f"Extreme Stress Loss (% of Portfolio): "
    f"{extreme_stress_percentage:.2f}%"
)


# # Enterprise Market Risk Dashboard
# 
# ### Portfolio Risk Analytics | Volatility | VaR | Expected Shortfall | Stress Testing
# 
# **Portfolio:** AAPL / MSFT / NVDA  
# **Portfolio Value:** ₹1 Crore  
# **Risk Confidence Level:** 95%

# In[ ]:


from IPython.display import display, HTML

portfolio_value_display = f"₹{portfolio_value/10000000:.2f} Cr"
daily_return_display = f"{portfolio_returns['Portfolio Return'].iloc[-1]*100:.2f}%"
garch_display = f"{portfolio_returns['GARCH Volatility'].iloc[-1]*100:.2f}%"
es_display = f"₹{expected_shortfall_rupees/100000:.2f} Lakh"

display(HTML(f"""
<div style="
    display:flex;
    gap:20px;
    margin:20px 0;
">

<div style="
    flex:1;
    padding:20px;
    border:1px solid #ddd;
    border-radius:10px;
    text-align:center;
">
<h4>Portfolio Value</h4>
<h2>{portfolio_value_display}</h2>
</div>

<div style="
    flex:1;
    padding:20px;
    border:1px solid #ddd;
    border-radius:10px;
    text-align:center;
">
<h4>Daily Return</h4>
<h2>{daily_return_display}</h2>
</div>

<div style="
    flex:1;
    padding:20px;
    border:1px solid #ddd;
    border-radius:10px;
    text-align:center;
">
<h4>GARCH Volatility</h4>
<h2>{garch_display}</h2>
</div>

<div style="
    flex:1;
    padding:20px;
    border:1px solid #ddd;
    border-radius:10px;
    text-align:center;
">
<h4>Expected Shortfall</h4>
<h2>{es_display}</h2>
</div>

</div>
"""))


# from IPython.display import display, HTML
# 
# display(HTML("""
# <div style="
#     border:1px solid #ddd;
#     border-radius:10px;
#     padding:20px;
#     margin:20px 0;
# ">
# 
# <h3>Management Risk Interpretation</h3>
# 
# <p>
# The portfolio exhibits meaningful market risk with elevated conditional
# volatility. GARCH produces the highest volatility estimate among the
# three models, while Expected Shortfall indicates that tail losses can
# materially exceed normal VaR estimates.
# </p>
# 
# <p>
# NVIDIA represents 25% of the portfolio but contributes approximately
# 36.08% of total portfolio risk, making it the primary risk concentration.
# </p>
# 
# <p>
# Diversification provides a meaningful risk reduction, with portfolio
# volatility below the weighted-average standalone volatility of the
# individual holdings.
# </p>
# 
# <p>
# Stress testing demonstrates that severe market conditions can result in
# losses substantially larger than normal-market VaR estimates.
# </p>
# 
# </div>
# """))

# # Management Dashboard
# 
# ## Key Risk Indicators
# 
# The following indicators provide a consolidated view of the portfolio's current market-risk profile.

# ## 1. Portfolio Allocation

# In[ ]:


plt.figure(figsize=(7, 5))

plt.bar(
    portfolio_allocation["Stock"],
    portfolio_allocation["Weight"] * 100
)

plt.title("Portfolio Allocation")
plt.xlabel("Stock")
plt.ylabel("Portfolio Weight (%)")

for i, value in enumerate(
    portfolio_allocation["Weight"] * 100
):
    plt.text(
        i,
        value,
        f"{value:.0f}%",
        ha="center",
        va="bottom"
    )

plt.ylim(0, 50)
plt.grid(axis="y", alpha=0.3)

plt.show()


# ## 2. Volatility Analysis

# In[ ]:


plt.figure(figsize=(8, 5))

plt.bar(
    volatility_summary["Model"],
    volatility_summary["Latest Volatility"] * 100
)

plt.title("Latest Portfolio Volatility by Model")
plt.xlabel("Volatility Model")
plt.ylabel("Volatility (%)")

for i, value in enumerate(
    volatility_summary["Latest Volatility"] * 100
):
    plt.text(
        i,
        value,
        f"{value:.2f}%",
        ha="center",
        va="bottom"
    )

plt.grid(axis="y", alpha=0.3)

plt.show()


# ## 3. VaR and Tail Risk

# In[ ]:


plt.figure(figsize=(9, 5))

plt.bar(
    risk_summary_rupees["Risk Measure"],
    risk_summary_rupees["Potential Loss (₹)"]
)

plt.title("VaR Comparison")
plt.xlabel("Risk Measure")
plt.ylabel("Potential Loss (₹)")

plt.xticks(rotation=20)

for i, value in enumerate(
    risk_summary_rupees["Potential Loss (₹)"]
):
    plt.text(
        i,
        value,
        f"₹{value/100000:.2f}L",
        ha="center",
        va="bottom"
    )

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.show()


# In[ ]:


plt.figure(figsize=(7, 5))

plt.bar(
    tail_risk_data["Risk Measure"],
    tail_risk_data["Potential Loss"]
)

plt.title("VaR vs Expected Shortfall")
plt.xlabel("Risk Measure")
plt.ylabel("Potential Loss (₹)")

for i, value in enumerate(
    tail_risk_data["Potential Loss"]
):
    plt.text(
        i,
        value,
        f"₹{value/100000:.2f}L",
        ha="center",
        va="bottom"
    )

plt.grid(axis="y", alpha=0.3)

plt.show()


# ## 4. Portfolio Risk Contribution

# In[ ]:


plt.figure(figsize=(8, 5))

plt.bar(
    component_var_df["Stock"],
    component_var_df["Risk Contribution"] * 100
)

plt.title("Risk Contribution by Stock")
plt.xlabel("Stock")
plt.ylabel("Contribution to Portfolio Risk (%)")

for i, value in enumerate(
    component_var_df["Risk Contribution"] * 100
):
    plt.text(
        i,
        value,
        f"{value:.2f}%",
        ha="center",
        va="bottom"
    )

plt.grid(axis="y", alpha=0.3)

plt.show()


# ## 5. Portfolio Diversification

# In[ ]:


plt.figure(figsize=(7, 5))

plt.imshow(
    correlation_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns
)

plt.yticks(
    range(len(correlation_matrix.index)),
    correlation_matrix.index
)

for i in range(len(correlation_matrix.index)):
    for j in range(len(correlation_matrix.columns)):
        plt.text(
            j,
            i,
            f"{correlation_matrix.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.title("Portfolio Stock Correlation Matrix")
plt.tight_layout()

plt.show()


# ## 6. Stress Testing

# In[ ]:


plt.figure(figsize=(12, 6))

bars = plt.bar(
    all_stress_data["Scenario"],
    all_stress_data["Potential Loss (₹)"]
)

plt.title("Portfolio Stress Test - Potential Loss")
plt.xlabel("Stress Scenario")
plt.ylabel("Potential Loss (₹)")

plt.xticks(rotation=30, ha="right")

for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width()/2,
        height,
        f"₹{height/100000:.2f}L",
        ha="center",
        va="bottom"
    )

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.show()


# # Executive Risk Summary
# 
# ### Key Findings
# 
# - **Portfolio Value:** ₹1 Crore
# - **GARCH Volatility:** 21.74%, the highest of the three volatility estimates.
# - **VaR:** Normal-market potential losses range between approximately ₹3.20 lakh and ₹3.38 lakh.
# - **Expected Shortfall:** Approximately ₹4.57 lakh, indicating materially larger losses in the tail beyond the VaR threshold.
# - **Highest Risk Contributor:** NVDA contributes approximately 36.08% of total portfolio risk despite having a 25% portfolio weight.
# - **Diversification:** Portfolio volatility of 32.58% is below the weighted-average standalone volatility of 36.82%, producing a diversification ratio of approximately 1.13.
# - **Stress Testing:** The most severe tested scenario results in a potential loss of ₹20 lakh, equivalent to 20% of portfolio value.
# 
# ### Overall Assessment
# 
# The portfolio exhibits meaningful market and concentration risk. While diversification between AAPL, MSFT and NVDA reduces portfolio volatility relative to the weighted-average standalone risk, the relatively high correlations and NVDA's disproportionate contribution to portfolio risk warrant continued monitoring. GARCH indicates elevated conditional volatility, while Expected Shortfall highlights the potential severity of losses beyond the VaR threshold. Stress testing further demonstrates that extreme market conditions can generate losses substantially larger than normal-market VaR estimates.

# # Final Risk Assessment
# 
# ## Overall Assessment
# 
# The portfolio exhibits **moderate-to-high market risk**.
# 
# ### Primary Risk Drivers
# 
# 1. **Elevated volatility:** GARCH volatility of approximately 21.74% is the highest among the three volatility models.
# 2. **Tail risk:** Expected Shortfall of approximately ₹4.57 lakh exceeds the VaR estimates.
# 3. **Risk concentration:** NVIDIA contributes approximately 36.08% of portfolio risk despite representing only 25% of portfolio capital.
# 4. **Sector concentration:** All three holdings have significant technology exposure, increasing sensitivity to technology-sector shocks.
# 5. **Stress vulnerability:** A 20% broad-market shock results in a potential portfolio loss of ₹20 lakh.
# 
# ### Risk Mitigants
# 
# - Diversification across three securities reduces overall portfolio volatility.
# - The portfolio's diversification ratio of approximately 1.13 indicates a measurable diversification benefit.
# - Multiple volatility models provide a broader assessment of changing market conditions.
# - VaR and Expected Shortfall provide complementary measures of normal and tail risk.
# - Stress testing supplements statistical risk measures by examining extreme scenarios.
# 
# ### Management Recommendation
# 
# The portfolio should be monitored using a combination of volatility, VaR, Expected Shortfall, risk-contribution, correlation, and stress-testing measures. Particular attention should be given to NVIDIA because of its disproportionate contribution to portfolio risk. Additional diversification outside the technology sector could further reduce concentration risk.
# 

# In[ ]:


print("========== DATA QUALITY AUDIT ==========")

print("\nPrices")
print("Shape:", prices.shape)
print("Missing values:", prices.isna().sum().sum())

print("\nStock Returns")
print("Shape:", stock_returns.shape)
print("Missing values:", stock_returns.isna().sum().sum())

print("\nPortfolio Returns")
print("Shape:", portfolio_returns.shape)
print("Missing values:",
      portfolio_returns["Portfolio Return"].isna().sum())


# In[ ]:


print("========== PORTFOLIO WEIGHT AUDIT ==========")

print("Weights:", weights)
print("Total weight:", sum(weights))

print("\nWeight check:",
      np.isclose(sum(weights), 1.0))


# In[ ]:


print("========== RISK CONTRIBUTION AUDIT ==========")

risk_contribution_total = component_var_df["Risk Contribution"].sum()

print("Total Risk Contribution:",
      risk_contribution_total)

print("Risk contribution check:",
      np.isclose(risk_contribution_total, 1.0))


# In[ ]:


print("========== STRESS TEST AUDIT ==========")

worst_stress_return = all_stress_data["Portfolio Return"].min()

worst_stress_loss = all_stress_data["Potential Loss (₹)"].max()

calculated_stress_loss = (
    abs(worst_stress_return) * portfolio_value
)

print("Worst stress return:",
      worst_stress_return)

print("Reported worst stress loss:",
      worst_stress_loss)

print("Calculated stress loss:",
      calculated_stress_loss)

print("Stress test check:",
      np.isclose(worst_stress_loss, calculated_stress_loss))


# In[ ]:


print("========== TAIL RISK AUDIT ==========")

var_value = risk_summary_rupees.loc[
    risk_summary_rupees["Risk Measure"] == "Parametric VaR",
    "Potential Loss (₹)"
].iloc[0]

es_value = risk_summary_rupees.loc[
    risk_summary_rupees["Risk Measure"] == "Expected Shortfall",
    "Potential Loss (₹)"
].iloc[0]

print("Parametric VaR:", var_value)
print("Expected Shortfall:", es_value)

print("\nES > VaR check:",
      es_value > var_value)


# In[ ]:


audit_results = pd.DataFrame({
    "Audit": [
        "Missing price values",
        "Missing stock return values",
        "Missing portfolio returns",
        "Portfolio weights sum to 100%",
        "Risk contributions sum to 100%",
        "Stress loss calculation",
        "Expected Shortfall exceeds VaR"
    ],
    "Status": [
        prices.isna().sum().sum() == 0,
        stock_returns.isna().sum().sum() == 0,
        portfolio_returns["Portfolio Return"].isna().sum() == 0,
        np.isclose(sum(weights), 1.0),
        np.isclose(
            component_var_df["Risk Contribution"].sum(),
            1.0
        ),
        np.isclose(
            all_stress_data["Potential Loss (₹)"].max(),
            abs(all_stress_data["Portfolio Return"].min())
            * portfolio_value
        ),
        es_value > var_value
    ]
})

audit_results


# # Executive Risk Summary
# 
# ## Portfolio Risk Assessment
# 
# The ₹1 crore portfolio consisting of AAPL, MSFT and NVDA exhibits moderate-to-high market risk.
# 
# ### Key Findings
# 
# - GARCH produces the highest volatility estimate at approximately **21.74%**, compared with 17.25% for EWMA and 15.27% for historical volatility.
# - Parametric VaR indicates a potential daily loss of approximately **₹3.38 lakh at the 95% confidence level**.
# - Expected Shortfall is approximately **₹4.57 lakh**, demonstrating that losses beyond the VaR threshold can be materially larger.
# - NVIDIA has the highest portfolio risk contribution at approximately **36.08%**, despite representing only 25% of portfolio capital.
# - The portfolio has a diversification ratio of approximately **1.13**, indicating a measurable diversification benefit.
# - Stress testing indicates that an extreme 20% portfolio decline would result in a potential loss of approximately **₹20 lakh**.
# 
# ### Key Risk Concern
# 
# The primary risk concentration is NVIDIA, which contributes disproportionately to total portfolio risk. The portfolio is also concentrated in technology-related equities, increasing sensitivity to sector-specific shocks.
# 
# ### Risk Management Considerations
# 
# Portfolio risk should be monitored using a combination of volatility models, VaR, Expected Shortfall, risk contribution, correlation analysis and stress testing. Additional diversification across sectors could potentially reduce concentration risk.

# # Enterprise Market Risk Dashboard
# 
# ### Portfolio Risk Overview
# 
# **Portfolio Value:** ₹1 Crore  
# **Portfolio:** AAPL 40% | MSFT 35% | NVDA 25%  
# **Confidence Level:** 95%

# In[ ]:


import matplotlib.pyplot as plt

plt.figure(figsize=(7, 5))

plt.pie(
    weights,
    labels=["AAPL", "MSFT", "NVDA"],
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Portfolio Allocation")
plt.show()


# In[ ]:


plt.figure(figsize=(8, 5))

plt.bar(
    volatility_summary["Model"],
    volatility_summary["Latest Volatility"] * 100
)

plt.title("Volatility Model Comparison")
plt.xlabel("Volatility Model")
plt.ylabel("Annualized Volatility (%)")

plt.show()


# In[ ]:


plt.figure(figsize=(9, 5))

plt.bar(
    risk_summary_rupees["Risk Measure"],
    risk_summary_rupees["Potential Loss (₹)"]
)

plt.title("95% VaR and Expected Shortfall")
plt.xlabel("Risk Measure")
plt.ylabel("Potential Loss (₹)")

plt.xticks(rotation=20)

plt.show()


# In[ ]:


plt.figure(figsize=(8, 5))

plt.bar(
    component_var_df["Stock"],
    component_var_df["Risk Contribution"] * 100
)

plt.title("Portfolio Risk Contribution by Stock")
plt.xlabel("Stock")
plt.ylabel("Risk Contribution (%)")

plt.show()


# In[ ]:


plt.figure(figsize=(7, 6))

plt.imshow(
    correlation_matrix,
    interpolation="nearest"
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns
)

plt.yticks(
    range(len(correlation_matrix.index)),
    correlation_matrix.index
)

plt.title("Stock Return Correlation Matrix")

for i in range(len(correlation_matrix.index)):
    for j in range(len(correlation_matrix.columns)):
        plt.text(
            j,
            i,
            f"{correlation_matrix.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.show()


# In[ ]:


plt.figure(figsize=(9, 5))

plt.bar(
    all_stress_data["Scenario"],
    all_stress_data["Potential Loss (₹)"]
)

plt.title("Portfolio Stress Testing")
plt.xlabel("Stress Scenario")
plt.ylabel("Potential Loss (₹)")

plt.xticks(rotation=25)

plt.show()


# In[ ]:


final_dashboard = pd.DataFrame({
    "Metric": [
        "Portfolio Value",
        "Daily Return",
        "Daily Volatility",
        "Historical Volatility",
        "EWMA Volatility",
        "GARCH Volatility",
        "Historical VaR",
        "Parametric VaR",
        "Monte Carlo VaR",
        "Expected Shortfall",
        "Diversification Ratio",
        "Highest Risk Contributor"
    ],
    "Value": [
        f"₹{portfolio_value:,.0f}",
        f"{portfolio_returns['Portfolio Return'].mean():.2%}",
        f"{portfolio_returns['Portfolio Return'].std():.2%}",
        f"{volatility_summary.loc[volatility_summary['Model'] == 'Historical', 'Latest Volatility'].iloc[0]:.2%}",
        f"{volatility_summary.loc[volatility_summary['Model'] == 'EWMA', 'Latest Volatility'].iloc[0]:.2%}",
        f"{volatility_summary.loc[volatility_summary['Model'] == 'GARCH', 'Latest Volatility'].iloc[0]:.2%}",
        f"₹{risk_summary_rupees.loc[risk_summary_rupees['Risk Measure'] == 'Historical VaR', 'Potential Loss (₹)'].iloc[0]:,.0f}",
        f"₹{risk_summary_rupees.loc[risk_summary_rupees['Risk Measure'] == 'Parametric VaR', 'Potential Loss (₹)'].iloc[0]:,.0f}",
        f"₹{risk_summary_rupees.loc[risk_summary_rupees['Risk Measure'] == 'Monte Carlo VaR', 'Potential Loss (₹)'].iloc[0]:,.0f}",
        f"₹{risk_summary_rupees.loc[risk_summary_rupees['Risk Measure'] == 'Expected Shortfall', 'Potential Loss (₹)'].iloc[0]:,.0f}",
        f"{diversification_ratio:.2f}",
        component_var_df.loc[
            component_var_df["Risk Contribution"].idxmax(),
            "Stock"
        ]
    ]
})

final_dashboard


# # Executive Risk Conclusion
# 
# The ₹1 crore portfolio comprising AAPL, MSFT and NVDA exhibits meaningful market and concentration risk.
# 
# GARCH produces the highest volatility estimate at approximately 21.74%, indicating elevated current risk relative to historical and EWMA estimates.
# 
# At the 95% confidence level, the portfolio's VaR estimates range from approximately ₹3.20 lakh to ₹3.38 lakh. Expected Shortfall is approximately ₹4.57 lakh, indicating that losses beyond the VaR threshold can be significantly larger.
# 
# NVIDIA is the largest contributor to portfolio risk, accounting for approximately 36.08% of total risk despite having a 25% portfolio allocation.
# 
# The correlation analysis shows relatively strong relationships between the three technology stocks, limiting the diversification benefit. The diversification ratio of approximately 1.13 nevertheless indicates some reduction in risk through combining the assets.
# 
# Stress testing shows that an extreme 20% portfolio decline would result in a potential loss of approximately ₹20 lakh.
# 
# Overall, the portfolio would benefit from continued monitoring of volatility, tail risk and individual stock risk contributions, with additional diversification across sectors potentially helping reduce concentration risk.

# In[ ]:


print("==========================================")
print("     ENTERPRISE MARKET RISK DASHBOARD")
print("==========================================")

print(f"\nPortfolio Value        : ₹{portfolio_value:,.0f}")
print(f"Portfolio Weights      : AAPL 40% | MSFT 35% | NVDA 25%")

print("\n--- VOLATILITY ---")
print(f"Historical             : {0.152707:.2%}")
print(f"EWMA                   : {0.172541:.2%}")
print(f"GARCH                  : {0.217380:.2%}")

print("\n--- 95% RISK MEASURES ---")
print(f"Historical VaR         : ₹{319962.956484:,.0f}")
print(f"Parametric VaR         : ₹{337590.673128:,.0f}")
print(f"Monte Carlo VaR        : ₹{323934.988641:,.0f}")
print(f"Expected Shortfall     : ₹{457256.075422:,.0f}")

print("\n--- RISK CONTRIBUTION ---")
print("AAPL                   : 34.41%")
print("MSFT                   : 29.51%")
print("NVDA                   : 36.08%")

print("\n--- DIVERSIFICATION ---")
print(f"Diversification Ratio : {diversification_ratio:.2f}")

print("\n--- STRESS TEST ---")
print("Worst Scenario         : Extreme Downturn")
print("Potential Loss         : ₹2,000,000")
print("Portfolio Return       : -20.00%")

print("\n==========================================")
print("              AUDIT COMPLETE")
print("==========================================")


# # Methodology
# 
# This project evaluates the market risk of a ₹1 crore equity portfolio consisting of Apple (AAPL), Microsoft (MSFT) and NVIDIA (NVDA).
# 
# The analysis uses historical daily stock prices to calculate portfolio returns and applies multiple risk measurement techniques:
# 
# 1. Historical Volatility
# 2. EWMA Volatility
# 3. GARCH Volatility
# 4. Historical Value at Risk (VaR)
# 5. Parametric VaR
# 6. Monte Carlo VaR
# 7. Expected Shortfall
# 8. Component VaR and Risk Contribution
# 9. Correlation Analysis
# 10. Diversification Analysis
# 11. Portfolio Stress Testing
# 
# The VaR analysis is conducted at a 95% confidence level.
# 
# The objective is to compare different volatility and risk models, identify portfolio risk concentrations, evaluate tail risk and assess the portfolio's resilience under adverse market scenarios.

# # Portfolio Information
# 
# | Stock | Portfolio Weight |
# |---|---:|
# | AAPL | 40% |
# | MSFT | 35% |
# | NVDA | 25% |
# | **Total** | **100%** |
# 
# **Initial Portfolio Value:** ₹1 Crore
# 
# **Risk Confidence Level:** 95%

# # Key Findings
# 
# ### 1. Volatility
# GARCH produces the highest latest volatility estimate at 21.74%, followed by EWMA at 17.25% and historical volatility at 15.27%.
# 
# ### 2. Value at Risk
# The three VaR approaches produce relatively similar estimates, ranging from approximately ₹3.20 lakh to ₹3.38 lakh.
# 
# ### 3. Expected Shortfall
# Expected Shortfall is approximately ₹4.57 lakh, exceeding the VaR estimates and indicating significantly greater losses may occur during extreme tail events.
# 
# ### 4. Risk Concentration
# NVDA has the highest risk contribution at approximately 36.08%, despite having only a 25% portfolio allocation.
# 
# ### 5. Diversification
# The diversification ratio is approximately 1.13. However, relatively high correlations between the three technology stocks limit the diversification benefit.
# 
# ### 6. Stress Testing
# Under the extreme downturn scenario of a 20% portfolio decline, the estimated potential loss is approximately ₹20 lakh.

# # Final Conclusion
# 
# The Enterprise Market Risk Dashboard provides a comprehensive assessment of the market risk associated with a ₹1 crore portfolio consisting of AAPL, MSFT and NVDA.
# 
# Multiple volatility models were used to capture different characteristics of market behaviour. Historical volatility was estimated at 15.27%, while EWMA and GARCH produced estimates of 17.25% and 21.74%, respectively. The higher GARCH estimate indicates elevated recent volatility and the presence of changing volatility conditions.
# 
# At the 95% confidence level, Historical VaR, Parametric VaR and Monte Carlo VaR estimated potential daily losses of approximately ₹3.20 lakh, ₹3.38 lakh and ₹3.24 lakh, respectively. Expected Shortfall was approximately ₹4.57 lakh, highlighting the severity of losses that may occur beyond the VaR threshold.
# 
# Risk attribution showed that NVIDIA contributed approximately 36.08% of total portfolio risk despite representing only 25% of the portfolio allocation. This indicates that portfolio risk is not distributed proportionally to capital allocation.
# 
# The correlation analysis demonstrated relatively strong relationships among the three technology stocks, limiting the overall diversification benefit. Nevertheless, the diversification ratio of approximately 1.13 indicates that combining the securities provides some reduction in portfolio risk.
# 
# Stress testing demonstrated that an extreme 20% portfolio decline could result in a potential loss of approximately ₹20 lakh, highlighting the importance of considering extreme scenarios alongside statistically estimated risk measures.
# 
# Overall, the analysis demonstrates that no single risk measure provides a complete picture of portfolio risk. Combining volatility modelling, VaR, Expected Shortfall, risk attribution, correlation analysis and stress testing provides a more comprehensive framework for enterprise market-risk assessment.

# # Limitations
# 
# The analysis is subject to the following limitations:
# 
# 1. The portfolio consists of only three securities, which limits the generalizability of the results to larger and more diversified portfolios.
# 
# 2. Historical and statistical models assume that past market behaviour contains useful information about future risk. Actual market conditions may differ significantly.
# 
# 3. GARCH and EWMA volatility estimates depend on model specifications and parameter assumptions.
# 
# 4. VaR does not describe the magnitude of losses beyond the VaR threshold. Expected Shortfall is therefore used as a complementary tail-risk measure.
# 
# 5. Monte Carlo simulation results depend on the assumptions underlying the return-generation process.
# 
# 6. The stress-testing scenarios are hypothetical and do not represent forecasts of actual future market movements.
# 
# 7. Correlation between securities can change significantly during periods of market stress, potentially reducing the diversification benefit observed under normal conditions.
# 
# 8. Transaction costs, liquidity risk, market impact and other non-market risks are not incorporated into the analysis.

# # Future Scope
# 
# The framework can be extended in several ways:
# 
# - Incorporate a larger and more diversified portfolio.
# - Include additional asset classes such as bonds, commodities and ETFs.
# - Implement rolling-window VaR and Expected Shortfall monitoring.
# - Perform backtesting of VaR models using actual subsequent returns.
# - Introduce alternative GARCH specifications such as EGARCH and GJR-GARCH.
# - Incorporate liquidity and concentration risk.
# - Develop automated daily risk reporting.
# - Add interactive dashboards using Power BI or Plotly Dash.
# - Introduce scenario analysis based on historical market crises.
# - Incorporate regime-switching or machine-learning-based volatility forecasts.

# In[ ]:




