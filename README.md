# Forex Analysis Bot V3.0
Fitur: market scanner, multi-timeframe, Random Forest ML, holdout accuracy, backtest, risk engine, journal, dan template connector MT5 read-only.

## Run
pip install -r requirements.txt
streamlit run app.py

## MT5 opsional
pip install MetaTrader5
python mt5_connector.py

Gunakan akun demo terlebih dahulu. Data Yahoo Finance dapat tertunda. XAU/USD memakai GC futures sebagai proxy. Backtest belum memasukkan spread, slippage, swap, komisi, dan latency.
