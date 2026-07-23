"""Read-only MetaTrader 5 connector template. Windows + MT5 terminal required."""
import MetaTrader5 as mt5
import pandas as pd
SYMBOL="EURUSD"
if not mt5.initialize(): raise RuntimeError(mt5.last_error())
try:
 info=mt5.account_info();print("Account:",info.login if info else "N/A")
 if not mt5.symbol_info(SYMBOL).visible: mt5.symbol_select(SYMBOL,True)
 rates=mt5.copy_rates_from_pos(SYMBOL,mt5.TIMEFRAME_H1,0,500)
 df=pd.DataFrame(rates);df["time"]=pd.to_datetime(df["time"],unit="s");print(df.tail())
finally: mt5.shutdown()
