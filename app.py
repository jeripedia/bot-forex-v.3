import streamlit as st
import pandas as pd, numpy as np, yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Forex Bot V3.0",layout="wide")
st.title("Forex Analysis Bot V3.0")
st.caption("Market Scanner • Multi-Timeframe • AI/ML • Backtest • Risk Engine • Journal")

SYMS={"EUR/USD":"EURUSD=X","GBP/USD":"GBPUSD=X","USD/JPY":"JPY=X","AUD/USD":"AUDUSD=X","USD/CAD":"CAD=X","USD/CHF":"CHF=X","NZD/USD":"NZDUSD=X","EUR/JPY":"EURJPY=X","GBP/JPY":"GBPJPY=X","XAU/USD":"GC=F"}
PER={"15m":"60d","30m":"60d","1h":"2y","1d":"5y"}

def ema(s,n): return s.ewm(span=n,adjust=False).mean()
def rsi(s,n=14):
 d=s.diff();g=d.clip(lower=0).ewm(alpha=1/n,adjust=False).mean();l=-d.clip(upper=0).ewm(alpha=1/n,adjust=False).mean()
 return 100-100/(1+g/l.replace(0,np.nan))
def prep(d):
 if isinstance(d.columns,pd.MultiIndex): d.columns=d.columns.get_level_values(0)
 d=d.dropna().copy(); d["E20"]=ema(d.Close,20);d["E50"]=ema(d.Close,50);d["E200"]=ema(d.Close,200)
 d["RSI"]=rsi(d.Close);d["MACD"]=ema(d.Close,12)-ema(d.Close,26);d["MS"]=ema(d.MACD,9)
 pc=d.Close.shift();d["ATR"]=pd.concat([(d.High-d.Low).abs(),(d.High-pc).abs(),(d.Low-pc).abs()],axis=1).max(axis=1).ewm(alpha=1/14,adjust=False).mean()
 d["RET"]=d.Close.pct_change();d["MOM"]=d.Close.pct_change(5);d["VOL"]=d.RET.rolling(20).std();d["SLOPE"]=d.E20.pct_change(5)
 return d.dropna()
@st.cache_data(ttl=600)
def load(s,t): return prep(yf.download(s,period=PER[t],interval=t,auto_adjust=False,progress=False))
def tech(d):
 x=d.iloc[-1];s=0
 s+=2 if x.Close>x.E20>x.E50 else -2 if x.Close<x.E20<x.E50 else 0
 s+=1 if x.Close>x.E200 else -1;s+=1 if x.MACD>x.MS else -1
 s+=1 if x.RSI>52 else -1 if x.RSI<48 else 0;s+=1 if x.SLOPE>0 else -1
 return s
def ai(d):
 q=d.copy();q["Y"]=(q.Close.shift(-3)>q.Close).astype(int);f=["RSI","MACD","MS","ATR","MOM","VOL","SLOPE"];q=q.dropna()
 if len(q)<300:return None,None
 u=q.iloc[:-3];k=int(len(u)*.75);m=RandomForestClassifier(n_estimators=250,max_depth=7,min_samples_leaf=6,class_weight="balanced",random_state=42,n_jobs=-1)
 m.fit(u[f].iloc[:k],u.Y.iloc[:k]);acc=accuracy_score(u.Y.iloc[k:],m.predict(u[f].iloc[k:]))
 return m.predict_proba(q[f].iloc[[-1]])[0][1],acc
def analyze(d,w):
 s=tech(d);p,a=ai(d);tp=np.clip(50+s*6,5,95)/100;c=tp if p is None else tp*(1-w/100)+p*w/100
 return ("BUY" if c>=.62 else "SELL" if c<=.38 else "WAIT"),c,s,p,a

with st.sidebar:
 pair=st.selectbox("Pair",list(SYMS));tf=st.selectbox("Timeframe",list(PER),index=2)
 capital=st.number_input("Modal",100.0,value=1000.0);risk=st.slider("Risk %",.25,3.0,1.0,.25);w=st.slider("Bobot ML %",0,70,35,5);rr=st.slider("Risk:Reward",1.0,4.0,2.0,.25)

tabs=st.tabs(["Signal Center","Market Scanner","Multi-Timeframe","AI Diagnostics","Backtest","Risk Engine","Journal","MT5"])
try:d=load(SYMS[pair],tf);sig,prob,score,mp,acc=analyze(d,w)
except Exception as e:st.error(e);st.stop()
x=d.iloc[-1];entry=float(x.Close);atr=float(x.ATR)
sl=entry-1.5*atr if sig=="BUY" else entry+1.5*atr if sig=="SELL" else np.nan
tp=entry+(entry-sl)*rr if sig=="BUY" else entry-(sl-entry)*rr if sig=="SELL" else np.nan

with tabs[0]:
 c=st.columns(5);c[0].metric("Signal",sig);c[1].metric("Bull Probability",f"{prob*100:.1f}%");c[2].metric("Score",score);c[3].metric("ML Accuracy","N/A" if acc is None else f"{acc*100:.1f}%");c[4].metric("Risk Budget",f"{capital*risk/100:.2f}")
 st.line_chart(d[["Close","E20","E50","E200"]].tail(300))
 st.line_chart(d[["RSI"]].tail(300))
with tabs[1]:
 if st.button("Scan semua pair"):
  rows=[]
  for p,sym in SYMS.items():
   try:
    z=load(sym,tf);sg,pr,sc,_,ac=analyze(z,w);rows.append([p,sg,round(pr*100,1),sc,round(float(z.RSI.iloc[-1]),1)])
   except:pass
  st.dataframe(pd.DataFrame(rows,columns=["Pair","Signal","Bull %","Score","RSI"]).sort_values("Bull %",ascending=False),hide_index=True,use_container_width=True)
with tabs[2]:
 rows=[]
 for t in PER:
  try:
   z=load(SYMS[pair],t);s=tech(z);rows.append([t,s,"BULLISH" if s>=2 else "BEARISH" if s<=-2 else "NEUTRAL"])
  except:pass
 st.dataframe(pd.DataFrame(rows,columns=["TF","Score","Trend"]),hide_index=True,use_container_width=True)
with tabs[3]:
 st.write("Random Forest Classifier dengan holdout validation.")
 st.metric("ML Bull Probability","N/A" if mp is None else f"{mp*100:.1f}%");st.metric("Holdout Accuracy","N/A" if acc is None else f"{acc*100:.1f}%")
with tabs[4]:
 q=d.copy();q["S"]=0;q.loc[(q.Close>q.E20)&(q.E20>q.E50)&(q.MACD>q.MS),"S"]=1;q.loc[(q.Close<q.E20)&(q.E20<q.E50)&(q.MACD<q.MS),"S"]=-1
 q["R"]=q.S.shift()*q.RET;eq=(1+q.R.fillna(0)).cumprod();dd=eq/eq.cummax()-1
 st.line_chart(eq);c1,c2=st.columns(2);c1.metric("Return",f"{(eq.iloc[-1]-1)*100:.2f}%");c2.metric("Max Drawdown",f"{dd.min()*100:.2f}%")
 st.caption("Belum termasuk spread, slippage, swap dan komisi.")
with tabs[5]:
 if sig=="WAIT":st.warning("Tidak ada setup.")
 else:
  c=st.columns(4);c[0].metric("Entry",f"{entry:.5f}");c[1].metric("SL",f"{sl:.5f}");c[2].metric("TP",f"{tp:.5f}");c[3].metric("R:R",f"1:{rr}")
with tabs[6]:
 st.write("Catat transaksi secara manual:")
 journal=st.data_editor(pd.DataFrame(columns=["Tanggal","Pair","Signal","Entry","Exit","P/L","Catatan"]),num_rows="dynamic",use_container_width=True)
 st.download_button("Download Journal CSV",journal.to_csv(index=False),"trading_journal.csv")
with tabs[7]:
 st.info("Paket V3 menyertakan mt5_connector.py read-only. Membutuhkan Windows, terminal MetaTrader 5, dan package MetaTrader5. Auto-trading tidak aktif secara default.")

st.caption("Decision-support only. Backtest dan uji akun demo sebelum penggunaan dana riil.")
