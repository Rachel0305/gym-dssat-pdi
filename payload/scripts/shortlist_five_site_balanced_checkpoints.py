from pathlib import Path
import pandas as pd
out=Path("results/five_site_selected_policy_comparison")
d=pd.read_csv(out/"candidate_season_evidence.csv")
key=["site","method","seed","step","model"]
a=d[d.year.isin([2014,2018])].groupby(key,as_index=False).agg(years=("year","nunique"),
    grain=("grain","mean"),irrigation=("irrigation","mean"),nitrogen=("nitrogen","mean"),score=("score","mean"))
a=a[a.years.eq(2)].copy()
w=[]
for _,g in a.groupby(["site","method"]):
    g=g.copy()
    feasible=g.grain.ge(.75*g.grain.max())
    g=g[feasible].copy()
    g["balance"]=.5*g.grain.rank(pct=True)+.25*g.irrigation.rank(pct=True,ascending=False)+.25*g.nitrogen.rank(pct=True,ascending=False)
    g=g.sort_values(["balance","score","step","seed"],ascending=[False,False,True,True])
    w.append(g.drop_duplicates(["grain","irrigation","nitrogen"]).head(3))
pd.concat(w).to_csv(out/"shortlist.csv",index=False)
