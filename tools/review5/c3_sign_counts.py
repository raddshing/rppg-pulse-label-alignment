from pathlib import Path
import pandas as pd
W = Path(__file__).resolve().parents[2]  # 7.24: run inline with the work folder as current directory
d=pd.read_csv(W / 'outputs/722/C/c3_level_free.csv')
print(d.groupby(['contrast','corpus']).size())
d['sign']=d.apply(lambda r: '+' if r.ci_lo>0 else ('-' if r.ci_hi<0 else '0'),axis=1)
K=['signed_error_high','signed_error_low','hit_high','spearman_high','MAE_high','MAE_low','MAE_all']
rows=[]
for (c,co),g in d.groupby(['contrast','corpus'],observed=True):
    r={'contrast':c,'corpus':co,'cells':g.groupby(['dataset','backbone']).ngroups}
    for k in K:
        q=g[g.metric==k]; r[k]=f"{(q.sign=='+').sum()}+/{(q.sign=='-').sum()}-/{len(q)}"
    rows.append(r)
t=pd.DataFrame(rows); print(t.to_string())
t.to_csv(W / 'outputs/722/C/c3_sign_counts.csv',index=False)
print(d.source.value_counts())
