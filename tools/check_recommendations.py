import sys, types, pandas as pd
sys.argv=['x']; from pathlib import Path; ROOT=str(Path(__file__).resolve().parents[1])
# Load the app's recommend() without running the Streamlit UI part
src=open(ROOT+'/app.py', encoding='utf-8').read().split('# UI')[0]
import streamlit as st
st.cache_data=lambda f: f
g={'__file__':ROOT+'/app.py'}; exec(compile(src,'app','exec'),g)
S=pd.read_pickle(ROOT+'/outputs/sessions.pkl'); S=S[S.HasService]
def support(svcs, prod):
    m=S.Items.map(lambda it: all('S: '+s in it for s in svcs) and ('R: '+prod) in it)
    return int(m.sum())
rows=[]
for svc in g['svc_counts'].index:
    for persona in ['(unknown)']+g['PERSONAS']:
        r=g['recommend']([svc],persona,5)
        for rank,(_,x) in enumerate(r.iterrows(),1):
            cat=g['SERVICE_CATEGORY'].get(svc,'Other Services')
            catsup=int(S.Items.map(lambda it: any(i.startswith('S: ') and g['SERVICE_CATEGORY'].get(i[3:])==cat for i in it) and ('R: '+x['Recommend']) in it).sum())
            rows.append(dict(catsup=catsup,service=svc,persona=persona,rank=rank,product=x['Recommend'],source=x['source'],shown_count=x['count'],actual=support([svc],x['Recommend'])))
d=pd.DataFrame(rows)
print(len(d),'recs; actual==0:',(d.actual==0).sum())
print(d.groupby('rank').apply(lambda x:(x.actual==0).mean()).round(2))
print(d.groupby(d.source.str.startswith('Category')).apply(lambda x:(x.actual==0).mean()).round(2))
print('category-level support==0:',(d.catsup==0).sum(),'| shown count != real:',((d.source.str.startswith('Cat'))&(d.shown_count!=d.catsup)).sum(),'| product-rule count != real:',((~d.source.str.startswith('Cat'))&(d.shown_count!=d.actual)).sum())
print('exact-treatment support==0 by source:'); print(d.groupby(d.source.str.startswith('Category')).actual.apply(lambda a:(a==0).sum()))
print(d.groupby('service')['rank'].max().describe())
print(d[(d.persona=='(unknown)')&(d.actual==0)].head(20).to_string())
