"""Data exploration of PTB_VI_Players.csv: writes figures to results/eda_players/. Run from the repo root: python src/q1_eda_players.py"""
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import skew
O='results/eda_players/'
d=pd.read_csv('data/PTB_VI_Players.csv'); y='grand_depart'
X=[c for c in d.columns if c not in('player_id',y)]
print('dups',d.player_id.duplicated().sum(), 'nan in features',d[X].isna().sum().sum())
# 1 target
fig,a=plt.subplots(1,2,figsize=(11,4))
d[y].dropna().hist(bins=50,ax=a[0],color='#4C78A8');a[0].set_title('Score (grand_depart), 9,600 known');a[0].set_xlabel('score')
a[1].bar(['known','blank'],[d[y].notna().sum(),d[y].isna().sum()],color=['#4C78A8','#E45756']);a[1].set_title('Known vs blank score')
plt.tight_layout();plt.savefig(O+'01_target.png',dpi=110);plt.close()
print('target skew',skew(d[y].dropna()))
# blank vs known comparable?
k=d[d[y].notna()];b=d[d[y].isna()]
dd=((b[X].mean()-k[X].mean())/d[X].std()).abs().sort_values(ascending=False);print('blank-vs-known std diff max',dd.head(3).to_dict())
# 2 skew
sk=d[X].apply(skew).sort_values();lsk=np.log1p(d[X]).apply(skew)
print(sk.round(1).to_string());print('median skew raw',sk.median(),'log',lsk.median(), 'n raw>2',(sk>2).sum(),'n log>2',(lsk.abs()>2).sum())
fig,a=plt.subplots(2,4,figsize=(14,6))
for i,c in enumerate(['hours_played','distance_km','interactions','bell_rings']):
    d[c].hist(bins=60,ax=a[0,i],color='#4C78A8');a[0,i].set_title(c+f' raw (skew {skew(d[c]):.1f})')
    np.log1p(d[c]).hist(bins=60,ax=a[1,i],color='#54A24B');a[1,i].set_title('log1p '+c+f' ({skew(np.log1p(d[c])):.1f})')
plt.tight_layout();plt.savefig(O+'02_skew_before_after_log.png',dpi=110);plt.close()
# 3 outliers/odd
print('usd>0',(d.usd_spent>0).mean(),'zeros share');print((d[X]==0).mean().sort_values(ascending=False).head(10).round(2).to_string())
print('days_since_signup==75',(d.days_since_signup==75).mean(),'longest_session==600',(d.longest_session_min==600).mean(), 'tut 0',(d.tutorial_score==0).mean(),'tut100',(d.tutorial_score==100).mean())
print('failed>attempt',(d.challenges_failed>d.challenges_attempted).sum(),'active>days',(d.active_days>d.days_since_signup).sum(),'streak>active',(d.longest_streak>d.active_days).sum(),'sessions<active',(d.sessions<d.active_days).sum(),'night+wk>hrs',((d.night_hours>d.hours_played)|(d.weekend_hours>d.hours_played)).sum(), 'riding>hours',(d.riding_hours>d.hours_played+1e-6).sum(),'comp+coop>hours',((d.competitive_hours+d.coop_hours)>d.hours_played+1e-6).sum(),'spent>earned',(d.spokes_spent>d.spokes_earned).sum(),'longest<mean sess',(d.longest_session_min<d.mean_session_min-1e-6).sum())
print('km/mile',(d.distance_km/d.odometer_miles).describe().round(3).to_dict())
z=(d[X]-d[X].mean())/d[X].std();print('cells |z|>5 per col top',(z.abs()>5).sum().sort_values(ascending=False).head(6).to_dict())
fig,a=plt.subplots(1,2,figsize=(12,4.5))
d[X].boxplot(vert=False,ax=a[0]) if False else None
(np.log1p(d[X])).pipe(lambda L:(L-L.median())/(L.quantile(.75)-L.quantile(.25))).boxplot(vert=False,ax=a[0],flierprops=dict(markersize=1),fontsize=6);a[0].set_title('All 40 measures (log, rescaled): dots = unusual values')
d.plot.scatter('hours_played','distance_km',s=2,ax=a[1],alpha=.3);a[1].set_title('hours_played vs distance_km (a few giant players)')
plt.tight_layout();plt.savefig(O+'03_outliers.png',dpi=110);plt.close()
# 4 correlations
L=np.log1p(d[X]);L['tutorial_score']=d.tutorial_score;L['days_since_signup']=d.days_since_signup
C=L.corr();
pairs=C.where(np.triu(np.ones(C.shape),1)>0).stack();hp=pairs[pairs.abs()>.9].sort_values(ascending=False);print('pairs >.9:',len(hp));print(hp.head(25).round(3).to_string())
o=C.abs().sum().sort_values().index[::-1]
import itertools
lk=L.loc[:,:].copy()
cl=C.abs().values;order=np.argsort(-np.nansum(cl,1));
from scipy.cluster.hierarchy import linkage,leaves_list
ordr=leaves_list(linkage(1-C.abs().values[np.triu_indices(len(C),1)],'average'))
Co=C.iloc[ordr,ordr];fig,ax=plt.subplots(figsize=(11,9.5));im=ax.imshow(Co,cmap='RdBu_r',vmin=-1,vmax=1);ax.set_xticks(range(40));ax.set_yticks(range(40));ax.set_xticklabels(Co.columns,rotation=90,fontsize=7);ax.set_yticklabels(Co.columns,fontsize=7);plt.colorbar(im,shrink=.7);ax.set_title('Correlation between measures (log scale; clustered so look-alikes sit together)')
plt.tight_layout();plt.savefig(O+'04_correlation_heatmap.png',dpi=110);plt.close()
# 5 vs score
kk=L.loc[d[y].notna()];ys=d.loc[d[y].notna(),y]
r=kk.apply(lambda s:np.corrcoef(s,ys)[0,1]).sort_values();print(r.round(3).to_string())
fig,a=plt.subplots(figsize=(7,9));r.plot.barh(ax=a,color=['#E45756' if v<0 else '#4C78A8' for v in r]);a.set_title('Correlation with score (log-scaled measures)');plt.tight_layout();plt.savefig(O+'05_corr_with_score.png',dpi=110);plt.close()
fig,a=plt.subplots(2,3,figsize=(14,8))
for ax,c in zip(a.ravel(),['tutorial_score','hours_played','active_days','challenges_failed','usd_spent','days_since_signup']):
    ax.scatter(kk[c],ys,s=2,alpha=.25);ax.set_title(f'{c} (log) vs score  r={r[c]:.2f}');ax.set_ylabel('score')
plt.tight_layout();plt.savefig(O+'06_scatter_vs_score.png',dpi=110);plt.close()
print('usd groups',d.groupby(d.usd_spent>0)[y].agg(['mean','count']).round(1).to_dict())
print(pd.Series(ys.values).groupby(pd.cut(d.loc[d[y].notna(),'tutorial_score'].values,[-1,25,50,75,100])).mean().round(0).to_dict())
