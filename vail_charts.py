import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error,r2_score
out=Path('vail_charts'); out.mkdir(exist_ok=True)
df=pd.read_csv('vail_model_data.csv'); df['date']=pd.to_datetime(df.month); df=df.sort_values('date').reset_index(drop=True)
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
def save(fig,name):
 fig.tight_layout(); fig.savefig(out/name,dpi=250,bbox_inches='tight'); plt.close(fig)
def money(ax): ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'${x/1e6:.0f}M'))
df['season_year']=df.date.dt.year-(df.month_num<5).astype(int)
w=df[df.ski_season==1].groupby('season_year').new_snow.agg(['sum','count']); w=w[w['count']==6]; low=w[w['sum']<=w['sum'].quantile(.25)]
fig,ax=plt.subplots(figsize=(12,5)); ax.plot(df.date,df.lodging_revenue,lw=1.5); money(ax)
for i,y in enumerate(low.index): ax.axvspan(pd.Timestamp(y,11,1),pd.Timestamp(y+1,5,1),alpha=.18,color='gray',label='Lowest-quartile complete ski seasons' if i==0 else None)
ax.set(title='Vail monthly lodging revenue',ylabel='Estimated lodging revenue',xlabel='Year'); ax.legend(); save(fig,'01_revenue_over_time.png')
fig,ax=plt.subplots(figsize=(9,5.5)); stages={'Early (Nov–Dec)':[11,12],'Peak (Jan–Mar)':[1,2,3],'Late (Apr)':[4],'Off-season (May–Oct)':list(range(5,11))}
for label,months in stages.items():
 d=df[df.month_num.isin(months)]; ax.scatter(d.new_snow,d.lodging_revenue,label=label,alpha=.7,s=32)
money(ax); ax.set(title='Monthly snowfall and lodging revenue',xlabel='Estimated new snow (inches)',ylabel='Estimated lodging revenue'); ax.legend(); save(fig,'02_snowfall_vs_revenue.png')
cols={'lodging_revenue':'Revenue','new_snow':'New snow','avg_snow_depth':'Snow depth','peak_swe':'Peak SWE','big_storm_days':'Storm days','last_month_snow':'Prior snow','avg_temp':'Temperature','ski_season':'Ski season','covid':'COVID'}
c=df[list(cols)].rename(columns=cols).corr(); fig,ax=plt.subplots(figsize=(9,7)); im=ax.imshow(c,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(c)),c.columns,rotation=40,ha='right'); ax.set_yticks(range(len(c)),c.columns)
for i in range(len(c)):
 for j in range(len(c)): ax.text(j,i,f'{c.iloc[i,j]:.2f}',ha='center',va='center',fontsize=10,color='white' if abs(c.iloc[i,j])>.65 else 'black')
fig.colorbar(im,ax=ax,label='Pearson correlation'); ax.set_title('Correlation between lodging and snow variables'); save(fig,'03_correlation_heatmap.png')
# Use recorded tuned model scores from supplied notebook.
names=['Ridge','Random Forest','SVR']; mae=[6726451,5398269,5151673]; r2=[.874,.743,.928]
for vals,title,filename in [(np.array(mae)/1e6,'Mean absolute error ($ millions) — lower is better','04a_model_mae.png'),(r2,'Test R² — higher is better','04b_model_r2.png')]:
 fig,ax=plt.subplots(figsize=(8,4.5)); bars=ax.bar(names,vals); ax.bar_label(bars,fmt='%.2f',padding=4); ax.set_ylim(0,max(vals)*1.18); ax.set_title(title); save(fig,filename)
df['year_index']=(df.date.dt.year-2010)+(df.date.dt.month-1)/12
snow_cols=['new_snow','avg_snow_depth','peak_swe','big_storm_days','last_month_snow']; X=pd.concat([df[snow_cols],pd.get_dummies(df.month_num,prefix='m',dtype=int),df[['covid','year_index']]],axis=1); y=df.lodging_revenue; test=df.date>='2024-05-01'
rf=RandomForestRegressor(n_estimators=300,max_depth=None,min_samples_leaf=1,random_state=42).fit(X[~test],y[~test]); imp=pd.Series(rf.feature_importances_,index=X.columns).sort_values(); labels={**cols,'year_index':'Year trend',**{f'm_{i}':pd.Timestamp(2020,i,1).strftime('%B') for i in range(1,13)}}
fig,ax=plt.subplots(figsize=(9,7)); ax.barh([labels.get(i,i) for i in imp.index],imp.values*100); ax.set(title='Random Forest feature importance',xlabel='Impurity-based importance (%)'); save(fig,'05_feature_importance.png')
svr=Pipeline([('scale',StandardScaler()),('m',TransformedTargetRegressor(regressor=SVR(kernel='rbf',C=1000,gamma=.001),transformer=StandardScaler()))]); svr.fit(X[~test],y[~test]); p=svr.predict(X[test]); print('SVR',r2_score(y[test],p),mean_absolute_error(y[test],p)); print('RF',r2_score(y[test],rf.predict(X[test])),mean_absolute_error(y[test],rf.predict(X[test]))); print('low seasons',low.index.tolist()); print('dates',df.date.min(),df.date.max())
fig,ax=plt.subplots(figsize=(10,5)); ax.plot(df.date[test],y[test],marker='o',label='Actual'); ax.plot(df.date[test],p,marker='o',linestyle='--',label='SVR predicted'); money(ax); ax.set(title='SVR: predicted vs. actual lodging revenue',ylabel='Estimated lodging revenue',xlabel='Test months'); ax.legend(); save(fig,'06_predicted_vs_actual.png')
