import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA=os.path.join(ROOT,"data","dataset.csv")
OUTD=os.path.join(ROOT,"experiments","salida")+os.sep
OUTF=OUTD+"fig"+os.sep
os.makedirs(OUTF,exist_ok=True)
import pandas as pd, numpy as np, json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
d=pd.read_csv(DATA,encoding='utf-8-sig',sep=None,engine='python')
d.columns=[c.strip() for c in d.columns]
R={}
R['shape']=d.shape; R['nulls']=int(d.isna().sum().sum()); R['dups']=int(d.duplicated().sum())
R['target']=d.Target.value_counts().to_dict()
num=['Age at enrollment','Curricular units 1st sem (credited)','Curricular units 1st sem (enrolled)','Curricular units 1st sem (evaluations)','Curricular units 1st sem (approved)','Curricular units 1st sem (grade)','Curricular units 1st sem (without evaluations)','Curricular units 2nd sem (credited)','Curricular units 2nd sem (enrolled)','Curricular units 2nd sem (evaluations)','Curricular units 2nd sem (approved)','Curricular units 2nd sem (grade)','Curricular units 2nd sem (without evaluations)','Unemployment rate','Inflation rate','GDP']
st=d[num].describe().T[['mean','std','min','50%','max']]
out={}
for c in num:
    q1,q3=d[c].quantile([.25,.75]); i=q3-q1
    out[c]=int(((d[c]<q1-1.5*i)|(d[c]>q3+1.5*i)).sum())
st['outliers_IQR']=pd.Series(out)
st.round(2).to_csv(OUTD+'stats.csv')
print(st.round(2).to_string())
# correctitud
R['g1_out']=int(((d['Curricular units 1st sem (grade)']<0)|(d['Curricular units 1st sem (grade)']>20)).sum())
R['g2_out']=int(((d['Curricular units 2nd sem (grade)']<0)|(d['Curricular units 2nd sem (grade)']>20)).sum())
R['app_gt_enr1']=int((d['Curricular units 1st sem (approved)']>d['Curricular units 1st sem (enrolled)']).sum())
R['app_gt_enr2']=int((d['Curricular units 2nd sem (approved)']>d['Curricular units 2nd sem (enrolled)']).sum())
R['zero_enr1']=int((d['Curricular units 1st sem (enrolled)']==0).sum())
R['zero_enr2']=int((d['Curricular units 2nd sem (enrolled)']==0).sum())
R['zero_both']=int(((d['Curricular units 1st sem (enrolled)']==0)&(d['Curricular units 2nd sem (enrolled)']==0)).sum())
R['zero_grade2']=int((d['Curricular units 2nd sem (grade)']==0).sum())
R['age_min']=int(d['Age at enrollment'].min()); R['age_max']=int(d['Age at enrollment'].max()); R['age_gt50']=int((d['Age at enrollment']>50).sum())
zb=d[(d['Curricular units 1st sem (enrolled)']==0)&(d['Curricular units 2nd sem (enrolled)']==0)]
R['zero_both_target']=zb.Target.value_counts().to_dict()
# tasas
for c in ['Tuition fees up to date','Scholarship holder','Debtor','Gender','Daytime/evening attendance','International']:
    R['rate_'+c]=d.groupby(c).Target.apply(lambda s:(s=='Dropout').mean()).round(3).to_dict()
R['rate_overall']=round((d.Target=='Dropout').mean(),3)
R['app2']=d.groupby(pd.cut(d['Curricular units 2nd sem (approved)'],[-1,0,2,4,6,30])).Target.apply(lambda s:(s=='Dropout').mean()).round(3).astype(float).to_dict().__repr__()
# correlaciones con dropout
d['dropout']=(d.Target=='Dropout').astype(int)
cor=d[num+['Tuition fees up to date','Scholarship holder','Debtor','Gender','dropout']].corr()['dropout'].drop('dropout').sort_values()
R['cor']=cor.round(3).to_dict()
sns.set_theme(style='whitegrid',font_scale=.9)
pal={'Dropout':'#C0392B','Enrolled':'#E1A400','Graduate':'#2E7D5B'}
# fig1 clases
fig,ax=plt.subplots(figsize=(5,3))
vc=d.Target.value_counts(); ax.bar(vc.index,vc.values,color=[pal[i] for i in vc.index])
for i,v in enumerate(vc.values): ax.text(i,v+25,f'{v} ({v/len(d):.1%})',ha='center',fontsize=9)
ax.set_ylabel('Estudiantes'); ax.set_title('Distribución de la variable objetivo'); ax.set_ylim(0,2500)
plt.tight_layout(); plt.savefig(OUTF+'f1_clases.png',dpi=200); plt.close()
# fig2 hist
fig,axs=plt.subplots(1,3,figsize=(9,2.8))
for a,c,t in zip(axs,['Age at enrollment','Curricular units 1st sem (grade)','Curricular units 2nd sem (grade)'],['Edad al ingreso','Nota 1.er semestre','Nota 2.º semestre']):
    sns.histplot(d,x=c,hue='Target',palette=pal,bins=30,multiple='stack',ax=a,legend=(a is axs[2])); a.set_xlabel(t); a.set_ylabel('')
plt.tight_layout(); plt.savefig(OUTF+'f2_hist.png',dpi=200); plt.close()
# fig3 boxplots outliers
cs=['Age at enrollment','Curricular units 1st sem (enrolled)','Curricular units 1st sem (approved)','Curricular units 2nd sem (enrolled)','Curricular units 2nd sem (approved)','Curricular units 2nd sem (grade)']
tl=['Edad','Inscritas 1.er sem.','Aprobadas 1.er sem.','Inscritas 2.º sem.','Aprobadas 2.º sem.','Nota 2.º sem.']
fig,axs=plt.subplots(1,6,figsize=(10,2.8))
for a,c,t in zip(axs,cs,tl):
    sns.boxplot(y=d[c],ax=a,color='#9DB4D6',fliersize=2); a.set_title(t,fontsize=8); a.set_ylabel('')
plt.tight_layout(); plt.savefig(OUTF+'f3_box.png',dpi=200); plt.close()
# fig4 tasas de abandono
fig,axs=plt.subplots(1,3,figsize=(9,2.8))
tmp=d.copy()
tmp['Cuotas']=tmp['Tuition fees up to date'].map({1:'Al día',0:'Con deuda'})
tmp['Beca']=tmp['Scholarship holder'].map({1:'Con beca',0:'Sin beca'})
tmp['Aprob2']=pd.cut(tmp['Curricular units 2nd sem (approved)'],[-1,0,2,4,6,30],labels=['0','1-2','3-4','5-6','7+'])
for a,c,t in zip(axs,['Cuotas','Beca','Aprob2'],['Cuotas al día','Beca','Unidades aprobadas 2.º sem.']):
    r=tmp.groupby(c,observed=True).dropout.mean(); a.bar(r.index.astype(str),r.values,color='#C0392B')
    for i,v in enumerate(r.values): a.text(i,v+.01,f'{v:.0%}',ha='center',fontsize=8)
    a.set_title(t,fontsize=9); a.set_ylim(0,1); a.axhline(R['rate_overall'],ls='--',c='gray',lw=1)
axs[0].set_ylabel('Tasa de abandono')
plt.tight_layout(); plt.savefig(OUTF+'f4_tasas.png',dpi=200); plt.close()
# fig5 heatmap
cols=['Age at enrollment','Curricular units 1st sem (approved)','Curricular units 1st sem (grade)','Curricular units 2nd sem (approved)','Curricular units 2nd sem (grade)','Curricular units 2nd sem (enrolled)','Tuition fees up to date','Scholarship holder','Debtor','dropout']
lab=['Edad','Aprob. 1S','Nota 1S','Aprob. 2S','Nota 2S','Inscr. 2S','Cuotas al día','Beca','Deudor','Abandono']
cm=d[cols].corr(); cm.index=lab; cm.columns=lab
fig,ax=plt.subplots(figsize=(5.6,4.4)); sns.heatmap(cm,annot=True,fmt='.2f',cmap='RdBu_r',center=0,ax=ax,annot_kws={'size':7},cbar_kws={'shrink':.7})
plt.tight_layout(); plt.savefig(OUTF+'f5_heat.png',dpi=200); plt.close()
json.dump(R,open(OUTD+'eda.json','w'),ensure_ascii=False,indent=1,default=str)
print(json.dumps(R,ensure_ascii=False,indent=1,default=str))
