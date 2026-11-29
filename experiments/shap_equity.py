import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA=os.path.join(ROOT,"data","dataset.csv")
OUTD=os.path.join(ROOT,"experiments","salida")+os.sep
OUTF=OUTD+"fig"+os.sep
os.makedirs(OUTF,exist_ok=True)
import json, joblib, numpy as np, pandas as pd, warnings, time, matplotlib
warnings.filterwarnings('ignore'); matplotlib.use('Agg')
import matplotlib.pyplot as plt, shap
from src.labels import VARES, CLASES
from src.common import ARTIFACTS, NOMINAL
A=joblib.load(ARTIFACTS/'bundle.joblib'); ct,rf,cols=A['ct'],A['model'],A['columns']; nom=NOMINAL; num=[c for c in cols if c not in nom]
Xte=pd.read_csv(ARTIFACTS/'test_raw.csv'); yte=Xte.pop('y').values; Xtr=pd.read_csv(ARTIFACTS/'train_raw.csv'); Xtr=Xtr.drop(columns='y',errors='ignore')
P=ct.transform(Xte).astype('float32'); fn=ct.get_feature_names_out()
grp=np.array([n.split('__',1)[1].rsplit('_',1)[0] if n.startswith('c__') else n.split('__',1)[1] for n in fn]); groups=list(dict.fromkeys(grp))
ex=shap.TreeExplainer(rf); t=time.time()
idx=np.random.RandomState(0).choice(len(Xte),250,replace=False)
sv=ex.shap_values(P[idx]); sv=np.array(sv) if not isinstance(sv,list) else np.stack(sv,-1); print(sv.shape,time.time()-t,flush=True)
def grouped(sv_):  # (n,features) -> (n,groups) sumando columnas one-hot
    return np.stack([sv_[:,grp==g].sum(1) for g in groups],1)
res={}
for k,c in enumerate(CLASES):
    g=grouped(sv[:,:,k]); res[c]=pd.Series(np.abs(g).mean(0),index=groups).sort_values(ascending=False)
pd.DataFrame(res).to_csv(OUTD+'shap_global.csv')
top=res['Abandono'].head(12)[::-1]
fig,ax=plt.subplots(figsize=(6.2,3.8)); ax.barh([VARES[g] for g in top.index],top.values,color='#C0392B'); ax.set_xlabel('Importancia SHAP media |valor| (clase abandono)')
plt.tight_layout(); plt.savefig(OUTF+'h1_shap_global.png',dpi=200); plt.close()
print(res['Abandono'].head(10).round(4).to_dict(),flush=True)
# dirección: correlación entre valor y SHAP para numéricas clave
gd=grouped(sv[:,:,0]); dirs={}
for g in ['Curricular units 2nd sem (approved)','Curricular units 2nd sem (grade)','Tuition fees up to date','Age at enrollment','Scholarship holder','Curricular units 1st sem (approved)']:
    j=groups.index(g); dirs[g]=float(np.corrcoef(Xte[g].values[idx],gd[:,j])[0,1])
print(dirs); json.dump(dirs,open(OUTD+'shap_dirs.json','w'))
# dependencia: unidades aprobadas 2S
fig,axs=plt.subplots(1,2,figsize=(7,2.9))
for a,g,t_ in zip(axs,['Curricular units 2nd sem (approved)','Age at enrollment'],['Unidades aprobadas 2.º sem.','Edad al ingreso']):
    j=groups.index(g); a.scatter(Xte[g].values[idx],gd[:,j],s=8,c='#1F3A5F',alpha=.6); a.axhline(0,c='gray',lw=.8); a.set_xlabel(t_); a.set_ylabel('Valor SHAP (abandono)')
plt.tight_layout(); plt.savefig(OUTF+'h2_shap_dep.png',dpi=200); plt.close()
# casos locales
pr=rf.predict_proba(P); from src.common import PESOS_DECISION; pred=(pr*np.array(PESOS_DECISION)).argmax(1)
cands={'A':np.where((yte==0)&(pred==0)&(pr[:,0]>.85))[0],'B':np.where((yte==2)&(pred==2)&(pr[:,2]>.9))[0],'C':np.where((yte==0)&(pred==2))[0]}
cases={}; rs=np.random.RandomState(3)
for k,v in cands.items(): cases[k]=int(rs.choice(v)) if k!='C' else int(v[np.argsort(-pr[v,2])[0]])
cases_info={}
fig,axs=plt.subplots(1,3,figsize=(11,3.4))
for a,(k,i) in zip(axs,cases.items()):
    s=ex.shap_values(P[i:i+1]); s=np.array(s) if not isinstance(s,list) else np.stack(s,-1); gs=grouped(s[:,:,0])[0]
    o=np.argsort(-np.abs(gs))[:6][::-1]
    labs=[(f'{VARES[groups[j]]} = '+f'{Xte.iloc[i][groups[j]]:.1f}'.replace('.',',') if groups[j] in num and 'grade' in groups[j] else f'{VARES[groups[j]]} = {int(round(Xte.iloc[i][groups[j]]))}') for j in o]
    a.barh(labs,gs[o],color=['#C0392B' if v>0 else '#2E7D5B' for v in gs[o]]); a.axvline(0,c='gray',lw=.8); a.tick_params(axis='y',labelsize=7)
    real=CLASES[yte[i]]; a.set_title(f'Caso {k}: real {real}, predicho {CLASES[pred[i]]}\nP(abandono) = {pr[i,0]:.2f}'.replace('.',','),fontsize=7); a.set_xlabel('Contribución SHAP a abandono',fontsize=8)
    cases_info[k]=dict(idx=i,real=real,pred=CLASES[pred[i]],p=pr[i].round(3).tolist(),top=[(VARES[groups[j]],float(gs[j]),float(Xte.iloc[i][groups[j]])) for j in o[::-1]])
plt.tight_layout(); plt.savefig(OUTF+'h3_shap_local.png',dpi=200); plt.close(); json.dump(cases_info,open(OUTD+'cases.json','w'),default=float,indent=1)
print(json.dumps(cases_info,default=float)[:900],flush=True)
# equidad
rows=[]
def grp_metrics(name,mask,label):
    yt=yte[mask]; yp=pred[mask]; pos=yt==0; neg=~pos
    rows.append(dict(variable=name,grupo=label,n=int(mask.sum()),abandono_real=float(pos.mean()),recall_ab=float(((yp==0)&pos).sum()/max(pos.sum(),1)),fpr=float(((yp==0)&neg).sum()/max(neg.sum(),1)),tasa_alerta=float((yp==0).mean())))
for lab,v in [('Mujer',0),('Hombre',1)]: grp_metrics('Género',Xte['Gender'].values==v,lab)
age=Xte['Age at enrollment'].values
for lab,m in [('20 años o menos',age<=20),('21 a 25 años',(age>20)&(age<=25)),('Más de 25 años',age>25)]: grp_metrics('Edad al ingreso',m,lab)
for lab,v in [('Nocturno',0),('Diurno',1)]: grp_metrics('Régimen',Xte['Daytime/evening attendance'].values==v,lab)
for lab,v in [('Sin beca',0),('Con beca',1)]: grp_metrics('Beca',Xte['Scholarship holder'].values==v,lab)
for lab,v in [('Nacional',0),('Internacional',1)]: grp_metrics('Condición',Xte['International'].values==v,lab)
eq=pd.DataFrame(rows); eq.to_csv(OUTD+'equity.csv',index=False); print(eq.round(3).to_string())
sel=eq[eq.variable.isin(['Género','Edad al ingreso','Régimen','Beca'])]
fig,axs=plt.subplots(1,2,figsize=(8,3))
lab=[f'{r.grupo}\n(n={r.n})' for r in sel.itertuples()]
for a,c,t_ in zip(axs,['recall_ab','fpr'],['Recall de abandono','Tasa de falsos positivos']):
    a.bar(range(len(sel)),sel[c],color=['#7A8CA5','#1F3A5F','#7A8CA5','#1F3A5F','#2E7D5B','#7A8CA5','#1F3A5F','#7A8CA5'][:len(sel)]); a.set_xticks(range(len(sel))); a.set_xticklabels(lab,fontsize=6,rotation=45,ha='right'); a.set_title(t_,fontsize=9); a.set_ylim(0,1)
plt.tight_layout(); plt.savefig(OUTF+'h4_equity.png',dpi=200); plt.close()
# DAG
fig,ax=plt.subplots(figsize=(9,4.2)); ax.axis('off'); ax.set_xlim(0,12); ax.set_ylim(0,6)
N={'soc':(1.6,4.8,'Contexto socioeconómico\n(estudios y ocupación\nde los padres)'),'ing':(1.6,1.2,'Perfil de ingreso\n(edad, carrera,\nrégimen, postulación)'),'fin':(5.0,4.2,'Situación financiera\n(cuotas, deuda, beca)'),
 'r1':(8.2,4.8,'Rendimiento\n1.er semestre'),'r2':(10.8,3.2,'Rendimiento\n2.º semestre'),'ab':(8.2,1.0,'ABANDONO'),'mac':(5.0,5.7,'Contexto macro\n(desempleo, inflación, PIB)')}
T={}
for k,(x,y,t_) in N.items():
    T[k]=ax.text(x,y,t_,ha='center',va='center',fontsize=7.5,bbox=dict(boxstyle='round,pad=.45',fc='#E9C46A' if k=='ab' else '#D9E2F3',ec='#1F3A5F'))
fig.canvas.draw()
E=[('soc','fin',0,0),('ing','r1',0,0),('ing','ab',0,.1),('fin','r1',0,0),('fin','ab',0,0),('r1','r2',0,0),('r1','ab',0,0),('r2','ab',0,0),('mac','fin',1,0)]
for a_,b_,d,rad in E:
    ax.annotate('',xy=N[b_][:2],xytext=N[a_][:2],arrowprops=dict(arrowstyle='-|>',color='#1F3A5F',lw=1.1,ls='--' if d else '-',patchA=T[a_].get_bbox_patch(),patchB=T[b_].get_bbox_patch(),shrinkA=2,shrinkB=2,connectionstyle=f'arc3,rad={rad}',alpha=.6 if d else .9))
plt.tight_layout(); plt.savefig(OUTF+'h5_dag.png',dpi=200); plt.close()
# EDA extra: dispersión
d=pd.read_csv(DATA,encoding='utf-8-sig',sep=None,engine='python'); d.columns=[c.strip() for c in d.columns]
pal={'Dropout':'#C0392B','Enrolled':'#E1A400','Graduate':'#2E7D5B'}; nm={'Dropout':'Abandono','Enrolled':'Matriculado','Graduate':'Graduado'}
fig,axs=plt.subplots(1,2,figsize=(8,3.2)); rs=np.random.RandomState(1)
for t_,gdf in d.groupby('Target'):
    axs[0].scatter(gdf['Curricular units 1st sem (grade)'],gdf['Curricular units 2nd sem (grade)'],s=5,c=pal[t_],alpha=.35,label=nm[t_])
    axs[1].scatter(gdf['Curricular units 1st sem (approved)']+rs.uniform(-.25,.25,len(gdf)),gdf['Curricular units 2nd sem (approved)']+rs.uniform(-.25,.25,len(gdf)),s=5,c=pal[t_],alpha=.35)
axs[0].set_xlabel('Nota 1.er semestre'); axs[0].set_ylabel('Nota 2.º semestre'); axs[1].set_xlabel('Unidades aprobadas 1.er sem.'); axs[1].set_ylabel('Unidades aprobadas 2.º sem.'); axs[0].legend(markerscale=3,fontsize=7,frameon=False)
plt.tight_layout(); plt.savefig(OUTF+'h6_disp.png',dpi=200); plt.close(); print('fin',flush=True)
