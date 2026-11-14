import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA=os.path.join(ROOT,"data","dataset.csv")
OUTD=os.path.join(ROOT,"experiments","salida")+os.sep
OUTF=OUTD+"fig"+os.sep
os.makedirs(OUTF,exist_ok=True)
import pandas as pd, numpy as np, json, time, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, recall_score, accuracy_score, roc_auc_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
d=pd.read_csv(DATA,encoding='utf-8-sig',sep=None,engine='python')
d.columns=[c.strip() for c in d.columns]
y=d.Target.map({'Dropout':0,'Enrolled':1,'Graduate':2}).values; X=d.drop(columns='Target')
nom=['Marital status','Application mode','Course','Previous qualification','Nacionality',"Mother's qualification","Father's qualification","Mother's occupation","Father's occupation"]
num=[c for c in X.columns if c not in nom]
Xtv,Xte,ytv,yte=train_test_split(X,y,test_size=.15,stratify=y,random_state=42)
Xtr,Xva,ytr,yva=train_test_split(Xtv,ytv,test_size=.15/.85,stratify=ytv,random_state=42)
print(len(Xtr),len(Xva),len(Xte))
ct=ColumnTransformer([('n',StandardScaler(),num),('c',OneHotEncoder(handle_unknown='ignore',sparse_output=False),nom)])
Ptr=ct.fit_transform(Xtr); Pva=ct.transform(Xva); Pte=ct.transform(Xte)
print(Ptr.shape)
def bal(name):
    if name=='Sin balanceo': return Ptr,ytr
    if name=='SMOTE': return SMOTE(random_state=42,k_neighbors=5).fit_resample(Ptr,ytr)
    if name=='Submuestreo': return RandomUnderSampler(random_state=42).fit_resample(Ptr,ytr)
    return Ptr,ytr
def metr(m,P,yy):
    pr=m.predict(P); pb=m.predict_proba(P)
    return dict(acc=accuracy_score(yy,pr),f1m=f1_score(yy,pr,average='macro'),rec_d=recall_score(yy,pr,labels=[0],average=None)[0],auc=roc_auc_score(yy,pb,multi_class='ovr',average='macro'))
ML={'Regresión logística':lambda cw:LogisticRegression(max_iter=3000,C=1.0,class_weight=cw),
    'SVM (RBF)':lambda cw:SVC(kernel='rbf',C=1.0,gamma='scale',probability=True,class_weight=cw,random_state=42),
    'Random Forest':lambda cw:RandomForestClassifier(n_estimators=300,n_jobs=2,class_weight=cw,random_state=42),
    'Gradient boosting':lambda cw:HistGradientBoostingClassifier(max_iter=200,learning_rate=.08,class_weight=cw,random_state=42)}
ARQ={'MLP-A (64)':(64,),'MLP-B (128-64)':(128,64),'MLP-C (256-128-64)':(256,128,64)}
rows=[];models={}
for tech in ['Sin balanceo','Pesos de clase','SMOTE','Submuestreo']:
    for n,f in ML.items():
        t=time.time(); X_,y_=bal(tech); cw='balanced' if tech=='Pesos de clase' else None
        m=f(cw).fit(X_,y_); r=metr(m,Pva,yva); r.update(modelo=n,tipo='ML',balanceo=tech,seg=round(time.time()-t,1)); rows.append(r); models[(n,tech)]=m; print(r,flush=True)
    for n,h in ARQ.items():
        if tech=='Pesos de clase': continue
        t=time.time(); X_,y_=bal(tech)
        m=MLPClassifier(hidden_layer_sizes=h,alpha=1e-3,early_stopping=True,validation_fraction=.1,n_iter_no_change=15,max_iter=300,random_state=42).fit(X_,y_)
        r=metr(m,Pva,yva); r.update(modelo=n,tipo='DL',balanceo=tech,seg=round(time.time()-t,1),params=int(sum(w.size for w in m.coefs_)+sum(b.size for b in m.intercepts_))); rows.append(r); models[(n,tech)]=m; print(r,flush=True)
df=pd.DataFrame(rows); df.to_csv(OUTD+'val.csv',index=False)
# mejor por familia (criterio macro-F1 en validación) -> test una sola vez
out={}
for fam in ['ML','DL']:
    s=df[df.tipo==fam].sort_values('f1m',ascending=False).iloc[0]; m=models[(s.modelo,s.balanceo)]
    r=metr(m,Pte,yte); r.update(modelo=s.modelo,balanceo=s.balanceo,cm=confusion_matrix(yte,m.predict(Pte)).tolist()); out[fam]=r
# además test de cada modelo ML y DL con su mejor balanceo
tst=[]
for n in list(ML)+list(ARQ):
    s=df[df.modelo==n].sort_values('f1m',ascending=False).iloc[0]; m=models[(n,s.balanceo)]; r=metr(m,Pte,yte); r.update(modelo=n,balanceo=s.balanceo,f1m_val=s.f1m); tst.append(r)
pd.DataFrame(tst).to_csv(OUTD+'test.csv',index=False)
json.dump(out,open(OUTD+'best.json','w'),indent=1,default=float)
print(json.dumps(out,indent=1,default=float))
print(pd.DataFrame(tst).round(3).to_string())
