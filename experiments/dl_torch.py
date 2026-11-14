import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA=os.path.join(ROOT,"data","dataset.csv")
OUTD=os.path.join(ROOT,"experiments","salida")+os.sep
OUTF=OUTD+"fig"+os.sep
os.makedirs(OUTF,exist_ok=True)
# Formativa 4: MLP en PyTorch con curvas de convergencia, balanceo y ajuste de hiperparámetros
import pandas as pd, numpy as np, json, time, copy, warnings, itertools, os
warnings.filterwarnings('ignore')
import torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import f1_score, recall_score, accuracy_score, roc_auc_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
torch.set_num_threads(2)
DATA = DATA; OUTD = OUTD
d=pd.read_csv(DATA,encoding='utf-8-sig',sep=None,engine='python'); d.columns=[c.strip() for c in d.columns]
y=d.Target.map({'Dropout':0,'Enrolled':1,'Graduate':2}).values; X=d.drop(columns='Target')
nom=['Marital status','Application mode','Course','Previous qualification','Nacionality',"Mother's qualification","Father's qualification","Mother's occupation","Father's occupation"]
num=[c for c in X.columns if c not in nom]
Xtv,Xte,ytv,yte=train_test_split(X,y,test_size=.15,stratify=y,random_state=42)
Xtr,Xva,ytr,yva=train_test_split(Xtv,ytv,test_size=.15/.85,stratify=ytv,random_state=42)
ct=ColumnTransformer([('n',StandardScaler(),num),('c',OneHotEncoder(handle_unknown='ignore',sparse_output=False),nom)])
Ptr=ct.fit_transform(Xtr).astype('float32'); Pva=ct.transform(Xva).astype('float32'); Pte=ct.transform(Xte).astype('float32')
D=Ptr.shape[1]; print('entrada',D,flush=True)
def balanced(name):
    if name=='Sin balanceo': return Ptr,ytr,None
    if name=='Pesos de clase':
        w=len(ytr)/(3*np.bincount(ytr)); return Ptr,ytr,torch.tensor(w,dtype=torch.float32)
    if name=='SMOTE': a,b=SMOTE(random_state=42).fit_resample(Ptr,ytr); return a.astype('float32'),b,None
    a,b=RandomUnderSampler(random_state=42).fit_resample(Ptr,ytr); return a.astype('float32'),b,None
BC={b:balanced(b) for b in ['Sin balanceo','Pesos de clase','SMOTE','Submuestreo']}
ARQ={'MLP-A':[64],'MLP-B':[128,64],'MLP-C':[256,128,64]}
def build(h,p):
    L=[];i=D
    for u in h: L+=[nn.Linear(i,u),nn.ReLU(),nn.Dropout(p)]; i=u
    L.append(nn.Linear(i,3)); return nn.Sequential(*L)   # 3 logits; softmax dentro de la pérdida
Tva=torch.tensor(Pva); Tte=torch.tensor(Pte)
def metrics(m,T,yy):
    m.eval()
    with torch.no_grad(): pr=torch.softmax(m(T),1).numpy()
    p=pr.argmax(1)
    return dict(acc=accuracy_score(yy,p),f1m=f1_score(yy,p,average='macro'),rec_d=recall_score(yy,p,labels=[0],average=None)[0],auc=roc_auc_score(yy,pr,multi_class='ovr',average='macro')),p
def run(arq,bal,seed,p=0.2,lr=1e-3,wd=1e-4,bs=64,maxep=150,pat=15,hist=False,h=None):
    torch.manual_seed(seed); np.random.seed(seed)
    Xb,yb,w=BC[bal]; Xt=torch.tensor(Xb); yt=torch.tensor(yb,dtype=torch.long)
    m=build(h or ARQ[arq],p); opt=torch.optim.Adam(m.parameters(),lr=lr,weight_decay=wd)
    lf=nn.CrossEntropyLoss(weight=w); lv=nn.CrossEntropyLoss()
    best=(-1,None,0); H=[]; yvt=torch.tensor(yva,dtype=torch.long)
    for ep in range(maxep):
        m.train(); perm=torch.randperm(len(Xt)); tl=0
        for i in range(0,len(Xt),bs):
            idx=perm[i:i+bs]; opt.zero_grad(); l=lf(m(Xt[idx]),yt[idx]); l.backward(); opt.step(); tl+=l.item()*len(idx)
        mm,_=metrics(m,Tva,yva); m.eval()
        with torch.no_grad(): vl=lv(m(Tva),yvt).item()
        H.append((tl/len(Xt),vl,mm['f1m']))
        if mm['f1m']>best[0]: best=(mm['f1m'],copy.deepcopy(m.state_dict()),ep)
        elif ep-best[2]>=pat: break
    m.load_state_dict(best[1]); r,_=metrics(m,Tva,yva); r.update(epochs=ep+1,best_ep=best[2]+1,params=sum(q.numel() for q in m.parameters()))
    return m,r,H
if __name__=='__main__':
    SEEDS=[0,1,2]; rows=[]; curves={}
    for a in ARQ:
        for b in BC:
            for s in SEEDS:
                t=time.time(); m,r,H=run(a,b,s); r.update(arq=a,bal=b,seed=s,seg=round(time.time()-t,1)); rows.append(r)
                if s==0: curves[f'{a}|{b}']=H
                print(r,flush=True)
    pd.DataFrame(rows).to_csv(OUTD+'stage1.csv',index=False); json.dump(curves,open(OUTD+'curves.json','w'))
