import os, sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE / 'ECR_PINN_Project'
OUT=BASE / 'results'
FIGS=BASE / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0,str(ROOT)); os.chdir(ROOT)
from pinn_model.network import PINN_ECR
from ode_model.rhs import global_model_steady

# load trained surrogate from original project
raw=pd.read_csv(ROOT/'data/dataset.csv')
X=raw[['P_mw','p_gas']].values; t=np.ones((len(raw),1))*1e-3; X_full=np.hstack([X,t])
y_raw=raw[['ne','nHp','nH2p','nH3p','Te']].values; y_log=np.log(y_raw+1e-8)
X_low=np.percentile(X_full,1,axis=0); X_high=np.percentile(X_full,99,axis=0); X_scale=X_high-X_low; X_scale[X_scale<1e-8]=1.0
y_low=np.percentile(y_log,1,axis=0); y_high=np.percentile(y_log,99,axis=0); y_scale=y_high-y_low; y_scale[y_scale<1e-8]=1.0
model=PINN_ECR(input_dim=3, output_dim=5); model.load_state_dict(torch.load(ROOT/'data/best_model.pth',map_location='cpu')); model.eval()

def predict_surrogate(P,p):
    P=np.asarray(P,dtype=float).ravel(); p=np.asarray(p,dtype=float).ravel()
    arr=np.column_stack([P,p,np.ones_like(P)*1e-3])
    Xn=(arr-X_low)/X_scale
    with torch.no_grad(): yn=model(torch.tensor(Xn,dtype=torch.float32)).numpy()
    yl=yn*y_scale+y_low
    return np.exp(yl)-1e-8

def f_sur(P,p):
    yy=predict_surrogate(P,p)
    return yy[:,1]/(yy[:,1]+yy[:,2]+yy[:,3]+1e-30)

def f_glob(P,p):
    ne,nHp,nH2p,nH3p,Te=global_model_steady(float(P),float(p))
    return float(nHp/(nHp+nH2p+nH3p+1e-30))

P_MIN,P_MAX=1.0,200.0; LP_MIN,LP_MAX=-4.0,-2.0

def sample(rng,n):
    return np.column_stack([rng.uniform(P_MIN,P_MAX,n), rng.uniform(LP_MIN,LP_MAX,n)])
def toPp(X):
    X=np.asarray(X); return X[:,0], 10.0**X[:,1]
def obj(X):
    P,p=toPp(X); return f_sur(P,p)

def run_batch_bo(seed=0,n_calls=100,n_initial=10,batch_size=10,n_cand=2500):
    rng=np.random.default_rng(seed)
    Xobs=sample(rng,n_initial); yobs=obj(Xobs)
    records=[]; best=-np.inf
    for i,(x,y) in enumerate(zip(Xobs,yobs),1):
        best=max(best,float(y)); records.append({'method':'BatchBayesianOptimization','seed':seed,'eval':i,'P_mw':x[0],'p_gas':10**x[1],'fHp':float(y),'best_fHp':best})
    eval_id=n_initial
    while eval_id<n_calls:
        # normalize design variables for GP
        Xn=Xobs.copy(); Xn[:,0]=(Xn[:,0]-P_MIN)/(P_MAX-P_MIN); Xn[:,1]=(Xn[:,1]-LP_MIN)/(LP_MAX-LP_MIN)
        kernel=ConstantKernel(1.0)*Matern(length_scale=[0.25,0.25],nu=2.5)+WhiteKernel(noise_level=1e-6)
        gp=GaussianProcessRegressor(kernel=kernel, normalize_y=True, optimizer=None, random_state=seed)
        gp.fit(Xn,yobs)
        Xcand=sample(rng,n_cand)
        Xcandn=Xcand.copy(); Xcandn[:,0]=(Xcandn[:,0]-P_MIN)/(P_MAX-P_MIN); Xcandn[:,1]=(Xcandn[:,1]-LP_MIN)/(LP_MAX-LP_MIN)
        mu,sigma=gp.predict(Xcandn,return_std=True); sigma=np.maximum(sigma,1e-12)
        imp=mu-np.max(yobs); Z=imp/sigma; ei=imp*norm.cdf(Z)+sigma*norm.pdf(Z)
        k=min(batch_size,n_calls-eval_id)
        # select top-k EI candidates, spread by taking ranked points
        idx=np.argsort(ei)[-k:][::-1]
        Xnew=Xcand[idx]; ynew=obj(Xnew)
        for x,y in zip(Xnew,ynew):
            eval_id+=1; best=max(best,float(y))
            records.append({'method':'BatchBayesianOptimization','seed':seed,'eval':eval_id,'P_mw':float(x[0]),'p_gas':float(10**x[1]),'fHp':float(y),'best_fHp':best})
        Xobs=np.vstack([Xobs,Xnew]); yobs=np.append(yobs,ynew)
    return pd.DataFrame(records)

def run_random(seed=0,n_calls=100):
    rng=np.random.default_rng(seed); X=sample(rng,n_calls); y=obj(X)
    records=[]; best=-np.inf
    for i,(x,v) in enumerate(zip(X,y),1):
        best=max(best,float(v)); records.append({'method':'RandomSearch','seed':seed,'eval':i,'P_mw':float(x[0]),'p_gas':float(10**x[1]),'fHp':float(v),'best_fHp':best})
    return pd.DataFrame(records)

start=time.time(); seeds=[0,1,2,3,4]
traces=[]
for s in seeds:
    traces.append(run_batch_bo(s)); traces.append(run_random(s))
trace=pd.concat(traces,ignore_index=True); trace.to_csv(OUT/'optimization_trace_bo_random.csv',index=False)
# comparison budgets
rows=[]
for method in ['BatchBayesianOptimization','RandomSearch']:
    for b in [10,20,50,100]:
        vals=trace[(trace['method']==method)&(trace.eval==b)].best_fHp.values*100
        rows.append({'method':method,'evaluations':b,'mean_best_fHp_percent':float(np.mean(vals)),'std_best_fHp_percent':float(np.std(vals,ddof=1)),'n_runs':int(len(vals))})
comp=pd.DataFrame(rows); comp.to_csv(OUT/'metrics_optimization_comparison.csv',index=False)

# grid searches
Pgrid=np.linspace(P_MIN,P_MAX,100); pgrid=np.logspace(LP_MIN,LP_MAX,100)
PP,pp=np.meshgrid(Pgrid,pgrid,indexing='xy')
fg=f_sur(PP.ravel(),pp.ravel()).reshape(PP.shape); idx=np.unravel_index(np.argmax(fg),fg.shape)
sur_grid={'method':'SurrogateGridSearch_100x100','P_mw_W':float(PP[idx]),'p_gas_Pa':float(pp[idx]),'fHp_percent':float(fg[idx]*100)}
best=(-np.inf,None,None)
for P in Pgrid:
    for p in pgrid:
        fv=f_glob(P,p)
        if fv>best[0]: best=(fv,P,p)
glob_grid={'method':'GlobalModelGridSearch_100x100','P_mw_W':float(best[1]),'p_gas_Pa':float(best[2]),'fHp_percent':float(best[0]*100)}
pd.DataFrame([sur_grid,glob_grid]).to_csv(OUT/'grid_search_best_summary.csv',index=False)

# seed 42 suggested point for verification
bo42=run_batch_bo(42); bo42.to_csv(OUT/'bo_seed42_trace.csv',index=False)
best42=bo42.loc[bo42.fHp.idxmax()]
points=[
    ('BO_seed42_suggested', float(best42.P_mw), float(best42.p_gas)),
    ('Reference_upper_power_point', 200.0, 3.54e-4),
    ('Neighbor_lower_power', 180.0, 3.54e-4),
    ('Neighbor_higher_pressure', 200.0, 5e-4),
    ('Neighbor_lower_power_higher_pressure', 180.0, 5e-4),
    ('Surrogate_grid_best', sur_grid['P_mw_W'], sur_grid['p_gas_Pa']),
    ('Global_model_grid_best', glob_grid['P_mw_W'], glob_grid['p_gas_Pa']),
]
ver=[]
for name,P,p in points:
    fs=float(f_sur([P],[p])[0]); fglo=f_glob(P,p)
    ver.append({'point':name,'P_mw_W':P,'p_gas_Pa':p,'fHp_surrogate_percent':fs*100,'fHp_global_model_percent':fglo*100,'absolute_difference_pp':abs(fs-fglo)*100,'relative_difference_percent':abs(fs-fglo)/(abs(fglo)+1e-30)*100})
verdf=pd.DataFrame(ver); verdf.to_csv(OUT/'bo_verification.csv',index=False)
# grid response
pd.DataFrame({'P_mw_W':PP.ravel(),'p_gas_Pa':pp.ravel(),'fHp_surrogate_percent':fg.ravel()*100}).to_csv(OUT/'surrogate_grid_response_100x100.csv',index=False)

# plots
plt.figure(figsize=(6,4))
for method in ['BatchBayesianOptimization','RandomSearch']:
    xs=np.arange(1,101); means=[]; stds=[]
    for e in xs:
        vals=trace[(trace['method']==method)&(trace.eval==e)].best_fHp.values*100
        means.append(np.mean(vals)); stds.append(np.std(vals,ddof=1))
    means=np.array(means); stds=np.array(stds)
    plt.plot(xs,means,label=method)
    plt.fill_between(xs,means-stds,means+stds,alpha=0.2)
plt.xlabel('Number of evaluations'); plt.ylabel('Best H+ fraction found (%)'); plt.legend(); plt.tight_layout(); plt.savefig(FIGS/'fig_bo_random_convergence.png',dpi=300); plt.close()

plt.figure(figsize=(6,4))
cs=plt.contourf(PP,pp,fg*100,levels=30)
plt.yscale('log'); plt.xlabel('Microwave power Pmw (W)'); plt.ylabel('Gas pressure p (Pa)')
cbar=plt.colorbar(cs); cbar.set_label('Surrogate-predicted H+ fraction (%)')
plt.scatter([best42.P_mw],[best42.p_gas],marker='*',s=120,label='BO suggested')
plt.legend(); plt.tight_layout(); plt.savefig(FIGS/'fig_surrogate_response_bo_point.png',dpi=300); plt.close()

plt.figure(figsize=(8,4))
x=np.arange(len(verdf)); w=0.35
plt.bar(x-w/2,verdf.fHp_surrogate_percent,w,label='Surrogate')
plt.bar(x+w/2,verdf.fHp_global_model_percent,w,label='Global model')
plt.xticks(x,verdf.point,rotation=45,ha='right'); plt.ylabel('H+ fraction (%)'); plt.legend(); plt.tight_layout(); plt.savefig(FIGS/'fig_bo_verification.png',dpi=300); plt.close()

metadata={'source_project':str(ROOT),'model_file':str(ROOT/'data/best_model.pth'),'optimization_space':{'P_mw_W':[P_MIN,P_MAX],'p_gas_Pa':[1e-4,1e-2],'p_sampling':'log-uniform'},'bo_implementation':'Batch Gaussian-process expected-improvement search (GP refit every 10 evaluations for runtime efficiency)','n_initial':10,'n_calls':100,'n_repeats':5,'grid_size':'100x100','elapsed_seconds':time.time()-start,'note':'Global-model verification uses ode_model.rhs.global_model_steady. This is model-level verification, not experimental validation.'}
with open(OUT/'bo_metadata.json','w',encoding='utf-8') as f: json.dump(metadata,f,indent=2,ensure_ascii=False)

# summary
orig=verdf[verdf.point=='Reference_upper_power_point'].iloc[0]
summary=f"""# Step 6: BO/global-model verification summary

Completed files:
- optimization_trace_bo_random.csv
- metrics_optimization_comparison.csv
- bo_seed42_trace.csv
- bo_verification.csv
- grid_search_best_summary.csv
- surrogate_grid_response_100x100.csv
- fig_bo_random_convergence.png
- fig_surrogate_response_bo_point.png
- fig_bo_verification.png

Main results:
- BO seed-42 suggested point: Pmw = {float(best42.P_mw):.2f} W, p = {float(best42.p_gas):.4e} Pa, surrogate fH+ = {float(best42.fHp)*100:.3f}%.
- Reference upper-power point: Pmw = 200 W, p = 3.54e-4 Pa.
  - surrogate fH+ = {orig.fHp_surrogate_percent:.3f}%
  - original global-model fH+ = {orig.fHp_global_model_percent:.3f}%
  - absolute difference = {orig.absolute_difference_pp:.3f} percentage points.
- Surrogate grid best: Pmw = {sur_grid['P_mw_W']:.2f} W, p = {sur_grid['p_gas_Pa']:.4e} Pa, fH+ = {sur_grid['fHp_percent']:.3f}%.
- Global-model grid best: Pmw = {glob_grid['P_mw_W']:.2f} W, p = {glob_grid['p_gas_Pa']:.4e} Pa, fH+ = {glob_grid['fHp_percent']:.3f}%.

Recommended wording:
Bayesian optimization should be described as an offline surrogate-assisted search. In this two-variable smooth problem, its main advantage is early-stage sampling efficiency, not guaranteed superior final accuracy. The optimized point and neighboring points were re-evaluated using the original 0D global-model solver to estimate surrogate-induced error.
"""
with open(OUT/'step6_bo_summary.md','w',encoding='utf-8') as f: f.write(summary)
print(summary)
print('Outputs saved to', OUT)
