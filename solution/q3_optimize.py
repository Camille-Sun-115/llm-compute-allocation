"""Budget-exact optimization: eliminate D, solve N uniquely, globally scan Q."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import brentq,minimize_scalar
from common import DATA,OUT,csv,save_json,generalized

ETA=2e-4
def cost(q,kind):
    if kind=='exponential':return 1e7*np.exp(6*q)
    if kind=='power':return 5e9*q**4
    if kind=='logarithmic':return 2e9*np.log1p(10*q)
    raise ValueError(kind)

def solve(C,ctx,kind,t,qt,q0,shift,transfer=1.,grid_n=101):
    e,a,b,alpha,beta=t;kn,kd=qt;k=6+ETA*ctx;c=C/1e18
    def at(q):
        r=(cost(q,kind)-cost(q0,kind))/1e9
        # Derivative wrt log(n). The magnitude of the negative term decreases;
        # the positive term increases for beta>0, r>=0, giving at most one root.
        def derivative(logn):
            n=np.exp(logn);d=c/(k*n+r)
            x=a*n**(-alpha)*np.exp(kn*(1-q));y=b*d**(-beta)*np.exp(kd*(1-q)+transfer*shift)
            return -alpha*x+beta*y*k*n/(k*n+r)
        lo,hi=np.log(1e-5),np.log(1e5)
        dn0,dn1=derivative(lo),derivative(hi)
        z=lo if dn0>=0 else hi if dn1<=0 else brentq(derivative,lo,hi,xtol=1e-11)
        n=np.exp(z);d=c/(k*n+r)
        return float(generalized(t,qt,n,d,q,shift,transfer)),n,d
    grid=np.linspace(q0,1,grid_n);values=np.array([at(q)[0] for q in grid])
    candidates=[(values[0],q0),(values[-1],1.)]
    for i in range(1,len(grid)-1):
        if values[i]<=values[i-1] and values[i]<=values[i+1]:
            opt=minimize_scalar(lambda q:at(q)[0],bounds=(grid[i-1],grid[i+1]),method='bounded',options={'xatol':1e-11})
            candidates.append((opt.fun,opt.x))
    _,q=min(candidates);loss,n,d=at(q)
    ct=6*n*d*1e18;ca=ETA*ctx*n*d*1e18;cq=d*1e9*(cost(q,kind)-cost(q0,kind))
    assert abs((ct+ca+cq)/C-1)<1e-9
    assert q0-1e-10<=q<=1+1e-10
    return dict(C_FLOPs=C,context=ctx,cost=kind,N_B=n,D_B=d,Q=q,loss=loss,train_share=ct/C,attention_share=ca/C,quality_share=cq/C,budget_relative_error=(ct+ca+cq)/C-1,regime='baseline' if q-q0<1e-5 else 'saturated' if 1-q<1e-5 else 'interior',transfer=transfer,Q0=q0,N_extrapolated=n<.070542 or n>11.965825,D_extrapolated=d<.134 or d>299.893)

def main():
    m=json.loads((OUT/'q2_model.json').read_text(encoding='utf-8'));mix=json.loads((OUT/'q1_mixture_model.json').read_text(encoding='utf-8'))
    # Estimated 10B/70B tables reverse the small-model ordering. A robust
    # transport interval therefore includes positive and negative effects.
    # Fix the reference recipe for primary decisions, with zero centered effect.
    t=m['theta'];qt=m['quality_theta'];q0=mix['Q0_reference'];shift=0.
    arch=pd.read_csv(DATA/'C_efficiency_evolution/model_architecture_metadata.csv')
    contexts=sorted(arch.max_position_embeddings.unique().astype(int))
    rows=[solve(C,int(ctx),kind,t,qt,q0,shift) for kind in ['exponential','power','logarithmic'] for C in [1e19,1e22,1e24] for ctx in contexts]
    csv('q3_optimal_allocations.csv',rows)
    dense=[];transitions=[]
    for kind in ['exponential','power','logarithmic']:
        path=[solve(float(C),2048,kind,t,qt,q0,shift,grid_n=61) for C in np.logspace(18,25,100)]
        for last,now in zip(path,path[1:]):
            if last['regime']!=now['regime']:
                transitions.append(dict(cost=kind,from_regime=last['regime'],to_regime=now['regime'],C_lower=last['C_FLOPs'],C_upper=now['C_FLOPs']))
        dense+=path
    csv('q3_budget_path.csv',dense);csv('q3_transition_brackets.csv',transitions)
    sensitivity=[]
    for transfer in [-.25,0.,.25,1.]:
        for dq in [-.1,0,.1]:
            for C in [1e19,1e22,1e24]:
                sensitivity.append(solve(C,2048,'exponential',t,qt,float(np.clip(q0+dq,.05,.95)),mix['mixture_shift'],transfer,grid_n=61))
    csv('q3_assumption_sensitivity.csv',sensitivity)
    boots=pd.read_csv(OUT/'q2_bootstrap_parameters.csv')
    br=[]
    for C in [1e19,1e22,1e24]:
        arr=[]
        for _,brow in boots.iloc[:60].iterrows():
            r=solve(C,2048,'exponential',brow.iloc[:5].values,brow.iloc[5:].values,q0,shift,grid_n=41)
            arr.append([r['N_B'],r['D_B'],r['Q'],r['loss']])
        lim=np.quantile(arr,[.025,.975],axis=0)
        for j,name in enumerate(['N_B','D_B','Q','loss']):br.append(dict(C_FLOPs=C,variable=name,conditional_lo=lim[0,j],conditional_hi=lim[1,j]))
    csv('q3_conditional_intervals.csv',br)
    csv('q3_context_sensitivity.csv',[dict(context=int(ctx),attention_to_training_ratio=ETA*ctx/6,training_budget_fraction_excluding_quality=6/(6+ETA*ctx)) for ctx in contexts])
    # Independent analytic check with fixed Q=1 and zero quality increment.
    c=1e22/1e18;k=6+ETA*2048;e,a,b,al,be=t
    analytic=(al*a/(be*b*np.exp(shift))*(c/k)**be)**(1/(al+be))
    numerical=solve(1e22,2048,'exponential',t,qt,1.,shift)
    assert np.isclose(analytic,numerical['N_B'],rtol=1e-7)
    save_json('q3_summary.json',dict(critical_context=6/ETA,contexts=contexts,Q0=q0,mixture_shift=shift,recipe='Reference mean training recipe; small-model candidate only in transfer sensitivity.',max_budget_error=max(abs(r['budget_relative_error']) for r in rows),fixed_quality_analytic_check=True,transition_brackets=transitions,search='Unique conditional N optimum; endpoints plus every local Q minimum on 101-point bracketing grid, polished by bounded scalar optimization.'))
    print('Optimization complete; critical context',6/ETA,flush=True)

if __name__=='__main__':main()
