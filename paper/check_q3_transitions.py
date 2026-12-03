"""Reproduce the paper’s refined Q3 thresholds and the nine 401-point checks."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

def bracketed_root(f,lo,hi,xtol=1e-12):
    flo,fhi=f(lo),f(hi)
    assert flo<=0<=fhi
    for _ in range(120):
        mid=(lo+hi)/2
        if f(mid)>0:hi=mid
        else:lo=mid
        if hi-lo<=xtol:break
    return (lo+hi)/2

def golden_minimum(f,lo,hi):
    ratio=(5**.5-1)/2
    c=hi-ratio*(hi-lo);d=lo+ratio*(hi-lo)
    fc,fd=f(c),f(d)
    for _ in range(90):
        if hi-lo<1e-12:break
        if fc<fd:
            hi,d,fd=d,c,fc;c=hi-ratio*(hi-lo);fc=f(c)
        else:
            lo,c,fc=c,d,fd;d=lo+ratio*(hi-lo);fd=f(d)
    x=(lo+hi)/2
    return f(x),x

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
results = ROOT / 'solution' / 'results'
m=json.loads((results/'q2_model.json').read_text('utf8'))
mix=json.loads((results/'q1_mixture_model.json').read_text('utf8'))
E,a,b,al,be=m['theta']; kn,kd=m['quality_theta']; q0=mix['Q0_reference']; K=6+2e-4*2048

def cost(q,kind):
    if kind=='exponential':return 1e7*np.exp(6*q)
    if kind=='power':return 5e9*q**4
    return 2e9*np.log1p(10*q)

def dcost(q,kind):
    if kind=='exponential':return 6e7*np.exp(6*q)
    if kind=='power':return 2e10*q**3
    return 2e10/(1+10*q)

def conditional(C,q,kind):
    c=C/1e18;r=(cost(q,kind)-cost(q0,kind))/1e9
    A=a*np.exp(kn*(1-q)); B=b*np.exp(kd*(1-q))
    def df(z):
        n=np.exp(z);d=c/(K*n+r)
        return -al*A*n**(-al)+be*B*d**(-be)*K*n/(K*n+r)
    n=np.exp(bracketed_root(df,-15,15,xtol=1e-12))
    d=c/(K*n+r);X=A*n**(-al);Y=B*d**(-be)
    env=-kn*X-kd*Y+be*Y*(dcost(q,kind)/1e9)/(K*n+r)
    return E+X+Y,n,d,env

def solve(C,kind):
    grid=np.linspace(q0,1,401)
    values=[conditional(C,q,kind)[0] for q in grid]
    cand=[(values[0],q0),(values[-1],1.)]
    # The first/last interval can contain a minimum closer to an endpoint than
    # half a mesh cell, which a purely discrete local-minimum detector misses.
    cand.append(golden_minimum(lambda q:conditional(C,q,kind)[0],grid[0],grid[1]))
    cand.append(golden_minimum(lambda q:conditional(C,q,kind)[0],grid[-2],grid[-1]))
    for j in range(1,400):
        if values[j]<=values[j-1] and values[j]<=values[j+1]:
            cand.append(golden_minimum(lambda q:conditional(C,q,kind)[0],grid[j-1],grid[j+1]))
    loss,q=min(cand)
    _,n,d,der=conditional(C,q,kind)
    state='baseline' if q-q0<1e-6 else 'saturated' if 1-q<1e-6 else 'interior'
    return dict(C=C,kind=kind,Q=q,N_B=n,D_B=d,loss=loss,envelope_derivative=der,state=state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'real_attachments')
    parser.add_argument('--out-dir', type=Path, default=PAPER / 'results')
    args = parser.parse_args()
    data_dir = args.data_dir.expanduser()
    out = args.out_dir.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    rows=[]
    for kind in ['exponential','power']:
        for q,label in [(q0,'baseline_to_interior'),(1.,'interior_to_saturated')]:
            r=(cost(q,kind)-cost(q0,kind))/1e9
            rp=dcost(q,kind)/1e9
            ncrit=(rp-kd*r/be)/(K*(kn/al+kd/be))
            A=a*np.exp(kn*(1-q));B=b*np.exp(kd*(1-q))
            C=1e18*((be*B*K/(al*A))*ncrit**(al+1)*(K*ncrit+r)**(be-1))**(1/be)
            lim=conditional(C,q,kind)
            low=solve(C*.999,kind);high=solve(C*1.001,kind)
            rows.append(dict(cost=kind,transition=label,endpoint_Q=q,C_analytic=C,N_B_at_endpoint=ncrit,D_B_at_endpoint=lim[2],envelope_at_endpoint=lim[3],lower_C=low['C'],lower_Q=low['Q'],lower_state=low['state'],upper_C=high['C'],upper_Q=high['Q'],upper_state=high['state']))
    pd.DataFrame(rows).to_csv(out/'q3_refined_transition_checks.csv',index=False)

    checks=[]
    base=pd.read_csv(results/'q3_optimal_allocations.csv')
    for kind in ['exponential','power','logarithmic']:
        for C in [1e19,1e22,1e24]:
            r=solve(C,kind)
            orig=base[(base.cost==kind)&(base.context==2048)&(base.C_FLOPs==C)].iloc[0]
            r['loss_difference_vs_saved']=r['loss']-orig.loss
            checks.append(r)
    pd.DataFrame(checks).to_csv(out/'q3_primary_401_check.csv',index=False)

    meta=pd.read_csv(data_dir / 'C_efficiency_evolution' / 'model_architecture_metadata.csv')
    summary={'C7_count':len(meta),'C7_contexts':sorted(int(x) for x in meta.max_position_embeddings.unique()),'max_abs_9case_loss_difference':max(abs(r['loss_difference_vs_saved']) for r in checks),'cost_at_Q0':{k:cost(q0,k) for k in ['exponential','power','logarithmic']},'increment_cost_Q0_to_1':{k:cost(1.,k)-cost(q0,k) for k in ['exponential','power','logarithmic']},'marginal_cost_at_Q0':{k:dcost(q0,k) for k in ['exponential','power','logarithmic']},'marginal_cost_at_1':{k:dcost(1.,k) for k in ['exponential','power','logarithmic']}}
    (out/'q3_checks_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
