"""Reimplement the objective in actual N/D units and use a different optimizer.

No imports from q3_optimize.py/common.py. This checks numerical consistency
conditional on the same model assumptions, not independent scientific truth.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from scipy.special import expit,logit

ROOT=Path(__file__).resolve().parents[1]
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT.parent / 'real_attachments')
    data = parser.parse_args().data_dir.expanduser().resolve()
    results=ROOT/'results';m=json.loads((results/'q2_model.json').read_text(encoding='utf-8'))
    E,a,b,alpha,beta=m['theta'];kn,kd=m['quality_theta'];rows=[]
    for _,row in pd.read_csv(results/'q3_optimal_allocations.csv').iterrows():
        def g(q):
            if row.cost=='exponential':return 1e7*np.exp(6*q)
            if row.cost=='power':return 5e9*q**4
            return 2e9*np.log1p(10*q)
        def f(v):
            N=np.exp(v[0]);Q=v[1]
            D=row.C_FLOPs/((6+2e-4*row.context)*N+g(Q)-g(row.Q0))
            return E+a*(N/1e9)**(-alpha)*np.exp(kn*(1-Q))+b*(D/1e9)**(-beta)*np.exp(kd*(1-Q))
        sol=differential_evolution(f,[(np.log(1e4),np.log(1e14)),(row.Q0,1.)],seed=20260925,tol=1e-11,popsize=20,maxiter=1200,polish=True)
        rows.append(dict(cost=row.cost,context=row.context,C=row.C_FLOPs,reported_loss=row.loss,independent_loss=sol.fun,loss_difference=sol.fun-row.loss,independent_N_B=np.exp(sol.x[0])/1e9,independent_Q=sol.x[1],success=sol.success))
    pd.DataFrame(rows).to_csv(results/'audit_independent_optimizer.csv',index=False)
    train=pd.read_csv(data/'A_data_value/regmix_tables/train_pile_loss_1m.csv').drop(columns='index').mean(axis=1)
    test=pd.read_csv(results/'q1_predictions_test_1m.csv');y=test.observed_mean_loss.values
    q1=dict(test_rows=len(y),training_mean_baseline_rmse=float(np.mean((y-train.mean())**2)**.5),model_rmse=float(np.mean((y-test.predicted_1m_scale_loss.values)**2)**.5))
    d=pd.read_csv(results/'q4_open_panel.csv');d['date']=pd.to_datetime(d.date);t=(d.date-d.date.min()).dt.days/365.25
    X=np.column_stack([np.ones(len(d)),np.log(d.N_B),t,d.kind.eq('posttrained').astype(float)]);y=logit(np.clip(d.score.values/100,.001,.999));tr=d.date<=d.date.quantile(.8)
    bench=[]
    for label,cols in [('size_type_only',[0,1,3]),('size_time_type',[0,1,2,3])]:
        xx=X[:,cols];reg=np.eye(len(cols))*.01;reg[0,0]=0
        coef=np.linalg.solve(xx[tr].T@xx[tr]+reg,xx[tr].T@y[tr]);p=100*expit(xx[~tr]@coef)
        bench.append(dict(model=label,test_rows=int((~tr).sum()),rmse=float(np.mean((d.loc[~tr,'score'].values-p)**2)**.5),mae=float(np.mean(abs(d.loc[~tr,'score'].values-p)))))
    pd.DataFrame(bench).to_csv(results/'audit_q4_time_baseline.csv',index=False)
    summary=dict(independent_objective_cases=len(rows),all_optimizers_success=all(r['success'] for r in rows),max_loss_difference=max(abs(r['loss_difference']) for r in rows),q1_holdout_baseline=q1,q4_short_horizon_baseline=bench,note='Different implementation and optimizer, same supplied model. Not proof of model validity or long-horizon forecast calibration.')
    (ROOT/'audit/numerical_audit_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
