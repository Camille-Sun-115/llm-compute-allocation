"""Recheck supplied-table identities and independent numerical calculations.

Does not import any solution functions. It checks supplied data and model
implementation, not source authenticity or causally identified training value.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit,logit

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT.parent / 'real_attachments')
    data = parser.parse_args().data_dir.expanduser().resolve()
    checks=[];details={}
    def check(name,value):
        checks.append(dict(check=name,passed=bool(value)))
        assert value,name

    base=data/'A_data_value/regmix_tables';pairs=[];train=None
    for label,scale in [('train','1m'),('test','1m'),('test','60m'),('test','1B'),('est','10b'),('est','70b')]:
        p=pd.read_csv(base/f'{label}_mixture_{scale}.csv');y=pd.read_csv(base/f'{label}_pile_loss_{scale}.csv')
        check(f'{label}_{scale}: 配比与Loss的ID集合相等且无重复',p['index'].is_unique and y['index'].is_unique and set(p['index'])==set(y['index']))
        x=p.drop(columns='index').to_numpy(float);x/=x.sum(axis=1,keepdims=True)
        if train is None:train=x
        overlap=int(np.any(np.max(abs(x[:,None,:]-train[None,:,:]),axis=2)<1e-12,axis=1).sum())
        if label=='test':check(f'{scale}: 训练检验配方无完全重合',overlap==0)
        pairs.append(dict(table=f'{label}_{scale}',rows=len(x),train_recipe_overlap=overlap))
    details['recipe_pairs']=pairs
    q=pd.read_csv(OUT/'q1_sample_scores.csv.gz');v=q[q.valid]
    g=v[['education','language','cleanliness','reference','structure']].to_numpy()
    expected=.7*np.mean(g,axis=1)+.3*(5/np.sum(1/(g+.001),axis=1)-.001)
    check('全部有效样本Q由已输出五组分数独立复算一致',np.max(abs(expected-v.Q.to_numpy()))<1e-12)
    check('全部有效样本冲突标记由五组极差独立复算一致',np.array_equal(np.ptp(g,axis=1)>.5,v.conflict.to_numpy().astype(bool)))

    b=data/'B_scaling_laws';d=pd.read_csv(b/'pythia_training_log_existing.csv')
    check('B1无需按参数与token去重丢弃观测',not d.duplicated(['N_params_B','D_tokens_B']).any())
    m=json.loads((OUT/'q2_model.json').read_text(encoding='utf-8'));n=d.N_params_B.to_numpy();tokens=d.D_tokens_B.to_numpy();target=d.val_loss.to_numpy()
    def prediction(t):return t[0]+t[1]*np.power(n,-t[3])+t[2]*np.power(tokens,-t[4])
    rng=np.random.default_rng(20260925);fits=[]
    for _ in range(16):
        start=[rng.uniform(.1,3),rng.uniform(.05,2),rng.uniform(.2,4),rng.uniform(.05,1),rng.uniform(.05,1)]
        fit=least_squares(lambda t:prediction(t)-target,start,bounds=([0,1e-6,1e-6,.01,.01],[5,20,30,2,2]),max_nfev=5000,ftol=1e-12,xtol=1e-12,gtol=1e-12)
        fits.append(dict(success=fit.success,rmse=float(np.sqrt(np.mean((prediction(fit.x)-target)**2))),max_parameter_difference=float(np.max(abs(fit.x-np.array(m['theta']))))))
    pd.DataFrame(fits).to_csv(OUT/'audit_B1_multistart.csv',index=False)
    check('B1的16组分散初值均复现原参数',all(f['success'] and f['max_parameter_difference']<1e-5 for f in fits))
    q6=pd.read_csv(b/'supplementary_NQ_experiment.csv');q7=pd.read_csv(b/'supplementary_NQ_experiment_expanded.csv');cols=['N_params_B','D_tokens_B','Q_score']
    new=q7[~q7.experiment_id.isin(q6.experiment_id)]
    check('B7新增90条在N/D/Q设计点也与B6无重叠',len(new)==90 and new.merge(q6,on=cols).empty)
    a=q6.merge(q7,on='experiment_id',suffixes=('_6','_7'),validate='one_to_one')
    check('B6的360条嵌套记录在B7中数值完全一致',len(a)==360 and all(np.allclose(a[c+'_6'],a[c+'_7'],rtol=0,atol=1e-12) for c in cols+['val_loss']))
    t=m['theta'];kn,kd=m['quality_theta'];qn=q6.N_params_B.to_numpy();qd=q6.D_tokens_B.to_numpy();qq=q6.Q_score.to_numpy()
    base=t[0]+t[1]*qn**(-t[3])+t[2]*qd**(-t[4])
    quality=t[0]+t[1]*qn**(-t[3])*np.exp(kn*(1-qq))+t[2]*qd**(-t[4])*np.exp(kd*(1-qq))
    details['B6_ablation']=dict(no_quality_rmse=float(np.sqrt(np.mean((q6.val_loss-base)**2))),quality_rmse=float(np.sqrt(np.mean((q6.val_loss-quality)**2))),note='In-sample semi-synthetic comparison only.')

    panel=pd.read_csv(OUT/'q4_open_panel.csv');panel['date']=pd.to_datetime(panel.date)
    X=np.column_stack([np.ones(len(panel)),np.log(panel.N_B),(panel.date-panel.date.min()).dt.total_seconds()/86400/365.25,panel.kind.eq('posttrained').astype(float)])
    y=logit(np.clip(panel.score.to_numpy()/100,.001,.999));rolling=[]
    for fraction in [.5,.65,.8]:
        threshold=panel.date.quantile(fraction);train=panel.date<=threshold;test=~train
        for label,cols in [('size_type_only',[0,1,3]),('size_time_type',[0,1,2,3])]:
            xx=X[:,cols];penalty=np.eye(len(cols))*.01;penalty[0,0]=0
            coef=np.linalg.solve(xx[train].T@xx[train]+penalty,xx[train].T@y[train]);pred=100*expit(xx[test]@coef)
            residual=y[train]-xx[train]@coef
            offsets={k:np.quantile(residual[panel.loc[train,'kind'].to_numpy()==k],.95) for k in ['pretrained','posttrained']}
            upper=100*expit(xx[test]@coef+np.array([offsets[k] for k in panel.loc[test,'kind']]))
            rolling.append(dict(cutoff_fraction=fraction,model=label,train_end=str(threshold.date()),test_end=str(panel.date.max().date()),test_rows=int(test.sum()),rmse=float(np.sqrt(np.mean((panel.loc[test,'score'].to_numpy()-pred)**2))),upper_coverage=float(np.mean(panel.loc[test,'score'].to_numpy()<=upper))))
    pd.DataFrame(rolling).to_csv(OUT/'audit_q4_rolling_holdout.csv',index=False)
    details['rolling_holdouts']=rolling
    details.update(checks=checks,passed=len(checks),failed=0,note='Same supplied sources; additional rolling cutoffs are diagnostics, not newly untouched external validation.')
    (ROOT/'audit/recheck_evidence.json').write_text(json.dumps(details,ensure_ascii=False,indent=2), encoding='utf-8')
    print(json.dumps(details,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
