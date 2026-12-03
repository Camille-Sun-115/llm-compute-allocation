"""Real-source-labelled B1 fit; grouped validation; B6 conditional quality effects."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.model_selection import GroupKFold
from common import DATA,OUT,SEED,csv,save_json,classic,generalized,metrics

BOUNDS=([0,1e-6,1e-6,.01,.01],[5,20,30,2,2])
def fit(d):
    n,dt,y=d.N_params_B.values,d.D_tokens_B.values,d.val_loss.values
    return least_squares(lambda t:classic(t,n,dt)-y,[1.7,.35,1.2,.34,.28],bounds=BOUNDS,max_nfev=3000).x

def fitq(d,t):
    return least_squares(lambda v:generalized(t,v,d.N_params_B.values,d.D_tokens_B.values,d.Q_score.values)-d.val_loss.values,[.4,.4],bounds=([0,0],[5,5]),max_nfev=1000).x

def main():
    base=DATA/'B_scaling_laws'
    # Q1 provides the only A-side interface. Do not reread raw quality or
    # mixture files in this stage; their scales remain explicit assumptions.
    mixture=json.loads((OUT/'q1_mixture_model.json').read_text(encoding='utf-8'))
    interface=dict(reference_recipe=mixture['reference'],candidate_recipe=mixture['selected'],
                   reference_quality=mixture['Q0_reference'],candidate_quality=mixture['Q0'],
                   centered_candidate_loss_shift=mixture['mixture_shift'],
                   note='Q1 outputs only; cross-source transfer is not identified by B.')
    save_json('q2_q1_interface.json',interface)
    raw=pd.read_csv(base/'pythia_training_log_existing.csv')
    d=raw.query('N_params_B>0 and D_tokens_B>0 and val_loss>0').drop_duplicates(['N_params_B','D_tokens_B'])
    t=fit(d);rows=[]
    pred=classic(t,d.N_params_B,d.D_tokens_B)
    rows.append(dict(dataset='B1_in_sample',nature='source_label_real',**metrics(d.val_loss,pred)))
    cvpred=np.empty(len(d))
    for size in sorted(d.N_params_B.unique()):
        test=d.N_params_B.values==size;tt=fit(d.loc[~test]);cvpred[test]=classic(tt,d.loc[test,'N_params_B'],d.loc[test,'D_tokens_B'])
        rows.append(dict(dataset=f'B1_leave_size_{size}',nature='group_holdout',**metrics(d.loc[test,'val_loss'],cvpred[test])))
    rows.append(dict(dataset='B1_leave_size_all',nature='group_holdout',**metrics(d.val_loss,cvpred)))
    chronological=d.groupby('N_params_B').D_tokens_B.transform(lambda x:x.quantile(.8))
    future=d.D_tokens_B>chronological;tt=fit(d.loc[~future])
    rows.append(dict(dataset='B1_last_20pct_tokens',nature='trajectory_holdout',**metrics(d.loc[future,'val_loss'],classic(tt,d.loc[future,'N_params_B'],d.loc[future,'D_tokens_B']))))
    for f,label,nature in [('cerebras_training_log.csv','B2','semi_synthetic'),('scaling_baseline.csv','B4','cross_family_mixed_validation_sets'),('published_scaling_data.csv','B5','published_mixed_validation_sets'),('supplementary_large_baseline.csv','B10','estimated_not_independent')]:
        dd=pd.read_csv(base/f).dropna(subset=['N_params_B','D_tokens_B','val_loss']).query('N_params_B>0 and D_tokens_B>0')
        pp=classic(t,dd.N_params_B,dd.D_tokens_B)
        rows.append(dict(dataset=label,nature=nature,**metrics(dd.val_loss,pp)))
        dd['predicted_loss']=pp;csv(f'q2_{label}_predictions.csv',dd)
    csv('q2_validation.csv',rows)
    # B6 only; Q units are operational and cross-dataset matching is a hypothesis.
    q=pd.read_csv(base/'supplementary_NQ_experiment.csv')
    qt=fitq(q,t);qpred=generalized(t,qt,q.N_params_B,q.D_tokens_B,q.Q_score)
    qp=np.empty(len(q))
    for size in q.N_params_B.unique():
        mask=q.N_params_B.values==size;v=fitq(q.loc[~mask],t)
        qp[mask]=generalized(t,v,q.loc[mask,'N_params_B'],q.loc[mask,'D_tokens_B'],q.loc[mask,'Q_score'])
    qrows=[dict(dataset='B6_in_sample',**metrics(q.val_loss,qpred)),dict(dataset='B6_leave_size_out',**metrics(q.val_loss,qp))]
    # B7 nests B6: only new experiment IDs constitute additional validation.
    q7=pd.read_csv(base/'supplementary_NQ_experiment_expanded.csv');new=q7.loc[~q7.experiment_id.isin(q.experiment_id)]
    if len(new):qrows.append(dict(dataset='B7_new_ids_only',**metrics(new.val_loss,generalized(t,qt,new.N_params_B,new.D_tokens_B,new.Q_score))))
    csv('q2_quality_validation.csv',qrows)
    examples=[]
    for name,qq,shift in [('reference',mixture['Q0_reference'],0.),('small_model_candidate',mixture['Q0'],mixture['mixture_shift'])]:
        for tau in [-.25,0.,.25,1.]:
            examples.append(dict(recipe=name,N_B=1.,D_B=100.,Q=qq,transfer=tau,
                                 predicted_loss=generalized(t,qt,1.,100.,qq,shift,tau)))
    csv('q2_generalized_recipe_scenarios.csv',examples)
    q['prediction']=qpred;csv('q2_B6_predictions.csv',q)
    # Cluster bootstrap: preserves within-size trajectories; conditional to supplied data.
    rng=np.random.default_rng(SEED);sizes=d.N_params_B.unique();boot=[];qboot=[]
    for _ in range(120):
        sample=pd.concat([d.loc[d.N_params_B==s] for s in rng.choice(sizes,len(sizes),replace=True)])
        tb=fit(sample);boot.append(tb)
        blocks=q.N_params_B.unique();sq=pd.concat([q.loc[q.N_params_B==s] for s in rng.choice(blocks,len(blocks),replace=True)])
        qboot.append(fitq(sq,tb))
    csv('q2_bootstrap_parameters.csv',pd.DataFrame(np.column_stack([boot,qboot]),columns=['E','a','b','alpha','beta','kN','kD']))
    e,a,b,al,be=t;kn,kd=qt;n=1.;dt=100.;Q=.7
    x=a*n**(-al)*np.exp(kn*(1-Q));y=b*dt**(-be)*np.exp(kd*(1-Q));loss=e+x+y
    # N' at original Q giving loss achieved by raising Q at original N.
    target=generalized(t,qt,n,dt,Q+.1);residual=target-e-y
    equiv=(a*np.exp(kn*(1-Q))/residual)**(1/al) if residual>0 else np.inf
    ratio=raw.C_FLOPs_1e21/(.006*raw.N_params_B*raw.D_tokens_B)
    big=pd.read_csv(base/'supplementary_large_models.csv')
    save_json('q2_model.json',dict(parameters=dict(zip(['E','a','b','alpha','beta'],t)),quality_parameters=dict(zip(['kN','kD'],qt)),theta=t,quality_theta=qt,parameter_ci=np.quantile(boot,[.025,.975],axis=0),quality_ci=np.quantile(qboot,[.025,.975],axis=0),B1_input=len(raw),B1_fit=len(d),compute_ratio_median=float(ratio.median()),B9_records=len(big),B9_N_range=[float(big.N_params_B.min()),float(big.N_params_B.max())],elasticity_example=dict(N_B=n,D_B=dt,Q=Q,L=loss,epsilon_N=-al*x/loss,epsilon_D=-be*y/loss,epsilon_Q=-Q*(kn*x+kd*y)/loss,Q_plus_0_1_equivalent_N_B=equiv),assumption='B1 defines the Q=1 reference surface; A score and B6 Q are equated operationally, not experimentally identified.'))
    print('Scaling',t,'quality',qt,flush=True)

if __name__=='__main__':main()
