"""Train-only model selection; untouched 1M/60M/1B tests and estimated tables."""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import PolynomialFeatures
from common import DATA,OUT,SEED,csv,save_json,metrics

def features(p,kind):
    if kind=='linear':return p
    if kind=='sqrt':return np.sqrt(p)
    if kind=='log':return np.log(p+1e-4)
    if kind=='quadratic':return PolynomialFeatures(2,include_bias=False).fit_transform(p)
    raise ValueError(kind)

def read_pair(label,scale):
    base=DATA/'A_data_value/regmix_tables'
    p=pd.read_csv(base/f'{label}_mixture_{scale}.csv');y=pd.read_csv(base/f'{label}_pile_loss_{scale}.csv')
    assert p['index'].is_unique and y['index'].is_unique, 'Duplicate recipe IDs'
    assert set(p['index'])==set(y['index']), 'Mixture/Loss recipe IDs do not match'
    d=p.merge(y,on='index',validate='one_to_one')
    pc=[c for c in d if c.startswith('train_')];yc=[c for c in d if c.startswith('metric/')]
    x=d[pc].to_numpy();err=np.max(abs(x.sum(axis=1)-1))
    assert np.min(x)>=0 and np.all(x.sum(axis=1)>0)
    x=x/x.sum(axis=1,keepdims=True)
    return d['index'].values,x,d[yc].to_numpy(),pc,yc,err

def main():
    ids,p,y,pc,yc,err=read_pair('train','1m')
    folds=list(KFold(5,shuffle=True,random_state=SEED).split(p))
    cv=[]
    for kind in ['linear','sqrt','log','quadratic']:
        x=features(p,kind)
        for alpha in [1e-4,.001,.01,.1,1,10]:
            pred=np.empty_like(y)
            for tr,va in folds:
                model=Ridge(alpha=alpha).fit(x[tr],y[tr]);pred[va]=model.predict(x[va])
            cv.append(dict(kind=kind,alpha=alpha,macro_rmse=np.mean(np.sqrt(np.mean((y-pred)**2,axis=0))),aggregate_rmse=np.sqrt(np.mean((y.mean(axis=1)-pred.mean(axis=1))**2))))
    table=csv('q1_mixture_cv.csv',cv).sort_values('macro_rmse');best=table.iloc[0]
    kind=best.kind;model=Ridge(alpha=best.alpha).fit(features(p,kind),y)
    pref=p.mean(axis=0);predict=lambda pp:model.predict(features(np.atleast_2d(pp),kind)).mean(axis=1)
    # Decision is explicitly restricted to tested training recipes.
    scores=predict(p);ix=int(np.argmin(scores));pstar=p[ix]
    quality=pd.read_csv(OUT/'q1_domain_quality.csv').query("scope=='union'").set_index('domain').Q
    mapping=pd.read_csv(DATA/'A_data_value/domain_mapping_guide.csv').set_index('mixture_domain')
    rows=[];qvec=[]
    for j,col in enumerate(pc):
        domain=col.replace('train_the_pile_','');mapped=mapping.loc[domain,'quality_domain']
        q=float(quality.get(mapped,quality.mean()));qvec.append(q)
        rows.append(dict(domain=domain,reference_share=pref[j],selected_share=pstar[j],mapped_quality_domain=mapped,mapping_type=mapping.loc[domain,'mapping_type'],Q=q))
    csv('q1_selected_recipe.csv',rows)
    validation=[];detail=[];scale_contrasts=[]
    for label,scale in [('test','1m'),('test','60m'),('test','1B'),('est','10b'),('est','70b')]:
        idx,pp,yy,test_pc,test_yc,rounderr=read_pair(label,scale)
        assert test_pc==pc and test_yc==yc, 'Training/test column order differs'
        yp=model.predict(features(pp,kind))
        yyavg=yy.mean(axis=1);ypavg=yp.mean(axis=1)
        mm=metrics(yyavg,ypavg)
        # Centered metrics describe shape/ranking only, not blind absolute Loss prediction.
        centered=np.sqrt(np.mean(((yyavg-yyavg.mean())-(ypavg-ypavg.mean()))**2))
        slope=np.polyfit(ypavg,yyavg,1)[0]
        validation.append(dict(dataset=f'{label}_{scale}',nature='observed' if label=='test' else 'estimated_not_independent',**mm,centered_rmse_diagnostic=centered,diagnostic_transfer_slope=slope,max_rounding_error=rounderr))
        for j,col in enumerate(yc):detail.append(dict(dataset=f'{label}_{scale}',target=col,**metrics(yy[:,j],yp[:,j])))
        if label=='test':scale_contrasts.append(dict(scale=scale,slope=slope))
        csv(f'q1_predictions_{label}_{scale}.csv',pd.DataFrame(dict(index=idx,observed_mean_loss=yyavg,predicted_1m_scale_loss=ypavg)))
    csv('q1_mixture_validation.csv',validation);csv('q1_mixture_domain_validation.csv',detail)
    # Tangent-space effects: take epsilon mass from all other domains proportionately.
    eps=.005;effects=[];deltas=[]
    for j,col in enumerate(pc):
        delta=-pref/(1-pref[j]);delta[j]=1;deltas.append(delta)
        effect=(predict(pref+eps*delta)[0]-predict(pref)[0])/eps
        effects.append(dict(domain=col.replace('train_the_pile_',''),loss_change_per_share=effect))
    csv('q1_mixture_marginal_effects.csv',effects)
    # Zero replacement sensitivity uses only training folds; no retuning on tests.
    epsrows=[]
    for zero_eps in [1e-5,1e-4,1e-3,1e-2]:
        xx=np.log(p+zero_eps);pred=np.empty_like(y)
        for tr,va in folds:
            pred[va]=Ridge(alpha=10.).fit(xx[tr],y[tr]).predict(xx[va])
        epsrows.append(dict(zero_replacement=zero_eps,alpha=10.,macro_cv_rmse=np.mean(np.sqrt(np.mean((y-pred)**2,axis=0))),mean_loss_cv_rmse=np.sqrt(np.mean((y.mean(axis=1)-pred.mean(axis=1))**2))))
    csv('q1_zero_replacement_sensitivity.csv',epsrows)
    pairs=[]
    for i in range(17):
        for j in range(i+1,17):
            a=deltas[i]*eps;b=deltas[j]*eps
            cross=(predict(pref+a+b)[0]-predict(pref+a)[0]-predict(pref+b)[0]+predict(pref)[0])/eps**2
            pairs.append(dict(domain_i=pc[i].replace('train_the_pile_',''),domain_j=pc[j].replace('train_the_pile_',''),cross_derivative=cross))
    csv('q1_mixture_interactions.csv',pairs)
    shift=float(predict(pstar)[0]-predict(pref)[0])
    save_json('q1_mixture_model.json',dict(kind=kind,alpha=float(best.alpha),coefficient=model.coef_,intercept=model.intercept_,domains=pc,target_columns=yc,reference=pref,selected=pstar,selected_train_index=int(ids[ix]),mixture_shift=shift,Q0=float(pstar@qvec),Q0_reference=float(pref@qvec),cv_rmse=float(best.macro_rmse),train_max_rounding_error=err,note='Fixed recipe selected from 512 training recipes; no claim of global continuous simplex optimum. Transfer multiplier is an explicit assumption.'))
    print('Mixture selected',kind,'alpha',best.alpha,'train CV macro RMSE',best.macro_rmse,flush=True)

if __name__=='__main__':main()
