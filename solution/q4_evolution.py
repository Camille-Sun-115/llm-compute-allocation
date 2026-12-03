"""Audited open-weight panel, associative decomposition and conditional frontier."""
import json,re
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import least_squares,linear_sum_assignment
from scipy.stats import spearmanr
from common import DATA,OUT,SEED,csv,save_json,metrics

TASKS=['IFEval','BBH','MATH Lvl 5','GPQA','MUSR','MMLU-PRO']
LICENSES={'apache-2.0','mit','gpl-3.0','bsd-3-clause-clear','afl-3.0','osl-3.0','wtfpl','cc-by-4.0','cc-by-sa-4.0'}
def key(s):return re.sub('[^a-z0-9]','',str(s).split('/')[-1].lower())
def kind(s):
    s=str(s)
    if 'continuously pretrained' in s:return 'continued_pretrained'
    if 'pretrained' in s:return 'pretrained'
    if 'chat models' in s or 'fine-tuned' in s:return 'posttrained'
    if 'merges' in s:return 'merged'
    return 'other'

def design(d,anchor):
    return np.column_stack([np.ones(len(d)),np.log(d.N_B),((d.date-anchor).dt.total_seconds()/86400/365.25),d.kind.eq('posttrained').astype(float)])

def fit_reg(X,y,ridge=.01):
    penalty=np.eye(X.shape[1])*ridge;penalty[0,0]=0
    return np.linalg.solve(X.T@X+penalty,X.T@y)

def cohort_contribution(x0,x1,coef):
    """Decompose mean predicted scores, not prediction at mean features.

    Cross-cohort counterfactuals uniformly pair early and late observations.
    Within-cohort size/time dependence is retained at both observed endpoints.
    """
    f00=float(np.mean(100*expit(x0@coef)))
    f11=float(np.mean(100*expit(x1@coef)))
    base=coef[0]+coef[3]*x0[0,3]
    f10=float(np.mean(100*expit(base+coef[1]*x1[None,:,1]+coef[2]*x0[:,None,2])))
    f01=float(np.mean(100*expit(base+coef[1]*x0[:,None,1]+coef[2]*x1[None,:,2])))
    return .5*(f10-f00+f11-f01),.5*(f01-f00+f11-f10),f00,f11

def c3_crosscheck(raw,ext):
    """Match repeated evaluations by all scores, with float tolerance."""
    cols=['#Params (B)']+TASKS
    comparable=ext[ext.Source.eq('Open LLM Leaderboard')].rename(columns={
        'Params_B':'#Params (B)','MATH_Lvl5':'MATH Lvl 5','MMLU_PRO':'MMLU-PRO'})
    groups={name:g for name,g in comparable.groupby('Model')};records=[]
    for name,source in raw.groupby('Model'):
        target=groups.get(name)
        if target is None:continue
        a=source[cols].to_numpy(float);b=target[cols].to_numpy(float)
        delta=np.max(np.abs(a[:,None,:]-b[None,:,:]),axis=2)
        ii,jj=linear_sum_assignment(np.nan_to_num(delta,nan=1e6))
        for i,j in zip(ii,jj):
            records.append(dict(Model=name,C1_row=int(source.index[i]),C3_row=int(target.index[j]),
                                max_numeric_difference=delta[i,j],
                                submission_year_matches=source.date.iloc[i].year==target.Year.iloc[j]))
    checked=csv('q4_C3_row_crosscheck.csv',records)
    return dict(matched_evaluations=len(checked),C1_unmatched=len(raw)-len(checked),
                C3_leaderboard_unmatched=len(comparable)-len(checked),
                max_numeric_difference=float(checked.max_numeric_difference.max()),
                inconsistent_numeric_rows=int((checked.max_numeric_difference>1e-8).sum()),
                inconsistent_year_rows=int((~checked.submission_year_matches).sum()))

def c8_analysis(base):
    tasks=[];models=[];broken=[];parsed=0;total=0
    dirs=sorted((base/'detailed_results').iterdir())
    for directory in dirs:
        if not directory.is_dir():continue
        valid=[]
        for f in sorted(directory.glob('*.json')):
            total+=1
            try:
                j=json.loads(f.read_text(encoding='utf-8'));assert isinstance(j.get('results'),dict)
                parsed+=1;valid.append((f,j))
            except (ValueError,UnicodeError,AssertionError):broken.append(f.relative_to(base).as_posix())
        if not valid:continue
        f,j=valid[-1];entries=[]
        for name,val in j['results'].items():
            if not name.startswith('leaderboard_bbh_'):continue
            score=val.get('acc_norm,none');count=j.get('n-samples',{}).get(name,{}).get('effective')
            if isinstance(score,(int,float)):
                n=float(count) if isinstance(count,(int,float)) and count>0 else 1.
                entries.append((name,float(score),n))
                tasks.append(dict(model_directory=directory.name,task=name,raw_accuracy=score,n_samples=n))
        if entries:
            weighted=np.average([a[1] for a in entries],weights=[a[2] for a in entries])
            group=j['results'].get('leaderboard_bbh',{}).get('acc_norm,none',np.nan)
            models.append(dict(model_directory=directory.name,file=f.name,n_tasks=len(entries),macro_accuracy=np.mean([a[1] for a in entries]),sample_weighted_accuracy=weighted,reported_group_accuracy=group,difference=weighted-group))
    task_frame=pd.DataFrame(tasks);csv('q4_C8_bbh_models.csv',models)
    summary=task_frame.groupby('task').raw_accuracy.agg(['count','mean','std','median']).reset_index().sort_values('mean')
    csv('q4_C8_bbh_tasks.csv',summary)
    save_json('q4_C8_audit.json',dict(directories=len(dirs),json_files=total,parseable_files=parsed,parseable_model_directories=sum(1 for _ in models),BBH_models=len(models),broken_files=broken,aggregation='Latest parseable file by filename per directory; BBH leaf tasks only; both macro and sample-weighted accuracy; raw metrics not leaderboard normalized scores.',max_group_difference=float(pd.DataFrame(models).difference.abs().max())))
    print('C8 parsed',parsed,'JSON; BBH models',len(models),flush=True)

def bridge_analysis(base):
    br=pd.read_csv(base/'loss_benchmark_bridge_expanded.csv');rows=[];models={}
    for label,df in [('high',br[br.Loss_Comparability.str.startswith('High')]),('medium',br[br.Loss_Comparability.str.startswith('Medium')])]:
        x=df.Val_Loss.values;y=df.LB_Average.values
        def fit(x,y):
            return least_squares(lambda t:100*expit(t[0]-t[1]*x)-y,[-1.,.2],bounds=([-50,0],[50,50])).x
        t=fit(x,y);p=100*expit(t[0]-t[1]*x)
        loo=np.array([100*expit((lambda tt:tt[0]-tt[1]*x[i])(fit(np.delete(x,i),np.delete(y,i)))) for i in range(len(df))])
        rows.append(dict(stratum=label,intercept=t[0],negative_loss_coefficient=t[1],loss_min=min(x),loss_max=max(x),pearson=float(np.corrcoef(x,y)[0,1]),**metrics(y,p),loo_rmse=np.mean((y-loo)**2)**.5))
        models[label]=dict(intercept=t[0],slope=t[1],loss_range=[float(min(x)),float(max(x))],residual_sd=float(np.std(y-p,ddof=2)),slope_on_boundary=bool(t[1]<1e-5))
    csv('q4_bridge_validation.csv',rows);save_json('q4_bridge_models.json',models)
    opt=pd.read_csv(OUT/'q3_optimal_allocations.csv');outputs=[]
    for _,r in opt.query("context==2048 and cost=='exponential'").iterrows():
        for label,t in models.items():
            score=100*expit(t['intercept']-t['slope']*r.loss)
            outputs.append(dict(C_FLOPs=r.C_FLOPs,loss=r.loss,stratum=label,mapped_score=score,conditional_residual_lo=max(0,score-1.96*t['residual_sd']),conditional_residual_hi=min(100,score+1.96*t['residual_sd']),outside_bridge_loss_range=not(t['loss_range'][0]<=r.loss<=t['loss_range'][1])))
    csv('q4_Q3_bridge_projections.csv',outputs)

def main():
    base=DATA/'C_efficiency_evolution';raw=pd.read_csv(base/'leaderboard_cleaned.csv')
    epoch=pd.read_csv(base/'epoch_all_ai_models.csv');ext=pd.read_csv(base/'leaderboard_extended_timeseries.csv')
    raw['date']=pd.to_datetime(raw['Submission Date'],errors='coerce');raw['N_B']=pd.to_numeric(raw['#Params (B)'],errors='coerce');raw['kind']=raw.Type.map(kind)
    raw['score']=raw[TASKS].mean(axis=1,skipna=False);raw['key']=raw.Model.map(key)
    duplicate_mask=raw.Model.duplicated(False)
    # Model alone cannot identify conflicting evaluations; no revision/config
    # field is supplied. Exclude ambiguous names instead of selecting by file order.
    ambiguous_models=set(raw.loc[duplicate_mask,'Model'])
    csv('q4_C1_duplicate_evaluations.csv',raw.loc[duplicate_mask])
    epoch['key']=epoch.Model.map(key);ambiguous=epoch.key.duplicated(False)
    e=epoch.loc[~ambiguous].copy();e['epoch_date']=pd.to_datetime(e['Publication date'],errors='coerce')
    e['compute']=pd.to_numeric(e['Training compute (FLOP)'],errors='coerce');e['tokens']=pd.to_numeric(e['Training dataset size (total)'],errors='coerce')
    e['epoch_N_B']=pd.to_numeric(e['Parameters'],errors='coerce')/1e9
    cols=['key','Model','epoch_date','compute','tokens','epoch_N_B','Open model weights?','Model accessibility']
    joined=raw.merge(e[cols],on='key',how='left',suffixes=('','_epoch'),validate='many_to_one')
    size_ratio=joined.N_B/joined.epoch_N_B
    joined['name_matched']=joined.Model_epoch.notna()
    joined['reliable_match']=joined.name_matched & (size_ratio.between(.75,1.33)|size_ratio.isna())
    joined['epoch_open']=joined['reliable_match']&joined['Open model weights?'].eq('Yes')
    joined['license_selected']=joined['Hub License'].isin(LICENSES)
    # Named license whitelist OR explicit open weights metadata. This is an
    # operational open-weights definition, not a claim of unrestricted licensing.
    joined['selected_open']=joined.license_selected|joined.epoch_open
    # Do not override a reliable explicit closed-weight record with its license string.
    joined.loc[joined.reliable_match&joined['Open model weights?'].eq('No'),'selected_open']=False
    good=joined.selected_open & joined.date.notna() & joined.N_B.gt(0) & joined.score.between(0,100) & joined.kind.isin(['pretrained','posttrained'])
    eligible_panel=joined.loc[good].copy()
    d=eligible_panel.loc[~eligible_panel.Model.isin(ambiguous_models)].copy().sort_values('date')
    csv('q4_open_panel.csv',d[['Model','N_B','date','Hub License','kind','score','license_selected','epoch_open','reliable_match']+TASKS])
    cutoff=d.date.max();anchor=d.date.min();X=design(d,anchor);y=logit(np.clip(d.score.values/100,.001,.999));coef=fit_reg(X,y)
    residual=y-X@coef
    front={k:float(np.quantile(residual[d.kind.values==k],.95)) for k in ['pretrained','posttrained']}
    # Temporal holdout; no held-out observations set coefficients/frontier offsets.
    threshold=d.date.quantile(.8);tr=d.date<=threshold;va=~tr;bt=fit_reg(X[tr],y[tr]);res_tr=y[tr]-X[tr]@bt
    offsets={k:np.quantile(res_tr[d.loc[tr,'kind'].values==k],.95) for k in front}
    pv=100*expit(X[va]@bt);upper=100*expit(X[va]@bt+np.array([offsets[k] for k in d.loc[va,'kind']]))
    holdout=dict(**metrics(d.loc[va,'score'],pv),frontier_coverage=float(np.mean(d.loc[va,'score'].values<=upper)),train_end=str(threshold.date()),test_end=str(cutoff.date()))
    duplicate_sensitivity=[]
    variants=[('exclude_ambiguous',d),('first_eligible_row',eligible_panel.drop_duplicates('Model',keep='first')),
              ('last_eligible_row',eligible_panel.drop_duplicates('Model',keep='last'))]
    for policy,variant in variants:
        vx=design(variant,anchor);vy=logit(np.clip(variant.score.to_numpy()/100,.001,.999))
        cc=fit_reg(vx,vy)
        duplicate_sensitivity.append(dict(policy=policy,rows=len(variant),**dict(zip(['intercept','log_N','time_years','posttrained'],cc))))
    csv('q4_duplicate_policy_sensitivity.csv',duplicate_sensitivity)
    # C3 overlaps C1. Historical approximate rows are separately audited.
    existing=set(raw.Model)
    ext['component_mean']=ext[['IFEval','BBH','MATH_Lvl5','GPQA','MUSR','MMLU_PRO']].mean(axis=1,skipna=False)
    ext['average_discrepancy']=ext.Average-ext.component_mean
    historical=ext[ext.Source.ne('Open LLM Leaderboard')].copy()
    csv('q4_C3_historical_audit.csv',historical)
    c3summary=dict(rows=len(ext),overlap_C1=int(ext.Model.isin(existing).sum()),historical_rows=len(historical),historical_inconsistent_average=int((historical.average_discrepancy.abs()>.1).sum()),historical_max_average_discrepancy=float(historical.average_discrepancy.abs().max()),use='Historical context/sensitivity only; noncomparable historical rows excluded from v2 coefficient fit.')
    c3summary['row_crosscheck']=c3_crosscheck(raw,ext)
    # C4 compute frontier uses records no later than C1 cutoff to prevent leakage.
    macro=epoch.copy();macro['date']=pd.to_datetime(macro['Publication date'],errors='coerce');macro['compute']=pd.to_numeric(macro['Training compute (FLOP)'],errors='coerce');macro['tokens']=pd.to_numeric(macro['Training dataset size (total)'],errors='coerce')
    macro=macro[macro['Open model weights?'].eq('Yes') & macro.Domain.fillna('').str.contains('Language',case=False) & macro.date.le(cutoff) & macro.date.ge('2019-01-01') & macro.compute.gt(0)].copy()
    macro['year']=macro.date.dt.year
    annual=macro.groupby('year').agg(n=('compute','size'),compute_q90=('compute',lambda z:z.quantile(.9)),token_count=('tokens','count'),tokens_q90=('tokens',lambda z:z.quantile(.9))).reset_index()
    csv('q4_C4_annual_compute_data.csv',annual)
    eligible=annual[annual.n.ge(5)&annual.year.lt(cutoff.year)]
    growth=float(np.polyfit(eligible.year,np.log(eligible.compute_q90),1)[0]) if len(eligible)>=3 else 0.
    growth=max(0.,growth)
    # Validate size proxy on exact/unique C4 links with compute AND data quantity.
    matched=joined[joined.Model.isin(d.Model)&joined.reliable_match & joined.compute.gt(0)&joined.tokens.gt(0)&joined.score.between(.01,99.99)&joined.epoch_date.le(cutoff)].copy()
    matched['compute_to_6ND']=matched.compute/(6*matched.N_B*1e9*matched.tokens)
    csv('q4_C4_matched_metadata.csv',matched[['Model','Model_epoch','N_B','epoch_N_B','compute','tokens','epoch_date','date','score','kind','compute_to_6ND','Open model weights?']])
    supplemental={}
    if len(matched)>8:
        xx=np.column_stack([np.ones(len(matched)),np.log(matched.compute/1e21),np.log(matched.tokens/1e9),(matched.date-anchor).dt.days/365.25,matched.kind.eq('posttrained').astype(float)])
        yy=logit(matched.score.values/100);cc=fit_reg(xx,yy)
        supplemental=dict(columns=['intercept','log_compute','log_tokens','time_years','posttrained'],coef=cc,condition_number=float(np.linalg.cond(xx)),**metrics(matched.score,100*expit(xx@cc)))
    # Organization cluster bootstrap, not row IID; intervals still omit all
    # unobserved family and evaluation-protocol shifts.
    rng=np.random.default_rng(SEED);org=d.Model.str.split('/').str[0].values;orgs=np.unique(org);boots=[];fboots=[]
    indices={o:np.flatnonzero(org==o) for o in orgs}
    for _ in range(250):
        idx=np.concatenate([indices[o] for o in rng.choice(orgs,len(orgs),replace=True)])
        cc=fit_reg(X[idx],y[idx]);boots.append(cc);rr=y[idx]-X[idx]@cc
        fboots.append({k:float(np.quantile(rr[d.kind.values[idx]==k],.95)) for k in front})
    boot=np.asarray(boots);csv('q4_bootstrap_coefficients.csv',pd.DataFrame(boot,columns=['intercept','log_N','time','posttrained']))
    # Shapley decomposition for within-type early vs late submission cohorts.
    decomp=[]
    for k in front:
        sub=d[d.kind.eq(k)];lo=sub[sub.date.le(sub.date.quantile(.2))];hi=sub[sub.date.ge(sub.date.quantile(.8))]
        x0=design(lo,anchor);x1=design(hi,anchor)
        sn,st,f00,f11=cohort_contribution(x0,x1,coef)
        vals=np.array([cohort_contribution(x0,x1,cc)[:2] for cc in boot]);ci=np.quantile(vals,[.025,.975],axis=0)
        shares=vals[:,0]/np.where(abs(vals.sum(axis=1))>1e-6,vals.sum(axis=1),np.nan)
        decomp.append(dict(kind=k,early_n=len(lo),late_n=len(hi),observed_score_change=hi.score.mean()-lo.score.mean(),early_mean_prediction=f00,late_mean_prediction=f11,scale_points=sn,non_scale_time_points=st,modeled_change=f11-f00,scale_share=sn/(sn+st) if abs(sn+st)>1e-8 else np.nan,non_scale_share=st/(sn+st) if abs(sn+st)>1e-8 else np.nan,scale_lo=ci[0,0],scale_hi=ci[1,0],time_lo=ci[0,1],time_hi=ci[1,1],scale_share_lo=np.nanquantile(shares,.025),scale_share_hi=np.nanquantile(shares,.975),note='Associative cohort-mean decomposition with uniform pair coupling; not identified causal technology effect.'))
    csv('q4_contribution_decomposition.csv',decomp)
    scaling=json.loads((OUT/'q2_model.json').read_text(encoding='utf-8'));al=scaling['theta'][3];be=scaling['theta'][4]
    allocation_exponent=be/(al+be)
    forecasts=[];trend_sensitivity=[]
    for k in front:
        sub=d[d.kind.eq(k)];n0=float(sub.N_B.quantile(.95));typevalue=float(k=='posttrained')
        initial=np.array([1.,np.log(n0),(cutoff-anchor).days/365.25,typevalue])
        for scenario,frac in [('zero_compute_growth',0.),('half_historical_growth',.5),('historical_growth',1.)]:
            for h in [0,1,2]:
                xx=initial.copy();xx[1]+=allocation_exponent*growth*frac*h;xx[2]+=h
                point=100*expit(xx@coef+front[k])
                vv=np.array([100*expit(xx@cc+fb[k]) for cc,fb in zip(boot,fboots)])
                forecasts.append(dict(kind=k,scenario=scenario,horizon_months=h*12,forecast_date=str((cutoff+pd.DateOffset(months=h*12)).date()),N_B=np.exp(xx[1]),annual_compute_log_growth=growth*frac,frontier_p95=point,conditional_lo=np.quantile(vv,.025),conditional_hi=np.quantile(vv,.975)))
        for retention in [0.,.5,1.]:
            for h in [1,2]:
                xx=initial.copy();xx[1]+=allocation_exponent*growth*.5*h
                xx[2]+=retention*h
                trend_sensitivity.append(dict(kind=k,horizon_months=h*12,technology_trend_retention=retention,frontier_p95=100*expit(xx@coef+front[k]),note='Half historical compute growth; scenario band, not confidence interval.'))
    csv('q4_frontier_forecast.csv',forecasts)
    csv('q4_trend_sensitivity.csv',trend_sensitivity)
    bymonth=d.assign(month=d.date.dt.to_period('M').astype(str)).groupby(['month','kind']).agg(n=('score','size'),mean_score=('score','mean'),frontier_p95=('score',lambda z:z.quantile(.95)),max_score=('score','max'),median_N_B=('N_B','median')).reset_index()
    csv('q4_monthly_frontier.csv',bymonth)
    save_json('q4_summary.json',dict(input_rows=len(raw),selected_rows=len(d),counts_by_type=d.kind.value_counts().to_dict(),license_whitelist=sorted(LICENSES),definition='Explicit license whitelist or exact unique size-consistent Epoch open weights Yes; unknown licenses excluded unless Epoch confirms; merged and continued-pretrained models separately classified and excluded from main fit.',time_axis='Leaderboard submission date',time_start=str(anchor.date()),time_end=str(cutoff.date()),C3=c3summary,duplicate_evaluations=dict(rows=int(duplicate_mask.sum()),models=len(ambiguous_models),eligible_models_excluded=int(eligible_panel.loc[eligible_panel.Model.isin(ambiguous_models),'Model'].nunique()),policy='Exclude all repeated Model keys; compare first/last eligible rows as sensitivity.'),exact_unique_matches=int(joined.name_matched.sum()),reliable_matches=int(joined.reliable_match.sum()),C4_compute_rows=len(macro),C4_complete_matched=len(matched),C4_supplemental=supplemental,compute_log_growth_per_year=growth,allocation_exponent=allocation_exponent,coef=dict(zip(['intercept','log_N','time_years','posttrained'],coef)),coef_ci=np.quantile(boot,[.025,.975],axis=0),temporal_holdout=holdout,frontier_definition='Scenario upper envelope from logit mean plus type-specific 95th residual; not a calibrated conditional 95th percentile or absolute maximum. CSV field frontier_p95 is retained for compatibility.',limitations='Only ~9 months of comparable submission history; causal scale/technology separation and calibrated 24-month forecast are not identified; intervals conditional on trend and growth assumptions.'))
    c8_analysis(base);bridge_analysis(base)
    print('Evolution selected',len(d),'models; growth',growth,'coef',coef,flush=True)

if __name__=='__main__':main()
