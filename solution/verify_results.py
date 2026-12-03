"""Numerical invariants and independent mathematical checks, not mock tests."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from common import OUT,csv,save_json,generalized
from q3_optimize import solve,cost,ETA

def main():
    checks=[]
    def check(label,condition):
        assert bool(condition),label
        checks.append(dict(check=label,passed=True))
    qa=json.loads((OUT/'q1_summary.json').read_text(encoding='utf-8'))
    check('A1/A2/A3全量读取272505行',qa['raw_records']==272505)
    check('去重后261086条且19条未评分',qa['unique_records']==261086 and qa['invalid_unique']==19)
    w=pd.read_csv(OUT/'q1_indicator_weights.csv')
    check('22维主权重非负且和为1',len(w)==22 and (w.primary>=0).all() and np.isclose(w.primary.sum(),1))
    scores=pd.read_csv(OUT/'q1_sample_scores.csv.gz',usecols=['Q','Q_arithmetic','valid'])
    check('有效质量分范围且冲突消解分不大于算术分',scores.loc[scores.valid,'Q'].between(0,1).all() and (scores.Q.dropna()<=scores.Q_arithmetic.dropna()+1e-10).all())
    recipe=pd.read_csv(OUT/'q1_selected_recipe.csv')
    check('参考和候选配方满足17维单纯形',len(recipe)==17 and np.isclose(recipe.reference_share.sum(),1) and np.isclose(recipe.selected_share.sum(),1) and (recipe[['reference_share','selected_share']]>=0).all().all())
    q3=pd.read_csv(OUT/'q3_optimal_allocations.csv')
    check('三种预算乘五个真实上下文乘三种成本共45组',len(q3)==45)
    rebuilt=6*q3.N_B*q3.D_B*1e18+ETA*q3.context*q3.N_B*q3.D_B*1e18+np.array([r.D_B*1e9*(cost(r.Q,r.cost)-cost(r.Q0,r.cost)) for _,r in q3.iterrows()])
    check('独立重算总成本等于预算',np.max(abs(rebuilt/q3.C_FLOPs-1))<1e-8)
    check('质量约束与正参数数据量',(q3.Q>=q3.Q0-1e-9).all() and (q3.Q<=1).all() and (q3[['N_B','D_B']]>0).all().all())
    sc=json.loads((OUT/'q2_model.json').read_text(encoding='utf-8'));t=sc['theta'];qt=sc['quality_theta']
    for _,r in q3.query("context==2048").iterrows():
        fine=solve(r.C_FLOPs,r.context,r.cost,t,qt,r.Q0,0.,grid_n=401)
        check(f'Q网格加密一致:{r.cost}:{r.C_FLOPs:.0e}',abs(fine['loss']-r.loss)<1e-7)
    n,d,q=1.,100.,.7;h=1e-5;e,a,b,al,be=t;kn,kd=qt
    x=a*n**(-al)*np.exp(kn*(1-q));y=b*d**(-be)*np.exp(kd*(1-q))
    numerical=(generalized(t,qt,n,d,q+h)-generalized(t,qt,n,d,q-h))/(2*h)
    check('质量偏导公式通过中心差分核验',np.isclose(numerical,-kn*x-kd*y,rtol=1e-7))
    equiv=sc['elasticity_example']['Q_plus_0_1_equivalent_N_B']
    check('质量增加0.1的有限参数等价式',np.isclose(generalized(t,qt,n,d,q+.1),generalized(t,qt,equiv,d,q),rtol=1e-10))
    ca=json.loads((OUT/'q4_C8_audit.json').read_text(encoding='utf-8'))
    check('逐任务JSON1958个中1954个可解析',ca['json_files']==1958 and ca['parseable_files']==1954 and len(ca['broken_files'])==4)
    check('BBH逐任务加权均值复现来源汇总',ca['max_group_difference']<1e-10)
    decomp=pd.read_csv(OUT/'q4_contribution_decomposition.csv')
    check('Shapley两项贡献精确可加',np.allclose(decomp.scale_points+decomp.non_scale_time_points,decomp.modeled_change))
    panel=pd.read_csv(OUT/'q4_open_panel.csv');panel['date']=pd.to_datetime(panel.date)
    ev=json.loads((OUT/'q4_summary.json').read_text(encoding='utf-8'));coef=ev['coef']
    check('主分析排除全部有歧义的重复模型',panel.Model.is_unique and ev['duplicate_evaluations']['eligible_models_excluded']==30 and len(panel)==1262)
    for row in decomp.itertuples():
        sub=panel[panel.kind.eq(row.kind)]
        early=sub[sub.date.le(sub.date.quantile(.2))];late=sub[sub.date.ge(sub.date.quantile(.8))]
        def mean_prediction(frame):
            z=coef['intercept']+coef['log_N']*np.log(frame.N_B)+coef['time_years']*(frame.date-panel.date.min()).dt.total_seconds()/86400/365.25+coef['posttrained']*frame.kind.eq('posttrained')
            return float(np.mean(100*expit(z)))
        check(f'分解等于逐模型预测后求均值的队列差:{row.kind}',np.isclose(mean_prediction(late)-mean_prediction(early),row.modeled_change,rtol=0,atol=1e-10))
    c3=ev['C3']['row_crosscheck']
    check('C3的4573条评分逐记录复现C1且未重复计权',c3['matched_evaluations']==4573 and c3['inconsistent_numeric_rows']==0 and c3['C3_leaderboard_unmatched']==0)
    fc=pd.read_csv(OUT/'q4_frontier_forecast.csv')
    check('预测分数和条件区间有界有序',fc.frontier_p95.between(0,100).all() and (fc.conditional_lo<=fc.conditional_hi).all() and fc.conditional_lo.between(0,100).all() and fc.conditional_hi.between(0,100).all())
    csv('verification_checks.csv',checks);save_json('verification_summary.json',dict(passed=len(checks),failed=0))
    print(f'{len(checks)} numerical verification checks passed.')

if __name__=='__main__':main()
