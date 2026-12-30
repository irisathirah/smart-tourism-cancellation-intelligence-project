"""Train a transparent hotel-cancellation proof-of-concept.

DATA PROVENANCE: SIMULATED hotel bookings (not actual Pahang or Portugal bookings).
For real-data adaptation see prepare_real_hotel_data.py and README.md.
"""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_score, recall_score, f1_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
DATA = ROOT / 'data'
MODELS = ROOT / 'models'
DATA.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
SEED = 29
NUMERIC = ['lead_time_days','stay_nights','weekend_nights','adults','children','previous_cancellations',
           'adr_myr','special_requests','arrival_month']
CATEGORICAL = ['hotel_type','market_segment','deposit_type','repeated_guest']
FEATURES = NUMERIC + CATEGORICAL


def generate_demo_data(n=32000, seed=SEED):
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime('2024-01-01') + pd.to_timedelta(rng.integers(0, 1004, n), unit='D')
    hotel_type = rng.choice(['City Hotel','Coastal Resort','Highland Retreat'],n,p=[.49,.31,.20])
    lead = np.clip(rng.gamma(1.9, 37, n).round().astype(int),0,365)
    stay = np.clip(rng.poisson(3.2,n)+1,1,21)
    weekend = np.minimum(stay, rng.binomial(stay, .27))
    adults = rng.choice([1,2,3,4],n,p=[.21,.67,.09,.03])
    children = rng.choice([0,1,2,3],n,p=[.82,.12,.05,.01])
    market = rng.choice(['Online Agency','Direct','Corporate','Offline Agency','Groups'],n,p=[.49,.23,.12,.12,.04])
    deposit = rng.choice(['No Deposit','Non Refundable','Refundable'],n,p=[.72,.20,.08])
    repeated = rng.binomial(1,.12,n)
    prev = np.where(rng.random(n)<.87,0,np.minimum(rng.poisson(.75,n)+1,5))
    adr = np.clip(rng.lognormal(4.55,.42,n),35,480).round(2)
    requests = np.clip(rng.poisson(.8,n),0,5)
    month = dates.month.values
    # Ground truth is generated synthetically. These coefficients are DESIGN assumptions,
    # not effects or empirical causal estimates from a real population.
    z = (-1.85 + .012*lead + .13*(stay-3) + .0009*(adr-100)
         + .62*(market=='Online Agency') + .45*(market=='Groups')
         + .16*(market=='Offline Agency') -.36*(market=='Corporate')
         + .24*(deposit=='No Deposit') -1.30*(deposit=='Non Refundable')
         - .35*(deposit=='Refundable') - .85*repeated
         + .97*np.minimum(prev,4) - .39*requests
         + .14*(hotel_type=='City Hotel') -.12*(hotel_type=='Highland Retreat')
         + .10*np.isin(month,[6,7,8,12]) + .06*children
         + .20*((lead>120)&(market=='Online Agency')))
    p = 1/(1+np.exp(-z))
    y = rng.binomial(1,p)
    df = pd.DataFrame({
        'booking_id': [f'DEMO-{i:06d}' for i in range(1,n+1)],
        'booking_date': dates,
        'hotel_type': hotel_type,
        'lead_time_days': lead,
        'stay_nights':stay,
        'weekend_nights':weekend,
        'adults':adults,
        'children':children,
        'market_segment':market,
        'deposit_type':deposit,
        'repeated_guest':repeated,
        'previous_cancellations':prev,
        'adr_myr':adr,
        'special_requests':requests,
        'arrival_month':month,
        'is_canceled':y,
        'data_origin': 'SYNTHETIC_DEMO'
    }).sort_values('booking_date').reset_index(drop=True)
    return df


def make_pipeline(algorithm):
    if algorithm == 'Logistic Regression':
        prep = ColumnTransformer([
            ('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]), NUMERIC),
            ('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('ohe',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CATEGORICAL)
        ])
        clf = LogisticRegression(max_iter=750,random_state=SEED)
    else:
        prep = ColumnTransformer([
            ('num',SimpleImputer(strategy='median'),NUMERIC),
            ('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('ohe',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CATEGORICAL)
        ])
        clf=HistGradientBoostingClassifier(max_iter=140,learning_rate=.055,max_leaf_nodes=18,l2_regularization=3.0,random_state=SEED)
    return Pipeline([('preprocess',prep),('classifier',clf)])


def run(input_csv=None):
    if input_csv:
        df = pd.read_csv(input_csv,parse_dates=['booking_date'])
        data_origin = 'USER_SUPPLIED_REAL_DATA'
    else:
        df=generate_demo_data()
        data_origin = 'SYNTHETIC_DEMO'
    df = df.sort_values('booking_date').reset_index(drop=True)
    for col in FEATURES+['is_canceled','booking_date']:
        if col not in df:
            raise ValueError(f'Missing required column: {col}')
    if not input_csv:
        df.to_csv(DATA/'demo_bookings.csv',index=False)
    # Temporal split: 2024 to mid-2025 training; late 2025 validation; 2026 test.
    a = pd.Timestamp('2025-07-01'); b = pd.Timestamp('2026-01-01')
    train=df[df.booking_date<a]; val=df[(df.booking_date>=a)&(df.booking_date<b)]; test=df[df.booking_date>=b]
    if min(map(len,[train,val,test]))<100: raise ValueError('Not enough rows in temporal splits: need 2024, late-2025, and 2026 booking dates.')
    results=[]
    for alg in ['Logistic Regression','Gradient Boosted Trees']:
        p=make_pipeline(alg)
        p.fit(train[FEATURES],train['is_canceled'])
        probs=p.predict_proba(val[FEATURES])[:,1]
        results.append((roc_auc_score(val['is_canceled'],probs),alg))
    _,winner=max(results)
    p=make_pipeline(winner)
    trainval=pd.concat([train,val],axis=0)
    p.fit(trainval[FEATURES],trainval['is_canceled'])
    proba=p.predict_proba(test[FEATURES])[:,1]
    preds=(proba>=.5).astype(int)
    tn,fp,fn,tp=map(int,confusion_matrix(test['is_canceled'],preds,labels=[0,1]).ravel())
    scored=test[['booking_id','booking_date']+FEATURES+['is_canceled','data_origin']].copy()
    scored['cancel_risk_score']=proba
    scored['predicted_cancellation']=preds
    scored['risk_band']=pd.cut(proba,bins=[-1,.35,.60,1.001],labels=['Low','Medium','High'],right=False).astype(str)
    scored['gross_booking_value_myr']=scored.adr_myr*scored.stay_nights
    scored['gross_value_exposure_myr']=scored.gross_booking_value_myr*scored.cancel_risk_score
    scored['suggested_action']=scored.risk_band.map({
        'High':'Priority outreach / confirm intent',
        'Medium':'Reminder / flexible offer review',
        'Low':'Standard booking communication'})
    scored.to_csv(DATA/'powerbi_scored_bookings.csv',index=False)
    joblib.dump(p, MODELS/'cancellation_model.joblib',compress=3)
    valdf=pd.DataFrame(results,columns=['validation_roc_auc','algorithm'])
    scores={
        'data_origin':data_origin,'total_n':int(len(df)),
        'train_n':int(len(train)),'validation_n':int(len(val)),'test_n':int(len(test)),
        'model':winner,
        'test_base_rate':round(float(test.is_canceled.mean()),4),
        'test_auc':round(float(roc_auc_score(test.is_canceled,proba)),4),
        'test_average_precision':round(float(average_precision_score(test.is_canceled,proba)),4),
        'test_brier':round(float(brier_score_loss(test.is_canceled,proba)),4),
        'test_precision':round(float(precision_score(test.is_canceled,preds,zero_division=0)),4),
        'test_recall':round(float(recall_score(test.is_canceled,preds,zero_division=0)),4),
        'test_f1':round(float(f1_score(test.is_canceled,preds,zero_division=0)),4),
        'confusion_matrix':{'tn':tn,'fp':fp,'fn':fn,'tp':tp},
        'risk_distribution':{k:int((scored.risk_band==k).sum()) for k in ['Low','Medium','High']},
        'validation_candidates':{r['algorithm']:round(float(r['validation_roc_auc']),4) for _,r in valdf.iterrows()},
        'caution':'Synthetic demonstration data. No real hotel validation; not a production-ready cancellation prediction.'
    }
    (MODELS/'metrics.json').write_text(json.dumps(scores,indent=2),encoding='utf-8')
    print(json.dumps(scores,indent=2))
    return scores

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--csv',default=None,help='Optional CSV of real hotel bookings in the demo schema')
    args=parser.parse_args()
    run(args.csv)
