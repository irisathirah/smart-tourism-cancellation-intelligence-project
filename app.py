"""Smart Tourism | Hotel Cancellation Intelligence.
DATA PROVENANCE: SYNTHETIC DEMONSTRATION. NOT REAL PAHANG HOTEL DATA.
"""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (confusion_matrix, precision_recall_curve, roc_curve,
                             precision_score, recall_score, f1_score)

BASE=Path(__file__).resolve().parent
FEATURES=['lead_time_days','stay_nights','weekend_nights','adults','children',
          'previous_cancellations','adr_myr','special_requests','arrival_month',
          'hotel_type','market_segment','deposit_type','repeated_guest']
COLORS={'Low':'#21B6A8','Medium':'#F0AB4D','High':'#E6656F'}
st.set_page_config(page_title='Smart Tourism | Cancellation Intelligence',page_icon='🏨',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>
:root {--blue:#172A46;}
.stApp {background:#F7FAFC;}
.block-container {padding-top:1.35rem;max-width:1500px;}
.hero {background:linear-gradient(114deg,#14304A 0%,#126F84 95%);border-radius:18px;padding:23px 30px;color:#FFF;}
.hero h1{font-size:2.18rem;font-weight:800;margin:0 0 5px 0;color:#fff;}
.hero p{color:#E2F2F4;font-size:1rem;margin:0}
.smallnote{font-size:.83rem;color:#5B697A}
[data-testid="stMetric"]{background:white;border:1px solid #E4EAF0;border-radius:14px;padding:12px 15px;box-shadow:0 1px 5px #0a2c4c08;}
[data-testid="stSidebar"]{background:#EDF5F9;}
</style>''',unsafe_allow_html=True)

@st.cache_resource
def get_model():
    return joblib.load(BASE/'models/cancellation_model.joblib')

@st.cache_data
def get_data():
    return pd.read_csv(BASE/'data/powerbi_scored_bookings.csv',parse_dates=['booking_date'])

@st.cache_data
def get_metrics():
    return json.loads((BASE/'models/metrics.json').read_text(encoding='utf-8'))

model=get_model(); df=get_data(); metrics=get_metrics()

st.markdown('''<div class="hero"><h1>🏨 Smart Tourism | Booking Risk Intelligence</h1>
<p>Forecast cancellation risk • prioritize guest communication • explore booking value exposure</p></div>''',unsafe_allow_html=True)

with st.sidebar:
    st.title('🧳 Project Navigator')
    st.caption('MAXD 5213 · Individual CLO3 Project')
    section=st.radio('Choose workspace', ['📊 Executive Overview','🔮 Try a Booking','🛠 Action Center','📈 Model Evaluation'], label_visibility='collapsed')
    st.divider()
    st.info('**Dataset:** 32,000 synthetic bookings\n\n**Evaluation:** 8,646 held-out 2026 records\n\n**Selected ML:** '+metrics['model'])
    st.caption('Prepared by Nur Ain Athirah Binti Mohd Hanafi · M152520013')

if section.startswith('📊'):
    st.subheader('Executive Overview')
    st.write('What is the cancellation exposure, where is it concentrated, and which reservations should the team review first?')
    a,b,c=st.columns(3)
    with a: hotels=st.multiselect('Hotel category',sorted(df.hotel_type.unique()),default=sorted(df.hotel_type.unique()))
    with b: bands=st.multiselect('Risk segment',['Low','Medium','High'],default=['Low','Medium','High'])
    with c: segs=st.multiselect('Sales channel',sorted(df.market_segment.unique()),default=sorted(df.market_segment.unique()))
    d=df[df.hotel_type.isin(hotels)&df.risk_band.isin(bands)&df.market_segment.isin(segs)].copy()
    if d.empty: st.warning('No bookings match the current filters.');st.stop()
    n1,n2,n3,n4=st.columns(4)
    n1.metric('Bookings in view',f'{len(d):,}')
    n2.metric('Observed demo cancellations',f'{d.is_canceled.mean():.1%}')
    n3.metric('High-risk bookings',f'{(d.risk_band=="High").sum():,}')
    n4.metric('Model-weighted gross value',f'RM {d.gross_value_exposure_myr.sum():,.0f}',help='The sum of model risk score × nightly rate × booked nights. NOT proven actual revenue loss or forecast net loss.')
    left,right=st.columns([1.25,1])
    with left:
        monthly=d.assign(month=d.booking_date.dt.to_period('M').astype(str)).groupby('month',as_index=False).agg(bookings=('booking_id','size'),cancel_rate=('is_canceled','mean'))
        fig=px.line(monthly,x='month',y='cancel_rate',markers=True,title='Cancellation rate across booking months',labels={'month':'Booking month','cancel_rate':'Actual simulated cancellation rate'})
        fig.update_traces(line_color='#0D8193')
        fig.update_yaxes(tickformat='.0%')
        st.plotly_chart(fig,use_container_width=True)
    with right:
        counts=d.risk_band.value_counts().reindex(['Low','Medium','High'],fill_value=0).reset_index()
        counts.columns=['Risk level','Bookings']
        fig=px.bar(counts,x='Risk level',y='Bookings',color='Risk level',color_discrete_map=COLORS,title='Risk priority distribution',text='Bookings')
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig,use_container_width=True)
    hotel=d.groupby('hotel_type',as_index=False).agg(bookings=('booking_id','size'),cancellation_rate=('is_canceled','mean'),value_exposure=('gross_value_exposure_myr','sum'))
    fig=px.bar(hotel,x='hotel_type',y='cancellation_rate',color='hotel_type',title='Which hotel categories need attention?',labels={'hotel_type':'Hotel category','cancellation_rate':'Demo cancellation rate'})
    fig.update_yaxes(tickformat='.0%')
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig,use_container_width=True)
    st.caption('The displayed percentages are from SYNTHETIC held-out sample bookings and should not be interpreted as actual Pahang hotel statistics.')

elif section.startswith('🔮'):
    st.subheader('Interactive Booking Risk Simulator')
    st.write('Enter a fictional reservation to demonstrate the model inference workflow. The prediction is a statistical score, not a certainty.')
    with st.form('booking_form'):
        c1,c2,c3=st.columns(3)
        with c1:
            hotel=st.selectbox('Hotel category',['City Hotel','Coastal Resort','Highland Retreat'])
            segment=st.selectbox('Booking channel',['Online Agency','Direct','Corporate','Offline Agency','Groups'])
            deposit=st.selectbox('Deposit policy',['No Deposit','Non Refundable','Refundable'])
            repeat=st.selectbox('Returning guest?',['No','Yes'])
        with c2:
            lead=st.slider('Days between booking and arrival',0,365,84)
            stay=st.slider('Total stay nights',1,21,4)
            weekend=st.slider('Weekend nights',0,int(stay),min(2,stay))
            month=st.select_slider('Arrival month',options=list(range(1,13)),value=7)
        with c3:
            guests=st.number_input('Adults',1,6,2)
            children=st.number_input('Children',0,4,0)
            prev=st.number_input('Past cancellations',0,10,0)
            req=st.number_input('Special requests',0,5,1)
            adr=st.number_input('Illustrative nightly rate (RM)',30,800,160,step=10)
        submitted=st.form_submit_button('Calculate cancellation risk',use_container_width=True,type='primary')
    if submitted:
        row={'hotel_type':hotel,'market_segment':segment,'deposit_type':deposit,'repeated_guest':int(repeat=='Yes'),
             'lead_time_days':lead,'stay_nights':stay,'weekend_nights':weekend,'adults':int(guests),'children':int(children),
             'previous_cancellations':int(prev),'adr_myr':float(adr),'special_requests':int(req),'arrival_month':month}
        score=float(model.predict_proba(pd.DataFrame([row])[FEATURES])[:,1][0])
        band='High' if score>=.60 else 'Medium' if score>=.35 else 'Low'
        a,b,c=st.columns([1.4,1,1])
        a.metric('Model cancellation score',f'{score:.1%}')
        b.metric('Risk segment',band)
        c.metric('Gross booking value',f'RM {float(adr)*stay:,.0f}')
        if band=='High':st.error('**Review first:** prioritize a courteous confirmation message; check policy fit before changing deposits.')
        elif band=='Medium':st.warning('**Monitor:** arrange a reminder or a suitable rebooking option for uncertain demand.')
        else:st.success('**Routine flow:** continue standard guest communications and monitoring.')
        st.caption('Scores were learned from a synthetic generator. Changing policy or communication may not cause the predicted probability to change in reality.')
        scenarios=[]
        for alternative,changes in [('Current reservation',{}),('Shorter lead time (30 days)',{'lead_time_days':30}),('Guest has 2 special requests',{'special_requests':2}),('Non-refundable deposit',{'deposit_type':'Non Refundable'})]:
            scenario=row.copy();scenario.update(changes)
            scenarios.append({'Scenario':alternative,'Model risk':float(model.predict_proba(pd.DataFrame([scenario])[FEATURES])[:,1][0])})
        show=pd.DataFrame(scenarios)
        fig=px.bar(show,x='Scenario',y='Model risk',color='Model risk',color_continuous_scale=['#1CAAAA','#E9BB65','#D95761'],title='What-if sensitivity — association, not causal impact')
        fig.update_yaxes(tickformat='.0%',range=[0,1]); fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig,use_container_width=True)
        st.warning('**Interpretation:** These what-if values are model outputs only. They are NOT tested effects of changing deposit policies or guest behaviour.')
    else:
        st.info('Fill in the sample booking and select **Calculate cancellation risk** to see a live prediction.')

elif section.startswith('🛠'):
    st.subheader('Booking Action Center · Prioritize Guest Outreach')
    st.write('This is a reservation-outreach prioritization queue, not an automated cancellation decision.')
    c1,c2,c3=st.columns(3)
    chosen_band=c1.multiselect('Priority',['High','Medium','Low'],default=['High','Medium'])
    chosen_hotel=c2.multiselect('Hotel',sorted(df.hotel_type.unique()),default=sorted(df.hotel_type.unique()))
    min_score=c3.slider('Minimum model score',0.0,1.0,0.35,0.05)
    d=df[df.risk_band.isin(chosen_band)&df.hotel_type.isin(chosen_hotel)&(df.cancel_risk_score>=min_score)].copy()
    st.metric('Cases to consider',len(d))
    cols=['booking_id','hotel_type','market_segment','lead_time_days','stay_nights','deposit_type','cancel_risk_score','risk_band','gross_booking_value_myr','suggested_action']
    d=d.sort_values('cancel_risk_score',ascending=False)
    st.dataframe(d[cols],use_container_width=True,hide_index=True,column_config={
        'cancel_risk_score':st.column_config.ProgressColumn('Risk score (0–1)',format='%.2f',min_value=0,max_value=1),
        'gross_booking_value_myr':st.column_config.NumberColumn('Gross booking value (RM)',format='%.2f')
    })
    st.download_button('Download filtered action list (CSV)',d[cols].to_csv(index=False).encode('utf-8'),'hotel_action_queue_demo.csv','text/csv')
    st.caption('Every record shown is synthetic. Scores support REVIEW and voluntary outreach, not discriminatory restrictions on customers.')

elif section.startswith('📈'):
    st.subheader('Model Evaluation & Technical Storytelling')
    st.write('Held-out chronological test set: 2026 reservations simulated separately from training and validation data.')
    a,b,c,d=st.columns(4)
    a.metric('ROC-AUC',f"{metrics['test_auc']:.3f}")
    b.metric('Average Precision',f"{metrics['test_average_precision']:.3f}")
    c.metric('Precision @ 0.50',f"{metrics['test_precision']:.1%}")
    d.metric('Recall @ 0.50',f"{metrics['test_recall']:.1%}")
    threshold=st.slider('Choose classification threshold for evaluation',0.10,0.90,.50,.05)
    actual=df.is_canceled.astype(int).to_numpy();scores=df.cancel_risk_score.to_numpy();pred=(scores>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(actual,pred,labels=[0,1]).ravel()
    p1,p2,p3=st.columns(3)
    p1.metric('Precision',f'{precision_score(actual,pred,zero_division=0):.1%}')
    p2.metric('Recall',f'{recall_score(actual,pred,zero_division=0):.1%}')
    p3.metric('F1 Score',f'{f1_score(actual,pred,zero_division=0):.1%}')
    left,right=st.columns(2)
    with left:
        z=np.array([[tn,fp],[fn,tp]])
        fig=px.imshow(z,text_auto=True,color_continuous_scale='Teal',labels={'x':'Predicted','y':'Actual'},x=['No cancellation','Cancellation'],y=['No cancellation','Cancellation'],title='Confusion matrix at chosen threshold')
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig,use_container_width=True)
    with right:
        fpr,tpr,_=roc_curve(actual,scores)
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=fpr,y=tpr,mode='lines',name='Model ROC',line=dict(color='#0D8193',width=3)))
        fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode='lines',name='Random baseline',line=dict(color='#BDC8D5',dash='dash')))
        fig.update_layout(title='ROC curve',xaxis_title='False-positive rate',yaxis_title='True-positive rate',height=430)
        st.plotly_chart(fig,use_container_width=True)
    st.warning('**Model limitation:** This synthetic proof-of-concept is not validated against real reservations or future commercial behaviour. The default threshold misses some cancellations. Review false negatives and calibrate the model on real, consented data before a pilot.')

else:
    st.subheader('Simplified Model Card & Responsible AI')
    st.markdown(f"""**Model:** {metrics['model']} trained with a scikit-learn preprocessing pipeline.  
**Purpose:** Educational prioritization of possible booking cancellations.  
**Source:** 100% generated synthetic, fictional hotel reservations; **not** a dataset of Pahang residents or hotel guests.  
**Training split:** {metrics['train_n']:,} records (Jan 2024–Jun 2025).  
**Validation split:** {metrics['validation_n']:,} records (Jul–Dec 2025).  
**Test split:** {metrics['test_n']:,} records (2026).  
**Evaluation:** ROC-AUC {metrics['test_auc']:.3f}; precision {metrics['test_precision']:.1%}; recall {metrics['test_recall']:.1%}; Brier {metrics['test_brier']:.3f}.  
**Inputs:** Hotel category, booking channel, deposit policy, lead time, nights, guest group, previous cancellations, rate and special requests.  
**Excluded fields:** Names, phone numbers, nationality and post-booking outcomes are never used.  
**Intended users:** Hotel operations analysts, reservations managers, technical ML reviewers.  
**Prohibited use:** Real-world risk denial, price discrimination, automatic booking rejection and representing demo predictions as observed industry evidence.  
**Deployment requirements:** Replace synthetic data with rights-cleared real bookings, establish input-time snapshots, test drift, audit across guest segments, recalibrate, obtain management and privacy approval, implement human-in-the-loop reviews.  
**Gross value exposure:** score × rate × nights is a hypothetical prioritization proxy, NOT documented revenue loss, because resales, deposits, refunds and operating costs are unknown.""")
    st.divider()
    st.markdown('**Data and methods references**')
    st.markdown('[António, Almeida & Nunes (2019), Hotel booking demand datasets](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/) — *a possible external dataset for future model validation; not used in this prototype*.')
    st.markdown('[Mitchell et al. (2019), Model Cards for Model Reporting](https://doi.org/10.1145/3287560.3287596)')
    st.markdown('**AI assistance disclosure:** ChatGPT was used to assist with planning, coding, slide drafting and documentation. All calculations, logic, source attributions, ethical disclosures and final submission should be reviewed by the student.')
