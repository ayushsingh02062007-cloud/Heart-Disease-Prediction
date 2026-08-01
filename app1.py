# Streamlit Web App - Expanded Clinical Dashboard Implementation
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Page Configuration
st.set_page_config(page_title='CardioCare AI - Heart Disease Prediction & Clinical Report', layout='wide')

# Load the saved model
model = joblib.load('tuned_heart_disease_model.joblib')

# Define feature names
feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

# Initialize History in Session State
if 'history' not in st.session_state:
    st.session_state['history'] = []

# App Header
st.title('💓 CardioCare AI: Advanced Clinical Decision Support System')
st.write('Enter patient metadata, biometrics, and clinical parameters to generate a comprehensive diagnostic report and personalized lifestyle guide.')

# Patient Details Section
st.subheader('📋 Patient Information')
col_p1, col_p2, col_p3 = st.columns(3)
with col_p1:
    patient_name = st.text_input('Patient Full Name', value='John Doe')
with col_p2:
    patient_id = st.text_input('Patient ID / MRN', value='MRN-2026-0802')
with col_p3:
    patient_age_meta = st.number_input('Recorded Age', min_value=1, max_value=120, value=50)

st.divider()

# Input Fields for Features
st.subheader('🩺 Clinical Parameters & Biometrics')
col1, col2 = st.columns(2)

with col1:
    age = st.number_input('Age', min_value=1, max_value=120, value=patient_age_meta)
    sex = st.selectbox('Sex', options=[0, 1], index=1, format_func=lambda x: 'Female' if x == 0 else 'Male', help='0: Female, 1: Male')
    cp = st.selectbox('Chest Pain Type (cp)', options=[0, 1, 2, 3], index=0, help='0: Typical Angina, 1: Atypical Angina, 2: Non-anginal Pain, 3: Asymptomatic')
    trestbps = st.number_input('Resting Blood Pressure (mm Hg)', min_value=80, max_value=250, value=120)
    chol = st.number_input('Serum Cholesterol (mg/dl)', min_value=100, max_value=600, value=200)
    fbs = st.selectbox('Fasting Blood Sugar > 120 mg/dl', options=[0, 1], index=0, format_func=lambda x: 'False' if x == 0 else 'True')
    restecg = st.selectbox('Resting ECG Results', options=[0, 1, 2], index=0, help='0: Normal, 1: ST-T wave abnormality, 2: Left ventricular hypertrophy')

with col2:
    thalach = st.number_input('Maximum Heart Rate Achieved', min_value=60, max_value=220, value=150)
    exang = st.selectbox('Exercise Induced Angina', options=[0, 1], index=0, format_func=lambda x: 'No' if x == 0 else 'Yes')
    oldpeak = st.number_input('Oldpeak (ST depression induced by exercise)', min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    slope = st.selectbox('Slope of Peak Exercise ST Segment', options=[0, 1, 2], index=1, help='0: Upsloping, 1: Flat, 2: Downsloping')
    ca = st.selectbox('Number of Major Vessels (0-4) Colored by Fluoroscopy', options=[0, 1, 2, 3, 4], index=0)
    thal = st.selectbox('Thalassemia', options=[0, 1, 2, 3], index=2, help='0: Null, 1: Fixed defect, 2: Normal, 3: Reversible defect')

st.divider()

if st.button('Run Comprehensive Prediction & Analysis', type='primary'):
    features = [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]
    input_df = pd.DataFrame([features], columns=feature_names)

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]
    risk_prob_disease = probability[1]

    # Risk Category Calculation
    if risk_prob_disease < 0.30:
        risk_category = 'Low Risk'
    elif risk_prob_disease < 0.70:
        risk_category = 'Moderate Risk'
    else:
        risk_category = 'High Risk'

    # Save to Session History
    history_record = {
        'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'Patient ID': patient_id,
        'Name': patient_name,
        'Age': age,
        'Risk Category': risk_category,
        'Probability': f'{risk_prob_disease:.2f}'
    }
    st.session_state['history'].append(history_record)

    # Results Dashboard Layout
    st.header('📊 Diagnostic & Risk Evaluation Results')
    
    res_col1, res_col2 = st.columns(2)
    
    with res_col1:
        if prediction == 1:
            st.error('**Diagnostic Prediction**: Heart Disease Detected')
        else:
            st.success('**Diagnostic Prediction**: No Heart Disease Detected')
            
        st.metric(label='Calculated Disease Risk Probability', value=f'{risk_prob_disease * 100:.1f}%')
        
        if risk_category == 'Low Risk':
            st.success(f'**Risk Category**: {risk_category}')
        elif risk_category == 'Moderate Risk':
            st.warning(f'**Risk Category**: {risk_category}')
        else:
            st.error(f'**Risk Category**: {risk_category}')

    with res_col2:
        st.subheader('Risk Probability Meter Gauge')
        st.progress(float(risk_prob_disease))
        st.caption('0% (Minimal Risk) -------- 100% (Critical Risk)')

    st.divider()

    # Recommendations Sections
    rec_col1, rec_col2 = st.columns(2)
    with rec_col1:
        st.subheader('💡 Personalized Precautions')
        if risk_category == 'High Risk':
            st.markdown("""
            * **Immediate Cardiology Consultation**: Schedule an appointment with a specialist urgently.
            * **Monitor Blood Pressure**: Keep a daily log of resting BP and heart rate.
            * **Avoid Strenuous Exertion**: Refrain from heavy lifting or high-intensity training until cleared.
            * **Symptom Awareness**: Seek immediate emergency care if experiencing chest tightness or shortness of breath.
            """)
        elif risk_category == 'Moderate Risk':
            st.markdown("""
            * **Routine Medical Follow-up**: Discuss results with your primary care provider.
            * **Blood Pressure Tracking**: Check levels weekly.
            * **Stress Management**: Incorporate mindfulness or relaxation practices.
            * **Monitor Cholesterol**: Regular lipid panel evaluations.
            """)
        else:
            st.markdown("""
            * **Maintain Healthy Lifestyle**: Keep up current positive habits.
            * **Annual Check-ups**: Routine wellness exams to monitor baseline health.
            * **Stay Hydrated**: Ensure adequate water intake daily.
            """)

        st.subheader('🥗 Diet Recommendations')
        st.markdown("""
        * **Heart-Healthy Fats**: Emphasize olive oil, avocados, and raw nuts.
        * **High Fiber Intake**: Increase consumption of oats, whole grains, beans, and fresh vegetables.
        * **Sodium Restriction**: Limit sodium intake to under 2,000 mg daily to manage blood pressure.
        * **Sugar & Refined Carb Reduction**: Avoid sugary drinks and processed pastries.
        """)

    with rec_col2:
        st.subheader('🏋️ Exercise Recommendations')
        if risk_category == 'High Risk':
            st.markdown("""
            * **Supervised Rehab Only**: Participate solely in medically supervised cardiac rehabilitation programs.
            * **Light Walking**: Gentle, flat-surface walks under 15 minutes only if approved by a physician.
            """)
        else:
            st.markdown("""
            * **Aerobic Activity**: 150 minutes of moderate-intensity aerobic exercise (e.g., brisk walking, cycling) per week.
            * **Strength Training**: 2 sessions per week of light resistance training, avoiding Valsalva maneuvers.
            * **Consistency**: Prioritize regular, steady movement over sporadic intense sessions.
            """)

        st.subheader('🔬 Suggested Medical Tests')
        st.markdown("""
        * **Full Lipid Panel**: Total cholesterol, LDL, HDL, and triglycerides.
        * **12-Lead Electrocardiogram (ECG/EKG)**: Assess electrical activity and rhythm.
        * **Echocardiogram**: Evaluate left ventricular function and valve integrity.
        * **Exercise Stress Test**: Assess functional capacity under professional monitoring (if safe).
        """)

    st.divider()

    # Visualizations: Feature Importance & Patient vs Healthy Benchmark
    st.subheader('📈 Clinical Model Insights & Comparative Benchmarks')
    
    viz_col1, viz_col2 = st.columns(2)
    
    with viz_col1:
        st.markdown('**Feature Importance Graph**')
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feat_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values(by='Importance', ascending=True)
            
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.barh(feat_importance_df['Feature'], feat_importance_df['Importance'], color='teal')
            ax.set_title('Global Feature Importances')
            st.pyplot(fig)
        else:
            st.info('Feature importance graph not available for this model estimator type.')

    with viz_col2:
        st.markdown('**Patient vs. Healthy Population Baseline Comparison**')
        comparison_df = pd.DataFrame({
            'Metric': ['Resting BP', 'Cholesterol', 'Max Heart Rate', 'Oldpeak'],
            'Patient Value': [trestbps, chol, thalach, oldpeak],
            'Healthy Benchmark': [120, 200, 160, 0.5]
        })
        comp_melted = comparison_df.melt(id_vars='Metric', value_vars=['Patient Value', 'Healthy Benchmark'], var_name='Group', value_name='Value')
        
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.barplot(x='Metric', y='Value', hue='Group', data=comp_melted, palette='muted', ax=ax2)
        ax2.set_title('Patient Biometrics vs Standard Targets')
        plt.xticks(rotation=15)
        st.pyplot(fig2)

    st.divider()

    # Report Download Options & Print Controls
    st.subheader('📥 Report Generation & Export Tools')
    
    rep_col1, rep_col2 = st.columns(2)
    with rep_col1:
        report_text = f"""
        CARDIOCARE CLINICAL DIAGNOSTIC REPORT
        --------------------------------------
        Patient Name: {patient_name}
        Patient ID: {patient_id}
        Date & Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        
        PREDICTION RESULTS:
        - Prediction: {'Heart Disease Detected' if prediction == 1 else 'No Heart Disease Detected'}
        - Risk Probability: {risk_prob_disease * 100:.1f}%
        - Risk Category: {risk_category}
        
        CLINICAL PARAMETERS:
        - Age: {age} | Sex: {'Male' if sex==1 else 'Female'}
        - Chest Pain Type: {cp} | Resting BP: {trestbps} mm Hg | Cholesterol: {chol} mg/dl
        - Max Heart Rate: {thalach} | Exercise Angina: {exang} | Oldpeak: {oldpeak}
        """
        st.download_button(
            label='Download Full Text/PDF Medical Report',
            data=report_text,
            file_name=f'CardioCare_Report_{patient_id}.txt',
            mime='text/plain'
        )
    with rep_col2:
        st.button('🖨️ Print-Friendly Report View', on_click=lambda: st.info('Tip: Use your browser print shortcut (Ctrl+P / Cmd+P) to print this layout cleanly.'))

# Prediction History Section
if len(st.session_state['history']) > 0:
    st.divider()
    st.subheader('📜 Session Prediction History Log')
    history_df = pd.DataFrame(st.session_state['history'])
    st.dataframe(history_df, use_container_width=True)
    
    csv_data = history_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label='Download Prediction History (CSV)',
        data=csv_data,
        file_name='prediction_history_log.csv',
        mime='text/csv'
    )

# Clinical Disclaimer Footer
st.divider()
st.markdown("""
> ⚠️ **Clinical Disclaimer**: This application is built for decision-support and educational purposes utilizing machine learning algorithms. The predictions generated do not constitute a formal medical diagnosis, professional health advice, treatment plan, or formal clinical evaluation. Always consult a certified cardiologist or licensed healthcare provider for any health concerns or medical conditions.
""")