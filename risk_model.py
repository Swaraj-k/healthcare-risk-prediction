import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Praful Analytics",page_icon="🧠",layout="wide")

st.markdown("""
<style>
.main{background:#F4F8FB;}
.header{background:linear-gradient(90deg,#0F4C81,#2A7DE1);padding:24px;border-radius:16px;color:white;}
.stButton>button{width:100%;height:52px;border-radius:10px;background:#0F4C81;color:white;font-size:18px;font-weight:bold;}
.footer{text-align:center;color:#777;padding:20px;}
</style>
""",unsafe_allow_html=True)

model=joblib.load("risk_model_new.pkl")

st.markdown("""<div class="header"><h1>🧠 PRAFUL ANALYTICS</h1><h3>Healthcare Risk Stratification System</h3><p>Machine Learning • Data Analytics • Python</p></div>""",unsafe_allow_html=True)

st.subheader("👤 Patient Information")
c1,c2,c3=st.columns(3)
with c1:
    age=st.number_input("Age",0,120,30)
with c2:
    length_of_stay=st.number_input("Length of Stay (Days)",0,365,5)
with c3:
    treatment_cost=st.number_input("Treatment Cost (₹)",0.0,10000000.0,20000.0)

if st.button("🔍 Predict Patient Risk"):
    input_data=pd.DataFrame([[age,length_of_stay,treatment_cost]],columns=["Age","LengthOfStay","TreatmentCost"])
    prediction=model.predict(input_data)[0]
    probability=float(model.predict_proba(input_data)[0][1])

    st.subheader("📊 Prediction Confidence")
    st.progress(probability)
    st.metric("Confidence",f"{probability*100:.1f}%")

    if probability>=0.75:
        st.error("🔴 HIGH RISK")
        st.warning("High predicted risk. Clinical evaluation recommended.")
    elif probability>=0.40:
        st.warning("🟡 MODERATE RISK")
        st.info("Moderate predicted risk.")
    else:
        st.success("🟢 LOW RISK")
        st.success("Low predicted risk.")

    st.subheader("📋 Patient Summary")
    a,b,c=st.columns(3)
    a.metric("Age",age)
    b.metric("Stay",f"{length_of_stay} Days")
    c.metric("Cost",f"₹{treatment_cost:,.0f}")

    st.subheader("🤖 Model")
    st.write("Logistic Regression")
    st.write("Features: Age, LengthOfStay, TreatmentCost")

st.markdown("<hr><div class='footer'><b>Developed by Praful Kumar</b><br>Python • Scikit-learn • Streamlit</div>",unsafe_allow_html=True)
