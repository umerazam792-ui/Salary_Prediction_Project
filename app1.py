import streamlit  as st
import tensorflow as tf
from tensorflow.keras.models import load_model
import pickle 
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import  pickle 

## Load the trained model, scaler , onehot, label encoder

model = load_model('model.h5') # Trained Model

with open('One_Hot_Enc.pkl','rb') as file: # Feature engineered Column Geography
    onehot_encoder_geo=pickle.load(file)

with open('Label_encoder.pkl','rb') as file:
    label_encoder_gender=pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler = pickle.load(file)

#streamlit app

# Inject custom CSS for pink theme and styling

st.markdown("""
<style>
    .stApp {
        background-color: #D8BFD8;
    }
    .stSidebar {
        background-color:  #734F96;
    }
    h1, h2, h3 {
        color: #FFFFFF;
    }
    .stButton > button {
        background-color: #734F96;
        color: #FFFFFF;
    }
  
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
@keyframes fadeIn {
    0% {opacity: 0;}
    100% {opacity: 1;}
}

.animated-title {
    font-size: 50px;
    font-weight: bold;
    color: #734F96; /* Dark lavender */
    text-align: center;
    animation: fadeIn 2s ease-in-out;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="animated-title"> Estimated Salary💲💲 </div>', unsafe_allow_html=True)

st.markdown("""
<style>
.stApp {
    background-image: url("c:\Users\hp\Downloads\vecteezy_salary-vector-icon-sign-icon-vector-illustration-for-personal-and-commercial-use-clean-look-trendy-icon_289098 (1).zip");
    background-size: cover;
}
</style>
""", unsafe_allow_html=True)






user=st.text_input("Enter your name")
geography = st.sidebar.selectbox('🌍 Geography',onehot_encoder_geo.categories_[0])

gender = st.sidebar.selectbox('👤 Gender',label_encoder_gender.classes_)

age = st.sidebar.slider("🎂 Age",18,100)

balance = st.sidebar.number_input("💰 Balance")
credit_score = st.sidebar.number_input('⭐ Credit Score')
tenure = st.sidebar.slider('⏳ Tenure',0,10)
exited = st.sidebar.slider('🚪 Exited',0,1)
num_of_products = st.sidebar.slider("📦 Number of Products",1,4)
has_cr_card = st.sidebar.selectbox('💳 Has Credit Card',[0,1])
is_active_member = st.sidebar.selectbox('🔥 Is Active Member',[0,1])


input_data= pd.DataFrame({
    'CreditScore' : [credit_score],
    'Gender': [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance' : [balance],
    'NumOfProducts' : [num_of_products],
    'HasCrCard' : [has_cr_card],
    'IsActiveMember': [is_active_member],
    'Exited' :[exited]

})


geo_encoder = onehot_encoder_geo.transform([[geography]]).toarray()
geo_encoded_df = pd.DataFrame(geo_encoder,columns=onehot_encoder_geo.get_feature_names_out(['Geography']))

input_data = pd.concat([input_data.reset_index(drop=True),geo_encoded_df],axis=1)

# scale the input data
input_data_scaled = scaler.transform(input_data)

prediction = model.predict(input_data_scaled)
prediction_prob = prediction[0][0]


user=user.capitalize()

if user:
    st.balloons()
    st.success(f"{user}'s Salary Will Be {prediction_prob:.2f}")






