import streamlit as st
import pickle
import pandas as pd
import os

# Teams list
teams = ['Sunrisers Hyderabad',
        'Mumbai Indians',
        'Royal Challengers Bangalore',
        'Kolkata Knight Riders',
        'Punjab Kings',
        'Chennai Super Kings',
        'Rajasthan Royals',
        'Delhi Capitals']

# teams logs
team_logos = {
    'Sunrisers Hyderabad': "logos/srh.png",
    'Mumbai Indians': "logos/mi.png",
    'Royal Challengers Bangalore': "logos/rcb.png",
    'Kolkata Knight Riders': "logos/kkr.png",
    'Punjab Kings': "logos/pks.png",
    'Chennai Super Kings': "logos/csk.png",
    'Rajasthan Royals': "logos/rr.png",
    'Delhi Capitals': "logos/dc.png"
}

# Cities list
cities = ['Hyderabad', 'Bangalore', 'Mumbai', 'Indore', 'Kolkata', 'Delhi',
        'Chandigarh', 'Jaipur', 'Chennai', 'Cape Town', 'Port Elizabeth',
        'Durban', 'Centurion', 'East London', 'Johannesburg', 'Kimberley',
        'Bloemfontein', 'Ahmedabad', 'Cuttack', 'Nagpur', 'Dharamsala',
        'Visakhapatnam', 'Pune', 'Raipur', 'Ranchi', 'Abu Dhabi',
        'Sharjah', 'Mohali', 'Bengaluru']

# Load trained model pipeline
pipe = pickle.load(open('pipe.pkl', 'rb'))

# Streamlit UI
cols1, cols2 = st.columns([1, 4])
with cols1:
    if os.path.exists("logos/ipl_logo.png"):
        st.image("logos/ipl_logo.png", width=80)
with cols2:
    st.title("IPL🏏 Match Win Predictor")
    st.text("by Himpadma Patel")

col1, col2 = st.columns(2)

with col1:
    batting_team = st.selectbox('Select the batting🏏 team:', sorted(teams))
with col2:
    bowling_team = st.selectbox('Select the bowling team:', sorted(teams))

selected_city = st.selectbox("Select the hosting city:", sorted(cities))

target = st.number_input('Target:')

col3, col4, col5 = st.columns(3)

with col3:
    score = st.number_input('Score:')
with col4:
    over = st.number_input('Over:')
with col5:
    wickets = st.number_input('Wickets:')

# Prediction button
if st.button("Predict the Probability👊🏻"):

    # Calculations
    runs_left = target - score
    balls_left = 126 - (over * 6)
    wickets_left = 10 - wickets
    crr = score / over if over != 0 else 0
    rrr = runs_left / balls_left if balls_left != 0 else 0

    # Corrected column names (MUST match training columns)
    input_df = pd.DataFrame({
        'batting_team': [batting_team],
        'bowling_team': [bowling_team],
        'city': [selected_city],
        'runs_left': [runs_left],
        'balls_left': [balls_left],
        'wickets_left': [wickets_left],   # ✅ FIXED HERE
        'total_runs_x': [target],
        'crr': [crr],
        'rrr': [rrr]
    })

    # Predict probabilities
    result = pipe.predict_proba(input_df)
    loss = result[0][0]
    win = result[0][1]

    # Display results
    st.header(batting_team + ": " + str(round(win * 100)) + "%")
    st.header(bowling_team + ": " + str(round(loss * 100)) + "%")
    
    # Display team logos below prediction
    colA, colB = st.columns(2)
    with colA:
        st.image(team_logos[batting_team], width=150, caption=batting_team)
    with colB:
        st.image(team_logos[bowling_team], width=150, caption=bowling_team)
        