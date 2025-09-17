import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

# Load the pre-trained models and data
try:
    regression_model = joblib.load('regression_model.pkl')
    regression_encoder_dict = joblib.load('regression_encoder.pkl')
    classification_model = joblib.load('classification_model.pkl')
    classification_encoder_dict = joblib.load('classification_encoder.pkl')
    classification_target_encoder = joblib.load('classification_target_encoder.pkl')
    df_merged = joblib.load('merged_data.pkl')
    
    # Collaborative filtering setup
    user_item_matrix = df_merged.pivot_table(index='UserId', columns='AttractionId', values='Rating').fillna(0)
    user_item_matrix_sparse = csr_matrix(user_item_matrix.values)
    model_knn = NearestNeighbors(metric='cosine', algorithm='brute')
    model_knn.fit(user_item_matrix_sparse)

except FileNotFoundError:
    st.error("Model files not found. Please run the pre-computation steps first.")
    st.stop()

st.title("Tourism Experience Analytics ✈️")
st.write("A system for classifying user behavior, predicting ratings, and providing personalized recommendations.")

# --- Tabbed Layout for different sections ---
tab1, tab2, tab3 = st.tabs(["Visit Mode Prediction", "Rating Prediction", "Recommendations"])

with tab1:
    st.header("Predict User Visit Mode")
    st.write("Enter user details to predict their most likely mode of travel.")

    # Get unique values for dropdowns
    user_continents = df_merged['UserContinentName'].unique()
    user_countries = df_merged['UserCountryName'].unique()
    attraction_types = df_merged['AttractionType'].unique()

    # User inputs
    continent = st.selectbox("Select User's Continent:", user_continents, key="tab1_continent")
    country = st.selectbox("Select User's Country:", user_countries, key="tab1_country")
    attraction_type = st.selectbox("Select Attraction Type:", attraction_types, key="tab1_attraction_type")

    # Prediction button
    if st.button("Predict Visit Mode", key="tab1_predict"):
        # Create input DataFrame
        input_data = pd.DataFrame([[continent, country, attraction_type]],
                                  columns=['UserContinentName', 'UserCountryName', 'AttractionType'])
        
        # Encode inputs
        for col in input_data.columns:
            try:
                # Access the correct encoder from the dictionary
                encoder = classification_encoder_dict[col]
                input_data[col] = encoder.transform(input_data[col].astype(str))
            except ValueError as e:
                st.error(f"Error encoding feature '{col}': {e}. Please ensure the selected value exists in the training data.")
                st.stop()
            
        # Make prediction
        prediction = classification_model.predict(input_data)
        predicted_mode = classification_target_encoder.inverse_transform(prediction)

        st.success(f"The user is most likely to travel for: **{predicted_mode[0]}**")


with tab2:
    st.header("Predict Attraction Rating")
    st.write("Predict the rating a user might give to an attraction.")

    # User inputs
    visit_year = st.number_input("Enter Visit Year:", min_value=2015, max_value=2024, value=2023, key="tab2_year")
    visit_month = st.slider("Select Visit Month:", 1, 12, 6, key="tab2_month")
    visit_mode = st.selectbox("Select Visit Mode:", df_merged['VisitMode_y'].unique(), key="tab2_visit_mode")
    attraction_type = st.selectbox("Select Attraction Type:", df_merged['AttractionType'].unique(), key="tab2_attraction_type")
    user_country = st.selectbox("Select User's Country:", df_merged['UserCountryName'].unique(), key="tab2_country")
    user_region = st.selectbox("Select User's Region:", df_merged['UserRegionName'].unique(), key="tab2_region")

    if st.button("Predict Rating", key="tab2_predict"):
        # Create input DataFrame
        input_data = pd.DataFrame([[visit_year, visit_month, visit_mode, attraction_type, user_country, user_region]],
                                  columns=['VisitYear', 'VisitMonth', 'VisitMode_y', 'AttractionType', 'UserCountryName', 'UserRegionName'])
        
        # Encode categorical inputs
        for col in ['VisitMode_y', 'AttractionType', 'UserCountryName', 'UserRegionName']:
            encoder = regression_encoder_dict[col]
            input_data[col] = encoder.transform(input_data[col].astype(str))
            
        # Make prediction
        predicted_rating = regression_model.predict(input_data)
        st.success(f"The predicted rating is: **{predicted_rating[0]:.2f}**")

with tab3:
    st.header("Personalized Attraction Recommendations")
    st.write("Get recommendations based on your profile.")

    # User ID input
    user_id_input = st.number_input("Enter your User ID:", min_value=1, value=7567, key="tab3_userid")
    
    def recommend_for_user(user_id, num_recommendations=5):
        try:
            if user_id not in user_item_matrix.index:
                return "User not found. Please try a different User ID."
            user_index = user_item_matrix.index.get_loc(user_id)
            distances, indices = model_knn.kneighbors(user_item_matrix_sparse[user_index], n_neighbors=10)
            similar_users = user_item_matrix.index[indices.flatten()].tolist()
            similar_users_ratings = user_item_matrix.loc[similar_users]
            attractions_rated_by_user = user_item_matrix.loc[user_id][user_item_matrix.loc[user_id] > 0].index.tolist()
            recommendations = similar_users_ratings.mean(axis=0).sort_values(ascending=False)
            final_recommendations = recommendations.drop(attractions_rated_by_user, errors='ignore').head(num_recommendations)
            recommended_attraction_ids = final_recommendations.index.tolist()
            recommended_names = df_merged[df_merged['AttractionId'].isin(recommended_attraction_ids)]['Attraction'].unique().tolist()
            return recommended_names
        except KeyError:
            return "User not found. Please try a different User ID."

    if st.button("Get Recommendations", key="tab3_recommend"):
        recommendations = recommend_for_user(user_id_input)
        if isinstance(recommendations, str):
            st.warning(recommendations)
        else:
            st.success("Recommended Attractions:")
            for i, rec in enumerate(recommendations):
                st.write(f"{i+1}. {rec}")