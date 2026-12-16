
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA

model = joblib.load('ai_writing_kmeans.pkl')

df = pd.read_csv('ai_writing_detection_dataset.csv')
df.columns = df.columns.str.strip()
df = df.drop_duplicates().reset_index(drop=True)


with st.sidebar:
    st.image("parami.jpg")
    st.text("Student Name: Zay Yan Myint")
    st.text("Student ID: PUIS20240081")
    st.text("Class Name: Intro to Machine Learning")
    st.text("Final Project")
    st.write("Class of 2028")

cluster_choice = st.selectbox(
        "Select cluster to view",
        [0, 1, 2]
    )


# Input features
col1, col2 = st.columns(2)

with col1:
    Submission_Type = st.selectbox(
        'Submission Type',
        df['Submission_Type'].dropna().unique()
    )

    Academic_Level = st.selectbox(
        'Academic Level',
        df['Academic_Level'].dropna().unique()
    )

    Primary_Language = st.selectbox(
        'Primary Language',
        df['Primary_Language'].dropna().unique()
    )

    Word_Count = st.number_input(
        'Word Count',
        min_value=int(df['Word_Count'].min()),
        max_value=int(df['Word_Count'].max()),
        value=int(df['Word_Count'].median())
    )

    Average_Sentence_Length = st.slider(
        'Average Sentence Length',
        min_value=float(df['Average_Sentence_Length'].min()),
        max_value=float(df['Average_Sentence_Length'].max()),
        value=float(df['Average_Sentence_Length'].median())
    )

    Grammar_Errors = st.number_input(
        'Grammar Errors',
        min_value=int(df['Grammar_Errors'].min()),
        max_value=int(df['Grammar_Errors'].max()),
        value=int(df['Grammar_Errors'].median())
    )

    Vocabulary_Richness = st.slider(
        'Vocabulary Richness',
        min_value=float(df['Vocabulary_Richness'].min()),
        max_value=float(df['Vocabulary_Richness'].max()),
        value=float(df['Vocabulary_Richness'].median())
    )

    Passive_Voice_Ratio = st.slider(
        'Passive Voice Ratio',
        min_value=float(df['Passive_Voice_Ratio'].min()),
        max_value=float(df['Passive_Voice_Ratio'].max()),
        value=float(df['Passive_Voice_Ratio'].median())
    )

with col2:
    Reading_Level = st.slider(
        'Reading Level',
        min_value=float(df['Reading_Level'].min()),
        max_value=float(df['Reading_Level'].max()),
        value=float(df['Reading_Level'].median())
    )

    Editing_Time = st.number_input(
        'Editing Time',
        min_value=float(df['Editing_Time'].min()),
        max_value=float(df['Editing_Time'].max()),
        value=float(df['Editing_Time'].median())
    )

    Revision_Count = st.number_input(
        'Revision Count',
        min_value=int(df['Revision_Count'].min()),
        max_value=int(df['Revision_Count'].max()),
        value=int(df['Revision_Count'].median())
    )

    Typing_Speed = st.number_input(
        'Typing Speed',
        min_value=float(df['Typing_Speed'].min()),
        max_value=float(df['Typing_Speed'].max()),
        value=float(df['Typing_Speed'].median())
    )

    Plagiarism_Score = st.slider(
        'Plagiarism Score',
        min_value=float(df['Plagiarism_Score'].min()),
        max_value=float(df['Plagiarism_Score'].max()),
        value=float(df['Plagiarism_Score'].median())
    )

    Citation_Count = st.number_input(
        'Citation Count',
        min_value=int(df['Citation_Count'].min()),
        max_value=int(df['Citation_Count'].max()),
        value=int(df['Citation_Count'].median())
    )

    Punctuation_Density = st.slider(
        'Punctuation Density',
        min_value=float(df['Punctuation_Density'].min()),
        max_value=float(df['Punctuation_Density'].max()),
        value=float(df['Punctuation_Density'].median())
    )

    Sentence_Complexity = st.slider(
        'Sentence Complexity',
        min_value=float(df['Sentence_Complexity'].min()),
        max_value=float(df['Sentence_Complexity'].max()),
        value=float(df['Sentence_Complexity'].median())
    )

if st.button("Predict Writing Pattern"):

    input_data = pd.DataFrame({
        'Submission_Type': [Submission_Type],
        'Academic_Level': [Academic_Level],
        'Primary_Language': [Primary_Language],
        'Word_Count': [Word_Count],
        'Average_Sentence_Length': [Average_Sentence_Length],
        'Grammar_Errors': [Grammar_Errors],
        'Vocabulary_Richness': [Vocabulary_Richness],
        'Passive_Voice_Ratio': [Passive_Voice_Ratio],
        'Reading_Level': [Reading_Level],
        'Editing_Time': [Editing_Time],
        'Revision_Count': [Revision_Count],
        'Typing_Speed': [Typing_Speed],
        'Plagiarism_Score': [Plagiarism_Score],
        'Citation_Count': [Citation_Count],
        'Punctuation_Density': [Punctuation_Density],
        'Sentence_Complexity': [Sentence_Complexity]
    })

    input_data = input_data[model['feature_cols']]

    numeric_data = pd.DataFrame(
        model['numeric_imputer'].transform(
            input_data[model['num_cols']]
        ),
        columns=model['num_cols']
    )
    categorical_data = pd.DataFrame(
        model['categorical_imputer'].transform(
            input_data[model['cat_cols']]
        ),
        columns=model['cat_cols']
    )

    encoded_data = pd.DataFrame(
        model['encoder'].transform(categorical_data),
        columns=model['encoded_cols']
    )

    processed_data = pd.concat(
        [numeric_data, encoded_data],
        axis=1
    )
    scaled_data = model['scaler'].transform(processed_data)

    pca_data = model['pca'].transform(scaled_data)

    result = model['kmeans'].predict(pca_data)[0]

    st.success(
        f"This submission belongs to Cluster {result}."
    )
# 6. Cluster Data Table
# --------------------------------

st.markdown("---")

st.subheader("Cluster Data Table")

# Use the training dataset and saved model for cluster labels
X = df[model['feature_cols']]
numeric_data = pd.DataFrame(
    model['numeric_imputer'].transform(X[model['num_cols']]),
    columns=model['num_cols']
)

categorical_data = pd.DataFrame(
    model['categorical_imputer'].transform(X[model['cat_cols']]),
    columns=model['cat_cols']
)

encoded_data = pd.DataFrame(
    model['encoder'].transform(categorical_data),
    columns=model['encoded_cols']
)
processed_data = pd.concat(
    [numeric_data, encoded_data],
    axis=1
)

scaled_data = model['scaler'].transform(processed_data)
pca_data = model['pca'].transform(scaled_data)

labels = model['kmeans'].predict(pca_data)

df['Cluster'] = labels

st.write(
    df[df['Cluster'] == cluster_choice]
)

if st.checkbox("Show full dataset"):
    st.write(df)

# 7. Cluster Visualization
# --------------------------------

st.subheader("Cluster Visualization")

fig, ax = plt.subplots()

for c in range(3):

    c_data = pca_data[labels == c]

    ax.scatter(
        c_data[:, 0],
        c_data[:, 1],
        label=f"Cluster {c}"
    )
    centroids = model['kmeans'].cluster_centers_

ax.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker="X",
    s=200,
    color="black",
    label="Centroids"
)

ax.set_xlabel("Principal Component 1")
ax.set_ylabel("Principal Component 2")
ax.legend()

st.pyplot(fig)
