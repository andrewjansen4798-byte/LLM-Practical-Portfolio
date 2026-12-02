# Lab 01 – Sentiment Analysis Using Traditional Machine Learning

**Module:** PUSL3205 – Large Language Models and Generative AI

## 1. Objective

The objective of this practical is to practise basic Natural Language Processing (NLP) techniques, including text preprocessing, text representation using Bag of Words (BoW), and sentiment classification using traditional machine learning algorithms.

## 2. Practical Overview

This practical focuses on classifying text reviews as positive or negative using machine learning.

The practical uses three labelled review datasets:

- Amazon
- IMDb
- Yelp

A combined dataset containing 3,000 reviews was used for the analysis.

## 3. Tasks and Implementation

The following tasks were completed:

1. **Dataset Loading:** Loaded and combined the Amazon, IMDb, and Yelp sentiment datasets, containing 3,000 reviews in total.
2. **Text Preprocessing:** Converted text to lowercase, removed unnecessary punctuation and special characters, removed extra whitespace, and created a cleaned-text column.
3. **Text Exploration:** Examined positive and negative review examples and explored frequently occurring words.
4. **Sentiment Distribution:** Visualised the distribution of positive and negative reviews.
5. **Train-Test Split:** Divided the dataset into 80% training data and 20% testing data.
6. **Bag of Words:** Converted text reviews into numerical features using CountVectorizer.
7. **Model Training:** Trained a Logistic Regression model using the Bag of Words representation.
8. **Model Evaluation:** Evaluated the model using Accuracy, Precision, Recall, and F1-score.
9. **New Review Prediction:** Tested the trained model using new example sentences to predict their sentiment.

## 4. Results

The following results were obtained from the trained Logistic Regression model:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 82.33% |
| Precision | 81.97% |
| Recall | 83.06% |
| F1-Score | 82.51% |

**Additional implementation details:**

- Total reviews: 3,000
- Training samples: 2,400
- Testing samples: 600
- Bag of Words features: 4,685
- Machine learning algorithm: Logistic Regression

## 5. Observations

- Text preprocessing helped prepare the reviews for machine learning.
- Positive and negative reviews contained different frequently occurring words.
- Bag of Words converted text into numerical features that could be used by the machine learning model.
- The Logistic Regression model achieved an accuracy of 82.33% on the test dataset.
- The trained model was also able to predict the sentiment of new example sentences.

## 6. Learning Outcomes

Through this practical, I gained experience in:

- Understanding basic NLP techniques.
- Loading and combining labelled text datasets.
- Cleaning and preprocessing text data.
- Exploring sentiment-related text patterns.
- Converting text into numerical representations using Bag of Words.
- Training a traditional machine learning classification model.
- Evaluating model performance using classification metrics.
- Making sentiment predictions on new text inputs.

## 7. Tools and Libraries

- Python
- Jupyter Notebook
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Matplotlib
- Seaborn

## 8. Repository Contents

```text
Lab-01-Machine-Learning/
│
├── README.md
├── PUSL3205_LAB_1_Sentiment_Analysis.ipynb
│
└── Screenshots/
    ├── 01_dataset_loading.png
    ├── 02_text_preprocessing.png
    ├── 03_positive_negative_reviews.png
    ├── 04_word_frequency.png
    ├── 05_sentiment_distribution.png
    ├── 06_BOW_and_Model_Training.png
    ├── 07_Model_Evaluation.png
    └── 08_New_Review_Predictions.png
```
