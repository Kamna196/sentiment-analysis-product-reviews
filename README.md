# Sentiment Analysis on Product Reviews

Binary (positive/negative) sentence classification on product reviews using
TF-IDF features with Naive Bayes and Logistic Regression.
Follow-up mini-project after the Central University of Haryana summer training
"Applied Deep Learning: From Theory to Real World".

**Dataset:** Fine-grained Sentiment Dataset, Täckström & McDonald (ECIR 2011) —
294 reviews (books, DVDs, electronics, music, video games). Only positive/negative
sentences were used (2,243 sentences).

**Method:** 80/20 train-test split by review, TF-IDF, Multinomial Naive Bayes and
Logistic Regression, compared with a majority-class baseline.

**Results (test set):** Logistic Regression + TF-IDF — accuracy 70.0%, F1 0.547
(baseline accuracy 59.9%).

## Run
```
pip install -r requirements.txt
python sentiment_analysis.py
```

## Results
![Confusion matrix](images/fig_confusion_matrix.png)
![Model comparison](images/fig_model_comparison.png)
