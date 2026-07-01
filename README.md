 How Tickets Are Categorized

The system uses Natural Language Processing (NLP) and Machine Learning to automatically classify IT support tickets.

1. The ticket text is cleaned by converting it to lowercase, removing punctuation, stopwords, and unnecessary characters.
2. The cleaned text is converted into numerical features using the TF-IDF (Term Frequency–Inverse Document Frequency) vectorization technique.
3. The trained Logistic Regression model analyzes these features and predicts the most appropriate ticket category, such as **Access**, **Hardware**, or **Miscellaneous**.

This automation helps reduce the manual effort required to sort incoming support requests.

How Priority Is Decided

Since the dataset did not include a priority column, a rule-based approach was used to generate priority labels for training.

* High Priority: Tickets containing critical keywords such as "server down", "urgent", "cannot login", "failed", "error", or "system down".
* Medium Priority: Tickets containing keywords such as "issue", "problem", "slow", "delay", or "request".
* Low Priority: All remaining tickets that do not match the above conditions.

A separate Machine Learning model was then trained using these generated priority labels to predict the priority level for new support tickets.

Evaluation Results and Insights

The performance of the models was evaluated using the following metrics:

* Accuracy
* Precision
* Recall
* F1-Score
* Classification Report

The category classification model demonstrated effective performance in automatically assigning tickets to the correct support category. The priority prediction model successfully identified the urgency level based on the generated labels.

 Key Insights

* NLP preprocessing significantly improved text quality before training.
* TF-IDF effectively transformed textual data into numerical features suitable for machine learning.
* Automatic ticket categorization reduces manual sorting effort.
* Priority prediction helps support teams identify urgent issues more quickly, improving response time and operational efficiency.

