# Naive Bayes Spam Classifier 📧🚫

A custom Machine Learning pipeline built from scratch to classify emails as "Spam" or "Ham". Instead of relying on out-of-the-box ML models, this project implements the core probabilistic math (Bayes' Theorem & Laplace Smoothing) using raw Python and NumPy arrays. 

### ⚙️ Key Features
* **NLP Preprocessing:** Parses HTML emails, removes stop words, and converts raw text into Document-Term Matrices using `CountVectorizer`.
* **Custom Algorithm:** Implements Multinomial Naive Bayes entirely from scratch using vectorized NumPy matrix operations for high performance.
* **Hyperparameter Tuning:** Includes modular experiments testing the effects of dynamic vocabulary sizing (Zipf's Law), stop word removal, and variable generalized Laplace smoothing ($\lambda$).

### 🛠️ Tech Stack
* **Language:** Python
* **Libraries:** NumPy, Scikit-Learn (for Vectorization only), Matplotlib, Pandas, BeautifulSoup (HTML parsing)

### 📊 Results
The final optimized model processes a corpus of over 37,000 emails, achieving **95.5% Accuracy** and **98.09% Precision**, minimizing false positives in the spam folder.
