📄 Short Sentence Sentiment Analysis Using SimpleRNN
1. Project Overview

This project predicts whether a short sentence (movie review or tweet) expresses a positive or negative sentiment.
It uses the IMDB dataset, a SimpleRNN model, and an embedding layer to process text sequences.

2. Dataset

IMDB Movie Reviews (tensorflow.keras.datasets.imdb)

Top 10,000 words considered

25,000 training samples, 25,000 testing samples

Sentences padded to 100 words

3. Model Architecture

Embedding Layer: Converts words into 64-dimensional vectors

SimpleRNN Layer: Reads sequences to capture context

Dense Layer (Sigmoid): Outputs probability of positive sentiment

4. Input & Output Example

Input: "This movie was fantastic and amazing"
Output: Positive (Probability: 0.87)

Input: "I hated the film, it was terrible"
Output: Negative (Probability: 0.12)

5. Installation & Run

Install dependencies:

pip install tensorflow numpy scikit-learn matplotlib seaborn


Run the script:

python sentiment_rnn.py


The script trains the model, evaluates performance, and predicts custom sentences.

6. Key Learnings

Embedding captures semantic meaning.

SimpleRNN works well for short sequences but struggles with long-term dependencies.

Padding ensures uniform sequence length.

Many-to-One architecture produces one sentiment label per sentence.

Evaluation: Accuracy, F1-score, and confusion matrix measure model performance.

7. Next Steps

Replace SimpleRNN with manual LSTM for long-term dependency handling.

Experiment with bidirectional RNNs.

Fine-tune hyperparameters and preprocessing for better accuracy