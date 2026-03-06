# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.datasets import imdb
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# 2. LOAD DATASET
# ==============================
vocab_size = 10000  # Top 10,000 words
max_length = 100    # Max sentence length

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=vocab_size)

# Pad sequences
X_train = pad_sequences(X_train, maxlen=max_length, padding='post')
X_test = pad_sequences(X_test, maxlen=max_length, padding='post')

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# ==============================
# 3. BUILD MODEL
# ==============================
model = Sequential()
model.add(Embedding(input_dim=vocab_size, output_dim=64, input_length=max_length))
model.add(SimpleRNN(64))
model.add(Dense(1, activation='sigmoid'))

model.summary()

# ==============================
# 4. COMPILE MODEL
# ==============================
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# ==============================
# 5. TRAIN MODEL
# ==============================
history = model.fit(X_train, y_train,
                    epochs=5,        # increase epochs for better learning
                    batch_size=64,
                    validation_split=0.2)

# ==============================
# 6. EVALUATE MODEL
# ==============================
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Test Accuracy:", accuracy)
print("Test F1 Score:", f1)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# ==============================
# 7. TEST CUSTOM SENTENCES
# ==============================
# Load IMDB word index and fix the offset
word_index = imdb.get_word_index()
word_index = {k:(v+3) for k,v in word_index.items()}
word_index["<PAD>"] = 0
word_index["<START>"] = 1
word_index["<UNK>"] = 2
word_index["<UNUSED>"] = 3

def encode_sentence(sentence):
    words = sentence.lower().replace(",", "").replace(".", "").split()
    encoded = [1]  # <START> token
    for word in words:
        index = word_index.get(word, 2)  # unknown word
        if index < vocab_size:
            encoded.append(index)
    return pad_sequences([encoded], maxlen=max_length, padding='post')

# Example custom sentences
custom_sentences = [
    "This movie was fantastic and amazing",
    "I hated the film, it was terrible",
    "An excellent movie with great acting",
    "The plot was boring and the movie was awful"
]

for sentence in custom_sentences:
    encoded = encode_sentence(sentence)
    pred_prob = model.predict(encoded)
    pred_class = "Positive" if pred_prob > 0.5 else "Negative"
    print(f"Sentence: {sentence}")
    print(f"Predicted Sentiment: {pred_class} (Probability: {pred_prob[0][0]:.2f})\n")
