import random
import nltk
from collections import defaultdict, Counter
import PyPDF2
import os
import string

nltk.download('punkt', quiet=True)

# ---------- Load Dataset ----------
pdf_path = "novel.pdf"   

text = ""
if os.path.exists(pdf_path):
    print(f"Reading text from {pdf_path} ...")
    with open(pdf_path, "rb") as pdf_file:
        reader = PyPDF2.PdfReader(pdf_file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:   # some pages may return None
                text += page_text + " "
else:
    print("PDF not found! Falling back to sample.txt ...")
    with open("sample.txt", "r", encoding="utf-8") as f:
        text = f.read()

# Normalize text
text = text.lower()

# Remove punctuation
text = text.translate(str.maketrans("", "", string.punctuation))

# Tokenize
tokens = nltk.word_tokenize(text)

# ---------- N-gram Functions ----------
def build_ngram_model(tokens, n=2):
    model = defaultdict(Counter)
    for i in range(len(tokens) - n):
        context = tuple(tokens[i:i + n - 1])
        next_word = tokens[i + n - 1]
        model[context][next_word] += 1
    return model

def get_probabilities(model, context):
    counts = model.get(tuple(context), {})
    total = sum(counts.values())
    if total == 0:
        return {}
    return {word: count / total for word, count in counts.items()}

def random_baseline(vocab, k=3):
    choices = random.sample(vocab, min(k, len(vocab)))
    prob = 1 / len(choices)
    return {word: prob for word in choices}

def pretty_print(predictions, top_n=5, threshold=0.05):
    if not predictions:
        print("No prediction available.")
        return
    # Sort by probability (descending)
    sorted_preds = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
    # Filter top_n and threshold
    filtered = [(word, prob) for word, prob in sorted_preds if prob >= threshold]
    filtered = filtered[:top_n]
    for word, prob in filtered:
        print(f"{word:<15} {prob:.3f}")

# ---------- Build Models ----------
bigram_model = build_ngram_model(tokens, n=2)
trigram_model = build_ngram_model(tokens, n=3)

# Vocabulary
vocab = list(set(tokens))

user_input = input("\nEnter a word or phrase: ").lower()
user_input = user_input.translate(str.maketrans("", "", string.punctuation))
user_input = user_input.split()

if len(user_input) >= 2:
    context_trigram = user_input[-2:]
    probs = get_probabilities(trigram_model, context_trigram)
    if probs:
        print("\n[Trigram prediction]")
        pretty_print(probs)
    else:
        # Fallback to bigram
        context_bigram = [user_input[-1]]
        print("\n[Fallback Bigram prediction]")
        pretty_print(get_probabilities(bigram_model, context_bigram))
elif len(user_input) >= 2:
    context_trigram = user_input[-2:]
    print("\n[Trigram prediction]")
    pretty_print(get_probabilities(trigram_model, context_trigram))

print("\n[Random baseline]")
pretty_print(random_baseline(vocab, k=3))
