
import nltk
import re
from nltk.util import ngrams
from collections import Counter, defaultdict
from nltk.tokenize import TreebankWordTokenizer

tokenizer = TreebankWordTokenizer()

# Read dataset
with open("dataset.txt", "r", encoding="utf-8") as file:
    sentences = file.readlines()

# Tokenize sentences
def tokenize(text):
    words = tokenizer.tokenize(text.lower())
    return [
        word for word in words
        if re.fullmatch(r"[a-z]+(?:'[a-z]+)?", word)
    ]

# Build word prediction model
bigram_model = defaultdict(Counter)
trigram_model = defaultdict(Counter)

for sentence in sentences:
    words = tokenize(sentence)

    for pair in ngrams(words, 2):
        bigram_model[pair[0]][pair[1]] += 1

    for triple in ngrams(words, 3):
        trigram_model[triple[:2]][triple[2]] += 1

# Predict next word
def predict_next_word(text):
    words = tokenize(text)

    if not words:
        return "Please enter a sentence."

    if len(words) >= 2:
        context = tuple(words[-2:])
        predictions = trigram_model.get(context)

        if predictions:
            return predictions.most_common(1)[0][0]

    context = words[-1]
    predictions = bigram_model.get(context)

    if predictions:
        return predictions.most_common(1)[0][0]

    return "No prediction found. Try another sentence."

# Main program
print("===================================")
print("     NEXT WORD PREDICTION SYSTEM")
print("===================================")

print("\nEnter multiple sentences.")
print("Press Enter on an empty line to finish.\n")

while True:
    user_input = input("Enter a sentence: ")

    if user_input.strip() == "":
        break

    next_word = predict_next_word(user_input)

    if next_word.startswith("No prediction") or next_word.startswith("Please"):
        print("Result:", next_word)
    else:
        print("Predicted Next Word:", next_word)
        print("Completed Sentence:", user_input + " " + next_word)

    print("-----------------------------------")

print("Thank you!")
