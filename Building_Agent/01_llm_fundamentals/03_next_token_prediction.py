# Counting the tokens
print("Counting the tokens")
import tiktoken

encoding = tiktoken.get_encoding("o200k_harmony")  # the tokenizer gpt-oss uses

ids = encoding.encode("hi how are you?")
print(ids)
print([encoding.decode([i]) for i in ids])
print(len(ids), "tokens")

print("*" * 20)
print("\n")

# Splitting rare words and other languages
for text in ["refund", "unsubscribing", "My parcel has not arrived", "मेरा पार्सल नहीं आया"]:
    ids = encoding.encode(text)
    print(len(ids), [encoding.decode([i]) for i in ids])

# Decoding ids back to text
print("\nDecoding ids back to text:")
ids = encoding.encode("The parcel arrived but the box was crushed")
print(ids)
print(encoding.decode(ids))
print(encoding.n_vocab, "tokens in the vocabulary")

# Next-token prediction
print("\nNext-token prediction:")
# a chat model does all of it by repeating this one step. 
# The model first gives each possible next token a score, and the scores are 
# turned into probabilities that add up to 1.

# Syntax: probability of a word = exp(its score) / sum of exp(every score). This formula is called softmax.

# made-up scores for the word after "The cat sat on the"
scores = {"mat": 4.0, "floor": 3.1, "sofa": 2.6, "roof": 1.2, "moon": -1.5}

import math


def softmax(scores):
    exps = {word: math.exp(score) for word, score in scores.items()}
    total = sum(exps.values())
    return {word: e / total for word, e in exps.items()}

# Probabilities for the word after The cat sat on the
print("Probabilities for the word after 'The cat sat on the':")
probs = softmax(scores)
for word, p in probs.items():
    print(f"{word:6} {p:.3f}")
print("sum:", round(sum(probs.values()), 3))

best = max(probs, key=probs.get)
print("the likeliest next word:", best)


