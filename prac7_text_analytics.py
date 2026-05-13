import math
from collections import Counter

text = """Data Science is an interdisciplinary field that uses scientific methods,
processes, algorithms and systems to extract knowledge and insights from data."""

# tokenization
tokens = text.lower().replace(",", "").replace(".", "").split()
print("Tokens:", tokens)

# stop word removal
stop_words = ['is', 'an', 'that', 'uses', 'and', 'to', 'from', 'the']
filtered = [w for w in tokens if w not in stop_words]
print("Filtered:", filtered)

# POS tagging
pos_tags = []
for word in filtered:
    if word.endswith("ing"):
        pos_tags.append((word, "VBG"))
    elif word.endswith("ed"):
        pos_tags.append((word, "VBD"))
    else:
        pos_tags.append((word, "NN"))
print("POS Tags:", pos_tags)

# stemming
def stem(word):
    if word.endswith("ing"):
        return word[:-3]
    elif word.endswith("ed"):
        return word[:-2]
    elif word.endswith("s"):
        return word[:-1]
    return word

stemmed = [stem(w) for w in filtered]
print("Stemmed:", stemmed)

# lemmatization
lemma_dict = {
    "methods": "method", "processes": "process",
    "algorithms": "algorithm", "systems": "system", "insights": "insight"
}
lemmatized = [lemma_dict.get(w, w) for w in filtered]
print("Lemmatized:", lemmatized)

# TF
docs = [
    "data science is fun",
    "data science is powerful",
    "data analysis is important"
]

for doc in docs:
    words = doc.split()
    tf = Counter(words)
    print("TF for:", doc, tf)

# IDF
all_words = set(w for doc in docs for w in doc.split())
N = len(docs)
idf = {}
for word in all_words:
    count = sum(1 for doc in docs if word in doc)
    idf[word] = math.log(N / count)
print("IDF:", idf)

# TF-IDF
for doc in docs:
    words = doc.split()
    tf = Counter(words)
    tfidf = {word: tf[word] * idf[word] for word in words}
    print("TF-IDF for:", doc, tfidf)
