import os
import re
import time

import h5py
import matplotlib.pyplot as plt
import nltk
from nltk.tokenize import sent_tokenize
from nltk import ngrams
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
from bs4 import BeautifulSoup


import torch
from torch.utils.data import Dataset, DataLoader
from torch import nn

# Transformers and related libraries
import transformers
from transformers import pipeline, AutoTokenizer, AutoModel


from pyprojroot import here
import ast
import nltk
from nltk.corpus import stopwords
import string

# Download stopwords if not already downloaded
nltk.download('stopwords')

def remove_stopwords_and_punctuation(text):
    # Tokenize the text into words
    tokens = nltk.word_tokenize(text)

    # Get English stopwords and punctuation
    stop_words = set(stopwords.words('english'))
    punctuation = set(string.punctuation)

    # Remove stopwords and punctuation
    cleaned_tokens = [word for word in tokens if word.lower() not in stop_words and word not in punctuation]

    # Join the tokens back into a string
    cleaned_text = ' '.join(cleaned_tokens)

    return cleaned_text

def split_long_sentences(sentences, max_length=500):
    new_sentences = []
    for sentence in [sentences]:
        sentence = remove_stopwords_and_punctuation(sentence)
        if len(sentence) > max_length:
            chunks = [sentence[i:i+max_length] for i in range(0, len(sentence), max_length)]

            new_sentences.extend(chunks)
        elif sentence == " " or sentence == ""  :
            continue
        else:
            new_sentences.append(sentence)
    return new_sentences

