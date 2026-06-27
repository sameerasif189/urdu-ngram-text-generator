import random
from collections import Counter

class UnigramModel:
    """Unigram Language Model with Laplace Smoothing."""
    
    def __init__(self):
        self.word_counts = Counter()
        self.total_words = 0
        self.vocab = set()
        self.vocab_size = 0
    
    def train(self, tokenized_data):
        """Train unigram model on tokenized data."""
        for article_num, sentences in tokenized_data.items():
            for sentence in sentences:
                for token in sentence:
                    self.word_counts[token] += 1
                    self.vocab.add(token)
                    self.total_words += 1
        
        self.vocab_size = len(self.vocab)
    
    def get_probability(self, word):
        """Get probability with Laplace smoothing."""
        return (self.word_counts[word] + 1) / (self.total_words + self.vocab_size)
    
    def generate_word(self):
        """Generate a random word based on unigram probabilities."""
        words = list(self.word_counts.keys())
        weights = [self.word_counts[w] for w in words]
        return random.choices(words, weights=weights, k=1)[0]


class BigramModel:
    """Bigram Language Model with Laplace Smoothing."""
    
    def __init__(self):
        self.bigram_counts = {}  # {w1: Counter()}
        self.unigram_counts = Counter()
        self.vocab = set()
        self.vocab_size = 0
        self.start_token = '<START>'
        self.end_token = '<END>'
    
    def train(self, tokenized_data):
        """Train bigram model on tokenized data."""
        for article_num, sentences in tokenized_data.items():
            for sentence in sentences:
                tokens = [self.start_token] + sentence + [self.end_token]
                
                for i in range(len(tokens) - 1):
                    w1 = tokens[i]
                    w2 = tokens[i + 1]
                    
                    if w1 not in self.bigram_counts:
                        self.bigram_counts[w1] = Counter()
                    
                    self.bigram_counts[w1][w2] += 1
                    self.unigram_counts[w1] += 1
                    self.vocab.add(w1)
                    self.vocab.add(w2)
                
                self.unigram_counts[tokens[-1]] += 1
        
        self.vocab_size = len(self.vocab)
    
    def get_probability(self, w1, w2):
        """Get probability with Laplace smoothing."""
        count_w1w2 = 0
        if w1 in self.bigram_counts:
            count_w1w2 = self.bigram_counts[w1].get(w2, 0)
        
        numerator = count_w1w2 + 1
        denominator = self.unigram_counts[w1] + self.vocab_size
        return numerator / denominator
    
    def generate_next_word(self, previous_word):
        """Generate next word given previous word."""
        if previous_word not in self.bigram_counts:
            return random.choice(list(self.vocab))
        
        next_words = list(self.bigram_counts[previous_word].keys())
        counts = [self.bigram_counts[previous_word][w] for w in next_words]
        return random.choices(next_words, weights=counts, k=1)[0]


class TrigramModel:
    """Trigram Language Model with Backoff."""
    
    def __init__(self, unigram_model, bigram_model):
        self.trigram_counts = {}  # {w1: {w2: Counter()}}
        self.bigram_counts = {}   # {(w1,w2): Counter()}
        self.vocab = set()
        self.vocab_size = 0
        self.start_token = '<START>'
        self.end_token = '<END>'
        self.unigram_model = unigram_model
        self.bigram_model = bigram_model
    
    def train(self, tokenized_data):
        """Train trigram model on tokenized data."""
        for article_num, sentences in tokenized_data.items():
            for sentence in sentences:
                tokens = [self.start_token, self.start_token] + sentence + [self.end_token]
                
                for i in range(len(tokens) - 2):
                    w1 = tokens[i]
                    w2 = tokens[i + 1]
                    w3 = tokens[i + 2]
                    
                    if w1 not in self.trigram_counts:
                        self.trigram_counts[w1] = {}
                    if w2 not in self.trigram_counts[w1]:
                        self.trigram_counts[w1][w2] = Counter()
                    
                    self.trigram_counts[w1][w2][w3] += 1
                    
                    if (w1, w2) not in self.bigram_counts:
                        self.bigram_counts[(w1, w2)] = Counter()
                    self.bigram_counts[(w1, w2)][w3] += 1
                    
                    self.vocab.add(w1)
                    self.vocab.add(w2)
                    self.vocab.add(w3)
        
        self.vocab_size = len(self.vocab)
    
    def get_probability(self, w1, w2, w3):
        """Get probability with Laplace smoothing."""
        count_w1w2w3 = 0
        if w1 in self.trigram_counts and w2 in self.trigram_counts[w1]:
            count_w1w2w3 = self.trigram_counts[w1][w2].get(w3, 0)
        
        count_w1w2 = 0
        if w1 in self.trigram_counts and w2 in self.trigram_counts[w1]:
            count_w1w2 = sum(self.trigram_counts[w1][w2].values())
        
        numerator = count_w1w2w3 + 1
        denominator = count_w1w2 + self.vocab_size
        return numerator / denominator
    
    def generate_next_word(self, w1, w2):
        """Generate next word with backoff: Trigram → Bigram → Unigram."""
        if w1 in self.trigram_counts and w2 in self.trigram_counts[w1]:
            next_words = list(self.trigram_counts[w1][w2].keys())
            if next_words:
                counts = [self.trigram_counts[w1][w2][w] for w in next_words]
                return random.choices(next_words, weights=counts, k=1)[0]
        
        if w2 in self.bigram_model.bigram_counts:
            next_words = list(self.bigram_model.bigram_counts[w2].keys())
            if next_words:
                counts = [self.bigram_model.bigram_counts[w2][w] for w in next_words]
                return random.choices(next_words, weights=counts, k=1)[0]
        
        return self.unigram_model.generate_word()