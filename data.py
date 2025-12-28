import torch

# Sample conversational data
conversations = [
    ("hello", "hi there"),
    ("what's your name?", "I am a chatbot"),
    ("how are you?", "I am doing great"),
    ("what can you do?", "I can chat with you")
]

# Create a vocabulary
all_words = set()
for pair in conversations:
    for sentence in pair:
        for word in sentence.split():
            all_words.add(word)

vocab = {word: i+1 for i, word in enumerate(all_words)}
vocab['<pad>'] = 0

# Create word to index and index to word mappings
word_to_idx = vocab
idx_to_word = {i: word for word, i in vocab.items()}

# Convert sentences to tensors
def sentence_to_tensor(sentence, vocab):
    indexes = [vocab[word] for word in sentence.split()]
    return torch.tensor(indexes, dtype=torch.long).view(-1, 1)
