from flask import Flask, render_template, request, jsonify
import torch
import os

from data import vocab, sentence_to_tensor, idx_to_word, word_to_idx
from chatbot import Chatbot

# --- Model & Training Setup ---
# Hyperparameters
embedding_dim = 50
hidden_dim = 100
num_layers = 1
vocab_size = len(vocab)

# Instantiate the model
model = Chatbot(vocab_size, embedding_dim, hidden_dim, num_layers)

# Load the trained model
model.load_state_dict(torch.load('chatbot_model.pth'))
model.eval()  # Set the model to evaluation mode

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/get_response', methods=['POST'])
def get_response():
    user_message = request.json['message']

    # Prepare the input
    input_tensor = sentence_to_tensor(user_message, word_to_idx).squeeze(1)
    hidden = (torch.zeros(num_layers, 1, hidden_dim),
              torch.zeros(num_layers, 1, hidden_dim))

    # Generate a response
    with torch.no_grad():
        output, hidden = model(input_tensor.unsqueeze(0), hidden)

    # Get the predicted word indices
    _, topi = output.topk(1)

    # Convert indices to words
    response_words = [idx_to_word[i.item()] for i in topi.view(-1)]
    response = ' '.join(response_words)
    
    return jsonify({'response': response})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port)
