import torch
import torch.nn as nn
import torch.optim as optim
from data import conversations, vocab, sentence_to_tensor, idx_to_word, word_to_idx

# --- Model Definition ---
class Chatbot(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers):
        super(Chatbot, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden):
        embedded = self.embedding(x)
        output, hidden = self.lstm(embedded, hidden)
        output = self.fc(output)
        return output, hidden

# --- Training Setup ---
# Hyperparameters
embedding_dim = 50
hidden_dim = 100
num_layers = 1
learning_rate = 0.01
num_epochs = 100
vocab_size = len(vocab)

# Instantiate the model, loss function, and optimizer
model = Chatbot(vocab_size, embedding_dim, hidden_dim, num_layers)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# --- Training Loop ---
def train():
    print("Starting training...")
    for epoch in range(num_epochs):
        total_loss = 0
        for input_text, target_text in conversations:
            # Prepare the data
            input_tensor = sentence_to_tensor(input_text, word_to_idx).squeeze(1)
            target_tensor = sentence_to_tensor(target_text, word_to_idx).squeeze(1)

            # Initialize hidden state
            hidden = (torch.zeros(num_layers, 1, hidden_dim),
                      torch.zeros(num_layers, 1, hidden_dim))

            # Zero the gradients
            optimizer.zero_grad()

            loss = 0
            # We are not using teacher forcing for simplicity here
            # The model will predict one word at a time
            # For this simple example, let's feed the whole sequence
            output, hidden = model(input_tensor.unsqueeze(0), hidden)

            # Trim the tensors to be the same length
            output_len = output.shape[1]
            target_len = target_tensor.shape[0]
            min_len = min(output_len, target_len)

            output = output[:, :min_len, :]
            target_tensor = target_tensor[:min_len]


            # The output will be of shape (1, seq_len, vocab_size)
            # The target needs to be of shape (1, seq_len)
            loss = criterion(output.squeeze(0), target_tensor)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch+1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss/len(conversations):.4f}')

    print("Training complete!")
    # We'll save the model later
    torch.save(model.state_dict(), 'chatbot_model.pth')

# --- Chatting Function ---
def chat():
    # Load the trained model
    model.load_state_dict(torch.load('chatbot_model.pth'))
    model.eval()  # Set the model to evaluation mode

    print("Bot: Hello! Type 'quit' to exit.")
    while True:
        user_input = input("You: ")
        if user_input.lower() == 'quit':
            break

        # Prepare the input
        input_tensor = sentence_to_tensor(user_input, word_to_idx).squeeze(1)
        hidden = (torch.zeros(num_layers, 1, hidden_dim),
                  torch.zeros(num_layers, 1, hidden_dim))

        # Generate a response
        with torch.no_grad():
            output, hidden = model(input_tensor.unsqueeze(0), hidden)

        # Get the predicted word indices
        _, topi = output.topk(1)

        # Convert indices to words
        # Use .view(-1) to flatten the tensor, making it iterable
        response_words = [idx_to_word[i.item()] for i in topi.view(-1)]
        response = ' '.join(response_words)
        print(f"Bot: {response}")


# --- Main execution ---
if __name__ == '__main__':
    #train()
    chat()