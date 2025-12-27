
import numpy as np
import sys
import os
sys.path.append(os.getcwd())
from scratch_nn.ann import Layer, Network, ActivationLayer, tanh, tanh_prime, mse, mse_prime

class RNNLayer(Layer):
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Xavier Initialization
        self.U = np.random.randn(hidden_size, input_size) / np.sqrt(input_size)
        self.W = np.random.randn(hidden_size, hidden_size) / np.sqrt(hidden_size)
        self.V = np.random.randn(output_size, hidden_size) / np.sqrt(hidden_size)
        
        self.b_h = np.zeros((hidden_size, 1))
        self.b_y = np.zeros((output_size, 1))
        
        # State
        self.h_prev = np.zeros((hidden_size, 1))

    def forward_propagation(self, inputs):
        # inputs shape: (time_steps, input_size, 1) or simplified (time_steps, input_size) if handled carefully
        # We assume input is a list of column vectors or a 3D array (time, input_sz, 1)
        
        self.inputs = inputs
        time_steps = len(inputs)
        
        # Save hidden states for backward pass
        self.hs = {}
        self.hs[-1] = np.copy(self.h_prev)
        
        self.ys = {}
        
        for t in range(time_steps):
            x = inputs[t].reshape(-1, 1)
            # h_t = tanh(U x_t + W h_{t-1} + b_h)
            self.hs[t] = np.tanh(np.dot(self.U, x) + np.dot(self.W, self.hs[t-1]) + self.b_h)
            # y_t = V h_t + b_y
            self.ys[t] = np.dot(self.V, self.hs[t]) + self.b_y
            
        return self.ys

    def backward_propagation(self, output_errors, learning_rate):
        # output_errors: dictionary or list of errors for each time step y_t
        # BPTT
        
        dU, dW, dV = np.zeros_like(self.U), np.zeros_like(self.W), np.zeros_like(self.V)
        db_h, db_y = np.zeros_like(self.b_h), np.zeros_like(self.b_y)
        
        dh_next = np.zeros_like(self.h_prev)
        
        time_steps = len(self.inputs)
        
        for t in reversed(range(time_steps)):
            dy = output_errors[t].reshape(-1, 1)
            
            # Gradient of V and b_y
            dV += np.dot(dy, self.hs[t].T)
            db_y += dy
            
            # Gradient of h
            dh = np.dot(self.V.T, dy) + dh_next
            
            # Backprop through tanh
            dtanh = (1 - self.hs[t] * self.hs[t]) * dh
            
            # Gradient of b_h
            db_h += dtanh
            
            # Gradient of U
            dU += np.dot(dtanh, self.inputs[t].reshape(-1, 1).T)
            
            # Gradient of W
            dW += np.dot(dtanh, self.hs[t-1].T)
            
            # Gradient of previous h (dh_next for t-1)
            dh_next = np.dot(self.W.T, dtanh)
            
        # Clip gradients to avoid exploding gradients
        for d in [dU, dW, dV, db_h, db_y]:
            np.clip(d, -5, 5, out=d)
            
        # Update weights
        self.U -= learning_rate * dU
        self.W -= learning_rate * dW
        self.V -= learning_rate * dV
        self.b_h -= learning_rate * db_h
        self.b_y -= learning_rate * db_y
        
        # Reset hidden state for next sequence if needed, or keep it if stateful
        # For this training loop, we reset h_prev usually at start of epoch/sample
        self.h_prev = np.zeros((self.hidden_size, 1)) 
        
        return dh_next # Error passed to previous layer if any (input error)

if __name__ == "__main__":
    # Task: Learn to sum 2 binary numbers
    # Simplified: "0" "1" -> "1", "1" "1" -> "0" (with carry ignored or simplified sequence task)
    # Better toy task: Character prediction "hihello"
    
    # Let's do simple sequence: Input: (0, 1, 2, 3), Output: (1, 2, 3, 4)
    # One-hot encoded.
    
    # 4 classes: 0, 1, 2, 3, 4
    
    data = [0, 1, 2, 3] # Input
    target = [1, 2, 3, 0] # Next char (cycle)
    
    vocab_size = 4
    
    def one_hot(idx, size):
        vec = np.zeros(size)
        vec[idx] = 1
        return vec
        
    inputs = [one_hot(x, vocab_size) for x in data]
    targets = [one_hot(y, vocab_size) for y in target]
    
    # Model
    rnn = RNNLayer(input_size=vocab_size, hidden_size=10, output_size=vocab_size)
    
    epochs = 1000
    lr = 0.1
    
    for epoch in range(epochs):
        # Forward
        preds = rnn.forward_propagation(inputs)
        
        loss = 0
        errors = {}
        
        # Calculate Loss & Errors
        for t, y_true in enumerate(targets):
            y_pred = preds[t]
            # Softmax + Cross Entropy simplified or just MSE on raw logits/tanh output?
            # Our RNN output is linear (V h_t + b_y). Let's interpret as logits.
            # Using Softmax here manually for prediction, but for training let's use MSE on probabilities 
            # if we don't have CrossEntropy implemented cleanly. 
            # Or easier: MSE on raw outputs directly trying to match One-Hot.
            
            loss += np.mean((y_true.reshape(-1, 1) - y_pred)**2)
            errors[t] = 2 * (y_pred - y_true.reshape(-1, 1)) / vocab_size
            
        if (epoch+1) % 100 == 0:
            print(f"Epoch {epoch+1}, Loss: {loss:.4f}")
            
        # Backward
        rnn.backward_propagation(errors, lr)
        
    # Test
    outputs = rnn.forward_propagation(inputs)
    print("\nPredictions:")
    for t, pred in outputs.items():
        print(f"Input: {data[t]}, Pred: {np.argmax(pred)}, True: {target[t]}")
