
import numpy as np
import sys
import os
sys.path.append(os.getcwd())
from scratch_nn.ann import Layer, Network, ActivationLayer, tanh, tanh_prime, mse, mse_prime

class ConvolutionLayer(Layer):
    def __init__(self, input_shape, kernel_size, depth):
        input_depth, input_height, input_width = input_shape
        self.depth = depth
        self.input_shape = input_shape
        self.input_depth = input_depth
        self.output_shape = (depth, input_height - kernel_size + 1, input_width - kernel_size + 1)
        self.kernels_shape = (depth, input_depth, kernel_size, kernel_size)
        self.kernels = np.random.randn(*self.kernels_shape)
        self.biases = np.random.randn(*self.output_shape)

    def forward_propagation(self, input_data):
        self.input = input_data
        self.output = np.copy(self.biases)
        
        # Naive implementation with loops (optimization possible with im2col but keeping it simple/readable)
        # Output depth
        for i in range(self.depth):
            # Input depth
            for j in range(self.input_depth):
                self.output[i] += self._correlate2d(self.input[j], self.kernels[i, j])
        return self.output

    def backward_propagation(self, output_error, learning_rate):
        kernels_gradient = np.zeros(self.kernels_shape)
        input_gradient = np.zeros(self.input_shape)

        for i in range(self.depth):
            for j in range(self.input_depth):
                # Gradient wrt Kernels: correlate input with output_error
                kernels_gradient[i, j] = self._correlate2d(self.input[j], output_error[i])
                # Gradient wrt Input: convolve output_error with kernels (full convolution)
                input_gradient[j] += self._convolve2d_full(output_error[i], self.kernels[i, j])

        self.kernels -= learning_rate * kernels_gradient
        self.biases -= learning_rate * output_error # Bias gradient sum over batch not needed for single sample SGD
        return input_gradient

    def _correlate2d(self, img, kernel):
        # Valid cross-correlation
        k_h, k_w = kernel.shape
        i_h, i_w = img.shape
        h = i_h - k_h + 1
        w = i_w - k_w + 1
        output = np.zeros((h, w))
        for y in range(h):
            for x in range(w):
                output[y, x] = np.sum(img[y:y+k_h, x:x+k_w] * kernel)
        return output

    def _convolve2d_full(self, img, kernel):
        # Full convolution is correlation with flipped kernel + padding
        # Flip kernel 180 degrees
        kernel_flipped = np.rot90(kernel, 2)
        
        # Pad image to simulate 'full' convolution
        k_h, k_w = kernel.shape
        i_h, i_w = img.shape
        
        # Padding size
        pad_h = k_h - 1
        pad_w = k_w - 1
        
        padded_img = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
        
        # Correlate padded image with flipped kernel
        return self._correlate2d(padded_img, kernel_flipped)

class ReshapeLayer(Layer):
    def __init__(self, input_shape, output_shape):
        self.input_shape = input_shape
        self.output_shape = output_shape

    def forward_propagation(self, input):
        return np.reshape(input, self.output_shape)

    def backward_propagation(self, output_error, learning_rate):
        return np.reshape(output_error, self.input_shape)

# Flatten Layer to bridge Conv and FC
class FlattenLayer(Layer):
    def __init__(self):
        self.input_shape = None
    
    def forward_propagation(self, input):
        self.input_shape = input.shape
        return input.flatten().reshape(1, -1)
        
    def backward_propagation(self, output_error, learning_rate):
        return output_error.reshape(self.input_shape)
        
class BinaryCrossEntropy:
    def loss(y_true, y_pred):
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    def prime(y_true, y_pred):
        return ((1 - y_true) / (1 - y_pred) - y_true / y_pred) / np.size(y_true)

# Re-using ANN's Network class but we might need Softmax for classification
class SoftmaxLayer(Layer):
    def forward_propagation(self, input):
        tmp = np.exp(input)
        self.output = tmp / np.sum(tmp)
        return self.output
    
    def backward_propagation(self, output_error, learning_rate):
        # This is strictly not correct for standalone backward of Softmax 
        # but often combined with CrossEntropy. 
        # For simplicity, if we use MSE, we can compute naive derivative.
        # Ideally, Softmax + CrossEntropy is one block.
        # Let's stick to MSE/Tanh for simplicity or reuse basic structure.
        return output_error # Placeholder if we don't fully implement Vector-Jacobian product for Softmax here or assume CrossEntropy combination

if __name__ == "__main__":
    from scratch_nn.ann import FCLayer

    # Toy Dataset: 0 = Horizontal line, 1 = Vertical line (simplistic 4x4 images)
    # Shape: (1, 4, 4) - 1 channel, 4x4
    
    # Horizontal line
    img1 = np.array([[[0, 0, 0, 0],
                      [1, 1, 1, 1],
                      [0, 0, 0, 0],
                      [0, 0, 0, 0]]])
                      
    # Vertical line
    img2 = np.array([[[0, 1, 0, 0],
                      [0, 1, 0, 0],
                      [0, 1, 0, 0],
                      [0, 1, 0, 0]]])
                      
    x_train = [img1, img2]
    y_train = [np.array([[0]]), np.array([[1]])] 

    net = Network()
    # Input 1x4x4
    net.add(ConvolutionLayer((1, 4, 4), 3, 1)) # Output: 1x2x2 (4-3+1 = 2)
    net.add(ActivationLayer(tanh, tanh_prime))
    net.add(FlattenLayer()) # Output: 1x4
    net.add(FCLayer(4, 1))
    net.add(ActivationLayer(tanh, tanh_prime)) # Tanh output between -1 and 1. 
    # For 0/1 target, Tanh is fine if we target -1/1 or just map 0/1 roughly.
    # Let's use MSE.
    
    net.use(mse, mse_prime)
    net.fit(x_train, y_train, epochs=500, learning_rate=0.1)
    
    print("\nPredictions:")
    print("Horizontal (Target 0):", net.predict([img1])[0])
    print("Vertical (Target 1):", net.predict([img2])[0])
