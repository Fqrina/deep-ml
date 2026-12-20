# --- cell 1 ---
import numpy as np

class NeuralNetwork:
    '''
    Build a neural network from scratch using only NumPy.
    Required architecture: 784 → 128 (ReLU) → 10 (Softmax)
    '''
    def __init__(self, input_size=784, hidden_size=128, output_size=10, lr=0.01):
        '''
        Initialize network parameters.
        Use small random initialization (e.g., Xavier/He initialization).
        '''
        self.lr = lr
        self.w1 = np.random.randn(input_size, hidden_size) * np.sqrt(2 / input_size)
        self.w2 = np.random.randn(hidden_size, output_size) * np.sqrt(2/hidden_size)
        self.b1 = np.zeros((1, hidden_size))
        self.b2 = np.zeros((1, output_size))
        
    @staticmethod
    def relu(z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, z)

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
    
    @staticmethod
    def cross_entropy_loss(probs: np.ndarray, y: np.ndarray) -> float:
        n = y.shape[0]
        clipped = np.clip(probs[np.arange(n), y], 1e-12, 1.0)
        return float(-np.mean(np.log(clipped)))
    
    def forward(self, X):
        '''
        Forward pass through the network.
        
        Args:
            X: Input batch, shape (N, 784)
        
        Returns:
            probs: Class probabilities, shape (N, 10)
        
        Must cache intermediate values for backward pass!
        '''
        self.p1 = X @ self.w1 + self.b1
        self.h1 = self.relu(self.p1)
        self.p2 = self.h1 @ self.w2 + self.b2
        self.probs = self.softmax(self.p2)
        self.cache = {"X": X, "z1": self.p1, "a1": self.h1, "probs": self.probs}
        return self.probs
    
    def backward(self, X, y, probs):
        '''
        Backward pass - compute gradients for all parameters.
        
        Args:
            X: Input batch, shape (N, 784)
            y: True labels, shape (N,)
            probs: Predicted probabilities from forward pass, shape (N, 10)
        
        Returns:
            loss: Scalar cross-entropy loss
        
        Must update self.W1, self.b1, self.W2, self.b2 using computed gradients!
        '''
        X = self.cache["X"]
        z1 = self.cache["z1"]
        a1 = self.cache["a1"]
        probs = self.cache["probs"]
        n = y.shape[0]
        
        dz2 = probs.copy()
        dz2[np.arange(n), y] -= 1.0
        dz2 /= n
        
        dw2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)
        
        da1 = dz2 @ self.w2.T
        dz1 = da1 * (z1 > 0.0)
        
        dw1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)
        
        self.w1 -= self.lr*dw1
        self.w2 -= self.lr*dw2
        self.b1 -= self.lr*db1
        self.b2 -= self.lr*db2
        
        loss = self.cross_entropy_loss(probs, y)
        return loss
        
    
    def train_step(self, X, y):
        '''
        Complete training step: forward + backward + update.
        
        Args:
            X: Input batch, shape (N, 784)
            y: True labels, shape (N,)
        
        Returns:
            loss: Scalar loss value
        '''
        probs = self.forward(X)
        loss = self.backward(X, y, probs)
        return loss
    
    def predict(self, X):
        '''
        Predict class labels.
        
        Args:
            X: Input batch, shape (N, 784)
        
        Returns:
            predictions: Predicted class labels, shape (N,)
        '''
        probs = self.forward(X)
        return np.argmax(probs, axis=1)