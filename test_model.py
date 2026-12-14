
import pickle
from sklearn.datasets import load_iris

# Load saved model
with open('iris_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Load dataset information
iris = load_iris()

# Test prediction
sample = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(sample)

print("Predicted species:", iris.target_names[prediction[0]])
