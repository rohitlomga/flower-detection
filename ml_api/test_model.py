
from model_loader import load_model

model = load_model()

print("\nModel test successful!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
