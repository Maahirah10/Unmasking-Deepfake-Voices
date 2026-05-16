import tensorflow as tf
from keras.layers import TFSMLayer
from keras.models import Sequential

# Load your SavedModel using TFSMLayer
saved_model_path = "saved models"  # this folder must contain saved_model.pb
layer = TFSMLayer(saved_model_path, call_endpoint="serving_default")

# Wrap the TFSMLayer into a Sequential model
model = Sequential([layer])

# Save it as .h5
model.save("saved models/model.h5")
print("✅ Converted and saved to saved models/model.h5")
