import torch
import numpy as np
import matplotlib
matplotlib.use("QtAgg")  # oder "Qt5Agg"
import matplotlib.pyplot as plt






print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Device count:", torch.cuda.device_count())
print("Numpy:", np.__version__)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

x = np.linspace(0, 10, 100)
plt.plot(x, np.sin(x))
plt.title("Setup check – everything works!")
plt.show()

print("check")

print("check")
print("check")

