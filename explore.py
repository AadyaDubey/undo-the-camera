import numpy as np
import matplotlib.pyplot as plt

data = np.load("data/train/tr_0000.npz")

raw = data["raw"]
target = data["target"]
edges = data["edges"]

print("RAW:", raw.shape, raw.dtype)
print("Target:", target.shape, target.dtype)
print("Edges:", edges.shape, edges.dtype)

print("Minimum RAW value:", raw.min())
print("Maximum RAW value:", raw.max())



lin = (raw.astype(np.float64) - 64) / 959
fig, ax = plt.subplots(1, 3, figsize=(12, 4))

ax[0].imshow(lin, cmap="gray", vmin=0, vmax=1)
ax[0].set_title("RAW Image")

ax[1].imshow(target.astype(float))
ax[1].set_title("Ideal RGB Image")

ax[2].imshow(edges, cmap="gray")
ax[2].set_title("True Object Boundaries")

for a in ax:
    a.axis("off")

plt.tight_layout()
plt.show()