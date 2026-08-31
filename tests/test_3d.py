import numpy as np
import matplotlib.pyplot as plt
import sys
from PyQt6.QtWidgets import QApplication

app = QApplication(sys.argv)
fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")

theta = np.linspace(0, 2*np.pi, 20)
phi = np.linspace(0, np.pi, 20)
x = np.outer(np.cos(theta), np.sin(phi))
y = np.outer(np.sin(theta), np.sin(phi))
z = np.outer(np.ones_like(theta), np.cos(phi))
radius = np.ones_like(x)

color_values = radius - np.nanmin(radius)
denom = np.nanmax(color_values)
if denom > 0:
    color_values = color_values / denom

try:
    surf = ax.plot_surface(
        x, y, z, facecolors=plt.cm.viridis(color_values),
        rstride=1, cstride=1, linewidth=0, antialiased=True,
        shade=False, alpha=0.96)
    surf.set_array(color_values.ravel())
    surf.set_cmap("viridis")
    print("Success")
except Exception as e:
    import traceback
    traceback.print_exc()
