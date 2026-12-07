"""Run ONCE on your own computer to create tree.gif for the waiting page.

    py -m pip install numpy pillow
    py make_gif.py

Needs christmas_tree_tk.py (the ASCII tree code) in the same folder.
Tree code by itsdragonfruitmc: https://github.com/itsdragonfruitmc/Christmas-tree
"""
import numpy as np
from PIL import Image
import christmas_tree_tk as ct

scene = ct.build_scene()
N, FRAMES = ct.NSNOW, 48
rng = np.random.default_rng(1)
x0 = rng.uniform(-3, 3, N)
y0 = rng.uniform(ct.BASE_Y, 2.4, N)
z0 = rng.uniform(-3, 3, N)
k = rng.integers(1, 3, N)          # whole number of falls per loop -> seamless loop
ph = rng.uniform(0, 6.28, N)
span = 2.4 - ct.BASE_Y

frames = []
for i in range(FRAMES):
    u = i / FRAMES                                   # 0..1 = one full loop
    y = 2.4 - ((2.4 - y0) + span * k * u) % span     # snow falls and wraps around
    x = x0 + 0.15 * np.sin(2 * np.pi * k * u + ph)
    snow = np.stack([x, y, z0], 1)
    img = ct.render(scene, snow, 99.0, 2 * np.pi * u)  # t=99 -> tree fully built
    frames.append(Image.fromarray(img).resize((400, 400)))

frames[0].save("tree.gif", save_all=True, append_images=frames[1:], duration=80, loop=0)
print("Saved tree.gif")