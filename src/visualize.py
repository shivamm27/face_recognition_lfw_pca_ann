import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend to avoid Tkinter errors
import matplotlib.pyplot as plt
import numpy as np
import os

def show_image(img, title="Image", save_path=None):
    plt.imshow(img.reshape(50, 37), cmap='gray')
    plt.title(title)
    plt.axis('off')
    if save_path:
        plt.savefig(save_path)
        print(f"💾 Saved: {save_path}")
    plt.close()

def show_eigenfaces(eigenfaces, num=10, save_path=None):
    fig, axes = plt.subplots(1, num, figsize=(15, 8))
    for i in range(num):
        axes[i].imshow(eigenfaces[:, i].reshape(50, 37), cmap='gray')
        axes[i].axis('off')
    if save_path:
        plt.savefig(save_path)
        print(f"💾 Saved: {save_path}")
    plt.close()
