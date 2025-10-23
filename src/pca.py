import numpy as np

def compute_pca(X, k):
    mean_face = np.mean(X, axis=1, keepdims=True)
    X_centered = X - mean_face
    cov_matrix = np.dot(X_centered.T, X_centered)
    eig_vals, eig_vecs = np.linalg.eigh(cov_matrix)
    idx = np.argsort(eig_vals)[::-1]
    eig_vecs = eig_vecs[:, idx]
    eigenfaces = np.dot(X_centered, eig_vecs)
    eigenfaces = eigenfaces[:, :k]
    projected = np.dot(eigenfaces.T, X_centered)
    return mean_face, eigenfaces, projected
