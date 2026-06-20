# generate_data.py
import numpy as np
import os

def save_dataset(X, y, task_name):
    os.makedirs("datasets", exist_ok=True)
    np.savez(f"datasets/{task_name}.npz", X=X, y=y)

def generate_matrix_with_n_points(n=2):
    mat = np.zeros((25, 25), dtype=np.uint8)
    coords = set()
    while len(coords) < n:
        coords.add((np.random.randint(25), np.random.randint(25)))
    for x, y in coords:
        mat[x, y] = 1
    return mat, list(coords)

def generate_data_task_A(num_samples):
    X, y = [], []
    for _ in range(num_samples):
        mat, coords = generate_matrix_with_n_points(2)
        p1, p2 = coords
        dist = np.linalg.norm(np.array(p1) - np.array(p2))
        X.append(mat)
        y.append(dist)
    save_dataset(np.array(X), np.array(y).reshape(-1, 1), "TaskA")

def generate_data_task_B(num_samples):
    X, y = [], []
    for _ in range(num_samples):
        n = np.random.randint(3, 11)
        mat, coords = generate_matrix_with_n_points(n)
        dists = [np.linalg.norm(np.array(p1)-np.array(p2)) for i, p1 in enumerate(coords) for p2 in coords[i+1:]]
        X.append(mat)
        y.append(min(dists))
    save_dataset(np.array(X), np.array(y).reshape(-1, 1), "TaskB")

def generate_data_task_C(num_samples):
    X, y = [], []
    for _ in range(num_samples):
        n = np.random.randint(3, 11)
        mat, coords = generate_matrix_with_n_points(n)
        dists = [np.linalg.norm(np.array(p1)-np.array(p2)) for i, p1 in enumerate(coords) for p2 in coords[i+1:]]
        X.append(mat)
        y.append(max(dists))
    save_dataset(np.array(X), np.array(y).reshape(-1, 1), "TaskC")

def generate_data_task_D(num_samples):
    X, y = [], []
    for _ in range(num_samples):
        n = np.random.randint(1, 11)
        mat, _ = generate_matrix_with_n_points(n)
        X.append(mat)
        y.append(n)
    save_dataset(np.array(X), np.array(y).reshape(-1, 1), "TaskD")

def generate_data_task_E(num_samples):
    X, y = [], []
    for _ in range(num_samples):
        mat = np.zeros((25, 25), dtype=np.uint8)
        n = np.random.randint(1, 11)
        for _ in range(n):
            size = np.random.randint(2, 6)
            x = np.random.randint(0, 25-size)
            y_coord = np.random.randint(0, 25-size)
            mat[x:x+size, y_coord:y_coord+size] = 1
        X.append(mat)
        y.append(n)
    save_dataset(np.array(X), np.array(y).reshape(-1, 1), "TaskE")

if __name__ == "__main__":
    generate_data_task_A(1000)
    generate_data_task_B(1000)
    generate_data_task_C(1000)
    generate_data_task_D(1000)
    generate_data_task_E(1000)
