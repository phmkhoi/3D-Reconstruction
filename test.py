from meshio import read
import matplotlib.pyplot as plt

def plot_ply_matplotlib(file_path):
    # Load points using meshio
    mesh = read(file_path)
    points = mesh.points

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Scatter plot
    # s is size of points, c is color
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=1, c=points[:, 2], cmap='viridis')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.title("Sparse Vehicle Points")
    plt.show()
    
plot_ply_matplotlib("vehicle_reconstruction.ply")