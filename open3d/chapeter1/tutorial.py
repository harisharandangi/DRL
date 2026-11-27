import open3d as o3d
import numpy as np


def show_point_cloud(point_cloud, title, show_normals=False):
    """
    Display a point cloud in an Open3D visualization window.
    """
    o3d.visualization.draw_geometries(
        [point_cloud],
        window_name=title,
        width=1280,
        height=720,
        point_show_normal=show_normals
    )


def main():
    # ---------------------------------------------------------
    # 1. Download and locate Open3D's sample PLY point cloud
    # ---------------------------------------------------------
    sample_data = o3d.data.PLYPointCloud()
    point_cloud_path = sample_data.path

    print("Point-cloud file:", point_cloud_path)

    # ---------------------------------------------------------
    # 2. Load the point cloud
    # ---------------------------------------------------------
    pcd = o3d.io.read_point_cloud(point_cloud_path)

    if pcd.is_empty():
        raise RuntimeError("The point cloud could not be loaded.")

    print("\nOriginal point cloud:")
    print(pcd)

    # ---------------------------------------------------------
    # 3. Convert point positions to a NumPy array
    # ---------------------------------------------------------
    points = np.asarray(pcd.points)

    print("Point-array shape:", points.shape)
    print("First five points:")
    print(points[:5])

    # ---------------------------------------------------------
    # 4. Display the original point cloud
    # ---------------------------------------------------------
    show_point_cloud(
        point_cloud=pcd,
        title="Original Point Cloud"
    )

    # ---------------------------------------------------------
    # 5. Voxel downsampling
    # ---------------------------------------------------------
    voxel_size = 0.05

    downsampled_pcd = pcd.voxel_down_sample(
        voxel_size=voxel_size
    )

    print("\nDownsampled point cloud:")
    print(downsampled_pcd)
    print("Original points:", len(pcd.points))
    print("Downsampled points:", len(downsampled_pcd.points))

    reduction_percent = (
        1.0 - len(downsampled_pcd.points) / len(pcd.points)
    ) * 100

    print(f"Point-count reduction: {reduction_percent:.2f}%")

    show_point_cloud(
        point_cloud=downsampled_pcd,
        title="Voxel-Downsampled Point Cloud"
    )

    # ---------------------------------------------------------
    # 6. Estimate surface normals
    # ---------------------------------------------------------
    normal_radius = 0.10
    max_neighbours = 30

    downsampled_pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=normal_radius,
            max_nn=max_neighbours
        )
    )

    print("\nDoes the point cloud have normals?")
    print(downsampled_pcd.has_normals())

    # Optional normalization for numerical safety
    downsampled_pcd.normalize_normals()

    # ---------------------------------------------------------
    # 7. Display the normals
    # ---------------------------------------------------------
    show_point_cloud(
        point_cloud=downsampled_pcd,
        title="Point Cloud with Surface Normals",
        show_normals=True
    )

    # ---------------------------------------------------------
    # 8. Access normals through NumPy
    # ---------------------------------------------------------
    normals = np.asarray(downsampled_pcd.normals)

    print("\nNormal-array shape:", normals.shape)

    if len(normals) > 0:
        print("Normal of point 0:")
        print(normals[0])

        print("\nNormals of the first 10 points:")
        print(normals[:10])

    # ---------------------------------------------------------
    # 9. Inspect all available point-cloud members
    # ---------------------------------------------------------
    print("\nPoint-cloud information:")
    print("Number of points:", len(downsampled_pcd.points))
    print("Has colors:", downsampled_pcd.has_colors())
    print("Has normals:", downsampled_pcd.has_normals())

    # ---------------------------------------------------------
    # 10. Save the result
    # ---------------------------------------------------------
    output_path = "downsampled_point_cloud_with_normals.ply"

    success = o3d.io.write_point_cloud(
        output_path,
        downsampled_pcd,
        write_ascii=False
    )

    print("\nSaved successfully:", success)
    print("Output file:", output_path)


if __name__ == "__main__":
    main()