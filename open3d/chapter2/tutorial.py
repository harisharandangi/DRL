import copy

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d


def process_point_cloud(
    file_path=None,
    voxel_size=0.02,
    plane_distance=0.02,
    dbscan_eps=0.05,
    dbscan_min_points=10
):
    # ---------------------------------------------------------
    # 1. Load
    # ---------------------------------------------------------
    if file_path is None:
        data = o3d.data.DemoCropPointCloud()
        file_path = data.point_cloud_path

    pcd = o3d.io.read_point_cloud(file_path)

    if pcd.is_empty():
        raise RuntimeError(
            f"Could not load point cloud: {file_path}"
        )

    print("Original points:", len(pcd.points))

    # ---------------------------------------------------------
    # 2. Remove non-finite points
    # ---------------------------------------------------------
    pcd = pcd.remove_non_finite_points()

    # ---------------------------------------------------------
    # 3. Voxel downsampling
    # ---------------------------------------------------------
    downsampled = pcd.voxel_down_sample(
        voxel_size=voxel_size
    )

    print("Downsampled points:", len(downsampled.points))

    # ---------------------------------------------------------
    # 4. Estimate normals
    # ---------------------------------------------------------
    downsampled.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=voxel_size * 2.5,
            max_nn=30
        )
    )

    downsampled.normalize_normals()

    # ---------------------------------------------------------
    # 5. Detect largest plane
    # ---------------------------------------------------------
    plane_model, plane_indices = downsampled.segment_plane(
        distance_threshold=plane_distance,
        ransac_n=3,
        num_iterations=1000
    )

    a, b, c, d = plane_model

    print(
        f"Plane: {a:.4f}x + {b:.4f}y + "
        f"{c:.4f}z + {d:.4f} = 0"
    )

    plane_cloud = downsampled.select_by_index(
        plane_indices
    )

    objects_cloud = downsampled.select_by_index(
        plane_indices,
        invert=True
    )

    plane_cloud.paint_uniform_color(
        [0.6, 0.6, 0.6]
    )

    # ---------------------------------------------------------
    # 6. DBSCAN clustering
    # ---------------------------------------------------------
    labels = np.asarray(
        objects_cloud.cluster_dbscan(
            eps=dbscan_eps,
            min_points=dbscan_min_points,
            print_progress=True
        )
    )

    if len(labels) == 0 or labels.max() < 0:
        number_of_clusters = 0
    else:
        number_of_clusters = labels.max() + 1

    print("Detected clusters:", number_of_clusters)
    print("Noise points:", np.sum(labels == -1))

    # ---------------------------------------------------------
    # 7. Color clusters
    # ---------------------------------------------------------
    if number_of_clusters > 0:
        colors = plt.get_cmap("tab20")(
            labels / max(number_of_clusters - 1, 1)
        )[:, :3]
    else:
        colors = np.zeros((len(labels), 3))

    colors[labels < 0] = [0.0, 0.0, 0.0]

    objects_cloud.colors = o3d.utility.Vector3dVector(
        colors
    )

    # ---------------------------------------------------------
    # 8. Generate one bounding box per cluster
    # ---------------------------------------------------------
    bounding_boxes = []

    for label in range(number_of_clusters):
        indices = np.where(labels == label)[0]

        if len(indices) < 4:
            continue

        cluster = objects_cloud.select_by_index(
            indices
        )

        bbox = cluster.get_axis_aligned_bounding_box()
        bbox.color = [1.0, 0.0, 0.0]

        bounding_boxes.append(bbox)

        print(
            f"Cluster {label}: "
            f"{len(indices)} points, "
            f"center={bbox.get_center()}, "
            f"size={bbox.get_extent()}"
        )

    # ---------------------------------------------------------
    # 9. Visualize
    # ---------------------------------------------------------
    o3d.visualization.draw_geometries(
        [plane_cloud, objects_cloud, *bounding_boxes],
        window_name="Plane, Clusters and Bounding Boxes",
        width=1280,
        height=720
    )

    # ---------------------------------------------------------
    # 10. Return results
    # ---------------------------------------------------------
    return {
        "original": pcd,
        "downsampled": downsampled,
        "plane": plane_cloud,
        "objects": objects_cloud,
        "labels": labels,
        "bounding_boxes": bounding_boxes
    }


if __name__ == "__main__":
    results = process_point_cloud()