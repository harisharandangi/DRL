"""
OPEN3D POINT-CLOUD OUTLIER REMOVAL TUTORIAL

Included operations:
1. Load a sample point cloud
2. Inspect its data
3. Voxel downsampling
4. Uniform downsampling
5. Statistical outlier removal
6. Radius outlier removal
7. Compare parameter combinations
8. Combine both filters
9. Save cleaned point clouds

Install:
    python -m pip install open3d numpy

Run:
    python open3d_outlier_removal.py
"""

import copy
from pathlib import Path

import numpy as np
import open3d as o3d


# ============================================================
# CONFIGURATION
# ============================================================

SHOW_VISUALIZATIONS = True

# Downsampling
VOXEL_SIZE = 0.02
EVERY_K_POINTS = 5

# Statistical outlier removal
STATISTICAL_NB_NEIGHBORS = 20
STATISTICAL_STD_RATIO = 2.0

# Radius outlier removal
RADIUS_NB_POINTS = 16
RADIUS_VALUE = 0.05


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_section(title):
    line = "=" * 72
    print("\n" + line)
    print(title)
    print(line)


def show_geometries(*geometries, title="Open3D"):
    """
    Display one or more Open3D geometries.
    """

    if not SHOW_VISUALIZATIONS:
        return

    valid_geometries = [
        geometry
        for geometry in geometries
        if geometry is not None
    ]

    if not valid_geometries:
        print(f"No valid geometries to display: {title}")
        return

    o3d.visualization.draw_geometries(
        valid_geometries,
        window_name=title,
        width=1280,
        height=720,
        zoom=0.3412,
        front=[0.4257, -0.2125, -0.8795],
        lookat=[2.6172, 2.0475, 1.532],
        up=[-0.0694, -0.9768, 0.2024]
    )


def inspect_point_cloud(point_cloud, name):
    """
    Print basic point-cloud information.
    """

    print(f"\n{name}")
    print("-" * len(name))

    print(point_cloud)
    print("Number of points:", len(point_cloud.points))
    print("Is empty:", point_cloud.is_empty())
    print("Has colors:", point_cloud.has_colors())
    print("Has normals:", point_cloud.has_normals())

    if point_cloud.is_empty():
        return

    minimum_bound = point_cloud.get_min_bound()
    maximum_bound = point_cloud.get_max_bound()
    dimensions = maximum_bound - minimum_bound

    print("Minimum XYZ:", minimum_bound)
    print("Maximum XYZ:", maximum_bound)
    print("Dimensions XYZ:", dimensions)


def display_inliers_and_outliers(
    original_cloud,
    inlier_indices,
    title
):
    """
    Display inliers in gray and outliers in red.

    Parameters
    ----------
    original_cloud:
        The point cloud before filtering.

    inlier_indices:
        Indices of points classified as inliers.

    title:
        Visualization-window title.

    Returns
    -------
    inlier_cloud:
        Points accepted by the filter.

    outlier_cloud:
        Points rejected by the filter.
    """

    inlier_cloud = original_cloud.select_by_index(
        inlier_indices
    )

    outlier_cloud = original_cloud.select_by_index(
        inlier_indices,
        invert=True
    )

    # Copy before painting if the original colors need to remain
    # unchanged elsewhere.
    visible_inliers = copy.deepcopy(inlier_cloud)
    visible_outliers = copy.deepcopy(outlier_cloud)

    visible_inliers.paint_uniform_color(
        [0.8, 0.8, 0.8]
    )

    visible_outliers.paint_uniform_color(
        [1.0, 0.0, 0.0]
    )

    total_points = len(original_cloud.points)
    inlier_count = len(inlier_cloud.points)
    outlier_count = len(outlier_cloud.points)

    if total_points > 0:
        outlier_percentage = (
            outlier_count / total_points
        ) * 100.0
    else:
        outlier_percentage = 0.0

    print("\nFilter result")
    print("Total points:", total_points)
    print("Inliers:", inlier_count)
    print("Outliers:", outlier_count)
    print(
        f"Outlier percentage: "
        f"{outlier_percentage:.2f}%"
    )

    show_geometries(
        visible_inliers,
        visible_outliers,
        title=title
    )

    return inlier_cloud, outlier_cloud


def save_point_cloud(file_name, point_cloud):
    """
    Save a point cloud and print the result.
    """

    success = o3d.io.write_point_cloud(
        file_name,
        point_cloud,
        write_ascii=False
    )

    print(
        f"Saved {Path(file_name).resolve()}: "
        f"{success}"
    )

    return success


# ============================================================
# STEP 1: LOAD THE POINT CLOUD
# ============================================================

def load_sample_point_cloud():
    """
    Load the point cloud supplied by Open3D.
    """

    print_section("1. LOAD THE SAMPLE POINT CLOUD")

    sample_data = o3d.data.PCDPointCloud()

    print("Point-cloud path:")
    print(sample_data.path)

    point_cloud = o3d.io.read_point_cloud(
        sample_data.path
    )

    if point_cloud.is_empty():
        raise RuntimeError(
            "The sample point cloud could not be loaded."
        )

    inspect_point_cloud(
        point_cloud,
        "Original point cloud"
    )

    return point_cloud


# ============================================================
# STEP 2: INSPECT WITH NUMPY
# ============================================================

def inspect_with_numpy(point_cloud):
    """
    Convert point positions to a NumPy array.
    """

    print_section("2. INSPECT POINTS WITH NUMPY")

    points = np.asarray(point_cloud.points)

    print("Point-array shape:", points.shape)
    print("\nFirst 10 XYZ points:")
    print(points[:10])

    if len(points) > 0:
        center = points.mean(axis=0)

        print("\nMean XYZ position:")
        print(center)

        distance_from_center = np.linalg.norm(
            points - center,
            axis=1
        )

        print(
            "\nMinimum distance from center:",
            distance_from_center.min()
        )

        print(
            "Maximum distance from center:",
            distance_from_center.max()
        )

        print(
            "Average distance from center:",
            distance_from_center.mean()
        )


# ============================================================
# STEP 3: VOXEL DOWNSAMPLING
# ============================================================

def voxel_downsample(point_cloud, voxel_size):
    """
    Downsample using a regular three-dimensional voxel grid.
    """

    print_section("3. VOXEL DOWNSAMPLING")

    downsampled = point_cloud.voxel_down_sample(
        voxel_size=voxel_size
    )

    original_count = len(point_cloud.points)
    downsampled_count = len(downsampled.points)

    reduction = (
        1.0 - downsampled_count / original_count
    ) * 100.0

    print("Voxel size:", voxel_size)
    print("Original point count:", original_count)
    print("Downsampled point count:", downsampled_count)
    print(f"Point-count reduction: {reduction:.2f}%")

    inspect_point_cloud(
        downsampled,
        "Voxel-downsampled point cloud"
    )

    return downsampled


# ============================================================
# STEP 4: UNIFORM DOWNSAMPLING
# ============================================================

def uniform_downsample(point_cloud, every_k_points):
    """
    Keep every k-th point from the original ordering.
    """

    print_section("4. UNIFORM DOWNSAMPLING")

    downsampled = point_cloud.uniform_down_sample(
        every_k_points=every_k_points
    )

    original_count = len(point_cloud.points)
    downsampled_count = len(downsampled.points)

    reduction = (
        1.0 - downsampled_count / original_count
    ) * 100.0

    print("Keep every k-th point:", every_k_points)
    print("Original point count:", original_count)
    print("Downsampled point count:", downsampled_count)
    print(f"Point-count reduction: {reduction:.2f}%")

    return downsampled


# ============================================================
# STEP 5: STATISTICAL OUTLIER REMOVAL
# ============================================================

def statistical_outlier_removal(
    point_cloud,
    nb_neighbors,
    std_ratio
):
    """
    Remove points whose average neighbor distance is abnormally
    large compared with the entire point cloud.
    """

    print_section("5. STATISTICAL OUTLIER REMOVAL")

    filtered_cloud, inlier_indices = (
        point_cloud.remove_statistical_outlier(
            nb_neighbors=nb_neighbors,
            std_ratio=std_ratio
        )
    )

    print("Number of neighbors:", nb_neighbors)
    print("Standard-deviation ratio:", std_ratio)
    print(
        "Number of returned inlier indices:",
        len(inlier_indices)
    )

    inlier_cloud, outlier_cloud = (
        display_inliers_and_outliers(
            point_cloud,
            inlier_indices,
            title=(
                "Statistical Filter: "
                "Gray Inliers, Red Outliers"
            )
        )
    )

    return (
        filtered_cloud,
        inlier_indices,
        inlier_cloud,
        outlier_cloud
    )


# ============================================================
# STEP 6: RADIUS OUTLIER REMOVAL
# ============================================================

def radius_outlier_removal(
    point_cloud,
    nb_points,
    radius
):
    """
    Remove points that do not have enough neighboring points
    within the selected spherical radius.
    """

    print_section("6. RADIUS OUTLIER REMOVAL")

    filtered_cloud, inlier_indices = (
        point_cloud.remove_radius_outlier(
            nb_points=nb_points,
            radius=radius
        )
    )

    print("Minimum neighboring points:", nb_points)
    print("Search radius:", radius)
    print(
        "Number of returned inlier indices:",
        len(inlier_indices)
    )

    inlier_cloud, outlier_cloud = (
        display_inliers_and_outliers(
            point_cloud,
            inlier_indices,
            title=(
                "Radius Filter: "
                "Gray Inliers, Red Outliers"
            )
        )
    )

    return (
        filtered_cloud,
        inlier_indices,
        inlier_cloud,
        outlier_cloud
    )


# ============================================================
# STEP 7: COMPARE STATISTICAL PARAMETERS
# ============================================================

def compare_statistical_parameters(point_cloud):
    """
    Run several statistical-filter parameter combinations.
    """

    print_section(
        "7. COMPARE STATISTICAL-FILTER PARAMETERS"
    )

    parameter_sets = [
        # Tutorial default
        (20, 2.0),

        # More aggressive standard-deviation threshold
        (20, 1.0),

        # Smaller neighborhood
        (10, 2.0),

        # Larger neighborhood
        (50, 2.0)
    ]

    results = []

    for nb_neighbors, std_ratio in parameter_sets:
        print(
            "\nTesting statistical filter:"
            f" nb_neighbors={nb_neighbors},"
            f" std_ratio={std_ratio}"
        )

        filtered, indices = (
            point_cloud.remove_statistical_outlier(
                nb_neighbors=nb_neighbors,
                std_ratio=std_ratio
            )
        )

        outlier_count = (
            len(point_cloud.points)
            - len(indices)
        )

        outlier_percentage = (
            outlier_count
            / len(point_cloud.points)
        ) * 100.0

        print("Inliers:", len(indices))
        print("Outliers:", outlier_count)
        print(
            f"Outlier percentage: "
            f"{outlier_percentage:.2f}%"
        )

        results.append({
            "nb_neighbors": nb_neighbors,
            "std_ratio": std_ratio,
            "inliers": len(indices),
            "outliers": outlier_count,
            "outlier_percentage": outlier_percentage
        })

    return results


# ============================================================
# STEP 8: COMPARE RADIUS PARAMETERS
# ============================================================

def compare_radius_parameters(point_cloud):
    """
    Run several radius-filter parameter combinations.
    """

    print_section(
        "8. COMPARE RADIUS-FILTER PARAMETERS"
    )

    parameter_sets = [
        # Small radius: usually aggressive
        (16, 0.03),

        # Tutorial-style middle value
        (16, 0.05),

        # Large radius: usually less aggressive
        (16, 0.07),

        # Fewer required neighbors
        (8, 0.05),

        # More required neighbors
        (32, 0.05)
    ]

    results = []

    for nb_points, radius in parameter_sets:
        print(
            "\nTesting radius filter:"
            f" nb_points={nb_points},"
            f" radius={radius}"
        )

        filtered, indices = (
            point_cloud.remove_radius_outlier(
                nb_points=nb_points,
                radius=radius
            )
        )

        outlier_count = (
            len(point_cloud.points)
            - len(indices)
        )

        outlier_percentage = (
            outlier_count
            / len(point_cloud.points)
        ) * 100.0

        print("Inliers:", len(indices))
        print("Outliers:", outlier_count)
        print(
            f"Outlier percentage: "
            f"{outlier_percentage:.2f}%"
        )

        results.append({
            "nb_points": nb_points,
            "radius": radius,
            "inliers": len(indices),
            "outliers": outlier_count,
            "outlier_percentage": outlier_percentage
        })

    return results


# ============================================================
# STEP 9: COMBINE BOTH FILTERS
# ============================================================

def combined_outlier_removal(point_cloud):
    """
    Apply statistical filtering first and radius filtering second.
    """

    print_section("9. COMBINED OUTLIER REMOVAL")

    print("First filter: statistical outlier removal")

    statistical_cleaned, statistical_indices = (
        point_cloud.remove_statistical_outlier(
            nb_neighbors=STATISTICAL_NB_NEIGHBORS,
            std_ratio=STATISTICAL_STD_RATIO
        )
    )

    print(
        "Points after statistical filtering:",
        len(statistical_cleaned.points)
    )

    print("\nSecond filter: radius outlier removal")

    final_cleaned, radius_indices = (
        statistical_cleaned.remove_radius_outlier(
            nb_points=RADIUS_NB_POINTS,
            radius=RADIUS_VALUE
        )
    )

    print(
        "Points after radius filtering:",
        len(final_cleaned.points)
    )

    original_count = len(point_cloud.points)
    final_count = len(final_cleaned.points)

    total_removed = original_count - final_count

    removed_percentage = (
        total_removed / original_count
    ) * 100.0

    print("Original points:", original_count)
    print("Final points:", final_count)
    print("Total points removed:", total_removed)
    print(
        f"Total removed percentage: "
        f"{removed_percentage:.2f}%"
    )

    original_for_display = copy.deepcopy(point_cloud)
    final_for_display = copy.deepcopy(final_cleaned)

    original_for_display.paint_uniform_color(
        [1.0, 0.0, 0.0]
    )

    final_for_display.paint_uniform_color(
        [0.0, 1.0, 0.0]
    )

    show_geometries(
        original_for_display,
        title="Original Point Cloud"
    )

    show_geometries(
        final_for_display,
        title="Final Cleaned Point Cloud"
    )

    return final_cleaned


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():
    print_section(
        "OPEN3D POINT-CLOUD OUTLIER REMOVAL"
    )

    print("Open3D version:", o3d.__version__)
    print("NumPy version:", np.__version__)

    print(
        "\nClose each visualization window "
        "to continue to the next operation."
    )

    # 1. Load
    original_pcd = load_sample_point_cloud()

    show_geometries(
        original_pcd,
        title="1 - Original Point Cloud"
    )

    # 2. Inspect
    inspect_with_numpy(original_pcd)

    # 3. Voxel downsampling
    voxel_down_pcd = voxel_downsample(
        original_pcd,
        voxel_size=VOXEL_SIZE
    )

    show_geometries(
        voxel_down_pcd,
        title="2 - Voxel-Downsampled Point Cloud"
    )

    # 4. Uniform downsampling
    uniform_down_pcd = uniform_downsample(
        original_pcd,
        every_k_points=EVERY_K_POINTS
    )

    show_geometries(
        uniform_down_pcd,
        title="3 - Uniformly Downsampled Point Cloud"
    )

    # 5. Statistical outlier removal
    (
        statistical_cleaned,
        statistical_indices,
        statistical_inliers,
        statistical_outliers
    ) = statistical_outlier_removal(
        voxel_down_pcd,
        nb_neighbors=STATISTICAL_NB_NEIGHBORS,
        std_ratio=STATISTICAL_STD_RATIO
    )

    # 6. Radius outlier removal
    (
        radius_cleaned,
        radius_indices,
        radius_inliers,
        radius_outliers
    ) = radius_outlier_removal(
        voxel_down_pcd,
        nb_points=RADIUS_NB_POINTS,
        radius=RADIUS_VALUE
    )

    # 7. Parameter comparisons
    statistical_results = (
        compare_statistical_parameters(
            voxel_down_pcd
        )
    )

    radius_results = (
        compare_radius_parameters(
            voxel_down_pcd
        )
    )

    # 8. Apply both filters sequentially
    final_cleaned = combined_outlier_removal(
        voxel_down_pcd
    )

    # 9. Save results
    print_section("10. SAVE RESULTS")

    save_point_cloud(
        "original_point_cloud.ply",
        original_pcd
    )

    save_point_cloud(
        "voxel_downsampled.ply",
        voxel_down_pcd
    )

    save_point_cloud(
        "statistical_cleaned.ply",
        statistical_cleaned
    )

    save_point_cloud(
        "statistical_outliers.ply",
        statistical_outliers
    )

    save_point_cloud(
        "radius_cleaned.ply",
        radius_cleaned
    )

    save_point_cloud(
        "radius_outliers.ply",
        radius_outliers
    )

    save_point_cloud(
        "final_cleaned.ply",
        final_cleaned
    )

    print_section("COMPLETED")

    print(
        "All outlier-removal operations "
        "completed successfully."
    )


if __name__ == "__main__":
    main()