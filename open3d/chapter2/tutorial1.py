"""
COMPLETE OPEN3D POINT-CLOUD PROCESSING TUTORIAL

Operations included:
1. Load a point cloud
2. Inspect points, colors, and dimensions
3. Visualize the original point cloud
4. Voxel downsampling
5. Normal estimation
6. Polygon-volume cropping
7. Uniform coloring
8. Point-cloud distance
9. Remove a selected object using distance
10. Axis-aligned and oriented bounding boxes
11. Convex-hull calculation
12. RANSAC plane segmentation
13. DBSCAN clustering
14. Bounding boxes around clusters
15. Hidden-point removal
16. Save processed point clouds

Install dependencies:

    python -m pip install open3d numpy matplotlib

Run:

    python complete_open3d_tutorial.py
"""

import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d


# ============================================================
# CONFIGURATION
# ============================================================

# Set this to False if you want to run processing without
# opening an Open3D window after every operation.
SHOW_VISUALIZATIONS = True

# Downsampling parameters
VOXEL_SIZE = 0.02

# Normal-estimation parameters
NORMAL_RADIUS_MULTIPLIER = 2.5
NORMAL_MAX_NEIGHBORS = 30

# Distance used to remove the cropped chair from the room
CHAIR_DISTANCE_THRESHOLD = 0.01

# RANSAC plane-segmentation parameters
PLANE_DISTANCE_THRESHOLD = 0.02
RANSAC_NUMBER_OF_POINTS = 3
RANSAC_ITERATIONS = 1000

# DBSCAN parameters
DBSCAN_EPS = 0.05
DBSCAN_MIN_POINTS = 10

# Ignore extremely small clusters when creating bounding boxes
MINIMUM_CLUSTER_SIZE = 20


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def show_geometries(
    *geometries,
    title="Open3D",
    show_normals=False
):
    """
    Display one or more Open3D geometries.

    Close the visualization window to continue the script.
    """

    if not SHOW_VISUALIZATIONS:
        return

    valid_geometries = [
        geometry
        for geometry in geometries
        if geometry is not None
    ]

    if not valid_geometries:
        print(f"Nothing to display for: {title}")
        return

    o3d.visualization.draw_geometries(
        valid_geometries,
        window_name=title,
        width=1280,
        height=720,
        point_show_normal=show_normals
    )


def print_section(title):
    """
    Print a visible section heading.
    """

    line = "=" * 70

    print("\n" + line)
    print(title)
    print(line)


def inspect_point_cloud(point_cloud, name="Point cloud"):
    """
    Print basic information about a point cloud.
    """

    print(f"\n{name}")
    print("-" * len(name))
    print(point_cloud)
    print("Number of points:", len(point_cloud.points))
    print("Has colors:", point_cloud.has_colors())
    print("Has normals:", point_cloud.has_normals())

    if point_cloud.is_empty():
        print("The point cloud is empty.")
        return

    minimum_bound = point_cloud.get_min_bound()
    maximum_bound = point_cloud.get_max_bound()
    dimensions = maximum_bound - minimum_bound

    print("Minimum XYZ:", minimum_bound)
    print("Maximum XYZ:", maximum_bound)
    print("Dimensions XYZ:", dimensions)


def get_cluster_colors(labels, number_of_clusters):
    """
    Create one RGB color for every DBSCAN cluster.

    Noise points, which have label -1, are colored black.
    """

    if len(labels) == 0:
        return np.empty((0, 3))

    colors = np.zeros((len(labels), 3))

    if number_of_clusters > 0:
        valid_mask = labels >= 0

        normalized_labels = (
            labels[valid_mask]
            / max(number_of_clusters - 1, 1)
        )

        colors[valid_mask] = plt.get_cmap("tab20")(
            normalized_labels
        )[:, :3]

    # DBSCAN uses -1 for noise.
    colors[labels < 0] = [0.0, 0.0, 0.0]

    return colors


def save_point_cloud(file_name, point_cloud):
    """
    Save a point cloud and report whether the operation succeeded.
    """

    success = o3d.io.write_point_cloud(
        file_name,
        point_cloud,
        write_ascii=False
    )

    print(f"Saved {file_name}: {success}")

    return success


# ============================================================
# PART 1: LOAD THE OPEN3D SAMPLE POINT CLOUD
# ============================================================

def load_room_point_cloud():
    """
    Load Open3D's sample room point cloud.

    The dataset also includes a JSON polygon-volume file used
    later to crop the chair.
    """

    print_section("1. LOAD THE SAMPLE POINT CLOUD")
    sample_data = o3d.data.DemoCropPointCloud()


    point_cloud_path = sample_data.point_cloud_path
    crop_json_path = sample_data.cropped_json_path

    print("Point-cloud path:")
    print(point_cloud_path)

    print("\nCrop JSON path:")
    print(crop_json_path)

    point_cloud = o3d.io.read_point_cloud(
        point_cloud_path
    )

    if point_cloud.is_empty():
        raise RuntimeError(
            "The sample point cloud could not be loaded."
        )

    inspect_point_cloud(
        point_cloud,
        name="Original room point cloud"
    )

    return point_cloud, crop_json_path


# ============================================================
# PART 2: INSPECT POINT-CLOUD DATA WITH NUMPY
# ============================================================

def inspect_with_numpy(point_cloud):
    """
    Convert point positions and colors into NumPy arrays.
    """

    print_section("2. INSPECT POINT-CLOUD DATA WITH NUMPY")

    points = np.asarray(point_cloud.points)

    print("Point-array shape:", points.shape)
    print("\nFirst 10 XYZ points:")
    print(points[:10])

    if len(points) >= 2:
        point_a = points[0]
        point_b = points[1]

        distance = np.linalg.norm(
            point_a - point_b
        )

        print("\nFirst point:", point_a)
        print("Second point:", point_b)
        print(
            "Euclidean distance between first two points:",
            distance
        )

    if point_cloud.has_colors():
        colors = np.asarray(point_cloud.colors)

        print("\nColor-array shape:", colors.shape)
        print("First 10 RGB colors:")
        print(colors[:10])

    minimum_xyz = points.min(axis=0)
    maximum_xyz = points.max(axis=0)

    print("\nMinimum XYZ from NumPy:", minimum_xyz)
    print("Maximum XYZ from NumPy:", maximum_xyz)


# ============================================================
# PART 3: VOXEL DOWNSAMPLING
# ============================================================

def downsample_point_cloud(
    point_cloud,
    voxel_size
):
    """
    Reduce point density using a 3D voxel grid.
    """

    print_section("3. VOXEL DOWNSAMPLING")

    downsampled = point_cloud.voxel_down_sample(
        voxel_size=voxel_size
    )

    original_count = len(point_cloud.points)
    downsampled_count = len(downsampled.points)

    if original_count > 0:
        reduction_percentage = (
            1.0
            - downsampled_count / original_count
        ) * 100.0
    else:
        reduction_percentage = 0.0

    print("Voxel size:", voxel_size)
    print("Original points:", original_count)
    print("Downsampled points:", downsampled_count)
    print(
        f"Point-count reduction: "
        f"{reduction_percentage:.2f}%"
    )

    return downsampled


# ============================================================
# PART 4: NORMAL ESTIMATION
# ============================================================

def estimate_surface_normals(
    point_cloud,
    voxel_size
):
    """
    Estimate one surface-normal vector for every point.
    """

    print_section("4. SURFACE-NORMAL ESTIMATION")

    normal_radius = (
        voxel_size
        * NORMAL_RADIUS_MULTIPLIER
    )

    point_cloud.estimate_normals(
        search_param=(
            o3d.geometry.KDTreeSearchParamHybrid(
                radius=normal_radius,
                max_nn=NORMAL_MAX_NEIGHBORS
            )
        )
    )

    point_cloud.normalize_normals()

    print("Normal search radius:", normal_radius)
    print(
        "Maximum neighboring points:",
        NORMAL_MAX_NEIGHBORS
    )
    print(
        "Point cloud has normals:",
        point_cloud.has_normals()
    )

    normals = np.asarray(point_cloud.normals)

    print("Normal-array shape:", normals.shape)
    print("\nFirst 10 normal vectors:")
    print(normals[:10])

    if len(normals) > 0:
        normal_lengths = np.linalg.norm(
            normals,
            axis=1
        )

        print(
            "\nMinimum normal length:",
            normal_lengths.min()
        )
        print(
            "Maximum normal length:",
            normal_lengths.max()
        )
        print(
            "Average normal length:",
            normal_lengths.mean()
        )

    return point_cloud


# ============================================================
# PART 5: CROP THE CHAIR
# ============================================================

def crop_chair(
    original_point_cloud,
    crop_json_path
):
    """
    Crop the chair using Open3D's polygon-volume JSON file.
    """

    print_section("5. POLYGON-VOLUME CROPPING")

    crop_volume = (
        o3d.visualization
        .read_selection_polygon_volume(
            crop_json_path
        )
    )

    chair = crop_volume.crop_point_cloud(
        original_point_cloud
    )

    if chair.is_empty():
        raise RuntimeError(
            "The cropped chair point cloud is empty."
        )

    print(
        "Original point count:",
        len(original_point_cloud.points)
    )
    print(
        "Cropped chair point count:",
        len(chair.points)
    )

    return chair


# ============================================================
# PART 6: PAINT THE CHAIR
# ============================================================

def paint_chair(chair):
    """
    Paint all chair points with the same gold color.
    """

    print_section("6. PAINT THE CROPPED CHAIR")

    painted_chair = copy.deepcopy(chair)

    # Open3D RGB colors use values from 0.0 to 1.0.
    gold_color = [1.0, 0.706, 0.0]

    painted_chair.paint_uniform_color(
        gold_color
    )

    print("Chair RGB color:", gold_color)

    return painted_chair


# ============================================================
# PART 7: POINT-CLOUD DISTANCE
# ============================================================

def calculate_room_to_chair_distances(
    room_point_cloud,
    chair_point_cloud
):
    """
    For every room point, calculate the distance to its closest
    point in the chair point cloud.
    """

    print_section("7. POINT-CLOUD DISTANCE")

    distances = (
        room_point_cloud
        .compute_point_cloud_distance(
            chair_point_cloud
        )
    )

    distances = np.asarray(distances)

    print("Number of calculated distances:", len(distances))

    if len(distances) > 0:
        print("Minimum distance:", distances.min())
        print("Maximum distance:", distances.max())
        print("Average distance:", distances.mean())
        print("Median distance:", np.median(distances))

        print("\nFirst 10 distances:")
        print(distances[:10])

    return distances


# ============================================================
# PART 8: REMOVE THE CHAIR USING DISTANCE
# ============================================================

def remove_chair_using_distance(
    room_point_cloud,
    distances,
    threshold
):
    """
    Keep only room points farther from the chair than the
    selected distance threshold.
    """

    print_section("8. REMOVE THE CHAIR USING DISTANCE")

    indices_far_from_chair = np.where(
        distances > threshold
    )[0]

    indices_near_chair = np.where(
        distances <= threshold
    )[0]

    room_without_chair = (
        room_point_cloud.select_by_index(
            indices_far_from_chair
        )
    )

    detected_chair_region = (
        room_point_cloud.select_by_index(
            indices_near_chair
        )
    )

    print("Distance threshold:", threshold)
    print(
        "Points classified as chair region:",
        len(indices_near_chair)
    )
    print(
        "Remaining room points:",
        len(indices_far_from_chair)
    )

    return (
        room_without_chair,
        detected_chair_region
    )


# ============================================================
# PART 9: BOUNDING BOXES
# ============================================================

def create_chair_bounding_boxes(chair):
    """
    Create an axis-aligned bounding box and an oriented
    bounding box around the chair.
    """

    print_section("9. THREE-DIMENSIONAL BOUNDING BOXES")

    axis_aligned_box = (
        chair.get_axis_aligned_bounding_box()
    )

    oriented_box = (
        chair.get_oriented_bounding_box()
    )

    # Red axis-aligned bounding box
    axis_aligned_box.color = [1.0, 0.0, 0.0]

    # Green oriented bounding box
    oriented_box.color = [0.0, 1.0, 0.0]

    aabb_extent = axis_aligned_box.get_extent()
    obb_extent = oriented_box.extent

    aabb_volume = np.prod(aabb_extent)
    obb_volume = np.prod(obb_extent)

    print("AABB center:")
    print(axis_aligned_box.get_center())

    print("\nAABB extent:")
    print(aabb_extent)

    print("\nAABB volume:")
    print(aabb_volume)

    print("\nOBB center:")
    print(oriented_box.center)

    print("\nOBB extent:")
    print(obb_extent)

    print("\nOBB rotation matrix:")
    print(oriented_box.R)

    print("\nOBB volume:")
    print(obb_volume)

    print("\nAABB corners:")
    print(
        np.asarray(
            axis_aligned_box.get_box_points()
        )
    )

    print("\nOBB corners:")
    print(
        np.asarray(
            oriented_box.get_box_points()
        )
    )

    return axis_aligned_box, oriented_box


# ============================================================
# PART 10: CONVEX HULL
# ============================================================

def demonstrate_convex_hull():
    """
    Load the Open3D bunny mesh, generate a point cloud, and
    calculate its convex hull.
    """

    print_section("10. CONVEX HULL")

    bunny_data = o3d.data.BunnyMesh()

    bunny_mesh = o3d.io.read_triangle_mesh(
        bunny_data.path
    )

    if bunny_mesh.is_empty():
        raise RuntimeError(
            "The bunny mesh could not be loaded."
        )

    bunny_mesh.compute_vertex_normals()

    bunny_point_cloud = (
        bunny_mesh.sample_points_poisson_disk(
            number_of_points=2000
        )
    )

    hull_mesh, hull_point_indices = (
        bunny_point_cloud.compute_convex_hull()
    )

    hull_lines = (
        o3d.geometry.LineSet
        .create_from_triangle_mesh(
            hull_mesh
        )
    )

    hull_lines.paint_uniform_color(
        [1.0, 0.0, 0.0]
    )

    hull_source_points = (
        bunny_point_cloud.select_by_index(
            hull_point_indices
        )
    )

    hull_source_points.paint_uniform_color(
        [0.0, 1.0, 0.0]
    )

    print(
        "Bunny point count:",
        len(bunny_point_cloud.points)
    )
    print(
        "Convex-hull vertex count:",
        len(hull_mesh.vertices)
    )
    print(
        "Convex-hull triangle count:",
        len(hull_mesh.triangles)
    )
    print(
        "Number of source points on hull:",
        len(hull_point_indices)
    )

    show_geometries(
        bunny_point_cloud,
        hull_lines,
        title="Bunny Point Cloud and Convex Hull"
    )

    return (
        bunny_point_cloud,
        hull_mesh,
        hull_lines
    )


# ============================================================
# PART 11: RANSAC PLANE SEGMENTATION
# ============================================================

def segment_largest_plane(point_cloud):
    """
    Detect the strongest plane using RANSAC.
    """

    print_section("11. RANSAC PLANE SEGMENTATION")

    plane_model, inlier_indices = (
        point_cloud.segment_plane(
            distance_threshold=(
                PLANE_DISTANCE_THRESHOLD
            ),
            ransac_n=RANSAC_NUMBER_OF_POINTS,
            num_iterations=RANSAC_ITERATIONS
        )
    )

    a, b, c, d = plane_model

    plane_cloud = (
        point_cloud.select_by_index(
            inlier_indices
        )
    )

    objects_cloud = (
        point_cloud.select_by_index(
            inlier_indices,
            invert=True
        )
    )

    plane_cloud.paint_uniform_color(
        [1.0, 0.0, 0.0]
    )

    objects_cloud.paint_uniform_color(
        [0.6, 0.6, 0.6]
    )

    print(
        "Detected plane equation:"
    )
    print(
        f"{a:.6f}x + "
        f"{b:.6f}y + "
        f"{c:.6f}z + "
        f"{d:.6f} = 0"
    )

    print(
        "Plane normal vector:",
        np.array([a, b, c])
    )

    print(
        "Plane inlier points:",
        len(inlier_indices)
    )

    print(
        "Non-plane points:",
        len(objects_cloud.points)
    )

    return (
        plane_model,
        plane_cloud,
        objects_cloud
    )


# ============================================================
# PART 12: DBSCAN CLUSTERING
# ============================================================

def cluster_objects_with_dbscan(
    objects_cloud,
    eps,
    min_points
):
    """
    Group neighboring non-plane points with DBSCAN.
    """

    print_section("12. DBSCAN CLUSTERING")

    clustering_cloud = copy.deepcopy(
        objects_cloud
    )

    with o3d.utility.VerbosityContextManager(
        o3d.utility.VerbosityLevel.Debug
    ):
        labels = np.asarray(
            clustering_cloud.cluster_dbscan(
                eps=eps,
                min_points=min_points,
                print_progress=True
            )
        )

    if (
        len(labels) == 0
        or labels.max(initial=-1) < 0
    ):
        number_of_clusters = 0
    else:
        number_of_clusters = (
            int(labels.max()) + 1
        )

    noise_count = int(
        np.sum(labels == -1)
    )

    print("\nDBSCAN epsilon:", eps)
    print("DBSCAN minimum points:", min_points)
    print("Detected clusters:", number_of_clusters)
    print("Noise points:", noise_count)

    colors = get_cluster_colors(
        labels,
        number_of_clusters
    )

    clustering_cloud.colors = (
        o3d.utility.Vector3dVector(
            colors
        )
    )

    for cluster_label in range(
        number_of_clusters
    ):
        cluster_size = int(
            np.sum(labels == cluster_label)
        )

        print(
            f"Cluster {cluster_label}: "
            f"{cluster_size} points"
        )

    return (
        clustering_cloud,
        labels,
        number_of_clusters
    )


# ============================================================
# PART 13: BOXES AROUND DBSCAN CLUSTERS
# ============================================================

def create_cluster_bounding_boxes(
    clustering_cloud,
    labels,
    number_of_clusters
):
    """
    Create one axis-aligned bounding box around every
    sufficiently large DBSCAN cluster.
    """

    print_section(
        "13. BOUNDING BOXES AROUND DBSCAN CLUSTERS"
    )

    bounding_boxes = []
    extracted_clusters = []

    for cluster_label in range(
        number_of_clusters
    ):
        cluster_indices = np.where(
            labels == cluster_label
        )[0]

        if (
            len(cluster_indices)
            < MINIMUM_CLUSTER_SIZE
        ):
            print(
                f"Skipping cluster {cluster_label}: "
                f"only {len(cluster_indices)} points"
            )

            continue

        cluster = (
            clustering_cloud.select_by_index(
                cluster_indices
            )
        )

        bounding_box = (
            cluster.get_axis_aligned_bounding_box()
        )

        bounding_box.color = [
            1.0,
            0.0,
            0.0
        ]

        center = bounding_box.get_center()
        extent = bounding_box.get_extent()
        volume = np.prod(extent)

        print(
            f"\nCluster {cluster_label}"
        )
        print("Points:", len(cluster_indices))
        print("Center:", center)
        print("Dimensions:", extent)
        print("Bounding-box volume:", volume)

        bounding_boxes.append(
            bounding_box
        )

        extracted_clusters.append(
            cluster
        )

    return bounding_boxes, extracted_clusters


# ============================================================
# PART 14: HIDDEN-POINT REMOVAL
# ============================================================

def demonstrate_hidden_point_removal():
    """
    Find Armadillo points visible from a selected virtual-camera
    position.
    """

    print_section("14. HIDDEN-POINT REMOVAL")

    armadillo_data = o3d.data.ArmadilloMesh()

    armadillo_mesh = o3d.io.read_triangle_mesh(
        armadillo_data.path
    )

    if armadillo_mesh.is_empty():
        raise RuntimeError(
            "The Armadillo mesh could not be loaded."
        )

    armadillo_mesh.compute_vertex_normals()

    armadillo_point_cloud = (
        armadillo_mesh.sample_points_poisson_disk(
            number_of_points=5000
        )
    )

    minimum_bound = (
        armadillo_point_cloud.get_min_bound()
    )

    maximum_bound = (
        armadillo_point_cloud.get_max_bound()
    )

    object_center = (
        minimum_bound + maximum_bound
    ) / 2.0

    diameter = np.linalg.norm(
        maximum_bound - minimum_bound
    )

    # Position the camera above the object on the positive
    # Z side, relative to the object's center.
    camera_position = (
        object_center
        + np.array(
            [0.0, 0.0, diameter * 2.0]
        )
    )

    radius = diameter * 100.0

    _, visible_indices = (
        armadillo_point_cloud
        .hidden_point_removal(
            camera_position,
            radius
        )
    )

    visible_point_cloud = (
        armadillo_point_cloud.select_by_index(
            visible_indices
        )
    )

    hidden_point_cloud = (
        armadillo_point_cloud.select_by_index(
            visible_indices,
            invert=True
        )
    )

    visible_point_cloud.paint_uniform_color(
        [0.0, 1.0, 0.0]
    )

    hidden_point_cloud.paint_uniform_color(
        [1.0, 0.0, 0.0]
    )

    print("Object minimum bound:", minimum_bound)
    print("Object maximum bound:", maximum_bound)
    print("Object center:", object_center)
    print("Approximate diameter:", diameter)
    print("Virtual-camera position:", camera_position)
    print("Hidden-point radius:", radius)
    print(
        "Total Armadillo points:",
        len(armadillo_point_cloud.points)
    )
    print(
        "Visible points:",
        len(visible_point_cloud.points)
    )
    print(
        "Hidden points:",
        len(hidden_point_cloud.points)
    )

    show_geometries(
        armadillo_point_cloud,
        title="Complete Armadillo Point Cloud"
    )

    show_geometries(
        visible_point_cloud,
        hidden_point_cloud,
        title="Green Visible Points, Red Hidden Points"
    )

    return (
        armadillo_point_cloud,
        visible_point_cloud,
        hidden_point_cloud
    )


# ============================================================
# PART 15: MAIN PROGRAM
# ============================================================

def main():
    """
    Run the complete tutorial from beginning to end.
    """

    print_section(
        "COMPLETE OPEN3D POINT-CLOUD PROCESSING TUTORIAL"
    )

    print("Open3D version:", o3d.__version__)
    print("NumPy version:", np.__version__)
    print(
        "\nClose each visualization window "
        "to continue to the next step."
    )

    # --------------------------------------------------------
    # Load the original room point cloud
    # --------------------------------------------------------

    room_pcd, crop_json_path = (
        load_room_point_cloud()
    )

    show_geometries(
        room_pcd,
        title="1 - Original Room Point Cloud"
    )

    # --------------------------------------------------------
    # Inspect positions and colors with NumPy
    # --------------------------------------------------------

    inspect_with_numpy(room_pcd)

    # --------------------------------------------------------
    # Downsample the room point cloud
    # --------------------------------------------------------

    downsampled_pcd = downsample_point_cloud(
        room_pcd,
        voxel_size=VOXEL_SIZE
    )

    show_geometries(
        downsampled_pcd,
        title="2 - Voxel-Downsampled Point Cloud"
    )

    # --------------------------------------------------------
    # Estimate surface normals
    # --------------------------------------------------------

    downsampled_with_normals = (
        estimate_surface_normals(
            downsampled_pcd,
            voxel_size=VOXEL_SIZE
        )
    )

    show_geometries(
        downsampled_with_normals,
        title="3 - Point Cloud with Estimated Normals",
        show_normals=True
    )

    # --------------------------------------------------------
    # Crop the chair
    # --------------------------------------------------------

    chair = crop_chair(
        room_pcd,
        crop_json_path
    )

    show_geometries(
        chair,
        title="4 - Cropped Chair"
    )

    # --------------------------------------------------------
    # Paint the chair
    # --------------------------------------------------------

    painted_chair = paint_chair(chair)

    show_geometries(
        painted_chair,
        title="5 - Uniformly Painted Chair"
    )

    # --------------------------------------------------------
    # Calculate distance from room points to the chair
    # --------------------------------------------------------

    room_to_chair_distances = (
        calculate_room_to_chair_distances(
            room_pcd,
            chair
        )
    )

    # --------------------------------------------------------
    # Remove chair points from the room
    # --------------------------------------------------------

    (
        room_without_chair,
        detected_chair_region
    ) = remove_chair_using_distance(
        room_pcd,
        room_to_chair_distances,
        threshold=CHAIR_DISTANCE_THRESHOLD
    )

    detected_chair_region.paint_uniform_color(
        [1.0, 0.0, 0.0]
    )

    show_geometries(
        detected_chair_region,
        title="6 - Chair Region Selected by Distance"
    )

    show_geometries(
        room_without_chair,
        title="7 - Room with Chair Removed"
    )

    # --------------------------------------------------------
    # Create bounding boxes around the chair
    # --------------------------------------------------------

    (
        axis_aligned_box,
        oriented_box
    ) = create_chair_bounding_boxes(
        chair
    )

    show_geometries(
        chair,
        axis_aligned_box,
        oriented_box,
        title=(
            "8 - Chair Bounding Boxes: "
            "Red AABB, Green OBB"
        )
    )

    # --------------------------------------------------------
    # Convex hull demonstration
    # --------------------------------------------------------

    (
        bunny_point_cloud,
        bunny_hull_mesh,
        bunny_hull_lines
    ) = demonstrate_convex_hull()

    # --------------------------------------------------------
    # RANSAC plane segmentation
    # --------------------------------------------------------

    (
        plane_model,
        plane_cloud,
        objects_cloud
    ) = segment_largest_plane(
        downsampled_with_normals
    )

    show_geometries(
        plane_cloud,
        objects_cloud,
        title=(
            "9 - RANSAC Plane: "
            "Red Inliers, Gray Outliers"
        )
    )

    # --------------------------------------------------------
    # DBSCAN clustering on non-plane points
    # --------------------------------------------------------

    (
        clustered_cloud,
        cluster_labels,
        number_of_clusters
    ) = cluster_objects_with_dbscan(
        objects_cloud,
        eps=DBSCAN_EPS,
        min_points=DBSCAN_MIN_POINTS
    )

    show_geometries(
        clustered_cloud,
        title="10 - DBSCAN Clusters"
    )

    # --------------------------------------------------------
    # Create a bounding box around every cluster
    # --------------------------------------------------------

    (
        cluster_bounding_boxes,
        extracted_clusters
    ) = create_cluster_bounding_boxes(
        clustered_cloud,
        cluster_labels,
        number_of_clusters
    )

    show_geometries(
        clustered_cloud,
        *cluster_bounding_boxes,
        title="11 - DBSCAN Cluster Bounding Boxes"
    )

    # --------------------------------------------------------
    # Hidden-point removal
    # --------------------------------------------------------

    (
        armadillo_point_cloud,
        visible_armadillo,
        hidden_armadillo
    ) = demonstrate_hidden_point_removal()

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    print_section("15. SAVE PROCESSED RESULTS")

    output_files = {
        "downsampled_with_normals.ply":
            downsampled_with_normals,

        "cropped_chair.ply":
            chair,

        "painted_chair.ply":
            painted_chair,

        "room_without_chair.ply":
            room_without_chair,

        "detected_plane.ply":
            plane_cloud,

        "objects_without_plane.ply":
            objects_cloud,

        "dbscan_clusters.ply":
            clustered_cloud,

        "visible_armadillo_points.ply":
            visible_armadillo,

        "hidden_armadillo_points.ply":
            hidden_armadillo
    }

    for file_name, point_cloud in output_files.items():
        save_point_cloud(
            file_name,
            point_cloud
        )

    # Save individual DBSCAN clusters.
    for cluster_number, cluster in enumerate(
        extracted_clusters
    ):
        file_name = (
            f"dbscan_cluster_{cluster_number}.ply"
        )

        save_point_cloud(
            file_name,
            cluster
        )

    # Save the bunny convex-hull mesh.
    hull_saved = o3d.io.write_triangle_mesh(
        "bunny_convex_hull.ply",
        bunny_hull_mesh,
        write_ascii=False
    )

    print(
        "Saved bunny_convex_hull.ply:",
        hull_saved
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print_section("PROCESSING COMPLETED")

    print(
        "All Open3D processing operations "
        "completed successfully."
    )

    print("\nGenerated files:")

    for file_name in output_files:
        print(" -", Path(file_name).resolve())

    for cluster_number in range(
        len(extracted_clusters)
    ):
        cluster_file = (
            f"dbscan_cluster_{cluster_number}.ply"
        )

        print(
            " -",
            Path(cluster_file).resolve()
        )

    print(
        " -",
        Path(
            "bunny_convex_hull.ply"
        ).resolve()
    )


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()