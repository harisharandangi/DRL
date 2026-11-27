import open3d as o3d
import os

rgbd_data = o3d.data.SampleRedwoodRGBDImages()

print("Dataset directory:")
print(rgbd_data.extract_dir)

print("\nFirst color image:")
print(rgbd_data.color_paths[0])

print("\nFirst depth image:")
print(rgbd_data.depth_paths[0])

print("\nColor file exists:")
print(os.path.exists(rgbd_data.color_paths[0]))