import os
import kagglehub

os.environ["KAGGLEHUB_CACHE"] = "/home/user-g463/Code/LocalNote/percept/04_object_track/data/"

path = kagglehub.dataset_download("xiaose/cityscapes")
print(f"Dataset downloaded to: {path}")