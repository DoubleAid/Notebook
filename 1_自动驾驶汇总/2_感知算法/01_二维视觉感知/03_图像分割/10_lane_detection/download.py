import os
import kagglehub

os.environ["KAGGLEHUB_CACHE"] = "/home/user-g463/Code/Notebook/percept/lane_detection/"

path = kagglehub.dataset_download("manideep1108/tusimple")
print(f"Dataset downloaded to: {path}")