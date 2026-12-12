import os
import kagglehub

os.environ["KAGGLEHUB_CACHE"] = "/path/to/data/dir/"

path = kagglehub.dataset_download("xxxxx")
print(f"Dataset downloaded to: {path}")