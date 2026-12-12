import torchvision
import matplotlib.pyplot as plt
import numpy as np
from torchvision.datasets import CIFAR10
from CIFAR10Classifier import Cifar10DataLoader as Dataloader

if __name__ == "__main__":
    data_loader = Dataloader()
    data_loader.display_samples()