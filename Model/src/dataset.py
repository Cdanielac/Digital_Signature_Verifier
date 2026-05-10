import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd

class SiameseDataset(Dataset):
    def __init__(self, source, transform=None):
        self.pairs = pd.read_csv(source) if isinstance(source, str) else source.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        row = self.pairs.iloc[idx]
        img1 = Image.open(row["img1"]).convert("RGB")
        img2 = Image.open(row["img2"]).convert("RGB")
        label = torch.tensor(row["label"], dtype=torch.float32)

        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)

        return img1, img2, label

    
