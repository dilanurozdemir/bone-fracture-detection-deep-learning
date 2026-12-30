import os, random
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
ImageFile.LOAD_TRUNCATED_IMAGES = True
SEED = 42
class_names = ['not fractured', 'fractured']
def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Doğrulama ve testte rastgele veri artırma uygulanmaz
val_test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def split_data(base_path):
    all_paths, all_labels = [], []
    for root, _, files in os.walk(base_path):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                path = os.path.join(root, f)
                rel = os.path.relpath(path, base_path).lower()
                if 'not fractured' in rel:
                    all_paths.append(path); all_labels.append(0)
                elif 'fractured' in rel:
                    all_paths.append(path); all_labels.append(1)
    df = pd.DataFrame({'filepath': all_paths, 'label': all_labels})
    train, temp = train_test_split(df, test_size=.30, random_state=42, stratify=df.label)
    val, test = train_test_split(temp, test_size=.50, random_state=42, stratify=temp.label)
    return train, val, test

class CustomXRayDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img = Image.open(self.df.loc[idx, 'filepath']).convert('RGB')
        label = self.df.loc[idx, 'label']
        if self.transform:
            img = self.transform(img)
        return img, label

def loaders(splits, batch_size=32, augmentation=True, workers=2, generator=None):
    return tuple(DataLoader(CustomXRayDataset(df, train_transforms if i==0 and augmentation else val_test_transforms),
        batch_size=batch_size, shuffle=i==0, num_workers=workers, pin_memory=torch.cuda.is_available(),
        generator=generator if i==0 else None) for i,df in enumerate(splits))
