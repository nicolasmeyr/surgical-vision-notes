import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from labels import load_labels, DATA_DIR

IMAGENET_MEAN = [0.485, 0.456, 0.406] 
IMAGENET_STD = [0.229, 0.224, 0.225]        #to renormalize before applying ResNet50

class EndoscapesCVS(Dataset):
    def __init__(self,split):
        self.folder = DATA_DIR + "/" + split
        self.samples = load_labels(self.folder + "/annotation_ds_coco.json")
        self.transform = transforms.Compose([
            transforms.Resize((224,399)),     # (height, width) for ResNet50
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.samples)


    def __getitem__(self,i):
        name, label = self.samples[i]
        image = Image.open(self.folder + "/" + name).convert("RGB")
        image = self.transform(image)                       
        label = torch.tensor(label, dtype=torch.float32)     # float tensor of shape (3,)
        return image, label

    
if __name__ == "__main__":
    dataset = EndoscapesCVS("train")
    print(len(dataset))
    image, label = dataset[0]
    print(image.shape, label)

    loader = DataLoader(dataset, batch_size=8, shuffle=True)
    images, labels = next(iter(loader))
    print(images.shape, labels.shape)