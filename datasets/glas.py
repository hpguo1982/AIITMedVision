import cv2
from torch.utils.data import Dataset
import numpy as np
import os
from PIL import Image

import random
import h5py
import torch
from scipy import ndimage
from scipy.ndimage.interpolation import zoom
from torch.utils.data import Dataset
from scipy import ndimage
from PIL import Image
from registers import AIITModel
import torchvision.transforms.functional as F


class AIITGLASDataset(Dataset, AIITModel):

    def __init__(self, base_dir, output_size, train=True):
        super().__init__()
        if train:
            image_paths = base_dir + 'Train_Folder/img/'
            mask_paths = base_dir + 'Train_Folder/labelcol/'
        else:
            image_paths = base_dir + 'Test_Folder/img/'
            mask_paths = base_dir + 'Test_Folder/labelcol/'

        images_list = sorted(os.listdir(image_paths))
        masks_list = sorted(os.listdir(mask_paths))
        self.data = []
        for i in range(len(images_list)):
            img_path = image_paths + images_list[i]
            mask_path = mask_paths + masks_list[i]
            self.data.append([img_path, mask_path])
        self.output_size = (output_size[0], output_size[1])

    def __getitem__(self, indx):
        img_path, msk_path = self.data[indx]
        image = cv2.imread(img_path)
        file_name = os.path.splitext(os.path.basename(img_path))[0]
        mask = cv2.imread(msk_path, 0)
        image = cv2.resize(image, self.output_size)
        mask = cv2.resize(mask, self.output_size)
        mask[mask <= 0] = 0
        mask[mask > 0] = 1
        image, mask = self.correct_dims(image, mask)
        sample = {'image': image, 'label': mask}
        sample = self.transform(sample)
        sample["case_name"] = file_name
        sample["slice"] = False
        return sample

    def correct_dims(self, *images):
        corr_images = []
        # print(images)
        for img in images:
            if len(img.shape) == 2:
                corr_images.append(np.expand_dims(img, axis=2))
            else:
                corr_images.append(img)

        if len(corr_images) == 1:
            return corr_images[0]
        else:
            return corr_images

    def transform(self, sample):
        image, label = sample['image'], sample['label']
        image, label = F.to_pil_image(image), F.to_pil_image(label)
        x, y = image.size
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)  # why not 3?
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        image = F.to_tensor(image)
        label = self.to_long_tensor(label)
        sample = {'image': image, 'label': label, "orig_image": image}
        return sample

    def to_long_tensor(self, pic):
        # handle numpy array
        img = torch.from_numpy(np.array(pic, np.uint8))
        # backward compatibility
        return img.long()

    def __len__(self):
        return len(self.data)

def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label

def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)
        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)  # why not 3?
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.float32))
        sample = {'image': image, 'label': label.long()}
        return sample

