import cv2
import numpy
import torch.utils.data
from pathlib import Path


def _read_image(path, flags=cv2.IMREAD_COLOR):
    # OpenCV imread cannot handle Chinese Windows paths in some builds.
    image = cv2.imdecode(numpy.fromfile(path, dtype=numpy.uint8), flags)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


class ChangeDetectionDataset(torch.utils.data.Dataset):
    '''
    Class to load the dataset
    '''

    def __init__(self, dataset, file_root='data/', transform=None):
        """
        dataset: split name: train, val, or test
        file_root: root of data_path, e.g. ./data/
        """

        file_root = str(file_root)
        self.file_list = [name.strip() for name in
                          Path(file_root, 'list', dataset + '.txt').read_text(encoding='utf-8-sig').splitlines()
                          if name.strip()]
        self.pre_images = [file_root + '/A/' + x for x in self.file_list]
        self.post_images = [file_root + '/B/' + x for x in self.file_list]
        self.gts = [file_root + '/label/' + x for x in self.file_list]

        self.transform = transform

    def __len__(self):
        return len(self.pre_images)

    def __getitem__(self, idx):
        pre_image_name = self.pre_images[idx]
        label_name = self.gts[idx]
        post_image_name = self.post_images[idx]
        pre_image = _read_image(pre_image_name)
        label = _read_image(label_name, cv2.IMREAD_GRAYSCALE)
        post_image = _read_image(post_image_name)
        if pre_image.shape != post_image.shape or pre_image.shape[:2] != label.shape:
            raise ValueError(f"Image/label dimensions differ for {self.file_list[idx]}")
        img = numpy.concatenate((pre_image, post_image), axis=2)

        if self.transform:
            [img, label] = self.transform(img, label)

        return img, label
