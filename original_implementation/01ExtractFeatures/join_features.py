import torch

print(torch.cuda.is_available())
print(torch.cuda.device_count())


import os
import pickle
import glob

directory = os.path.dirname(os.path.dirname(__file__))

for split in ['train', 'val', 'test']:

    pattern = f"Visual7W_data/Features_obtained_CLIP/Individual_features_pickled/data_features_CLIP_{split}_*.pkl"

    full_pattern = os.path.join(directory, pattern)
    print(full_pattern)

    all_features = []
    for file_path in glob.glob(full_pattern):
        print(file_path)
        with open(file_path, 'rb') as file:
            data = pickle.load(file)
            all_features.extend(data)

    with open(os.path.join(directory, f'Visual7W_data/Features_obtained_CLIP/Complete_model_input/data_features_CLIP_{split}_all_features.pkl'), 'wb') as file:
        pickle.dump(all_features, file)