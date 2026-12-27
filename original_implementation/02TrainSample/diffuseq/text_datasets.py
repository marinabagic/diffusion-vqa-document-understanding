import numpy as np
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

import torch
import json
import psutil
import datasets
from datasets import Dataset as Dataset2

import os
import pickle

def load_data_text(
    batch_size, 
    seq_len, 
    deterministic=False, 
    data_args=None, 
    model_emb=None,
    split='train', 
    loaded_vocab=None,
    loop=True,
):
    """
    For a dataset, create a generator over (seqs, kwargs) pairs.

    Each seq is an (bsz, len, h) float tensor, and the kwargs dict contains zero or
    more keys, each of which map to a batched Tensor of their own.
    The kwargs dict can be used for some meta information.

    :param batch_size: the batch size of each returned pair.
    :param seq_len: the max sequence length (one-side).
    :param deterministic: if True, yield results in a deterministic order.
    :param data_args: including dataset directory, num of dataset, basic settings, etc.
    :param model_emb: loaded word embeddings.
    :param loaded_vocab: loaded word vocabs.
    :param loop: loop to get batch data or not.
    """

    print('#'*30, '\nLoading text data...')

    training_data = get_corpus(data_args, seq_len, split=split, loaded_vocab=loaded_vocab)

    dataset = TextDataset(
        training_data,
        data_args,
        model_emb=model_emb, # it is a large embedding: Embedding(28996, 128), vocab_size x seq_len
        split = split # added so that filename can be memorised when running the test set
    )

    if split != 'test':
        sampler = DistributedSampler(dataset)
        data_loader = DataLoader(
            dataset,
            batch_size=batch_size,  # 20,
            # drop_last=True,
            sampler=sampler,
            # shuffle=not deterministic,
            num_workers=4,
        )
    else:
        data_loader = DataLoader(
            dataset,
            batch_size=batch_size,  # 20,
            # drop_last=True,
            # sampler=sampler,
            shuffle=not deterministic,
            num_workers=4,
        )

    if loop:
        return infinite_loader(data_loader)
    else:
        return iter(data_loader)

def infinite_loader(data_loader):
    while True:
        yield from data_loader


def helper_tokenize(sentence_lst, vocab_dict, seq_len):
    # Process.memory_info is expressed in bytes, so convert to megabytes
    print(f"RAM used: {psutil.Process().memory_info().rss / (1024 * 1024):.2f} MB")
    raw_datasets = Dataset2.from_dict(sentence_lst)
    print(raw_datasets)
    print(f"RAM used: {psutil.Process().memory_info().rss / (1024 * 1024):.2f} MB")

    def tokenize_function(examples): 
        input_id_x = torch.tensor(examples['src']).view(len(examples['src']), int(1024/seq_len), seq_len) #examples['src'][0].shape x args.hidden_dim (tj seq_len)
        input_id_y = vocab_dict.encode_token(examples['trg'])
        result_dict = {'input_id_x': input_id_x, 'input_id_y': input_id_y}

        input_filename_question = [f"{filename} ; {question}".ljust(64) for filename, question in zip(examples['filenames'], examples['questions'])]
        result_dict['input_filename'] = input_filename_question

        return result_dict

    tokenized_datasets = raw_datasets.map(
        tokenize_function,
        batched=True,
        num_proc=4,
        remove_columns=['src', 'trg', 'filenames','questions'],
        load_from_cache_file=True,
        desc="Running tokenizer on dataset",
    )
    print(f"RAM used: {psutil.Process().memory_info().rss / (1024 * 1024):.2f} MB")

    def merge_and_mask(group_lst):
        lst = []
        mask = []
        for i in range(len(group_lst['input_id_y'])):
            src = np.array(group_lst['input_id_x'][i])  #16x64
            trg = np.array([group_lst['input_id_y'][i]] * seq_len).T  #nestox64 
            separator = np.array([vocab_dict.sep_token_id]*seq_len)
            lst.append(np.vstack((src, separator, trg)))  #16x64 + 1x64 + nestox64 = (17+nesto)x64
            mask.append([0]*17)
        group_lst['input_ids'] = lst
        group_lst['input_mask'] = mask
        return group_lst
    
    tokenized_datasets = tokenized_datasets.map(
        merge_and_mask,
        batched=True,
        num_proc=1,
        desc=f"merge and mask",
    )
    
    def pad_function(group_lst):
        group_lst['input_ids'], group_lst['input_mask'] = _collate_batch_helper(group_lst['input_ids'], vocab_dict.pad_token_id, seq_len)
        return group_lst

    print(f"RAM used: {psutil.Process().memory_info().rss / (1024 * 1024):.2f} MB")

    lm_datasets = tokenized_datasets.map(
        pad_function,
        batched=True,
        num_proc=1,
        desc=f"padding",
    )

    print(lm_datasets, 'padded dataset')
    print(f"RAM used: {psutil.Process().memory_info().rss / (1024 * 1024):.2f} MB")

    raw_datasets = datasets.DatasetDict()
    raw_datasets['train'] = lm_datasets
    print(f"RAM used: {psutil.Process().memory_info().rss / (1024 * 1024):.2f} MB")
    return raw_datasets


def get_corpus(data_args, seq_len, split='train', loaded_vocab=None):

    print('#'*30, '\nLoading dataset {} from {}...'.format(data_args.dataset, data_args.data_dir))

    sentence_lst = {'src':[], 'trg': [], 'filenames':[], 'questions':[]}
    
    directory = os.path.dirname(os.path.dirname(__file__))
    pattern = f"{directory}/{data_args.data_dir}/data_features_CLIP_{split}_all_features.pkl"

    with open(os.path.join(directory, pattern), 'rb') as file:
        print("load data cuda: ",torch.cuda.is_available())
        print("load data cuda: ",torch.cuda.device_count() )
        all_features = pickle.load(file)
        

    if split=='test':  #in case of sampling use chucks of data. Otherwise CUDA will get out of memory
        for item in all_features[data_args.image_question_index:data_args.image_question_index+101]:
            sentence_lst['src'].append(item['features_quest_img'])
            sentence_lst['trg'].append(item['answer'])

            sentence_lst['filenames'].append(item['filename'])
            sentence_lst['questions'].append(item['question'])
    else:
        for item in all_features:
            sentence_lst['src'].append(item['features_quest_img'])
            sentence_lst['trg'].append(item['answer'])

            sentence_lst['filenames'].append(item['filename'])
            sentence_lst['questions'].append(item['question'])

        
    # get tokenizer.
    vocab_dict = loaded_vocab   

    train_dataset = helper_tokenize(sentence_lst, vocab_dict, seq_len) #use the tokenizer for the first time
    return train_dataset


class TextDataset(Dataset):
    def __init__(self, text_datasets, data_args, model_emb=None, split='train'):
        super().__init__()
        self.text_datasets = text_datasets
        self.length = len(self.text_datasets['train'])
        self.data_args = data_args
        self.model_emb = model_emb
        self.split = split

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        with torch.no_grad():

            arr = np.zeros((64,64)) # not used in the code (received as variable 'batch')

            out_kwargs = {}
            out_kwargs['input_ids'] = np.array(self.text_datasets['train'][idx]['input_ids']).astype(np.float32)
            out_kwargs['input_mask'] = np.array(self.text_datasets['train'][idx]['input_mask']).astype(np.float32)

            if self.split=='test':
                out_kwargs['input_file'] = self.text_datasets['train'][idx]['input_filename']   # is used only when sampling

            return arr, out_kwargs

def _collate_batch_helper(examples, pad_token_id, seq_len):

    padded_list = []
    for arr in examples:
        # Determine the padding needed to reach 64 rows.
        padding_needed = max(0, seq_len - len(arr))
        
        # Apply padding if needed.
        if padding_needed > 0:
            padded_arr = np.pad(arr, ((0, padding_needed), (0, 0)), 'constant', constant_values=pad_token_id)
        else:
            padded_arr = arr
        padded_list.append(padded_arr)
    
    zeros = torch.zeros(17, dtype=torch.int64)
    ones = torch.ones(seq_len - 17, dtype=torch.int64)
    mask = np.tile(torch.cat((zeros, ones), dim=0), (len(examples), 1)) 

    return padded_list, mask


    