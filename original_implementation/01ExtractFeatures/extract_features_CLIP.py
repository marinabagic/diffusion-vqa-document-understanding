from transformers import CLIPProcessor, CLIPModel, AutoTokenizer
import torch
from PIL import Image
import os
import json
import pickle
import argparse

torch.cuda.empty_cache()


parser = argparse.ArgumentParser()
parser.add_argument('image_index', type=int, help='The image index')
args = parser.parse_args()

data_path = os.path.dirname(os.path.dirname(__file__))

processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)



# Load data
with open(os.path.join(data_path, 'Visual7W_data/Questions_answers/dataset_v7w_telling.json'), 'r') as f:
    all_data = json.load(f)

#in total 28653 images
dataset_items = [(data['filename'], data['split'], qa['question'], qa['answer']) 
                 for data in all_data['images'][args.image_index:args.image_index+101] for qa in data['qa_pairs']]


print("Data loaded", args.image_index)

batch_size = 16
count=0
pairs = {'train': [], 'val': [], 'test': []}
for i in range(0, len(dataset_items), batch_size):
    
    torch.cuda.empty_cache()

    filenames, splits, questions, answers = zip(*dataset_items[i:i + batch_size])

    filenames = list(filenames)
    splits = list(splits)
    questions = list(questions)
    answers = list(answers)
    images = list(Image.open(os.path.join(data_path, 'Visual7W_data/Images', image)).convert('RGB')  for image in filenames)

    count += 1
    if count%1000==0: print(count)

    
    inputs = processor(text=questions, images=images, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    outputs = model(**inputs)


    inputs = tokenizer(answers, padding=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    answers_features = model.get_text_features(**inputs)   #16x512


    
    for j in range(len(images)):
        image_embeddings = outputs.image_embeds[j].to(device)  #16x512
        text_embeddings = outputs.text_embeds[j].to(device)   #16x512

        image_embeddings = image_embeddings / image_embeddings.norm(dim=-1, keepdim=True)
        text_embeddings = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)
        answer_embeddings = answers_features[j] / answers_features[j].norm(dim=-1, keepdim=True)

        combined_embedding = torch.cat([image_embeddings, text_embeddings], dim=0)
        pairs[splits[j]].append({
            'filename' : filenames[j],
            'question': questions[j],
            'answer': answers[j],
            'features_answer': answer_embeddings,
            'features_quest_img': combined_embedding  #1024 (one dimension)
        })




for key, value in pairs.items():
    with open(os.path.join(data_path, f'Visual7W_data/Features_obtained_CLIP/Individual_features_pickled/data_features_CLIP_{key}_{args.image_index}.pkl'), 'wb') as file:
        pickle.dump(value, file)

print("Finished. Features loaded.")
