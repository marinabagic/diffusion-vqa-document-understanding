from sentence_transformers import SentenceTransformer, util
import json


file_path = '02TrainSample/diffuseq/checkpoint_models/testing_output/ema_0.9999_280000.pt.samples/seed105_clampstep0_step2000_modelsteps280000.json'

print("Evaluate result: ", file_path.split('/')[-1])

data = []
with open(file_path, 'r', encoding='utf-8') as file:
    for line in file:
        line = line.strip()
        if line:
            entry = json.loads(line)
            data.append(entry)


# Load pre-trained SBERT model
model_SBERT = SentenceTransformer('paraphrase-MiniLM-L6-v2')

# Load the RoBERTa model fine-tuned on STS tasks
model_RoBERTa = SentenceTransformer('stsb-roberta-large')

def sbert_similarity(predicted, actual):
    embeddings = model_SBERT.encode([predicted, actual])
    return util.pytorch_cos_sim(embeddings[0], embeddings[1]).item()

def roberta_similarity(predicted, actual):
    embeddings = model_RoBERTa.encode([predicted, actual])
    return util.pytorch_cos_sim(embeddings[0], embeddings[1]).item()


print("--------SBERT--------\n")

total = 0
similarity_total = 0

# Iterate through each prediction and actual answer
for entry in data:
    predicted_answer = entry['predicted_answer'].replace("[CLS]", "").replace("[SEP]", "").strip()
    actual_answer = entry['actual_answer'].replace("[CLS]", "").replace("[SEP]", "").strip()

    similarity = sbert_similarity(predicted_answer, actual_answer)
    similarity_total += similarity
    total += 1
    
    # if total < 20:
    #     print(f"Predicted answer: {predicted_answer:<20} Actual answer: {actual_answer:<20} Similarity: {similarity:.4f}\t Filename: {entry['question'].split(';')[0]}   Question: {entry['question'].split(';')[1]}\n")
    # else:
    #     break

average_similarity = similarity_total / total  

print(f"SBERT Average Similarity: {average_similarity:.2f}")


print("\n--------RoBERTa--------\n")

total = 0
similarity_total = 0

# Iterate through each prediction and actual answer
for entry in data:
    predicted_answer = entry['predicted_answer'].replace("[CLS]", "").replace("[SEP]", "").strip()
    actual_answer = entry['actual_answer'].replace("[CLS]", "").replace("[SEP]", "").strip()

    similarity = roberta_similarity(predicted_answer, actual_answer)
    similarity_total += similarity
    total += 1

    # if total < 20:
    #     print(f"Predicted answer: {predicted_answer:<20} Actual answer: {actual_answer:<20} Similarity: {similarity:.4f}\t Filename: {entry['question'].split(';')[0]}   Question: {entry['question'].split(';')[1]}\n")
    # else:
    #     break

average_similarity = similarity_total / total

print(f"RoBERTa Average Similarity: {average_similarity:.2f}")
