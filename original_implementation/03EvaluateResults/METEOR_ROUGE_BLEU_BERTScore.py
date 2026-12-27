import json
from nltk.translate.meteor_score import meteor_score
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge
from bert_score import score as bert_score


file_path = 'Evaluation_metrics/model_output/seed105_clampstep0_step2000_modelsteps200000.txt'
print("Evaluate result: ", file_path.split('/')[-1])

data = []
with open(file_path, 'r', encoding='utf-8') as file:
    for line in file:
        line = line.strip()
        if line:
            entry = json.loads(line)
            data.append(entry)

bleu_scorer = Bleu(1)
cider_scorer = Cider()
rouge_scorer = Rouge()

predictions = []
references = []

for entry in data:
    predicted_answer = entry['predicted_answer'].replace("[CLS]", "").replace("[SEP]", "").strip()
    actual_answer = entry['actual_answer'].replace("[CLS]", "").replace("[SEP]", "").strip()
    
    predictions.append(predicted_answer)
    references.append([actual_answer])

# Calculate BLEU
bleu_scores, _ = bleu_scorer.compute_score({i: references[i] for i in range(len(references))},
                                           {i: [predictions[i]] for i in range(len(predictions))})
average_bleu = bleu_scores[0]  # BLEU-1

# Calculate METEOR using NLTK
meteor_scores = [meteor_score([[references[i][0]]], [predictions[i]]) for i in range(len(predictions))]
average_meteor = sum(meteor_scores) / len(meteor_scores)

# Calculate ROUGE
rouge_score, _ = rouge_scorer.compute_score({i: references[i] for i in range(len(references))},
                                            {i: [predictions[i]] for i in range(len(predictions))})
average_rouge = rouge_score

# Calculate BERTScore
P, R, F1 = bert_score(predictions, [ref[0] for ref in references], lang='en', verbose=True)
average_bertscore = F1.mean().item()

print(f"BLEU-1 Average Score: {average_bleu:.2f}")
print(f"METEOR Average Score: {average_meteor:.2f}")
print(f"ROUGE Average Score: {average_rouge:.2f}")
print(f"BERTScore Average F1: {average_bertscore:.4f}")