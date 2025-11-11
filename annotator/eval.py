import pandas as pd
import numpy as np
from sklearn.metrics import classification_report

bias_dimensions = [
    "hate speech",
    "linguistic bias",
    "text-level context bias",
    "political bias",
    "racial bias",
    "gender bias",
]
# note = "CU_conf0.2_4o_mini_newHS"
# mistakes_path = "./save/" + note + "_mistakes.npz"
# mistakes = np.load(mistakes_path, allow_pickle=True)
# data = mistakes['data'].item()

# for bias in data.keys():
#     print(f"{bias} -- {len(data[bias]['predictions'])}")


# bias to check:
# target_bias = "hate speech"
# print(data[target_bias]['texts'])
# print(data[target_bias]["predictions"])


youtube_note = "annotation_youtube-4omini-0.2conf"
reddit_note = "annotation-4omini-0.2conf"

youtube_path = "/home/yifan40/Multidimensional-MB/data/youtube_data/youtube_full(Dec24).csv"
reddit_path = "/home/yifan40/Multidimensional-MB/data/reddit_data/full_dataset(Dec23).csv"


def load_predictions(note, data_path):
    print("=====================================")
    results_path = "./save/" + note+ "_predictions.npz"
    results = np.load(results_path, allow_pickle=True)
    data = results['data'].item()
    annotated_df = pd.read_csv(data_path, lineterminator='\n')
    print(data.keys())
    print(annotated_df.columns)


    # interate through annotated_df and update the bias columns
    for idx in range(len(annotated_df)):
        # find prediction corresponds to the id
        target_id = annotated_df.loc[idx, "id"]
        if target_id in data['ids']:
            index = np.where(data['ids'] == target_id)[0][0]
            bias_preds = data['predictions'][index]
            for i, bias in enumerate(bias_dimensions):
                annotated_df.loc[idx, bias] = bias_preds[i]
        

    print(annotated_df.head())
    # count -1 rows in hate speech
    print(len([x for x in annotated_df["hate speech"] if x == -1])/len(annotated_df))
    print(f"human annotated: {len([x for x in annotated_df['hate speech'] if x == -1])} out of {len(annotated_df)}")
    print(f"human_ratio: {len([x for x in annotated_df['hate speech'] if x == -1])/len(annotated_df)}")

    # count 1 rows in all bias dimensions
    for bias in bias_dimensions:
        print(f"{bias}: {len([x for x in annotated_df[bias] if x == 1])}")
    
    if "Unnamed: 0" in annotated_df.columns:
        annotated_df = annotated_df.drop(columns=["Unnamed: 0"])

    # extract the -1 rows to a new dataframe
    negative_df = annotated_df[annotated_df["hate speech"] == -1]
    print("Negative samples:")
    print(negative_df.head())
    print(len(negative_df))


    # check per domain samples for non-negative samples
    non_negative_df = annotated_df[annotated_df["hate speech"] != -1]
    print("Non-negative samples:")
    for domain in non_negative_df["domain"].unique():
        domain_df = non_negative_df[non_negative_df["domain"] == domain]
        print(f"Domain: {domain}")
        print(len(domain_df))

    print("All samples:")
    for domain in annotated_df["domain"].unique():
        domain_df = annotated_df[annotated_df["domain"] == domain]
        print(f"Domain: {domain}")
        print(len(domain_df))
    # saved the negative samples
    # negative_df.to_csv(f"/home/yifan40/Multidimensional-MB/data/youtube_data/youtube_human_annotation.csv")

    return annotated_df


def eval_note(note):
    print(f"===================={note}====================")
    anno_path = "/home/yifan40/Multidimensional-MB/data/reddit_data/reddit_manual.csv"
    results_path = "./save/" + note + "_predictions.npz"
    results = np.load(results_path, allow_pickle=True)
    data = results['data'].item()
    preds = data['predictions']

    # order by id
    preds = np.asarray([x for _, x in sorted(zip(data['ids'], preds))])

    # annotated_df = pd.read_csv(anno_path, lineterminator='\n')
    annotated_df = pd.read_csv("/home/yifan40/Multidimensional-MB/data/reddit_data/reddit_manual.csv")
    annotated_corrected = pd.read_csv("/home/yifan40/Multidimensional-MB/data/eval_dataset(Dec 23) - Corrections.csv")
    for idx in annotated_corrected["id"]:
        for bias in bias_dimensions:
            corrected_value = annotated_corrected.loc[annotated_corrected["id"] == idx, bias].values[0]
            annotated_df.loc[annotated_df["id"] == idx, bias] = corrected_value

    # save the corrected annotations
    # annotated_df.to_csv("/home/yifan40/Multidimensional-MB/data/reddit_data/reddit_manual_corrected.csv")

    y_preds = []
    added_human_annotated = 0
    for idx in annotated_df['id']:
        if idx not in data['ids']:
            data['ids'] = np.append(data['ids'], [idx])
            temp_preds = annotated_df[annotated_df['id'] == idx][bias_dimensions].values[0]
            added_human_annotated += 1
            # append along axis 0 (rows) for the new predictions
            # data['predictions'] = np.append(data['predictions'], [temp_preds], axis=0)
            # data['predictions'] = np.append(data['predictions'], [preds], axis=0)
            y_preds.append(temp_preds)
        else:
            y_preds.append(data['predictions'][np.where(data['ids'] == idx)[0][0]])
    y_preds = np.asarray(y_preds)
    y_trues = annotated_df[bias_dimensions].values

    # random correction
    # correction_ratio = 0.12
    # correction_ids = np.random.choice(len(y_preds), int(len(y_preds) * correction_ratio), replace=False)
    # y_preds[correction_ids] = y_trues[correction_ids]


    f1s = []
    precision = []
    recall = []
    accs = []
    print(added_human_annotated)

    mistakes_by_bias = {}
    for idx, bias in enumerate(bias_dimensions):
        bias_preds = y_preds[:, idx]
        bias_trues = y_trues[:, idx]
        # y_pred = [x[idx] for x in data['predictions']]
        # y_true = np.asarray(annotated_df[bias])
        macro_f1 = classification_report(bias_trues, bias_preds, output_dict=True)['macro avg']
        acc = classification_report(bias_trues, bias_preds, output_dict=True)['accuracy']

        mis_mask = (bias_preds != bias_trues)
        mis_idx = np.where(mis_mask)[0]
        mistakes_by_bias[bias] = mis_idx.tolist()

        cols = [c for c in ['id', 'textDisplay', 'text', 'publishedAt'] if c in annotated_df.columns]
        details = annotated_df.iloc[mis_idx][cols].copy()
        details['true_label'] = bias_trues[mis_idx]
        details['pred_label'] = bias_preds[mis_idx]

        print(details.head(10).to_string(index=False))  # show first 10 examples

        # Optional: Save all mistakes for this bias
        details.to_csv(f"mistakes_{bias}.csv", index=False)

        print(f"==================={bias}===================")
        print(macro_f1)
        accs.append(acc)
        f1s.append(macro_f1['f1-score'])
        precision.append(macro_f1['precision'])
        recall.append(macro_f1['recall'])

        # print corresponding idx for misclassified samples
    print(f"Average F1: {sum(f1s)/len(f1s)}")
    print(f"Average Precision: {sum(precision)/len(precision)}")
    print(f"Average Recall: {sum(recall)/len(recall)}")
    print(f"Average Accuracy: {sum(accs)/len(accs)}")

    # hate_preds = y_preds[:, -1]
    # hate_trues = y_trues[:, -1]
    # for i in range(len(hate_preds)):
    #     if hate_preds[i] != hate_trues[i]:
    #         print(f"idx: {annotated_df['id'][i]}, pred: {hate_preds[i]}, true: {hate_trues[i]}")


# note = "C-0.1 noCU-[CoT, CoT-backward] HITL"
# Check confidence
# print("GEMINI")
# eval_note("C-0.1 noCU-[CoT, CoT-backward] HITL(flash)")
# eval_note("C-0.3 noCU-[CoT, CoT-backward] HITL(flash)")
# eval_note("C-0.5 CU-[CoT, CoT-backward] HITL(flash)")
# eval_note("C-0.7 CU-[CoT, CoT-backward] HITL(flash)")



# print("GPT4")
# eval_note("C-0.1 CU-[CoT, CoT-backward] HITL(GPT4o-mini)")
eval_note("C-0.3 CU-[CoT, CoT-backward] HITL(GPT4o-mini)")
# eval_note("C-0.5 CU-[CoT, CoT-backward] HITL(GPT4o-mini)")
# eval_note("C-0.7 CU-[CoT, CoT-backward] HITL(GPT4o-mini)")

# Ablation

# eval_note("baseline noCU-[CoT, CoT-backward] aggregation")
# eval_note("baseline noCU-[CoT, CoT-backward] HITL")
# eval_note("baseline CU-[CoT, CoT-backward] aggregation")


# mistakes_path = "./save/GEMINI-C-0.1 noCU-[CoT, CoT-backward] HITL_mistakes.npz"
# mistakes = np.load(mistakes_path, allow_pickle=True)
# data = mistakes['data'].item()
# print(data)


# eval_note("2wayCheck-deter-500train")
# eval_note("noCU-2wayCheck-deter-500train")
# eval_note("baseline zero-shot")
# eval_note("baseline-CoT")
# eval_note("baseline-GeminiZero-shot")
# eval_note("baseline-GeminiCoT")

# load_predictions(youtube_note, youtube_path)
# load_predictions(reddit_note, reddit_path)


# Gemini
# eval_note("C-0.1 noCU-[CoT, CoT-backward] HITL(flash)")
# eval_note("C-0.3 noCU-[CoT, CoT-backward] HITL(flash)")
# eval_note("C-0.5 noCU-[CoT, CoT-backward] HITL(flash)")
# eval_note("C-0.7 noCU-[CoT, CoT-backward] HITL(flash)")



# categories = ["C-0.1", "C-0.3", "C-0.5", "C-0.7"]
# categories_cleaned = ["0.1", "0.3", "0.5", "0.7"]
# average_f1 = [0.882944033948803, 0.839390723120721, 0.7943514122369955, 0.777249828766681]
# average_precision = [0.8859816040181027, 0.8282617059063485, 0.7794787514613756, 0.7687561773888513]
# average_recall = [0.8934106412338031, 0.8730973147799633, 0.8512101911926786, 0.8324400813218399]
# uncertain_ratios = [0.3112, 0.2595, 0.1713, 0.1674]