This model predicts the tags associated to a Codeforces algorithmic problem.

## Installing the environment

To run the model on some new example, use Python3 and create a new virtual environment. On Linux run the following

```
python3 -m venv .venv
source .venv/bin/activate
```

Then install the required libraries 
```
pip install -r requirements.txt
```

## Usage

### Inference

To use the model on some new examples. Run

```
python model.py predict --data examples --model model --out preds.jsonl
```
The program expects a directory `examples` containing one `.json` file per problem on which tags will be predicted. The results are then saved in `preds.jsonl`.

### Training and evaluation
To train or evaluate the model run :
```
python model.py train --data problems --out my-model
python model.py evaluate --data problems --out eval-results
```

`train` fits the network on roughly 80% of the problems and selects one classification threshold per tag on the remaining problems to maximize the per-class F1 score. 
`evaluate` uses five fold cross-validation to evaluate the performance of the algorithm. The output directory contains the scores and predicted tags on some held-out problems in `predictions.csv`, validation cutoffs in `thresholds.csv` and some metrics in `metrics.json`.

If the embeddings of the dataset problems have already been computed, they can be passed by using `--cache embeddings` where `embeddings` is a directory containing two files `notes.npz` and `code.npz` storing the embedding of the code and description of each solution.

## Model

The general architecture is as follows :

 - Frozen `sentence-transformers/all-MiniLM-L6-v2` and `microsoft/codebert-base` embedding models encode the statement and solution to the problems. Inputs exceeding the context length of the models are cut into several windows which are themselves embedded. The final encoding is then given by the average of the window embeddings. Those embeddings should capture the general semantic information contained in both the code and the problem statement.

 - A TF-IDF vectorizer also encodes the code and the problem statement. The most relevant terms for each tag(as measured by the chi² test) are then selected. This is used to capture some additional information about the dataset at the word level, e.g. if a problem statement contains the words "Alice", "Bob" or "wins" we can be confindent that "games" would be agood tag for the problem.

Those two encodings are then projected to a lower dimensional space using two MLPs. A final MLP takes as input those projected embeddings and the difficulty field and outputs scores for each tag.
