# CSCE556_Final_Project
 
Problem 4: node classification on Cora and Citeseer.

Baselines: DeepWalk (+ logistic regression) and a 2-layer GCN.

Metrics: accuracy and macro one-vs-rest AUC, mean +/- std over several seeds.

Setup:   pip install numpy pandas scikit-learn torch gensim

Run:     python node_classification.py

Output:  results.md
