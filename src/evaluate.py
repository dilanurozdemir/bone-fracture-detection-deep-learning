import argparse
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
from .preprocessing import split_data, loaders, class_names
from .model import load_model, MODEL_NAMES

def evaluate(model, loader, name, output=None):
    model.eval()
    device = next(model.parameters()).device
    y, scores = [], []
    with torch.no_grad():
        for x, labels in loader:
            scores.extend(torch.sigmoid(model(x.to(device))).cpu().numpy().reshape(-1))
            y.extend(labels.numpy())
    pred = np.asarray(scores)>=.5
    result = dict(Model=name, Accuracy=accuracy_score(y,pred), Precision=precision_score(y,pred,zero_division=0),
        Recall=recall_score(y,pred,zero_division=0), F1=f1_score(y,pred,zero_division=0), AUC=roc_auc_score(y,scores))
    if output:
        output = Path(output); output.mkdir(parents=True,exist_ok=True)
        fig, ax = plt.subplots()
        sns.heatmap(confusion_matrix(y,pred,labels=[0,1]),annot=True,fmt='d',cmap='Blues',xticklabels=class_names,yticklabels=class_names,ax=ax)
        ax.set(xlabel='Predicted',ylabel='Actual',title=name)
        fig.savefig(output/f'{name}_confusion.png',dpi=200); plt.close(fig)
        fpr,tpr,_=roc_curve(y,scores)
        fig,ax=plt.subplots(); ax.plot(fpr,tpr,label=f"AUC={result['AUC']:.4f}"); ax.plot([0,1],[0,1],'--'); ax.legend()
        ax.set(xlabel='FPR',ylabel='TPR'); fig.savefig(output/f'{name}_roc.png',dpi=200); plt.close(fig)
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--model',choices=MODEL_NAMES,required=True); p.add_argument('--weights',required=True); p.add_argument('--workers',type=int,default=2)
    a=p.parse_args(); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=load_model(a.model,a.weights,device)
    result=evaluate(model,loaders(split_data(a.data),workers=a.workers)[2],a.model,'results/reproduced')
    print(result); pd.DataFrame([result]).to_csv(f'results/reproduced/{a.model}_metrics.csv',index=False)
if __name__=='__main__': main()
