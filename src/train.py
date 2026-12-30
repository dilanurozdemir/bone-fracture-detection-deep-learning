import argparse, copy, time
from pathlib import Path
import torch
from torch import nn, optim
import pandas as pd
import matplotlib.pyplot as plt
from .preprocessing import seed_everything, split_data, loaders
from .model import build_model, MODEL_NAMES
from .evaluate import evaluate

def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=10, model_name="model"):
    device = next(model.parameters()).device
    best_model_wts = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    print(f"\n--> {model_name} Eğitimi Başlatıldı...")
    start_time = time.time()

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        train_corrects = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device).float().unsqueeze(1)

            # İleri yayılım, kayıp, geri yayılım ve ağırlık güncellemesi
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)
            preds = (torch.sigmoid(outputs) >= 0.5).float()
            train_corrects += torch.sum(preds == labels)

        epoch_train_loss = train_loss / len(train_loader.dataset)
        epoch_train_acc = (train_corrects.double() / len(train_loader.dataset)).item()

        # Doğrulama (Validation)
        model.eval()
        val_loss = 0.0
        val_corrects = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device).float().unsqueeze(1)

                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)

                preds = (torch.sigmoid(outputs) >= 0.5).float()
                val_corrects += torch.sum(preds == labels)

        epoch_val_loss = val_loss / len(val_loader.dataset)
        epoch_val_acc = (val_corrects.double() / len(val_loader.dataset)).item()

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_acc"].append(epoch_val_acc)

        print(f"Epoch {epoch+1:02d}/{num_epochs:02d} | Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.4f} | Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.4f}")

        # En düşük doğrulama kaybına sahip ağırlıkları sakla
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_wts = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_model_wts)
    return model, history

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True)
    p.add_argument('--model',choices=MODEL_NAMES,default='resnet50')
    p.add_argument('--experiment',choices=['single','hyperparameters','ablation'],default='single')
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    splits=split_data(a.data)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out=Path('results/reproduced'); out.mkdir(parents=True,exist_ok=True)
    Path('models/retrained').mkdir(parents=True,exist_ok=True)
    configs=[(a.model,a.model,.0001 if a.model.endswith('_finetuned') else .001,.4,32,True,5 if a.model.endswith('_finetuned') else 10)]
    if a.experiment=='hyperparameters':
        configs=[(label,'resnet50',lr,drop,batch,True,5) for label,lr,drop,batch in [
            ('baseline',.001,.4,32),('lr_0001',.0001,.4,32),('lr_00001',.00001,.4,32),
            ('dropout_02',.001,.2,32),('dropout_05',.001,.5,32),('batch16',.001,.4,16),('batch64',.001,.4,64)]]
    elif a.experiment=='ablation':
        configs=[(label,'resnet50',.001,drop,32,aug,10) for label,drop,aug in [('reference',.4,True),('no_augmentation',.4,False),('no_dropout',0,True)]]
    results=[]
    for label,name,lr,drop,batch,aug,epochs in configs:
        seed_everything()
        generator=torch.Generator().manual_seed(42) if a.experiment=='ablation' else None
        tr,va,te=loaders(splits,batch,aug,a.workers,generator)
        model=build_model(name,drop).to(device)
        optimizer=optim.Adam([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=.0001)
        model,history=train_model(model,tr,va,nn.BCEWithLogitsLoss(),optimizer,epochs,label)
        pd.DataFrame(history).to_csv(out/f'{label}_history.csv',index=False)
        fig,ax=plt.subplots(); ax.plot(history['train_loss'],label='train'); ax.plot(history['val_loss'],label='validation'); ax.legend(); fig.savefig(out/f'{label}_loss.png'); plt.close(fig)
        result=evaluate(model,te if a.experiment=='single' else va,label,out)
        result['Best Val Loss']=min(history['val_loss']); results.append(result)
        if a.experiment=='single': torch.save(model.state_dict(),f'models/retrained/{name}.pth')
    pd.DataFrame(results).to_csv(out/f'{a.experiment}_metrics.csv',index=False)
if __name__=='__main__': main()
