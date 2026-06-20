import torch
import numpy as np
import optuna
import matplotlib.pyplot as plt
import os
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset, random_split
from models.cnn_regressor import CNNRegressor
optuna.logging.set_verbosity(optuna.logging.WARNING)

def objective(trial, train_loader, val_loader):
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    num_epochs = trial.suggest_int("num_epochs", 15, 30)

    model = CNNRegressor()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    for epoch in range(num_epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = loss_fn(pred, y_batch)
            loss.backward()
            optimizer.step()

    val_loss = 0.0
    model.eval()
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            pred = model(X_batch)
            val_loss += loss_fn(pred, y_batch).item()
    return val_loss / len(val_loader)

def train_and_test(task_name):
    data = np.load(f"datasets/{task_name}.npz")
    X, y = data["X"], data["y"]
    X_tensor = torch.tensor(X).unsqueeze(1).float()
    y_tensor = torch.tensor(y).float()

    results = {}
    sizes = [200, 400, 800]
    summary_records = []

    for size in sizes:
        print(f"\n Görev: {task_name} | Eğitim Verisi Boyutu: {size}")

        train_dataset = TensorDataset(X_tensor[:size], y_tensor[:size])
        test_dataset = TensorDataset(X_tensor[-200:], y_tensor[-200:])

        val_size = int(0.1 * len(train_dataset))
        train_size = len(train_dataset) - val_size
        train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32)
        test_loader = DataLoader(test_dataset, batch_size=32)

        print("---- Hiperparametre optimizasyonu başlatılıyor (Optuna, 10 deneme)...")
        study = optuna.create_study(direction="minimize")
        def wrapped_objective(trial):
            result = objective(trial, train_loader, val_loader)
            print(f"    --> Deneme {trial.number + 1}: MSE = {result:.5f} | lr = {trial.params['lr']:.5e}, batch = {trial.params['batch_size']}, epoch = {trial.params['num_epochs']}")
            return result

        study.optimize(wrapped_objective, n_trials=10)

        best_params = study.best_params
        print(f"\n\n*** En iyi hiperparametreler bulundu: {best_params}")

        model = CNNRegressor()
        optimizer = torch.optim.Adam(model.parameters(), lr=best_params["lr"])
        train_loader = DataLoader(train_dataset, batch_size=best_params["batch_size"], shuffle=True)

        train_losses, val_losses = [], []

        print("*** Model eğitimi başlıyor...")
        for epoch in range(best_params["num_epochs"]):
            model.train()
            epoch_loss = 0.0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                pred = model(X_batch)
                loss = torch.nn.MSELoss()(pred, y_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            train_losses.append(epoch_loss / len(train_loader))

            model.eval()
            val_epoch_loss = 0.0
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    val_epoch_loss += torch.nn.MSELoss()(model(X_batch), y_batch).item()
            val_losses.append(val_epoch_loss / len(val_loader))

        print("*** Eğitim ve doğrulama kayıpları grafiğe döküldü.")
        plt.plot(train_losses, label="Eğitim Kayıp")
        plt.plot(val_losses, label="Doğrulama Kayıp")
        plt.title(f"Kayıp Grafiği - {task_name} ({size})")
        plt.legend()
        os.makedirs("results", exist_ok=True)
        #plt.savefig(f"results/{task_name}_{size}_loss.png")
        plt.close()

        X_test, y_test = [], []
        for X_batch, y_batch in test_loader:
            X_test.append(X_batch)
            y_test.append(y_batch)
        X_test = torch.cat(X_test, dim=0)
        y_test = torch.cat(y_test, dim=0)

        with torch.no_grad():
            test_pred = model(X_test)
            mse = torch.nn.MSELoss()(test_pred, y_test).item()
            mae = torch.nn.L1Loss()(test_pred, y_test).item()

        print("*** İlk 50 örnek için tahmin ve gerçek karşılaştırma grafiği hazırlandı.")
        plt.plot(y_test.numpy()[:50], label="Gerçek")
        plt.plot(test_pred.numpy()[:50], label="Tahmin")
        plt.title(f"Tahmin vs Gerçek - {task_name} ({size})")
        plt.legend()
        #plt.savefig(f"results/{task_name}_{size}_pred.png")
        plt.close()

        print("*** En iyi ve en kötü tahmin edilen örnekler görselleştiriliyor.")
        errors = torch.abs(test_pred - y_test).squeeze()
        worst_idx = torch.topk(errors, 5).indices
        best_idx = torch.topk(-errors, 5).indices

        for idx, group, color in [(worst_idx, "Yanlis", "r"), (best_idx, "Dogru", "g")]:
            for i in idx:
                mat = X_test[i].squeeze().numpy()
                plt.imshow(mat, cmap="gray")
                plt.title(f"{group} Tahmin: {test_pred[i].item():.2f} | Gerçek: {y_test[i].item():.2f}")
                #plt.savefig(f"results/{task_name}_{size}_{group}_{i}.png")
                plt.close()

        results[size] = {"MSE": mse, "MAE": mae, "Params": best_params}
        summary_records.append({"Görev": task_name, "Egitim_Boyutu": size, "MSE": mse, "MAE": mae})

        print(f"*** Test Sonucu | MSE: {mse:.4f} | MAE: {mae:.4f}")

    with open(f"results/{task_name}_results.txt", "w") as f:
        for size, res in results.items():
            f.write(f"Eğitim Boyutu: {size}\n")
            f.write(f"MSE: {res['MSE']:.4f}, MAE: {res['MAE']:.4f}\n")
            f.write(f"Parametreler: {res['Params']}\n\n")

    return summary_records

if __name__ == "__main__":
    tasks = ["TaskA", "TaskB", "TaskC", "TaskD", "TaskE"]
    all_summaries = []
    for task in tasks:
        print(f"\n--------------- Görev başlatılıyor: {task} ----------------")
        summary = train_and_test(task)
        all_summaries.extend(summary)
        print(f"----------------------- Görev tamamlandı: {task} -------------------------\n")

    df = pd.DataFrame(all_summaries)
    df.to_csv("results/ozet_sonuclar.csv", index=False)

    plt.figure(figsize=(10, 5))
    for task in tasks:
        subset = df[df["Görev"] == task]
        plt.plot(subset["Egitim_Boyutu"], subset["MAE"], label=f"{task} MAE")
    plt.xlabel("Eğitim Verisi Sayısı")
    plt.ylabel("Ortalama Mutlak Hata (MAE)")
    plt.title("Tüm Görevler İçin MAE Karşılaştırması")
    plt.legend()
    #plt.savefig("results/toplu_mae.png")
    plt.close()

    #print("\n Tüm görevlerin sonuç özeti ve grafikler 'results/' klasörüne kaydedildi.")
