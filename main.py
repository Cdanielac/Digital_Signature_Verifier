import torch
from Model.src.train import train_and_eval_resnet
# Ya no importamos transformaciones aquí

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_csv = "data/pares_train_2.csv"
    test_csv = "data/pares_test_2.csv"

    print("Iniciando entrenamiento...")

    # Llamamos a la función SIN pasarle las transformaciones, 
    # porque la función se encargará de crearlas internamente.
    roc_auc, eer, eer_threshold = train_and_eval_resnet(
        train_csv=train_csv,
        test_csv=test_csv,
        device=device,
        epochs=20, 
        batch_size=16 
    )
    print(f"Entrenamiento finalizado. AUC: {roc_auc:.4f}, EER: {eer:.4f}")