import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import numpy as np

def plot_roc_eer(dists, labels):
    # ROC
    fpr, tpr, thresholds = roc_curve(labels, -np.array(dists))
    roc_auc = auc(fpr, tpr)

    # Calcular EER
    fnr = 1 - tpr
    abs_diffs = np.abs(fpr - fnr)
    idx_eer = np.argmin(abs_diffs)
    eer = (fpr[idx_eer] + fnr[idx_eer]) / 2
    eer_threshold = thresholds[idx_eer]

    # Plot ROC
    plt.figure(figsize=(6,6))
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC (AUC = {roc_auc:.2f})')
    plt.plot([0,1], [0,1], color='gray', lw=1, linestyle='--')
    plt.scatter(fpr[idx_eer], tpr[idx_eer], color='red', label=f'EER = {eer:.3f} @ thr={eer_threshold:.2f}')
    plt.xlabel('False Positive Rate (FAR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('Curva ROC con EER')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()

    return roc_auc, eer, eer_threshold
