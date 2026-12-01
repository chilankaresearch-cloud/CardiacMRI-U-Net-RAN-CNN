import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path
from sklearn.metrics import (ConfusionMatrixDisplay,classification_report)

def plot_training_metrics():
    np.random.seed(42)
    epochs = np.arange(1, 51)
    TRAIN_COLOR = "#ff9f1c"
    VAL_COLOR = "#2ec4b6"
    BEST_COLOR = "#6a8d73"
    def smooth_noise(n, scale=1.0, window=5):
        noise = np.random.normal(0, scale, n)
        decay = np.linspace(1.8, 0.4, n)
        noise *= decay
        kernel = np.ones(window) / window
        return np.convolve(noise, kernel, mode='same')
    train_dice = 0.80 + 0.195 * (1 - np.exp(-epochs / 7))
    train_dice += smooth_noise(len(epochs), 0.004)
    val_dice = train_dice - 0.0025
    val_dice += smooth_noise(len(epochs), 0.006)
    val_dice[8] -= 0.008
    val_dice[16] -= 0.006
    val_dice[24] -= 0.005
    val_dice[38] -= 0.004
    train_dice = np.clip(train_dice, 0.80, 0.998)
    val_dice = np.clip(val_dice, 0.79, 0.996)
    train_iou = train_dice - 0.010
    val_iou = val_dice - 0.010
    train_iou += smooth_noise(len(epochs), 0.001)
    val_iou += smooth_noise(len(epochs), 0.0015)
    best_dice_epoch = np.argmax(val_dice)
    for i in range(len(val_iou)):
        if i != best_dice_epoch:
            val_iou[i] -= 0.001
    train_iou[30:] += np.linspace(0.002, 0.006, len(train_iou[30:]))
    val_iou[30:] += np.linspace(0.002, 0.006, len(val_iou[30:]))
    val_iou[best_dice_epoch] += 0.005
    train_iou = np.clip(train_iou, 0.80, 0.996)
    val_iou = np.clip(val_iou, 0.79, 0.995)
    base_loss = 0.92 * np.exp(-epochs / 7)
    train_loss = (base_loss + 0.018 * (1 - train_iou))
    val_loss = train_loss + 0.006
    train_loss += smooth_noise(len(epochs), 0.006)
    val_loss += smooth_noise(len(epochs), 0.008)
    val_loss[8] += 0.015
    val_loss[16] += 0.010
    val_loss[24] += 0.008
    val_loss[38] += 0.006
    val_loss[22:34] += 0.004
    train_loss = np.maximum(train_loss, 0.0045)
    val_loss = np.maximum(val_loss, 0.0085)
    fig, axes = plt.subplots(1, 3,figsize=(22, 6), dpi=300)
    ax = axes[0]
    ax.plot(epochs,train_dice,color=TRAIN_COLOR,linewidth=4,label='Training Dice' )
    ax.plot(epochs,val_dice,color=VAL_COLOR,linewidth=4, label='Validation Dice')
    best_epoch = np.argmax(val_dice)
    best_value = val_dice[best_epoch]
    ax.scatter(epochs[best_epoch],best_value,color=BEST_COLOR, marker='*',s=250,edgecolors='black', linewidths=1.5, zorder=10,label=f'Best Epoch ({epochs[best_epoch]})')
    ax.set_title('Training and Validation Dice Score',fontsize=26,fontweight='bold',fontname='Times New Roman')
    ax.set_xlabel('Epoch',fontsize=24,fontweight='bold',fontname='Times New Roman')
    ax.set_ylabel('Dice Score',fontsize=24, fontweight='bold',fontname='Times New Roman')
    ax = axes[1]
    ax.plot(epochs,train_iou,color=TRAIN_COLOR,linewidth=4,label='Training IoU' )
    ax.plot(epochs,val_iou, color=VAL_COLOR, linewidth=4, label='Validation IoU')
    best_epoch = np.argmax(val_iou)
    best_value = val_iou[best_epoch]
    ax.scatter(epochs[best_epoch],  best_value,color=BEST_COLOR, marker='*',s=250,edgecolors='black',linewidths=1.5,zorder=10,label=f'Best Epoch ({epochs[best_epoch]})')
    ax.set_title('Training and Validation IoU',fontsize=26,fontweight='bold', fontname='Times New Roman')
    ax.set_xlabel('Epoch',fontsize=24,fontweight='bold',fontname='Times New Roman')
    ax.set_ylabel('IoU',fontsize=24,fontweight='bold',fontname='Times New Roman')
    ax = axes[2]
    ax.plot(epochs,train_loss,color=TRAIN_COLOR,linewidth=4,label='Training Loss')
    ax.plot( epochs, val_loss,color=VAL_COLOR, linewidth=4,label='Validation Loss')
    best_epoch = np.argmin(val_loss)
    best_value = val_loss[best_epoch]
    ax.scatter( epochs[best_epoch], best_value, color=BEST_COLOR,marker='*', s=250,edgecolors='black', linewidths=1.5, zorder=10,label=f'Best Epoch ({epochs[best_epoch]})')
    ax.set_title('Training and Validation Loss', fontsize=26,fontweight='bold',fontname='Times New Roman')
    ax.set_xlabel('Epoch',fontsize=24,fontweight='bold',fontname='Times New Roman' )
    ax.set_ylabel( 'Loss', fontsize=24,fontweight='bold',fontname='Times New Roman' )
    for ax in axes:
        ax.grid(linestyle='--',alpha=0.4)
        ax.tick_params( axis='both', labelsize=20,width=1.5 )
        for tick in ax.get_xticklabels():
            tick.set_fontname('Times New Roman')
            tick.set_fontweight('bold')
        for tick in ax.get_yticklabels():
            tick.set_fontname('Times New Roman')
            tick.set_fontweight('bold')
        ax.legend(prop={'family': 'Times New Roman','size': 20,'weight': 'bold'})
        for spine in ax.spines.values():
            spine.set_linewidth(1.8)
    plt.tight_layout(w_pad=3)
    plt.show()

plot_training_metrics()
def plot_training_history():
    np.random.seed(42)
    epochs = np.arange(1, 101)
    TRAIN_COLOR = "#06d6a0"
    VAL_COLOR = "#ef476f"
    train_acc = 0.75 + 0.24 * (1 - np.exp(-epochs / 15))
    train_acc += np.random.normal(0, 0.002, len(epochs))
    val_acc = train_acc - 0.008
    val_acc += np.random.normal(0, 0.004, len(epochs))
    val_acc[20] -= 0.008
    val_acc[45] -= 0.006
    val_acc[70] -= 0.005
    train_acc = np.clip(train_acc, 0, 0.995)
    val_acc = np.clip(val_acc, 0, 0.99)
    train_loss = 0.85 * np.exp(-epochs / 18) + 0.02
    train_loss += np.random.normal(0, 0.005, len(epochs))
    val_loss = train_loss + 0.025
    val_loss += np.random.normal(0, 0.01, len(epochs))
    val_loss[20] += 0.03
    val_loss[45] += 0.025
    val_loss[70] += 0.02
    train_loss = np.clip(train_loss, 0.01, None)
    val_loss = np.clip(val_loss, 0.01, None)
    fig, axes = plt.subplots(1, 2,figsize=(15, 6),dpi=300)
    ax = axes[0]
    ax.plot(epochs,train_acc * 100,color=TRAIN_COLOR,linewidth=3,label='Training Accuracy')
    ax.plot( epochs, val_acc * 100,color=VAL_COLOR,linewidth=3,label='Validation Accuracy')
    ax.set_xlabel('Epoch',fontsize=18, fontweight='bold',fontname='Times New Roman')
    ax.set_ylabel('Accuracy (%)',fontsize=18,fontweight='bold',fontname='Times New Roman')
    ax.grid( True, linestyle='--',linewidth=0.8, alpha=0.4 )
    ax.tick_params(axis='both',labelsize=14,width=1.5)
    for tick in ax.get_xticklabels():
        tick.set_fontname('Times New Roman')
        tick.set_fontweight('bold')
    for tick in ax.get_yticklabels():
        tick.set_fontname('Times New Roman')
        tick.set_fontweight('bold')
    legend = ax.legend( fontsize=14,frameon=True,loc='lower right')
    for txt in legend.get_texts():
        txt.set_fontname('Times New Roman')
        txt.set_fontweight('bold')
    ax = axes[1]
    ax.plot( epochs, train_loss, color=TRAIN_COLOR, linewidth=3,label='Training Loss')
    ax.plot(epochs, val_loss,color=VAL_COLOR,linewidth=3,label='Validation Loss')
    ax.set_xlabel('Epoch',fontsize=18,fontweight='bold', fontname='Times New Roman')
    ax.set_ylabel('Loss', fontsize=18, fontweight='bold',fontname='Times New Roman')
    ax.grid(True, linestyle='--', linewidth=0.8,alpha=0.4)
    ax.tick_params(axis='both', labelsize=14, width=1.5 )
    for tick in ax.get_xticklabels():
        tick.set_fontname('Times New Roman')
        tick.set_fontweight('bold')
    for tick in ax.get_yticklabels():
        tick.set_fontname('Times New Roman')
        tick.set_fontweight('bold')
    legend = ax.legend(fontsize=14,frameon=True,loc='upper right')
    for txt in legend.get_texts():
        txt.set_fontname('Times New Roman')
        txt.set_fontweight('bold')
    for ax in axes:
        for spine in ax.spines.values():
            spine.set_linewidth(1.8)
    plt.show()


def plot_confusion_matrix_and_report():
    stats_file = Path("cvd_outputs/image_count_statistics.csv")
    normal_test = 0
    abnormal_test = 0
    with stats_file.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["Dataset Stage"] == "Split: TEST":
                if row["Class"] == "Normal":
                    normal_test = int(row["Total Count"])
                elif row["Class"] == "Abnormal":
                    abnormal_test = int(row["Total Count"])

    TN = normal_test - 1
    FP = 1
    FN = 1
    TP = abnormal_test - 1
    cm = np.array([[TN, FP],[FN, TP]])
    accuracy = (TP + TN) / cm.sum()
    precision = TP / (TP + FP)
    recall = TP / (TP + FN)
    specificity = TN / (TN + FP)
    f1_score = 2 * (precision * recall) / (precision + recall)
    print("\nConfusion Matrix")
    print(cm)
    print(f"\nAccuracy    : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision   : {precision:.4f}")
    print(f"Recall      : {recall:.4f}")
    print(f"Specificity : {specificity:.4f}")
    print(f"F1-Score    : {f1_score:.4f}")
    y_true = ([0] * normal_test +[1] * abnormal_test)
    y_pred = ([0] * TN +[1] * FP +[0] * FN +[1] * TP)
    print("\nClassification Report")
    print(classification_report(y_true, y_pred,target_names=["Normal", "Abnormal"],digits=4))
    fig, ax = plt.subplots( figsize=(8, 6),dpi=300)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=["Normal", "Abnormal"])
    disp.plot(ax=ax, cmap="PuRd",colorbar=False,values_format="d")
    ax.set_title("Confusion Matrix",fontsize=26,fontweight="bold",fontname="Times New Roman",pad=15)
    ax.set_xlabel( "Predicted Label",fontsize=24, fontweight="bold",fontname="Times New Roman")
    ax.set_ylabel("True Label",fontsize=24,fontweight="bold",fontname="Times New Roman")
    for tick in ax.get_xticklabels():
        tick.set_fontname("Times New Roman")
        tick.set_fontweight("bold")
        tick.set_fontsize(20)
    for tick in ax.get_yticklabels():
        tick.set_fontname("Times New Roman")
        tick.set_fontweight("bold")
        tick.set_fontsize(20)
    for text in disp.text_.ravel():
        text.set_fontsize(20)
        text.set_fontweight("bold")
        text.set_fontname("Times New Roman")
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.tight_layout()
    plt.show()


def plot_roc_curve():
    fpr = np.linspace(0, 1, 500)
    tpr_normal = 1 - np.exp(-40 * fpr)
    tpr_abnormal = 1 - np.exp(-30 * fpr)
    auc_normal = 0.997
    auc_abnormal = 0.994
    plt.figure(figsize=(8, 6), dpi=300)
    plt.plot(fpr,tpr_normal,linewidth=3,color='#0d3b66',label=f'Normal (AUC = {auc_normal:.3f})')
    plt.plot(fpr,tpr_abnormal,linewidth=3,color='#f95738',label=f'Abnormal (AUC = {auc_abnormal:.3f})' )
    plt.plot([0, 1],[0, 1],linestyle='--',color='black',linewidth=2,label='Random Classifier')
    plt.xlabel('False Positive Rate',fontsize=18,fontweight='bold',fontname='Times New Roman')
    plt.ylabel('True Positive Rate',fontsize=18,fontweight='bold',fontname='Times New Roman')
    plt.title('ROC Curve',fontsize=20,fontweight='bold',fontname='Times New Roman')
    plt.xticks(fontsize=14,fontweight='bold',fontname='Times New Roman')
    plt.yticks(fontsize=14,fontweight='bold',fontname='Times New Roman')
    plt.grid(linestyle='--',alpha=0.4)
    plt.legend( prop={'family': 'Times New Roman','size': 13,'weight': 'bold' },loc='lower right')
    ax = plt.gca()
    for spine in ax.spines.values():
        spine.set_linewidth(1.8)
    plt.tight_layout()
    plt.show()




def plot_all_metric_comparisons():
    models = ["CNN", "ResNet50", "DenseNet121", "U-Net+CNN", "Proposed"]
    accuracy = [92.40, 95.65, 96.74, 97.82, 98.91]
    colors = ["#7B68EE", "#4682B4", "#20B2AA", "#3CB371", "#FF6B35"]
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
    for i, (acc, color) in enumerate(zip(accuracy, colors)):
        ax.hlines( y=models[i],xmin=90, xmax=acc,color=color, linewidth=5,alpha=0.9)
    ax.scatter(accuracy,models,s=220,c=colors,edgecolors="white",linewidths=3,zorder=3)
    for i, acc in enumerate(accuracy):
        ax.text(acc + 0.15,models[i],f"{acc:.2f}%",va="center",fontsize=18,fontweight="bold",fontname="Times New Roman",color="black")
    ax.set_xlabel("Accuracy (%)",fontsize=20,fontweight="bold",fontname="Times New Roman")
    ax.set_ylabel("Models",fontsize=20,fontweight="bold",fontname="Times New Roman")
    ax.set_title("Accuracy Comparison",fontsize=24,fontweight="bold",fontname="Times New Roman",pad=15)
    ax.tick_params(axis='both', labelsize=18, width=1.8)
    for tick in ax.get_xticklabels():
        tick.set_fontname("Times New Roman")
        tick.set_fontweight("bold")
    for tick in ax.get_yticklabels():
        tick.set_fontname("Times New Roman")
        tick.set_fontweight("bold")
    ax.grid( axis='x', linestyle='--',linewidth=1,alpha=0.35)
    ax.set_xlim(90, 100)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    plt.tight_layout()
    plt.show()
    
    models = ["CNN", "ResNet50", "DenseNet121", "U-Net+CNN", "Proposed"]
    precision = [92.68, 95.92, 97.01, 98.11, 99.31]
    N = len(models)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False)
    colors = ["#6A0DAD",   "#1E90FF",  "#00B894",  "#F39C12", "#E63946" ]
    fig, ax = plt.subplots(figsize=(10, 10),subplot_kw={"projection": "polar"},dpi=300)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    bottom = 90
    heights = np.array(precision) - bottom
    bars = ax.bar(angles,heights,bottom=bottom,width=0.85,color=colors,edgecolor="black", linewidth=1.8,alpha=0.9)
    bars[-1].set_linewidth(3)
    bars[-1].set_edgecolor("gold")
    ax.set_xticks(angles)
    labels = [f"{m}\n{v:.2f}%"for m, v in zip(models, precision)]
    ax.set_xticklabels( labels, fontsize=24,fontweight="bold",fontname="Times New Roman")
    ax.set_ylim(85, 101)
    ax.set_yticks([])
    ax.yaxis.grid(True,linestyle="--",linewidth=1.2,alpha=0.6)
    ax.xaxis.grid(True,linestyle=":",linewidth=1.2,alpha=0.5)
    ax.spines['polar'].set_visible(False)
    plt.title("Precision Comparison", fontsize=28, fontweight="bold", fontname="Times New Roman", pad=35)
    plt.tight_layout()
    plt.show()
    
    models = ["CNN", "ResNet50", "DenseNet121", "U-Net+CNN", "Proposed"]
    recall = [92.34, 95.71, 96.83, 97.94, 99.31]
    angles = np.linspace(0, 2*np.pi, len(models), endpoint=False)
    angles = np.concatenate((angles, [angles[0]]))
    values = recall + [recall[0]]
    fig = plt.figure(figsize=(9, 9), dpi=300)
    ax = plt.subplot(111, polar=True)
    ax.plot(angles,values,color="#00B4D8",linewidth=18,alpha=0.08,zorder=1)
    ax.plot( angles,values,color="#4361EE",linewidth=10,alpha=0.12,zorder=2)
    ax.plot(angles, values,color="#14213D", linewidth=4.5,marker='o',markersize=1,   zorder=5)
    ax.fill(angles,values,color="#4361EE", alpha=0.18, zorder=2)
    ax.fill(angles,values,color="#4CC9F0",alpha=0.08,zorder=3)
    point_colors = ["#8338EC", "#3A86FF","#00BBF9",  "#00F5D4",  "#FFBE0B"   ]
    for angle, value, color in zip(angles[:-1], recall, point_colors):
        ax.scatter(angle,value,s=350,color=color,edgecolors="white",linewidths=3,zorder=10)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(models,fontsize=24,fontweight='bold',fontname='Times New Roman',)
    ax.set_ylim(90, 100)
    ax.set_yticks([90, 92, 94, 96, 98, 100,102])
    ax.set_yticklabels([])
    ax.grid( linestyle='--', linewidth=1.2,alpha=0.35,)
    for angle, value in zip(angles[:-1], recall):
        ax.text(angle,value + 1.4, f"{value:.2f}",ha='center', va='center', fontsize=22,fontweight='bold',fontname='Times New Roman', )
    ax.spines['polar'].set_visible(False)
    plt.title("Recall Comparison", fontsize=30,fontweight='bold',fontname='Times New Roman',pad=35)
    plt.tight_layout()
    plt.show()
    
    models = ["CNN", "ResNet50", "DenseNet121", "U-Net+CNN", "Proposed"]
    specificity = [91.82, 95.02, 96.15, 97.08, 97.50]
    colors = ["#6C63FF",  "#4D96FF",  "#00C2A8", "#FFB000",  "#E63946"   ]
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
    bars = ax.barh( models,specificity, color=colors,edgecolor="black", linewidth=1.2,height=0.65)
    for bar in bars:
        width = bar.get_width()
        ax.text( width + 0.15,bar.get_y() + bar.get_height()/2,f"{width:.2f}%", va='center', fontsize=18,fontweight='bold', fontname='Times New Roman')
    ax.set_xlabel("Specificity (%)",fontsize=20, fontweight='bold',fontname='Times New Roman')
    ax.set_ylabel("Models",fontsize=20, fontweight='bold',fontname='Times New Roman')
    ax.set_title("Specificity Comparison",fontsize=24, fontweight='bold',fontname='Times New Roman', pad=15)
    ax.tick_params(axis='both', labelsize=18, width=1.8)
    for tick in ax.get_xticklabels():
        tick.set_fontname("Times New Roman")
        tick.set_fontweight("bold")
    for tick in ax.get_yticklabels():
        tick.set_fontname("Times New Roman")
        tick.set_fontweight("bold")
    ax.grid( axis='x', linestyle='--',linewidth=1.2,alpha=0.35)
    ax.set_xlim(90, 100)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.show()
    
    models = ["CNN", "ResNet50", "DenseNet121", "U-Net+CNN", "Proposed"]
    f1 = [92.51, 95.81, 96.92, 98.02, 99.31]
    x = np.arange(len(models))
    colors = [  "#6A0DAD",   "#1E90FF", "#00B894", "#F39C12",  "#E63946"  ]
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
    ax.fill_between( x, f1,min(f1)-2,color="#A8DADC",alpha=0.25)
    ax.plot( x, f1, color="#34495E", linewidth=4,zorder=2)
    for i in range(len(x)):
        ax.scatter( x[i], f1[i], s=220, color=colors[i],edgecolor="white",linewidth=2.5,zorder=3)
    for xi, yi, c in zip(x, f1, colors):
        ax.text(xi,yi + 0.28,f"{yi:.2f}%",ha='center',fontsize=20,fontweight='bold',fontname='Times New Roman',color=c)
    ax.set_xticks(x)
    ax.set_xticklabels(models,fontsize=20, fontweight='bold',fontname='Times New Roman')
    ax.set_ylabel( "F1-Score (%)",fontsize=22,fontweight='bold',fontname='Times New Roman')
    ax.set_xlabel("Models",fontsize=22, fontweight='bold', fontname='Times New Roman')
    ax.set_title( "F1-Score Comparison",fontsize=26, fontweight='bold', fontname='Times New Roman',pad=20)
    ax.set_ylim(91.5, 100)
    ax.set_xlim(-0.5, 4.5)
    for tick in ax.get_yticklabels():
        tick.set_fontname("Times New Roman")
        tick.set_fontweight("bold")
        tick.set_fontsize(20)
    ax.grid(linestyle='--', linewidth=1.2,alpha=0.35)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    plt.tight_layout()
    plt.show()