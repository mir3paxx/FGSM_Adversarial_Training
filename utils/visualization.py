import matplotlib.pyplot as plt
import os
import numpy as np

def save_accuracy_plot(epsilons, accuracies, save_dir="results/accuracy_plot.png"):
    plt.figure(figsize=(10, 5))
    plt.plot(epsilons, accuracies, '*-')
    plt.title('Accuracy vs Epsilon')
    plt.xlabel("Epsilon")
    plt.ylabel("Accuracy")
    plt.xticks(epsilons)
    plt.grid(True)
    plt.savefig(save_dir, bbox_inches='tight')
    plt.close()
    print(f"Saved accuracy plot to {save_dir}")


def save_attack_grid(examples, epsilons, save_path="results/attack_grid.png"):
    plt.figure(figsize=(8, 10))
    cnt = 0
    
    max_examples = max(len(ex) for ex in examples) if examples else 0
    
    for i in range(len(epsilons)):
        for j in range(len(examples[i])):
            cnt += 1
            plt.subplot(len(epsilons), max_examples, cnt)
            
            plt.xticks([], [])
            plt.yticks([], [])
            
            if j == 0:
                plt.ylabel(f"ε={epsilons[i]}", fontsize=12)

            orig, adv, ex = examples[i][j]
            color = 'green' if orig == adv else 'red'
            
            plt.title(f"{orig}→{adv}", color=color)
            plt.imshow(ex, cmap="gray")
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Saved attack grid to {save_path}")