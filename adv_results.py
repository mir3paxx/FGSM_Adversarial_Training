import torch
from utils.data_loader import load_mnist
from utils.lenet5_model import LeNet5
from fgsm_attack import test_attack
from utils.visualization import save_accuracy_plot, save_attack_grid
from utils.adversarial_training import adversarial_train 

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = load_mnist(batch_size=64, train=True)  
    test_loader = load_mnist(batch_size=100, train=False)

    model = LeNet5().to(device)

    adversarial_train(model, train_loader, device, epsilon=0.2, epochs=5, save_path="lenet5_adv_trained.pth")

    model.load_state_dict(torch.load("lenet5_adv_trained.pth", map_location=device))
    model.eval()

    epsilons = [0, 0.01, 0.05, 0.1, 0.2]
    accuracies = []
    examples = []

    for eps in epsilons:
        acc, ex = test_attack(model, device, test_loader, eps, metrics_path="results/attack_metrics_adv.txt")
        accuracies.append(acc)
        examples.append(ex)

    save_accuracy_plot(epsilons, accuracies, save_dir="results/accuracy_plot_adv.png")
    save_attack_grid(examples, epsilons, save_path="results/attack_grid_adv.png")

if __name__ == "__main__":
    main()