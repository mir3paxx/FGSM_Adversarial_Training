import torch
import torch.nn.functional as F
from utils.data_loader import load_mnist
from utils.lenet5_model import LeNet5, load_pretrained, train_and_save_model
from utils.visualization import save_accuracy_plot, save_attack_grid
import os

def attack(image, epsilon, data_grad):
    perturbed_image = image + epsilon * data_grad.sign()
    return torch.clamp(perturbed_image, 0, 1)

def test_attack(model, device, test_loader, epsilon, metrics_path="results/attack_metrics.txt"):
    correct = 0
    total = 0
    adv_examples = []

    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)

    model.eval()

    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        data.requires_grad = True

        output = model(data)
        init_pred = output.argmax(dim=1)

        correct_mask = init_pred.eq(target)

        if correct_mask.sum().item() == 0:
            continue 

        loss = F.nll_loss(output, target)
        model.zero_grad()
        loss.backward()

        data_grad = data.grad.data

        perturbed_data = attack(data, epsilon, data_grad)
        output = model(perturbed_data)
        final_pred = output.argmax(dim=1)

        correct += final_pred.eq(target).sum().item()
        total += data.size(0)

        if len(adv_examples) < 10:
            for i in range(data.size(0)):
                if correct_mask[i]:  
                    adv_examples.append((
                        init_pred[i].item(),
                        final_pred[i].item(),
                        perturbed_data[i].squeeze().detach().cpu().numpy()
                    ))
                    if len(adv_examples) >= 10:
                        break

    accuracy = correct / total if total > 0 else 0.0

    result_str = f"Epsilon: {epsilon:.2f}\tAccuracy: {accuracy * 100:.2f}%\n"
    print(result_str, end='')

    with open(metrics_path, 'a') as f:
        f.write(result_str)

    return accuracy, adv_examples


def main():

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    epsilons = [0, 0.01, 0.05, 0.1, 0.2]

    test_loader = load_mnist(batch_size=100, train=False)
    train_loader = load_mnist(batch_size=64, train=True)

    model = LeNet5().to(device)

    if not os.path.exists("lenet5_mnist.pth"):
        train_and_save_model(model, train_loader, device, epochs=10)
    else:
        model = load_pretrained(model)
    
    accuracies = []
    examples = []
    for epsilon in epsilons:
        acc, ex = test_attack(model, device, test_loader, epsilon, metrics_path='results/attack_metrics.txt')
        accuracies.append(acc)
        examples.append(ex)

    save_accuracy_plot(epsilons, accuracies)
    save_attack_grid(examples, epsilons)

if __name__ == "__main__":
    main()