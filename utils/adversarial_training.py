import torch 
import torch.nn.functional as F
from fgsm_attack import attack

def adversarial_train(model, train_loader, device, epsilon=0.25, epochs=5, save_path="lenet5_adv_trained.pth"):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    model.train()

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            data.requires_grad = True

            output = model(data)
            loss = F.nll_loss(output, target)

            model.zero_grad()
            loss.backward()
            data_grad = data.grad.data

            adv_data = attack(data, epsilon, data_grad)

            output_adv = model(adv_data)
            loss_adv = F.nll_loss(output_adv, target)

            optimizer.zero_grad()
            loss_adv.backward()
            optimizer.step()

            total_loss += loss_adv.item()
            pred = output_adv.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

        acc = 100. * correct / total
        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f} | Accuracy: {acc:.2f}%")

    torch.save(model.state_dict(), save_path)
    print(f"Adversarially trained model saved to {save_path}")