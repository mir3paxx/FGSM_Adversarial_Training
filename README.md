# MNIST Adversarial Training with FGSM

Проект демонстрирует **атаку FGSM** (Fast Gradient Sign Method) на модель LeNet-5 и метод **adversarial training** для повышения устойчивости модели к вредоносным примерам.

## Результаты

### До Adversarial Training

| Epsilon | Accuracy |
| ------- | -------- |
| 0.00    | 98.57%   |
| 0.01    | 97.78%   |
| 0.05    | 90.66%   |
| 0.10    | 71.16%   |
| 0.20    | 23.74%   |

![До adversarial training](results/accuracy_plot.png)  
_График точности при разных ε (обычная модель)_

### После Adversarial Training

| Epsilon | Accuracy |
| ------- | -------- |
| 0.00    | 97.55%   |
| 0.01    | 97.26%   |
| 0.05    | 95.96%   |
| 0.10    | 94.08%   |
| 0.20    | 88.55%   |

![После adversarial training](results/accuracy_plot_adv.png)  
_График точности после adversarial training_

### Сравнение атак

![Примеры атак](results/attack_grid.png)  
_Adversarial examples до обучения_

![Устойчивые примеры](results/attack_grid_adv.png)  
_Adversarial examples после обучения (модель устойчива)_

## Зависимости

Для работы проекта необходимы следующие библиотеки:

```plaintext
torch>=2.0.0
torchvision>=0.15.0
matplotlib>=3.7.0
numpy>=1.24.0
```

## Установка

1. Клонируйте репозиторий:

```bash
   git clone https://github.com/ваш-username/FGSM_Adversarial_Training.git
   cd FGSM_Adversarial_Training
```

2. Установите все зависимости одной командой:

```bash
pip install requirements.txt
```

3. Для атаки на обученной модели:

```bash
python adv_results
```

Для атаки на обычной модели:

```bash
python fgsm_attack
```
