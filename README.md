# Knowledge Distillation for Efficient Image Classification on CIFAR-100

This repository contains a complete deep learning project on **Knowledge Distillation (KD)** for efficient image classification on **CIFAR-100**. The project compresses knowledge from a high-capacity **ResNet110 teacher** into a lightweight **ResNet20 student** and compares multiple distillation strategies to improve student accuracy without increasing the student model size.

The project includes five notebooks:

1. `RESNET110` — teacher model training
2. `RESNET20` — hard-label student baseline training
3. `KD` — vanilla knowledge distillation
4. `DKD` — decoupled knowledge distillation
5. `EKD` — evidential knowledge distillation

The final comparison shows that all distillation methods improve over the hard-label ResNet20 baseline. In this project, **DKD achieved the highest test accuracy**, while **EKD achieved the lowest KL divergence from the teacher**, meaning EKD produced the most teacher-aligned predictions.

---

## Problem Statement

Large convolutional neural networks usually achieve strong image classification performance, but they are expensive to deploy because they require more memory, computation, and energy. This limits their practical use on mobile devices, embedded systems, and edge environments.

This project addresses that problem using **knowledge distillation**, where a larger and more accurate teacher model transfers useful knowledge to a smaller student model.

### Main Objective

The main objective is to reduce the accuracy gap between a large **ResNet110 teacher** and a compact **ResNet20 student**, while keeping the student lightweight and deployable.

| Model | Parameters | Purpose |
|---|---:|---|
| ResNet110 Teacher | ~1.7M | High-capacity model used to provide teacher knowledge |
| ResNet20 Student | ~0.27M | Lightweight model suitable for efficient deployment |
| Compression Ratio | ~6.3× smaller | Student has far fewer parameters than the teacher |

---

## Dataset: CIFAR-100

The project uses **CIFAR-100**, a fine-grained image classification benchmark.

| Property | Value |
|---|---:|
| Total images | 60,000 |
| Training images | 50,000 |
| Test images | 10,000 |
| Image size | 32 × 32 RGB |
| Number of classes | 100 |

CIFAR-100 is challenging because it contains many visually similar categories. This makes it useful for evaluating whether a student model can learn class relationships from a stronger teacher model.

---

## Experimental Setup

The experiments were implemented in **PyTorch** and trained using **Kaggle Notebooks** with an NVIDIA Tesla T4 GPU.

Common project setup:

| Setting | Value |
|---|---|
| Dataset | CIFAR-100 |
| Teacher model | CIFAR-style ResNet110 |
| Student model | CIFAR-style ResNet20 |
| Optimizer | SGD |
| Momentum | 0.9 |
| Weight decay | 5e-4 |
| Main KD temperature | T = 4 |
| Platform | Kaggle Notebook |
| GPU | NVIDIA Tesla T4 |

---

## Repository Structure

```text
.
├── RESNET110.ipynb
├── RESNET20.ipynb
├── KD.ipynb
├── DKD.ipynb
├── EKD.ipynb
└── README.md
```

Recommended execution order:

```text
RESNET110 → RESNET20 → KD → DKD → EKD
```

---

## Notebook Overview

### 1. `RESNET110`

This notebook trains the **ResNet110 teacher model** on CIFAR-100 using standard supervised learning with cross-entropy loss.

The teacher is the high-capacity model in the project. Its role is to learn strong class representations and produce informative predictions that can later guide the smaller student model.

Final project result:

| Model | Test Accuracy |
|---|---:|
| ResNet110 Teacher | 73.69% |

---

### 2. `RESNET20`

This notebook trains the **ResNet20 student model** using only hard labels and cross-entropy loss.

This serves as the baseline for the project. It shows how well the compact student performs without any distillation.

Final project result:

| Model | Test Accuracy |
|---|---:|
| ResNet20 Hard-Label Student | 69.47% |

---

### 3. `KD`

This notebook trains the ResNet20 student using **Vanilla Knowledge Distillation**.

Vanilla KD combines two learning signals:

1. Ground-truth labels through cross-entropy loss.
2. Soft teacher predictions through KL divergence.

The teacher's soft probabilities provide richer information than one-hot labels. For example, if the correct class is visually similar to other classes, the teacher may assign small probabilities to those related classes. The student can learn from these class similarity patterns.

The general KD objective is:

```text
Loss = α * CE(student_logits, labels)
     + (1 - α) * T² * KL(student_soft_probs || teacher_soft_probs)
```

where `T` is the temperature used to soften the teacher and student probability distributions.

Final project result:

| Method | Test Accuracy | KL Divergence vs Teacher |
|---|---:|---:|
| Vanilla KD | 71.25% | 2.58 |

---

### 4. `DKD`

This notebook trains the student using **Decoupled Knowledge Distillation**.

DKD improves vanilla KD by separating knowledge into two parts:

1. **Target Class Knowledge Distillation (TCKD)**  
   Knowledge related to the ground-truth class.

2. **Non-Target Class Knowledge Distillation (NCKD)**  
   Knowledge about relationships among incorrect classes.

This is useful because vanilla KD mixes target and non-target information into one KL divergence term. DKD separates them and assigns independent weights, allowing the student to better learn class relationship information.

The simplified DKD objective is:

```text
Loss_DKD = α * TCKD + β * NCKD
```

In this project, DKD achieved the best final test accuracy.

Final project result:

| Method | Test Accuracy | KL Divergence vs Teacher |
|---|---:|---:|
| DKD | 71.57% | 2.12 |

---

### 5. `EKD`

This notebook trains the student using **Evidential Knowledge Distillation**.

EKD uses an uncertainty-aware view of knowledge distillation. Instead of treating the teacher output only as a fixed softmax distribution, EKD models predictions using a **Dirichlet distribution**. This allows the student to learn both class probability information and uncertainty information.

EKD uses two main components:

1. **First-order distillation**  
   Aligns the expected class probabilities of the teacher and student.

2. **Second-order distillation**  
   Aligns the full Dirichlet distributions, including uncertainty and distribution strength.

The simplified EKD objective is:

```text
Loss_EKD = Loss_1st + γ * Loss_2nd
```

In this project, EKD achieved the lowest KL divergence from the teacher, which means it produced the most teacher-aligned predictions.

Final project result:

| Method | Test Accuracy | KL Divergence vs Teacher |
|---|---:|---:|
| EKD | 71.27% | 1.11 |

---

## Results

### Test Accuracy Comparison

| Method | Test Accuracy (%) |
|---|---:|
| ResNet110 Teacher | 73.69 |
| ResNet20 Hard-Label Student | 69.47 |
| Vanilla KD | 71.25 |
| DKD | 71.57 |
| EKD | 71.27 |

### Teacher Alignment / KL Divergence

| Method | KL Divergence vs Teacher | Interpretation |
|---|---:|---|
| ResNet20 Hard-Label Student | 4.30 | Weakest teacher alignment |
| Vanilla KD | 2.58 | Better alignment through soft-label learning |
| DKD | 2.12 | Strong accuracy with improved teacher alignment |
| EKD | 1.11 | Best teacher alignment |

---

## Key Findings

1. **Knowledge distillation improved the compact ResNet20 student.**  
   Every distillation method performed better than the hard-label student baseline.

2. **Vanilla KD improved student accuracy using soft labels.**  
   The student learned class similarity information from the teacher, not only the ground-truth labels.

3. **DKD achieved the best test accuracy.**  
   Decoupling target-class and non-target-class knowledge helped the student learn more useful class relationships.

4. **EKD achieved the best teacher alignment.**  
   EKD had the lowest KL divergence from the teacher, showing that uncertainty-aware distillation made the student predictions most similar to the teacher.

5. **Lowest KL divergence does not always mean highest accuracy.**  
   EKD matched the teacher distribution most closely, but DKD achieved slightly better test accuracy. This shows that copying the teacher distribution more closely is not always the same as maximizing classification performance.

---

## How to Run the Project

Run the notebooks in the following order.

### Step 1: Train the Teacher

Run:

```text
RESNET110.ipynb
```

This trains the ResNet110 teacher and saves the teacher checkpoint.

---

### Step 2: Train the Hard-Label Student

Run:

```text
RESNET20.ipynb
```

This trains the ResNet20 student using cross-entropy loss only.

---

### Step 3: Train Vanilla KD Student

Run:

```text
KD.ipynb
```

This loads the trained teacher checkpoint and trains the ResNet20 student using vanilla knowledge distillation.

---

### Step 4: Train DKD Student

Run:

```text
DKD.ipynb
```

This trains the ResNet20 student using decoupled knowledge distillation.

---

### Step 5: Train EKD Student

Run:

```text
EKD.ipynb
```

This trains the ResNet20 student using evidential knowledge distillation.

---

## Outputs and Artifacts

Each notebook may save outputs such as:

```text
checkpoints/
logs/
plots/
config/
summary.json
```

Typical artifacts include:

- Best model checkpoint
- Last model checkpoint
- Training logs
- Accuracy curves
- Loss curves
- Evaluation summaries
- Optional zipped artifacts for download from Kaggle

---

## Why This Project Matters

This project shows that a compact CNN can be improved without increasing its architecture size. The ResNet20 student remains lightweight, but its accuracy improves by learning from the larger ResNet110 teacher.

This makes the final student model more suitable for:

- Edge devices
- Mobile applications
- Low-latency inference
- Resource-constrained deployment
- Real-time image classification systems

---

## Final Conclusion

Knowledge distillation successfully improved the ResNet20 student on CIFAR-100.

The hard-label ResNet20 student achieved **69.47%** accuracy. Vanilla KD improved it to **71.25%**, DKD achieved the best accuracy at **71.57%**, and EKD achieved **71.27%** while producing the lowest KL divergence from the teacher.

Overall, the project demonstrates that distillation can make compact vision models more accurate and deployment-friendly without changing the student architecture.

---

## References

- Hinton, Vinyals, and Dean — **Distilling the Knowledge in a Neural Network**
- Zhao et al. — **Decoupled Knowledge Distillation**
- Xiang, Gao, and Xu — **Evidential Knowledge Distillation**
- CIFAR-100 Dataset
- PyTorch Documentation
