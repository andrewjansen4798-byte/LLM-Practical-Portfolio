# Lab Sheet 4 – Fine-Tuning an LLM Using LoRA/QLoRA

## 1. Project Overview

This practical demonstrates how to fine-tune a pre-trained Large Language Model (LLM) for a specific domain using Parameter-Efficient Fine-Tuning (PEFT) with Low-Rank Adaptation (LoRA).

The project uses the **Qwen2.5-0.5B-Instruct** model to develop a domain-specific customer support assistant for a fictional computer shop called **TechZone Computers**.

A custom dataset containing 40 question-and-answer pairs was created to teach the model about the shop's products, services, opening hours, payment methods, delivery information and customer support.

The original model and fine-tuned model were tested using the same questions. Additional unseen questions were also used to examine how the fine-tuned model responded to questions outside its training dataset.

The practical was completed using Google Colab with GPU acceleration.

## 2. Technologies and Libraries Used

| Technology / Library | Purpose |
|---|---|
| Python | Main programming language |
| Google Colab | Cloud-based development environment |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Loading and using the pre-trained LLM |
| Hugging Face Datasets | Preparing the training and evaluation datasets |
| PEFT | Parameter-Efficient Fine-Tuning |
| LoRA | Fine-tuning selected model layers efficiently |
| TRL | Supervised fine-tuning using SFTTrainer |
| Accelerate | Supporting model execution and device management |
| bitsandbytes | Quantisation library included in the environment setup |
| Pandas | Organising and displaying the question-and-answer dataset |

## 3. System Requirements

The practical was completed using Google Colab.

**Environment:**
- Google Colab
- Python
- GPU runtime
- Internet connection for downloading the model and libraries

**GPU used:**
- NVIDIA Tesla T4
- GPU memory: 14.56 GB

A GPU is useful for LLM fine-tuning because it accelerates tensor calculations and neural network operations. This reduces training time compared with using a CPU.

## 4. Installation and Setup (Google Colab)

### Step 1 – Open Google Colab

Visit:

https://colab.research.google.com/

Upload or open the notebook:

`PUSL3205_LAB_4_LoRA_QLoRA.ipynb`

### Step 2 – Install Required Libraries

The following command installs the required packages:

```python
!pip install -q transformers datasets peft trl accelerate bitsandbytes
```

### Step 3 – Enable GPU

In Google Colab:

1. Open the Runtime menu.
2. Select Change runtime type.
3. Choose a GPU hardware accelerator.
4. Save the settings.

The notebook checks GPU availability and displays the GPU name and memory.

### Step 4 – Import Libraries

```python
import torch
import pandas as pd

from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
```

## 5. Implementation and Main Features

### 5.1 GPU Availability Check

The notebook checks whether a CUDA-compatible GPU is available.

```python
if torch.cuda.is_available():
    print("GPU is available!")
    print("GPU name:", torch.cuda.get_device_name(0))

    gpu_memory = (
        torch.cuda.get_device_properties(0).total_memory
        / (1024**3)
    )

    print("GPU memory:", round(gpu_memory, 2), "GB")
else:
    print("No GPU available. Currently using CPU.")
```

**Result:**
- GPU: NVIDIA Tesla T4
- GPU Memory: 14.56 GB

### 5.2 Loading the Pre-trained Model

The project uses the Qwen2.5-0.5B-Instruct model from Hugging Face.

```python
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)

base_model.config.use_cache = False
```

**Model information:**
- Model: Qwen2.5-0.5B-Instruct
- Total parameters: 494,032,768
- Model type: Instruction-tuned causal language model

### 5.3 Creating the Custom Dataset

A custom dataset was developed for TechZone Computers.

The dataset contains 40 question-and-answer pairs covering:

- Shop information and opening hours
- Products and computer accessories
- Laptop and desktop repairs
- Hardware upgrades and technical support
- Warranty and return policies
- Payment methods
- Delivery and order collection
- Customer enquiries

Example dataset records:

```python
qa_data = [
    {
        "question": "What is the name of the shop?",
        "answer": "The shop is called TechZone Computers."
    },
    {
        "question": "Do you sell laptops?",
        "answer": "Yes. We sell laptops for students, home users and professionals."
    },
    {
        "question": "Do you provide laptop repairs?",
        "answer": "Yes. We provide laptop hardware and software repair services."
    },
    {
        "question": "Do you offer delivery?",
        "answer": "Yes. We provide island-wide delivery within Sri Lanka."
    }
]
```

The complete notebook contains all 40 question-and-answer pairs.

### 5.4 Dataset Formatting and Splitting

The question-and-answer records were formatted using the model's chat template.

The dataset was divided into training and evaluation sets using an 80:20 split.

```python
dataset = Dataset.from_list(formatted_data)

dataset_split = dataset.train_test_split(
    test_size=0.2,
    seed=42
)

train_dataset = dataset_split["train"]
eval_dataset = dataset_split["test"]
```

**Dataset distribution:**

| Dataset | Number of Examples |
|---|---:|
| Total dataset | 40 |
| Training dataset | 32 |
| Evaluation dataset | 8 |

### 5.5 Testing the Original Model

Before fine-tuning, the original model was tested using customer support questions.

This established a baseline for comparing the original and fine-tuned model responses.

Example questions included:

- What are the opening hours of TechZone Computers?
- Do you provide laptop repairs?
- What payment methods do you accept?
- Do you deliver products across Sri Lanka?

The original model sometimes produced generic or incorrect business information because it had not been specifically trained on the TechZone dataset.

### 5.6 Configuring LoRA

The PEFT library was used to configure LoRA.

LoRA reduces the number of model parameters that need to be updated during fine-tuning. Instead of updating the entire pre-trained model, it introduces trainable low-rank adapter matrices into selected layers.

```python
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
```

**LoRA configuration:**

| Parameter | Value |
|---|---|
| Rank (r) | 8 |
| LoRA Alpha | 16 |
| LoRA Dropout | 0.05 |
| Target Modules | q_proj, k_proj, v_proj, o_proj |
| Task Type | CAUSAL_LM |

The training output reported:

- Trainable parameters: 1,081,344
- Total parameters: 495,114,112
- Trainable percentage: 0.2184%

This demonstrates that only a small proportion of the model parameters were trainable.

### 5.7 Fine-Tuning Using SFTTrainer

Hugging Face TRL's SFTTrainer was used to perform supervised fine-tuning.

```python
training_args = SFTConfig(
    output_dir="./techzone_lora_results",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=1e-4,
    logging_steps=2,
    eval_strategy="epoch",
    save_strategy="epoch",
    fp16=True,
    max_length=512,
    dataset_text_field="text",
    report_to="none",
    optim="adamw_torch"
)
```

The trainer was configured using the original model, training dataset, evaluation dataset, tokenizer and LoRA configuration.

```python
trainer = SFTTrainer(
    model=base_model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    processing_class=tokenizer,
    peft_config=lora_config
)
```

**Training configuration:**

| Parameter | Value |
|---|---|
| Training epochs | 3 |
| Training batch size | 2 |
| Evaluation batch size | 2 |
| Gradient accumulation steps | 4 |
| Learning rate | 0.0001 |
| Maximum sequence length | 512 |
| Optimizer | AdamW |
| Precision | FP16 |

### 5.8 Saving the Fine-Tuned Model

After training, the LoRA adapter and tokenizer were saved.

```python
adapter_path = "./techzone_lora_adapter"

trainer.model.save_pretrained(adapter_path)
tokenizer.save_pretrained(adapter_path)
```

The adapter was then compressed into a ZIP file and downloaded from Google Colab.

The saved adapter allows the fine-tuned model components to be reused without saving a separate complete copy of the base model.

### 5.9 Testing the Fine-Tuned Model

The fine-tuned model was tested using the same questions that were used for the original model.

Additional unseen questions were also introduced:

- Can I buy a laptop on Saturday evening?
- What should I do if my laptop battery stops working?
- Can I get a custom computer assembled for my needs?
- How many days does delivery usually take?
- Can I return a laptop after using it for two weeks?

The responses were compared to observe how the model handled both familiar and unfamiliar questions.

### 5.10 Comparing Original and Fine-Tuned Models

A comparison was performed by passing the same questions to both models.

```python
comparison_questions = test_questions + unseen_questions

results = []

for question in comparison_questions:

    original_answer = generate_answer(
        base_model, question
    )

    fine_tuned_answer = generate_answer(
        trainer.model, question
    )

    results.append({
        "Question": question,
        "Original Model": original_answer,
        "Fine-Tuned Model": fine_tuned_answer
    })

comparison_df = pd.DataFrame(results)

display(comparison_df)
```

The resulting comparison table displayed the original and fine-tuned model responses side by side.

## 6. Results and Observations

### 6.1 Training Results

The fine-tuning process completed successfully.

| Measurement | Result |
|---|---:|
| Training loss | 4.21485 |
| Training epochs | 3 |
| Training examples | 32 |
| Evaluation examples | 8 |
| Trainable parameters | 1,081,344 |
| Trainable parameter percentage | 0.2184% |

### 6.2 Model Comparison Observations

The original model sometimes provided generic answers or introduced unsupported information about the shop.

The fine-tuned model was tested with the same questions and also with unseen questions. Its responses did not consistently reproduce the expected TechZone information.

For example, the model still gave generic information about payment methods and opening hours instead of consistently following the custom dataset.

This demonstrates that completing fine-tuning does not automatically guarantee accurate domain-specific responses, particularly when using a relatively small training dataset.

### 6.3 Important Observations

- LoRA enabled fine-tuning without updating all model parameters.
- Only approximately 0.2184% of the total parameters were trainable.
- A small custom dataset was sufficient to demonstrate the fine-tuning workflow.
- The original and fine-tuned models produced different responses for some questions.
- The fine-tuned model still showed limitations when answering unseen questions.
- More training data, improved dataset quality and further experimentation could help improve domain-specific response accuracy.

**Note:** This practical implemented standard LoRA using FP16 precision. It did not configure 4-bit quantisation, so the implementation should not be described as a completed QLoRA experiment.

## 7. Project Structure

```text
Lab-04-LoRA-QLoRA/
│
├── README.md
│
└── PUSL3205_LAB_4_LoRA_QLoRA.ipynb
```

The Jupyter notebook contains the complete implementation, including library installation, GPU checks, model loading, dataset preparation, LoRA configuration, fine-tuning, model saving and response comparisons.

## 8. Learning Outcomes

Through this practical, I gained experience in:

- Understanding the process of fine-tuning pre-trained Large Language Models.
- Loading instruction-tuned models using Hugging Face Transformers.
- Checking GPU availability and understanding its importance in model training.
- Creating and preparing custom question-and-answer datasets.
- Understanding Parameter-Efficient Fine-Tuning (PEFT).
- Configuring LoRA using the PEFT library.
- Performing supervised fine-tuning using Hugging Face TRL's SFTTrainer.
- Saving and reusing LoRA adapters.
- Comparing original and fine-tuned model responses.
- Evaluating model behaviour using both training examples and unseen questions.

## 9. Project Purpose

The purpose of this practical was to gain hands-on experience in adapting a pre-trained language model to a specific domain using parameter-efficient fine-tuning.

By developing the TechZone Computers assistant, the practical demonstrated how LoRA can be used to customise an existing LLM while updating only a small proportion of its parameters.

The experiment also highlighted the importance of dataset quality, evaluation and testing when developing domain-specific language models.
