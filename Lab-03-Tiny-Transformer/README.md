# Lab Sheet 3 – Building a Tiny Transformer Language Model

## 1. Project Overview

This project implements a small Transformer-based language model using Python and PyTorch. The model learns patterns from children's stories and generates new text based on a given starting prompt.

The project uses the **TinyStories dataset** from Hugging Face and demonstrates the main components of a Transformer architecture, including:

- Token embeddings
- Positional embeddings
- Self-attention
- Multi-head attention
- Feed-forward neural networks
- Transformer blocks
- Autoregressive text generation

Two training experiments are implemented:

- **Version 1:** Uses 1,000 training stories and 200 validation stories.
- **Version 2:** Uses 5,000 training stories and increases training to 5,000 iterations.

The experiments investigate how dataset size and training duration affect model performance and generated text.

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Google Colab | Cloud-based development and execution environment |
| PyTorch | Building and training the Transformer model |
| Hugging Face Datasets | Loading the TinyStories dataset |
| TinyStories | Training and validation text dataset |
| Pandas | Data handling |
| NumPy | Numerical calculations |
| Matplotlib | Data visualisation |
| CUDA | GPU acceleration when available |

## 3. System Requirements

- Google account to access Google Colab
- Internet connection
- Web browser such as Google Chrome
- Google Colab runtime
- Sufficient runtime memory for model training
- GPU runtime recommended for faster training

The notebook automatically selects CUDA when available; otherwise, it uses the CPU.

## 4. Installation and Setup

### Step 1: Open Google Colab

Visit:

https://colab.research.google.com/

Sign in using a Google account.

### Step 2: Upload the Notebook

1. Select **File → Upload notebook**.
2. Choose `PUSL3205_LAB_3_Tiny_Transformer.ipynb`.
3. Wait for the notebook to open in Google Colab.

Alternatively, the notebook can be opened directly from Google Drive.

### Step 3: Configure the Runtime

1. Open the **Runtime** menu.
2. Select **Change runtime type**.
3. Select a GPU hardware accelerator if available.
4. Click **Save**.

The notebook checks the available device automatically:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)
```

### Step 4: Install Dependencies

Run the following command in a Google Colab code cell:

```python
!pip install -q datasets
```

The notebook also imports PyTorch, Pandas, NumPy and Matplotlib.

### Step 5: Load the Dataset

The notebook downloads the TinyStories dataset from Hugging Face:

```python
from datasets import load_dataset

dataset = load_dataset(
    "roneneldan/TinyStories",
    split="train[:1000]"
)

validation_data = load_dataset(
    "roneneldan/TinyStories",
    split="validation[:200]"
)
```

### Step 6: Run the Notebook

Execute the notebook cells sequentially using:

**Runtime → Run all**

The notebook performs dataset exploration, tokenisation, model construction, training, evaluation and story generation.

## 5. Implementation and Main Features

### 5.1 Dataset Loading and Exploration

The project uses the TinyStories dataset, which contains short stories written in relatively simple language.

Version 1 loads:

- 1,000 training stories
- 200 validation stories

The notebook explores the dataset by displaying sample stories and analysing story lengths.

The recorded dataset statistics are:

| Measurement | Result |
|---|---:|
| Training stories | 1,000 |
| Validation stories | 200 |
| Average story length | 941.64 characters |
| Shortest story | 274 characters |
| Longest story | 4,123 characters |

A histogram is also generated to visualise the distribution of story lengths.

### 5.2 Character-Level Tokenisation

The project uses character-level tokenisation to convert text into numerical representations.

Each unique character is assigned a numerical ID.

```python
chars = sorted(list(set(all_text)))

vocab_size = len(chars)

char_to_int = {
    ch: i for i, ch in enumerate(chars)
}

int_to_char = {
    i: ch for i, ch in enumerate(chars)
}
```

The initial dataset produces a vocabulary of 75 unique characters.

The encoded text is converted into a PyTorch tensor for model training.

### 5.3 Training and Validation Data Preparation

The encoded text is divided into training and validation portions.

- 90% training data
- 10% validation data

The model uses a sequence length of 64 characters.

```python
split_index = int(0.9 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]

block_size = 64
```

The notebook creates input and target sequences for next-character prediction.

### 5.4 Transformer Model Architecture

The Transformer model is implemented using PyTorch.

Its main components include:

**Token Embeddings**

Convert character IDs into numerical vector representations.

**Positional Embeddings**

Provide information about the position of each character in the sequence.

**Self-Attention**

Allows the model to identify relationships between characters in a sequence.

**Multi-Head Attention**

Uses multiple attention heads to learn different relationships within the input.

**Feed-Forward Network**

Processes attention outputs using linear layers and a ReLU activation function.

**Transformer Blocks**

Combine multi-head attention, feed-forward processing, residual connections and layer normalisation.

**TinyTransformer Model**

Combines the individual components into a complete character-level language model.

### 5.5 Initial Model Configuration

The first Transformer model uses the following settings:

| Parameter | Value |
|---|---:|
| Batch size | 32 |
| Block size | 64 |
| Embedding dimension | 128 |
| Attention heads | 4 |
| Transformer layers | 4 |
| Learning rate | 0.001 |
| Training iterations | 2,000 |
| Evaluation interval | 200 |
| Dropout | 0.1 |
| Optimiser | AdamW |

The initial model contains **819,275 parameters**.

### 5.6 Model Training

The model is trained using next-character prediction.

The training process includes:

1. Generate training batches.
2. Pass input sequences through the Transformer.
3. Predict the next character.
4. Calculate cross-entropy loss.
5. Perform backpropagation.
6. Update model parameters using the AdamW optimiser.
7. Evaluate training and validation loss at regular intervals.

The first model is trained for 2,000 iterations.

### 5.7 Text Generation

After training, the model generates new text based on a starting prompt.

Example from the notebook:

```python
prompt = "Once upon a time"

story = generate_story(
    prompt,
    max_new_tokens=300
)

print(story)
```

The model generates additional characters based on its learned patterns.

### 5.8 Temperature Experiments

The notebook compares different temperature settings to investigate their effects on text generation.

```python
print("LOW TEMPERATURE:")
print(
    generate_story(
        "Once upon a time",
        200,
        0.7
    )
)

print("HIGH TEMPERATURE:")
print(
    generate_story(
        "Once upon a time",
        200,
        1.2
    )
)
```

- **Temperature 0.7:** Produces more predictable outputs.
- **Temperature 1.2:** Allows more variation and randomness in generated text.

### 5.9 Model Evaluation

The initial model is evaluated using training loss, validation loss and perplexity.

The recorded results are:

| Evaluation Metric | Result |
|---|---:|
| Training Loss | 1.2098 |
| Validation Loss | 1.2839 |
| Perplexity | 3.6108 |

A training and validation loss graph is generated to visualise the model's learning progress.

### 5.10 Smaller Transformer Experiment

A smaller Transformer configuration is also tested to investigate the effect of reducing the model architecture.

The smaller model uses:

| Parameter | Value |
|---|---:|
| Embedding dimension | 128 |
| Attention heads | 2 |
| Transformer layers | 2 |
| Training iterations | 500 |
| Evaluation interval | 100 |

The recorded loss values include:

| Training Step | Training Loss | Validation Loss |
|---:|---:|---:|
| 0 | 4.6171 | 4.6079 |
| 100 | 2.3377 | 2.3309 |
| 200 | 2.0883 | 2.0647 |
| 300 | 1.9201 | 1.9097 |
| 400 | 1.7902 | 1.7945 |

The experiment demonstrates how reducing attention heads and Transformer layers changes model training behaviour.

## 6. Version 2 – Expanded Dataset and Training

### 6.1 Dataset Expansion

Version 2 extends the original experiment by increasing the training dataset from 1,000 to 5,000 stories.

```python
dataset_v2 = load_dataset(
    "roneneldan/TinyStories",
    split="train[:5000]"
)

print("Number of stories:", len(dataset_v2))
```

The notebook creates a new character vocabulary and prepares new training and validation sequences using the expanded dataset.

### 6.2 Updated Model Configuration

| Parameter | Value |
|---|---:|
| Training stories | 5,000 |
| Embedding dimension | 128 |
| Attention heads | 4 |
| Transformer layers | 4 |
| Dropout | 0.1 |
| Learning rate | 0.001 |
| Training iterations | 5,000 |
| Evaluation interval | 500 |
| Batch size | 32 |

The Version 2 model contains **823,130 parameters**.

### 6.3 Version 2 Training Results

The recorded training process produces the following results:

| Training Step | Training Loss | Validation Loss |
|---:|---:|---:|
| 0 | 4.6461 | 4.6522 |
| 500 | 1.6351 | 1.6534 |
| 1,000 | 1.3985 | 1.4088 |
| 1,500 | 1.2982 | 1.3175 |
| 2,000 | 1.2291 | 1.2558 |
| 2,500 | 1.1741 | 1.2064 |
| 3,000 | 1.1739 | 1.1808 |
| 3,500 | 1.1353 | 1.1654 |
| 4,000 | 1.1225 | 1.1237 |
| 4,500 | 1.0875 | 1.1170 |
| 4,999 | 1.1062 | 1.1115 |

A separate training and validation loss graph is generated for Version 2.

### 6.4 Version 2 Story Generation

The second model is tested using the following prompt:

```python
prompt = "There was a little cat named Lily"

story_v2 = generate_story_v2(
    prompt,
    max_new_tokens=300,
    temperature=0.7
)

print(story_v2)
```

The generated output demonstrates the model's ability to continue a story using the learned character patterns.

## 7. Model Saving

The notebook includes functionality to save the trained model and its configuration using PyTorch.

```python
checkpoint = {
    "model_state_dict": model.state_dict(),
    "vocab_size": vocab_size,
    "n_embd": n_embd,
    "n_head": n_head,
    "n_layer": n_layer,
    "block_size": block_size,
    "dropout": dropout,
    "char_to_int": char_to_int,
    "int_to_char": int_to_char
}

torch.save(
    checkpoint,
    "tiny_transformer_model.pth"
)
```

The checkpoint preserves the model parameters and character mappings needed for the corresponding model configuration.

## 8. Results and Observations

The experiments demonstrate how a character-level Transformer learns patterns from a collection of stories and generates new text.

Key observations include:

- The model successfully loads and processes the TinyStories dataset.
- Character-level tokenisation converts text into numerical representations.
- The Transformer architecture learns relationships between characters.
- Training and validation losses decrease during the training process.
- The initial model achieves a validation loss of 1.2839.
- The initial model achieves a perplexity of 3.6108.
- The smaller Transformer experiment demonstrates the effect of reducing the number of attention heads and layers.
- Version 2 achieves a recorded validation loss of 1.1115 at training step 4,999.
- Temperature settings influence the randomness of generated text.

The generated stories can still contain grammatical errors, repetition and incomplete sentences because the model is relatively small.

## 9. Project Structure

```text
Lab-03-Tiny-Transformer/
│
├── README.md
│
└── PUSL3205_LAB_3_Tiny_Transformer.ipynb
```

The Jupyter Notebook contains the complete implementation, including:

- Dataset loading and exploration.
- Character-level tokenisation.
- Training and validation data preparation.
- Transformer architecture implementation.
- Model training.
- Training and validation loss visualisation.
- Perplexity calculation.
- Story generation.
- Temperature experiments.
- Smaller Transformer experiment.
- Version 2 expanded dataset experiment.
- Model saving.

## 10. Learning Outcomes

Through this practical, the following concepts were explored:

- Loading and exploring text datasets using Hugging Face.
- Preparing text data for language model training.
- Implementing character-level tokenisation.
- Understanding token and positional embeddings.
- Understanding self-attention and multi-head attention.
- Building Transformer blocks using PyTorch.
- Training a language model using cross-entropy loss and backpropagation.
- Monitoring model performance using training and validation loss.
- Evaluating language models using perplexity.
- Generating text using prompts and temperature settings.
- Investigating the effects of dataset size and model configuration.

## 11. Project Purpose

This practical demonstrates the fundamental architecture and training process behind Transformer-based language models.

By implementing a Tiny Transformer using PyTorch in Google Colab, the project provides practical experience in understanding how language models process text, learn patterns and generate new sequences.

The two training experiments also demonstrate how dataset size, model architecture and training duration influence language model performance.