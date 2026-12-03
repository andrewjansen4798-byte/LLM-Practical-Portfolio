# Final Reflection – PUSL3205 Large Language Models and Generative AI

## 1. Introduction

This portfolio documents my practical learning and development throughout the PUSL3205 – Large Language Models and Generative AI module during the 2026/2027 academic year.

Throughout the laboratory sessions, I explored different areas of artificial intelligence, beginning with fundamental machine learning concepts and progressing towards large language models, transformer architectures, parameter-efficient fine-tuning, Retrieval-Augmented Generation (RAG), and tool-using AI agents.

The practical activities provided opportunities to apply theoretical knowledge through implementation, experimentation, problem-solving, and evaluation. Maintaining this portfolio also helped me organise my work, document the development process, and reflect on the knowledge and technical skills gained throughout the module.

## 2. Reflection on the Laboratory Activities

### 2.1 Lab 01 – Machine Learning

The first laboratory introduced practical machine learning concepts and provided a foundation for understanding how data can be used to develop predictive models.

Through this activity, I developed a better understanding of the machine learning workflow, including working with datasets, preparing data, applying models, and examining their outputs.

One important lesson from this laboratory was that the quality and preparation of data can influence the performance of a machine learning model. I also gained a clearer understanding of the importance of evaluating model performance rather than relying only on the fact that a model produces predictions.

This laboratory established a useful foundation for understanding the more advanced AI techniques explored in the later sessions.

### 2.2 Lab 02 – AI in Everyday Challenges

This laboratory focused on identifying everyday challenges and exploring how large language models can support the development of practical AI-based solutions.

As part of Group 5, I worked on the concept of **SmartSemester AI**, an AI-powered academic planning and time-management solution designed to help university students organise their academic responsibilities.

The activity involved exploring student time-management challenges, generating and evaluating potential product ideas, identifying a target user, analysing potential risks, and developing a visual prototype.

One important part of the activity was recognising that an AI-based solution must address a genuine user problem rather than simply incorporate AI for the sake of using the technology.

I also learned that AI-generated suggestions need to be evaluated carefully. For example, an academic planning assistant could produce incorrect deadlines or unrealistic study schedules. These risks need to be considered when designing the system.

This laboratory improved my ability to use large language models for brainstorming, analysis, product planning, and prototype development. It also highlighted the importance of human judgement, user requirements, and responsible AI design.

### 2.3 Lab 03 – Tiny Transformer

This laboratory introduced the practical concepts behind transformer-based language models through the exploration of a Tiny Transformer.

The activity helped develop my understanding of how transformer architectures process input sequences and learn relationships between tokens. It also provided an opportunity to explore the underlying components and operations involved in transformer-based language modelling.

An important learning point was understanding that large language models are built upon several interconnected components rather than functioning as simple text-generation programs.

This laboratory strengthened my understanding of transformer architectures and provided a foundation for exploring more advanced language model techniques.

### 2.4 Lab 04 – LoRA and QLoRA

This laboratory focused on parameter-efficient fine-tuning techniques, particularly Low-Rank Adaptation (LoRA) and Quantized Low-Rank Adaptation (QLoRA).

Through this activity, I developed an understanding of how an existing language model can be adapted for a particular task without necessarily updating all of its original parameters.

I learned that LoRA uses additional low-rank trainable components to adapt a model, while QLoRA combines this approach with model quantization to reduce memory requirements during fine-tuning.

An important lesson from this laboratory was that adapting large language models can require significant computational resources. Parameter-efficient techniques provide alternative approaches that can make fine-tuning more practical in resource-constrained environments.

This laboratory improved my understanding of model adaptation and the importance of balancing computational requirements with model performance.

### 2.5 Lab 05 – Hybrid Retrieval-Augmented Generation (RAG)

This laboratory explored how Retrieval-Augmented Generation can improve the ability of a language model to answer questions using information from external documents.

The practical work involved a University Knowledge Assistant that uses uploaded university documents to retrieve relevant information and generate answers.

The basic RAG approach used dense vector retrieval. The enhanced approach combined BM25 keyword retrieval and dense vector retrieval using Reciprocal Rank Fusion (RRF), followed by Cross-Encoder reranking.

The implementation involved Python, Streamlit, ChromaDB, Ollama, Qwen3 Embedding 0.6B, and Llama 3.2. The enhanced retrieval pipeline also used the `cross-encoder/ms-marco-MiniLM-L-6-v2` model.

A particularly valuable part of this laboratory was evaluating the basic and enhanced systems using the same dataset of 28 questions, consisting of 22 answerable questions and 6 unanswerable questions.

The experimental results showed that the enhanced RAG system improved several retrieval and answer-quality measurements:

| Evaluation Metric | Basic RAG | Enhanced RAG |
|---|---:|---:|
| Recall@5 | 0.9091 | 0.9545 |
| Mean Reciprocal Rank (MRR) | 0.6614 | 0.7515 |
| Answer Correctness | 61.4% | 65.9% |
| Average Retrieval Latency | 0.519 s | 1.4278 s |

The results demonstrated that combining keyword-based and semantic retrieval, followed by reranking, improved retrieval performance and answer correctness in this experiment. However, the enhanced approach also increased average retrieval latency.

This was an important learning experience because it demonstrated that improving one aspect of an AI system can introduce trade-offs elsewhere. A system should therefore be evaluated using multiple metrics rather than relying on a single performance measurement.

Overall, this laboratory strengthened my understanding of document processing, embeddings, vector databases, hybrid retrieval, reranking, language model integration, and experimental evaluation.

### 2.6 Lab 06 – Tool-Using AI Agent

This laboratory focused on AI agents and the use of tools to extend the capabilities of a language model beyond generating text responses.

Through the practical activity, I explored the concept of connecting an AI model with external tools so that it can perform actions or obtain additional information when required.

One of the key concepts I learned was the difference between a conventional language model response and a tool-using agent. A language model primarily generates responses based on its input and learned knowledge, whereas an agent can use available tools as part of a process to complete a task.

This activity improved my understanding of how AI agents can be designed to support more interactive and task-oriented applications.

It also highlighted the importance of tool selection, appropriate inputs, execution results, and checking whether an action has produced the expected outcome.

## 3. Overall Knowledge and Skills Gained

Completing these laboratory activities helped me develop knowledge and practical skills across several areas of artificial intelligence.

**Machine Learning:** I strengthened my understanding of the basic machine learning workflow, data preparation, model implementation, and performance evaluation.

**Large Language Models:** I gained practical experience exploring how LLMs can support problem-solving, idea generation, and the development of AI-based applications.

**Transformer Architectures:** I developed a better understanding of the components and principles behind transformer-based language models.

**Fine-Tuning:** I learned about LoRA and QLoRA and how parameter-efficient techniques can reduce the resources required to adapt language models.

**Retrieval-Augmented Generation:** I gained experience with document-based question answering, embeddings, vector databases, hybrid retrieval, and reranking.

**AI Agents:** I developed an understanding of how language models can interact with tools to perform tasks beyond ordinary text generation.

**Development and Documentation:** I improved my ability to organise project files, work with development tools, maintain a GitHub repository, document implementation procedures, and present technical results.

## 4. Challenges and Lessons Learned

Throughout the practical activities, I recognised that implementing AI systems involves more than understanding individual concepts. It also requires configuring tools, managing dependencies, understanding how different components interact, testing implementations, and analysing the results.

One important challenge was understanding the relationship between the different components of AI systems. For example, developing a RAG application requires more than connecting a language model to documents. Document processing, chunking, embeddings, retrieval, ranking, and answer generation must work together.

The RAG evaluation also demonstrated that a technically more advanced system does not automatically provide the best overall performance. Although the enhanced approach improved retrieval quality and answer correctness in the experiment, it also introduced additional latency.

Another important lesson was the need to evaluate AI-generated outputs critically. Large language models can produce useful suggestions and responses, but their outputs should not automatically be treated as accurate. This is particularly important in applications involving academic information, deadlines, and other decisions where incorrect information could affect users.

Maintaining the portfolio using GitHub also helped me understand the importance of version control, meaningful file organisation, and keeping implementation evidence together with its supporting documentation.

## 5. Responsible and Effective Use of Generative AI

The practical activities also helped me recognise the importance of using generative AI responsibly.

AI tools can support tasks such as brainstorming, explaining technical concepts, exploring alternative approaches, and assisting with development. However, their outputs require human review and verification.

The SmartSemester AI activity highlighted potential risks such as incorrect information, unrealistic recommendations, privacy concerns, and overdependence on automated suggestions.

Similarly, the RAG activity demonstrated the importance of retrieving relevant information and evaluating generated answers against reference information.

I therefore recognise that AI systems should be designed and used with attention to accuracy, transparency, privacy, limitations, and human oversight.

## 6. Overall Reflection and Future Development

Looking back at the laboratory activities, I can see how my understanding developed from fundamental machine learning concepts towards more advanced applications involving large language models and AI agents.

Each laboratory introduced a different area of artificial intelligence, while also building on concepts explored in earlier sessions. The activities helped me understand not only how different AI techniques work, but also how they can be combined to develop practical applications.

The most valuable aspect of the module was the opportunity to move beyond theoretical explanations and explore practical implementations. Working with transformer models, fine-tuning techniques, retrieval systems, and AI agents helped me develop a stronger understanding of the technical considerations involved in building AI-powered applications.

In the future, I would like to continue improving my knowledge of large language models, experiment with different model architectures, explore more advanced fine-tuning methods, and develop AI applications that solve practical problems.

I also aim to improve my ability to evaluate AI systems systematically by considering accuracy, reliability, efficiency, and limitations rather than focusing only on whether an application works.

Overall, this module has provided a valuable foundation for my continued learning in artificial intelligence and generative AI. The practical experience gained through these laboratory activities has improved my technical understanding, problem-solving approach, and confidence in exploring and developing AI-based solutions.

## 7. Conclusion

The PUSL3205 practical portfolio represents my learning journey across machine learning, large language models, transformer architectures, LoRA and QLoRA, Hybrid RAG, and tool-using AI agents.

Through the laboratory activities, I gained practical exposure to implementing AI concepts, experimenting with different techniques, evaluating results, identifying limitations, and documenting technical work.

The experience has helped me develop a stronger foundation in modern AI technologies and a clearer understanding of the opportunities and challenges involved in building practical AI applications.

**This portfolio brings together the practical work completed throughout the module and reflects the knowledge and skills I have developed during the learning process.**