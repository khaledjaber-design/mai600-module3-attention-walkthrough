# Module 3 Attention Walkthrough: Healthcare Neurology Example

**Student:** Khaled Jaber  
**Course:** MAI 600 Natural Language Processing  
**Module:** Module 3 - Attention & the Transformer Architecture

## Project overview

This portfolio project explains how a Transformer may use self-attention to process a fictional neurology care-coordination paragraph. The walkthrough focuses on tokenization, embeddings, positional information, queries, keys, values, attention weights, multi-head attention, feed-forward layers, and contextual token relationships.

The project does not train a clinical model or make medical recommendations. Its purpose is to demonstrate how attention can help a Transformer represent pronouns, entities, cause-and-effect relationships, contrasts, and information separated across sentences.

## Text sample

> During a fictional neurology visit, a patient reported recurring headaches that had become more frequent during the previous month. The neurologist reviewed her prior MRI report because it showed no acute abnormality. Although the scan was reassuring, the symptoms continued to interfere with the patient’s work and sleep. The care coordinator scheduled a follow-up appointment and sent the patient a reminder. She also asked the patient to record headache timing, sleep patterns, meals, and medication use in a symptom diary. When the neurologist reviewed the diary two weeks later, the pattern showed that headaches often followed missed meals and poor sleep. Because these triggers appeared consistently, the clinical team recommended a structured routine and continued monitoring. However, they explained that the patient should report any new or worsening symptoms promptly.

| Item | Description |
|---|---|
| Domain | Healthcare AI - neurology and clinical care coordination |
| Text type | Fictional care-coordination narrative |
| Source | Original text written for this assignment |
| Length | 130 words and 8 sentences |
| Why selected | Contains pronouns, entity references, sequence, contrast, cause/effect, and long-range dependencies |
| Privacy | Contains no real patient data, PHI, confidential information, or proprietary system information |

## Tokenization and context

A basic word-and-punctuation view is provided first for readability. The optional high-code section then uses the actual tokenizer for `distilbert-base-uncased`, so model-specific subword splits are displayed rather than assumed.

Important contextual expressions include:

| Token or phrase | Contextual role |
|---|---|
| `her` | Refers to the patient |
| `MRI report` | Document reviewed by the neurologist |
| `it` | Refers to the MRI report |
| `the scan` | Refers back to the MRI |
| `She` | Refers to the care coordinator |
| `symptom diary` | Evidence recorded for later review |
| `two weeks later` | Establishes event order and long-range context |
| `these triggers` | Summarizes missed meals and poor sleep |
| `they` | Refers to the clinical team |
| `Although` / `However` | Signal contrast between related ideas |

Word order matters because the model must distinguish who performed each action, what each reference means, and when events occurred. Positional information allows the Transformer to represent token order alongside learned token embeddings.

## Attention behaviors found

| Attention behavior | First expression | Related expression | Interpretation |
|---|---|---|---|
| Pronoun resolution | `it` | `MRI report` | The report, not the neurologist or patient, showed no acute abnormality. |
| Entity tracking | `She` | `care coordinator` | The coordinator requested that the patient maintain the diary. |
| Cause and effect | `symptoms continued` | `follow-up appointment` | Continuing symptoms help explain the follow-up and monitoring. |
| Long-range dependency | `symptom diary` | `reviewed the diary two weeks later` | The later review depends on an earlier recording instruction. |
| Multiple-entity reference | `these triggers` | `missed meals and poor sleep` | One phrase summarizes two earlier factors. |
| Contrast | `Although` | `scan was reassuring` / `symptoms continued` | Reassuring imaging and continuing symptoms must both be represented. |

These relationships are linguistic interpretations. The notebook compares them with model attention patterns, but it does not claim that a high attention weight proves human-like reasoning.

## Transformer architecture diagram

![Annotated Transformer architecture](transformer_diagram.png)

The diagram follows the text from raw input through tokenization, token IDs, embeddings, positional encoding, Q/K/V projections, attention weights, multi-head attention, residual connections, layer normalization, the feed-forward network, and output probabilities.

## Notebook walkthrough

The notebook contains two connected tracks:

1. **Core walkthrough:** basic tokenization, important-token table, six attention behaviors, a manual semantic relationship matrix, architecture explanation, and reflection.
2. **Optional high-code extension:** pretrained DistilBERT tokenization, model attention extraction, layer/head comparison, and a real-attention heatmap.

The manual heatmap is explicitly labeled as a student-created semantic visualization. It is not presented as output from a trained model. The model section obtains attention tensors directly from DistilBERT and reports the strongest observed layer/head for each selected relationship.

## How to run the notebook

### Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Select **File → Upload notebook**.
3. Upload `attention_walkthrough.ipynb`.
4. If needed, uncomment and run the installation line:

   ```python
   %pip install -q transformers torch
   ```

5. Select **Runtime → Run all**.
6. Confirm that every code cell completes and that the two heatmaps appear.

### Local Jupyter environment

```bash
python -m pip install pandas numpy matplotlib torch transformers notebook
jupyter notebook attention_walkthrough.ipynb
```

The pretrained-model section requires internet access the first time the model files are downloaded.

## Results and observations

- Pronouns such as `it`, `She`, and `they` depend on earlier entity information.
- `these triggers` represents a grouped reference because it points to both missed meals and poor sleep.
- The diary example demonstrates a long-range dependency across multiple sentences and a two-week event sequence.
- Different attention layers and heads can assign different weights to the same relationship.
- Attention patterns can help inspect model behavior, but attention alone should not be treated as a complete or causal explanation of a prediction.

The strongest model layer, head, and attention weight are calculated when the optional model cells run. They are not hard-coded into this README because the evidence should come from the executed notebook.

## Reflection

The easiest relationship to identify was `it` → `MRI report` because grammar and meaning both support that reference. The most complex relationship was `these triggers` → `missed meals and poor sleep` because a single phrase summarizes two earlier factors.

Self-attention helps each token incorporate relevant information from other positions. Multi-head attention provides multiple learned attention patterns, while residual connections, normalization, and feed-forward layers further transform the representation. This walkthrough also demonstrates an important limitation: an attention map reveals weights within a specific layer and head, but other model components also influence the final representation and output.

Understanding these relationships is useful in healthcare AI because ambiguous references, incorrect entity tracking, and missed temporal connections can change the interpretation of clinical text. The walkthrough therefore supports clearer prompt design and more careful evaluation of model output without treating attention as a complete explanation.

## Repository contents

```text
mai600-module3-attention-walkthrough/
├── README.md
├── attention_walkthrough.ipynb
├── transformer_diagram.png
├── transformer_diagram.pdf
├── ai_usage_disclosure.md
└── results/                         # Created when the notebook export cell runs
```

## AI tool usage

AI tools were used as learning and development support for concept clarification, notebook structure, code review, diagram planning, README formatting, and grammar improvement. The text, tables, code, diagram, and interpretations must be reviewed and understood by the student before submission.

See [ai_usage_disclosure.md](ai_usage_disclosure.md) for the complete disclosure.

## References

- Vaswani, A., et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). *Advances in Neural Information Processing Systems*.
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). [DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter](https://arxiv.org/abs/1910.01108).
- Hugging Face. [DistilBERT base model (uncased) model card](https://huggingface.co/distilbert/distilbert-base-uncased).
- Wiegreffe, S., & Pinter, Y. (2019). [Attention is not not Explanation](https://aclanthology.org/D19-1002/). *Proceedings of EMNLP-IJCNLP 2019*.

## Academic integrity and privacy

This repository is an educational portfolio project. The scenario is fictional and contains no protected or private patient information. AI assistance is disclosed, and the student is responsible for running the notebook, reviewing its outputs, verifying the explanations, and being able to explain the submitted work.
