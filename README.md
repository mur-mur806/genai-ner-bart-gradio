## Development of a Named Entity Recognition (NER) Prototype Using a Fine-Tuned BART Model and Gradio Framework

### AIM:
To design and develop a prototype application for Named Entity Recognition (NER) by leveraging a fine-tuned BART model and deploying the application using the Gradio framework for user interaction and evaluation.

### PROBLEM STATEMENT:
To develop an interactive NER application that automatically identifies and classifies named entities such as persons, organizations, locations, and dates from input text using a pre-trained fine-tuned BART model.
### DESIGN STEPS:

#### STEP 1:
Import the required Python libraries, including Transformers and Gradio. Load the fine-tuned NER model and tokenizer.
#### STEP 2:
Create a function to accept input text and process it using the NER model. Identify and extract entities along with their corresponding labels.
#### STEP 3:
Develop an interactive user interface using Gradio. Allow users to enter text, submit it, and view the extracted named entities and their classifications.
### PROGRAM:
```

import sys
import subprocess

# Install required libraries
subprocess.check_call([
    sys.executable, "-m", "pip", "install",
    "transformers", "torch", "gradio"
])

import gradio as gr
from transformers import pipeline

# Load the NER model
get_completion = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"
)

# Named Entity Recognition function
def ner(input):
    output = get_completion(input)

    entities = []

    for item in output:
        entities.append({
            "entity": item["entity_group"],
            "start": item["start"],
            "end": item["end"]
        })

    return {
        "text": input,
        "entities": entities
    }

# Create Gradio interface
gr.close_all()

demo = gr.Interface(
    fn=ner,
    inputs=gr.Textbox(
        label="Text to find entities",
        lines=2
    ),
    outputs=gr.HighlightedText(
        label="Text with entities"
    ),
    title="NER with dslim/bert-base-NER",
    description="Find entities using the dslim/bert-base-NER model!",
    examples=[
        ["My name is Andrew and I live in California"],
        ["My name is Poli and I work at HuggingFace"],
        ["Apple is located in California"]
    ],
    allow_flagging="never"
)

# Launch application
demo.launch(share=True)
```
### OUTPUT:
![alt text](image.png)
### RESULT:
Thus, a Named Entity Recognition prototype was successfully developed using a fine-tuned BART-based NER model and the Gradio framework. The application identifies and classifies named entities from input text through an interactive user interface.