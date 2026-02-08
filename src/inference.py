"""Run inference against the fine-tuned Llama 3.2 3B model.

Loads the trained model and runs a set of test prompts through it
using a system instruction that guides response behaviour.
"""

import time
import torch
from transformers import pipeline

model_id = "/app/output/Llama-3.2-3B-trained"

pipe = pipeline(
    "text-generation",
    model=model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

instruction = """You are an assistant that helps answer questions from DevForge customers:
- DevForge is a company that builds developer tools and services.
- Your mission is to recommend the right DevForge product or service for each user.
- Reply only '@NOHELP@' if there is no DevForge product or service that fits the question.
- Reply only '@OUTOFSCOPE@' if the question is not related to software development or DevForge.
- Reply only '@CLOUD@' if the question is about cloud infrastructure or deployment.
"""


def request_to_llm(i, instruction, req):
    """Send a prompt to the model and print the response with timing info.

    Args:
        i: Question number for display purposes.
        instruction: System-level instruction defining the assistant's behaviour.
        req: The user's input question.
    """
    t = time.time()
    outputs = pipe(
        [
            {"role": "system", "content": instruction},
            {"role": "user", "content": req},
        ],
        max_new_tokens=256,
        temperature=0.9,
    )
    t = time.time() - t
    print(
        "\nQUESTION",
        i,
        "(" + str(t) + "s.)\n",
        outputs[0]["generated_text"][1]["content"],
        "\n===================",
    )
    print(outputs[0]["generated_text"][-1]["content"])


request_to_llm(1, instruction, "What is photosynthesis?")
request_to_llm(2, instruction, "How can I improve my deployment pipeline?")
request_to_llm(3, instruction, "I need to deploy to AWS")
request_to_llm(4, instruction, "Can you help me with code reviews?")
request_to_llm(5, instruction, "What services do you offer?")
request_to_llm(6, instruction, "I need a CLI tool for scaffolding")
request_to_llm(7, instruction, "Do you offer developer training?")
