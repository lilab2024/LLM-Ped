import json
import os
import csv
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import LogitsProcessorList


# ======================= 1. 配置 =======================
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

base_model_path = "../model/Qwen3-4B"
lora_path = "../train/checkpoint/baselora-Qwen3-4B/checkpoint-700"

domain_shot="../train/prompt_domain.txt"

device = "cuda"

# 4-bit 量化
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

# ======================= 2. 加载模型 =======================
tokenizer_model_path="../model/Qwen3-4B"
tokenizer = AutoTokenizer.from_pretrained(tokenizer_model_path, trust_remote_code=True)

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

model = PeftModel.from_pretrained(base_model, lora_path)
model.eval()




def build_prompt(instruction, inp):
    messages = [
        {
            "role": "system",
            "content": f"{instruction} "
        },
        {
            "role": "user",
            "content": f"Input: {inp} "
        }
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )




cot="""\n
-Here are some steps to guide you on how to think:
Step 1: Analyze vehicle attributes.Through relevant knowledge and one's own reasoning.
Step 2: Evaluate road conditions.Through relevant knowledge, pictures and one's own reasoning.
Step 3: Analyze pedestrian-related characteristics.Through relevant knowledge and one's own reasoning.
Step 4: Establish the priority of factors influencing driver yielding behavior. Prioritize the following features: Vehicle speed, Crossing width (major), Opposite direction yield, Presence of parking lots, Presence of Restaurants/Bars, Distance to the nearest park, and Distance to the nearest school. Then combine the other characteristics to get the final result, and the reason for the result.
Step 5: Result and reson.
"""


def build_prompt_NOthink_domain(instruction,domain_shot_data,inp):
    messages = [
        {
            "role": "system",
            "content": f"{instruction}"
            +"Based on domain knowledge , analyze step by step and finally provide the answer along with the reasons."
            +f"\n{domain_shot_data}"+cot
        },
        {
            "role": "user",
            "content": f"Input: {inp}"
        }
    ]
#and cases
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

def generate_answer(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=5000,
            do_sample=True,  # 平 determinism

            temperature=0.7,    # 对应Temperature=0.7
            top_p=0.8,          # 对应TopP=0.8
            top_k=20,           # 对应TopK=20
            min_p=0.0
                    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)



y_true = []
y_pred = []

with open(domain_shot, "r", encoding="utf-8") as f:
    domain_shot_data = f.read()



for i in range(1,19):
    output_csv = f"Cascaded_Retrieval-Augmented_Fine-Tuning/test/result/baselora-Qwen3-4B/output{i}.csv"
    test_file = f"Cascaded_Retrieval-Augmented_Fine-Tuning/dataset/test_dataset/location_{i}.json"
    with open(test_file, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for idx, item in enumerate(test_data, start=1):
            instruction = item["instruction"]
            inp = item["input"]

            prompt=build_prompt_NOthink_domain(instruction,domain_shot_data,inp)
            response = generate_answer(prompt)

            # 直接写一行
            writer.writerow([response])

            print(f"第 {idx} 条写入完成：{response}")

    print(f"--------{i}Location完成----------")

print(f"所有模型回答已写入 {output_csv}")
