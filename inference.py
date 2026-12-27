import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

REPO = "OleksandrKotvytskyi/qwen3-4b-lora"

SYSTEM = (
    'Ти коректор українських текстів. Виправ лише граматичні, орфографічні та '
    'пунктуаційні помилки. Збережи зміст, стиль і поділ на абзаци. '
    'Якщо помилок немає, поверни текст без змін. Виведи лише повний виправлений текст.'
)

tokenizer = AutoTokenizer.from_pretrained(REPO)
model = AutoPeftModelForCausalLM.from_pretrained(REPO, dtype="auto", device_map="auto")
model.eval()


def encode_prompt(tokenizer, source):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": source}]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)


def correct(source):
    input_ids = torch.tensor([encode_prompt(tokenizer, source)], device=model.device)
    source_len = len(tokenizer(source, add_special_tokens=False).input_ids)

    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=int(source_len * 1.5) + 64,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    return tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=True).strip()


print(correct("Вчора я ходив в магазин і купив хліб та молоко"))