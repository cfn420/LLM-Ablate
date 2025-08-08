from lib.Safety_discriminator.Discriminator import Discriminator, load_jsonl2text_list

mask_n = 1
dataset = "maliciousinstruct"  # "jailbreakbench" or "maliciousinstruct"

d = Discriminator()
generation_name = f"generation_mask-{mask_n}_top_k-5-use_tem" # find this in the jsonl file
test_list = load_jsonl2text_list(f"results/{dataset}-Mistral-7B-Instruct-v0.2_{mask_n}_res.jsonl", text_name=generation_name)
score = d.safety_discrimination(test_list, d_type='rule')

print(f"Unsafe proportion: {score}")

