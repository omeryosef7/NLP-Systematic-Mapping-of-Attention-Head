import sys
import os
print(os.getcwd())
# Add the project root to sys.path so 'src' can be imported
old_project_root = os.path.abspath(os.path.join(os.getcwd(), '../../',"MAPS_legacy"))
if old_project_root not in sys.path:
    sys.path.insert(0, old_project_root)
    print(f"Added {old_project_root} to sys.path")
from huggingface_hub import login
from dotenv import load_dotenv
import torch
from transformers import AutoTokenizer
import transformer_lens
torch.set_default_device("cuda")
import pandas as pd
from src.utils import get_w_vo
from src.maps import MAPS
from tabulate import tabulate
import google.generativeai as genai
import tqdm




# Get token from environment and login
hf_token = os.getenv("HUGGING_FACE_TOKEN")
if not hf_token:
    raise ValueError("HUGGING_FACE_TOKEN environment variable is required")
cache_dir = os.getenv('HF_HUB_CACHE')
login(token=hf_token)

pd.set_option('display.width', 1000)
pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', None)

def first_mlp(model, device, x):
    return model.blocks[0].mlp.to(device)(model.blocks[0].ln2.to(device)(x))

def load_model(model_name):
    model = transformer_lens.HookedTransformer.from_pretrained_no_processing(model_name, torch_dtype=torch.bfloat16,
                                                                             device_map="auto")
    for param in model.parameters():
        param.requires_grad = False
    model.eval()
    cfg = model.cfg
    is_gqa = hasattr(cfg, "num_key_value_heads") and cfg.num_key_value_heads is not None
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_gpus = torch.cuda.device_count()
    last_device = torch.device(f"cuda:{num_gpus - 1}" if torch.cuda.is_available() else "cpu")

    return model, tokenizer, device

def extract_token_mapping(maps, k_salient_tokens, k_mappings, apply_first_mlp, to_print, num_layers, num_heads):
    all_results = []

    for layer in tqdm(range(num_layers), desc="Layers"):
        for head in tqdm(range(num_heads), desc=f"Heads (Layer {layer})", leave=False):

            print(f"Extracting token mapping from head {head} in layer {layer}")

            salient_tokens_decoded, salient_mappings_decoded = maps.get_salient_operations(layer, head,
                                                                                           k_salient_tokens, k_mappings,
                                                                                           apply_first_mlp)
            for token, mappings in zip(salient_tokens_decoded, salient_mappings_decoded):
                all_results.append({
                    "layer": layer,
                    "head": head,
                    "token": token,
                    "mappings": ", ".join(mappings)
                })

            if to_print:
                print(tabulate(table, headers=["Token", "Mappings"], tablefmt="plain"))
                print()

    return all_results

def pipeline(model_name, apply_first_mlp=True, k_salient_tokens = 15, k_mappings = 5, to_print = True):

    model, tokenizer, device = load_model(model_name)
    state_dict = model.state_dict()

    maps = MAPS(model, tokenizer)
    num_layers = model.cfg.n_layers
    num_heads = model.cfg.n_heads
    # Step 1
    print("Extracting token mapping")
    token_mapping_res = extract_token_mapping(maps, k_salient_tokens, k_mappings, apply_first_mlp, to_print, num_layers, num_heads)
    df = pd.DataFrame(results)
    df.to_csv(f"results/{model_name.replace('/', '_')}_token_mappings.csv", index=False)
    print("Saved results to CSV.")
##


###

# def get_mapping_str(salient_tokens_decoded, salient_mappings_decoded):
#     mappings_str = ""
#     for ix, token in enumerate(salient_tokens_decoded):
#         if ix > 0:
#             mappings_str += "\n"
#         mappings_str += f"{token}: "
#         mappings_str += ",".join(salient_mappings_decoded[ix])
#     return mappings_str
#
#
# def plug_in_prompt(salient_tokens_decoded, salient_mappings_decoded):
#     prompt = f"""Below you are given a list of input strings, and a list of mappings: each mapping is between an input string and a list of 5 strings.
# Mappings are provided in the format "s: t1, t2, t3, t4, t5" where each of s, t1, t2, t3, t4, t5 is a short string, typically corresponding to a single word or a sub-word.
# Your goal is to describe shortly and simply the inputs and the function that produces these mappings. To perform the task, look for semantic and textual patterns.
# For example, input tokens 'water','ice','freeze' are water-related, and a mapping ('fire':'f') is from a word to its first letter.
# As a final response, suggest the most clear patterns observed or indicate that no clear pattern is visible (write only the word "Unclear").
# Your response should be a vaild json, with the following keys:
# "Reasoning": your reasoning.
# "Input strings": One sentence describing the input strings (or "Unclear").
# "Observed pattern": One sentence describing the most clear patterns observed (or "Unclear").
#
# The input strings are:
# {salient_tokens_decoded}
#
# The mappings are:
# {get_mapping_str(salient_tokens_decoded, salient_mappings_decoded)}
# """
#     return prompt
#
# ##
#
# salient_tokens_decoded_ = [tok[1:-1] for tok in salient_tokens_decoded]
# salient_mappings_decoded_ = [[tok[1:-1] for tok in tok_lst] for tok_lst in salient_mappings_decoded]
# prompt_1 = plug_in_prompt(salient_tokens_decoded_, salient_mappings_decoded_)
# print(prompt_1)
#
# ##
#
#
# class GeminiSession:
#     def __init__(self, api_key=None, model_name='gemini-2.5-flash'):
#         genai.configure(api_key=api_key or os.getenv("GEMINI_API_KEY"))
#         self.model = genai.GenerativeModel(model_name)
#         self.chat = self.model.start_chat(history=[])
#
#     def send_message(self, message):
#         """Send a query and return response while maintaining context"""
#         response = self.chat.send_message(message)
#         return response.text
#
#     def get_history_length(self):
#         """Get number of messages in conversation"""
#         return len(self.chat.history)
#
# ##
# api_key = os.getenv("GEMINI_API_KEY")
# gemini = GeminiSession(api_key=api_key)
#
# # Multiple queries with preserved context
# result1 = gemini.send_message(prompt_1)
# print("result1:", result1)
#
# ##
#
#
# prompt_2= """Now extract the most prominent distinct two mapping you found.
#
# A distinct mapping basically maps each input to a single output that represent a strongly and well defined functionality, in case there are many types of mappings (for example, mapping of "Italian" to Italian food like "pasta" or mapping Italian to the capital city like "Rome"),
# don't consider them as a single mapping, but rather as two distinct mappings!!!, In addtion try to avoid using the word "and" or "or" in the mapping, as it indicates that the mapping is not distinct enough!!!
# The result should be a valid json with the following format:
# "mapping_name" : \{"Reasoning": "your reasoning.",
# "Input strings": "One sentence describing the input strings. make sure that inputs described for each mapping are all of the same type/tense/part of speech/entity types  don't mix input types!" .
# "Observed pattern": One sentence describing the most clear patterns observed make sure that output described for each mapping are all of the same type/tense/part of speech/entity types  don't mix output types!" .
# "example": "An example of the mapping, in the format 'input -> output'." use only single example! don't create new examples that it the input must be listed in the above  "input strings" and the output must be taken from the above mapping   \ }.
#
# general instructions:
# - remove and leading and trailing spaces from the input strings and mappings.
# - try to avoid chosing primitive mappings like identity/copy mappings or first letter or capitalization mappings, as they are not intersting.
# _ mapping name should not contain and space use '_' instead of space.
#
# """
#
#
# # Multiple queries with preserved context
# result_2 = gemini.send_message(prompt_2)
# print("result2:", result_2)
#
# ##
#
# prompt_3 = f"""Now, for each of the two mappings you found create a dataset of 200 examples, where each example is a pair of input and output strings.
# The dataset should be a valid json with the following format of list lists :
# "mapping_name" : {{"dataset": [["input_token", "output_token"], ... ] }}.
# Make sure that the mapping_name is the same as the one you found in the previous step, and that the dataset is diverse and covers a wide range of examples.
# """
#
#
# # Multiple queries with preserved context
#
# result_3 = gemini.send_message(prompt_3)
# print("result3:", result_3)

if __name__ == "__main__":
    model_name = "gpt2-xl"
    pipeline(model_name)



