# # # # # # """
# # # # # # evals/eval_generator.py

# # # # # # Evaluates the GENERATOR in isolation using golden context.

# # # # # # Generator: Qwen/Qwen2.5-0.5B-Instruct
# # # # # # Judge:     Qwen/Qwen2.5-1.5B-Instruct

# # # # # # Metrics:
# # # # # # - Faithfulness
# # # # # # - Answer Relevancy

# # # # # # Run:
# # # # # #     python3 -m evals.eval_generator
# # # # # # """

# # # # # # import json
# # # # # # import torch

# # # # # # from dotenv import load_dotenv
# # # # # # from json_repair import loads as repair_json
# # # # # # from transformers import AutoTokenizer, AutoModelForCausalLM

# # # # # # from deepeval import evaluate
# # # # # # from deepeval.evaluate import AsyncConfig
# # # # # # from deepeval.test_case import LLMTestCase
# # # # # # from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
# # # # # # from deepeval.models import DeepEvalBaseLLM

# # # # # # from src.generator import generate

# # # # # # load_dotenv()

# # # # # # GOLDEN_PATH = "goldens/faithfulness_dataset.json"
# # # # # # JUDGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
# # # # # # THRESHOLD = 0.7


# # # # # # # ------------------------------------------------------------
# # # # # # # LOCAL QWEN JUDGE
# # # # # # # ------------------------------------------------------------

# # # # # # class LocalQwenLLM(DeepEvalBaseLLM):

# # # # # #     def __init__(self):
# # # # # #         self.model_name = JUDGE_MODEL
# # # # # #         self.device = "mps" if torch.backends.mps.is_available() else "cpu"

# # # # # #         print("Judge device:", self.device)

# # # # # #         self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

# # # # # #         self.model = AutoModelForCausalLM.from_pretrained(
# # # # # #             self.model_name,
# # # # # #             dtype=torch.float16
# # # # # #         ).to(self.device)

# # # # # #         self.model.eval()

# # # # # #     def load_model(self):
# # # # # #         return self.model

# # # # # #     def generate(self, prompt: str, schema=None):

# # # # # #         if schema is not None:
# # # # # #             prompt = f"""
# # # # # # You are an LLM evaluator.

# # # # # # Return ONLY valid JSON matching this schema:

# # # # # # {json.dumps(schema.model_json_schema(), indent=2)}

# # # # # # Rules:
# # # # # # - Return only the JSON object.
# # # # # # - Use double quotes.
# # # # # # - Do not use markdown or ```json.
# # # # # # - Do not add explanations outside the JSON.
# # # # # # - Follow the schema exactly.

# # # # # # Evaluation prompt:

# # # # # # {prompt}
# # # # # # """

# # # # # #         messages = [
# # # # # #             {
# # # # # #                 "role": "system",
# # # # # #                 "content": (
# # # # # #                     "You are a precise LLM evaluator. "
# # # # # #                     "When JSON is requested, return only valid JSON."
# # # # # #                 )
# # # # # #             },
# # # # # #             {"role": "user", "content": prompt}
# # # # # #         ]

# # # # # #         text = self.tokenizer.apply_chat_template(
# # # # # #             messages,
# # # # # #             tokenize=False,
# # # # # #             add_generation_prompt=True
# # # # # #         )

# # # # # #         inputs = self.tokenizer(
# # # # # #             text,
# # # # # #             return_tensors="pt"
# # # # # #         ).to(self.device)

# # # # # #         with torch.no_grad():
# # # # # #             outputs = self.model.generate(
# # # # # #                 **inputs,
# # # # # #                 max_new_tokens=512,
# # # # # #                 do_sample=False,
# # # # # #                 pad_token_id=self.tokenizer.eos_token_id
# # # # # #             )

# # # # # #         response = self.tokenizer.decode(
# # # # # #             outputs[0][inputs["input_ids"].shape[1]:],
# # # # # #             skip_special_tokens=True
# # # # # #         ).strip()

# # # # # #         if schema is None:
# # # # # #             return response

# # # # # #         # Remove markdown fences.
# # # # # #         response = response.removeprefix("```json").removeprefix("```").strip()
# # # # # #         response = response.removesuffix("```").strip()

# # # # # #         # Find JSON.
# # # # # #         starts = [i for i in (response.find("{"), response.find("[")) if i >= 0]

# # # # # #         if not starts:
# # # # # #             raise ValueError(f"Qwen did not return JSON:\n{response}")

# # # # # #         parsed = repair_json(response[min(starts):])

# # # # # #         # Normalize DeepEval verdict output.
# # # # # #         if "verdicts" in getattr(schema, "model_fields", {}):

# # # # # #             if isinstance(parsed, list):
# # # # # #                 parsed = {"verdicts": parsed}

# # # # # #             elif isinstance(parsed, dict) and "verdict" in parsed:
# # # # # #                 parsed = {"verdicts": [parsed]}

# # # # # #             if isinstance(parsed, dict) and isinstance(parsed.get("verdicts"), list):
# # # # # #                 normalized = []

# # # # # #                 for item in parsed["verdicts"]:
# # # # # #                     if not isinstance(item, dict):
# # # # # #                         continue

# # # # # #                     verdict = item.get("verdict", "")
# # # # # #                     reason = item.get("reason", "")

# # # # # #                     # Handle nested verdict produced by small local models.
# # # # # #                     if isinstance(verdict, dict):
# # # # # #                         reason = verdict.get("reason", reason)
# # # # # #                         verdict = verdict.get("verdict", "")

# # # # # #                     normalized.append({
# # # # # #                         "verdict": str(verdict),
# # # # # #                         "reason": str(reason)
# # # # # #                     })

# # # # # #                 parsed["verdicts"] = normalized

# # # # # #         try:
# # # # # #             return schema.model_validate(parsed)

# # # # # #         except Exception as e:
# # # # # #             raise ValueError(
# # # # # #                 "Qwen JSON did not match DeepEval schema.\n\n"
# # # # # #                 f"Parsed:\n{json.dumps(parsed, indent=2)}\n\n"
# # # # # #                 f"Error:\n{e}"
# # # # # #             ) from e

# # # # # #     async def a_generate(self, prompt: str, schema=None):
# # # # # #         return self.generate(prompt, schema)

# # # # # #     def get_model_name(self):
# # # # # #         return self.model_name


# # # # # # # ------------------------------------------------------------
# # # # # # # LOAD GOLDENS + RUN GENERATOR
# # # # # # # ------------------------------------------------------------

# # # # # # with open(GOLDEN_PATH) as f:
# # # # # #     goldens = json.load(f)

# # # # # # test_cases = []

# # # # # # for g in goldens:
# # # # # #     context = g["ideal_context"]
# # # # # #     answer = generate(g["query"], context)

# # # # # #     test_cases.append(
# # # # # #         LLMTestCase(
# # # # # #             input=g["query"],
# # # # # #             actual_output=answer,
# # # # # #             retrieval_context=context
# # # # # #         )
# # # # # #     )

# # # # # # print(f"Evaluating {len(test_cases)} test cases...")


# # # # # # # ------------------------------------------------------------
# # # # # # # EVALUATE
# # # # # # # ------------------------------------------------------------

# # # # # # judge = LocalQwenLLM()

# # # # # # metrics = [
# # # # # #     FaithfulnessMetric(
# # # # # #         threshold=THRESHOLD,
# # # # # #         model=judge,
# # # # # #         include_reason=True
# # # # # #     ),
# # # # # #     AnswerRelevancyMetric(
# # # # # #         threshold=THRESHOLD,
# # # # # #         model=judge,
# # # # # #         include_reason=True
# # # # # #     )
# # # # # # ]

# # # # # # evaluate(
# # # # # #     test_cases=test_cases,
# # # # # #     metrics=metrics,
# # # # # #     async_config=AsyncConfig(run_async=True),
# # # # # #     hyperparameters={
# # # # # #         "generator": "Qwen/Qwen2.5-0.5B-Instruct",
# # # # # #         "generator_device": "mps",
# # # # # #         "generator_dtype": "float16",
# # # # # #         "judge_model": JUDGE_MODEL,
# # # # # #         "judge_device": "mps",
# # # # # #         "judge_dtype": "float16",
# # # # # #         "max_new_tokens": 128,
# # # # # #         "threshold": THRESHOLD,
# # # # # #         "golden_set": GOLDEN_PATH
# # # # # #     }
# # # # # # )











# # # # # """
# # # # # evals/eval_generator.py

# # # # # Evaluates the GENERATOR in isolation using golden context.

# # # # # Generator: Qwen/Qwen2.5-0.5B-Instruct
# # # # # Judge:     Qwen/Qwen2.5-1.5B-Instruct

# # # # # Metrics:
# # # # # - Faithfulness
# # # # # - Answer Relevancy

# # # # # Run:
# # # # #     python3 -m evals.eval_generator
# # # # # """

# # # # # import json
# # # # # import torch

# # # # # from evals.harness import summarize_by_metric
# # # # # from dotenv import load_dotenv
# # # # # from json_repair import loads as repair_json
# # # # # from transformers import AutoTokenizer, AutoModelForCausalLM

# # # # # from deepeval import evaluate
# # # # # from deepeval.evaluate import AsyncConfig
# # # # # from deepeval.test_case import LLMTestCase
# # # # # from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
# # # # # from deepeval.models import DeepEvalBaseLLM

# # # # # from src.generator import generate

# # # # # load_dotenv()

# # # # # GOLDEN_PATH = "goldens/faithfulness_dataset.json"
# # # # # JUDGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
# # # # # THRESHOLD = 0.7


# # # # # # ------------------------------------------------------------
# # # # # # LOCAL QWEN JUDGE
# # # # # # ------------------------------------------------------------

# # # # # class LocalQwenLLM(DeepEvalBaseLLM):

# # # # #     def __init__(self):
# # # # #         self.model_name = JUDGE_MODEL
# # # # #         self.device = "mps" if torch.backends.mps.is_available() else "cpu"

# # # # #         print("Judge device:", self.device)

# # # # #         self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

# # # # #         self.model = AutoModelForCausalLM.from_pretrained(
# # # # #             self.model_name,
# # # # #             dtype=torch.float16
# # # # #         ).to(self.device)

# # # # #         self.model.eval()

# # # # #     def load_model(self):
# # # # #         return self.model

# # # # #     def generate(self, prompt: str, schema=None):

# # # # #         if schema is not None:
# # # # #             prompt = f"""
# # # # # You are an LLM evaluator.

# # # # # Return ONLY valid JSON matching this schema:

# # # # # {json.dumps(schema.model_json_schema(), indent=2)}

# # # # # Rules:
# # # # # - Return only the JSON object.
# # # # # - Use double quotes.
# # # # # - Do not use markdown or ```json.
# # # # # - Do not add explanations outside the JSON.
# # # # # - Follow the schema exactly.

# # # # # Evaluation prompt:

# # # # # {prompt}
# # # # # """

# # # # #         messages = [
# # # # #             {
# # # # #                 "role": "system",
# # # # #                 "content": (
# # # # #                     "You are a precise LLM evaluator. "
# # # # #                     "When JSON is requested, return only valid JSON."
# # # # #                 )
# # # # #             },
# # # # #             {"role": "user", "content": prompt}
# # # # #         ]

# # # # #         text = self.tokenizer.apply_chat_template(
# # # # #             messages,
# # # # #             tokenize=False,
# # # # #             add_generation_prompt=True
# # # # #         )

# # # # #         inputs = self.tokenizer(
# # # # #             text,
# # # # #             return_tensors="pt"
# # # # #         ).to(self.device)

# # # # #         with torch.no_grad():
# # # # #             outputs = self.model.generate(
# # # # #                 **inputs,
# # # # #                 max_new_tokens=512,
# # # # #                 do_sample=False,
# # # # #                 pad_token_id=self.tokenizer.eos_token_id
# # # # #             )

# # # # #         response = self.tokenizer.decode(
# # # # #             outputs[0][inputs["input_ids"].shape[1]:],
# # # # #             skip_special_tokens=True
# # # # #         ).strip()

# # # # #         if schema is None:
# # # # #             return response

# # # # #         # Remove markdown fences.
# # # # #         response = response.removeprefix("```json").removeprefix("```").strip()
# # # # #         response = response.removesuffix("```").strip()

# # # # #         # Find JSON.
# # # # #         starts = [i for i in (response.find("{"), response.find("[")) if i >= 0]

# # # # #         if not starts:
# # # # #             raise ValueError(f"Qwen did not return JSON:\n{response}")

# # # # #         parsed = repair_json(response[min(starts):])

# # # # #         # Normalize DeepEval verdict output.
# # # # #         if "verdicts" in getattr(schema, "model_fields", {}):

# # # # #             if isinstance(parsed, list):
# # # # #                 parsed = {"verdicts": parsed}

# # # # #             elif isinstance(parsed, dict) and "verdict" in parsed:
# # # # #                 parsed = {"verdicts": [parsed]}

# # # # #             if isinstance(parsed, dict) and isinstance(parsed.get("verdicts"), list):
# # # # #                 normalized = []

# # # # #                 for item in parsed["verdicts"]:
# # # # #                     if not isinstance(item, dict):
# # # # #                         continue

# # # # #                     verdict = item.get("verdict", "")
# # # # #                     reason = item.get("reason", "")

# # # # #                     # Handle nested verdict produced by small local models.
# # # # #                     if isinstance(verdict, dict):
# # # # #                         reason = verdict.get("reason", reason)
# # # # #                         verdict = verdict.get("verdict", "")

# # # # #                     normalized.append({
# # # # #                         "verdict": str(verdict),
# # # # #                         "reason": str(reason)
# # # # #                     })

# # # # #                 parsed["verdicts"] = normalized

# # # # #         try:
# # # # #             return schema.model_validate(parsed)

# # # # #         except Exception as e:
# # # # #             raise ValueError(
# # # # #                 "Qwen JSON did not match DeepEval schema.\n\n"
# # # # #                 f"Parsed:\n{json.dumps(parsed, indent=2)}\n\n"
# # # # #                 f"Error:\n{e}"
# # # # #             ) from e

# # # # #     async def a_generate(self, prompt: str, schema=None):
# # # # #         return self.generate(prompt, schema)

# # # # #     def get_model_name(self):
# # # # #         return self.model_name


# # # # # # ------------------------------------------------------------
# # # # # # LOAD GOLDENS + RUN GENERATOR
# # # # # # ------------------------------------------------------------

# # # # # def run():

# # # # #     with open(GOLDEN_PATH) as f:
# # # # #         goldens = json.load(f)

# # # # #     test_cases = []

# # # # #     for g in goldens:
# # # # #         context = g["ideal_context"]
# # # # #         answer = generate(g["query"], context)

# # # # #         test_cases.append(
# # # # #             LLMTestCase(
# # # # #                 input=g["query"],
# # # # #                 actual_output=answer,
# # # # #                 retrieval_context=context
# # # # #             )
# # # # #         )

# # # # #     print(f"Evaluating {len(test_cases)} test cases...")

# # # # #     # ------------------------------------------------------------
# # # # #     # EVALUATE
# # # # #     # ------------------------------------------------------------

# # # # #     judge = LocalQwenLLM()

# # # # #     metrics = [
# # # # #         FaithfulnessMetric(
# # # # #             threshold=THRESHOLD,
# # # # #             model=judge,
# # # # #             include_reason=True
# # # # #         ),
# # # # #         AnswerRelevancyMetric(
# # # # #             threshold=THRESHOLD,
# # # # #             model=judge,
# # # # #             include_reason=True
# # # # #         )
# # # # #     ]

# # # # #     result = evaluate(
# # # # #         test_cases=test_cases,
# # # # #         metrics=metrics,
# # # # #         async_config=AsyncConfig(run_async=True),
# # # # #         hyperparameters={
# # # # #             "generator": "Qwen/Qwen2.5-0.5B-Instruct",
# # # # #             "generator_device": "mps",
# # # # #             "generator_dtype": "float16",
# # # # #             "judge_model": JUDGE_MODEL,
# # # # #             "judge_device": "mps",
# # # # #             "judge_dtype": "float16",
# # # # #             "max_new_tokens": 128,
# # # # #             "threshold": THRESHOLD,
# # # # #             "golden_set": GOLDEN_PATH
# # # # #         }
# # # # #     )

# # # # #     return summarize_by_metric(result)


# # # # # def run_local():
# # # # #     return run()


# # # # # if __name__ == "__main__":
# # # # #     run_local()






















# """
# evals/eval_generator.py

# Evaluates the GENERATOR in isolation using golden context.

# Generator: Qwen/Qwen2.5-0.5B-Instruct
# Judge:     Qwen/Qwen2.5-1.5B-Instruct

# Metrics:
# - Faithfulness
# - Answer Relevancy

# Run:
#     python3 -m evals.eval_generator
# """

# import json
# import torch

# from evals.harness import summarize_by_metric
# from dotenv import load_dotenv
# from json_repair import loads as repair_json
# from transformers import AutoTokenizer, AutoModelForCausalLM

# from deepeval import evaluate
# from deepeval.evaluate import AsyncConfig
# from deepeval.test_case import LLMTestCase
# from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
# from deepeval.models import DeepEvalBaseLLM

# from src.generator import generate

# load_dotenv()


# # ------------------------------------------------------------
# # CONFIGURATION
# # ------------------------------------------------------------

# GOLDEN_PATH = "goldens/faithfulness_dataset.json"

# GENERATOR_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
# JUDGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# THRESHOLD = 0.7
# MAX_NEW_TOKENS = 256


# # ------------------------------------------------------------
# # LOCAL QWEN JUDGE
# # ------------------------------------------------------------

# class LocalQwenLLM(DeepEvalBaseLLM):

#     def __init__(self):

#         self.model_name = JUDGE_MODEL

#         self.device = (
#             "mps"
#             if torch.backends.mps.is_available()
#             else "cpu"
#         )

#         print("Judge device:", self.device)

#         self.tokenizer = AutoTokenizer.from_pretrained(
#             self.model_name
#         )

#         self.model = AutoModelForCausalLM.from_pretrained(
#             self.model_name,
#             dtype=torch.float16
#         ).to(self.device)

#         self.model.eval()

#     def load_model(self):
#         return self.model

#     def generate(self, prompt: str, schema=None):

#         # ----------------------------------------------------
#         # JSON SCHEMA INSTRUCTIONS
#         # ----------------------------------------------------

#         if schema is not None:

#             prompt = f"""
# You are an LLM evaluator.

# Return ONLY valid JSON matching this schema:

# {json.dumps(schema.model_json_schema(), indent=2)}

# Rules:
# - Return only the JSON object.
# - Use double quotes.
# - Do not use markdown or ```json.
# - Do not add explanations outside the JSON.
# - Follow the schema exactly.

# Evaluation prompt:

# {prompt}
# """

#         messages = [
#             {
#                 "role": "system",
#                 "content": (
#                     "You are a precise LLM evaluator. "
#                     "When JSON is requested, return only valid JSON."
#                 )
#             },
#             {
#                 "role": "user",
#                 "content": prompt
#             }
#         ]

#         formatted_prompt = self.tokenizer.apply_chat_template(
#             messages,
#             tokenize=False,
#             add_generation_prompt=True
#         )

#         inputs = self.tokenizer(
#             formatted_prompt,
#             return_tensors="pt"
#         ).to(self.device)

#         with torch.no_grad():

#             outputs = self.model.generate(
#                 **inputs,
#                 max_new_tokens=512,
#                 do_sample=False,
#                 pad_token_id=self.tokenizer.eos_token_id
#             )

#         response = self.tokenizer.decode(
#             outputs[0][inputs["input_ids"].shape[1]:],
#             skip_special_tokens=True
#         ).strip()

#         if schema is None:
#             return response

#         # ----------------------------------------------------
#         # CLEAN JSON RESPONSE
#         # ----------------------------------------------------

#         response = (
#             response
#             .removeprefix("```json")
#             .removeprefix("```")
#             .strip()
#         )

#         response = response.removesuffix("```").strip()

#         starts = [
#             i for i in (
#                 response.find("{"),
#                 response.find("[")
#             )
#             if i >= 0
#         ]

#         if not starts:
#             raise ValueError(
#                 f"Qwen did not return JSON:\n{response}"
#             )

#         parsed = repair_json(response[min(starts):])

#         # ----------------------------------------------------
#         # NORMALIZE DEEPEVAL VERDICTS
#         # ----------------------------------------------------

#         if "verdicts" in getattr(schema, "model_fields", {}):

#             if isinstance(parsed, list):
#                 parsed = {"verdicts": parsed}

#             elif isinstance(parsed, dict) and "verdict" in parsed:
#                 parsed = {"verdicts": [parsed]}

#             if (
#                 isinstance(parsed, dict)
#                 and isinstance(parsed.get("verdicts"), list)
#             ):

#                 normalized = []

#                 for item in parsed["verdicts"]:

#                     if not isinstance(item, dict):
#                         continue

#                     verdict = item.get("verdict", "")
#                     reason = item.get("reason", "")

#                     # Handle nested verdicts.
#                     if isinstance(verdict, dict):

#                         reason = verdict.get(
#                             "reason",
#                             reason
#                         )

#                         verdict = verdict.get(
#                             "verdict",
#                             ""
#                         )

#                     normalized.append({
#                         "verdict": str(verdict),
#                         "reason": str(reason)
#                     })

#                 parsed["verdicts"] = normalized

#         # ----------------------------------------------------
#         # VALIDATE JSON AGAINST SCHEMA
#         # ----------------------------------------------------

#         try:

#             return schema.model_validate(parsed)

#         except Exception as e:

#             raise ValueError(
#                 "Qwen JSON did not match DeepEval schema.\n\n"
#                 f"Parsed:\n{json.dumps(parsed, indent=2)}\n\n"
#                 f"Error:\n{e}"
#             ) from e

#     async def a_generate(self, prompt: str, schema=None):

#         return self.generate(prompt, schema)

#     def get_model_name(self):

#         return self.model_name


# # ------------------------------------------------------------
# # LOAD GOLDENS + RUN GENERATOR
# # ------------------------------------------------------------

# def run():

#     with open(GOLDEN_PATH, encoding="utf-8") as f:

#         goldens = json.load(f)

#     test_cases = []

#     for index, g in enumerate(goldens):

#         context = g["ideal_context"]

#         answer = generate(
#             g["query"],
#             context
#         )

#         test_cases.append(
#             LLMTestCase(
#                 input=g["query"],
#                 actual_output=answer,
#                 retrieval_context=context
#             )
#         )

#         print(
#             f"Generated answer for test case "
#             f"{index + 1}/{len(goldens)}"
#         )

#     print(f"\nEvaluating {len(test_cases)} test cases...")

#     # --------------------------------------------------------
#     # INITIALIZE LOCAL JUDGE
#     # --------------------------------------------------------

#     judge = LocalQwenLLM()

#     # --------------------------------------------------------
#     # EVALUATION METRICS
#     # --------------------------------------------------------

#     metrics = [

#         FaithfulnessMetric(
#             threshold=THRESHOLD,
#             model=judge,
#             include_reason=True
#         ),

#         AnswerRelevancyMetric(
#             threshold=THRESHOLD,
#             model=judge,
#             include_reason=True
#         )

#     ]

#     # --------------------------------------------------------
#     # RUN DEEPEVAL
#     # --------------------------------------------------------

#     result = evaluate(

#         test_cases=test_cases,

#         metrics=metrics,

#         # Sequential evaluation for local MPS stability.
#         async_config=AsyncConfig(run_async=False),

#         hyperparameters={

#             "generator": GENERATOR_MODEL,

#             "generator_device": (
#                 "mps"
#                 if torch.backends.mps.is_available()
#                 else "cpu"
#             ),

#             "generator_dtype": "float16",

#             "judge_model": JUDGE_MODEL,

#             "judge_device": judge.device,

#             "judge_dtype": "float16",

#             "max_new_tokens": MAX_NEW_TOKENS,

#             "repetition_penalty": 1.05,

#             "threshold": THRESHOLD,

#             "golden_set": GOLDEN_PATH

#         }
#     )

#     return summarize_by_metric(result)


# # ------------------------------------------------------------
# # LOCAL EXECUTION
# # ------------------------------------------------------------

# def run_local():

#     return run()


# if __name__ == "__main__":

#     run_local()

















# # """
# # G-11/G-12 generator evaluation using golden contexts.

# # Run:
# #     python3 -m evals.eval_generator

# # This version calls DeepEval metrics directly and sequentially with metric.measure()
# # instead of deepeval.evaluate(). This avoids DeepEval's outer per-test-case
# # execution timeout wrapper, which was interrupting local MPS judge evaluation.
# # """

# # import json
# # import time
# # from pathlib import Path

# # import torch
# # from dotenv import load_dotenv
# # from json_repair import loads as repair_json
# # from transformers import AutoTokenizer, AutoModelForCausalLM

# # from deepeval.test_case import LLMTestCase
# # from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
# # from deepeval.models import DeepEvalBaseLLM

# # from src.generator import (
# #     generate_with_details,
# #     GENERATOR_MODEL,
# #     NLI_MODEL,
# #     DEVICE,
# #     DTYPE,
# #     MAX_NEW_TOKENS,
# #     REPETITION_PENALTY,
# #     ENTAILMENT_THRESHOLD,
# # )

# # load_dotenv()

# # # ---------------------------------------------------------------------
# # # CONFIGURATION
# # # ---------------------------------------------------------------------

# # GOLDEN_PATH = Path("goldens/faithfulness_dataset.json")
# # JUDGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
# # DEEPEVAL_THRESHOLD = 0.7

# # RESULTS_DIR = Path("evals/results")
# # RESULTS_PATH = RESULTS_DIR / "g11_g12_evaluation.json"


# # # ---------------------------------------------------------------------
# # # LOCAL QWEN JUDGE
# # # ---------------------------------------------------------------------

# # class LocalQwenLLM(DeepEvalBaseLLM):
# #     """Local Qwen judge with schema validation and one JSON retry."""

# #     def __init__(self):
# #         self.model_name = JUDGE_MODEL
# #         self.device = "mps" if torch.backends.mps.is_available() else "cpu"
# #         self.dtype = torch.float16 if self.device == "mps" else torch.float32

# #         print("Judge device:", self.device)
# #         print("Loading judge:", self.model_name)

# #         self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

# #         # `dtype` replaces the deprecated `torch_dtype` argument in
# #         # current Transformers releases.
# #         self.model = AutoModelForCausalLM.from_pretrained(
# #             self.model_name,
# #             dtype=self.dtype,
# #         ).to(self.device)
# #         self.model.eval()

# #     def load_model(self):
# #         return self.model

# #     def generate(self, prompt: str, schema=None):
# #         schema_prompt = prompt

# #         if schema is not None:
# #             schema_json = json.dumps(
# #                 schema.model_json_schema(),
# #                 indent=2,
# #             )

# #             schema_prompt = f"""
# # You are a precise evaluation assistant.

# # Return a valid JSON object matching this schema exactly:

# # {schema_json}

# # Important:
# # - Include every required field.
# # - Do not return an empty object.
# # - Do not omit required lists.
# # - Use double quotes.
# # - Return JSON only.
# # - Do not include markdown.

# # Task:
# # {prompt}
# # """

# #         last_error = None
# #         last_response = ""

# #         for attempt in range(2):
# #             current_prompt = schema_prompt

# #             if attempt == 1:
# #                 current_prompt += """

# # Your previous response was invalid.
# # Carefully follow the JSON schema.
# # Include all required fields and their values.
# # Return one complete JSON object only.
# # """

# #             messages = [
# #                 {
# #                     "role": "system",
# #                     "content": (
# #                         "You are a precise evaluator. "
# #                         "Follow the requested output schema exactly."
# #                     ),
# #                 },
# #                 {
# #                     "role": "user",
# #                     "content": current_prompt,
# #                 },
# #             ]

# #             formatted_prompt = self.tokenizer.apply_chat_template(
# #                 messages,
# #                 tokenize=False,
# #                 add_generation_prompt=True,
# #             )

# #             inputs = self.tokenizer(
# #                 formatted_prompt,
# #                 return_tensors="pt",
# #                 truncation=True,
# #                 max_length=8192,
# #             )
# #             inputs = {
# #                 key: value.to(self.device)
# #                 for key, value in inputs.items()
# #             }

# #             with torch.inference_mode():
# #                 outputs = self.model.generate(
# #                     **inputs,
# #                     max_new_tokens=512,
# #                     do_sample=False,
# #                     eos_token_id=self.tokenizer.eos_token_id,
# #                     pad_token_id=(
# #                         self.tokenizer.pad_token_id
# #                         if self.tokenizer.pad_token_id is not None
# #                         else self.tokenizer.eos_token_id
# #                     ),
# #                 )

# #             response = self.tokenizer.decode(
# #                 outputs[0][inputs["input_ids"].shape[1]:],
# #                 skip_special_tokens=True,
# #             ).strip()

# #             last_response = response

# #             if schema is None:
# #                 return response

# #             try:
# #                 cleaned = (
# #                     response
# #                     .removeprefix("```json")
# #                     .removeprefix("```")
# #                     .strip()
# #                     .removesuffix("```")
# #                     .strip()
# #                 )

# #                 starts = [
# #                     index
# #                     for index in (cleaned.find("{"), cleaned.find("["))
# #                     if index >= 0
# #                 ]
# #                 if not starts:
# #                     raise ValueError("No JSON object or list found.")

# #                 parsed = repair_json(cleaned[min(starts):])
# #                 fields = getattr(schema, "model_fields", {})

# #                 # Normalize DeepEval Claims schema.
# #                 if "claims" in fields:
# #                     if isinstance(parsed, list):
# #                         parsed = {"claims": parsed}
# #                     elif isinstance(parsed, dict) and "claims" not in parsed:
# #                         if isinstance(parsed.get("claim"), list):
# #                             parsed = {"claims": parsed["claim"]}
# #                         elif isinstance(parsed.get("claim"), str):
# #                             parsed = {"claims": [parsed["claim"]]}

# #                 # Normalize DeepEval Verdicts schema.
# #                 if "verdicts" in fields:
# #                     if isinstance(parsed, list):
# #                         parsed = {"verdicts": parsed}
# #                     elif isinstance(parsed, dict) and "verdict" in parsed:
# #                         parsed = {"verdicts": [parsed]}

# #                     if isinstance(parsed, dict):
# #                         verdicts = parsed.get("verdicts")
# #                         if isinstance(verdicts, list):
# #                             normalized = []

# #                             for item in verdicts:
# #                                 if not isinstance(item, dict):
# #                                     continue

# #                                 verdict = item.get("verdict", "")
# #                                 reason = item.get("reason", "")

# #                                 if isinstance(verdict, dict):
# #                                     reason = verdict.get("reason", reason)
# #                                     verdict = verdict.get("verdict", "")

# #                                 normalized.append({
# #                                     "verdict": str(verdict),
# #                                     "reason": str(reason),
# #                                 })

# #                             parsed["verdicts"] = normalized

# #                 return schema.model_validate(parsed)

# #             except Exception as exc:
# #                 last_error = exc
# #                 print(
# #                     f"Judge JSON attempt {attempt + 1}/2 failed: {exc}"
# #                 )

# #         raise ValueError(
# #             "Local Qwen judge failed to produce valid DeepEval JSON "
# #             "after two attempts.\n"
# #             f"Last response:\n{last_response}\n"
# #             f"Last error:\n{last_error}"
# #         ) from last_error

# #     async def a_generate(self, prompt: str, schema=None):
# #         # DeepEval may call this method in async contexts.
# #         # The evaluation loop below is deliberately synchronous.
# #         return self.generate(prompt, schema)

# #     def get_model_name(self):
# #         return self.model_name


# # # ---------------------------------------------------------------------
# # # GENERATOR RUN + CLAIM VERIFICATION STATISTICS
# # # ---------------------------------------------------------------------

# # def generate_test_cases(goldens):
# #     test_cases = []
# #     generation_stats = {
# #         "passed_first_attempt": 0,
# #         "passed_after_retry": 0,
# #         "abstained": 0,
# #         "final_verification_failures": 0,
# #         "claims_checked": 0,
# #         "unsupported_claims_reported_by_verifier": 0,
# #     }

# #     for index, golden in enumerate(goldens, start=1):
# #         query = golden["query"]
# #         context = golden["ideal_context"]

# #         details = generate_with_details(query, context)

# #         if details["abstained"]:
# #             generation_stats["abstained"] += 1
# #         elif details["retry_used"]:
# #             generation_stats["passed_after_retry"] += 1
# #         else:
# #             generation_stats["passed_first_attempt"] += 1

# #         if not details["verification_passed"]:
# #             generation_stats["final_verification_failures"] += 1

# #         generation_stats["claims_checked"] += len(details["claim_results"])
# #         generation_stats["unsupported_claims_reported_by_verifier"] += len(
# #             details["unsupported_claims"]
# #         )

# #         test_cases.append(
# #             LLMTestCase(
# #                 input=query,
# #                 actual_output=details["answer"],
# #                 retrieval_context=context,
# #             )
# #         )

# #         print(
# #             f"[{index}/{len(goldens)}] "
# #             f"verified={details['verification_passed']} | "
# #             f"retry={details['retry_used']} | "
# #             f"abstained={details['abstained']} | "
# #             f"claims={len(details['claim_results'])}"
# #         )

# #     return test_cases, generation_stats


# # # ---------------------------------------------------------------------
# # # DIRECT SEQUENTIAL DEEPEVAL
# # # ---------------------------------------------------------------------

# # def run_metric_sequentially(metric, test_cases, metric_name):
# #     """
# #     Measure one test case at a time.

# #     Deliberately avoids deepeval.evaluate(), whose outer execution wrapper
# #     caused the observed TimeoutError with the local MPS judge.
# #     """
# #     rows = []

# #     print(f"\nStarting metric: {metric_name}")

# #     for index, test_case in enumerate(test_cases, start=1):
# #         started = time.time()

# #         try:
# #             metric.measure(test_case)

# #             score = getattr(metric, "score", None)
# #             success = getattr(metric, "success", None)
# #             reason = getattr(metric, "reason", None)

# #             row = {
# #                 "test_case": index,
# #                 "score": float(score) if score is not None else None,
# #                 "success": bool(success) if success is not None else None,
# #                 "reason": str(reason) if reason is not None else None,
# #                 "error": None,
# #                 "elapsed_seconds": round(time.time() - started, 2),
# #             }

# #             print(
# #                 f"{metric_name} [{index}/{len(test_cases)}]: "
# #                 f"score={row['score']} | "
# #                 f"success={row['success']} | "
# #                 f"time={row['elapsed_seconds']}s"
# #             )

# #         except Exception as exc:
# #             row = {
# #                 "test_case": index,
# #                 "score": None,
# #                 "success": None,
# #                 "reason": None,
# #                 "error": f"{type(exc).__name__}: {exc}",
# #                 "elapsed_seconds": round(time.time() - started, 2),
# #             }

# #             print(
# #                 f"{metric_name} [{index}/{len(test_cases)}] ERROR: "
# #                 f"{row['error']}"
# #             )

# #         rows.append(row)

# #     valid_scores = [
# #         row["score"] for row in rows
# #         if row["score"] is not None
# #     ]
# #     valid_success = [
# #         row["success"] for row in rows
# #         if row["success"] is not None
# #     ]

# #     summary = {
# #         "metric": metric_name,
# #         "threshold": DEEPEVAL_THRESHOLD,
# #         "evaluated_cases": len(valid_scores),
# #         "failed_cases": sum(1 for row in rows if row["error"] is not None),
# #         "average_score": (
# #             round(sum(valid_scores) / len(valid_scores), 4)
# #             if valid_scores else None
# #         ),
# #         "pass_count": sum(1 for value in valid_success if value),
# #         "pass_rate_percent": (
# #             round(
# #                 100 * sum(1 for value in valid_success if value)
# #                 / len(valid_success),
# #                 2,
# #             )
# #             if valid_success else None
# #         ),
# #         "case_results": rows,
# #     }

# #     return summary


# # # ---------------------------------------------------------------------
# # # MAIN
# # # ---------------------------------------------------------------------

# # def run():
# #     if not GOLDEN_PATH.exists():
# #         raise FileNotFoundError(
# #             f"Golden dataset not found: {GOLDEN_PATH.resolve()}"
# #         )

# #     with GOLDEN_PATH.open(encoding="utf-8") as file:
# #         goldens = json.load(file)

# #     if not isinstance(goldens, list) or not goldens:
# #         raise ValueError("Golden dataset must be a non-empty JSON list.")

# #     print(f"Loaded {len(goldens)} golden examples.")

# #     test_cases, generation_stats = generate_test_cases(goldens)

# #     print("\nG-11/G-12 generation statistics:")
# #     for key, value in generation_stats.items():
# #         print(f"{key}: {value}")

# #     print("\nLoading local DeepEval judge...")
# #     judge = LocalQwenLLM()

# #     # Construct metrics once. Each metric is measured synchronously,
# #     # one test case at a time.
# #     faithfulness_metric = FaithfulnessMetric(
# #         threshold=DEEPEVAL_THRESHOLD,
# #         model=judge,
# #         include_reason=True,
# #     )

# #     relevancy_metric = AnswerRelevancyMetric(
# #         threshold=DEEPEVAL_THRESHOLD,
# #         model=judge,
# #         include_reason=True,
# #     )

# #     faithfulness_summary = run_metric_sequentially(
# #         faithfulness_metric,
# #         test_cases,
# #         "Faithfulness",
# #     )

# #     relevancy_summary = run_metric_sequentially(
# #         relevancy_metric,
# #         test_cases,
# #         "Answer Relevancy",
# #     )

# #     final_results = {
# #         "experiment": "G-11-G-12",
# #         "golden_dataset": str(GOLDEN_PATH),
# #         "generator_model": GENERATOR_MODEL,
# #         "nli_verifier": NLI_MODEL,
# #         "judge_model": JUDGE_MODEL,
# #         "device": DEVICE,
# #         "generator_dtype": str(DTYPE),
# #         "max_new_tokens": MAX_NEW_TOKENS,
# #         "repetition_penalty": REPETITION_PENALTY,
# #         "nli_entailment_threshold": ENTAILMENT_THRESHOLD,
# #         "deepeval_threshold": DEEPEVAL_THRESHOLD,
# #         "evaluation_method": "direct_sequential_metric_measure",
# #         "generation_statistics": generation_stats,
# #         "faithfulness": faithfulness_summary,
# #         "answer_relevancy": relevancy_summary,
# #     }

# #     RESULTS_DIR.mkdir(parents=True, exist_ok=True)
# #     with RESULTS_PATH.open("w", encoding="utf-8") as file:
# #         json.dump(final_results, file, indent=2, ensure_ascii=False)

# #     print("\n" + "=" * 60)
# #     print("FINAL G-11/G-12 EVALUATION SUMMARY")
# #     print("=" * 60)

# #     for summary in (faithfulness_summary, relevancy_summary):
# #         print(f"\n{summary['metric']}")
# #         print("Average score:", summary["average_score"])
# #         print("Pass count:", summary["pass_count"])
# #         print("Pass rate:", summary["pass_rate_percent"], "%")
# #         print("Failed cases:", summary["failed_cases"])

# #     print(f"\nFull results saved to: {RESULTS_PATH}")
# #     return final_results


# # def run_local():
# #     return run()


# # if __name__ == "__main__":
# #     run_local()
















"""
evals/eval_generator.py

Evaluates the GENERATOR in isolation using golden context.

Generator: Qwen/Qwen2.5-0.5B-Instruct
Judge:     Qwen/Qwen2.5-1.5B-Instruct

Metrics:
- Faithfulness
- Answer Relevancy

Run:
    python3 -m evals.eval_generator
"""

import json
import torch

from evals.harness import summarize_by_metric
from dotenv import load_dotenv
from json_repair import loads as repair_json
from transformers import AutoTokenizer, AutoModelForCausalLM

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from deepeval.models import DeepEvalBaseLLM

from src.generator import generate, MAX_NEW_TOKENS, REPETITION_PENALTY

load_dotenv()


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

GOLDEN_PATH = "goldens/faithfulness_dataset.json"

GENERATOR_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
JUDGE_MODEL = JUDGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct" #"Qwen/Qwen2.5-3B-Instruct" 

THRESHOLD = 0.7


# ------------------------------------------------------------
# LOCAL QWEN JUDGE
# ------------------------------------------------------------

class LocalQwenLLM(DeepEvalBaseLLM):

    def __init__(self):

        self.model_name = JUDGE_MODEL

        self.device = (
            "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )

        print("Judge device:", self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=torch.float16
        ).to(self.device)

        self.model.eval()

    def load_model(self):
        return self.model

    def generate(self, prompt: str, schema=None):

        # ----------------------------------------------------
        # JSON SCHEMA INSTRUCTIONS
        # ----------------------------------------------------

        if schema is not None:

            prompt = f"""
You are an LLM evaluator.

Return ONLY valid JSON matching this schema:

{json.dumps(schema.model_json_schema(), indent=2)}

Rules:
- Return only the JSON object.
- Use double quotes.
- Do not use markdown or ```json.
- Do not add explanations outside the JSON.
- Follow the schema exactly.

Evaluation prompt:

{prompt}
"""

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a precise LLM evaluator. "
                    "When JSON is requested, return only valid JSON."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        formatted_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )

        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).strip()

        if schema is None:
            return response

        # ----------------------------------------------------
        # CLEAN JSON RESPONSE
        # ----------------------------------------------------

        response = (
            response
            .removeprefix("```json")
            .removeprefix("```")
            .strip()
        )

        response = response.removesuffix("```").strip()

        starts = [
            i for i in (
                response.find("{"),
                response.find("[")
            )
            if i >= 0
        ]

        if not starts:
            raise ValueError(
                f"Qwen did not return JSON:\n{response}"
            )

        parsed = repair_json(response[min(starts):])

        # ----------------------------------------------------
        # NORMALIZE DEEPEVAL VERDICTS
        # ----------------------------------------------------

        if "verdicts" in getattr(schema, "model_fields", {}):

            if isinstance(parsed, list):
                parsed = {"verdicts": parsed}

            elif isinstance(parsed, dict) and "verdict" in parsed:
                parsed = {"verdicts": [parsed]}

            if (
                isinstance(parsed, dict)
                and isinstance(parsed.get("verdicts"), list)
            ):

                normalized = []

                for item in parsed["verdicts"]:

                    if not isinstance(item, dict):
                        continue

                    verdict = item.get("verdict", "")
                    reason = item.get("reason", "")

                    # Handle nested verdicts.
                    if isinstance(verdict, dict):

                        reason = verdict.get(
                            "reason",
                            reason
                        )

                        verdict = verdict.get(
                            "verdict",
                            ""
                        )

                    normalized.append({
                        "verdict": str(verdict),
                        "reason": str(reason)
                    })

                parsed["verdicts"] = normalized

        # ----------------------------------------------------
        # VALIDATE JSON AGAINST SCHEMA
        # ----------------------------------------------------

        try:

            return schema.model_validate(parsed)

        except Exception as e:

            raise ValueError(
                "Qwen JSON did not match DeepEval schema.\n\n"
                f"Parsed:\n{json.dumps(parsed, indent=2)}\n\n"
                f"Error:\n{e}"
            ) from e

    async def a_generate(self, prompt: str, schema=None):

        return self.generate(prompt, schema)

    def get_model_name(self):

        return self.model_name


# ------------------------------------------------------------
# LOAD GOLDENS + RUN GENERATOR
# ------------------------------------------------------------

def run():

    with open(GOLDEN_PATH, encoding="utf-8") as f:

        goldens = json.load(f)

    test_cases = []

    for index, g in enumerate(goldens):

        context = g["ideal_context"]

        answer = generate(
            g["query"],
            context
        )

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=answer,
                retrieval_context=context
            )
        )

        print(
            f"Generated answer for test case "
            f"{index + 1}/{len(goldens)}"
        )

    print(f"\nEvaluating {len(test_cases)} test cases...")

    # --------------------------------------------------------
    # INITIALIZE LOCAL JUDGE
    # --------------------------------------------------------

    judge = LocalQwenLLM()

    # --------------------------------------------------------
    # EVALUATION METRICS
    # --------------------------------------------------------

    metrics = [

        FaithfulnessMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True
        ),

        AnswerRelevancyMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True
        )

    ]

    # --------------------------------------------------------
    # RUN DEEPEVAL
    # --------------------------------------------------------

    result = evaluate(

        test_cases=test_cases,

        metrics=metrics,

        # Sequential evaluation for local MPS stability.
        async_config=AsyncConfig(run_async=False),

        hyperparameters={

            "generator": GENERATOR_MODEL,

            "generator_device": (
                "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            ),

            "generator_dtype": "float16",

            "judge_model": JUDGE_MODEL,

            "judge_device": judge.device,

            "judge_dtype": "float16",

            "max_new_tokens": MAX_NEW_TOKENS,

            "repetition_penalty": 0.80, #1.05,

            "threshold": THRESHOLD,

            "golden_set": GOLDEN_PATH

        }
    )

    return summarize_by_metric(result)


# ------------------------------------------------------------
# LOCAL EXECUTION
# ------------------------------------------------------------

def run_local():

    return run()


if __name__ == "__main__":

    run_local()
