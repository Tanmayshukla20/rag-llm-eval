
# # # # # # evals/eval_rag_pipeline.py

# # # # # import json
# # # # # import torch
# # # # # from json_repair import loads as repair_json
# # # # # from dotenv import load_dotenv
# # # # # from transformers import AutoTokenizer, AutoModelForCausalLM

# # # # # from deepeval import evaluate
# # # # # from deepeval.evaluate import AsyncConfig
# # # # # from deepeval.test_case import LLMTestCase
# # # # # from deepeval.metrics import (
# # # # #     FaithfulnessMetric,
# # # # #     AnswerRelevancyMetric,
# # # # #     ContextualRelevancyMetric,
# # # # # )
# # # # # from deepeval.models import DeepEvalBaseLLM

# # # # # from src.rag_pipeline import RagPipeline

# # # # # load_dotenv()

# # # # # GOLDEN_PATH = "goldens/faithfulness_dataset.json"
# # # # # JUDGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
# # # # # THRESHOLD = 0.7


# # # # # class LocalQwenLLM(DeepEvalBaseLLM):

# # # # #     def __init__(self):
# # # # #         self.model_name = JUDGE_MODEL
# # # # #         self.device = "mps" if torch.backends.mps.is_available() else "cpu"

# # # # #         print("Using device:", self.device)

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
# # # # #             schema_json = json.dumps(
# # # # #                 schema.model_json_schema(),
# # # # #                 indent=2
# # # # #             )

# # # # #             prompt = f"""
# # # # # You are an LLM evaluator.

# # # # # Return ONLY valid JSON matching this schema:

# # # # # {schema_json}

# # # # # STRICT RULES:
# # # # # - Return only the JSON object.
# # # # # - Use double quotes.
# # # # # - Do not use markdown.
# # # # # - Do not use ```json.
# # # # # - Follow the schema exactly.
# # # # # - Do not omit any required field.
# # # # # - Do not rename any field.
# # # # # - Do not add fields that are not required.

# # # # # For every item inside "verdicts":
# # # # # - "verdict" must contain the required verdict.
# # # # # - "reason" must contain the reason for the verdict.
# # # # # - If "statement" exists in the schema, you MUST include "statement".
# # # # # - When "statement" is required, copy the statement being evaluated exactly
# # # # #   from the evaluation prompt. Do not invent or summarize it.

# # # # # Evaluation prompt:

# # # # # {prompt}
# # # # # """

# # # # #         messages = [
# # # # #             {
# # # # #                 "role": "system",
# # # # #                 "content": (
# # # # #                     "You are a precise LLM evaluator. "
# # # # #                     "When JSON is requested, return only valid JSON "
# # # # #                     "that exactly follows the provided schema."
# # # # #                 )
# # # # #             },
# # # # #             {
# # # # #                 "role": "user",
# # # # #                 "content": prompt
# # # # #             }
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
# # # # #                 max_new_tokens=256,
# # # # #                 do_sample=False,
# # # # #                 pad_token_id=self.tokenizer.eos_token_id
# # # # #             )

# # # # #         response = self.tokenizer.decode(
# # # # #             outputs[0][inputs["input_ids"].shape[1]:],
# # # # #             skip_special_tokens=True
# # # # #         ).strip()

# # # # #         if schema is None:
# # # # #             return response

# # # # #         response = (
# # # # #             response
# # # # #             .removeprefix("```json")
# # # # #             .removeprefix("```")
# # # # #             .removesuffix("```")
# # # # #             .strip()
# # # # #         )

# # # # #         starts = [
# # # # #             i for i in (
# # # # #                 response.find("{"),
# # # # #                 response.find("[")
# # # # #             )
# # # # #             if i >= 0
# # # # #         ]

# # # # #         if not starts:
# # # # #             raise ValueError(
# # # # #                 f"Qwen did not return JSON:\n{response}"
# # # # #             )

# # # # #         parsed = repair_json(response[min(starts):])

# # # # #         # --------------------------------------------------------
# # # # #         # NORMALIZE DEEPEVAL VERDICTS
# # # # #         # --------------------------------------------------------

# # # # #         if "verdicts" in getattr(schema, "model_fields", {}):

# # # # #             if isinstance(parsed, list):
# # # # #                 parsed = {"verdicts": parsed}

# # # # #             elif (
# # # # #                 isinstance(parsed, dict)
# # # # #                 and "verdict" in parsed
# # # # #             ):
# # # # #                 parsed = {"verdicts": [parsed]}

# # # # #             if (
# # # # #                 isinstance(parsed, dict)
# # # # #                 and isinstance(parsed.get("verdicts"), list)
# # # # #             ):
# # # # #                 normalized = []

# # # # #                 for item in parsed["verdicts"]:

# # # # #                     if not isinstance(item, dict):
# # # # #                         continue

# # # # #                     statement = item.get("statement", "")
# # # # #                     verdict = item.get("verdict", "")
# # # # #                     reason = item.get("reason", "")

# # # # #                     # Handle Qwen occasionally nesting verdict data.
# # # # #                     if isinstance(verdict, dict):
# # # # #                         nested = verdict

# # # # #                         statement = nested.get(
# # # # #                             "statement",
# # # # #                             statement
# # # # #                         )

# # # # #                         reason = nested.get(
# # # # #                             "reason",
# # # # #                             reason
# # # # #                         )

# # # # #                         verdict = nested.get(
# # # # #                             "verdict",
# # # # #                             ""
# # # # #                         )

# # # # #                     result = {
# # # # #                         "verdict": str(verdict),
# # # # #                         "reason": str(reason)
# # # # #                     }

# # # # #                     # ContextualRelevancyVerdicts requires
# # # # #                     # "statement". Other DeepEval verdict schemas
# # # # #                     # do not necessarily require it.
# # # # #                     if "statement" in item or statement:
# # # # #                         result["statement"] = str(statement)

# # # # #                     normalized.append(result)

# # # # #                 parsed["verdicts"] = normalized

# # # # #         # --------------------------------------------------------
# # # # #         # VALIDATE AGAINST THE EXACT DEEPEVAL SCHEMA
# # # # #         # --------------------------------------------------------

# # # # #         try:
# # # # #             return schema.model_validate(parsed)

# # # # #         except Exception as first_error:

# # # # #             # One repair attempt using Qwen itself.
# # # # #             repair_prompt = f"""
# # # # # Your previous JSON response did not match the required schema.

# # # # # REQUIRED SCHEMA:

# # # # # {json.dumps(schema.model_json_schema(), indent=2)}

# # # # # ORIGINAL EVALUATION:

# # # # # {prompt}

# # # # # PREVIOUS JSON:

# # # # # {json.dumps(parsed, indent=2)}

# # # # # Fix the JSON.

# # # # # STRICT RULES:
# # # # # - Return ONLY valid JSON.
# # # # # - Match the schema exactly.
# # # # # - Do not omit required fields.
# # # # # - Do not rename fields.
# # # # # - If "statement" is required, include it.
# # # # # - Copy each required statement from the original evaluation.
# # # # # - Keep the original verdict and reason whenever possible.

# # # # # Return the corrected JSON only.
# # # # # """

# # # # #             repair_messages = [
# # # # #                 {
# # # # #                     "role": "system",
# # # # #                     "content": (
# # # # #                         "You are a JSON schema repair system. "
# # # # #                         "Return only valid JSON."
# # # # #                     )
# # # # #                 },
# # # # #                 {
# # # # #                     "role": "user",
# # # # #                     "content": repair_prompt
# # # # #                 }
# # # # #             ]

# # # # #             repair_text = self.tokenizer.apply_chat_template(
# # # # #                 repair_messages,
# # # # #                 tokenize=False,
# # # # #                 add_generation_prompt=True
# # # # #             )

# # # # #             repair_inputs = self.tokenizer(
# # # # #                 repair_text,
# # # # #                 return_tensors="pt"
# # # # #             ).to(self.device)

# # # # #             with torch.no_grad():
# # # # #                 repair_outputs = self.model.generate(
# # # # #                     **repair_inputs,
# # # # #                     max_new_tokens=256,
# # # # #                     do_sample=False,
# # # # #                     pad_token_id=self.tokenizer.eos_token_id
# # # # #                 )

# # # # #             repair_response = self.tokenizer.decode(
# # # # #                 repair_outputs[0][
# # # # #                     repair_inputs["input_ids"].shape[1]:
# # # # #                 ],
# # # # #                 skip_special_tokens=True
# # # # #             ).strip()

# # # # #             repair_response = (
# # # # #                 repair_response
# # # # #                 .removeprefix("```json")
# # # # #                 .removeprefix("```")
# # # # #                 .removesuffix("```")
# # # # #                 .strip()
# # # # #             )

# # # # #             repair_starts = [
# # # # #                 i for i in (
# # # # #                     repair_response.find("{"),
# # # # #                     repair_response.find("[")
# # # # #                 )
# # # # #                 if i >= 0
# # # # #             ]

# # # # #             if not repair_starts:
# # # # #                 raise ValueError(
# # # # #                     f"Qwen JSON repair failed:\n{repair_response}"
# # # # #                 ) from first_error

# # # # #             repaired = repair_json(
# # # # #                 repair_response[min(repair_starts):]
# # # # #             )

# # # # #             return schema.model_validate(repaired)

# # # # #     async def a_generate(self, prompt: str, schema=None):
# # # # #         return self.generate(prompt, schema)

# # # # #     def get_model_name(self):
# # # # #         return self.model_name


# # # # # # ------------------------------------------------------------
# # # # # # RUN RAG PIPELINE
# # # # # # ------------------------------------------------------------

# # # # # with open(GOLDEN_PATH) as f:
# # # # #     goldens = json.load(f)

# # # # # rag = RagPipeline()
# # # # # test_cases = []

# # # # # for g in goldens:
# # # # #     result = rag.invoke(g["query"])

# # # # #     test_cases.append(
# # # # #         LLMTestCase(
# # # # #             input=g["query"],
# # # # #             actual_output=result["answer"],
# # # # #             retrieval_context=result["context"]
# # # # #         )
# # # # #     )

# # # # # print(f"Evaluating {len(test_cases)} test cases...")


# # # # # # ------------------------------------------------------------
# # # # # # EVALUATE
# # # # # # ------------------------------------------------------------

# # # # # judge_model = LocalQwenLLM()

# # # # # metrics = [
# # # # #     ContextualRelevancyMetric(
# # # # #         threshold=THRESHOLD,
# # # # #         model=judge_model,
# # # # #         include_reason=True
# # # # #     ),
# # # # #     FaithfulnessMetric(
# # # # #         threshold=THRESHOLD,
# # # # #         model=judge_model,
# # # # #         include_reason=True
# # # # #     ),
# # # # #     AnswerRelevancyMetric(
# # # # #         threshold=THRESHOLD,
# # # # #         model=judge_model,
# # # # #         include_reason=True
# # # # #     )
# # # # # ]

# # # # # evaluate(
# # # # #     test_cases=test_cases,
# # # # #     metrics=metrics,
# # # # #     async_config=AsyncConfig(run_async=False),
# # # # #     hyperparameters={
# # # # #         "rag_pipeline": "RagPipeline",
# # # # #         "judge_model": JUDGE_MODEL,
# # # # #         "judge_device": "mps",
# # # # #         "threshold": THRESHOLD,
# # # # #         "golden_set": GOLDEN_PATH,
# # # # #     }
# # # # # )







# # # # """
# # # # evals/eval_rag_pipeline.py
# # # # """

# # # # # evals/eval_rag_pipeline.py

# # # # import os
# # # # import json
# # # # import torch

# # # # from json_repair import loads as repair_json
# # # # from dotenv import load_dotenv
# # # # from transformers import AutoTokenizer, AutoModelForCausalLM

# # # # from deepeval import evaluate
# # # # from deepeval.evaluate import AsyncConfig
# # # # from deepeval.test_case import LLMTestCase
# # # # from deepeval.metrics import (
# # # #     FaithfulnessMetric,
# # # #     AnswerRelevancyMetric,
# # # #     ContextualRelevancyMetric,
# # # # )
# # # # from deepeval.models import DeepEvalBaseLLM

# # # # os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "600"
# # # # from src.rag_pipeline import RagPipeline
# # # # from evals.harness import summarize_by_metric

# # # # load_dotenv()

# # # # GOLDEN_PATH = "goldens/faithfulness_dataset.json"
# # # # JUDGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
# # # # THRESHOLD = 0.7


# # # # class LocalQwenLLM(DeepEvalBaseLLM):

# # # #     def __init__(self):
# # # #         self.model_name = JUDGE_MODEL
# # # #         self.device = "mps" if torch.backends.mps.is_available() else "cpu"


# # # #         print("Using device:", self.device)


# # # #         self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)


# # # #         self.model = AutoModelForCausalLM.from_pretrained(
# # # #             self.model_name,
# # # #             dtype=torch.float16
# # # #         ).to(self.device)


# # # #         self.model.eval()


# # # #     def load_model(self):
# # # #         return self.model


# # # #     def generate(self, prompt: str, schema=None):


# # # #         if schema is not None:


# # # #             schema_json = json.dumps(
# # # #                 schema.model_json_schema(),
# # # #                 indent=2
# # # #             )

# # # #             prompt = f"""
# # # # You are an LLM evaluator.

# # # # Return ONLY valid JSON matching this schema:


# # # # {schema_json}


# # # # STRICT RULES:


# # # # - Return only the JSON object.
# # # # - Use double quotes.
# # # # - Do not use markdown.
# # # # - Do not use ```json.
# # # # - Follow the schema exactly.
# # # # - Do not omit any required field.
# # # # - Do not rename any field.
# # # # - Do not add fields that are not required.


# # # # For every item inside "verdicts":


# # # # - "verdict" must contain the required verdict.
# # # # - "reason" must contain the reason for the verdict.
# # # # - If "statement" exists in the schema, you MUST include "statement".
# # # # - When "statement" is required, copy the statement being evaluated exactly
# # # #   from the evaluation prompt. Do not invent or summarize it.


# # # # Evaluation prompt:


# # # # {prompt}

# # # # """


# # # #         messages = [
# # # #             {
# # # #                 "role": "system",
# # # #                 "content": (
# # # #                     "You are a precise LLM evaluator. "
# # # #                     "When JSON is requested, return only valid JSON "
# # # #                     "that exactly follows the provided schema."
# # # #                 )
# # # #             },
# # # #             {
# # # #                 "role": "user",
# # # #                 "content": prompt
# # # #             }
# # # #         ]

# # # #         text = self.tokenizer.apply_chat_template(
# # # #             messages,
# # # #             tokenize=False,
# # # #             add_generation_prompt=True
# # # #         )

# # # #         inputs = self.tokenizer(
# # # #             text,
# # # #             return_tensors="pt"
# # # #         ).to(self.device)


# # # #         with torch.no_grad():


# # # #             outputs = self.model.generate(
# # # #                 **inputs,
# # # #                 max_new_tokens=256,
# # # #                 do_sample=False,
# # # #                 pad_token_id=self.tokenizer.eos_token_id
# # # #             )

# # # #         response = self.tokenizer.decode(
# # # #             outputs[0][inputs["input_ids"].shape[1]:],
# # # #             skip_special_tokens=True
# # # #         ).strip()


# # # #         if schema is None:
# # # #             return response


# # # #         response = (
# # # #             response
# # # #             .removeprefix("```json")
# # # #             .removeprefix("```")
# # # #             .removesuffix("```")
# # # #             .strip()
# # # #         )

# # # #         starts = [
# # # #             i for i in (
# # # #                 response.find("{"),
# # # #                 response.find("[")
# # # #             )
# # # #             if i >= 0
# # # #         ]

# # # #         if not starts:
# # # #             raise ValueError(
# # # #                 f"Qwen did not return JSON:\n{response}"
# # # #             )


# # # #         parsed = repair_json(
# # # #             response[min(starts):]
# # # #         )


# # # #         # --------------------------------------------------------
# # # #         # NORMALIZE DEEPEVAL VERDICTS
# # # #         # --------------------------------------------------------


# # # #         if "verdicts" in getattr(schema, "model_fields", {}):


# # # #             if isinstance(parsed, list):
# # # #                 parsed = {"verdicts": parsed}


# # # #             elif (
# # # #                 isinstance(parsed, dict)
# # # #                 and "verdict" in parsed
# # # #             ):
# # # #                 parsed = {"verdicts": [parsed]}

# # # #             if (
# # # #                 isinstance(parsed, dict)
# # # #                 and isinstance(parsed.get("verdicts"), list)
# # # #             ):


# # # #                 normalized = []


# # # #                 for item in parsed["verdicts"]:


# # # #                     if not isinstance(item, dict):
# # # #                         continue


# # # #                     statement = item.get("statement", "")
# # # #                     verdict = item.get("verdict", "")
# # # #                     reason = item.get("reason", "")


# # # #                     # Handle Qwen occasionally nesting verdict data.
# # # #                     if isinstance(verdict, dict):


# # # #                         nested = verdict


# # # #                         statement = nested.get(
# # # #                             "statement",
# # # #                             statement
# # # #                         )

# # # #                         reason = nested.get(
# # # #                             "reason",
# # # #                             reason
# # # #                         )

# # # #                         verdict = nested.get(
# # # #                             "verdict",
# # # #                             ""
# # # #                         )

# # # #                     result = {
# # # #                         "verdict": str(verdict),
# # # #                         "reason": str(reason)
# # # #                     }

# # # #                     # ContextualRelevancyVerdicts requires
# # # #                     # "statement". Other DeepEval verdict schemas
# # # #                     # do not necessarily require it.
# # # #                     if "statement" in item or statement:
# # # #                         result["statement"] = str(statement)


# # # #                     normalized.append(result)


# # # #                 parsed["verdicts"] = normalized


# # # #         # --------------------------------------------------------
# # # #         # VALIDATE AGAINST THE EXACT DEEPEVAL SCHEMA
# # # #         # --------------------------------------------------------


# # # #         try:


# # # #             return schema.model_validate(parsed)


# # # #         except Exception as first_error:


# # # #             # One repair attempt using Qwen itself.
# # # #             repair_prompt = f"""
# # # # Your previous JSON response did not match the required schema.


# # # # REQUIRED SCHEMA:


# # # # {json.dumps(schema.model_json_schema(), indent=2)}


# # # # ORIGINAL EVALUATION:


# # # # {prompt}


# # # # PREVIOUS JSON:


# # # # {json.dumps(parsed, indent=2)}


# # # # Fix the JSON.


# # # # STRICT RULES:


# # # # - Return ONLY valid JSON.
# # # # - Match the schema exactly.
# # # # - Do not omit required fields.
# # # # - Do not rename fields.
# # # # - If "statement" is required, include it.
# # # # - Copy each required statement from the original evaluation.
# # # # - Keep the original verdict and reason whenever possible.


# # # # Return the corrected JSON only.

# # # # """


# # # #             repair_messages = [
# # # #                 {
# # # #                     "role": "system",
# # # #                     "content": (
# # # #                         "You are a JSON schema repair system. "
# # # #                         "Return only valid JSON."
# # # #                     )
# # # #                 },
# # # #                 {
# # # #                     "role": "user",
# # # #                     "content": repair_prompt
# # # #                 }
# # # #             ]

# # # #             repair_text = self.tokenizer.apply_chat_template(
# # # #                 repair_messages,
# # # #                 tokenize=False,
# # # #                 add_generation_prompt=True
# # # #             )

# # # #             repair_inputs = self.tokenizer(
# # # #                 repair_text,
# # # #                 return_tensors="pt"
# # # #             ).to(self.device)


# # # #             with torch.no_grad():


# # # #                 repair_outputs = self.model.generate(
# # # #                     **repair_inputs,
# # # #                     max_new_tokens=256,
# # # #                     do_sample=False,
# # # #                     pad_token_id=self.tokenizer.eos_token_id
# # # #                 )

# # # #             repair_response = self.tokenizer.decode(
# # # #                 repair_outputs[0][
# # # #                     repair_inputs["input_ids"].shape[1]:
# # # #                 ],
# # # #                 skip_special_tokens=True
# # # #             ).strip()

# # # #             repair_response = (
# # # #                 repair_response
# # # #                 .removeprefix("```json")
# # # #                 .removeprefix("```")
# # # #                 .removesuffix("```")
# # # #                 .strip()
# # # #             )

# # # #             repair_starts = [
# # # #                 i for i in (
# # # #                     repair_response.find("{"),
# # # #                     repair_response.find("[")
# # # #                 )
# # # #                 if i >= 0
# # # #             ]


# # # #             if not repair_starts:


# # # #                 raise ValueError(
# # # #                     f"Qwen JSON repair failed:\n{repair_response}"
# # # #                 ) from first_error

# # # #             repaired = repair_json(
# # # #                 repair_response[min(repair_starts):]
# # # #             )


# # # #             return schema.model_validate(repaired)


# # # #     async def a_generate(self, prompt: str, schema=None):
# # # #         return self.generate(prompt, schema)


# # # #     def get_model_name(self):
# # # #         return self.model_name




# # # # # ------------------------------------------------------------
# # # # # RUN RAG PIPELINE
# # # # # ------------------------------------------------------------


# # # # def run(rag):


# # # #     with open(GOLDEN_PATH) as f:
# # # #         goldens = json.load(f)


# # # #     test_cases = []


# # # #     for g in goldens:


# # # #         result = rag.invoke(g["query"])


# # # #         test_cases.append(
# # # #             LLMTestCase(
# # # #                 input=g["query"],
# # # #                 actual_output=result["answer"],
# # # #                 retrieval_context=result["context"]
# # # #             )
# # # #         )


# # # #     print(f"Evaluating {len(test_cases)} test cases...")


# # # #     # ------------------------------------------------------------
# # # #     # EVALUATE
# # # #     # ------------------------------------------------------------


# # # #     judge_model = LocalQwenLLM()


# # # #     metrics = [
# # # #         ContextualRelevancyMetric(
# # # #             threshold=THRESHOLD,
# # # #             model=judge_model,
# # # #             include_reason=True
# # # #         ),
# # # #         FaithfulnessMetric(
# # # #             threshold=THRESHOLD,
# # # #             model=judge_model,
# # # #             include_reason=True
# # # #         ),
# # # #         AnswerRelevancyMetric(
# # # #             threshold=THRESHOLD,
# # # #             model=judge_model,
# # # #             include_reason=True
# # # #         )
# # # #     ]


# # # #     result = evaluate(
# # # #         test_cases=test_cases,
# # # #         metrics=metrics,
# # # #         async_config=AsyncConfig(run_async=False),
# # # #         hyperparameters={
# # # #             "rag_pipeline": "RagPipeline",
# # # #             "judge_model": JUDGE_MODEL,
# # # #             "judge_device": "mps",
# # # #             "threshold": THRESHOLD,
# # # #             "golden_set": GOLDEN_PATH,
# # # #         }
# # # #     )


# # # #     return summarize_by_metric(result)


# # # # def run_local():
# # # #     return run(RagPipeline())


# # # # if __name__ == "__main__":
# # # #     run_local()














"""
End-to-end RAG pipeline evaluation with a local Qwen judge.

Run from the project root:
    python3 -m evals.eval_rag_pipeline

Optional environment variables:
    JUDGE_MODEL=Qwen/Qwen2.5-1.5B-Instruct
    GOLDEN_PATH=goldens/faithfulness_dataset.json
    DEEPEVAL_THRESHOLD=0.7
    DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE=1200
    JUDGE_MAX_NEW_TOKENS=2048
    JUDGE_CONTEXTUAL_MAX_NEW_TOKENS=768
    JUDGE_CONTEXTUAL_RETRY_TOKENS=1024
    CONTEXTUAL_CHUNK_MAX_CHARS=1200
    CONTEXTUAL_CHUNK_MAX_SENTENCES=3

Contextual Relevancy runs in a separate pass on smaller pieces of the
retrieved context. Faithfulness and Answer Relevancy use the original,
unmodified retrieval context.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import torch
from dotenv import load_dotenv
from json_repair import loads as repair_json
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load .env BEFORE importing DeepEval so its settings see the environment.
load_dotenv()

# DeepEval expects a numeric timeout. The string "None" is NOT valid.
_timeout_value = os.getenv(
    "DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "1200"
).strip()
try:
    _timeout_number = float(_timeout_value)
    if _timeout_number <= 0:
        raise ValueError("timeout must be positive")
except (TypeError, ValueError):
    _timeout_number = 1200.0
os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = str(_timeout_number)

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

from evals.harness import summarize_by_metric
from src.rag_pipeline import RagPipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_golden_path_value = Path(
    os.getenv(
        "GOLDEN_PATH",
        str(PROJECT_ROOT / "goldens" / "faithfulness_dataset.json"),
    )
)
GOLDEN_PATH = (
    _golden_path_value
    if _golden_path_value.is_absolute()
    else PROJECT_ROOT / _golden_path_value
)

JUDGE_MODEL = os.getenv("JUDGE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
THRESHOLD = float(os.getenv("DEEPEVAL_THRESHOLD", "0.7"))
MAX_NEW_TOKENS = int(os.getenv("JUDGE_MAX_NEW_TOKENS", "2048"))
CONTEXTUAL_MAX_NEW_TOKENS = int(
    os.getenv("JUDGE_CONTEXTUAL_MAX_NEW_TOKENS", "768")
)
CONTEXTUAL_RETRY_TOKENS = int(
    os.getenv("JUDGE_CONTEXTUAL_RETRY_TOKENS", "1024")
)
CONTEXTUAL_CHUNK_MAX_CHARS = int(
    os.getenv("CONTEXTUAL_CHUNK_MAX_CHARS", "1200")
)
CONTEXTUAL_CHUNK_MAX_SENTENCES = int(
    os.getenv("CONTEXTUAL_CHUNK_MAX_SENTENCES", "3")
)


class LocalQwenLLM(DeepEvalBaseLLM):
    """Local Hugging Face judge compatible with DeepEval schema-based calls."""

    def __init__(self, model_name: str = JUDGE_MODEL):
        self.model_name = model_name
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.max_new_tokens = MAX_NEW_TOKENS

        print(f"Judge model: {self.model_name}")
        print(f"Judge device: {self.device}")
        print(f"Judge max new tokens (standard metrics): {self.max_new_tokens}")
        print(
            "Contextual output limits: "
            f"{CONTEXTUAL_MAX_NEW_TOKENS} tokens, retry {CONTEXTUAL_RETRY_TOKENS} tokens"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model_dtype = torch.float16 if self.device == "mps" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=model_dtype,
        ).to(self.device)
        self.model.eval()

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def load_model(self):
        return self.model

    def get_model_name(self) -> str:
        return self.model_name

    def _generate_text(
        self,
        prompt: str,
        max_new_tokens: int | None = None,
    ) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a careful evaluation assistant. Follow the user's "
                    "instructions exactly. When JSON is requested, output only "
                    "one JSON object matching the requested schema. Do not repeat "
                    "sentences or generate duplicate verdicts."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        rendered_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(
            rendered_prompt,
            return_tensors="pt",
            truncation=True,
        ).to(self.device)

        generation_args = {
            "max_new_tokens": (
                max_new_tokens if max_new_tokens is not None else self.max_new_tokens
            ),
            "do_sample": False,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **generation_args)

        prompt_length = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0][prompt_length:]
        return self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()

    @staticmethod
    def _extract_json_text(response: str) -> str:
        """Extract the first complete JSON object/array from model output."""
        text = response.strip()
        text = text.removeprefix("```json").removeprefix("```").strip()
        if text.endswith("```"):
            text = text[:-3].strip()

        start = next(
            (index for index, char in enumerate(text) if char in "{["),
            None,
        )
        if start is None:
            raise ValueError(
                "Judge did not return a JSON object or array. "
                f"Raw response: {response[:1500]}"
            )

        stack: list[str] = []
        in_string = False
        escaped = False
        matching = {"}": "{", "]": "["}
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
            elif char in "{[":
                stack.append(char)
            elif char in "}]":
                if not stack or stack[-1] != matching[char]:
                    continue
                stack.pop()
                if not stack:
                    return text[start : index + 1]

        return text[start:]

    @staticmethod
    def _parse_json(response: str) -> Any:
        json_text = LocalQwenLLM._extract_json_text(response)
        try:
            return json.loads(json_text)
        except json.JSONDecodeError:
            repaired = repair_json(json_text)
            if repaired is None:
                raise ValueError(
                    f"Could not parse judge JSON. Output: {response[:1500]}"
                )
            return repaired

    @staticmethod
    def _normalize_payload(parsed: Any, schema: type) -> Any:
        """Normalize payload shape only; never fabricate evaluation verdicts."""
        schema_fields = getattr(schema, "model_fields", {})
        if "verdicts" not in schema_fields:
            return parsed

        if isinstance(parsed, list):
            parsed = {"verdicts": parsed}
        elif isinstance(parsed, dict) and "verdict" in parsed:
            parsed = {"verdicts": [parsed]}

        if not isinstance(parsed, dict):
            return parsed

        verdict_items = parsed.get("verdicts")
        if not isinstance(verdict_items, list):
            return parsed

        normalized_items = []
        for item in verdict_items:
            if not isinstance(item, dict):
                normalized_items.append(item)
                continue
            item = dict(item)
            nested_verdict = item.get("verdict")
            if isinstance(nested_verdict, dict):
                merged = dict(item)
                merged.pop("verdict", None)
                merged.update(nested_verdict)
                item = merged
            normalized_items.append(item)

        parsed["verdicts"] = normalized_items
        return parsed

    def _build_schema_prompt(self, evaluation_prompt: str, schema: type) -> str:
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        return f"""
You are an evaluator for a Retrieval-Augmented Generation (RAG) system.

Evaluate the supplied content according to the evaluation instructions.
Return exactly ONE JSON value matching the JSON schema below.

REQUIRED JSON SCHEMA:
{schema_json}

STRICT OUTPUT RULES:
- Output JSON only. No Markdown, code fences, preamble, or explanation.
- Use the exact field names and value types defined by the schema.
- Include every required field.
- Do not invent statements, evidence, or evaluation results.
- Do not repeat statements or create duplicate verdict objects.
- Include statement and reason whenever the schema requires them.
- Use only verdict values permitted by the schema.

EVALUATION INSTRUCTIONS AND DATA:
{evaluation_prompt}

Return the completed JSON now.
""".strip()

    def _repair_schema_response(
        self,
        evaluation_prompt: str,
        schema: type,
        parsed: Any,
        validation_error: Exception,
    ) -> Any:
        """Ask the judge once to repair a non-contextual schema response."""
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        try:
            previous_json = json.dumps(parsed, indent=2, ensure_ascii=False)
        except (TypeError, ValueError):
            previous_json = repr(parsed)

        repair_prompt = f"""
Your previous response failed Pydantic schema validation.

VALIDATION ERROR:
{validation_error}

REQUIRED JSON SCHEMA:
{schema_json}

ORIGINAL EVALUATION INSTRUCTIONS AND DATA:
{evaluation_prompt}

YOUR PREVIOUS PARSED RESPONSE:
{previous_json}

Correct the response so it satisfies the schema exactly.
Do not change the evaluation's meaning and do not invent verdicts.
Return JSON only, with no Markdown or commentary.
""".strip()
        return self._parse_json(self._generate_text(repair_prompt))

    def generate(self, prompt: str, schema=None):
        if schema is None:
            return self._generate_text(prompt)

        evaluation_prompt = prompt
        schema_prompt = self._build_schema_prompt(evaluation_prompt, schema)
        is_contextual_verdicts = schema.__name__ == "ContextualRelevancyVerdicts"
        first_limit = (
            CONTEXTUAL_MAX_NEW_TOKENS if is_contextual_verdicts else MAX_NEW_TOKENS
        )
        raw_response = self._generate_text(
            schema_prompt,
            max_new_tokens=first_limit,
        )

        try:
            parsed = self._parse_json(raw_response)
            parsed = self._normalize_payload(parsed, schema)
            return schema.model_validate(parsed)
        except Exception as first_error:
            print(
                f"[Judge] Structured response failed for {schema.__name__}; "
                "attempting one retry."
            )
            try:
                if is_contextual_verdicts:
                    retry_response = self._generate_text(
                        schema_prompt,
                        max_new_tokens=CONTEXTUAL_RETRY_TOKENS,
                    )
                    repaired = self._parse_json(retry_response)
                else:
                    repaired = self._repair_schema_response(
                        evaluation_prompt=evaluation_prompt,
                        schema=schema,
                        parsed=locals().get("parsed", raw_response),
                        validation_error=first_error,
                    )

                repaired = self._normalize_payload(repaired, schema)
                return schema.model_validate(repaired)
            except Exception as second_error:
                raise ValueError(
                    "Local Qwen judge could not produce a response matching "
                    f"{schema.__name__} after one retry.\n"
                    f"Initial error: {first_error}\n"
                    f"Retry error: {second_error}\n"
                    f"Initial raw response: {raw_response[:2000]}"
                ) from second_error

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema)


def split_context_for_evaluation(
    context_items: list,
    max_chars: int = CONTEXTUAL_CHUNK_MAX_CHARS,
    max_sentences: int = CONTEXTUAL_CHUNK_MAX_SENTENCES,
) -> list[str]:
    """Split retrieved text into bounded pieces, preserving text and order."""
    if max_chars < 200:
        raise ValueError("CONTEXTUAL_CHUNK_MAX_CHARS must be at least 200.")
    if max_sentences < 1:
        raise ValueError("CONTEXTUAL_CHUNK_MAX_SENTENCES must be at least 1.")

    pieces: list[str] = []
    for item in context_items:
        text = str(item).strip()
        if not text:
            continue

        sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
        current: list[str] = []
        current_length = 0

        def flush_current():
            nonlocal current, current_length
            if current:
                pieces.append(" ".join(current))
                current = []
                current_length = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if len(sentence) > max_chars:
                flush_current()
                words = sentence.split()
                fragment = ""
                for word in words:
                    candidate = f"{fragment} {word}".strip()
                    if len(candidate) > max_chars and fragment:
                        pieces.append(fragment)
                        fragment = word
                    else:
                        fragment = candidate
                if fragment:
                    pieces.append(fragment)
                continue

            candidate_length = current_length + len(sentence) + 1
            if current and (
                candidate_length > max_chars or len(current) >= max_sentences
            ):
                flush_current()

            current.append(sentence)
            current_length += len(sentence) + 1

        flush_current()

    return pieces


def build_test_cases(rag: RagPipeline) -> list[LLMTestCase]:
    if not GOLDEN_PATH.exists():
        raise FileNotFoundError(
            f"Golden dataset not found: {GOLDEN_PATH}\n"
            "Set GOLDEN_PATH or place the dataset at the expected location."
        )

    with GOLDEN_PATH.open("r", encoding="utf-8") as file:
        goldens = json.load(file)
    if not isinstance(goldens, list):
        raise ValueError("Golden dataset must be a JSON list.")

    test_cases: list[LLMTestCase] = []
    for index, golden in enumerate(goldens):
        if not isinstance(golden, dict) or not isinstance(golden.get("query"), str):
            raise ValueError(
                f"Golden example #{index} must be an object with a string 'query' field."
            )

        result = rag.invoke(golden["query"])
        if not isinstance(result, dict):
            raise TypeError(
                f"RAG pipeline returned a non-dictionary for example #{index}."
            )

        answer = result.get("answer")
        context = result.get("context")
        if not isinstance(answer, str):
            raise ValueError(f"RAG result for example #{index} has no string 'answer'.")
        if not isinstance(context, list):
            raise ValueError(
                f"RAG result for example #{index} must contain a list 'context'."
            )

        # These original contexts are retained for Faithfulness and
        # Answer Relevancy; they are not modified by contextual chunking.
        test_cases.append(
            LLMTestCase(
                input=golden["query"],
                actual_output=answer,
                retrieval_context=[str(item) for item in context],
            )
        )

    return test_cases


def build_contextual_test_cases(
    original_test_cases: list[LLMTestCase],
) -> list[LLMTestCase]:
    """Create separate chunked cases for Contextual Relevancy only."""
    contextual_cases: list[LLMTestCase] = []
    for index, test_case in enumerate(original_test_cases):
        original_context = test_case.retrieval_context or []
        split_context = split_context_for_evaluation(original_context)
        if not split_context:
            split_context = [""]

        contextual_cases.append(
            LLMTestCase(
                input=test_case.input,
                actual_output=test_case.actual_output,
                retrieval_context=split_context,
            )
        )
        print(
            f"Contextual case #{index}: {len(original_context)} original context "
            f"nodes -> {len(split_context)} smaller pieces"
        )
    return contextual_cases


def _evaluation_hyperparameters(judge_model: LocalQwenLLM) -> dict[str, Any]:
    return {
        "rag_pipeline": "RagPipeline",
        "judge_model": JUDGE_MODEL,
        "judge_device": judge_model.device,
        "threshold": THRESHOLD,
        "golden_set": str(GOLDEN_PATH),
        "judge_max_new_tokens": MAX_NEW_TOKENS,
        "contextual_max_new_tokens": CONTEXTUAL_MAX_NEW_TOKENS,
        "contextual_retry_tokens": CONTEXTUAL_RETRY_TOKENS,
        "contextual_chunk_max_chars": CONTEXTUAL_CHUNK_MAX_CHARS,
        "contextual_chunk_max_sentences": CONTEXTUAL_CHUNK_MAX_SENTENCES,
        "deepeval_timeout_seconds": _timeout_number,
    }


def run(rag: RagPipeline):
    test_cases = build_test_cases(rag)
    print(f"Prepared {len(test_cases)} test cases from {GOLDEN_PATH}.")
    print(f"Evaluation threshold: {THRESHOLD}")

    judge_model = LocalQwenLLM()
    hyperparameters = _evaluation_hyperparameters(judge_model)

    # Pass 1: original retrieval context for the existing two metrics.
    standard_metrics = [
        FaithfulnessMetric(
            threshold=THRESHOLD,
            model=judge_model,
            include_reason=True,
        ),
        AnswerRelevancyMetric(
            threshold=THRESHOLD,
            model=judge_model,
            include_reason=True,
        ),
    ]
    print(
        "\nStarting Faithfulness and Answer Relevancy evaluation "
        "with original retrieval contexts..."
    )
    standard_result = evaluate(
        test_cases=test_cases,
        metrics=standard_metrics,
        async_config=AsyncConfig(run_async=False),
        hyperparameters=hyperparameters,
    )

    # Pass 2: Contextual Relevancy sees smaller pieces. DeepEval evaluates
    # each retrieval-context node separately; smaller nodes bound each verdict
    # generation prompt and reduce the chance of Qwen producing huge JSON.
    contextual_test_cases = build_contextual_test_cases(test_cases)
    contextual_metric = ContextualRelevancyMetric(
        threshold=THRESHOLD,
        model=judge_model,
        include_reason=True,
        async_mode=False,
    )
    print(
        "\nStarting Contextual Relevancy evaluation "
        "with smaller context pieces..."
    )
    contextual_result = evaluate(
        test_cases=contextual_test_cases,
        metrics=[contextual_metric],
        async_config=AsyncConfig(run_async=False),
        hyperparameters=hyperparameters,
    )

    # Merge independent per-metric summaries.
    summary = summarize_by_metric(standard_result)
    summary.update(summarize_by_metric(contextual_result))

    print("\nCombined per-metric summary:")
    for metric_name, values in summary.items():
        print(
            f"{metric_name}: average={values['avg_score']:.3f}, "
            f"pass_rate={values['pass_rate']:.2f}%, n={values['n']}"
        )
    return summary


def run_local():
    return run(RagPipeline())


if __name__ == "__main__":
    run_local()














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

# from src.generator import generate, MAX_NEW_TOKENS, REPETITION_PENALTY

# load_dotenv()


# # ------------------------------------------------------------
# # CONFIGURATION
# # ------------------------------------------------------------

# GOLDEN_PATH = "goldens/faithfulness_dataset.json"

# GENERATOR_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
# JUDGE_MODEL = JUDGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct" #"Qwen/Qwen2.5-3B-Instruct" 

# THRESHOLD = 0.7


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

#             "repetition_penalty": 0.80, #1.05,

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
