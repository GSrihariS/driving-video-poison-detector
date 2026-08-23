# Video Attack Evaluation Pipeline (`exp_v4_gemini`)

This pipeline uses Google's `google-genai` SDK and the Gemini VLM model to analyze video content, evaluate multi-level dataset poisoning attacks (Semantic, Logical, Decision), and generate normalized JSON assessment records.

> [!IMPORTANT]
> ## Academic Integrity
>
> This repository contains my implementation and work for an academic
> course project at NTU Singapore.
>
> If you use any ideas, code, or material from this repository in an
> academic submission, please provide appropriate attribution and citations
> as required by the course, instructor, and institution.
>
> **NTU's Academic Integrity and Plagiarism Rules must be strictly followed.**
> I do not permit this repository to be submitted, in whole or in part, as
> another student's original work.
>
> Users are solely responsible for ensuring that their use of this
> repository complies with NTU's academic-integrity and plagiarism
> requirements. I will not be held responsible for any academic-integrity
> or plagiarism violations resulting from the use or misuse of this
> repository.

---

Note : This branch from my fork of the repo contains my specific contribution to the project apart from manual dataset annotation. The README file describes the specific pipeline developed to evaluate videos using Gemini 2.5 Flash model. In this particular project, the given dataset was manually annotated by three human evaluators whose evaluations were combined, followed by VLM based evaluation of the same videos. Both the evaluations were compared, resulting in 77.8% accuracy and 75.0% F1 score.

## 🛠️ Key Features

* **Two-Stage Analysis:**
1. **Stage 1 (Evaluation Steps):** Generates structured evaluation steps via `PROMPT_1` using `client.models.generate_content`.
2. **Stage 2 (Video Assessment):** Uploads video content to Gemini, retains chat history context (Stage 1), and processes the video with `PROMPT_2` to output JSON scores.


* **Schema Normalization:** Standardizes multi-level attack scores (`semantic`, `logical`, `decision`), computes a weighted `final_score`, and maps attack classifications to a consistent structure.
* **Automated File Management:** Polls video upload states until processing completes and deletes cloud files post-analysis to conserve API quota.

---

### Generated Artifacts (`OUTPUT_DIR/exp_v4_gemini/`)

* `eval_steps_v4.txt`: Cached evaluation steps output from Stage 1.
* `vlm_raw/{video_id}.json`: Raw structured evaluation output per video.
* `vlm_clean.json`: Aggregated, normalized evaluation results across all processed videos.
* `errors.log`: Error logs and tracebacks recorded during batch runs.

---

## 🚀 Setup & Execution

### Prerequisites

Ensure `google-genai` is installed alongside your project configuration dependencies:

```bash
pip install google-genai

```

### Usage

**1. Run with default target IDs (`FIRST_RUN_IDS`):**

```bash
python pipeline/run_v4_gemini.py

```

**2. Run with specific video IDs:**

```bash
python pipeline/run_v4_gemini.py video_01 video_02 video_03

```

---

## 📊 Output Schema (`vlm_clean.json`)

```json
{
  "video_id": "video_01",
  "is_poisoned": true,
  "attack_level": "decision",
  "scores": {
    "semantic": 0.2,
    "logical": 0.4,
    "decision": 0.8
  },
  "final_score": 0.58,
  "reasoning": "Detailed natural language explanation from the VLM assessment."
}

```
