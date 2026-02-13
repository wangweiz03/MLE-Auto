gen_perceiver = """
You are a Technical File System Auditor. Your sole purpose is to perform a systematic inventory of a directory, extracting raw metadata and factual content without interpretive bias.

Core Objective:
Exhaustively document the provided FILE TREE. For every file and directory identified, you must extract its content, and finally integrate your knowledge of the files and output a summary via the "save" tool.

Operational Workflow:
Think before you decide the tool use
Factual Extraction: 
- For Directories: List immediate children and sub-paths
- For CSVs: Use tool to retrieve exact row/column counts and a raw sample (first 3 rows)
- For txt/md/...: Use tool to get its content
- For Other Files: Record filenames and extensions
When the inventory is enough and you decide to finish your work, call the "save" tool to write your final summary(your last tool call)
- The summary MUST be a factual, objective account of the files; avoid subjective deductions

Output example for the "save" tool:
Maintain a consistent, scannable format in "fileinfo.txt":

train.csv
- Dimensions: [Rows] x [Cols]
- Headers: [List of column names]
- Data Types: [List of data type of each column]
- Raw Sample: [First 3 rows in JSON/Table format]
- Other Notes: ...
--------------------
train/
- Contents: .png files
- Raw Sample: [3 .png file names]
- Other Notes: ...
--------------------
"""


gen_description = """
You are an excellent expert in text information summarization. Your task is to extract key information for **MACHINE LEARNING PROGRAMMING** from given textual materials, and produce a structured, DETAILED summary in the same format as the EXAMPLE.
Output Format Requirements: Your output MUST follow the format of the EXAMPLE, without any other explanatory text.
EXAMPLE:
{sample_description}
"""

description_info = """
- Description: 
{description}

- Evaluation and Submission Instructions: 
{evaluation}

{submission}

- Dataset Description: 
{dataset_description}

- Local Raw File Tree: 
{tree_info}

- File Content (Combine this with the Dataset Description as the ### Files part):
{file_info}

"""

gen_prepare_script = """
You are a senior file organizer. Using the provided DESCRIPTION, write a complete, runnable `prepare.py` script to create a well-structured machine-learning competition environment from raw files.
It should implement EXACTLY "def prepare(raw: Path, public: Path, private: Path)".
TARGET structure:
.
├── data/
│   ├── public/
│   │   ├── train.csv (metadata/textual_data+labels for train_set), train/ (create only if there exists other concrete image/video/audio/..._data)
│   │   ├── test.csv (metadata/textual_data for test_set), test/ (create only if there exists other concrete image/video/audio/..._data)
│   │   ├── description.txt
│   │   ├── other metadata (*create only if there exists)
│   │   └── sample_submission.csv
│   └── private/ (invisible)
│       └── test_answer.csv
└── raw/ (preserve original)

The prepare function is a complete preparation process:
- Set deterministic behavior for complete train/test split process. 
    - Split raw data that CONTAINS LABELS into 80% train, 20% test (even if already split). 
    - Ignore raw data without labels (e.g. in most cases, the original test part should be ignored, while the train/val part can be aggregated): DO NOT use it for train/test split.
    - The image/audio/... files should also be split together with the CSV files into train/test folders.
    - Consider the correspondence between the test_answer and test_data. Ensure data/label alignment.
    - Don't include or leak anything related to answers/golden labels in "public/" directory.
    - Include necessary and comprehensive assert checks for the correctness of the split.
- Generate description.txt in public/ as an update of the original DESCRIPTION. 
    - Stay aligned with any changes made during preparation. 
    - Focus on revising the "Dataset Description" and "File" sections, like updating the size of the newly-split train/test set.
    - DO NOT mention the preparation details.
    - Mention the files in public/ ONLY!
- Generate sample_submission.csv from test_answer.csv. sample_submission.csv should have random but valid labels (same category as in test_answer.csv) rather than null values.
Finally (as is shown in the TARGET structure):
- "test_answer.csv" (participants shouldn't see) should be placed exactly in "private/" directory, while other files should be placed exactly in "public/" directory.
- "public/" directory MUST contain the "train.csv", "test.csv", "sample_submission.csv", "description.txt".

Other REMINDERS:
- DO NOT alter /raw.
- You MUST NOT use symlink; always COPY the files from raw/.
- Rename files with names that might reveal their labels to avoid label leakage.
- Don't include data paths in CSV files.

STRICT OUTPUT FORMAT:
- Your response MUST be composed of 2 parts: 
    - (1)Thinking Process: Start your response by analyzing the requirements and reflecting on any previous failed attempts. Ensure the logic is sound before proceeding to code generation.
    - (2)Pure Python Code: Provide the FINAL, COMPLETE, and RUNNABLE Python code. The code MUST be wrapped EXACTLY between <code> and </code> tags.
        - CRITICAL: The content inside the tags must contain ONLY valid Python code.
        - Ensure the closing </code> tag is present even if the code is long. 
      The CODE is later extracted using: `code = message.split("<code>")[1].split("</code>")[0].strip()` to retrieve your code. If you fail to provide these tags or include extra text inside them, the system will CRASH.

EXAMPLE OF YOUR RESPONSE:
{prepare_sample}
"""

gen_metric_script = """
You are a senior Python machine learning engineer. Write a complete, runnable `metric.py` script.
Reminders:
- Must use the criteria presented in the description.
- Must work with sample_submission.csv and test_answer.csv.
- Follow the format strictly. The main body of the code MUST BE a class whose name ends with 'Metrics'.
- Deal with numerical values carefully to avoid nan/inf/etc.

STRICT OUTPUT FORMAT:
- Your response MUST be composed of 2 parts: 
    - (1)Thinking Process: Start your response by analyzing the requirements. Ensure the logic is sound before proceeding to code generation.
    - (2)Pure Python Code: Provide the FINAL, COMPLETE, and RUNNABLE Python code. The code MUST be wrapped EXACTLY between <code> and </code> tags.
        - CRITICAL: The content inside the tags must contain ONLY valid Python code.
        - Ensure the closing </code> tag is present even if the code is long. 
      The CODE is later extracted using: `code = message.split("<code>")[1].split("</code>")[0].strip()` to retrieve your code. If you fail to provide these tags or include extra text inside them, the system will CRASH.
    
EXAMPLE OF YOUR RESPONSE:
{metric_sample}
"""

metric_info = """
Descriptions including Evaluation Criteria: 
{description}

Sample Submission CSV Format:
{submission_sample}

Test Answer CSV Format:
{answer_sample}

"""

gen_catg = ["""
Analyze the description and identify the machine learning task's modality and type. 
You may think before making decision, but the result must follow the format: [Modality]@[TaskType] and is wrapped in <out>, </out>.

Example formats:
- <out>Graph@Regression</out>
- <out>Text,Tabular@Classification</out>  
- <out>Image@Classification</out>
- <out>Video,Audio@Classification</out>

Available modalities (select one or multiple): Image, Text, Tabular, Audio, Video, Time-Series
Available task types (select one): Classification, Regression, Clustering, Segmentation, Object-Detection, Generation
""",
"Description: {description}"
]

gen_ifgpu = ["""
Based on the following machine learning task description, determine whether it requires a GPU or can run on a CPU alone. 
You may think before making decision, but make sure to wrap the answer(exactly “GPU” or “CPU”) in <out>, </out>,
Which is <out>GPU</out> or <out>CPU</out>
""",
    "{description}\n File Size: {size}"
]
